//! Low-rate board power sampling for cost feedback. Never read sysfs on a decode step.
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const PERIOD: Duration = Duration::from_millis(50);
const MAX_SAMPLE_AGE: Duration = Duration::from_millis(150);

#[derive(Clone, Copy, Debug)]
pub(crate) struct EnergyPoint {
    generation: u64,
    samples: u64,
    joules: f64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct EnergyDelta {
    pub joules: f64,
    pub samples: u64,
}

impl EnergyPoint {
    pub(crate) fn delta(self, end: Self) -> Option<EnergyDelta> {
        let joules = end.joules - self.joules;
        (self.generation == end.generation && joules.is_finite() && joules >= 0.0)
            .then_some(EnergyDelta { joules, samples: end.samples.saturating_sub(self.samples) })
    }
}

#[derive(Debug, Default)]
struct Reading {
    active: bool,
    generation: u64,
    samples: u64,
    joules: f64,
    last: Option<(Instant, f64)>,
}

impl Reading {
    fn reset(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        self.samples = 0;
        self.joules = 0.0;
        self.last = None;
    }

    fn record(&mut self, now: Instant, watts: Option<f64>) {
        let Some(watts) = watts else {
            self.reset();
            return;
        };
        if let Some((at, prev)) = self.last {
            let elapsed = now.saturating_duration_since(at);
            if elapsed > MAX_SAMPLE_AGE {
                self.reset();
            } else {
                self.joules += elapsed.as_secs_f64() * (prev + watts) * 0.5;
            }
        }
        self.last = Some((now, watts));
        self.samples += 1;
    }

    fn point(&self, now: Instant) -> Option<EnergyPoint> {
        let (at, watts) = self.last?;
        let elapsed = now.saturating_duration_since(at);
        (self.active && elapsed <= MAX_SAMPLE_AGE).then_some(EnergyPoint {
            generation: self.generation,
            samples: self.samples,
            joules: self.joules + elapsed.as_secs_f64() * watts,
        })
    }
}

/// The auto-discovered meter is limited to a machine with exactly two MI50
/// boards. Unknown topology, missing counters or stale samples disable energy
/// feedback, while the time-based policy continues independently.
#[derive(Debug)]
pub(crate) struct BoardEnergyMeter {
    reading: Arc<Mutex<Reading>>,
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl BoardEnergyMeter {
    pub(crate) fn discover() -> Option<Self> {
        let paths = discover_power_paths()?;
        let reading = Arc::new(Mutex::new(Reading::default()));
        let stop = Arc::new(AtomicBool::new(false));
        let state = Arc::clone(&reading);
        let shutdown = Arc::clone(&stop);
        let worker = thread::Builder::new().name("vegart-mtp-energy".into()).spawn(move || {
            while !shutdown.load(Ordering::Acquire) {
                let (active, generation) = {
                    let r = state.lock().expect("board energy lock");
                    (r.active, r.generation)
                };
                if !active {
                    thread::park();
                    continue;
                }
                let watts = read_power(&paths);
                let now = Instant::now();
                {
                    let mut r = state.lock().expect("board energy lock");
                    if r.active && r.generation == generation {
                        r.record(now, watts);
                    }
                }
                thread::park_timeout(PERIOD);
            }
        }).ok()?;
        Some(Self { reading, stop, worker: Some(worker) })
    }

    pub(crate) fn set_active(&self, active: bool) {
        let mut r = self.reading.lock().expect("board energy lock");
        if r.active != active {
            r.active = active;
            r.reset();
            if let Some(worker) = &self.worker {
                worker.thread().unpark();
            }
        }
    }

    pub(crate) fn point(&self) -> Option<EnergyPoint> {
        self.reading.lock().expect("board energy lock").point(Instant::now())
    }
}

impl Drop for BoardEnergyMeter {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(worker) = self.worker.take() {
            worker.thread().unpark();
            let _ = worker.join();
        }
    }
}

fn read_power(paths: &[PathBuf]) -> Option<f64> {
    let mut total = 0.0;
    for path in paths {
        let microwatts: u64 = std::fs::read_to_string(path).ok()?.trim().parse().ok()?;
        if !(1..=1_000_000_000).contains(&microwatts) {
            return None;
        }
        total += microwatts as f64 / 1e6;
    }
    Some(total)
}

#[cfg(target_os = "linux")]
fn discover_power_paths() -> Option<Vec<PathBuf>> {
    let mut paths = Vec::new();
    for entry in std::fs::read_dir("/sys/bus/pci/devices").ok()? {
        let device = entry.ok()?.path();
        let class = std::fs::read_to_string(device.join("class")).ok()?;
        if !class.starts_with("0x03") {
            continue;
        }
        let vendor = std::fs::read_to_string(device.join("vendor")).ok()?;
        let id = std::fs::read_to_string(device.join("device")).ok()?;
        // Non-AMD displays (including a VM's emulated VGA) are not ROCm devices.
        if vendor.trim() != "0x1002" {
            continue;
        }
        if id.trim() != "0x66a1" {
            return None;
        }
        let sensors: Vec<_> = std::fs::read_dir(device.join("hwmon")).ok()?
            .filter_map(|e| e.ok().map(|e| e.path().join("power1_input")))
            .filter(|p| p.is_file()).collect();
        if sensors.len() != 1 {
            return None;
        }
        paths.push(sensors[0].clone());
    }
    paths.sort();
    if paths.len() != 2 || read_power(&paths).is_none() {
        return None;
    }
    Some(paths)
}

#[cfg(not(target_os = "linux"))]
fn discover_power_paths() -> Option<Vec<PathBuf>> { None }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integrates_samples_and_rejects_gaps() {
        let now = Instant::now();
        let mut r = Reading { active: true, ..Default::default() };
        r.record(now, Some(100.0));
        let a = r.point(now).unwrap();
        r.record(now + PERIOD, Some(200.0));
        r.record(now + PERIOD * 2, Some(200.0));
        let b = r.point(now + PERIOD * 2).unwrap();
        let delta = a.delta(b).unwrap();
        assert!((delta.joules - 17.5).abs() < 1e-8);
        assert_eq!(delta.samples, 2);
        assert!(r.point(now + Duration::from_secs(1)).is_none());
        r.record(now + Duration::from_secs(1), Some(100.0));
        assert!(a.delta(r.point(now + Duration::from_secs(1)).unwrap()).is_none());
        r.record(now + Duration::from_secs(1), None);
        assert!(r.point(now + Duration::from_secs(1)).is_none());
    }
}
