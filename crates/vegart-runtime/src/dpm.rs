use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use vegart_core::Result;

/// AMD ROCm DPM performance level (`auto` when idle, `high` while serving).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DpmLevel {
    Auto,
    High,
}

impl DpmLevel {
    pub const fn as_sysfs_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::High => "high",
        }
    }
}

/// Hardware abstraction for toggling GPU DPM levels (Linux sysfs in prod, `MockDpmDriver` in tests).
pub trait DpmDriver: Send + Sync + std::fmt::Debug {
    fn set_level(&self, level: DpmLevel) -> Result<()>;
}

/// In-memory mock DPM driver recording all state transitions for deterministic unit testing.
#[derive(Debug, Default)]
pub struct MockDpmDriver {
    transitions: Mutex<Vec<DpmLevel>>,
}

impl MockDpmDriver {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn transitions(&self) -> Vec<DpmLevel> {
        self.transitions.lock().unwrap().clone()
    }
}

impl DpmDriver for MockDpmDriver {
    fn set_level(&self, level: DpmLevel) -> Result<()> {
        self.transitions.lock().unwrap().push(level);
        Ok(())
    }
}

/// Linux ROCm sysfs DPM driver writing `auto` / `high` to configured card paths.
#[derive(Debug)]
pub struct SysfsDpmDriver {
    paths: Vec<std::path::PathBuf>,
}

impl SysfsDpmDriver {
    pub fn new(paths: Vec<std::path::PathBuf>) -> Self {
        Self { paths }
    }

    pub fn default_dual_mi50() -> Self {
        let mut paths = Vec::new();
        #[cfg(target_os = "linux")]
        {
            if let Ok(entries) = std::fs::read_dir("/sys/class/drm") {
                for entry in entries.flatten() {
                    let name = entry.file_name();
                    let s = name.to_string_lossy();
                    if s.starts_with("card") && s[4..].chars().all(|c| c.is_ascii_digit()) {
                        let p = entry
                            .path()
                            .join("device")
                            .join("power_dpm_force_performance_level");
                        if p.exists() {
                            paths.push(p);
                        }
                    }
                }
            }
            paths.sort();
        }
        if paths.is_empty() {
            paths = vec![
                std::path::PathBuf::from(
                    "/sys/class/drm/card0/device/power_dpm_force_performance_level",
                ),
                std::path::PathBuf::from(
                    "/sys/class/drm/card1/device/power_dpm_force_performance_level",
                ),
            ];
        }
        Self { paths }
    }
}

impl DpmDriver for SysfsDpmDriver {
    fn set_level(&self, level: DpmLevel) -> Result<()> {
        #[cfg(target_os = "linux")]
        {
            let payload = format!("{}\n", level.as_sysfs_str());
            for path in &self.paths {
                if path.exists() {
                    std::fs::write(path, &payload)?;
                }
            }
            tracing::info!(
                cards = self.paths.len(),
                level = level.as_sysfs_str(),
                "updated AMD GPU DPM performance level"
            );
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (&self.paths, level);
        }
        Ok(())
    }
}

/// Demand-driven DPM hold controller (`auto` <-> `high`, default `120 s` idle cooldown).
#[derive(Debug)]
pub struct DpmController {
    enabled: bool,
    idle_cooldown: Duration,
    driver: Box<dyn DpmDriver>,
    current: DpmLevel,
    idle_since: Option<Instant>,
}

impl DpmController {
    pub fn new(enabled: bool, idle_cooldown_secs: u64, driver: Box<dyn DpmDriver>) -> Self {
        Self {
            enabled,
            idle_cooldown: Duration::from_secs(idle_cooldown_secs),
            driver,
            current: DpmLevel::Auto,
            idle_since: None,
        }
    }

    pub fn current_level(&self) -> DpmLevel {
        self.current
    }

    /// Notify controller of current scheduler busy state at timestamp `now`.
    pub fn tick(&mut self, is_busy: bool, now: Instant) -> Result<()> {
        if !self.enabled {
            return Ok(());
        }
        if is_busy {
            self.idle_since = None;
            if self.current != DpmLevel::High {
                self.driver.set_level(DpmLevel::High)?;
                self.current = DpmLevel::High;
            }
        } else if self.current == DpmLevel::High {
            match self.idle_since {
                None => self.idle_since = Some(now),
                Some(since) if now.saturating_duration_since(since) >= self.idle_cooldown => {
                    self.driver.set_level(DpmLevel::Auto)?;
                    self.current = DpmLevel::Auto;
                    self.idle_since = None;
                }
                Some(_) => {}
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    #[derive(Debug)]
    struct SharedMock(Arc<MockDpmDriver>);
    impl DpmDriver for SharedMock {
        fn set_level(&self, level: DpmLevel) -> Result<()> {
            self.0.set_level(level)
        }
    }

    #[test]
    fn dpm_holds_high_while_busy_and_releases_after_120s_cooldown() {
        let mock = Arc::new(MockDpmDriver::new());
        let mut ctrl = DpmController::new(true, 120, Box::new(SharedMock(Arc::clone(&mock))));
        let t0 = Instant::now();

        ctrl.tick(true, t0).unwrap();
        assert_eq!(ctrl.current_level(), DpmLevel::High);

        // Idle starts at t0 + 5s -> still high at t0 + 124s
        ctrl.tick(false, t0 + Duration::from_secs(5)).unwrap();
        ctrl.tick(false, t0 + Duration::from_secs(124)).unwrap();
        assert_eq!(ctrl.current_level(), DpmLevel::High);

        // At t0 + 125s (120s idle) -> drops back to Auto!
        ctrl.tick(false, t0 + Duration::from_secs(125)).unwrap();
        assert_eq!(ctrl.current_level(), DpmLevel::Auto);
        assert_eq!(mock.transitions(), vec![DpmLevel::High, DpmLevel::Auto]);
    }
}
