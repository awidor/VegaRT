use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use vegart_cache::HiCache;
use vegart_core::Result;
use vegart_hip::StageBackend;

/// Snapshot of elastic BF16 vision projector residency on Stage 0 (GPU 0).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisionStatus {
    pub enabled: bool,
    /// Outstanding encoder commands, independent of sequence admission.
    #[serde(default)]
    pub encoding: usize,
    /// Number of native vision encodes that actually started on the backend.
    #[serde(default)]
    pub encoder_starts: Option<u64>,
    pub loaded: bool,
    pub vram_bytes: u64,
    pub load_count: u64,
    pub unload_count: u64,
}

/// Manages on-demand loading and idle unloading of the `~956 MiB` BF16 vision projector on GPU 0
/// (loaded on demand onto GPU 0 and unloaded after an idle timeout).
#[derive(Debug)]
pub struct ElasticVisionController {
    enabled: bool,
    idle_unload_timeout: Duration,
    last_used: Option<Instant>,
    load_count: u64,
    unload_count: u64,
    vram_bytes: u64,
}

impl ElasticVisionController {
    pub fn new(enabled: bool, idle_unload_secs: u64) -> Self {
        Self {
            enabled,
            idle_unload_timeout: Duration::from_secs(idle_unload_secs),
            last_used: None,
            load_count: 0,
            unload_count: 0,
            vram_bytes: 0,
        }
    }

    /// Ensure the BF16 vision projector is resident on GPU 0 when an image request arrives.
    pub fn ensure_loaded(
        &mut self,
        backend: &dyn StageBackend,
        _hicache: &mut HiCache,
        now: Instant,
    ) -> Result<()> {
        if !self.enabled {
            return Err(vegart_core::VegaError::InvalidRequest(
                "multimodal image request received while elastic_vision is disabled".into(),
            ));
        }
        self.last_used = Some(now);
        if !backend.is_vision_loaded() {
            let bytes = backend.load_elastic_vision()?;
            self.vram_bytes = bytes;
            self.load_count += 1;
            tracing::info!(vram_bytes = bytes, "loaded elastic BF16 vision projector onto GPU 0");
        }
        Ok(())
    }

    /// Automatically unload the vision projector once idle past `idle_unload_timeout`.
    pub fn maybe_unload_idle(
        &mut self,
        backend: &dyn StageBackend,
        has_active_image_reqs: bool,
        now: Instant,
    ) -> Result<bool> {
        if !self.enabled || !backend.is_vision_loaded() {
            return Ok(false);
        }
        if has_active_image_reqs {
            self.last_used = Some(now);
            return Ok(false);
        }
        let expired = self
            .last_used
            .is_some_and(|t| now.saturating_duration_since(t) >= self.idle_unload_timeout);
        if expired {
            backend.unload_elastic_vision()?;
            self.vram_bytes = 0;
            self.unload_count += 1;
            self.last_used = None;
            tracing::info!("unloaded idle elastic BF16 vision projector from GPU 0");
            return Ok(true);
        }
        Ok(false)
    }

    pub fn status(&self, backend: &dyn StageBackend) -> VisionStatus {
        VisionStatus {
            enabled: self.enabled,
            encoding: 0,
            encoder_starts: backend.nano_vision_epoch(),
            loaded: backend.is_vision_loaded(),
            vram_bytes: if backend.is_vision_loaded() {
                self.vram_bytes
            } else {
                0
            },
            load_count: self.load_count,
            unload_count: self.unload_count,
        }
    }
}

#[cfg(test)]
mod tests {
    use vegart_cache::HiCacheConfig;
    use vegart_hip::{MockBackendConfig, MockStageBackend};

    use super::*;

    #[test]
    fn elastic_vision_loads_on_demand_and_unloads_after_idle_timeout() {
        let backend = MockStageBackend::new(MockBackendConfig::default()).unwrap();
        let mut hicache = HiCache::new(HiCacheConfig::default()).unwrap();
        let mut ctrl = ElasticVisionController::new(true, 60);
        let t0 = Instant::now();

        assert!(!backend.is_vision_loaded());
        ctrl.ensure_loaded(&backend, &mut hicache, t0).unwrap();
        assert!(backend.is_vision_loaded());
        assert_eq!(ctrl.status(&backend).load_count, 1);

        // Before timeout -> stays loaded
        assert!(
            !ctrl
                .maybe_unload_idle(&backend, false, t0 + Duration::from_secs(30))
                .unwrap()
        );
        assert!(backend.is_vision_loaded());

        // Past timeout with no active image requests -> unloads cleanly
        assert!(
            ctrl.maybe_unload_idle(&backend, false, t0 + Duration::from_secs(61))
                .unwrap()
        );
        assert!(!backend.is_vision_loaded());
        assert_eq!(ctrl.status(&backend).unload_count, 1);
    }
}
