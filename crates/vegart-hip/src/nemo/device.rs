use super::timing::{Kind, Timer};
use crate::graph::{GraphCache, GraphKey};
use crate::nemo_graph::NanoGraphWarmup;
use std::ffi::c_void;
use std::mem::size_of_val;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::JoinHandle;
use vegart_core::{PreparedImage, Result, RuntimeConfig, StageId, VegaError};

use super::{BATCH, Batch, H, ROW_WORDS, STATE, STRIDE, TAP, VOCAB};
use crate::ffi::{self, VegaStreamHandle, check_status};
use crate::l1_sizing::{L1GpuBudget, plan_l1_auto_blocks};
use crate::{DeviceBuf, HipEvent, HipStream, HostFileMap, PinnedBuf, PodZeroable, StreamKind};

#[repr(C)]
struct Step {
    stage: u32,
    rows: u32,
    mode: u32,
    max_end: u32,
    outputs: u32,
    stride: u32,
    sequences: u32,
    embedding: *const u8,
    weights: *const u8,
    meta: *mut u8,
    pages: *const u8,
    images: *const u8,
    kv: *mut u8,
    state: *mut u8,
    taps: *mut u8,
    link: *mut u8,
    work: *mut u8,
    logits: *mut u8,
    draft_tokens: *mut u8,
}

unsafe extern "C" {
    fn vegart_nemo_sizes(sizes: *mut u64) -> i32;
    fn vegart_nemo_forward_profile(step: *const Step, profile: u32, stream: VegaStreamHandle) -> i32;
    fn vegart_nemo_vision_slice(
        weights: *const u8,
        staging: *mut u8,
        staging_bytes: usize,
        resident: *mut u8,
        resident_bytes: usize,
        resident_valid: *mut usize,
        scratch: *mut u8,
        pixels: *const f32,
        width: u32,
        height: u32,
        output: *mut f32,
        stream: VegaStreamHandle,
        begin: u32,
        end: u32,
    ) -> i32;
    fn vegart_nemo_vision_tiled(
        weights: *const u8,
        staging: *mut u8,
        staging_bytes: usize,
        resident: *mut u8,
        resident_bytes: usize,
        resident_valid: *mut usize,
        scratch: *mut u8,
        pixels: *const f32,
        width: u32,
        height: u32,
        output: *mut f32,
        stream: VegaStreamHandle,
    ) -> i32;
    fn vegart_nemo_vision_staged(
        weights: *const u8,
        staging: *mut u8,
        staging_bytes: usize,
        resident: *mut u8,
        resident_bytes: usize,
        resident_valid: *mut usize,
        scratch: *mut u8,
        pixels: *const f32,
        width: u32,
        height: u32,
        output: *mut f32,
        stream: VegaStreamHandle,
    ) -> i32;
}

/// Kernel choices as documented for `vegart_nemo_forward_profile`.
pub(super) fn profile(cfg: &vegart_core::config::PipelineConfig) -> u32 {
    u32::from(cfg.nemo_prefill_quads) | u32::from(cfg.nemo_local_tiles) << 1 | u32::from(cfg.nemo_decode_tiles) << 2
        | u32::from(cfg.nemo_fused_pack) << 3
}

#[derive(Debug)]
struct MetaSlot {
    host: PinnedBuf<u8>,
    copied: HipEvent,
    busy: bool,
}

/// Two pinned copies of the row and page table. The stage stream orders each
/// upload after the kernels reading the previous table, so the host only waits
/// when both copies are still queued.
#[derive(Debug)]
pub(super) struct MetaRing {
    slots: [MetaSlot; 2],
    next: usize,
}

impl MetaRing {
    pub(super) fn new(stage: StageId, bytes: usize) -> Result<Self> {
        let slot = || -> Result<MetaSlot> {
            Ok(MetaSlot {
                host: PinnedBuf::alloc_zeroed(bytes)?,
                copied: HipEvent::new(stage)?,
                busy: false,
            })
        };
        Ok(Self { slots: [slot()?, slot()?], next: 0 })
    }

    fn put(&mut self, stream: &HipStream, timer: &mut Timer, dst: &mut DeviceBuf<u8>, src: &[u32]) -> Result<()> {
        let bytes = size_of_val(src);
        let slot = &mut self.slots[self.next];
        if bytes > slot.host.len() {
            return Err(VegaError::InvalidLayout("Nano metadata exceeds its staging buffer".into()));
        }
        region(dst, 0, bytes)?;
        if slot.busy {
            timer.wait(|| slot.copied.sync())?;
            slot.busy = false;
        }
        for (to, word) in slot.host.as_mut_slice().chunks_exact_mut(4).zip(src) {
            to.copy_from_slice(&word.to_ne_bytes());
        }
        // SAFETY: both endpoints hold `bytes`. The slot stays untouched until
        // its event completes; a failed submission drains the stream first.
        let sent = check_status("nemo_meta", unsafe {
            ffi::vegart_memcpy_async(dst.as_mut_device_ptr().cast(), slot.host.as_ptr().cast(),
                bytes, ffi::VEGA_MEMCPY_H2D, stream.raw())
        }).and_then(|()| slot.copied.record(stream));
        if sent.is_err() {
            stream.sync()?;
            return sent;
        }
        slot.busy = true;
        self.next ^= 1;
        Ok(())
    }
}

impl Drop for MetaRing {
    fn drop(&mut self) {
        for slot in self.slots.iter().filter(|s| s.busy) {
            let _ = select(slot.copied.stage());
            let _ = slot.copied.sync();
        }
    }
}

#[derive(Debug)]
pub(super) struct Stage {
    // Fence queued metadata copies before releasing their stream or buffers.
    pub ring: Option<MetaRing>,
    // Destroy graphs before dropping the stream and their fixed buffers.
    pub timer: Timer,
    pub graphs: GraphCache,
    pub use_graphs: bool,
    warmup: NanoGraphWarmup,
    pub stream: HipStream,
    pub profile: u32,
    weights: DeviceBuf<u8>,
    embedding: Option<DeviceBuf<u8>>,
    meta: DeviceBuf<u8>,
    draft_tokens: DeviceBuf<u8>,
    images: DeviceBuf<u8>,
    pub state: DeviceBuf<u8>,
    pub taps: DeviceBuf<u8>,
    pub link: DeviceBuf<u8>,
    pub logits: DeviceBuf<u8>,
    pub kv: DeviceBuf<u8>,
    work: DeviceBuf<u8>,
}

// A Buffer transfer always fences the borrowed host slice before returning.
// The backend mutex serializes all access to a stage, including CoW and spills.
pub(super) trait Transfer {
    fn put<T: PodZeroable>(&mut self, stream: &HipStream, off: usize, src: &[T]) -> Result<()>;
    fn get<T: PodZeroable>(&self, stream: &HipStream, off: usize, dst: &mut [T]) -> Result<()>;
    fn copy(&mut self, stream: &HipStream, src: usize, dst: usize, len: usize) -> Result<()>;
    /// Device-local copy ordered on `stream`, without a host wait.
    fn copy_async(&mut self, stream: &HipStream, src: usize, dst: usize, len: usize) -> Result<()>;
    fn clear(&mut self, off: usize, len: usize) -> Result<()>;
}
pub(super) fn select(stage: StageId) -> Result<()> {
    // SAFETY: stage ordinals are the two fixed HIP device indices.
    check_status("nemo_select", unsafe { ffi::vegart_set_device(stage.device_ordinal()) })
}
fn region(buf: &DeviceBuf<u8>, off: usize, n: usize) -> Result<()> {
    if n > buf.len() || off > buf.len() - n {
        return Err(VegaError::InvalidLayout(
            "NemoChonk transfer out of bounds".into(),
        ));
    }
    check_status("set_device", unsafe {
        ffi::vegart_set_device(buf.stage().device_ordinal())
    })
}
unsafe fn transfer(
    s: &HipStream,
    dst: *mut c_void,
    src: *const c_void,
    n: usize,
    kind: i32,
) -> Result<()> {
    // SAFETY: Transfer methods validate both endpoints; neither lease expires before sync.
    check_status("nemo_copy", unsafe {
        ffi::vegart_memcpy_async(dst, src, n, kind, s.raw())
    })?;
    s.sync()
}
impl Transfer for DeviceBuf<u8> {
    fn put<T: PodZeroable>(&mut self, s: &HipStream, off: usize, src: &[T]) -> Result<()> {
        let n = size_of_val(src);
        region(self, off, n)?;
        unsafe {
            transfer(
                s,
                self.as_mut_device_ptr().add(off).cast(),
                src.as_ptr().cast(),
                n,
                ffi::VEGA_MEMCPY_H2D,
            )
        }
    }
    fn get<T: PodZeroable>(&self, s: &HipStream, off: usize, dst: &mut [T]) -> Result<()> {
        let n = size_of_val(dst);
        region(self, off, n)?;
        unsafe {
            transfer(
                s,
                dst.as_mut_ptr().cast(),
                self.as_device_ptr().add(off).cast(),
                n,
                ffi::VEGA_MEMCPY_D2H,
            )
        }
    }
    fn copy(&mut self, s: &HipStream, src: usize, dst: usize, n: usize) -> Result<()> {
        region(self, src, n)?;
        region(self, dst, n)?;
        unsafe {
            transfer(
                s,
                self.as_mut_device_ptr().add(dst).cast(),
                self.as_device_ptr().add(src).cast(),
                n,
                ffi::VEGA_MEMCPY_D2D,
            )
        }
    }
    fn copy_async(&mut self, s: &HipStream, src: usize, dst: usize, n: usize) -> Result<()> {
        region(self, src, n)?;
        region(self, dst, n)?;
        // SAFETY: both ranges lie in this device buffer. Device memory is
        // released only after the stage streams have completed.
        check_status("nemo_copy", unsafe {
            ffi::vegart_memcpy_async(
                self.as_mut_device_ptr().add(dst).cast(),
                self.as_device_ptr().add(src).cast(),
                n,
                ffi::VEGA_MEMCPY_D2D,
                s.raw(),
            )
        })
    }
    fn clear(&mut self, off: usize, len: usize) -> Result<()> {
        region(self, off, len)?;
        check_status("nemo_reset", unsafe {
            ffi::vegart_memset_zero(
                self.stage().device_ordinal(),
                self.as_mut_device_ptr().add(off).cast(),
                len,
            )
        })
    }
}

/// Pinned copy of the vision weights while the encoder is loaded. The first
/// encode fills it layer by layer; `valid` is the filled prefix in bytes.
#[derive(Debug)]
struct Resident {
    host: PinnedBuf<u8>,
    valid: usize,
}

#[derive(Debug)]
pub(super) struct VisionScratch {
    device: DeviceBuf<u8>,
    staging: PinnedBuf<u8>,
    resident: Option<Resident>,
}

impl VisionScratch {
    pub(super) fn new(bytes: usize, tiled: bool) -> Result<Self> {
        Ok(Self {
            device: DeviceBuf::alloc_uninit(StageId::Stage0, bytes)?,
            // The alternate copy stream needs a distinct host layer.
            staging: PinnedBuf::alloc_zeroed(if tiled { 256 << 20 } else { 128 << 20 })?,
            resident: None,
        })
    }
}

/// Background copy of the vision weights into pinned memory. It starts after
/// the first complete encode, so that image never waits for the allocation.
#[derive(Debug)]
struct Filler {
    cancel: Arc<AtomicBool>,
    handle: JoinHandle<Result<Option<PinnedBuf<u8>>>>,
}

#[derive(Debug)]
pub(super) struct Tower {
    file: HostFileMap,
    offset: usize,
    pub bytes: usize,
    pub scratch: Option<VisionScratch>,
    pub tiled: bool,
    pub resident: bool,
    filler: Option<Filler>,
    /// Size of a completed pinned weight copy, zero without one.
    pub resident_bytes: Arc<AtomicU64>,
}

impl Drop for Tower {
    // The copy thread reads the mapped pack.
    fn drop(&mut self) {
        self.stop_filler();
    }
}
impl Tower {
    /// Size of the vision weights at the end of the pack.
    fn weight_bytes(&self) -> usize {
        self.file.as_slice().len() - self.offset
    }

    /// Release the encoder scratch and any pinned weight copy.
    pub(super) fn release(&mut self) {
        self.stop_filler();
        self.scratch = None;
        self.resident_bytes.store(0, Ordering::Release);
    }

    fn stop_filler(&mut self) {
        if let Some(filler) = self.filler.take() {
            filler.cancel.store(true, Ordering::Release);
            let _ = filler.handle.join();
        }
    }

    fn start_filler(&mut self) {
        let loaded = self.scratch.as_ref().is_some_and(|s| s.resident.is_none());
        if !self.resident || !loaded || self.filler.is_some() {
            return;
        }
        let len = self.weight_bytes();
        let src = self.file.as_slice()[self.offset..].as_ptr() as usize;
        let cancel = Arc::new(AtomicBool::new(false));
        let (stop, done) = (cancel.clone(), self.resident_bytes.clone());
        let spawned = std::thread::Builder::new().name("nano-vision-pin".into()).spawn(move || {
            select(StageId::Stage0)?;
            let mut host = PinnedBuf::<u8>::alloc_zeroed(len)?;
            // SAFETY: the tower joins this thread before its mapping is
            // released, and the mapped pack is immutable.
            let src = unsafe { std::slice::from_raw_parts(src as *const u8, len) };
            for (to, from) in host.as_mut_slice().chunks_mut(64 << 20).zip(src.chunks(64 << 20)) {
                if stop.load(Ordering::Acquire) {
                    return Ok(None);
                }
                to.copy_from_slice(from);
            }
            done.store(len as u64, Ordering::Release);
            Ok(Some(host))
        });
        match spawned {
            Ok(handle) => self.filler = Some(Filler { cancel, handle }),
            Err(e) => tracing::warn!(error = %e, "pinned vision copy not started"),
        }
    }

    /// Take a completed copy at an encode boundary. Failures keep staging.
    fn adopt_filler(&mut self) {
        if !self.filler.as_ref().is_some_and(|f| f.handle.is_finished()) {
            return;
        }
        let filler = self.filler.take().expect("finished filler");
        match filler.handle.join() {
            Ok(Ok(Some(host))) => {
                if let Some(scratch) = self.scratch.as_mut() {
                    let valid = host.len();
                    scratch.resident = Some(Resident { host, valid });
                }
            }
            Ok(Ok(None)) => {}
            Ok(Err(e)) => {
                self.resident_bytes.store(0, Ordering::Release);
                tracing::warn!(error = %e, "pinned vision copy failed");
            }
            Err(_) => {
                self.resident_bytes.store(0, Ordering::Release);
                tracing::warn!("pinned vision copy panicked");
            }
        }
    }

    pub(super) fn encode(
        &mut self,
        s: &HipStream,
        img: &PreparedImage,
        out: &mut [f32],
        interrupted: Option<&dyn Fn() -> bool>,
    ) -> Result<()> {
        self.adopt_filler();
        let scratch = self
            .scratch
            .as_mut()
            .ok_or_else(|| VegaError::InvalidRequest("vision is not loaded".into()))?;
        region(&scratch.device, 0, self.bytes)?;
        let weights = self.file.as_slice()[self.offset..].as_ptr();
        let host = scratch.staging.as_mut_ptr();
        let len = scratch.staging.len();
        let (resident, resident_len, valid) = match scratch.resident.as_mut() {
            Some(r) => (r.host.as_mut_ptr(), r.host.len(), &raw mut r.valid),
            None => (std::ptr::null_mut(), 0, std::ptr::null_mut()),
        };
        let work = scratch.device.as_mut_device_ptr();
        let pixels = img.chw_f32.as_ptr();
        let target = out.as_mut_ptr();
        // Keep ownership across every slice, including synchronization
        // after any error. A cancelled client cannot free an active DMA.
        let step = if interrupted.is_some() && self.tiled { 3 } else { 30 };
        for start in (0..30).step_by(step) {
            if interrupted.is_some_and(|stop| stop()) {
                return Err(VegaError::Cancelled);
            }
            // SAFETY: the mapped pack, private staging and scratch, and both
            // image slices remain live under the tower lock through sync.
            let code = unsafe {
                if step != 30 {
                    vegart_nemo_vision_slice(weights, host, len, resident, resident_len, valid, work,
                        pixels, img.width, img.height, target, s.raw(), start, start + step as u32)
                } else {
                    let encode = if self.tiled { vegart_nemo_vision_tiled } else { vegart_nemo_vision_staged };
                    encode(weights, host, len, resident, resident_len, valid, work, pixels, img.width,
                        img.height, target, s.raw())
                }
            };
            if code != 0 {
                s.sync()?;
                check_status("nemo_vision", code)?;
            }
        }
        self.start_filler();
        Ok(())
    }
}

// Two independent PCIe links. Join the worker even if the second copy
// fails, before either host slice or the mapped model can be released.
pub(super) fn both<T: Send>(
    first: impl FnOnce() -> Result<T> + Send,
    second: impl FnOnce() -> Result<T>,
) -> Result<[T; 2]> {
    std::thread::scope(|scope| {
        let worker = scope.spawn(first);
        let second = second();
        let first = worker
            .join()
            .map_err(|_| VegaError::Internal("NemoChonk S0 transfer panicked".into()))?;
        Ok([first?, second?])
    })
}

// The pack is mapped read-only. Only the two alternating host buffers are
// pinned, and each upload owns the device allocation until its fence fires.
fn upload_weights(stream: &HipStream, data: &[u8]) -> Result<DeviceBuf<u8>> {
    let mut dst = DeviceBuf::<u8>::alloc_uninit(stream.stage(), data.len())?;
    let base = dst.as_mut_device_ptr();
    PinnedBuf::stage_chunks(stream, data, 1 << 20, dst, |_, offset, bytes| {
        // SAFETY: Each slice is a disjoint range of data.len() bytes. The
        // transfer guard retains both allocations on this stream, including
        // on a failed submission or a failed completion fence.
        check_status("nemo_upload_weights", unsafe {
            ffi::vegart_memcpy_async(
                base.add(offset).cast(),
                bytes.as_ptr().cast(),
                bytes.len(),
                ffi::VEGA_MEMCPY_H2D,
                stream.raw(),
            )
        })
    })
}

pub(super) fn load(cfg: &RuntimeConfig) -> Result<([Stage; 2], Tower, u32)> {
    let path = cfg
        .model
        .nemo_path
        .as_deref()
        .ok_or_else(|| VegaError::InvalidConfig("missing model.nemo_path".into()))?;
    // SAFETY: like the GGUF backend this maps an immutable artifact. The converter publishes
    // by rename, never truncates an active mapping. Keep the vision view for on-demand uploads.
    let file = unsafe { HostFileMap::open_mmap_unchecked(path, false)? }
        .with_retained_page_cache(cfg.pipeline.retain_weight_page_cache);
    let mut sizes = [0u64; 6];
    check_status("nemo_sizes", unsafe {
        vegart_nemo_sizes(sizes.as_mut_ptr())
    })?;
    let sizes = sizes.map(|n| n as usize);
    let data = file.as_slice();
    if data.len() != 4096 + sizes[..4].iter().sum::<usize>()
        || &data[..8] != b"VEGANMO1"
        || data[8..40]
            .chunks_exact(8)
            .zip(sizes)
            .any(|(b, n)| b != n.to_le_bytes())
    {
        return Err(VegaError::PackParse(
            "expected a complete VEGANMO1 Nano 95B-A7B pack".into(),
        ));
    }
    let slots = cfg.pipeline.max_active_slots as usize;
    let create = |id: StageId| -> Result<Stage> {
        let i = id.index();
        let stream = HipStream::new(id, StreamKind::Compute)?;
        let alloc = |len| DeviceBuf::alloc_uninit(id, len);
        // Keep the seed lookup local to the MTP head. No S0 round trip is
        // needed between draft steps; the on-disk embedding is still shared.
        let embedding = if i == 0 || cfg.speculative.enabled {
            Some(upload_weights(&stream, &data[4096..4096 + sizes[0]])?)
        } else {
            None
        };
        let start = 4096 + sizes[..=i].iter().sum::<usize>();
        let weights = upload_weights(&stream, &data[start..start + sizes[i + 1]])?;
        tracing::info!(stage = i, bytes = sizes[i + 1], "NemoChonk stage uploaded");
        let meta_bytes = BATCH * ROW_WORDS * 4 + slots * 1_048_576;
        Ok(Stage {
            ring: cfg.pipeline.nemo_async_meta.then(|| MetaRing::new(id, meta_bytes)).transpose()?,
            timer: Timer::new(cfg.pipeline.nemo_timings),
            graphs: GraphCache::new(),
            use_graphs: cfg.pipeline.nemo_decode_graphs,
            warmup: NanoGraphWarmup::default(),
            stream,
            profile: profile(&cfg.pipeline),
            weights,
            embedding,
            meta: alloc(meta_bytes)?,
            draft_tokens: alloc(if i == 1 && cfg.speculative.enabled {
                slots * 3 * 4
            } else {
                0
            })?,
            images: alloc(if i == 0 { BATCH * H * 4 } else { 0 })?,
            state: DeviceBuf::alloc_zeroed(id, slots * 4 * STATE[i])?,
            taps: DeviceBuf::alloc_zeroed(id, if i == 1 { slots * 5 * TAP } else { 0 })?,
            link: alloc(BATCH * 4 * H * 4)?,
            logits: alloc(if i == 1 { slots * 4 * VOCAB * 4 } else { 0 })?,
            kv: alloc(0)?,
            work: alloc(sizes[4])?,
        })
    };
    let mut stages = both(|| create(StageId::Stage0), || create(StageId::Stage1))?;
    let mut budgets = Vec::with_capacity(2);
    for id in StageId::ALL {
        let (mut free, mut total) = (0, 0);
        check_status("nemo_mem_info", unsafe {
            ffi::vegart_device_mem_info(id.device_ordinal(), &mut free, &mut total)
        })?;
        let vision = if id == StageId::Stage0 && cfg.pipeline.elastic_vision {
            sizes[5] as u64
        } else {
            0
        };
        budgets.push(L1GpuBudget {
            free_bytes: free as u64,
            block_bytes: 64 * STRIDE[id.index()] as u64,
            keep_free_bytes: cfg
                .cache
                .l1_auto_min_free_vram_mib
                .saturating_mul(1 << 20)
                .saturating_add(vision),
        });
    }
    let cap = cfg
        .cache
        .l1_blocks_override
        .unwrap_or(cfg.cache.l1_auto_max_blocks);
    let blocks = plan_l1_auto_blocks(0, cap, &budgets);
    if blocks == 0 || cfg.cache.l1_blocks_override.is_some_and(|n| n > blocks) {
        return Err(VegaError::CapacityExhausted(format!(
            "NemoChonk: {blocks} blocks available, requested {cap}; {budgets:?}"
        )));
    }
    for id in StageId::ALL {
        stages[id.index()].kv =
            DeviceBuf::alloc_zeroed(id, blocks as usize * 64 * STRIDE[id.index()])?;
    }
    let offset = data.len() - sizes[3];
    tracing::info!(
        blocks,
        context = blocks * 64,
        ?budgets,
        "NemoChonk shared KV pool"
    );
    Ok((
        stages,
        Tower {
            file,
            offset,
            bytes: sizes[5],
            scratch: None,
            tiled: cfg.pipeline.nemo_tiled_vision,
            resident: cfg.pipeline.nemo_resident_vision,
            filler: None,
            resident_bytes: Arc::default(),
        },
        blocks,
    ))
}

impl Stage {
    pub(super) fn set_async_meta(&mut self, enabled: bool) -> Result<()> {
        self.ring = enabled.then(|| MetaRing::new(self.stream.stage(), self.meta.len())).transpose()?;
        Ok(())
    }

    /// Replace the row and page table. Without the ring this also waits for
    /// all earlier work on the stage.
    pub(super) fn upload(&mut self, b: &Batch) -> Result<()> {
        if let Some(ring) = self.ring.as_mut() {
            ring.put(&self.stream, &mut self.timer, &mut self.meta, &b.table)?;
        } else {
            self.meta.put(&self.stream, 0, &b.table)?;
        }
        if !b.images.is_empty() && self.stream.stage() == StageId::Stage0 {
            self.images.put(&self.stream, 0, &b.images)?;
        }
        Ok(())
    }

    pub(super) fn target(&mut self, b: &Batch) -> Result<()> {
        self.launch(b, 0, b.rows, 0)
    }

    pub(super) fn draft(&mut self, b: &Batch, active: [usize; 3]) -> Result<Vec<u32>> {
        if self.embedding.is_none() {
            return Err(VegaError::InvalidConfig("MTP disabled".into()));
        }
        self.upload(b)?;
        let mut total = 0;
        for (depth, rows) in active.into_iter().enumerate() {
            if rows == 0 {
                break;
            }
            self.launch(b, if depth == 0 { 1 } else { 2 }, rows, total)?;
            total += rows;
        }
        let mut tokens = vec![0; total];
        self.draft_tokens.get(&self.stream, 0, &mut tokens)?;
        if tokens.iter().any(|&id| id >= VOCAB as u32) {
            return Err(VegaError::Internal("non-finite Nano draft logits".into()));
        }
        Ok(tokens)
    }

    fn launch(&mut self, b: &Batch, mode: u32, rows: usize, draft_offset: usize) -> Result<()> {
        let i = self.stream.stage().index();
        let mut params = Step {
            stage: i as u32,
            rows: rows as u32,
            mode,
            max_end: b.end as u32,
            outputs: if mode == 0 { b.outputs } else { rows as u32 },
            stride: STRIDE[i] as u32,
            sequences: if mode == 0 {
                b.slots.count_ones()
            } else {
                rows as u32
            },
            embedding: self
                .embedding
                .as_ref()
                .map_or(std::ptr::null(), DeviceBuf::as_device_ptr),
            weights: self.weights.as_device_ptr(),
            meta: self.meta.as_mut_device_ptr(),
            pages: self.meta.as_device_ptr(),
            images: self.images.as_device_ptr(),
            kv: self.kv.as_mut_device_ptr(),
            state: self.state.as_mut_device_ptr(),
            taps: self.taps.as_mut_device_ptr(),
            link: self.link.as_mut_device_ptr(),
            work: self.work.as_mut_device_ptr(),
            logits: self.logits.as_mut_device_ptr(),
            draft_tokens: self
                .draft_tokens
                .as_mut_device_ptr()
                .wrapping_add(draft_offset * 4),
        };
        // Only the launch envelope is padded. Row positions and page
        // tables are uploaded for the actual sequence on every replay.
        let replay = if self.use_graphs {
            self.warmup.select(
                params.max_end, params.rows, params.outputs, params.sequences,
                mode, !b.images.is_empty(),
            ).map(|(bucket, limit)| {
                params.max_end = limit;
                GraphKey::new(self.stream.stage(), params.rows, false, bucket)
            })
        } else {
            None
        };
        let profile = self.profile;
        // SAFETY: Batch::append validates bounds before any launch. All
        // tensor addresses are fixed for the lifetime of the stage.
        let launch = |stream: &HipStream| check_status("nemo_forward", unsafe {
            vegart_nemo_forward_profile(&params, profile, stream.raw())
        });
        let kind = if mode != 0 {
            Kind::Draft
        } else if b.verify {
            Kind::Decode
        } else {
            Kind::Prefill
        };
        self.timer.measure(&self.stream, kind, 0, || {
            if let Some(key) = replay {
                self.graphs.replay_or_capture(key, &self.stream, launch)
            } else {
                launch(&self.stream)
            }
        })
    }
}

/// One compact, stream-ordered response per greedy decode sweep. The first
/// word is the device error mailbox and the remaining words are token IDs.
#[derive(Debug)]
pub(super) struct Greedy {
    zeros: DeviceBuf<u64>,
    params: DeviceBuf<u8>,
    staging: PinnedBuf<u32>,
    output: DeviceBuf<u8>,
    host: PinnedBuf<u32>,
    masks: Option<(PinnedBuf<u32>, DeviceBuf<u8>)>,
}

impl Greedy {
    pub(super) fn new() -> Result<Self> {
        Ok(Self {
            zeros: DeviceBuf::alloc_zeroed(StageId::Stage1, BATCH)?,
            params: DeviceBuf::alloc_uninit(StageId::Stage1, BATCH * 7 * 4)?,
            staging: PinnedBuf::alloc_zeroed(BATCH * 7)?,
            output: DeviceBuf::alloc_zeroed(StageId::Stage1, (BATCH + 1) * 4)?,
            host: PinnedBuf::alloc_zeroed(BATCH + 1)?,
            masks: None,
        })
    }

    pub(super) fn labels(&mut self, stage: &mut Stage, ids: &[u32]) -> Result<Vec<f32>> {
        if !(1..=BATCH).contains(&ids.len()) || ids.iter().any(|&i| i as usize >= VOCAB) {
            return Err(VegaError::InvalidRequest("invalid Nano labels".into()));
        }
        region(&stage.logits, 0, VOCAB * 4)?;
        let src = &mut self.staging.as_mut_slice()[..ids.len()];
        src.copy_from_slice(ids);
        self.params.put(&stage.stream, 0, src)?;
        // SAFETY: one complete row and at most BATCH IDs, reusing the draw
        // buffers and their zero status word on the same ordered stream.
        check_status("nemo_labels", unsafe {
            ffi::vegart_nemo_labels(
                stage.logits.as_device_ptr().cast(), self.params.as_device_ptr().cast(),
                ids.len() as u32, self.output.as_mut_device_ptr().cast(), stage.stream.raw(),
            )
        })?;
        let data = &mut self.host.as_mut_slice()[..=ids.len()];
        self.output.get(&stage.stream, 0, data)?;
        if data[0] != 0 {
            self.output.clear(0, 4)?;
            return Err(VegaError::Internal("invalid Nano label row".into()));
        }
        Ok(data[1..].iter().copied().map(f32::from_bits).collect())
    }

    pub(super) fn select(
        &mut self,
        stage: &mut Stage,
        requests: &[Option<&crate::GpuRowSampleRequest>],
    ) -> Result<Vec<crate::GpuSampledRow>> {
        // Dense neighbours get an unused unmasked argmax. Their full rows
        // remain available for the CPU sampler.
        let masks: Vec<_> = requests.iter()
            .map(|r| r.and_then(|r| r.grammar_mask.as_deref())).collect();
        self.reduce(&stage.stream, &stage.logits, &mut stage.work, &masks)
    }

    /// Mixed greedy and stochastic windows. No masks or probability
    /// requests here. The original logits stay intact for dense retries.
    pub(super) fn draw(
        &mut self,
        stage: &mut Stage,
        requests: &[Option<&crate::GpuRowSampleRequest>],
    ) -> Result<Vec<u32>> {
        let n = requests.len();
        if !(1..=BATCH).contains(&n) {
            return Err(VegaError::InvalidLayout("invalid Nano draw count".into()));
        }
        let src = &mut self.staging.as_mut_slice()[..7 * n];
        src.fill(0);
        for (i, request) in requests.iter().enumerate() {
            // A dense neighbour gets a harmless unused argmax.
            let Some(r) = request else { continue };
            let (u, min_p) = r.nano_draw.unwrap_or((0.0, 0.0));
            if r.compute_logprob || r.draft.is_some() || r.grammar_mask.is_some()
                || !(0.0..1.0).contains(&u) || !(0.0..=1.0).contains(&min_p)
                || (r.temperature != 0.0 && (r.nano_draw.is_none() || r.top_k > 64
                    || !(0.01..=10.0).contains(&r.temperature) || !(0.0..=1.0).contains(&r.top_p)))
            {
                return Err(VegaError::InvalidRequest("invalid Nano GPU draw".into()));
            }
            src[i] = r.temperature.to_bits();
            src[n + i] = r.top_p.to_bits();
            src[2 * n + i] = if r.top_k == 0 { 64 } else { r.top_k };
            src[3 * n + i] = min_p.to_bits();
            src[4 * n + i] = u32::from(r.top_k == 0);
            src[5 * n + i] = u.to_bits() as u32;
            src[6 * n + i] = (u.to_bits() >> 32) as u32;
        }
        let bytes = n * (64 * 32 + 64 * 128 * 8);
        region(&stage.work, 0, bytes)?;
        region(&stage.logits, 0, n * VOCAB * 4)?;
        self.params.put(&stage.stream, 0, src)?;
        let p = self.params.as_device_ptr().cast::<u32>();
        let base = self.output.as_mut_device_ptr().cast::<u32>();
        let desc = ffi::VegaSampleDesc {
            abi_version: ffi::VEGART_FFI_ABI_VERSION,
            struct_size: std::mem::size_of::<ffi::VegaSampleDesc>() as u32,
            num_rows: n as u32,
            vocab_size: VOCAB as u32,
            logits_stride: VOCAB as u32,
            reserved: 0,
            logits: stage.logits.as_device_ptr().cast(),
            grammar_bitmasks: std::ptr::null(),
            temperatures: p.cast(),
            top_ps: p.wrapping_add(n).cast(),
            top_ks: p.wrapping_add(2 * n),
            philox_seeds: std::ptr::null(),
            logical_positions: std::ptr::null(),
            out_tokens: base.wrapping_add(1),
            out_token_logprobs: std::ptr::null_mut(),
            device_error_mailbox: base,
            draft_tokens: std::ptr::null(),
            draft_q_toks: std::ptr::null(),
            draft_q_probs: std::ptr::null(),
            out_verify_stats: std::ptr::null_mut(),
        };
        // SAFETY: all seven parameter planes, output and scratch are sized
        // above and live until the ordered download completes.
        check_status("nemo_sample", unsafe {
            ffi::vegart_nemo_sample(&desc, p.wrapping_add(3 * n),
                stage.work.as_mut_device_ptr().cast(), bytes, stage.stream.raw())
        })?;
        let data = &mut self.host.as_mut_slice()[..=n];
        self.output.get(&stage.stream, 0, data)?;
        if data[0] != 0 {
            self.output.clear(0, 4)?;
            check_status("nemo_sample_mailbox", data[0] as i32)?;
        }
        Ok(data[1..].to_vec())
    }

    fn reduce(
        &mut self,
        stream: &HipStream,
        logits: &DeviceBuf<u8>,
        work: &mut DeviceBuf<u8>,
        masks: &[Option<&[u32]>],
    ) -> Result<Vec<crate::GpuSampledRow>> {
        let rows = masks.len();
        if stream.stage() != StageId::Stage1 || !(1..=BATCH).contains(&rows) {
            return Err(VegaError::InvalidLayout("invalid Nano greedy sweep".into()));
        }
        // Exactly 64 SamplePartEntry records (32 bytes each) per row select
        // the max-only path in sample.cu. The preceding forward on this same
        // stream has finished using the scratch before the reducer runs.
        let scratch_bytes = rows * 64 * 32;
        logits.assert_stage(StageId::Stage1)?;
        work.assert_stage(StageId::Stage1)?;
        region(logits, 0, rows * VOCAB * 4)?;
        region(work, 0, scratch_bytes)?;
        let grammar_bitmasks = if masks.iter().any(Option::is_some) {
            const WORDS: usize = VOCAB / 32;
            if self.masks.is_none() {
                self.masks = Some((
                    PinnedBuf::alloc_zeroed(BATCH * WORDS)?,
                    DeviceBuf::alloc_uninit(StageId::Stage1, BATCH * WORDS * 4)?,
                ));
            }
            let (host, gpu) = self.masks.as_mut().unwrap();
            let packed = &mut host.as_mut_slice()[..rows * WORDS];
            // Refill every lane, including any unconstrained neighbour. Never
            // reuse bits left over from an earlier sequence or rejected draft.
            for (dst, src) in packed.chunks_exact_mut(WORDS).zip(masks) {
                match src {
                    None => dst.fill(u32::MAX),
                    Some(bits) if bits.len() == WORDS && bits.iter().any(|&v| v != 0) => {
                        dst.copy_from_slice(bits);
                    }
                    Some(_) => return Err(VegaError::Grammar("invalid Nano grammar mask".into())),
                }
            }
            gpu.put(stream, 0, packed)?;
            gpu.as_device_ptr().cast()
        } else {
            std::ptr::null()
        };
        // Temperature zero selects argmax. The ABI also requires non-null
        // pointers for stochastic parameters, unused on these rows.
        let zeros = self.zeros.as_device_ptr();
        let base = self.output.as_mut_device_ptr().cast::<u32>();
        let desc = ffi::VegaSampleDesc {
            abi_version: ffi::VEGART_FFI_ABI_VERSION,
            struct_size: std::mem::size_of::<ffi::VegaSampleDesc>() as u32,
            num_rows: rows as u32,
            vocab_size: VOCAB as u32,
            logits_stride: VOCAB as u32,
            reserved: 0,
            logits: logits.as_device_ptr().cast(),
            grammar_bitmasks,
            temperatures: zeros.cast(),
            top_ps: zeros.cast(),
            top_ks: zeros.cast(),
            philox_seeds: zeros,
            logical_positions: zeros.cast(),
            out_tokens: base.wrapping_add(1),
            out_token_logprobs: std::ptr::null_mut(),
            device_error_mailbox: base,
            draft_tokens: std::ptr::null(),
            draft_q_toks: std::ptr::null(),
            draft_q_probs: std::ptr::null(),
            out_verify_stats: std::ptr::null_mut(),
        };
        // SAFETY: all pointers are owned Stage 1 allocations sized above.
        // The backend lock and stream fence cover the reduction and readback.
        check_status("nemo_greedy", unsafe {
            ffi::vegart_gpu_sample_batch_fast(
                &desc,
                work.as_mut_device_ptr().cast(),
                scratch_bytes,
                stream.raw(),
            )
        })?;
        let data = &mut self.host.as_mut_slice()[..=rows];
        self.output.get(stream, 0, data)?;
        if data[0] != 0 {
            self.output.clear(0, 4)?;
            check_status("nemo_greedy_mailbox", data[0] as i32)?;
        }
        data[1..].iter().map(|&id| {
            if id >= VOCAB as u32 {
                return Err(VegaError::Internal("Nano greedy token out of range".into()));
            }
            Ok(crate::GpuSampledRow {
                token_id: vegart_core::TokenId::new(id),
                logprob: 0.0, // A row requesting logprobs never reaches this path.
                verify_stats: None,
            })
        }).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nano_weight_upload_round_trips_partial_and_full_chunks() -> Result<()> {
        let data: Vec<u8> = (0..(5 << 20) + 71)
            .map(|i| (i * 43 + i / 37 + i / (1 << 20)) as u8)
            .collect();
        for id in [StageId::Stage0, StageId::Stage1] {
            let stream = HipStream::new(id, StreamKind::Compute)?;
            for len in [17, 1 << 20, 2 << 20, data.len()] {
                let buf = upload_weights(&stream, &data[..len])?;
                let mut actual = vec![0_u8; len];
                buf.get(&stream, 0, &mut actual)?;
                assert!(actual == data[..len], "weight mismatch on {id:?} for {len} bytes");
            }
        }
        Ok(())
    }

    fn stage(id: StageId) -> Result<Stage> {
        let buf = |len| DeviceBuf::alloc_uninit(id, len);
        Ok(Stage {
            ring: None, stream: HipStream::new(id, StreamKind::Compute)?,
            graphs: GraphCache::new(), use_graphs: false, profile: 0,
            timer: Timer::new(true), warmup: NanoGraphWarmup::default(),
            weights: buf(0)?, embedding: None, meta: buf(64)?,
            draft_tokens: buf(0)?, images: buf(0)?, state: buf(0)?,
            taps: buf(0)?, link: buf(BATCH * H * 16)?,
            logits: buf(0)?, kv: buf(0)?, work: buf(0)?,
        })
    }

    /// Queue a device copy without waiting for it.
    fn queue_copy(s: &HipStream, dst: *mut u8, src: *const u8, n: usize) -> Result<()> {
        select(s.stage())?;
        check_status("test_copy", unsafe {
            ffi::vegart_memcpy_async(dst.cast(), src.cast(), n, ffi::VEGA_MEMCPY_D2D, s.raw())
        })
    }

    /// Enough queued copies to keep the stage busy during later submissions.
    fn delay(s: &HipStream, scratch: &mut DeviceBuf<u8>) -> Result<()> {
        let half = scratch.len() / 2;
        let base = scratch.as_mut_device_ptr();
        for _ in 0..64 {
            queue_copy(s, unsafe { base.add(half) }, base, half)?;
        }
        Ok(())
    }

    #[test]
    fn nano_meta_ring_keeps_each_table_until_its_readers_finish() -> Result<()> {
        for id in StageId::ALL {
            let mut s = stage(id)?;
            s.set_async_meta(true)?;
            let mut scratch = DeviceBuf::<u8>::alloc_zeroed(id, 128 << 20)?;
            let mut seen = DeviceBuf::<u8>::alloc_zeroed(id, 64 * 7)?;
            for i in 0..7 {
                let b = Batch { rows: 1, table: (0..16).map(|k| i * 1000 + k).collect(), ..Batch::default() };
                s.upload(&b)?;
                delay(&s.stream, &mut scratch)?;
                queue_copy(&s.stream, unsafe { seen.as_mut_device_ptr().add(i as usize * 64) },
                    s.meta.as_device_ptr(), 64)?;
            }
            let mut got = vec![0u32; 16 * 7];
            seen.get(&s.stream, 0, &mut got)?;
            for (i, row) in got.chunks_exact(16).enumerate() {
                assert!(row.iter().enumerate().all(|(k, &v)| v == (i * 1000 + k) as u32),
                    "table {i} on {id:?} was replaced early");
            }
            let large = Batch { table: vec![0; 17], ..Batch::default() };
            assert!(s.upload(&large).is_err());
        }
        Ok(())
    }

    #[test]
    fn nano_link_waits_for_the_previous_stage_one_reader() -> Result<()> {
        let mut a = stage(StageId::Stage0)?;
        let mut z = stage(StageId::Stage1)?;
        a.set_async_meta(true)?;
        z.set_async_meta(true)?;
        let mut link = super::super::link::Link::new()?;
        let n = BATCH * H * 16;
        let mut scratch = DeviceBuf::<u8>::alloc_zeroed(StageId::Stage1, 128 << 20)?;
        let mut seen = DeviceBuf::<u8>::alloc_zeroed(StageId::Stage1, n * 5)?;
        for i in 0..5 {
            a.link.put(&a.stream, 0, &vec![i as u8 + 1; n])?;
            let b = Batch { rows: BATCH, table: vec![i as u32], ..Batch::default() };
            link.transfer(&mut a, &mut z, &b)?;
            // A slow target pass reads the handoff only after a delay.
            delay(&z.stream, &mut scratch)?;
            queue_copy(&z.stream, unsafe { seen.as_mut_device_ptr().add(i * n) }, z.link.as_device_ptr(), n)?;
        }
        let mut got = vec![0u8; n * 5];
        seen.get(&z.stream, 0, &mut got)?;
        for (i, block) in got.chunks_exact(n).enumerate() {
            assert!(block.iter().all(|&v| v == i as u8 + 1), "handoff {i} was overwritten early");
        }
        Ok(())
    }

    #[test]
    fn nano_link_wraps_both_slots_without_byte_changes() -> Result<()> {
        let mut a = stage(StageId::Stage0)?;
        let mut z = stage(StageId::Stage1)?;
        let mut link = super::super::link::Link::new()?;
        let mut total = 0;
        for (i, rows) in [1, BATCH, 3, 5, BATCH - 1, 1].into_iter().enumerate() {
            let b = Batch { rows, table: vec![i as u32], ..Batch::default() };
            let n = rows * H * 16;
            let source: Vec<u8> = (0..n).map(|k| (k * 17 + i * 31 + k / 257) as u8).collect();
            let mut result = vec![0u8; n];
            a.link.put(&a.stream, 0, &source)?;
            link.transfer(&mut a, &mut z, &b)?;
            z.link.get(&z.stream, 0, &mut result)?;
            assert!(result == source, "corruption on transfer {i}");
            total += n as u64;
        }
        assert_eq!(a.timer.snapshot().link_bytes, total);
        assert_eq!(z.timer.snapshot().link_bytes, total);
        assert!(link.transfer(&mut a, &mut z, &Batch::default()).is_err());
        Ok(())
    }

    /// Times the checkpoint copies of one 16 MiB stage state and of 64-token
    /// KV blocks. Run alone: `--ignored --nocapture transfer_costs`.
    #[test]
    #[ignore = "measurement"]
    fn transfer_costs() -> Result<()> {
        for id in [StageId::Stage0, StageId::Stage1] {
            let s = HipStream::new(id, StreamKind::Compute)?;
            let block = STRIDE[id.index()] * 64;
            let n = STATE[id.index()];
            let mut dev = DeviceBuf::<u8>::alloc_zeroed(id, n.max(32 * block))?;
            let mut pinned = PinnedBuf::<u8>::alloc_zeroed(n.max(32 * block))?;
            let mut kept = vec![1u8; n];
            let data = vec![1u8; n];
            let report = |name: &str, run: &mut dyn FnMut() -> Result<()>| -> Result<()> {
                let mut us = Vec::new();
                for _ in 0..25 {
                    let started = std::time::Instant::now();
                    run()?;
                    us.push(started.elapsed().as_micros());
                }
                us.sort_unstable();
                println!("COST stage={} {name} median_us={} min_us={}", id.index(), us[12], us[0]);
                Ok(())
            };
            report("state_get_fresh", &mut || {
                let mut out = vec![0u8; n];
                dev.get(&s, 0, &mut out)
            })?;
            report("state_get_kept", &mut || dev.get(&s, 0, &mut kept))?;
            report("state_get_pinned", &mut || dev.get(&s, 0, &mut pinned.as_mut_slice()[..n]))?;
            report("state_get_pinned_copy", &mut || {
                dev.get(&s, 0, &mut pinned.as_mut_slice()[..n])?;
                std::hint::black_box(pinned.as_slice()[..n].to_vec());
                Ok(())
            })?;
            for count in [1, 16, 32] {
                report(&format!("blocks_get_{count}"), &mut || {
                    for i in 0..count {
                        let mut out = vec![0u8; block];
                        dev.get(&s, i * block, &mut out)?;
                        std::hint::black_box(&out);
                    }
                    Ok(())
                })?;
                report(&format!("blocks_get_pinned_{count}"), &mut || {
                    dev.get(&s, 0, &mut pinned.as_mut_slice()[..count * block])?;
                    let out: Vec<Vec<u8>> =
                        pinned.as_slice()[..count * block].chunks_exact(block).map(<[u8]>::to_vec).collect();
                    std::hint::black_box(out);
                    Ok(())
                })?;
            }
            report("state_put", &mut || dev.put(&s, 0, &data))?;
            report("state_copy_d2d", &mut || dev.copy(&s, 0, n / 2, n / 4))?;
        }
        Ok(())
    }

    #[test]
    fn nano_greedy_gpu_ties_non_finite_and_recovery() -> Result<()> {
        let id = StageId::Stage1;
        let s = HipStream::new(id, StreamKind::Compute)?;
        let mut sampler = Greedy::new()?;
        let mut logits = DeviceBuf::<u8>::alloc_uninit(id, 4 * VOCAB * 4)?;
        let mut work = DeviceBuf::<u8>::alloc_uninit(id, 4 * 64 * 32)?;
        let mut values = vec![-5.0_f32; 4 * VOCAB];
        for (r, pos) in [17, 0, VOCAB - 1, 42].into_iter().enumerate() {
            values[r * VOCAB + pos] = -0.0;
        }
        values[VOCAB - 2] = 0.0;
        values[VOCAB + 1024] = 0.0;
        values[3 * VOCAB + 43] = 0.0;
        logits.put(&s, 0, &values)?;
        let got = sampler.reduce(&s, &logits, &mut work, &[None; 4])?;
        for (token, row) in got.iter().zip(values.chunks_exact(VOCAB)) {
            assert_eq!(token.token_id, vegart_core::sampling::argmax_deterministic(row)?);
        }
        assert_eq!(got.len(), 4);
        let mut mask = vec![0u32; VOCAB / 32];
        assert!(sampler.reduce(&s, &logits, &mut work, &[Some(&mask)]).is_err());
        assert!(sampler.reduce(&s, &logits, &mut work, &[Some(&mask[..1])]).is_err());
        mask[0] = 1 << 8;
        mask[VOCAB / 32 - 1] = 1 << 31;
        let masked = sampler.reduce(&s, &logits, &mut work,
            &[Some(&mask), None, Some(&mask), None])?;
        assert_eq!(masked[0].token_id.as_usize(), 8);
        assert_eq!(masked[1], got[1]);
        assert_eq!(masked[2].token_id.as_usize(), VOCAB - 1);
        assert_eq!(masked[3], got[3]);
        let swapped = sampler.reduce(&s, &logits, &mut work, &[None, Some(&mask)])?;
        assert_eq!(swapped[0], got[0]);
        assert_eq!(swapped[1].token_id.as_usize(), 8);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            logits.put(&s, 4 * 128, &[bad])?;
            assert!(matches!(sampler.reduce(&s, &logits, &mut work, &[None; 1]),
                Err(VegaError::Ffi { code: ffi::VEGA_ERR_NAN_DETECTED, .. })));
        }
        logits.put(&s, 4 * 128, &[-5.0f32])?;
        assert_eq!(sampler.reduce(&s, &logits, &mut work, &[None; 1])?[0], got[0]);
        assert!(sampler.reduce(&s, &logits, &mut work, &[None; 5]).is_err());
        Ok(())
    }
}
