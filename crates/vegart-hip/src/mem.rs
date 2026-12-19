#[cfg(not(feature = "hip"))]
use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::marker::PhantomData;
use std::ptr::NonNull;

use vegart_core::{Result, StageId, VegaError};

mod sealed {
    pub trait Sealed {}
}

/// Sealed marker trait for plain-old-data types for which any all-zero bit pattern is a valid,
/// fully initialized value and which have no interior references or invalid bit patterns.
///
/// Restricting `DeviceBuf<T>` and `PinnedBuf<T>` to `PodZeroable` guarantees that zero-initialized
/// DMA allocations can never expose invalid Rust values (e.g., `NonZeroU8` or `&T`) to safe code.
///
/// # Safety
/// Every all-zero byte representation of `Self` must be a valid initialized value of `Self`,
/// and `Self` must not contain uninitialized padding bytes when read as raw DMA bytes.
pub unsafe trait PodZeroable: sealed::Sealed + Copy + Default + 'static {}

macro_rules! impl_pod_zeroable {
    ($($t:ty),* $(,)?) => {
        $(
            impl sealed::Sealed for $t {}
            // SAFETY: Primitive numeric type where all-zero bits are valid and padding-free.
            unsafe impl PodZeroable for $t {}
        )*
    };
}

impl_pod_zeroable!(u8, i8, u16, i16, u32, i32, u64, i64, f32, f64);

/// Stage-tagged GPU device buffer RAII wrapper.
///
/// Tagging every allocation with `StageId` prevents passing a Stage 0 device pointer into a
/// Stage 1 launch (fixed `PP=2`, no P2P). Under default (non-`hip`) builds, backed by host memory.
#[derive(Debug)]
pub struct DeviceBuf<T: PodZeroable> {
    stage: StageId,
    len: usize,
    #[cfg(feature = "hip")]
    ptr: NonNull<T>,
    #[cfg(not(feature = "hip"))]
    backing: Vec<T>,
    _marker: PhantomData<T>,
}

// SAFETY: Device allocations are owned exclusively by `DeviceBuf<T>` (no interior mutability).
unsafe impl<T: PodZeroable + Send> Send for DeviceBuf<T> {}
unsafe impl<T: PodZeroable + Sync> Sync for DeviceBuf<T> {}

impl<T: PodZeroable> DeviceBuf<T> {
    /// Allocate an uninitialized device buffer on `stage` (use when immediately overwritten by H2D weight upload).
    pub fn alloc_uninit(stage: StageId, len: usize) -> Result<Self> {
        #[cfg(feature = "hip")]
        {
            use crate::ffi::{check_status, vegart_free, vegart_malloc};
            let bytes = len
                .checked_mul(std::mem::size_of::<T>())
                .ok_or_else(|| VegaError::InvalidLayout("DeviceBuf size overflow".into()))?;
            let alloc_bytes = bytes.max(std::mem::align_of::<T>());
            let mut raw: *mut std::ffi::c_void = std::ptr::null_mut();
            // SAFETY: FFI allocates `alloc_bytes` on `stage.device_ordinal()`.
            let rc = unsafe { vegart_malloc(stage.device_ordinal(), alloc_bytes, &mut raw) };
            check_status("vegart_malloc", rc)?;
            let ptr = NonNull::new(raw.cast::<T>()).ok_or(VegaError::Ffi {
                op: "vegart_malloc",
                code: -1,
            })?;
            if !(ptr.as_ptr() as usize).is_multiple_of(std::mem::align_of::<T>()) {
                // SAFETY: Free misaligned pointer before returning error.
                unsafe {
                    let _ = vegart_free(stage.device_ordinal(), raw);
                }
                return Err(VegaError::InvalidLayout(
                    "vegart_malloc returned misaligned device pointer".into(),
                ));
            }
            Ok(Self {
                stage,
                len,
                ptr,
                _marker: PhantomData,
            })
        }
        #[cfg(not(feature = "hip"))]
        {
            Self::alloc_zeroed(stage, len)
        }
    }

    /// Allocate a zero-initialized device buffer on `stage` holding `len` elements of `T`.
    pub fn alloc_zeroed(stage: StageId, len: usize) -> Result<Self> {
        #[cfg(feature = "hip")]
        {
            use crate::ffi::{check_status, vegart_free, vegart_malloc, vegart_memset_zero};
            let bytes = len
                .checked_mul(std::mem::size_of::<T>())
                .ok_or_else(|| VegaError::InvalidLayout("DeviceBuf size overflow".into()))?;
            let alloc_bytes = bytes.max(std::mem::align_of::<T>());
            let mut raw: *mut std::ffi::c_void = std::ptr::null_mut();
            // SAFETY: FFI allocates `alloc_bytes` on `stage.device_ordinal()`.
            let rc = unsafe { vegart_malloc(stage.device_ordinal(), alloc_bytes, &mut raw) };
            check_status("vegart_malloc", rc)?;
            let ptr = NonNull::new(raw.cast::<T>()).ok_or(VegaError::Ffi {
                op: "vegart_malloc",
                code: -1,
            })?;
            if !(ptr.as_ptr() as usize).is_multiple_of(std::mem::align_of::<T>()) {
                // SAFETY: Free misaligned pointer before returning error.
                unsafe {
                    let _ = vegart_free(stage.device_ordinal(), raw);
                }
                return Err(VegaError::InvalidLayout(
                    "vegart_malloc returned misaligned device pointer".into(),
                ));
            }
            // SAFETY: Zero-initialize the freshly allocated device region.
            let zrc = unsafe { vegart_memset_zero(stage.device_ordinal(), raw, alloc_bytes) };
            if let Err(e) = check_status("vegart_memset_zero", zrc) {
                // SAFETY: Free device memory if zeroing fails.
                unsafe {
                    let _ = vegart_free(stage.device_ordinal(), raw);
                }
                return Err(e);
            }
            Ok(Self {
                stage,
                len,
                ptr,
                _marker: PhantomData,
            })
        }
        #[cfg(not(feature = "hip"))]
        {
            Ok(Self {
                stage,
                len,
                backing: vec![T::default(); len],
                _marker: PhantomData,
            })
        }
    }

    #[inline]
    pub const fn stage(&self) -> StageId {
        self.stage
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub const fn byte_len(&self) -> usize {
        self.len * std::mem::size_of::<T>()
    }

    /// Assert that this buffer lives on `expected` stage (prevents accidental cross-GPU deref).
    pub fn assert_stage(&self, expected: StageId) -> Result<()> {
        if self.stage != expected {
            return Err(VegaError::InvalidLayout(format!(
                "stage mismatch: buffer lives on {}, expected {expected}",
                self.stage
            )));
        }
        Ok(())
    }

    #[cfg(not(feature = "hip"))]
    pub fn mock_as_slice(&self) -> &[T] {
        &self.backing
    }

    #[cfg(not(feature = "hip"))]
    pub fn mock_as_mut_slice(&mut self) -> &mut [T] {
        &mut self.backing
    }

    #[cfg(feature = "hip")]
    pub fn as_device_ptr(&self) -> *const T {
        self.ptr.as_ptr()
    }

    #[cfg(feature = "hip")]
    pub fn as_mut_device_ptr(&mut self) -> *mut T {
        self.ptr.as_ptr()
    }
}

impl<T: PodZeroable> Drop for DeviceBuf<T> {
    fn drop(&mut self) {
        #[cfg(feature = "hip")]
        {
            // SAFETY: `self.ptr` was allocated by `vegart_malloc` on `self.stage`.
            let _ = unsafe {
                crate::ffi::vegart_free(self.stage.device_ordinal(), self.ptr.as_ptr().cast())
            };
        }
    }
}

/// 64-byte aligned pinned host RAM buffer restricted to `PodZeroable` types (used for `StageLink`,
/// PLE staging, L2 HiCache, and async GDN/KV DMA snapshots).
///
/// Backed by `hipHostMalloc` under `--features hip` and 64-byte aligned host memory in default builds.
#[derive(Debug)]
pub struct PinnedBuf<T: PodZeroable> {
    ptr: NonNull<T>,
    len: usize,
    #[cfg(not(feature = "hip"))]
    layout: Layout,
    _marker: PhantomData<T>,
}

// SAFETY: `PinnedBuf<T>` owns its allocation exclusively.
unsafe impl<T: PodZeroable + Send> Send for PinnedBuf<T> {}
unsafe impl<T: PodZeroable + Sync> Sync for PinnedBuf<T> {}

impl<T: PodZeroable> PinnedBuf<T> {
    /// Allocate a zero-initialized 64-byte-aligned pinned host buffer for `len` elements of `T`.
    pub fn alloc_zeroed(len: usize) -> Result<Self> {
        let elem_size = std::mem::size_of::<T>();
        let byte_len = len
            .checked_mul(elem_size)
            .ok_or_else(|| VegaError::InvalidLayout("PinnedBuf byte length overflow".into()))?;
        let align = std::mem::align_of::<T>().max(64);
        let alloc_bytes = byte_len.max(align);
        #[cfg(not(feature = "hip"))]
        let layout = Layout::from_size_align(alloc_bytes, align)
            .map_err(|e| VegaError::InvalidLayout(format!("PinnedBuf layout error: {e}")))?;

        #[cfg(feature = "hip")]
        let ptr = {
            use crate::ffi::{check_status, vegart_host_free_pinned, vegart_host_malloc_pinned};
            let mut raw: *mut std::ffi::c_void = std::ptr::null_mut();
            // SAFETY: Allocates pinned host memory of `alloc_bytes`.
            let rc = unsafe { vegart_host_malloc_pinned(alloc_bytes, &mut raw) };
            check_status("vegart_host_malloc_pinned", rc)?;
            let non_null = NonNull::new(raw.cast::<T>()).ok_or(VegaError::Ffi {
                op: "vegart_host_malloc_pinned",
                code: -1,
            })?;
            if !(non_null.as_ptr() as usize).is_multiple_of(align) {
                // SAFETY: Free misaligned pinned allocation before returning error.
                unsafe {
                    let _ = vegart_host_free_pinned(raw);
                }
                return Err(VegaError::InvalidLayout(format!(
                    "vegart_host_malloc_pinned returned pointer not aligned to {align} bytes"
                )));
            }
            // SAFETY: `non_null` is non-null, properly aligned, and valid for `alloc_bytes` bytes;
            // `T: PodZeroable` ensures all-zero bytes represent valid initialized `T` values.
            unsafe { std::ptr::write_bytes(non_null.as_ptr().cast::<u8>(), 0, alloc_bytes) };
            non_null
        };

        #[cfg(not(feature = "hip"))]
        let ptr = {
            // SAFETY: `layout` has non-zero size and valid power-of-two alignment >= align_of::<T>();
            // `T: PodZeroable` ensures all-zero bytes represent valid initialized `T` values.
            let raw = unsafe { alloc_zeroed(layout) };
            NonNull::new(raw.cast::<T>()).ok_or_else(|| {
                VegaError::CapacityExhausted(format!(
                    "failed to allocate {alloc_bytes} B pinned host buffer"
                ))
            })?
        };

        Ok(Self {
            ptr,
            len,
            #[cfg(not(feature = "hip"))]
            layout,
            _marker: PhantomData,
        })
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub const fn byte_len(&self) -> usize {
        self.len * std::mem::size_of::<T>()
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        // SAFETY: `ptr` is valid, aligned, zero-initialized for `len` `PodZeroable` elements, and owned by `&self`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: `ptr` is valid, aligned, initialized for `len` `PodZeroable` elements, and exclusively owned by `&mut self`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr.as_ptr()
    }
}

#[cfg(any(test, feature = "hip"))]
impl PinnedBuf<u8> {
    /// Fill the next pinned buffer while the stream consumes the previous one.
    /// The transfer owns both endpoints until its completion event fires.
    pub(crate) fn stage_chunks<T>(
        stream: &crate::HipStream,
        src: &[u8],
        capacity: usize,
        mut target: T,
        mut send: impl FnMut(&T, usize, &[u8]) -> Result<()>,
    ) -> Result<T> {
        if capacity == 0 {
            return Err(VegaError::InvalidLayout("empty staging buffer".into()));
        }
        let mut chunks = src.chunks(capacity);
        let Some(first) = chunks.next() else {
            return Ok(target);
        };
        let mut current = Self::alloc_zeroed(first.len())?;
        let mut spare = Self::alloc_zeroed(first.len())?;
        current.as_mut_slice().copy_from_slice(first);
        let mut offset = 0;
        let mut len = first.len();
        loop {
            let flight = crate::InFlightTransfer::submit_on_stream(
                (target, current),
                stream,
                |(dst, buf), _| send(dst, offset, &buf.as_slice()[..len]),
            )?;
            let Some(next) = chunks.next() else {
                return Ok(flight.wait()?.0);
            };
            spare.as_mut_slice()[..next.len()].copy_from_slice(next);
            offset += len;
            len = next.len();
            current = spare;
            (target, spare) = flight.wait()?;
        }
    }
}

impl<T: PodZeroable> Drop for PinnedBuf<T> {
    fn drop(&mut self) {
        #[cfg(feature = "hip")]
        {
            // SAFETY: Matches `vegart_host_malloc_pinned`.
            let _ = unsafe { crate::ffi::vegart_host_free_pinned(self.ptr.as_ptr().cast()) };
        }
        #[cfg(not(feature = "hip"))]
        {
            // SAFETY: Matches `alloc_zeroed(self.layout)`.
            unsafe { dealloc(self.ptr.as_ptr().cast::<u8>(), self.layout) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pinned_buf_is_64_byte_aligned_and_writable() {
        let mut buf: PinnedBuf<u8> = PinnedBuf::alloc_zeroed(4096).unwrap();
        assert!((buf.as_ptr() as usize).is_multiple_of(64));
        assert!(buf.as_slice().iter().all(|&b| b == 0));
        buf.as_mut_slice()[0] = 0xAB;
        buf.as_mut_slice()[4095] = 0xCD;
        assert_eq!(buf.as_slice()[0], 0xAB);
        assert_eq!(buf.as_slice()[4095], 0xCD);
    }

    #[test]
    fn staging_alternates_pinned_buffers_without_sending_stale_bytes() {
        let stream = crate::HipStream::new(StageId::Stage0, crate::StreamKind::Compute).unwrap();
        for len in [0, 1, 4, 8, 11, 16, 21, 2] {
            let src: Vec<u8> = (0..len).collect();
            let mut out = Vec::new();
            let mut buffers = [None; 2];
            let result = PinnedBuf::stage_chunks(&stream, &src, 4, len, |target, offset, bytes| {
                assert_eq!(*target, len);
                assert_eq!(offset, out.len());
                let slot = offset / 4 % 2;
                assert_ne!(buffers[1 - slot], Some(bytes.as_ptr()));
                assert_eq!(*buffers[slot].get_or_insert(bytes.as_ptr()), bytes.as_ptr());
                assert_eq!(bytes.len(), (src.len() - offset).min(4));
                out.extend_from_slice(bytes);
                Ok(())
            })
            .unwrap();
            assert_eq!(result, len);
            assert_eq!(out, src);
        }
    }

    #[test]
    fn staging_stops_on_transfer_failure_or_invalid_capacity() {
        let stream = crate::HipStream::new(StageId::Stage0, crate::StreamKind::Compute).unwrap();
        let mut offsets = Vec::new();
        let result = PinnedBuf::stage_chunks(&stream, &[0; 12], 4, (), |_, off, _| {
            offsets.push(off);
            if off == 4 {
                return Err(VegaError::Internal("transfer failed".into()));
            }
            Ok(())
        });
        assert!(matches!(result, Err(VegaError::Internal(_))));
        assert_eq!(offsets, [0, 4]);
        assert!(PinnedBuf::stage_chunks(&stream, &[0], 0, (), |_, _, _| unreachable!()).is_err());
    }

    #[test]
    fn device_buf_enforces_stage_tag() {
        let buf: DeviceBuf<f32> = DeviceBuf::alloc_zeroed(StageId::Stage0, 128).unwrap();
        assert!(buf.assert_stage(StageId::Stage0).is_ok());
        assert!(buf.assert_stage(StageId::Stage1).is_err());
    }
}
