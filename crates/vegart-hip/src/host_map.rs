use std::fs::File;
use std::path::Path;

use memmap2::Mmap;
use vegart_core::Result;

#[derive(Debug)]
enum MappingBacking {
    /// Owned heap snapshot (100% sound for ordinary files even if another process edits/truncates the path).
    Owned(Vec<u8>),
    /// Zero-copy read-only OS memory mapping (for multi-GB immutable GGUF / PLE model artifacts).
    Mmap {
        mmap: Mmap,
        _file: File,
        locked: bool,
        warmed: bool,
    },
}

/// Safe read-only byte view over a model artifact file, supporting both fully sound owned
/// snapshots (`open_snapshot`) and zero-copy OS memory mapping (`open_mmap_unchecked`).
///
/// Confined to `vegart-hip` so `vegart-core`, `vegart-cache`, `vegart-runtime`, and
/// `vegart-server` all stay strictly `#![forbid(unsafe_code)]`.
#[derive(Debug)]
pub struct HostFileMap {
    backing: MappingBacking,
    /// Leave pages in the OS page cache after reads instead of evicting them.
    retain_page_cache: bool,
}

impl HostFileMap {
    /// Fully safe constructor reading an immutable owned copy of `path` into host memory.
    ///
    /// Prefer this for tests, DFlash2 packs, configs, and headers where another process might
    /// concurrently modify or truncate the path.
    pub fn open_snapshot(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        Ok(Self {
            backing: MappingBacking::Owned(bytes),
            retain_page_cache: false,
        })
    }

    /// Zero-copy memory-map an existing immutable model/PLE artifact (with optional Linux `mlock`).
    ///
    /// # Safety
    /// Follows [`memmap2::Mmap::map`] soundness requirements: the caller/operator must guarantee
    /// that the underlying file is **not modified or truncated** by any process while this
    /// `HostFileMap` remains alive.
    pub unsafe fn open_mmap_unchecked(path: &Path, lock_in_ram: bool) -> Result<Self> {
        let file = File::open(path)?;
        // SAFETY: Caller upholds file immutability contract for the lifetime of `HostFileMap`.
        let mmap = unsafe { Mmap::map(&file)? };
        let locked = if lock_in_ram {
            lock_region(&mmap)
        } else {
            false
        };
        Ok(Self {
            backing: MappingBacking::Mmap {
                mmap,
                _file: file,
                locked,
                warmed: locked,
            },
            retain_page_cache: false,
        })
    }

    /// Zero-copy memory-map an immutable artifact and aggressively pre-fault all 4 KiB pages into
    /// host RAM across multiple threads (`MADV_WILLNEED` + parallel touch + optional best-effort
    /// `mlock`), eliminating decode-time NVMe page faults.
    ///
    /// # Safety
    /// Same file-immutability contract as [`Self::open_mmap_unchecked`].
    pub unsafe fn open_mmap_ram_warm(path: &Path, try_mlock: bool) -> Result<Self> {
        let file = File::open(path)?;
        // SAFETY: Caller upholds file immutability contract for the lifetime of `HostFileMap`.
        let mmap = unsafe { Mmap::map(&file)? };
        let t0 = std::time::Instant::now();
        advise_sequential_mmap(&mmap);
        prefault_parallel(&mmap);
        let locked = if try_mlock {
            lock_region(&mmap)
        } else {
            false
        };
        tracing::info!(
            path = %path.display(),
            mib = mmap.len() >> 20,
            locked,
            elapsed_ms = t0.elapsed().as_millis() as u64,
            "warmed memory-mapped artifact into host RAM"
        );
        Ok(Self {
            backing: MappingBacking::Mmap {
                mmap,
                _file: file,
                locked,
                warmed: true,
            },
            retain_page_cache: false,
        })
    }

    /// Keep this mapping's pages in the OS page cache: `read_range_into`, `drop_page_cache` and
    /// `drop_range_cache` stop evicting them, so the next process start re-reads the file from
    /// RAM instead of disk. The kernel still reclaims these clean pages under memory pressure.
    pub fn with_retained_page_cache(mut self, retain: bool) -> Self {
        self.retain_page_cache = retain;
        self
    }

    /// Whether this mapping leaves its pages in the OS page cache (see [`Self::with_retained_page_cache`]).
    pub fn retains_page_cache(&self) -> bool {
        self.retain_page_cache
    }

    /// Advise the OS kernel to aggressively stream sequential readahead on this mapping.
    pub fn advise_sequential(&self) {
        if let MappingBacking::Mmap { mmap, .. } = &self.backing {
            advise_sequential_mmap(mmap);
        }
    }

    /// Advise the OS to release page-cache pages backing this mapping (e.g., for shard 1 GGUF
    /// right after GPU weight upload finishes so PLE shard 2 never gets evicted from RAM).
    pub fn drop_page_cache(&self) {
        if self.retain_page_cache {
            return;
        }
        if let MappingBacking::Mmap {
            mmap,
            _file,
            locked: false,
            ..
        } = &self.backing
        {
            drop_region_cache(mmap, _file);
        }
    }

    /// Advise the OS to release page-cache pages for a specific `[start .. start + len)` byte range
    /// of this mapping (used layer-by-layer during GGUF weight upload so 52 GiB never fills RAM).
    pub fn drop_range_cache(&self, start: usize, len: usize) {
        if self.retain_page_cache {
            return;
        }
        if let MappingBacking::Mmap {
            mmap,
            _file,
            locked: false,
            ..
        } = &self.backing
        {
            drop_subrange_cache(mmap, _file, start, len);
        }
    }

    /// Read `[offset .. offset + dst.len())` directly into `dst` using sequential `pread` on Linux
    /// (bypassing millions of 4 KiB `mmap` page faults during 52 GiB GGUF startup load) and
    /// immediately advise `POSIX_FADV_DONTNEED` so shard-1 weights never evict warm PLE RAM!
    pub fn read_range_into(&self, offset: usize, dst: &mut [u8]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        match &self.backing {
            MappingBacking::Owned(v) => {
                let end = offset.checked_add(dst.len()).ok_or_else(|| {
                    vegart_core::VegaError::InvalidLayout("read_range_into offset overflow".into())
                })?;
                if end > v.len() {
                    return Err(vegart_core::VegaError::InvalidLayout(format!(
                        "read_range_into [{offset}..{end}) out of bounds ({})",
                        v.len()
                    )));
                }
                dst.copy_from_slice(&v[offset..end]);
                Ok(())
            }
            MappingBacking::Mmap {
                mmap,
                _file,
                locked,
                ..
            } => {
                let end = offset.checked_add(dst.len()).ok_or_else(|| {
                    vegart_core::VegaError::InvalidLayout("read_range_into offset overflow".into())
                })?;
                if end > mmap.len() {
                    return Err(vegart_core::VegaError::InvalidLayout(format!(
                        "read_range_into [{offset}..{end}) out of bounds ({})",
                        mmap.len()
                    )));
                }
                read_file_range_and_drop(_file, mmap, offset, dst, !*locked && !self.retain_page_cache)
            }
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        match &self.backing {
            MappingBacking::Owned(v) => v.as_slice(),
            MappingBacking::Mmap { mmap, .. } => mmap,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.as_slice().is_empty()
    }

    #[inline]
    pub fn is_locked_in_ram(&self) -> bool {
        matches!(self.backing, MappingBacking::Mmap { locked: true, .. })
    }

    #[inline]
    pub fn is_warmed_in_ram(&self) -> bool {
        matches!(
            self.backing,
            MappingBacking::Owned(_) | MappingBacking::Mmap { warmed: true, .. }
        )
    }
}

impl Drop for HostFileMap {
    fn drop(&mut self) {
        if let MappingBacking::Mmap {
            mmap, locked: true, ..
        } = &self.backing
        {
            unlock_region(mmap);
        }
    }
}

fn prefault_parallel(mmap: &Mmap) {
    let slice: &[u8] = mmap;
    if slice.is_empty() {
        return;
    }
    const PAGE_SIZE: usize = 4096;
    let threads = std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 8))
        .unwrap_or(4);
    let chunk_bytes = slice.len().div_ceil(threads).max(PAGE_SIZE);
    std::thread::scope(|s| {
        for chunk in slice.chunks(chunk_bytes) {
            s.spawn(move || {
                let mut acc = 0u8;
                let mut off = 0usize;
                while off < chunk.len() {
                    acc = acc.wrapping_add(chunk[off]);
                    off += PAGE_SIZE;
                }
                std::hint::black_box(acc);
            });
        }
    });
}

#[cfg(target_os = "linux")]
fn advise_sequential_mmap(mmap: &Mmap) {
    if !mmap.is_empty() {
        // SAFETY: `mmap.as_ptr()` and `mmap.len()` describe a valid read-only mapped region.
        unsafe {
            let _ = libc::madvise(
                mmap.as_ptr() as *mut libc::c_void,
                mmap.len(),
                libc::MADV_SEQUENTIAL,
            );
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn advise_sequential_mmap(_mmap: &Mmap) {}

#[cfg(target_os = "linux")]
fn drop_region_cache(mmap: &Mmap, file: &File) {
    use std::os::fd::AsRawFd;
    if !mmap.is_empty() {
        // SAFETY: Read-only file mapping; `MADV_DONTNEED` + `POSIX_FADV_DONTNEED` safely release clean OS page cache.
        unsafe {
            let _ = libc::madvise(mmap.as_ptr() as *mut libc::c_void, mmap.len(), libc::MADV_DONTNEED);
            let _ = libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn drop_region_cache(_mmap: &Mmap, _file: &File) {}

#[cfg(target_os = "linux")]
fn drop_subrange_cache(mmap: &Mmap, file: &File, start: usize, len: usize) {
    use std::os::fd::AsRawFd;
    const PAGE: usize = 4096;
    let end = start.saturating_add(len).min(mmap.len());
    let aligned_start = start.next_multiple_of(PAGE);
    let aligned_end = end & !(PAGE - 1);
    if aligned_end <= aligned_start {
        return;
    }
    let aligned_len = aligned_end - aligned_start;
    // SAFETY: `[aligned_start .. aligned_end)` is strictly within `mmap` and 4 KiB page-aligned.
    unsafe {
        let ptr = mmap.as_ptr().add(aligned_start) as *mut libc::c_void;
        let _ = libc::madvise(ptr, aligned_len, libc::MADV_DONTNEED);
        let _ = libc::posix_fadvise(
            file.as_raw_fd(),
            aligned_start as libc::off_t,
            aligned_len as libc::off_t,
            libc::POSIX_FADV_DONTNEED,
        );
    }
}

#[cfg(not(target_os = "linux"))]
fn drop_subrange_cache(_mmap: &Mmap, _file: &File, _start: usize, _len: usize) {}

#[cfg(target_os = "linux")]
fn read_file_range_and_drop(
    file: &File,
    _mmap: &Mmap,
    offset: usize,
    dst: &mut [u8],
    drop_cache: bool,
) -> Result<()> {
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::FileExt;
    file.read_exact_at(dst, offset as u64)?;
    if drop_cache {
        const PAGE: usize = 4096;
        let aligned_start = offset.next_multiple_of(PAGE);
        let aligned_end = offset.saturating_add(dst.len()) & !(PAGE - 1);
        if aligned_end > aligned_start {
            // SAFETY: Releases clean read-only file page cache for the completed sequential range.
            unsafe {
                let _ = libc::posix_fadvise(
                    file.as_raw_fd(),
                    aligned_start as libc::off_t,
                    (aligned_end - aligned_start) as libc::off_t,
                    libc::POSIX_FADV_DONTNEED,
                );
            }
        }
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn read_file_range_and_drop(
    _file: &File,
    mmap: &Mmap,
    offset: usize,
    dst: &mut [u8],
    _drop_cache: bool,
) -> Result<()> {
    dst.copy_from_slice(&mmap[offset..offset + dst.len()]);
    Ok(())
}

#[cfg(target_os = "linux")]
fn lock_region(mmap: &Mmap) -> bool {
    if mmap.is_empty() {
        return false;
    }
    // SAFETY: `mmap.as_ptr()` and `mmap.len()` describe a valid mapped region.
    let rc = unsafe { libc::mlock(mmap.as_ptr().cast(), mmap.len()) };
    if rc != 0 {
        tracing::warn!(
            len = mmap.len(),
            "mlock failed (check RLIMIT_MEMLOCK); continuing with demand-paged mmap"
        );
        false
    } else {
        true
    }
}

#[cfg(target_os = "linux")]
fn unlock_region(mmap: &Mmap) {
    if !mmap.is_empty() {
        // SAFETY: Matches successful `mlock` on the same region.
        let _ = unsafe { libc::munlock(mmap.as_ptr().cast(), mmap.len()) };
    }
}

#[cfg(not(target_os = "linux"))]
fn lock_region(mmap: &Mmap) -> bool {
    if !mmap.is_empty() {
        tracing::debug!(
            len = mmap.len(),
            "mlock skipped on non-Linux host; using standard mmap"
        );
    }
    false
}

#[cfg(not(target_os = "linux"))]
fn unlock_region(_mmap: &Mmap) {}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::*;

    #[test]
    fn host_file_map_snapshot_and_mmap_read_exact_bytes() {
        let mut tmp = tempfile::NamedTempFile::new().unwrap();
        let payload = b"VegaRT zero-copy mmap payload";
        tmp.write_all(payload).unwrap();
        tmp.flush().unwrap();

        let snap = HostFileMap::open_snapshot(tmp.path()).unwrap();
        assert_eq!(snap.as_slice(), payload);

        // SAFETY: Temporary file is private to this test and immutable while mapped.
        let map = unsafe { HostFileMap::open_mmap_unchecked(tmp.path(), false).unwrap() };
        assert_eq!(map.as_slice(), payload);
        assert_eq!(map.len(), payload.len());
        map.drop_page_cache();

        // SAFETY: Temporary file is private to this test and immutable while mapped.
        let warm = unsafe { HostFileMap::open_mmap_ram_warm(tmp.path(), false).unwrap() };
        assert_eq!(warm.as_slice(), payload);
        assert!(warm.is_warmed_in_ram());
    }
}
