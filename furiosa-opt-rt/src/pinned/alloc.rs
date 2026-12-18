//! DMA-BUF allocation for [`super::Pinned`].
//!
//! Tries `/dev/udmabuf` HugeTLB (1 GiB, then 2 MiB), `/dev/dma_heap/system`, and finally
//! `/dev/udmabuf` shmem.

use std::fs::File;
use std::os::fd::OwnedFd;

use memmap2::MmapRaw;
use nix::sys::memfd::MemFdCreateFlag;
use nix::unistd::{SysconfVar, sysconf};

use crate::{Error, Result};

const HUGE_PAGE_2MB: usize = 2 << 20;
const HUGE_PAGE_1GB: usize = 1 << 30;

/// Allocates `len` zeroed bytes of page-locked DMA-BUF memory, returning its CPU mapping,
/// `dma-buf` descriptor, and fixed backing page size when known.
pub(super) fn allocate(len: usize) -> Result<(MmapRaw, OwnedFd, Option<usize>)> {
    let mut udmabuf = None;
    let mut udmabuf_open_err = None;
    if len >= HUGE_PAGE_2MB {
        match File::open(udmabuf::PATH) {
            Ok(dev) => {
                let mut hugetlb_err = None;
                if let Some(aligned) = align_huge(len, HUGE_PAGE_1GB) {
                    match udmabuf::allocate(
                        &dev,
                        MemFdCreateFlag::MFD_HUGETLB | MemFdCreateFlag::MFD_HUGE_1GB,
                        aligned,
                    ) {
                        Ok((mmap, dmabuf)) => return Ok((mmap, dmabuf, Some(HUGE_PAGE_1GB))),
                        Err(why) => {
                            tracing::debug!(
                                page_bytes = HUGE_PAGE_1GB,
                                "1 GiB HugeTLB udmabuf allocation unavailable for {len} bytes ({why}); trying 2 MiB"
                            );
                            hugetlb_err = Some(why);
                        }
                    }
                }
                if let Some(aligned) = align_huge(len, HUGE_PAGE_2MB) {
                    match udmabuf::allocate(
                        &dev,
                        MemFdCreateFlag::MFD_HUGETLB | MemFdCreateFlag::MFD_HUGE_2MB,
                        aligned,
                    ) {
                        Ok((mmap, dmabuf)) => return Ok((mmap, dmabuf, Some(HUGE_PAGE_2MB))),
                        Err(why) => {
                            hugetlb_err = Some(why);
                        }
                    }
                }
                if let Some(why) = hugetlb_err {
                    tracing::warn!(
                        len,
                        reason = %udmabuf::describe_error(&why, true),
                        "HugeTLB allocation unavailable; falling back to standard pages"
                    );
                }
                udmabuf = Some(dev);
            }
            Err(why) => {
                tracing::warn!(
                    len,
                    "cannot open {} for HugeTLB allocation ({why}); falling back to standard pages",
                    udmabuf::PATH
                );
                udmabuf_open_err = Some(why);
            }
        }
    }

    let dma_heap_err = match dma_heap::allocate(len) {
        Ok((mmap, dmabuf)) => return Ok((mmap, dmabuf, None)),
        Err(why) => why,
    };

    let shmem_err = if let Some(why) = udmabuf_open_err {
        format!("opening {}: {why}", udmabuf::PATH)
    } else {
        let base_page = base_page_size();
        match len.checked_next_multiple_of(base_page) {
            None => "size overflows page alignment".to_string(),
            Some(base_aligned) => match udmabuf.map_or_else(|| File::open(udmabuf::PATH), Ok) {
                Ok(dev) => match udmabuf::allocate(&dev, MemFdCreateFlag::empty(), base_aligned) {
                    Ok((mmap, dmabuf)) => return Ok((mmap, dmabuf, Some(base_page))),
                    Err(why) => udmabuf::describe_error(&why, false),
                },
                Err(why) => format!("opening {}: {why}", udmabuf::PATH),
            },
        }
    };

    Err(Error::Device(format!(
        "allocating {len} bytes of pinned memory failed ({}: {dma_heap_err}; {}: {shmem_err})",
        dma_heap::PATH,
        udmabuf::PATH
    )))
}

/// Rounds `len` up to `page` when `len >= page`, rejecting rounding overhead above 12.5% for 1 GiB
/// pages so requests just above a 1 GiB boundary fall through to 2 MiB pages.
const fn align_huge(len: usize, page: usize) -> Option<usize> {
    if len < page {
        return None;
    }
    let Some(aligned) = len.checked_next_multiple_of(page) else {
        return None;
    };
    if page == HUGE_PAGE_1GB && aligned - len > len / 8 {
        return None;
    }
    Some(aligned)
}

fn base_page_size() -> usize {
    sysconf(SysconfVar::PAGE_SIZE)
        .ok()
        .flatten()
        .and_then(|size| usize::try_from(size).ok())
        .filter(|&n| n > 0)
        .unwrap_or(4096)
}

mod udmabuf {
    use std::fs::File;
    use std::io;
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

    use memmap2::MmapRaw;
    use nix::fcntl::{FcntlArg, SealFlag, fcntl};
    use nix::sys::memfd::{MemFdCreateFlag, memfd_create};
    use nix::unistd::ftruncate;

    pub(super) const PATH: &str = "/dev/udmabuf";

    pub(super) fn allocate(dev: &File, extra_flags: MemFdCreateFlag, aligned: usize) -> io::Result<(MmapRaw, OwnedFd)> {
        let off =
            i64::try_from(aligned).map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "size exceeds off_t"))?;
        let size =
            u64::try_from(aligned).map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "size exceeds u64"))?;
        let flags = MemFdCreateFlag::MFD_CLOEXEC | MemFdCreateFlag::MFD_ALLOW_SEALING | extra_flags;
        let memfd = memfd_create(c"furiosa-opt-pinned", flags).map_err(io::Error::from)?;
        ftruncate(&memfd, off).map_err(io::Error::from)?;
        fcntl(memfd.as_raw_fd(), FcntlArg::F_ADD_SEALS(SealFlag::F_SEAL_SHRINK)).map_err(io::Error::from)?;

        let memfd_raw = u32::try_from(memfd.as_raw_fd())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid memfd descriptor"))?;
        let payload = Create {
            memfd: memfd_raw,
            flags: FLAGS_CLOEXEC,
            offset: 0,
            size,
        };
        // SAFETY: `dev` is an open `/dev/udmabuf` descriptor and `payload` points to an initialized
        // `struct udmabuf_create` for `UDMABUF_CREATE`.
        let raw = unsafe { create(dev.as_raw_fd(), &payload) }.map_err(io::Error::from)?;
        // SAFETY: `UDMABUF_CREATE` returns a newly opened owned `dma-buf` file descriptor on success.
        let dmabuf = unsafe { OwnedFd::from_raw_fd(raw) };

        // Map the memfd directly so HugeTLB allocations keep hugepage PTEs for CPU accesses rather
        // than going through udmabuf's 4 KiB page-fault handler; closing `memfd` afterward retains
        // both this VMA and the folios pinned by `dmabuf`.
        let mmap = MmapRaw::map_raw(&memfd)?;
        Ok((mmap, dmabuf))
    }

    pub(super) fn describe_error(why: &io::Error, hugetlb: bool) -> String {
        match why.raw_os_error() {
            Some(nix::libc::EINVAL) => format!("{why} (buffer may exceed udmabuf.size_limit_mb)"),
            Some(nix::libc::EBADFD) if hugetlb => format!("{why} (HugeTLB udmabuf requires Linux 6.11+)"),
            Some(nix::libc::ENOMEM) if hugetlb => format!("{why} (HugeTLB pool may be exhausted)"),
            _ => why.to_string(),
        }
    }

    /// `UDMABUF_FLAGS_CLOEXEC` from `<linux/udmabuf.h>`.
    const FLAGS_CLOEXEC: u32 = 0x01;

    /// `struct udmabuf_create` from `<linux/udmabuf.h>`.
    #[repr(C)]
    struct Create {
        memfd: u32,
        flags: u32,
        offset: u64,
        size: u64,
    }

    nix::ioctl_write_ptr!(create, b'u', 0x42, Create);

    const _: () = {
        use std::mem::{align_of, offset_of, size_of};

        assert!(size_of::<Create>() == 24);
        assert!(align_of::<Create>() == 8);
        assert!(offset_of!(Create, memfd) == 0);
        assert!(offset_of!(Create, flags) == 4);
        assert!(offset_of!(Create, offset) == 8);
        assert!(offset_of!(Create, size) == 16);
        assert!(nix::request_code_write!(b'u', 0x42, size_of::<Create>()) as u64 == 0x4018_7542);
    };
}

mod dma_heap {
    use std::fs::File;
    use std::io;
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

    use memmap2::MmapRaw;

    pub(super) const PATH: &str = "/dev/dma_heap/system";

    pub(super) fn allocate(len: usize) -> io::Result<(MmapRaw, OwnedFd)> {
        let heap = File::open(PATH)?;
        let len = u64::try_from(len).map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "size exceeds u64"))?;
        let mut data = AllocationData {
            len,
            fd: 0,
            fd_flags: (nix::libc::O_RDWR | nix::libc::O_CLOEXEC) as u32,
            heap_flags: 0,
        };
        // SAFETY: `heap` is an open `/dev/dma_heap/system` descriptor and `data` is an initialized
        // `struct dma_heap_allocation_data` payload for `DMA_HEAP_IOCTL_ALLOC`.
        unsafe { alloc(heap.as_raw_fd(), &mut data) }.map_err(io::Error::from)?;
        let raw = i32::try_from(data.fd)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid dma-buf descriptor"))?;
        // SAFETY: `DMA_HEAP_IOCTL_ALLOC` returns a newly opened owned `dma-buf` file descriptor in `data.fd`.
        let dmabuf = unsafe { OwnedFd::from_raw_fd(raw) };
        let mmap = MmapRaw::map_raw(&dmabuf)?;
        Ok((mmap, dmabuf))
    }

    /// `struct dma_heap_allocation_data` from `<linux/dma-heap.h>`.
    #[repr(C)]
    struct AllocationData {
        len: u64,
        fd: u32,
        fd_flags: u32,
        heap_flags: u64,
    }

    nix::ioctl_readwrite!(alloc, b'H', 0x0, AllocationData);

    const _: () = {
        use std::mem::{align_of, offset_of, size_of};

        assert!(size_of::<AllocationData>() == 24);
        assert!(align_of::<AllocationData>() == 8);
        assert!(offset_of!(AllocationData, len) == 0);
        assert!(offset_of!(AllocationData, fd) == 8);
        assert!(offset_of!(AllocationData, fd_flags) == 12);
        assert!(offset_of!(AllocationData, heap_flags) == 16);
        assert!(nix::request_code_readwrite!(b'H', 0x0, size_of::<AllocationData>()) as u64 == 0xc018_4800);
    };
}

#[cfg(test)]
mod tests {
    use std::io;

    use super::*;

    #[test]
    fn huge_page_alignment() {
        // Below 2 MiB: HugeTLB tiers do not apply.
        assert_eq!(align_huge(1, HUGE_PAGE_1GB), None);
        assert_eq!(align_huge(1, HUGE_PAGE_2MB), None);
        assert_eq!(align_huge(HUGE_PAGE_2MB - 1, HUGE_PAGE_2MB), None);

        // Between 2 MiB and 1 GiB: only 2 MiB applies.
        assert_eq!(align_huge(3 << 20, HUGE_PAGE_1GB), None);
        assert_eq!(align_huge(HUGE_PAGE_2MB, HUGE_PAGE_2MB), Some(HUGE_PAGE_2MB));
        assert_eq!(align_huge(HUGE_PAGE_2MB + 1, HUGE_PAGE_2MB), Some(2 * HUGE_PAGE_2MB));
        assert_eq!(align_huge(3 << 20, HUGE_PAGE_2MB), Some(4 << 20));

        // 1 GiB exact multiples and near-multiples (<= 12.5% waste) qualify for 1 GiB pages.
        assert_eq!(align_huge(HUGE_PAGE_1GB, HUGE_PAGE_1GB), Some(HUGE_PAGE_1GB));
        assert_eq!(align_huge(2 * HUGE_PAGE_1GB, HUGE_PAGE_1GB), Some(2 * HUGE_PAGE_1GB));
        assert_eq!(
            align_huge((1 << 30) + (900 << 20), HUGE_PAGE_1GB),
            Some(2 * HUGE_PAGE_1GB)
        );
        assert_eq!(align_huge(u32::MAX as usize, HUGE_PAGE_1GB), Some(4 * HUGE_PAGE_1GB));

        // Just above 1 GiB (~90% waste) skips 1 GiB and uses 2 MiB instead.
        assert_eq!(align_huge(HUGE_PAGE_1GB + (64 << 20), HUGE_PAGE_1GB), None);
        assert_eq!(
            align_huge(HUGE_PAGE_1GB + (64 << 20), HUGE_PAGE_2MB),
            Some(HUGE_PAGE_1GB + (64 << 20))
        );

        // Overflow is rejected cleanly.
        assert_eq!(align_huge(usize::MAX, HUGE_PAGE_1GB), None);
        assert_eq!(align_huge(usize::MAX, HUGE_PAGE_2MB), None);
    }

    #[test]
    fn udmabuf_error_descriptions_include_hints() {
        let einval = io::Error::from_raw_os_error(nix::libc::EINVAL);
        assert!(udmabuf::describe_error(&einval, true).contains("udmabuf.size_limit_mb"));
        assert!(udmabuf::describe_error(&einval, false).contains("udmabuf.size_limit_mb"));

        let ebadfd = io::Error::from_raw_os_error(nix::libc::EBADFD);
        assert!(udmabuf::describe_error(&ebadfd, true).contains("Linux 6.11+"));
        assert!(!udmabuf::describe_error(&ebadfd, false).contains("Linux 6.11+"));

        let enomem = io::Error::from_raw_os_error(nix::libc::ENOMEM);
        assert!(udmabuf::describe_error(&enomem, true).contains("HugeTLB pool"));
        assert!(!udmabuf::describe_error(&enomem, false).contains("HugeTLB pool"));
    }
}
