//! A cluster's allocator-status page, which `furiosa-smi` reads from under the driver's seqlock.

use std::fs::File;
use std::ptr;
use std::sync::atomic::{Ordering, fence};

use super::map::Mapping;
use super::{ALLOC_STATUS_MAGIC, ALLOC_STATUS_REGION, ALLOC_STATUS_VERSION, Usage};
use crate::Result;

/// One cluster's mapped [`Usage`] page, unmapped on drop.
pub(crate) struct Page {
    mapping: Mapping,
}

impl Page {
    /// Maps the cluster node `file`'s allocator-status page.
    pub(crate) fn new(file: &File) -> Result<Self> {
        Ok(Self {
            mapping: Mapping::new(file, ALLOC_STATUS_REGION, size_of::<Usage>())?,
        })
    }

    /// Writes `usage` under the driver's seqlock, leaving `seq` odd until the rest is whole.
    /// Callers serialize writers externally, so this only stores.
    pub(crate) fn write(&self, usage: &Usage) {
        let shared = self.mapping.at.as_ptr().cast::<Usage>();
        // SAFETY: the page maps a whole `Usage` at a page boundary, and callers serialize writes.
        unsafe {
            let seq = &raw mut (*shared).seq;
            let odd = ptr::read_volatile(seq).wrapping_add(1);
            ptr::write_volatile(seq, odd);
            fence(Ordering::Release);
            ptr::write_volatile(
                shared,
                Usage {
                    seq: odd,
                    magic: ALLOC_STATUS_MAGIC,
                    version: ALLOC_STATUS_VERSION,
                    reserved: 0,
                    ..*usage
                },
            );
            fence(Ordering::Release);
            ptr::write_volatile(seq, odd.wrapping_add(1));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each write leaves the page whole with its header set, `seq` even and two past the last.
    #[test]
    fn writes_whole_usage_under_the_seqlock() {
        let file = tempfile::tempfile().unwrap();
        file.set_len(4096).unwrap();
        let reader = Mapping::new(&file, ALLOC_STATUS_REGION, size_of::<Usage>()).unwrap();
        let page = Page::new(&file).unwrap();
        let usage = |dram_usage| Usage {
            dram_usage,
            ..Default::default()
        };
        page.write(&usage(128));
        page.write(&usage(256));
        // SAFETY: `reader` maps the same whole `Usage`.
        let seen = unsafe { ptr::read_volatile(reader.at.as_ptr().cast::<Usage>()) };
        assert_eq!(
            seen,
            Usage {
                seq: 4,
                magic: ALLOC_STATUS_MAGIC,
                version: ALLOC_STATUS_VERSION,
                ..usage(256)
            }
        );
    }
}
