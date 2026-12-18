use std::ops::Range;

use super::kernel;
use crate::arch::rngd;
use crate::{Error, Result};

/// One chip's memory window and the share of it the device's PEs own, an eighth per PE: the
/// firmware image at the share's top, everything below it for the allocator.
pub(crate) struct Dram {
    pub(crate) chip: u8,
    /// Where the firmware image is staged in the window.
    pub(crate) offset: usize,
    /// The offsets of the window the allocator may hand out: the share below the staged image and
    /// the firmware's DMA descriptors.
    pub(crate) free: Range<usize>,
    /// Total bytes of DRAM the device's PEs own on this chip, firmware and descriptors included.
    pub(crate) share: usize,
    /// Whether the chip's first boot wrote the firmware image at `offset`.
    pub(crate) staged: bool,
}

impl Dram {
    /// The share of `chip`'s memory the PE bitmask `pes` owns, with `image` placed at its top;
    /// The returned placement leaves space for firmware DMA descriptors.
    pub(crate) fn open(chip: u8, pes: u8, image: usize) -> Result<Self> {
        let usable = kernel::dram_size(chip)?;
        let chip_pes = usize::from(rngd::PES);
        // An even share of the usable DRAM per PE, in whole pages.
        let per_pe = (usable as usize / chip_pes) & !(PAGE - 1);
        let (first, past) = (pes.trailing_zeros() as usize, chip_pes - pes.leading_zeros() as usize);
        let share = first * per_pe..past * per_pe;
        let offset = share
            .end
            .saturating_sub(PAGE)
            .checked_sub(image)
            .filter(|offset| *offset >= share.start + rngd::PDMA_DESCRIPTORS)
            .ok_or_else(|| Error::Device(format!("{} bytes do not fit above the share's floor", image)))?
            & !(PAGE - 1);
        Ok(Self {
            chip,
            offset,
            free: share.start..offset - rngd::PDMA_DESCRIPTORS,
            share: share.len(),
            staged: false,
        })
    }
}

pub(crate) const PAGE: usize = 4096;
