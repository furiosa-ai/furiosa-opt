//! Kernels for handing peer-written memory to a following launch.

use furiosa_opt_std::prelude::*;

axes![Chip = 2, Element = 262144];

/// Ends with an inter-chip DMA that swaps the two chips' caller-visible outputs.
#[device(chip = 2)]
pub fn peer_write(
    device: &mut Device,
    input: &DramTensor<i32, m![Chip], m![Element]>,
) -> DramTensor<i32, m![Chip], m![Element]> {
    input.dram_chip_shuffle(&mut device.tdma, &[1, 0])
}

/// Reads each chip's local input into a different layout, requiring an actual data transfer.
#[device(chip = 2)]
pub fn local_read(
    device: &mut Device,
    input: &DramTensor<i32, m![Chip], m![Element]>,
) -> DramTensor<i32, m![Chip], m![Element % 256, Element / 256]> {
    input.to_dram(&mut device.tdma)
}
