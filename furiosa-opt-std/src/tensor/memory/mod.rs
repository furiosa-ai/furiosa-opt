//! Tensors placed on memory, one file per placement.
//!
//! `host`, `dram`, `spm` and `dm` each hold a placement's type, its views and the operations that
//! stay within it; `register_file` holds the two an engine keeps in registers. [`dma`] holds the
//! families that move data between placements, and `redistribute` the SRAM reshuffle composed
//! from them.

mod dm;
mod dma;
mod dram;
mod dram_scalar;
mod dram_tensors;
mod host;
mod redistribute;
mod register_file;
pub(crate) mod spm;

pub use dm::{DmAllocError, DmTensor, DmTensorView, DmTensorViewMut};
pub use dma::*;
pub use dram::{AllChips, DramTensor, DramTensorView, DramTensorViewMut, SomeChips};
pub use dram_scalar::DramScalar;
pub use dram_tensors::DramTensors;
pub use host::HostTensor;
pub use redistribute::*;
pub use register_file::{TrfTensor, VrfTensor, VrfTensorView, VrfTensorViewMut};
pub use spm::{SpmTensor, SpmTensorView, SpmTensorViewMut};

use dm::SliceIndexing;
