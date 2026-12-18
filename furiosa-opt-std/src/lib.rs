//! Virtual ISA standard library.

#![expect(incomplete_features)]
#![feature(adt_const_params)]
#![feature(float_erf)]
#![feature(float_minimum_maximum)]
#![feature(inherent_associated_types)]
#![feature(never_type)]
#![feature(impl_trait_in_assoc_type)]
#![feature(once_cell_try)]
#![feature(slice_range)]
#![warn(missing_docs)]
#![warn(missing_debug_implementations)]
#![forbid(unused_must_use)]
#![expect(clippy::type_complexity)]
#![feature(register_tool)]
#![register_tool(furiosa_opt)]
#![allow(clippy::disallowed_types)]

mod array_vec;
mod cast;
mod constraints;
mod context;
mod control;
mod engine;
mod float;
mod per_cluster;
mod scalar;
mod spm_scalar;
mod storage;
mod tensor;

pub mod backend;
pub mod runtime;

/// Internal APIs used by generated code.
#[doc(hidden)]
pub mod __private {
    use crate::backend::Runtime;
    pub use crate::control::{__loop_hint_bound, __loop_hint_unroll};
    use crate::runtime::{CurrentBackend, DeviceOutput, DeviceSend, Kernel, Launched, Returns, Submitted};

    /// Runs `kernel` with `args` on the selected backend, writing its returns where `returns`
    /// says; `body` is the function's Rust body, which the host backend runs.
    #[allow(clippy::unit_arg, reason = "the host backend's kernel is `()`")]
    pub fn launch<F, Inputs, Args: DeviceSend, Output: DeviceOutput, R: Returns<Output>>(
        device: &mut crate::Device,
        kernel: Result<Kernel<F, Inputs>, crate::Error>,
        args: Args,
        returns: R,
        body: impl FnOnce(&mut crate::Device, Args) -> Output,
    ) -> Submitted<Launched<R::Value>> {
        returns.launch(device, |device, output| match kernel {
            Ok(kernel) => CurrentBackend::launch(device, kernel.id, args, output, body),
            Err(error) => Submitted::launched(Err(error)),
        })
    }
}

pub use per_cluster::{
    ClusterContext, LocalFamily, LocalResult, PerCluster, ScalarPlacement, ScalarReadFamily, SpmReadFamily,
    SpmTensorLocal, SpmTensorLocalMut, SpmTensorLocalRef, SpmWriteFamily,
};
pub use runtime::{Device, DramBuffer, Placement, ToPlacements, Topology};
pub use spm_scalar::SpmScalar;

/// The packets each slice of a tag-filtered stream emitted, which the host model and the LIR
/// executor both commit.
pub use engine::vector::filtered_packets::{FilteredPackets, PacketCount, PacketOverflow};

/// Why a device, a transfer or a launch failed: the runtime refused or failed the work, or a
/// tensor was not where the operation needs it.
#[derive(thiserror::Error, Debug)]
pub enum Error {
    /// The runtime refused or failed an open, a load, a launch or a transfer.
    #[error(transparent)]
    Device(#[from] furiosa_opt_rt::Error),
    /// A `DmTensor` passed to a launch holds no resident SRAM (`DmTensor::alloc`).
    #[error("the DM tensor holds no resident SRAM")]
    Unplaced,
    /// The caller asked for a range, chips, length or layout the memory cannot take.
    #[error("invalid request: {0}")]
    Invalid(&'static str),
    /// The binary carries no compiled image for this device function and generic arguments.
    #[error("no compiled device function for `{path}` with generic arguments {key:?}")]
    Uncompiled {
        /// The function's registry path.
        path: &'static str,
        /// Its generic arguments' values.
        key: Vec<usize>,
    },
}

pub use tensor::pseudo;

/// Prelude module that re-exports commonly used items.
pub mod prelude {
    pub use super::backend::{Backend, Cpu, IndexUnit, IndexValueError, Npu};
    pub use super::cast::{
        Cast, CommitCast, ContractionAccumulator, ContractionCast, ContractionWeight, FetchCast, FetchZeroPointSub,
        TableLookupCast, VectorCast,
    };
    pub use super::context::{Dma, DmaContext, Tu, TuContext};
    pub use super::engine::vector::stash_slot::*;
    pub use super::engine::vector::{alu::*, branch::*, layer::*, op::*, operand::*, scalar::*, stage, tensor::*};
    pub use super::engine::*;
    pub use super::runtime::{
        Access, Bind, Chips, CurrentBackend, Device, DeviceError, DeviceFn, DeviceSend, DramBuffer, DramBufferSlice,
        DramBufferSliceMut, HostBuffer, HostBufferSlice, HostBufferSliceMut, Kernel, Loadable, Placement, ToPlacements,
        Topology, launch,
    };
    pub use super::spm_scalar::SpmScalar;
    pub use super::tensor::memory::*;
    pub use super::tensor::tu::*;
    pub use super::{Error, array_vec::*, constraints::SLICES_PER_PE, scalar::*, storage::*, tensor::*};
    pub use furiosa_mapping::*;
    pub use furiosa_opt_macro::{DeviceSend, bound, device, unroll};
}
