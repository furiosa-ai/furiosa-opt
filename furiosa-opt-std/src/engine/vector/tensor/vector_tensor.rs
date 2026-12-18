//! VectorTensor definition and implementations.
//!
//! This module defines `VectorTensor<S: Stage>`, a unified tensor type for the Vector Engine pipeline.
//! The stage parameter `S` tracks pipeline progression at compile time, with type-safe
//! transitions between stages enforced through `CanTransitionTo`, `IntraSliceStage`, and `InterSliceStage`.
//!
//! # VE Entry / Exit
//! - Entry (on CollectTensor / ContractTensor):
//!   - `vector_init()` → initialized VE input
//!   - `vector_init()`, then `vector_intra_slice_tag(tag)` → intra-slice (single stream)
//!   - `vector_init()`, then `vector_intra_slice_unzip(...)` → intra-slice (two-group)
//!   - `vector_init()`, then `vector_inter_slice_reduce(...)` → inter-slice reduce
//! - Exit: `vector_final()` from a `Way8` stage → `VectorFinalTensor` → commit/transpose
//!
//! # VeOrder (VE_ORDER)
//! Tracks which unit was entered first. Set once, never changes after.
//! - `IntraFirst` after `vector_intra_slice_tag` / `vector_intra_slice_unzip`
//! - `InterFirst` after `vector_inter_slice_reduce` from `VectorInitTensor`
//! - Preserved through all subsequent operations
//!
//! # Way
//! `W` is the packet width of the stream, which the current stage `S` emitted (`Stage::OutputWay`). The
//! struct bounds `S: Stage<OutputWay = W>`, so the two never disagree. An impl block names the width it
//! receives (`…, Way4>` with `S: CanTransitionTo<stage::Widen>`, whose `InputWay` is `Way4`), and a
//! return type names the width it emits, such as `VectorWidenTensor<…, Way8>` after a widen.

use std::marker::PhantomData;

use furiosa_mapping::*;
use furiosa_opt_common_ir::CollectBitmap;
use furiosa_opt_lower::{
    FilterInput, ReduceLabelInput, config_filter_by_bitmap, config_filter_by_tag, config_reduce_label,
};
use furiosa_opt_macro::primitive;

use super::VeTensorShape;

use super::VectorFinalTensor;
use crate::backend::internal::Backend as _;
use crate::context::*;
use crate::engine::vector::alu::RngdAlu;
use crate::engine::vector::branch::{
    BinaryBranchedOperand, RfPort, TagGuard, TagSource, TernaryBranchedOperand, VeOperandLayout, tag_bits,
    to_stored_tag, verify_vrf_tag,
};
use crate::engine::vector::cast::VectorCast;
use crate::engine::vector::cast::{VectorCastTensor, cast_stream};
use crate::engine::vector::filter::VectorFilterTensor;
use crate::engine::vector::layer::{FpToFxp, FxpToFp, Reinterpret};
use crate::engine::vector::op::semantics::HasConversionOp;
use crate::engine::vector::op::semantics::{HasBinaryOp, HasTernaryOp, HasUnaryOp};
use crate::engine::vector::op::{
    BinaryArgMode, ClipBinaryOpF32, ClipBinaryOpI32, FpBinaryOp, FpDivBinaryOp, FpTernaryOp, FxpBinaryOp, HasAlu,
    InterSliceReduceOpF32, InterSliceReduceOpI32, IntraSliceReduceOpF32, IntraSliceReduceOpI32, LogicBinaryOpF32,
    LogicBinaryOpI32, TernaryArgMode,
};
use crate::runtime::CurrentBackend;
use crate::scalar::{Scalar, i4};
use crate::tensor::memory::VrfTensor;
use crate::tensor::tu::{FixedPackets, PendingTagWrite, TagFiltered};
use crate::tensor::*;

use crate::engine::vector::operand::{
    IntoBranchedOperand, IntoGuardedUnaryOp, IntoTernaryOperand, StashTransition, verify_ternary_immediate_budget,
};
use crate::engine::vector::scalar::VeScalar;
use crate::engine::vector::stage::markers as stage;
use crate::engine::vector::stage::markers::CanTransitionTo;
use crate::engine::vector::stage::markers::VeOrder;
use crate::engine::vector::stage::markers::{Way, Way4, Way8};
use crate::engine::vector::stage::state::VeState;
use crate::engine::vector::stash_slot::{Fresh, Occupied, StashState};
use crate::engine::vector::tensor::verify::{
    verify_vector_intra_slice_unzip, verify_vector_narrow_split, verify_vector_narrow_trim, verify_vector_widen_concat,
    verify_vector_widen_pad,
};

use super::vector_tensor_pair::VectorTensorPair;

/// VE input after `vector_init()`, before choosing the first block.
#[derive(Debug)]
pub struct VectorInitTensor<'l, const T: Tu, D: VeScalar, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M> {
    pub(crate) device: &'l mut TuContext<{ T }>,
    pub(crate) inner: Tensor<D, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>,
}

impl<'l, const T: Tu, D: VeScalar, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M>
    VectorInitTensor<'l, T, D, Chip, Cluster, Slice, Time, Packet>
{
    /// Casts and packs the stream.
    #[primitive(VectorTensor::vector_cast)]
    // ANCHOR: cast_impl
    pub fn vector_cast<OutD: Scalar, OutPacket: M>(
        self,
    ) -> VectorCastTensor<'l, T, OutD, Chip, Cluster, Slice, Time, OutPacket>
    where
        D: VectorCast<OutD>,
        // ANCHOR_END: cast_impl
    {
        cast_stream(self.device, self.inner, FixedPackets, PendingTagWrite::none())
    }

    /// Creates a new VectorInitTensor.
    pub fn new(
        device: &'l mut TuContext<{ T }>,
        inner: Tensor<D, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>,
    ) -> Self {
        Self { device, inner }
    }
}

// ============================================================================
// VeTensorData - Common tensor data without context (shared by VectorTensor and VectorTensorPair)
// ============================================================================

/// Common tensor data for VE pipeline stages, without a context reference or a tag write; shared
/// between `VectorTensor` and `VectorTensorPair` groups.
#[derive(Debug)]
pub struct VeTensorData<
    S: stage::Stage<OutputWay = W>,
    D: VeScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    Stash: StashState,
    const VE_ORDER: VeOrder,
    FS: stage::VeTensorContext = stage::Standalone,
    W: Way = <S as stage::Stage>::OutputWay,
> {
    pub(crate) inner: Tensor<D, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>,
    pub(crate) tag: Tensor<u8, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>,
    pub(crate) ve_state: VeState<Stash>,
    pub(crate) _stage: PhantomData<S>,
    pub(crate) _filter_state: PhantomData<FS>,
}

// ============================================================================
// VectorTensor - Context + VeTensorData
// ============================================================================

/// Unified tensor type for all VE pipeline stages.
///
/// The `S` type parameter represents the current pipeline stage, enabling
/// compile-time verification of stage transitions via the `CanTransitionTo` trait.
///
/// The `FS` type parameter represents the tensor context:
/// - `Standalone`: Single-stream context (default). The `vector_filter_*` methods and `vector_stash` are available.
/// - `Group`: Per-group context after `vector_intra_slice_unzip`. The `vector_filter_*` methods and `vector_stash` are NOT available.
/// - `Zipped`: After merging the two groups via a `_zip` method. The `vector_filter_*` methods and `vector_stash` are NOT available.
///
/// The `W` type parameter represents the way:
/// - `Way8`: Default 8-element flit mode. Float operations are NOT available.
/// - `Way4`: After `vector_narrow_split` or `vector_narrow_trim`, front-4-only. Float operations are available.
#[derive(Debug)]
pub struct VectorTensor<
    'l,
    const T: Tu,
    S: stage::Stage<OutputWay = W>,
    D: VeScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    Stash: StashState,
    const VE_ORDER: VeOrder,
    FS: stage::VeTensorContext = stage::Standalone,
    W: Way = <S as stage::Stage>::OutputWay,
> {
    pub(crate) device: &'l mut TuContext<{ T }>,
    pub(crate) data: VeTensorData<S, D, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, W>,
    /// The tag write the pass holds until it stores its output.
    pub(crate) tag_write: PendingTagWrite<'l>,
}

// ============================================================================
// VeTensorData - Basic accessors
// ============================================================================

impl<
    S: stage::Stage<OutputWay = W>,
    D: VeScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    Stash: StashState,
    FS: stage::VeTensorContext,
    W: Way,
    const VE_ORDER: VeOrder,
> VeTensorData<S, D, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, W>
{
    /// Returns a mutable reference to the VE state.
    pub fn ve_state_mut(&mut self) -> &mut VeState<Stash> {
        &mut self.ve_state
    }

    /// Returns a reference to the VE state.
    pub fn ve_state(&self) -> &VeState<Stash> {
        &self.ve_state
    }

    /// Returns a reference to the inner tensor.
    pub fn inner(&self) -> &Tensor<D, VeTensorShape<Chip, Cluster, Slice, Time, Packet>> {
        &self.inner
    }

    /// Returns a reference to the tag tensor.
    pub fn tag(&self) -> &Tensor<u8, VeTensorShape<Chip, Cluster, Slice, Time, Packet>> {
        &self.tag
    }

    /// Consumes the data and returns its parts.
    pub fn into_parts(
        self,
    ) -> (
        Tensor<D, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>,
        Tensor<u8, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>,
        VeState<Stash>,
    ) {
        (self.inner, self.tag, self.ve_state)
    }

    /// Internal helper for binary operations.
    /// Applies a binary operation with ALU tracking and stash support.
    pub(crate) fn apply_binary<NextStage: stage::Stage<OutputWay = W>>(
        mut self,
        alu: RngdAlu,
        op_fn: impl Fn(D, D) -> D + Sync,
        operand: &BinaryBranchedOperand<'_, D, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>,
        stash_data: Option<Tensor<D, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>>,
    ) -> VeTensorData<NextStage, D, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, W> {
        self.ve_state.use_alu(alu);
        let result = apply_binary_op(&self.inner, &self.tag, op_fn, operand, stash_data.as_ref());
        VeTensorData {
            inner: result,
            tag: self.tag,
            ve_state: self.ve_state,
            _stage: PhantomData,
            _filter_state: PhantomData,
        }
    }
}

impl<
    S: stage::Stage<OutputWay = W>,
    D: VeScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    Stash: StashState,
    FS: stage::VeTensorContext,
    W: Way,
    const VE_ORDER: VeOrder,
> VeTensorData<S, D, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, W>
{
    /// Re-tags the stash typestate via the operand's [`StashTransition`], after the op already
    /// ran through the ordinary binary/ternary path (so vISA lowering is unchanged).
    pub(crate) fn apply_stash_transition<Op: StashTransition<Stash, D, W>>(
        self,
    ) -> VeTensorData<S, D, Chip, Cluster, Slice, Time, Packet, Op::Next, VE_ORDER, FS, W> {
        VeTensorData {
            inner: self.inner,
            tag: self.tag,
            ve_state: Op::transition(self.ve_state),
            _stage: PhantomData,
            _filter_state: PhantomData,
        }
    }
}

// ============================================================================
// VectorTensor - Basic accessors (delegates to VeTensorData)
// ============================================================================

impl<
    'l,
    const T: Tu,
    S: stage::Stage<OutputWay = W>,
    D: VeScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    Stash: StashState,
    FS: stage::VeTensorContext,
    W: Way,
    const VE_ORDER: VeOrder,
> VectorTensor<'l, T, S, D, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, W>
{
    /// Consumes the tensor and returns its parts, dropping the tag write as dropping the stream does.
    pub fn into_parts(
        self,
    ) -> (
        &'l mut TuContext<{ T }>,
        Tensor<D, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>,
        Tensor<u8, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>,
        VeState<Stash>,
    ) {
        let (inner, tag, ve_state) = self.data.into_parts();
        (self.device, inner, tag, ve_state)
    }

    /// Consumes the tensor and returns its parts with the tag write, for a stage that passes it on.
    pub(crate) fn into_parts_with_tag_write(
        self,
    ) -> (
        &'l mut TuContext<{ T }>,
        Tensor<D, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>,
        Tensor<u8, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>,
        VeState<Stash>,
        PendingTagWrite<'l>,
    ) {
        let (inner, tag, ve_state) = self.data.into_parts();
        (self.device, inner, tag, ve_state, self.tag_write)
    }

    /// Consumes the tensor and returns device and data separately, dropping the tag write as
    /// dropping the stream does.
    pub fn into_ctx_and_data(
        self,
    ) -> (
        &'l mut TuContext<{ T }>,
        VeTensorData<S, D, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, W>,
    ) {
        (self.device, self.data)
    }

    /// Returns a mutable reference to the VE state.
    pub fn ve_state_mut(&mut self) -> &mut VeState<Stash> {
        self.data.ve_state_mut()
    }

    /// Returns a reference to the VE state.
    pub fn ve_state(&self) -> &VeState<Stash> {
        self.data.ve_state()
    }

    /// Returns a reference to the inner tensor.
    pub fn inner(&self) -> &Tensor<D, VeTensorShape<Chip, Cluster, Slice, Time, Packet>> {
        self.data.inner()
    }

    /// Returns a reference to the tag tensor.
    pub fn tag(&self) -> &Tensor<u8, VeTensorShape<Chip, Cluster, Slice, Time, Packet>> {
        self.data.tag()
    }

    /// Returns a reference to the underlying data.
    pub fn data(&self) -> &VeTensorData<S, D, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, W> {
        &self.data
    }

    /// Returns a mutable reference to the underlying data.
    pub fn data_mut(&mut self) -> &mut VeTensorData<S, D, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, W> {
        &mut self.data
    }

    /// Creates a new VectorTensor from parts.
    pub(crate) fn from_parts(
        device: &'l mut TuContext<{ T }>,
        inner: Tensor<D, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>,
        tag: Tensor<u8, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>,
        ve_state: VeState<Stash>,
        tag_write: PendingTagWrite<'l>,
    ) -> Self {
        Self {
            device,
            data: VeTensorData {
                inner,
                tag,
                ve_state,
                _stage: PhantomData,
                _filter_state: PhantomData,
            },
            tag_write,
        }
    }

    /// Creates the stream a pair's `_zip` merges into. It holds no tag write, as a pair starts at
    /// `vector_intra_slice_unzip` and only a single stream writes tags.
    pub(crate) fn from_zip(
        device: &'l mut TuContext<{ T }>,
        inner: Tensor<D, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>,
        tag: Tensor<u8, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>,
        ve_state: VeState<Stash>,
    ) -> Self {
        Self::from_parts(device, inner, tag, ve_state, PendingTagWrite::none())
    }

    /// Creates a new VectorTensor from context and data.
    pub(crate) fn from_ctx_and_data(
        device: &'l mut TuContext<{ T }>,
        data: VeTensorData<S, D, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, W>,
        tag_write: PendingTagWrite<'l>,
    ) -> Self {
        Self {
            device,
            data,
            tag_write,
        }
    }

    /// Internal helper for binary operations: reads the stash the operand asks for, runs the op with ALU
    /// tracking, and moves the stash typestate. All three come from the one `Op`, so a read without a
    /// transition is not expressible at the call sites. The `D` and `W` in the bound are this impl's own,
    /// so an op method naming a different scalar or way fails here rather than reading the stash at the
    /// wrong one.
    pub(crate) fn do_binary<NextStage: stage::Stage<OutputWay = W>, Op>(
        self,
        op: impl HasAlu + HasBinaryOp<D>,
        mode: Option<BinaryArgMode>,
        operand: Op,
    ) -> VectorTensor<'l, T, NextStage, D, Chip, Cluster, Slice, Time, Packet, Op::Next, VE_ORDER, FS, W>
    where
        Op: IntoBranchedOperand<'l, D, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stash, D, W>,
    {
        let stash_data = Op::stashed(self.ve_state());
        let operand = operand.into_branched_operand();
        let data = self
            .data
            .apply_binary(op.alu(), op.binary_op_fn(mode), &operand, stash_data)
            .apply_stash_transition::<Op>();
        VectorTensor {
            device: self.device,
            data,
            tag_write: self.tag_write,
        }
    }
}

// Stash is available only on stages implementing Stashable.
// The stream must have a Fresh stash slot and Standalone context.
// Group and Zipped contexts cannot stash.
impl<
    'l,
    const T: Tu,
    S: stage::Stashable + stage::Stage<OutputWay = W>,
    D: VeScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    W: Way,
    const VE_ORDER: VeOrder,
> VectorTensor<'l, T, S, D, Chip, Cluster, Slice, Time, Packet, Fresh, VE_ORDER, stage::Standalone, W>
{
    /// Writes the current tensor data to the operand register (the RNGD "stash").
    ///
    /// Write-once: this op is defined only on the [`Fresh`](crate::engine::vector::stash_slot::Fresh)
    /// state and flips it to [`Occupied`](crate::engine::vector::stash_slot::Occupied), so a second
    /// `vector_stash` has no impl and does not compile. Read-once is enforced by the
    /// [`Stash`](crate::engine::vector::operand::Stash) operand, which consumes `Occupied` into
    /// [`Spent`](crate::engine::vector::stash_slot::Spent) rather than back to `Fresh`, so a read never
    /// re-arms the write. See the stash-slot [module docs] for the state machine. Only on `Stashable`
    /// stages (Tag, Logic, Fxp, Narrow, Fp, FpDiv, Clip) in the `Standalone` context.
    ///
    /// Both HW-illegal double writes are compile errors:
    ///
    /// ```text
    /// t.vector_stash().vector_fp_binary(op, Stash).vector_stash();  // read then re-stash: Spent has no vector_stash
    /// t.vector_stash().vector_stash();                              // no read between: Occupied has no vector_stash
    /// ```
    ///
    /// The stash takes the scalar the stream carries at the write, so `vector_reinterpret` before a
    /// `vector_stash` decides what gets stashed, and a read at the other scalar does not compile.
    ///
    /// [module docs]: crate::engine::vector::stash_slot
    #[primitive(VectorTensor::vector_stash)]
    pub fn vector_stash(
        self,
    ) -> VectorTensor<
        'l,
        T,
        S,
        D,
        Chip,
        Cluster,
        Slice,
        Time,
        Packet,
        Occupied<D, VeTensorShape<Chip, Cluster, Slice, Time, Packet>, W>,
        VE_ORDER,
        stage::Standalone,
        W,
    > {
        let new_ve_state = self.data.ve_state.write_stash(&self.data.inner);
        VectorTensor {
            device: self.device,
            data: VeTensorData {
                inner: self.data.inner,
                tag: self.data.tag,
                ve_state: new_ve_state,
                _stage: PhantomData,
                _filter_state: PhantomData,
            },
            tag_write: self.tag_write,
        }
    }
}

// ============================================================================
// Output operations for VectorTensor (all stages, all filter states)
// ============================================================================

impl<
    'l,
    const T: Tu,
    S: stage::Stage<OutputWay = Way8>,
    D: VeScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    Stash: StashState,
    FS: stage::Commitable,
    const VE_ORDER: VeOrder,
> VectorTensor<'l, T, S, D, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, Way8>
{
    /// Exits the Vector Engine pipeline and returns a stream tensor.
    /// After this, commit/transpose are available through the stream tensor API.
    #[primitive(VectorTensor::vector_final)]
    pub fn vector_final(self) -> VectorFinalTensor<'l, T, D, Chip, Cluster, Slice, Time, Packet> {
        VectorFinalTensor::new_with_time_extent(self.device, self.data.inner, FixedPackets, self.tag_write)
    }
}

// ============================================================================
// Tag write
// ============================================================================

impl<
    'l,
    const T: Tu,
    S: CanTransitionTo<stage::TagWrite>,
    D: VeScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    const VE_ORDER: VeOrder,
> VectorTensor<'l, T, S, D, Chip, Cluster, Slice, Time, Packet, Fresh, VE_ORDER, stage::Standalone, Way8>
{
    /// Writes each element's tag to the VRF tensor `dst`, which a later pipeline reads as a
    /// [`TagSource`].
    /// `dst` must label the stream ([`furiosa_opt_lower::config_vrf_tag`]) as a whole tensor.
    /// Each `i4` in `dst` holds a tag's raw four bits, so tags 8..=15 read back negative.
    ///
    /// The tags are written when the pipeline stores its output (`commit`, `to_vrf`, or their
    /// `_view` forms), so a pipeline dropped before then writes nothing. `dst` holds the tags of
    /// the stream at the write: a later inter-slice reduction, filter, or cast does not change
    /// them.
    ///
    /// A pipeline cannot both stash and write tags, so only a [`Fresh`] stream writes them.
    #[primitive(VectorTensor::vector_write_tag_to)]
    #[track_caller]
    pub fn vector_write_tag_to<Element: M>(
        self,
        dst: &'l mut VrfTensor<i4, Chip, Cluster, Slice, Element>,
    ) -> VectorTagWriteTensor<'l, T, D, Chip, Cluster, Slice, Time, Packet, VE_ORDER> {
        verify_vrf_tag::<Element, Time, Packet>();
        let tags = self.tag().map(to_stored_tag);
        // SAFETY: `verify_vrf_tag` has checked that `Element` equals `Time` x `Packet` after
        // normalization, so the logger writes the stream's tags as they stand.
        let written = unsafe { tags.reshape::<m![{ Chip }, { Cluster }, { Slice }, { Element }]>() };
        let (device, inner, tag, ve_state) = self.into_parts();
        let tag_write = PendingTagWrite::new(&mut dst.inner.inner, written.inner);
        VectorTensor::from_parts(device, inner, tag, ve_state, tag_write)
    }
}

// ============================================================================
// Cast
// ============================================================================

impl<
    'l,
    const T: Tu,
    S: CanTransitionTo<stage::Cast>,
    D: VeScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    Stash: StashState,
    FS: stage::Commitable,
    const VE_ORDER: VeOrder,
> VectorTensor<'l, T, S, D, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, Way8>
{
    /// Casts and packs the stream.
    #[primitive(VectorTensor::vector_cast)]
    pub fn vector_cast<OutD: Scalar, OutPacket: M>(
        self,
    ) -> VectorCastTensor<'l, T, OutD, Chip, Cluster, Slice, Time, OutPacket>
    where
        D: VectorCast<OutD>,
    {
        cast_stream(self.device, self.data.inner, FixedPackets, self.tag_write)
    }
}

// ============================================================================
// Inter-slice reduce — from IntraSlice stages
// ============================================================================

impl<
    'l,
    const T: Tu,
    S: stage::IntraSliceStage + stage::CanTransitionTo<stage::InterSliceReduce>,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    Stash: StashState,
    FS: stage::Commitable,
> VectorTensor<'l, T, S, i32, Chip, Cluster, Slice, Time, Packet, Stash, { VeOrder::IntraFirst }, FS, Way8>
{
    /// Performs inter-slice reduce for i32 from intra-slice stages.
    /// Only available when VeOrder::IntraFirst (intra-slice was entered first).
    #[primitive(VectorTensor::vector_inter_slice_reduce)]
    pub fn vector_inter_slice_reduce<OutSlice: M, OutTime: M>(
        self,
        op: InterSliceReduceOpI32,
    ) -> VectorInterSliceReduceTensor<'l, T, i32, Chip, Cluster, OutSlice, OutTime, Packet, { VeOrder::IntraFirst }>
    {
        let reduced = self.data.inner.reduce(op.reduce_fn(), op.identity(), true);
        create_inter_slice_reduce_tensor(self.device, reduced, self.tag_write)
    }
}

impl<
    'l,
    const T: Tu,
    S: stage::IntraSliceStage + stage::CanTransitionTo<stage::InterSliceReduce>,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    Stash: StashState,
    FS: stage::Commitable,
> VectorTensor<'l, T, S, f32, Chip, Cluster, Slice, Time, Packet, Stash, { VeOrder::IntraFirst }, FS, Way8>
{
    /// Performs inter-slice reduce for f32 from intra-slice stages.
    /// Only available when VeOrder::IntraFirst (intra-slice was entered first).
    #[primitive(VectorTensor::vector_inter_slice_reduce)]
    pub fn vector_inter_slice_reduce<OutSlice: M, OutTime: M>(
        self,
        op: InterSliceReduceOpF32,
    ) -> VectorInterSliceReduceTensor<'l, T, f32, Chip, Cluster, OutSlice, OutTime, Packet, { VeOrder::IntraFirst }>
    {
        let reduced = self.data.inner.reduce(op.reduce_fn(), op.identity(), true);
        create_inter_slice_reduce_tensor(self.device, reduced, self.tag_write)
    }
}

// ============================================================================
// Constructor helpers (pub(crate) for use from stream_tensor.rs)
// ============================================================================

/// Creates a VectorInterSliceReduceTensor from reduced tensor data.
pub(crate) fn create_inter_slice_reduce_tensor<
    'l,
    const T: Tu,
    D: VeScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    const VE_ORDER: VeOrder,
>(
    device: &'l mut TuContext<{ T }>,
    inner: Tensor<D, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>,
    tag_write: PendingTagWrite<'l>,
) -> VectorInterSliceReduceTensor<'l, T, D, Chip, Cluster, Slice, Time, Packet, VE_ORDER> {
    VectorTensor {
        device,
        data: VeTensorData {
            inner,
            tag: Tensor::zeroed(),
            ve_state: VeState::new(),
            _stage: PhantomData,
            _filter_state: PhantomData,
        },
        tag_write,
    }
}

// ============================================================================
// VectorInitTensor methods
// ============================================================================

// ANCHOR: vector_init_intra_slice_methods_impl
impl<'l, const T: Tu, D: VeScalar, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M>
    VectorInitTensor<'l, T, D, Chip, Cluster, Slice, Time, Packet>
{
    /// Enters VE intra-slice pipeline (single stream).
    // ANCHOR: vector_intra_slice_tag
    #[primitive(VectorInitTensor::vector_intra_slice_tag)]
    #[track_caller]
    pub fn vector_intra_slice_tag(
        self,
        tag: impl TagSource<D, Chip, Cluster, Slice, Time, Packet> + 'l,
    ) -> VectorTagTensor<'l, T, D, Chip, Cluster, Slice, Time, Packet, Fresh, { VeOrder::IntraFirst }> {
        // ANCHOR_END: vector_intra_slice_tag
        VectorTagTensor::new(self.device, self.inner, tag)
    }

    /// Enters VE intra-slice pipeline (two-group / unzip).
    // ANCHOR: vector_intra_slice_unzip
    #[primitive(VectorInitTensor::vector_intra_slice_unzip)]
    pub fn vector_intra_slice_unzip<I: AxisName, SplitTime: M>(
        self,
    ) -> VectorTensorPair<'l, T, D, stage::Tag, Chip, Cluster, Slice, SplitTime, Packet> {
        // ANCHOR_END: vector_intra_slice_unzip
        verify_vector_intra_slice_unzip::<I, Time, SplitTime, Packet>();
        VectorTensorPair::new::<I, Time>(self.device, self.inner)
    }
}
// ANCHOR_END: vector_init_intra_slice_methods_impl

// ANCHOR: vector_init_inter_slice_reduce_i32_impl
impl<'l, const T: Tu, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M>
    VectorInitTensor<'l, T, i32, Chip, Cluster, Slice, Time, Packet>
{
    /// Performs inter-slice reduce for i32 as the first VE operation.
    // ANCHOR: init_inter_slice_reduce_i32
    #[primitive(VectorInitTensor::vector_inter_slice_reduce)]
    pub fn vector_inter_slice_reduce<OutSlice: M, OutTime: M>(
        self,
        op: InterSliceReduceOpI32,
    ) -> VectorInterSliceReduceTensor<'l, T, i32, Chip, Cluster, OutSlice, OutTime, Packet, { VeOrder::InterFirst }>
    {
        // ANCHOR_END: init_inter_slice_reduce_i32
        let reduced = self.inner.reduce(op.reduce_fn(), op.identity(), true);
        create_inter_slice_reduce_tensor(self.device, reduced, PendingTagWrite::none())
    }
}
// ANCHOR_END: vector_init_inter_slice_reduce_i32_impl

// ANCHOR: vector_init_inter_slice_reduce_f32_impl
impl<'l, const T: Tu, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M>
    VectorInitTensor<'l, T, f32, Chip, Cluster, Slice, Time, Packet>
{
    /// Performs inter-slice reduce for f32 as the first VE operation.
    // ANCHOR: init_inter_slice_reduce_f32
    #[primitive(VectorInitTensor::vector_inter_slice_reduce)]
    pub fn vector_inter_slice_reduce<OutSlice: M, OutTime: M>(
        self,
        op: InterSliceReduceOpF32,
    ) -> VectorInterSliceReduceTensor<'l, T, f32, Chip, Cluster, OutSlice, OutTime, Packet, { VeOrder::InterFirst }>
    {
        // ANCHOR_END: init_inter_slice_reduce_f32
        let reduced = self.inner.reduce(op.reduce_fn(), op.identity(), true);
        create_inter_slice_reduce_tensor(self.device, reduced, PendingTagWrite::none())
    }
}
// ANCHOR_END: vector_init_inter_slice_reduce_f32_impl

// ============================================================================
// Type aliases for VectorTensor at each stage
// ============================================================================

/// Tensor after inter-slice reduce.
pub type VectorInterSliceReduceTensor<'l, const T: Tu, D, Chip, Cluster, Slice, Time, Packet, const VE_ORDER: VeOrder> =
    VectorTensor<
        'l,
        T,
        stage::InterSliceReduce,
        D,
        Chip,
        Cluster,
        Slice,
        Time,
        Packet,
        Fresh,
        VE_ORDER,
        stage::Standalone,
        Way8,
    >;

// ============================================================================
// Inter→Intra entry — vector_intra_slice_tag on InterSliceStage (requires VeOrder::InterFirst)
// ============================================================================

impl<
    'l,
    const T: Tu,
    S: stage::InterSliceStage + stage::CanTransitionTo<stage::Tag>,
    D: VeScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    Stash: StashState,
    FS: stage::Commitable,
> VectorTensor<'l, T, S, D, Chip, Cluster, Slice, Time, Packet, Stash, { VeOrder::InterFirst }, FS, Way8>
{
    /// Enters intra-slice pipeline from inter-slice output. Requires VeOrder::InterFirst.
    /// Preserves VeOrder::InterFirst.
    #[primitive(VectorTensor::vector_intra_slice_tag)]
    #[track_caller]
    pub fn vector_intra_slice_tag(
        self,
        tag: impl TagSource<D, Chip, Cluster, Slice, Time, Packet> + 'l,
    ) -> VectorTagTensor<'l, T, D, Chip, Cluster, Slice, Time, Packet, Fresh, { VeOrder::InterFirst }> {
        VectorTensor {
            tag_write: self.tag_write,
            ..VectorTagTensor::new(self.device, self.data.inner, tag)
        }
    }
}

/// Tensor after the tag stage.
pub type VectorTagTensor<
    'l,
    const T: Tu,
    D,
    Chip,
    Cluster,
    Slice,
    Time,
    Packet,
    Stash,
    const VE_ORDER: VeOrder,
    FS = stage::Standalone,
    W = Way8,
> = VectorTensor<'l, T, stage::Tag, D, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, W>;

impl<'l, const T: Tu, D: VeScalar, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M, const VE_ORDER: VeOrder>
    VectorTagTensor<'l, T, D, Chip, Cluster, Slice, Time, Packet, Fresh, VE_ORDER>
{
    /// Creates a tagged stream from its data and tag source.
    #[track_caller]
    pub fn new(
        device: &'l mut TuContext<{ T }>,
        inner: Tensor<D, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>,
        tag_source: impl TagSource<D, Chip, Cluster, Slice, Time, Packet> + 'l,
    ) -> Self {
        assert_eq!(
            Packet::SIZE,
            8,
            "VectorTensor requires Packet of 8 elements (one flit) in Way8 mode, got {}",
            Packet::SIZE,
        );
        let tag = tag_source.apply(&inner);
        Self::from_parts(device, inner, tag, VeState::new(), PendingTagWrite::none())
    }
}

/// Tensor after logic operations.
pub type VectorLogicTensor<
    'l,
    const T: Tu,
    D,
    Chip,
    Cluster,
    Slice,
    Time,
    Packet,
    Stash,
    const VE_ORDER: VeOrder,
    FS = stage::Standalone,
    W = Way8,
> = VectorTensor<'l, T, stage::Logic, D, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, W>;

/// Tensor after fixed-point operations.
pub type VectorFxpTensor<
    'l,
    const T: Tu,
    D,
    Chip,
    Cluster,
    Slice,
    Time,
    Packet,
    Stash,
    const VE_ORDER: VeOrder,
    FS = stage::Standalone,
    W = Way8,
> = VectorTensor<'l, T, stage::Fxp, D, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, W>;

/// Tensor after i32 to f32 conversion.
pub type VectorFxpToFpTensor<
    'l,
    const T: Tu,
    D,
    Chip,
    Cluster,
    Slice,
    Time,
    Packet,
    Stash,
    const VE_ORDER: VeOrder,
    FS = stage::Standalone,
    W = Way8,
> = VectorTensor<'l, T, stage::FxpToFp, D, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, W>;

/// Tensor after narrow layer (split or clip).
pub type VectorNarrowTensor<
    'l,
    const T: Tu,
    D,
    Chip,
    Cluster,
    Slice,
    Time,
    Packet,
    Stash,
    const VE_ORDER: VeOrder,
    FS = stage::Standalone,
    W = Way4,
> = VectorTensor<'l, T, stage::Narrow, D, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, W>;

/// Tensor after floating-point operations.
pub type VectorFpTensor<
    'l,
    const T: Tu,
    D,
    Chip,
    Cluster,
    Slice,
    Time,
    Packet,
    Stash,
    const VE_ORDER: VeOrder,
    FS = stage::Standalone,
    W = Way4,
> = VectorTensor<'l, T, stage::Fp, D, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, W>;

/// Tensor after intra-slice reduce operations.
pub type VectorIntraSliceReduceTensor<
    'l,
    const T: Tu,
    D,
    Chip,
    Cluster,
    Slice,
    Time,
    Packet,
    Stash,
    const VE_ORDER: VeOrder,
    FS = stage::Standalone,
    W = Way4,
> = VectorTensor<'l, T, stage::IntraSliceReduce, D, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, W>;

/// Tensor after fp division.
pub type VectorFpDivTensor<
    'l,
    const T: Tu,
    D,
    Chip,
    Cluster,
    Slice,
    Time,
    Packet,
    Stash,
    const VE_ORDER: VeOrder,
    FS = stage::Standalone,
    W = Way4,
> = VectorTensor<'l, T, stage::FpDiv, D, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, W>;

/// Tensor after widen layer (concat or pad).
pub type VectorWidenTensor<
    'l,
    const T: Tu,
    D,
    Chip,
    Cluster,
    Slice,
    Time,
    Packet,
    Stash,
    const VE_ORDER: VeOrder,
    FS = stage::Standalone,
    W = Way8,
> = VectorTensor<'l, T, stage::Widen, D, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, W>;

/// Tensor after f32 to i32 conversion.
pub type VectorFpToFxpTensor<
    'l,
    const T: Tu,
    D,
    Chip,
    Cluster,
    Slice,
    Time,
    Packet,
    Stash,
    const VE_ORDER: VeOrder,
    FS = stage::Standalone,
    W = Way8,
> = VectorTensor<'l, T, stage::FpToFxp, D, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, W>;

/// Tensor after clip operations.
pub type VectorClipTensor<
    'l,
    const T: Tu,
    D,
    Chip,
    Cluster,
    Slice,
    Time,
    Packet,
    Stash,
    const VE_ORDER: VeOrder,
    FS = stage::Standalone,
    W = Way8,
> = VectorTensor<'l, T, stage::Clip, D, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, W>;

/// Tensor after a tag write, which only a stream that never stashed makes.
pub type VectorTagWriteTensor<
    'l,
    const T: Tu,
    D,
    Chip,
    Cluster,
    Slice,
    Time,
    Packet,
    const VE_ORDER: VeOrder,
    FS = stage::Standalone,
    W = Way8,
> = VectorTensor<'l, T, stage::TagWrite, D, Chip, Cluster, Slice, Time, Packet, Fresh, VE_ORDER, FS, W>;

// ============================================================================
// Helper functions for applying operations with tag
// ============================================================================

/// Applies one VE pass: every cell takes the first filled slot of `operand` whose [`TagGuard`] its
/// `tag` satisfies, and `combine` runs once with that slot's operands. A cell no slot claims passes
/// through unchanged, and empty (`None`) slots contribute nothing.
///
/// The early return below is not an engine shortcut: first match is the hardware's rule, so a later
/// slot never re-combines a cell an earlier one claimed. See `BranchedOperand`.
///
/// Binary and ternary passes share this body because they share the slot layout ([`VeOperandLayout`]);
/// the arity shows up only as the `operand1` handed to `combine`. Stash data arrives as a `Tensor`,
/// already transposed, and is read by the rhs port when that port carries no register.
fn apply_slots<'l, D: VeScalar, Mapping: M, L: VeOperandLayout<'l, D, Mapping>>(
    data: &Tensor<D, Mapping>,
    tag: &Tensor<u8, Mapping>,
    operand: &L,
    stash_data: Option<&Tensor<D, Mapping>>,
    combine: impl Fn(D, D, L::Operand1) -> D + Sync,
) -> Tensor<D, Mapping> {
    // A slot's guard, and an immediate slot's rhs, are constants for the whole pass, so the per-cell
    // closure captures them by value instead of borrowing the operand or broadcasting the rhs to a
    // full tensor.
    let regs = operand
        .regs()
        .map(|slot| slot.map(|(guard, operand0, operand1)| (*guard, operand0, operand1)));
    let port = operand.port().map(|(guard, port, operand1)| {
        let rhs = match port {
            RfPort::External(register, _) => register,
            RfPort::Stash => stash_data.expect(
                "a stash operand reached the engine without a stashed tensor: use the `Stash` operand, whose \
                 `StashTransition` supplies it, not a hand-built slot",
            ),
        };
        (*guard, rhs, operand1)
    });
    // The port register feeds the port slot alone, so with no port the mainstream stands in for it
    // and the closure below never reads that argument.
    let port_rhs = port.map_or(data, |(_, rhs, _)| rhs);
    let port_slot = port.map(|(guard, _, operand1)| (guard, operand1));

    let inner = CurrentBackend::zip3_with(
        &data.inner,
        &port_rhs.inner,
        &tag.inner,
        move |cell, port_cell, raw_tag| {
            let bits = tag_bits(raw_tag);
            for (guard, operand0, operand1) in regs.iter().flatten() {
                if guard.admits(bits) {
                    return combine(cell, *operand0, *operand1);
                }
            }
            match port_slot {
                Some((guard, operand1)) if guard.admits(bits) => combine(cell, port_cell, operand1),
                _ => cell,
            }
        },
    );
    Tensor::from_inner(inner)
}

/// Applies a binary operation with branch-conditional execution: [`apply_slots`] with no `operand1`.
pub(super) fn apply_binary_op<D: VeScalar, Mapping: M>(
    data: &Tensor<D, Mapping>,
    tag: &Tensor<u8, Mapping>,
    op: impl Fn(D, D) -> D + Sync,
    operand: &BinaryBranchedOperand<'_, D, Mapping>,
    stash_data: Option<&Tensor<D, Mapping>>,
) -> Tensor<D, Mapping> {
    apply_slots(data, tag, operand, stash_data, |mainstream, rhs, ()| {
        op(mainstream, rhs)
    })
}

/// Applies a unary operation where `guard` matches, leaving every other cell alone.
///
/// A unary node has no slots, so there is no priority order to resolve: one guard either claims a cell
/// or does not. [`apply_slots`] is what the branched arities need instead.
pub(super) fn apply_unary_op_where<D: VeScalar, Mapping: M>(
    data: &Tensor<D, Mapping>,
    tag: &Tensor<u8, Mapping>,
    guard: TagGuard,
    op: impl Fn(D) -> D + Sync,
) -> Tensor<D, Mapping> {
    let inner = CurrentBackend::zip_with(&data.inner, &tag.inner, move |cell, raw_tag| {
        if guard.admits(tag_bits(raw_tag)) {
            op(cell)
        } else {
            cell
        }
    });
    Tensor::from_inner(inner)
}

/// Applies a ternary operation with branch-conditional execution: [`apply_slots`] with each slot's
/// own `operand1`, which the hardware selects per branch just like `operand0`. Ternary operations are
/// only supported for f32 tensors.
#[track_caller]
pub(super) fn apply_ternary_op<Mapping: M>(
    data: &Tensor<f32, Mapping>,
    tag: &Tensor<u8, Mapping>,
    op: impl Fn(f32, f32, f32) -> f32 + Sync,
    operand: &TernaryBranchedOperand<'_, f32, Mapping>,
    stash_data: Option<&Tensor<f32, Mapping>>,
) -> Tensor<f32, Mapping> {
    // Every ternary application passes through here, so the RF addend rule runs in one place.
    verify_ternary_immediate_budget(operand);
    apply_slots(data, tag, operand, stash_data, op)
}

// ============================================================================
// Logic operations (i32 only)
// ============================================================================

impl<
    'l,
    const T: Tu,
    S: CanTransitionTo<stage::Logic>,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    Stash: StashState,
    FS: stage::VeTensorContext,
    const VE_ORDER: VeOrder,
> VectorTensor<'l, T, S, i32, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, Way8>
{
    /// Logic binary operation (i32 only). Requires `Way8` mode. A [`Stash`](crate::prelude::Stash) operand reads
    /// the stash (read-once).
    #[primitive(VectorTensor::vector_logic)]
    pub fn vector_logic<Op>(
        self,
        op: LogicBinaryOpI32,
        operand: Op,
    ) -> VectorLogicTensor<'l, T, i32, Chip, Cluster, Slice, Time, Packet, Op::Next, VE_ORDER, FS>
    where
        Op: IntoBranchedOperand<'l, i32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stash, i32, Way8>,
    {
        self.do_binary::<stage::Logic, Op>(op, None, operand)
    }

    /// Logic binary operation with explicit mode (i32 only). Requires `Way8` mode.
    #[primitive(VectorTensor::vector_logic_with_mode)]
    pub fn vector_logic_with_mode<Op>(
        self,
        op: LogicBinaryOpI32,
        mode: BinaryArgMode,
        operand: Op,
    ) -> VectorLogicTensor<'l, T, i32, Chip, Cluster, Slice, Time, Packet, Op::Next, VE_ORDER, FS>
    where
        Op: IntoBranchedOperand<'l, i32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stash, i32, Way8>,
    {
        self.do_binary::<stage::Logic, Op>(op, Some(mode), operand)
    }
}

// ============================================================================
// Logic operations (f32 only)
// ============================================================================

impl<
    'l,
    const T: Tu,
    S: CanTransitionTo<stage::Logic>,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    Stash: StashState,
    FS: stage::VeTensorContext,
    const VE_ORDER: VeOrder,
> VectorTensor<'l, T, S, f32, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, Way8>
{
    /// Logic binary operation (f32 only). Requires `Way8` mode. A [`Stash`](crate::prelude::Stash) operand reads
    /// the stash (read-once).
    #[primitive(VectorTensor::vector_logic)]
    pub fn vector_logic<Op>(
        self,
        op: LogicBinaryOpF32,
        operand: Op,
    ) -> VectorLogicTensor<'l, T, f32, Chip, Cluster, Slice, Time, Packet, Op::Next, VE_ORDER, FS>
    where
        Op: IntoBranchedOperand<'l, f32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stash, f32, Way8>,
    {
        self.do_binary::<stage::Logic, Op>(op, None, operand)
    }

    /// Logic binary operation with explicit mode (f32 only). Requires `Way8` mode.
    #[primitive(VectorTensor::vector_logic_with_mode)]
    pub fn vector_logic_with_mode<Op>(
        self,
        op: LogicBinaryOpF32,
        mode: BinaryArgMode,
        operand: Op,
    ) -> VectorLogicTensor<'l, T, f32, Chip, Cluster, Slice, Time, Packet, Op::Next, VE_ORDER, FS>
    where
        Op: IntoBranchedOperand<'l, f32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stash, f32, Way8>,
    {
        self.do_binary::<stage::Logic, Op>(op, Some(mode), operand)
    }
}

// ============================================================================
// Fixed-point operations (i32 only)
// ============================================================================

impl<
    'l,
    const T: Tu,
    S: CanTransitionTo<stage::Fxp>,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    Stash: StashState,
    FS: stage::VeTensorContext,
    const VE_ORDER: VeOrder,
> VectorTensor<'l, T, S, i32, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, Way8>
{
    /// Fixed-point binary operation (i32 only). Requires `Way8` mode. A [`Stash`](crate::prelude::Stash) operand
    /// reads the stash (read-once).
    #[primitive(VectorTensor::vector_fxp)]
    pub fn vector_fxp<Op>(
        self,
        op: FxpBinaryOp,
        operand: Op,
    ) -> VectorFxpTensor<'l, T, i32, Chip, Cluster, Slice, Time, Packet, Op::Next, VE_ORDER, FS>
    where
        Op: IntoBranchedOperand<'l, i32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stash, i32, Way8>,
    {
        self.do_binary::<stage::Fxp, Op>(op, None, operand)
    }

    /// Fixed-point binary operation with explicit mode (i32 only). Requires `Way8` mode.
    #[primitive(VectorTensor::vector_fxp_with_mode)]
    pub fn vector_fxp_with_mode<Op>(
        self,
        op: FxpBinaryOp,
        mode: BinaryArgMode,
        operand: Op,
    ) -> VectorFxpTensor<'l, T, i32, Chip, Cluster, Slice, Time, Packet, Op::Next, VE_ORDER, FS>
    where
        Op: IntoBranchedOperand<'l, i32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stash, i32, Way8>,
    {
        self.do_binary::<stage::Fxp, Op>(op, Some(mode), operand)
    }
}

// ============================================================================
// FxpToFp conversion (i32 -> f32)
// ============================================================================

impl<
    'l,
    const T: Tu,
    S: CanTransitionTo<stage::FxpToFp>,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    Stash: StashState,
    FS: stage::VeTensorContext,
    const VE_ORDER: VeOrder,
> VectorTensor<'l, T, S, i32, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, Way8>
{
    /// Converts i32 to f32. Requires `Way8` mode.
    #[primitive(VectorTensor::vector_fxp_to_fp)]
    pub fn vector_fxp_to_fp(
        self,
        int_width: u32,
    ) -> VectorFxpToFpTensor<'l, T, f32, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS> {
        let op = FxpToFp::new(int_width);
        let op_fn = op.op_fn();

        let result = self.inner().map(&op_fn);

        let (device, _inner, tag, ve_state, tag_write) = self.into_parts_with_tag_write();
        VectorFxpToFpTensor::from_parts(device, result, tag, ve_state, tag_write)
    }
}

// ============================================================================
// Narrow operations (split / clip)
// ============================================================================

impl<
    'l,
    const T: Tu,
    S: CanTransitionTo<stage::Narrow>,
    D: VeScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    Stash: StashState,
    FS: stage::VeTensorContext,
    const VE_ORDER: VeOrder,
> VectorTensor<'l, T, S, D, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, Way8>
{
    /// Narrow layer (split). Requires `Way8` mode.
    ///
    /// Takes an 8-element packet, splits it into front 4 + back 4.
    /// The factor of 2 goes into Time, and the output is `Way4` with 4-element packets.
    /// Output: `Time2 = Time × 2`, `Packet2` = front 4 of Packet (size 4).
    #[primitive(VectorTensor::vector_narrow_split)]
    pub fn vector_narrow_split<Time2: M, Packet2: M>(
        self,
    ) -> VectorNarrowTensor<'l, T, D, Chip, Cluster, Slice, Time2, Packet2, Stash, VE_ORDER, FS, Way4> {
        verify_vector_narrow_split::<Time, Packet, Time2, Packet2>();

        let (device, inner, tag, ve_state, tag_write) = self.into_parts_with_tag_write();

        let split_inner = inner.transpose::<VeTensorShape<Chip, Cluster, Slice, Time2, Packet2>>(true);
        let split_eid = tag.transpose::<VeTensorShape<Chip, Cluster, Slice, Time2, Packet2>>(true);

        VectorNarrowTensor::from_parts(device, split_inner, split_eid, ve_state, tag_write)
    }
}

// ============================================================================
// vector_narrow_trim: strip back-4 dummy from Packet 8 → 4 (type-only, no-op at hardware level)
// ============================================================================

impl<
    'l,
    const T: Tu,
    S: CanTransitionTo<stage::Narrow>,
    D: VeScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    Stash: StashState,
    FS: stage::VeTensorContext,
    const VE_ORDER: VeOrder,
> VectorTensor<'l, T, S, D, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, Way8>
{
    /// Strip the back-4 dummy lanes from an 8-element packet, yielding a 4-element packet.
    /// Transitions from `Way8` to `Way4` mode and enters the `Narrow` stage.
    ///
    /// This is a type-system-only operation — no hardware instruction is emitted.
    /// Use this when the back 4 lanes are already padding (≤ 4 real elements).
    /// For packets with > 4 real elements, use `vector_narrow_split()` instead.
    #[primitive(VectorTensor::vector_narrow_trim)]
    pub fn vector_narrow_trim<Packet2: M>(
        self,
    ) -> VectorNarrowTensor<'l, T, D, Chip, Cluster, Slice, Time, Packet2, Stash, VE_ORDER, FS, Way4> {
        verify_vector_narrow_trim::<Packet, Packet2>();

        let (device, inner, tag, ve_state, tag_write) = self.into_parts_with_tag_write();

        let stripped = inner.transpose::<VeTensorShape<Chip, Cluster, Slice, Time, Packet2>>(true);
        let stripped_eid = tag.transpose::<VeTensorShape<Chip, Cluster, Slice, Time, Packet2>>(true);

        VectorNarrowTensor::from_parts(device, stripped, stripped_eid, ve_state, tag_write)
    }
}

// ============================================================================
// Floating-point operations (f32 only)
// ============================================================================

impl<
    'l,
    const T: Tu,
    S: CanTransitionTo<stage::Fp>,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    Stash: StashState,
    FS: stage::VeTensorContext,
    const VE_ORDER: VeOrder,
> VectorTensor<'l, T, S, f32, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, Way4>
{
    /// Fp unary operation (f32 only), applied where its guard matches.
    ///
    /// Takes the op bare to run everywhere, or paired with a [`TagGuard`] to run on the elements that
    /// guard admits:
    ///
    /// ```ignore
    /// tensor.vector_fp_unary(FpUnaryOp::Sigmoid)                   // everywhere
    /// tensor.vector_fp_unary((negative, FpUnaryOp::Sigmoid))       // where `negative` matches
    /// ```
    ///
    /// One method rather than two because that is how the binary and logic ops read: an operand is
    /// bare or it is a [`Branched`](crate::engine::vector::operand::Branched) layout, and the bare one
    /// means [`TagGuard::all`]. A unary op has no operand to carry the guard, so the pairing goes on
    /// the op.
    #[primitive(VectorTensor::vector_fp_unary)]
    pub fn vector_fp_unary<Op: IntoGuardedUnaryOp>(
        mut self,
        op: Op,
    ) -> VectorFpTensor<'l, T, f32, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS> {
        let (guard, op) = op.into_guarded_unary_op();
        self.ve_state_mut().use_alu(op.alu());
        let result = apply_unary_op_where(self.inner(), self.tag(), guard, op.unary_op_fn());
        let (device, _inner, tag, ve_state, tag_write) = self.into_parts_with_tag_write();
        VectorFpTensor::from_parts(device, result, tag, ve_state, tag_write)
    }

    /// Fp binary operation (f32 only). The operand is a const, a VRF view (`vrf.view()`), or
    /// [`Stash`](crate::prelude::Stash); the return typestate follows its [`StashTransition`].
    #[primitive(VectorTensor::vector_fp_binary)]
    pub fn vector_fp_binary<Op>(
        self,
        op: FpBinaryOp,
        operand: Op,
    ) -> VectorFpTensor<'l, T, f32, Chip, Cluster, Slice, Time, Packet, Op::Next, VE_ORDER, FS>
    where
        Op: IntoBranchedOperand<'l, f32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stash, f32, Way4>,
    {
        self.do_binary::<stage::Fp, Op>(op, None, operand)
    }

    /// Fp binary operation with explicit mode (f32 only). See [`vector_fp_binary`](Self::vector_fp_binary).
    #[primitive(VectorTensor::vector_fp_binary_with_mode)]
    pub fn vector_fp_binary_with_mode<Op>(
        self,
        op: FpBinaryOp,
        mode: BinaryArgMode,
        operand: Op,
    ) -> VectorFpTensor<'l, T, f32, Chip, Cluster, Slice, Time, Packet, Op::Next, VE_ORDER, FS>
    where
        Op: IntoBranchedOperand<'l, f32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stash, f32, Way4>,
    {
        self.do_binary::<stage::Fp, Op>(op, Some(mode), operand)
    }

    /// Fp ternary operation (f32 only).
    ///
    /// # Example
    /// ```ignore
    /// // FmaF: result = data * operand0 + operand1; operand0 may be const/VRF, or Stash to read
    /// // the stash: tensor.vector_fp_ternary(FpTernaryOp::FmaF, (Stash, 3.0f32))
    /// tensor.vector_fp_ternary(FpTernaryOp::FmaF, (2.0f32, 3.0f32))
    /// ```
    #[primitive(VectorTensor::vector_fp_ternary)]
    pub fn vector_fp_ternary<Op>(
        self,
        op: FpTernaryOp,
        operands: Op,
    ) -> VectorFpTensor<'l, T, f32, Chip, Cluster, Slice, Time, Packet, Op::Next, VE_ORDER, FS>
    where
        Op: IntoTernaryOperand<'l, f32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stash, f32, Way4>,
    {
        self.vector_fp_ternary_with_mode(op, TernaryArgMode::Mode012, operands)
    }

    /// Fp ternary operation with explicit mode (f32 only). A `(Stash, c)` operand reads the
    /// stash (read-once) as operand0.
    #[primitive(VectorTensor::vector_fp_ternary_with_mode)]
    pub fn vector_fp_ternary_with_mode<Op>(
        mut self,
        op: FpTernaryOp,
        mode: TernaryArgMode,
        operands: Op,
    ) -> VectorFpTensor<'l, T, f32, Chip, Cluster, Slice, Time, Packet, Op::Next, VE_ORDER, FS>
    where
        Op: IntoTernaryOperand<'l, f32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stash, f32, Way4>,
    {
        let stash_data = Op::stashed(self.ve_state());
        let operands = operands.into_ternary_operand();
        self.ve_state_mut().use_alu(op.alu());
        let op_fn = op.ternary_op_fn(Some(mode));
        let result = apply_ternary_op(self.inner(), self.tag(), op_fn, &operands, stash_data.as_ref());
        let (device, _inner, tag, ve_state, tag_write) = self.into_parts_with_tag_write();
        let data = VeTensorData {
            inner: result,
            tag,
            ve_state,
            _stage: PhantomData,
            _filter_state: PhantomData,
        }
        .apply_stash_transition::<Op>();
        VectorFpTensor::from_ctx_and_data(device, data, tag_write)
    }
}

// ============================================================================
// Intra-slice reduce operations
// ============================================================================

/// Verifies that all reduced axes (quotient of input / output shape) match the expected ident.
fn verify_reduce_label(time: Mapping, packet: Mapping, out_time: Mapping, out_packet: Mapping, reduce_label: &Ident) {
    config_reduce_label(ReduceLabelInput {
        in_time: time,
        in_packet: packet,
        out_time,
        out_packet,
        reduce_label: *reduce_label,
    })
    .unwrap_or_else(|message| panic!("{message}"));
}

/// Reduces the tag tensor as the device does: a reduced element keeps the tag of the first position
/// of the last flit it covers.
fn reduce_tag<Chip: M, Cluster: M, Slice: M, Time: M, Packet: M, OutTime: M, OutPacket: M>(
    tag: Tensor<u8, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>,
) -> Tensor<u8, VeTensorShape<Chip, Cluster, Slice, OutTime, OutPacket>> {
    // Rank each tag by its flit, then by its position counted from the end, so the maximum is the
    // first position of the last flit; the tag rides in the low bits.
    const TAG_BITS: u32 = 4;
    const TAG_MASK: i32 = (1 << TAG_BITS) - 1;
    let ranked = tag
        .into_vec()
        .into_iter()
        .enumerate()
        .map(|(index, tag)| {
            assert!(i32::from(tag) <= TAG_MASK, "a tag holds {TAG_BITS} bits, got {tag}");
            let position = index % Packet::SIZE;
            let flit = index / Packet::SIZE % Time::SIZE;
            let rank = flit * Packet::SIZE + (Packet::SIZE - 1 - position);
            i32::try_from(rank << TAG_BITS).expect("a slice's flits number far below 2^27") | i32::from(tag)
        })
        .collect::<Vec<_>>();
    Tensor::<i32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>::from_vec(ranked)
        .reduce::<VeTensorShape<Chip, Cluster, Slice, OutTime, OutPacket>>(i32::max, -1, false)
        .map(|ranked| u8::try_from(ranked.max(0) & TAG_MASK).expect("a masked tag fits u8"))
}

// ANCHOR: intra_slice_reduce_i32
impl<
    'l,
    const T: Tu,
    S: CanTransitionTo<stage::IntraSliceReduce>,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    Stash: StashState,
    const VE_ORDER: VeOrder,
> VectorTensor<'l, T, S, i32, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, stage::Standalone, Way4>
{
    /// Intra-slice reduce operation (i32). `Standalone` only: the reducer takes no group
    /// condition, so a stream that went through `vector_intra_slice_unzip` has no reduce.
    #[primitive(VectorTensor::vector_intra_slice_reduce)]
    pub fn vector_intra_slice_reduce<Reduce: AxisName, OutTime: M, OutPacket: M>(
        mut self,
        op: IntraSliceReduceOpI32,
    ) -> VectorIntraSliceReduceTensor<
        'l,
        T,
        i32,
        Chip,
        Cluster,
        Slice,
        OutTime,
        OutPacket,
        Stash,
        VE_ORDER,
        stage::Standalone,
        Way4,
    >
// ANCHOR_END: intra_slice_reduce_i32
    {
        self.ve_state_mut().use_alu(op.alu());
        let (device, inner, tag, ve_state, tag_write) = self.into_parts_with_tag_write();
        verify_reduce_label(
            Time::to_value(),
            Packet::to_value(),
            OutTime::to_value(),
            OutPacket::to_value(),
            &Reduce::NAME,
        );
        let reduced_inner = inner.reduce::<VeTensorShape<Chip, Cluster, Slice, OutTime, OutPacket>>(
            op.reduce_fn(),
            op.identity(),
            false,
        );
        let reduced_eid = reduce_tag::<Chip, Cluster, Slice, Time, Packet, OutTime, OutPacket>(tag);
        VectorIntraSliceReduceTensor::from_parts(device, reduced_inner, reduced_eid, ve_state, tag_write)
    }
}

// ANCHOR: intra_slice_reduce_f32
impl<
    'l,
    const T: Tu,
    S: CanTransitionTo<stage::IntraSliceReduce>,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    Stash: StashState,
    const VE_ORDER: VeOrder,
> VectorTensor<'l, T, S, f32, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, stage::Standalone, Way4>
{
    /// Intra-slice reduce operation (f32). `Standalone` only: the reducer takes no group
    /// condition, so a stream that went through `vector_intra_slice_unzip` has no reduce.
    ///
    /// ```compile_fail,E0599
    /// # #![feature(adt_const_params)]
    /// use furiosa_opt_std::prelude::*;
    /// axes![A = 2048, B = 2, I = 2, R = 8];
    /// # fn main() -> Result<(), Error> {
    /// let mut device = Device::new(Topology { chips: 1, pes: 1 })?;
    /// let input: CollectTensor<'_, _, i32, m![1], m![B], m![A / 8], m![R, I], m![A % 8]> =
    ///     CollectTensor::new(&mut device.main, Tensor::zero());
    /// let _zipped_reduce = input
    ///     .vector_init()
    ///     .vector_intra_slice_unzip::<I, m![R]>()
    ///     .vector_fxp_to_fp(31)
    ///     .vector_narrow_split::<m![R, A / 4 % 2], m![A % 4]>()
    ///     .vector_fp_zip(FpBinaryOp::MulF(FpMulAlu::Mul0))
    ///     .vector_intra_slice_reduce::<R, m![A / 4 % 2], m![A % 4]>(IntraSliceReduceOpF32::Add);
    /// #
    /// # Ok(())
    /// # }
    /// ```
    #[primitive(VectorTensor::vector_intra_slice_reduce)]
    pub fn vector_intra_slice_reduce<Reduce: AxisName, OutTime: M, OutPacket: M>(
        mut self,
        op: IntraSliceReduceOpF32,
    ) -> VectorIntraSliceReduceTensor<
        'l,
        T,
        f32,
        Chip,
        Cluster,
        Slice,
        OutTime,
        OutPacket,
        Stash,
        VE_ORDER,
        stage::Standalone,
        Way4,
    >
// ANCHOR_END: intra_slice_reduce_f32
    {
        self.ve_state_mut().use_alu(op.alu());
        let (device, inner, tag, ve_state, tag_write) = self.into_parts_with_tag_write();
        verify_reduce_label(
            Time::to_value(),
            Packet::to_value(),
            OutTime::to_value(),
            OutPacket::to_value(),
            &Reduce::NAME,
        );
        let reduced_inner = inner.reduce::<VeTensorShape<Chip, Cluster, Slice, OutTime, OutPacket>>(
            op.reduce_fn(),
            op.identity(),
            false,
        );
        let reduced_eid = reduce_tag::<Chip, Cluster, Slice, Time, Packet, OutTime, OutPacket>(tag);
        VectorIntraSliceReduceTensor::from_parts(device, reduced_inner, reduced_eid, ve_state, tag_write)
    }
}

// ============================================================================
// FpDiv operations
// ============================================================================

impl<
    'l,
    const T: Tu,
    S: CanTransitionTo<stage::FpDiv>,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    Stash: StashState,
    FS: stage::VeTensorContext,
    const VE_ORDER: VeOrder,
> VectorTensor<'l, T, S, f32, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, Way4>
{
    /// Floating-point division. The fp-div ALU only supports a single op (`DivF`), so the
    /// operation enum is implicit; only operand and mode are user-facing. Like `vector_fp_binary`,
    /// a [`Stash`](crate::prelude::Stash) divisor reads the stash and the return typestate follows
    /// its [`StashTransition`] (read-once).
    #[primitive(VectorTensor::vector_fp_div)]
    pub fn vector_fp_div<Op>(
        self,
        operand: Op,
    ) -> VectorFpDivTensor<'l, T, f32, Chip, Cluster, Slice, Time, Packet, Op::Next, VE_ORDER, FS, Way4>
    where
        Op: IntoBranchedOperand<'l, f32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stash, f32, Way4>,
    {
        self.do_binary::<stage::FpDiv, Op>(FpDivBinaryOp::DivF, None, operand)
    }

    /// Floating-point division with explicit mode. See [`vector_fp_div`](Self::vector_fp_div).
    #[primitive(VectorTensor::vector_fp_div_with_mode)]
    pub fn vector_fp_div_with_mode<Op>(
        self,
        mode: BinaryArgMode,
        operand: Op,
    ) -> VectorFpDivTensor<'l, T, f32, Chip, Cluster, Slice, Time, Packet, Op::Next, VE_ORDER, FS, Way4>
    where
        Op: IntoBranchedOperand<'l, f32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stash, f32, Way4>,
    {
        self.do_binary::<stage::FpDiv, Op>(FpDivBinaryOp::DivF, Some(mode), operand)
    }
}

// ============================================================================
// Widen operations (concat / pad)
// ============================================================================

impl<
    'l,
    const T: Tu,
    S: CanTransitionTo<stage::Widen>,
    D: VeScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    Stash: StashState,
    FS: stage::VeTensorContext,
    const VE_ORDER: VeOrder,
> VectorTensor<'l, T, S, D, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, Way4>
{
    /// Widen layer (concat). Requires `Way4` mode.
    ///
    /// Reverse of split. Takes 4-element packets from 2 consecutive time steps,
    /// merges them into one 8-element packet and transitions to `Way8`.
    /// `Time2 = Time / 2`, `Packet2` = Packet combined with factor of 2 from Time.
    #[primitive(VectorTensor::vector_widen_concat)]
    pub fn vector_widen_concat<Time2: M, Packet2: M>(
        self,
    ) -> VectorWidenTensor<'l, T, D, Chip, Cluster, Slice, Time2, Packet2, Stash, VE_ORDER, FS, Way8> {
        verify_vector_widen_concat::<Time, Packet, Time2, Packet2>();

        let (device, inner, tag, ve_state, tag_write) = self.into_parts_with_tag_write();

        let concat_inner = inner.transpose::<VeTensorShape<Chip, Cluster, Slice, Time2, Packet2>>(true);
        let concat_eid = tag.transpose::<VeTensorShape<Chip, Cluster, Slice, Time2, Packet2>>(true);

        VectorWidenTensor::from_parts(device, concat_inner, concat_eid, ve_state, tag_write)
    }
}

// ============================================================================
// vector_widen_pad: pad Packet 4 → 8 with dummy (type-only, no-op at hardware level)
// ============================================================================

impl<
    'l,
    const T: Tu,
    S: CanTransitionTo<stage::Widen>,
    D: VeScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    Stash: StashState,
    FS: stage::VeTensorContext,
    const VE_ORDER: VeOrder,
> VectorTensor<'l, T, S, D, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, Way4>
{
    /// Pad a 4-element packet back to 8 by adding dummy lanes.
    /// Transitions from `Way4` to `Way8` mode and enters the `Widen` stage.
    ///
    /// This is a type-system-only operation — no hardware instruction is emitted.
    /// Reverse of `vector_narrow_trim`. Use this when no time-dimension merging is needed.
    /// For merging split time steps back, use `vector_widen_concat()` instead.
    #[primitive(VectorTensor::vector_widen_pad)]
    pub fn vector_widen_pad<Packet2: M>(
        self,
    ) -> VectorWidenTensor<'l, T, D, Chip, Cluster, Slice, Time, Packet2, Stash, VE_ORDER, FS, Way8> {
        verify_vector_widen_pad::<Packet, Packet2>();

        let (device, inner, tag, ve_state, tag_write) = self.into_parts_with_tag_write();

        let padded = inner.transpose::<VeTensorShape<Chip, Cluster, Slice, Time, Packet2>>(true);
        let padded_eid = tag.transpose::<VeTensorShape<Chip, Cluster, Slice, Time, Packet2>>(true);

        VectorWidenTensor::from_parts(device, padded, padded_eid, ve_state, tag_write)
    }
}

// ============================================================================
// FpToFxp conversion (f32 -> i32)
// ============================================================================

impl<
    'l,
    const T: Tu,
    S: CanTransitionTo<stage::FpToFxp>,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    Stash: StashState,
    FS: stage::VeTensorContext,
    const VE_ORDER: VeOrder,
> VectorTensor<'l, T, S, f32, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, Way8>
{
    /// Converts f32 to i32. Requires `Way8` mode.
    #[primitive(VectorTensor::vector_fp_to_fxp)]
    pub fn vector_fp_to_fxp(
        self,
        int_width: u32,
    ) -> VectorFpToFxpTensor<'l, T, i32, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS> {
        let op = FpToFxp::new(int_width);
        let op_fn = op.op_fn();
        let result = self.inner().map(&op_fn);

        let (device, _inner, tag, ve_state, tag_write) = self.into_parts_with_tag_write();
        VectorFpToFxpTensor::from_parts(device, result, tag, ve_state, tag_write)
    }
}

// ============================================================================
// Clip operations (i32 only)
// ============================================================================

impl<
    'l,
    const T: Tu,
    S: CanTransitionTo<stage::Clip>,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    Stash: StashState,
    FS: stage::VeTensorContext,
    const VE_ORDER: VeOrder,
> VectorTensor<'l, T, S, i32, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, Way8>
{
    /// Clip binary operation (i32 only). Requires `Way8` mode. A [`Stash`](crate::prelude::Stash) operand reads
    /// the stash (read-once).
    #[primitive(VectorTensor::vector_clip)]
    pub fn vector_clip<Op>(
        self,
        op: ClipBinaryOpI32,
        operand: Op,
    ) -> VectorClipTensor<'l, T, i32, Chip, Cluster, Slice, Time, Packet, Op::Next, VE_ORDER, FS>
    where
        Op: IntoBranchedOperand<'l, i32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stash, i32, Way8>,
    {
        self.do_binary::<stage::Clip, Op>(op, None, operand)
    }

    /// Clip binary operation with explicit mode (i32 only). Requires `Way8` mode.
    #[primitive(VectorTensor::vector_clip_with_mode)]
    pub fn vector_clip_with_mode<Op>(
        self,
        op: ClipBinaryOpI32,
        mode: BinaryArgMode,
        operand: Op,
    ) -> VectorClipTensor<'l, T, i32, Chip, Cluster, Slice, Time, Packet, Op::Next, VE_ORDER, FS>
    where
        Op: IntoBranchedOperand<'l, i32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stash, i32, Way8>,
    {
        self.do_binary::<stage::Clip, Op>(op, Some(mode), operand)
    }
}

// ============================================================================
// Clip operations (f32 only)
// ============================================================================

impl<
    'l,
    const T: Tu,
    S: CanTransitionTo<stage::Clip>,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    Stash: StashState,
    FS: stage::VeTensorContext,
    const VE_ORDER: VeOrder,
> VectorTensor<'l, T, S, f32, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, Way8>
{
    /// Clip binary operation (f32 only). Requires `Way8` mode. A [`Stash`](crate::prelude::Stash) operand reads
    /// the stash (read-once).
    #[primitive(VectorTensor::vector_clip)]
    pub fn vector_clip<Op>(
        self,
        op: ClipBinaryOpF32,
        operand: Op,
    ) -> VectorClipTensor<'l, T, f32, Chip, Cluster, Slice, Time, Packet, Op::Next, VE_ORDER, FS>
    where
        Op: IntoBranchedOperand<'l, f32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stash, f32, Way8>,
    {
        self.do_binary::<stage::Clip, Op>(op, None, operand)
    }

    /// Clip binary operation with explicit mode (f32 only). Requires `Way8` mode.
    #[primitive(VectorTensor::vector_clip_with_mode)]
    pub fn vector_clip_with_mode<Op>(
        self,
        op: ClipBinaryOpF32,
        mode: BinaryArgMode,
        operand: Op,
    ) -> VectorClipTensor<'l, T, f32, Chip, Cluster, Slice, Time, Packet, Op::Next, VE_ORDER, FS>
    where
        Op: IntoBranchedOperand<'l, f32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stash, f32, Way8>,
    {
        self.do_binary::<stage::Clip, Op>(op, Some(mode), operand)
    }
}

// ============================================================================
// Filter operations
// ============================================================================

impl<
    'l,
    const T: Tu,
    S: CanTransitionTo<stage::Filter>,
    D: VeScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    Stash: StashState,
    const VE_ORDER: VeOrder,
> VectorTensor<'l, T, S, D, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, stage::Standalone, Way8>
{
    /// Packs the elements `guard` admits into `Time2` × `Packet2`; each slice emits only the
    /// packets its survivors fill.
    #[primitive(VectorTensor::vector_filter_by_tag)]
    // ANCHOR: vector_filter_by_tag
    pub fn vector_filter_by_tag<Time2: M, Packet2: M>(
        self,
        guard: TagGuard,
    ) -> VectorFilterTensor<'l, T, D, Chip, Cluster, Slice, Time2, Packet2, CurrentBackend, TagFiltered>
    where
        S: stage::CarriesTag,
    {
        // ANCHOR_END: vector_filter_by_tag
        let layouts = FilterInput {
            in_time: Time::to_value(),
            in_packet: Packet::to_value(),
            out_time: Time2::to_value(),
            out_packet: Packet2::to_value(),
        };
        config_filter_by_tag(layouts, &<m![{ Chip }, { Cluster }]>::to_value())
            .unwrap_or_else(|error| panic!("{error}"));
        let (device, inner, tag, _, tag_write) = self.into_parts_with_tag_write();
        let input_elements = Time::SIZE * Packet::SIZE;
        let tags = tag.into_vec().into_iter().map(tag_bits).collect::<Vec<_>>();
        VectorFilterTensor::select(device, &inner.into_vec(), &tags, input_elements, guard, tag_write)
    }

    /// Keeps the packet positions `BITMAP` names (bit `i` is position `i`) of every packet and packs
    /// them into `Time2` × `Packet2`, which names them with the stream's own axes or with new ones.
    #[primitive(VectorTensor::vector_filter_by_bitmap)]
    // ANCHOR: vector_filter_by_bitmap
    pub fn vector_filter_by_bitmap<const BITMAP: u8, Time2: M, Packet2: M>(
        self,
    ) -> VectorFilterTensor<'l, T, D, Chip, Cluster, Slice, Time2, Packet2> {
        // ANCHOR_END: vector_filter_by_bitmap
        let bitmap = CollectBitmap::from(BITMAP);
        let layouts = FilterInput {
            in_time: Time::to_value(),
            in_packet: Packet::to_value(),
            out_time: Time2::to_value(),
            out_packet: Packet2::to_value(),
        };
        config_filter_by_bitmap(layouts, bitmap).unwrap_or_else(|error| panic!("{error}"));
        let (device, inner, _, _, tag_write) = self.into_parts_with_tag_write();
        // A bitmap names packet positions rather than axes, so the kept elements move by position.
        VectorFilterTensor::keep(device, &inner.into_vec(), Time::SIZE * Packet::SIZE, bitmap, tag_write)
    }
}

// ============================================================================
// Reinterpret (no hardware, so no stage)
// ============================================================================

impl<
    'l,
    const T: Tu,
    S: stage::Stage<OutputWay = W>,
    D: VeScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    Stash: StashState,
    FS: stage::VeTensorContext,
    W: Way,
    const VE_ORDER: VeOrder,
> VectorTensor<'l, T, S, D, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, W>
{
    /// Rereads the stream's bits as `D2`, so `1.0f32` becomes `0x3f80_0000`. Emits no instruction and
    /// claims no ALU, so it holds the stage and `Way` and may sit anywhere in the chain.
    #[primitive(VectorTensor::vector_reinterpret)]
    pub fn vector_reinterpret<D2: VeScalar>(
        self,
    ) -> VectorTensor<'l, T, S, D2, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, W> {
        let op_fn = HasConversionOp::<D, D2>::conversion_op_fn(&Reinterpret);
        let result = self.inner().map(&op_fn);
        let (device, _inner, tag, ve_state, tag_write) = self.into_parts_with_tag_write();
        VectorTensor::from_parts(device, result, tag, ve_state, tag_write)
    }
}

#[cfg(test)]
mod tests {
    use furiosa_opt_common_ir::{BitReq, BranchedOperand, Cmp, TagGuard};

    use super::*;
    use crate::engine::CollectTensor;
    use crate::engine::vector::TagMode;
    use crate::scalar::bf16;
    use crate::tensor::memory::DmTensor;

    /// A reduced element keeps the tag of the first position of the last flit it covers, as measured
    /// on the device for a sum over flits and for a sum inside a packet.
    #[test]
    fn a_reduced_element_keeps_the_first_position_of_its_last_flit() {
        axes![T2 = 2, P4 = 4];
        type Unit = m![1];
        // Flit `t`, position `p` is tagged `t * 4 + p`, so each tag names its element.
        let tags = || Tensor::<u8, VeTensorShape<Unit, Unit, Unit, m![T2], m![P4]>>::from_vec(0..8);
        let over_flits = reduce_tag::<Unit, Unit, Unit, m![T2], m![P4], Unit, m![P4]>(tags());
        assert_eq!(over_flits.into_vec(), [4, 5, 6, 7]);
        let in_packet = reduce_tag::<Unit, Unit, Unit, m![T2], m![P4], m![T2], m![1 # 4]>(tags()).into_vec();
        assert_eq!((in_packet[0], in_packet[4]), (0, 4));
        let both = reduce_tag::<Unit, Unit, Unit, m![T2], m![P4], Unit, m![1 # 4]>(tags()).into_vec();
        assert_eq!(both[0], 4);
    }

    /// One branch per element, so a cell an earlier slot claimed is not combined again by a later one.
    /// `Max` makes the difference visible: applying both slots to cell 0 would give `max(0, 10, 50) = 50`
    /// where first match gives `max(0, 10) = 10`.
    ///
    /// Bit 2 set is "negative" in the tag mode `ve_elementwise_branched` uses.
    #[test]
    fn an_overlapping_later_slot_does_not_recombine_a_claimed_cell() {
        axes![A = 4];
        let negative = TagGuard::matches([BitReq::Ignore, BitReq::Ignore, BitReq::One, BitReq::Ignore]);
        let data = Tensor::<i32, m![A]>::from_vec([0, 0, 0, 0]);
        let tag = Tensor::<u8, m![A]>::from_vec([0b0100, 0b0000, 0b0100, 0b0000]);
        let register = Tensor::<i32, m![A]>::from_vec([50, 50, 50, 50]);
        let operand: BinaryBranchedOperand<'_, i32, m![A]> = BranchedOperand::try_from_slots(
            [Some((negative, 10)), None, None],
            Some((TagGuard::all(), RfPort::External(register, PhantomData))),
        )
        .unwrap();

        let out = apply_binary_op(&data, &tag, |a, b| a.max(b), &operand, None);

        // Cells 0 and 2 match `negative` and stop at reg0; cells 1 and 3 fall through to the port.
        assert_eq!(out.into_vec(), vec![10, 50, 10, 50]);
    }

    /// A guarded unary touches the cells its guard claims and leaves the rest, which is the whole of
    /// what a guard means on a node with no slots to place it in.
    ///
    /// `vector_fp_unary` is this with `TagGuard::all`, so the unguarded form is covered by the same
    /// path rather than a second one.
    #[test]
    fn a_guarded_unary_leaves_unclaimed_cells_alone() {
        axes![A = 4];
        let negative = TagGuard::matches([BitReq::Ignore, BitReq::Ignore, BitReq::One, BitReq::Ignore]);
        let data = Tensor::<i32, m![A]>::from_vec([1, 2, 3, 4]);
        let tag = Tensor::<u8, m![A]>::from_vec([0b0100, 0b0000, 0b0100, 0b0000]);

        let guarded = apply_unary_op_where(&data, &tag, negative, |v| v * 10);
        assert_eq!(guarded.into_vec(), vec![10, 2, 30, 4]);

        let everywhere = apply_unary_op_where(&data, &tag, TagGuard::all(), |v| v * 10);
        assert_eq!(everywhere.into_vec(), vec![10, 20, 30, 40]);
    }

    /// A cell no slot claims passes through untouched, which is what makes a guarded pass a partial
    /// update rather than a whole-tensor one.
    #[test]
    fn a_cell_no_slot_claims_passes_through() {
        axes![A = 2];
        let only_bit0 = TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);
        let data = Tensor::<i32, m![A]>::from_vec([7, 7]);
        let tag = Tensor::<u8, m![A]>::from_vec([0b0001, 0b0000]);
        let operand: BinaryBranchedOperand<'_, i32, m![A]> =
            BranchedOperand::try_from_slots([Some((only_bit0, 1)), None, None], None).unwrap();

        let out = apply_binary_op(&data, &tag, |a, b| a + b, &operand, None);

        assert_eq!(out.into_vec(), vec![8, 7]);
    }

    /// An empty layout leaves the stream alone entirely.
    #[test]
    fn an_empty_layout_leaves_the_stream_alone() {
        axes![A = 2];
        let data = Tensor::<i32, m![A]>::from_vec([3, 4]);
        let tag = Tensor::<u8, m![A]>::from_vec([0b1111, 0b0000]);
        let operand = BinaryBranchedOperand::<i32, m![A]>::default();

        let out = apply_binary_op(&data, &tag, |a, b| a + b, &operand, None);

        assert_eq!(out.into_vec(), vec![3, 4]);
    }

    /// Each ternary slot feeds its own `operand1`, which is why a ternary slot carries a pair at all:
    /// two groups in one pass can multiply by different constants.
    #[test]
    fn each_ternary_slot_feeds_its_own_operand1() {
        axes![A = 4];
        // Bit 3 alone is what a group id means to the hardware. Written out rather than through
        // `TagGuard::group` so the bit this rests on is visible in the test.
        let group0 = TagGuard::matches([BitReq::Ignore, BitReq::Ignore, BitReq::Ignore, BitReq::Zero]);
        let group1 = TagGuard::matches([BitReq::Ignore, BitReq::Ignore, BitReq::Ignore, BitReq::One]);
        let data = Tensor::<f32, m![A]>::from_vec([1.0, 1.0, 1.0, 1.0]);
        let tag = Tensor::<u8, m![A]>::from_vec([0b0000, 0b1000, 0b0000, 0b1000]);
        let operand: TernaryBranchedOperand<'_, f32, m![A]> =
            BranchedOperand::try_from_slots([Some((group0, (2.0, 10.0))), Some((group1, (3.0, 20.0))), None], None)
                .unwrap();

        // fma: stream * operand0 + operand1, so each group shows both of its own values.
        let out = apply_ternary_op(&data, &tag, |a, b, c| a * b + c, &operand, None);

        assert_eq!(out.into_vec(), vec![12.0, 23.0, 12.0, 23.0]);
    }

    /// The port slot reads the stash tensor rather than the stream, and only where its guard matches.
    #[test]
    fn the_port_slot_reads_the_stash_tensor() {
        axes![A = 2];
        let bit0 = TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);
        let data = Tensor::<i32, m![A]>::from_vec([1, 1]);
        let tag = Tensor::<u8, m![A]>::from_vec([0b0001, 0b0000]);
        let stash = Tensor::<i32, m![A]>::from_vec([40, 40]);
        let operand: BinaryBranchedOperand<'_, i32, m![A]> =
            BranchedOperand::try_from_slots([None, None, None], Some((bit0, RfPort::Stash))).unwrap();

        let out = apply_binary_op(&data, &tag, |a, b| a + b, &operand, Some(&stash));

        assert_eq!(out.into_vec(), vec![41, 1], "the unguarded cell is untouched");
    }

    /// A pass never stored writes no tags, as a compiled kernel has no tensor-unit operation for it.
    /// An unstored pass left in a `let` still releases the context and `dst` at its last use, so the
    /// next pass can reuse them in the same scope.
    #[test]
    fn a_tag_write_waits_for_the_pass_to_store_its_output() {
        axes![S = 64, P = 8];
        type Unit = m![1];
        type Stream<'l> = CollectTensor<'l, { Tu::Main }, i32, Unit, Unit, m![S], Unit, m![P]>;
        let mut main = TuContext::<{ Tu::Main }>::on();
        let mut tag = VrfTensor::<i4, Unit, Unit, m![S], m![P]>::new();
        let set_bit_0 = || TagMode::Comparison([Cmp::True, Cmp::False, Cmp::False, Cmp::False]);
        let tags = |tag: &VrfTensor<i4, Unit, Unit, m![S], m![P]>| {
            tag.clone()
                .inner
                .into_vec()
                .into_iter()
                .map(i32::from)
                .collect::<Vec<_>>()
        };

        let _unstored = Stream::new(&mut main, Tensor::zeroed())
            .vector_init()
            .vector_intra_slice_tag(set_bit_0())
            .vector_write_tag_to(&mut tag);
        assert_eq!(tags(&tag), [0; 64 * 8]);

        Stream::new(&mut main, Tensor::zeroed())
            .vector_init()
            .vector_intra_slice_tag(set_bit_0())
            .vector_write_tag_to(&mut tag)
            .vector_final()
            .commit_trim::<m![P]>()
            .commit::<m![P]>();
        assert_eq!(tags(&tag), [1; 64 * 8]);
    }

    /// Every terminal that stores a pass's output performs its tag write, also after a cast, a
    /// reinterpret, a filter, an inter-slice reduce, a transpose, or a commit cast. Nothing else checks
    /// this: a new terminal or transition adds its row here.
    #[test]
    fn every_storing_terminal_performs_the_tag_write() {
        axes![S = 64, P = 8, O = 8];
        type Unit = m![1];
        type Tag = VrfTensor<i4, Unit, Unit, m![S], m![P]>;
        type Out = VrfTensor<i32, Unit, Unit, m![S], m![P]>;
        type Dst = DmTensor<i32, Unit, Unit, m![S], m![O]>;
        type Store = fn(&mut TuContext<{ Tu::Main }>, &mut TuContext<{ Tu::Sub }>, &mut Tag);
        fn written<'l, const T: Tu>(
            ctx: &'l mut TuContext<{ T }>,
            tag: &'l mut Tag,
        ) -> VectorTagWriteTensor<'l, T, i32, Unit, Unit, m![S], Unit, m![P], { VeOrder::IntraFirst }> {
            CollectTensor::new(ctx, Tensor::zeroed())
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([Cmp::True, Cmp::False, Cmp::False, Cmp::False]))
                .vector_write_tag_to(tag)
        }
        let rows: [(&str, Store); 13] = [
            ("commit", |main, _, tag| {
                written(main, tag)
                    .vector_final()
                    .commit_trim::<m![P]>()
                    .commit::<m![P]>();
            }),
            ("commit_view after a tag filter", |main, _, tag| {
                let mut dst = Dst::new();
                written(main, tag)
                    .vector_filter_by_tag::<Unit, m![O]>(TagGuard::all())
                    .vector_final()
                    .commit_trim::<m![O]>()
                    .commit_view(dst.view_mut());
            }),
            ("to_vrf (main)", |main, sub, tag| {
                written(main, tag).vector_final().to_vrf::<m![P]>(sub);
            }),
            ("to_vrf_view (main)", |main, sub, tag| {
                let mut out = Out::new();
                written(main, tag).vector_final().to_vrf_view(sub, out.view_mut());
            }),
            ("to_vrf (sub)", |_, sub, tag| {
                written(sub, tag).vector_final().to_vrf::<m![P]>();
            }),
            ("to_vrf_view (sub)", |_, sub, tag| {
                let mut out = Out::new();
                written(sub, tag).vector_final().to_vrf_view(out.view_mut());
            }),
            ("commit after a cast", |main, _, tag| {
                written(main, tag)
                    .vector_cast::<i8, m![P # 32]>()
                    .vector_final()
                    .commit_trim::<m![P]>()
                    .commit::<m![P]>();
            }),
            ("commit after a bitmap filter", |main, _, tag| {
                written(main, tag)
                    .vector_filter_by_bitmap::<0b1111_1111, Unit, m![O]>()
                    .vector_final()
                    .commit_trim::<m![O]>()
                    .commit::<m![O]>();
            }),
            ("commit after an inter-slice reduce", |main, _, tag| {
                written(main, tag)
                    .vector_inter_slice_reduce::<m![1 # 64], Unit>(InterSliceReduceOpI32::Add)
                    .vector_final()
                    .commit_trim::<m![P]>()
                    .commit::<m![P]>();
            }),
            (
                "commit_cast after a reinterpret and an f32 inter-slice reduce",
                |main, _, tag| {
                    written(main, tag)
                        .vector_reinterpret::<f32>()
                        .vector_inter_slice_reduce::<m![1 # 64], Unit>(InterSliceReduceOpF32::Add)
                        .vector_final()
                        .commit_trim::<m![P]>()
                        .commit_cast::<bf16>()
                        .commit::<m![P]>();
                },
            ),
            ("commit_cast_relu", |main, _, tag| {
                written(main, tag)
                    .vector_reinterpret::<f32>()
                    .vector_final()
                    .commit_trim::<m![P]>()
                    .commit_cast_relu::<bf16>()
                    .commit::<m![P]>();
            }),
            ("commit after a transpose", |main, _, tag| {
                written(main, tag)
                    .vector_final()
                    .transpose::<m![P], m![1 # 8]>()
                    .commit_trim::<m![1 # 2]>()
                    .commit::<m![P, 1 # 2]>();
            }),
            (
                "commit_view after a tag filter's reinterpret and cast",
                |main, _, tag| {
                    let mut dst = DmTensor::<bf16, Unit, Unit, m![S], m![O]>::new();
                    written(main, tag)
                        .vector_filter_by_tag::<Unit, m![O]>(TagGuard::all())
                        .vector_reinterpret::<f32>()
                        .vector_cast::<bf16, m![O # 16]>()
                        .vector_final()
                        .commit_trim::<m![O]>()
                        .commit_view(dst.view_mut());
                },
            ),
        ];
        let mut main = TuContext::<{ Tu::Main }>::on();
        let mut sub = TuContext::<{ Tu::Sub }>::on();
        let missed = rows
            .into_iter()
            .filter(|(_, store)| {
                let mut tag = Tag::new();
                store(&mut main, &mut sub, &mut tag);
                tag.inner.into_vec().into_iter().map(i32::from).collect::<Vec<_>>() != [1; 64 * 8]
            })
            .map(|(path, _)| path)
            .collect::<Vec<_>>();
        assert!(missed.is_empty(), "no tag write after {missed:?}");
    }
}
