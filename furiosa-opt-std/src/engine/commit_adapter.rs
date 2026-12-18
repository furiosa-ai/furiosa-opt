//! Commit Adapter: per-element transforms applied before the Commit
//! Engine writes to DM.
//!
//! Each stage is a chainable method on a flit-normalized `TuTensor`,
//! returning its own typestate tensor. The chain ends in `.commit(...)`
//! (or `.commit_view(...)`) which performs the actual DM write.
//!
//! Trimming runs first and happens on almost every commit, so the chain
//! is ordered trim-first. The hardware pipeline is `trim → cast(+ReLU)`
//! (main) or `trim → valid_count_pack` (sub):
//!
//! - `commit_trim::<OutPacket>()` → `CommitTrimTensor`
//! - `commit_cast::<OutD>()` / `commit_cast_relu::<OutD>()` → `CommitCastTensor` (main)
//! - `commit_valid_count_pack(count)` → `CommitValidCountPackTensor` (sub)

use std::marker::PhantomData;

use furiosa_mapping::*;
use furiosa_opt_lower::{CommitCastInput, CommitCastKind, CommitTrimInput, config_commit_cast, config_commit_trim};
use furiosa_opt_macro::primitive;

use crate::backend::Backend;
use crate::cast::CommitCast;
use crate::constraints;
use crate::context::*;
use crate::engine::{CanApplyCommitCast, CanApplyCommitTrim, CanApplyCommitValidCountPack};
use crate::runtime::CurrentBackend;
use crate::scalar::*;
use crate::tensor::Tensor;
use crate::tensor::tu::{FixedPackets, PendingTagWrite, Position, TimeExtent, TuTensor};

/// After the Commit Adapter's trimming stage.
#[derive(Debug)]
pub struct PositionCommitTrim;

impl Position for PositionCommitTrim {}

/// Tensor streamed after `commit_trim`.
pub type CommitTrimTensor<
    'l,
    const T: Tu,
    D,
    Chip,
    Cluster,
    Slice,
    Time,
    Packet,
    B = CurrentBackend,
    E = FixedPackets,
> = TuTensor<'l, { T }, PositionCommitTrim, D, Chip, Cluster, Slice, Time, Packet, B, E>;

impl<'l, const T: Tu, D: Scalar, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M, B: Backend, E: TimeExtent>
    CommitTrimTensor<'l, T, D, Chip, Cluster, Slice, Time, Packet, B, E>
{
    fn check_constraints() {
        constraints::assert_cluster_size::<Cluster>();
        constraints::assert_slice_size::<Slice>();
        constraints::assert_packet_aligned_by_access_width_max_flit::<D, Packet>();
    }

    #[doc(hidden)]
    pub(crate) fn new(
        device: &'l mut TuContext<{ T }>,
        inner: Tensor<D, Self::Mapping, B>,
        time_extent: E,
        tag_write: PendingTagWrite<'l>,
    ) -> Self {
        Self::check_constraints();

        Self {
            device,
            inner,
            time_extent,
            _position: PhantomData,
            tag_write,
        }
    }
}

/// After the Commit Adapter's type-casting stage.
#[derive(Debug)]
pub struct PositionCommitCast;

impl Position for PositionCommitCast {}

/// Tensor streamed after `commit_cast` or `commit_cast_relu`.
pub type CommitCastTensor<
    'l,
    const T: Tu,
    D,
    Chip,
    Cluster,
    Slice,
    Time,
    Packet,
    B = CurrentBackend,
    E = FixedPackets,
> = TuTensor<'l, { T }, PositionCommitCast, D, Chip, Cluster, Slice, Time, Packet, B, E>;

impl<'l, const T: Tu, D: Scalar, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M, B: Backend, E: TimeExtent>
    CommitCastTensor<'l, T, D, Chip, Cluster, Slice, Time, Packet, B, E>
{
    fn check_constraints() {
        constraints::assert_cluster_size::<Cluster>();
        constraints::assert_slice_size::<Slice>();
    }

    #[doc(hidden)]
    pub(crate) fn new(
        device: &'l mut TuContext<{ T }>,
        inner: Tensor<D, Self::Mapping, B>,
        time_extent: E,
        tag_write: PendingTagWrite<'l>,
    ) -> Self {
        Self::check_constraints();

        Self {
            device,
            inner,
            time_extent,
            _position: PhantomData,
            tag_write,
        }
    }
}

/// After the Commit Adapter's valid-count-packing stage.
#[derive(Debug)]
pub struct PositionCommitValidCountPack;

impl Position for PositionCommitValidCountPack {}

/// Tensor streamed after `commit_valid_count_pack`.
pub type CommitValidCountPackTensor<'l, const T: Tu, D, Chip, Cluster, Slice, Time, Packet, B = CurrentBackend> =
    TuTensor<'l, { T }, PositionCommitValidCountPack, D, Chip, Cluster, Slice, Time, Packet, B>;

impl<'l, const T: Tu, D: Scalar, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M, B: Backend>
    CommitValidCountPackTensor<'l, T, D, Chip, Cluster, Slice, Time, Packet, B>
{
    fn check_constraints() {
        constraints::assert_cluster_size::<Cluster>();
        constraints::assert_slice_size::<Slice>();
    }

    #[doc(hidden)]
    pub(crate) fn new(
        device: &'l mut TuContext<{ T }>,
        inner: Tensor<D, Self::Mapping, B>,
        tag_write: PendingTagWrite<'l>,
    ) -> Self {
        Self::check_constraints();

        Self {
            device,
            inner,
            time_extent: FixedPackets,
            _position: PhantomData,
            tag_write,
        }
    }
}

// ANCHOR: commit_trim_impl
// `D: MaterializableScalar` here (trim is the commit path's mandatory first stage) keeps i5/i9 uncommittable.
impl<
    'l,
    const T: Tu,
    P: CanApplyCommitTrim,
    D: MaterializableScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    B: Backend,
    E: TimeExtent,
> TuTensor<'l, T, P, D, Chip, Cluster, Slice, Time, Packet, B, E>
{
    /// Runs the Commit Adapter's trimming stage.
    ///
    /// Drops the trailing padding from each flit so DM stores only valid
    /// elements. `OutPacket` is the post-trim layout the kernel
    /// promises; the compiler derives the trim count from the input and
    /// output mappings.
    #[primitive(TuTensor::commit_trim)]
    pub fn commit_trim<OutPacket: M>(self) -> CommitTrimTensor<'l, T, D, Chip, Cluster, Slice, Time, OutPacket, B, E> {
        verify_commit_trim(CommitTrimInput {
            in_packet: Packet::to_value(),
            out_packet: OutPacket::to_value(),
            element_bits: D::BITS,
        });
        // `transpose(false)` is type-system filler; real trim lowering lands with the backend wiring.
        CommitTrimTensor::new(
            self.device,
            self.inner.transpose(false),
            self.time_extent,
            self.tag_write,
        )
    }
}
// ANCHOR_END: commit_trim_impl

// ANCHOR: commit_cast_impl
impl<
    'l,
    P: CanApplyCommitCast,
    D: MaterializableScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    B: Backend,
    E: TimeExtent,
> TuTensor<'l, { Tu::Main }, P, D, Chip, Cluster, Slice, Time, Packet, B, E>
{
    /// Casts `f32` to `bf16` on the main commit path, leaving the Vector Engine free.
    #[primitive(TuTensor::commit_cast)]
    pub fn commit_cast<OutD: Scalar>(
        self,
    ) -> CommitCastTensor<'l, { Tu::Main }, OutD, Chip, Cluster, Slice, Time, Packet, B, E>
    where
        D: CommitCast<OutD>,
    {
        verify_commit_cast::<Packet>();
        CommitCastTensor::new(self.device, self.inner.map(D::cast), self.time_extent, self.tag_write)
    }

    /// The same cast with a ReLU fused in, clamping negative values to zero.
    ///
    /// A separate method rather than an argument because the two are separate
    /// hardware conversions, and ReLU has no standalone stage to select at run time.
    ///
    /// Available only in the main context.
    #[primitive(TuTensor::commit_cast_relu)]
    pub fn commit_cast_relu<OutD: Scalar>(
        self,
    ) -> CommitCastTensor<'l, { Tu::Main }, OutD, Chip, Cluster, Slice, Time, Packet, B, E>
    where
        D: CommitCast<OutD>,
    {
        verify_commit_cast::<Packet>();
        CommitCastTensor::new(
            self.device,
            self.inner.map(D::cast_relu),
            self.time_extent,
            self.tag_write,
        )
    }
}
// ANCHOR_END: commit_cast_impl

// ANCHOR: commit_valid_count_pack_impl
impl<'l, P: CanApplyCommitValidCountPack, D: Scalar, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M, B: Backend>
    TuTensor<'l, { Tu::Sub }, P, D, Chip, Cluster, Slice, Time, Packet, B>
{
    /// Runs the Commit Adapter's valid-count-packing stage (sub-context
    /// only). The count comes from a per-call argument; the trailing
    /// elements are discarded. The packed stream keeps the input
    /// `Time` / `Packet` shape at this skeleton stage.
    // TODO: `_valid_count` is currently discarded. The backend record does not store it yet.
    #[primitive(TuTensor::commit_valid_count_pack)]
    pub fn commit_valid_count_pack(
        self,
        _valid_count: usize,
    ) -> CommitValidCountPackTensor<'l, { Tu::Sub }, D, Chip, Cluster, Slice, Time, Packet, B> {
        verify_commit_valid_count_pack::<D, Time, Packet>();
        CommitValidCountPackTensor::new(self.device, self.inner.transpose(false), self.tag_write)
    }
}
// ANCHOR_END: commit_valid_count_pack_impl

/// Validates the Commit Adapter's trimming stage via [`furiosa_opt_lower::config_commit_trim`]
/// (width / resize rules documented there).
pub(crate) fn verify_commit_trim(input: CommitTrimInput) {
    config_commit_trim(input).unwrap_or_else(|message| panic!("{message}"));
}

/// Validates the Commit Adapter's `f32` to `bf16` conversion.
fn verify_commit_cast<Packet: M>() {
    config_commit_cast(CommitCastInput {
        in_packet: Packet::to_value(),
        kind: CommitCastKind::F32ToBf16,
    })
    .unwrap_or_else(|message| panic!("{message}"));
}

#[allow(clippy::extra_unused_type_parameters)]
fn verify_commit_valid_count_pack<D: Scalar, Time: M, Packet: M>() {
    todo!("commit_valid_count_pack is not yet implemented")
}

#[cfg(test)]
mod tests {
    use furiosa_mapping::*;

    use super::{CommitTrimInput, config_commit_trim, verify_commit_trim};
    use crate::scalar::bf16;
    use furiosa_opt_lower::CommitTrimError;

    mod valid {
        use super::*;

        axes![N = 8];

        #[test]
        fn full_trim() {
            verify_commit_trim(CommitTrimInput {
                in_packet: <m![N # 32]>::to_value(),
                out_packet: <m![N]>::to_value(),
                element_bits: <i8 as crate::scalar::Scalar>::BITS,
            });
        }

        #[test]
        fn partial_trim() {
            verify_commit_trim(CommitTrimInput {
                in_packet: <m![N # 32]>::to_value(),
                out_packet: <m![N # 16]>::to_value(),
                element_bits: <i8 as crate::scalar::Scalar>::BITS,
            });
        }

        #[test]
        fn no_trim() {
            verify_commit_trim(CommitTrimInput {
                in_packet: <m![N # 32]>::to_value(),
                out_packet: <m![N # 32]>::to_value(),
                element_bits: <i8 as crate::scalar::Scalar>::BITS,
            });
        }

        #[test]
        fn bf16() {
            verify_commit_trim(CommitTrimInput {
                in_packet: <m![N # 16]>::to_value(),
                out_packet: <m![N]>::to_value(),
                element_bits: <bf16 as crate::scalar::Scalar>::BITS,
            });
        }

        #[test]
        fn f32() {
            verify_commit_trim(CommitTrimInput {
                in_packet: <m![N # 8]>::to_value(),
                out_packet: <m![N]>::to_value(),
                element_bits: <f32 as crate::scalar::Scalar>::BITS,
            });
        }

        #[test]
        fn single_time_step() {
            verify_commit_trim(CommitTrimInput {
                in_packet: <m![N # 32]>::to_value(),
                out_packet: <m![N # 8]>::to_value(),
                element_bits: <i8 as crate::scalar::Scalar>::BITS,
            });
        }

        #[test]
        fn non_padding_resize() {
            verify_commit_trim(CommitTrimInput {
                in_packet: <m![N # 16]>::to_value(),
                out_packet: <m![N = 4]>::to_value(),
                element_bits: <bf16 as crate::scalar::Scalar>::BITS,
            });
        }
    }

    mod invalid {
        use super::*;
        use crate::scalar::Scalar;

        axes![N = 8, X = 8];

        #[test]
        fn out_packet_invalid_size() {
            assert_eq!(
                config_commit_trim(CommitTrimInput {
                    in_packet: <m![N # 32]>::to_value(),
                    out_packet: <m![N # 13]>::to_value(),
                    element_bits: <i8 as Scalar>::BITS,
                }),
                Err(CommitTrimError::InvalidWidth(13))
            );
        }

        #[test]
        fn extra_padding() {
            assert_eq!(
                config_commit_trim(CommitTrimInput {
                    in_packet: <m![N # 32]>::to_value(),
                    out_packet: <m![N # 48]>::to_value(),
                    element_bits: <i8 as Scalar>::BITS,
                }),
                Err(CommitTrimError::InvalidWidth(48))
            );
        }

        #[test]
        fn different_packet_axes() {
            let packet = <m![N # 32]>::to_value();
            let out_packet = <m![X]>::to_value();
            assert_eq!(
                config_commit_trim(CommitTrimInput {
                    in_packet: packet.clone(),
                    out_packet: out_packet.clone(),
                    element_bits: <i8 as Scalar>::BITS,
                }),
                Err(CommitTrimError::PacketMismatch {
                    in_packet: packet,
                    out_packet,
                })
            );
        }
    }
}
