//! Tag stage and branched operand configuration for Vector Engine.

use std::fmt::{self, Debug, Display, Formatter};
use std::marker::PhantomData;

use furiosa_mapping::{Ident, Index, M, Mapping, MappingExt};
use furiosa_opt_lower::{VrfStreamInput, config_vrf_tag};
use furiosa_opt_macro::primitive;
use smart_default::SmartDefault;

use crate::scalar::i4;
use crate::tensor::Tensor;
use crate::tensor::memory::VrfTensor;

use super::scalar::VeScalar;
use super::tensor::VeTensorShape;

// The comparison and guard vocabulary is shared with the compiler IR, so it lives in
// `furiosa-opt-common-ir` and is re-exported here as part of this module's surface. `BranchedOperand`
// deliberately is not: a layout is reached through [`Branched`](super::operand::Branched), the only
// thing that can build a good one.
pub use furiosa_opt_common_ir::{BitReq, Cmp, GroupId, TagBits, TagGuard};

// Named in the type aliases below, and in the op methods' signatures, so it has to be in scope here.
use furiosa_opt_common_ir::BranchedOperand;

/// Tag mode configuration for Vector Engine.
#[primitive(ve::TagMode)]
#[derive(Debug, Clone, SmartDefault)]
pub enum TagMode<D: VeScalar> {
    /// No branching - all elements processed unconditionally with tag 0.
    #[default]
    Zero,
    /// Toggle group id (0/1) based on axis index.
    AxisToggle {
        /// Axis identifier to toggle on (e.g., Ident::I).
        /// The group ID will be determined by (coordinate-along-axis % 2).
        axis: Ident,
    },
    /// Set each tag bit from a comparison.
    Comparison([Cmp<D>; 4]),
    // Withheld: `ValidCount` has no host implementation. Restore it together with its arm in
    // `TagMode`'s `apply`.
    //
    // /// Set the tag from the valid count generator.
    // ValidCount,
}

mod tag_source_sealed {
    use super::{M, Tensor, VeScalar, VeTensorShape};

    pub trait Sealed<D: VeScalar, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M> {
        /// Returns each element's four-bit tag.
        #[track_caller]
        fn apply(
            self,
            data: &Tensor<D, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>,
        ) -> Tensor<u8, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>;
    }
}

/// Supplies the tag stage's four-bit tags: a `TagMode`, or a stored `i4` tag read through
/// `&VrfTensor`, which must label the stream ([`config_vrf_tag`]) as a whole tensor. Sealed.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot supply the tag stage's tags",
    label = "not a tag source",
    note = "pass a `TagMode`, or a whole `&VrfTensor<i4, ..>` (not a view) on the stream's slices"
)]
pub trait TagSource<D: VeScalar, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M>:
    tag_source_sealed::Sealed<D, Chip, Cluster, Slice, Time, Packet>
{
}

impl<D: VeScalar, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M> TagSource<D, Chip, Cluster, Slice, Time, Packet>
    for TagMode<D>
{
}

impl<D: VeScalar, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M>
    tag_source_sealed::Sealed<D, Chip, Cluster, Slice, Time, Packet> for TagMode<D>
{
    fn apply(
        self,
        data: &Tensor<D, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>,
    ) -> Tensor<u8, VeTensorShape<Chip, Cluster, Slice, Time, Packet>> {
        match self {
            TagMode::Zero => Tensor::zero(),
            TagMode::AxisToggle { axis } => Tensor::from_vec(axis_toggle_pattern(
                &<VeTensorShape<Chip, Cluster, Slice, Time, Packet>>::to_value(),
                &axis,
            )),
            TagMode::Comparison(cmps) => data.map(|x| {
                let mut tag: u8 = 0;
                for (bit_pos, cmp) in cmps.iter().enumerate() {
                    let bit = if cmp.matches(x) { 0x1 } else { 0x0 };
                    tag |= bit << bit_pos;
                }
                tag
            }),
        }
    }
}

impl<D: VeScalar, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M, Element: M>
    TagSource<D, Chip, Cluster, Slice, Time, Packet> for &VrfTensor<i4, Chip, Cluster, Slice, Element>
{
}

impl<D: VeScalar, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M, Element: M>
    tag_source_sealed::Sealed<D, Chip, Cluster, Slice, Time, Packet> for &VrfTensor<i4, Chip, Cluster, Slice, Element>
{
    fn apply(
        self,
        _data: &Tensor<D, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>,
    ) -> Tensor<u8, VeTensorShape<Chip, Cluster, Slice, Time, Packet>> {
        verify_vrf_tag::<Element, Time, Packet>();
        // SAFETY: `verify_vrf_tag` has checked that `Element` equals `Time` x `Packet` after
        // normalization, so the stored words are the stream's tags as they stand.
        let tag = unsafe {
            self.inner
                .reshape::<VeTensorShape<Chip, Cluster, Slice, Time, Packet>>()
        };
        tag.map(from_stored_tag)
    }
}

impl<D: VeScalar + Display> Display for TagMode<D> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Zero => write!(f, "TagMode::Zero"),
            Self::AxisToggle { axis } => write!(f, "TagMode::AxisToggle {{ axis: {axis} }}"),
            Self::Comparison(input_cmps) => {
                write!(f, "TagMode::Comparison(")?;
                for (i, cmp) in input_cmps.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{cmp}")?;
                }
                write!(f, ")")
            }
        }
    }
}

/// Evaluates a tag-stage [`Cmp`] on the stream's own scalar.
pub(crate) trait CmpMatches<D> {
    /// Whether `x` satisfies this comparison, in `D`'s own ordering.
    fn matches(self, x: D) -> bool;
}

impl<D: VeScalar> CmpMatches<D> for Cmp<D> {
    #[inline]
    fn matches(self, x: D) -> bool {
        match self {
            Cmp::Equal(boundary) => x == boundary,
            Cmp::Less(boundary) => x.lt_scalar(boundary),
            Cmp::Greater(boundary) => boundary.lt_scalar(x),
            Cmp::LessAbs(boundary) => x.lt_abs(boundary),
            Cmp::GreaterAbs(boundary) => boundary.lt_abs(x),
            Cmp::True => true,
            Cmp::False => false,
        }
    }
}

/// What a slot's register-file port reads. A VE pass has exactly one such port, so these two reads
/// are mutually exclusive and the choice belongs in the payload rather than alongside it.
/// The lifetime tracks an external operand's source borrow through the consuming pipeline.
#[derive(Debug, Clone)]
pub enum RfPort<'l, D: VeScalar, Mapping: M> {
    /// Reads an external register: the VRF tensor, already transposed to the op's tensor shape.
    External(Tensor<D, Mapping>, PhantomData<&'l ()>),
    /// Reads the stash. It carries no value here because the stashed tensor is the pipeline's, not
    /// the operand's.
    Stash,
}

/// One binary VE pass's slots: each immediate register holds a constant, the rf port holds a register
/// or stash read.
pub type BinaryBranchedOperand<'l, D, Mapping> = BranchedOperand<D, RfPort<'l, D, Mapping>>;

/// One ternary VE pass's slots: each slot also carries the `operand1` its branch feeds, which the
/// hardware selects per branch just like `operand0`, so two zipped groups can use different ones in a
/// single pass. [`VeOperandLayout`] flattens the pair for the apply path.
pub type TernaryBranchedOperand<'l, D, Mapping> = BranchedOperand<(D, D), (RfPort<'l, D, Mapping>, D)>;

/// How to read one pass's slots whatever they carry: [`BinaryBranchedOperand`] and
/// [`TernaryBranchedOperand`] are the same [`BranchedOperand`] with different payloads, and this trait turns
/// that into one way to iterate them. The arity surfaces only as
/// [`Operand1`](Self::Operand1) flowing into the op.
pub trait VeOperandLayout<'l, D: VeScalar, Mapping: M> {
    /// What each slot carries besides `operand0`: `()` for a binary op, `operand1` for a ternary one.
    /// `Sync` because the apply path hands it to a parallel per-cell closure.
    type Operand1: Copy + Sync;

    /// The three immediate register slots in application order, each as
    /// `(guard, operand0, operand1)`.
    fn regs(&self) -> [Option<(&TagGuard, D, Self::Operand1)>; 3];

    /// The register-file port, as `(guard, where it reads, operand1)`.
    fn port(&self) -> Option<(&TagGuard, &RfPort<'l, D, Mapping>, Self::Operand1)>;

    /// Whether the port reads the stash rather than a register. The apply path clones the stash only
    /// when this holds.
    fn reads_stash(&self) -> bool {
        matches!(self.port(), Some((_, RfPort::Stash, _)))
    }
}

impl<'l, D: VeScalar, Mapping: M> VeOperandLayout<'l, D, Mapping> for BinaryBranchedOperand<'l, D, Mapping> {
    type Operand1 = ();

    fn regs(&self) -> [Option<(&TagGuard, D, ())>; 3] {
        self.reg_slots()
            .map(|slot| slot.as_ref().map(|(guard, operand0)| (guard, *operand0, ())))
    }

    fn port(&self) -> Option<(&TagGuard, &RfPort<'l, D, Mapping>, ())> {
        self.rf_slot().as_ref().map(|(guard, port)| (guard, port, ()))
    }
}

impl<'l, D: VeScalar, Mapping: M> VeOperandLayout<'l, D, Mapping> for TernaryBranchedOperand<'l, D, Mapping> {
    type Operand1 = D;

    fn regs(&self) -> [Option<(&TagGuard, D, D)>; 3] {
        self.reg_slots().map(|slot| {
            slot.as_ref()
                .map(|(guard, (operand0, operand1))| (guard, *operand0, *operand1))
        })
    }

    fn port(&self) -> Option<(&TagGuard, &RfPort<'l, D, Mapping>, D)> {
        self.rf_slot()
            .as_ref()
            .map(|(guard, (port, operand1))| (guard, port, *operand1))
    }
}

/// Checks that a VRF tag of `Element` labels each element of a `[Time, Packet]` stream, for a stored
/// tag read and a tag write alike.
#[track_caller]
pub(super) fn verify_vrf_tag<Element: M, Time: M, Packet: M>() {
    // Not `unwrap_or_else`: a closure does not inherit `#[track_caller]`.
    if let Err(error) = config_vrf_tag(VrfStreamInput {
        vrf_element: Element::to_value(),
        stream_time: Time::to_value(),
        stream_packet: Packet::to_value(),
    }) {
        panic!("{error}");
    }
}

/// One element's tag as [`TagBits`].
///
/// The tag stage writes four bits, so a wider value means whatever built the tags broke the four-bit
/// contract, worth failing on rather than aliasing onto the low four bits.
pub(super) fn tag_bits(raw: u8) -> TagBits {
    TagBits::try_new(raw).unwrap_or_else(|| panic!("a tag is four bits, but an element's tag is {raw:#04x}"))
}

/// A stored tag holds a tag's raw four bits; `i4`'s sign is not part of the tag.
fn from_stored_tag(stored: i4) -> u8 {
    // The host `i4` sign-extends, so tags 8..=15 read back negative until the upper bits are masked.
    (stored.to_i32() & 0x0f) as u8
}

/// The stored form of the tag `raw`. Panics if `raw` does not fit in four bits.
pub(super) fn to_stored_tag(raw: u8) -> i4 {
    i4::from_i32(i32::from(tag_bits(raw).raw()))
}

/// Host-side `AxisToggle` tag pattern: `(coord_along_axis % 2) << 3` per cell, padding cells → 0.
fn axis_toggle_pattern(mapping: &Mapping, axis: &Ident) -> Vec<u8> {
    let axes = mapping.axes();
    let Some(pos) = crate::storage::axis_position(&axes, axis) else {
        return vec![0u8; mapping.size()]; // axis absent: nothing to toggle
    };
    // The toggle axis's coordinate is its digit in the canonical offset: divide out the inner axes'
    // weight, mod its extent. The lazy wire walk gives each cell's offset (padding → `None` → 0), so
    // no per-cell `finalize`.
    let weight: usize = axes[pos + 1..].iter().map(|a| a.modulo).product();
    let modulo = axes[pos].modulo;
    mapping
        .iter(&axes, &Index::new(), true)
        .map(|offset| offset.map_or(0u8, |o| (((o / weight) % modulo % 2) as u8) << 3))
        .collect()
}

#[cfg(test)]
mod tests {
    use furiosa_mapping::*;

    use super::tag_source_sealed::Sealed;
    use super::{BitReq, Cmp, CmpMatches, GroupId, TagBits, TagGuard, TagMode, axis_toggle_pattern};
    use crate::engine::vector::tensor::VeTensorShape;
    use crate::scalar::i4;
    use crate::tensor::Tensor;
    use crate::tensor::memory::VrfTensor;

    /// `axis_toggle_pattern` decodes each cell's coordinate along the toggle axis (its digit in the
    /// canonical offset) and emits `(coord % 2) << 3`. Hand-computed for `m![A, B]` (A=4 outer, B=2
    /// inner; wire cell `(a, b)` at `a*2 + b`).
    #[test]
    fn axis_toggle_pattern_decodes_axis_parity() {
        axes![A = 4, B = 2];
        // Toggle A: cell (a, b) -> (a % 2) << 3. a = position / 2.
        let mapping = <m![A, B]>::to_value();
        assert_eq!(axis_toggle_pattern(&mapping, &Ident::A), vec![0, 0, 8, 8, 0, 0, 8, 8]);
        // Toggle B: cell (a, b) -> (b % 2) << 3. b = position % 2.
        assert_eq!(axis_toggle_pattern(&mapping, &Ident::B), vec![0, 8, 0, 8, 0, 8, 0, 8]);
    }

    /// `TagMode::Comparison` puts comparison `i` in bit `i` -- the order every kernel's [`TagGuard`]
    /// pattern is written against, and that the ViSA translator and the hardware's comparator registers
    /// agree on.
    ///
    /// The expected tags are hand-computed; reimplementing the bit loop here would pass whichever way the
    /// shift went.
    #[test]
    fn comparison_bits_land_in_cmp_order() {
        axes![A = 3];
        let cmps = [Cmp::Equal(0.0f32), Cmp::Greater(0.0), Cmp::Less(0.0), Cmp::True];
        let data = Tensor::<f32, VeTensorShape<m![1], m![1], m![1], m![1], m![A]>>::from_vec([0.0, 1.5, -2.5]);

        let tags = TagMode::Comparison(cmps).apply(&data);

        // bit3 is `True` throughout, so every tag has it set.
        assert_eq!(
            tags.into_vec(),
            vec![
                0b1001, // zero: equal + true
                0b1010, // positive: greater + true
                0b1100, // negative: less + true
            ]
        );
    }

    /// The next hop of the same convention: a guard written for comparison `i` selects exactly the cells
    /// that comparison set. `comparison_bits_land_in_cmp_order` pins `cmp[i] -> bit i`, this pins
    /// `bit i -> guard bit i`.
    ///
    /// Both halves are hand-computed, so reversing the bit order breaks this test even though
    /// `TagGuard::matches` and the tag mode's `apply` would still agree with each other.
    #[test]
    fn a_guard_selects_the_cells_its_comparison_matched() {
        axes![A = 4];
        // Bit 0 is `Equal`, bit 1 `Greater`, bit 2 `Less` -- the tag mode `ve_elementwise_branched` uses.
        let cmps = [Cmp::Equal(0.0f32), Cmp::Greater(0.0), Cmp::Less(0.0), Cmp::True];
        let data = Tensor::<f32, VeTensorShape<m![1], m![1], m![1], m![1], m![A]>>::from_vec([0.0, 1.5, -2.5, -0.0]);
        let tags = TagMode::Comparison(cmps).apply(&data).into_vec();

        let selects = |guard: TagGuard| {
            tags.iter()
                .map(|tag| guard.admits(TagBits::try_new(*tag).expect("the tag stage writes four bits")))
                .collect::<Vec<_>>()
        };

        let negative = TagGuard::matches([BitReq::Ignore, BitReq::Ignore, BitReq::One, BitReq::Ignore]);
        assert_eq!(selects(negative), vec![false, false, true, false], "the `Less` cell");

        let zero = TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);
        assert_eq!(
            selects(zero),
            vec![true, false, false, true],
            "both zeros, `Equal` being `==`"
        );

        // Bit 3 is the group bit as well as this tag mode's `True`, so a group guard reads it here.
        assert_eq!(
            selects(TagGuard::group(GroupId::One)),
            vec![true; 4],
            "`True` sets bit 3 for all"
        );
        assert_eq!(selects(TagGuard::group(GroupId::Zero)), vec![false; 4]);
    }

    /// `Equal` on floats is the scalar's own `==`, so it does not distinguish the two zeros. Worth
    /// pinning because a kernel branching on "is zero" relies on `-0.0` taking the same branch.
    #[test]
    fn equal_on_f32_treats_negative_zero_as_zero() {
        assert!(Cmp::Equal(0.0f32).matches(-0.0));
        assert!(Cmp::Equal(-0.0f32).matches(0.0));
    }

    /// The `*Abs` pair compares absolute values, as the branch unit does, so the signs of the element
    /// and the boundary do not matter. Both scalars `Cmp<D>` is used at.
    #[test]
    fn absolute_compares_read_absolute_values() {
        assert!(!Cmp::GreaterAbs(1.0f32).matches(-0.5));
        assert!(Cmp::GreaterAbs(1.0f32).matches(-2.0));
        assert!(Cmp::LessAbs(-2i32).matches(-1));
        assert!(Cmp::GreaterAbs(i32::MAX).matches(i32::MIN));
    }

    /// Reads `stored` as the tag of a `Time` x `Packet` stream and returns the tag per element.
    fn read_vrf_tag<Element: M, Time: M, Packet: M>(stored: impl IntoIterator<Item = i32>) -> Vec<u8> {
        let tag = VrfTensor::<i4, m![1], m![1], m![1], Element>::from_inner(Tensor::from_vec(
            stored.into_iter().map(i4::from_i32),
        ));
        let data = Tensor::<i32, VeTensorShape<m![1], m![1], m![1], Time, Packet>>::zero();
        Sealed::<i32, m![1], m![1], m![1], Time, Packet>::apply(&tag, &data).into_vec()
    }

    /// A VRF tag supplies each element's raw four bits, so tags 8 through 15 round-trip through `i4`.
    #[test]
    fn a_vrf_tag_supplies_raw_four_bit_tags() {
        axes![T = 2, P = 8];
        let stored = 0..16;
        assert_eq!(
            read_vrf_tag::<m![T, P], m![T], m![P]>(stored),
            (0..16).collect::<Vec<u8>>()
        );
    }

    /// A padded packet reads a tag padded the same way.
    #[test]
    fn a_vrf_tag_follows_a_padded_packet() {
        axes![B = 2, A = 6];
        let stored = [1, 2, 3, 4, 5, 6, 0, 0, 7, 8, 9, 10, 11, 12, 0, 0];
        let tags = read_vrf_tag::<m![B, A # 8], m![B], m![A # 8]>(stored);
        assert_eq!(tags[..6], [1, 2, 3, 4, 5, 6]);
        assert_eq!(tags[8..14], [7, 8, 9, 10, 11, 12]);
    }
}
