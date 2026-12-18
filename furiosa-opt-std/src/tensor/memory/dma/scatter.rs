//! Builds deferred DRAM scatters by declaring the indexed axis, payload, and index domain.
//!
//! A `ScatterPlan` carries its stage in a type parameter, the same shape as [`super::gather`].
//! Each block below lists every outgoing edge from that stage. The set is normative: it must equal
//! the `ScatterPlan<.., Stage, ..>` impl targets below.
//!
//! # Stage graph
//!
//! ```text
//! DramTensorViewMut
//!     └── scatter::<IndexedAxis, Payload>  →  Begin
//!
//! Begin
//!     ├── by_dram_byte_offsets::<Domain>   →  WithByteOffsets   (index in DRAM)
//!     ├── by_spm_byte_offsets::<Domain>    →  WithSpmIndex      (index in SPM)
//!     └── by_spm_positions::<Domain>       →  WithSpmIndex      (index in SPM)
//!
//! WithByteOffsets, WithSpmIndex            (every IndexedScatter stage)
//!     ├── from_dm                          →  runs the scatter, consuming the DM tensor
//!     └── from_dm_view                     →  runs the scatter from a DM view
//! ```
//!
//! `Begin` is [`super::gather`]'s: an index is supplied once, and nothing returns to that stage.
//! A scatter has no prefix step. It reads DM and writes DRAM, and takes no DM destination, so
//! [`super::layout`]'s DM write rule does not apply to it.

use super::gather::{Begin, IndexSource, index_over, index_unit, spm_placement};
use std::marker::PhantomData;

use furiosa_mapping::*;
use furiosa_opt_macro::primitive;

use crate::backend::Backend;
use crate::context::*;
use crate::scalar::*;
use crate::tensor::*;

use crate::tensor::memory::*;
use furiosa_opt_lower::{
    DmPlacement, IndexPlacement, ScatterPayload, SpmPlacement, scatter_payload, validate_index_chip,
    validate_scatter_payload, validate_scatter_updates,
};
use std::num::NonZeroUsize;

/// A deferred scatter whose `Stage` determines whether an index is available.
#[primitive(ScatterPlan)]
#[derive(Debug)]
pub struct ScatterPlan<
    'd,
    D: Scalar,
    Chip: M,
    DstElement: M,
    IndexedAxis: M,
    Payload: M,
    Stage,
    B: Backend = CurrentBackend,
> where
    Stage: ScatterStage<B>,
{
    /// Written by device DMA alone, so it need not span every chip.
    destination: DramTensorViewMut<'d, D, Chip, DstElement, B, SomeChips>,
    /// The destination payload and indexed-axis stride.
    payload: ScatterPayload,
    index: Stage::IndexTensor<'d>,
    _marker: PhantomData<(IndexedAxis, Payload)>,
}

/// Values available at each scatter stage.
#[doc(hidden)]
pub trait ScatterStage<B: Backend> {
    /// The index tensor this stage reads for `'l`, or `()` before one is supplied.
    type IndexTensor<'l>;
}

/// A stage with an index, ready to run over `Domain`.
#[doc(hidden)]
pub trait IndexedScatter<B: Backend>: ScatterStage<B> {
    /// The index domain, which determines how updates are grouped.
    type Domain: M;
}

/// An SPM index over `Domain` (see `IndexPlacement::domain`), holding positions or byte offsets.
#[doc(hidden)]
#[derive(Debug)]
pub struct WithSpmIndex<IdxAxes, Domain>(PhantomData<(IdxAxes, Domain)>);

/// Byte offsets held in DRAM; the index's own mapping is the domain.
#[doc(hidden)]
#[derive(Debug)]
pub struct WithByteOffsets<IdxChip, Domain>(PhantomData<(IdxChip, Domain)>);

impl<B: Backend> ScatterStage<B> for Begin {
    type IndexTensor<'l> = ();
}

impl<IdxAxes: M, Domain: M, B: Backend> ScatterStage<B> for WithSpmIndex<IdxAxes, Domain> {
    type IndexTensor<'l> = ScatterIndexTensor<Tensor<i32, IdxAxes, B>>;
}

impl<IdxChip: M, Domain: M, B: Backend> ScatterStage<B> for WithByteOffsets<IdxChip, Domain> {
    type IndexTensor<'l> = ScatterIndexTensor<DramTensorView<'l, i32, IdxChip, Domain, B>>;
}

impl<IdxAxes: M, Domain: M, B: Backend> IndexedScatter<B> for WithSpmIndex<IdxAxes, Domain> {
    type Domain = Domain;
}

impl<IdxChip: M, Domain: M, B: Backend> IndexedScatter<B> for WithByteOffsets<IdxChip, Domain> {
    type Domain = Domain;
}

/// The index tensor carried by a scatter plan, with where it sits.
#[derive(Debug)]
pub struct ScatterIndexTensor<Source> {
    tensor: Source,
    /// Where the index sits and what its entries count.
    placement: IndexPlacement,
}

impl<D: MaterializableScalar, Chip: M, DstElement: M, B: Backend> DramTensor<D, Chip, DstElement, B> {
    /// Starts a scatter through `IndexedAxis`, writing `Payload` per index entry.
    /// `Payload` describes one update entry, including padding. Takes the whole tensor: today's
    /// lowering writes from the start of it, a limit that a DMA from a tile's start can lift.
    #[primitive(DramTensor::scatter)]
    pub fn scatter<IndexedAxis: M, Payload: M>(
        &mut self,
    ) -> ScatterPlan<'_, D, Chip, DstElement, IndexedAxis, Payload, Begin, B> {
        let payload = scatter_payload(&DstElement::to_value(), &IndexedAxis::to_value())
            .unwrap_or_else(|error| panic!("{error}"));
        validate_scatter_payload(&Payload::to_value(), &payload).unwrap_or_else(|error| panic!("{error}"));
        ScatterPlan {
            destination: DramTensorViewMut {
                inner: self.view_mut().inner,
                chips: PhantomData,
            },
            payload,
            index: (),
            _marker: PhantomData,
        }
    }
}

impl<'d, D: Scalar, Chip: M, DstElement: M, IndexedAxis: M, Payload: M, Domain: M, Source, Stage, B: Backend>
    ScatterPlan<'d, D, Chip, DstElement, IndexedAxis, Payload, Stage, B>
where
    Stage: IndexedScatter<B, Domain = Domain, IndexTensor<'d> = ScatterIndexTensor<Source>>,
    Source: IndexSource<B>,
{
    /// Runs the scatter, consuming the DM tensor it takes the values from.
    #[primitive(ScatterPlan::from_dm)]
    pub fn from_dm<Cluster: M, Slice: M, Element: M>(
        self,
        dma: &mut DmaContext<{ Dma::Tensor }, B>,
        updates: DmTensor<D, Chip, Cluster, Slice, Element, B>,
    ) where
        D: MaterializableScalar,
    {
        self.from_dm_view(dma, updates.view());
    }

    /// Runs the scatter from a DM view, checking that it supplies `Payload` once per domain entry.
    #[primitive(ScatterPlan::from_dm_view)]
    pub fn from_dm_view<'u, Cluster: M, Slice: M, Element: M>(
        self,
        dma: &mut DmaContext<{ Dma::Tensor }, B>,
        updates: DmTensorView<'u, D, Chip, Cluster, Slice, Element, B>,
    ) where
        D: MaterializableScalar,
    {
        let declared_payload = Payload::to_value();
        validate_scatter_updates(
            DmPlacement {
                cluster: &Cluster::to_value(),
                slice: &Slice::to_value(),
                element: &Element::to_value(),
            },
            &declared_payload,
            &self.index.placement,
        )
        .unwrap_or_else(|error| panic!("{error}"));

        let unit = index_unit(&self.index.placement, indexed_axis_stride::<D>(&self.payload));
        let updates = updates.inner.read();
        let index = self.index.tensor.read(dma);
        self.destination.write(dma, |mut destination| {
            let mut output = destination.read();
            updates.scatter::<Domain, IndexedAxis, _, _>(&mut output, &index, &Chip::to_value(), unit);
            destination.transpose(output.view(), false);
        });
    }
}

/// Adds SPM positions to a scatter, inferring placement from the index tensor.
#[doc(hidden)]
pub trait ScatterSpmPositions<
    'd,
    'i,
    D: Scalar,
    Chip: M,
    DstElement: M,
    IndexedAxis: M,
    Payload: M,
    IdxChip: M,
    IdxCluster: M,
    IdxPe: M,
    IdxElement: M,
    B: Backend,
>
{
    /// Supplies unscaled positions over `Domain`: the named cluster axes followed by the list.
    /// A cluster placement holding one copy, broadcast or padded, does not join `Domain`.
    #[furiosa_opt::primitive = "ScatterPlan::by_spm_positions"]
    fn by_spm_positions<Domain: M>(
        self,
        indices: &'i SpmTensor<i32, IdxChip, IdxCluster, IdxPe, IdxElement, B>,
    ) -> ScatterPlan<
        'd,
        D,
        Chip,
        DstElement,
        IndexedAxis,
        Payload,
        WithSpmIndex<Pair<IdxChip, Pair<IdxCluster, Pair<IdxPe, IdxElement>>>, Domain>,
        B,
    >;
}

impl<
    'd,
    'i,
    D: Scalar,
    Chip: M,
    DstElement: M,
    IndexedAxis: M,
    Payload: M,
    IdxChip: M,
    IdxCluster: M,
    IdxPe: M,
    IdxElement: M,
    B: Backend,
> ScatterSpmPositions<'d, 'i, D, Chip, DstElement, IndexedAxis, Payload, IdxChip, IdxCluster, IdxPe, IdxElement, B>
    for ScatterPlan<'d, D, Chip, DstElement, IndexedAxis, Payload, Begin, B>
{
    #[furiosa_opt::primitive = "ScatterPlan::by_spm_positions"]
    fn by_spm_positions<Domain: M>(
        self,
        indices: &'i SpmTensor<i32, IdxChip, IdxCluster, IdxPe, IdxElement, B>,
    ) -> ScatterPlan<
        'd,
        D,
        Chip,
        DstElement,
        IndexedAxis,
        Payload,
        WithSpmIndex<Pair<IdxChip, Pair<IdxCluster, Pair<IdxPe, IdxElement>>>, Domain>,
        B,
    > {
        ScatterPlan {
            destination: self.destination,
            payload: self.payload,
            index: spm_index::<Chip, _, _, _, _, Domain, _>(indices, IndexPlacement::SpmPositions),
            _marker: PhantomData,
        }
    }
}

/// Adds byte offsets held in DRAM to a scatter.
#[doc(hidden)]
pub trait ScatterDramByteOffsets<
    'd,
    'i: 'd,
    D: Scalar,
    Chip: M,
    DstElement: M,
    IndexedAxis: M,
    Payload: M,
    IdxChip: M,
    B: Backend,
>
{
    /// Supplies byte offsets into the destination, with `Domain` inferred from the index mapping.
    /// The index chip mapping must match the destination's or broadcast across it.
    #[furiosa_opt::primitive = "ScatterPlan::by_dram_byte_offsets"]
    fn by_dram_byte_offsets<Domain: M>(
        self,
        offsets: DramTensorView<'i, i32, IdxChip, Domain, B>,
    ) -> ScatterPlan<'d, D, Chip, DstElement, IndexedAxis, Payload, WithByteOffsets<IdxChip, Domain>, B>;
}

impl<'d, 'i: 'd, D: Scalar, Chip: M, DstElement: M, IndexedAxis: M, Payload: M, IdxChip: M, B: Backend>
    ScatterDramByteOffsets<'d, 'i, D, Chip, DstElement, IndexedAxis, Payload, IdxChip, B>
    for ScatterPlan<'d, D, Chip, DstElement, IndexedAxis, Payload, Begin, B>
{
    #[furiosa_opt::primitive = "ScatterPlan::by_dram_byte_offsets"]
    fn by_dram_byte_offsets<Domain: M>(
        self,
        offsets: DramTensorView<'i, i32, IdxChip, Domain, B>,
    ) -> ScatterPlan<'d, D, Chip, DstElement, IndexedAxis, Payload, WithByteOffsets<IdxChip, Domain>, B> {
        validate_index_chip(&IdxChip::to_value(), &Chip::to_value()).unwrap_or_else(|error| panic!("{error}"));
        ScatterPlan {
            destination: self.destination,
            payload: self.payload,
            index: ScatterIndexTensor {
                tensor: offsets,
                placement: index_over::<Domain>(IndexPlacement::DramByteOffsets(Domain::to_value())),
            },
            _marker: PhantomData,
        }
    }
}

/// Adds byte offsets held in SPM to a scatter.
#[doc(hidden)]
pub trait ScatterSpmByteOffsets<
    'd,
    'i,
    D: Scalar,
    Chip: M,
    DstElement: M,
    IndexedAxis: M,
    Payload: M,
    IdxChip: M,
    IdxCluster: M,
    IdxPe: M,
    IdxElement: M,
    B: Backend,
>
{
    /// Supplies byte offsets into the destination over `Domain`: the named cluster and PE axes
    /// followed by the list.
    #[furiosa_opt::primitive = "ScatterPlan::by_spm_byte_offsets"]
    fn by_spm_byte_offsets<Domain: M>(
        self,
        offsets: &'i SpmTensor<i32, IdxChip, IdxCluster, IdxPe, IdxElement, B>,
    ) -> ScatterPlan<
        'd,
        D,
        Chip,
        DstElement,
        IndexedAxis,
        Payload,
        WithSpmIndex<Pair<IdxChip, Pair<IdxCluster, Pair<IdxPe, IdxElement>>>, Domain>,
        B,
    >;
}

impl<
    'd,
    'i,
    D: Scalar,
    Chip: M,
    DstElement: M,
    IndexedAxis: M,
    Payload: M,
    IdxChip: M,
    IdxCluster: M,
    IdxPe: M,
    IdxElement: M,
    B: Backend,
> ScatterSpmByteOffsets<'d, 'i, D, Chip, DstElement, IndexedAxis, Payload, IdxChip, IdxCluster, IdxPe, IdxElement, B>
    for ScatterPlan<'d, D, Chip, DstElement, IndexedAxis, Payload, Begin, B>
{
    #[furiosa_opt::primitive = "ScatterPlan::by_spm_byte_offsets"]
    fn by_spm_byte_offsets<Domain: M>(
        self,
        offsets: &'i SpmTensor<i32, IdxChip, IdxCluster, IdxPe, IdxElement, B>,
    ) -> ScatterPlan<
        'd,
        D,
        Chip,
        DstElement,
        IndexedAxis,
        Payload,
        WithSpmIndex<Pair<IdxChip, Pair<IdxCluster, Pair<IdxPe, IdxElement>>>, Domain>,
        B,
    > {
        ScatterPlan {
            destination: self.destination,
            payload: self.payload,
            index: spm_index::<Chip, _, _, _, _, Domain, _>(offsets, IndexPlacement::SpmByteOffsets),
            _marker: PhantomData,
        }
    }
}

/// The byte stride between indexed-axis positions in the destination.
fn indexed_axis_stride<D: Scalar>(payload: &ScatterPayload) -> NonZeroUsize {
    let stride = payload
        .indexed_axis_stride_bytes(D::BITS)
        .unwrap_or_else(|error| panic!("{error}"));
    NonZeroUsize::new(stride).expect("a destination stride spans at least one byte")
}

/// An SPM index over `Domain`, of the kind `kind` names, for a destination on `Chip`.
fn spm_index<Chip: M, IdxChip: M, IdxCluster: M, IdxPe: M, IdxElement: M, Domain: M, B: Backend>(
    indices: &SpmTensor<i32, IdxChip, IdxCluster, IdxPe, IdxElement, B>,
    kind: fn(SpmPlacement) -> IndexPlacement,
) -> ScatterIndexTensor<Tensor<i32, Pair<IdxChip, Pair<IdxCluster, Pair<IdxPe, IdxElement>>>, B>> {
    let placement = spm_placement::<Chip, IdxChip, IdxCluster, IdxPe, IdxElement>();
    ScatterIndexTensor {
        tensor: indices.inner.clone(),
        placement: index_over::<Domain>(kind(placement)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::backend::{Allocation, Cpu};
    use crate::runtime::{Device, Topology};

    /// A deferred scatter reads aliased DRAM indices when its DMA executes.
    #[test]
    fn scatters_current_indices() {
        axes![W = 256, V = 2, K = 128];
        let mut device = Device::<Cpu>::new(Topology { chips: 1, pes: 8 }).unwrap();
        let mut table = DramTensor::<i32, m![1], m![W, V], Cpu>::from_value(
            &device.tdma,
            &Tensor::from_vec(std::iter::repeat_n(-1, W::SIZE * V::SIZE)),
        );
        let index = DramTensor::<i32, m![1], m![K], Cpu>::from_value(
            &device.tdma,
            &Tensor::from_vec(std::iter::repeat_n(0, K::SIZE)),
        );
        let mut alias =
            DramTensor::<i32, m![1], m![K], Cpu>::try_from(crate::DramBuffer(index.buffer.alias(..).unwrap())).unwrap();
        let updates = DmTensor::<i32, m![1], m![1], m![K / 2], m![K % 2, V], Cpu>::from_parts(Tensor::from_vec(0..256));
        let plan = table
            .scatter::<m![W], m![V]>()
            .by_dram_byte_offsets::<m![K]>(index.view());
        alias.store(&device.tdma, &Tensor::from_vec((1..=128).map(|row| row * 8)));

        plan.from_dm(&mut device.tdma, updates);

        let mut expected = vec![-1; W::SIZE * V::SIZE];
        expected[2..258].copy_from_slice(&(0..256).collect::<Vec<_>>());
        assert_eq!(table.load().into_vec(), expected);
    }
}
