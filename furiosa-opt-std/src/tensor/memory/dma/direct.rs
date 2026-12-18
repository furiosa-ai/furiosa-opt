//! Direct DMA between two placements.
//!
//! One copy with a known source and destination, as opposed to the indirect families next door
//! ([`super::gather`], [`super::scatter`]) and to [`crate::tensor::memory::redistribute`]. Every
//! conversion here checks the same thing before it moves anything: that the two placements lay their
//! elements out in an order one transfer can produce, which is [`super::layout`]'s rule.
//!
//! Every copy is a primitive on a view, so it reads a whole tensor (`tensor.view()`) and a tile of
//! one alike. `to_dm`, `to_dram` and `to_spm` are also on `DmTensor`, `DramTensor` and `SpmTensor`,
//! as the one exception to "only a `#[primitive]` method is the interface": they are not
//! primitives, only call the view's on `self.view()`, and exist because copying a whole tensor is
//! too common to spell through its view.

use std::marker::PhantomData;

use furiosa_mapping::*;
use furiosa_opt_lower::DM_WRITE_ALIGN_BYTES;
use furiosa_opt_macro::primitive;

use super::layout::{assert_dm_dma_layout, assert_dma_layout};
use crate::Error;
use crate::backend::Backend;
use crate::constraints;
use crate::context::{Dma, DmaContext};
use crate::runtime::{Issued, Prepared, Submitted, Work};
use crate::scalar::{MaterializableScalar, Scalar};
use crate::tensor::Tensor;
use crate::tensor::memory::{
    DmTensor, DmTensorView, DmTensorViewMut, DramTensor, DramTensorView, DramTensorViewMut, HostTensor, SpmTensor,
    SpmTensorView, SpmTensorViewMut,
};
use std::future::Future;

impl<D: MaterializableScalar, Element: M, B: Backend> HostTensor<D, Element, B> {
    /// Prepares a transfer of this tensor to DRAM: `.await` stages it into a fresh device
    /// allocation, `.output(&mut dram).await` writes into an existing one.
    pub fn to_dram<'t, Chip: M, Element2: M>(
        &'t self,
        dma: &'t mut DmaContext<{ Dma::Pcie }, B>,
    ) -> Prepared<ToDram<'t, D, Element, Chip, Element2, B>> {
        Prepared::new(ToDram {
            host: self,
            dma,
            _marker: PhantomData,
        })
    }
}

impl<D: Scalar, Chip: M, Element: M, B: Backend> DramTensor<D, Chip, Element, B> {
    /// Prepares a transfer of this tensor to the host, which waits for the launches and transfers
    /// submitted before it that write the tensor: `.await` reads it into fresh host memory,
    /// `.output(&mut host).await` reads into an existing tensor, directly when that tensor is
    /// [`HostTensor::pinned`].
    pub fn to_host<'t, Element2: M>(
        &'t self,
        dma: &'t mut DmaContext<{ Dma::Pcie }, B>,
    ) -> Prepared<ToHost<'t, D, Chip, Element, Element2, B>>
    where
        D: MaterializableScalar,
    {
        Prepared::new(ToHost {
            dram: self,
            dma,
            _marker: PhantomData,
        })
    }
}

impl<'l, D: Scalar, Chip: M, Element: M, B: Backend, Chips> DramTensorView<'l, D, Chip, Element, B, Chips> {
    /// Writes to DRAM tensor view. The destination's `Chip2` is free of the
    /// source's `Chip`: a read source (Top padding) may target a `view_mut`
    /// destination (Bottom padding). `transpose` validates the live layout.
    #[primitive(DramTensorView::to_dram_view)]
    pub fn to_dram_view<const DMA: Dma, Chip2: M, Element2: M, Chips2>(
        self,
        dma: &mut DmaContext<{ DMA }, B>,
        dst: DramTensorViewMut<'l, D, Chip2, Element2, B, Chips2>,
    ) {
        self.read(dma, |src| dst.write(dma, |mut dst| dst.transpose(src, true)));
    }

    /// Writes to data memory tensor view.
    #[primitive(DramTensorView::to_dm_view)]
    pub fn to_dm_view<Chip2: M, Cluster: M, Slice: M, Element2: M>(
        self,
        dma: &mut DmaContext<{ Dma::Tensor }, B>,
        mut dst: DmTensorViewMut<'l, D, Chip2, Cluster, Slice, Element2, B>,
    ) {
        assert_dma_layout::<
            D,
            m![{ Chip }, { Element }],
            Element,
            m![{ Chip2 }, { Cluster }, { Slice }, { Element2 }],
            Element2,
        >(DM_WRITE_ALIGN_BYTES);
        self.read(dma, |src| dst.inner.transpose(src, true));
    }
}

impl<'a, D: Scalar, Chip: M, Element: M, B: Backend> DramTensorView<'a, D, Chip, Element, B> {
    /// Copies this DRAM region into a fresh SPM tensor.
    #[primitive(DramTensorView::to_spm)]
    pub fn to_spm<C2: M, P2: M, E2: M>(
        self,
        dma: &mut DmaContext<{ Dma::Tensor }, B>,
    ) -> SpmTensor<D, Chip, C2, P2, E2, B> {
        let mut output = SpmTensor::new(crate::tensor::Tensor::zeroed());
        self.read(dma, |src| output.inner.view_mut().transpose(src, true));
        output
    }

    /// Writes this DRAM region into an existing SPM destination view.
    #[primitive(DramTensorView::to_spm_view)]
    pub fn to_spm_view<C2: M, Cl2: M, P2: M, E2: M>(
        self,
        dma: &mut DmaContext<{ Dma::Tensor }, B>,
        mut dst: SpmTensorViewMut<'_, D, C2, Cl2, P2, E2, B>,
    ) {
        self.read(dma, |src| dst.inner.transpose(src, true));
    }
}

impl<'l, D: MaterializableScalar, Chip: M, Element: M, B: Backend, Chips>
    DramTensorView<'l, D, Chip, Element, B, Chips>
{
    /// Copies this DRAM region into a fresh DRAM allocation.
    #[primitive(DramTensorView::to_dram)]
    pub fn to_dram<const DMA: Dma, Element2: M>(
        self,
        dma: &mut DmaContext<{ DMA }, B>,
    ) -> DramTensor<D, Chip, Element2, B> {
        let dma = &*dma;
        self.read(dma, |src| DramTensor::from_value(dma, &src.read().transpose(true)))
    }

    /// Converts to data memory tensor.
    #[primitive(DramTensorView::to_dm)]
    pub fn to_dm<Cluster: M, Slice: M, Element2: M>(
        self,
        dma: &mut DmaContext<{ Dma::Tensor }, B>,
    ) -> DmTensor<D, Chip, Cluster, Slice, Element2, B> {
        assert_dma_layout::<
            D,
            m![{ Chip }, { Element }],
            Element,
            m![{ Chip }, { Cluster }, { Slice }, { Element2 }],
            Element2,
        >(DM_WRITE_ALIGN_BYTES);
        self.read(dma, |src| DmTensor::from_parts(src.read().transpose(true)))
    }
}

impl<'a, D: Scalar, Chip: M, Cluster: M, Pe: M, Element: M, B: Backend>
    SpmTensorView<'a, D, Chip, Cluster, Pe, Element, B>
{
    /// Copies this region into a fresh DRAM tensor.
    #[primitive(SpmTensorView::to_dram)]
    pub fn to_dram<E2: M>(self, dma: &mut DmaContext<{ Dma::Tensor }, B>) -> DramTensor<D, Chip, E2, B> {
        let mut staged = crate::tensor::Tensor::<D, Pair<Chip, E2>, B>::zeroed();
        staged.view_mut().transpose(self.inner, true);
        DramTensor::from_value(dma, &staged)
    }

    /// Writes this region into an existing DRAM destination view.
    #[primitive(SpmTensorView::to_dram_view)]
    pub fn to_dram_view<C2: M, E2: M, Chips>(
        self,
        dma: &mut DmaContext<{ Dma::Tensor }, B>,
        dst: DramTensorViewMut<'_, D, C2, E2, B, Chips>,
    ) {
        dst.write(dma, |mut dst| dst.transpose(self.inner, true));
    }

    /// Copies this region into a fresh SPM tensor.
    #[primitive(SpmTensorView::to_spm)]
    pub fn to_spm<C2: M, P2: M, E2: M>(
        self,
        _dma: &mut DmaContext<{ Dma::Tensor }, B>,
    ) -> SpmTensor<D, Chip, C2, P2, E2, B> {
        let mut output = SpmTensor::new(crate::tensor::Tensor::zeroed());
        output.inner.view_mut().transpose(self.inner, true);
        output
    }

    /// Writes this region into an existing SPM destination view.
    #[primitive(SpmTensorView::to_spm_view)]
    pub fn to_spm_view<C2: M, Cl2: M, P2: M, E2: M>(
        self,
        _dma: &mut DmaContext<{ Dma::Tensor }, B>,
        mut dst: SpmTensorViewMut<'_, D, C2, Cl2, P2, E2, B>,
    ) {
        dst.inner.transpose(self.inner, true);
    }

    /// Copies this region into a fresh DM tensor.
    #[primitive(SpmTensorView::to_dm)]
    pub fn to_dm<Slice2: M, Element2: M>(
        self,
        _dma: &mut DmaContext<{ Dma::Tensor }, B>,
    ) -> DmTensor<D, Chip, Cluster, Slice2, Element2, B> {
        assert_spm_to_dm::<D, Cluster, Pe, Element, Slice2, Element2>();
        let mut output = DmTensor::from_parts(Tensor::zeroed());
        output.inner.view_mut().transpose(self.inner, true);
        output
    }

    /// Writes this region into an existing DM destination view.
    #[primitive(SpmTensorView::to_dm_view)]
    pub fn to_dm_view<C2: M, Cl2: M, S2: M, E2: M>(
        self,
        _dma: &mut DmaContext<{ Dma::Tensor }, B>,
        mut dst: DmTensorViewMut<'_, D, C2, Cl2, S2, E2, B>,
    ) {
        assert_spm_to_dm::<D, Cluster, Pe, Element, S2, E2>();
        dst.inner.transpose(self.inner, true);
    }
}

impl<'l, D: Scalar, Chip: M, Cluster: M, Slice: M, Element: M, B: Backend>
    DmTensorView<'l, D, Chip, Cluster, Slice, Element, B>
{
    /// Copies this DM view into a fresh DRAM allocation.
    #[primitive(DmTensorView::to_dram)]
    pub fn to_dram<Element2: M>(self, dma: &mut DmaContext<{ Dma::Tensor }, B>) -> DramTensor<D, Chip, Element2, B> {
        let mut staged = Tensor::<D, Pair<Chip, Element2>, B>::zeroed();
        staged.view_mut().transpose(self.inner, true);
        DramTensor::from_value(dma, &staged)
    }

    /// Writes data to a mutable tensor view for DRAM. `Chip2` is free of the
    /// source's `Chip`: a read source (Top) may target a `view_mut` destination
    /// (Bottom). `transpose` validates the live layout.
    #[primitive(DmTensorView::to_dram_view)]
    pub fn to_dram_view<Chip2: M, Element2: M, Chips>(
        self,
        dma: &mut DmaContext<{ Dma::Tensor }, B>,
        dst: DramTensorViewMut<'l, D, Chip2, Element2, B, Chips>,
    ) {
        dst.write(dma, |mut dst| dst.transpose(self.inner, true));
    }

    /// Copies this DM view into a fresh SPM tensor with the requested PE and element mappings.
    #[primitive(DmTensorView::to_spm)]
    pub fn to_spm<Pe2: M, Element2: M>(
        self,
        _dma: &mut DmaContext<{ Dma::Tensor }, B>,
    ) -> SpmTensor<D, Chip, Cluster, Pe2, Element2, B> {
        assert_spm_staging::<D, Cluster, Slice, Element, Pe2, Element2>();
        let mut output = SpmTensor::new(Tensor::zeroed());
        output.inner.view_mut().transpose(self.inner, true);
        output
    }

    /// Writes this DM view into an existing SPM destination view.
    #[primitive(DmTensorView::to_spm_view)]
    pub fn to_spm_view<C2: M, Cl2: M, P2: M, E2: M>(
        self,
        _dma: &mut DmaContext<{ Dma::Tensor }, B>,
        mut dst: SpmTensorViewMut<'_, D, C2, Cl2, P2, E2, B>,
    ) {
        assert_spm_staging::<D, Cluster, Slice, Element, P2, E2>();
        dst.inner.transpose(self.inner, true);
    }

    /// Copies this DM view into a fresh DM tensor with the requested dimension mappings.
    #[primitive(DmTensorView::to_dm)]
    pub fn to_dm<Chip2: M, Cluster2: M, Slice2: M, Element2: M>(
        self,
        _dma: &mut DmaContext<{ Dma::Tensor }, B>,
    ) -> DmTensor<D, Chip2, Cluster2, Slice2, Element2, B> {
        assert_dm_dma_layout::<D, Chip, Cluster, Slice, Element, Chip2, Cluster2, Slice2, Element2>(
            DM_WRITE_ALIGN_BYTES,
        );
        let mut output = DmTensor::from_parts(Tensor::zeroed());
        output.inner.view_mut().transpose(self.inner, true);
        output
    }

    /// Writes data to a mutable tensor view for data memory. `Chip2`/`Cluster2`
    /// are free of the source's: a read source (Top) may target a `view_mut`
    /// destination (Bottom). `transpose` validates the live layout.
    #[primitive(DmTensorView::to_dm_view)]
    pub fn to_dm_view<Chip2: M, Cluster2: M, Slice2: M, Element2: M>(
        self,
        _dma: &mut DmaContext<{ Dma::Tensor }, B>,
        mut dst: DmTensorViewMut<'l, D, Chip2, Cluster2, Slice2, Element2, B>,
    ) {
        constraints::assert_dm_to_dm_dimension_preserved::<Chip, Chip2, Cluster, Cluster2, Slice, Slice2>();
        assert_dma_layout::<
            D,
            m![{ Cluster }, { Slice }, { Element }],
            Element,
            m![{ Cluster2 }, { Slice2 }, { Element2 }],
            Element2,
        >(DM_WRITE_ALIGN_BYTES);
        dst.inner.transpose(self.inner, true);
    }
}

/// The layout rule an SPM source and a DM destination must satisfy to move in one transfer.
fn assert_spm_to_dm<D: Scalar, Cluster: M, Pe: M, Element: M, Slice2: M, Element2: M>() {
    constraints::assert_pe_matches_slice::<Pe, Slice2>();
    assert_dma_layout::<
        D,
        m![{ Cluster }, { Pe }, { Element }],
        Element,
        m![{ Cluster }, { Slice2 }, { Element2 }],
        Element2,
    >(DM_WRITE_ALIGN_BYTES);
}

/// The layout rule a DM source and an SPM destination must satisfy to stage in one transfer.
fn assert_spm_staging<D: Scalar, Cluster: M, Slice: M, Element: M, Pe2: M, Element2: M>() {
    constraints::assert_pe_matches_slice::<Pe2, Slice>();
    // The hardware config treats SPM as non-SRAM, so staging uses DRAM access width 1.
    assert_dma_layout::<
        D,
        m![{ Cluster }, { Slice }, { Element }],
        Element,
        m![{ Cluster }, { Pe2 }, { Element2 }],
        Element2,
    >(1);
}

/// A host-to-DRAM transfer, as a [`Prepared`] holds it; see [`HostTensor::to_dram`].
#[doc(hidden)]
#[derive(Debug)]
pub struct ToDram<'t, D: MaterializableScalar, Element: M, Chip: M, Element2: M, B: Backend> {
    host: &'t HostTensor<D, Element, B>,
    dma: &'t mut DmaContext<{ Dma::Pcie }, B>,
    _marker: PhantomData<(Chip, Element2)>,
}

// The exception the module documentation names: a whole tensor's copy, through its view.

impl<D: MaterializableScalar, Chip: M, Element: M, B: Backend> DramTensor<D, Chip, Element, B> {
    /// **Exception to the primitive-only interface:** calls [`DramTensorView::to_spm`] on
    /// `self.view()`, the whole tensor.
    pub fn to_spm<Cluster: M, Pe: M, Element2: M>(
        &self,
        dma: &mut DmaContext<{ Dma::Tensor }, B>,
    ) -> SpmTensor<D, Chip, Cluster, Pe, Element2, B> {
        self.view().to_spm(dma)
    }

    /// **Exception to the primitive-only interface:** calls [`DramTensorView::to_dram`] on
    /// `self.view()`, the whole tensor.
    pub fn to_dram<const DMA: Dma, Element2: M>(
        &self,
        dma: &mut DmaContext<{ DMA }, B>,
    ) -> DramTensor<D, Chip, Element2, B> {
        self.view().to_dram(dma)
    }

    /// **Exception to the primitive-only interface:** calls [`DramTensorView::to_dm`] on
    /// `self.view()`, the whole tensor.
    pub fn to_dm<Cluster: M, Slice: M, Element2: M>(
        &self,
        dma: &mut DmaContext<{ Dma::Tensor }, B>,
    ) -> DmTensor<D, Chip, Cluster, Slice, Element2, B> {
        self.view().to_dm(dma)
    }
}

impl<D: Scalar, Chip: M, Cluster: M, Pe: M, Element: M, B: Backend> SpmTensor<D, Chip, Cluster, Pe, Element, B> {
    /// **Exception to the primitive-only interface:** calls [`SpmTensorView::to_dram`] on
    /// `self.view()`, the whole tensor.
    pub fn to_dram<Element2: M>(&self, dma: &mut DmaContext<{ Dma::Tensor }, B>) -> DramTensor<D, Chip, Element2, B> {
        self.view().to_dram(dma)
    }

    /// **Exception to the primitive-only interface:** calls [`SpmTensorView::to_spm`] on
    /// `self.view()`, the whole tensor.
    pub fn to_spm<Cluster2: M, Pe2: M, Element2: M>(
        &self,
        dma: &mut DmaContext<{ Dma::Tensor }, B>,
    ) -> SpmTensor<D, Chip, Cluster2, Pe2, Element2, B> {
        self.view().to_spm(dma)
    }

    /// **Exception to the primitive-only interface:** calls [`SpmTensorView::to_dm`] on
    /// `self.view()`, the whole tensor.
    pub fn to_dm<Slice2: M, Element2: M>(
        &self,
        dma: &mut DmaContext<{ Dma::Tensor }, B>,
    ) -> DmTensor<D, Chip, Cluster, Slice2, Element2, B> {
        self.view().to_dm(dma)
    }
}

impl<D: Scalar, Chip: M, Cluster: M, Slice: M, Element: M, B: Backend> DmTensor<D, Chip, Cluster, Slice, Element, B> {
    /// **Exception to the primitive-only interface:** calls [`DmTensorView::to_dram`] on
    /// `self.view()`, the whole tensor.
    pub fn to_dram<Element2: M>(&self, dma: &mut DmaContext<{ Dma::Tensor }, B>) -> DramTensor<D, Chip, Element2, B> {
        self.view().to_dram(dma)
    }

    /// **Exception to the primitive-only interface:** calls [`DmTensorView::to_spm`] on
    /// `self.view()`, the whole tensor.
    pub fn to_spm<Pe2: M, Element2: M>(
        &self,
        dma: &mut DmaContext<{ Dma::Tensor }, B>,
    ) -> SpmTensor<D, Chip, Cluster, Pe2, Element2, B> {
        self.view().to_spm(dma)
    }

    /// **Exception to the primitive-only interface:** calls [`DmTensorView::to_dm`] on
    /// `self.view()`, the whole tensor.
    pub fn to_dm<Chip2: M, Cluster2: M, Slice2: M, Element2: M>(
        &self,
        dma: &mut DmaContext<{ Dma::Tensor }, B>,
    ) -> DmTensor<D, Chip2, Cluster2, Slice2, Element2, B> {
        self.view().to_dm(dma)
    }
}

impl<'t, D: MaterializableScalar, Element: M, Chip: M, Element2: M, B: Backend>
    ToDram<'t, D, Element, Chip, Element2, B>
{
    /// Writes the host tensor into `dram`, relaid out on the host first unless it already lays the
    /// cells out as `dram` does, since a backend moves bytes unchanged.
    async fn write(self, dram: &mut DramTensor<D, Chip, Element2, B>) -> Result<(), Error> {
        if same_layout::<Element, Pair<Chip, Element2>>() {
            return self
                .dma
                .to_dram([(B::bytes(self.host.storage()), dram.memory_mut())])
                .await;
        }
        let staged: Tensor<D, m![{ Chip }, { Element2 }], B> = self.host.inner().transpose(true);
        self.dma.to_dram([(B::bytes(&staged.inner), dram.memory_mut())]).await
    }
}

impl<'t, D: MaterializableScalar, Element: M, Chip: M, Element2: M, B: Backend> Work
    for ToDram<'t, D, Element, Chip, Element2, B>
{
    type Output = DramTensor<D, Chip, Element2, B>;
    type Future = Issued<impl Future<Output = Result<Self::Output, Error>>>;

    fn submit(self) -> Submitted<Self::Future> {
        async move {
            let mut dram = DramTensor::alloc_in(self.dma.device(), crate::runtime::Kind::Dram)?;
            self.write(&mut dram).await?;
            Ok(dram)
        }
        .submit()
    }
}

impl<'t, D: MaterializableScalar, Element: M, Chip: M, Element2: M, B: Backend>
    Prepared<ToDram<'t, D, Element, Chip, Element2, B>>
{
    /// Writes into `dram`'s existing device allocation instead of a fresh one.
    pub fn output(
        self,
        dram: &'t mut DramTensor<D, Chip, Element2, B>,
    ) -> Prepared<impl Future<Output = Result<(), Error>>> {
        Prepared::new(self.into_work().write(dram))
    }
}

/// A DRAM-to-host transfer, as a [`Prepared`] holds it; see [`DramTensor::to_host`].
#[doc(hidden)]
#[derive(Debug)]
pub struct ToHost<'t, D: MaterializableScalar, Chip: M, Element: M, Element2: M, B: Backend> {
    dram: &'t DramTensor<D, Chip, Element, B>,
    dma: &'t mut DmaContext<{ Dma::Pcie }, B>,
    _marker: PhantomData<Element2>,
}

impl<'t, D: MaterializableScalar, Chip: M, Element: M, Element2: M, B: Backend>
    ToHost<'t, D, Chip, Element, Element2, B>
{
    /// Reads the DRAM tensor into `host`, relaid out on the host after unless `host` lays the cells
    /// out as the DRAM tensor does, since a backend moves bytes unchanged.
    async fn read(self, host: &mut HostTensor<D, Element2, B>) -> Result<(), Error> {
        let from = self.dram.memory();
        if same_layout::<Element2, Pair<Chip, Element>>() {
            return from.to_host(self.dma).output(B::bytes_mut(host.storage_mut())).await;
        }
        let mut staged = Tensor::<D, m![{ Chip }, { Element }], B>::zeroed();
        from.to_host(self.dma).output(B::bytes_mut(&mut staged.inner)).await?;
        *host = staged.transpose(true).into();
        Ok(())
    }
}

impl<'t, D: MaterializableScalar, Chip: M, Element: M, Element2: M, B: Backend> Work
    for ToHost<'t, D, Chip, Element, Element2, B>
{
    type Output = HostTensor<D, Element2, B>;
    type Future = Issued<impl Future<Output = Result<Self::Output, Error>>>;

    fn submit(self) -> Submitted<Self::Future> {
        async move {
            let mut host = HostTensor::from(Tensor::zeroed());
            self.read(&mut host).await?;
            Ok(host)
        }
        .submit()
    }
}

impl<'t, D: MaterializableScalar, Chip: M, Element: M, Element2: M, B: Backend>
    Prepared<ToHost<'t, D, Chip, Element, Element2, B>>
{
    /// Reads into `host`'s own memory instead of fresh memory.
    pub fn output(self, host: &'t mut HostTensor<D, Element2, B>) -> Prepared<impl Future<Output = Result<(), Error>>> {
        Prepared::new(self.into_work().read(host))
    }
}

/// Whether `A` and `B` lay the same cells out in the same order, so their bytes agree.
fn same_layout<A: M, B: M>() -> bool {
    A::SIZE == B::SIZE && A::to_value().normalize() == B::to_value().normalize()
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::backend::Cpu;
    use crate::runtime::{Device, Topology};

    #[test]
    fn cpu_to_dm_moves_a_chip_axis_into_the_element() {
        axes![A = 2, C = 2];

        let input = DmTensor::<i32, m![A], m![1], m![1 # 64], m![C], Cpu>::from_parts(Tensor::from_vec(
            (0..A::SIZE * 64 * C::SIZE).map(|value| value as i32),
        ));
        let mut device = Device::new(Topology { chips: 1, pes: 8 }).unwrap();
        let output = input.to_dm::<m![2], m![1], m![1 # 64], m![A, C]>(&mut device.tdma);

        let output_chip_size = 64 * A::SIZE * C::SIZE;
        let mut expected = vec![0; 2 * output_chip_size];
        expected[..4].copy_from_slice(&[0, 1, 128, 129]);
        expected[output_chip_size..output_chip_size + 4].copy_from_slice(&[0, 1, 128, 129]);
        assert_eq!(output.view().inner.read().into_vec(), expected);
    }
}
