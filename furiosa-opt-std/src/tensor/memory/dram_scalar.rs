use std::future::Future;
use std::marker::PhantomData;

use furiosa_opt_macro::primitive;

use crate::Error;
use crate::backend::{Backend, Cpu};
use crate::context::{Dma, DmaContext};
use crate::runtime::{
    CurrentBackend, DramBufferSlice, DramBufferSliceMut, HostBuffer, Issued, Prepared, Submitted, Work,
};
use crate::scalar::{RuntimeScalar, Scalar};

/// One scalar value replicated in the local DRAM of every chip in the launch group.
#[primitive(DramScalar)]
pub struct DramScalar<D: RuntimeScalar, B: Backend = CurrentBackend> {
    /// The memory the value lives in, the same bytes on every chip.
    buffer: B::Buffer,
    value: PhantomData<D>,
}

impl<D: RuntimeScalar, B: Backend> std::fmt::Debug for DramScalar<D, B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DramScalar").field("buffer", &self.buffer).finish()
    }
}

impl<D: RuntimeScalar, B: Backend> DramScalar<D, B> {
    /// Prepares a copy of one host value to DRAM: `.await` copies it into a fresh scalar,
    /// `.output(&mut scalar)` into an existing one.
    pub fn from_host(value: D, dma: &mut DmaContext<{ Dma::Pcie }, B>) -> Prepared<FromHost<'_, D, B>> {
        Prepared::new(FromHost { value, dma })
    }

    /// Loads the value into an SPM scalar every chip and cluster can read.
    #[primitive(DramScalar::to_spm)]
    pub fn to_spm(&self, dma: &mut DmaContext<{ Dma::Tensor }, B>) -> D {
        let bytes: HostBuffer = dma.load::<D::Storage>(self.memory()).into();
        D::from_storage(D::Storage::load(&bytes, 0))
    }
}

/// The host backend's device memory is host memory, so its scalars read synchronously.
impl<D: RuntimeScalar> DramScalar<D, Cpu> {
    /// The scalar's packed DRAM image on one chip.
    pub fn to_buf(&self) -> Vec<u8> {
        let memory = self.memory();
        let bytes = memory.buffer.load(&memory.region);
        Self::encode(D::from_storage(D::Storage::load(&bytes, 0)))
    }
}

impl<D: RuntimeScalar, B: Backend> DramScalar<D, B> {
    /// A scalar in a new, uninitialized allocation on `device`.
    pub(crate) fn alloc_in(device: &B::Device) -> Result<Self, Error> {
        Ok(Self {
            buffer: B::alloc(device, crate::runtime::Kind::Dram, D::Storage::buf_bytes(1))?,
            value: PhantomData,
        })
    }

    /// The memory the value lives in.
    pub(crate) fn memory(&self) -> DramBufferSlice<'_, B> {
        DramBufferSlice::whole(&self.buffer)
    }

    pub(crate) fn memory_mut(&mut self) -> DramBufferSliceMut<'_, B> {
        DramBufferSliceMut::whole(&mut self.buffer)
    }

    pub(crate) fn encode(value: D) -> Vec<u8> {
        D::Storage::to_buf(&[value.into_storage()])
    }
}

/// A host value's copy to DRAM, as a [`Prepared`] holds it; see [`DramScalar::from_host`].
#[doc(hidden)]
#[derive(Debug)]
pub struct FromHost<'t, D: RuntimeScalar, B: Backend> {
    value: D,
    dma: &'t mut DmaContext<{ Dma::Pcie }, B>,
}

impl<D: RuntimeScalar, B: Backend> FromHost<'_, D, B> {
    async fn write(self, scalar: &mut DramScalar<D, B>) -> Result<(), Error> {
        let memory = scalar.memory_mut();
        let bytes = DramScalar::<D, B>::encode(self.value).repeat(memory.region.chips.count_ones() as usize);
        self.dma.to_dram([(&bytes, memory)]).await
    }
}

impl<'t, D: RuntimeScalar, B: Backend> Work for FromHost<'t, D, B> {
    type Output = DramScalar<D, B>;
    type Future = Issued<impl Future<Output = Result<DramScalar<D, B>, Error>>>;

    fn submit(self) -> Submitted<Self::Future> {
        async move {
            let mut scalar = DramScalar::alloc_in(self.dma.device())?;
            self.write(&mut scalar).await?;
            Ok(scalar)
        }
        .submit()
    }
}

impl<'t, D: RuntimeScalar, B: Backend> Prepared<FromHost<'t, D, B>> {
    /// Copies into `scalar`'s existing DRAM allocation instead of a fresh one.
    pub fn output(self, scalar: &'t mut DramScalar<D, B>) -> Prepared<impl Future<Output = Result<(), Error>>> {
        Prepared::new(self.into_work().write(scalar))
    }
}
