//! Untyped host-DRAM copies: `to_dram` on host bytes and `to_host` on device bytes, as tensors move.

use std::future::Future;

use super::{
    DramBuffer, DramBufferSlice, DramBufferSliceMut, HostBuffer, HostBufferSlice, HostBufferSliceMut, Issued, Kind,
    Prepared, Submitted, Work,
};
use crate::Error;
use crate::backend::Backend;
use crate::context::{Dma, DmaContext};

impl<B: Backend> DmaContext<{ Dma::Pcie }, B> {
    /// Copies host bytes into existing DRAM slices in one runtime write, in pair order.
    /// A length mismatch in any pair refuses the whole batch before copying.
    pub fn to_dram<'a>(
        &'a mut self,
        pairs: impl IntoIterator<Item = (impl Into<HostBufferSlice<'a>>, impl Into<DramBufferSliceMut<'a, B>>)>,
    ) -> Prepared<impl Future<Output = Result<(), Error>>> {
        let pairs = pairs
            .into_iter()
            .map(|(host, to)| (host.into(), to.into()))
            .collect::<Vec<_>>();
        Prepared::new(async move {
            if pairs
                .iter()
                .any(|(host, to)| host.0.bytes().len() != to.region.host_len())
            {
                return Err(Error::Invalid("the host bytes do not match the memory on its chips"));
            }
            B::write(self.device(), pairs).await
        })
    }

    /// Copies existing DRAM slices into host bytes in one runtime read, in pair order.
    /// A length mismatch in any pair refuses the whole batch before copying.
    pub fn to_host<'a>(
        &'a mut self,
        pairs: impl IntoIterator<Item = (impl Into<DramBufferSlice<'a, B>>, impl Into<HostBufferSliceMut<'a>>)>,
    ) -> Prepared<impl Future<Output = Result<(), Error>>> {
        let pairs = pairs
            .into_iter()
            .map(|(from, host)| (from.into(), host.into()))
            .collect::<Vec<_>>();
        Prepared::new(async move {
            if pairs.iter().any(|(from, host)| host.0.len() != from.region.host_len()) {
                return Err(Error::Invalid("the host bytes do not match the memory on its chips"));
            }
            B::read(self.device(), pairs).await
        })
    }
}

impl HostBuffer {
    /// Prepares a copy of these bytes to DRAM; see [`HostBufferSlice::to_dram`].
    pub fn to_dram<'t, B: Backend>(&'t self, dma: &'t mut DmaContext<{ Dma::Pcie }, B>) -> Prepared<ToDram<'t, B>> {
        HostBufferSlice::from(self).to_dram(dma)
    }
}

impl<'t> HostBufferSlice<'t> {
    /// Prepares a copy of these bytes to DRAM, once the device work submitted before it on the
    /// destination ended: `.await` copies them into a fresh buffer that holds an
    /// equal share on every chip, `.output(to)` into existing memory whose chips hold exactly these
    /// bytes, chip after chip in rank order.
    pub fn to_dram<B: Backend>(self, dma: &'t mut DmaContext<{ Dma::Pcie }, B>) -> Prepared<ToDram<'t, B>> {
        Prepared::new(ToDram { from: self, dma })
    }
}

impl<B: Backend> DramBuffer<B> {
    /// Prepares a copy of this buffer to the host; see [`DramBufferSlice::to_host`].
    pub fn to_host<'t>(&'t self, dma: &'t mut DmaContext<{ Dma::Pcie }, B>) -> Prepared<ToHost<'t, B>> {
        DramBufferSlice::from(self).to_host(dma)
    }
}

impl<'t, B: Backend> DramBufferSlice<'t, B> {
    /// Prepares a copy of this memory to the host, chip after chip in rank order, once the device
    /// work submitted before it that writes the memory ended: `.await` copies it into a fresh
    /// [`HostBuffer`], `.output(to)` into host bytes of exactly its length.
    pub fn to_host(self, dma: &'t mut DmaContext<{ Dma::Pcie }, B>) -> Prepared<ToHost<'t, B>> {
        Prepared::new(ToHost { from: self, dma })
    }
}

/// A host-to-DRAM copy of bytes, as a [`Prepared`] holds it; see [`HostBufferSlice::to_dram`].
#[doc(hidden)]
#[derive(Debug)]
pub struct ToDram<'t, B: Backend> {
    from: HostBufferSlice<'t>,
    dma: &'t mut DmaContext<{ Dma::Pcie }, B>,
}

impl<B: Backend> ToDram<'_, B> {
    async fn write(self, to: DramBufferSliceMut<'_, B>) -> Result<(), Error> {
        self.dma.to_dram([(self.from, to)]).await
    }
}

impl<'t, B: Backend> Work for ToDram<'t, B> {
    type Output = DramBuffer<B>;
    type Future = Issued<impl Future<Output = Result<DramBuffer<B>, Error>>>;

    fn submit(self) -> Submitted<Self::Future> {
        async move {
            let chips = usize::from(B::topology(self.dma.device()).chips);
            let len = self.from.0.bytes().len();
            if !len.is_multiple_of(chips) {
                return Err(Error::Invalid("the host bytes do not split evenly across the chips"));
            }
            let mut buffer = DramBuffer(B::alloc(self.dma.device(), Kind::Dram, len / chips)?);
            self.write(DramBufferSliceMut::from(&mut buffer)).await?;
            Ok(buffer)
        }
        .submit()
    }
}

impl<'t, B: Backend> Prepared<ToDram<'t, B>> {
    /// Copies into `to`, a buffer or a [`DramBuffer::slice_mut`] of one, instead of a fresh buffer.
    pub fn output(self, to: impl Into<DramBufferSliceMut<'t, B>>) -> Prepared<impl Future<Output = Result<(), Error>>> {
        Prepared::new(self.into_work().write(to.into()))
    }
}

/// A DRAM-to-host copy of bytes, as a [`Prepared`] holds it; see [`DramBufferSlice::to_host`].
#[doc(hidden)]
#[derive(Debug)]
pub struct ToHost<'t, B: Backend> {
    from: DramBufferSlice<'t, B>,
    dma: &'t mut DmaContext<{ Dma::Pcie }, B>,
}

impl<B: Backend> ToHost<'_, B> {
    async fn read(self, to: HostBufferSliceMut<'_>) -> Result<(), Error> {
        self.dma.to_host([(self.from, to)]).await
    }
}

impl<'t, B: Backend> Work for ToHost<'t, B> {
    type Output = HostBuffer;
    type Future = Issued<impl Future<Output = Result<HostBuffer, Error>>>;

    fn submit(self) -> Submitted<Self::Future> {
        async move {
            let mut host = HostBuffer::zero(self.from.region.host_len());
            self.read(HostBufferSliceMut::from(&mut host)).await?;
            Ok(host)
        }
        .submit()
    }
}

impl<'t, B: Backend> Prepared<ToHost<'t, B>> {
    /// Copies into `to`, host bytes or a [`HostBuffer`], instead of a fresh [`HostBuffer`].
    pub fn output(self, to: impl Into<HostBufferSliceMut<'t>>) -> Prepared<impl Future<Output = Result<(), Error>>> {
        Prepared::new(self.into_work().read(to.into()))
    }
}
