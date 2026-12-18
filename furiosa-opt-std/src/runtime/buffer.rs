//! Device memory and the host memory that transfers move it from and to.

use std::fmt::{self, Debug};
use std::ops::{Deref, DerefMut, Range, RangeBounds, RangeFull};

use crate::Error;
use crate::backend::{Allocation, Backend, Runtime};
use crate::runtime::{CurrentBackend, Kind, Usage};

/// A byte range at the same offset on every chip of a device, which a
/// [`DramTensor`](crate::tensor::memory::DramTensor) takes by `TryFrom` and gives back by
/// `into_buffer`. [`DramBuffer::slice`] picks chips and a byte range of each, for a transfer or,
/// through `DramTensorView::try_from`, a typed tensor view. It splits into disjoint owners with
/// `split_at`, and has no `Clone`; `alias` makes a second owner. Compiled launches reuse
/// memory in submission order under their executable's ordering contract, including peer accesses,
/// and a transfer waits for the device work submitted before it on its bytes; a launch that
/// conflicts with other work outside that ordered overlap is `DeviceError::Busy`.
/// `addr()` is where it starts.
pub struct DramBuffer<B: Runtime = CurrentBackend>(pub(crate) B::Buffer);

impl<B: Backend> DramBuffer<B> {
    /// `bytes` uninitialized bytes on every chip of `device`, which a multi-chip function's device
    /// code reaches only on its own chip; [`DeviceError::OutOfMemory`](super::DeviceError) when no
    /// span is free.
    pub fn alloc(device: &super::Device<B>, bytes: usize) -> Result<Self, Error> {
        B::alloc(device.pdma.device(), Kind::Dram, bytes).map(Self)
    }

    /// `bytes` uninitialized bytes on every chip of `device` that the other chips' device code may
    /// write too: a function whose cross-chip transfer lands in a caller's buffer binds only these.
    /// Each chip sees its peers' DRAM through a few 4-GiB windows, so this memory is scarce.
    pub fn alloc_shared(device: &super::Device<B>, bytes: usize) -> Result<Self, Error> {
        B::alloc(device.pdma.device(), Kind::DramShared, bytes).map(Self)
    }

    /// Resolves once the launches and transfers submitted before this call that write these bytes
    /// ended, without copying them.
    pub fn ready(&self) -> impl Future<Output = Result<(), Error>> + Send + use<B> {
        self.0.ready()
    }

    /// Bytes on each chip (a `DramTensor`'s `size()` counts every chip).
    pub fn size(&self) -> usize {
        self.0.size()
    }

    /// Where the buffer starts in each chip's range.
    pub fn addr(&self) -> usize {
        self.0.addr()
    }

    /// Two owners: every chip's bytes before `offset`, and from it on.
    pub fn split_at(self, offset: usize) -> Result<(Self, Self), Error> {
        if offset > self.size() {
            return Err(Error::Invalid("the offset is outside the buffer"));
        }
        let (head, tail) = self.0.split_at(offset)?;
        Ok((Self(head), Self(tail)))
    }

    /// Another owner of `bytes` of every chip's range, sharing them without a copy.
    pub fn alias(&self, bytes: impl RangeBounds<usize>) -> Result<Self, Error> {
        let bytes =
            std::slice::try_range(bytes, ..self.size()).ok_or(Error::Invalid("the range is outside the buffer"))?;
        self.0.alias(bytes).map(Self)
    }

    /// `bytes` of each chip's range on `chips`, to copy to the host with [`DramBufferSlice::to_host`].
    pub fn slice(
        &self,
        chips: impl Into<Chips>,
        bytes: impl RangeBounds<usize>,
    ) -> Result<DramBufferSlice<'_, B>, Error> {
        Ok(DramBufferSlice {
            region: self.region(chips.into(), bytes)?,
            buffer: &self.0,
        })
    }

    /// `bytes` of each chip's range on `chips`, for a copy from the host to `.output(..)` into.
    pub fn slice_mut(
        &mut self,
        chips: impl Into<Chips>,
        bytes: impl RangeBounds<usize>,
    ) -> Result<DramBufferSliceMut<'_, B>, Error> {
        Ok(DramBufferSliceMut {
            region: self.region(chips.into(), bytes)?,
            buffer: &mut self.0,
        })
    }

    fn region(&self, chips: Chips, bytes: impl RangeBounds<usize>) -> Result<Region, Error> {
        let chips = chips
            .within(self.0.chips())
            .ok_or(Error::Invalid("the chips are outside the buffer"))?;
        let bytes =
            std::slice::try_range(bytes, ..self.size()).ok_or(Error::Invalid("the range is outside the buffer"))?;
        Ok(Region { chips, bytes })
    }
}

/// A set of a device's chip ranks: `..` for every chip, a range, one rank, or an array of ranks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chips(Ranks);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ranks {
    All,
    /// One bit per rank; ranks from 63 on share the top bit, which no buffer's chips include.
    // ponytail: one u64 of ranks; widen when a device holds more than 63 chips.
    Mask(u64),
}

impl Chips {
    fn ranks(ranks: impl IntoIterator<Item = usize>) -> Self {
        Self(Ranks::Mask(
            ranks.into_iter().fold(0, |mask, rank| mask | 1 << rank.min(63)),
        ))
    }

    /// These ranks as a mask among a buffer's ranks `0..chips`, or `None` when one is outside.
    fn within(self, chips: usize) -> Option<u64> {
        let all = (1u64 << chips.min(63)) - 1;
        match self.0 {
            Ranks::All => Some(all),
            Ranks::Mask(mask) => (mask & !all == 0).then_some(mask),
        }
    }
}

impl From<RangeFull> for Chips {
    fn from(_: RangeFull) -> Self {
        Self(Ranks::All)
    }
}

impl From<Range<usize>> for Chips {
    fn from(ranks: Range<usize>) -> Self {
        Self::ranks(ranks)
    }
}

impl From<usize> for Chips {
    fn from(rank: usize) -> Self {
        Self::ranks([rank])
    }
}

impl<const N: usize> From<[usize; N]> for Chips {
    fn from(ranks: [usize; N]) -> Self {
        Self::ranks(ranks)
    }
}

/// The chips and per-chip bytes a transfer moves; the host side is those bytes, chip after chip
/// in rank order.
#[derive(Clone, Debug)]
pub(crate) struct Region {
    /// One bit per rank.
    pub(crate) chips: u64,
    pub(crate) bytes: Range<usize>,
}

impl Region {
    pub(super) fn whole(buffer: &impl Allocation) -> Self {
        Self {
            chips: (1 << buffer.chips()) - 1,
            bytes: 0..buffer.size(),
        }
    }

    /// Host bytes this region takes: its bytes on each of its chips.
    pub(crate) fn host_len(&self) -> usize {
        self.bytes.len() * self.chips.count_ones() as usize
    }
}

/// Part of a [`DramBuffer`] to read: some of its chips and a byte range of each.
#[derive(Debug)]
pub struct DramBufferSlice<'a, B: Runtime = CurrentBackend> {
    pub(crate) buffer: &'a B::Buffer,
    pub(crate) region: Region,
}

/// Part of a [`DramBuffer`] to write: some of its chips and a byte range of each.
#[derive(Debug)]
pub struct DramBufferSliceMut<'a, B: Runtime = CurrentBackend> {
    pub(crate) buffer: &'a mut B::Buffer,
    pub(crate) region: Region,
}

impl<'a, B: Backend> DramBufferSlice<'a, B> {
    /// Bytes this slice covers on each of its chips.
    pub fn size(&self) -> usize {
        self.region.bytes.len()
    }

    /// Whether the slice covers no bytes.
    pub fn is_empty(&self) -> bool {
        self.region.bytes.is_empty()
    }

    /// [`Error::Invalid`] unless the slice covers every chip of its buffer, as a launch binds it.
    pub(crate) fn check_every_chip(&self) -> Result<(), Error> {
        if self.region.chips != Region::whole(self.buffer).chips {
            return Err(Error::Invalid("a launch argument must span every chip of its buffer"));
        }
        Ok(())
    }

    /// Every chip and byte of `buffer`.
    pub(crate) fn whole(buffer: &'a B::Buffer) -> Self {
        Self {
            region: Region::whole(buffer),
            buffer,
        }
    }

    /// The first `mid` bytes on each chip, and the rest.
    pub(crate) fn split_at(self, mid: usize) -> (Self, Self) {
        let Range { start, end } = self.region.bytes;
        assert!(
            mid <= end - start,
            "split at {mid} past a slice of {} bytes",
            end - start
        );
        let part = |bytes| Self {
            buffer: self.buffer,
            region: Region {
                chips: self.region.chips,
                bytes,
            },
        };
        (part(start..start + mid), part(start + mid..end))
    }
}

impl<'a, B: Backend> DramBufferSliceMut<'a, B> {
    /// Every chip and byte of `buffer`.
    pub(crate) fn whole(buffer: &'a mut B::Buffer) -> Self {
        Self {
            region: Region::whole(buffer),
            buffer,
        }
    }

    /// The same bytes, to read.
    pub(crate) fn as_ref(&self) -> DramBufferSlice<'_, B> {
        DramBufferSlice {
            buffer: &*self.buffer,
            region: self.region.clone(),
        }
    }
}

impl<B: Backend> Clone for DramBufferSlice<'_, B> {
    fn clone(&self) -> Self {
        Self {
            buffer: self.buffer,
            region: self.region.clone(),
        }
    }
}

impl<'a, B: Backend> From<&'a DramBuffer<B>> for DramBufferSlice<'a, B> {
    fn from(buffer: &'a DramBuffer<B>) -> Self {
        buffer.slice(.., ..).expect("every chip and byte is inside the buffer")
    }
}

impl<'a, B: Backend> From<&'a mut DramBuffer<B>> for DramBufferSliceMut<'a, B> {
    fn from(buffer: &'a mut DramBuffer<B>) -> Self {
        buffer
            .slice_mut(.., ..)
            .expect("every chip and byte is inside the buffer")
    }
}

/// Host memory for transfers: page-locked where the system provides it, so a transfer reads or
/// writes it directly and asynchronously; otherwise ordinary memory, such as a `Vec<u8>` or an
/// owner the caller allocated ([`HostBuffer::from_owner`]), whose transfer completes before its
/// first poll returns. CPU access through `Deref` waits for any transfer still using it.
///
/// # Panics
/// CPU access panics if failed device work leaves the pinned buffer's contents unknown.
pub struct HostBuffer(HostMemory);

enum HostMemory {
    Pinned(furiosa_opt_rt::Pinned),
    Pageable(Box<dyn Owner>),
}

/// Ordinary memory a [`HostBuffer`] can own.
trait Owner: AsRef<[u8]> + AsMut<[u8]> + Send + Sync {}

impl<T: AsRef<[u8]> + AsMut<[u8]> + Send + Sync> Owner for T {}

impl HostBuffer {
    /// `len` zeroed bytes, page-locked where the system provides it.
    pub fn zero(len: usize) -> Self {
        // ponytail: an allocation that cannot be page-locked stays usable, only synchronous.
        furiosa_opt_rt::Pinned::zeroed(len)
            .map_or_else(|_| Self::from(vec![0; len]), |pinned| Self(HostMemory::Pinned(pinned)))
    }

    /// `owner`'s bytes as they are, in ordinary memory the caller allocated (such as a HugeTLB or
    /// file mapping). The buffer owns `owner` and drops it whole; callers whose mapping is longer
    /// than the bytes a tensor needs expose only the active slice through `AsRef<[u8]>` / `AsMut<[u8]>`.
    pub fn from_owner(owner: impl AsRef<[u8]> + AsMut<[u8]> + Send + Sync + 'static) -> Self {
        Self(HostMemory::Pageable(Box::new(owner)))
    }

    /// Bytes of memory. Unlike the slice `Deref` gives, it does not wait for transfers using it.
    pub fn len(&self) -> usize {
        match &self.0 {
            HostMemory::Pinned(pinned) => pinned.len(),
            HostMemory::Pageable(owner) => (**owner).as_ref().len(),
        }
    }

    /// Whether the memory holds no bytes.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether the memory is page-locked, so transfers use it directly and asynchronously.
    pub fn is_pinned(&self) -> bool {
        matches!(self.0, HostMemory::Pinned(_))
    }

    /// The same bytes, moved to page-locked memory; empty or already pinned memory stays.
    pub(crate) fn pin(self) -> Result<Self, Error> {
        match self.0 {
            HostMemory::Pageable(owner) if !(*owner).as_ref().is_empty() => {
                let bytes = (*owner).as_ref();
                let mut pinned = furiosa_opt_rt::Pinned::zeroed(bytes.len())?;
                pinned.copy_from_slice(bytes);
                Ok(Self(HostMemory::Pinned(pinned)))
            }
            memory => Ok(Self(memory)),
        }
    }

    /// `bytes` of this memory, to copy to a device with [`HostBufferSlice::to_dram`].
    pub fn slice(&self, bytes: impl RangeBounds<usize>) -> Result<HostBufferSlice<'_>, Error> {
        let bytes =
            std::slice::try_range(bytes, ..self.len()).ok_or(Error::Invalid("the range is outside the host buffer"))?;
        Ok(HostBufferSlice(match &self.0 {
            HostMemory::Pinned(pinned) => pinned.slice(bytes),
            HostMemory::Pageable(owner) => (**owner).as_ref()[bytes].into(),
        }))
    }

    /// `bytes` of this memory, for a copy from a device to `.output(..)` into.
    pub fn slice_mut(&mut self, bytes: impl RangeBounds<usize>) -> Result<HostBufferSliceMut<'_>, Error> {
        let bytes =
            std::slice::try_range(bytes, ..self.len()).ok_or(Error::Invalid("the range is outside the host buffer"))?;
        Ok(HostBufferSliceMut(match &mut self.0 {
            HostMemory::Pinned(pinned) => pinned.slice_mut(bytes),
            HostMemory::Pageable(owner) => (&mut (**owner).as_mut()[bytes]).into(),
        }))
    }
}

impl Deref for HostBuffer {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match &self.0 {
            HostMemory::Pinned(pinned) => pinned,
            HostMemory::Pageable(owner) => (**owner).as_ref(),
        }
    }
}

impl DerefMut for HostBuffer {
    fn deref_mut(&mut self) -> &mut [u8] {
        match &mut self.0 {
            HostMemory::Pinned(pinned) => pinned,
            HostMemory::Pageable(owner) => (**owner).as_mut(),
        }
    }
}

impl Debug for HostBuffer {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("HostBuffer")
            .field("pinned", &self.is_pinned())
            .field("len", &self.len())
            .finish()
    }
}

/// A copy of `bytes` in memory [`HostBuffer::zero`] provides.
impl<T: AsRef<[u8]> + ?Sized> From<&T> for HostBuffer {
    fn from(bytes: &T) -> Self {
        let mut host = Self::zero(bytes.as_ref().len());
        host.copy_from_slice(bytes.as_ref());
        host
    }
}

/// The vector's memory as it is: ordinary memory.
impl From<Vec<u8>> for HostBuffer {
    fn from(bytes: Vec<u8>) -> Self {
        Self::from_owner(bytes)
    }
}

/// A copy of the buffer's bytes.
impl From<HostBuffer> for Vec<u8> {
    fn from(host: HostBuffer) -> Self {
        host.to_vec()
    }
}

/// A copy in the same kind of memory, so every copy transfers as the original does: ordinary
/// memory copies into a `Vec<u8>`, and pinned memory the system no longer provides falls back as
/// [`HostBuffer::zero`] does.
impl Clone for HostBuffer {
    fn clone(&self) -> Self {
        match &self.0 {
            HostMemory::Pinned(pinned) => Self::from(&**pinned),
            HostMemory::Pageable(_) => Self::from(self.to_vec()),
        }
    }
}

/// Host bytes a transfer writes to a device: part of a [`HostBuffer`], or any other bytes.
#[derive(Debug)]
pub struct HostBufferSlice<'a>(pub(crate) furiosa_opt_rt::HostBufferSlice<'a>);

/// Host bytes a transfer reads from a device into: part of a [`HostBuffer`], or any other bytes.
#[derive(Debug)]
pub struct HostBufferSliceMut<'a>(pub(crate) furiosa_opt_rt::HostBufferSliceMut<'a>);

impl HostBufferSliceMut<'_> {
    /// The bytes before `offset` and from it on, so one batch can read into them apart.
    pub fn split_at(self, offset: usize) -> Result<(Self, Self), Error> {
        if offset > self.0.len() {
            return Err(Error::Invalid("the offset is outside the host bytes"));
        }
        let (head, tail) = self.0.split_at(offset);
        Ok((Self(head), Self(tail)))
    }
}

impl<'a, T: AsRef<[u8]> + ?Sized> From<&'a T> for HostBufferSlice<'a> {
    fn from(bytes: &'a T) -> Self {
        Self(bytes.as_ref().into())
    }
}

impl<'a, T: AsMut<[u8]> + ?Sized> From<&'a mut T> for HostBufferSliceMut<'a> {
    fn from(bytes: &'a mut T) -> Self {
        Self(bytes.as_mut().into())
    }
}

impl<'a> From<&'a HostBuffer> for HostBufferSlice<'a> {
    fn from(host: &'a HostBuffer) -> Self {
        host.slice(..).expect("every byte is inside the host buffer")
    }
}

impl<'a> From<&'a mut HostBuffer> for HostBufferSliceMut<'a> {
    fn from(host: &'a mut HostBuffer) -> Self {
        host.slice_mut(..).expect("every byte is inside the host buffer")
    }
}

impl<B: Runtime> Debug for DramBuffer<B> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

/// A device's memory, per chip: how much it can allocate and how much is free now.
#[derive(Debug)]
pub struct Memory<'a, B: Runtime = CurrentBackend> {
    pub(super) device: &'a B::Device,
}

impl<B: Backend> Memory<'_, B> {
    /// Bytes per chip the device can allocate in all, live or free.
    pub fn capacity(&self) -> usize {
        B::capacity(self.device)
    }

    /// Free bytes per chip now; the snapshot reserves nothing for a later allocation.
    pub fn usage(&self) -> Usage {
        B::usage(self.device)
    }
}
