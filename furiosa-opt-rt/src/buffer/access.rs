//! Which admitted work holds each allocation's bytes, until the hardware is done with them.
//!
//! A lease holds host or device regions through completion; admission order bounds conflicting waits.

use std::cell::{Cell, UnsafeCell};
use std::ops::{Deref, Range};
use std::ptr;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::task::{Poll, Waker};

use super::{Access, Allocation, BufferSlice};
use crate::pinned::{DmaBuf, Registration};
use crate::{Error, Result};

/// Accesses held until dropped: reads exclude overlapping writes, writes every overlapping access.
pub struct Lease(Records<Box<[Record]>>);

impl Lease {
    /// Holds `regions` with each one's access; [`Error::Busy`] when two of them or another lease
    /// conflict, and then this one holds nothing.
    pub fn acquire<'a>(regions: impl IntoIterator<Item = (BufferSlice<'a>, Access)>) -> Result<Self> {
        let regions: Vec<_> = regions.into_iter().collect();
        let mut lease = Self::new(regions.len());
        lease.extend(regions)?;
        Ok(lease)
    }

    /// Holds `regions` in a fixed-capacity stack lease for the duration of `body`, without heap
    /// allocation. Returns [`Error::Busy`] on conflict, [`Error::Capacity`] if coalesced regions
    /// exceed `N`, or [`Error::Poisoned`] if any allocation is poisoned; all acquired records are
    /// released before returning or unwinding.
    pub(crate) fn scope<const N: usize, R>(
        regions: impl IntoIterator<Item = Region>,
        body: impl FnOnce() -> R,
    ) -> Result<R> {
        let slots = [const { Record::empty() }; N];
        let mut held = Records::borrowed(&slots[..]);
        held.extend(regions)?;
        Ok(body())
    }

    pub(crate) fn new(capacity: usize) -> Self {
        Self(Records::boxed(capacity))
    }

    /// Makes `owner` the owner of the regions this batch acquires next.
    pub(crate) fn set_owner(&mut self, owner: Owner) {
        self.0.owner = owner;
    }

    /// Adds regions to this batch; a conflict releases only the regions this call added, since
    /// the earlier ones guard work already queued.
    pub(crate) fn extend<T: Into<Region>>(&mut self, regions: impl IntoIterator<Item = T>) -> Result<()> {
        self.0.extend(regions)
    }

    /// A failed operation can leave its allocation unsafe even after its records are released.
    pub(crate) fn poison(&self) {
        (self.0.regions())
            .filter(|region| region.access == Access::Write)
            .for_each(Region::poison);
    }

    pub(crate) fn clear(&mut self) {
        self.0.truncate(0);
    }

    pub(crate) fn capacity(&self) -> usize {
        self.0.records.len()
    }

    /// Adds `regions` of queued work without refusing conflicts: [`Self::ready`] waits for them.
    /// `admission` keeps every region of one batch ahead of every later batch's, in every
    /// allocation, so two batches never wait for each other.
    pub(crate) fn enqueue(&mut self, _admission: &Admission, regions: impl IntoIterator<Item = Region>) -> Result<()> {
        self.0.enqueue(regions)
    }

    pub(crate) fn ready(&self) -> impl Future<Output = Result<()>> + Send + '_ {
        std::future::poll_fn(|context| {
            for region in self.0.regions() {
                let mut active = region
                    .allocation
                    .active()
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                if active.poisoned {
                    return Poll::Ready(Err(Error::Poisoned));
                }
                if active.regions().any(|other| {
                    other.sequence < region.sequence
                        && other.conflicts(&region.bytes, region.chips, region.access)
                        && !self.0.regions().any(|own| ptr::eq(own, other))
                }) {
                    active.waiters.register(context.waker());
                    return Poll::Pending;
                }
            }
            Poll::Ready(Ok(()))
        })
    }
}

/// Fixed-address [`Record`] storage whose linked prefix `records[..len]` stays registered in each
/// region's [`Active`] list until truncated or dropped. Only constructed from a boxed slice (for
/// [`Lease`]) or a stack slice borrowed inside [`Lease::scope`].
struct Records<S: Deref<Target = [Record]>> {
    records: S,
    len: usize,
    owner: Owner,
}

impl Records<Box<[Record]>> {
    fn boxed(capacity: usize) -> Self {
        Self {
            records: (0..capacity).map(|_| Record::empty()).collect(),
            len: 0,
            owner: Owner::Unordered,
        }
    }
}

impl<'a> Records<&'a [Record]> {
    fn borrowed(records: &'a [Record]) -> Self {
        Self {
            records,
            len: 0,
            owner: Owner::Unordered,
        }
    }
}

impl<S: Deref<Target = [Record]>> Records<S> {
    fn extend<T: Into<Region>>(&mut self, regions: impl IntoIterator<Item = T>) -> Result<()> {
        if let Owner::Ordered(_) = self.owner {
            assert_eq!(self.len, 0, "an ordered owner admits one complete batch");
        }
        let mark = self.len;
        coalesce(regions.into_iter().map(Into::into))
            .try_for_each(|request| self.hold(request, false))
            .inspect_err(|_| self.truncate(mark))?;
        self.seal();
        Ok(())
    }

    fn enqueue(&mut self, regions: impl IntoIterator<Item = Region>) -> Result<()> {
        let mark = self.len;
        coalesce(regions)
            .try_for_each(|region| self.hold(region, true))
            .inspect_err(|_| self.truncate(mark))
    }

    /// The regions this batch holds.
    fn regions(&self) -> impl Iterator<Item = &Region> {
        self.records[..self.len].iter().map(|record| {
            // SAFETY: shared Records methods preserve region; other owners may change only its links.
            unsafe { &*record.region.get() }.as_ref().expect("owned access")
        })
    }

    /// Holds `request` in this batch's next record, unless work already holding its bytes conflicts.
    fn hold(&mut self, request: Region, queued: bool) -> Result<()> {
        // Nothing panics while a list is half updated, so a poisoned lock still guards a whole list.
        let mut active = request
            .allocation
            .active()
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if active.poisoned {
            return Err(Error::Poisoned);
        }
        if request.bytes.is_empty() || request.chips == 0 {
            return Ok(());
        }
        let record = self.records.get(self.len).ok_or(Error::Capacity)?;
        if !queued {
            active.admits(&request, self.owner)?;
        }
        let sequence = active.admitted;
        active.insert(
            record,
            Region {
                allocation: request.allocation.clone(),
                bytes: request.bytes,
                chips: request.chips,
                access: request.access,
                // Batch members stay non-exempt until intra-launch aliases have been checked.
                owner: Cell::new(Owner::Unordered),
                sequence,
            },
        );
        self.len += 1;
        Ok(())
    }

    /// Gives an ordered batch's records its owner once its own aliases have been checked, which
    /// exempts them from conflicts with other ordered owners.
    fn seal(&self) {
        if let Owner::Unordered = self.owner {
            return;
        }
        for record in &self.records[..self.len] {
            // SAFETY: this Records owns the region; its allocation mutex excludes list readers.
            let region = unsafe { &*record.region.get() }.as_ref().expect("owned access");
            let mut active = region
                .allocation
                .active()
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            region.owner.set(self.owner);
            active.unordered -= 1;
        }
    }

    fn truncate(&mut self, len: usize) {
        for record in self.records[len..self.len].iter().rev() {
            // SAFETY: Records owns this region until unlink; no shared method can run concurrently.
            let region = unsafe { &*record.region.get() }.as_ref().expect("owned access");
            let waiters = {
                let mut active = region
                    .allocation
                    .active()
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                let (prev, next) = (record.prev.replace(ptr::null()), record.next.replace(ptr::null()));
                // SAFETY: every neighbor remains linked and alive under this allocation's mutex.
                match unsafe { prev.as_ref() } {
                    Some(prev) => prev.next.set(next),
                    None => active.head = next,
                }
                if let Some(next) = unsafe { next.as_ref() } {
                    next.prev.set(prev);
                }
                active.writers -= usize::from(region.access == Access::Write);
                match region.owner.get() {
                    Owner::Unordered => active.unordered -= 1,
                    Owner::Ordered(_) => {}
                }
                if active.head.is_null() {
                    active.bytes = 0..0;
                }
                active.idle.notify_all();
                active.waiters.take()
            };
            // SAFETY: unlink excludes every traversal before clearing the retained allocation reference.
            unsafe { (*record.region.get()).take() };
            waiters.wake();
        }
        self.len = len;
    }
}

impl<S: Deref<Target = [Record]>> Drop for Records<S> {
    fn drop(&mut self) {
        self.truncate(0);
    }
}

impl BufferSlice<'_> {
    /// Resolves once the launches and transfers admitted before this call that conflict with an
    /// `access` to this view have ended: a read waits for writers, a write for every access. Work
    /// admitted later is not waited for. [`Error::Poisoned`] once failed device work left the
    /// memory unknown.
    pub fn ready(self, access: Access) -> impl Future<Output = Result<()>> + Send + use<> {
        let allocation = Arc::clone(&self.buffer.allocation);
        let start = self.buffer.offset + self.offset;
        let (bytes, chips) = (start..start + self.len, self.chips);
        let before = allocation
            .active
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .admitted;
        std::future::poll_fn(move |context| {
            let mut active = allocation.active.lock().unwrap_or_else(PoisonError::into_inner);
            if active.poisoned {
                return Poll::Ready(Err(Error::Poisoned));
            }
            let blocked = (access == Access::Write || active.writers != 0)
                && bytes.start < active.bytes.end
                && active.bytes.start < bytes.end
                && active
                    .regions()
                    .any(|region| region.sequence < before && region.conflicts(&bytes, chips, access));
            if !blocked {
                return Poll::Ready(Ok(()));
            }
            active.waiters.register(context.waker());
            Poll::Pending
        })
    }
}

impl super::Buffer {
    /// [`BufferSlice::ready`] for every byte on every chip.
    pub fn ready(&self, access: Access) -> impl Future<Output = Result<()>> + Send + use<> {
        self.slice(..).expect("a buffer holds its own range").ready(access)
    }
}

/// One batch of queued work being admitted. Records are numbered per allocation in the order they
/// are inserted, and a queued record waits for the lower-numbered ones it conflicts with; batches
/// admitted one at a time are therefore ordered alike in every allocation, which leaves no cycle of
/// batches waiting for each other.
pub(crate) struct Admission {
    _admitting: MutexGuard<'static, ()>,
}

impl Admission {
    /// Waits until no other batch is being admitted.
    pub(crate) fn begin() -> Self {
        static ADMITTING: Mutex<()> = Mutex::new(());
        Self {
            _admitting: ADMITTING.lock().unwrap_or_else(PoisonError::into_inner),
        }
    }
}

/// The wakers of the tasks waiting for some state to change, woken together once it does.
#[derive(Default)]
pub(crate) struct Waiters(Vec<Waker>);

impl Waiters {
    /// Adds `waker` unless one waking the same task already waits.
    pub(crate) fn register(&mut self, waker: &Waker) {
        if !self.0.iter().any(|waiting| waiting.will_wake(waker)) {
            self.0.push(waker.clone());
        }
    }

    /// Every waiting waker, to wake once the lock guarding this list is released.
    pub(crate) fn take(&mut self) -> Self {
        std::mem::take(self)
    }

    pub(crate) fn wake(self) {
        self.0.into_iter().for_each(Waker::wake);
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum Owner {
    Ordered(u64),
    #[default]
    Unordered,
}

#[derive(Default)]
pub(crate) struct Active {
    head: *const Record,
    /// A conservative envelope; removing a record need not shrink it.
    bytes: Range<usize>,
    writers: usize,
    unordered: usize,
    unordered_bytes: Range<usize>,
    poisoned: bool,
    /// Records admitted so far, which numbers the next one.
    admitted: u64,
    /// Woken when a record leaves or the allocation is poisoned.
    waiters: Waiters,
    idle: Arc<Condvar>,
}

// SAFETY: the allocation mutex serializes every list access; linked records remain alive and fixed.
unsafe impl Send for Active {}

impl Active {
    /// Whether `owner` may hold `request`'s bytes beside the work already holding them.
    fn admits(&self, request: &Region, owner: Owner) -> Result<()> {
        let overlaps = match owner {
            Owner::Ordered(_) => match request.allocation {
                Memory::Host(_, _) => overlap(&request.bytes, &self.bytes),
                Memory::Device(_) => self.unordered != 0 && overlap(&request.bytes, &self.unordered_bytes),
            },
            Owner::Unordered => overlap(&request.bytes, &self.bytes),
        };
        let busy = (request.access == Access::Write || self.writers != 0)
            && overlaps
            && self.regions().any(|region| {
                let exempt = match (owner, region.owner.get()) {
                    (Owner::Ordered(left), Owner::Ordered(right)) => {
                        left != right && request.allocation.ordered(&region.allocation)
                    }
                    (Owner::Unordered, _) | (_, Owner::Unordered) => false,
                };
                !exempt && region.conflicts(&request.bytes, request.chips, request.access)
            });
        if busy { Err(Error::Busy) } else { Ok(()) }
    }

    /// Links `record`, now holding `region`, at the head of the list and widens the envelopes over
    /// it.
    fn insert(&mut self, record: &Record, region: Region) {
        self.bytes = if self.head.is_null() {
            region.bytes.clone()
        } else {
            union(&self.bytes, &region.bytes)
        };
        self.unordered_bytes = if self.unordered == 0 {
            region.bytes.clone()
        } else {
            union(&self.unordered_bytes, &region.bytes)
        };
        self.writers += usize::from(region.access == Access::Write);
        self.unordered += 1;
        // SAFETY: this unused record is exclusively owned; publication uses its allocation lock.
        unsafe {
            *record.region.get() = Some(region);
            if let Some(head) = self.head.as_ref() {
                head.prev.set(ptr::from_ref(record));
            }
        }
        record.next.set(self.head);
        self.head = ptr::from_ref(record);
        self.admitted += 1;
    }

    /// The linked records' regions, newest first.
    fn regions(&self) -> impl Iterator<Item = &Region> {
        let mut next = self.head;
        std::iter::from_fn(move || {
            // SAFETY: the allocation lock `self` is borrowed from keeps each linked record and region alive.
            let record = unsafe { next.as_ref() }?;
            next = record.next.get();
            Some(unsafe { &*record.region.get() }.as_ref().expect("linked access"))
        })
    }
}

/// Unused records are unlinked: both neighbors are null.
struct Record {
    region: UnsafeCell<Option<Region>>,
    prev: Cell<*const Record>,
    next: Cell<*const Record>,
}

impl Record {
    const fn empty() -> Self {
        Self {
            region: UnsafeCell::new(None),
            prev: Cell::new(ptr::null()),
            next: Cell::new(ptr::null()),
        }
    }
}

// SAFETY: linked records stay at a fixed address until unlinked — either in a boxed slice owned by
// `Records<Box<[Record]>>`, or on `Lease::scope`'s stack frame where `Records<&[Record]>` unlinks
// them on drop before the frame returns.
unsafe impl Send for Record {}
// SAFETY: list access uses the allocation mutex. Only its exclusive lease owner changes region;
// readers of that region finish under the same mutex before it is unlinked and cleared.
unsafe impl Sync for Record {}

#[derive(Clone)]
pub(crate) struct Region {
    allocation: Memory,
    bytes: Range<usize>,
    chips: u8,
    access: Access,
    owner: Cell<Owner>,
    /// Records of the allocation admitted before this one.
    sequence: u64,
}

impl Region {
    /// Blocks the CPU until no admitted work holds bytes this access conflicts with; panics once
    /// the memory is poisoned, since its contents are then unknown. The CPU holds nothing after
    /// the wait: the borrow its access comes from keeps new device work off the bytes.
    pub(crate) fn wait(&self) {
        let mut active = self.allocation.active().lock().unwrap_or_else(PoisonError::into_inner);
        let idle = Arc::clone(&active.idle);
        loop {
            assert!(
                !active.poisoned,
                "DMA failed; this host allocation is no longer accessible"
            );
            if active.admits(self, Owner::Unordered).is_ok() {
                return;
            }
            active = idle.wait(active).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Makes the allocation refuse every later access, and fails the waits on it.
    fn poison(&self) {
        let mut active = self.allocation.active().lock().unwrap_or_else(PoisonError::into_inner);
        active.poisoned = true;
        active.idle.notify_all();
        let waiters = active.waiters.take();
        drop(active);
        waiters.wake();
    }

    /// Whether an `access` to `bytes` on `chips` races with this region's.
    fn conflicts(&self, bytes: &Range<usize>, chips: u8, access: Access) -> bool {
        (access == Access::Write || self.access == Access::Write)
            && chips & self.chips != 0
            && overlap(bytes, &self.bytes)
    }
}

#[derive(Clone)]
enum Memory {
    Device(Arc<Allocation>),
    Host(Arc<DmaBuf>, Option<Arc<Registration>>),
}

impl Memory {
    fn active(&self) -> &Mutex<Active> {
        match self {
            Self::Device(allocation) => &allocation.active,
            Self::Host(allocation, _) => &allocation.active,
        }
    }

    fn same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Device(left), Self::Device(right)) => Arc::ptr_eq(left, right),
            (Self::Host(left, _), Self::Host(right, _)) => Arc::ptr_eq(left, right),
            (Self::Device(_), Self::Host(_, _)) | (Self::Host(_, _), Self::Device(_)) => false,
        }
    }

    fn ordered(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Device(_), Self::Device(_)) => true,
            (Self::Host(_, Some(left)), Self::Host(_, Some(right))) => Arc::ptr_eq(left, right),
            (Self::Host(_, None), _)
            | (_, Self::Host(_, None))
            | (Self::Device(_), Self::Host(_, Some(_)))
            | (Self::Host(_, Some(_)), Self::Device(_)) => false,
        }
    }
}

impl From<(BufferSlice<'_>, Access)> for Region {
    fn from((view, access): (BufferSlice<'_>, Access)) -> Self {
        let start = view.buffer.offset + view.offset;
        Self {
            allocation: Memory::Device(Arc::clone(&view.buffer.allocation)),
            bytes: start..start + view.len,
            chips: view.chips,
            access,
            owner: Cell::new(Owner::Unordered),
            sequence: 0,
        }
    }
}

impl Region {
    pub(crate) fn host(backing: crate::pinned::Backing<'_>, len: usize, access: Access) -> Self {
        Self {
            allocation: Memory::Host(Arc::clone(backing.dmabuf), backing.registration.cloned()),
            bytes: backing.offset..backing.offset + len,
            chips: 1,
            access,
            owner: Cell::new(Owner::Unordered),
            sequence: 0,
        }
    }
}

fn coalesce(regions: impl IntoIterator<Item = Region>) -> impl Iterator<Item = Region> {
    let mut regions = regions.into_iter().peekable();
    std::iter::from_fn(move || {
        let mut request = regions.next()?;
        while let Some(next) = regions.next_if(|next| {
            next.allocation.same(&request.allocation)
                && next.chips == request.chips
                && next.access == request.access
                && next.bytes.start == request.bytes.end
        }) {
            request.bytes.end = next.bytes.end;
        }
        Some(request)
    })
}

fn overlap(left: &Range<usize>, right: &Range<usize>) -> bool {
    left.start < right.end && right.start < left.end
}

fn union(left: &Range<usize>, right: &Range<usize>) -> Range<usize> {
    left.start.min(right.start)..left.end.max(right.end)
}

#[cfg(test)]
mod tests {
    use Access::{Read, Write};

    use super::*;
    use crate::buffer::Buffer;
    use crate::memory::Kind;
    use crate::test::{Wakes, poll, woken};

    fn view(buffer: &Buffer, bytes: Range<usize>, chips: u8) -> BufferSlice<'_> {
        BufferSlice {
            chips,
            ..buffer.slice(bytes).unwrap()
        }
    }

    fn allocation(bytes: usize) -> Buffer {
        crate::test::allocator(0..bytes.next_multiple_of(512), bytes.next_multiple_of(512))
            .alloc(Kind::Dram, bytes)
            .unwrap()
    }

    /// Memory placement does not change ordered overlap, external exclusion, or batch rollback.
    #[test]
    fn admits_device_memory_uniformly() {
        for chips in [&[0][..], &[0, 1][..]] {
            let device = crate::test::device(chips, 8);
            for kind in [Kind::Dram, Kind::Sram, Kind::DramShared] {
                let buffer = device.alloc(kind, 256).unwrap();
                let view = buffer.slice(..).unwrap();
                let mut first = Lease::new(1);
                let mut next = Lease::new(2);
                first.set_owner(Owner::Ordered(1));
                next.set_owner(Owner::Ordered(2));
                for before in [Read, Write] {
                    first.extend([(view, before)]).unwrap();
                    for after in [Read, Write] {
                        next.extend([(view, after)]).unwrap();
                        next.clear();
                        assert_eq!(
                            Lease::acquire([(view, after)]).err(),
                            (before == Write || after == Write).then_some(Error::Busy),
                        );
                    }
                    first.clear();
                }

                assert_eq!(next.extend([(view, Write), (view, Read)]), Err(Error::Busy));
                first.extend([(view, Write)]).unwrap();
                let other = device.alloc(Kind::Dram, 256).unwrap();
                let other = other.slice(..).unwrap();
                let _user = Lease::acquire([(other, Write)]).unwrap();
                for regions in [[(view, Read), (other, Read)], [(other, Read), (view, Read)]] {
                    assert_eq!(next.extend(regions), Err(Error::Busy));
                }
                first.clear();
                // Neither failed batch retained even the region it could acquire.
                assert!(Lease::acquire([(view, Write)]).is_ok());
            }
        }
    }

    /// Two batches that queue the same two allocations in opposite orders, at the same time, wait
    /// one for the other and never each for the other.
    #[test]
    fn orders_concurrent_batches() {
        let (left, right) = (allocation(256), allocation(256));
        let region = |buffer: &Buffer| Region::from((buffer.slice(..).unwrap(), Write));
        let batch = |first: &Buffer, second: &Buffer| {
            let admission = Admission::begin();
            let mut lease = Lease::new(2);
            lease.enqueue(&admission, [region(first)]).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(20));
            lease.enqueue(&admission, [region(second)]).unwrap();
            lease
        };
        let (forward, backward) = std::thread::scope(|scope| {
            let forward = scope.spawn(|| batch(&left, &right));
            std::thread::sleep(std::time::Duration::from_millis(5));
            let backward = scope.spawn(|| batch(&right, &left));
            (forward.join().unwrap(), backward.join().unwrap())
        });
        let wakes = Arc::new(Wakes::default());
        let (mut forward_ready, mut backward_ready) = (forward.ready(), backward.ready());
        let ready = [poll(&mut forward_ready, &wakes), poll(&mut backward_ready, &wakes)];
        assert_eq!(ready.iter().filter(|ready| ready.is_ready()).count(), 1, "{ready:?}");
        drop((forward_ready, backward_ready));
        let (earlier, mut later) = if ready[0].is_ready() {
            (forward, backward)
        } else {
            (backward, forward)
        };
        drop(earlier);
        assert_eq!(poll(&mut later.ready(), &wakes), Poll::Ready(Ok(())));
        later.clear();
    }

    /// A write excludes any overlapping access on a shared chip, however earlier ones ended, and
    /// coalescing views never widens or narrows what is held.
    #[test]
    fn excludes_overlapping_writes() {
        let buffer = allocation(256);
        let first = buffer.slice(..128).unwrap();
        for (bytes, chips, access, conflict) in [
            (0..128, 1, Read, true),
            (0..128, 1, Write, true),
            (127..256, 3, Read, true),
            (128..256, 1, Write, false),
            (0..128, 2, Write, false),
            (128..128, 1, Write, false),
        ] {
            let mut held = Lease::new(1);
            let mut next = Lease::new(1);
            held.extend([(first, Write)]).unwrap();
            assert_eq!(
                next.extend([(view(&buffer, bytes, chips), access)]),
                if conflict { Err(Error::Busy) } else { Ok(()) },
            );
        }
        let mut readers = Lease::new(2);
        readers
            .extend([(view(&buffer, 0..256, 1), Read), (view(&buffer, 0..256, 3), Read)])
            .unwrap();
        readers.clear();
        let [left, middle, right] = [0..64, 64..128, 128..192].map(|bytes| buffer.slice(bytes).unwrap());
        let (mut outer, mut reader, mut next) = (Lease::new(2), Lease::new(1), Lease::new(1));
        outer.extend([(left, Write), (right, Write)]).unwrap();
        reader.extend([(middle, Read)]).unwrap();
        outer.clear();
        next.extend([(middle, Read)]).unwrap();
        outer.extend([(right, Write), (left, Write)]).unwrap();
        next.clear();
        assert_eq!(next.extend([(middle, Write)]), Err(Error::Busy));
        reader.clear();
        next.extend([(middle, Write)]).unwrap();
        outer.clear();
        assert_eq!(reader.extend([(middle, Read)]), Err(Error::Busy));
        next.clear();
        reader.extend([(buffer.slice(..).unwrap(), Write)]).unwrap();

        // Contiguous views of one allocation hold one record that guards their whole span.
        {
            let buffer = allocation(256);
            let [left, right] = [0..64, 64..128].map(|bytes| buffer.slice(bytes).unwrap());
            let mut held = Lease::new(1);
            held.extend([(left, Write), (right, Write)]).unwrap();
            let mut next = Lease::new(1);
            assert_eq!(next.extend([(view(&buffer, 100..110, 1), Read)]), Err(Error::Busy));
            next.extend([(view(&buffer, 128..256, 1), Write)]).unwrap();
        }

        // Adjacent independent allocations keep separate ownership and access lists.
        {
            let space = crate::test::allocator(0..4096, 4096);
            let first = space.alloc(Kind::Dram, 512).unwrap();
            let second = space.alloc(Kind::Dram, 512).unwrap();
            let (first, second) = if first.addr() < second.addr() {
                (&first, &second)
            } else {
                (&second, &first)
            };
            assert_eq!(first.addr() + first.len(), second.addr());
            let _first = Lease::acquire([(first.slice(..).unwrap(), Write)]).unwrap();
            assert!(Lease::acquire([(second.slice(..).unwrap(), Write)]).is_ok());
        }

        // A launch holding adjacent blocks: a transfer into a covered block is Busy, one into the
        // gap between blocks is admitted, and the launch's own overlapping alias of the blocks is Busy.
        let buffer = allocation(4096);
        for (blocks, transfer, admitted) in [
            ([0..512, 512..1024], 700..800, false),
            ([0..512, 1024..1536], 512..1024, true),
        ] {
            let behind = blocks.map(|block| buffer.alias(block).unwrap());
            let _launch = Lease::acquire(behind.iter().map(|buffer| (buffer.slice(..).unwrap(), Write))).unwrap();
            let transfer = Lease::acquire([(buffer.slice(transfer).unwrap(), Write)]);
            assert_eq!(transfer.err(), (!admitted).then_some(Error::Busy));
        }
        let behind = [
            buffer.alias(..512).unwrap(),
            buffer.alias(512..1024).unwrap(),
            buffer.alias(256..768).unwrap(),
        ];
        let launch = Lease::acquire(behind.iter().map(|buffer| (buffer.slice(..).unwrap(), Write)));
        assert!(matches!(launch, Err(Error::Busy)));
    }

    /// A refused batch holds none of its regions and keeps those acquired before it.
    #[test]
    fn rolls_back_rejected_batches() {
        let buffers = [allocation(256), allocation(256)];
        let [first, second] = buffers.each_ref().map(|buffer| buffer.slice(..).unwrap());
        let mut held = Lease::new(1);
        held.extend([(second, Write)]).unwrap();
        let mut next = Lease::new(2);
        next.extend([(first, Write)]).unwrap();
        assert_eq!(next.extend([(second, Read)]), Err(Error::Busy));
        next.extend(std::iter::empty::<Region>()).unwrap();
        let mut probe = Lease::new(1);
        assert_eq!(probe.extend([(first, Read)]), Err(Error::Busy));
        next.clear();
        held.clear();
        assert_eq!(probe.extend([(first, Read), (second, Read)]), Err(Error::Capacity),);
        next.extend([(first, Write)]).unwrap();
        next.extend([(second, Write)]).unwrap();
        next.clear();
        assert_eq!(next.extend([(first, Read), (first, Write)]), Err(Error::Busy),);
        probe.extend([(first, Write)]).unwrap();
    }

    /// Once work fails, the memory it held refuses every access and wait with `Poisoned`, and its
    /// device refuses later launches and transfers; other allocations stay usable.
    #[tokio::test]
    async fn poisons_memory_held_by_failed_work() {
        let buffer = allocation(256);
        let other = allocation(256);
        let mut held = Lease::new(1);
        held.extend([(buffer.slice(..128).unwrap(), Write)]).unwrap();
        held.poison();
        held.clear();
        let mut next = Lease::new(1);
        assert_eq!(next.extend([(view(&buffer, 128..256, 2), Read)]), Err(Error::Poisoned));
        next.extend([(other.slice(..).unwrap(), Write)]).unwrap();

        // Poisoning wakes the waits on its allocation, which then fail, as later ones do at once.
        {
            let buffer = allocation(256);
            let wakes = Arc::new(Wakes::default());
            let mut held = Lease::new(1);
            held.extend([(buffer.slice(..).unwrap(), Write)]).unwrap();
            let mut read = buffer.ready(Read);
            assert!(poll(&mut read, &wakes).is_pending());
            held.poison();
            assert_eq!(woken(&wakes), 1);
            assert_eq!(poll(&mut read, &wakes), Poll::Ready(Err(Error::Poisoned)));
            held.clear();
            assert_eq!(poll(&mut buffer.ready(Read), &wakes), Poll::Ready(Err(Error::Poisoned)));
        }

        // A hardware failure poisons an ordered launch's device and host operands, and the device
        // refuses later launches with that failure.
        {
            use crate::Argument;
            use crate::device::Contention;
            let (device, _) = crate::test::running(&[0], 8);
            // SAFETY: the stub has no memory accesses on any cluster.
            let function = unsafe { crate::test::function(&device).ordered() };
            let buffer = device.alloc(Kind::Dram, 256).unwrap();
            let mut host = crate::test::mapped(&device, vec![0], 4096);
            drop(
                function
                    .launch([
                        Argument::Write(buffer.slice(..).unwrap()),
                        Argument::Host(host.slice_mut(..)),
                    ])
                    .unwrap(),
            );
            let error = Error::Device("lost completion".into());
            device.driver.poison.set(error.clone());
            device.launches.complete(Contention::Skip);
            assert_eq!(function.launch([]).err(), Some(error));
            assert_eq!(
                crate::Lease::acquire([(buffer.slice(..).unwrap(), Access::Read)]).err(),
                Some(Error::Poisoned)
            );
            assert_eq!(
                Lease::new(1)
                    .extend([Region::host(host.slice(..).pinned.unwrap(), host.len(), Access::Read)])
                    .err(),
                Some(Error::Poisoned)
            );
            device.driver.stop();
        }

        // A failed transfer answers its observer with the failure, and its queue refuses reuse.
        {
            use crate::driver::dma::fixture::{finish, push, tag};
            use crate::driver::dma::{DmaQueue, Transport, fake::Fake};
            use std::task::Context;
            let buffer = allocation(1);
            let host = crate::test::pinned();
            let queue = DmaQueue::new(Transport::Fake(Fake::default()), Arc::default(), Waker::noop().clone());
            let mut transfer = queue.acquire().await.unwrap();
            push(&mut transfer, &buffer, Some(&host));
            let tag = tag(&transfer);
            let mut observer = std::pin::pin!(transfer.submit());
            let mut context = Context::from_waker(Waker::noop());
            assert_eq!(observer.as_mut().poll(&mut context), Poll::Pending);
            assert!(
                finish(&queue, tag, Err(Error::Poisoned)).is_some(),
                "completion wakes the observer"
            );
            assert!(queue.acquire().await.is_err());
            assert!(finish(&queue, tag, Ok(())).is_none());
            assert!(queue.poison().get().is_some());
            assert_eq!(observer.as_mut().poll(&mut context), Poll::Ready(Err(Error::Poisoned)));
        }
    }

    /// A stack-scoped lease holds regions for the body, rolls back partial acquisitions on
    /// conflict or capacity failure, and unlinks every record on return or panic unwind.
    #[test]
    fn stack_scope_holds_and_releases_regions() {
        let buffer = allocation(256);
        let first = buffer.slice(..128).unwrap();
        let second = buffer.slice(128..).unwrap();

        // Holds regions during the body and releases them on return.
        let value = Lease::scope::<2, _>([Region::from((first, Write)), Region::from((second, Read))], || {
            assert_eq!(Lease::acquire([(first, Read)]).err(), Some(Error::Busy));
            assert_eq!(Lease::acquire([(second, Write)]).err(), Some(Error::Busy));
            assert!(Lease::acquire([(second, Read)]).is_ok());
            42
        })
        .unwrap();
        assert_eq!(value, 42);
        assert!(Lease::acquire([(first, Write), (second, Write)]).is_ok());

        // A conflict on a later region rolls back earlier ones in the same scope.
        let held = Lease::acquire([(second, Write)]).unwrap();
        assert_eq!(
            Lease::scope::<2, _>([Region::from((first, Write)), Region::from((second, Read))], || {
                unreachable!("body must not run on conflict")
            }),
            Err(Error::Busy)
        );
        assert!(Lease::acquire([(first, Write)]).is_ok());
        drop(held);

        // Exceeding the stack record limit rolls back earlier regions and returns Capacity.
        assert_eq!(
            Lease::scope::<1, _>([Region::from((first, Write)), Region::from((second, Read))], || {
                unreachable!("body must not run on capacity overflow")
            }),
            Err(Error::Capacity)
        );
        assert!(Lease::acquire([(first, Write), (second, Write)]).is_ok());

        // Panicking inside the body still unlinks every record before unwinding.
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = Lease::scope::<2, _>([Region::from((first, Write)), Region::from((second, Write))], || {
                panic!("simulated failure inside scope");
            });
        }));
        assert!(panicked.is_err());
        assert!(Lease::acquire([(first, Write), (second, Write)]).is_ok());
    }
}
