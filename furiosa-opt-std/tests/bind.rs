use std::alloc::System;
use std::marker::PhantomData;

use furiosa_opt_std::prelude::*;
use stats_alloc::{INSTRUMENTED_SYSTEM, Region, StatsAlloc};

#[global_allocator]
static ALLOCATOR: &StatsAlloc<System> = &INSTRUMENTED_SYSTEM;

// One test, since the allocation count spans every thread.
fn without_allocations<T>(run: impl FnOnce() -> T) -> T {
    let region = Region::new(ALLOCATOR);
    let result = run();
    let change = region.change();
    assert_eq!(change.allocations + change.reallocations, 0, "binding allocated");
    result
}

/// One buffer of a distinct size, or none.
struct Value(Option<DramBuffer>);

impl DeviceSend for Value {
    fn arguments<'a>(&'a self, access: Access, bind: &mut dyn Bind<'a>) -> Result<(), Error> {
        bind.slot(self.0.as_ref().ok_or(Error::Unplaced)?.slice(.., ..)?, access)
    }
}

/// How many slots, counted from 1, have that many bytes.
#[derive(Default)]
struct Sizes {
    index: usize,
    matching: usize,
}

impl<'a> Bind<'a> for Sizes {
    fn slot(&mut self, memory: DramBufferSlice<'a>, _: Access) -> Result<(), Error> {
        self.index += 1;
        self.matching += usize::from(memory.size() == self.index);
        Ok(())
    }

    fn hold(&mut self, _: DramBufferSlice<'a>, _: Access) -> Result<(), Error> {
        Ok(())
    }
}

fn value(device: &Device, size: usize) -> Value {
    Value(Some(DramBuffer::alloc(device, size).unwrap()))
}

#[derive(DeviceSend)]
struct Entries<Iterator, const N: usize>([Iterator; N]);

#[derive(DeviceSend)]
struct State<'a, Result, const N: usize> {
    first: &'a Result,
    entries: Entries<Result, N>,
    last: (Result, ()),
    marker: PhantomData<&'a ()>,
}

/// Derived bindings yield arguments in declaration order, without allocating.
#[test]
fn binding_preserves_order_without_allocating() {
    let device = Device::new(Topology { chips: 1, pes: 8 }).unwrap();
    let first = value(&device, 1);
    let mut state = State {
        first: &first,
        entries: Entries(std::array::from_fn::<_, 1024, _>(|index| value(&device, index + 2))),
        last: (value(&device, 1026), ()),
        marker: PhantomData,
    };
    let taken = std::mem::replace(&mut state.entries.0[500], Value(None));
    assert!(matches!(
        state.arguments(Access::Read, &mut Sizes::default()),
        Err(Error::Unplaced)
    ));
    state.entries.0[500] = taken;
    let bound = without_allocations(|| {
        let mut sizes = Sizes::default();
        state.arguments(Access::Write, &mut sizes).unwrap();
        sizes.matching
    });
    assert_eq!(bound, 1026);
}
