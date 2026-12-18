use furiosa_mapping::*;

use crate::Error;
use crate::scalar::{MaterializableScalar, Scalar};
use crate::storage::BufStorage;
use crate::tensor::Tensor;
use crate::tensor::memory::{DmAllocError, DmTensor};

use crate::backend::indirect::IndexUnit;
use crate::backend::{Runtime, internal};
use crate::cast::{ContractionAccumulator, ContractionCast};
use crate::runtime::{
    Access, Bind, DeviceOutput, DeviceSend, DramBufferSlice, DramBufferSliceMut, HostBuffer, HostBufferSlice,
    HostBufferSliceMut, Launched, Placement, Submitted, Topology, Usage, launch_memory,
};

mod buffer;
use buffer::{Buffer, Bytes};
use furiosa_opt_abi::arch::rngd::{MAX_CHIPS, PES};
use furiosa_opt_rt::Lease;
use furiosa_opt_rt::memory::{Allocator, Kind};
use std::sync::Arc;

/// Host backend: interprets device functions on the host, over host memory that stands in for
/// device memory, placed by the device's allocator, with the device's aliases and access conflicts.
#[derive(Debug, Clone, Copy)]
pub struct Cpu;

/// The host standing in for a device of `topology`, and the allocators that place its memory.
#[derive(Clone, Debug)]
pub struct Host {
    topology: Topology,
    placement: Placement,
    allocator: Arc<Allocator>,
}

impl Runtime for Cpu {
    type Device = Host;

    /// The host backend runs the function's Rust body, so a kernel names nothing.
    type Kernel = ();

    type Buffer = Buffer;

    /// The host's memory is placed by a device's allocators, over fixed upper bounds of the ranges
    /// a device learns when it boots: see [`Allocator::new`].
    fn open(placements: Vec<Placement>) -> Result<Host, Error> {
        let placement = placements
            .into_iter()
            .next()
            .ok_or(Error::Invalid("no placement candidates"))?;
        let topology = Topology {
            chips: u8::try_from(placement.chips.len()).map_err(|_| Error::Invalid("too many placement chips"))?,
            pes: u8::try_from(placement.pes.len()).map_err(|_| Error::Invalid("too many placement PEs"))?,
        };
        if !(1..=MAX_CHIPS).contains(&topology.chips) || !(1..=PES).contains(&topology.pes) {
            return Err(Error::Invalid("a device must span 1 to 8 chips of 1 to 8 PEs each"));
        }
        Ok(Host {
            topology,
            placement,
            allocator: Arc::new(Allocator::new(topology)),
        })
    }

    fn placement(device: &Host) -> &Placement {
        &device.placement
    }

    fn topology(device: &Host) -> Topology {
        device.topology
    }

    fn capacity(device: &Host) -> usize {
        device.allocator.capacity(Kind::Dram)
    }

    fn usage(device: &Host) -> Usage {
        device.allocator.usage(Kind::Dram)
    }

    fn alloc(device: &Host, kind: Kind, bytes: usize) -> Result<Buffer, Error> {
        Ok(Buffer::alloc(&device.allocator, kind, bytes)?)
    }

    fn owns(device: &Host, buffer: &Buffer) -> bool {
        buffer.check_device(&device.allocator).is_ok()
    }

    async fn write<'a>(
        device: &Host,
        pairs: Vec<(HostBufferSlice<'a>, DramBufferSliceMut<'a, Self>)>,
    ) -> Result<(), Error> {
        for (_, to) in &pairs {
            to.buffer.check_device(&device.allocator)?;
        }
        for (host, to) in pairs {
            to.buffer.store(&to.region, &host.0.bytes().to_vec().into());
        }
        Ok(())
    }

    async fn read<'a>(
        device: &Host,
        pairs: Vec<(DramBufferSlice<'a, Self>, HostBufferSliceMut<'a>)>,
    ) -> Result<(), Error> {
        for (from, _) in &pairs {
            from.buffer.check_device(&device.allocator)?;
        }
        for (from, host) in pairs {
            host.0.into_bytes().copy_from_slice(&from.buffer.load(&from.region));
        }
        Ok(())
    }

    /// A host launch finishes before it returns, and so does a host transfer.
    fn synchronize(_: &Host) -> impl Future<Output = Result<(), Error>> + Send + use<> {
        std::future::ready(Ok(()))
    }

    /// The host backend runs the function's Rust body and loads nothing.
    fn load(_: &Host, _: &'static str, _: &[usize]) -> Result<(), Error> {
        Ok(())
    }

    /// Runs the function's Rust body over its memory, held and refused as a device holds and
    /// refuses it, and copies its returns into `output`. The launch finishes before it returns, so
    /// only its own uses can conflict.
    fn launch<Args: DeviceSend<Self>, Output: DeviceOutput<Self>>(
        device: &mut crate::Device<Self>,
        (): (),
        args: Args,
        output: &mut Output,
        body: impl FnOnce(&mut crate::Device<Self>, Args) -> Output,
    ) -> Submitted<Launched<()>> {
        Submitted::launched((|| {
            let allocator = &device.pdma.device().allocator;
            let mut uses = Uses(Vec::new());
            launch_memory(&args, output, &mut uses)?;
            for (slice, _) in &uses.0 {
                slice.buffer.check_device(allocator)?;
            }
            let _held = Lease::acquire(
                uses.0
                    .iter()
                    .filter_map(|(slice, access)| Some((slice.buffer.placed(&slice.region)?, *access))),
            )?;
            let returned = body(device, args);
            let (mut targets, mut sources) = (Returns(Vec::new()), Returns(Vec::new()));
            output.arguments(Access::Write, &mut targets)?;
            returned.arguments(Access::Read, &mut sources)?;
            let (targets, sources) = (targets.0, sources.0);
            for (to, from) in targets.into_iter().zip(sources) {
                to.buffer.store(&to.region, &from.buffer.load(&from.region));
            }
            Ok(None)
        })())
    }
}

/// Every slot and hold of a launch, as the device would hold it.
struct Uses<'a>(Vec<(DramBufferSlice<'a, Cpu>, Access)>);

impl<'a> Bind<'a, Cpu> for Uses<'a> {
    fn slot(&mut self, memory: DramBufferSlice<'a, Cpu>, access: Access) -> Result<(), Error> {
        memory.check_every_chip()?;
        self.hold(memory, access)
    }

    fn hold(&mut self, memory: DramBufferSlice<'a, Cpu>, access: Access) -> Result<(), Error> {
        self.0.push((memory, access));
        Ok(())
    }
}

/// The slots of a device function's return, in order.
struct Returns<'a>(Vec<DramBufferSlice<'a, Cpu>>);

impl<'a> Bind<'a, Cpu> for Returns<'a> {
    fn slot(&mut self, memory: DramBufferSlice<'a, Cpu>, _: Access) -> Result<(), Error> {
        self.0.push(memory);
        Ok(())
    }

    fn hold(&mut self, _: DramBufferSlice<'a, Cpu>, _: Access) -> Result<(), Error> {
        unreachable!("a device function returns tensors, which reference no other memory")
    }
}

/// Host bytes become CPU storage by a copy, and CPU storage hands its bytes back without one.
impl<D: Scalar> From<HostBuffer> for BufStorage<D, Bytes> {
    fn from(buffer: HostBuffer) -> Self {
        BufStorage::from_inner(Vec::<u8>::from(buffer).into())
    }
}

impl<D: Scalar> From<BufStorage<D, Bytes>> for HostBuffer {
    fn from(storage: BufStorage<D, Bytes>) -> Self {
        Vec::<u8>::from(storage.into_inner()).into()
    }
}

impl internal::Backend for Cpu {
    type Storage<D: Scalar> = BufStorage<D, Bytes>;

    fn scratch(chips: usize, bytes: usize) -> Buffer {
        Buffer::scratch(chips, bytes)
    }

    fn from_vec<D: Scalar>(_mapping: &Mapping, data: impl IntoIterator<Item = D>) -> Self::Storage<D> {
        BufStorage::from_vec(data)
    }

    fn from_buf<D: MaterializableScalar>(_mapping: &Mapping, buf: Vec<u8>) -> Self::Storage<D> {
        BufStorage::from_buf(buf)
    }

    /// A resident's memory, which no other owner names; its values stay in the tensor.
    fn alloc_dm<D: Scalar, Chip: M, Cluster: M, Slice: M, Element: M>(
        group: &Host,
    ) -> Result<DmTensor<D, Chip, Cluster, Slice, Element, Self>, DmAllocError> {
        let devices = usize::from(group.topology.chips);
        if Chip::SIZE != devices {
            return Err(DmAllocError::Topology {
                tensor_chips: Chip::SIZE,
                device_chips: devices,
            });
        }
        let bytes = D::size_in_bytes_from_length(Element::SIZE);
        let buffer = Buffer::alloc(&group.allocator, Kind::Sram, bytes)?;
        let mut tensor = DmTensor::from_parts(Tensor::zeroed());
        tensor.own(buffer);
        Ok(tensor)
    }

    fn zeroed<D: Scalar>(mapping: &Mapping) -> Self::Storage<D> {
        BufStorage::zeroed(mapping.size())
    }

    fn spm_local_load<D: Scalar + crate::scalar::RuntimeScalar>(storage: &Self::Storage<D>, index: usize) -> D {
        storage.get(index)
    }

    fn spm_local_store<D: Scalar + crate::scalar::RuntimeScalar>(
        storage: &mut Self::Storage<D>,
        index: usize,
        value: D,
    ) {
        storage.set(index, value);
    }

    fn into_vec<D: MaterializableScalar>(storage: Self::Storage<D>, mapping: &Mapping) -> Vec<D> {
        storage.into_vec(mapping)
    }

    fn into_buf<D: Scalar>(storage: Self::Storage<D>, mapping: &Mapping) -> Vec<u8> {
        storage.into_buf(mapping)
    }

    fn map<D: Scalar, D2: Scalar>(src: &Self::Storage<D>, f: impl Fn(D) -> D2 + Sync) -> Self::Storage<D2> {
        src.map(f)
    }

    fn zip_with<D: MaterializableScalar, D2: MaterializableScalar, D3: Scalar>(
        a: &Self::Storage<D>,
        b: &Self::Storage<D2>,
        f: impl Fn(D, D2) -> D3 + Sync,
    ) -> Self::Storage<D3> {
        a.zip_with(b, f)
    }

    fn zip3_with<D: MaterializableScalar, D2: MaterializableScalar, D3: MaterializableScalar, D4: Scalar>(
        a: &Self::Storage<D>,
        b: &Self::Storage<D2>,
        c: &Self::Storage<D3>,
        f: impl Fn(D, D2, D3) -> D4 + Sync,
    ) -> Self::Storage<D4> {
        a.zip3_with(b, c, f)
    }

    fn transpose<D: Scalar, Src: M, Dst: M>(
        dst: &mut Self::Storage<D>,
        src: &Self::Storage<D>,
        src_offset: &Index,
        dst_offset: &Index,
        src_map: &Mapping,
        dst_map: &Mapping,
        allow_broadcast: bool,
    ) {
        dst.transpose::<Src, Dst>(src, src_offset, dst_offset, src_map, dst_map, allow_broadcast);
    }

    fn reduce<D: MaterializableScalar, Src: M, Dst: M>(
        src: &Self::Storage<D>,
        reduce_fn: impl Fn(D, D) -> D + Sync,
        identity: D,
        allow_broadcast: bool,
    ) -> Self::Storage<D> {
        src.reduce::<Src, Dst, _>(reduce_fn, identity, allow_broadcast)
    }

    fn contraction<D: ContractionCast + MaterializableScalar>(
        lhs: &Self::Storage<D>,
        rhs: &Self::Storage<D>,
        lhs_map: &Mapping,
        rhs_map: &Mapping,
        pre_reduce: &Mapping,
        out: &Mapping,
    ) -> Self::Storage<D> {
        // `BufStorage` is a bare buffer with no layout of its own, so it reads operand strides from
        // `lhs_map`/`rhs_map` (the same reason its `transpose` above takes `src_map`/`dst_map`).
        BufStorage::contraction(lhs, rhs, lhs_map, rhs_map, pre_reduce, out)
    }

    fn contraction_prewidened<D: ContractionAccumulator>(
        lhs: &Self::Storage<D>,
        rhs: &Self::Storage<D>,
        lhs_map: &Mapping,
        rhs_map: &Mapping,
        pre_reduce: &Mapping,
        out: &Mapping,
    ) -> Self::Storage<D> {
        // `BufStorage` is a bare buffer with no layout of its own, so it reads operand strides from
        // `lhs_map`/`rhs_map` (the same reason its `transpose` above takes `src_map`/`dst_map`).
        BufStorage::contraction_prewidened(lhs, rhs, lhs_map, rhs_map, pre_reduce, out)
    }

    fn scatter<D: Scalar, Src: M, Domain: M, IndexedAxis: M, Dst: M, Idx: M>(
        src: &Self::Storage<D>,
        dst: &mut Self::Storage<D>,
        index: &Self::Storage<i32>,
        chip: &Mapping,
        unit: IndexUnit,
    ) {
        src.scatter::<Src, Domain, IndexedAxis, Dst, Idx>(dst, index, chip, unit);
    }

    fn gather<D: MaterializableScalar, Src: M, IndexedAxis: M, Dst: M, Idx: M>(
        src: &Self::Storage<D>,
        dst: &mut Self::Storage<D>,
        index: &Self::Storage<i32>,
        domain: &Mapping,
        chip: &Mapping,
        prefix: Option<usize>,
        unit: IndexUnit,
    ) {
        src.gather::<Src, IndexedAxis, Dst, Idx>(dst, index, domain, chip, prefix, unit);
    }

    fn reshape<D: Scalar, Src: M, Dst: M>(src: &Self::Storage<D>) -> Self::Storage<D> {
        src.reshape::<Src, Dst>()
    }

    fn reinterpret<D: Scalar, D2: Scalar>(storage: &Self::Storage<D>) -> &Self::Storage<D2> {
        storage.reinterpret()
    }

    fn transmute<D: MaterializableScalar, Src: M, Dst: M>(
        storage: Self::Storage<D>,
        src_map: &Mapping,
        dst_map: &Mapping,
    ) -> Self::Storage<D> {
        storage.transmute(src_map, dst_map)
    }

    fn bytes<D: Scalar>(storage: &Self::Storage<D>) -> HostBufferSlice<'_> {
        HostBufferSlice::from(&**storage.inner())
    }

    fn bytes_mut<D: Scalar>(storage: &mut Self::Storage<D>) -> HostBufferSliceMut<'_> {
        HostBufferSliceMut::from(&mut **storage.inner_mut())
    }

    /// CPU storage already holds a copy of its host bytes in ordinary memory, so it stays as it is.
    fn pin<D: MaterializableScalar>(storage: Self::Storage<D>) -> Result<Self::Storage<D>, Error> {
        Ok(storage)
    }
}
