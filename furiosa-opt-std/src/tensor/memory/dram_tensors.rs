//! A runtime number of [`DramTensor`]s of one type, which a device function reaches through one
//! address table.

use std::ops::Index;

use furiosa_mapping::M;
use furiosa_opt_macro::primitive;

use super::DramTensor;
use crate::Error;
use crate::backend::{Allocation, Backend};
use crate::context::{Dma, DmaContext};
use crate::runtime::{
    Access, Bind, CurrentBackend, DeviceSend, DramBufferSlice, DramBufferSliceMut, HostBufferSlice, Kind, Prepared,
};
use crate::scalar::Scalar;

/// A runtime number of DRAM tensors of one type, which a device function reaches through an
/// address table.
///
/// [`new`](Self::new) writes the table of the tensors' addresses to DRAM, one copy on each chip,
/// laid out as `address_table_t` in the core's C primitives. A device function takes the table as
/// one argument in place of the tensors: `len()` reads the count from it, and `[i]` reads tensor
/// `i`'s address from it, where `i` may be a runtime value. The core reads the table uncached, a
/// few words for each `[i]`, so a loop that selects every iteration pays that DRAM round trip
/// each time. A launch holds the tensors the table references, with the access the argument is
/// given, until the device function ends.
#[primitive(DramTensors)]
#[derive(Debug)]
pub struct DramTensors<D: Scalar, Chip: M, Element: M, B: Backend = CurrentBackend> {
    tensors: Vec<DramTensor<D, Chip, Element, B>>,
    /// The address table of `tensors`, one copy on each chip.
    table: B::Buffer,
    /// What a launch holds of `tensors`' memory: each run of consecutive tensors that lies end to
    /// end in one allocation as one buffer.
    holds: Box<[B::Buffer]>,
}

impl<D: Scalar, Chip: M, Element: M, B: Backend> Index<usize> for DramTensors<D, Chip, Element, B> {
    type Output = DramTensor<D, Chip, Element, B>;

    /// The tensor at `index`; a device function reads its address from the table.
    #[primitive(DramTensors::index)]
    fn index(&self, index: usize) -> &Self::Output {
        &self.tensors[index]
    }
}

impl<D: Scalar, Chip: M, Element: M, B: Backend> DramTensors<D, Chip, Element, B> {
    /// Prepares `tensors`, in order, with their address table: `.await` or `.submit()` writes the
    /// table to every chip through `pdma`.
    ///
    /// # Errors
    /// [`Error::Device`] with `ForeignBuffer` when a tensor lies on another device than `pdma`'s.
    pub fn new(
        pdma: &mut DmaContext<{ Dma::Pcie }, B>,
        tensors: impl IntoIterator<Item = DramTensor<D, Chip, Element, B>>,
    ) -> Prepared<impl Future<Output = Result<Self, Error>>> {
        let tensors: Vec<_> = tensors.into_iter().collect();
        Prepared::new(async move {
            let entry_bytes = D::size_in_bytes_from_length(Element::SIZE);
            let mut entries = Vec::with_capacity(tensors.len());
            let mut holds: Vec<B::Buffer> = Vec::new();
            for tensor in &tensors {
                if !B::owns(pdma.device(), &tensor.buffer) {
                    return Err(furiosa_opt_rt::Error::ForeignBuffer.into());
                }
                let memory = tensor.memory();
                assert_eq!(
                    memory.size(),
                    entry_bytes,
                    "a DramTensor's buffer holds exactly its type's bytes"
                );
                entries.push((memory.buffer.addr() + memory.region.bytes.start, memory.size()));
                // A tensor that starts where the previous run ends in its allocation extends it.
                let owner = memory.buffer.alias(memory.region.bytes)?;
                match holds.last().and_then(|run| run.join(&owner)) {
                    Some(run) => *holds.last_mut().expect("a joined run exists") = run,
                    None => holds.push(owner),
                }
            }
            let layout = Layout::of(&entries);
            let mut table = B::alloc(pdma.device(), Kind::Dram, layout.bytes(entries.len()))?;
            // Every chip's copy is the same: a buffer sits at one address on each of its chips.
            let chips = usize::from(B::topology(pdma.device()).chips);
            let image = encode(table.addr(), &entries, entry_bytes, layout).repeat(chips);
            assert_eq!(
                image.len(),
                table.size() * chips,
                "the table's bytes fill its buffer on every chip"
            );
            pdma.to_dram([(HostBufferSlice::from(&image), DramBufferSliceMut::whole(&mut table))])
                .await?;
            Ok(Self {
                tensors,
                table,
                holds: holds.into_boxed_slice(),
            })
        })
    }

    /// The number of tensors; a device function reads it from the table.
    #[allow(
        clippy::len_without_is_empty,
        reason = "`len() == 0` reads better than a method for it"
    )]
    #[primitive(DramTensors::len)]
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// The tensors in order, on the host.
    pub fn iter(&self) -> std::slice::Iter<'_, DramTensor<D, Chip, Element, B>> {
        self.tensors.iter()
    }
}

/// The table's header binds the slot, which the device only reads; the lists behind it are held
/// for reading, and the tensors it references with the access given.
impl<D: Scalar, Chip: M, Element: M, B: Backend> DeviceSend<B> for DramTensors<D, Chip, Element, B> {
    fn arguments<'a>(&'a self, access: Access, bind: &mut dyn Bind<'a, B>) -> Result<(), Error> {
        let (header, lists) = DramBufferSlice::whole(&self.table).split_at(HEADER_BYTES);
        bind.slot(header, Access::Read)?;
        if !lists.is_empty() {
            bind.hold(lists, Access::Read)?;
        }
        self.holds
            .iter()
            .try_for_each(|run| bind.hold(DramBufferSlice::whole(run), access))
    }
}

/// Bytes of the table header, which `address_table_t` in the device's C primitives mirrors.
const HEADER_BYTES: usize = 64;

/// How the table says where the tensors lie.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Layout {
    /// End to end in list order, `stride` nonzero bytes apart: the header alone says where each is.
    Strided { stride: usize },
    /// Anywhere: the table lists each tensor's address after the header.
    Listed,
}

impl Layout {
    /// The layout of `entries`, each an address and a size: strided when they lie end to end.
    fn of(entries: &[(usize, usize)]) -> Self {
        let Some(&(origin, size)) = entries.first() else {
            return Self::Listed;
        };
        let end_to_end = size > 0
            && entries.iter().enumerate().all(|(index, &(addr, bytes))| {
                bytes == size && index.checked_mul(size).and_then(|offset| origin.checked_add(offset)) == Some(addr)
            });
        if end_to_end {
            Self::Strided { stride: size }
        } else {
            Self::Listed
        }
    }

    /// Bytes of the table of `len` tensors on each chip.
    fn bytes(self, len: usize) -> usize {
        match self {
            Self::Strided { .. } => HEADER_BYTES,
            Self::Listed => HEADER_BYTES + 8 * len,
        }
    }
}

/// The table at `table` for `entries` of `entry_bytes` each, laid out as `address_table_t`.
fn encode(table: usize, entries: &[(usize, usize)], entry_bytes: usize, layout: Layout) -> Vec<u8> {
    // `address_table_t` reads a zero stride as a listed table.
    let (stride, listed) = match layout {
        Layout::Strided { stride } => (stride, &[][..]),
        Layout::Listed => (0, entries),
    };
    let origin = entries.iter().map(|entry| entry.0).min().unwrap_or(table);
    let relative = |addr: usize| (addr as u64).wrapping_sub(table as u64);
    [
        entries.len() as u64,
        relative(origin),
        stride as u64,
        entry_bytes as u64,
        0,
        0,
        0,
        0,
    ]
    .into_iter()
    .chain(listed.iter().map(|entry| relative(entry.0)))
    .flat_map(u64::to_le_bytes)
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::Cpu;
    use crate::prelude::*;

    fn words(words: &[u64]) -> Vec<u8> {
        words.iter().copied().flat_map(u64::to_le_bytes).collect()
    }

    /// A table's header and entries follow the device's C layout: relative addresses, a stride
    /// in place of entries for strided tensors, and the entry size.
    #[test]
    fn encodes_the_device_layout() {
        let encoded = |entries: &[(usize, usize)], entry_bytes| {
            let layout = Layout::of(entries);
            let image = encode(256, entries, entry_bytes, layout);
            assert_eq!(image.len(), layout.bytes(entries.len()));
            (layout, image)
        };
        assert_eq!(encoded(&[], 32), (Layout::Listed, words(&[0, 0, 0, 32, 0, 0, 0, 0])));
        let strided = [(512, 32), (544, 32)];
        assert_eq!(
            encoded(&strided, 32),
            (Layout::Strided { stride: 32 }, words(&[2, 256, 32, 32, 0, 0, 0, 0]))
        );

        let scattered = [(128, 32), (544, 32)];
        let below = u64::MAX - 127;
        let expected = words(&[2, below, 0, 32, 0, 0, 0, 0, below, 288]);
        assert_eq!(encoded(&scattered, 32), (Layout::Listed, expected));
    }

    type Block = DramTensor<i32, m![1], m![4], Cpu>;

    /// `Block`s cut from one allocation in turn, listed in `order`.
    fn cut(device: &mut Device<Cpu>, order: &[usize]) -> DramTensors<i32, m![1], m![4], Cpu> {
        let block_bytes = 4 * size_of::<i32>();
        let mut rest = DramBuffer::alloc(device, order.len() * block_bytes).unwrap();
        let mut blocks = Vec::new();
        for _ in 1..order.len() {
            let (block, tail) = rest.split_at(block_bytes).unwrap();
            blocks.push(Some(Block::try_from(block).unwrap()));
            rest = tail;
        }
        blocks.push(Some(Block::try_from(rest).unwrap()));
        let listed = order.iter().map(|&block| blocks[block].take().unwrap());
        futures_executor::block_on(DramTensors::new(&mut device.pdma, listed).submit()).unwrap()
    }

    /// Binding passes the table header as the slot, read only, holds the lists behind it for
    /// reading when there are any, and holds the tensors it references under the access given,
    /// each run of consecutive tensors that lies end to end in one allocation as one slice.
    #[test]
    fn binds_the_table_and_what_it_references() {
        let mut device = Device::<Cpu>::new(Topology { chips: 1, pes: 1 }).unwrap();
        // Each bound slice as its address, per-chip bytes and access: the slot first, then the rest.
        let bind = |tensors: &DramTensors<i32, m![1], m![4], Cpu>, access| {
            let mut bound = Vec::new();
            tensors.arguments(access, &mut Bound(&mut bound)).unwrap();
            bound
        };
        let lowest = |tensors: &DramTensors<i32, m![1], m![4], Cpu>| {
            tensors.iter().map(|tensor| tensor.buffer.addr()).min().unwrap()
        };

        // Three blocks of one allocation listed in order hold as one slice.
        let strided = cut(&mut device, &[0, 1, 2]);
        let header = (strided.table.addr(), 0..HEADER_BYTES, Access::Read);
        for access in [Access::Write, Access::Read] {
            let run = (lowest(&strided), 0..48, access);
            assert_eq!(bind(&strided, access), [header.clone(), run]);
        }
        // Three listed tensors take a u64 address each behind the header. The
        // third block comes first, so only the first two, which follow it in the list, join.
        let listed = cut(&mut device, &[2, 0, 1]);
        let table = listed.table.addr();
        let lists = (table, HEADER_BYTES..HEADER_BYTES + 3 * 8, Access::Read);
        for access in [Access::Write, Access::Read] {
            let start = lowest(&listed);
            assert_eq!(
                bind(&listed, access),
                [
                    (table, 0..HEADER_BYTES, Access::Read),
                    lists.clone(),
                    (start + 32, 0..16, access),
                    (start, 0..32, access),
                ]
            );
        }

        // Blocks of separate allocations hold one slice each, in list order.
        let apart: Vec<_> = (0..2)
            .map(|_| Block::alloc_in(device.pdma.device(), Kind::Dram).unwrap())
            .collect();
        let addrs: Vec<_> = apart.iter().map(|block| block.buffer.addr()).collect();
        let apart = futures_executor::block_on(DramTensors::new(&mut device.pdma, apart).submit()).unwrap();
        let held: Vec<_> = bind(&apart, Access::Write).into_iter().skip(2).collect();
        assert_eq!(
            held,
            addrs
                .into_iter()
                .map(|addr| (addr, 0..16, Access::Write))
                .collect::<Vec<_>>()
        );
    }

    /// A tensor of another device is refused when the table is written, not at a later launch.
    #[test]
    fn refuses_a_tensor_of_another_device() {
        let mut device = Device::<Cpu>::new(Topology { chips: 1, pes: 1 }).unwrap();
        let other = Device::<Cpu>::new(Topology { chips: 1, pes: 1 }).unwrap();
        let foreign = Block::alloc_in(other.pdma.device(), Kind::Dram).unwrap();
        let refused = futures_executor::block_on(DramTensors::new(&mut device.pdma, [foreign]).submit());
        assert!(matches!(
            refused,
            Err(Error::Device(furiosa_opt_rt::Error::ForeignBuffer))
        ));
    }

    /// Each slot and hold as its address, per-chip bytes and access, in the order they come.
    struct Bound<'b>(&'b mut Vec<(usize, std::ops::Range<usize>, Access)>);

    impl<'a> Bind<'a, Cpu> for Bound<'_> {
        fn slot(&mut self, memory: DramBufferSlice<'a, Cpu>, access: Access) -> Result<(), Error> {
            self.hold(memory, access)
        }

        fn hold(&mut self, memory: DramBufferSlice<'a, Cpu>, access: Access) -> Result<(), Error> {
            self.0.push((memory.buffer.addr(), memory.region.bytes, access));
            Ok(())
        }
    }
}
