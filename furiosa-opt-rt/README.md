# furiosa-opt-rt

Runs compiled `#[device]` functions on Furiosa NPUs.
`furiosa-opt-std` calls it for you; use it directly to drive images from your own host code.

```rust,no_run
use furiosa_opt_rt::{Argument, Device, Pinned, Result, Topology, memory::Kind, registry};
use std::sync::Arc;

async fn run(entry: &registry::Entry) -> Result<()> {
    let device = Arc::new(Device::new(Topology { chips: 1, pes: 8 })?);
    let mut buffer = device.alloc(Kind::Dram, 4096)?;
    let mut host = Pinned::zeroed(4096)?;
    device.write([(host.slice(..), buffer.slice_mut(..)?)]).await?;
    // SAFETY: the entry holds the compiler's image of its function.
    let function = unsafe { registry::load(entry.image(), entry.path().to_string(), &device, None) }.await?;
    function.launch([Argument::from(buffer.slice_mut(..)?)])?.await?;
    device.read([(buffer.slice(..)?, host.slice_mut(..))]).await
}
```

## Standalone images

Compile a concrete `#[device]` function to a standalone ELF64 image:

```bash
cargo furiosa-opt compile transpose::transpose_simple -p my_kernels --exact -o transpose.elf
```

The image is a little-endian ELF64 (`ET_REL`, `EM_NONE`) for host tooling and `registry::load`; the
PE firmware reads only `.furiosa.exec` (`FOE1`) after the host stages it into HBM.
Required sections (`SHF_ALLOC`) are `.furiosa.exec`, `.furiosa.contract` (JSON: topology, stacks,
`sram_end`, `slots`, `inputs`, `outputs`), and `.furiosa.weight` / `.furiosa.weight.shared`.
Non-`SHF_ALLOC` sections (`.furiosa.profile`, frontend sections added via `objcopy --add-section`)
are optional.

```bash
# Inspect contract with standard ELF tools
readelf -p .furiosa.contract transpose.elf

# Execute directly (`--features cli`, or register `furiosa-opt-rt` via `binfmt_misc` to run `./transpose.elf`)
cargo run -p furiosa-opt-rt --features cli -- transpose.elf -i input.bin -o output.bin
```

`-i`/`--in` (read-only) and `-o`/`--out` take raw-byte files in launch binding order (`inputs`, then
remaining `outputs`), with multi-chip shards concatenated in chip rank order (`size * chips` bytes).
`Sram` slots are rejected.

## Guarantees

- **Submitted work runs to completion.** Dropping or forgetting the future of a launch or a transfer
  cancels nothing; its memory stays held until the device answers.
- **Conflicting work is excluded unless ordered executables guarantee access order.** A launch is
  admitted when called and fails with `Error::Busy` on a non-exempt conflict; a transfer is admitted
  on its first poll and waits for earlier conflicting work on its bytes.
  The runtime submits launches in the same order to every cluster, and distinct ordered launches
  may overlap `Dram`, `Sram`, and `DramShared` under the [`Function::ordered`](src/function/mod.rs)
  safety contract, which requires their executables to order conflicting caller-memory accesses
  across participating clusters and chips, including peer DMA.
- **A device failure is sticky.** Once submitted work fails on the device, the device refuses all
  later work with that error, and every allocation the failed work could have written is
  `Error::Poisoned`. A failure answer does not say whether device code ran, so even a refused
  launch counts. Work refused before it is submitted, such as `Error::Busy`, leaves the device as
  it was.
- **Launching allocates nothing on the host.** A model step is hundreds of launches of a few
  microseconds each, so the runtime's cost per launch is the latency floor.

## Layers

Each layer talks only to its neighbours, and a name means the same thing on the host and in the
firmware.

| Layer | Contract | Host | Firmware |
|---|---|---|---|
| Program | `#[device]` fn, `launch(f, args)` | `furiosa-opt-std` | |
| Image | compiler image, registry entry | `furiosa-opt-abi` | |
| Runtime | `Device`, `Buffer`, `Pinned`, `Function` | this crate | |
| Application | calls and their answers | `Device` | `Server` |
| Mailbox | matches each answer to its call | `Mailbox` | `Mailbox` |
| Message | `Request`, `Answer`, tagged options | `furiosa-opt-ipc` | `furiosa-opt-ipc` |
| Frame | header and words; its revision | `furiosa-opt-ipc` | `furiosa-opt-ipc` |
| Link | rings and doorbells | `Link` | `Link` |
| Device ABI | executable, bootloader, ring layout | `furiosa-opt-abi` | `furiosa-opt-abi` |

The firmware ships as a prebuilt image this crate embeds; a signed bootloader verifies and starts
it on each PE cluster.

## System configuration

### Kernel driver

Transfers of pinned memory mapped to a device, and DMA issued by device code, need a kernel driver
that reserves PDMA channels for the firmware. On a driver without that support the device still
opens: every host transfer takes the driver's own channels, and a launch that needs firmware DMA
fails with `Error::Unsupported`.

### Pinned memory (HugeTLB)

`Pinned::zeroed` allocates DMA-BUF memory in order of preference: `/dev/udmabuf` HugeTLB (1 GiB,
then 2 MiB), `/dev/dma_heap/system`, and `/dev/udmabuf` shmem. Falling back from HugeTLB to
standard pages for allocations of 2 MiB or more logs a warning; callers that require HugeTLB can
check `Pinned::page_size()`.

To enable HugeTLB-backed pinned allocations on the host:

1. **Linux 6.11+**: exporting `MFD_HUGETLB` memfds via `/dev/udmabuf` requires `memfd_pin_folios()`.
2. **`/dev/udmabuf` permissions**: default is typically `root:kvm` (`0660`); grant read access
   via group membership or a udev rule.
3. **`udmabuf.size_limit_mb`**: defaults to `64` MiB per buffer; raise it via
   `/sys/module/udmabuf/parameters/size_limit_mb` or the `udmabuf.size_limit_mb=<MiB>` kernel
   parameter to cover the largest pinned buffer (including 1 GiB page allocations).
4. **Reserved HugeTLB pages**: configure `/sys/kernel/mm/hugepages/hugepages-2048kB/nr_hugepages`
   (2 MiB) and/or kernel cmdline `hugepagesz=1G hugepages=<N>` (1 GiB).
