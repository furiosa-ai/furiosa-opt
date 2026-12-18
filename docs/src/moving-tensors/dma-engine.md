# DMA Engine

The DMA Engine moves tensors directly between memory tiers without engaging the Tensor Unit pipeline, so use it for residency or layout changes that require no compute stage.

Choose DMA for DRAM↔DRAM, DRAM↔DM, DM↔DM, or DM↔SPM movement when no Fetch, compute, or Commit stage is needed.
The Interface examples show how source tensors, destination mappings, and `tdma` or `pdma` contexts combine.
Each transfer pairs two coordinated stages:
- **[Read Sequencer](#architecture)**: Reads from the source tier.
- **[Write Sequencer](#architecture)**: Writes to the destination tier, possibly with a layout transformation.

A DMA transfer is a [mathematical tensor move](../mapping-tensors/tensor-semantics.md#mathematical-tensor-move): the output holds the same mathematical tensor as the input even when the layouts differ.
Tensor DMA spans cross-DMN, cross-cluster, and cross-chip transfers, with chip IDs globally agreed across the system.

See [Optimizations](#optimizations) for transfer throughput considerations.

## Interface

A DMA transfer takes a tensor in one memory tier and produces a tensor in another (or the same) tier.
The kernel writer calls `.to_dm()`, `.to_dram()`, or related methods on a view of the source tensor, `tensor.view()` or a tile of it, passing in a `DmaContext`. A whole tensor also has `to_dm`, `to_dram` and `to_spm` itself, as shorthands for `tensor.view().to_*()`:
- `Device::tdma`: Tensor DMA context for on-chip transfers (DRAM ↔ DRAM, DRAM ↔ DM, DM ↔ DM, DM ↔ SPM).
- `Device::pdma`: PCIe DMA context for host ↔ DRAM transfers (see [PCIe DMA](#pcie-dma)).

```rust,ignore
{{#include ../../../furiosa-opt-std/src/tensor/memory/mod.rs:dma_impl}}
```

The compiler derives the read and write sequencer configurations from the source and destination tensor types.
A DRAM-to-DM transfer keeps the DRAM `Chip` dimension and specifies the destination `Cluster`, `Slice`, and `Element` dimensions.
A DM-to-DM transfer may specify new `Chip`, `Cluster`, `Slice`, and `Element` dimensions, while a DRAM destination specifies `Chip` and `Element`.

The example below transposes a tensor from `[A, B, C]` to `[C, A, B]` using two DRAM-to-DRAM transfers:

```rust
# extern crate furiosa_opt_std;
# use furiosa_opt_std::prelude::*;
axes![A = 8, B = 16, C = 32];

fn transpose_simple(
    device: &mut Device,
    input: &DramTensor<f32, m![1], m![A, B, C]>,
) -> DramTensor<f32, m![1], m![C, A, B]> {
    // Step 1: [A, B, C] → [A, C, B]
    let intermediate: DramTensor<f32, m![1], m![A, C, B]> = input.to_dram(&mut device.tdma);

    // Step 2: [A, C, B] → [C, A, B]
    intermediate.to_dram(&mut device.tdma)
}
#
# fn main() -> Result<(), Error> {
# let mut device = Device::new(Topology { chips: 1, pes: 8 })?;
# let in_dram = DramTensor::<f32, m![1], m![A, B, C]>::new();
# let _out_dram = transpose_simple(&mut device, &in_dram);
#
# Ok(())
# }
```

A transfer that crosses tiers also takes a layout transformation through the destination type's mapping.
For a DRAM-to-DM transfer, the destination DM tensor adds `Cluster` and `Slice` axes that distribute and broadcast the tensor across hardware partitions.

```rust
# extern crate furiosa_opt_std;
# use furiosa_opt_std::prelude::*;
axes![A = 2048];

fn dram_to_dm(
    device: &mut Device,
    input: &DramTensor<i8, m![1], m![A]>,
) -> DmTensor<i8, m![1], m![1 # 2], m![A / 8], m![A % 8]> {
    input.to_dm::<m![1 # 2], m![A / 8], m![A % 8]>(&mut device.tdma)
}
#
# fn main() -> Result<(), Error> {
# let mut device = Device::new(Topology { chips: 1, pes: 8 })?;
# let in_dram = DramTensor::<i8, m![1], m![A]>::new();
# let _out_dm = dram_to_dm(&mut device, &in_dram);
#
# Ok(())
# }
```

Here the 2,048-element vector is distributed as 256 elements per slice (`Slice = m![A / 8]`) with 8 elements per slice (`Element = m![A % 8]`), spread across 2 clusters.

## Architecture

Each RNGD chip holds 8 DMA Engines, one per pair of DMNs, running up to 8 independent transfers in parallel.
A single DMA Engine runs paired read and write sequencers, and a tensor move spreads across multiple engines through an aggregate.
The subsections below describe its static structure, sequencer representation, dynamic behavior, compiler derivation, and aggregate operations.

> [!NOTE]
> The Tensor Unit (via [Fetch](./fetch-engine.md) and [Commit](./commit-engine.md) Engines) is often more efficient than DMA for SRAM-to-SRAM transfers, since DMA may underutilize SRAM slice bandwidth.
> DRAM bandwidth, however, is typically the bottleneck in practice, making this gap less critical for DRAM ↔ DM transfers.

### Static Structure

`Chip`, `Cluster`, and `Slice` are the hardware spatial parallelism dimensions.
The 8 DMA Engines per chip transfer between different memory components in parallel (e.g., engine #0 handles DRAM ↔ DM while engine #1 handles DM ↔ DM).

Each DMA Engine runs paired read and write sequencers in lockstep.
The read sequencer traverses source addresses, the write sequencer traverses destination addresses.
Both share the same loop count but use different strides and base addresses, since the layout transformation reorders how the same logical elements appear in source vs. destination memory.
The compiler represents the pair compactly as a single sequencer with paired strides per loop entry, exploiting the matched read and write counts.

The compiler distributes a single tensor move across the available DMA Engines, partitioning the work along chip, cluster, and slice dimensions and assigning each partition to a DMA Engine.
Any DMA Engine handles any transfer.
By default the compiler picks the source DM's local DMA Engine, since local DMN access is faster than cross-DMN access.
The kernel writer can also specify an engine explicitly.


A homogeneous aggregate uses one descriptor template parameterized across all participating DMA Engines.
A heterogeneous aggregate uses a `HashMap<DmnIndex, DmaDescriptor>` that pairs each DMN with its specific descriptor.
DM tensor specifications must include chip, cluster, and slice in the mapping expression to identify the exact memory location.

### Dynamic Behavior

Each loop in the `DmaSequencer` advances a counter in row-major order, deriving the read and write addresses from the paired strides.
For the sequencer below with `base = (0, 256³)`:

```text
[
  A -> 256 : (65,536, 256),
  B -> 256 : (256, 65,536),
  C -> 256 : (1, 1),
] : 256
```

| iteration `i`              | counters      | read addr | write addr                            |
|----------------------------|---------------|-----------|---------------------------------------|
| 0                          | `(0, 0, 0)`   | 0         | `write_base`                          |
| 1                          | `(0, 0, 1)`   | 1         | `1 + write_base`                      |
| ...                        | ...           | ...       | ...                                   |
| 255                        | `(0, 0, 255)` | 255       | `255 + write_base`                    |
| 256                        | `(0, 1, 0)`   | 256       | `65,536 + write_base`                 |
| `i = a·256² + b·256 + c`   | `(a, b, c)`   | `i`       | `256·a + 256²·b + c + write_base`     |

With `stride0 = 256`, the hardware reads and writes 256 bytes per iteration, so iteration 0 processes all values for `(A, B, C) = (0, 0, 0..255)` as a single packet.
The transfer completes in approximately 500 cycles of startup latency plus 256 × 256 cycles of data transfer.

### Compiler Derivation

Given source and destination tensor mappings (`In`, `Out`) and a stream shape (`Stream`), the compiler derives the read and write sequencers:
- **Read sequencer**: Projects `In` onto the stream shape, producing per-loop strides into the source tier.
- **Write sequencer**: Projects `Out` onto the stream shape, producing per-loop strides into the destination tier.
- **Unified sequencer**: Merges the two so each entry pairs the read and write strides.
- **Packet size**: Infers `stride0` from the consecutive read/write volume.
  When both read and write access 256 consecutive bytes, the optimal `stride0` is 256.

For `m![A, B, C] → m![B, A, C]` with `A=B=C=256`, the stream is `m![A, B, C]`.
The compiler maps each linear index to A, B, and C using the relation below.
It then derives the paired strides.

The relation is `m![A, B, C]::map(i) = i![A: i / 65,536, B: (i % 65,536) / 256, C: i % 256]` (see [Mapping Expressions](../mapping-tensors/mapping-expressions.md) for the notation):

```text
read_sequencer  = [
  A -> 256 : 65,536,
  B -> 256 : 256,
  C -> 256 : 1,
] : 256, DRAM @ 0
write_sequencer = [
  A -> 256 : 256,
  B -> 256 : 65,536,
  C -> 256 : 1,
] : 256, DRAM @ 256³
```

These combine into a single `DmaSequencer` with paired strides per entry.
Each side of the unified `DmaSequencer` (read or write) can be displayed as a single-stride sequencer for that direction, omitting the paired-stride bracket for clarity.

### Aggregate Operations

The aggregate takes one of two forms based on whether tensor shapes divide evenly across DMNs.

When shapes divide evenly, all participating engines run a *homogeneous* aggregate.
Every DMA Engine uses the same parametric stream environment (`Stream = { chip, cluster, slice, time, packet }`), differing only by base address.

When shapes do not divide evenly, the compiler falls back to a *heterogeneous* aggregate.
Each DMN gets its own stream environment via `StreamFn(chip, cluster, slice)`, and boundary DMNs split their work across multiple DMA commands to avoid writing past the valid region.
The input and output mapping environments (`In` and `Out`) remain structurally identical to the homogeneous case, so the overall logical tensor move is well-defined.

Two correctness invariants apply across both forms:
- **Same media types**: All participating DMA Engines must use the same source and destination media.
- **Single unified mapping**: One input and one output tensor mapping govern the overall transfer.

Each command incurs its own startup latency, so prefer tensor shapes that divide evenly across DMNs to keep the aggregate homogeneous.

## Constraints

The DMA Engine enforces hardware-level alignment and packet-size rules.
Violations cause correctness errors or hardware exceptions, not just performance degradation.

- **Address alignment**:

  | Tier | Read | Write |
  |------|------|-------|
  | DRAM | 1 byte | 1 byte |
  | DM (SRAM) | 1 byte | 8 bytes |
  | SPM | 1 byte | 1 byte |

  DRAM ↔ DM transfers additionally require 8-byte alignment for the read address, write address, and packet size, regardless of the table above.
  The asymmetric DM rule reflects asymmetric SRAM hardware.
  Read ports use byte-select logic to extract arbitrary byte ranges, but write ports operate on full 8-byte bank-width units.
  Misaligned DM writes therefore trigger a Read-Modify-Write operation that triples the write time and blocks other operations on the affected bank.

  The compiler enforces these constraints as hardware invariants.

- **Packet size**: The maximum packet size is 4,096 bytes, set by the AXI protocol constraint that transactions cannot exceed 256 beats × 16-byte data width.

## Optimizations

Three factors determine DMA throughput: memory bandwidth, channel and DMN interleaving, and startup latency with packet splitting.

### Memory Bandwidth

Each tier has a peak bandwidth that bounds achievable throughput, and the actual rate is limited by the slowest component on the streaming path.

| Tier | Peak bandwidth |
|------|----------------|
| DRAM | 1.5 TB/s per chip (32 channels × 48 GB/s per channel at 0.75 GHz) |
| DM | 256 B/cycle per cluster (with DMN interleaving, 128 B/cycle per DMN) |
| SPM | 128 B/cycle per cluster (same-chip only) |
| PCIe | 30 B/cycle for both reads and writes (see [PCIe DMA](#pcie-dma)) |

Each DMA Engine moves up to 256 B/cycle on its own.
DRAM bandwidth is shared across all engines transferring DRAM data, so an aggregate saturating DRAM is bounded by the 1.5 TB/s DRAM peak rather than by any per-engine sum.

Same-cluster DM-to-DM transfers serialize their reads and writes, since both phases contend for the same DM bank access.
Cross-tier transfers like DRAM ↔ DM pipeline the read and write phases.

> [!NOTE]
> The Tensor Unit (via [Fetch](./fetch-engine.md) and [Commit](./commit-engine.md) Engines) is often more efficient than DMA for SRAM-to-SRAM transfers, since DMA may underutilize SRAM slice bandwidth.
> DRAM bandwidth, however, is typically the bottleneck in practice, making this gap less critical for DRAM ↔ DM transfers.

### Channel and DMN Interleaving

Sustaining peak bandwidth requires interleaving access patterns across the underlying memory partitions.

DRAM channel selection uses address bits 9 to 28, and address bit 8 is the stack bit.
Access patterns must toggle all of these bits to spread requests across all 32 channels.
Missing the stack bit (address bit 8) alone halves effective bandwidth by routing all requests to only 16 of the 32 channels.
Repeated access to the same DRAM bank can toggle row-address bits 21 and above.
Each conflict costs about 40 cycles and can reduce bandwidth by an order of magnitude.
FR-FCFS memory scheduling recovers some throughput, but the fundamental cost remains severe.

DM bandwidth requires alternating between both DMNs (each 128 B/cycle), so a single-DMN access pattern halves DM bandwidth.

### Startup Latency and Packet Splitting

Each DMA command incurs approximately 500 cycles of fixed startup latency before data transfer begins.
Combining multiple transfers into fewer commands amortizes this cost, while heterogeneous aggregates split into per-DMN commands and pay the latency on each command.

Within a single command, the hardware splits each packet into 256-byte units, so an n-byte packet becomes `ceil(n / 256)` AXI requests.
A 4,095-byte packet therefore costs 16 requests, while a 4,099-byte packet (a prime length, awkwardly placed past the 4,096-byte limit) requires splitting into multiple commands.
The innermost-loop stride (`stride0`) determines packet alignment: when `stride0` is 256-byte aligned, the cycle count is `ceil(stride0 / 256)`.
When `stride0` is not 256-byte aligned, DRAM writes additionally pay a Read-Modify-Write penalty for the partial 256-byte block.
DRAM reads incur only the `ceil` overhead, and DM operations are largely unaffected by this kind of misalignment.

DMA has the lowest DM bank-access priority, so 64+ consecutive same-bank accesses from the Fetch or Commit Engine can starve it and trigger a NoC timeout.
See [DM Bank Starvation](./memory-performance.md#bank-starvation) for details.

## Detailed Examples

The examples below give concrete sequencer configurations and cycle estimates for representative transfer patterns.
Examples 1 to 3 cover well-tuned single-engine cases for each tier pair.
Examples 4 and 5 contrast pathological access patterns that lose 10x or more.
Example 6 illustrates heterogeneous segmentation when shapes do not divide evenly across DMNs.

The sequencer configurations use two address-stride symbols:
- `slice_stride`: The virtual address span of one in-slice DM partition (4 MB).
- `DMN_stride`: The address span between two DMNs within the same cluster.

### Example 1: DRAM ↔ DRAM Layout Transformation

Arguments:
- `axes![A = 8, B = 8, C = 256]`
- `dtype = i8`
- Source: DRAM at offset `0`, mapping `m![A, B, C]`
- Destination: DRAM at offset `16,384`, mapping `m![B, A, C]`
- Stream: time `m![A, B]`, packet `m![C]`

Generated sequencers:

```text
read = [
  A -> 8   : 2,048,
  B -> 8   : 256,
  C -> 256 : 1,
] : 256, DRAM @ 0

write = [
  A -> 8   : 256,
  B -> 8   : 2,048,
  C -> 256 : 1,
] : 256, DRAM @ 16,384
```

The non-innermost strides (256 and 2,048) toggle DRAM address bits 8 (stack) and 11 (channel), spreading every request across distinct DRAM channels for parallel execution.
A single 256-byte transfer takes 4 cycles per channel at 0.75 GHz, but parallel channel distribution sustains near-peak bandwidth.
Total time: approximately 64 read requests + 64 write requests at 1 GHz, plus 500 cycles startup ≈ 628 cycles.

When 4 DMA Engines share DRAM ↔ DRAM traffic, each gets approximately 0.1875 TB/s out of the 0.75 TB/s read bandwidth.
Even with `stride0 = 256`, no single engine completes one request per cycle under that share.

### Example 2: DRAM → DM with Full Bandwidth

This cross-tier transfer pipelines reads and writes by interleaving across DRAM channels and both DMNs.

Arguments:
- `axes![A = 256, B = 256, C = 256]`
- `dtype = i8`
- Source: DRAM at chip 0, mapping `m![B, A, C]`
- Destination: DM at chip 0, cluster 0, slice 0. Slice mapping `m![A / 4]`, element mapping `m![A % 4, B, C]`
- Stream: time `m![B, A % 4, A / 4 % 32, A / 128]`, packet `m![C]`

Generated sequencers:

```text
read = [
  B      -> 256 : 65,536,
  A%4    -> 4   : 256,
  A/4%32 -> 32  : 1,024,
  A/128  -> 2   : 32,768,
  C      -> 256 : 1,
] : 256, DRAM @ 0

write = [
  B      -> 256 : 256,
  A%4    -> 4   : 65,536,
  A/4%32 -> 32  : slice_stride,
  A/128  -> 2   : DMN_stride,
  C      -> 256 : 1,
] : 256, DM @ 0
```

On the DRAM side, the 32,768-stride on `A/128=2` interleaves access across channels, and the hardware command queue keeps all 65,536 requests (256 × 4 × 32 × 2) flowing.
On the DM side, `slice_stride` and `DMN_stride` interleave consecutive 256-byte writes across the two DMNs, keeping both at one request per cycle.
Reads and writes pipeline across tiers, so total time is approximately max(65,536 read cycles, 65,536 write cycles) + 500 startup ≈ 66,036 cycles.

### Example 3: DM → DM Within One Cluster

Same-cluster DM-to-DM transfers serialize reads and writes, since both contend for the same DM bank access.

Arguments:
- `axes![A = 256, B = 256, C = 256]`
- `dtype = i8`
- Source: DM at chip 0, cluster 0, slice 0, element offset `0`. Slice mapping `m![A / 4]`, element mapping `m![A % 4, B, C]`
- Destination: DM at chip 0, cluster 0, slice 0, element offset `4·256·256`. Slice mapping `m![A / 4]`, element mapping `m![B, A % 4, C]`
- Stream: time `m![B, A % 4, A / 4 % 32, A / 128]`, packet `m![C]`

Generated sequencers:

```text
read = [
  B      -> 256 : 1,
  A%4    -> 4   : 65,536,
  A/4%32 -> 32  : slice_stride,
  A/128  -> 2   : DMN_stride,
  C      -> 256 : 1,
] : 256, DM @ 0

write = [
  B      -> 256 : 1,024,
  A%4    -> 4   : 256,
  A/4%32 -> 32  : slice_stride,
  A/128  -> 2   : DMN_stride,
  C      -> 256 : 1,
] : 256, DM @ (4·256·256)
```

DMN and slice interleaving give each phase the full 256 B/cycle, but the two phases serialize.
Total time: approximately 131,072 cycles (65,536 reads + 65,536 writes) + 500 startup.

> [!NOTE]
> Choose `C` to be a multiple of 256 when possible.
> For `C = 256n + r` with `0 < r < 256`, the cycle count grows by a factor of `n+1` because each access splits into more requests, even though the total data volume changes only slightly.

### Example 4: DRAM Bank-Conflict Pathology

DM interleaving is healthy here, but a pathological DRAM access pattern costs roughly 10x the well-tuned cycle count.

Arguments:
- 1 chip (8 DMNs)
- `axes![A = 64, B = 2,048, C = 1,024]`
- `dtype = i8`
- Source: DRAM, with cluster mapping `m![B / 1024]`, slice mapping `m![B / 256 % 4, A]`, element mapping `m![B % 256, C]`
- Destination: DM, with slice mapping `m![A / 4]`, element mapping `m![B, A % 4, C]`
- Stream: cluster `m![B / 1024]`, slice `m![B / 256 % 4]`, time `m![B % 256, C / 256, A % 32, A / 32]`, packet `m![C % 256]`

Generated sequencers per `(cluster_i, dmn_j)`:

```text
read = [
  B%256 -> 256 : 1,024,
  C/256 -> 4   : 256,
  A%32  -> 32  : 2²¹,
  A/32  -> 2   : 2²⁶,
  C%256 -> 256 : 1,
] : 256, DRAM @ (i·2²⁰ + j·2¹⁸)

write = [
  B%256 -> 256 : 1,024,
  C/256 -> 4   : 256,
  A%32  -> 32  : slice_stride,
  A/32  -> 2   : DMN_stride,
  C%256 -> 256 : 1,
] : 256, DM @ (cluster_i, dmn_j, 0)
```

The strides on `A%32` and `A/32` toggle DRAM address bits 21 and 26, which select the row within a DRAM bank.
Consecutive accesses within each channel therefore close one row and open the next on nearly every request, paying approximately 40 cycles per access.
Channel interleaving via `C / 256 = 4` (stride 256) does spread requests across all 32 channels, but cannot hide the row-conflict cost within each channel.

Performance breakdown:
- DRAM reads: 524,288 total requests across 32 channels = 16,384 per channel × ~40 cycles ≈ 655,360 cycles.
- DM writes: 65,536 requests per DMN at one per cycle, hidden under the read latency.

Total time: approximately 655,360 cycles + 500 startup ≈ 655,860 cycles.
FR-FCFS scheduling recovers some throughput, but the order-of-magnitude penalty remains.

### Example 5: Missing Stack Bit Pathology

The access pattern fails to interleave across DRAM's stack dimension (address bit 8), routing all traffic to half the channels and halving effective bandwidth.

Arguments:
- 1 chip (8 DMNs)
- `axes![A = 8, B = 64, C = 8, D = 512]`
- `dtype = i8`
- Source: DRAM, mapping `m![A, B, C, D]`
- Destination: DM, with cluster mapping `m![A / 4]`, slice mapping `m![A % 4, B]`, element mapping `m![C, D % 256]`
- Stream: cluster `m![A / 4]`, slice `m![A % 4]`, time `m![C, B % 32, B / 32]`, packet `m![D % 256]`

Generated sequencers per `(cluster_i, dmn_j)`:

```text
read = [
  C     -> 8   : 512,
  B%32  -> 32  : 4,096,
  B/32  -> 2   : 131,072,
  D%256 -> 256 : 1,
] : 256, DRAM @ (i·2²⁰ + j·2¹⁸)

write = [
  C     -> 8   : 256,
  B%32  -> 32  : slice_stride,
  B/32  -> 2   : DMN_stride,
  D%256 -> 256 : 1,
] : 256, DM @ (cluster_i, dmn_j, 0)
```

The `C` stride of 512 never toggles DRAM address bit 8 (the stack bit), so the eight DMNs concentrate on 16 of the 32 DRAM channels.

Performance breakdown:
- DRAM reads (bottleneck): 4,096 total requests across 16 channels = 256 per channel × ~5.3 cycles per request at 1 GHz ≈ 1,357 cycles.
- DM writes: 512 requests per DMN, pipelined under the reads.

Total time: approximately 1,357 cycles + 500 startup ≈ 1,857 cycles.
Restoring stack-bit interleaving across all 32 channels would halve the DRAM cycle count.

### Example 6: Heterogeneous DMN Segmentation

When tensor shapes do not divide evenly across DMNs, the compiler segments the boundary DMN's work into multiple commands, each paying its own startup latency.

Arguments:
- 4 chips
- `axes![A = 15, B = 32, C = 256, D = 8]`
- `dtype = i8`
- Source: DM, with (writing `A' = A + 1#`) chip mapping `m![D / 2]`, cluster mapping `m![D % 2]`, slice mapping `m![A' / 4, A' / 2 % 2, B]`, element mapping `m![A' % 2, C]`
- Destination: DRAM, with chip mapping `m![D / 2]`, element mapping `m![D % 2, B, A, C]`
- Stream (per-DMN, expressed as `StreamFn(chip_i, cluster_j, slice_k)`):

```text
StreamFn(chip_i, cluster_j, slice_k) = let A' = A + 1# in
  { chip: m![(D / 2) @ i = 1], cluster: m![(D % 2) @ j = 1],
    slice: m![(A' / 4) @ k = 1],
    time: (k == 0,1,2): m![A' % 2, B, A' / 2 % 2, C]
          (k == 3, exec #0): m![A' % 2, B, A' / 2 = 1, C]
          (k == 3, exec #1): m![A' = 1, B, A' / 2 % 2 @ 1, C],
    packet: m![C] }
```

The dimension `A = 15` does not divide across 4 DMNs (15 = 3·4 + 3), so DMNs 0 to 2 each handle 4 elements while DMN 3 handles only 3.
A single descriptor on DMN 3 would write a fourth element past the valid region, so the compiler segments DMN 3's work into two commands that together cover exactly 3 elements.

Performance breakdown:
- DMNs 0 to 2 (one command each): ~256 cycles + 500 startup ≈ 756 cycles.
- DMN 3 (two commands): ~192 data cycles + 1,000 startup (500 each) ≈ 1,192 cycles.

Total time: approximately 1,192 cycles, gated by DMN 3.
Choose tensor shapes that divide evenly across DMNs to avoid this segmentation cost.

## Redistribution Operations

SRAM redistribution builds a redistribution plan from `DmTensor` or `DmTensorView` and executes it with `to_dm` or `to_dm_view`.
Every stage before the terminal method is fused into one DMA operation.
These operations route partial values between chips or clusters and select the shard needed by each target.
See [Chip and Cluster Reduction](../kernel-examples/chip-cluster-reduce.md) for complete reduction examples that use these operations to route and select partial values.

### Interface Summary

Choose an operation by the dimension that supplies the source or the selected `Element` coordinate:

| API | Meaning | Shape effect | Execution |
| --- | --- | --- | --- |
| `tensor.view().chip_shuffle(sources)` | Select one source chip for each target chip | None | Deferred Tensor DMA |
| `tensor.view().cluster_swap()` | Exchange source clusters 0 and 1 within each chip | None | Deferred Tensor DMA |
| `tensor.view().chip_slice::<Axis, Output>(indices)` | Select one `Axis` coordinate for each target chip | Change `Element` to `Output` | Deferred Tensor DMA |
| `tensor.view().cluster_slice::<Axis, Output>(indices)` | Select one `Axis` coordinate for each target cluster | Change `Element` to `Output` | Deferred Tensor DMA |
| `tensor.asymmetric_chip_slice::<Axis, Output>(...)` | Select one local `Axis` coordinate for each chip | Remove `Axis` from `Element` | Immediate sub-context parallel copy |
| `tensor.asymmetric_cluster_slice::<Axis, Output>(...)` | Select one local `Axis` coordinate for each cluster | Remove `Axis` from `Element` | Immediate sub-context parallel copy |
| `tensor.dram_chip_shuffle(dma, sources)` | Select one source chip for each target DRAM chip | None | Immediate DRAM DMA |

In this table, `source` may be a tensor or a view.
An SRAM view may contain an `Element` tile, while `Chip` and `Cluster` tiles are not supported as redistribution inputs.
The four SRAM methods return a deferred redistribution plan, so they can be chained before one terminal call.
`to_dm` materializes that plan into a fresh destination tensor, while `to_dm_view` writes the same logical result into an existing destination view such as a tile.
Axis permutation comes from the destination mapping and is independent of which terminal is used.
The result mapping describes the destination layout, but does not record which source placement or slice coordinate supplied each value.
Read the redistribution stages and their arrays to determine those value semantics.
The compiler derives synchronization from the completed plan: a source chip change inserts `ChipSync`, a source cluster change inserts `ClusterSync`, and a plan containing both inserts both.
A plan that only slices local data inserts neither synchronization.

### Tensor DMA Semantics

The examples below use four chips, two clusters, 256 slices, and a local `[B, C, D]` element shape:

```rust
# extern crate furiosa_opt_std;
# use furiosa_opt_std::prelude::*;
axes![ChipAxis = 4, ClusterAxis = 2, B = 4, C = 8, D = 8];
```

In the tables, `in[p, k, b, c, d]` denotes the input value on source chip `p`, source cluster `k`, at local `Element` coordinate `[b, c, d]`.
The result is named `out`, and all rows refer to the same live slice.

#### Chip Shuffle

`chip_shuffle(sources)` routes each target chip from the source chip at the same position in `sources`.
The pattern below means that target chips 0, 1, 2, and 3 read source chips 1, 2, 3, and 0 respectively.
It changes which chip supplies each value without changing the tensor shape.

For either target cluster `k` and every local coordinate `[b, c, d]`:

| Target chip | Target cluster | Output element | Source chip | Source cluster | Source element | Output value |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | `k` | `[b, c, d]` | 1 | `k` | `[b, c, d]` | `out[0, k, b, c, d] = in[1, k, b, c, d]` |
| 1 | `k` | `[b, c, d]` | 2 | `k` | `[b, c, d]` | `out[1, k, b, c, d] = in[2, k, b, c, d]` |
| 2 | `k` | `[b, c, d]` | 3 | `k` | `[b, c, d]` | `out[2, k, b, c, d] = in[3, k, b, c, d]` |
| 3 | `k` | `[b, c, d]` | 0 | `k` | `[b, c, d]` | `out[3, k, b, c, d] = in[0, k, b, c, d]` |

```rust
# extern crate furiosa_opt_std;
# use furiosa_opt_std::prelude::*;
# axes![ChipAxis = 4, ClusterAxis = 2, B = 4, C = 8, D = 8];
fn chip_shuffle(
    device: &mut Device,
    dm: &DmTensor<i32, m![ChipAxis], m![ClusterAxis], m![1 # 256], m![B, C, D]>,
) -> DmTensor<i32, m![ChipAxis], m![ClusterAxis], m![1 # 256], m![B, C, D]> {
    dm.view().chip_shuffle([1, 2, 3, 0]).to_dm(&mut device.tdma)
}
```

#### DRAM Chip Shuffle

`DramTensor::dram_chip_shuffle` copies each target chip slot of the whole tensor from the source chip selected by `sources` and return a fresh `DramTensor` with the same `Chip` and `Element` mappings.
The source list follows `sources[target_chip] = source_chip` and must be a permutation of every position in `Chip`.
Inter-chip shuffles use the system-wide global chip IDs.

For every element coordinate `e`, the pattern `[1, 2, 3, 0]` has the following value semantics:
Here, `in[p, e]` is the input on source chip `p`, and `out[t, e]` is the result on target chip `t`.

| Target chip | Source chip | Output value |
| --- | --- | --- |
| 0 | 1 | `out[0, e] = in[1, e]` |
| 1 | 2 | `out[1, e] = in[2, e]` |
| 2 | 3 | `out[2, e] = in[3, e]` |
| 3 | 0 | `out[3, e] = in[0, e]` |

```rust
# extern crate furiosa_opt_std;
# use furiosa_opt_std::prelude::*;
axes![DramChip = 4, DramElement = 256];

fn dram_chip_shuffle(
    device: &mut Device,
    dram: &DramTensor<i32, m![DramChip], m![DramElement]>,
) -> DramTensor<i32, m![DramChip], m![DramElement]> {
    dram.dram_chip_shuffle(&mut device.tdma, &[1, 2, 3, 0])
}
```

The DMA argument may be either `tdma` or `pdma` because both engines support DRAM-to-DRAM transfers.

#### Cluster Swap

`cluster_swap()` exchanges source clusters 0 and 1 within every chip.
It changes which cluster supplies each value without changing the tensor shape.

For every target chip `p` and local coordinate `[b, c, d]`:

| Target chip | Target cluster | Output element | Source chip | Source cluster | Source element | Output value |
| --- | --- | --- | --- | --- | --- | --- |
| `p` | 0 | `[b, c, d]` | `p` | 1 | `[b, c, d]` | `out[p, 0, b, c, d] = in[p, 1, b, c, d]` |
| `p` | 1 | `[b, c, d]` | `p` | 0 | `[b, c, d]` | `out[p, 1, b, c, d] = in[p, 0, b, c, d]` |

```rust
# extern crate furiosa_opt_std;
# use furiosa_opt_std::prelude::*;
# axes![ChipAxis = 4, ClusterAxis = 2, B = 4, C = 8, D = 8];
fn cluster_swap(
    device: &mut Device,
    dm: &DmTensor<i32, m![ChipAxis], m![ClusterAxis], m![1 # 256], m![B, C, D]>,
) -> DmTensor<i32, m![ChipAxis], m![ClusterAxis], m![1 # 256], m![B, C, D]> {
    dm.view().cluster_swap().to_dm(&mut device.tdma)
}
```

#### Chip Slice

`chip_slice::<Axis, Output>(indices)` selects one live `Axis` position for each target chip and declares the remaining `Element` mapping as `Output`.
With `[0, 1, 2, 3]`, target chip `t` keeps position `t` of `B`, and the result removes `B` from `Element`.

For either target cluster `k` and every result coordinate `[c, d]`:

| Target chip | Target cluster | Output element | Source chip | Source cluster | Source element | Output value |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | `k` | `[c, d]` | 0 | `k` | `[0, c, d]` | `out[0, k, c, d] = in[0, k, 0, c, d]` |
| 1 | `k` | `[c, d]` | 1 | `k` | `[1, c, d]` | `out[1, k, c, d] = in[1, k, 1, c, d]` |
| 2 | `k` | `[c, d]` | 2 | `k` | `[2, c, d]` | `out[2, k, c, d] = in[2, k, 2, c, d]` |
| 3 | `k` | `[c, d]` | 3 | `k` | `[3, c, d]` | `out[3, k, c, d] = in[3, k, 3, c, d]` |

```rust
# extern crate furiosa_opt_std;
# use furiosa_opt_std::prelude::*;
# axes![ChipAxis = 4, ClusterAxis = 2, B = 4, C = 8, D = 8];
fn chip_slice(
    device: &mut Device,
    dm: &DmTensor<i32, m![ChipAxis], m![ClusterAxis], m![1 # 256], m![B, C, D]>,
) -> DmTensor<i32, m![ChipAxis], m![ClusterAxis], m![1 # 256], m![C, D]> {
    dm.view().chip_slice::<m![B], m![C, D]>([0, 1, 2, 3])
        .to_dm(&mut device.tdma)
}
```

#### Cluster Slice

`cluster_slice::<Axis, Output>(indices)` selects one live `Axis` position for each target cluster and declares the remaining `Element` mapping as `Output`.
With `[1, 0]`, target clusters 0 and 1 keep positions 1 and 0 of `B` respectively, and the result removes `B` from `Element`.

For every target chip `p` and result coordinate `[c, d]`:

| Target chip | Target cluster | Output element | Source chip | Source cluster | Source element | Output value |
| --- | --- | --- | --- | --- | --- | --- |
| `p` | 0 | `[c, d]` | `p` | 0 | `[1, c, d]` | `out[p, 0, c, d] = in[p, 0, 1, c, d]` |
| `p` | 1 | `[c, d]` | `p` | 1 | `[0, c, d]` | `out[p, 1, c, d] = in[p, 1, 0, c, d]` |

```rust
# extern crate furiosa_opt_std;
# use furiosa_opt_std::prelude::*;
# axes![ChipAxis = 4, ClusterAxis = 2, B = 4, C = 8, D = 8];
fn cluster_slice(
    device: &mut Device,
    dm: &DmTensor<i32, m![ChipAxis], m![ClusterAxis], m![1 # 256], m![B, C, D]>,
) -> DmTensor<i32, m![ChipAxis], m![ClusterAxis], m![1 # 256], m![C, D]> {
    dm.view().cluster_slice::<m![B], m![C, D]>([1, 0])
        .to_dm(&mut device.tdma)
}
```

#### Combining Stages

Redistribution stages follow their physical order: an optional chip shuffle, an optional cluster swap, zero or more chip slices, and then zero or more cluster slices.
Both terminals combine the completed plan into one DMA operation.
`to_dm` creates a fresh destination tensor, while `to_dm_view` writes into the supplied destination view.
Calling a slice method more than once removes multiple axes in that same DMA.

The fused example below produces the following placement and element-coordinate mapping for every remaining `d`:

| Target chip | Target cluster | Output element | Source chip | Source cluster | Source element | Output value |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | `[d]` | 1 | 1 | `[0, 3, d]` | `out[0, 0, d] = in[1, 1, 0, 3, d]` |
| 0 | 1 | `[d]` | 1 | 0 | `[0, 7, d]` | `out[0, 1, d] = in[1, 0, 0, 7, d]` |
| 1 | 0 | `[d]` | 2 | 1 | `[1, 3, d]` | `out[1, 0, d] = in[2, 1, 1, 3, d]` |
| 1 | 1 | `[d]` | 2 | 0 | `[1, 7, d]` | `out[1, 1, d] = in[2, 0, 1, 7, d]` |
| 2 | 0 | `[d]` | 3 | 1 | `[2, 3, d]` | `out[2, 0, d] = in[3, 1, 2, 3, d]` |
| 2 | 1 | `[d]` | 3 | 0 | `[2, 7, d]` | `out[2, 1, d] = in[3, 0, 2, 7, d]` |
| 3 | 0 | `[d]` | 0 | 1 | `[3, 3, d]` | `out[3, 0, d] = in[0, 1, 3, 3, d]` |
| 3 | 1 | `[d]` | 0 | 0 | `[3, 7, d]` | `out[3, 1, d] = in[0, 0, 3, 7, d]` |

```rust
# extern crate furiosa_opt_std;
# use furiosa_opt_std::prelude::*;
# axes![ChipAxis = 4, ClusterAxis = 2, B = 4, C = 8, D = 8];
fn fused_redistribution(
    device: &mut Device,
    dm: &DmTensor<i32, m![ChipAxis], m![ClusterAxis], m![1 # 256], m![B, C, D]>,
) -> DmTensor<i32, m![ChipAxis], m![ClusterAxis], m![1 # 256], m![D]> {
    dm.view()
        .chip_shuffle([1, 2, 3, 0])
        .cluster_swap()
        .chip_slice::<m![B], m![C, D]>([0, 1, 2, 3])
        .cluster_slice::<m![C], m![D]>([3, 7])
        .to_dm(&mut device.tdma)
}
```

### Sub-Context Chip and Cluster Slice

`asymmetric_chip_slice` and `asymmetric_cluster_slice` operate directly on `DmTensor` through the sub-context:

```rust
# extern crate furiosa_opt_std;
# use furiosa_opt_std::prelude::*;
# axes![ChipAxis = 4, ClusterAxis = 2, B = 4, C = 8, D = 8];

fn sub_context_chip_slice(
    device: &mut Device,
    dm: &DmTensor<i32, m![ChipAxis], m![ClusterAxis], m![1 # 256], m![B, C, D]>,
) -> DmTensor<i32, m![ChipAxis], m![ClusterAxis], m![1 # 256], m![C, D]> {
    dm.asymmetric_chip_slice::<m![B], m![C, D]>(&mut device.sub, &[3, 0, 1, 2])
}

fn sub_context_cluster_slice(
    device: &mut Device,
    dm: &DmTensor<i32, m![ChipAxis], m![ClusterAxis], m![1 # 256], m![B, C, D]>,
) -> DmTensor<i32, m![ChipAxis], m![ClusterAxis], m![1 # 256], m![C, D]> {
    dm.asymmetric_cluster_slice::<m![B], m![C, D]>(&mut device.sub, &[1, 0])
}
```

Each operation selects one axis through parallel copy without moving data along the `Chip` or `Cluster` dimensions.

### Redistribution Constraints

`cluster_swap()` requires exactly two clusters.
The source chip list must be a permutation, and every live target must read a live source chip or cluster index.
Slice arrays must have one live index per target chip or cluster.
A fused plan must select one source chip per destination chip and one source cluster per destination cluster, matching the available synchronization protocols.
`chip_slice::<m![B, C]>` treats `m![B, C]` as one contiguous mapping with one linear index.
To slice separately located axes, chain one method call per axis.

### Performance

SRAM redistribution follows the DMA [alignment and packet constraints](#constraints).
As a rule of thumb, choose an `Element` mapping with aligned DM writes and long contiguous runs so the compiler can form efficient packets.
Use a sub-context slice for one local axis, or use the `DmTensorView` chain when a slice must be fused with a shuffle or when several axes must be sliced in one DMA.

## Gather and Scatter

Gather reads DRAM values at positions named by an index list; scatter writes DRAM values at those positions.
In the examples below, `I` is the indexed axis, `D` is the domain the index is defined over, and `P` is the payload.
The lowercase `d` and `p` are positions on `D` and `P`; `position[d]` is a position on `I`.

Each row lists the operands in the order the chain takes them, starting at the DRAM tensor the index addresses.

| Operation | Operands | Meaning |
| --- | --- | --- |
| Gather | table `[I,P]`, index `[D]`, result `[D,P]` | `result[d, p] = table[position[d], p]`, `position[d]` in `0..I::SIZE` |
| Scatter | destination `[I,P]`, index `[D]`, updates `[D,P]` | `destination[position[d], p] = updates[d, p]`, `position[d]` in `0..I::SIZE` |

`by_spm_positions` takes that position directly from an SPM index.
`by_dram_byte_offsets` takes a DRAM index whose value is the position multiplied by the byte stride of `I`.
`by_spm_byte_offsets` takes the same value from an SPM index.
That offset is relative to the table or destination DRAM view's base, and must be a whole multiple of the stride.
For `[I,P]` with `bf16` elements and `P = 128`, the stride is 256 bytes, so position 3 is byte offset 768.
The DM operand is a gather's result or a scatter's updates.
A DM PE is a PE whose slices hold the DM operand.
An index PE is a PE whose scratchpad holds entries of an SPM index.
Each DM PE's DMA reads its share of the index.
The share is the entries for the DM operand on that PE's slices.
Each share must sit whole on one index PE of the same cluster.
Take `D = 512` and the DM operand on `Slice = m![D / 2]`.
A cluster's 256 slices sit on 4 PEs, 64 slices each, so each DM PE's share is 128 entries:

| DM PE | Slices | Share |
| --- | --- | --- |
| 0 | 0..64 | `D` in 0..128 |
| 1 | 64..128 | `D` in 128..256 |
| 2 | 128..192 | `D` in 256..384 |
| 3 | 192..256 | `D` in 384..512 |

Each cell below names the index PE that holds the share of the column's DM PE:

| `IdxPe` | `IdxElement` | DM PE 0 | DM PE 1 | DM PE 2 | DM PE 3 | Result |
| --- | --- | --- | --- | --- | --- | --- |
| `m![1 # 4]` | `m![D]` | index PE 0 | index PE 0 | index PE 0 | index PE 0 | passes |
| `m![D / 128]` | `m![D % 128]` | index PE 0 | index PE 1 | index PE 2 | index PE 3 | passes |
| `m![D / 256 # 4]` | `m![D % 256]` | index PE 0 | index PE 0 | index PE 1 | index PE 1 | passes |
| `m![D % 4]` | `m![D / 4]` | index PEs 0-3 | index PEs 0-3 | index PEs 0-3 | index PEs 0-3 | refused |

Each cluster the DM operand sits on needs its list in that cluster.
A broadcast cluster gives every cluster the list.

An index is a map `position: D -> I`, and the type parameters name its parts.
The domain is what it is defined over, `IndexedAxis` is where its values land, and `Payload` rides along a position it does not touch.

On a gather, `IndexedAxis` names `I` in the table and `Payload` names `P`; `D` is the index's own mapping, so nothing declares it.
On a scatter, the same two are declared on the destination, where `IndexedAxis` names `I`; `Domain` is the index's own mapping there too.
Both chains start at the tensor the index addresses, so the index has its unit before any value is supplied: a gather reads the table, a scatter writes the destination.

| Operation | Index source | API chain |
| --- | --- | --- |
| Gather | DRAM byte offsets | `gather::<IndexedAxis, Payload>().by_dram_byte_offsets::<Domain>(...).to_dm(...)` |
| Gather | SPM byte offsets | `gather::<IndexedAxis, Payload>().by_spm_byte_offsets::<Domain>(...).to_dm(...)` |
| Gather | SPM positions | `gather::<IndexedAxis, Payload>().by_spm_positions::<Domain>(...).to_dm(...)` |
| Scatter | DRAM byte offsets | `scatter::<IndexedAxis, Payload>().by_dram_byte_offsets::<Domain>(...).from_dm(...)` |
| Scatter | SPM byte offsets | `scatter::<IndexedAxis, Payload>().by_spm_byte_offsets::<Domain>(...).from_dm(...)` |
| Scatter | SPM positions | `scatter::<IndexedAxis, Payload>().by_spm_positions::<Domain>(...).from_dm(...)` |

The following calls cover both operations with both index sources.

```rust
# extern crate furiosa_opt_std;
# extern crate tokio;
# use furiosa_opt_std::prelude::*;
axes![I = 612, D = 512, P = 128, F = 2, CL = 2];

fn gather_minimal(
    device: &mut Device,
    table: &DramTensor<bf16, m![1], m![I, P]>,
    index: &DramTensor<i32, m![1], m![D]>,
) -> DmTensor<bf16, m![1], m![1 # 2], m![D / 2], m![D % 2, P]> {
    table
        .gather::<m![I], m![P]>()
        .by_dram_byte_offsets::<m![D]>(index.view())
        .to_dm(&mut device.tdma)
}

fn scatter_minimal(
    device: &mut Device,
    updates: &DramTensor<bf16, m![1], m![D, P]>,
    index: &DramTensor<i32, m![1], m![D]>,
    destination: &mut DramTensor<bf16, m![1], m![I, P]>,
) {
    let updates_dm: DmTensor<bf16, m![1], m![1 # 2], m![D / 2], m![D % 2, P]> =
        updates.to_dm(&mut device.tdma);

    destination
        .scatter::<m![I], m![P]>()
        .by_dram_byte_offsets::<m![D]>(index.view())
        .from_dm(&mut device.tdma, updates_dm);
}

fn gather_spm(
    device: &mut Device,
    table: &DramTensor<bf16, m![1], m![I, P]>,
    index: &DramTensor<i32, m![1], m![CL, D]>,
) -> DmTensor<bf16, m![1], m![CL], m![D / 2], m![D % 2, P]> {
    let index_dm: DmTensor<i32, m![1], m![CL], m![D / 2], m![D % 2]> =
        index.to_dm(&mut device.tdma);
    let index_spm: SpmTensor<i32, m![1], m![CL], m![1 # 4], m![D]> =
        index_dm.to_spm(&mut device.tdma);

    table
        .gather::<m![I], m![P]>()
        .by_spm_positions::<m![CL, D]>(&index_spm)
        .to_dm(&mut device.tdma)
}

fn scatter_spm(
    device: &mut Device,
    updates: &DramTensor<bf16, m![1], m![D, P]>,
    index: &DramTensor<i32, m![1], m![D]>,
    destination: &mut DramTensor<bf16, m![1], m![I, P]>,
) {
    let updates_dm: DmTensor<bf16, m![1], m![1 # 2], m![D / 2], m![D % 2, P]> =
        updates.to_dm(&mut device.tdma);
    let index_dm: DmTensor<i32, m![1], m![1 # 2], m![1 # 256], m![D]> =
        index.to_dm(&mut device.tdma);
    let index_spm: SpmTensor<i32, m![1], m![1 # 2], m![1 # 4], m![D]> =
        index_dm.to_spm(&mut device.tdma);

    destination
        .scatter::<m![I], m![P]>()
        .by_spm_positions::<m![D]>(&index_spm)
        .from_dm(&mut device.tdma, updates_dm);
}

fn scatter_consecutive_axes(
    device: &mut Device,
    updates: &DramTensor<bf16, m![1], m![D, P]>,
    index: &DramTensor<i32, m![1], m![D]>,
    destination: &mut DramTensor<bf16, m![1], m![I, F, P]>,
) {
    let updates_dm: DmTensor<bf16, m![1], m![1 # 2], m![D / 2], m![D % 2, P]> =
        updates.to_dm(&mut device.tdma);

    destination
        .scatter::<m![I, F], m![P]>()
        .by_dram_byte_offsets::<m![D]>(index.view())
        .from_dm(&mut device.tdma, updates_dm);
}
/// The updates carry `D` in two pieces with `F` between them, so the domain `m![D]` is two runs of
/// the updates and the payload `m![F, P]` is the other two.
fn scatter_split_domain(
    device: &mut Device,
    updates: &DramTensor<bf16, m![1], m![D, F, P]>,
    index: &DramTensor<i32, m![1], m![D]>,
    destination: &mut DramTensor<bf16, m![1], m![I, F, P]>,
) {
    let updates_dm: DmTensor<bf16, m![1], m![1 # 2], m![D / 2], m![F, D % 2, P]> =
        updates.to_dm(&mut device.tdma);

    destination
        .scatter::<m![I], m![F, P]>()
        .by_dram_byte_offsets::<m![D]>(index.view())
        .from_dm(&mut device.tdma, updates_dm);
}

#
# #[tokio::main]
# async fn main() -> Result<(), Error> {
#     let mut device = Device::new(Topology { chips: 1, pes: 8 })?;
#     let table = DramTensor::<bf16, m![1], m![I, P]>::new();
#     let updates = DramTensor::<bf16, m![1], m![D, P]>::new();
#     let index = HostTensor::<i32, m![D]>::zero().to_dram(&mut device.pdma).await?;
#     let placed_index = HostTensor::<i32, m![CL, D]>::zero().to_dram(&mut device.pdma).await?;
#     let mut destination = DramTensor::<bf16, m![1], m![I, P]>::new();
#     let mut destination_group = DramTensor::<bf16, m![1], m![I, F, P]>::new();
#     gather_minimal(&mut device, &table, &index);
#     scatter_minimal(&mut device, &updates, &index, &mut destination);
#     gather_spm(&mut device, &table, &placed_index);
#     scatter_spm(&mut device, &updates, &index, &mut destination);
#     scatter_consecutive_axes(&mut device, &updates, &index, &mut destination_group);
#     let split_updates = DramTensor::<bf16, m![1], m![D, F, P]>::new();
#     scatter_split_domain(&mut device, &split_updates, &index, &mut destination_group);
#     Ok(())
# }
```

### Mapping requirements

One rule separates the three.
`IndexedAxis` has to be one consecutive region; `Domain` and `Payload` do not, and the two may be interleaved with each other.

`IndexedAxis` names one consecutive region.
The region may be several declared axes: `m![I]` in the gather example, `m![I, F]` in the scatter.
Removing the region leaves `Payload`, padding included.
An index value for `m![I, F]` runs over `0..(I::SIZE * F::SIZE)`.
One step spans one payload.
This one is a hardware rule: a descriptor advances the indexed axis by a single stride, so a region it holds in pieces has no stride to advance by.

`Domain` and `Payload` carry no such rule.
The sequencer places them in the tensor the values come from or go to.
Either may be several runs with the other between them, and either may reach across that tensor's `Cluster`, `Slice` and `Element`.

Neither list may have padding: every domain position holds a value.

#### A gather's domain, from a DRAM index

The index is a `DramTensorView<i32, Chip, Domain>`, a tile of an index tensor included, which has no `Cluster` or `Slice`.
Its element mapping is the domain.
`by_dram_byte_offsets` infers `Domain` from the index and also accepts it as an annotation.
The annotation names the index's own type, so it must be spelled the way the index is.

#### A gather's domain, from an SPM index

The index is `SpmTensor<i32, Chip, IdxCluster, IdxPe, IdxElement>`.
`IdxCluster` contributes its named axes, in front.
`IdxPe` contributes its live PEs next, for byte offsets only.
`IdxElement` contributes the list one PE holds.
Positions never take `IdxPe`, because the core scales them on PE 0, spelled `m![1 # 4]`.

No single type carries the result.
`by_spm_positions::<Domain>` declares it, and the declaration is checked.

`gather_spm` above reads `SpmTensor<i32, m![1], m![CL], m![1 # 4], m![D]>`.
`IdxCluster = m![CL]` contributes `CL`, `IdxPe = m![1 # 4]` contributes nothing, and `IdxElement = m![D]` contributes the list, so the domain is `m![CL, D]`.
`IdxCluster = m![2]` or `m![1 # 2]` names no axis, so the domain is `m![D]`.
`m![2]` holds the list in every cluster.
`m![1 # 2]` holds it in cluster 0 alone, so the DM operand must sit on cluster 0 alone too.

The same domain can come from a different placement.
`SpmTensor<i32, m![1], m![2], m![1 # 4], m![CL, D]>` broadcasts one list to every cluster and carries `CL` in its element mapping instead, and `by_spm_positions::<m![CL, D]>` is still what names it.
The two differ in where the list sits, not in what the entries key.

#### What a gather's DM output must hold

The payload comes off the table's `Element` alone, since a DRAM tensor has no `Slice`.
The `to_dm` output is then checked over `Cluster`, `Slice` and `Element` together.
The output only has to hold that payload once per domain position, and may split and reorder both.
The example output splits `D` across `Slice = m![D / 2]` and `Element = m![D % 2, P]`.

#### What a scatter's DM updates must hold

The updates hold the same place a gather's output does, under the same rule.
`Payload` is declared, and the updates are checked over `Cluster`, `Slice` and `Element` together.
They only have to hold that payload once per domain position, and may split and reorder both.

`scatter_split_domain` above holds its updates as `DmTensor<bf16, m![1], m![1 # 2], m![D / 2], m![F, D % 2, P]>`.
Its `Slice` is `m![D / 2]` and its `Element` is `m![F, D % 2, P]`, so the domain `m![D]` is the first and third runs while the payload `m![F, P]` is the second and fourth.
A domain may also reach into the DM tensor's `Cluster`.
`DmTensor<bf16, m![1], m![CL], m![D / 2], m![D % 2, P]>` carries the domain `m![CL, D]` across all three placement mappings, one index list per cluster.

### Sparse gather

A byte-offset gather can call `sparse_prefix(valid_length)` to execute a runtime prefix of its index list.
The prefix counts positions in `Domain`, the index tensor's own mapping.
If `Domain` has several axes, they are flattened in the original index mapping order into one list whose entries `valid_length` counts.
`IndexedAxis` names the table region addressed by each index value; `valid_length` does not restrict the positions those values may address.
The index list's full length is its capacity.
The runtime `i32` length is clamped to `0..=capacity`; call the clamped length `requested`.

The device stops at a coarser boundary than `requested`, so it executes at least that many positions and often more.
How much more depends on the skip unit lowering finds for the placement, which the kernel cannot predict; compiling the kernel is what tells you.

Two rules follow, and neither needs that number.
Every position in the index list must hold a valid byte offset, `requested` or not, because the device may read any of them.
Results are defined up to `requested`; past it they are unspecified until the executed length, and zero after that.
A `requested` of zero executes nothing and reads no index.

Here `IndexedAxis` is `m![I]` and `Domain` is `m![D]`: the host requests the first five index entries along `D`, each carrying the full payload `m![P]`, but initializes all 512 index positions.
Zero is a valid byte offset when the table has a first row.

```rust
# extern crate furiosa_opt_std;
# extern crate tokio;
# use furiosa_opt_std::prelude::*;
# axes![I = 612, D = 512, P = 128];
async fn gather_first_five(
    device: &mut Device,
    table: &DramTensor<bf16, m![1], m![I, P]>,
    index: &DramTensor<i32, m![1], m![D]>,
) -> Result<DmTensor<bf16, m![1], m![1 # 2], m![D / 2], m![D % 2, P]>, Error> {
    let valid_length = DramScalar::<i32>::from_host(5, &mut device.pdma).await?;
    let valid_length = valid_length.to_spm(&mut device.tdma);
    Ok(table
        .gather::<m![I], m![P]>()
        .by_dram_byte_offsets::<m![D]>(index.view())
        .sparse_prefix(valid_length)
        .to_dm(&mut device.tdma))
}
#
# #[tokio::main]
# async fn main() -> Result<(), Error> {
#     let mut device = Device::new(Topology { chips: 1, pes: 8 })?;
#     let table = DramTensor::<bf16, m![1], m![I, P]>::new();
#     let index = HostTensor::<i32, m![D]>::zero().to_dram(&mut device.pdma).await?;
#     gather_first_five(&mut device, &table, &index).await?;
#     Ok(())
# }
```

The device shortens the index list along one axis of the placement, so the `to_dm` placement decides how coarse the stepping is.
The runtime length steps over the outermost of the consecutive axes the index list occupies.
The axes below the stepped one ride along whole, and their size is the skip unit.

A digit in `Slice` does not keep its size, though.
DMA compilation cuts a slice axis into DMN units, which splits the index list across descriptors and coarsens the unit.

Take `A = 512` split into the digits `A / 2` and `A % 2`, over a `QP` by `QD` payload.
`A / 2` is the outer digit, so it is the stepped axis in either placement, and the rule leaves `512 / 256 = 2` below it.
On the default one-chip 8PE configuration:

| `Slice` | `Element` | By the rule | Compiled |
| --- | --- | ---: | ---: |
| `m![A % 2]` | `m![A / 2, QP, QD]` | 2 | 2 |
| `m![A / 2]` | `m![A % 2, QP, QD]` | 2 | 64 |

Only the placement that puts `A / 2` in `Slice` pays the cut, because only there does the stepped axis get split.

The compiled unit is not reported today.
A build that succeeds does not say which unit it got, and the tooling to surface it is still to come.

## PCIe DMA

PCIe DMA (`Device::pdma`) moves tensors between host system memory and device DRAM.
It is a separate physical engine from the on-chip Tensor DMA.
PCIe DMA handles only host ↔ DRAM, while Tensor DMA handles all on-chip transfers.

The kernel writer calls `.to_dram()` on a `HostTensor` (host → device) or `.to_host()` on a `DramTensor` (device → host).
Both are async operations.

```rust,ignore
# extern crate furiosa_opt_std;
# use furiosa_opt_std::prelude::*;
# use rand::{rngs::SmallRng, SeedableRng};
axes![A = 8, B = 512];

async fn upload_and_download(device: &mut Device) -> Result<(), Error> {
    let mut rng = SmallRng::seed_from_u64(0);
    let host: HostTensor<i8, m![A, B]> = HostTensor::rand(&mut rng);

    // Host → DRAM (allocator-assigned address)
    let dram: DramTensor<i8, m![A], m![B]> = host.to_dram(&mut device.pdma).await?;

    // DRAM → host (back to system memory)
    let _round_tripped: HostTensor<i8, m![A, B]> = dram.to_host(&mut device.pdma).await?;

    Ok(())
}
```

`HostTensor` carries only an `Element` mapping (host memory has no chip/cluster/slice partitioning), while the destination `DramTensor` adds the `Chip` axis to distribute across chips.
The destination element layout in DRAM may differ from the host layout, since `to_dram` accepts new `Chip` and `Element` type parameters.

PCIe DMA bandwidth is 30 B/cycle, an order of magnitude slower than on-chip Tensor DMA (256 B/cycle).
Algorithms should minimize host ↔ device traffic, uploading data once and reusing it across many on-chip operations.
