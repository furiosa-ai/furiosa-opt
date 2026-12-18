# Moving Tensors

Furiosa-opt kernels are Rust functions compiled for the Furiosa NPU.
This chapter explains how a kernel transfers tensor data between host memory, DRAM, DM, SPM, and the Tensor Unit.
The [Quick Start kernel design](../quick-start/kernel-design.md#pattern-specific-mapping-and-memory) introduces these tiers in a complete kernel.
Choose the source and destination in the movement table before reading the worked transfer.
The [Sequencer](./sequencer.md) describes the common loop model.
The engine pages document each concrete boundary.

## Choose a movement route

The movement table selects operations from the current value to its destination.
It gives the operation and context for each public boundary.

| Current value | Destination | Operation and context |
| --- | --- | --- |
| `HostTensor` | `DramTensor` | `HostTensor::to_dram` with `Device::pdma` (async); see [DMA Engine](./dma-engine.md) |
| `DramTensor` | `HostTensor` | `DramTensor::to_host` with `Device::pdma` (async); see [DMA Engine](./dma-engine.md) |
| `DramTensor` | `DmTensor` | `DramTensor::to_dm` with `Device::tdma`; see [DMA Engine](./dma-engine.md) |
| `DmTensor` | `DramTensor` | `DmTensor::to_dram` with `Device::tdma`; see [DMA Engine](./dma-engine.md) |
| `DramTensor` | `DramTensor` | `DramTensor::to_dram` with the DMA context required by the call; see [DMA Engine](./dma-engine.md) |
| `DmTensor` | `DmTensor` | `DmTensor::to_dm` with `Device::tdma`, or a fetch/commit round trip through the Tensor Unit; see [DMA Engine](./dma-engine.md) and [Commit Engine](./commit-engine.md) |
| `DmTensor` | `SpmTensor` | `DmTensor::to_spm` with `Device::tdma`; see [DMA Engine](./dma-engine.md) |
| `SpmTensor` | `DmTensor` | `SpmTensor::to_dm` with `Device::tdma`; see [DMA Engine](./dma-engine.md) |
| `DmTensorView` | Tensor Unit stream | `TuContext::begin`, then [`fetch`](./fetch-engine.md) |
| Tensor Unit stream | `DmTensor` | [`commit`](./commit-engine.md), or [`commit_view`](./commit-engine.md) for an existing mutable view |

## Copyable end-to-end transfer

This page defines movement boundaries, context ownership, and lifetime rules.
The worked transfer widens and reorders a DRAM tensor before returning it to DRAM.
The device function stages DRAM into DM, fetches a stream, casts and collects it, commits to DM, and transfers the result back to DRAM.
The host test awaits only host-to-DRAM and DRAM-to-host I/O and checks the reordered result.

Read and change the worked transfer in this order:

| Step | Declared choice |
| --- | --- |
| Input | `A = 4096`, `B = 8`, input element type `i8`, and input DRAM mapping `m![1], m![A, B]`. |
| DRAM→DM | The DM `Cluster` is `m![1 # 2]`, `Slice` is `m![A / 16]`, and `Element` is `m![A / 8 % 2, A % 8, B]`. |
| Fetch | `OutTime` is `m![A / 8 % 2]` and `OutPacket` is `m![A % 8, B]`. |
| Compute and Collect | The stream casts `i8` to `i32`, then Collect uses `m![A / 8 % 2, A % 8]` for `Time` and `m![B]` for `Packet`. |
| Commit→DM→DRAM | `commit_trim::<m![B]>()` writes the DM tensor in `m![A, B]`; `to_dram` then returns `DramTensor<i32, m![1], m![B, A]>` through DMA relayout. |

Change only these declared axes, mappings, or element types while preserving the alignment assertions in the source.
The host test awaits `to_dram` and `to_host` through `pdma`, then asserts the expected `B`-major result.

```rust,ignore
{{#include ../../../furiosa-opt-examples/src/fetch_commit.rs}}
```

```rust,ignore
{{#include ../../../furiosa-opt-examples/tests/fetch_commit_tests.rs}}
```

The included source is the complete example for the ordering and lifetime rules described below.
This chapter keeps that transfer as a readable DRAM↔DM and lifetime tutorial; the linked Tensor Unit I/O pattern owns the detailed packet and performance comparisons.

The type-level `Chip`, `Cluster`, `Slice`, `Time`, and `Element` mappings define each value's storage and stream behavior.
A DMA call creates a destination with the mapping supplied by its type parameters.
It does not mutate the source.
Fetch and commit are the hand-off points into and out of the Tensor Unit pipeline.

For a first pipeline, stage a DRAM input into DM, call `begin(...).fetch(...)`, run the compute stages, then commit the stream to DM and transfer the result back to DRAM.
The [Case Study: Tensor Unit I/O](./tensor-unit-io.md) shows this order with concrete mappings and source code.

## Keep transfers ordered

`Device::new(Topology { chips, pes })` opens the chips and is what a launch runs on, carrying independent `main` and `sub` Tensor Unit contexts plus `tdma` and `pdma` DMA contexts.
Pass the matching mutable context to each operation.
Rust borrows enforce that a Tensor Unit stream keeps its source view alive.
`begin` borrows a `DmTensorView`, and the stream lifetime cannot outlive that view.
Fetch consumes the `BeginTensor` and produces a stream.
Adapters such as [`fetch_cast`](../computing-tensors/fetch-adapter.md) and [`collect`](../computing-tensors/collect-engine.md) consume and return the next stage.
Commit consumes the final stream, or consumes it while writing to a supplied `DmTensorViewMut`.

Host transfers `to_dram` and `to_host` are async I/O and must be awaited.
Kernel-side `to_dm`, `to_dram`, fetch, and commit operations enqueue device commands on their selected contexts.
Keep source and destination handles alive until the enclosing kernel or backend submission has completed.
Use a mutable view only when the destination region is intentionally overwritten.
Do not read a destination before its producing transfer or commit has completed, and do not overlap writes to aliased views without an ordering edge.

## Engine boundaries

* **[Fetch](./fetch-engine.md)** reads DM with one per-slice sequencer and emits a packet stream for the Tensor Unit.
  Its output mapping chooses the stream `Time` and `Packet` axes.
  [Axis lifting](./fetch-engine.md#axis-lifting) can also move an axis from `Time` to `Chip`, `Cluster`, or `Slice` when the selected dimension contains a broadcast.
* **[Commit](./commit-engine.md)** writes a Tensor Unit stream to DM.
  Its `Element` mapping chooses the destination layout and can transpose stream axes during the write.
* **[DMA](./dma-engine.md)** pairs read and write sequencers for memory-to-memory movement.
  The supported public paths are DRAM to DRAM, DRAM to DM, DM to DRAM, DM to DM, and DM to SPM with SPM to DM.
  Indirect gather/scatter APIs name their index unit in the call that takes the index: `by_dram_byte_offsets` consumes DRAM-resident byte offsets and `by_spm_positions` consumes positions from an `SpmTensor<i32>`, on both operations.

The Tensor Unit pipeline is therefore:

```mermaid
flowchart LR
    H[Host] <-->|PCIe DMA| B[DRAM]
    B <-->|Tensor DMA| D[DM]
    D -->|begin + fetch| F[Tensor Unit stream]
    F -->|commit| D
    F --> A[Adapters / switch / collect]
    A --> C[Compute]
    C -->|commit| D
```

Collect can place a stream operand in the TRF or VRF register files for Contraction or Vector work.
Those compute boundaries are covered in [Computing Tensors](../computing-tensors/index.md).

## Tune movement

Every movement is a mathematical tensor move: the logical values are preserved while the destination mapping may change.
The compiler derives sequencer strides from both mappings.
Respect the engine constraints before tuning performance: DM `Cluster` must be 1 or 2, DM `Slice` must be 64, 128, or 256, and DMA packet tails must satisfy the element-size alignment checked by the API.
Fetch and commit also validate their mapping-specific sequencer rules.
Invalid mappings fail during compilation or command verification.

Prefer contiguous packet layouts and mappings that distribute traffic across clusters, slices, DM banks, and DRAM channels.
Small or strided packets increase the number of sequencer accesses.
Conflicting DM-bank patterns can starve DMA.
See [Memory Performance](./memory-performance.md) for the bank-starvation rule, DRAM interleaving, and packet-size trade-offs.

For a complete end-to-end movement pattern, see [Case Study: Tensor Unit I/O](./tensor-unit-io.md).
For indirect DRAM row movement, see [DMA gather and scatter](./dma-engine.md#gather-and-scatter).

## See also

The [furiosa-opt-std rustdoc](https://docs.rs/crate/furiosa-opt-std) documents the release API.
Use the engine pages above for operation-specific contracts and [Scheduling and Tuning](../scheduling/index.md) when a valid movement plan needs measured overlap or hazard diagnosis.
