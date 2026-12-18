# Spatial and Temporal Dimensions

`HostTensor<D, E>` uses a single mapping to fully capture its physical representation.
Device tensors split their mapping across multiple dedicated dimensions:

- **Spatial dimensions**: `Chip`, `Cluster`, and `Slice` distribute data across the hardware hierarchy.
  `SpmTensor` uses `Pe` instead of `Slice` for scratchpad placement.
  In stream tensors, `Packet` additionally sizes parallel delivery within each temporal iteration.
- **Temporal dimension**: `Time` sequences the delivery iterations in stream tensors.

## Spatial Dimensions

Each spatial level in the hardware hierarchy gets its own type parameter in the tensor type, enabling spatial parallelism.
All units at each level are assumed to share the same mapping.

The notation below names physical dimensions but is not a public type or constructor.
The storage modules document the public tensor APIs and views.

```rust,ignore
# extern crate furiosa_opt_std;
# use furiosa_opt_std::prelude::*;
# use std::marker::PhantomData;
// Assumed throughout this page.
axes![A = 8, B = 512];

// DRAM tensors
struct DramTensor<D: Scalar, Chip: M, Element: M> {
    /* ... */
    # _marker: PhantomData<(D, Chip, Element)>,
}

// SRAM tensors
// DM (Data Memory), TRF (Tensor Register File), and VRF (Vector Register File)
struct DmTensor<D: Scalar, Chip: M, Cluster: M, Slice: M, Element: M> {
    /* ... */
    # _marker: PhantomData<(D, Chip, Cluster, Slice, Element)>,
}
struct TrfTensor<D: Scalar, Chip: M, Cluster: M, Slice: M, Lane: M, Element: M> {
    /* ... */
    # _marker: PhantomData<(D, Chip, Cluster, Slice, Lane, Element)>,
}
struct VrfTensor<D: Scalar, Chip: M, Cluster: M, Slice: M, Element: M> {
    /* ... */
    # _marker: PhantomData<(D, Chip, Cluster, Slice, Element)>,
}
struct SpmTensor<D: Scalar, Chip: M, Cluster: M, Pe: M, Element: M> {
    /* ... */
    # _marker: PhantomData<(D, Chip, Cluster, Pe, Element)>,
}
```

DRAM tensors distribute data across chips for spatial parallelism: each chip processes its own portion of the data simultaneously.
For example, `DramTensor<bf16, m![A], m![B]>` distributes `8 × 512 = 4096` elements across 8 chips with 512 elements per chip.
The `i`-th chip's `j`-th element stores tensor index `i![A: i, B: j]`.

SRAM tensor types add `Cluster` and `Slice` dimensions for finer-grained parallelism.
`SpmTensor` uses `Pe` for fused-PE placement of scratchpad data: `m![4]` replicates the payload over every PE, `m![1 # 4]` keeps it in PE 0, and `m![X % 4]` partitions it over the four.
`by_spm_positions` requires an SPM index kept entirely on PE 0, spelled `Pe = m![1 # 4]` on a four-PE cluster; see [Gather and Scatter](../moving-tensors/dma-engine.md#gather-and-scatter).

`SpmScalar<D, Chip, Cluster>` stores one value of type `D` on PE 0 in each active cluster on each chip.
Its physical representation corresponds to `SpmTensor<D, Chip, Cluster, m![1 # 4], m![1]>` on a four-PE cluster.
A plain scalar of type `D` has one value shared by all chips and clusters, whereas an `SpmScalar` can hold a different value in each chip's clusters.
[`Device::per_cluster`](../computing-tensors/per-cluster.md) projects an `SpmScalar` argument to the value for the current chip and cluster and preserves the value of a captured plain scalar.

`TrfTensor` additionally has a `Lane` dimension that distributes TRF data across the 8 lanes per slice.
See [Contraction Engine](../computing-tensors/contraction-engine/index.md) for details.

DRAM tensors carry concrete addresses.
DM, SPM, TRF, and VRF tensors may receive addresses from the backend.
Host tensors remain host-side values.
Mapping parameters determine physical representation; storage owns addresses separately.

### Constraints

- **`Chip`, `Cluster`, `Slice`, and `Pe` size**: they must exactly match the hardware counts:

  | Unit      | Count            | Constraint                  | Padding Example        |
  |-----------|------------------|-----------------------------|------------------------|
  | `Chip`    | System-dependent | `Chip::SIZE == NUM_CHIPS`   | `m![1 # NUM_CHIPS]`    |
  | `Cluster` | 2 / Chip         | `Cluster::SIZE == 2`        | `m![1 # 2]`            |
  | `Slice`   | 256 / Cluster    | `Slice::SIZE == 256`        | `m![X / N # 256]`      |
  | `Pe`      | 4 / Cluster      | `Pe::SIZE == 4`             | `m![1 # 4]`            |

  One PE owns 64 slices, so a DM ↔ SPM transfer additionally requires `Pe::SIZE == Slice::SIZE / 64`: both sides then name the same slices.

  Any dimension can be padded with `#` when the kernel uses fewer units than the hardware provides.
  For example, `type Cluster = m![1 # 2]` uses 1 active cluster and 1 padding-only cluster, satisfying the hardware's 2-cluster-per-chip requirement.

  > [!NOTE]
  > The runtime operates at chip granularity (`#[device(chip = N)]`), so partial chip or cluster usage is not yet supported.
  > This may be relaxed in future releases.

- **`Element` size**: `Element::SIZE * size_of::<D>()` must not exceed the per-unit SRAM capacity, which varies by tensor type:

  | Type        | Unit          | Constraint                                    |
  |-------------|---------------|-----------------------------------------------|
  | `DmTensor`  | 512KB / Slice | `Element::SIZE * size_of::<D>() <= 512KB`     |
  | `SpmTensor` | 4KB / PE      | `Element::SIZE * size_of::<D>() <= 4KB`       |
  | `TrfTensor` | 8KB / Lane     | `Lane::SIZE <= 8`, `Element::SIZE * size_of::<D>() <= 8KB` |
  | `VrfTensor` | 8KB / Slice   | `Element::SIZE * size_of::<D>() <= 8KB`      |

- **`Element` alignment**: Device storage APIs impose alignment constraints on addresses; consult the tier-specific constructor and backend checks rather than assuming one address rule for every tensor.

## Temporal Dimension

`TuTensor` represents tensor data flowing through the [Tensor Unit](../computing-tensors/index.md) as a stream.
It retains the same `Chip`, `Cluster`, and `Slice` dimensions as the SRAM types, and adds `Time` and `Packet` for streaming.
`Time` is the temporal dimension: it sequences the delivery iterations.
Unlike the spatial dimensions, `Time` has no hardware-imposed size limit and grows with the amount of data to process.
`Packet` is an additional spatial dimension that determines how many elements each slice receives per temporal iteration.
`TuTensor` also carries an execution context `T` and a stage marker `P: Position`.
`Position` is a marker trait for the stream's current pipeline stage.
Each engine defines the Position markers for its output stages:

| Engine / entry | Position markers |
| --- | --- |
| Pipeline entry | `PositionBegin` |
| [Fetch Engine](../moving-tensors/fetch-engine.md) | `PositionFetch`, `PositionFetchChipLift`, `PositionFetchClusterLift`, `PositionFetchSliceLift` |
| [Fetch Adapter](../computing-tensors/fetch-adapter.md) | `PositionFetchMask`, `PositionFetchTableLookup`, `PositionFetchCast`, `PositionFetchZeroPointSub` |
| [Switch Engine](../computing-tensors/switch-engine.md) | `PositionSwitch` |
| [Collect Engine](../computing-tensors/collect-engine.md) | `PositionCollect` |
| [Contraction Engine](../computing-tensors/contraction-engine/index.md) | `PositionContraction` |
| [Vector Engine](../computing-tensors/vector-engine/index.md) | `PositionVectorCast`, `PositionVectorFinal` |
| [Transpose Engine](../computing-tensors/transpose-engine.md) | `PositionTranspose` |
| [Commit Adapter](../computing-tensors/commit-adapter.md) | `PositionCommitTrim`, `PositionCommitCast`, `PositionCommitValidCountPack` |

```rust
# #![feature(adt_const_params)]
# extern crate furiosa_opt_std;
# use furiosa_opt_std::prelude::*;
axes![N = 4, C = 64, H = 32, W = 32];

type T<'l> = TuTensor<
    'l,
    { Tu::Main },
    PositionFetch,
    bf16,
    m![1],           // Chip: single chip
    m![1],           // Cluster: single cluster
    m![C / 2],       // Slice: distribute 64 channels across 32 slices
    m![N, H, W],     // Time: iterate over batch (N) and spatial (H, W) dimensions
    m![C % 2],       // Packet: 2 channels per cycle
>;
```

Type `T` streams a tensor with an aggregate shape of \\(\\{N=4, C=64, H=32, W=32\\}\\) across 32 slices (`Slice::SIZE = m![C / 2]::SIZE = 32`).
The `Time` dimension (`m![N, H, W]`) has size `4 * 32 * 32 = 4096`, which means there are 4,096 temporal iterations.
For each temporal iteration, the `Packet` dimension `m![C % 2]` delivers 2 channels to each slice.
Since 32 slices operate in parallel, each temporal iteration processes `32 * 2 = 64` channels total.

## NCHW Representation Trace

The NCHW example makes the representation changes traceable from a DRAM representation that distributes batches across four chips:

```rust
# extern crate furiosa_opt_std;
# use furiosa_opt_std::prelude::*;
# axes![N = 4, C = 64, H = 32, W = 32];
type Dram = DramTensor<bf16, m![N], m![C, H, W]>;
```

Move it to DM with one active chip and one element slice per pair of channels:

```rust
# extern crate furiosa_opt_std;
# use furiosa_opt_std::prelude::*;
# axes![N = 4, C = 64, H = 32, W = 32];
type Dm = DmTensor<bf16, m![1], m![1], m![C / 2], m![N, H, W, C % 2]>;
```

The stream type `T` above uses the same channel split, but places `N, H, W` in `Time` and the two channels of each slice in `Packet`.

Trace `Index (N=1, C=17, H=3, W=5)`:

- DRAM selects chip `1`; its element offset is `17 * 32 * 32 + 3 * 32 + 5 = 17,509`.
- DM selects slice `17 / 2 = 8`; the element mapping selects `N=1, H=3, W=5` and packet position `17 % 2 = 1`.
- The stream selects `Time = 1 * 32 * 32 + 3 * 32 + 5 = 1,125` and `Packet = 1` on slice `8`.

The value changes physical coordinates at each stage, but its `Index` remains `(1, 17, 3, 5)`.
This traces the mapping-to-representation path.
[Tensor Semantics](./tensor-semantics.md) defines what it means for a tensor to hold values.
