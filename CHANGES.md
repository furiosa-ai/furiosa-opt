# Changelog

All notable changes to `furiosa-opt` are documented in this file.

The format is based on [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [v0.11.0]

### Fixed

- A Tensor Unit pass that transposes an `f32` stream and narrows it afterwards, as in
  `.transpose::<..>().commit_trim::<..>().commit_cast::<bf16>()`, transposes 32-bit elements. The
  Transpose Engine took the committed 16-bit type and transposed the stream as if it were 16-bit.
- A runtime `if` whose one arm passes a scalar through unchanged no longer overwrites that scalar
  where the code reads it again after the branch. In `count.min(2) - count.min(1)` both `min`
  results shared `count`'s storage, so a loop that ran to their difference ran zero times.
- A runtime `for` loop that reassigns a tensor it carries, then writes it through `view_mut()`,
  carries the updated tensor to the next iteration and past the loop. A tensor that a reassigned
  reference first pointed to keeps its own value after the loop; it used to read the loop's
  result. Tuples and arrays of tensors carry through runtime loops and merge across `if` arms.
- A runtime loop whose body overwrites a carried tensor without reading it, such as
  `result = if take { .. } else { .. }` in every iteration, compiles. It was refused with
  "contained in local_tensors but not referenced by any local instructions".
- A runtime `if` that picks one of two existing DRAM tensors by reference,
  `let selected = if pick == 0 { first } else { second };`, compiles, and a later
  `selected.to_dm(..)` reads the tensor it picked. It was refused with "branch phi .. is produced
  by neither arm". The selection is read-only: a `view_mut()` of it is refused.
- A launch whose argument is a tile of a DRAM tensor, such as
  `table.view().tile::<m![C], 1, Row>(3)`, runs. The kernel required the whole padded allocation
  behind the tile (8 KiB for one 128-byte row of a 64 x 64 `bf16` table), so the launch was
  refused. A DRAM argument now needs only the bytes the kernel reads or writes.
- On the CPU, Vector Engine arithmetic matches the device at its edges. `ClipBinaryOpI32::AbsMin`
  and `AbsMax` keep the left operand's sign and handle `i32::MIN`. `FxpBinaryOp::LeftShiftSat`
  shifts by the low 5 bits of its amount and saturates, so `1` shifted by `31` gives `i32::MAX`.
  The f32 binary, FMA, clip and divide operations flush subnormals to zero and return the
  canonical NaN, and `Min` and `Max` propagate NaN.
- On the CPU, an element that `vector_intra_slice_reduce` folds carries the tag of the first
  position of its last flit, as on the device, instead of the tag of the last element folded.
- `MappingExt::has_bottom_pad` and `has_no_padding` look only at padding that some position
  reaches, so padding cut away by a resize, `%` or `/` no longer counts. Resolving a position of
  a strided pair no longer reports `Top` or `Zero` padding as `Bottom`.
- `for _ in` loops compile when nested, or when both arms of a runtime `if` hold one: each loop's
  index is a variable of its own, no longer mistaken for a scalar an enclosing loop carries or a
  branch merges.
- On the CPU, `Cmp::LessUnsigned` and `Cmp::GreaterUnsigned` (renamed below) compare absolute
  values, as on the device, instead of raw bit patterns.
- A write through a tile of a mutable parameter outside any loop or branch, such as a transfer
  into `out.view_mut().tile::<..>(i)`, reaches `out`, which the kernel returned unchanged. A write
  into a mutable parameter inside a runtime `if` arm, through `out.view_mut()` or into `out` itself,
  is no longer refused with "writable parameter .. holds no output slot".
- A table-lookup fetch compiles when a slice's contiguous elements exceed one sequencer
  iterator's count, as when a slice decodes a record's packed `f4e2m1` codes. It was refused with
  "failed to stride_exact".
- A write through a reshaped view of a whole tensor, `out.view_mut().reshape::<..>()`, reaches
  `out`; it was refused with "output .. must be a mutable parameter or view". A store through a
  tile of it, `.tile::<..>(y)`, into a parameter outside any loop reaches the parameter; it
  compiled, but the kernel had no output.
- A copy whose destination slices split two or more axes the source lacks, of different sizes,
  compiles, as a tile copied onto `m![Xo / 2, Kb, In / 64]` slices does. It was refused with
  `prev ([##_1=8, []=1]=8) != &sub_shape ([##_1=128, []=1]=128)`. Two such padded axes taken
  modulo a size that divides neither live extent are still refused.
- A Tensor Unit fetch from a tensor whose `Slice` pads an axis past its next power of two, such as
  three live slices on `m![New / 64 # 256]`, compiles; it was refused with "invalid partitioning
  shape volume".
- A gather or scatter compiles when its data-memory side spreads over a slice count that is not a
  power of two (160 of 256 slices, say), in one partition axis or several. It stopped with an
  internal compiler error in DMA segmentation.
- `by_spm_positions` refuses an index held in cluster 0 alone (cluster mapping `1 # 2`) when the
  values sit on both clusters: a DMA reads only its own cluster's SPM, so cluster 1 had no list to
  read. Such a kernel used to compile.

### Changed

- The device-memory tensor is named after DRAM instead of HBM. `HbmTensor`, `HbmTensorView`,
  `HbmTensorViewMut`, and `HbmScalar` become `DramTensor`, `DramTensorView`, `DramTensorViewMut`,
  and `DramScalar`. `HbmBuffer`, `HbmBufferSlice`, and `HbmBufferSliceMut` become `DramBuffer`,
  `DramBufferSlice`, and `DramBufferSliceMut`. `to_hbm`, `to_hbm_view`, `hbm_chip_shuffle`, and
  `hbm_cluster_shuffle` become `to_dram`, `to_dram_view`, `dram_chip_shuffle`, and
  `dram_cluster_shuffle`. The `ToHbm` transfer future becomes `ToDram`.
- Kernel compilation issues commands in the order the kernel writes them, including in runtime
  loop bodies, instead of a searched order. This applies to direct compilation and to kernels
  compiled automatically by Cargo. See [Kernel Optimizer](docs/src/tools/kernel-optimizer.md).
- `stage::Way` is a trait implemented by the types `Way8` and `Way4`, and each Vector Engine
  stage names the packet widths it receives and emits as `Stage::InputWay` and
  `Stage::OutputWay`. The width parameter of `VectorTensor` and `VectorTensorPair` defaults to its
  stage's `OutputWay` and must equal it, so a mismatched width is a compile error (E0271). Replace
  `{ Way8 }` and `{ Way4 }` with `Way8` and `Way4`, or drop the parameter. A helper generic over a
  stage needs only `S: stage::CanTransitionTo<Target>`, without a separate width bound.
- An arithmetic or cast step after a zip keeps the zipped context, so pair mode's stash rule
  still holds: a zip, then an operation, then `vector_stash()` is a compile error (E0599). It used
  to compile and fail translation on a duplicate VRF cache read.
- `commit()` and `commit_view()` accept only scalars data memory can hold
  (`D: MaterializableScalar`): committing a pipeline-only `i5` or `i9` stream is a compile error.
- A runtime `if` that chooses an operation setting for a later stage, such as
  `if pick > 0 { FxpBinaryOp::AddFxp } else { FxpBinaryOp::SubFxp }`, is refused with
  `cannot merge FxpBinaryOp(SubFxp) with FxpBinaryOp(AddFxp)` instead of compiling one arm's
  setting. Two loop-carried references that start at the same tensor are refused with
  `distinct states share the same initial tensor`.
- A VRF operand keeps its tensor borrowed until the pipeline that reads it ends, so writing that
  tensor while the pipeline is pending is a borrow error (E0502). A helper that returns the
  pipeline takes the VRF tensor for the pipeline's lifetime `'l`.
- `Bind` is a trait: a hand-written `DeviceSend` takes `bind: &mut dyn Bind<'a>` and hands each
  slot to `bind.slot(slice, access)`, and memory the device reaches through a slot's contents to
  `bind.hold(slice, access)`, which the launch holds without binding a slot.
- `Cmp::LessUnsigned` and `Cmp::GreaterUnsigned` become `Cmp::LessAbs` and `Cmp::GreaterAbs`.
- `VectorBranchTensor` becomes `VectorTagTensor`, named after the Vector Engine's tag stage
  (`vector_intra_slice_tag`) that returns it.
- `ExecutionId` becomes `TagBits`, the four-bit tag that `TagMode` sets and `TagGuard` reads.
- `vector_intra_slice_tag()` and `VectorTagTensor::new()` take a `TagSource` (a `TagMode<D>` or a
  `&VrfTensor<i4, ...>`) instead of `TagMode<D>`. An untyped `Default::default()` argument no
  longer infers; write `TagMode::Zero`.
- `.cast()` becomes `.vector_cast()`, a Vector Engine stage between `vector_init()` and
  `vector_final()`. For a cast-only pass, replace `.cast::<OutD, OutPacket>()` with
  `.vector_init().vector_cast::<OutD, OutPacket>().vector_final()`.
- `CastEngineCast`, `CastTensor`, and `PositionCast` become `VectorCast`, `VectorCastTensor`, and
  `PositionVectorCast`, respectively.
- Generic VRF storage code uses `D: VrfScalar` instead of `D: VeScalar`; VRF operand code uses
  `D: VrfOperandScalar`. Vector Engine stream bounds remain `D: VeScalar`.
- A Vector Engine VRF operand takes only a `VrfTensorView`, not a `&VrfTensor`. Replace `&vrf`
  with `vrf.view()`, and `(&vrf, c)` with `(vrf.view(), c)`.
- A commit skips the destination's `#{!}` slices and keeps their previous values; `commit()`
  leaves them unwritten.
- `commit_view()` refuses a commit that would move a slice to another one, write a stream slice
  with no value (`#`, `#{!}`) into a destination slice that holds one or is `#{0}`, or write a
  stream slice that holds a value into a `#{0}` destination slice.
- `vector_filter::<Time2>(guard)`, which had no implementation, becomes two filters:
  `vector_filter_by_tag::<Time2, Packet2>(guard)` and
  `vector_filter_by_bitmap::<BITMAP, Time2, Packet2>()`. See
  [Filter](docs/src/computing-tensors/vector-engine/filter.md).
- `TuTensor` takes a time extent `E` after the backend `B`, `FixedPackets` by default.
  `VectorFilterTensor`, `VectorCastTensor`, `VectorFinalTensor`, `CommitTrimTensor` and
  `CommitCastTensor` take `E` the same way.
- A launch may reuse memory from `DramBuffer::alloc_shared` that a launch submitted before it
  still uses, on multiple chips too, as it may with chip-local memory; it was refused with
  `DeviceError::Busy`. The kernels must order their peer accesses before the next launch reuses
  the memory.
- `gather::<..>().by_dram_byte_offsets(index)` takes the index as a `DramTensorView`, a tile of an
  index tensor included, instead of `&DramTensor`: pass `index.view()`.
- An operation that takes only a whole tensor is a method of the tensor, not of its view, so a tile
  passed to it no longer compiles instead of panicking or failing translation. An operation that
  also takes a tile is a method of the view. `to_dm`, `to_dram` and `to_spm` stay on `DmTensor`,
  `DramTensor` and `SpmTensor` as the one exception, as calls of the view's on `tensor.view()`.
  The methods this moves are listed under Removed.
- `furiosa-opt-lower`'s `VrfOperandInput` becomes `VrfStreamInput`: it pairs a VRF tensor's
  `Element` with the stream that reads or writes it.
- `cargo furiosa-opt compile` replaces the `--dump-*` flags (`--dump-visa`, `--dump-dfg`,
  `--dump-ir`, `--dump-graph`, `--dump-schedule`, `--dump-summary`) with `-o`/`--output <PATH>`
  and `--emit <KIND>[=<PATH>]` (repeatable or comma-separated to emit multiple stages in one run).
  The default output of `-o` is a standalone ELF64 compiler image (`--emit image`).
- The compiler image format (`furiosa-opt-abi::image::Image`) is now a standard little-endian
  ELF64 relocatable object (`ET_REL`, `EM_NONE`) carrying zero-copy `.furiosa.exec` (`FOE1`) and
  `.furiosa.weight`/`.furiosa.weight.shared` sections plus JSON `.furiosa.contract` and
  `.furiosa.profile` sections, inspectable and extensible with standard ELF tools (`readelf`,
  `objcopy`). Recompile standalone images with this SDK.
- `by_byte_offsets` and `by_positions` on a gather or scatter become `by_dram_byte_offsets` and
  `by_spm_positions`, naming where the index sits next to its unit.

### Added

- `DramTensors<D, Chip, Element>` passes a runtime number of `DramTensor`s of one type to a device
  function through one address table: `DramTensors::new(&mut device.pdma, tensors).await?` writes
  the table, and the kernel reads `len()` and selects `[i]` by a runtime index.
- `vector_fp_div_zip` and `vector_fp_div_zip_with_mode` divide one group of a pair pass by the
  other in `Way4`, as `vector_fp_zip` multiplies them.
- `VrfTensor::new()` declares a VRF tensor without initializing it, and `view()` and `view_mut()`
  return `VrfTensorView` and `VrfTensorViewMut`. `to_vrf_view(dst)` stores a collect-only or
  Vector Engine pipeline into an existing VRF tensor through `vrf.view_mut()`, as `to_vrf()`
  stores into a fresh one. VRF views cover the whole tensor and do not tile.
- `fetch_table_lookup::<bf16>()` decodes an `f4e2m1` stream straight to `bf16`, two codes per
  byte to two `bf16` values, so an NVFP4 or MXFP4 weight contracts against `bf16` activations
  without a round trip through data memory. It was refused with
  `cannot apply fetch_table_lookup() from f4e2m1 to bf16`.
- Custom scalar values need no `const { .. }` in a device function: `bf16::from_f32(1.5)`,
  `bf16::from_bits(0x3fc0)` and conversions such as `.to_f8e4m3()` fold to constants during
  translation, as in `dm.memset(bf16::from_f32(1.5), &mut device.sub)`. `bf16`, `f8e4m3`,
  `f8e5m2` and `f4e2m1` have `from_f32`, `from_bits`, `to_f32` and a `to_<float>` for each of the
  other three, and `i4` has `from_i32`, all `const fn`. An argument that does not fold, such as a
  loop index, is refused with "needs an argument that folds to a constant in a device function,
  not a runtime value". `memset` also fills `f8e5m2` and `f4e2m1` tensors.
- `vector_filter_by_tag` packs the elements a `TagGuard` admits, so each slice emits only the
  packets its survivors fill, the `k`-th survivor at output position `k`, which the output names
  with new axes. The stream's extent is `TagFiltered`, as in
  `VectorFinalTensor<.., m![P], CurrentBackend, TagFiltered>`. It reaches data memory only through
  `commit_view`, which writes the packets that arrive and keeps the rest of the destination. A
  written slice with more survivors than the output holds is an error, and a padded slice of the
  stream must go to a `#{!}` slice of the destination. On padded chips or clusters the output holds
  every packet a slice reads. A tag filter refuses an input stream that holds padding. It cannot
  follow the Inter-Slice Reducer, which clears every tag bit.
- `vector_filter_by_bitmap` keeps fixed positions of every packet, which is also how packet padding
  is dropped or kept in part. The output names the kept positions with the stream's own axes or
  renames them with new ones when the input holds no padding. It fills every output packet, so the
  stream goes wherever a
  `FixedPackets` stream does.
- `DramTensorView::unpad` drops an outermost padding factor, as `DmTensorView::unpad` does:
  `tile::<m![L], 1, m![L = 1 # 4, A]>(at).unpad::<m![A]>()` is one layer of a layer-major stack,
  at a compile-time or run-time `at`. A reshape of a tiled DRAM view, which keeps the volume, now
  compiles on the device too.
- `GatherPlan::to_dm_view(dma, destination)` gathers into an existing data-memory view and leaves
  the rest of its tensor unchanged.
- `unsafe { tensor.reinterpret::<D2, Element2>() }` reads a `DmTensor`'s bytes as another scalar
  through a `DmTensorView`, without moving them. `Element` cells of `D` and `Element2` cells of
  `D2` must span the same bytes; tile the result to pick cells.
- `to_vrf` and `to_vrf_view` support `i4` storage alongside `f32` and `i32`, including from
  finalized Vector Engine output. VRF operand reads still accept only `f32` and `i32`.
- A device `for` loop may end at a value known only at run time, such as `0..count`; on the device,
  the body runs `count` times, or zero times for a negative end. `#[bound(MAX)]` caps such a loop:
  the body runs `min(count, MAX)` times. A compile-time end must equal `MAX`. On the CPU backend,
  the loop panics once its index reaches `MAX`.
- `Device::per_cluster(args, |ctx, locals| ..)` runs scalar scratchpad computations in every cluster
  on every chip in the device, including argument padding. Pass `&SpmTensor` for local reads and
  `&mut SpmTensor` for local reads and writes. The body is an `Fn` closure, and the scalars it
  returns are collected into the `SpmScalar`s the destination type names. Scalar access uses PE 0,
  and DMA and Tensor Unit operations stay outside the closure. See
  [Per Cluster](docs/src/computing-tensors/per-cluster.md).
- `SpmTensor::get(index)` returns `SpmScalar<D, Chip, Cluster>`, with one value read from the same
  element position in each chip's active clusters. Pass `&SpmScalar` to `per_cluster` to receive
  the current cluster's value as `D`; `uniform_value()` returns `D` directly when both `Chip` and
  `Cluster` mappings broadcast. `SpmScalar::uniform(value)` holds one host value at every chip and
  cluster. A mutable argument or a returned scalar whose `Chip` or `Cluster` mapping broadcasts must
  receive the same value at every location that mapping covers; the caller guarantees this.
- `SpmTensor::zero()` initializes PE 0 scratchpad data. Local `get` and `set` accept `i32`, `u32`,
  `i64`, `u64`, and `usize` indices. `len()` counts element positions including padding; indices
  must be non-negative and below `len()`. Invalid constant indices fail device compilation, and
  the host checks runtime indices; device kernels must guard runtime indices themselves.
  `SpmTensor::from_const` initializes a source-defined array on the host only.
- `SpmTensor::reshape` consumes the tensor and reuses its allocation under another mapping.
  It is unsafe: the old and new mappings must preserve each dimension's size and physical element
  order. Use a DMA conversion when the change requires moving data.
- Direct Tensor DMA supports DRAM to SPM, SPM to DRAM, and SPM to SPM copies and redistribution
  through `to_spm` and `to_dram`. `SpmTensor::view()` and `view_mut()` provide borrowed DMA regions.
  Borrowed regions also add `DramTensorView::to_dram`, `SpmTensorView::{to_dm,to_dm_view}`, and
  `DmTensorView::{to_dram,to_dm,to_spm_view}`. SPM view `tile` and `pe_tile` currently run on the
  host only; device compilation is not yet supported.
- `Device::num_chip()` and `num_cluster()` report the opened device's chip count and number of
  clusters per chip. `per_cluster` uses these counts for its host iteration bounds.
- `per_cluster` bodies use the same graph lowering as the enclosing device function and can
  write multiple SPM tensors. Each scalar holds one element on PE 0 per active chip and cluster.
  Runtime element indices and `min`/`max` are supported. `for` loops start at zero. A body made
  only of scalar computations and SPM `get`/`set` runs on each cluster's core as one program, so
  its branch conditions and loop ends may differ by chip and cluster, as in
  `for i in 0..lengths.get(p)`. Elsewhere a branch that executes statements needs a condition with
  the same value across chips and clusters. Runtime `panic!` and `assert!` are not yet supported,
  including the assertion emitted by `clamp`.
- `slice_tile()` on a DM view compiles for the device: `commit_view` into a mutable Slice tile
  writes only the tile's slices. Only the constant start index `0` is supported yet; the CPU
  backend panics on any other.
- `device.pdma.to_host(pairs)` copies a batch of DRAM slices into host bytes in one runtime read, on
  the terms of `to_dram(pairs)`; `HostBufferSliceMut::split_at` divides one host buffer among its
  pairs.
- A device function may build a local enum, such as `Option`, pass it to a helper and `match` or
  `if let` it: the variant is known at compile time, so the match selects its arm. A runtime branch
  or loop may change an enum's fields but not its variant. An enum device-function parameter, a
  negative discriminant and a `match` arm on a negative `isize` are refused with an error.
- `HostBuffer::from_owner(owner)` wraps ordinary memory the caller allocated (such as a HugeTLB or
  file mapping) without a copy so a `HostTensor` can own it directly; `owner` implements
  `AsRef<[u8]> + AsMut<[u8]> + Send + Sync + 'static`.
- `vector_intra_slice_tag(&tag)` reads a stored tag from an `i4` VRF tensor. The tag's `Element`
  mapping must equal the tagged stream's `Time` x `Packet` after normalization, including element
  order; after `vector_inter_slice_reduce()`, that is the reduced stream. See
  [Tag](docs/src/computing-tensors/vector-engine/intra-slice-chain.md#tag).
- `vector_write_tag_to(&mut tag)` stores each element's tag in `tag`, an `i4` VRF tensor that a
  later pipeline can read with `vector_intra_slice_tag(&tag)`. It moves the stream to the last
  intra-slice stage `stage::TagWrite` (`VectorTagWriteTensor`); an inter-slice reduce, a filter, a
  cast, or `vector_final()` may follow. The tags are written when the pipeline stores its output,
  on the device and on the host alike, so a pipeline dropped before that writes nothing. A pipeline
  that stashed cannot write tags; the call does not compile. See
  [TagWrite](docs/src/computing-tensors/vector-engine/intra-slice-chain.md#tagwrite).
- `furiosa-opt-rt --features cli` builds a `furiosa-opt-rt` executable that runs standalone ELF64
  compiler images directly (`furiosa-opt-rt [--chips ...] <IMAGE> -i <IN>... -o <OUT>...`, usable
  as a `binfmt_misc` interpreter).
- `by_spm_byte_offsets` on a gather or scatter takes byte offsets from an `&SpmTensor`. Each PE
  reads its share of the index from one scratchpad of its own cluster; a share spread over several
  scratchpads, or held in another cluster, is refused.

### Removed

- `DmTensorViewMut::memset`: call `DmTensor::memset`, as in `dm.memset(..)`. To fill through a
  reshape, reshape the tensor, fill it, and reshape it back.
- `DramTensorViewMut::scatter`: call `DramTensor::scatter`, as in `dst.scatter::<..>()`.
- `DramTensorView::dram_chip_shuffle` (v0.10.0's `HbmTensorView::hbm_chip_shuffle`): call
  `DramTensor::dram_chip_shuffle`.
- `DmTensor::chip_shuffle`, `chip_slice`, `cluster_slice` and `cluster_swap`: call them on
  `tensor.view()`.
- `Function::launch_holding`: supply memory reached through an operand's contents as
  `Argument::Hold(view, access)`.
- `VectorTensor::from_parts` and `from_ctx_and_data` are no longer public.
- `stage::Output` and `Way::packet_elements`, with `stage::Way` now a trait (see Changed).
- `CanApplyCast`, with `.cast()` now `.vector_cast()` (see Changed).
- `HostBuffer::from_vec`: write `HostBuffer::from(bytes)`.

## [v0.10.0]

### Changed

- `Device::new` takes a `Topology`, which opens the first free placement of that shape, or a
  `Placement`, which opens exactly there; `device.placement()` and `device.topology()` tell what it
  opened. On the CPU it refuses a topology outside 1 to 8 chips of 1 to 8 PEs.
- `Kernel<F>` becomes `Kernel<F, Args>`: a kernel launches only with the arguments it was loaded
  for, and other arguments are a compile error.
- A hand-written `DeviceSend` implements `arguments(&self, access, bind)` instead of
  `bind(&self, buffers)`, handing each `(HbmBufferSlice, Access)` to `bind` in declaration order.
  `#[derive(DeviceSend)]` needs no change.
- `HbmTensor::new()` is for device functions; allocate host-side tensors with
  `HbmTensor::alloc(&device)`.
- `HbmBuffer::alloc` and `HbmTensor::alloc` place chip-local DRAM. A buffer another chip writes
  must come from `HbmBuffer::alloc_shared`; binding chip-local memory to a peer-written argument is
  refused.
- `Device::memory()` returns `Memory` on both backends, with `capacity()` and `usage()`. Migrate:
  use `memory().usage().available`.
- Replace `scalar.write(value, dma)` with `HbmScalar::from_host(value, dma).output(&mut scalar)`.
- The prelude exports the runtime API only; import plumbing types from `furiosa_opt_std::runtime`
  or `furiosa_opt_std::backend`.
- `chip_tile` on an HBM view returns `HbmTensorView<.., SomeChips>`: device DMA takes it, a launch
  refuses it at compile time.
- A main-context `to_trf` takes the sub context: write `.to_trf(&mut device.sub)`, as `to_vrf` does.
- The Tensor Unit's contraction stages and `commit_cast` / `commit_cast_relu` exist on the main
  context only, and `commit_valid_count_pack` on the sub context only; a call from the other
  context is a compile error.
- A `for` loop that reassigns a scalar declared before it is refused with `cannot carry a scalar
  across iterations`; carry the value in a tensor.
- `PaddingKind::Bottom` (`#{!}`) padding is readable, holding arbitrary values.
- A submitted launch runs to completion even when its Future is dropped, and its memory stays in
  use until the device finishes.
- A device task that panics makes the code awaiting its launch panic with the task's message, as
  on the CPU.
- A launch may run until one second before the kernel driver's deadline (`pe_ipc_timeout_ms`, 60 s
  by default) instead of 5 s; past it, it fails with `Error::Device`.
- Device code that moves host or peer memory needs a kernel driver that reserves PDMA channels
  (`NPU_PDMA_CAPS_RESERVE`); without one such a launch fails with `DeviceError::Unsupported`.
- `DeviceError` names what failed (`Busy`, `Capacity`, `Invalid`, `Unsupported`, `Panicked`,
  `OutOfMemory`, `SramOverlap`, ...) instead of the stage that failed.
- A function's profile is fixed when it first loads: set `FURIOSA_OPT_PROFILE` and install the
  `span::npu` subscriber before its first launch.
- `cargo furiosa-opt` writes a new image format; recompile programs with this release.

### Added

- `HbmBuffer::alloc(&device, bytes)` allocates untyped memory, which `to_hbm` / `to_host`
  transfer; `HbmTensor::try_from(buffer)` and `into_buffer` convert without copying, `split_at`
  divides it and `alias` shares it. `buffer.slice(chips, bytes)` / `slice_mut` select chips and a
  byte range.
- `HostBuffer` holds transfer bytes, page-locked where supported (`is_pinned()`), and converts to
  and from `HostTensor` without copying.
- Launches and transfers are `Prepared` until `.await` or `.submit()`, which starts the work and
  returns a `Submitted` Future.
- `HbmBuffer::ready()`, `HbmTensor::ready()` and `Device::synchronize()` wait for earlier device
  work without copying.
- `device.pdma.to_hbm(pairs)` copies a batch into existing HBM slices in one write.
- `function.load(&device)?` returns a `Kernel` that launches without repeating the lookup; a
  generic function selects its instantiation with `Loadable::<Args>::load`.
- `runtime::DeviceError` and `Error::Invalid` report runtime failures and requests outside a
  buffer or tensor.
- Device functions call closures, and a closure reads what it captures.
- A runtime `if` yields a scalar, so a run-time value selects an array element:
  `inputs[if pick == 0 { 0 } else { 1 }]`.
- An `if` whose condition is known at compile time compiles only the arm it takes.
- A DMA moves a tile whose width does not divide its axis, such as width 3 of an axis of 8.
- `Mapping::abstract_limits` and `abstract_limits_upperbound`.

### Removed

- `DeviceFn::execute` and `execute_into`; use `launch(f, args)` and `.output(&mut out)`.
- NPU `HbmTensor::into_vec`, `to_vec` and `to_buf`; use `to_host(&mut device.pdma).await?.into_vec()`.
- `runtime::Buffers`, `TupleApply` and `backend::npu`.
- `Error::Chips` and `Error::Poisoned`; match `Error::Device`.
- `Address` (write `u64`) and `DpeTensor`.
- The `furiosa-opt-rt` command-line runner.

### Fixed

- NPU tensor transfers between differing host and HBM layouts.
- A launch of many short Tensor Unit operations, or many cluster syncs in a row, no longer times
  out or hangs.
- Host transfers of 4 GiB or more, and many transfers in flight at once, complete.
- On the CPU, a `tile` whose window runs past its axis panics, and a tile of a reshaped view
  selects cells by the new axes.
- Instantiations of a generic function whose axes have equal sizes but differ in type no longer
  share one kernel.
- Kernels that the compiler wrongly refused now compile: a scalar `!=`, `to_vrf` straight after
  `collect`, a sub-context fetch with Vector Engine arithmetic, a `to_dm_view` into a resident
  `DmTensor`, 4-bit transposes of up to 16 rows, and full-width `i4` contractions.
- A gather's `to_dm` with an unaligned tail is refused, as a direct `to_dm` is.

## [v0.9.0]

### Changed

- Replace `dma_gather_scaled` / `dma_gather_unscaled` with
  `gather::<IndexedAxis, Payload>().by_byte_offsets(index)` / `.by_positions::<Domain>(index)`,
  followed by `.to_dm(&mut device.tdma)`.
- Replace `dma_scatter` / `dma_scatter_unscaled` with
  `dst.view_mut().scatter::<IndexedAxis, Payload>().by_byte_offsets(index)` /
  `.by_positions::<Domain>(index)`, followed by `.from_dm(&mut device.tdma, updates)`.
  Use `from_dm_view` to pass an updates view.
- Low-level `Tensor::gather` is no longer public and `Tensor::scatter` no longer takes a
  `scaled: bool` argument. Use the staged HBM gather/scatter APIs above.
- NPU backend `Function::{alloc,write,write_into,read,read_into}` are no longer public.
  Use `furiosa-opt-rt::Device::alloc`, `HostTensor::to_hbm`, and `HbmTensor::to_host`;
  use `.output(..)` for transfers into existing tensors.
- `MappingExt::split_at` returns `Result<(Mapping, Mapping), SplitAtError>`.
  `FindAxisError::SpanExceedsMapping` and `WindowAxisError::SpanExceedsMapping` become
  `SpanDoesNotDivide`.
- Replace `Mapping::remove_padding()` with `remove_outermost_padding()`.
- `TileError::Split` becomes `SingletonLength`, `IndexNotLocated`, or `WindowDoesNotFit`.
- `furiosa-opt-lower::ElementSizeError` now has only `NotByteAligned` and `NotElementAligned`;
  update exhaustive matches accordingly.
- In `furiosa-opt-rt`, replace `device.alloc(bytes)` with
  `device.alloc(image::Memory::Dram, bytes)` for HBM, or `image::Memory::Sram` for resident SRAM.
  Allocation failures use `Error::Allocation(AllocError)`; `FunctionError::UnsupportedSlotMemory`
  becomes `WrongSlotMemory { slot, expects, has }`.
- Recompile device functions with the 0.9.0 compiler and update `furiosa-opt-rt` together.
  Images compiled by older versions are incompatible with the new runtime.

### Added

- `gather::<..>().by_byte_offsets(index).sparse_prefix(valid_length)` adds a runtime prefix
  limit to a gather.
- `DmTensorView::to_spm` copies a DM view into an SPM tensor.
- `HbmScalar<T>` passes a runtime `bool`, `i32`, `u32`, `i64`, `u64`, or 64-bit `usize` value
  to device code through `from_host` (into a fresh scalar, or `.output(&mut scalar)` into an
  existing one) and `to_spm`.
- Device scalar expressions support Rust integer `as` casts among `i32`, `u32`, `i64`, `u64`,
  and `usize`, including `usize` tensor indices.
- Runtime scalar conditions can guard work inside statically bounded `for` and `#[unroll]` loops.
- `DmTensor::alloc(&device)?` allocates SRAM that persists across launches, passed to kernels
  through `&DmTensor` or `&mut DmTensor`.
- `furiosa-opt-rt::Device::memory()` and `furiosa-opt-std::Device<Npu>::memory()` report
  per-chip HBM capacity, available bytes, and the largest contiguous free span.
- `furiosa-opt-lower` exposes `gather_payload`, `scatter_payload`, and `validate_*` helpers
  for indirect DMA validation.
- Mapping inspection adds `MappingExt::{remove_axis,is_broadcast,has_bottom_pad,has_no_padding}`
  and `Mapping::innermost_writable_size`.

### Fixed

- `DmTensorViewMut::to_dm_view` preserves the destination mapping's `Bottom` padding.
- Vector pipelines support repeated reads of one VRF value.
- Runtime loop indices preserve their updated values across iterations in optimized builds.
- Unsupported register-file stores report compilation errors when they would discard computation.
- Inter-transpose layouts exceeding the consecutive-transfer limit fail compilation.
- Kernels exceeding `trace` profiling capacity can still run unprofiled or use `info` / `debug`.
- Launches reject conflicting argument bindings, overlapping writable buffers, and misaligned
  SRAM views. Completed launches release temporary buffers.
- `Ident::new` accepts lowercase ASCII axis names, matching identifiers parsed from strings.

## [v0.8.1]

### Fixed

- Ship the production-signed bootloader in runtime packages so production devices can initialize.
- Align `furiosa-opt-rt`, `furiosa-opt-abi`, and `furiosa-opt-ipc` with the release version.

## [v0.8.0]

### Added

- `HbmTensor::hbm_chip_shuffle` and `HbmTensorView::hbm_chip_shuffle` compile; only the view API
  existed before, and it reached MIR only.
- `DmTensor` and `DmTensorView` provide `chip_shuffle`, `cluster_swap`,
  `chip_slice::<Axis, Output>`, and `cluster_slice::<Axis, Output>`. Each slice call declares its
  resulting `Element` mapping, and these methods build a redistribution that `to_dm` or
  `to_dm_view` fuses into one SRAM DMA. Repeated slice calls can remove independently located axes.
- `DmTensor::{asymmetric_chip_slice,asymmetric_cluster_slice}` select one local slice per dimension index
  through the sub-context.
- `SpmTensor<D, Chip, Cluster, Pe, Element>` places a value in scratchpad memory, with `Pe` naming
  the fused PEs a cluster's 64-slice groups form. `DmTensor::to_spm` and `SpmTensor::to_dm` move a
  dense tensor between DM and SPM through Tensor DMA, and require `Pe::SIZE == Slice::SIZE / 64`.
  `Element` must fit the 4 KiB scratchpad one PE holds, checked at compile time.
- `furiosa-opt-examples` provides separate chip- and cluster-reduction examples for ReduceScatter,
  AllGather, ring-style AllReduce, and Butterfly AllReduce.
- The fetch-size rule is published as `config_fetch_volume` / `FetchContext` in `furiosa-opt-lower`.
  A fetch narrower than one SRAM access word is legal when the cast widens the payload back to
  whole words, which the compiler used to reject.
- `furiosa-opt-rt`: `Device::open(topology)` for a set of chips and
  `Device::builder(topology)` to set the per-launch `timeout`; `Function::load` from a device
  function's image; `Function::launch(inputs, outputs)` awaiting a `Launch`; and
  `Function::profiled(level)` returning the spans of one launch. Host memory goes through
  `Pinned<[T]>` and `Device::write`/`read` over `(bytes, view)` pairs, where a `Buffer` view is
  a `slice`, the buffer `on` one chip, or `on_all`.
- `Device::launch(function, args)` launches with the context as the function's first parameter:
  `device.launch(f, (&a, &b))` is `launch(f, (&mut device, &a, &b))`.
- A task panic reports its message: the firmware sends it with the failing code, and the host error
  shows it.
- `HostTensor::pinned()` moves a tensor into page-locked memory, and `to_hbm(..).output(&mut hbm)` /
  `to_host(..).output(&mut host)` transfer into an existing tensor. A transfer to or from pinned
  memory is the DMA's direct source or destination; pageable memory has its pages pinned on every
  call, which costs a few microseconds per page.
- The firmware on each cluster logs through `log`, at the level the host process's logger allows
  for the `furiosa_opt_firmware` target; the lines appear in the driver's `pe_log` debugfs files.
  At `debug` every launch reports its setup time and its tasks' time.
- Device parameters support fixed-size arrays and borrowed, nested structs.
  Runtime loop indices can select tensor references such as `model.layers[index].weight.x`.
- Mapping factors accept generic axes and parenthesized counts, such as `m![Width / Factor]`
  and `m![Width / (Width / 256)]`.
- `#[unroll]` fully expands a static `for` loop before scheduling. See [Unroll a loop](https://developer.furiosa.ai/furiosa-opt/book/scheduling/tuning.html#unroll-a-loop).
- `DmTensorViewMut::slice_tile` creates mutable slice views.
  Indexed writes through these views are not yet supported by NPU compilation.

### Changed

Breaking changes come first, each with what to write instead.

- A chip is a chip and a device is a device. `#[device(chip, pe)]` declares chips of PEs, so the
  runtime counts `Topology { chips, pes }` where it said `devices`, ranks a `ChipRank` where it said
  `DeviceRank`, holds `CHIP_PES` where it held `DEVICE_PES`, and reads `FURIOSA_VISIBLE_CHIPS` where
  it read `FURIOSA_VISIBLE_DEVICES`.
- `Error::Chips` is what a failure to open the chips is called, where it was `Error::Group`.
- `FunctionError::WrongTopology` names its `image_chips` the chips its message already called
  chips, where the field said `image_devices`.
- `Device` is what a process opens and what a device function runs on, replacing both `Context` and
  the `DeviceGroup` that only existed because `Device` named a chip. `Device::new(topology)` opens
  chips of its own, so two devices of one topology hold different PEs, and a device function's first
  parameter is `&mut Device`. `Context` survives where it is one: the tensor-unit and DMA contexts a
  device carries, `main`, `sub`, `tdma` and `pdma`.
- One `Topology`, in `furiosa-opt-rt` and re-exported by `furiosa-opt-std`, which held a second
  copy of the same two fields. Naming exact chips is `Builder::among`'s, so the variant that
  carried a chip list is gone with the conversion that was its only constructor.
- `HbmTensor::dma_gather_unscaled` takes its raw row-position index as an `SpmTensor<i32>` instead
  of a `DmTensor<i32>`: the kernel now stages the index into SPM itself with `to_spm` rather than
  leaving the compiler to insert that transfer. The index's `Pe` must be padding-only (`m![1 # 4]`),
  since the gather reads the whole list off PE 0.
- `TuContext::{parallel_copy_chip_slice,parallel_copy_cluster_slice}` are replaced by
  `DmTensor::{asymmetric_chip_slice,asymmetric_cluster_slice}`. The input tensor is now the receiver,
  the sub-context is the first argument, and the input scalar and dimension types plus the number of
  slice indices are inferred instead of supplied as generic arguments.
- `DmTensorView::{dm_chip_shuffle,dm_cluster_swap}` are replaced by the staged
  `chip_shuffle(...).to_dm(...)` and `cluster_swap().to_dm(...)` forms. Use `to_dm_view` as the
  terminal operation to write into an existing view, and start the same operations directly from a
  `DmTensor` when no explicit view is needed.
- `VectorInitTensor::vector_intra_slice_unzip` infers the group-tiled input `Time` mapping. Calls now
  provide only the axis name and output `Time` mapping, for example
  `vector_intra_slice_unzip::<I, m![R]>()` instead of
  `vector_intra_slice_unzip::<I, m![R, 1 # 2], m![R]>()`.
- `DmTensor::to_dm` can relayout every DM dimension. Its generic arguments are now
  `<Chip2, Cluster2, Slice2, Element2>` instead of `<Slice2, Element2>`; unchanged dimensions can be
  repeated explicitly or inferred with `_` from the expected output type.
- The device-call ABI now uses `Binding`, structural `Bindings`, and `DeviceOutput`; `Buffer`,
  `BufferList`, `FixedBufferList`, `KernelOutput`, and `KernelOutputDestination` are gone. Derived
  `DeviceSend` implementations update automatically. Manual implementations must return
  `impl __private::Bindings` from `bind()`, and manual `DeviceFn` output types must implement both
  `DeviceSend` and `__private::DeviceOutput`.
- A DM-producing slice now requires an 8-byte-aligned `AxisToSlice` stride. An asymmetric slice
  additionally requires that axis to be outermost in `Element`, and a chip shuffle requires a
  permutation of the tensor's chips. Redistribution source and slice indices must be compile-time
  constants. Invalid mappings no longer reach hardware as a different operation than the kernel
  declared.
- A launch and a transfer return `Result`: `launch(f, args).await`, `device.launch`, `to_hbm`,
  `to_host`, their `.output(..)` forms and `Device::acquire` are `Result<_, furiosa_opt_std::Error>`
  on every backend. A queue that is full, a device that fails or times out, memory that runs out,
  an HBM tensor never placed by `to_hbm`, or a device function the binary has no image for is an
  error the caller handles, not a panic. `#[derive(DeviceSend)]` follows: `bind` returns `Result`.
- `Device::new(function.topology())` names the device group it opens, where
  `Device::new()` returned a process-wide context and left the device to `Acquired::bind`.
  `#[device]` gives every function a `topology()`, and `Acquired` is gone with the singleton it
  guarded. Each acquisition opens a group of its own, so two contexts of one topology hold
  different PEs.
- A device function's image records the topology it was compiled for and what each argument slot
  must hold; a runtime rejects an image for another topology at load and a smaller buffer at
  launch.
- Device functions run on the standalone `furiosa-opt-rt` runtime instead of the vendored device
  runtime. Each NPU boots a signed bootloader and the runtime's own firmware, so a launch no longer
  crosses a runtime process; a launch from an idle device takes tens of microseconds.
  `furiosa-opt-rt` is a dependency of `furiosa-opt-std` on Linux NPU builds. The public runtime
  embeds the vendor-built firmware image; its source is not part of the public distribution.
- Profiling turns on with `FURIOSA_OPT_PROFILE`, not `TUC_PROFILE_LEVEL`; the `span::npu` tracing
  target is unchanged. An invalid level or one the image cannot provide emits a warning and runs
  the function unprofiled instead of panicking.
- The device function image format is ABI 1 of the new runtime: chunked tasks aligned to 256 bytes
  with a 1 MiB chunk limit, and a profile section sized by depth. `cargo furiosa-opt` lowers the
  limit with `FURIOSA_OPT_CHUNK_LIMIT` for tests that need several chunks.
- Primitive scalars no longer implement `DeviceSend`. Pass runtime data through HBM tensors
  and use const generics for compile-time values.
- `Kernel::alloc` is renamed to `alloc_binding`; use `launch` in place of `Kernel::run`.
- `Stride`, `Modulo`, `Resize`, and `Padding` take a mapping type as their factor: replace `N`
  with `Broadcast<N>`. Existing literal and escaped-constant `m!` / `i!` syntax is unchanged.
- `TableLookup` is renamed to `TableLookupCast`; update imports and trait bounds.
  Calls to `fetch_table_lookup()` are unchanged.
- Replace `commit_view::<Element>(dst)` with `commit_view::<_, Element>(dst)` or `commit_view(dst)`.
  Compatible destination slice mappings may now use different padding kinds.
- `Mapping` debug output uses the same mapping notation as `Display`.

### Fixed

- Fixed incorrect rejection of custom broadcasts with padded destination slices.
- Fixed a compilation failure during cycle estimation for some contraction kernels.
- Unsupported scalar conversions report the supported types at the call site.
- Empty or malformed `m!` and `i!` expressions report errors at the macro invocation.

## [v0.7.0]

### Changed

- `launch(function, args)` now returns a `Launch` builder that runs when awaited. Existing
  `launch(function, args).await` calls are unchanged; code that passes the un-awaited value to an
  API requiring `Future` must call `.into_future()`. `DeviceFn` implementations generated by
  `#[device]` also support `launch(function, args).output(&mut output).await`, which binds existing
  output HBM in NPU builds instead of allocating new output buffers for each launch. Manual
  `DeviceFn` implementations keep working through the default allocate-and-assign implementation.
- `vector_intra_slice_reduce` is no longer available in pair mode, before or after the `_zip`. The
  reducer takes no group condition, so it cannot fold only the group a `_zip` wrote. The call no
  longer compiles on a zipped tensor, and a stream that went through `vector_intra_slice_unzip` is
  refused when it is compiled.
- `vector_intra_slice_reduce` checks the accumulator slots it needs. The non-reduce `Time` positions
  inner to the outermost reduced axis each hold a live accumulator, and the reducer has 8; a mapping
  that asks for more is refused with the count it asked for. This is the bound the Time Reducer
  already checked, now shared between the two engines.
- `vector_intra_slice_unzip` bounds the interleaved group it forms. The volume inside the group axis
  becomes the branch group size, and one group waits in the VE register-file cache (1 KiB, 256 32-bit
  lanes) while the other streams in, so a larger group is refused with the volume it asked for. Read
  the group axis further inside the fetch/collect time to shrink it.

### Added

- Generic `#[device]` functions compile. Only a launch fixes their generic arguments, and the
  binary being linked is what knows every launch, so that is where their kernels now compile:
  a `cargo furiosa-opt` build embeds the kernels for each binary's own launches into that
  binary, and a launch finds its kernel in the running binary itself — no kernel files ship
  next to it. This covers every linked shape (a bin, an example, a test harness, and a cdylib
  such as a Python wheel's extension module), and launches of kernels another crate defines.
- `DmTensorView::dm_cluster_swap` swaps two clusters and lowers to EDF, with
  VISA/LIR/EDF regression coverage.
- The Transpose Engine accepts doubled input packing for 8-bit and 16-bit elements. A packet can
  now contribute 16 valid elements per cycle; 4-bit and 32-bit doubled packing remain unsupported.
- `fetch_chip_lift`, `fetch_cluster_lift`, and `fetch_slice_lift` move axes that a plain `fetch`
  would traverse in `Time` onto a broadcast slot in the `Chip`, `Cluster`, or `Slice` placement.
  Each destination reads a different offset from its local copy, with no data transfer and no change
  to `OutPacket`. The source region must already be replicated.
- A lift works in either execution context and follows the source view selected at runtime. Slice
  bases combine constant offsets with the source address in that context. Lifted reads support
  custom-broadcast switches and DM, VRF, or TRF outputs.

### Removed

- `DmTensor::to_dm_pcopy` and `DmTensorView::to_dm_view_pcopy` are gone; neither ever compiled past
  MIR. Write the same DM to DM copy as a fetch/commit round trip through the Tensor Unit
  (`begin` -> `fetch` -> `collect` -> `commit_trim` -> `commit` / `commit_view`), or as
  `DmTensor::to_dm` / `DmTensorView::to_dm_view` for a DMA copy.

## [v0.6.0]

### Changed

- The `Emulation` backend type is renamed to `Cpu`: it is not a mode you select but what
  running on the CPU means, and a plain `cargo build`/`cargo test` is that build.

### Removed

- The `typecheck` backend is gone: the `Typecheck` backend type, its `PhantomStorage`, the
  `--cfg backend="typecheck"` world, and `cargo furiosa-opt --backend typecheck`. Its two jobs
  moved to their proper homes: mapping and shape validation of a kernel body is
  `cargo furiosa-opt compile` (the translator verifies every selected kernel statically, and
  catches device constraints phantom execution never could), and value validation is a CPU
  test. The `backend` cfg is now npu-only: a build without the cfg IS the CPU build, so a
  plain `cargo build`/`cargo test` and a proxy-less invocation are the same build, byte for
  byte.
- Every API that took a raw address is gone: `HbmTensor::from_addr`, `TrfTensor::from_addr`,
  `VrfTensor::from_addr`, the `TrfAddress` enum, and the `*_at` variants (`to_dm_at`,
  `to_dm_pcopy_at`, `dma_gather_scaled_at`, `to_trf_at`, `to_vrf_at`, `commit_at`). An address was
  never the caller's to pick: the compiler places a kernel's own tensors, the scheduler assigns the
  register-file regions, and the runtime allocates what the host uploads. Write the address-free
  call instead, and where a device function needs an output, `HbmTensor::new()` (the HBM peer of
  `DmTensor::new()`) takes an allocation from whichever of the two is in charge.
- `f16` is no longer a vISA scalar, and leaves the DMA dtype listing with the rest. RNGD has no
  native arithmetic on it, only a fetch widen and a cast narrow, so a kernel could name the type but
  never compute with it.

### Changed

Breaking changes come first, each with what to write instead.

- `cargo furiosa-opt compile` refuses a filter that names a generic fn, per fn: a generic fn
  has no instantiation to compile on its own. Launch it from a target and build that target
  (`cargo furiosa-opt build`/`test`); `compile` stays the direct artifact tool for concrete fns.

- `furiosa-opt-examples` now holds only kernels that compile end to end, plus a `negative` module of
  fixtures that must be refused. Legal functions the compiler cannot lower to an EDF yet (`matmul`,
  `attention`, `vrf_add`, the value-form `runtime_if`, and the parallel-copy and shuffle transfers)
  moved out of the crate, so an example you find here compiles unless it is under `negative`.

- A VE operand that applies to only some elements is written through `Branched`, which opens at the kind of hardware slot it drives and can drive several: `Branched::imm(guard, 100).imm(other, 200).rf(rest, &vrf)`. `imm` takes the next of a pass's three immediate registers, `rf` its one register-file port, once and last. An unconditional operand is still written bare (`.vector_fxp(op, 16384i32)`), and `VeOperand` is gone as a name a kernel writes.
- `TagFilter` is `TagGuard`, and constrains the execution id bit by bit rather than only by group. Write `TagGuard::all()` for `TagFilter::All` and `TagGuard::group(id)` for `TagFilter::Group { id }`. `TagGuard::matches([BitReq; 4])` and `not_matches` are new, taking one `BitReq` per tag bit: `One`, `Zero` or `Ignore`.
- Guards that admit the same execution ids are now the same value, so comparing guards compares predicates: `matches([Ignore; 4])` is `all()`, and `not_matches` of a pattern constraining bit 3 alone is that `group()`.
- A comparison is `Cmp<D>`, typed by the stream's scalar and carrying its boundary positionally, replacing `InputCmp` and its `InputCmpI32`/`InputCmpF32` halves: `Cmp::Less(0)` in place of `InputCmp::I32(InputCmpI32::Less { boundary: 0 })`. `TagMode` is `TagMode<D>` to match.
- `TagMode::ValidCount` and `TagMode::Vrf` are withheld. Neither ran on the host, and `ValidCount` compiled for the device, so a kernel naming it failed only once it ran.
- A guard that could never fire is refused instead of compiled: `not_matches([Ignore; 4])`, which no execution id satisfies, and any slot after an unconditional one, which already claims every element left over.
- One `Cast` no longer stands for four hardware conversion sets. `Cast` is the host-side functional model, and each stage names its own set: `FetchCast` for the Fetch Adapter, `CastEngineCast` for the Cast Engine, `CommitCast` for the Commit Adapter. `commit_cast` used to take anything with a `Cast` impl while the commit unit performs exactly `f32 -> bf16`.
- `commit_cast` and `commit_cast_relu` are two methods, and the `Activation` argument they shared is gone. The hardware has no mode to select, so the choice is the method name rather than a value the compiler must const-evaluate.
- `ContractionCast` is now the seven operand types the multiplier actually accepts: `i4`, `i5`, `i8`, `i9`, `f8e4m3`, `f8e5m2`, `bf16`. `i16`, `u8`, `i32` and `f32` are gone from it; route those through the Vector Engine's Intra-Slice Reduce. The accumulation width moved to its own `ContractionAccumulator` (`i32`, `f32`). On a stream of an unsupported type the contraction method is not offered at all, rather than compiling and failing later.
- A DM `reshape` must preserve its `Element` partition, and an HBM `reshape` its whole size. `reshape` relabels axes over an unchanged buffer, and a resize used to slip through under the same name. Where you meant to change an extent, write `pad` / `unpad` or `tile`.
- A vector stash is read at the scalar and the way it was written. Reinterpret before the write if you want another scalar, and cross-way stash still needs a buffering split. In pair mode a stash is a compile error rather than a run-time panic under `emulation`.
- `dma_tails` reports the largest burst the DMA can actually issue. A packed sub-byte transfer used to come back with a tail of 8 elements where 128 move in one burst.
- A `SwitchConfig` that broadcasts one part of a slice while walking an axis in another compiles, where it used to be refused as a whole. A configuration that is still wrong now names the axis at fault instead of failing as one opaque mapping.
- An unscaled gather refuses an index tensor larger than the hardware allows, instead of lowering something the engine cannot run. The two ways out are in the examples: switch to the scaled gather, or split the index with a loop into smaller unscaled gathers.
- The book is one path for a kernel author: Quick Start is a thin index over Setup and Tooling, Tensor and Contraction, Kernel Design, and Kernel Validation, and the tutorial material lives beside the reference chapter it belongs to.

### Added

- `pad` and `unpad` views, the extent re-declaration a tile could not express: the same cells, declared at a wider or narrower extent, on the DM and HBM views alike. Padding an axis boundary is a re-declaration and is allowed; padding an inner digit of a split axis is not, and narrowing is `tile`'s direction rather than a silent drop.
- `vector_reinterpret::<D2>()` reads the VE's 32-bit stream as another scalar, bit for bit: `1.0f32` becomes `0x3f80_0000`, not `1`. It costs no hardware, so it goes anywhere in a chain and keeps the stage, `Way`, filter context and stash typestate, on `VectorTensor` and `VectorTensorPair` both. The use is f32 bit manipulation, since shift and the Fxp cluster take only `i32`.
- Mapping cells are public. `Cell` says what a position holds, a live index, a padding kind, or out of bounds, and `CellExt` reads them off a mapping.
- All four baked table-lookup conversions work: `f4e2m1` to `f8e4m3` or `f8e5m2`, and `f8e4m3` to `bf16` or `f8e5m2` to `f32`. Two of the four used to fail to compile.
- `FetchCast` gains `i16 -> i32` and `f32 -> bf16`.
- `Tensor::contraction_prewidened`, for writing a host answer key whose operands are already at the accumulator width. `Tensor::contraction` still takes operand-width input and accumulates at `ContractionCast::Output`.
- `FURIOSA_VISIBLE_CHIPS` (comma-separated chip ids) restricts which chips a process will acquire, so two runs can pin disjoint chips instead of racing for the lowest free one. Unset or empty keeps every exposed chip a candidate.

### Fixed

- A conditional operand's slots fire in the order they are written: an element takes the first slot whose guard it satisfies, so a trailing `TagGuard::all()` is the pass's `else`. Software execution had applied every matching slot in turn, disagreeing with the device.
- Unsupported shapes are refused against the kernel's own span instead of panicking inside the compiler: a `TagMode::AxisToggle` pass, a stash read guarded on the group bit alone, and chaining more ops than a VE cluster holds.
- A tiled view built on the host arrived at the NPU as tile 0. `tile` recorded its offset in the view's mapping only, and the Npu backend reads the address, so every host-side tile named the base tensor. The offset now rides the address, and it may be a run-time value, which is what a per-token embedding lookup needs. `emulation` was never affected.
- An HBM view tile naming an inner digit of an axis windowed the whole axis instead. Tiling an `m![H]` argument with `m![H % 120]` dropped the outer repetition from the view, so the tile read one window spanning all of `H` rather than the digit it named. The window now falls where the tile says, on the `to_hbm_view` write path as well as the read.
- `HbmTensor::reshape` freed the device allocation it was supposed to keep alive, so the handle it returned could name freed HBM.
- A kernel argument typed `f4e2m1` or `i4` panicked with `size_in_bytes of f4e2m1 should not be used` while loading its EDF, before any tensor was uploaded. The width travels in bits, and a 4-bit tensor keeps its packed size on the device.
- An `i4` by `i4` contraction failed to compile to EDF with `unsupported types (input: ..., rf: ...)`. A TRF holds `i4` weights promoted to `i5`, and that promotion was left out of the loads the compiler accepted, so no int4 weight contraction reached the device.
- A kernel that scatters into an HBM tensor and then reads it back observed the pre-scatter contents: the read was scheduled before the scatter.
- A stash write placed after a `vector_reinterpret` silently moved to the branch stage and stashed the pass input, so `|x| + |x|` gave `0.0` on negative input.
- `VectorTensorPair::vector_logic` had no vISA translation and died with `Unknown primitive`.
- An operand write to a cluster with no VRF write port, the concat layer for one, was silently moved to another stage instead of being refused.
- The host model of `bf16` matches the hardware: RNGD has no subnormal in `f32` or `bf16` and canonicalizes NaN, where the host did plain IEEE. An answer key can now carry subnormals and NaN payloads and still match the device bit for bit.

### Known issues

- A stash read guarded on the group bit alone does not lower. A cached read needs two things the compiler keeps apart -- which elements the operand applies to, and which group wrote the slice being read -- and a group-shaped guard cannot be told from a zip's read. Constrain another bit as well, or drop the guard.
- `TagMode::AxisToggle` does not lower. `vector_intra_slice_unzip()` is the supported route to a group split.
- A DMA cannot place a tile whose padded axis is an inner digit of a split.
- An inner-digit tile is supported on an axis the HBM argument names directly. A tile reaching into an axis nested under another is still refused at compile time.

## [v0.5.1]

### Changed

- `compile` names the filter that excluded the kernels it skipped, and says nothing when none was given.

### Fixed

- `cargo-furiosa-opt --version` reported the compiler crate's own version instead of the release it shipped in.

## [v0.5.0]

### Changed
Breaking changes come first, each with what to write instead.

- Transfers no longer take an address. Call `to_hbm` and `to_dm` without one, and reach for `to_hbm_at` or `to_dm_at` only when the address matters. Build a DM tensor with `DmTensor::new` in place of `DmTensor::from_addr`. The runtime allocator places what `to_hbm` produces.
- Host buffers convert through `from_vec` and `into_vec`, replacing `from_buf` and `into_buf`.
- `Tensor::reshape` consumes the tensor it reshapes, on owned tensors and on views alike, and a size mismatch now fails to compile instead of at run time.
- Reading a vector stash twice no longer compiles. The operand type carries the read-once rule that was previously a convention.
- `furiosa-mapping`: `replace_padding` is gone. Write `padding(_, Top)` for the same result.
- A dense contraction no longer materializes the broadcast of its operands, which dominated wide-output GEMM on the host. Output is byte for byte what it was.
- Host to HBM and HBM to host transfers on the NPU backend go through the DMA heap without a staging copy.
- A binary built for `backend="npu"` carries its compiled kernels, so it runs on a machine that has no compiler installed.
- The vendored device runtime moves to a revision whose `furiosa_kernel_run` and `furiosa_profiled_run` take the runtime by mutable pointer.
- A vISA scalar constant carries its domain, integer or float, instead of one shared representation.
- `tracing-subscriber` is taken with the `fmt`, `std`, `env-filter` and `json` features.
- `x86_64-unknown-linux-gnu` is the only host the published artifacts cover; the README says so and points macOS at a container.

### Added
- A kernel can return several HBM tensors as a tuple, in the order it returns them.
- Profiling a run on the device. Install a `tracing` subscriber on the `span::npu` target and each launch reports its spans with their cycle windows. Recording is off until `TUC_PROFILE_LEVEL` names `info` or higher, so a subscriber alone sees nothing. `furiosa-opt-examples` has a minimal example.
- Gathering and scattering DRAM rows through an index tensor: `dma_gather_scaled`, `dma_gather_unscaled`, and `dma_scatter`, with the `dma_tails` mapping primitive to describe the burst packet's tail axis.
- Filling a DM tensor view with a typed constant: `memset(value)`.
- Baked table lookup as a fetch adapter, `fetch_table_lookup`, covering paired nibbles and a non-paired `f8e4m3` to `bf16` table, plus `fetch_zero_point_sub` for zero-point subtraction on fetch.
- Device scalar types `i5`, `i9`, and `f8e5m2`. A 4-bit tensor packs two codes per byte.
- A tile offset can be an expression, such as `tile(i * 2)`.
- Engine configurations report what is wrong before a run rather than producing a bad result. `furiosa-opt-lower` publishes the verifications, and the switch engine checks a named `SwitchConfig` and its custom-broadcast snoop bitmap through a structured `SwitchError`.
- The `emulation` backend runs clip, float, floating-point divide, and local reduce vector nodes, which it used to reject.
- The book has an appendix on the `cargo furiosa-opt` CLI.
- A runtime `if` over a non-unrolled loop index, branching on any comparison of runtime scalars. The statement form, where each arm writes its own output, compiles through to EDF; a value `if` that merges a tensor lowers through vISA and runs under `emulation`, but the scheduler cannot lower the merge yet, so it stops at the vISA stage. `furiosa-opt-examples` covers both shapes.
- A kernel per supported chip and PE topology, so a device config wired wrong shows up as a layout mismatch rather than a bad result.

### Removed
- The `simulation` backend and its `MathStorage` interpreter. `emulation` replaces it and is what a plain `cargo build` or `cargo test` now uses.

### Fixed
- A `tile` start offset on the fetch path counted bytes instead of elements, so a `bf16` tile that asked for element 16 landed on element 8; it now counts elements, as the commit side and the DMA path always did, and the `commit_view_tile` example guards it.
- A tensor that a nested loop body read or aliased from an enclosing scope produced a wrong result; it now lowers as written.
- A write through an `HbmTensorViewMut` covering a whole parameter never reached the caller's tensor; it now lands in place.
- A valid Time Reducer fold with a `Sequential` accumulator was rejected for exceeding the accumulator buffer; the bound now counts only the axis each mode pads, and the error spells out the product it checked.
- A device call the compiler could not translate, a generic `#[device]` entrypoint, and a scalar cast it could not evaluate each surfaced as an internal compiler error; they now report what is wrong.
- A process could not start while chip 0 was busy, even with every other chip idle; it now takes the first free NPU among the chips the host exposes.
- An indirect DMA rejected a multidimensional `validlen`.
- A DSL tactic context was not materialized on a single-chip device.
- The scheduler allocated provenance tensors statically, spending memory nothing read.
- A scalar DRAM to SRAM bias transfer is staged as an aligned single-cell tail, which the DMA engine accepts.

## [v0.4.0]

### Changed
- HBM, DM, and TU tensors now carry an optional address; explicit-address transfers moved to dedicated `*_at` methods (`to_trf_at`, `to_vrf_at`, `to_dm_at`, `to_hbm_at`, `to_dm_pcopy_at`, `commit_at`).

### Added
- `furiosa-mapping`: escaped constant numbers in `m!` and `i!`.

### Fixed
- Fixed secure boot support.

## [v0.3.0]

### Added
- Added `simulation` and `typecheck` backends.

### Changed
- Revised some APIs of virtual ISA.
- `Tensor::reshape` reworked as a `RawTensor` primitive in `furiosa-visa-std`.

### Fixed
- Fixed the binary path to download in `cargo-furiosa-opt`.

## [v0.2.0] - Initial release
