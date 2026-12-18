# Case Study: Skip Loop Bodies at Runtime

A kernel can use a runtime scalar to execute only the useful part of a statically bounded workload.
The host stores the value in `DramScalar<T>`, the kernel loads it into SPM with `to_spm`, and a normal `if` guards the operations that may be skipped.
Alternatively, a loop can end at the runtime value directly, optionally capped by `#[bound(MAX)]`.
The tensor shapes remain compile-time constants.

This pattern fits MoE expert blocks, variable-length batches, and other kernels with a known maximum amount of work and a runtime valid count.

## Guard a Static Loop

The following tested kernel copies the first `active_experts` groups and leaves the remaining output groups zero.

```rust
# #![feature(adt_const_params, proc_macro_hygiene, register_tool)]
# #![register_tool(furiosa_opt)]
# extern crate furiosa_opt_std;
# extern crate tokio;
# use furiosa_opt_std::prelude::*;
axes![Slice = 64, Group = 4, Width = 8];
type Chip = m![1];
type Cluster = m![1];
{{#include ../../../furiosa-opt-examples/src/moe.rs:runtime_work_skipping}}
# #[tokio::main]
# async fn main() -> Result<(), Error> {
#     let mut device = Device::new(bounded_dynamic_expert_loop.topology())?;
#     let input = HostTensor::<i32, m![Slice, Group, Width]>::from_vec(
#         (0..<m![Slice, Group, Width]>::SIZE).map(|value| value as i32),
#     ).to_dram(&mut device.pdma).await?;
#     let active = DramScalar::from_host(2usize, &mut device.pdma).await?;
#     let output = launch(bounded_dynamic_expert_loop, (&mut device, &input, &active)).await?;
#     let output = output.to_host::<m![Slice, Group, Width]>(&mut device.pdma).await?;
#     assert_eq!(output.into_vec().len(), <m![Slice, Group, Width]>::SIZE);
#     Ok(())
# }
```

The loop always has the static bound `Group::SIZE`.
Each iteration compares its `usize` induction variable with the `usize` value loaded from DRAM.
If `active_experts` is zero, every body is skipped; if it is greater than `Group::SIZE`, every body runs.
Initialize any output region that skipped iterations must leave with a defined value, as the example does before the loop.

The same guard can surround Tensor Unit computation.
This excerpt from the tested MoE example runs each expert contraction only when its index is below the runtime count:

```rust
# #![feature(adt_const_params, proc_macro_hygiene, register_tool)]
# #![register_tool(furiosa_opt)]
# extern crate furiosa_opt_std;
# extern crate tokio;
# use furiosa_opt_std::prelude::*;
axes![Slice = 64, Expert = 4, MatmulOut = 8, MatmulRed = 16];
type Chip = m![1];
type Cluster = m![1];
{{#include ../../../furiosa-opt-examples/src/moe.rs:runtime_matmul_guard}}
# #[tokio::main]
# async fn main() -> Result<(), Error> {
#     let mut device = Device::new(bounded_dynamic_matmul.topology())?;
#     let activation = HostTensor::<bf16, m![Slice, MatmulRed]>::from_vec(
#         vec![bf16::from_f32(1.0); <m![Slice, MatmulRed]>::SIZE],
#     ).to_dram(&mut device.pdma).await?;
#     let weight = HostTensor::<bf16, m![Slice, Expert, MatmulOut, MatmulRed]>::from_vec(
#         vec![bf16::from_f32(1.0); <m![Slice, Expert, MatmulOut, MatmulRed]>::SIZE],
#     ).to_dram(&mut device.pdma).await?;
#     let active = DramScalar::from_host(2usize, &mut device.pdma).await?;
#     let output = launch(bounded_dynamic_matmul, (&mut device, &activation, &weight, &active)).await?;
#     let output = output.to_host::<m![Slice, Expert, MatmulOut]>(&mut device.pdma).await?;
#     assert_eq!(output.into_vec().len(), <m![Slice, Expert, MatmulOut]>::SIZE);
#     Ok(())
# }
```

## Pass and Update a Runtime Scalar

Create the scalar through the launch context's PDMA queue, then pass it like another kernel argument:

```rust
# #![feature(adt_const_params, proc_macro_hygiene, register_tool)]
# #![register_tool(furiosa_opt)]
# extern crate furiosa_opt_std;
# extern crate tokio;
# use furiosa_opt_std::prelude::*;
# #[device]
# fn scalar_consumer(device: &mut Device, active: &DramScalar<usize>) {
#     let _active = active.to_spm(&mut device.tdma);
# }
# #[tokio::main]
# async fn main() -> Result<(), Error> {
# let mut device = Device::new(scalar_consumer.topology())?;
let mut active = DramScalar::<usize>::from_host(0, &mut device.pdma).await?;

DramScalar::from_host(3, &mut device.pdma).output(&mut active).await?;
launch(scalar_consumer, (&mut device, &active)).await?;
# Ok(())
# }
```

`from_host` allocates one scalar value in every chip's local DRAM and writes the same value to each copy.
`write` reuses that allocation for a later launch.
Inside the kernel, `to_spm(&mut device.tdma)` stages the value into an SPM scalar visible to device scalar expressions.

`DramScalar` supports `bool`, `i32`, `u32`, `i64`, `u64`, and `usize`.
Use `bool` for a direct on/off guard and `usize` for loop bounds and tensor indices.
The current compiler accepts `usize` runtime scalars only for a 64-bit Rust frontend target and stores them as unsigned 64-bit values.

## Use `if` Inside a Static Loop

Runtime `if` statements are supported, including statement blocks that return no value. Write the
loop over the static maximum and guard its body:

```rust
# struct Expert;
# impl Expert { const SIZE: usize = 4; }
# fn run_expert(_: usize) {}
# fn run_experts(active_experts: usize) {
for expert in 0..Expert::SIZE {
    if expert < active_experts {
        run_expert(expert);
    }
}
# }
```

The loop runs the static maximum number of iterations. When the condition is false, the guarded
Tensor Unit or DMA operations do not run, but evaluating the guard and advancing the loop still
cost time.

General `break` statements are not supported in device functions:

```text
for expert in 0..Expert::SIZE {
    if expert >= active_experts {
        break;
    }
    run_expert(expert);
}
```

## End a Loop at a Runtime Value

Instead of writing the guard, a loop can end at the runtime value directly:

```rust
# #![feature(proc_macro_hygiene, register_tool, stmt_expr_attributes)]
# #![register_tool(furiosa_opt)]
# extern crate furiosa_opt_std;
# extern crate tokio;
# use furiosa_opt_std::prelude::*;
# fn run_expert(_: usize) {}
# #[device]
# fn example(device: &mut Device, active_experts: &DramScalar<usize>) {
#     let active_experts = active_experts.to_spm(&mut device.tdma);
for expert in 0..active_experts {
    run_expert(expert);
}
# }
# #[tokio::main]
# async fn main() -> Result<(), Error> {
#     let mut device = Device::new(example.topology())?;
#     let active_experts = DramScalar::from_host(2usize, &mut device.pdma).await?;
#     launch(example, (&mut device, &active_experts)).await?;
#
#     Ok(())
# }
```

On the device, the body runs exactly `active_experts` times, and a negative end of a signed loop
runs it zero times.

## Bound a Runtime Loop End

`#[bound(MAX)]` declares a compile-time maximum of the runtime end:

```rust
# #![feature(proc_macro_hygiene, register_tool, stmt_expr_attributes)]
# #![register_tool(furiosa_opt)]
# extern crate furiosa_opt_std;
# extern crate tokio;
# use furiosa_opt_std::prelude::*;
# axes![Expert = 4];
# fn run_expert(_: usize) {}
# #[device]
# fn example(device: &mut Device, active_experts: &DramScalar<usize>) {
#     let active_experts = active_experts.to_spm(&mut device.tdma);
#[bound(Expert::SIZE)]
for expert in 0..active_experts {
    run_expert(expert);
}
# }
# #[tokio::main]
# async fn main() -> Result<(), Error> {
#     let mut device = Device::new(example.topology())?;
#     let active_experts = DramScalar::from_host(2usize, &mut device.pdma).await?;
#     launch(example, (&mut device, &active_experts)).await?;
#
#     Ok(())
# }
```

On the device, the body runs as many times as the end says, as without the bound. Keep the end
at or below `MAX`: above it, the device runs the body only `MAX` times, and the CPU backend panics
once the index reaches `MAX`.

`MAX` is a `usize` constant expression of at least 1 and may use generic parameters, such as
`#[bound(Tile::SIZE)]` in a helper generic over `Tile`. It must fit the loop index type, so an
`i32` loop takes at most `i32::MAX`. If the end is known at compile time, it must equal `MAX`, and the
loop runs exactly that many times.

## Unroll a Small Maximum

`#[unroll]` may be applied when the maximum trip count is a small compile-time constant:

```rust
# #![feature(adt_const_params, proc_macro_hygiene, register_tool, stmt_expr_attributes)]
# #![register_tool(furiosa_opt)]
# extern crate furiosa_opt_std;
# extern crate tokio;
# use furiosa_opt_std::prelude::*;
axes![Slice = 64, Group = 4, Width = 8];
type Chip = m![1];
type Cluster = m![1];
{{#include ../../../furiosa-opt-examples/src/moe.rs:unrolled_runtime_work_skipping}}
# #[tokio::main]
# async fn main() -> Result<(), Error> {
#     let mut device = Device::new(unrolled_bounded_dynamic_expert_loop.topology())?;
#     let input = HostTensor::<i32, m![Slice, Group, Width]>::from_vec(
#         (0..<m![Slice, Group, Width]>::SIZE).map(|value| value as i32),
#     ).to_dram(&mut device.pdma).await?;
#     let active = DramScalar::from_host(2usize, &mut device.pdma).await?;
#     let output = launch(unrolled_bounded_dynamic_expert_loop, (&mut device, &input, &active)).await?;
#     let output = output.to_host::<m![Slice, Group, Width]>(&mut device.pdma).await?;
#     assert_eq!(output.into_vec().len(), <m![Slice, Group, Width]>::SIZE);
#     Ok(())
# }
```

With `Group::SIZE = 4`, `#[unroll]` replaces the loop with four copies of its guarded body. The
result behaves like this:

```text
if 0 < active_experts { run_group(0); }
if 1 < active_experts { run_group(1); }
if 2 < active_experts { run_group(2); }
if 3 < active_experts { run_group(3); }
```

`active_experts` is still read at runtime. Unrolling removes the loop control and lets the scheduler
consider operations from different groups together; it does not remove the four runtime checks.

The range must start at zero and end at a nonzero compile-time constant. Add `#[unroll]` to each
level that should be expanded in a nested loop.

There is no compiler threshold for a “small” loop. Generated code grows with the static bound, so a
four-group loop is a reasonable candidate while a 1,024-expert loop should normally remain rolled.
Compare both forms when the trade-off is unclear.
See [Unroll a loop](../scheduling/tuning.md#unroll-a-loop) for the general scheduling trade-offs.

## Create DM Tensors Where They Are Read

The compiler does not use the fact that only one arm of a runtime `if` runs, or that a loop-carried
tensor is unused during part of a trip:

- A DM tensor created before an `if` and read inside it keeps its memory until the `if` ends, even
  in an arm that has already read it for the last time. Reordering the arms does not change this.
- A DM tensor carried through a loop keeps its memory for the whole loop.

If another large tensor needs DM in that range, compilation can fail with a message such as
`Insufficient resources for T35 := Dma.DtoS(T2)`, which names neither the tensor nor the branch or
loop that holds the memory.

In the examples below, `kept`, `other`, and `next` are DRAM inputs, the `out` tensors are DRAM
outputs, and `flag` and `trips` are runtime scalars. `Held` takes 288 KiB per slice, so two of them
do not fit in the 512 KiB of a slice:

```rust
# #![feature(adt_const_params, proc_macro_hygiene, register_tool)]
# #![register_tool(furiosa_opt)]
# extern crate furiosa_opt_std;
# use furiosa_opt_std::prelude::*;
axes![E = 73728];
type Held = DmTensor<i32, m![1], m![1 # 2], m![1 # 256], m![E]>;
# fn main() {}
```

### Load a tensor inside each arm that reads it

`held` is read in both arms, so it keeps its memory until the `if` ends and `scratch` does not fit:

```rust,no_run
# #![feature(adt_const_params, proc_macro_hygiene, register_tool, stmt_expr_attributes)]
# #![register_tool(furiosa_opt)]
# extern crate furiosa_opt_std;
# extern crate tokio;
# use furiosa_opt_std::prelude::*;
# axes![E = 73728];
# type Held = DmTensor<i32, m![1], m![1 # 2], m![1 # 256], m![E]>;
# type Row = DramTensor<i32, m![1], m![E]>;
# #[device]
# fn example(
#     device: &mut Device,
#     flag: &DramScalar<i32>,
#     kept: &Row,
#     other: &Row,
#     out_kept: &mut Row,
#     out_other: &mut Row,
# ) {
#     let flag = flag.to_spm(&mut device.tdma);
// Fails: Insufficient resources
let held: Held = kept.to_dm(&mut device.tdma);
if flag != 0 {
    held.view().to_dram_view(&mut device.tdma, out_kept.view_mut()); // last read in this arm
    let scratch: Held = other.to_dm(&mut device.tdma);
    scratch.view().to_dram_view(&mut device.tdma, out_other.view_mut());
} else {
    held.view().to_dram_view(&mut device.tdma, out_other.view_mut());
}
# }
# #[tokio::main]
# async fn main() -> Result<(), Error> {
#     let mut device = Device::new(example.topology())?;
#     let flag = DramScalar::from_host(1i32, &mut device.pdma).await?;
#     let input: Row = HostTensor::<i32, m![E]>::zero().to_dram(&mut device.pdma).await?;
#     let mut out_kept: Row = HostTensor::<i32, m![E]>::zero().to_dram(&mut device.pdma).await?;
#     let mut out_other: Row = HostTensor::<i32, m![E]>::zero().to_dram(&mut device.pdma).await?;
#     launch(example, (&mut device, &flag, &input, &input, &mut out_kept, &mut out_other)).await?;
#     Ok(())
# }
```

Create the tensor inside each arm that reads it instead:

```rust,no_run
# #![feature(adt_const_params, proc_macro_hygiene, register_tool, stmt_expr_attributes)]
# #![register_tool(furiosa_opt)]
# extern crate furiosa_opt_std;
# extern crate tokio;
# use furiosa_opt_std::prelude::*;
# axes![E = 73728];
# type Held = DmTensor<i32, m![1], m![1 # 2], m![1 # 256], m![E]>;
# type Row = DramTensor<i32, m![1], m![E]>;
# #[device]
# fn example(
#     device: &mut Device,
#     flag: &DramScalar<i32>,
#     kept: &Row,
#     other: &Row,
#     out_kept: &mut Row,
#     out_other: &mut Row,
# ) {
#     let flag = flag.to_spm(&mut device.tdma);
if flag != 0 {
    let held: Held = kept.to_dm(&mut device.tdma);
    held.view().to_dram_view(&mut device.tdma, out_kept.view_mut());
    let scratch: Held = other.to_dm(&mut device.tdma);
    scratch.view().to_dram_view(&mut device.tdma, out_other.view_mut());
} else {
    let held: Held = kept.to_dm(&mut device.tdma);
    held.view().to_dram_view(&mut device.tdma, out_other.view_mut());
}
# }
# #[tokio::main]
# async fn main() -> Result<(), Error> {
#     let mut device = Device::new(example.topology())?;
#     let flag = DramScalar::from_host(1i32, &mut device.pdma).await?;
#     let input: Row = HostTensor::<i32, m![E]>::zero().to_dram(&mut device.pdma).await?;
#     let mut out_kept: Row = HostTensor::<i32, m![E]>::zero().to_dram(&mut device.pdma).await?;
#     let mut out_other: Row = HostTensor::<i32, m![E]>::zero().to_dram(&mut device.pdma).await?;
#     launch(example, (&mut device, &flag, &input, &input, &mut out_kept, &mut out_other)).await?;
#     Ok(())
# }
```

The load appears in both arms, but only one arm runs, so the kernel still issues one DMA. The same
holds for an `if` without `else`. The rewrite applies when the tensor is not read after the `if`,
its source does not change before the arm, and the condition is not computed from it.

### Reuse or reload loop-carried state

`state` is not read between its store to `out` and its next assignment, but it keeps its memory for
the whole loop:

```rust,no_run
# #![feature(adt_const_params, proc_macro_hygiene, register_tool, stmt_expr_attributes)]
# #![register_tool(furiosa_opt)]
# extern crate furiosa_opt_std;
# extern crate tokio;
# use furiosa_opt_std::prelude::*;
# axes![E = 73728];
# type Held = DmTensor<i32, m![1], m![1 # 2], m![1 # 256], m![E]>;
# type Row = DramTensor<i32, m![1], m![E]>;
# #[device]
# fn example(
#     device: &mut Device,
#     trips: &DramScalar<usize>,
#     flag: &DramScalar<i32>,
#     kept: &Row,
#     next: &Row,
#     other: &Row,
#     out: &mut Row,
#     out_other: &mut Row,
# ) {
#     let trips = trips.to_spm(&mut device.tdma);
#     let flag = flag.to_spm(&mut device.tdma);
// Fails: Insufficient resources
let mut state: Held = kept.to_dm(&mut device.tdma);
#[bound(2)]
for _ in 0..trips {
    state.view().to_dram_view(&mut device.tdma, out.view_mut());
    if flag != 0 {
        let scratch: Held = other.to_dm(&mut device.tdma);
        scratch.view().to_dram_view(&mut device.tdma, out_other.view_mut());
    }
    state = next.to_dm(&mut device.tdma);
}
# }
# #[tokio::main]
# async fn main() -> Result<(), Error> {
#     let mut device = Device::new(example.topology())?;
#     let trips = DramScalar::from_host(2usize, &mut device.pdma).await?;
#     let flag = DramScalar::from_host(1i32, &mut device.pdma).await?;
#     let input: Row = HostTensor::<i32, m![E]>::zero().to_dram(&mut device.pdma).await?;
#     let mut out: Row = HostTensor::<i32, m![E]>::zero().to_dram(&mut device.pdma).await?;
#     let mut out_other: Row = HostTensor::<i32, m![E]>::zero().to_dram(&mut device.pdma).await?;
#     let args = (&mut device, &trips, &flag, &input, &input, &input, &mut out, &mut out_other);
#     launch(example, args).await?;
#     Ok(())
# }
```

Writing the next state in place with `next.view().to_dm_view(&mut device.tdma, state.view_mut())`
fails the same way. One of these rewrites makes the loop fit:

- Use the state's buffer as the scratch while the state is not needed. This adds no DMA, but needs
  the scratch to have the state's type, or a reshape of the buffer otherwise:

  ```rust,no_run
  # #![feature(adt_const_params, proc_macro_hygiene, register_tool, stmt_expr_attributes)]
  # #![register_tool(furiosa_opt)]
  # extern crate furiosa_opt_std;
  # extern crate tokio;
  # use furiosa_opt_std::prelude::*;
  # axes![E = 73728];
  # type Held = DmTensor<i32, m![1], m![1 # 2], m![1 # 256], m![E]>;
  # type Row = DramTensor<i32, m![1], m![E]>;
  # #[device]
  # fn example(
  #     device: &mut Device,
  #     trips: &DramScalar<usize>,
  #     flag: &DramScalar<i32>,
  #     kept: &Row,
  #     next: &Row,
  #     other: &Row,
  #     out: &mut Row,
  #     out_other: &mut Row,
  # ) {
  #     let trips = trips.to_spm(&mut device.tdma);
  #     let flag = flag.to_spm(&mut device.tdma);
  #     let mut state: Held = kept.to_dm(&mut device.tdma);
  #     #[bound(2)]
  #     for _ in 0..trips {
  #         state.view().to_dram_view(&mut device.tdma, out.view_mut());
  if flag != 0 {
      other.view().to_dm_view(&mut device.tdma, state.view_mut());
      state.view().to_dram_view(&mut device.tdma, out_other.view_mut());
  }
  next.view().to_dm_view(&mut device.tdma, state.view_mut());
  # }
  # }
  # #[tokio::main]
  # async fn main() -> Result<(), Error> {
  #     let mut device = Device::new(example.topology())?;
  #     let trips = DramScalar::from_host(2usize, &mut device.pdma).await?;
  #     let flag = DramScalar::from_host(1i32, &mut device.pdma).await?;
  #     let input: Row = HostTensor::<i32, m![E]>::zero().to_dram(&mut device.pdma).await?;
  #     let mut out: Row = HostTensor::<i32, m![E]>::zero().to_dram(&mut device.pdma).await?;
  #     let mut out_other: Row = HostTensor::<i32, m![E]>::zero().to_dram(&mut device.pdma).await?;
  #     let args = (&mut device, &trips, &flag, &input, &input, &input, &mut out, &mut out_other);
  #     launch(example, args).await?;
  #     Ok(())
  # }
  ```

- If the next state is already in DRAM, load it at the start of each trip instead of carrying it,
  and peel the first trip if it loads from a different source. This adds no DMA either.
- Otherwise, carry the state in DRAM: store it at the end of each trip and load it at the start of
  the next. This adds one state-sized store and load per trip.
