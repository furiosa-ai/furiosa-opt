# Tuning

Tuning is a controlled experiment: preserve correctness, record a baseline, change one supported lever, and compare the same schedule metric before deciding whether to keep the change.


## Control the experiment

Follow this order for every candidate:

1. Run the type-checking path to validate mapping and shape constraints.
2. Run a CPU test with a host oracle, including the relevant boundary cases.
3. Compile the baseline and record its schedule makespan.
4. Change one lever and keep the other inputs fixed. When changing source order, use the same release, shapes, data types, and mappings.
5. Run the same checks and dump the candidate schedule.
6. Keep the change only if correctness still passes and the measured metric improves; otherwise restore the baseline.

Schedule makespan is the primary static metric in this chapter.
Do not report a throughput or cycle improvement without a reproducible schedule comparison or separately documented device evidence.

## Choose one lever

Choose a lever only after diagnosis names the dependency or resource it targets:

- Move an independent load or preload earlier in the kernel to give it a chance to overlap work in another context.
- Change the execution-engine path when the current resource is the bottleneck.
- Change a tile or split shape when the schedule exposes avoidable serial work or an ill-fitting reduction.
- Change a mapping, padding, or transfer boundary when the limiting interval is movement or an address dependency.

The [Moving Tensors](../moving-tensors/index.md), [Computing Tensors](../computing-tensors/index.md), and [Mapping Tensors](../mapping-tensors/index.md) chapters define these choices.

## Unroll a loop

Use `#[unroll]` to expand a small static loop in place, in iteration order.
The fixed scheduler keeps the resulting command order and can overlap commands when their resources and dependencies permit it.

```rust
# #![feature(proc_macro_hygiene, register_tool, stmt_expr_attributes)]
# #![register_tool(furiosa_opt)]
# extern crate furiosa_opt_std;
# extern crate tokio;
# use furiosa_opt_std::prelude::*;
# axes![Group = 4];
# fn consume(_: usize) {}
# #[device]
# fn example(_: &mut Device) {
#[unroll]
for group in 0..Group::SIZE {
    consume(group);
}
# }
# #[tokio::main]
# async fn main() -> Result<(), Error> {
#     let mut device = Device::new(example.topology())?;
#     launch(example, &mut device).await?;
#
#     Ok(())
# }
```

The kernel crate requires `#![feature(proc_macro_hygiene, stmt_expr_attributes)]`.
The loop must start at zero, run at least once, and have a compile-time constant end. `#[unroll]`
fully expands that trip count; there is no source-level partial-unroll factor or hard maximum trip
count. In practice, generated IR and code grow with the trip count, so reserve it for small loops.

A runtime `if` inside the body is supported and is copied into every expanded iteration. A runtime
loop end such as `0..valid_len` is rejected before unrolling because the compiler has no fixed
number of body copies to create.
The loop may be in a device entry point or a helper called by one.
Nested loops are not unrolled automatically.
To unroll every level, add `#[unroll]` to each loop.
A nested loop with its own constant end is supported. An end that depends on an outer loop counter,
such as `for j in 0..i`, is a runtime loop end and is rejected even when the outer loop has
`#[unroll]`; loop construction currently happens before unrolling.

## Double buffering

Double buffering can overlap the next weight group's preload on Sub with the current group's contraction on Main.
The preload and contraction use different TRF halves. Their source order and dependencies determine when they can overlap.

The comparison uses 20 weight groups on one chip with eight PEs.
The makespan is the last scheduled RLIR cycle, and the figures show cycles 4,000 through 8,000.

| Loop form | Current contraction vs. next preload | Makespan |
|---|---:|---:|
| Ordinary rolled loop | 0 cycles | 19,106 cycles |
| Manual two-stage software pipeline | 191 cycles within a pair, 269 between pairs | 16,775 cycles |
| Full unrolling | 269 cycles | 15,477 cycles |

`StoTrf` stages a weight group in the tensor register file (TRF).
The TRF can place one group in each half, but both halves share banks.
See [Register Files: Double Buffering](../computing-tensors/register-files.md#double-buffering) for capacity and address-mode details.
To reproduce the full-unroll trace, compile the example and open its JSON in the [Schedule Viewer](../tools/schedule-viewer.md).

```bash
cargo furiosa-opt compile -p furiosa-opt-examples --exact double_buffering::unrolled_kernel::unrolled \
  --emit schedule -o unrolled.json
```

The numbers in the boxes identify weight groups, and green bands mark measured overlap.

### Ordinary rolled loop

The rolled kernel stages one weight group before contracting it.
In this schedule, the next preload starts when the current contraction ends.

```rust
# #![allow(incomplete_features)]
# #![feature(adt_const_params, proc_macro_hygiene, register_tool)]
# #![register_tool(furiosa_opt)]
# extern crate furiosa_opt_std;
# extern crate tokio;
# use furiosa_opt_std::prelude::*;
# axes![Tok = 16, Red = 64, Out = 8, Group = 20];
{{#include ../../../furiosa-opt-examples/src/double_buffering/rolled_kernel.rs:2:}}
# #[tokio::main]
# async fn main() -> Result<(), Error> {
# let mut device = Device::new(rolled.topology())?;
# let activation = DramTensor::<bf16, m![1], m![Tok, Red]>::new();
# let weight = DramTensor::<bf16, m![1], m![Group, Out, Red]>::new();
# let _output = launch(rolled, (&mut device, &activation, &weight)).await?;
#
#     Ok(())
# }
```

![The rolled loop schedules each StoTrf before its matching contraction without cross-iteration overlap.](../images/loop-unrolling-rolled-schedule.png)

### Manual two-stage software pipeline

The manual pipeline issues two preloads before the two contractions in each loop body.
The first contraction starts while the second preload is still running.

```rust
# #![allow(incomplete_features)]
# #![feature(adt_const_params, proc_macro_hygiene, register_tool)]
# #![register_tool(furiosa_opt)]
# extern crate furiosa_opt_std;
# extern crate tokio;
# use furiosa_opt_std::prelude::*;
# axes![Tok = 16, Red = 64, Out = 8, Group = 20, Pairs = 10];
{{#include ../../../furiosa-opt-examples/src/double_buffering/software_pipelined_kernel.rs:2:}}
# #[tokio::main]
# async fn main() -> Result<(), Error> {
# let mut device = Device::new(software_pipelined.topology())?;
# let activation = DramTensor::<bf16, m![1], m![Tok, Red]>::new();
# let weight = DramTensor::<bf16, m![1], m![Group, Out, Red]>::new();
# let _output = launch(software_pipelined, (&mut device, &activation, &weight)).await?;
#
#     Ok(())
# }
```

![The software-pipelined loop overlaps each current contraction with the next StoTrf.](../images/loop-unrolling-software-pipelined-schedule.png)

### Full unrolling

`#[unroll]` expands the 20 groups in source order.
In the resulting fixed schedule, each contraction except the last starts alongside the next group's preload.

```rust
# #![allow(incomplete_features)]
# #![feature(adt_const_params, proc_macro_hygiene, register_tool)]
# #![register_tool(furiosa_opt)]
# extern crate furiosa_opt_std;
# extern crate tokio;
# use furiosa_opt_std::prelude::*;
# axes![Tok = 16, Red = 64, Out = 8, Group = 20];
{{#include ../../../furiosa-opt-examples/src/double_buffering/unrolled_kernel.rs:2:}}
# #[tokio::main]
# async fn main() -> Result<(), Error> {
# let mut device = Device::new(unrolled.topology())?;
# let activation = DramTensor::<bf16, m![1], m![Tok, Red]>::new();
# let weight = DramTensor::<bf16, m![1], m![Group, Out, Red]>::new();
# let _output = launch(unrolled, (&mut device, &activation, &weight)).await?;
#
#     Ok(())
# }
```

![The unrolled loop overlaps the first contraction with the next iteration's StoTrf.](../images/loop-unrolling-unrolled-schedule.png)
