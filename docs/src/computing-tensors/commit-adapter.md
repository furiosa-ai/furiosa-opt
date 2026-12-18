# Commit Adapter

The Commit Adapter applies element-wise transformations to the packet stream before the [Commit Engine](../moving-tensors/commit-engine.md) writes it to DM.
It mirrors the [Fetch Adapter](./fetch-adapter.md) on the output side of the Tensor Unit.

The adapter's stages chain as dedicated `.commit_xxx(...)` methods on the upstream tensor, ending in `.commit(...)` or `.commit_view(...)` for the actual DM write.
A [tag-filtered stream](./vector-engine/filter.md#supported-output-paths) uses `.commit_view(...)` so unwritten destination values are preserved.
[Trimming](#trimming) is the mandatory first stage: `.commit()` / `.commit_view()` are reachable only after `.commit_trim(...)`, so every commit is trimmed first (it is how flit padding is dropped).
After trimming, type casting is optional and available only in the main context.
Generate Mode is a separate sub-context path used internally by `memset` for immediate fills; it does not chain off a `TuTensor`.

- Main pipeline: [Trimming](#trimming) → [Type Casting](#type-casting) (optionally fusing ReLU) → `.commit()`.
- Sub bypass: Generate Mode writes a constant directly for `memset`, without consuming an upstream Tensor Unit stream.

| Operation | Main | Sub |
| --- | --- | --- |
| [Trimming](#trimming) | ✅ | ✅ |
| [Type Casting](#type-casting) (optional fused ReLU) | ✅ | ❌ |
| Generate Mode (internal `memset` path) | ❌ | ✅ |

The type system enforces each context restriction: each stage's method exists on one context's `TuTensor` only.

## Trimming

Stream packets in the Tensor Unit pipeline are always 32-byte *flits* (see [Collect Engine](./collect-engine.md)), but a flit may carry fewer valid elements than its capacity, with trailing elements filled by padding.
Writing the full flit verbatim would clobber DM bytes beyond the valid region with the flit's padding values.

Trimming solves this by writing only the leading `valid_size` elements of each flit to DM, discarding the trailing padding.
The compiler derives `valid_size` from the output tensor mapping.
Users do not set it directly.
`D[valid_size]` must be 8, 16, 24, or 32 bytes (where 32 means no trim).
Trimming adds nearly zero latency.

Trimming is the mandatory first stage of the Commit Adapter, even though not every commit has padding to drop: when `valid_size` is already 32 bytes the flit is fully valid and the trim is a no-op.
It is mandatory because `.commit()` is reachable only after `.commit_trim(...)`, so it anchors the chain and runs ahead of [Type Casting](#type-casting) (main).

```rust,ignore
{{#include ../../../furiosa-opt-std/src/engine/commit_adapter.rs:commit_trim_impl}}
```

`.commit_trim::<OutPacket>()` declares the post-trim packet, and the chained `.commit(...)` then performs the DM write on the trimmed stream.
The two are fully separate.

```rust,ignore
# #![feature(adt_const_params)]
# extern crate furiosa_opt_std;
# use furiosa_opt_std::prelude::*;
axes![M = 4, K = 2, W = 8, N = 16, J = 64];

fn commit_trim_i8_padding<'l, const T: Tu>(
    input: VectorFinalTensor<'l, T, i8, m![1], m![1], m![1], m![M, K], m![W # 32]>,
) -> CommitTrimTensor<'l, T, i8, m![1], m![1], m![1], m![M, K], m![W]> {
    // 8 valid i8 out of 32 padded; OutPacket drops the `# 32` padding.
    input.commit_trim::<m![W]>()
}

fn commit_trim_f32_non_padding<'l, const T: Tu>(
    input: ContractTensor<'l, T, f32, m![1], m![1], m![1], m![M, K], m![W]>,
) -> CommitTrimTensor<'l, T, f32, m![1], m![1], m![1], m![M, K], m![W = 4]> {
    // 4 valid f32 out of 8; OutPacket resizes `W` to 4.
    input.commit_trim::<m![W = 4]>()
}

fn commit_trim_bf16_with_transpose<'l, const T: Tu>(
    input: VectorFinalTensor<'l, T, bf16, m![1], m![1], m![1], m![M, K], m![N]>,
) -> CommitTrimTensor<'l, T, bf16, m![1], m![1], m![1], m![M, K], m![N = 8]> {
    // 8 valid bf16 out of 16; OutPacket resizes `N` to 8.
    input.commit_trim::<m![N = 8]>()
}

fn commit_trim_i4_no_trim<'l, const T: Tu>(
    input: VectorFinalTensor<'l, T, i4, m![1], m![1], m![1], m![M, K], m![J]>,
) -> CommitTrimTensor<'l, T, i4, m![1], m![1], m![1], m![M, K], m![J]> {
    // No trimming; `OutPacket == Packet`.
    input.commit_trim::<m![J]>()
}
#
# fn main() -> Result<(), Error> {
# let mut device = Device::new(Topology { chips: 1, pes: 8 })?;
# let a: VectorFinalTensor<'_, _, i8, m![1], m![1], m![1], m![M, K], m![W # 32]> = VectorFinalTensor::new(&mut device.main, Tensor::zero());
# let _o = commit_trim_i8_padding(a);
# let b: ContractTensor<'_, _, f32, m![1], m![1], m![1], m![M, K], m![W]> = ContractTensor::new(&mut device.main, Tensor::zero());
# let _o = commit_trim_f32_non_padding(b);
# let c: VectorFinalTensor<'_, _, bf16, m![1], m![1], m![1], m![M, K], m![N]> = VectorFinalTensor::new(&mut device.main, Tensor::zero());
# let _o = commit_trim_bf16_with_transpose(c);
# let d: VectorFinalTensor<'_, _, i4, m![1], m![1], m![1], m![M, K], m![J]> = VectorFinalTensor::new(&mut device.main, Tensor::zero());
# let _o = commit_trim_i4_no_trim(d);
#
# Ok(())
# }
```

## Type Casting

`commit_cast::<bf16>()` converts `f32` to `bf16` on the commit path; `commit_cast_relu::<bf16>()` also applies ReLU.

The Vector Engine's [`vector_cast()`](./vector-engine/cast.md) also supports `f32` → `bf16`, but the main and sub contexts share that engine.
Use `commit_cast` in the main context to convert `f32` to `bf16` while the sub context runs Vector Engine operations.

```rust,ignore
{{#include ../../../furiosa-opt-std/src/engine/commit_adapter.rs:commit_cast_impl}}
```

```rust,ignore
# #![feature(adt_const_params)]
# extern crate furiosa_opt_std;
# use furiosa_opt_std::prelude::*;
axes![N = 4, C = 3, H = 4, W = 8];

fn commit_cast_example<'l, const T: Tu>(
    input: ContractTensor<'l, T, f32, m![1], m![1], m![1], m![N, C, H], m![W]>,
) -> CommitCastTensor<'l, T, bf16, m![1], m![1], m![1], m![N, C, H], m![W]> {
    // Cast f32 to bf16 (values preserved), no activation. A real main
    // commit runs `.commit_trim()` first, then `.commit(...)` after.
    // W = 8 f32 elements (32 bytes) stays 8 bf16 elements (16 bytes).
    input.commit_cast::<bf16>()
}

fn commit_cast_relu_example<'l, const T: Tu>(
    input: ContractTensor<'l, T, f32, m![1], m![1], m![1], m![N, C, H], m![W]>,
) -> CommitCastTensor<'l, T, bf16, m![1], m![1], m![1], m![N, C, H], m![W]> {
    // f32 -> bf16 with a fused ReLU: negative values clamped to zero.
    // e.g. [-5.0, -0.1, 0.0, 3.7] -> [0.0, 0.0, 0.0, 3.7]
    input.commit_cast_relu::<bf16>()
}
```


## Generate Mode

Generate Mode fills a whole DM tensor with a constant through `DmTensor::memset(value, &mut device.sub)`.
The fill runs in the sub context and takes a value of the tensor's element type, such as `0` for `i32` or `bf16::from_f32(1.0)` for `bf16`.

It does not fetch from DM and does not consume any upstream Tensor Unit stream.
The constant `value` and the destination are the only inputs; the rest of the Tensor Unit pipeline is bypassed.

Device compilation requires a value that folds to a constant during translation; a runtime value is rejected at translation.
A tile cannot be filled yet, so `memset` is a method of `DmTensor` and not of its views.
Supported element types are `i8`, `i16`, `i32`, `f32`, `bf16`, `f8e4m3`, `f8e5m2`, `i4`, and `f4e2m1`.
Sub-byte regions must be byte-aligned.

