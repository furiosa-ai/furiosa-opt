//! Kernels for the `DmTensor::memset` fill op.
//!
//! Each kernel loads a DRAM input into a 2-cluster DM region, overwrites the whole region with a
//! typed fill `value` via `dm.memset(..)`, relayouts it (a DM->DM copy that reads the
//! filled region), then writes it back. The input is fully overwritten, so the readback must be the
//! fill value regardless of input: the signal that the fill ran. The relayout reading the
//! just-filled region also pins the in-place fill aliasing (the consumer sees the fill, not the input).
//!
//! Covers the byte-aligned scalars (`i8`, `i16`, `i32`, `f32`, `bf16`, `f8e4m3`, `f8e5m2`) and the
//! sub-byte `i4` and `f4e2m1`. A plain literal fills `i8`/`i16`/`i32`/`f32`, and a scalar
//! constructor fills the custom scalars.
//!
//! The DM region spans the clusters of one execution (`m![1 # 2]`) and uses the
//! `memory_op::dm_relayout` shape (the 2-cluster round-trip `m![A, B]` -> `m![A / 2, A % 2, B]`); `B`
//! is even, so sub-byte in-slice rows are byte-aligned.

use furiosa_opt_std::prelude::*;

axes![
    A = 256, // partitioned rows (2 clusters * 128 slices)
    B = 128  // in-slice payload per row
];

/// DRAM input: a plain `m![A, B]` region.
type In<D> = DramTensor<D, m![1], m![A, B]>;
/// DRAM output: the 2-cluster relayout shape `m![A / 2, A % 2, B]` (`dm_relayout`'s output shape).
type Out<D> = DramTensor<D, m![1], m![A / 2, A % 2, B]>;
/// 2-cluster DM region loaded straight from `In`.
type Dm<D> = DmTensor<D, m![1], m![1 # 2], m![A], m![B]>;
/// The relaid 2-cluster DM whose layout maps cleanly onto `Out`.
type Relaid<D> = DmTensor<D, m![1], m![1 # 2], m![1 # 2, A / 2], m![A % 2, B]>;

/// Fills `dm`, relayouts it (the relayout reads the fill), and writes it back. Shared by every
/// per-type kernel below via its concrete `value`.
macro_rules! memset_kernel {
    ($name:ident, $d:ty, $value:expr) => {
        #[device(chip = 1)]
        pub fn $name(device: &mut Device, input: &In<$d>) -> Out<$d> {
            let mut dm: Dm<$d> = input.to_dm(&mut device.tdma);
            dm.memset($value, &mut device.sub);
            let relaid: Relaid<$d> = dm.to_dm(&mut device.tdma);
            relaid.to_dram(&mut device.tdma)
        }
    };
}

// Zero fill (folds to all-zero element bits).
memset_kernel!(memset_i32_zero, i32, 0);
// Signed custom fill (low byte `0xff`).
memset_kernel!(memset_i8_neg_one, i8, -1);
// 2-byte custom fill.
memset_kernel!(memset_i16_300, i16, 300);
// 4-byte float custom fill.
memset_kernel!(memset_f32_one_half, f32, 1.5);
// A `bf16` that rustc already folded, in an inline `const` block.
memset_kernel!(memset_bf16_one, bf16, const { bf16::from_f32(1.0) });
// `bf16` built at the call by the `bf16::from_f32` primitive.
memset_kernel!(memset_bf16_from_f32, bf16, bf16::from_f32(1.0));
// `bf16` built at the call from its bits by the `bf16::from_bits` primitive: `0x3fc0` is 1.5.
memset_kernel!(memset_bf16_from_bits, bf16, bf16::from_bits(0x3fc0));
// `f8e4m3` built by `f8e4m3::from_f32`.
memset_kernel!(memset_f8e4m3_one, f8e4m3, f8e4m3::from_f32(1.0));
// `f8e5m2` built at the call by the `f8e5m2::from_f32` primitive.
memset_kernel!(memset_f8e5m2_from_f32, f8e5m2, f8e5m2::from_f32(1.5));
// Sub-byte `f4e2m1` built by `f4e2m1::from_f32`: `-3.0` is the code `0xd`, replicated to every
// packed code.
memset_kernel!(memset_f4e2m1_from_f32, f4e2m1, f4e2m1::from_f32(-3.0));
// Sub-byte `i4`: the fill value `-1` is the nibble `0xf`, replicated to every packed code.
memset_kernel!(memset_i4_neg_one, i4, i4::from_i32(-1));
// Explicit in-place aliasing pin (structurally identical: the relayout consumes the fill).
memset_kernel!(memset_alias_bf16, bf16, bf16::from_f32(3.0));

// Every float conversion `<source>::to_<target>`, each filling the target from a source value that
// both formats hold exactly: `bf16` 1.5, `f8e4m3` -3.0, `f8e5m2` 6.0, `f4e2m1` 0.5 (a subnormal).
memset_kernel!(memset_f32_from_bf16, f32, bf16::from_f32(1.5).to_f32());
memset_kernel!(memset_f32_from_f8e4m3, f32, f8e4m3::from_f32(-3.0).to_f32());
memset_kernel!(memset_f32_from_f8e5m2, f32, f8e5m2::from_f32(6.0).to_f32());
memset_kernel!(memset_f32_from_f4e2m1, f32, f4e2m1::from_f32(0.5).to_f32());
memset_kernel!(memset_bf16_from_f8e4m3, bf16, f8e4m3::from_f32(-3.0).to_bf16());
memset_kernel!(memset_bf16_from_f8e5m2, bf16, f8e5m2::from_f32(6.0).to_bf16());
memset_kernel!(memset_bf16_from_f4e2m1, bf16, f4e2m1::from_f32(0.5).to_bf16());
memset_kernel!(memset_f8e4m3_from_bf16, f8e4m3, bf16::from_f32(1.5).to_f8e4m3());
memset_kernel!(memset_f8e4m3_from_f8e5m2, f8e4m3, f8e5m2::from_f32(6.0).to_f8e4m3());
memset_kernel!(memset_f8e4m3_from_f4e2m1, f8e4m3, f4e2m1::from_f32(0.5).to_f8e4m3());
memset_kernel!(memset_f8e5m2_from_bf16, f8e5m2, bf16::from_f32(1.5).to_f8e5m2());
memset_kernel!(memset_f8e5m2_from_f8e4m3, f8e5m2, f8e4m3::from_f32(-3.0).to_f8e5m2());
memset_kernel!(memset_f8e5m2_from_f4e2m1, f8e5m2, f4e2m1::from_f32(0.5).to_f8e5m2());
memset_kernel!(memset_f4e2m1_from_bf16, f4e2m1, bf16::from_f32(1.5).to_f4e2m1());
memset_kernel!(memset_f4e2m1_from_f8e4m3, f4e2m1, f8e4m3::from_f32(-3.0).to_f4e2m1());
memset_kernel!(memset_f4e2m1_from_f8e5m2, f4e2m1, f8e5m2::from_f32(6.0).to_f4e2m1());
