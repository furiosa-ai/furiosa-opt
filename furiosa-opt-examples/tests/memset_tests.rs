//! Answer-key tests for the `memset` example kernels on the CPU backend.
//!
//! These pin the VISA-level *calculation*: each kernel is launched on the CPU and its readback is
//! checked against a hand-written answer key. Every kernel overwrites a **non-fill** input, so a
//! readback equal to the fill value proves the fill fired (a passthrough would echo the input). The
//! input is `m![A, B]`; the 2-cluster relayout reads it back as `m![A / 2, A % 2, B]` (`OutMap`).

use furiosa_opt_examples::memset::*;
use furiosa_opt_std::prelude::*;

type OutMap = m![A / 2, A % 2, B];

/// Launches a whole-region `memset` kernel on the CPU over a non-fill `$input` and asserts every
/// readback cell equals `$fill`: the answer key for a fill that overwrites the whole region.
macro_rules! whole_region_answer_test {
    ($name:ident, $d:ty, $fn:ident, $input:expr, $fill:expr $(,)?) => {
        #[tokio::test]
        async fn $name() -> eyre::Result<()> {
            let mut device = Device::new($fn.topology())?;
            let input_vals: Vec<$d> = $input;
            let input = HostTensor::<$d, m![A, B]>::from_vec(input_vals)
                .to_dram::<m![1], m![A, B]>(&mut device.pdma)
                .await?;
            let output = launch($fn, (&mut device, &input)).await?;
            let answer: Vec<$d> = std::iter::repeat_n($fill, <OutMap>::SIZE).collect();
            assert_eq!(
                output.to_host::<OutMap>(&mut device.pdma).await?.into_vec(),
                answer
            );

            Ok(())
        }
    };
}

/// A conversion kernel's answer key: a uniform non-fill `$input` and the converted `$fill`.
macro_rules! conversion_answer_test {
    ($name:ident, $d:ty, $fn:ident, $input:expr, $fill:expr) => {
        whole_region_answer_test!($name, $d, $fn, vec![$input; <m![A, B]>::SIZE], $fill);
    };
}

// Zero fill (folds to all-zero element bits).
whole_region_answer_test!(
    test_memset_i32_zero,
    i32,
    memset_i32_zero,
    (1..=<m![A, B]>::SIZE as i32).collect(),
    0,
);
// Signed custom fill (low byte `0xff`).
whole_region_answer_test!(
    test_memset_i8_neg_one,
    i8,
    memset_i8_neg_one,
    (0..<m![A, B]>::SIZE).map(|i| (1 + (i % 50)) as i8).collect(),
    -1,
);
// 2-byte custom fill.
whole_region_answer_test!(
    test_memset_i16_300,
    i16,
    memset_i16_300,
    (0..<m![A, B]>::SIZE).map(|i| (i % 200) as i16).collect(),
    300,
);
// 4-byte float custom fill.
whole_region_answer_test!(
    test_memset_f32_one_half,
    f32,
    memset_f32_one_half,
    (0..<m![A, B]>::SIZE).map(|i| 2.0 + i as f32).collect(),
    1.5,
);
// A `bf16` that rustc already folded, in an inline `const` block.
whole_region_answer_test!(
    test_memset_bf16_one,
    bf16,
    memset_bf16_one,
    (0..<m![A, B]>::SIZE).map(|i| bf16::from_f32(2.0 + i as f32)).collect(),
    bf16::from_f32(1.0),
);
// `bf16` built at the call by `bf16::from_f32`.
whole_region_answer_test!(
    test_memset_bf16_from_f32,
    bf16,
    memset_bf16_from_f32,
    (0..<m![A, B]>::SIZE).map(|i| bf16::from_f32(2.0 + i as f32)).collect(),
    bf16::from_f32(1.0),
);
// `f8e4m3` built by `f8e4m3::from_f32`.
whole_region_answer_test!(
    test_memset_f8e4m3_one,
    f8e4m3,
    memset_f8e4m3_one,
    (0..<m![A, B]>::SIZE).map(|_| f8e4m3::from_f32(2.0)).collect(),
    f8e4m3::from_f32(1.0),
);
// `bf16` built from its bits by `bf16::from_bits`: `0x3fc0` is 1.5.
whole_region_answer_test!(
    test_memset_bf16_from_bits,
    bf16,
    memset_bf16_from_bits,
    (0..<m![A, B]>::SIZE).map(|i| bf16::from_f32(2.0 + i as f32)).collect(),
    bf16::from_f32(1.5),
);
// `f8e5m2` built at the call by `f8e5m2::from_f32`.
whole_region_answer_test!(
    test_memset_f8e5m2_from_f32,
    f8e5m2,
    memset_f8e5m2_from_f32,
    (0..<m![A, B]>::SIZE).map(|_| f8e5m2::from_f32(2.0)).collect(),
    f8e5m2::from_f32(1.5),
);
// Sub-byte `f4e2m1` built by `f4e2m1::from_f32`: every cell decodes to -3.0 (the code `0xd`).
whole_region_answer_test!(
    test_memset_f4e2m1_from_f32,
    f4e2m1,
    memset_f4e2m1_from_f32,
    (0..<m![A, B]>::SIZE)
        .map(|i| f4e2m1::from_bits((i % 7) as u8))
        .collect(),
    f4e2m1::from_bits(0xd),
);
// Sub-byte `i4`: the fill value `-1` is the nibble `0xf`, so every cell decodes to -1.
whole_region_answer_test!(
    test_memset_i4_neg_one,
    i4,
    memset_i4_neg_one,
    (0..<m![A, B]>::SIZE).map(|i| i4::from_i32((i % 7) as i32)).collect(),
    i4::from_i32(-1),
);
// In-place aliasing: the relayout consumes the fill, so the readback is all-`3.0`.
whole_region_answer_test!(
    test_memset_alias_bf16,
    bf16,
    memset_alias_bf16,
    (0..<m![A, B]>::SIZE).map(|_| bf16::from_f32(1.0)).collect(),
    bf16::from_f32(3.0),
);

// Every float conversion reads back its source value, which the target holds exactly.
conversion_answer_test!(test_memset_f32_from_bf16, f32, memset_f32_from_bf16, 2.0, 1.5);
conversion_answer_test!(test_memset_f32_from_f8e4m3, f32, memset_f32_from_f8e4m3, 2.0, -3.0);
conversion_answer_test!(test_memset_f32_from_f8e5m2, f32, memset_f32_from_f8e5m2, 2.0, 6.0);
conversion_answer_test!(test_memset_f32_from_f4e2m1, f32, memset_f32_from_f4e2m1, 2.0, 0.5);
conversion_answer_test!(
    test_memset_bf16_from_f8e4m3,
    bf16,
    memset_bf16_from_f8e4m3,
    bf16::from_f32(2.0),
    bf16::from_f32(-3.0)
);
conversion_answer_test!(
    test_memset_bf16_from_f8e5m2,
    bf16,
    memset_bf16_from_f8e5m2,
    bf16::from_f32(2.0),
    bf16::from_f32(6.0)
);
conversion_answer_test!(
    test_memset_bf16_from_f4e2m1,
    bf16,
    memset_bf16_from_f4e2m1,
    bf16::from_f32(2.0),
    bf16::from_f32(0.5)
);
conversion_answer_test!(
    test_memset_f8e4m3_from_bf16,
    f8e4m3,
    memset_f8e4m3_from_bf16,
    f8e4m3::from_f32(2.0),
    f8e4m3::from_f32(1.5)
);
conversion_answer_test!(
    test_memset_f8e4m3_from_f8e5m2,
    f8e4m3,
    memset_f8e4m3_from_f8e5m2,
    f8e4m3::from_f32(2.0),
    f8e4m3::from_f32(6.0)
);
conversion_answer_test!(
    test_memset_f8e4m3_from_f4e2m1,
    f8e4m3,
    memset_f8e4m3_from_f4e2m1,
    f8e4m3::from_f32(2.0),
    f8e4m3::from_f32(0.5)
);
conversion_answer_test!(
    test_memset_f8e5m2_from_bf16,
    f8e5m2,
    memset_f8e5m2_from_bf16,
    f8e5m2::from_f32(2.0),
    f8e5m2::from_f32(1.5)
);
conversion_answer_test!(
    test_memset_f8e5m2_from_f8e4m3,
    f8e5m2,
    memset_f8e5m2_from_f8e4m3,
    f8e5m2::from_f32(2.0),
    f8e5m2::from_f32(-3.0)
);
conversion_answer_test!(
    test_memset_f8e5m2_from_f4e2m1,
    f8e5m2,
    memset_f8e5m2_from_f4e2m1,
    f8e5m2::from_f32(2.0),
    f8e5m2::from_f32(0.5)
);
conversion_answer_test!(
    test_memset_f4e2m1_from_bf16,
    f4e2m1,
    memset_f4e2m1_from_bf16,
    f4e2m1::from_f32(2.0),
    f4e2m1::from_f32(1.5)
);
conversion_answer_test!(
    test_memset_f4e2m1_from_f8e4m3,
    f4e2m1,
    memset_f4e2m1_from_f8e4m3,
    f4e2m1::from_f32(2.0),
    f4e2m1::from_f32(-3.0)
);
conversion_answer_test!(
    test_memset_f4e2m1_from_f8e5m2,
    f4e2m1,
    memset_f4e2m1_from_f8e5m2,
    f4e2m1::from_f32(2.0),
    f4e2m1::from_f32(6.0)
);
