use super::*;

#[device(chip = 1)]
pub fn ve_elementwise_fxp_const(
    device: &mut Device,
    input: &DramTensor<i32, Chip, m![A]>,
) -> DramTensor<i32, Chip, m![A]> {
    let input_dm = input.to_dm::<Cluster, m![A / 2], m![A % 2]>(&mut device.tdma);

    let result: DmTensor<i32, Chip, Cluster, m![A / 2], m![A % 2]> = device
        .main
        .begin(input_dm.view())
        .fetch::<m![1], m![A % 2]>()
        .fetch_cast::<i32>()
        .collect::<m![1], m![A % 2 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, 100)
        .vector_final()
        .commit_trim::<m![A % 2]>()
        .commit();

    result.to_dram(&mut device.tdma)
}

#[device(chip = 1)]
pub fn ve_elementwise_arith_right_shift_round(
    device: &mut Device,
    input: &DramTensor<i32, Chip, m![A]>,
) -> DramTensor<i32, Chip, m![A]> {
    let input_dm = input.to_dm::<Cluster, m![A / 2], m![A % 2]>(&mut device.tdma);

    let result: DmTensor<i32, Chip, Cluster, m![A / 2], m![A % 2]> = device
        .main
        .begin(input_dm.view())
        .fetch::<m![1], m![A % 2]>()
        .fetch_cast::<i32>()
        .collect::<m![1], m![A % 2 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::ArithRightShiftRound, 2)
        .vector_final()
        .commit_trim::<m![A % 2]>()
        .commit();

    result.to_dram(&mut device.tdma)
}

#[device(chip = 1)]
pub fn ve_elementwise_full_pipeline(
    device: &mut Device,
    input: &DramTensor<i32, Chip, m![A]>,
) -> DramTensor<i32, Chip, m![A]> {
    let input_dm = input.to_dm::<Cluster, m![A / 2], m![A % 2]>(&mut device.tdma);

    let result: DmTensor<i32, Chip, Cluster, m![A / 2], m![A % 2]> = device
        .main
        .begin(input_dm.view())
        .fetch::<m![1], m![A % 2]>()
        .fetch_cast::<i32>()
        .collect::<m![1], m![A % 2 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, 100)
        .vector_fxp_to_fp(31)
        .vector_narrow_trim::<m![A % 2 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 2.5f32)
        .vector_widen_pad::<m![A % 2 # 8]>()
        .vector_fp_to_fxp(31)
        .vector_clip(ClipBinaryOpI32::Max, 0)
        .vector_clip(ClipBinaryOpI32::Min, 1000)
        .vector_final()
        .commit_trim::<m![A % 2]>()
        .commit();

    result.to_dram(&mut device.tdma)
}

/// Exercises the scalar float `Neg` lowering on the const-fold path.
///
/// `-offset` is a genuine MIR `Neg`, the same shape as LayerNorm/RMSNorm mean-centering
/// `x + (-mean)`. The driver compiles device fns at `-Zmir-opt-level=0`, so `-offset` over a
/// named f32 binding stays a `Rvalue::UnaryOp(Neg)` in MIR. Its operand is the literal `100.0`,
/// so it const-folds to the immediate `F32(-100.0)`, and `vector_fp_binary(AddF, -offset)`
/// computes `x - 100.0` per element. (A non-constant float negate would instead lower to the
/// faithful unary `NegF` sign-flip, never `0.0 - x`; that arm is unit-tested in `eval.rs`.)
#[device(chip = 1)]
pub fn ve_elementwise_neg_offset_f32(
    device: &mut Device,
    input: &DramTensor<f32, Chip, m![A]>,
) -> DramTensor<f32, Chip, m![A]> {
    let input_dm = input.to_dm::<Cluster, m![A / 2], m![A % 2]>(&mut device.tdma);

    let offset = 100.0f32;
    let neg_offset = -offset;

    let result: DmTensor<f32, Chip, Cluster, m![A / 2], m![A % 2]> = device
        .main
        .begin(input_dm.view())
        .fetch::<m![1], m![A % 2]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![A % 2 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![A % 2 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, neg_offset)
        .vector_widen_pad::<m![A % 2 # 8]>()
        .vector_final()
        .commit_trim::<m![A % 2]>()
        .commit();

    result.to_dram(&mut device.tdma)
}

/// `|x|` on `f32` by bit masking: clear the sign bit, no float ALU involved.
///
/// `BitAnd` runs on an `f32` stream too, but its operand would then have to be an `f32`, so the mask
/// would read as the NaN `f32::from_bits(0x7fff_ffff)`. Reading the stream as `i32` keeps the mask a
/// plain integer literal, and the two `vector_reinterpret` calls cost nothing: no instruction, no ALU,
/// no stage.
#[device(chip = 1)]
pub fn ve_elementwise_reinterpret_abs_f32(
    device: &mut Device,
    input: &DramTensor<f32, Chip, m![A]>,
) -> DramTensor<f32, Chip, m![A]> {
    let input_dm = input.to_dm::<Cluster, m![A / 2], m![A % 2]>(&mut device.tdma);

    let result: DmTensor<f32, Chip, Cluster, m![A / 2], m![A % 2]> = device
        .main
        .begin(input_dm.view())
        .fetch::<m![1], m![A % 2]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![A % 2 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_reinterpret::<i32>()
        .vector_logic(LogicBinaryOpI32::BitAnd, 0x7fff_ffff)
        .vector_reinterpret::<f32>()
        .vector_final()
        .commit_trim::<m![A % 2]>()
        .commit();

    result.to_dram(&mut device.tdma)
}

/// `min(|x| * 2, 100.0)` with the doubling done as `exponent += 1` on the bit pattern, to exercise
/// several reinterprets in one pass.
///
/// Four `vector_reinterpret` calls across three dtype-tagged clusters (Logic and Fxp read `i32`, Clip
/// reads `f32`). The `f32` round trip in the middle is deliberately redundant: reinterprets carry no
/// hardware, so consecutive ones must collapse rather than each cost something.
#[device(chip = 1)]
pub fn ve_elementwise_reinterpret_chain_f32(
    device: &mut Device,
    input: &DramTensor<f32, Chip, m![A]>,
) -> DramTensor<f32, Chip, m![A]> {
    let input_dm = input.to_dm::<Cluster, m![A / 2], m![A % 2]>(&mut device.tdma);

    let result: DmTensor<f32, Chip, Cluster, m![A / 2], m![A % 2]> = device
        .main
        .begin(input_dm.view())
        .fetch::<m![1], m![A % 2]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![A % 2 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_reinterpret::<i32>()
        .vector_logic(LogicBinaryOpI32::BitAnd, 0x7fff_ffff)
        .vector_reinterpret::<f32>()
        .vector_reinterpret::<i32>()
        .vector_fxp(FxpBinaryOp::AddFxp, 1 << 23)
        .vector_reinterpret::<f32>()
        .vector_clip(ClipBinaryOpF32::Min, 100.0f32)
        .vector_final()
        .commit_trim::<m![A % 2]>()
        .commit();

    result.to_dram(&mut device.tdma)
}

#[device(chip = 1)]
pub fn ve_elementwise_stash_f32(
    device: &mut Device,
    input: &DramTensor<f32, Chip, m![A]>,
) -> DramTensor<f32, Chip, m![A]> {
    let input_dm = input.to_dm::<Cluster, m![A / 2], m![A % 2]>(&mut device.tdma);

    let result: DmTensor<f32, Chip, Cluster, m![A / 2], m![A % 2]> = device
        .main
        .begin(input_dm.view())
        .fetch::<m![1], m![A % 2]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![A % 2 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_stash()
        .vector_narrow_trim::<m![A % 2 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 2.0f32)
        .vector_widen_pad::<m![A % 2 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, Stash)
        .vector_final()
        .commit_trim::<m![A % 2]>()
        .commit();

    result.to_dram(&mut device.tdma)
}

/// i32 stash example: stash input, multiply by 2, then max with stashed value
#[device(chip = 1)]
pub fn ve_elementwise_stash_i32(
    device: &mut Device,
    input: &DramTensor<i32, Chip, m![A]>,
) -> DramTensor<i32, Chip, m![A]> {
    let input_dm = input.to_dm::<Cluster, m![A / 2], m![A % 2]>(&mut device.tdma);

    let result: DmTensor<i32, Chip, Cluster, m![A / 2], m![A % 2]> = device
        .main
        .begin(input_dm.view())
        .fetch::<m![1], m![A % 2]>()
        .fetch_cast::<i32>()
        .collect::<m![1], m![A % 2 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_stash()
        .vector_fxp(FxpBinaryOp::MulInt, 2)
        .vector_clip(ClipBinaryOpI32::Max, Stash)
        .vector_final()
        .commit_trim::<m![A % 2]>()
        .commit();

    result.to_dram(&mut device.tdma)
}

macro_rules! define_elementwise_fp_unary {
    ($name:ident, $op:expr) => {
        #[device(chip = 1)]
        pub fn $name(
            device: &mut Device,
            input: &DramTensor<f32, Chip, m![A]>,
        ) -> DramTensor<f32, Chip, m![A]> {
            let input_dm = input.to_dm::<Cluster, m![A / 2], m![A % 2]>(&mut device.tdma);

            let result: DmTensor<f32, Chip, Cluster, m![A / 2], m![A % 2]> = device
                .main
                .begin(input_dm.view())
                .fetch::<m![1], m![A % 2]>()
                .fetch_cast::<f32>()
                .collect::<m![1], m![A % 2 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_trim::<m![A % 2 # 4]>()
                .vector_fp_unary($op)
                .vector_widen_pad::<m![A % 2 # 8]>()
                .vector_final()
                .commit_trim::<m![A % 2]>()
                .commit();

            result.to_dram(&mut device.tdma)
        }
    };
}

define_elementwise_fp_unary!(ve_elementwise_fp_unary, FpUnaryOp::Exp);
define_elementwise_fp_unary!(ve_elementwise_neg_exp, FpUnaryOp::NegExp);
define_elementwise_fp_unary!(ve_elementwise_sqrt, FpUnaryOp::Sqrt);
define_elementwise_fp_unary!(ve_elementwise_tanh, FpUnaryOp::Tanh);
define_elementwise_fp_unary!(ve_elementwise_sigmoid, FpUnaryOp::Sigmoid);
define_elementwise_fp_unary!(ve_elementwise_erf, FpUnaryOp::Erf);
define_elementwise_fp_unary!(ve_elementwise_log, FpUnaryOp::Log);
define_elementwise_fp_unary!(ve_elementwise_sin, FpUnaryOp::Sin);
define_elementwise_fp_unary!(ve_elementwise_cos, FpUnaryOp::Cos);

#[device(chip = 1)]
pub fn ve_elementwise_fp_binary_with_mode(
    device: &mut Device,
    input: &DramTensor<f32, Chip, m![A]>,
) -> DramTensor<f32, Chip, m![A]> {
    let input_dm = input.to_dm::<Cluster, m![A / 2], m![A % 2]>(&mut device.tdma);

    let result: DmTensor<f32, Chip, Cluster, m![A / 2], m![A % 2]> = device
        .main
        .begin(input_dm.view())
        .fetch::<m![1], m![A % 2]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![A % 2 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![A % 2 # 4]>()
        .vector_fp_binary_with_mode(FpBinaryOp::SubF, BinaryArgMode::Mode10, 2.0f32)
        .vector_widen_pad::<m![A % 2 # 8]>()
        .vector_final()
        .commit_trim::<m![A % 2]>()
        .commit();

    result.to_dram(&mut device.tdma)
}

#[device(chip = 1)]
pub fn ve_elementwise_fp_ternary_with_mode(
    device: &mut Device,
    input: &DramTensor<f32, Chip, m![A]>,
) -> DramTensor<f32, Chip, m![A]> {
    let input_dm = input.to_dm::<Cluster, m![A / 2], m![A % 2]>(&mut device.tdma);

    let result: DmTensor<f32, Chip, Cluster, m![A / 2], m![A % 2]> = device
        .main
        .begin(input_dm.view())
        .fetch::<m![1], m![A % 2]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![A % 2 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![A % 2 # 4]>()
        .vector_fp_ternary_with_mode(FpTernaryOp::FmaF, TernaryArgMode::Mode120, (2.0f32, 1.0f32))
        .vector_widen_pad::<m![A % 2 # 8]>()
        .vector_final()
        .commit_trim::<m![A % 2]>()
        .commit();

    result.to_dram(&mut device.tdma)
}

#[device(chip = 1)]
pub fn ve_elementwise_logic_with_mode(
    device: &mut Device,
    input: &DramTensor<i32, Chip, m![A]>,
) -> DramTensor<i32, Chip, m![A]> {
    let input_dm = input.to_dm::<Cluster, m![A / 2], m![A % 2]>(&mut device.tdma);

    let result: DmTensor<i32, Chip, Cluster, m![A / 2], m![A % 2]> = device
        .main
        .begin(input_dm.view())
        .fetch::<m![1], m![A % 2]>()
        .fetch_cast::<i32>()
        .collect::<m![1], m![A % 2 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic_with_mode(LogicBinaryOpI32::BitXor, BinaryArgMode::Mode11, 0xff)
        .vector_final()
        .commit_trim::<m![A % 2]>()
        .commit();

    result.to_dram(&mut device.tdma)
}

#[device(chip = 1)]
pub fn ve_elementwise_fxp_with_mode(
    device: &mut Device,
    input: &DramTensor<i32, Chip, m![A]>,
) -> DramTensor<i32, Chip, m![A]> {
    let input_dm = input.to_dm::<Cluster, m![A / 2], m![A % 2]>(&mut device.tdma);

    let result: DmTensor<i32, Chip, Cluster, m![A / 2], m![A % 2]> = device
        .main
        .begin(input_dm.view())
        .fetch::<m![1], m![A % 2]>()
        .fetch_cast::<i32>()
        .collect::<m![1], m![A % 2 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp_with_mode(FxpBinaryOp::SubFxp, BinaryArgMode::Mode10, 7)
        .vector_final()
        .commit_trim::<m![A % 2]>()
        .commit();

    result.to_dram(&mut device.tdma)
}

#[device(chip = 1)]
pub fn ve_elementwise_fp_div_with_mode(
    device: &mut Device,
    input: &DramTensor<f32, Chip, m![A]>,
) -> DramTensor<f32, Chip, m![A]> {
    let input_dm = input.to_dm::<Cluster, m![A / 2], m![A % 2]>(&mut device.tdma);

    let result: DmTensor<f32, Chip, Cluster, m![A / 2], m![A % 2]> = device
        .main
        .begin(input_dm.view())
        .fetch::<m![1], m![A % 2]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![A % 2 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![A % 2 # 4]>()
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 2.0f32)
        .vector_widen_pad::<m![A % 2 # 8]>()
        .vector_final()
        .commit_trim::<m![A % 2]>()
        .commit();

    result.to_dram(&mut device.tdma)
}

#[device(chip = 1)]
pub fn ve_elementwise_clip_with_mode(
    device: &mut Device,
    input: &DramTensor<i32, Chip, m![A]>,
) -> DramTensor<i32, Chip, m![A]> {
    let input_dm = input.to_dm::<Cluster, m![A / 2], m![A % 2]>(&mut device.tdma);

    let result: DmTensor<i32, Chip, Cluster, m![A / 2], m![A % 2]> = device
        .main
        .begin(input_dm.view())
        .fetch::<m![1], m![A % 2]>()
        .fetch_cast::<i32>()
        .collect::<m![1], m![A % 2 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip_with_mode(ClipBinaryOpI32::AddFxp, BinaryArgMode::Mode11, 3)
        .vector_final()
        .commit_trim::<m![A % 2]>()
        .commit();

    result.to_dram(&mut device.tdma)
}

#[device(chip = 1)]
pub fn ve_group_pair_fp_zip_with_mode(
    device: &mut Device,
    lhs: &DramTensor<f32, Chip, m![A]>,
    rhs: &DramTensor<f32, Chip, m![A]>,
) -> DramTensor<f32, Chip, m![A]> {
    let lhs_dm = lhs.to_dm::<Cluster, m![A / 2], m![A % 2]>(&mut device.tdma);
    let rhs_dm = rhs.to_dm::<Cluster, m![A / 2], m![A % 2]>(&mut device.tdma);

    let result: DmTensor<f32, Chip, Cluster, m![A / 2], m![A % 2]> = device
        .main
        .begin_interleaved::<I, _, _, _, _, _>(lhs_dm.view(), rhs_dm.view())
        .fetch::<m![I], m![A % 2]>()
        .fetch_cast::<f32>()
        .collect::<m![I], m![A % 2 # 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<I, m![1]>()
        .vector_narrow_split::<m![1 # 2], m![A % 2 # 4]>()
        .vector_fp_zip_with_mode(FpBinaryOp::SubF, BinaryArgMode::Mode10)
        .vector_widen_concat::<m![1], m![A % 2 # 8]>()
        .vector_final()
        .commit_trim::<m![A % 2]>()
        .commit();

    result.to_dram(&mut device.tdma)
}

// Stash at fxp stage, read at clip stage (i32 -> i32)
// input * 2, then max(result, stashed_input)
#[device(chip = 1)]
pub fn ve_stash_fxp_fxp(device: &mut Device, input: &DramTensor<i32, Chip, m![A]>) -> DramTensor<i32, Chip, m![A]> {
    let input_dm = input.to_dm::<Cluster, m![A / 2], m![A % 2]>(&mut device.tdma);

    let result: DmTensor<i32, Chip, Cluster, m![A / 2], m![A % 2]> = device
        .main
        .begin(input_dm.view())
        .fetch::<m![1], m![A % 2]>()
        .fetch_cast::<i32>()
        .collect::<m![1], m![A % 2 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_stash()
        .vector_fxp(FxpBinaryOp::MulInt, 2)
        .vector_clip(ClipBinaryOpI32::Max, Stash)
        .vector_final()
        .commit_trim::<m![A % 2]>()
        .commit();

    result.to_dram(&mut device.tdma)
}

/// `2|x|` on `f32`, with the stash written after a reinterpret.
///
/// The stash takes the scalar the stream carries at the write, so a `vector_reinterpret` in front of it
/// decides what gets stashed: the mask runs on the `i32` view, the stream goes back to `f32`, and only
/// then is the value stashed, so the `f32` clip can read it. Stashing before the reinterpret instead
/// would leave an `i32` stash that no `f32` op can read.
///
/// The stash also reads with `Add` here rather than `max`, which is what makes the write's capture
/// point observable at all: `max(|x|, x)` is `|x|` whichever of the two the cache holds.
#[device(chip = 1)]
pub fn ve_stash_after_reinterpret_f32(
    device: &mut Device,
    input: &DramTensor<f32, Chip, m![A]>,
) -> DramTensor<f32, Chip, m![A]> {
    let input_dm = input.to_dm::<Cluster, m![A / 2], m![A % 2]>(&mut device.tdma);

    let result: DmTensor<f32, Chip, Cluster, m![A / 2], m![A % 2]> = device
        .main
        .begin(input_dm.view())
        .fetch::<m![1], m![A % 2]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![A % 2 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_reinterpret::<i32>()
        .vector_logic(LogicBinaryOpI32::BitAnd, 0x7fff_ffff) // |x|, masked as an i32
        .vector_reinterpret::<f32>()
        .vector_stash() // the stash takes f32, the scalar the stream carries here
        .vector_clip(ClipBinaryOpF32::Add, Stash) // |x| + |x|
        .vector_final()
        .commit_trim::<m![A % 2]>()
        .commit();

    result.to_dram(&mut device.tdma)
}

// A value computed in the 4-way region reaches the stash by widening first: the widen itself
// holds no write indexer, so the write rides the first clip op and the read the second, both
// 8-way. `2 * max(2x, 0)`.
#[device(chip = 1)]
pub fn ve_stash_after_widen_f32(
    device: &mut Device,
    input: &DramTensor<f32, Chip, m![A]>,
) -> DramTensor<f32, Chip, m![A]> {
    let input_dm = input.to_dm::<Cluster, m![A / 2], m![A % 2]>(&mut device.tdma);

    let result: DmTensor<f32, Chip, Cluster, m![A / 2], m![A % 2]> = device
        .main
        .begin(input_dm.view())
        .fetch::<m![1], m![A % 2]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![A % 2 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![A % 2 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 2.0f32)
        .vector_widen_pad::<m![A % 2 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, 0.0f32)
        .vector_stash()
        .vector_clip(ClipBinaryOpF32::Add, Stash)
        .vector_final()
        .commit_trim::<m![A % 2]>()
        .commit();

    result.to_dram(&mut device.tdma)
}

#[device(chip = 1)]
pub fn ve_elementwise_logic(device: &mut Device, input: &DramTensor<i32, Chip, m![A]>) -> DramTensor<i32, Chip, m![A]> {
    let input_dm = input.to_dm::<Cluster, m![A / 2], m![A % 2]>(&mut device.tdma);

    let result: DmTensor<i32, Chip, Cluster, m![A / 2], m![A % 2]> = device
        .main
        .begin(input_dm.view())
        .fetch::<m![1], m![A % 2]>()
        .fetch_cast::<i32>()
        .collect::<m![1], m![A % 2 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, 0xFF)
        .vector_logic(LogicBinaryOpI32::BitOr, 0x100)
        .vector_final()
        .commit_trim::<m![A % 2]>()
        .commit();

    result.to_dram(&mut device.tdma)
}

#[device(chip = 1)]
pub fn ve_elementwise_vrf(
    device: &mut Device,
    input: &DramTensor<i32, Chip, m![A, B]>,
    vrf_data: &DramTensor<i32, Chip, m![B]>,
) -> DramTensor<i32, Chip, m![A, B]> {
    let input_intermediate: DramTensor<i32, Chip, m![B, A]> = input.to_dram(&mut device.tdma);
    let input_dm = input_intermediate.to_dm::<Cluster, m![A / 2], m![B, A % 2]>(&mut device.tdma);
    let vrf_dm = vrf_data.to_dm::<Cluster, m![A / 2], m![B]>(&mut device.tdma);

    let vrf: VrfTensor<i32, Chip, Cluster, m![A / 2], m![B]> = device
        .sub
        .begin(vrf_dm.view())
        .fetch::<m![1], m![B]>()
        .fetch_cast::<i32>()
        .collect::<m![B / 8], m![B % 8]>()
        .to_vrf();

    let result: DmTensor<i32, Chip, Cluster, m![A / 2], m![B, A % 2]> = device
        .main
        .begin(input_dm.view())
        .fetch::<m![B], m![A % 2]>()
        .fetch_cast::<i32>()
        .collect::<m![B], m![A % 2 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, vrf.view())
        .vector_final()
        .commit_trim::<m![A % 2]>()
        .commit();

    result.to_dram(&mut device.tdma)
}

#[device(chip = 1)]
pub fn ve_elementwise_multi_vrf(
    device: &mut Device,
    input: &DramTensor<i32, Chip, m![A, B]>,
    vrf_data1: &DramTensor<i32, Chip, m![B]>,
    vrf_data2: &DramTensor<i32, Chip, m![B]>,
) -> DramTensor<i32, Chip, m![A, B]> {
    let input_intermediate: DramTensor<i32, Chip, m![B, A]> = input.to_dram(&mut device.tdma);
    let input_dm = input_intermediate.to_dm::<Cluster, m![A / 2], m![B, A % 2]>(&mut device.tdma);
    let vrf_dm1 = vrf_data1.to_dm::<Cluster, m![A / 2], m![B]>(&mut device.tdma);
    let vrf_dm2 = vrf_data2.to_dm::<Cluster, m![A / 2], m![B]>(&mut device.tdma);

    let vrf1: VrfTensor<i32, Chip, Cluster, m![A / 2], m![B]> = device
        .sub
        .begin(vrf_dm1.view())
        .fetch::<m![1], m![B]>()
        .fetch_cast::<i32>()
        .collect::<m![B / 8], m![B % 8]>()
        .to_vrf();

    let vrf2: VrfTensor<i32, Chip, Cluster, m![A / 2], m![B]> = device
        .sub
        .begin(vrf_dm2.view())
        .fetch::<m![1], m![B]>()
        .fetch_cast::<i32>()
        .collect::<m![B / 8], m![B % 8]>()
        .to_vrf();

    let result: DmTensor<i32, Chip, Cluster, m![A / 2], m![B, A % 2]> = device
        .main
        .begin(input_dm.view())
        .fetch::<m![B], m![A % 2]>()
        .fetch_cast::<i32>()
        .collect::<m![B], m![A % 2 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, vrf1.view())
        .vector_fxp(FxpBinaryOp::MulInt, vrf2.view())
        .vector_clip(ClipBinaryOpI32::AddFxp, vrf1.view())
        .vector_final()
        .commit_trim::<m![A % 2]>()
        .commit();

    result.to_dram(&mut device.tdma)
}

/// Reads VRF inputs in x, y, x order in one vector-engine chain.
#[device(chip = 1)]
pub fn ve_vrf_read_many_f32(
    device: &mut Device,
    input: &DramTensor<f32, Chip, m![A]>,
    vrf_data1: &DramTensor<f32, Chip, m![A]>,
    vrf_data2: &DramTensor<f32, Chip, m![A]>,
) -> DramTensor<f32, Chip, m![A]> {
    let input_dm = input.to_dm::<Cluster, m![A / 2], m![A % 2]>(&mut device.tdma);
    let vrf_dm1 = vrf_data1.to_dm::<Cluster, m![A / 2], m![A % 2]>(&mut device.tdma);
    let vrf_dm2 = vrf_data2.to_dm::<Cluster, m![A / 2], m![A % 2]>(&mut device.tdma);

    let x_vrf: VrfTensor<f32, Chip, Cluster, m![A / 2], m![A % 2 # 8]> = device
        .sub
        .begin(vrf_dm1.view())
        .fetch::<m![1], m![A % 2]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![A % 2 # 8]>()
        .to_vrf();

    let y_vrf: VrfTensor<f32, Chip, Cluster, m![A / 2], m![A % 2 # 8]> = device
        .sub
        .begin(vrf_dm2.view())
        .fetch::<m![1], m![A % 2]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![A % 2 # 8]>()
        .to_vrf();

    let result: DmTensor<f32, Chip, Cluster, m![A / 2], m![A % 2]> = device
        .main
        .begin(input_dm.view())
        .fetch::<m![1], m![A % 2]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![A % 2 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![A % 2 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), x_vrf.view())
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), y_vrf.view())
        .vector_widen_pad::<m![A % 2 # 8]>()
        .vector_clip(ClipBinaryOpF32::Add, x_vrf.view())
        .vector_final()
        .commit_trim::<m![A % 2]>()
        .commit();

    result.to_dram(&mut device.tdma)
}

/// A main-context fetch-only store must reach VRF before its value is consumed.
#[device(chip = 1)]
pub fn ve_main_fetch_to_vrf(
    device: &mut Device,
    input: &DramTensor<i32, Chip, m![A, P]>,
    seed: &DramTensor<i32, Chip, m![A, P]>,
) -> DramTensor<i32, Chip, m![A, P]> {
    let input_dm = input.to_dm::<Cluster, m![A / 2], m![A % 2, P]>(&mut device.tdma);
    let seed_dm = seed.to_dm::<Cluster, m![A / 2], m![A % 2, P]>(&mut device.tdma);

    let stored: VrfTensor<i32, Chip, Cluster, m![A / 2], m![A % 2, P]> = device
        .main
        .begin(input_dm.view())
        .fetch::<m![A % 2], m![P]>()
        .collect::<m![A % 2], m![P]>()
        .to_vrf(&mut device.sub);

    let result: DmTensor<i32, Chip, Cluster, m![A / 2], m![A % 2, P]> = device
        .main
        .begin(seed_dm.view())
        .fetch::<m![A % 2], m![P]>()
        .collect::<m![A % 2], m![P]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, stored.view())
        .vector_final()
        .commit_trim::<m![P]>()
        .commit();

    result.to_dram(&mut device.tdma)
}

/// An empty sub-context vector pass must preserve its input when committing to SRAM.
#[device(chip = 1)]
pub fn ve_sub_empty_pass_to_sram(
    device: &mut Device,
    input: &DramTensor<i32, Chip, m![A, P]>,
) -> DramTensor<i32, Chip, m![A, P]> {
    let input_dm = input.to_dm::<Cluster, m![A / 2], m![A % 2, P]>(&mut device.tdma);

    let result: DmTensor<i32, Chip, Cluster, m![A / 2], m![A % 2, P]> = device
        .sub
        .begin(input_dm.view())
        .fetch::<m![A % 2], m![P]>()
        .collect::<m![A % 2], m![P]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .commit_trim::<m![P]>()
        .commit();

    result.to_dram(&mut device.tdma)
}

/// Sub tile reads must keep their custom address out of the Main SFR loader.
/// Vector arithmetic also needs Main SFRs, even though Sub fetches the data.
#[device(chip = 1)]
pub fn ve_sub_tile_fetch(
    device: &mut Device,
    input: &DramTensor<i32, Chip, m![B, R16]>,
) -> DramTensor<i32, Chip, m![B, R16 = 8]> {
    let input_dm = input.to_dm::<Cluster, m![B], m![R16]>(&mut device.tdma);
    let view = input_dm.view().tile::<m![R16], 8, m![R16 = 8 # 16]>(8);

    let result: DmTensor<i32, Chip, Cluster, m![B], m![R16 = 8]> = device
        .sub
        .begin(view)
        .fetch::<m![1], m![R16 = 8]>()
        .collect::<m![1], m![R16 = 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, 1)
        .vector_final()
        .commit_trim::<m![R16 = 8]>()
        .commit();

    result.to_dram(&mut device.tdma)
}

// =============================================================================
// Group pair operations (ve_group_pair_*)
// =============================================================================

/// A contraction result stored to the VRF and read back as a scale: the dot product feeds the
/// vector engine, whose pass ends at the write port, and a second stream consumes the register.
#[device(chip = 1)]
pub fn ve_contract_to_vrf(
    device: &mut Device,
    act: &DramTensor<f8e4m3, Chip, m![W]>,
    weight: &DramTensor<f8e4m3, Chip, m![P, W]>,
    scale: &DramTensor<f32, Chip, m![P]>,
) -> DramTensor<f32, Chip, m![P]> {
    let act_dm: DmTensor<f8e4m3, Chip, Cluster, Slice, m![W]> = act.to_dm(&mut device.tdma);
    let weight_dm: DmTensor<f8e4m3, Chip, Cluster, Slice, m![P, W]> = weight.to_dm(&mut device.tdma);
    let scale_dm: DmTensor<f32, Chip, Cluster, Slice, m![P]> = scale.to_dm(&mut device.tdma);

    let weight_trf: TrfTensor<f8e4m3, Chip, Cluster, Slice, m![P], m![W]> = device
        .sub
        .begin(weight_dm.view())
        .fetch::<m![P], m![W]>()
        .collect::<m![P, W / 32], m![W % 32]>()
        .to_trf();

    let dot: VrfTensor<f32, Chip, Cluster, Slice, m![P]> = device
        .main
        .begin(act_dm.view())
        .fetch::<m![W / 32], m![W % 32]>()
        .collect::<m![W / 32], m![W % 32]>()
        .contract_outer::<m![W / 64], m![W % 64], _, _, _>(&weight_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![1]>()
        .contract_lane::<m![1], m![P]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![P / 4 % 2], m![P % 4]>()
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_widen_concat::<m![1], m![P]>()
        .vector_final()
        .to_vrf(&mut device.sub);

    let result: DmTensor<f32, Chip, Cluster, Slice, m![P]> = device
        .main
        .begin(scale_dm.view())
        .fetch::<m![1], m![P]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![P]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![P / 4 % 2], m![P % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), dot.view())
        .vector_widen_concat::<m![1], m![P]>()
        .vector_final()
        .commit_trim::<m![P]>()
        .commit();

    result.to_dram(&mut device.tdma)
}
