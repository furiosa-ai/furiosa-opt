//! Runtime branches over a non-unrolled loop index.
//!
//! The branch condition is an arbitrary runtime scalar: the example derives a `bool` variable from the
//! loop index (`let take_then = i == 0;`) and branches on it, exercising the condition path end to end.
//!
//! Statement forms and supported value merges compile end to end to EDF.

use furiosa_opt_std::prelude::*;

// A 4-PE device is 1 cluster x 256 slices, so `Cluster = m![1]` matches. `W / 4` x `W % 4` gives
// `Row` an 8-byte-aligned in-slice extent.
axes![W = 1024];

type Chip = m![1];
type Cluster = m![1];
type Row = DmTensor<i32, Chip, Cluster, m![W / 4], m![W % 4]>;

/// Statement-form runtime `if`: each arm writes into a *different* externally-defined output tensor's
/// view, so both arms' results are used (as the two kernel outputs) rather than a reassigned carry.
/// The condition is a `bool` from the index (`i == 0`).
///
/// `for i in 0..2`: `i == 0` takes the then-arm (`input + 1` into `out_then`), else `input + 2` into
/// `out_else`. Oracle: `out_then = input + 1`, `out_else = input + 2`.
#[device(chip = 1, pe = 4)]
pub fn runtime_if_two_outputs(
    device: &mut Device,
    input: &DramTensor<i32, Chip, m![W]>,
) -> (DramTensor<i32, Chip, m![W]>, DramTensor<i32, Chip, m![W]>) {
    let input_dm: Row = input.to_dm(&mut device.tdma);
    let mut out_then: Row = DmTensor::new();
    let mut out_else: Row = DmTensor::new();

    for i in 0..2 {
        if i == 0 {
            add_const_view_mut(device, &input_dm, 1, out_then.view_mut());
        } else {
            add_const_view_mut(device, &input_dm, 2, out_else.view_mut());
        }
    }

    (out_then.to_dram(&mut device.tdma), out_else.to_dram(&mut device.tdma))
}

/// Fetch `input`, add `c` on the vector engine, and commit a fresh `[W]` result.
fn add_const(device: &mut Device, input_dm: &Row, c: i32) -> Row {
    device
        .main
        .begin(input_dm.view())
        .fetch::<m![1], m![W % 4]>()
        .fetch_cast::<i32>()
        .collect::<m![1], m![W % 4 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, c)
        .vector_final()
        .commit_trim::<m![W % 4]>()
        .commit()
}

/// [`add_const`] committing into a caller-owned view instead of a fresh tile.
fn add_const_view_mut(
    device: &mut Device,
    input_dm: &Row,
    c: i32,
    output_view_mut: DmTensorViewMut<'_, i32, Chip, Cluster, m![W / 4], m![W % 4]>,
) {
    device
        .main
        .begin(input_dm.view())
        .fetch::<m![1], m![W % 4]>()
        .fetch_cast::<i32>()
        .collect::<m![1], m![W % 4 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, c)
        .vector_final()
        .commit_trim::<m![W % 4]>()
        .commit_view(output_view_mut)
}

/// Branch result USED by a further op: the `if` selects an intermediate `mid` (reading the live carry
/// `result`), then a second op consumes `mid` to update `result`. The condition is a `bool` from the
/// index (`i == 1`).
///
/// `result` starts as `input`; each iteration `mid = result + (1 if take_then else 2)` then
/// `result = mid + 10`. `i == 0` (else): `mid = input + 2`, `result = input + 12`. `i == 1` (then):
/// `mid = input + 13`, `result = input + 23`.
/// Oracle: `output = input + 23`.
#[device(chip = 1, pe = 4)]
pub fn runtime_if_chain(device: &mut Device, input: &DramTensor<i32, Chip, m![W]>) -> DramTensor<i32, Chip, m![W]> {
    let mut result: Row = input.to_dm(&mut device.tdma);

    for i in 0..2 {
        let take_then = i == 1;
        let mid = if take_then {
            add_const(device, &result, 1)
        } else {
            add_const(device, &result, 2)
        };
        add_const_view_mut(device, &mid, 10, result.view_mut());
    }

    result.to_dram(&mut device.tdma)
}

/// Constant branch condition (`if true`): the branch limit folds to the constant `1`, so the then-arm
/// is always taken. The result is used (returned) rather than reassigned across a loop.
///
/// Oracle: `output = input + 1`.
#[device(chip = 1, pe = 4)]
pub fn runtime_if_const(device: &mut Device, input: &DramTensor<i32, Chip, m![W]>) -> DramTensor<i32, Chip, m![W]> {
    let mut result: Row = input.to_dm(&mut device.tdma);

    result = if true {
        add_const(device, &result, 1)
    } else {
        add_const(device, &result, 2)
    };

    result.to_dram(&mut device.tdma)
}

/// Array index selected by a branch: `inputs[if pick == 0 { 0 } else { 1 }]` picks a parameter, so
/// the index is the branch's merged scalar rather than a constant or a loop index. It lowers to a
/// runtime `BufferSelect` over the two DRAM parameters.
///
/// The branch is the kernel's only one and `pick` comes from the host, so it never folds and the
/// caller checks both selections by running the kernel once per value.
/// Oracle: `output = (if pick == 0 { first } else { second }) + 1`.
#[device(chip = 1, pe = 4)]
pub fn runtime_if_array_index(
    device: &mut Device,
    pick: &DramScalar<usize>,
    first: &DramTensor<i32, Chip, m![W]>,
    second: &DramTensor<i32, Chip, m![W]>,
) -> DramTensor<i32, Chip, m![W]> {
    let inputs = [first, second];
    let pick = pick.to_spm(&mut device.tdma);
    let selected: Row = inputs[if pick == 0 { 0 } else { 1 }].to_dm(&mut device.tdma);
    add_const(device, &selected, 1).to_dram(&mut device.tdma)
}

/// Both arms pass through an existing tensor, which is read after the branch.
#[device(chip = 1, pe = 4)]
pub fn runtime_if_neither_arm_produces_tensor(
    device: &mut Device,
    pick: &DramScalar<usize>,
    first: &DramTensor<i32, Chip, m![W]>,
    second: &DramTensor<i32, Chip, m![W]>,
) -> DramTensor<i32, Chip, m![W]> {
    let pick = pick.to_spm(&mut device.tdma);
    let selected = if pick == 0 { first } else { second };
    let row: Row = selected.to_dm(&mut device.tdma);
    row.to_dram(&mut device.tdma)
}

/// Both arms assign the same runtime scalar; the join must replace the prior constant binding.
#[device(chip = 1, pe = 4)]
pub fn runtime_if_same_scalar(
    device: &mut Device,
    pick: &DramScalar<usize>,
    first: &DramTensor<i32, Chip, m![W]>,
    second: &DramTensor<i32, Chip, m![W]>,
) -> DramTensor<i32, Chip, m![W]> {
    let inputs = [first, second];
    let pick = pick.to_spm(&mut device.tdma);
    let mut index = 0;
    #[expect(clippy::if_same_then_else, reason = "Identical arms exercise rebinding at the join.")]
    if pick == 0 {
        index = pick;
    } else {
        index = pick;
    }
    let selected: Row = inputs[index].to_dm(&mut device.tdma);
    add_const(device, &selected, 1).to_dram(&mut device.tdma)
}

/// Both arms assign the same tensor; the join must replace the prior tensor binding.
#[device(chip = 1, pe = 4)]
pub fn runtime_if_same_tensor(
    device: &mut Device,
    pick: &DramScalar<usize>,
    first: &DramTensor<i32, Chip, m![W]>,
    second: &DramTensor<i32, Chip, m![W]>,
) -> DramTensor<i32, Chip, m![W]> {
    let pick = pick.to_spm(&mut device.tdma);
    let shared: Row = first.to_dm(&mut device.tdma);
    let mut selected: Row = second.to_dm(&mut device.tdma);
    #[expect(clippy::if_same_then_else, reason = "Identical arms exercise rebinding at the join.")]
    if pick == 0 {
        selected = shared;
    } else {
        selected = shared;
    }
    add_const(device, &selected, 1).to_dram(&mut device.tdma)
}

/// Runtime `!=` chooses the second input for 1 and the first for 0.
#[device(chip = 1, pe = 4)]
pub fn runtime_if_not_equal(
    device: &mut Device,
    pick: &DramScalar<usize>,
    first: &DramTensor<i32, Chip, m![W]>,
    second: &DramTensor<i32, Chip, m![W]>,
) -> DramTensor<i32, Chip, m![W]> {
    let inputs = [first, second];
    let pick = pick.to_spm(&mut device.tdma);
    let index = if pick != 0 { 1 } else { 0 };
    let selected: Row = inputs[index].to_dm(&mut device.tdma);
    add_const(device, &selected, 1).to_dram(&mut device.tdma)
}

/// Two scalar phis share a skip value: 0 selects the second input, 1 the first.
#[device(chip = 1, pe = 4)]
pub fn runtime_if_shared_scalar_initial(
    device: &mut Device,
    pick: &DramScalar<usize>,
    first: &DramTensor<i32, Chip, m![W]>,
    second: &DramTensor<i32, Chip, m![W]>,
) -> DramTensor<i32, Chip, m![W]> {
    let inputs = [first, second];
    let pick = pick.to_spm(&mut device.tdma);
    let mut a = pick;
    let mut b = pick;
    if pick == 0 {
        a = pick + 1;
        b = pick + 2;
    }
    let selected: Row = inputs[(a + b) % 2].to_dm(&mut device.tdma);
    add_const(device, &selected, 1).to_dram(&mut device.tdma)
}
