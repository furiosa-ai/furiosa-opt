//! Kernels borrowing runtime-owned DM tensors: `&Dm` and `&mut Dm` are the only DM parameter
//! shapes the device signature accepts, so this pins that both lower.

use furiosa_opt_std::prelude::*;

axes![S = 64, E = 8, P = 16448];

type Chip = m![1];
type Dm = DmTensor<i32, Chip, m![1], m![S], m![E]>;
type Dram = DramTensor<i32, Chip, m![S, E]>;

#[device(chip = 1, pe = 1)]
pub fn stage(ctx: &mut Device, input: &Dram, output: &mut Dm) {
    input.view().to_dm_view(&mut ctx.tdma, output.view_mut());
}

#[device(chip = 1, pe = 1)]
pub fn readback(ctx: &mut Device, input: &Dm) -> Dram {
    input.to_dram(&mut ctx.tdma)
}

#[device(chip = 1, pe = 1)]
pub fn increment(ctx: &mut Device, input: &Dm, output: &mut Dm) {
    ctx.main
        .begin(input.view())
        .fetch::<m![1], m![E]>()
        .fetch_cast::<i32>()
        .collect::<m![1], m![E]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, 1)
        .vector_final()
        .commit_trim::<m![E]>()
        .commit_view(output.view_mut());
}

type PageDm = DmTensor<i32, Chip, m![1], m![S], m![P]>;
type PageDram = DramTensor<i32, Chip, m![S, P]>;

#[device(chip = 1, pe = 1)]
pub fn stage_pages(ctx: &mut Device, input: &PageDram, output: &mut PageDm) {
    input.view().to_dm_view(&mut ctx.tdma, output.view_mut());
}

#[device(chip = 1, pe = 1)]
pub fn read_pages(ctx: &mut Device, input: &PageDm) -> PageDram {
    input.to_dram(&mut ctx.tdma)
}

#[device(chip = 1, pe = 1)]
pub fn loop_read(ctx: &mut Device, input: &Dm, output: &mut Dram) {
    for _ in 0..2 {
        input.view().to_dram_view(&mut ctx.tdma, output.view_mut());
    }
}

#[device(chip = 1, pe = 1)]
pub fn conditional_write(ctx: &mut Device, input: &Dram, output: &mut Dm) {
    for i in 0..2 {
        if i == 1 {
            input.view().to_dm_view(&mut ctx.tdma, output.view_mut());
        }
    }
}

#[device(chip = 1, pe = 1)]
pub fn borrowed_dm_to_dram(
    ctx: &mut Device,
    input: &Dm,
    output: &mut Dm,
) -> (DramTensor<i32, Chip, m![S, E]>, DramTensor<i32, Chip, m![S, E]>) {
    (input.to_dram(&mut ctx.tdma), output.to_dram(&mut ctx.tdma))
}

axes![A = 8, B = 8, C = 8, F = 32, G = 8, H = 128];

/// Slice-to-slice DMA into a resident: streams split by destination slice group start past slice 0.
#[device(chip = 1)]
pub fn transpose_slices(
    ctx: &mut Device,
    input: &DramTensor<i8, Chip, m![A, F, C, B, G, H]>,
    output: &mut DmTensor<i8, Chip, m![B / 4], m![B % 4, A, C], m![G, F, H]>,
) {
    let staged: DmTensor<i8, Chip, m![A / 4], m![A % 4, F / 2, C / 2], m![B, G, C % 2, F % 2, H]> =
        input.to_dm(&mut ctx.tdma);
    staged.view().to_dm_view(&mut ctx.tdma, output.view_mut());
}
