use furiosa_opt_std::prelude::*;

axes![A = 512, B = 32, D = 64, L = 768];

// A size-1 ("unit") named axis, e.g. the decode-attention single-query-token axis.
axes![One = 1];

/// Device function that transposes a tensor from shape [A, B] to [B, A].
#[device(chip = 1)]
pub fn tile_simple(
    device: &mut Device,
    input: DramTensorView<'_, i8, m![1], m![A, B]>,
) -> DramTensor<i8, m![1], m![B, A]> {
    let mut output = DramTensor::<i8, m![1], m![B, A]>::new();
    for b in 0..32u32 {
        // TODO: replace with <m![B]>::SIZE
        let input_slice = input.tile::<m![B], 1, m![A, 1 # 32]>(b);
        let output_slice = output.view_mut().tile::<m![B], 1, m![1 #{!} 32, A]>(b);
        input_slice.to_dram_view(&mut device.tdma, output_slice);
    }
    output
}

/// Copies a column selected by a runtime `u32` index.
#[device(chip = 1)]
pub fn tile_runtime_u32(
    device: &mut Device,
    input: DramTensorView<'_, i8, m![1], m![A, B]>,
    index: &DramScalar<u32>,
) -> DramTensor<i8, m![1], m![A]> {
    let index = index.to_spm(&mut device.tdma);
    input.tile::<m![B], 1, m![A, 1 # 32]>(index).to_dram(&mut device.tdma)
}

/// Copies a column selected by a runtime `i32` index.
#[device(chip = 1)]
pub fn tile_runtime_i32(
    device: &mut Device,
    input: DramTensorView<'_, i8, m![1], m![A, B]>,
    index: &DramScalar<i32>,
) -> DramTensor<i8, m![1], m![A]> {
    let index = index.to_spm(&mut device.tdma);
    input.tile::<m![B], 1, m![A, 1 # 32]>(index).to_dram(&mut device.tdma)
}

/// Copies a column selected by a runtime `u64` index.
#[device(chip = 1)]
pub fn tile_runtime_u64(
    device: &mut Device,
    input: DramTensorView<'_, i8, m![1], m![A, B]>,
    index: &DramScalar<u64>,
) -> DramTensor<i8, m![1], m![A]> {
    let index = index.to_spm(&mut device.tdma);
    input.tile::<m![B], 1, m![A, 1 # 32]>(index).to_dram(&mut device.tdma)
}

/// Copies a column selected by a runtime `i64` index.
#[device(chip = 1)]
pub fn tile_runtime_i64(
    device: &mut Device,
    input: DramTensorView<'_, i8, m![1], m![A, B]>,
    index: &DramScalar<i64>,
) -> DramTensor<i8, m![1], m![A]> {
    let index = index.to_spm(&mut device.tdma);
    input.tile::<m![B], 1, m![A, 1 # 32]>(index).to_dram(&mut device.tdma)
}

/// Exercises computed tile offsets.
#[device(chip = 1)]
pub fn tile_computed_offset(
    device: &mut Device,
    input_dram: &DramTensor<i8, m![1], m![A, B]>,
) -> DramTensor<i8, m![1], m![A, B]> {
    const GROUPS: usize = 2;
    const GROUP: usize = 16;
    const WINDOW: usize = 8;
    let input = input_dram.to_dm::<m![A / 256], m![A % 256], m![B]>(&mut device.tdma);
    let mut output = DmTensor::<i8, m![1], m![A / 256], m![A % 256], m![B]>::new();

    input.view().to_dm_view(&mut device.tdma, output.view_mut());

    let mut scratch = DmTensor::<i8, m![1], m![A / 256], m![A % 256], m![B]>::new();
    for g in 0..GROUPS {
        for j in 0..(GROUP / WINDOW) {
            let b = g * GROUP + j * WINDOW;
            let input_col = input.view().tile::<m![B], 8, m![B = 8 # 32]>(b);
            let scratch_col = scratch.view_mut().tile::<m![B], 8, m![B = 8 #{!} 32]>(b);
            input_col.to_dm_view(&mut device.tdma, scratch_col);
        }
    }

    output.to_dram(&mut device.tdma)
}

type Chip = m![1];
type Cluster = m![1];
type Slice = m![1 # 256];

/// Commits a fetched 32-wide window into the *upper* half of a 64-wide DM via `commit_view` into a
/// `view_mut().tile()`. The tile's out-of-tile cells are down (Bottom) padding, so the commit
/// sequencer places the `/ 8` strided time within the live prefix and leaves them unwritten rather
/// than rejecting the write. Copies `input[0..32]` into `result[32..64]`. Regression for a
/// `view_mut().tile()` commit into a windowed-and-down-padded DM that surfaced as
/// `StreamUnmatchedSegment`.
///
/// Runs at a 4-PE device (1 cluster) so the `Cluster = m![1]` DM allocations match the config.
#[device(chip = 1, pe = 4)]
pub fn tile_window_commit(device: &mut Device, input: &DramTensor<f32, Chip, m![D]>) -> DramTensor<f32, Chip, m![D]> {
    let tensor: DmTensor<f32, Chip, Cluster, Slice, m![D]> = input.to_dm(&mut device.tdma);
    let tile_one = tensor.view().tile::<m![D], 32, m![D = 32 # 64]>(0);

    let mut result: DmTensor<f32, Chip, Cluster, Slice, m![D]> = DmTensor::new();

    device
        .main
        .begin(tile_one)
        .fetch::<m![1], m![D = 32]>()
        .fetch_cast::<f32>()
        .collect::<m![D = 32 / 8], m![D = 32 % 8]>()
        .commit_trim::<m![D = 32 % 8]>()
        .commit_view(result.view_mut().tile::<m![D], 32, m![D = 32 #{!} 64]>(32));

    result.to_dram(&mut device.tdma)
}

/// Same transpose as [`tile_simple`], but the input is aliased with a bare `view()`
/// inside the loop before tiling. The bare view resolves directly to the outer
/// param tensor, which the loop-body builder must find among the parent's tensors;
/// without that it fails VISA -> LIR with "no tensor exists for T{n}".
#[device(chip = 1)]
pub fn tile_view_in_loop(
    device: &mut Device,
    input: &DramTensor<i8, m![1], m![A, B]>,
) -> DramTensor<i8, m![1], m![B, A]> {
    let mut output = DramTensor::<i8, m![1], m![B, A]>::new();
    for b in 0..32 {
        let input_slice = input.view().tile::<m![B], 1, m![A, 1 # 32]>(b);
        let output_slice = output.view_mut().tile::<m![B], 1, m![1 #{!} 32, A]>(b);
        input_slice.to_dram_view(&mut device.tdma, output_slice);
    }
    output
}

/// Identity copy through a two-level DRAM-tiled loop nest whose *inner* body tiles a view
/// produced by the *outer* loop variable -- the loop-body capture shape of the attention-decode
/// kernels. The outer `for g` slices `input` into a 16-wide `B`-group (`in_group`, tiled by the
/// outer index `g`); the inner `for h` tiles *that group* by the inner index, so the inner loop
/// body reads a tensor whose index table traces back through `in_group` to the OUTER
/// loop's index tensor -- an index allocated in the enclosing scope, absent from the inner body's
/// own tensors.
///
/// A DRAM-tiled loop is not unrolled (contrast the SRAM nest in [`tile_computed_offset`]), so both
/// `for`s survive as kept VISA `Loop`s. Lowering must therefore (1) thread the outer index into
/// the inner loop and (2) keep the inner nest's own locals out of the outer loop's. It is the
/// in-repo regression for both facets of that fix.
#[device(chip = 1)]
pub fn tile_view_in_nested_loop(
    device: &mut Device,
    input: &DramTensor<i8, m![1], m![A, B]>,
) -> DramTensor<i8, m![1], m![A, B]> {
    let mut output = DramTensor::<i8, m![1], m![A, B]>::new();
    for g in 0..2 {
        // Outer-index tile: a 16-wide `B`-group selected by the enclosing loop var `g`. Its
        // `tile` takes `&self`, so the inner loop can re-slice it every iteration; the index
        // operand it carries (`g`) is allocated in the enclosing loop scope.
        let in_group = input.view().tile::<m![B / 16], 1, m![A, 1 # 2, B % 16]>(g);
        for h in 0..16 {
            // Inner-index tile of the outer-index view: the read tensor's index operand (`h`)
            // is inner-local, but its `table` traces back through `in_group` to the outer `g`.
            let in_col = in_group.tile::<m![B % 16], 1, m![A, 1 # 32]>(h);
            // The write side re-slices `output` by the same outer group index `g` and inner
            // column index `h`; the outer `g` view is rebuilt here (the mutable `tile` consumes
            // its receiver) but still references the enclosing `g` index tensor.
            let out_col = output
                .view_mut()
                .tile::<m![B / 16], 1, m![A, 1 #{!} 2, B % 16]>(g)
                .tile::<m![B % 16], 1, m![A, 1 #{!} 32]>(h);
            in_col.to_dram_view(&mut device.tdma, out_col);
        }
    }
    output
}

/// Reverses each row's `B` columns one at a time through two-level tiles at both loop indices. The
/// read and the write pick different windows, so a misplaced write offset shows.
#[device(chip = 1)]
pub fn nested_tile_mirror(
    device: &mut Device,
    input: &DramTensor<i8, m![1], m![A, B]>,
) -> DramTensor<i8, m![1], m![A, B]> {
    const GROUPS: usize = 2;
    const COLUMNS: usize = 16;
    let mut output = DramTensor::<i8, m![1], m![A, B]>::new();
    for g in 0..GROUPS {
        for h in 0..COLUMNS {
            let in_col = input
                .view()
                .tile::<m![B / 16], 1, m![A, 1 # 2, B % 16]>(GROUPS - 1 - g)
                .tile::<m![B % 16], 1, m![A, 1 # 32]>(COLUMNS - 1 - h);
            let out_col = output
                .view_mut()
                .tile::<m![B / 16], 1, m![A, 1 #{!} 2, B % 16]>(g)
                .tile::<m![B % 16], 1, m![A, 1 #{!} 32]>(h);
            in_col.to_dram_view(&mut device.tdma, out_col);
        }
    }
    output
}

/// Chunked-output write created *inside* a loop and returned *after* it: the exact
/// T1 pattern that VISA -> LIR lowering must keep visible past the loop op.
///
/// Copies `input[B, D]` to `output[B, D]` one `D`-chunk per iteration. Each
/// `output.view_mut().tile::<m![D / 16], 1, m![B, 1 #{!} 4, D % 16]>(i)` is a
/// chunked write tile whose strided `D_16` chunk-index axis is absent from the
/// contiguous output shape, so lowering must materialize it.
/// The write tile is a loop-body-local tensor whose writeback resolves against the
/// returned `output` *after* the loop closes; dropping loop-body locals from the parent
/// regresses this to a "no tensor T{n}" panic. Together this is a single runnable value
/// oracle for both the loop-tensor re-merge and the chunk-axis fix.
#[device(chip = 1)]
pub fn tile_chunked_output(
    device: &mut Device,
    input: &DramTensor<i8, m![1], m![B, D]>,
) -> DramTensor<i8, m![1], m![B, D]> {
    let mut output = DramTensor::<i8, m![1], m![B, D]>::new();
    for i in 0..4 {
        let input_slice = input.view().tile::<m![D / 16], 1, m![B, 1 # 4, D % 16]>(i);
        let output_slice = output.view_mut().tile::<m![D / 16], 1, m![B, 1 #{!} 4, D % 16]>(i);
        input_slice.to_dram_view(&mut device.tdma, output_slice);
    }
    output
}

/// Identity-copy a tensor tiled along a size-1 named axis (the decode-attention `One = 1`
/// single-query-token pattern). The `.tile()` references the `One_1` tag that trivial-axis stripping
/// removed from the shape, exercising the absent-unit-axis no-op lowering (`is_absent_unit_axis`).
#[device(chip = 1)]
pub fn tile_unit_axis(
    device: &mut Device,
    input: &DramTensor<i8, m![1], m![One, B, D]>,
) -> DramTensor<i8, m![1], m![One, B, D]> {
    let mut output = DramTensor::<i8, m![1], m![One, B, D]>::new();
    let input_slice = input.view().tile::<m![One], 1, m![1, B, D]>(0);
    let output_slice = output.view_mut().tile::<m![One], 1, m![1, B, D]>(0);
    input_slice.to_dram_view(&mut device.tdma, output_slice);
    output
}

#[device(chip = 1)]
pub fn tile_with_larger_than_one_1(
    device: &mut Device,
    up_weight: &DramTensor<bf16, Chip, m![L, A]>,
) -> DramTensor<bf16, Chip, m![L, A]> {
    let mut output = DramTensor::<bf16, Chip, m![L, A]>::new();

    let input_slice = up_weight.view().tile::<m![L], 256, m![L = 256 # 768, A]>(0);
    let output_slice = output.view_mut().tile::<m![L], 256, m![L = 256 #{!} 768, A]>(2);
    input_slice.to_dram_view(&mut device.tdma, output_slice);

    let input_slice = up_weight.view().tile::<m![L], 256, m![L = 256 # 768, A]>(1);
    let output_slice = output.view_mut().tile::<m![L], 256, m![L = 256 #{!} 768, A]>(1);
    input_slice.to_dram_view(&mut device.tdma, output_slice);

    let input_slice = up_weight.view().tile::<m![L], 256, m![L = 256 # 768, A]>(2);
    let output_slice = output.view_mut().tile::<m![L], 256, m![L = 256 #{!} 768, A]>(0);
    input_slice.to_dram_view(&mut device.tdma, output_slice);

    output
}

#[device(chip = 1)]
pub fn tile_with_larger_than_one_2(device: &mut Device, up_weight: &DramTensor<bf16, Chip, m![L, A]>) {
    let up_weight = up_weight
        .view()
        .tile::<m![L / 256], 2, m![L / 256 = 2 # 3, L %  256, A]>(1);
}

/// Swaps the disjoint 256-wide `L`-chunks `[0, 256)` and `[256, 512)` via a tile window > 1,
/// copying the trailing chunk `[512, 768)` through unchanged.
///
/// `start` for a tile window > 1 is the raw `L`-axis offset of the window, not a chunk index scaled
/// by the window length -- confirmed by the working `tile_window_commit` example, where window `32`
/// at `start = 32` lands on `result[32..64]`, not some multiple of `32`. Every `start` here (`0`,
/// `256`, `512`) is already the exact axis offset of a chunk boundary, so the three windows are
/// disjoint and cover the whole `L` axis exactly once (unlike `tile_with_larger_than_one_1`, whose
/// `start` values `0`/`1`/`2` are small overlapping raw offsets that leave most of the output
/// tensor unwritten).
#[device(chip = 1)]
pub fn tile_size_gt1_chunk_swap(
    device: &mut Device,
    input: &DramTensor<bf16, Chip, m![L, A]>,
) -> DramTensor<bf16, Chip, m![L, A]> {
    let mut output = DramTensor::<bf16, Chip, m![L, A]>::new();

    let input_slice = input.view().tile::<m![L], 256, m![L = 256 # 768, A]>(0);
    let output_slice = output.view_mut().tile::<m![L], 256, m![L = 256 #{!} 768, A]>(256);
    input_slice.to_dram_view(&mut device.tdma, output_slice);

    let input_slice = input.view().tile::<m![L], 256, m![L = 256 # 768, A]>(256);
    let output_slice = output.view_mut().tile::<m![L], 256, m![L = 256 #{!} 768, A]>(0);
    input_slice.to_dram_view(&mut device.tdma, output_slice);

    let input_slice = input.view().tile::<m![L], 256, m![L = 256 # 768, A]>(512);
    let output_slice = output.view_mut().tile::<m![L], 256, m![L = 256 #{!} 768, A]>(512);
    input_slice.to_dram_view(&mut device.tdma, output_slice);

    output
}

/// Tiles the INNER digit of a DRAM axis: `m![L]` is one contiguous 768-cell run in DRAM and
/// `m![L % 96]` names the 96-wide digit inside it, so the view is the 8 outer `L / 96` positions by
/// a 2-cell window at stride 96, and the copy is that same gather on both sides.
///
/// The window is located by axis tag and the digit carries the whole axis's tag, so the lowering
/// has to factor `L` at the digit's extent first. Without that the window comes off the front of
/// the whole axis and the 8 outer positions are lost.
#[device(chip = 1)]
pub fn tile_inner_digit(device: &mut Device, input: &DramTensor<bf16, Chip, m![L]>) -> DramTensor<bf16, Chip, m![L]> {
    let mut output = DramTensor::<bf16, Chip, m![L]>::new();

    let input_window = input.view().tile::<m![L % 96], 2, m![L / 96, L % 96 = 2 # 96]>(0);
    let output_window = output
        .view_mut()
        .tile::<m![L % 96], 2, m![L / 96, L % 96 = 2 #{!} 96]>(4);
    input_window.to_dram_view(&mut device.tdma, output_window);

    output
}

/// The same inner digit at a single position: a `1`-wide tile drops the digit axis instead of
/// windowing it, so the view is the 8 outer positions alone.
#[device(chip = 1)]
pub fn tile_inner_digit_single(
    device: &mut Device,
    input: &DramTensor<bf16, Chip, m![L]>,
) -> DramTensor<bf16, Chip, m![L]> {
    let mut output = DramTensor::<bf16, Chip, m![L]>::new();

    let input_cell = input.view().tile::<m![L % 96], 1, m![L / 96, L % 96 = 1 # 96]>(3);
    let output_cell = output
        .view_mut()
        .tile::<m![L % 96], 1, m![L / 96, L % 96 = 1 #{!} 96]>(7);
    input_cell.to_dram_view(&mut device.tdma, output_cell);

    output
}

pub mod dm_inner_digit {
    use furiosa_opt_std::prelude::*;

    axes![H = 3840, L = 15360];

    type Chip = m![1];
    type Cluster = m![1 # 2];
    type DownRows = m![H / 120, 1 # 8];

    /// Tiles a packed DRAM weight along the inner `H % 120` digit, then materializes each two-cell
    /// view in DM.
    #[device(chip = 1)]
    pub fn tile_packed_inner_digit_to_dm(device: &mut Device, down_weight_packed: &DramTensor<f4e2m1, Chip, m![H, L]>) {
        for k in 0..60 {
            let down_weight_packed: DmTensor<f4e2m1, Chip, Cluster, DownRows, m![H % 120 = 2, L]> = down_weight_packed
                .view()
                .tile::<m![H % 120], 2, m![H / 120, H % 120 = 2 # 120, L]>(2 * k)
                .to_dm(&mut device.tdma);
        }
    }
}

pub mod dm_bottom_padding {
    use furiosa_opt_std::prelude::*;

    axes![P = 64, R = 4, L = 1920];

    pub type Chip = m![1];
    type Cluster = m![1];
    type Slice = m![P];

    #[device(chip = 1, pe = 1)]
    pub fn update_first_half(
        device: &mut Device,
        updates: &DramTensor<f4e2m1, Chip, m![P, R, L]>,
        initial: &DramTensor<f4e2m1, Chip, m![P, R, L]>,
    ) -> DramTensor<f4e2m1, Chip, m![P, R, L]> {
        let updates: DmTensor<f4e2m1, Chip, Cluster, Slice, m![R = 2, L]> = updates
            .view()
            .tile::<m![R], 2, m![P, R = 2 # 4, L]>(0)
            .to_dm(&mut device.tdma);
        let mut output: DmTensor<f4e2m1, Chip, Cluster, Slice, m![R, L]> = initial.to_dm(&mut device.tdma);

        updates.view().to_dm_view(
            &mut device.tdma,
            output.view_mut().tile::<m![R], 2, m![R = 2 #{!} 4, L]>(0),
        );

        output.to_dram(&mut device.tdma)
    }
}
