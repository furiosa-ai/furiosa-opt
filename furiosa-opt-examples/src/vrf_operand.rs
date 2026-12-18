//! Legal VRF operand shapes: an operand is partitioned like the stream it feeds, and
//! [`VrfTensor::reshape`] restates one naming of the same slices as another. The shapes that are
//! refused are [`negative::vector_engine`](crate::negative::vector_engine).

use furiosa_opt_std::prelude::*;

axes![W = 256, X = 16, Y = 16, V = 64, B = 32, N = 128];

type Chip = m![1];
type Cluster = m![1 # 2];
/// The single-cluster peer of [`Cluster`], for the 64-slice kernel below.
type Cluster1 = m![1];
/// The operand's own partition: it does not vary with the slice, so its 256 copies carry no axis.
/// `256` is `W`'s size, which [`vrf_slice_reshape`] relabels it to.
type Broadcast256 = m![256];
/// The stream's partition: one `W` row per slice.
type Slice = m![W];
/// The same 256 slices, grouped in pairs: `(w / 2) * 2 + (w % 2) == w`, so it is a regroup.
type SliceGrouped = m![W / 2, W % 2];
/// The same 256 slices under two other axes: `x * 16 + y` is the slice `W = x * 16 + y` is, so it is
/// a renaming rather than a decomposition of `W`.
type SliceRenamed = m![X, Y];
/// [`Slice`] at the 64-slice topology, where one cluster covers the whole partition.
type Slice64 = m![V];
/// [`Broadcast256`] at the 64-slice topology.
type Broadcast64 = m![64];

/// Loads a broadcast operand into the VRF: its source carries no slice axis, so the DMA replicated it
/// and every slice holds the same `B` vector. The kernel that reads it names those copies with
/// [`VrfTensor::reshape`].
fn broadcast_operand<Cluster: M, Slice: M>(
    device: &mut Device,
    operand_dm: &DmTensor<i32, Chip, Cluster, Slice, m![B]>,
) -> VrfTensor<i32, Chip, Cluster, Slice, m![B]> {
    device
        .sub
        .begin(operand_dm.view())
        .fetch::<m![1], m![B]>()
        .fetch_cast::<i32>()
        .collect::<m![B / 8], m![B % 8]>()
        .to_vrf()
}

/// Loads a per-slice operand into the VRF: every slice holds a different `B` row.
fn per_slice_operand<Cluster: M, Slice: M>(
    device: &mut Device,
    operand_dm: &DmTensor<i32, Chip, Cluster, Slice, m![B]>,
) -> VrfTensor<i32, Chip, Cluster, Slice, m![B]> {
    device
        .sub
        .begin(operand_dm.view())
        .fetch::<m![B / 8], m![B % 8]>()
        .fetch_cast::<i32>()
        .collect::<m![B / 8], m![B % 8]>()
        .to_vrf()
}

/// Adds the operand to every row of the stream. The four kernels below share this chain exactly and
/// reach it with the operand already at the stream's `Slice`, so how it got there is the one thing
/// each of them shows.
fn add_operand<Cluster: M, Slice: M>(
    device: &mut Device,
    input_dm: &DmTensor<i32, Chip, Cluster, Slice, m![B]>,
    operand_vrf: &VrfTensor<i32, Chip, Cluster, Slice, m![B]>,
) -> DmTensor<i32, Chip, Cluster, Slice, m![B]> {
    device
        .main
        .begin(input_dm.view())
        .fetch::<m![B / 8], m![B % 8]>()
        .fetch_cast::<i32>()
        .collect::<m![B / 8], m![B % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, operand_vrf.view())
        .vector_final()
        .commit_trim::<m![B % 8]>()
        .commit()
}

/// Adds a slice-invariant operand to every row, reshaping the operand onto the stream's partition.
#[device(chip = 1)]
pub fn vrf_slice_reshape(
    device: &mut Device,
    input: &DramTensor<i32, Chip, m![W, B]>,
    operand: &DramTensor<i32, Chip, m![B]>,
) -> DramTensor<i32, Chip, m![W, B]> {
    let input_dm = input.to_dm::<Cluster, Slice, m![B]>(&mut device.tdma);
    let operand_dm = operand.to_dm::<Cluster, Broadcast256, m![B]>(&mut device.tdma);
    let operand_vrf = broadcast_operand(device, &operand_dm);

    // Name the copy each slice already holds, so the operand feeds a `W`-partitioned stream.
    let operand_vrf: VrfTensor<i32, Chip, Cluster, Slice, m![B]> = unsafe { operand_vrf.reshape() };

    add_operand(device, &input_dm, &operand_vrf).to_dram(&mut device.tdma)
}

/// Adds a per-slice operand, regrouping the stream's own axis into a pair.
///
/// `SliceGrouped` decomposes the very axis `Slice` names, so slice `w` holds row `w` either way. What
/// this pins is that a composite `Slice` still meets the partition rule; [`vrf_slice_rename`] is the
/// case where the reshape has something to get wrong.
#[device(chip = 1)]
pub fn vrf_slice_regroup(
    device: &mut Device,
    input: &DramTensor<i32, Chip, m![W, B]>,
    operand: &DramTensor<i32, Chip, m![W, B]>,
) -> DramTensor<i32, Chip, m![W, B]> {
    let input_dm = input.to_dm::<Cluster, SliceGrouped, m![B]>(&mut device.tdma);
    let operand_dm = operand.to_dm::<Cluster, Slice, m![B]>(&mut device.tdma);
    let operand_vrf = per_slice_operand(device, &operand_dm);

    // Same slices, grouped in pairs: the regroup keeps slice `w` holding row `w`.
    let operand_vrf: VrfTensor<i32, Chip, Cluster, SliceGrouped, m![B]> = unsafe { operand_vrf.reshape() };

    add_operand(device, &input_dm, &operand_vrf).to_dram(&mut device.tdma)
}

/// [`vrf_slice_reshape`] at the 64-slice topology, which is the one a default NPU config has.
///
/// One PE, since 64 slices is what one covers: a DM allocation spans the whole device, so the
/// single-cluster mapping below only adds up under `pe = 1`.
#[device(chip = 1, pe = 1)]
pub fn vrf_slice_reshape_64(
    device: &mut Device,
    input: &DramTensor<i32, Chip, m![V, B]>,
    operand: &DramTensor<i32, Chip, m![B]>,
) -> DramTensor<i32, Chip, m![V, B]> {
    let input_dm = input.to_dm::<Cluster1, Slice64, m![B]>(&mut device.tdma);
    let operand_dm = operand.to_dm::<Cluster1, Broadcast64, m![B]>(&mut device.tdma);
    let operand_vrf = broadcast_operand(device, &operand_dm);

    let operand_vrf: VrfTensor<i32, Chip, Cluster1, Slice64, m![B]> = unsafe { operand_vrf.reshape() };

    add_operand(device, &input_dm, &operand_vrf).to_dram(&mut device.tdma)
}

/// Adds a per-slice operand written under `X` / `Y`, renamed onto the stream's `W`.
///
/// The slice-sensitive case: the reshape claims that slice `x * 16 + y` is slice `w = x * 16 + y`,
/// and every slice holds a DIFFERENT operand row, so a relabel that swapped the two axes or shifted
/// the slice identity reads another slice's row and the answer key says so.
#[device(chip = 1)]
pub fn vrf_slice_rename(
    device: &mut Device,
    input: &DramTensor<i32, Chip, m![W, B]>,
    operand: &DramTensor<i32, Chip, m![X, Y, B]>,
) -> DramTensor<i32, Chip, m![W, B]> {
    let input_dm = input.to_dm::<Cluster, Slice, m![B]>(&mut device.tdma);
    let operand_dm = operand.to_dm::<Cluster, SliceRenamed, m![B]>(&mut device.tdma);
    let operand_vrf = per_slice_operand(device, &operand_dm);

    // The same 256 slices under the stream's own axis: slice `x * 16 + y` keeps the row it holds.
    let operand_vrf: VrfTensor<i32, Chip, Cluster, Slice, m![B]> = unsafe { operand_vrf.reshape() };

    add_operand(device, &input_dm, &operand_vrf).to_dram(&mut device.tdma)
}

/// Divides by one scale per 16 elements using Way4 broadcast reads.
#[device(chip = 1, pe = 1)]
pub fn way4_packet_broadcast(
    device: &mut Device,
    input: &DramTensor<f32, Chip, m![V, N]>,
    scale: &DramTensor<f32, Chip, m![V, N / 16]>,
) -> DramTensor<f32, Chip, m![V, N]> {
    let input_dm = input.to_dm::<Cluster1, Slice64, m![N]>(&mut device.tdma);
    let scale_dm = scale.to_dm::<Cluster1, Slice64, m![N / 16]>(&mut device.tdma);

    let scale_vrf: VrfTensor<f32, Chip, Cluster1, Slice64, m![N / 16]> = device
        .sub
        .begin(scale_dm.view())
        .fetch::<m![N / 128], m![N / 16 % 8]>()
        .collect::<m![N / 128], m![N / 16 % 8]>()
        .to_vrf();

    device
        .main
        .begin(input_dm.view())
        .fetch::<m![N / 8], m![N % 8]>()
        .collect::<m![N / 8], m![N % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![N / 4], m![N % 4]>()
        .vector_fp_div(scale_vrf.view())
        .vector_widen_concat::<m![N / 8], m![N % 8]>()
        .vector_final()
        .commit_trim::<m![N % 8]>()
        .commit::<m![N]>()
        .to_dram(&mut device.tdma)
}

/// Divides by a separate scale for each element using Way4 consecutive reads.
#[device(chip = 1, pe = 1)]
pub fn way4_packet_consecutive(
    device: &mut Device,
    input: &DramTensor<f32, Chip, m![V, N]>,
    scale: &DramTensor<f32, Chip, m![V, N]>,
) -> DramTensor<f32, Chip, m![V, N]> {
    let input_dm = input.to_dm::<Cluster1, Slice64, m![N]>(&mut device.tdma);
    let scale_dm = scale.to_dm::<Cluster1, Slice64, m![N]>(&mut device.tdma);

    let scale_vrf: VrfTensor<f32, Chip, Cluster1, Slice64, m![N]> = device
        .sub
        .begin(scale_dm.view())
        .fetch::<m![N / 8], m![N % 8]>()
        .collect::<m![N / 8], m![N % 8]>()
        .to_vrf();

    device
        .main
        .begin(input_dm.view())
        .fetch::<m![N / 8], m![N % 8]>()
        .collect::<m![N / 8], m![N % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![N / 4], m![N % 4]>()
        .vector_fp_div(scale_vrf.view())
        .vector_widen_concat::<m![N / 8], m![N % 8]>()
        .vector_final()
        .commit_trim::<m![N % 8]>()
        .commit::<m![N]>()
        .to_dram(&mut device.tdma)
}

/// Adds one bias per eight-element packet using Way8 broadcast reads.
#[device(chip = 1, pe = 1)]
pub fn way8_packet_broadcast(
    device: &mut Device,
    input: &DramTensor<i32, Chip, m![V, N]>,
    bias: &DramTensor<i32, Chip, m![V, N / 8]>,
) -> DramTensor<i32, Chip, m![V, N]> {
    let input_dm = input.to_dm::<Cluster1, Slice64, m![N]>(&mut device.tdma);
    let bias_dm = bias.to_dm::<Cluster1, Slice64, m![N / 8]>(&mut device.tdma);

    let bias_vrf: VrfTensor<i32, Chip, Cluster1, Slice64, m![N / 8]> = device
        .sub
        .begin(bias_dm.view())
        .fetch::<m![N / 64], m![N / 8 % 8]>()
        .collect::<m![N / 64], m![N / 8 % 8]>()
        .to_vrf();

    device
        .main
        .begin(input_dm.view())
        .fetch::<m![N / 8], m![N % 8]>()
        .collect::<m![N / 8], m![N % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, bias_vrf.view())
        .vector_final()
        .commit_trim::<m![N % 8]>()
        .commit::<m![N]>()
        .to_dram(&mut device.tdma)
}

/// Adds a separate bias to each element using Way8 consecutive reads.
#[device(chip = 1, pe = 1)]
pub fn way8_packet_consecutive(
    device: &mut Device,
    input: &DramTensor<i32, Chip, m![V, N]>,
    bias: &DramTensor<i32, Chip, m![V, N]>,
) -> DramTensor<i32, Chip, m![V, N]> {
    let input_dm = input.to_dm::<Cluster1, Slice64, m![N]>(&mut device.tdma);
    let bias_dm = bias.to_dm::<Cluster1, Slice64, m![N]>(&mut device.tdma);

    let bias_vrf: VrfTensor<i32, Chip, Cluster1, Slice64, m![N]> = device
        .sub
        .begin(bias_dm.view())
        .fetch::<m![N / 8], m![N % 8]>()
        .collect::<m![N / 8], m![N % 8]>()
        .to_vrf();

    device
        .main
        .begin(input_dm.view())
        .fetch::<m![N / 8], m![N % 8]>()
        .collect::<m![N / 8], m![N % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, bias_vrf.view())
        .vector_final()
        .commit_trim::<m![N % 8]>()
        .commit::<m![N]>()
        .to_dram(&mut device.tdma)
}

/// Adds one bias per 16 elements, holding its VRF address across two Way8 packets.
#[device(chip = 1, pe = 1)]
pub fn way8_packet_broadcast_span(
    device: &mut Device,
    input: &DramTensor<i32, Chip, m![V, N]>,
    bias: &DramTensor<i32, Chip, m![V, N / 16]>,
) -> DramTensor<i32, Chip, m![V, N]> {
    let input_dm = input.to_dm::<Cluster1, Slice64, m![N]>(&mut device.tdma);
    let bias_dm = bias.to_dm::<Cluster1, Slice64, m![N / 16]>(&mut device.tdma);

    let bias_vrf: VrfTensor<i32, Chip, Cluster1, Slice64, m![N / 16]> = device
        .sub
        .begin(bias_dm.view())
        .fetch::<m![N / 128], m![N / 16 % 8]>()
        .collect::<m![N / 128], m![N / 16 % 8]>()
        .to_vrf();

    device
        .main
        .begin(input_dm.view())
        .fetch::<m![N / 8], m![N % 8]>()
        .collect::<m![N / 8], m![N % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, bias_vrf.view())
        .vector_final()
        .commit_trim::<m![N % 8]>()
        .commit::<m![N]>()
        .to_dram(&mut device.tdma)
}

/// Multi-axis VRF packets with contiguous and broadcast reads in Way8 and Way4.
pub mod multi_axis {
    use furiosa_opt_std::prelude::*;

    axes![S = 64, T = 16, A = 2, B = 2, C = 2];

    type Chip = m![1];
    type Cluster = m![1];
    type Slice = m![S];

    /// Adds per-element bias through a Way8 read of the `A, B, C` packet.
    #[device(chip = 1, pe = 1)]
    pub fn way8_axes_consecutive(
        device: &mut Device,
        input: &DramTensor<i32, Chip, m![S, T, A, B, C]>,
        bias: &DramTensor<i32, Chip, m![S, T, A, B, C]>,
    ) -> DramTensor<i32, Chip, m![S, T, A, B, C]> {
        let input_dm = input.to_dm::<Cluster, Slice, m![T, A, B, C]>(&mut device.tdma);
        let bias_dm = bias.to_dm::<Cluster, Slice, m![T, A, B, C]>(&mut device.tdma);

        let bias_vrf: VrfTensor<i32, Chip, Cluster, Slice, m![T, A, B, C]> = device
            .sub
            .begin(bias_dm.view())
            .fetch::<m![T], m![A, B, C]>()
            .collect::<m![T], m![A, B, C]>()
            .to_vrf();

        device
            .main
            .begin(input_dm.view())
            .fetch::<m![T], m![A, B, C]>()
            .collect::<m![T], m![A, B, C]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::AddFxp, bias_vrf.view())
            .vector_final()
            .commit_trim::<m![A, B, C]>()
            .commit::<m![T, A, B, C]>()
            .to_dram(&mut device.tdma)
    }

    /// Adds one broadcast bias per Way8 packet.
    #[device(chip = 1, pe = 1)]
    pub fn way8_axes_broadcast(
        device: &mut Device,
        input: &DramTensor<i32, Chip, m![S, T, A, B, C]>,
        bias: &DramTensor<i32, Chip, m![S, T]>,
    ) -> DramTensor<i32, Chip, m![S, T, A, B, C]> {
        let input_dm = input.to_dm::<Cluster, Slice, m![T, A, B, C]>(&mut device.tdma);
        let bias_dm = bias.to_dm::<Cluster, Slice, m![T]>(&mut device.tdma);

        let bias_vrf: VrfTensor<i32, Chip, Cluster, Slice, m![T]> = device
            .sub
            .begin(bias_dm.view())
            .fetch::<m![T / 8], m![T % 8]>()
            .collect::<m![T / 8], m![T % 8]>()
            .to_vrf();

        device
            .main
            .begin(input_dm.view())
            .fetch::<m![T], m![A, B, C]>()
            .collect::<m![T], m![A, B, C]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::AddFxp, bias_vrf.view())
            .vector_final()
            .commit_trim::<m![A, B, C]>()
            .commit::<m![T, A, B, C]>()
            .to_dram(&mut device.tdma)
    }

    /// Divides by per-element scales through Way4 reads of `B, C`, with `A` in time.
    #[device(chip = 1, pe = 1)]
    pub fn way4_axes_consecutive(
        device: &mut Device,
        input: &DramTensor<f32, Chip, m![S, T, A, B, C]>,
        scale: &DramTensor<f32, Chip, m![S, T, A, B, C]>,
    ) -> DramTensor<f32, Chip, m![S, T, A, B, C]> {
        let input_dm = input.to_dm::<Cluster, Slice, m![T, A, B, C]>(&mut device.tdma);
        let scale_dm = scale.to_dm::<Cluster, Slice, m![T, A, B, C]>(&mut device.tdma);

        let scale_vrf: VrfTensor<f32, Chip, Cluster, Slice, m![T, A, B, C]> = device
            .sub
            .begin(scale_dm.view())
            .fetch::<m![T], m![A, B, C]>()
            .collect::<m![T], m![A, B, C]>()
            .to_vrf();

        device
            .main
            .begin(input_dm.view())
            .fetch::<m![T], m![A, B, C]>()
            .collect::<m![T], m![A, B, C]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![T, A], m![B, C]>()
            .vector_fp_div(scale_vrf.view())
            .vector_widen_concat::<m![T], m![A, B, C]>()
            .vector_final()
            .commit_trim::<m![A, B, C]>()
            .commit::<m![T, A, B, C]>()
            .to_dram(&mut device.tdma)
    }

    /// Divides by one broadcast scale per Way4 packet.
    #[device(chip = 1, pe = 1)]
    pub fn way4_axes_broadcast(
        device: &mut Device,
        input: &DramTensor<f32, Chip, m![S, T, A, B, C]>,
        scale: &DramTensor<f32, Chip, m![S, T, A]>,
    ) -> DramTensor<f32, Chip, m![S, T, A, B, C]> {
        let input_dm = input.to_dm::<Cluster, Slice, m![T, A, B, C]>(&mut device.tdma);
        let scale_dm = scale.to_dm::<Cluster, Slice, m![T, A]>(&mut device.tdma);

        let scale_vrf: VrfTensor<f32, Chip, Cluster, Slice, m![T, A]> = device
            .sub
            .begin(scale_dm.view())
            .fetch::<m![T / 4], m![T % 4, A]>()
            .collect::<m![T / 4], m![T % 4, A]>()
            .to_vrf();

        device
            .main
            .begin(input_dm.view())
            .fetch::<m![T], m![A, B, C]>()
            .collect::<m![T], m![A, B, C]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![T, A], m![B, C]>()
            .vector_fp_div(scale_vrf.view())
            .vector_widen_concat::<m![T], m![A, B, C]>()
            .vector_final()
            .commit_trim::<m![A, B, C]>()
            .commit::<m![T, A, B, C]>()
            .to_dram(&mut device.tdma)
    }
}
