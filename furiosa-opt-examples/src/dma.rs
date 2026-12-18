//! Kernels for DMA tests.

use furiosa_opt_std::prelude::*;

axes![A = 65536, B = 1024, PA = 256, PC = 5, PD = 8, PV = 2];

type Chip = m![1];
type Cluster = m![1 # 2];

/// Copies `lhs` and `rhs` to two separate DRAM outputs. Guards vISA multiple-output lowering;
/// distinct content pins tuple order `(lhs, rhs)`. `PD = 8` is DMA-aligned, so the round trip
/// stays dense.
#[device(chip = 1)]
pub fn dup_two(
    device: &mut Device,
    lhs: &DramTensor<i32, Chip, m![PA, PD]>,
    rhs: &DramTensor<i32, Chip, m![PA, PD]>,
) -> (DramTensor<i32, Chip, m![PA, PD]>, DramTensor<i32, Chip, m![PA, PD]>) {
    let dl: DmTensor<i32, Chip, Cluster, m![PA], m![PD]> = lhs.to_dm(&mut device.tdma);
    let dr: DmTensor<i32, Chip, Cluster, m![PA], m![PD]> = rhs.to_dm(&mut device.tdma);
    (dl.to_dram(&mut device.tdma), dr.to_dram(&mut device.tdma))
}

/// The dense `i32` DRAM shape shared by the multiple-output copy kernels, and its DM landing shape.
type DupDram = DramTensor<i32, Chip, m![PA, PD]>;
type DupDm = DmTensor<i32, Chip, Cluster, m![PA], m![PD]>;

/// Single-output copy with a bare (non-tuple) return.
#[device(chip = 1)]
pub fn dup_one(device: &mut Device, input: &DupDram) -> DupDram {
    let dm: DupDm = input.to_dm(&mut device.tdma);
    dm.to_dram(&mut device.tdma)
}

/// Eight outputs alternating between two inputs (`a, b, a, b, ...`) so adjacent outputs differ.
/// Stresses multiple-output lowering and pins order beyond two outputs.
#[device(chip = 1)]
#[expect(clippy::type_complexity)]
pub fn dup_many(
    device: &mut Device,
    a: &DupDram,
    b: &DupDram,
) -> (DupDram, DupDram, DupDram, DupDram, DupDram, DupDram, DupDram, DupDram) {
    let da: DupDm = a.to_dm(&mut device.tdma);
    let db: DupDm = b.to_dm(&mut device.tdma);
    (
        da.to_dram(&mut device.tdma),
        db.to_dram(&mut device.tdma),
        da.to_dram(&mut device.tdma),
        db.to_dram(&mut device.tdma),
        da.to_dram(&mut device.tdma),
        db.to_dram(&mut device.tdma),
        da.to_dram(&mut device.tdma),
        db.to_dram(&mut device.tdma),
    )
}

/// Mixes both in-place output forms with a regular returned tensor. Each output copies a distinct
/// input so a permutation of the lowered output order is observable.
#[device(chip = 1)]
pub fn mixed_inplace_and_returned_outputs(
    device: &mut Device,
    for_ref: &DupDram,
    for_view: &DupDram,
    for_return: &DupDram,
    by_ref: &mut DupDram,
    by_view: DramTensorViewMut<'_, i32, Chip, m![1 #{!} 2, PA, PD]>,
) -> DupDram {
    let for_ref: DupDm = for_ref.to_dm(&mut device.tdma);
    let for_view: DupDm = for_view.to_dm(&mut device.tdma);
    let for_return: DupDm = for_return.to_dm(&mut device.tdma);
    for_ref.view().to_dram_view(&mut device.tdma, by_ref.view_mut());
    for_view.view().to_dram_view(&mut device.tdma, by_view);
    for_return.to_dram(&mut device.tdma)
}

/// Oracle: `output == input`.
#[device(chip = 1)]
pub fn spm_roundtrip(
    device: &mut Device,
    input: &DramTensor<i32, Chip, m![PA, PV]>,
) -> DramTensor<i32, Chip, m![PA, PV]> {
    let dm: DmTensor<i32, Chip, Cluster, m![PA], m![PV]> = input.to_dm(&mut device.tdma);
    let spm: SpmTensor<i32, Chip, Cluster, m![PA % 4], m![PA / 4, PV]> = dm.to_spm(&mut device.tdma);
    let back: DmTensor<i32, Chip, Cluster, m![PA], m![PV]> = spm.to_dm(&mut device.tdma);

    back.to_dram(&mut device.tdma)
}

/// Regression guard for the padded-tail DMA path: an in-slice tail axis whose live size is not
/// DMA-aligned round-trips only when padded to an aligned packet. Here `PC = 5` (i32 = 20 bytes)
/// pads to `8` (32 bytes) on both the DRAM and DM sides; the tail alignment pins to the Access-class
/// packet size, so the burst strides the padded 8-cell packet instead of collapsing to the 5 live
/// cells (20 bytes) and failing the tail alignment check. The DRAM side must declare the
/// padding too, because a dense `m![PA, PC]` source (DRAM stride 20) is rejected at the load.
#[device(chip = 1)]
pub fn padded_tail_alignment(
    device: &mut Device,
    input: &DramTensor<i32, Chip, m![PA, PC # 8]>,
) -> DramTensor<i32, Chip, m![PA, PC # 8]> {
    let dm: DmTensor<i32, Chip, Cluster, m![PA], m![PC # 8]> = input.to_dm(&mut device.tdma);
    dm.to_dram(&mut device.tdma)
}
