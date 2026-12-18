//! Rejection fixtures for invalid SPM index placement.

use furiosa_opt_std::prelude::*;

pub use crate::scatter_gather::{C, CL, D, Few, G, K, SC};

axes![SI = 2];

type Chip = m![1];
type PaddedCluster = m![1 # 2];
type BroadcastCluster = m![2];
type PlacedCluster = m![CL];
type PlacedPE = m![G / 128];

/// Rejects an SPM indirect index partitioned across PEs instead of kept on PE 0.
#[device(chip = 1)]
pub fn invalid_gather_index_across_pes(
    device: &mut Device,
    table: &DramTensor<bf16, Chip, m![K, D]>,
    index: &DramTensor<i32, Chip, m![G]>,
) -> DramTensor<bf16, Chip, m![G, D]> {
    let index_dm: DmTensor<i32, Chip, BroadcastCluster, m![G / 2], m![G % 2]> = index.to_dm(&mut device.tdma);
    let index_spm: SpmTensor<i32, Chip, BroadcastCluster, PlacedPE, m![G % 128]> = index_dm.to_spm(&mut device.tdma);
    let values_dm: DmTensor<bf16, Chip, PaddedCluster, m![G / 2], m![G % 2, D]> = table
        .gather::<m![K], m![D]>()
        .by_spm_positions::<m![G % 128]>(&index_spm)
        .to_dm::<PaddedCluster, m![G / 2], m![G % 2, D]>(&mut device.tdma);

    values_dm.to_dram(&mut device.tdma)
}

/// Rejects SPM byte offsets on PEs other than the ones whose slices gather them: PE k's DMA would
/// have to collect its share from every PE's scratchpad.
#[device(chip = 1)]
pub fn invalid_gather_byte_offsets_on_other_pes(
    device: &mut Device,
    table: &DramTensor<bf16, Chip, m![K, D]>,
    index: &DramTensor<i32, Chip, m![G]>,
) -> DramTensor<bf16, Chip, m![G, D]> {
    type Slice = m![G / 2];

    let index_dm: DmTensor<i32, Chip, BroadcastCluster, Slice, m![G % 2]> = index.to_dm(&mut device.tdma);
    let index_spm: SpmTensor<i32, Chip, BroadcastCluster, m![G % 4], m![G / 4]> = index_dm.to_spm(&mut device.tdma);
    let values_dm: DmTensor<bf16, Chip, PaddedCluster, Slice, m![G % 2, D]> = table
        .gather::<m![K], m![D]>()
        .by_spm_byte_offsets::<m![G % 4, G / 4]>(&index_spm)
        .to_dm(&mut device.tdma);

    values_dm.to_dram(&mut device.tdma)
}

/// Rejects SPM byte offsets held in cluster 0 alone for values on both clusters: cluster 1's DMA
/// cannot read cluster 0's scratchpads.
#[device(chip = 1)]
pub fn invalid_gather_byte_offsets_in_other_cluster(
    device: &mut Device,
    table: &DramTensor<bf16, Chip, m![K, D]>,
    index: &DramTensor<i32, Chip, m![CL, Few]>,
) -> DramTensor<bf16, Chip, m![CL, Few, D]> {
    let index_dm: DmTensor<i32, Chip, PaddedCluster, m![1 # 256], m![CL, Few]> = index.to_dm(&mut device.tdma);
    let index_spm: SpmTensor<i32, Chip, PaddedCluster, m![1 # 4], m![CL, Few]> = index_dm.to_spm(&mut device.tdma);
    let values_dm: DmTensor<bf16, Chip, PlacedCluster, m![1 # 256], m![Few, D]> = table
        .gather::<m![K], m![D]>()
        .by_spm_byte_offsets::<m![CL, Few]>(&index_spm)
        .to_dm(&mut device.tdma);

    values_dm.to_dram(&mut device.tdma)
}

/// Rejects SPM positions held in cluster 0 alone for values on both clusters.
#[device(chip = 1)]
pub fn invalid_gather_positions_in_other_cluster(
    device: &mut Device,
    table: &DramTensor<bf16, Chip, m![K, D]>,
    index: &DramTensor<i32, Chip, m![CL, Few]>,
) -> DramTensor<bf16, Chip, m![CL, Few, D]> {
    let index_dm: DmTensor<i32, Chip, PaddedCluster, m![1 # 256], m![CL, Few]> = index.to_dm(&mut device.tdma);
    let index_spm: SpmTensor<i32, Chip, PaddedCluster, m![1 # 4], m![CL, Few]> = index_dm.to_spm(&mut device.tdma);
    let values_dm: DmTensor<bf16, Chip, PlacedCluster, m![1 # 256], m![Few, D]> = table
        .gather::<m![K], m![D]>()
        .by_spm_positions::<m![CL, Few]>(&index_spm)
        .to_dm(&mut device.tdma);

    values_dm.to_dram(&mut device.tdma)
}

/// Rejects a scatter's SPM byte offsets split across PEs unlike the updates' slices.
#[device(chip = 1)]
pub fn invalid_scatter_byte_offsets_on_other_pes(
    device: &mut Device,
    data: &DramTensor<bf16, Chip, m![K, D]>,
    index: &DramTensor<i32, Chip, m![K]>,
    output: &mut DramTensor<bf16, Chip, m![C, D]>,
) {
    let data_dm: DmTensor<bf16, Chip, PaddedCluster, m![K / 2], m![K % 2, D]> = data.to_dm(&mut device.tdma);
    let index_dm: DmTensor<i32, Chip, PaddedCluster, m![K / 2], m![K % 2]> = index.to_dm(&mut device.tdma);
    let index_spm: SpmTensor<i32, Chip, PaddedCluster, m![K % 4], m![K / 4]> = index_dm.to_spm(&mut device.tdma);

    output
        .scatter::<m![C], m![D]>()
        .by_spm_byte_offsets::<m![K % 4, K / 4]>(&index_spm)
        .from_dm(&mut device.tdma, data_dm);
}

/// Rejects a scatter's SPM byte offsets held in cluster 0 alone for updates on both clusters.
#[device(chip = 1)]
pub fn invalid_scatter_byte_offsets_in_other_cluster(
    device: &mut Device,
    data: &DramTensor<bf16, Chip, m![CL, Few, D]>,
    index: &DramTensor<i32, Chip, m![CL, Few]>,
    output: &mut DramTensor<bf16, Chip, m![C, D]>,
) {
    let data_dm: DmTensor<bf16, Chip, PlacedCluster, m![1 # 256], m![Few, D]> = data.to_dm(&mut device.tdma);
    let index_dm: DmTensor<i32, Chip, PaddedCluster, m![1 # 256], m![CL, Few]> = index.to_dm(&mut device.tdma);
    let index_spm: SpmTensor<i32, Chip, PaddedCluster, m![1 # 4], m![CL, Few]> = index_dm.to_spm(&mut device.tdma);

    output
        .scatter::<m![C], m![D]>()
        .by_spm_byte_offsets::<m![CL, Few]>(&index_spm)
        .from_dm(&mut device.tdma, data_dm);
}

/// Rejects an index distributed over chips of its own, which names rows the table holds on
/// another chip. There is no inter-chip indirect DMA to fetch them.
#[device(chip = 2)]
pub fn invalid_gather_index_on_other_chips(
    device: &mut Device,
    table: &DramTensor<bf16, m![SC], m![K, D]>,
    index: &DramTensor<i32, m![SI], m![G]>,
) -> DramTensor<bf16, m![SC], m![G, D]> {
    let values: DmTensor<bf16, m![SC], PaddedCluster, m![G / 2], m![G % 2, D]> = table
        .gather::<m![K], m![D]>()
        .by_dram_byte_offsets::<m![G]>(index.view())
        .to_dm(&mut device.tdma);

    values.to_dram(&mut device.tdma)
}
