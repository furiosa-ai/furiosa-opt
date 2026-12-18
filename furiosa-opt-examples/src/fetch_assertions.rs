use furiosa_opt_std::prelude::*;

axes![A = 8, B = 32];

type Chip = m![1];
type Cluster = m![1 # 2];
type Slice = m![1 # 256];

pub mod cluster_size {
    use super::*;

    #[device(chip = 1)]
    pub fn valid_cluster_size(
        device: &mut Device,
        input: &DramTensor<i8, Chip, m![A, B]>,
        output: &mut DramTensor<i8, Chip, m![A, B]>,
    ) {
        let input_dm = input.to_dm::<Cluster, Slice, m![A, B]>(&mut device.tdma);

        let result: DmTensor<i8, Chip, Cluster, Slice, m![A, B]> = device
            .main
            .begin(input_dm.view())
            .fetch::<m![A], m![B]>()
            .fetch_cast::<i8>()
            .collect::<m![A], m![B]>()
            .commit_trim::<m![B]>()
            .commit();

        result.view().to_dram_view(&mut device.tdma, output.view_mut());
    }
}

pub mod slice_size {
    use super::*;

    #[device(chip = 1)]
    pub fn valid_slice_size(
        device: &mut Device,
        input: &DramTensor<i8, Chip, m![A, B]>,
        output: &mut DramTensor<i8, Chip, m![A, B]>,
    ) {
        let input_dm = input.to_dm::<Cluster, Slice, m![A, B]>(&mut device.tdma);

        let result: DmTensor<i8, Chip, Cluster, Slice, m![A, B]> = device
            .main
            .begin(input_dm.view())
            .fetch::<m![A], m![B]>()
            .fetch_cast::<i8>()
            .collect::<m![A], m![B]>()
            .commit_trim::<m![B]>()
            .commit();

        result.view().to_dram_view(&mut device.tdma, output.view_mut());
    }
}
