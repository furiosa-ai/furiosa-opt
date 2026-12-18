use furiosa_opt_std::prelude::*;

axes![N = 64];

type Chip = m![1];

#[device(chip = 1)]
pub fn f4_indexing(device: &mut Device, input: &DramTensor<f4e2m1, Chip, m![N]>) -> DramTensor<f4e2m1, Chip, m![N]> {
    let mut output = DramTensor::<f4e2m1, Chip, m![N]>::new();
    for i in 0..2 {
        let offset = i * 32;
        let input = input.view().tile::<m![N], 32, m![N = 32 # 64]>(offset);
        let output_view = output.view_mut().tile::<m![N], 32, m![N = 32 #{!} 64]>((1 - i) * 32);
        input.to_dram_view(&mut device.tdma, output_view);
    }
    output
}
