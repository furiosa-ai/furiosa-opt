#![expect(clippy::type_complexity)]

use furiosa_opt_std::prelude::*;

axes![A = 256, B = 4096, C = 4, D = 2, E = 16, F = 16, G = 16, H = 2, I = 16,];

#[device(chip = 4)]
pub fn reshape(
    device: &mut Device,
    dram_tensor: &DramTensor<i32, m![A / 4 % 4], m![A / 16, A % 4, B]>,
) -> DramTensor<i32, m![C], m![D, E, F, G, H, I]> {
    let dram_transposed: DramTensor<i32, m![A / 4 % 4], m![A % 4, B, A / 16]> = dram_tensor.to_dram(&mut device.tdma);
    let dm_tensor: DmTensor<i32, m![A / 4 % 4], m![A / 2 % 2], m![B % 16, B / 16 % 16], m![B / 256, A % 2, A / 16]> =
        dram_transposed.to_dm(&mut device.tdma);

    let reshaped: DmTensor<i32, m![C], m![D], m![E, F], m![G, H, I]> = unsafe { dm_tensor.reshape() };

    reshaped.to_dram(&mut device.tdma)
}

// Note: This test uses different shape definitions, so it's in a separate module
pub mod different_axes {
    use furiosa_opt_std::prelude::*;

    axes![A = 256, B = 4096, C = 4, D = 2, E = 256, F = 512,];

    #[device(chip = 4)]
    pub fn reshape_different_num_axes(
        device: &mut Device,
        dram_tensor: &DramTensor<i32, m![A / 4 % 4], m![A / 16, A % 4, B]>,
    ) -> DramTensor<i32, m![C], m![D, E, F]> {
        let dram_transposed: DramTensor<i32, m![A / 4 % 4], m![A % 4, B, A / 16]> =
            dram_tensor.to_dram(&mut device.tdma);

        let dm_tensor: DmTensor<
            i32,
            m![A / 4 % 4],
            m![A / 2 % 2],
            m![B % 16, B / 16 % 16],
            m![B / 256, A % 2, A / 16],
        > = dram_transposed.to_dm(&mut device.tdma);

        let reshaped: DmTensor<i32, m![C], m![D], m![E], m![F]> = unsafe { dm_tensor.reshape() };

        reshaped.to_dram(&mut device.tdma)
    }
}
