use furiosa_opt_std::prelude::*;

pub mod axes;

pub(crate) mod kernel;

pub type Chip = m![1];

/// Number of transformer decoder layers in Qwen3-0.5B.
pub const LAYERS: usize = 28;

pub mod ops {
    use super::axes::*;
    use super::kernel::*;
    use super::*;

    type Cluster = m![1 # 2];
    type Slice = m![1 # 256];

    pub(crate) type SliceP4 = m![Dummy64, 1 # 4];
    pub(crate) type SliceN32 = m![N, 1 # 32];

    #[device(chip = 1)]
    pub fn embedding(
        device: &mut Device,
        input: &DramTensor<bf16, Chip, m![H]>,
        out: &mut DramTensor<bf16, Chip, m![H]>,
    ) {
        input.view().to_dram_view(&mut device.tdma, out.view_mut());
    }

    #[device(chip = 1)]
    pub fn projection(
        device: &mut Device,
        x: &DramTensor<bf16, Chip, m![H]>,
        q_weight: &DramTensor<bf16, Chip, m![Q, H]>,
        k_weight: &DramTensor<bf16, Chip, m![P, H]>,
        v_weight: &DramTensor<bf16, Chip, m![P, H]>,
        input_rms_weight: &DramTensor<bf16, Chip, m![H]>,
        q_rms_weight: &DramTensor<bf16, Chip, m![D]>,
        k_rms_weight: &DramTensor<bf16, Chip, m![D]>,
        kv_offset: &DramTensor<i32, Chip, m![1]>,
        cos: &DramTensor<bf16, Chip, m![D]>,
        sin: &DramTensor<bf16, Chip, m![D]>,
        k_cache: &mut DramTensor<bf16, Chip, m![T, N, D]>,
        v_cache: &mut DramTensor<bf16, Chip, m![T, N, D]>,
        q_out: &mut DramTensor<bf16, Chip, m![N, G, D]>,
    ) {
        let x: DmTensor<bf16, Chip, Cluster, SliceP4, m![H]> = x.to_dm(&mut device.tdma);
        let x: DmTensor<bf16, Chip, Cluster, SliceP4, m![H]> = rmsnorm::forward(device, &x, input_rms_weight);

        let q: DmTensor<bf16, Chip, Cluster, SliceN32, m![G, D]> = projection::proj_q(device, x.view(), q_weight);
        let k: DmTensor<bf16, Chip, Cluster, SliceN32, m![D]> = projection::proj_k(device, x.view(), k_weight);
        projection::proj_v(device, x.view(), kv_offset, v_weight, v_cache);

        let q: DmTensor<bf16, Chip, Cluster, SliceN32, m![G, D]> = rmsnorm::forward_q(device, &q, q_rms_weight);
        let k: DmTensor<bf16, Chip, Cluster, SliceN32, m![D]> = rmsnorm::forward_k(device, &k, k_rms_weight);

        let q: DmTensor<bf16, Chip, Cluster, SliceN32, m![G, D]> =
            rope::apply_rope(device, &q, &k, kv_offset, cos, sin, k_cache);
        q.view().to_dram_view(&mut device.tdma, q_out.view_mut());
    }

    #[device(chip = 1)]
    pub fn attention_forward_first(
        device: &mut Device,
        q: &DramTensor<bf16, Chip, m![N, G, D]>,
        k: &DramTensor<bf16, Chip, m![T, N, D]>,
        v: &DramTensor<bf16, Chip, m![T, N, D]>,
        mask: &DramTensor<f32, Chip, m![T]>,
        max_dram: &mut DramTensor<f32, Chip, m![N, G]>,
        sum_dram: &mut DramTensor<f32, Chip, m![N, G]>,
        out_dram: &mut DramTensor<bf16, Chip, m![N, G, D]>,
    ) {
        attention::forward_first(device, q, k, v, mask, max_dram, sum_dram, out_dram);
    }

    #[device(chip = 1)]
    pub fn attention_forward(
        device: &mut Device,
        q: &DramTensor<bf16, Chip, m![N, G, D]>,
        k: &DramTensor<bf16, Chip, m![T, N, D]>,
        v: &DramTensor<bf16, Chip, m![T, N, D]>,
        mask: &DramTensor<f32, Chip, m![T]>,
        max_dram: &mut DramTensor<f32, Chip, m![N, G]>,
        sum_dram: &mut DramTensor<f32, Chip, m![N, G]>,
        out_dram: &mut DramTensor<bf16, Chip, m![N, G, D]>,
    ) {
        attention::forward(device, q, k, v, mask, max_dram, sum_dram, out_dram);
    }

    #[device(chip = 1)]
    pub fn decoder(
        device: &mut Device,
        x: &DramTensor<bf16, Chip, m![N, G, D]>,
        sum_dram: &DramTensor<f32, Chip, m![N, G]>,
        rx_dram: &mut DramTensor<bf16, Chip, m![H]>,
        o_weight: &DramTensor<bf16, Chip, m![H, Q]>,
        post_rms_weight: &DramTensor<bf16, Chip, m![H]>,
        up_weight: &DramTensor<bf16, Chip, m![L, H]>,
        gate_weight: &DramTensor<bf16, Chip, m![L, H]>,
        down_weight: &DramTensor<bf16, Chip, m![H, L]>,
    ) {
        let x: DmTensor<bf16, Chip, Cluster, SliceP4, m![N, G, D]> = x.to_dm(&mut device.tdma);

        let x: DmTensor<bf16, Chip, Cluster, SliceP4, m![N, G, D]> = attention::norm(device, &x, sum_dram);
        let x: DmTensor<bf16, Chip, Cluster, SliceP4, m![Q]> = unsafe { x.reshape() };

        let x: DmTensor<bf16, Chip, Cluster, SliceP4, m![H]> = projection::proj_o(device, x, o_weight);
        let rx: DmTensor<bf16, Chip, Cluster, SliceP4, m![H]> = rx_dram.to_dm(&mut device.tdma);
        let rx: DmTensor<bf16, Chip, Cluster, SliceP4, m![H]> = residual::forward(device, &x, &rx);
        let x: DmTensor<bf16, Chip, Cluster, SliceP4, m![H]> = rmsnorm::forward(device, &rx, post_rms_weight);
        let x: DmTensor<bf16, Chip, Cluster, SliceP4, m![H]> =
            mlp::forward(device, x, up_weight, gate_weight, down_weight);

        let rx: DmTensor<bf16, Chip, Cluster, SliceP4, m![H]> = residual::forward(device, &x, &rx);
        let rx: DmTensor<bf16, Chip, Cluster, Slice, m![H]> = unsafe { rx.reshape() };
        rx.view().to_dram_view(&mut device.tdma, rx_dram.view_mut());
    }

    #[device(chip = 1)]
    pub fn final_layer(
        device: &mut Device,
        input: &DramTensor<bf16, Chip, m![H]>,
        rms_weight: &DramTensor<bf16, Chip, m![H]>,
        lm_head_weight: &DramTensor<bf16, Chip, m![W # 155648 / 8192, W # 155648 % 8192, H]>,
        out: &mut DramTensor<bf16, Chip, m![Wp]>,
    ) {
        let x: DmTensor<bf16, Chip, lm_head::Cluster, lm_head::Slice, m![H]> = input.to_dm(&mut device.tdma);
        let x: DmTensor<bf16, Chip, lm_head::Cluster, lm_head::Slice, m![H]> = rmsnorm::forward(device, &x, rms_weight);
        let lm_head_weight: DramTensorView<'_, bf16, Chip, m![Wp / 8192, Wp % 8192, H]> =
            unsafe { lm_head_weight.view().reshape() };

        lm_head::forward(device, &x, lm_head_weight, out);
    }
}
