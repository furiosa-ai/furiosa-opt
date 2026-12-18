pub mod simpl {
    use furiosa_opt_std::prelude::*;

    axes![A = 512, B = 8];

    #[device(chip = 1)]
    pub fn view_simpl(
        device: &mut Device,
        input_dram: &DramTensor<i32, m![1], m![A, B]>,
    ) -> DramTensor<i32, m![1], m![A, B]> {
        // Transfer input tensor to DM with shape:
        // - (A=512/256) on the cluster dimension,
        // - (A=512%256) on the slice dimension,
        // - (B=8) on the element dimension.
        let input = input_dram.to_dm::<m![A / 256], m![A % 256], m![B]>(&mut device.tdma);

        // Allocate output tensor in DM with the same shape as input.
        let mut output = DmTensor::<i32, m![1], m![A / 256], m![A % 256], m![B]>::new();

        // Create views on input (B=0,1,2,3) and output (B=2,3,4,5), and copy data from input to output.
        let input0123 = input.view().tile::<m![B], 4, m![B = 4 # 8]>(0);
        let output2345 = output.view_mut().tile::<m![B], 4, m![B = 4 #{!} 8]>(2);
        input0123.to_dm_view(&mut device.tdma, output2345);

        // Create views on input (B=4,5) and output (B=6,7), and copy data from input to output.
        let input45 = input.view().tile::<m![B], 2, m![B = 2 # 8]>(4);
        let output67 = output.view_mut().tile::<m![B], 2, m![B = 2 #{!} 8]>(6);
        input45.to_dm_view(&mut device.tdma, output67);

        // Create views on input (B=6,7) and output (B=0,1), and copy data from input to output.
        let input67 = input.view().tile::<m![B], 2, m![B = 2 # 8]>(6);
        let output01 = output.view_mut().tile::<m![B], 2, m![B = 2 #{!} 8]>(0);
        input67.to_dm_view(&mut device.tdma, output01);

        // Transfer output tensor back to DRAM.
        output.to_dram(&mut device.tdma)
    }
}

pub mod nested {
    use furiosa_opt_std::prelude::*;

    axes![A = 512, B = 528];

    #[device(chip = 1)]
    pub fn view_nested(
        device: &mut Device,
        input_dram: &DramTensor<i32, m![1], m![A, B]>,
    ) -> DramTensor<i32, m![1], m![A, B]> {
        let input = input_dram.to_dm::<m![A / 256], m![A % 256], m![B]>(&mut device.tdma);
        let mut output = DmTensor::<i32, m![1], m![A / 256], m![A % 256], m![B]>::new();

        // Define the whole output first (full copy) so no position is left `Uninit`.
        input.view().to_dm_view(&mut device.tdma, output.view_mut());

        let in_nested = input
            .view()
            .tile::<m![B], 264, m![B = 264 # 528]>(0)
            .tile::<m![B = 264 # 528], 132, m![B = 132 # 528]>(0);
        let out_nested = output
            .view_mut()
            .tile::<m![B], 264, m![B = 264 #{!} 528]>(0)
            .tile::<m![B = 264 #{!} 528], 132, m![B = 132 #{!} 528]>(0);
        in_nested.to_dm_view(&mut device.tdma, out_nested);

        output.to_dram(&mut device.tdma)
    }
}

/// Tile widths that do not divide their axis: each window keeps its `Resize` through the DMA.
pub mod nondividing {
    use furiosa_opt_std::prelude::*;

    axes![A = 512, B = 8, C = 2, P = 64, K = 22, L = 8, R = 96];

    /// [`super::simpl::view_simpl`] with widths 3 + 5 of `B`, rotating it by 5. `C` keeps each SRAM
    /// run a multiple of 8 bytes.
    #[device(chip = 1)]
    pub fn view_nondividing(
        device: &mut Device,
        input_dram: &DramTensor<i32, m![1], m![A, B, C]>,
    ) -> DramTensor<i32, m![1], m![A, B, C]> {
        let input = input_dram.to_dm::<m![A / 256], m![A % 256], m![B, C]>(&mut device.tdma);
        let mut output = DmTensor::<i32, m![1], m![A / 256], m![A % 256], m![B, C]>::new();

        let input012 = input.view().tile::<m![B], 3, m![B = 3 # 8, C]>(0);
        let output567 = output.view_mut().tile::<m![B], 3, m![B = 3 #{!} 8, C]>(5);
        input012.to_dm_view(&mut device.tdma, output567);

        let input34567 = input.view().tile::<m![B], 5, m![B = 5 # 8, C]>(3);
        let output01234 = output.view_mut().tile::<m![B], 5, m![B = 5 #{!} 8, C]>(0);
        input34567.to_dm_view(&mut device.tdma, output01234);

        output.to_dram(&mut device.tdma)
    }

    /// Splits the middle `K` unevenly (8 + 8 + 6) through DM and writes the chunks back reversed:
    /// `[16, 22)` to `[0, 6)`, `[8, 16)` to `[6, 14)`, `[0, 8)` to `[14, 22)`.
    #[device(chip = 1, pe = 1)]
    pub fn dram_nondividing(
        device: &mut Device,
        input: &DramTensor<i32, m![1], m![P, K, L]>,
    ) -> DramTensor<i32, m![1], m![P, K, L]> {
        let mut output = DramTensor::<i32, m![1], m![P, K, L]>::new();

        let k0: DmTensor<i32, m![1], m![1], m![P], m![K = 8, L]> = input
            .view()
            .tile::<m![K], 8, m![P, K = 8 # 22, L]>(0)
            .to_dm(&mut device.tdma);
        let k1: DmTensor<i32, m![1], m![1], m![P], m![K = 8, L]> = input
            .view()
            .tile::<m![K], 8, m![P, K = 8 # 22, L]>(8)
            .to_dm(&mut device.tdma);
        let k2: DmTensor<i32, m![1], m![1], m![P], m![K = 6, L]> = input
            .view()
            .tile::<m![K], 6, m![P, K = 6 # 22, L]>(16)
            .to_dm(&mut device.tdma);

        k2.view().to_dram_view(
            &mut device.tdma,
            output.view_mut().tile::<m![K], 6, m![P, K = 6 #{!} 22, L]>(0),
        );
        k1.view().to_dram_view(
            &mut device.tdma,
            output.view_mut().tile::<m![K], 8, m![P, K = 8 #{!} 22, L]>(6),
        );
        k0.view().to_dram_view(
            &mut device.tdma,
            output.view_mut().tile::<m![K], 8, m![P, K = 8 #{!} 22, L]>(14),
        );

        output
    }

    /// Tiles the inner digit `R % 12` by 5 + 7, rotating every 12-row by 7.
    #[device(chip = 1)]
    pub fn inner_digit_nondividing(
        device: &mut Device,
        input: &DramTensor<i32, m![1], m![R]>,
    ) -> DramTensor<i32, m![1], m![R]> {
        let mut output = DramTensor::<i32, m![1], m![R]>::new();

        let head = input.view().tile::<m![R % 12], 5, m![R / 12, R % 12 = 5 # 12]>(0);
        head.to_dram_view(
            &mut device.tdma,
            output
                .view_mut()
                .tile::<m![R % 12], 5, m![R / 12, R % 12 = 5 #{!} 12]>(7),
        );
        let tail = input.view().tile::<m![R % 12], 7, m![R / 12, R % 12 = 7 # 12]>(5);
        tail.to_dram_view(
            &mut device.tdma,
            output
                .view_mut()
                .tile::<m![R % 12], 7, m![R / 12, R % 12 = 7 #{!} 12]>(0),
        );

        output
    }

    /// Tiles the outer digit `R / 12` by 3 + 5 rows, rotating the rows by 5.
    #[device(chip = 1)]
    pub fn outer_digit_nondividing(
        device: &mut Device,
        input: &DramTensor<i32, m![1], m![R]>,
    ) -> DramTensor<i32, m![1], m![R]> {
        let mut output = DramTensor::<i32, m![1], m![R]>::new();

        let head = input.view().tile::<m![R / 12], 3, m![R / 12 = 3 # 8, R % 12]>(0);
        head.to_dram_view(
            &mut device.tdma,
            output
                .view_mut()
                .tile::<m![R / 12], 3, m![R / 12 = 3 #{!} 8, R % 12]>(5),
        );
        let tail = input.view().tile::<m![R / 12], 5, m![R / 12 = 5 # 8, R % 12]>(3);
        tail.to_dram_view(
            &mut device.tdma,
            output
                .view_mut()
                .tile::<m![R / 12], 5, m![R / 12 = 5 #{!} 8, R % 12]>(0),
        );

        output
    }
}

pub mod padding {
    use furiosa_opt_std::prelude::*;

    axes![A = 9, B = 7];
}

pub mod whole_view_mut {
    use furiosa_opt_std::prelude::*;

    axes![S = 128, A = 64, T = 2, E = 8];

    #[device(chip = 1)]
    pub fn write_view_mut(
        device: &mut Device,
        input: &DramTensor<bf16, m![1], m![S]>,
        output: DramTensorViewMut<'_, bf16, m![1], m![S]>,
    ) {
        let dm: DmTensor<bf16, m![1], m![1 # 2], m![1 # 256], m![S]> = input.to_dm(&mut device.tdma);
        dm.view().to_dram_view(&mut device.tdma, output);
    }

    /// Writes through a mutable VRF view and reads it as a vector operand.
    #[device(chip = 1, pe = 1)]
    pub fn write_vrf_view_mut(
        device: &mut Device,
        input: &DramTensor<i32, m![1], m![A, T, E]>,
    ) -> DramTensor<i32, m![1], m![A, T, E]> {
        let input_dm = input.to_dm::<m![1], m![A], m![T, E]>(&mut device.tdma);
        let mut vrf = VrfTensor::<i32, m![1], m![1], m![A], m![T, E]>::new();
        device
            .sub
            .begin(input_dm.view())
            .fetch::<m![T], m![E]>()
            .collect::<m![T], m![E]>()
            .to_vrf_view(vrf.view_mut());

        let output: DmTensor<i32, m![1], m![1], m![A], m![T, E]> = device
            .main
            .begin(input_dm.view())
            .fetch::<m![T], m![E]>()
            .collect::<m![T], m![E]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::AddFxp, vrf.view())
            .vector_final()
            .commit_trim::<m![E]>()
            .commit();

        output.to_dram(&mut device.tdma)
    }
}

/// One layer of a layer-major stack, named by its own axes: an unpad drops the tile's padding and a
/// reshape regroups the live cells.
pub mod layer_reshape {
    use furiosa_opt_std::prelude::*;

    axes![L = 4, A = 512, B = 8, X = 2, Y = 256];

    /// The layer of `stack` at [`LAYER`], with `A` regrouped as `X, Y`.
    pub const LAYER: usize = 2;

    #[device(chip = 1)]
    pub fn view_layer_reshape(
        device: &mut Device,
        stack: &DramTensor<i32, m![1], m![L, A, B]>,
    ) -> DramTensor<i32, m![1], m![X, Y, B]> {
        let layer = stack
            .view()
            .tile::<m![L], 1, m![L = 1 # 4, A, B]>(LAYER)
            .unpad::<m![A, B]>();
        // SAFETY: `X, Y` regroups the layer's `A` in order.
        let layer = unsafe { layer.reshape::<m![1], m![X, Y, B]>() };
        layer
            .to_dm::<m![X], m![Y], m![B]>(&mut device.tdma)
            .to_dram(&mut device.tdma)
    }

    /// Every layer of `stack` through [`view_layer_reshape`]'s unpad and reshape, picked by the loop's
    /// runtime index and written back to its own layer of the output.
    #[device(chip = 1)]
    pub fn view_layer_reshape_loop(
        device: &mut Device,
        stack: &DramTensor<i32, m![1], m![L, A, B]>,
    ) -> DramTensor<i32, m![1], m![L, X, Y, B]> {
        let mut output = DramTensor::<i32, m![1], m![L, X, Y, B]>::new();
        for at in 0..L::SIZE {
            let layer = stack
                .view()
                .tile::<m![L], 1, m![L = 1 # 4, A, B]>(at)
                .unpad::<m![A, B]>();
            // SAFETY: `X, Y` regroups the layer's `A` in order.
            let layer = unsafe { layer.reshape::<m![1], m![X, Y, B]>() };
            layer
                .to_dm::<m![X], m![Y], m![B]>(&mut device.tdma)
                .view()
                .to_dram_view(
                    &mut device.tdma,
                    output.view_mut().tile::<m![L], 1, m![L = 1 #{!} 4, X, Y, B]>(at),
                );
        }
        output
    }
}

/// Structs that hold views of tensors they borrow, so a second name for a tensor needs no second
/// owner of its bytes.
pub mod borrowed {
    use furiosa_opt_std::prelude::*;

    axes![A = 512, B = 8];

    type Rows = DramTensor<i32, m![1], m![A, B]>;
    type RowsView<'a> = DramTensorView<'a, i32, m![1], m![A, B]>;

    /// A computation whose output type names no lifetime of its receiver.
    pub trait Module<I> {
        type Output;
        fn forward(&self, device: &mut Device, input: I) -> Self::Output;
    }

    /// A module that owns its weight.
    #[derive(DeviceSend)]
    pub struct Dense {
        pub weight: Rows,
    }

    /// The weight as a later step reads it, borrowed from its [`Dense`].
    pub struct Flat<'a> {
        weight: RowsView<'a>,
    }

    /// Implemented on the borrow, so the output may borrow the module.
    impl<'a> Module<()> for &'a Dense {
        type Output = Flat<'a>;

        fn forward(&self, _: &mut Device, _: ()) -> Flat<'a> {
            Flat {
                weight: self.weight.view(),
            }
        }
    }

    /// Two lists a step reads, owned (`V = Rows`) or lent as views.
    pub struct Copies<V> {
        send: V,
        receive: V,
    }

    impl Copies<Rows> {
        /// Both lists as views, for a step that only reads them.
        fn lent(&self) -> Copies<RowsView<'_>> {
            Copies {
                send: self.send.view(),
                receive: self.receive.view(),
            }
        }
    }

    fn copy(device: &mut Device, rows: RowsView<'_>) -> Rows {
        rows.to_dm::<m![A / 256], m![A % 256], m![B]>(&mut device.tdma)
            .to_dram(&mut device.tdma)
    }

    /// Reads the weight through the module's borrowed output.
    #[device(chip = 1)]
    pub fn view_borrowed_output(device: &mut Device, dense: &Dense) -> Rows {
        let flat = dense.forward(device, ());
        copy(device, flat.weight)
    }

    /// Lends a struct of owned lists to two steps, the second reading what the first read.
    #[device(chip = 1)]
    pub fn view_lent_struct(device: &mut Device, send: &Rows, receive: &Rows) -> (Rows, Rows) {
        let owned = Copies {
            send: copy(device, send.view()),
            receive: copy(device, receive.view()),
        };
        let first = owned.lent();
        let _ = copy(device, first.send);
        let second = owned.lent();
        (copy(device, second.send), copy(device, second.receive))
    }
}
