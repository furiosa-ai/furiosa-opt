#![expect(clippy::type_complexity)]

use furiosa_opt_examples::reshape::{different_axes::reshape_different_num_axes, reshape};
use furiosa_opt_std::prelude::*;

#[tokio::test]
async fn test_reshape() -> eyre::Result<()> {
    use furiosa_opt_examples::reshape::{A, B, C, D, E, F, G, H, I};

    let mut device = Device::new(reshape.topology())?;

    let dram_tensor: DramTensor<i32, m![A / 4 % 4], m![A / 16, A % 4, B]> =
        HostTensor::<i32, m![A, B]>::from_vec((0..256 * 4096).collect::<Vec<_>>())
            .to_dram::<m![A / 4 % 4], m![A / 16, A % 4, B]>(&mut device.pdma)
            .await?;

    let output = launch(reshape, (&mut device, &dram_tensor)).await?;

    assert_eq!(
        output
            .to_host::<m![C, D, E, F, G, H, I]>(&mut device.pdma)
            .await?
            .into_vec(),
        Tensor::<i32, m![C, D, E, F, G, H, I]>::from_vec(
            (0..256 * 4096)
                .map(|x| {
                    let index_a_4 = x / (2 * 16 * 16 * 16 * 2 * 16);
                    let index_a_2 = x % (2 * 16 * 16 * 16 * 2 * 16) / (16 * 16 * 16 * 2 * 16);
                    let index_b_1 = x % (16 * 16 * 16 * 2 * 16) / (16 * 16 * 2 * 16);
                    let index_b_16 = x % (16 * 16 * 2 * 16) / (16 * 2 * 16);
                    let index_b_256 = x % (16 * 2 * 16) / (2 * 16);
                    let index_a_1 = x % (2 * 16) / 16;
                    let index_a_16 = x % 16;

                    let out_index_a = index_a_16 * 16 + index_a_4 * 4 + index_a_2 * 2 + index_a_1;
                    let out_index_b = index_b_256 * 256 + index_b_16 * 16 + index_b_1;

                    out_index_a * 4096 + out_index_b
                })
                .collect::<Vec<_>>(),
        )
        .into_vec(),
    );

    Ok(())
}

#[tokio::test]
async fn test_reshape_different_num_axes() -> eyre::Result<()> {
    use furiosa_opt_examples::reshape::different_axes::{A, B, C, D, E, F};

    let mut device = Device::new(reshape_different_num_axes.topology())?;

    let dram_tensor: DramTensor<i32, m![A / 4 % 4], m![A / 16, A % 4, B]> =
        HostTensor::<i32, m![A, B]>::from_vec((0..256 * 4096).collect::<Vec<_>>())
            .to_dram::<m![A / 4 % 4], m![A / 16, A % 4, B]>(&mut device.pdma)
            .await?;

    let output = launch(reshape_different_num_axes, (&mut device, &dram_tensor)).await?;

    assert_eq!(
        output.to_host::<m![C, D, E, F]>(&mut device.pdma).await?.into_vec(),
        Tensor::<i32, m![C, D, E, F]>::from_vec(
            (0..256 * 4096)
                .map(|x| {
                    let index_a_4 = x / (2 * 16 * 16 * 16 * 2 * 16);
                    let index_a_2 = x % (2 * 16 * 16 * 16 * 2 * 16) / (16 * 16 * 16 * 2 * 16);
                    let index_b_1 = x % (16 * 16 * 16 * 2 * 16) / (16 * 16 * 2 * 16);
                    let index_b_16 = x % (16 * 16 * 2 * 16) / (16 * 2 * 16);
                    let index_b_256 = x % (16 * 2 * 16) / (2 * 16);
                    let index_a_1 = x % (2 * 16) / 16;
                    let index_a_16 = x % 16;

                    let out_index_a = index_a_16 * 16 + index_a_4 * 4 + index_a_2 * 2 + index_a_1;
                    let out_index_b = index_b_256 * 256 + index_b_16 * 16 + index_b_1;

                    out_index_a * 4096 + out_index_b
                })
                .collect::<Vec<_>>(),
        )
        .into_vec(),
    );

    Ok(())
}
