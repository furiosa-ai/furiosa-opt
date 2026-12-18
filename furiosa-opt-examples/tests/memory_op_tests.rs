use furiosa_opt_examples::memory_op::{A, B, Q, T, commit_view_bottom_pad, dm_relayout};
use furiosa_opt_std::prelude::*;
use rand::SeedableRng;
use rand::rngs::SmallRng;

#[tokio::test]
async fn test_dm_relayout() -> eyre::Result<()> {
    let mut device = Device::new(dm_relayout.topology())?;
    let dram: DramTensor<i32, m![1], m![A, B]> =
        HostTensor::<i32, m![A, B]>::from_vec((0..256 * 4096).collect::<Vec<_>>())
            .to_dram::<m![1], m![A, B]>(&mut device.pdma)
            .await?;
    launch(dm_relayout, (&mut device, &dram)).await?;

    Ok(())
}

/// `commit_view` into a down-padded tiled `view_mut` — checks bottom padding.
#[tokio::test]
async fn test_commit_view_bottom_pad() -> eyre::Result<()> {
    let mut device = Device::new(commit_view_bottom_pad.topology())?;

    let mut rng = SmallRng::seed_from_u64(42);
    let input = HostTensor::<f32, m![T, Q % 56 = 8]>::rand(&mut rng)
        .to_dram::<m![1], m![T, Q % 56 = 8]>(&mut device.pdma)
        .await?;

    launch(commit_view_bottom_pad, (&mut device, &input)).await?;

    Ok(())
}
