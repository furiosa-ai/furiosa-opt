#[path = "support/reduce.rs"]
mod reduce_common;

use furiosa_opt_examples::cluster_reduce::{
    A, B, C, D, X, all_gather, all_gather_after_reduce_scatter, all_reduce, cluster_slice_element_tile,
    cluster_swap_element_tile, reduce_scatter,
};
use furiosa_opt_std::prelude::*;
use reduce_common::{all_reduced, all_reduced_shards, gathered_shards, reduce_scattered, sequential_i32};

fn input_data() -> Vec<i32> {
    sequential_i32(A::SIZE * B::SIZE * C::SIZE * D::SIZE)
}

async fn input(device: &mut Device) -> eyre::Result<DramTensor<i32, m![1], m![A, B, C, D]>> {
    Ok(HostTensor::<i32, m![A, B, C, D]>::from_vec(input_data())
        .to_dram(&mut device.pdma)
        .await?)
}

async fn partials(device: &mut Device) -> eyre::Result<DramTensor<i32, m![1], m![A, C, D]>> {
    Ok(
        HostTensor::<i32, m![A, C, D]>::from_vec(sequential_i32(A::SIZE * C::SIZE * D::SIZE))
            .to_dram(&mut device.pdma)
            .await?,
    )
}

#[tokio::test]
async fn test_reduce_scatter() -> eyre::Result<()> {
    let mut device = Device::new(reduce_scatter.topology())?;
    let input = input(&mut device).await?;
    let output = launch(reduce_scatter, (&mut device, &input)).await?;

    assert_eq!(
        output.to_host::<m![A, C, D]>(&mut device.pdma).await?.into_vec(),
        reduce_scattered(A::SIZE, B::SIZE, C::SIZE, D::SIZE)
    );

    Ok(())
}

#[tokio::test]
async fn test_all_gather() -> eyre::Result<()> {
    let mut device = Device::new(all_gather.topology())?;
    let input = partials(&mut device).await?;
    let output = launch(all_gather, (&mut device, &input)).await?;

    assert_eq!(
        output.to_host::<m![A, C, D]>(&mut device.pdma).await?.into_vec(),
        gathered_shards(1, A::SIZE, C::SIZE, D::SIZE)
    );

    Ok(())
}

#[tokio::test]
async fn test_all_reduce() -> eyre::Result<()> {
    let mut device = Device::new(all_reduce.topology())?;
    let input = partials(&mut device).await?;
    let output = launch(all_reduce, (&mut device, &input)).await?;

    assert_eq!(
        output.to_host::<m![A, C, D]>(&mut device.pdma).await?.into_vec(),
        all_reduced(A::SIZE, C::SIZE, D::SIZE)
    );

    Ok(())
}

#[tokio::test]
async fn test_all_gather_after_reduce_scatter() -> eyre::Result<()> {
    let mut device = Device::new(all_gather_after_reduce_scatter.topology())?;
    let input = input(&mut device).await?;
    let output = launch(all_gather_after_reduce_scatter, (&mut device, &input)).await?;

    assert_eq!(
        output.to_host::<m![B, C, D]>(&mut device.pdma).await?.into_vec(),
        all_reduced_shards(1, A::SIZE, B::SIZE, C::SIZE, D::SIZE)
    );

    Ok(())
}

/// `[A, B, X, C, D]` holding each cell's flat position, so an output cell names the input cell it
/// came from.
async fn tiled_input(device: &mut Device) -> eyre::Result<DramTensor<i32, m![1], m![A, B, X, C, D]>> {
    let len = A::SIZE * B::SIZE * X::SIZE * C::SIZE * D::SIZE;
    Ok(HostTensor::<i32, m![A, B, X, C, D]>::from_vec(sequential_i32(len))
        .to_dram(&mut device.pdma)
        .await?)
}

/// The flat position of `[a, b, x, c, d]` in [`tiled_input`].
fn tiled_position(a: usize, b: usize, x: usize, c: usize, d: usize) -> i32 {
    ((((a * B::SIZE + b) * X::SIZE + x) * C::SIZE + c) * D::SIZE + d) as i32
}

/// Cluster `a` receives the `X = 1` cells of cluster `1 - a`.
#[tokio::test]
async fn test_cluster_swap_element_tile() -> eyre::Result<()> {
    let mut device = Device::new(cluster_swap_element_tile.topology())?;
    let input = tiled_input(&mut device).await?;
    let output = launch(cluster_swap_element_tile, (&mut device, &input)).await?;

    let mut expected = Vec::new();
    for a in 0..A::SIZE {
        for b in 0..B::SIZE {
            for c in 0..C::SIZE {
                for d in 0..D::SIZE {
                    expected.push(tiled_position(1 - a, b, 1, c, d));
                }
            }
        }
    }
    assert_eq!(
        output.to_host::<m![A, B, C, D]>(&mut device.pdma).await?.into_vec(),
        expected
    );
    Ok(())
}

/// Cluster 0 keeps its `B = 1` cells at `X = 1`, cluster 1 its `B = 0` cells.
#[tokio::test]
async fn test_cluster_slice_element_tile() -> eyre::Result<()> {
    let mut device = Device::new(cluster_slice_element_tile.topology())?;
    let input = tiled_input(&mut device).await?;
    let output = launch(cluster_slice_element_tile, (&mut device, &input)).await?;

    let selected_b = [1, 0];
    let mut expected = Vec::new();
    for (a, &b) in selected_b.iter().enumerate() {
        for c in 0..C::SIZE {
            for d in 0..D::SIZE {
                expected.push(tiled_position(a, b, 1, c, d));
            }
        }
    }
    assert_eq!(
        output.to_host::<m![A, C, D]>(&mut device.pdma).await?.into_vec(),
        expected
    );
    Ok(())
}
