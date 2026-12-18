//! Tests for scatter/gather DMA operations.
//!
//! Equivalent PyTorch (K = Scatter_key, D = Payload, C = Cache_len):
//! ```python
//! cache = torch.zeros(C, D, dtype=torch.bfloat16)  # [612, 128]
//! data = torch.randn(K, D, dtype=torch.bfloat16)   # [512, 128]
//! index = torch.arange(K)                          # [512]
//! cache[index] = data                              # index_put along dim 0
//! assert (cache[:K] != 0).all()
//! assert (cache[K:] == 0).all()
//! ```

use furiosa_opt_examples::scatter_gather::scatter_minimal;
use furiosa_opt_std::prelude::*;

#[tokio::test]
async fn test_scatter_minimal() -> eyre::Result<()> {
    use furiosa_opt_examples::scatter_gather::{C, D, K};

    let _ = env_logger::try_init();
    let mut device = Device::new(scatter_minimal.topology())?;

    let data: DramTensor<bf16, m![1], m![K, D]> = HostTensor::<bf16, m![K, D]>::from_vec(
        (1..=<m![K, D]>::SIZE)
            .map(|i| bf16::from_f32(i as f32))
            .collect::<Vec<_>>(),
    )
    .to_dram(&mut device.pdma)
    .await?;

    // Convert row indices to byte offsets (scaled=true).
    let entry_bytes = (<m![D]>::SIZE * std::mem::size_of::<bf16>()) as i32;
    let index: DramTensor<i32, m![1], m![K]> =
        HostTensor::<i32, m![K]>::from_vec((0..<m![K]>::SIZE as i32).map(|i| i * entry_bytes).collect::<Vec<_>>())
            .to_dram(&mut device.pdma)
            .await?;

    let mut output: DramTensor<bf16, m![1], m![C, D]> =
        HostTensor::<bf16, m![C, D]>::zero().to_dram(&mut device.pdma).await?;

    launch(scatter_minimal, (&mut device, &data, &index, &mut output)).await?;

    let actual = output.to_host::<m![C, D]>(&mut device.pdma).await?.into_vec();
    let expected = Tensor::<bf16, m![C, D]>::from_vec(
        (0..<m![C, D]>::SIZE)
            .map(|i| bf16::from_f32(if i < <m![K, D]>::SIZE { (i + 1) as f32 } else { 0.0 }))
            .collect::<Vec<_>>(),
    )
    .into_vec();

    assert_eq!(actual, expected);

    Ok(())
}

/// Each gather writes its own half of the destination, and neither overwrites the other.
#[tokio::test]
async fn test_gather_into_view() -> eyre::Result<()> {
    use furiosa_opt_examples::scatter_gather::{A, D, G, K, gather_into_view};

    let mut device = Device::new(gather_into_view.topology())?;
    let table: DramTensor<bf16, m![1], m![K, D]> = HostTensor::<bf16, m![K, D]>::from_vec(
        (0..<m![K, D]>::SIZE)
            .map(|i| bf16::from_f32((i / D::SIZE) as f32))
            .collect::<Vec<_>>(),
    )
    .to_dram(&mut device.pdma)
    .await?;
    // The first half reads rows in order, the second in reverse.
    let rows = |half: usize, g: usize| if half == 0 { g } else { K::SIZE - 1 - g };
    let entry_bytes = D::SIZE * std::mem::size_of::<bf16>();
    let mut indices = Vec::new();
    for half in 0..A::SIZE {
        let offsets = (0..G::SIZE)
            .map(|g| (rows(half, g) * entry_bytes) as i32)
            .collect::<Vec<_>>();
        indices.push(
            HostTensor::<i32, m![G]>::from_vec(offsets)
                .to_dram::<m![1], m![G]>(&mut device.pdma)
                .await?,
        );
    }

    let output = launch(gather_into_view, (&mut device, &table, &indices[0], &indices[1])).await?;

    let expected = (0..A::SIZE)
        .flat_map(|half| {
            (0..G::SIZE).flat_map(move |g| std::iter::repeat_n(bf16::from_f32(rows(half, g) as f32), D::SIZE))
        })
        .collect::<Vec<_>>();
    assert_eq!(
        output.to_host::<m![A, G, D]>(&mut device.pdma).await?.into_vec(),
        expected
    );
    Ok(())
}
