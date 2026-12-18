use furiosa_opt_std::prelude::*;

axes![A = 512, B = 4];

#[tokio::test]
async fn test_view_broadcast() -> eyre::Result<()> {
    let mut device = Device::new(Topology { chips: 1, pes: 8 })?; // TODO: 여기에서 할 수 있는게 맞는지?

    // Create input tensor with shape (A=512)(B=4).
    let input = HostTensor::<i32, m![A]>::from_vec((0..512).collect::<Vec<_>>());
    let dram1 = input.to_dram::<m![1], m![A]>(&mut device.pdma).await?;
    let dram2 = dram1.to_dram::<{ Dma::Tensor }, m![A, B]>(&mut device.tdma);
    let output = dram2.to_host::<m![A, B]>(&mut device.pdma).await?;

    assert_eq!(
        output.into_vec(),
        Tensor::<i32, m![A, B]>::from_vec(
            (0..<m![A]>::SIZE as i32)
                .flat_map(|x| [x; <m![B]>::SIZE])
                .collect::<Vec<_>>(),
        )
        .into_vec()
    );

    Ok(())
}
