use furiosa_opt_examples::dma::{PA, PD, dup_two};
use furiosa_opt_std::prelude::*;

/// A device function's tuple of returns comes back in declaration order.
#[tokio::test]
async fn returns_tuples_in_order() -> eyre::Result<()> {
    let mut device = Device::new(dup_two.topology())?;
    let first = (0..<m![PA, PD]>::SIZE).map(|x| x as i32).collect::<Vec<_>>();
    let second = first.iter().map(|x| x + 1).collect::<Vec<_>>();
    let first_dram = HostTensor::<i32, m![PA, PD]>::from_vec(first.clone())
        .to_dram::<m![1], m![PA, PD]>(&mut device.pdma)
        .await?;
    let second_dram = HostTensor::<i32, m![PA, PD]>::from_vec(second.clone())
        .to_dram::<m![1], m![PA, PD]>(&mut device.pdma)
        .await?;
    let output = launch(dup_two, (&mut device, &first_dram, &second_dram)).await?;

    assert_eq!(
        output.0.to_host::<m![PA, PD]>(&mut device.pdma).await?.into_vec(),
        first
    );
    assert_eq!(
        output.1.to_host::<m![PA, PD]>(&mut device.pdma).await?.into_vec(),
        second
    );

    Ok(())
}
