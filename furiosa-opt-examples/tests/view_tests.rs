use furiosa_opt_examples::view::simpl::view_simpl;
use furiosa_opt_std::prelude::*;

#[tokio::test]
async fn test_view_simpl() -> eyre::Result<()> {
    use furiosa_opt_examples::view::simpl::{A, B};

    let mut device = Device::new(view_simpl.topology())?;

    // Create input tensor with shape (A=512)(B=8).
    let input = HostTensor::<i32, m![A, B]>::from_vec((0..4096).collect::<Vec<_>>())
        .to_dram::<m![1], m![A, B]>(&mut device.pdma)
        .await?;

    // Call the device function.
    let output = launch(view_simpl, (&mut device, &input)).await?;

    // Verify the output tensor content: [[6,7,0,1,2,3,4,5],[14,15,8,9,10,11,12,13],...].
    assert_eq!(
        output.to_host::<m![A, B]>(&mut device.pdma).await?.into_inner(),
        Tensor::<_, m![A, B], CurrentBackend>::from_vec(
            (0..512)
                .flat_map(|x| [6, 7, 0, 1, 2, 3, 4, 5].into_iter().map(move |i| 8 * x + i))
                .collect::<Vec<_>>(),
        )
    );

    Ok(())
}

#[tokio::test]
async fn test_write_vrf_view_mut() -> eyre::Result<()> {
    use furiosa_opt_examples::view::whole_view_mut::{A, E, T, write_vrf_view_mut};

    type Layout = m![A, T, E];

    let values: Vec<i32> = (1..=Layout::SIZE as i32).collect();
    let expected: Vec<i32> = values.iter().map(|value| 2 * value).collect();
    let mut device = Device::new(write_vrf_view_mut.topology())?;
    let input = HostTensor::<i32, Layout>::from_vec(values)
        .to_dram::<m![1], Layout>(&mut device.pdma)
        .await?;

    let output = launch(write_vrf_view_mut, (&mut device, &input)).await?;
    assert_eq!(output.to_host::<Layout>(&mut device.pdma).await?.into_vec(), expected);
    Ok(())
}

/// A reshaped layer tile reads that layer's cells alone, under its new axes.
#[tokio::test]
async fn test_view_layer_reshape() -> eyre::Result<()> {
    use furiosa_opt_examples::view::layer_reshape::{A, B, L, LAYER, X, Y, view_layer_reshape};

    let mut device = Device::new(view_layer_reshape.topology())?;
    let layer_len = A::SIZE * B::SIZE;
    let stack = HostTensor::<i32, m![L, A, B]>::from_vec((0..(L::SIZE * layer_len) as i32).collect::<Vec<_>>())
        .to_dram::<m![1], m![L, A, B]>(&mut device.pdma)
        .await?;

    let output = launch(view_layer_reshape, (&mut device, &stack)).await?;

    let first = (LAYER * layer_len) as i32;
    assert_eq!(
        output.to_host::<m![X, Y, B]>(&mut device.pdma).await?.into_vec(),
        (first..first + layer_len as i32).collect::<Vec<_>>(),
    );
    Ok(())
}

/// A layer picked at a runtime index reads that layer's cells, and the reshape keeps their order.
#[tokio::test]
async fn test_view_layer_reshape_loop() -> eyre::Result<()> {
    use furiosa_opt_examples::view::layer_reshape::{A, B, L, X, Y, view_layer_reshape_loop};

    let mut device = Device::new(view_layer_reshape_loop.topology())?;
    let values = (0..(L::SIZE * A::SIZE * B::SIZE) as i32).collect::<Vec<_>>();
    let stack = HostTensor::<i32, m![L, A, B]>::from_vec(values.clone())
        .to_dram::<m![1], m![L, A, B]>(&mut device.pdma)
        .await?;

    let output = launch(view_layer_reshape_loop, (&mut device, &stack)).await?;

    assert_eq!(
        output.to_host::<m![L, X, Y, B]>(&mut device.pdma).await?.into_vec(),
        values
    );
    Ok(())
}

/// A module's output that borrows the module's weight reads that weight.
#[tokio::test]
async fn test_view_borrowed_output() -> eyre::Result<()> {
    use furiosa_opt_examples::view::borrowed::{A, B, Dense, view_borrowed_output};

    let mut device = Device::new(view_borrowed_output.topology())?;
    let values = (0..(A::SIZE * B::SIZE) as i32).collect::<Vec<_>>();
    let weight = HostTensor::<i32, m![A, B]>::from_vec(values.clone())
        .to_dram::<m![1], m![A, B]>(&mut device.pdma)
        .await?;

    let output = launch(view_borrowed_output, (&mut device, &Dense { weight })).await?;

    assert_eq!(output.to_host::<m![A, B]>(&mut device.pdma).await?.into_vec(), values);
    Ok(())
}

/// Each lending of an owned struct reads its own lists, in their places.
#[tokio::test]
async fn test_view_lent_struct() -> eyre::Result<()> {
    use furiosa_opt_examples::view::borrowed::{A, B, view_lent_struct};

    let mut device = Device::new(view_lent_struct.topology())?;
    let len = (A::SIZE * B::SIZE) as i32;
    let sent = (0..len).collect::<Vec<_>>();
    let received = (len..2 * len).collect::<Vec<_>>();
    let send = HostTensor::<i32, m![A, B]>::from_vec(sent.clone())
        .to_dram::<m![1], m![A, B]>(&mut device.pdma)
        .await?;
    let receive = HostTensor::<i32, m![A, B]>::from_vec(received.clone())
        .to_dram::<m![1], m![A, B]>(&mut device.pdma)
        .await?;

    let (send, receive) = launch(view_lent_struct, (&mut device, &send, &receive)).await?;

    assert_eq!(send.to_host::<m![A, B]>(&mut device.pdma).await?.into_vec(), sent);
    assert_eq!(
        receive.to_host::<m![A, B]>(&mut device.pdma).await?.into_vec(),
        received
    );
    Ok(())
}
