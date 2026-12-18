use furiosa_opt_examples::param::{
    A, B, Inputs, Layer, Layers, Model, Weight, array_passthrough, borrowed_model_layer_loop,
    borrowed_model_passthrough, dram_tensors_last, explicit_unit, local_struct_passthrough, struct_passthrough,
    tuple_passthrough,
};
use furiosa_opt_std::prelude::*;

#[tokio::test]
async fn tuple_param_passes() -> eyre::Result<()> {
    let mut device = Device::new(tuple_passthrough.topology())?;
    let data = (0..<m![A, B]>::SIZE).map(|x| x as i8).collect::<Vec<_>>();
    let input = HostTensor::<i8, m![A, B]>::from_vec(data.clone())
        .to_dram::<m![1], m![A, B]>(&mut device.pdma)
        .await?;

    let out = launch(tuple_passthrough, (&mut device, (&input,))).await?;

    assert_eq!(
        out.to_host::<m![A, B]>(&mut device.pdma).await?.into_inner(),
        Tensor::<_, m![A, B], CurrentBackend>::from_vec(data)
    );

    Ok(())
}

/// `.output(&mut out)` writes each call's returns into `out`.
#[tokio::test]
async fn tuple_param_reuses_output() -> eyre::Result<()> {
    let mut device = Device::new(tuple_passthrough.topology())?;
    let first = (0..<m![A, B]>::SIZE).map(|x| x as i8).collect::<Vec<_>>();
    let second = first.iter().map(|x| x.wrapping_add(1)).collect::<Vec<_>>();
    let first_input = HostTensor::<i8, m![A, B]>::from_vec(first)
        .to_dram::<m![1], m![A, B]>(&mut device.pdma)
        .await?;
    let second_input = HostTensor::<i8, m![A, B]>::from_vec(second.clone())
        .to_dram::<m![1], m![A, B]>(&mut device.pdma)
        .await?;
    let mut output = HostTensor::<i8, m![A, B]>::zero()
        .to_dram::<m![1], m![A, B]>(&mut device.pdma)
        .await?;

    launch(tuple_passthrough, (&mut device, (&first_input,)))
        .output(&mut output)
        .await?;
    launch(tuple_passthrough, (&mut device, (&second_input,)))
        .output(&mut output)
        .await?;

    assert_eq!(
        output.to_host::<m![A, B]>(&mut device.pdma).await?.into_inner(),
        Tensor::<_, m![A, B], CurrentBackend>::from_vec(second)
    );

    Ok(())
}

#[tokio::test]
async fn struct_param_passes() -> eyre::Result<()> {
    let mut device = Device::new(struct_passthrough.topology())?;
    let data = (0..<m![A, B]>::SIZE).map(|x| x as i8).collect::<Vec<_>>();
    let input = HostTensor::<i8, m![A, B]>::from_vec(data.clone())
        .to_dram::<m![1], m![A, B]>(&mut device.pdma)
        .await?;

    let out = launch(struct_passthrough, (&mut device, Inputs { x: &input })).await?;

    assert_eq!(
        out.to_host::<m![A, B]>(&mut device.pdma).await?.into_inner(),
        Tensor::<_, m![A, B], CurrentBackend>::from_vec(data)
    );

    Ok(())
}

#[tokio::test]
async fn array_param_passes() -> eyre::Result<()> {
    let mut device = Device::new(array_passthrough.topology())?;
    let first = (0..<m![A, B]>::SIZE).map(|index| index as i8).collect::<Vec<_>>();
    let second = first.iter().map(|value| value.wrapping_add(1)).collect::<Vec<_>>();
    let first_input = HostTensor::<i8, m![A, B]>::from_vec(first.clone())
        .to_dram::<m![1], m![A, B]>(&mut device.pdma)
        .await?;
    let second_input = HostTensor::<i8, m![A, B]>::from_vec(second.clone())
        .to_dram::<m![1], m![A, B]>(&mut device.pdma)
        .await?;

    let (first_out, second_out) = launch(
        array_passthrough,
        (&mut device, [Inputs { x: &first_input }, Inputs { x: &second_input }]),
    )
    .await?;

    assert_eq!(
        first_out.to_host::<m![A, B]>(&mut device.pdma).await?.into_inner(),
        Tensor::<_, m![A, B], CurrentBackend>::from_vec(first),
    );
    assert_eq!(
        second_out.to_host::<m![A, B]>(&mut device.pdma).await?.into_inner(),
        Tensor::<_, m![A, B], CurrentBackend>::from_vec(second),
    );

    Ok(())
}

#[tokio::test]
async fn borrowed_model_param_passes() -> eyre::Result<()> {
    let mut device = Device::new(borrowed_model_passthrough.topology())?;
    let first = (0..<m![A, B]>::SIZE).map(|index| index as i8).collect::<Vec<_>>();
    let second = first.iter().map(|value| value.wrapping_add(1)).collect::<Vec<_>>();
    let first_input = HostTensor::<i8, m![A, B]>::from_vec(first.clone())
        .to_dram::<m![1], m![A, B]>(&mut device.pdma)
        .await?;
    let second_input = HostTensor::<i8, m![A, B]>::from_vec(second.clone())
        .to_dram::<m![1], m![A, B]>(&mut device.pdma)
        .await?;
    let model = Model {
        layers: [
            Layer {
                weight: Weight { x: &first_input },
            },
            Layer {
                weight: Weight { x: &second_input },
            },
        ],
    };

    let (first_out, second_out) = launch(borrowed_model_passthrough, (&mut device, &model)).await?;

    assert_eq!(
        first_out.to_host::<m![A, B]>(&mut device.pdma).await?.into_inner(),
        Tensor::<_, m![A, B], CurrentBackend>::from_vec(first),
    );
    assert_eq!(
        second_out.to_host::<m![A, B]>(&mut device.pdma).await?.into_inner(),
        Tensor::<_, m![A, B], CurrentBackend>::from_vec(second),
    );

    Ok(())
}

#[tokio::test]
async fn borrowed_model_layer_loop_selects_each_layer() -> eyre::Result<()> {
    let mut device = Device::new(borrowed_model_layer_loop.topology())?;
    let first = vec![1; <m![A, B]>::SIZE];
    let second = vec![2; <m![A, B]>::SIZE];
    let first_input = HostTensor::<i8, m![A, B]>::from_vec(first.clone())
        .to_dram::<m![1], m![A, B]>(&mut device.pdma)
        .await?;
    let second_input = HostTensor::<i8, m![A, B]>::from_vec(second.clone())
        .to_dram::<m![1], m![A, B]>(&mut device.pdma)
        .await?;
    let model = Model {
        layers: [&first_input, &second_input].map(|x| Layer { weight: Weight { x } }),
    };
    let mut output = HostTensor::<i8, m![Layers, A, B]>::zero()
        .to_dram(&mut device.pdma)
        .await?;

    launch(borrowed_model_layer_loop, (&mut device, &model, &mut output)).await?;

    assert_eq!(
        output.to_host::<m![Layers, A, B]>(&mut device.pdma).await?.into_inner(),
        Tensor::<_, m![Layers, A, B], CurrentBackend>::from_vec([first, second].concat()),
    );

    Ok(())
}

#[tokio::test]
async fn local_struct_passes() -> eyre::Result<()> {
    let mut device = Device::new(local_struct_passthrough.topology())?;
    let data = (0..<m![A, B]>::SIZE).map(|x| x as i8).collect::<Vec<_>>();
    let input = HostTensor::<i8, m![A, B]>::from_vec(data.clone())
        .to_dram::<m![1], m![A, B]>(&mut device.pdma)
        .await?;

    let out = launch(local_struct_passthrough, (&mut device, &input)).await?;

    assert_eq!(
        out.to_host::<m![A, B]>(&mut device.pdma).await?.into_inner(),
        Tensor::<_, m![A, B], CurrentBackend>::from_vec(data)
    );

    Ok(())
}

#[tokio::test]
async fn explicit_unit_passes() -> eyre::Result<()> {
    let mut device = Device::new(explicit_unit.topology())?;
    let data = (0..<m![A, B]>::SIZE).map(|x| x as i8).collect::<Vec<_>>();
    let input = HostTensor::<i8, m![A, B]>::from_vec(data.clone())
        .to_dram::<m![1], m![A, B]>(&mut device.pdma)
        .await?;
    let mut output = HostTensor::<i8, m![A, B]>::zero()
        .to_dram::<m![1], m![A, B]>(&mut device.pdma)
        .await?;

    launch(explicit_unit, (&mut device, &input, &mut output)).await?;

    assert_eq!(
        output.to_host::<m![A, B]>(&mut device.pdma).await?.into_inner(),
        Tensor::<_, m![A, B], CurrentBackend>::from_vec(data),
    );

    Ok(())
}

axes![Count = 3];

type Listed = DramTensor<i8, m![1], m![A, B]>;

/// Tensors filled with 1, 2 and 3, cut from one allocation in turn and listed in `order`. Listed in
/// turn they sit one tensor apart and the table keeps a stride; out of turn it keeps an address
/// for each.
async fn cut_and_list(device: &mut Device, order: &[usize]) -> eyre::Result<DramTensors<i8, m![1], m![A, B]>> {
    let cells = (1..=Count::SIZE as i8)
        .flat_map(|value| std::iter::repeat_n(value, <m![A, B]>::SIZE))
        .collect::<Vec<_>>();
    let whole = HostTensor::<i8, m![Count, A, B]>::from_vec(cells)
        .to_dram::<m![1], m![Count, A, B]>(&mut device.pdma)
        .await?;
    let (mut rest, mut cut) = (whole.into_buffer(), Vec::new());
    for _ in 1..Count::SIZE {
        let (tensor, tail) = rest.split_at(<m![A, B]>::SIZE)?;
        cut.push(Some(Listed::try_from(tensor)?));
        rest = tail;
    }
    cut.push(Some(Listed::try_from(rest)?));
    let listed = order
        .iter()
        .map(|&tensor| cut[tensor].take().expect("`order` lists each tensor once"));
    Ok(DramTensors::new(&mut device.pdma, listed).await?)
}

/// The kernel reads the count from the table, so one compiled kernel serves any count, and it
/// finds the last tensor through a stride and through an address per tensor alike.
#[tokio::test]
async fn dram_tensors_index_reads_through_the_table() -> eyre::Result<()> {
    let mut device = Device::new(dram_tensors_last.topology())?;
    for order in [&[1][..], &[0, 1, 2], &[2, 0, 1]] {
        let inputs = cut_and_list(&mut device, order).await?;

        let out = launch(dram_tensors_last, (&mut device, &inputs)).await?;

        let last = order[order.len() - 1] as i8 + 1;
        assert_eq!(
            out.to_host::<m![A, B]>(&mut device.pdma).await?.into_inner(),
            Tensor::<_, m![A, B], CurrentBackend>::from_vec(vec![last; <m![A, B]>::SIZE])
        );
    }
    Ok(())
}
