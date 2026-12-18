use furiosa_opt_examples::ordered_launches::{Chip, Element, local_read, peer_write};
use furiosa_opt_std::prelude::*;

/// Submits a two-chip peer write and its local reader without awaiting the producer, then checks
/// the consumer against a host-computed chip swap; changing values and reusing the shared buffer
/// across 32 rounds exposes stale data. Run with the NPU backend to exercise device ordering;
/// the simulation backend checks the layouts and reference calculation.
#[tokio::test]
async fn test_peer_write_precedes_next_launch_read() -> eyre::Result<()> {
    let mut device = Device::new(peer_write.topology())?;
    // Load both images before submission so loading the consumer cannot serialize the pair.
    let _ = peer_write.load(&device)?;
    let _ = local_read.load(&device)?;
    let bytes = Element::SIZE * std::mem::size_of::<i32>();
    let mut shared = DramTensor::<i32, m![Chip], m![Element]>::try_from(DramBuffer::alloc_shared(&device, bytes)?)?;
    let mut output = DramTensor::<i32, m![Chip], m![Element % 256, Element / 256]>::try_from(
        DramBuffer::alloc_shared(&device, bytes)?,
    )?;

    for round in 0..32 {
        let values = (0..Chip::SIZE * Element::SIZE)
            .map(|index| (round * Chip::SIZE * Element::SIZE + index) as i32)
            .collect::<Vec<_>>();
        let expected = values[Element::SIZE..]
            .iter()
            .chain(&values[..Element::SIZE])
            .copied()
            .collect::<Vec<_>>();
        let input = HostTensor::<i32, m![Chip, Element]>::from_vec(values)
            .to_dram::<m![Chip], m![Element]>(&mut device.pdma)
            .await?;

        let writing = launch(peer_write, (&mut device, &input))
            .output(&mut shared)
            .submit()
            .accepted()?;
        let reading = launch(local_read, (&mut device, &shared))
            .output(&mut output)
            .submit()
            .accepted()?;
        // Both launches are accepted before either completion is awaited.
        reading.await?;
        writing.await?;

        let actual = output.to_host::<m![Chip, Element]>(&mut device.pdma).await?.into_vec();
        assert_eq!(actual.len(), expected.len());
        let mismatch = actual
            .iter()
            .zip(&expected)
            .enumerate()
            .find(|(_, (actual, expected))| actual != expected);
        assert!(
            mismatch.is_none(),
            "round {round}: first mismatch (index, (actual, expected)): {mismatch:?}"
        );
    }
    Ok(())
}
