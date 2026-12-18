use furiosa_opt_std::prelude::*;
use {{ crate_name }}::kernel::elementwise_mul_kernel::{A, elementwise_mul_kernel};
use rand::SeedableRng;
use rand::rngs::SmallRng;

#[tokio::main]
async fn main() -> eyre::Result<()> {
    let mut device = Device::new(elementwise_mul_kernel.topology())?;
    let mut rng = SmallRng::seed_from_u64(42);
    let lhs = HostTensor::<i32, m![A]>::rand(&mut rng);
    let rhs = HostTensor::<i32, m![A]>::rand(&mut rng);
    let lhs_dram = lhs.to_dram(&mut device.pdma).await?;
    let rhs_dram = rhs.to_dram(&mut device.pdma).await?;
    let _out_dram = launch(elementwise_mul_kernel, (&mut device, &lhs_dram, &rhs_dram)).await?;
    println!("Elementwise Mul: kernel ran");

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn matches_reference() -> eyre::Result<()> {
        let mut device = Device::new(elementwise_mul_kernel.topology())?;

        let mut rng = SmallRng::seed_from_u64(42);
        let lhs = HostTensor::<i32, m![A]>::rand(&mut rng);
        let rhs = HostTensor::<i32, m![A]>::rand(&mut rng);

        let lhs_dram = lhs.to_dram(&mut device.pdma).await?;
        let rhs_dram = rhs.to_dram(&mut device.pdma).await?;

        // Reference: out[i] = lhs[i] * rhs[i].
        let lhs_buf: Vec<i32> = lhs.into_vec();
        let rhs_buf: Vec<i32> = rhs.into_vec();
        let expected: Vec<i32> = lhs_buf.iter().zip(&rhs_buf).map(|(&a, &b)| a.wrapping_mul(b)).collect();

        let out_dram = launch(elementwise_mul_kernel, (&mut device, &lhs_dram, &rhs_dram)).await?;

        let actual: Vec<i32> = out_dram.to_host::<m![A]>(&mut device.pdma).await?.into_vec();
        for (i, (&e, &a)) in expected.iter().zip(&actual).enumerate() {
            assert_eq!(e, a, "elementwise_mul mismatch at i={i}: expected {e}, actual {a}");
        }

        Ok(())
    }
}
