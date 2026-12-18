//! Build-only root for the device function registry: this harness binary's registry must carry
//! exactly the launches below. `missing` must be a returning call: an inline `panic!` diverges
//! and drops the launches out of the monomorphization collector's sight.

use std::future::Future;

use furiosa_opt_examples::generic::{B, C, D, E, bundle_copy, pair_copy};
use furiosa_opt_std::prelude::*;

fn missing<T>() -> T {
    panic!("build-only fixture")
}

async fn launches() -> eyre::Result<()> {
    type InputC = DramTensor<i32, m![1], m![B, C]>;
    type InputD = DramTensor<i32, m![1], m![B, D]>;
    type InputE = DramTensor<i32, m![1], m![B, E]>;
    let (mut device, c, d, e): (Device, InputC, InputD, InputE) = missing();
    launch(bundle_copy, (&mut device, &c)).await?;
    launch(bundle_copy, (&mut device, &d)).await?;
    launch(bundle_copy, (&mut device, &e)).await?;
    launch(pair_copy, (&mut device, &c)).await?;
    launch(pair_copy, (&mut device, &d)).await?;

    Ok(())
}

#[test]
fn roots_register_their_launches() {
    if std::hint::black_box(false) {
        let waker = std::task::Waker::noop();
        let mut cx = std::task::Context::from_waker(waker);
        let _ = std::pin::pin!(launches()).poll(&mut cx);
    }
}
