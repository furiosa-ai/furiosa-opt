//! Rejection fixtures for a pad or an unpad whose types go the other way: a pad adds one outermost
//! padding factor to the view's element, and an unpad removes one.

use furiosa_opt_std::prelude::*;

axes![A = 4, B = 8];

/// A `pad` to a narrower element, which only an unpad states.
#[device(chip = 1)]
pub fn pad_that_narrows(_device: &mut Device, input: &DramTensor<i32, m![1], m![A # 8, B]>) {
    let _ = input.view().pad::<m![A, B]>();
}

/// An `unpad` to a wider element, which only a pad states.
#[device(chip = 1)]
pub fn unpad_that_widens(_device: &mut Device, input: &DramTensor<i32, m![1], m![A, B]>) {
    let _ = input.view().unpad::<m![A # 8, B]>();
}
