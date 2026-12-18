//! Rejection fixtures for a `memset` fill value built from a runtime value. The shapes mirror the
//! public [`memset`](crate::memset) kernels.

use furiosa_opt_std::prelude::*;

pub use crate::memset::{A, B};

/// DRAM input: a plain `m![A, B]` region.
type In<D> = DramTensor<D, m![1], m![A, B]>;
/// DRAM output: the 2-cluster relayout shape `m![A / 2, A % 2, B]`.
type Out<D> = DramTensor<D, m![1], m![A / 2, A % 2, B]>;
/// 2-cluster DM region loaded straight from `In`.
type Dm<D> = DmTensor<D, m![1], m![1 # 2], m![A], m![B]>;
/// The relaid 2-cluster DM whose layout maps cleanly onto `Out`.
type Relaid<D> = DmTensor<D, m![1], m![1 # 2], m![1 # 2, A / 2], m![A % 2, B]>;

/// `i4::from_i32` applied to a loop counter: a scalar constructor takes only a constant on the
/// device, so translation rejects the call.
#[device(chip = 1)]
pub fn memset_runtime_i4(device: &mut Device, input: &In<i4>) -> Out<i4> {
    let mut dm: Dm<i4> = input.to_dm(&mut device.tdma);
    for i in 0..2usize {
        dm.memset(i4::from_i32(i as i32), &mut device.sub);
    }
    let relaid: Relaid<i4> = dm.to_dm(&mut device.tdma);
    relaid.to_dram(&mut device.tdma)
}

/// `bf16::from_bits` applied to bits cast from a loop counter: a `u16` exists in a device function
/// only as a constant, so translation rejects the cast.
#[device(chip = 1)]
pub fn memset_runtime_bf16_bits(device: &mut Device, input: &In<bf16>) -> Out<bf16> {
    let mut dm: Dm<bf16> = input.to_dm(&mut device.tdma);
    for i in 0..2usize {
        dm.memset(bf16::from_bits(i as u16), &mut device.sub);
    }
    let relaid: Relaid<bf16> = dm.to_dm(&mut device.tdma);
    relaid.to_dram(&mut device.tdma)
}
