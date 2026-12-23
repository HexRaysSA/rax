//! NEON / VFP SIMD instruction execution

use crate::aarch32::cpu::ArmMemory;
use crate::aarch32::execute::instructions::*;
use crate::aarch32::execute::vfp::{
    NeonSize, vadd_f16_bits, vadd_f32, vfma_f16_bits, vfma_f32, vmaxnm_f16_bits, vmaxnm_f32,
    vminnm_f16_bits, vminnm_f32, vsub_f16_bits, vsub_f32,
};
use rax_model_arm::common::vfp::Fpscr;
use rax_model_arm::decoder::{DecodedInsn, Mnemonic};

mod fp;
mod helpers;
mod memory;
mod multiply;
mod ops;
mod register_ops;
mod shift;

mod fp_selection;
mod fp_state;

mod reciprocal;

mod bfloat;
mod complex;
mod crypto;
mod dot_product;
mod fused_long;

mod conversion;
