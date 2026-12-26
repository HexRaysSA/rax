//! x86_64 instruction implementations organized by category.

pub mod arith;
pub mod bit;
pub mod bmi;
pub mod control;
pub(crate) mod crypto;
pub mod data;
pub mod fpu;
pub mod io;
pub mod logic;
pub mod shift;
pub mod simd;
pub mod string;
pub mod system;

#[cfg(test)]
mod encoding_tests;

pub(crate) use rax_model_x86_64::integer::crc32::crc32c;
use rax_model_x86_64::integer::{bmi1, bmi2, imul};
pub(crate) use rax_model_x86_64::simd::f16c;
