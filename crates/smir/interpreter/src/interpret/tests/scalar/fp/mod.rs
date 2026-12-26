use super::*;
use crate::interpret::*;

mod approximation_and_scale;
mod arm_compare;
#[cfg(target_arch = "aarch64")]
mod arm_hardware;
mod compare_exceptions;
mod comparison_and_rounding;
mod hexagon_and_packed_arithmetic;
mod rounding_and_bfloat;
mod scalar_conversion;
mod x86_fp_convert;
mod x86_fp_to_int;
mod x86_int_to_fp;
mod x86_round_scale;
mod x87_and_xsave;
