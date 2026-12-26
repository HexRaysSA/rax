//! VEX memory source and destination tests.

use super::*;
use crate::SmirLowerer;
use crate::lower::X86_64Lowerer;
use rax_smir::ir::SmirFunction;

mod alignr;
mod broadcast;
mod byte_shuffle;
#[cfg(feature = "smir-jit")]
mod cross_lane_128;
mod duplicate_move;
mod estimate;
mod extract;
mod fma3;
mod fma3_scalar;
mod fma4;
mod fp16_narrow;
mod fp_arithmetic;
mod fp_compare;
mod fp_dot_product;
mod fp_flag_compare;
mod fp_shuffle;
mod gfni;
mod half_move;
mod horizontal_integer;
mod immediate_blend;
mod immediate_permute;
mod integer_arithmetic;
mod integer_compare;
mod integer_minmax;
mod integer_multiply_add;
mod integer_pack;
mod interleave;
mod lane_shuffle;
mod logic;
mod masked;
mod movntdqa;
mod mpsadbw;
mod ne_convert;
mod pabs;
mod packed_convert;
mod packed_extend;
mod packed_string;
mod pavg;
mod phminposuw;
mod pmul_high_word;
mod pmul_low;
mod pmulhrsw;
mod psadbw;
mod psign;
mod ptest;
mod round;
mod scalar_convert;
mod scalar_fp;
mod scalar_fp_arithmetic;
mod scalar_fp_compare;
mod scalar_insert;
mod scalar_integer;
mod shared_count_shift;
mod sm3_sm4;
mod sqrt;
#[cfg(feature = "smir-jit")]
mod variable_blend;
#[cfg(feature = "smir-jit")]
mod variable_permute;
mod variable_shift;
mod vpermil2;
mod widening_dword_multiply;

/// Code of `function` with memory helpers and a YMM16 vector state, and its
/// entry offset.
fn lower_with_memory_helpers(function: &SmirFunction) -> (Vec<u8>, usize) {
    let mut lowerer = X86_64Lowerer::new();
    lowerer.set_mem_helpers(true);
    lowerer.set_preserve_vector_mem_helpers(true);
    lowerer.set_avx_ymm16_vector_state(true);
    let result = lowerer
        .lower_function(function)
        .unwrap_or_else(|error| panic!("helper-backed lowering failed: {error:?}"));
    assert!(result.relocations.is_empty());
    let code = lowerer.finalize().expect("finalize helper-backed code");
    (code, result.entry_offset)
}

/// The same code with each memory operand moved through `vector_scratch` and a
/// borrowed vector register. The instruction bytes of that form are fixed, so
/// tests can search for them.
fn lower_with_borrowed_operands(function: &SmirFunction) -> Vec<u8> {
    let _borrowed = crate::lower::BorrowedOperands::new();
    lower_with_memory_helpers(function).0
}
