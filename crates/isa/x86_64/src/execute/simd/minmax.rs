//! Legacy SSE MIN/MAX preserve source-selection, DAZ, and MXCSR semantics.

use crate::cpu::{InsnContext, X86_64Vcpu};
use rax_contracts::VcpuExit;
use rax_core::error::Result;
use rax_smir_interpreter::interpret::X86SimdArithmetic;

pub fn sse_min(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    super::fp_arithmetic::execute(vcpu, ctx, X86SimdArithmetic::Minimum)
}

pub fn sse_max(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    super::fp_arithmetic::execute(vcpu, ctx, X86SimdArithmetic::Maximum)
}
