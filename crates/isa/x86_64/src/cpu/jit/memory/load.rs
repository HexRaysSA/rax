//! Scalar JIT memory-load helper and speculative-access boundary.

use crate::cpu::X86_64Vcpu;

/// Result of a JIT memory load: `value` in RAX, `ok` in RDX (SysV two-eightbyte
/// integer struct return). `ok == 0` signals a fault, MMIO, or unmapped access;
/// the native region then leaves before committing and direct execution owns
/// the single architecturally observable access.
#[repr(C)]
pub(in crate::cpu::jit) struct JitLoadRet {
    value: u64,
    pub(super) ok: u64,
}

/// Translate and read one ordinary-RAM scalar operand, sign- or zero-extending
/// it to 64 bits. The non-mutating RAM preflight is required because a caller
/// can discover a semantic fault only after seeing the value and deoptimize;
/// speculative MMIO must never be repeated by direct replay.
pub(in crate::cpu::jit) unsafe extern "C" fn rax_jit_mem_load(
    ctx: *mut X86_64Vcpu,
    addr: u64,
    size: u32,
    signed: u32,
) -> JitLoadRet {
    let vcpu = unsafe { &mut *ctx };
    vcpu.sync_paging_controls_from_active_jit();
    let addr = vcpu.jit_normalize_linear(addr);
    if !matches!(size, 1 | 2 | 4 | 8) {
        return JitLoadRet { value: 0, ok: 0 };
    }
    let (populate_read_tlb, _) = vcpu.active_jit_fast_tlb_flags();
    let val = if let Some(val) =
        vcpu.mmu
            .read_plain_ram_scalar_fast(addr, size, &vcpu.sregs, populate_read_tlb)
    {
        vcpu.push_jit_mem_trace((0, addr, size as u8, val));
        val
    } else {
        if !vcpu
            .mmu
            .read_range_is_plain_ram(addr, size as usize, &vcpu.sregs)
        {
            return JitLoadRet { value: 0, ok: 0 };
        }
        match vcpu.read_mem(addr, size as u8) {
            Ok(val) => val,
            Err(_) => return JitLoadRet { value: 0, ok: 0 },
        }
    };
    let value = if signed != 0 {
        match size {
            1 => val as u8 as i8 as i64 as u64,
            2 => val as u16 as i16 as i64 as u64,
            4 => val as u32 as i32 as i64 as u64,
            _ => val,
        }
    } else {
        val
    };
    JitLoadRet { value, ok: 1 }
}
