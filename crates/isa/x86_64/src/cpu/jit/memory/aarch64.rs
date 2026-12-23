//! Scalar memory helpers called by x86 regions on an AArch64 host.

use crate::cpu::X86_64Vcpu;

#[repr(C)]
pub(in crate::cpu::jit) struct X86A64LoadRet {
    value: u64,
    ok: u64,
}

pub(in crate::cpu::jit) unsafe extern "C" fn rax_x86_a64_mem_load(
    ctx: *mut X86_64Vcpu,
    addr: u64,
    size: u32,
    signed: u32,
) -> X86A64LoadRet {
    let vcpu = unsafe { &mut *ctx };
    let addr = vcpu.jit_normalize_linear(addr);
    if !matches!(size, 1 | 2 | 4 | 8) {
        return X86A64LoadRet { value: 0, ok: 0 };
    }
    if !vcpu
        .mmu
        .read_range_is_plain_ram(addr, size as usize, &vcpu.sregs)
    {
        return X86A64LoadRet { value: 0, ok: 0 };
    }
    let val = match vcpu.read_mem(addr, size as u8) {
        Ok(v) => v,
        Err(_) => return X86A64LoadRet { value: 0, ok: 0 },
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
    X86A64LoadRet { value, ok: 1 }
}

pub(in crate::cpu::jit) unsafe extern "C" fn rax_x86_a64_mem_store(
    ctx: *mut X86_64Vcpu,
    addr: u64,
    value: u64,
    size: u32,
) -> u64 {
    let vcpu = unsafe { &mut *ctx };
    let addr = vcpu.jit_normalize_linear(addr);
    let Some(last) = (match size {
        1 | 2 | 4 | 8 => addr.checked_add(u64::from(size) - 1),
        _ => None,
    }) else {
        return 0;
    };
    if vcpu.mmu.is_code_page(addr) || vcpu.mmu.is_code_page(last) {
        return 0;
    }
    match vcpu.write_mem(addr, value, size as u8) {
        Ok(()) => 1,
        Err(_) => 0,
    }
}
