//! Memory callbacks of native regions: scalar and vector accesses, LSE
//! read-modify-write and compare-and-swap through the CPU's MMU.

use crate::aarch64::cpu::AArch64Cpu;
use rax_model_arm::common::cpu::{ArmError, MemoryFaultInfo, MemoryFaultType};
use rax_smir::abi::aarch64::{A64CasPairArgs, A64LoadRet};

/// JIT memory-load helper: MMU-translate + read through the vcpu. `ok == 0` on a
/// fault. Legacy regions replay at the interpreter frontier; bounded entries
/// retain the actual error and never replay a completed memory/device access.
///
/// # Safety
/// `ctx` must be the live `*mut AArch64Cpu` the JIT installed for this run.
pub(super) unsafe extern "C" fn rax_a64_mem_load(
    ctx: *mut AArch64Cpu,
    addr: u64,
    size: u32,
    signed: u32,
) -> A64LoadRet {
    // SAFETY: the synchronous native entry exclusively owns this CPU. No
    // other CPU reference is accessed while this scoped helper executes.
    let cpu = unsafe { &mut *ctx };
    if cpu.jit.multi_block_active && !cpu.jit_range_is_plain_ram(addr, size as usize, false) {
        return A64LoadRet { value: 0, ok: 0 };
    }
    let res = match size {
        1 => cpu.mem_read_u8(addr).map(|v| {
            if signed != 0 {
                v as i8 as i64 as u64
            } else {
                v as u64
            }
        }),
        2 => cpu.mem_read_u16(addr).map(|v| {
            if signed != 0 {
                v as i16 as i64 as u64
            } else {
                v as u64
            }
        }),
        4 => cpu.mem_read_u32(addr).map(|v| {
            if signed != 0 {
                v as i32 as i64 as u64
            } else {
                v as u64
            }
        }),
        _ => cpu.mem_read_u64(addr),
    };
    match res {
        Ok(value) => {
            if cpu.jit.verify_mem_undo.is_none() {
                cpu.populate_jit_fast_tlb(addr, false);
            }
            A64LoadRet { value, ok: 1 }
        }
        Err(error) => {
            if cpu.jit.bounded_active {
                cpu.execution.native_fault = Some(error);
            }
            A64LoadRet { value: 0, ok: 0 }
        }
    }
}

/// JIT memory-store helper. Returns 0 on fault (region bails to the interpreter).
///
/// # Safety
/// `ctx` must be the live `*mut AArch64Cpu` the JIT installed for this run.
pub(super) unsafe extern "C" fn rax_a64_mem_store(
    ctx: *mut AArch64Cpu,
    addr: u64,
    value: u64,
    size: u32,
) -> u64 {
    let cpu = unsafe { &mut *ctx };
    if cpu.jit.multi_block_active && !cpu.jit_range_is_plain_ram(addr, size as usize, true) {
        return 0;
    }
    if !cpu.jit_verify_log_write(addr, size as usize) {
        return 0;
    }
    let res = match size {
        1 => cpu.mem_write_u8(addr, value as u8),
        2 => cpu.mem_write_u16(addr, value as u16),
        4 => cpu.mem_write_u32(addr, value as u32),
        _ => cpu.mem_write_u64(addr, value),
    };
    match res {
        Ok(()) => {
            if cpu.jit.verify_mem_undo.is_none() {
                cpu.populate_jit_fast_tlb(addr, true);
            }
            1
        }
        Err(error) => {
            if cpu.jit.bounded_active {
                cpu.execution.native_fault = Some(error);
            }
            0
        }
    }
}

/// JIT vector-load helper. Reads `size` bytes (8 or 16) from guest memory and
/// writes them (zero-extended to 128 bits) into the destination V register's
/// slot in the state struct (`state.v[2*dst_idx..]`); the lowered code then
/// reloads that V register. `state` is `*mut Aarch64GuestRegs`; the vcpu is
/// reached via `state.ctx`. Returns 0 on a fault (region bails).
///
/// # Safety
/// `state` must be the live state struct the JIT installed for this run, with a
/// valid `ctx`.
pub(super) unsafe extern "C" fn rax_a64_vec_load(
    state: *mut rax_smir::abi::aarch64::Aarch64GuestRegs,
    addr: u64,
    dst_idx: u32,
    size: u32,
) -> u64 {
    let st = unsafe { &mut *state };
    // SAFETY: the state and CPU are distinct exclusively owned objects in the
    // synchronous native call. No framing callback retains a CPU borrow.
    let cpu = unsafe { &mut *(st.ctx as *mut AArch64Cpu) };
    let len = (size as usize).min(16);
    if cpu.jit.multi_block_active && !cpu.jit_range_is_plain_ram(addr, len, false) {
        return 0;
    }
    // Translate and permission-check each byte independently, exactly like the
    // interpreter's SIMD load path. A single mem_read_u64 per 8-byte chunk would
    // translate only the chunk's first byte, so a vector load straddling a guest
    // page boundary would read the second page from adjacent PHYSICAL memory,
    // bypassing that page's mapping/permissions. (#45)
    let mut bytes = [0u8; 16];
    for j in 0..(size as usize).min(16) {
        match cpu.mem_read_u8(addr.wrapping_add(j as u64)) {
            Ok(b) => bytes[j] = b,
            Err(error) => {
                if cpu.jit.bounded_active {
                    cpu.execution.native_fault = Some(error);
                }
                return 0;
            }
        }
    }
    // bytes[8..16] stay zero for an 8-byte (D-register) load, zeroing the top half.
    let lo = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
    let hi = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
    let i = (dst_idx as usize) * 2;
    st.v[i] = lo;
    st.v[i + 1] = hi;
    1
}

/// JIT vector-store helper. Reads the source V register from its state slot
/// (`state.v[2*src_idx..]`, which the lowered code has just published) and stores
/// `size` bytes to guest memory. Returns 0 on a fault.
///
/// # Safety
/// As [`rax_a64_vec_load`].
pub(super) unsafe extern "C" fn rax_a64_vec_store(
    state: *mut rax_smir::abi::aarch64::Aarch64GuestRegs,
    addr: u64,
    src_idx: u32,
    size: u32,
) -> u64 {
    let st = unsafe { &*state };
    let cpu = unsafe { &mut *(st.ctx as *mut AArch64Cpu) };
    let len = (size as usize).min(16);
    if cpu.jit.multi_block_active && !cpu.jit_range_is_plain_ram(addr, len, true) {
        return 0;
    }
    if !cpu.jit_verify_log_write(addr, len) {
        return 0;
    }
    let i = (src_idx as usize) * 2;
    // Translate and permission-check each byte independently, like the
    // interpreter's SIMD store path — a per-8-byte mem_write_u64 would translate
    // only the first byte and let a page-straddling vector store overwrite the
    // second page's adjacent physical memory, bypassing its mapping. (#45)
    let mut bytes = [0u8; 16];
    bytes[0..8].copy_from_slice(&st.v[i].to_le_bytes());
    bytes[8..16].copy_from_slice(&st.v[i + 1].to_le_bytes());
    for j in 0..(size as usize).min(16) {
        if let Err(error) = cpu.mem_write_u8(addr.wrapping_add(j as u64), bytes[j]) {
            if cpu.jit.bounded_active {
                cpu.execution.native_fault = Some(error);
            }
            return 0;
        }
    }
    1
}

/// JIT LSE atomic RMW helper (`LDADD`/`LDCLR`/`LDEOR`/`LDSET`/`LDSMAX`/
/// `LDSMIN`/`LDUMAX`/`LDUMIN`/`SWP`).
///
/// # Safety
/// `ctx` must be the live `*mut AArch64Cpu` installed for this native call.
pub(super) unsafe extern "C" fn rax_a64_atomic_rmw(
    ctx: *mut AArch64Cpu,
    addr: u64,
    src: u64,
    op_code: u64,
    size: u32,
    _order_code: u64,
) -> A64LoadRet {
    use rax_smir::abi::aarch64::x86_64::decode_atomic_op;
    use rax_smir::ir::types::AtomicOp;

    let cpu = unsafe { &mut *ctx };
    let Some(op) = decode_atomic_op(op_code) else {
        return A64LoadRet { value: 0, ok: 0 };
    };
    let bits = match size {
        1 => 8u32,
        2 => 16,
        4 => 32,
        8 => 64,
        _ => return A64LoadRet { value: 0, ok: 0 },
    };
    if cpu.jit.multi_block_active && !cpu.jit_range_is_plain_ram(addr, size as usize, true) {
        return A64LoadRet { value: 0, ok: 0 };
    }
    if !cpu.jit_verify_log_write(addr, size as usize) {
        return A64LoadRet { value: 0, ok: 0 };
    }
    let mask = if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    let o = src & mask;
    let ram_op = match op {
        AtomicOp::Add => rax_memory::atomic_ram::RamAtomicOp::Add,
        AtomicOp::Sub => rax_memory::atomic_ram::RamAtomicOp::Sub,
        AtomicOp::Neg => rax_memory::atomic_ram::RamAtomicOp::Neg,
        AtomicOp::And => rax_memory::atomic_ram::RamAtomicOp::And,
        AtomicOp::Or => rax_memory::atomic_ram::RamAtomicOp::Or,
        AtomicOp::Xor => rax_memory::atomic_ram::RamAtomicOp::Xor,
        AtomicOp::Nand => rax_memory::atomic_ram::RamAtomicOp::Nand,
        AtomicOp::Max => rax_memory::atomic_ram::RamAtomicOp::Max,
        AtomicOp::Min => rax_memory::atomic_ram::RamAtomicOp::Min,
        AtomicOp::Umax => rax_memory::atomic_ram::RamAtomicOp::Umax,
        AtomicOp::Umin => rax_memory::atomic_ram::RamAtomicOp::Umin,
        AtomicOp::Swap => rax_memory::atomic_ram::RamAtomicOp::Swap,
    };
    if !cpu.memory.is_big_endian() && (addr & 0xFFF) + u64::from(size) <= 4096 {
        match cpu.translate_address(addr, true, false).and_then(|pa| {
            cpu.memory
                .atomic_rmw_le(
                    pa,
                    size as usize,
                    ram_op,
                    o,
                    std::sync::atomic::Ordering::SeqCst,
                )
                .map_err(ArmError::from)
        }) {
            Ok(old) => {
                return A64LoadRet {
                    value: old & mask,
                    ok: 1,
                };
            }
            Err(error) => {
                if cpu.jit.bounded_active {
                    cpu.execution.native_fault = Some(error);
                }
                return A64LoadRet { value: 0, ok: 0 };
            }
        }
    }
    let read_res = match size {
        1 => cpu.mem_read_u8(addr).map(u64::from),
        2 => cpu.mem_read_u16(addr).map(u64::from),
        4 => cpu.mem_read_u32(addr).map(u64::from),
        _ => cpu.mem_read_u64(addr),
    };
    let old = match read_res {
        Ok(v) => v & mask,
        Err(error) => {
            if cpu.jit.bounded_active {
                cpu.execution.native_fault = Some(error);
            }
            return A64LoadRet { value: 0, ok: 0 };
        }
    };
    let new = ram_op.apply(old, o, size as usize) & mask;
    let write_res = match size {
        1 => cpu.mem_write_u8(addr, new as u8),
        2 => cpu.mem_write_u16(addr, new as u16),
        4 => cpu.mem_write_u32(addr, new as u32),
        _ => cpu.mem_write_u64(addr, new),
    };
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    match write_res {
        Ok(()) => A64LoadRet { value: old, ok: 1 },
        Err(error) => {
            if cpu.jit.bounded_active {
                cpu.execution.native_fault = Some(error);
            }
            A64LoadRet { value: 0, ok: 0 }
        }
    }
}

/// JIT LSE single compare-and-swap helper (`CAS`/`CASA`/`CASL`/`CASAL`).
///
/// # Safety
/// `ctx` must be the live `*mut AArch64Cpu` installed for this native call.
pub(super) unsafe extern "C" fn rax_a64_cas(
    ctx: *mut AArch64Cpu,
    addr: u64,
    expected: u64,
    new_val: u64,
    size: u32,
    _order_code: u64,
) -> A64LoadRet {
    let cpu = unsafe { &mut *ctx };
    let mask = match size {
        1 => 0xffu64,
        2 => 0xffff,
        4 => 0xffff_ffff,
        8 => u64::MAX,
        _ => return A64LoadRet { value: 0, ok: 0 },
    };
    if cpu.jit.multi_block_active && !cpu.jit_range_is_plain_ram(addr, size as usize, true) {
        return A64LoadRet { value: 0, ok: 0 };
    }
    if !cpu.jit_verify_log_write(addr, size as usize) {
        return A64LoadRet { value: 0, ok: 0 };
    }
    if !cpu.memory.is_big_endian() && (addr & 0xFFF) + u64::from(size) <= 4096 {
        match cpu.translate_address(addr, true, false).and_then(|pa| {
            cpu.memory
                .atomic_cas_le(
                    pa,
                    size as usize,
                    expected & mask,
                    new_val & mask,
                    std::sync::atomic::Ordering::SeqCst,
                )
                .map_err(ArmError::from)
        }) {
            Ok((old, _)) => {
                return A64LoadRet {
                    value: old & mask,
                    ok: 1,
                };
            }
            Err(error) => {
                if cpu.jit.bounded_active {
                    cpu.execution.native_fault = Some(error);
                }
                return A64LoadRet { value: 0, ok: 0 };
            }
        }
    }
    let read_res = match size {
        1 => cpu.mem_read_u8(addr).map(u64::from),
        2 => cpu.mem_read_u16(addr).map(u64::from),
        4 => cpu.mem_read_u32(addr).map(u64::from),
        _ => cpu.mem_read_u64(addr),
    };
    let old = match read_res {
        Ok(v) => v & mask,
        Err(error) => {
            if cpu.jit.bounded_active {
                cpu.execution.native_fault = Some(error);
            }
            return A64LoadRet { value: 0, ok: 0 };
        }
    };
    if old == (expected & mask) {
        let nv = new_val & mask;
        let write_res = match size {
            1 => cpu.mem_write_u8(addr, nv as u8),
            2 => cpu.mem_write_u16(addr, nv as u16),
            4 => cpu.mem_write_u32(addr, nv as u32),
            _ => cpu.mem_write_u64(addr, nv),
        };
        if let Err(error) = write_res {
            if cpu.jit.bounded_active {
                cpu.execution.native_fault = Some(error);
            }
            return A64LoadRet { value: 0, ok: 0 };
        }
    }
    A64LoadRet { value: old, ok: 1 }
}

/// JIT LSE compare-and-swap-pair helper (`CASP`/`CASPA`/`CASPL`/`CASPAL`).
///
/// # Safety
/// `ctx` and `args` must point to live, exclusively borrowed structs for this
/// synchronous native call.
pub(super) unsafe extern "C" fn rax_a64_cas_pair(
    ctx: *mut AArch64Cpu,
    addr: u64,
    args: *mut A64CasPairArgs,
    _order_code: u64,
) -> u64 {
    let cpu = unsafe { &mut *ctx };
    let Some(a) = (unsafe { args.as_mut() }) else {
        return 0;
    };
    let total_pair_bytes = (a.size as usize).saturating_mul(2);
    if cpu.jit.multi_block_active
        && (!matches!(a.size, 4 | 8) || !cpu.jit_range_is_plain_ram(addr, total_pair_bytes, true))
    {
        return 0;
    }
    if matches!(a.size, 4 | 8) && !cpu.jit_verify_log_write(addr, total_pair_bytes) {
        return 0;
    }
    if a.size == 8 && (addr & 0xF) != 0 {
        if cpu.jit.bounded_active {
            cpu.execution.native_fault = Some(ArmError::MemoryError(MemoryFaultInfo {
                address: addr,
                access: rax_model_arm::common::cpu::AccessType::Write,
                fault_type: MemoryFaultType::Alignment,
                stage2: false,
            }));
        }
        return 0;
    }
    let res: Result<(u64, u64, bool), ArmError> = (|| {
        if !cpu.memory.is_big_endian()
            && matches!(a.size, 4 | 8)
            && (addr & 0xFFF) + (total_pair_bytes as u64) <= 4096
        {
            let pa = cpu.translate_address(addr, true, false)?;
            let ((lo, hi), matched) = cpu
                .memory
                .atomic_cas_pair_le(
                    pa,
                    a.size as usize,
                    (a.expected_lo, a.expected_hi),
                    (a.new_lo, a.new_hi),
                    std::sync::atomic::Ordering::SeqCst,
                )
                .map_err(ArmError::from)?;
            return Ok((lo, hi, matched));
        }
        match a.size {
            4 => {
                let hi_addr = addr.wrapping_add(4);
                let lo = u64::from(cpu.mem_read_u32(addr)?);
                let hi = u64::from(cpu.mem_read_u32(hi_addr)?);
                let matched =
                    lo == (a.expected_lo & 0xffff_ffff) && hi == (a.expected_hi & 0xffff_ffff);
                if matched {
                    cpu.mem_write_u32(addr, a.new_lo as u32)?;
                    cpu.mem_write_u32(hi_addr, a.new_hi as u32)?;
                }
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                Ok((lo, hi, matched))
            }
            8 => {
                let hi_addr = addr.wrapping_add(8);
                let lo = cpu.mem_read_u64(addr)?;
                let hi = cpu.mem_read_u64(hi_addr)?;
                let matched = lo == a.expected_lo && hi == a.expected_hi;
                if matched {
                    cpu.mem_write_u64(addr, a.new_lo)?;
                    cpu.mem_write_u64(hi_addr, a.new_hi)?;
                }
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                Ok((lo, hi, matched))
            }
            _ => Err(ArmError::Internal(format!("invalid CASP size {}", a.size))),
        }
    })();
    match res {
        Ok((lo, hi, matched)) => {
            a.old_lo = lo;
            a.old_hi = hi;
            a.success = u64::from(matched);
            1
        }
        Err(error) => {
            if cpu.jit.bounded_active {
                cpu.execution.native_fault = Some(error);
            }
            0
        }
    }
}
