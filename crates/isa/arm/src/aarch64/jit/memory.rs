//! Memory callbacks of native regions: scalar accesses, LSE read-modify-write
//! and compare-and-swap through the CPU's MMU. `vector_memory` holds the
//! callbacks of vector registers.

use crate::aarch64::cpu::AArch64Cpu;
use rax_memory::atomic_ram::RamAtomicOp;
use rax_model_arm::common::cpu::ArmError;
use rax_smir::abi::aarch64::{A64CasPairArgs, A64LoadRet};
use rax_smir::ir::types::AtomicOp;
use std::sync::atomic::Ordering;

/// The answer of a callback that has not made its access.
const REFUSED: A64LoadRet = A64LoadRet { value: 0, ok: 0 };

fn memory_operation(operation: AtomicOp) -> RamAtomicOp {
    match operation {
        AtomicOp::Add => RamAtomicOp::Add,
        AtomicOp::Sub => RamAtomicOp::Sub,
        AtomicOp::Neg => RamAtomicOp::Neg,
        AtomicOp::And => RamAtomicOp::And,
        AtomicOp::Or => RamAtomicOp::Or,
        AtomicOp::Xor => RamAtomicOp::Xor,
        AtomicOp::Nand => RamAtomicOp::Nand,
        AtomicOp::Max => RamAtomicOp::Max,
        AtomicOp::Min => RamAtomicOp::Min,
        AtomicOp::Umax => RamAtomicOp::Umax,
        AtomicOp::Umin => RamAtomicOp::Umin,
        AtomicOp::Swap => RamAtomicOp::Swap,
    }
}

/// The low `width` bytes of `value`, with copies of their highest bit above them
/// if `signed`.
fn extended(value: u64, width: usize, signed: bool) -> u64 {
    let unused = 64 - 8 * width as u32;
    if signed {
        ((value << unused) as i64 >> unused) as u64
    } else {
        value << unused >> unused
    }
}

impl AArch64Cpu {
    /// The answer of a callback whose access ended with `result`. An entry for
    /// one instruction delivers the fault. In other native code, the interpreter
    /// repeats the access.
    fn jit_access_result(&mut self, result: Result<u64, ArmError>) -> A64LoadRet {
        match result {
            Ok(value) => A64LoadRet { value, ok: 1 },
            Err(error) => {
                if self.jit.bounded_active {
                    self.execution.native_fault = Some(error);
                }
                REFUSED
            }
        }
    }

    /// Whether an atomic operation on `width` bytes may run here. In a region, it
    /// has to be one on plain RAM.
    fn jit_admits_atomic(&mut self, addr: u64, width: usize) -> bool {
        let refused =
            self.jit.multi_block_active && !self.jit_range_is_plain_ram(addr, width, true);
        !refused && self.jit_verify_log_write(addr, width)
    }

    /// Native code finds the page of a completed atomic operation in the TLB.
    fn jit_note_atomic<T>(&mut self, addr: u64, result: &Result<T, ArmError>) {
        if result.is_ok() && self.jit.verify_mem_undo.is_none() {
            self.populate_jit_fast_tlb(addr, true);
        }
    }

    fn jit_read_scalar(&mut self, addr: u64, width: usize) -> Result<u64, ArmError> {
        if let Some(tags) = self.jit.bounded_ordered {
            return self.read_ordered(addr, width, tags);
        }
        match width {
            1 => self.mem_read_u8(addr).map(u64::from),
            2 => self.mem_read_u16(addr).map(u64::from),
            4 => self.mem_read_u32(addr).map(u64::from),
            _ => self.mem_read_u64(addr),
        }
    }

    fn jit_write_scalar(&mut self, addr: u64, width: usize, value: u64) -> Result<(), ArmError> {
        if let Some(tags) = self.jit.bounded_ordered {
            return self.write_ordered(addr, width, value, tags);
        }
        match width {
            1 => self.mem_write_u8(addr, value as u8),
            2 => self.mem_write_u16(addr, value as u16),
            4 => self.mem_write_u32(addr, value as u32),
            _ => self.mem_write_u64(addr, value),
        }
    }
}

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
    cpu.jit.lose_host_monitor();
    let mut bytes = [0; 8];
    let width = (size as usize).min(bytes.len());
    let is_ordinary = cpu.jit.bounded_ordered.is_none();
    if is_ordinary && cpu.jit_load_across_pages(addr, &mut bytes[..width]) {
        let value = extended(u64::from_le_bytes(bytes), width, signed != 0);
        return A64LoadRet { value, ok: 1 };
    }
    cpu.jit_cache_missed_pages(addr, width, false);
    if cpu.jit.multi_block_active && !cpu.jit_range_is_plain_ram(addr, width, false) {
        return REFUSED;
    }
    let loaded = cpu.jit_read_scalar(addr, width);
    cpu.jit_access_result(loaded.map(|value| extended(value, width, signed != 0)))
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
    // SAFETY: as in `rax_a64_mem_load`.
    let cpu = unsafe { &mut *ctx };
    cpu.jit.lose_host_monitor();
    let bytes = value.to_le_bytes();
    let width = (size as usize).min(bytes.len());
    let is_ordinary = cpu.jit.bounded_ordered.is_none();
    if is_ordinary && cpu.jit_store_across_pages(addr, &bytes[..width]) {
        return 1;
    }
    cpu.jit_cache_missed_pages(addr, width, true);
    if cpu.jit.multi_block_active && !cpu.jit_range_is_plain_ram(addr, width, true) {
        return 0;
    }
    if !cpu.jit_verify_log_write(addr, width) {
        return 0;
    }
    let stored = cpu.jit_write_scalar(addr, width, value);
    cpu.jit_access_result(stored.map(|()| 0)).ok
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
    // SAFETY: as in `rax_a64_mem_load`.
    let cpu = unsafe { &mut *ctx };
    cpu.jit.lose_host_monitor();
    let operation = rax_smir::abi::aarch64::x86_64::decode_atomic_op(op_code);
    let (Some(operation), 1 | 2 | 4 | 8) = (operation, size) else {
        return REFUSED;
    };
    let width = size as usize;
    if !cpu.jit_admits_atomic(addr, width) {
        return REFUSED;
    }
    let operand = extended(src, width, false);
    let operation = memory_operation(operation);
    let old = cpu.atomic_update(addr, width, operation, operand, Ordering::SeqCst);
    cpu.jit_note_atomic(addr, &old);
    cpu.jit_access_result(old)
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
    // SAFETY: as in `rax_a64_mem_load`.
    let cpu = unsafe { &mut *ctx };
    cpu.jit.lose_host_monitor();
    let width = size as usize;
    if !matches!(size, 1 | 2 | 4 | 8) || !cpu.jit_admits_atomic(addr, width) {
        return REFUSED;
    }
    let (expected, replacement) = (
        extended(expected, width, false),
        extended(new_val, width, false),
    );
    let old = cpu.compare_and_swap(addr, width, expected, replacement, Ordering::SeqCst);
    cpu.jit_note_atomic(addr, &old);
    cpu.jit_access_result(old)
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
    // SAFETY: as in `rax_a64_mem_load`.
    let cpu = unsafe { &mut *ctx };
    cpu.jit.lose_host_monitor();
    // SAFETY: the native code passes a structure in its frame, which it does not
    // use until this call returns.
    let Some(pair) = (unsafe { args.as_mut() }) else {
        return 0;
    };
    let element = pair.size as usize;
    if !matches!(element, 4 | 8) || !cpu.jit_admits_atomic(addr, 2 * element) {
        return 0;
    }
    let element_bits = |(low, high)| {
        (
            extended(low, element, false),
            extended(high, element, false),
        )
    };
    let expected = element_bits((pair.expected_lo, pair.expected_hi));
    let replacement = element_bits((pair.new_lo, pair.new_hi));
    let old = cpu.compare_and_swap_pair(addr, element, expected, replacement, Ordering::SeqCst);
    cpu.jit_note_atomic(addr, &old);
    if let Ok(old) = &old {
        let old = *old;
        (pair.old_lo, pair.old_hi) = old;
        pair.success = u64::from(element_bits(old) == expected);
    }
    cpu.jit_access_result(old.map(|(low, _)| low)).ok
}
