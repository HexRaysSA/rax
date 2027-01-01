//! Vector memory callbacks for AArch64 guest JIT regions: one S, D, or Q
//! register (`rax_a64_vec_load`, `rax_a64_vec_store`) and register pairs
//! (`rax_a64_vec_pair_load`, `rax_a64_vec_pair_store`).
//!
//! These are the slow path behind the inline fast TLB. A successful access
//! fills the TLB, so later accesses to the page need no callback.
//!
//! Inside a multi-block region the whole range is first checked as plain RAM,
//! so an access never touches MMIO and never writes one half before the other
//! half faults. A refused access exits the region and the interpreter executes
//! the instruction. Bounded regions own their faults instead. Both access memory
//! with the functions of the interpreter.

use super::*;
use rax_smir::abi::aarch64::Aarch64GuestRegs;

/// Bytes of an S register.
const WORD: usize = 4;
/// Bytes of a V register.
const REGISTER_BYTES: usize = 16;
/// Bytes of the widest access: a pair of Q registers.
const MAX_ACCESS_BYTES: usize = 2 * REGISTER_BYTES;

/// Low 128 bits of a V register from its slot in the native register file.
fn read_slot(state: &Aarch64GuestRegs, register: u32) -> [u8; REGISTER_BYTES] {
    let slot = register as usize * 2;
    let value = u128::from(state.v[slot]) | (u128::from(state.v[slot + 1]) << 64);
    value.to_le_bytes()
}

/// Writes `bytes` to a V register slot, zero-extended to 128 bits.
fn write_slot(state: &mut Aarch64GuestRegs, register: u32, bytes: &[u8]) {
    let mut value = [0; REGISTER_BYTES];
    value[..bytes.len()].copy_from_slice(bytes);
    let value = u128::from_le_bytes(value);
    let slot = register as usize * 2;
    state.v[slot] = value as u64;
    state.v[slot + 1] = (value >> 64) as u64;
}

impl AArch64Cpu {
    /// Load registers of `size` bytes one after the other.
    fn jit_read_vector(&self, addr: u64, bytes: &mut [u8], size: usize) -> Result<(), ArmError> {
        if (size, bytes.len()) == (WORD, 2 * WORD) {
            let (first, second) = self.read_pair(addr, WORD, self.current_el > 0)?;
            bytes.copy_from_slice(&(first | second << 32).to_le_bytes());
            return Ok(());
        }
        for (index, register) in bytes.chunks_exact_mut(size).enumerate() {
            let va = addr.wrapping_add((index * size) as u64);
            let value = self.read_vector_unit(va, size)?;
            register.copy_from_slice(&value.to_le_bytes()[..size]);
        }
        Ok(())
    }

    /// Store registers of `size` bytes one after the other.
    fn jit_write_vector(&mut self, addr: u64, bytes: &[u8], size: usize) -> Result<(), ArmError> {
        if size == WORD
            && let Ok(pair) = <[u8; 2 * WORD]>::try_from(bytes)
        {
            let pair = u64::from_le_bytes(pair);
            let values = (pair & u64::from(u32::MAX), pair >> 32);
            return self.write_pair(addr, WORD, values, self.current_el > 0);
        }
        for (index, register) in bytes.chunks_exact(size).enumerate() {
            let va = addr.wrapping_add((index * size) as u64);
            let mut value = [0; REGISTER_BYTES];
            value[..size].copy_from_slice(register);
            self.write_vector_unit(va, size, u128::from_le_bytes(value))?;
        }
        Ok(())
    }

    /// Whether a register pair can complete here: no watchpoint, alignment
    /// check, or big-endian conversion applies, and the whole range is plain
    /// RAM. The interpreter has to execute any pair that could stop partway.
    fn jit_vector_pair_allowed(&self, addr: u64, length: usize, write: bool) -> bool {
        self.jit_fast_tlb_allowed() && self.jit_range_is_plain_ram(addr, length, write)
    }

    /// Records the fault of a failed access and returns the callback's status.
    fn jit_vector_fault(&mut self, error: ArmError) -> u64 {
        if self.jit.bounded_active {
            self.execution.native_fault = Some(error);
        }
        0
    }
}

/// JIT vector-load helper: `extern "C" fn(state, addr, dst_idx, size) -> ok`.
///
/// Reads `size` bytes (8 or 16) and writes them, zero-extended to 128 bits, to
/// the destination's slot `state.v[2*dst_idx..]`. The native code then uses or
/// reloads that slot. Returns 0 on a fault, leaving the slot unchanged.
///
/// # Safety
/// `state` must be the live state struct the JIT installed for this run, with a
/// valid `ctx`, and `dst_idx` must be below 32.
pub(super) unsafe extern "C" fn rax_a64_vec_load(
    state: *mut Aarch64GuestRegs,
    addr: u64,
    dst_idx: u32,
    size: u32,
) -> u64 {
    // SAFETY: the state and CPU are distinct objects, both owned exclusively by
    // this synchronous native call. No framing callback retains a CPU borrow.
    let st = unsafe { &mut *state };
    let cpu = unsafe { &mut *(st.ctx as *mut AArch64Cpu) };
    cpu.jit.lose_host_monitor();
    let length = (size as usize).min(REGISTER_BYTES);
    let mut bytes = [0; REGISTER_BYTES];
    if cpu.jit_load_across_pages(addr, &mut bytes[..length]) {
        write_slot(st, dst_idx, &bytes[..length]);
        return 1;
    }
    cpu.jit_cache_missed_pages(addr, length, false);
    if cpu.jit.multi_block_active && !cpu.jit_range_is_plain_ram(addr, length, false) {
        return 0;
    }
    if let Err(error) = cpu.jit_read_vector(addr, &mut bytes[..length], length) {
        return cpu.jit_vector_fault(error);
    }
    write_slot(st, dst_idx, &bytes[..length]);
    1
}

/// JIT vector-store helper: `extern "C" fn(state, addr, src_idx, size) -> ok`.
///
/// Stores the low `size` bytes (8 or 16) of `state.v[2*src_idx..]`, which the
/// native code has published. Returns 0 on a fault.
///
/// # Safety
/// As [`rax_a64_vec_load`].
pub(super) unsafe extern "C" fn rax_a64_vec_store(
    state: *mut Aarch64GuestRegs,
    addr: u64,
    src_idx: u32,
    size: u32,
) -> u64 {
    // SAFETY: as in `rax_a64_vec_load`.
    let st = unsafe { &*state };
    let cpu = unsafe { &mut *(st.ctx as *mut AArch64Cpu) };
    cpu.jit.lose_host_monitor();
    let length = (size as usize).min(REGISTER_BYTES);
    let bytes = read_slot(st, src_idx);
    if cpu.jit_store_across_pages(addr, &bytes[..length]) {
        return 1;
    }
    cpu.jit_cache_missed_pages(addr, length, true);
    if cpu.jit.multi_block_active && !cpu.jit_range_is_plain_ram(addr, length, true) {
        return 0;
    }
    if !cpu.jit_verify_log_write(addr, length) {
        return 0;
    }
    if let Err(error) = cpu.jit_write_vector(addr, &bytes[..length], length) {
        return cpu.jit_vector_fault(error);
    }
    1
}

/// Fault-atomic load of two V registers (`LDP` of S, D, or Q registers):
/// `extern "C" fn(state, addr, first, second, size) -> ok`.
///
/// `size` is the 4, 8, or 16 bytes of one register. The whole range is checked
/// and read before either slot is written, so a refused access leaves both
/// registers unchanged. Each slot is zero-extended to 128 bits.
///
/// # Safety
/// As [`rax_a64_vec_load`], for both register numbers.
pub(super) unsafe extern "C" fn rax_a64_vec_pair_load(
    state: *mut Aarch64GuestRegs,
    addr: u64,
    first: u32,
    second: u32,
    size: u32,
) -> u64 {
    // SAFETY: as in `rax_a64_vec_load`.
    let st = unsafe { &mut *state };
    let cpu = unsafe { &mut *(st.ctx as *mut AArch64Cpu) };
    cpu.jit.lose_host_monitor();
    let element = match size {
        4 | 8 | 16 => size as usize,
        _ => return 0,
    };
    let length = 2 * element;
    let mut bytes = [0; MAX_ACCESS_BYTES];
    if !cpu.jit_load_across_pages(addr, &mut bytes[..length]) {
        cpu.jit_cache_missed_pages(addr, length, false);
        if !cpu.jit_vector_pair_allowed(addr, length, false) {
            return 0;
        }
        if let Err(error) = cpu.jit_read_vector(addr, &mut bytes[..length], element) {
            return cpu.jit_vector_fault(error);
        }
    }
    write_slot(st, first, &bytes[..element]);
    write_slot(st, second, &bytes[element..length]);
    1
}

/// Fault-atomic store of two V registers (`STP` of S, D, or Q registers):
/// `extern "C" fn(state, addr, first, second, size) -> ok`.
///
/// `size` is the 4, 8, or 16 bytes of one register. The whole range is checked
/// as writable plain RAM outside compiled code pages before the first write.
///
/// # Safety
/// As [`rax_a64_vec_load`], for both register numbers.
pub(super) unsafe extern "C" fn rax_a64_vec_pair_store(
    state: *mut Aarch64GuestRegs,
    addr: u64,
    first: u32,
    second: u32,
    size: u32,
) -> u64 {
    // SAFETY: as in `rax_a64_vec_load`.
    let st = unsafe { &*state };
    let cpu = unsafe { &mut *(st.ctx as *mut AArch64Cpu) };
    cpu.jit.lose_host_monitor();
    let element = match size {
        4 | 8 | 16 => size as usize,
        _ => return 0,
    };
    let length = 2 * element;
    let mut bytes = [0; MAX_ACCESS_BYTES];
    bytes[..element].copy_from_slice(&read_slot(st, first)[..element]);
    bytes[element..length].copy_from_slice(&read_slot(st, second)[..element]);
    if cpu.jit_store_across_pages(addr, &bytes[..length]) {
        return 1;
    }
    cpu.jit_cache_missed_pages(addr, length, true);
    if !cpu.jit_vector_pair_allowed(addr, length, true) {
        return 0;
    }
    let second_addr = addr.wrapping_add(element as u64);
    if !cpu.jit_verify_log_write(addr, element) || !cpu.jit_verify_log_write(second_addr, element) {
        return 0;
    }
    if let Err(error) = cpu.jit_write_vector(addr, &bytes[..length], element) {
        return cpu.jit_vector_fault(error);
    }
    1
}
