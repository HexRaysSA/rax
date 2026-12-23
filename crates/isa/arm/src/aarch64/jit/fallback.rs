//! Unified runtime callbacks for multi-block AArch64 guest JIT regions:
//! - Per-instruction direct-interpreter fallback (`rax_a64_exec_fallback_insn`)
//! - Fault-atomic pair memory helpers (`rax_a64_pair_load`, `rax_a64_pair_store`)
//! - Exclusive-monitor memory helpers (`rax_a64_load_excl`, `rax_a64_store_excl`,
//!   `rax_a64_clear_excl`)
//! - Plain-RAM / SMC preflight guards and verify-mode memory undo logging.

use super::*;
use crate::aarch64::execute::math::{mask_fpcr, mask_fpsr};
use crate::aarch64::{NUM_GPRS, NUM_SIMD_REGS};
use rax_smir::abi::aarch64::A64LoadRet;
use rax_smir::abi::aarch64::Aarch64GuestRegs;

impl AArch64Cpu {
    /// Return true iff `[addr, addr + size - 1]` maps cleanly to ordinary RAM
    /// (never MMIO, never a Device memory type, never COW/exec write, never a
    /// compiled code page on write) without mutating guest state or raising an
    /// exception.
    pub(crate) fn jit_range_is_plain_ram(&self, addr: u64, size: usize, is_write: bool) -> bool {
        if size == 0 {
            return true;
        }
        let Some(last) = addr.checked_add((size - 1) as u64) else {
            return false;
        };
        let eff_start = self.effective_data_address(addr, self.current_el);
        let eff_last = self.effective_data_address(last, self.current_el);
        if eff_last.wrapping_sub(eff_start) != (size - 1) as u64 {
            return false;
        }
        let mut page = eff_start & !0xfff;
        let last_page = eff_last & !0xfff;
        loop {
            let Some(pa) = self.jit_translate_normal_page(page, is_write) else {
                return false;
            };
            let pa_page = pa & !0xfff;
            if is_write && self.jit.code_pages.contains(&pa_page) {
                return false;
            }
            if self
                .memory
                .jit_ram_page_host_ptr(pa_page, is_write)
                .is_none()
            {
                return false;
            }
            if page == last_page {
                return true;
            }
            let Some(next) = page.checked_add(4096) else {
                return false;
            };
            page = next;
        }
    }

    /// Record pre-store bytes into the `RAX_JIT_VERIFY=1` undo log before a
    /// native helper mutates guest RAM. Returns `false` if the old value could
    /// not be read (caller should bail before writing).
    pub(crate) fn jit_verify_log_write(&mut self, addr: u64, size: usize) -> bool {
        if self.jit.verify_mem_undo.is_none() {
            return true;
        }
        let mut old = [0u8; 16];
        if size > old.len() {
            return false;
        }
        for (i, slot) in old[..size].iter_mut().enumerate() {
            let Ok(b) = self.mem_read_u8(addr.wrapping_add(i as u64)) else {
                return false;
            };
            *slot = b;
        }
        if let Some(log) = self.jit.verify_mem_undo.as_mut() {
            log.push((addr, size as u8, old));
        }
        true
    }
}

/// Per-instruction runtime fallback callback invoked by both `Aarch64Lowerer`
/// (AArch64 host) and `Aarch64X86_64Lowerer` (x86-64 host):
///
/// `extern "C" fn(state, guest_pc, next_pc, alt_pc, has_alt) -> u64`
///
/// Return values:
/// - `1`: instruction retired cleanly and `cpu.pc == next_pc` (resume natively at `next_target`)
/// - `2`: instruction retired cleanly and `has_alt != 0 && cpu.pc == alt_pc` (resume at `alt_target`)
/// - `0`: exit native region immediately at `state.pc` (exception, non-`Continue` exit,
///   EL/MMU/mode-tag change, SMC write, or unexpected branch target)
pub(crate) unsafe extern "C" fn rax_a64_exec_fallback_insn(
    state: *mut Aarch64GuestRegs,
    guest_pc: u64,
    next_pc: u64,
    alt_pc: u64,
    has_alt: u64,
) -> u64 {
    let gr = unsafe { &mut *state };
    if gr.ctx == 0 {
        gr.pc = guest_pc;
        return 0;
    }
    let cpu = unsafe { &mut *(gr.ctx as *mut AArch64Cpu) };

    // Sync live native register state back into the CPU before stepping one
    // instruction directly through the interpreter.
    let pre_mode = cpu.jit_mode_tag();
    let pre_el = cpu.current_el;
    let pre_a32 = cpu.aarch32.is_some();
    cpu.jit_publish_with_fp(gr, true);
    cpu.pc = guest_pc;
    cpu.jit_count(|stats| stats.fallback_instructions += 1);

    // Suspend multi_block_active during direct interpreter step (preventing any
    // recursive JIT invocation) and execute strictly one instruction. Advance
    // `insn_count` and `cycle_count` by the pre-fallback retired prefix so
    // instructions such as `MRS PMCCNTR_EL0` observe the exact architectural
    // count, then restore the hop baseline so `jit_run_fast_chain` accounts for
    // the full hop's `gr.retired_count` exactly once.
    if cpu.jit.verify_mem_undo.is_some() {
        cpu.jit.verify_fallback_dirty = true;
    }
    let saved_insn_count = cpu.insn_count;
    let saved_cycle_count = cpu.cycle_count;
    cpu.insn_count = saved_insn_count.wrapping_add(gr.retired_count);
    cpu.cycle_count = saved_cycle_count.wrapping_add(gr.retired_count);
    let was_multi = cpu.jit.multi_block_active;
    let user_mode = cpu.jit.multi_block_user_mode;
    cpu.jit.multi_block_active = false;
    let step_res = if user_mode {
        cpu.step_user_pauth(false)
    } else {
        cpu.execute_instruction(true)
    };
    cpu.jit.multi_block_active = was_multi;
    cpu.insn_count = saved_insn_count;
    cpu.cycle_count = saved_cycle_count;

    // Copy updated CPU registers back into the native register file.
    for i in 0..NUM_GPRS {
        gr.x[i] = cpu.x[i];
    }
    gr.sp = cpu.current_sp();
    gr.nzcv = ((cpu.nzcv as u64) & 0xF) << 28;
    gr.fpcr = mask_fpcr(cpu.fpcr) as u64;
    gr.fpsr = mask_fpsr(cpu.fpsr) as u64;
    for i in 0..NUM_SIMD_REGS {
        gr.v[2 * i] = cpu.v[i] as u64;
        gr.v[2 * i + 1] = (cpu.v[i] >> 64) as u64;
    }
    gr.pc = cpu.pc;

    match step_res {
        Ok(CpuExit::Continue) => {
            gr.retired_count = gr.retired_count.saturating_add(1);
            // If execution mode, EL, translation controls, or code pages changed,
            // leave the native region cleanly so the dispatcher re-validates.
            if cpu.current_el != pre_el
                || cpu.aarch32.is_some() != pre_a32
                || cpu.jit.stale_code.is_pending()
                || cpu.jit_mode_tag() != pre_mode
                || cpu.il
                || cpu.fp_traps_enabled()
                || cpu.instruction_debug_armed()
            {
                return 0;
            }
            if cpu.pc == next_pc {
                1
            } else if has_alt != 0 && cpu.pc == alt_pc {
                2
            } else {
                0
            }
        }
        Ok(other_exit) => {
            // Non-Continue exit (e.g. SVC/BRK/WFI/HLT/Undefined) — already
            // executed by the interpreter; retain it for the burst caller.
            // `Undefined` does not retire an instruction in `execute_instruction`.
            if !matches!(other_exit, CpuExit::Undefined(_)) {
                gr.retired_count = gr.retired_count.saturating_add(1);
            }
            cpu.jit.fallback_exit = Some(Ok(other_exit));
            0
        }
        Err(err) => {
            // Fault or exception raised by the fallback instruction; retain for
            // the burst caller without double-retiring.
            cpu.jit.fallback_exit = Some(Err(err));
            0
        }
    }
}

/// Fault-atomic pair load helper (`LDP`):
/// `extern "C" fn(ctx, addr, size, out1, out2) -> ok`
///
/// Pre-validates both halves as plain RAM before reading so MMIO is never
/// speculatively touched and a second-half fault leaves `*out1`/`*out2` intact.
pub(crate) unsafe extern "C" fn rax_a64_pair_load(
    ctx: *mut AArch64Cpu,
    addr: u64,
    size: u64,
    out1: *mut u64,
    out2: *mut u64,
) -> u64 {
    let cpu = unsafe { &mut *ctx };
    let sz = match size {
        4 | 8 => size as usize,
        _ => return 0,
    };
    let Some(addr2) = addr.checked_add(size) else {
        return 0;
    };
    if cpu.jit.multi_block_active
        && (!cpu.jit_range_is_plain_ram(addr, sz, false)
            || !cpu.jit_range_is_plain_ram(addr2, sz, false))
    {
        return 0;
    }
    let (v1, v2) = match sz {
        4 => {
            let Ok(a) = cpu.mem_read_u32(addr) else {
                return 0;
            };
            let Ok(b) = cpu.mem_read_u32(addr2) else {
                return 0;
            };
            (u64::from(a), u64::from(b))
        }
        8 => {
            let Ok(a) = cpu.mem_read_u64(addr) else {
                return 0;
            };
            let Ok(b) = cpu.mem_read_u64(addr2) else {
                return 0;
            };
            (a, b)
        }
        _ => return 0,
    };
    unsafe {
        *out1 = v1;
        *out2 = v2;
    }
    if cpu.jit.verify_mem_undo.is_none() {
        cpu.populate_jit_fast_tlb(addr, false);
        cpu.populate_jit_fast_tlb(addr2, false);
    }
    1
}

/// Fault-atomic pair store helper (`STP`):
/// `extern "C" fn(ctx, addr, val1, val2, size) -> ok`
///
/// Pre-validates BOTH halves (translation, write permissions, non-MMIO,
/// non-SMC code page) BEFORE writing either half so a second-half fault can
/// never leave a partial write behind.
pub(crate) unsafe extern "C" fn rax_a64_pair_store(
    ctx: *mut AArch64Cpu,
    addr: u64,
    val1: u64,
    val2: u64,
    size: u64,
) -> u64 {
    let cpu = unsafe { &mut *ctx };
    let sz = match size {
        4 | 8 => size as usize,
        _ => return 0,
    };
    let Some(addr2) = addr.checked_add(size) else {
        return 0;
    };
    if !cpu.jit_range_is_plain_ram(addr, sz, true) || !cpu.jit_range_is_plain_ram(addr2, sz, true) {
        return 0;
    }
    if !cpu.jit_verify_log_write(addr, sz) || !cpu.jit_verify_log_write(addr2, sz) {
        return 0;
    }
    let res = match sz {
        4 => cpu
            .mem_write_u32(addr, val1 as u32)
            .and_then(|()| cpu.mem_write_u32(addr2, val2 as u32)),
        8 => cpu
            .mem_write_u64(addr, val1)
            .and_then(|()| cpu.mem_write_u64(addr2, val2)),
        _ => return 0,
    };
    match res {
        Ok(()) => {
            if cpu.jit.verify_mem_undo.is_none() {
                cpu.populate_jit_fast_tlb(addr, true);
                cpu.populate_jit_fast_tlb(addr2, true);
            }
            1
        }
        Err(_) => 0,
    }
}

/// Exclusive-monitor load helper (`LDXR`/`LDAXR`):
/// `extern "C" fn(ctx, addr, size) -> A64LoadRet { value, ok }`
pub(crate) unsafe extern "C" fn rax_a64_load_excl(
    ctx: *mut AArch64Cpu,
    addr: u64,
    size: u64,
) -> A64LoadRet {
    let cpu = unsafe { &mut *ctx };
    let sz = match size {
        1 | 2 | 4 | 8 => size as usize,
        _ => return A64LoadRet { value: 0, ok: 0 },
    };
    if (addr & (size - 1)) != 0 {
        return A64LoadRet { value: 0, ok: 0 };
    }
    if cpu.jit.multi_block_active && !cpu.jit_range_is_plain_ram(addr, sz, false) {
        return A64LoadRet { value: 0, ok: 0 };
    }
    let Ok(pa) = cpu.translate_address(addr, false, false) else {
        return A64LoadRet { value: 0, ok: 0 };
    };
    let Ok(bytes) = cpu.memory.read_exclusive(pa, sz) else {
        return A64LoadRet { value: 0, ok: 0 };
    };
    if bytes.len() != sz {
        return A64LoadRet { value: 0, ok: 0 };
    }
    let eff_va = cpu.effective_data_address(addr, cpu.current_el);
    cpu.jit.fast_tlb.invalidate_write_page(eff_va);
    cpu.jit_count(|stats| stats.exclusives += 1);
    let mut val = 0u64;
    for (i, &b) in bytes.iter().enumerate() {
        val |= u64::from(b) << (i * 8);
    }
    A64LoadRet { value: val, ok: 1 }
}

/// Exclusive-monitor store helper (`STXR`/`STLXR`):
/// `extern "C" fn(ctx, addr, value, size) -> A64LoadRet { value: status (0=ok, 1=fail), ok }`
pub(crate) unsafe extern "C" fn rax_a64_store_excl(
    ctx: *mut AArch64Cpu,
    addr: u64,
    value: u64,
    size: u64,
) -> A64LoadRet {
    let cpu = unsafe { &mut *ctx };
    let sz = match size {
        1 | 2 | 4 | 8 => size as usize,
        _ => return A64LoadRet { value: 1, ok: 0 },
    };
    if (addr & (size - 1)) != 0 {
        return A64LoadRet { value: 1, ok: 0 };
    }
    if cpu.jit.multi_block_active && !cpu.jit_range_is_plain_ram(addr, sz, true) {
        return A64LoadRet { value: 1, ok: 0 };
    }
    if !cpu.jit_verify_log_write(addr, sz) {
        return A64LoadRet { value: 1, ok: 0 };
    }
    let Ok(pa) = cpu.translate_address(addr, true, false) else {
        return A64LoadRet { value: 1, ok: 0 };
    };
    let raw = value.to_le_bytes();
    match cpu.memory.write_exclusive(pa, &raw[..sz]) {
        Ok(true) => {
            cpu.jit_note_write(pa, sz);
            A64LoadRet { value: 0, ok: 1 }
        }
        Ok(false) => A64LoadRet { value: 1, ok: 1 },
        Err(_) => A64LoadRet { value: 1, ok: 0 },
    }
}

/// Exclusive-monitor clear helper (`CLREX`).
pub(crate) unsafe extern "C" fn rax_a64_clear_excl(ctx: *mut AArch64Cpu) {
    let cpu = unsafe { &mut *ctx };
    cpu.memory.clear_exclusive();
}
