//! Unified runtime callbacks for multi-block AArch64 guest JIT regions:
//! - Fault-atomic pair memory helpers (`rax_a64_pair_load`, `rax_a64_pair_store`)
//! - Exclusive-monitor memory helpers (`rax_a64_load_excl`, `rax_a64_store_excl`,
//!   `rax_a64_clear_excl`)
//! - Plain-RAM / SMC preflight guards and verify-mode memory undo logging.

use super::*;
use rax_smir::abi::aarch64::A64LoadRet;

impl AArch64Cpu {
    /// Return true iff an access to `[addr, addr + size - 1]` succeeds and only
    /// reaches ordinary RAM (never MMIO, never a Device memory type, never a
    /// compiled code page on write) without mutating guest state or raising an
    /// exception. A memory with devices also has to have a host pointer for
    /// every page.
    pub(crate) fn jit_range_is_plain_ram(&self, addr: u64, size: usize, is_write: bool) -> bool {
        self.jit_range_has_pages(addr, size, is_write, is_write)
    }

    /// As [`Self::jit_range_is_plain_ram`] for a store-exclusive. The memory
    /// system executes it, so a host pointer that only admits loads suffices. A
    /// page has no other one while it contains the reservation.
    fn jit_exclusive_store_is_plain_ram(&self, addr: u64, size: usize) -> bool {
        self.jit_range_has_pages(addr, size, true, false)
    }

    /// `stores_directly`: native code writes through the host pointer.
    fn jit_range_has_pages(
        &self,
        addr: u64,
        size: usize,
        is_write: bool,
        stores_directly: bool,
    ) -> bool {
        if size == 0 || self.tlb_admits_access(addr, size, is_write) {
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
            let (first, last) = (eff_start.max(page), eff_last.min(page | 0xfff));
            let bytes = (last - first + 1) as usize;
            let admitted = self
                .memory
                .jit_admits_access(pa_page | first & 0xfff, bytes, is_write)
                .unwrap_or_else(|| {
                    let host = self.memory.jit_ram_page_host_ptr(pa_page, stores_directly);
                    host.is_some()
                });
            if !admitted {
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

/// Fault-atomic pair load helper (`LDP`):
/// `extern "C" fn(ctx, addr, size, out1, out2) -> ok`
///
/// Pre-validates both halves as plain RAM before reading so MMIO is never
/// speculatively touched and a second-half fault leaves `*out1`/`*out2` intact.
///
/// # Safety
/// `ctx` must be the live `*mut AArch64Cpu` the JIT installed for this run, and
/// `out1` and `out2` must be aligned and writable.
pub(crate) unsafe extern "C" fn rax_a64_pair_load(
    ctx: *mut AArch64Cpu,
    addr: u64,
    size: u64,
    out1: *mut u64,
    out2: *mut u64,
) -> u64 {
    // SAFETY: the native entry gave up its own access to the CPU until native
    // code returns, and native code waits for this call.
    let cpu = unsafe { &mut *ctx };
    cpu.jit.lose_host_monitor();
    let sz = match size {
        4 | 8 => size as usize,
        _ => return 0,
    };
    let Some(addr2) = addr.checked_add(size) else {
        return 0;
    };
    let mut bytes = [0; 16];
    if cpu.jit_load_across_pages(addr, &mut bytes[..2 * sz]) {
        let values = u128::from_le_bytes(bytes);
        let unused = 64 - 8 * sz as u32;
        // SAFETY: the native code passes the addresses of two slots of its frame.
        unsafe {
            *out1 = (values as u64) << unused >> unused;
            *out2 = (values >> (8 * sz)) as u64;
        }
        return 1;
    }
    cpu.jit_cache_missed_pages(addr, 2 * sz, false);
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
    // SAFETY: as above.
    unsafe {
        *out1 = v1;
        *out2 = v2;
    }
    1
}

/// Fault-atomic pair store helper (`STP`):
/// `extern "C" fn(ctx, addr, val1, val2, size) -> ok`
///
/// Pre-validates BOTH halves (translation, write permissions, non-MMIO,
/// non-SMC code page) BEFORE writing either half so a second-half fault can
/// never leave a partial write behind.
///
/// # Safety
/// `ctx` must be the live `*mut AArch64Cpu` the JIT installed for this run.
pub(crate) unsafe extern "C" fn rax_a64_pair_store(
    ctx: *mut AArch64Cpu,
    addr: u64,
    val1: u64,
    val2: u64,
    size: u64,
) -> u64 {
    // SAFETY: as in `rax_a64_pair_load`.
    let cpu = unsafe { &mut *ctx };
    cpu.jit.lose_host_monitor();
    let sz = match size {
        4 | 8 => size as usize,
        _ => return 0,
    };
    let Some(addr2) = addr.checked_add(size) else {
        return 0;
    };
    let low = val1 << (64 - 8 * size) >> (64 - 8 * size);
    let bytes = (u128::from(low) | u128::from(val2) << (8 * size)).to_le_bytes();
    if cpu.jit_store_across_pages(addr, &bytes[..2 * sz]) {
        return 1;
    }
    cpu.jit_cache_missed_pages(addr, 2 * sz, true);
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
    u64::from(res.is_ok())
}

/// Exclusive-monitor load helper (`LDXR`/`LDAXR`):
/// `extern "C" fn(ctx, addr, size) -> A64LoadRet { value, ok }`
///
/// # Safety
/// `ctx` must be the live `*mut AArch64Cpu` the JIT installed for this run.
pub(crate) unsafe extern "C" fn rax_a64_load_excl(
    ctx: *mut AArch64Cpu,
    addr: u64,
    size: u64,
) -> A64LoadRet {
    // SAFETY: as in `rax_a64_pair_load`.
    let cpu = unsafe { &mut *ctx };
    cpu.jit.lose_host_monitor();
    let sz = match size {
        1 | 2 | 4 | 8 => size as usize,
        _ => return A64LoadRet { value: 0, ok: 0 },
    };
    if (addr & (size - 1)) != 0 {
        return A64LoadRet { value: 0, ok: 0 };
    }
    let known = cpu.observed_address(addr, sz);
    let admitted = known.is_some() || cpu.jit_range_is_plain_ram(addr, sz, false);
    if cpu.jit.multi_block_active && !admitted {
        return A64LoadRet { value: 0, ok: 0 };
    }
    let Some(pa) = known.or_else(|| cpu.translate_address(addr, false, false).ok()) else {
        return A64LoadRet { value: 0, ok: 0 };
    };
    // The interpreter waits for the other CPUs, after which this region may be
    // stale.
    let Ok(Some(bytes)) = cpu.read_observed_exclusive(pa, sz) else {
        return A64LoadRet { value: 0, ok: 0 };
    };
    if bytes.len() != sz {
        return A64LoadRet { value: 0, ok: 0 };
    }
    cpu.jit_drop_revoked_stores();
    let eff_va = cpu.effective_data_address(addr, cpu.current_el);
    cpu.jit.fast_tlb.invalidate_write_page(eff_va);
    cpu.jit.note_memory_monitor();
    cpu.jit.verify_earlier_reservation = false;
    if cpu.jit.verify_mem_undo.is_none() {
        cpu.populate_jit_fast_tlb(addr, false);
        if cpu.observes_stores(pa & !0xfff) {
            cpu.populate_jit_fast_tlb(addr, true);
        }
    }
    cpu.jit_count(|stats| stats.exclusives += 1);
    let mut val = 0u64;
    for (i, &b) in bytes.iter().enumerate() {
        val |= u64::from(b) << (i * 8);
    }
    A64LoadRet { value: val, ok: 1 }
}

/// Exclusive-monitor store helper (`STXR`/`STLXR`):
/// `extern "C" fn(ctx, addr, value, size) -> A64LoadRet { value: status (0=ok, 1=fail), ok }`
///
/// # Safety
/// `ctx` must be the live `*mut AArch64Cpu` the JIT installed for this run.
pub(crate) unsafe extern "C" fn rax_a64_store_excl(
    ctx: *mut AArch64Cpu,
    addr: u64,
    value: u64,
    size: u64,
) -> A64LoadRet {
    // SAFETY: as in `rax_a64_pair_load`.
    let cpu = unsafe { &mut *ctx };
    cpu.jit.lose_host_monitor();
    let sz = match size {
        1 | 2 | 4 | 8 => size as usize,
        _ => return A64LoadRet { value: 1, ok: 0 },
    };
    if (addr & (size - 1)) != 0 {
        return A64LoadRet { value: 1, ok: 0 };
    }
    let known = cpu.observed_address(addr, sz);
    let admitted = known.is_some() || cpu.jit_exclusive_store_is_plain_ram(addr, sz);
    if cpu.jit.multi_block_active && !admitted {
        return A64LoadRet { value: 1, ok: 0 };
    }
    if !cpu.jit_verify_log_write(addr, sz) {
        return A64LoadRet { value: 1, ok: 0 };
    }
    let Some(pa) = known.or_else(|| cpu.translate_address(addr, true, false).ok()) else {
        return A64LoadRet { value: 1, ok: 0 };
    };
    if cpu.jit.verify_earlier_reservation {
        cpu.jit.verify_fallback_dirty = true;
    }
    let raw = value.to_le_bytes();
    cpu.jit_hand_off_monitor(addr, pa, sz);
    let written = cpu.memory.write_exclusive(pa, &raw[..sz]);
    if let Ok(succeeded) = written {
        cpu.jit.note_store_exclusive(succeeded);
    }
    match written {
        Ok(true) => {
            cpu.jit_note_write(pa, sz);
            // The monitor is clear again, so later stores need not reach it.
            if cpu.jit.verify_mem_undo.is_none() {
                cpu.populate_jit_fast_tlb(addr, true);
            }
            A64LoadRet { value: 0, ok: 1 }
        }
        Ok(false) => A64LoadRet { value: 1, ok: 1 },
        Err(_) => A64LoadRet { value: 1, ok: 0 },
    }
}

/// Exclusive-monitor clear helper (`CLREX`).
///
/// # Safety
/// `ctx` must be the live `*mut AArch64Cpu` the JIT installed for this run.
pub(crate) unsafe extern "C" fn rax_a64_clear_excl(ctx: *mut AArch64Cpu) {
    // SAFETY: as in `rax_a64_pair_load`.
    let cpu = unsafe { &mut *ctx };
    cpu.memory.clear_exclusive();
    cpu.jit.note_clear_monitor();
}
