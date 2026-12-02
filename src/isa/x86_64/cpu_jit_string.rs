//! Fault-precise, SMC-safe JIT runtime callback for `OpKind::X86String`
//! (`MOVS`, `STOS`, `LODS`, `SCAS`, `CMPS` with optional `REP`/`REPE`/`REPNE`).

use super::X86_64Vcpu;
use crate::isa::x86_64::flags;
use crate::smir::ir::ops::{X86RepMode, X86StringKind};
use crate::smir::ir::types::{MemWidth, OpWidth};
use crate::smir::lower::runtime::GuestRegs;
use crate::smir::lower::x86_64::decode_x86_string_tag;

const EFER_LME: u64 = 1 << 8;
const EFER_LMA: u64 = 1 << 10;
/// Upper bound on element iterations per single helper invocation so huge
/// guest counts never stall the host thread; larger counts deopt cleanly.
const MAX_STRING_ITERS_PER_CALL: u64 = 1 << 17;

/// Compute the contiguous `[range_start, range_start + range_len)` linear
/// span touched by `count` string elements (`count >= 1`) of `stride` bytes
/// starting at masked index `start_off` with optional segment base `seg_base`.
/// Returns `None` if address wrapping occurs or the span exceeds `usize`.
#[inline]
fn string_linear_span(
    seg_base: u64,
    start_off: u64,
    count: u64,
    stride: u64,
    forward: bool,
    address_width: OpWidth,
) -> Option<(u64, usize)> {
    let total_bytes = count.checked_mul(stride)?;
    let len = usize::try_from(total_bytes).ok()?;
    let last_step = count.checked_sub(1)?.checked_mul(stride)?;
    let off_start = if forward {
        if address_width == OpWidth::W16 && start_off.checked_add(total_bytes)? > (1u64 << 16) {
            return None;
        }
        if address_width == OpWidth::W32 && start_off.checked_add(total_bytes)? > (1u64 << 32) {
            return None;
        }
        start_off.checked_add(total_bytes.checked_sub(1)?)?;
        start_off
    } else {
        if address_width == OpWidth::W16 && start_off.checked_add(stride)? > (1u64 << 16) {
            return None;
        }
        if address_width == OpWidth::W32 && start_off.checked_add(stride)? > (1u64 << 32) {
            return None;
        }
        start_off.checked_sub(last_step)?
    };
    let linear_start = seg_base.checked_add(off_start)?;
    linear_start.checked_add(total_bytes.checked_sub(1)?)?;
    Some((linear_start, len))
}

#[inline]
fn is_canonical_48(addr: u64) -> bool {
    ((addr as i64) << 16 >> 16) as u64 == addr
}

#[inline]
fn range_is_canonical(vcpu: &X86_64Vcpu, addr: u64, len: usize) -> bool {
    if !vcpu.sregs.cs.l
        || vcpu.sregs.efer & (EFER_LME | EFER_LMA) != (EFER_LME | EFER_LMA)
        || len == 0
    {
        return true;
    }
    let Some(last) = u64::try_from(len - 1)
        .ok()
        .and_then(|off| addr.checked_add(off))
    else {
        return false;
    };
    is_canonical_48(addr) && is_canonical_48(last)
}

#[inline]
fn write_range_is_plain_non_code_ram(vcpu: &mut X86_64Vcpu, addr: u64, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    if !range_is_canonical(vcpu, addr, len) {
        return false;
    }
    let Some(last) = u64::try_from(len - 1)
        .ok()
        .and_then(|off| addr.checked_add(off))
    else {
        return false;
    };
    let mut page = addr & !0xFFF;
    let last_page = last & !0xFFF;
    loop {
        if vcpu.mmu.is_code_page(page) {
            return false;
        }
        if page == last_page {
            break;
        }
        page = page.wrapping_add(0x1000);
    }
    vcpu.mmu.write_range_is_plain_ram(addr, len, &vcpu.sregs)
}

#[inline]
fn string_read_elem(
    vcpu: &mut X86_64Vcpu,
    addr: u64,
    size: u8,
    trace_byte_read: bool,
) -> Option<u64> {
    if !range_is_canonical(vcpu, addr, usize::from(size))
        || !vcpu
            .mmu
            .read_range_is_plain_ram(addr, usize::from(size), &vcpu.sregs)
    {
        return None;
    }
    if size == 1 && !trace_byte_read {
        vcpu.mmu.read_u8(addr, &vcpu.sregs).ok().map(u64::from)
    } else {
        vcpu.read_mem(addr, size).ok()
    }
}

#[inline]
fn string_write_elem(vcpu: &mut X86_64Vcpu, addr: u64, val: u64, size: u8) -> bool {
    if !write_range_is_plain_non_code_ram(vcpu, addr, usize::from(size)) {
        return false;
    }
    let undo_old = if vcpu.jit_mem_log_active() {
        let saved_trace = vcpu.jit_mem_trace.take();
        let old = match size {
            1 => vcpu.mmu.read_u8(addr, &vcpu.sregs).map(u64::from),
            2 => vcpu.mmu.read_u16(addr, &vcpu.sregs).map(u64::from),
            4 => vcpu.mmu.read_u32(addr, &vcpu.sregs).map(u64::from),
            8 => vcpu.mmu.read_u64(addr, &vcpu.sregs),
            _ => unreachable!(),
        };
        vcpu.jit_mem_trace = saved_trace;
        match old {
            Ok(v) => Some((addr, size, v)),
            Err(_) => return false,
        }
    } else {
        None
    };
    if vcpu.write_mem(addr, val, size).is_err() {
        return false;
    }
    if let Some(entry) = undo_old {
        vcpu.push_jit_mem_log(entry);
    }
    true
}

/// Execute one `OpKind::X86String` instruction against plain non-code guest RAM.
///
/// Returns `1` on clean completion and `0` to deoptimize cleanly at the string
/// instruction's PC with zero register, flag, or guest-RAM mutation so the
/// direct interpreter delivers exact partial progress and architectural faults.
///
/// # Safety
///
/// `state` must point to the live [`GuestRegs`] for the owning [`X86_64Vcpu`],
/// and `state.ctx` must contain that vCPU's address.
pub(super) unsafe extern "C" fn rax_jit_string_op(state: *mut GuestRegs, tag: u64) -> u64 {
    // SAFETY: Caller emitted by `emit_x86_string_helper` passes the live
    // `GuestRegs` pointer whose `ctx` points to the owning `X86_64Vcpu`.
    let Some(state) = (unsafe { state.as_mut() }) else {
        return 0;
    };
    let Some((kind, rep, width, address_width, src_seg)) = decode_x86_string_tag(tag) else {
        return 0;
    };
    let Some(vcpu) = (unsafe { (state.ctx as *mut X86_64Vcpu).as_mut() }) else {
        return 0;
    };
    // Outside 64-bit mode, admit only flat protected 32-bit segments (base=0,
    // full 4 GiB limit, CS.D=1, SS.D=1, VM=0); non-flat/16-bit/VM86 deopt to
    // the direct engine for exact segment base/limit checks.
    if !vcpu.sregs.cs.l {
        let flat_mode32 = (vcpu.sregs.cr0 & 1) != 0
            && (state.rflags & flags::bits::VM) == 0
            && vcpu.sregs.cs.db
            && vcpu.sregs.ss.db
            && vcpu.sregs.ds.base == 0
            && vcpu.sregs.es.base == 0
            && vcpu.sregs.ds.limit == 0xFFFF_FFFF
            && vcpu.sregs.es.limit == 0xFFFF_FFFF
            && match src_seg {
                None => true,
                Some(0) => vcpu.sregs.fs.limit == 0xFFFF_FFFF,
                Some(1) => vcpu.sregs.gs.limit == 0xFFFF_FFFF,
                _ => false,
            };
        if !flat_mode32 || width == MemWidth::B8 || address_width == OpWidth::W64 {
            return 0;
        }
    }
    vcpu.sync_paging_controls_from_values(state.ac_flag != 0, state.pkru);

    let size = width.bytes() as u8;
    let stride = u64::from(size);
    let addr_mask = match address_width {
        OpWidth::W16 => u16::MAX as u64,
        OpWidth::W32 => u32::MAX as u64,
        OpWidth::W64 => u64::MAX,
        _ => return 0,
    };
    let write_addr_reg = |orig: u64, val: u64| -> u64 {
        match address_width {
            OpWidth::W16 => (orig & !0xFFFF) | (val & 0xFFFF),
            OpWidth::W32 => val & 0xFFFF_FFFF,
            OpWidth::W64 => val,
            _ => val,
        }
    };
    let val_mask = match width {
        MemWidth::B1 => 0xFFu64,
        MemWidth::B2 => 0xFFFFu64,
        MemWidth::B4 => 0xFFFF_FFFFu64,
        MemWidth::B8 => u64::MAX,
        _ => return 0,
    };

    let forward = (state.rflags & flags::bits::DF) == 0;
    let repeated = rep != X86RepMode::None;
    let src_seg_base = match src_seg {
        Some(0) => state.fs_base,
        Some(1) => state.gs_base,
        None => 0,
        _ => return 0,
    };

    let mut rax = state.gpr[0];
    let mut rcx = state.gpr[1];
    let mut rsi = state.gpr[6];
    let mut rdi = state.gpr[7];

    let mut remaining = if repeated { rcx & addr_mask } else { 1 };
    if repeated && remaining == 0 {
        state.gpr[1] = write_addr_reg(rcx, 0);
        if address_width == OpWidth::W32 {
            if kind == X86StringKind::Movs {
                state.gpr[6] = rsi & addr_mask;
            }
            if matches!(kind, X86StringKind::Movs | X86StringKind::Stos) {
                state.gpr[7] = rdi & addr_mask;
            }
        }
        return 1;
    }

    // For write operations (`MOVS`/`STOS`), pre-validate the entire contiguous
    // source and destination ranges as plain non-code RAM before mutating a
    // single byte so any fault, wrap, MMIO hit, or SMC store deopts atomically
    // at `op.guest_pc` with zero partial state mutation.
    if matches!(kind, X86StringKind::Movs | X86StringKind::Stos) {
        if remaining > MAX_STRING_ITERS_PER_CALL {
            return 0;
        }
        let Some((dst_start, dst_len)) = string_linear_span(
            0,
            rdi & addr_mask,
            remaining,
            stride,
            forward,
            address_width,
        ) else {
            return 0;
        };
        if !write_range_is_plain_non_code_ram(vcpu, dst_start, dst_len) {
            return 0;
        }
        if kind == X86StringKind::Movs {
            let Some((src_start, src_len)) = string_linear_span(
                src_seg_base,
                rsi & addr_mask,
                remaining,
                stride,
                forward,
                address_width,
            ) else {
                return 0;
            };
            if !range_is_canonical(vcpu, src_start, src_len)
                || !vcpu
                    .mmu
                    .read_range_is_plain_ram(src_start, src_len, &vcpu.sregs)
            {
                return 0;
            }
        }
    }

    let saved_trace_len = vcpu.jit_mem_trace.as_ref().map(Vec::len);

    let advance = |v: u64| -> u64 {
        let base = v & addr_mask;
        if forward {
            base.wrapping_add(stride) & addr_mask
        } else {
            base.wrapping_sub(stride) & addr_mask
        }
    };

    let mut comparison: Option<(u64, u64)> = None;
    let mut iters = 0u64;

    while remaining != 0 {
        if iters >= MAX_STRING_ITERS_PER_CALL {
            if let (Some(trace), Some(len)) = (vcpu.jit_mem_trace.as_mut(), saved_trace_len) {
                trace.truncate(len);
            }
            return 0;
        }
        iters += 1;

        let src_off = rsi & addr_mask;
        let dst_off = rdi & addr_mask;
        let src_addr = src_seg_base.wrapping_add(src_off);

        let step_ok = match kind {
            X86StringKind::Movs => {
                // Direct `movsb` uses `vcpu.read_mem` (tracing byte reads too).
                match string_read_elem(vcpu, src_addr, size, true) {
                    Some(val) => string_write_elem(vcpu, dst_off, val, size),
                    None => false,
                }
            }
            X86StringKind::Stos => string_write_elem(vcpu, dst_off, rax, size),
            X86StringKind::Lods => match string_read_elem(vcpu, src_addr, size, false) {
                Some(val) => {
                    rax = match width {
                        MemWidth::B1 => (rax & !0xFF) | (val & 0xFF),
                        MemWidth::B2 => (rax & !0xFFFF) | (val & 0xFFFF),
                        MemWidth::B4 => val & 0xFFFF_FFFF,
                        MemWidth::B8 => val,
                        _ => unreachable!(),
                    };
                    true
                }
                None => false,
            },
            X86StringKind::Scas => match string_read_elem(vcpu, dst_off, size, false) {
                Some(rhs) => {
                    let lhs = rax & val_mask;
                    comparison = Some((lhs, rhs & val_mask));
                    true
                }
                None => false,
            },
            X86StringKind::Cmps => match string_read_elem(vcpu, src_addr, size, false) {
                Some(lhs) => match string_read_elem(vcpu, dst_off, size, false) {
                    Some(rhs) => {
                        comparison = Some((lhs & val_mask, rhs & val_mask));
                        true
                    }
                    None => false,
                },
                None => false,
            },
        };

        if !step_ok {
            // Read-only operations (`LODS`/`SCAS`/`CMPS`) have modified no
            // guest RAM; roll back trace entries and deopt cleanly at the
            // instruction boundary so the direct interpreter delivers the fault
            // and exact architectural partial progress.
            if let (Some(trace), Some(len)) = (vcpu.jit_mem_trace.as_mut(), saved_trace_len) {
                trace.truncate(len);
            }
            return 0;
        }

        if matches!(
            kind,
            X86StringKind::Movs | X86StringKind::Lods | X86StringKind::Cmps
        ) {
            rsi = write_addr_reg(rsi, advance(src_off));
        }
        if matches!(
            kind,
            X86StringKind::Movs | X86StringKind::Stos | X86StringKind::Scas | X86StringKind::Cmps
        ) {
            rdi = write_addr_reg(rdi, advance(dst_off));
        }

        if repeated {
            remaining = remaining.wrapping_sub(1) & addr_mask;
            rcx = write_addr_reg(rcx, remaining);
        } else {
            remaining = 0;
        }

        if let Some((lhs, rhs)) = comparison
            && repeated
        {
            let equal = lhs == rhs;
            if (rep == X86RepMode::Repe && !equal) || (rep == X86RepMode::Repne && equal) {
                break;
            }
        }
    }

    state.gpr[0] = rax;
    state.gpr[1] = rcx;
    state.gpr[6] = rsi;
    state.gpr[7] = rdi;
    if let Some((lhs, rhs)) = comparison {
        flags::update_flags_sub(&mut state.rflags, lhs, rhs, lhs.wrapping_sub(rhs), size);
    }
    1
}
