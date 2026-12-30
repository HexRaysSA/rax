//! Fault-precise, SMC-safe JIT runtime callback for `OpKind::X86String`
//! (`MOVS`, `STOS`, `LODS`, `SCAS`, `CMPS` with optional `REP`/`REPE`/`REPNE`).

use super::inline_tables::InlineTables;
use crate::cpu::X86_64Vcpu;
use crate::flags;
use crate::memory::AccessType;
use crate::memory::elements::{Comparand, ComparedElements, ElementOrder};
use rax_core::width::{MemWidth, OpWidth};
use rax_smir::abi::x86_64::GuestRegs;
use rax_smir::ir::ops::{X86RepMode, X86StringKind};
use rax_smir_x86_64::lower::decode_x86_string_tag;

const EFER_LME: u64 = 1 << 8;
const EFER_LMA: u64 = 1 << 10;
const CR4_LA57: u64 = 1 << 12;
const PAGE_SIZE: u64 = 0x1000;
const PAGE_MASK: u64 = PAGE_SIZE - 1;

/// Per-chunk validation unit for `MOVS`/`STOS` (128K elements).
const STRING_CHUNK_ITERS: u64 = 1 << 17;
/// Maximum elements executed in one normal-mode `MOVS`/`STOS` call (4M elements;
/// larger counts commit partial architectural progress and yield cleanly).
const MAX_NORMAL_WRITE_STRING_ITERS: u64 = 1 << 22;
/// Maximum elements executed atomically under `RAX_JIT_VERIFY=1` undo logging.
const MAX_VERIFIED_STRING_ITERS: u64 = 1 << 19;
/// Maximum elements executed in one normal-mode read-only string call (`LODS`/`SCAS`/`CMPS`).
const MAX_NORMAL_READ_STRING_ITERS: u64 = 1 << 20;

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
    mask32: bool,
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
    let linear_start = if mask32 {
        seg_base.wrapping_add(off_start) & 0xFFFF_FFFF
    } else {
        seg_base.checked_add(off_start)?
    };
    if mask32 && linear_start.checked_add(total_bytes)? > (1u64 << 32) {
        return None;
    }
    linear_start.checked_add(total_bytes.checked_sub(1)?)?;
    Some((linear_start, len))
}

/// Number of elements from `offset` on that end before the index wraps at
/// `addr_mask`. Their linear addresses are consecutive within a page.
#[inline]
fn elements_before_wrap(offset: u64, order: ElementOrder, addr_mask: u64) -> u64 {
    let size = u64::from(order.size);
    let above = addr_mask - offset;
    if above < size - 1 {
        0
    } else if order.forward {
        above.saturating_add(1) / size
    } else {
        offset / size + 1
    }
}

#[inline]
fn is_canonical_for_cr4(addr: u64, cr4: u64) -> bool {
    let shift = if (cr4 & CR4_LA57) != 0 { 7 } else { 16 };
    ((addr as i64) << shift >> shift) as u64 == addr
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
    is_canonical_for_cr4(addr, vcpu.sregs.cr4) && is_canonical_for_cr4(last, vcpu.sregs.cr4)
}

#[inline]
fn forward_propagating_overlap(src: u64, dst: u64, bytes: u64) -> bool {
    let distance = dst.wrapping_sub(src);
    distance != 0 && distance < bytes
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

/// Whether the elements of a chunk go to plain RAM without code. The check makes
/// the pages dirty. It takes them in the order of the elements, because pages
/// behind an element that faults stay clean.
fn destination_is_plain_non_code_ram(
    vcpu: &mut X86_64Vcpu,
    start: u64,
    len: usize,
    forward: bool,
) -> bool {
    if forward {
        return write_range_is_plain_non_code_ram(vcpu, start, len);
    }
    let mut remaining = len as u64;
    while remaining > 0 {
        let last = start + (remaining - 1);
        let in_page = remaining.min((last & PAGE_MASK) + 1);
        remaining -= in_page;
        if !write_range_is_plain_non_code_ram(vcpu, start + remaining, in_page as usize) {
            return false;
        }
    }
    true
}

/// Validate a contiguous `MOVS`/`STOS` chunk of `count` elements as plain
/// non-code RAM before any write occurs, and enter it in the inline TLB. The
/// source comes first: an element that cannot be read is not written either.
fn validate_write_chunk(
    vcpu: &mut X86_64Vcpu,
    tables: InlineTables,
    kind: X86StringKind,
    src_seg_base: u64,
    dst_seg_base: u64,
    rsi_off: u64,
    rdi_off: u64,
    count: u64,
    stride: u64,
    forward: bool,
    address_width: OpWidth,
    mask32: bool,
) -> bool {
    let span = |segment_base, first_offset| {
        string_linear_span(
            segment_base,
            first_offset,
            count,
            stride,
            forward,
            address_width,
            mask32,
        )
    };
    let Some((dst_start, dst_len)) = span(dst_seg_base, rdi_off) else {
        return false;
    };
    let mut source = None;
    if kind == X86StringKind::Movs {
        let Some((src_start, src_len)) = span(src_seg_base, rsi_off) else {
            return false;
        };
        if !range_is_canonical(vcpu, src_start, src_len)
            || !vcpu
                .mmu
                .read_range_is_plain_ram(src_start, src_len, &vcpu.sregs)
        {
            return false;
        }
        source = Some((src_start, src_len));
    }
    if !destination_is_plain_non_code_ram(vcpu, dst_start, dst_len, forward) {
        return false;
    }
    if let Some((src_start, src_len)) = source {
        tables.fill(vcpu, src_start, src_len, AccessType::Read);
    }
    tables.fill(vcpu, dst_start, dst_len, AccessType::Write);
    true
}

/// Execute a pre-validated forward `STOS` chunk page-by-page using bulk
/// `write_phys`. Caller guarantees plain non-code RAM and no log/trace/record.
fn exec_bulk_stos_chunk(
    vcpu: &mut X86_64Vcpu,
    dst_seg_base: u64,
    rax: u64,
    rdi: &mut u64,
    count: u64,
    size: u8,
    addr_mask: u64,
    write_addr_reg: impl Fn(u64, u64) -> u64,
) -> bool {
    let stride = u64::from(size);
    let value_bytes = rax.to_le_bytes();
    // Every element size divides the eight bytes that repeat here.
    let pattern: [u8; 8] = std::array::from_fn(|index| value_bytes[index % usize::from(size)]);
    let longest = count.saturating_mul(stride).min(PAGE_SIZE) as usize;
    let mut buf = [0u8; PAGE_SIZE as usize];
    for word in buf[..longest.next_multiple_of(8)].chunks_exact_mut(8) {
        word.copy_from_slice(&pattern);
    }

    let mut left = count;
    while left > 0 {
        let dst_off_reg = *rdi & addr_mask;
        let dst = vcpu.segment_linear(dst_seg_base, dst_off_reg);
        let dst_off = dst & PAGE_MASK;
        if dst_off + stride > PAGE_SIZE {
            // Single element straddling a page boundary.
            if vcpu.write_mem(dst, rax, size).is_err() {
                return false;
            }
            *rdi = write_addr_reg(*rdi, dst_off_reg.wrapping_add(stride) & addr_mask);
            left -= 1;
            continue;
        }
        let elems = left.min((PAGE_SIZE - dst_off) / stride);
        let bytes = (elems * stride) as usize;
        let Ok(dst_paddr) = vcpu.mmu.translate(dst, AccessType::Write, &vcpu.sregs) else {
            return false;
        };
        if vcpu.mmu.write_phys(dst_paddr, &buf[..bytes]).is_err() {
            return false;
        }
        *rdi = write_addr_reg(*rdi, dst_off_reg.wrapping_add(bytes as u64) & addr_mask);
        left -= elems;
    }
    true
}

/// Copy at most a page of RAM, with all loads in front of the stores.
#[inline(never)]
fn copy_through_buffer(vcpu: &mut X86_64Vcpu, source: u64, destination: u64, bytes: usize) -> bool {
    let mut buffer = [0; PAGE_SIZE as usize];
    let buffer = &mut buffer[..bytes];
    vcpu.mmu.read_phys(source, buffer).is_ok() && vcpu.mmu.write_phys(destination, buffer).is_ok()
}

/// Execute a pre-validated forward `MOVS` chunk page-by-page using bulk copies
/// whenever source and destination do not exhibit forward-propagating overlap.
fn exec_bulk_movs_chunk(
    vcpu: &mut X86_64Vcpu,
    src_seg_base: u64,
    dst_seg_base: u64,
    rsi: &mut u64,
    rdi: &mut u64,
    count: u64,
    size: u8,
    addr_mask: u64,
    write_addr_reg: impl Fn(u64, u64) -> u64,
) -> bool {
    let stride = u64::from(size);
    let mut left = count;
    while left > 0 {
        let src_off_reg = *rsi & addr_mask;
        let dst_off_reg = *rdi & addr_mask;
        let src = vcpu.segment_linear(src_seg_base, src_off_reg);
        let dst = vcpu.segment_linear(dst_seg_base, dst_off_reg);
        let src_page_off = src & PAGE_MASK;
        let dst_page_off = dst & PAGE_MASK;

        if src_page_off + stride > PAGE_SIZE || dst_page_off + stride > PAGE_SIZE {
            let Ok(val) = vcpu.read_mem(src, size) else {
                return false;
            };
            if vcpu.write_mem(dst, val, size).is_err() {
                return false;
            }
            *rsi = write_addr_reg(*rsi, src_off_reg.wrapping_add(stride) & addr_mask);
            *rdi = write_addr_reg(*rdi, dst_off_reg.wrapping_add(stride) & addr_mask);
            left -= 1;
            continue;
        }

        let src_room = (PAGE_SIZE - src_page_off) / stride;
        let dst_room = (PAGE_SIZE - dst_page_off) / stride;
        let elems = left.min(src_room).min(dst_room);
        let bytes = (elems * stride) as usize;

        let Ok(src_paddr) = vcpu.mmu.translate(src, AccessType::Read, &vcpu.sregs) else {
            return false;
        };
        let Ok(dst_paddr) = vcpu.mmu.translate(dst, AccessType::Write, &vcpu.sregs) else {
            return false;
        };

        if forward_propagating_overlap(src, dst, bytes as u64)
            || forward_propagating_overlap(src_paddr, dst_paddr, bytes as u64)
        {
            // Element-by-element to preserve architectural forward-propagating overlap.
            let Ok(val) = vcpu.read_mem(src, size) else {
                return false;
            };
            if vcpu.write_mem(dst, val, size).is_err() {
                return false;
            }
            *rsi = write_addr_reg(*rsi, src_off_reg.wrapping_add(stride) & addr_mask);
            *rdi = write_addr_reg(*rdi, dst_off_reg.wrapping_add(stride) & addr_mask);
            left -= 1;
            continue;
        }

        if !vcpu.mmu.copy_ram(src_paddr, dst_paddr, bytes)
            && !copy_through_buffer(vcpu, src_paddr, dst_paddr, bytes)
        {
            return false;
        }
        *rsi = write_addr_reg(*rsi, src_off_reg.wrapping_add(bytes as u64) & addr_mask);
        *rdi = write_addr_reg(*rdi, dst_off_reg.wrapping_add(bytes as u64) & addr_mask);
        left -= elems;
    }
    true
}

/// Execute one `OpKind::X86String` instruction against plain non-code guest RAM.
///
/// Returns `1` on clean completion and `0` to deoptimize cleanly at the string
/// instruction's PC. Under `RAX_JIT_VERIFY=1` undo logging, a `0` return leaves
/// zero register, flag, or RAM mutation; in normal mode, bounded chunked
/// `MOVS`/`STOS` commits architectural partial progress (`RCX`/`RSI`/`RDI`) for
/// completed chunks before yielding or handing off a subsequent fault/SMC chunk.
///
/// # Safety
///
/// `state` must point to the live [`GuestRegs`] for the owning [`X86_64Vcpu`],
/// and `state.ctx` must contain that vCPU's address.
pub(in crate::cpu::jit) unsafe extern "C" fn rax_jit_string_op(
    state: *mut GuestRegs,
    tag: u64,
) -> u64 {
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
    // 64-bit widths exist in 64-bit mode only.
    if !vcpu.sregs.cs.l && (width == MemWidth::B8 || address_width == OpWidth::W64) {
        return 0;
    }
    vcpu.sync_paging_controls_from_values(state.ac_flag != 0, state.pkru);
    let tables = InlineTables::of(state);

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
    let mask32 = !vcpu.sregs.cs.l;
    let src_seg_base = if vcpu.sregs.cs.l {
        match src_seg {
            Some(0) => state.fs_base,
            Some(1) => state.gs_base,
            None => 0,
            _ => return 0,
        }
    } else {
        match src_seg {
            None | Some(5) => state.ds_base,
            Some(0) => state.fs_base,
            Some(1) => state.gs_base,
            Some(2) => state.es_base,
            Some(3) => state.cs_base,
            Some(4) => state.ss_base,
            _ => return 0,
        }
    };
    let dst_seg_base = if vcpu.sregs.cs.l { 0 } else { state.es_base };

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

    let verifying = vcpu.jit_mem_log_active() || vcpu.jit_mem_trace.is_some();
    let advance = |v: u64| -> u64 {
        let base = v & addr_mask;
        if forward {
            base.wrapping_add(stride) & addr_mask
        } else {
            base.wrapping_sub(stride) & addr_mask
        }
    };

    // Fast chunked path for write string operations (`MOVS` / `STOS`):
    // - In normal mode (`!verifying`), process up to `MAX_NORMAL_WRITE_STRING_ITERS`
    //   elements in `STRING_CHUNK_ITERS`-sized validated chunks, using page-bulk
    //   `read_phys`/`write_phys` when `forward && !observes_accesses()`. Partial progress
    //   for fully completed chunks commits cleanly on cap or mid-transfer fault.
    // - Under `RAX_JIT_VERIFY=1` (`verifying`), pre-validate the entire transfer
    //   atomically up to `MAX_VERIFIED_STRING_ITERS` so any fault/deopt leaves
    //   zero mutation and matches interpreter replay bit-for-bit.
    if matches!(kind, X86StringKind::Movs | X86StringKind::Stos) {
        if !verifying {
            let bulk_allowed = forward && !vcpu.mmu.observes_accesses();
            let mut total_done = 0u64;
            while remaining > 0 {
                if total_done >= MAX_NORMAL_WRITE_STRING_ITERS {
                    // Commit completed chunks and yield cleanly to run_loop.
                    if repeated {
                        state.gpr[1] = rcx;
                    }
                    if kind == X86StringKind::Movs {
                        state.gpr[6] = rsi;
                    }
                    state.gpr[7] = rdi;
                    return 0;
                }
                let budget_left = MAX_NORMAL_WRITE_STRING_ITERS - total_done;
                let chunk = remaining.min(STRING_CHUNK_ITERS).min(budget_left);
                if !validate_write_chunk(
                    vcpu,
                    tables,
                    kind,
                    src_seg_base,
                    dst_seg_base,
                    rsi & addr_mask,
                    rdi & addr_mask,
                    chunk,
                    stride,
                    forward,
                    address_width,
                    mask32,
                ) {
                    // Commit any previously completed chunks; deopt cleanly at
                    // the faulting/SMC/MMIO chunk so direct handles it exactly.
                    if total_done > 0 {
                        if repeated {
                            state.gpr[1] = rcx;
                        }
                        if kind == X86StringKind::Movs {
                            state.gpr[6] = rsi;
                        }
                        state.gpr[7] = rdi;
                    }
                    return 0;
                }
                if bulk_allowed {
                    let ok = match kind {
                        X86StringKind::Stos => exec_bulk_stos_chunk(
                            vcpu,
                            dst_seg_base,
                            rax,
                            &mut rdi,
                            chunk,
                            size,
                            addr_mask,
                            write_addr_reg,
                        ),
                        X86StringKind::Movs => exec_bulk_movs_chunk(
                            vcpu,
                            src_seg_base,
                            dst_seg_base,
                            &mut rsi,
                            &mut rdi,
                            chunk,
                            size,
                            addr_mask,
                            write_addr_reg,
                        ),
                        _ => unreachable!(),
                    };
                    if !ok {
                        if total_done > 0 {
                            if repeated {
                                state.gpr[1] = rcx;
                            }
                            if kind == X86StringKind::Movs {
                                state.gpr[6] = rsi;
                            }
                            state.gpr[7] = rdi;
                        }
                        return 0;
                    }
                    if repeated {
                        remaining = remaining.wrapping_sub(chunk) & addr_mask;
                        rcx = write_addr_reg(rcx, remaining);
                    } else {
                        remaining = 0;
                    }
                } else {
                    for _ in 0..chunk {
                        let src_off = rsi & addr_mask;
                        let dst_off = rdi & addr_mask;
                        let src_addr = vcpu.segment_linear(src_seg_base, src_off);
                        let dst_addr = vcpu.segment_linear(dst_seg_base, dst_off);
                        let step_ok = match kind {
                            X86StringKind::Movs => match vcpu.read_mem(src_addr, size) {
                                Ok(val) => vcpu.write_mem(dst_addr, val, size).is_ok(),
                                Err(_) => false,
                            },
                            X86StringKind::Stos => vcpu.write_mem(dst_addr, rax, size).is_ok(),
                            _ => unreachable!(),
                        };
                        if !step_ok {
                            return 0;
                        }
                        if kind == X86StringKind::Movs {
                            rsi = write_addr_reg(rsi, advance(src_off));
                        }
                        rdi = write_addr_reg(rdi, advance(dst_off));
                        if repeated {
                            remaining = remaining.wrapping_sub(1) & addr_mask;
                            rcx = write_addr_reg(rcx, remaining);
                        } else {
                            remaining = 0;
                        }
                    }
                }
                total_done += chunk;
            }
            if repeated {
                state.gpr[1] = rcx;
            }
            if kind == X86StringKind::Movs {
                state.gpr[6] = rsi;
            }
            state.gpr[7] = rdi;
            return 1;
        }

        // Verified mode (`RAX_JIT_VERIFY=1`): atomic pre-validation with full
        // per-element undo logging and access tracing.
        if remaining > MAX_VERIFIED_STRING_ITERS {
            return 0;
        }
        if !validate_write_chunk(
            vcpu,
            tables,
            kind,
            src_seg_base,
            dst_seg_base,
            rsi & addr_mask,
            rdi & addr_mask,
            remaining,
            stride,
            forward,
            address_width,
            mask32,
        ) {
            return 0;
        }
    }

    let saved_trace_len = vcpu.jit_mem_trace.as_ref().map(Vec::len);
    let max_iters = if verifying {
        MAX_VERIFIED_STRING_ITERS
    } else {
        MAX_NORMAL_READ_STRING_ITERS
    };

    let mut comparison: Option<(u64, u64)> = None;
    let mut iters = 0u64;
    let first_source = vcpu.segment_linear(src_seg_base, rsi & addr_mask);
    let first_destination = vcpu.segment_linear(dst_seg_base, rdi & addr_mask);

    while remaining != 0 {
        if iters >= max_iters {
            if let (Some(trace), Some(len)) = (vcpu.jit_mem_trace.as_mut(), saved_trace_len) {
                trace.truncate(len);
            }
            return 0;
        }

        let src_off = rsi & addr_mask;
        let dst_off = rdi & addr_mask;
        let src_addr = vcpu.segment_linear(src_seg_base, src_off);
        let dst_addr = vcpu.segment_linear(dst_seg_base, dst_off);

        let compares = matches!(kind, X86StringKind::Scas | X86StringKind::Cmps);
        if repeated && compares && !verifying {
            let compares_memory = kind == X86StringKind::Cmps;
            let order = ElementOrder { size, forward };
            let mut limit = remaining
                .min(max_iters - iters)
                .min(elements_before_wrap(dst_off, order, addr_mask));
            let comparand = if compares_memory {
                limit = limit.min(elements_before_wrap(src_off, order, addr_mask));
                Comparand::Memory(src_addr)
            } else {
                Comparand::Value(rax & val_mask)
            };
            let until_equal = rep == X86RepMode::Repne;
            let is_canonical = range_is_canonical(vcpu, dst_addr, 1)
                && (!compares_memory || range_is_canonical(vcpu, src_addr, 1));
            let compared = if is_canonical {
                vcpu.mmu.compare_elements(
                    comparand,
                    dst_addr,
                    order,
                    limit,
                    until_equal,
                    &vcpu.sregs,
                )
            } else {
                None
            };
            if let Some(ComparedElements { count, last }) = compared {
                let distance = count * stride;
                let behind = |offset: u64| {
                    let next = if forward {
                        offset.wrapping_add(distance)
                    } else {
                        offset.wrapping_sub(distance)
                    };
                    next & addr_mask
                };
                if compares_memory {
                    rsi = write_addr_reg(rsi, behind(src_off));
                }
                rdi = write_addr_reg(rdi, behind(dst_off));
                iters += count;
                remaining -= count;
                rcx = write_addr_reg(rcx, remaining);
                comparison = Some(last);
                if (last.0 == last.1) == until_equal {
                    break;
                }
                continue;
            }
        }
        iters += 1;

        let step_ok = match kind {
            X86StringKind::Movs => {
                // Direct `movsb` uses `vcpu.read_mem` (tracing byte reads too).
                match string_read_elem(vcpu, src_addr, size, true) {
                    Some(val) => string_write_elem(vcpu, dst_addr, val, size),
                    None => false,
                }
            }
            X86StringKind::Stos => string_write_elem(vcpu, dst_addr, rax, size),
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
            X86StringKind::Scas => match string_read_elem(vcpu, dst_addr, size, false) {
                Some(rhs) => {
                    let lhs = rax & val_mask;
                    comparison = Some((lhs, rhs & val_mask));
                    true
                }
                None => false,
            },
            X86StringKind::Cmps => match string_read_elem(vcpu, src_addr, size, false) {
                Some(lhs) => match string_read_elem(vcpu, dst_addr, size, false) {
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

    if matches!(kind, X86StringKind::Lods | X86StringKind::Cmps) {
        tables.fill(vcpu, first_source, usize::from(size), AccessType::Read);
    }
    if matches!(kind, X86StringKind::Scas | X86StringKind::Cmps) {
        tables.fill(vcpu, first_destination, usize::from(size), AccessType::Read);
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
