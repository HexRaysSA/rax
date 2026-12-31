//! String I/O instructions: INSB, INSW, OUTSB, OUTSW.

use rax_contracts::VcpuExit;
use rax_core::error::Result;

use super::port::ax_eax_size;
use crate::cpu::{InsnContext, X86_64Vcpu};
use crate::flags;

/// Operands of INS and OUTS.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StringPort {
    /// Size of an element in bytes.
    size: u8,
    repeats: bool,
    /// Size of the address and of the count in bytes.
    address_size: u8,
    /// Segment of the source of OUTS.
    segment_override: Option<u8>,
}

impl StringPort {
    /// The operands of the instruction in `ctx` with elements of `size` bytes.
    pub(crate) fn new(vcpu: &X86_64Vcpu, ctx: &InsnContext, size: u8) -> Self {
        Self {
            size,
            repeats: ctx.rep_prefix.is_some(),
            address_size: addr_size_bytes(vcpu, ctx),
            segment_override: ctx.segment_override,
        }
    }
}

/// INSB (0x6C) - Input byte from port DX into ES:[RDI]
pub fn insb(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let operands = StringPort::new(vcpu, ctx, 1);
    string_input(vcpu, operands, ctx.cursor as u64)
}

/// INSW/INSD (0x6D) - Input word/dword from port DX into ES:[RDI]
pub fn insw(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let operands = StringPort::new(vcpu, ctx, ax_eax_size(ctx.op_size));
    string_input(vcpu, operands, ctx.cursor as u64)
}

/// One element or block of INS. `length` is that of the instruction.
pub(crate) fn string_input(
    vcpu: &mut X86_64Vcpu,
    operands: StringPort,
    length: u64,
) -> Result<Option<VcpuExit>> {
    let StringPort {
        size,
        repeats: rep,
        address_size: addr_size,
        ..
    } = operands;
    let port = vcpu.regs.rdx as u16;
    let df = (vcpu.regs.rflags & flags::bits::DF) != 0;

    if rep && rep_count(vcpu, addr_size) == 0 {
        normalize_zero_rep_count(vcpu, addr_size);
        vcpu.regs.rip += length;
        return Ok(None);
    }

    vcpu.check_io_permission(port, size)?;

    let di = di_addr(vcpu, addr_size);
    let addr = vcpu.segment_linear(vcpu.get_segment_base(Some(0x26)), di);

    // Batch forward REP INSW/INSD on IDE data FIFO ports (0x1F0/0x170) within
    // a single 4 KiB page and without wrapping DI or crossing ES.limit so large
    // PIO disk/CD reads (e.g. BIOS INT 13h loading boot.wim) do not exit once
    // per 2-byte word.
    let batch_count: u32 = if rep && !df && matches!(port, 0x1F0 | 0x170) && matches!(size, 2 | 4) {
        let remaining = rep_count(vcpu, addr_size).min(1024);
        let page_rem = 0x1000u64 - (addr & 0xFFF);
        let max_bytes_di = match addr_size {
            2 => 0x1_0000u64 - di,
            4 => 0x1_0000_0000u64 - di,
            _ => u64::MAX - di,
        };
        let max_bytes_seg = if vcpu.sregs.cs.l {
            u64::MAX
        } else {
            let limit_end = u64::from(vcpu.sregs.es.limit).saturating_add(1);
            limit_end.saturating_sub(di)
        };
        let safe_bytes = page_rem.min(max_bytes_di).min(max_bytes_seg);
        let by_bounds = safe_bytes / u64::from(size);
        remaining.min(by_bounds).max(1) as u32
    } else {
        1
    };

    if batch_count > 1 {
        let total_bytes = (batch_count as usize) * usize::from(size);
        vcpu.mmu
            .preflight_operand_write(addr, total_bytes, &vcpu.sregs)?;
        vcpu.set_io_pending_block(port, size, addr, batch_count);
        advance_di_forward(vcpu, addr_size, u64::from(batch_count) * u64::from(size));
        let remaining = sub_rep_count(vcpu, addr_size, u64::from(batch_count));
        if remaining == 0 {
            vcpu.regs.rip += length;
        }
        return Ok(Some(VcpuExit::IoInString {
            port,
            size,
            count: batch_count,
        }));
    }

    // Intel SDM Vol. 2, INS: check the entire destination before issuing the
    // port read so a write fault leaves the current element restartable.
    vcpu.mmu
        .preflight_operand_write(addr, usize::from(size), &vcpu.sregs)?;

    // Issue one port read per element. The VMM completes the store before
    // the next element runs. RIP stays at this instruction while REP has
    // elements left.
    vcpu.set_io_pending_mem(port, size, addr);
    update_di(vcpu, addr_size, size, df);

    if rep {
        let remaining = dec_rep_count(vcpu, addr_size);
        if remaining == 0 {
            vcpu.regs.rip += length;
        }
    } else {
        vcpu.regs.rip += length;
    }

    Ok(Some(VcpuExit::IoIn { port, size }))
}

fn addr_size_bytes(vcpu: &X86_64Vcpu, ctx: &InsnContext) -> u8 {
    if vcpu.sregs.cs.l {
        if ctx.address_size_override { 4 } else { 8 }
    } else {
        let default_16bit = !vcpu.sregs.cs.db;
        let is_16bit = default_16bit ^ ctx.address_size_override;
        if is_16bit { 2 } else { 4 }
    }
}

fn di_addr(vcpu: &X86_64Vcpu, addr_size: u8) -> u64 {
    match addr_size {
        2 => vcpu.regs.rdi & 0xFFFF,
        4 => vcpu.regs.rdi & 0xFFFF_FFFF,
        _ => vcpu.regs.rdi,
    }
}

fn update_di(vcpu: &mut X86_64Vcpu, addr_size: u8, size: u8, df: bool) {
    match addr_size {
        2 => {
            let di = vcpu.regs.rdi as u16;
            let delta = size as u16;
            let di = if df {
                di.wrapping_sub(delta)
            } else {
                di.wrapping_add(delta)
            };
            vcpu.regs.rdi = (vcpu.regs.rdi & !0xFFFF) | di as u64;
        }
        4 => {
            let edi = vcpu.regs.rdi as u32;
            let delta = size as u32;
            let edi = if df {
                edi.wrapping_sub(delta)
            } else {
                edi.wrapping_add(delta)
            };
            vcpu.regs.rdi = edi as u64;
        }
        _ => {
            let delta = size as u64;
            if df {
                vcpu.regs.rdi = vcpu.regs.rdi.wrapping_sub(delta);
            } else {
                vcpu.regs.rdi = vcpu.regs.rdi.wrapping_add(delta);
            }
        }
    }
}

fn rep_count(vcpu: &X86_64Vcpu, addr_size: u8) -> u64 {
    match addr_size {
        2 => vcpu.regs.rcx & 0xFFFF,
        4 => vcpu.regs.rcx & 0xFFFF_FFFF,
        _ => vcpu.regs.rcx,
    }
}

fn advance_di_forward(vcpu: &mut X86_64Vcpu, addr_size: u8, delta: u64) {
    match addr_size {
        2 => {
            let di = (vcpu.regs.rdi as u16).wrapping_add(delta as u16);
            vcpu.regs.rdi = (vcpu.regs.rdi & !0xFFFF) | u64::from(di);
        }
        4 => {
            let edi = (vcpu.regs.rdi as u32).wrapping_add(delta as u32);
            vcpu.regs.rdi = u64::from(edi);
        }
        _ => {
            vcpu.regs.rdi = vcpu.regs.rdi.wrapping_add(delta);
        }
    }
}

fn sub_rep_count(vcpu: &mut X86_64Vcpu, addr_size: u8, delta: u64) -> u64 {
    match addr_size {
        2 => {
            let cx = (vcpu.regs.rcx as u16).wrapping_sub(delta as u16);
            vcpu.regs.rcx = (vcpu.regs.rcx & !0xFFFF) | u64::from(cx);
            u64::from(cx)
        }
        4 => {
            let ecx = (vcpu.regs.rcx as u32).wrapping_sub(delta as u32);
            vcpu.regs.rcx = u64::from(ecx);
            u64::from(ecx)
        }
        _ => {
            vcpu.regs.rcx = vcpu.regs.rcx.wrapping_sub(delta);
            vcpu.regs.rcx
        }
    }
}

fn dec_rep_count(vcpu: &mut X86_64Vcpu, addr_size: u8) -> u64 {
    match addr_size {
        2 => {
            let cx = (vcpu.regs.rcx as u16).wrapping_sub(1);
            vcpu.regs.rcx = (vcpu.regs.rcx & !0xFFFF) | cx as u64;
            cx as u64
        }
        4 => {
            let ecx = (vcpu.regs.rcx as u32).wrapping_sub(1);
            vcpu.regs.rcx = ecx as u64;
            ecx as u64
        }
        _ => {
            vcpu.regs.rcx = vcpu.regs.rcx.wrapping_sub(1);
            vcpu.regs.rcx
        }
    }
}

fn normalize_zero_rep_count(vcpu: &mut X86_64Vcpu, addr_size: u8) {
    if addr_size == 4 {
        vcpu.regs.rcx = (vcpu.regs.rcx as u32) as u64;
    }
}

/// OUTSB (0x6E) - Output byte from DS:[RSI] to port DX
pub fn outsb(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let operands = StringPort::new(vcpu, ctx, 1);
    string_output(vcpu, operands, ctx.cursor as u64)
}

/// One element of OUTS. `length` is that of the instruction.
pub(crate) fn string_output(
    vcpu: &mut X86_64Vcpu,
    operands: StringPort,
    length: u64,
) -> Result<Option<VcpuExit>> {
    let StringPort {
        size,
        repeats: rep,
        address_size: addr_size,
        segment_override,
    } = operands;
    let port = vcpu.regs.rdx as u16;
    let df = (vcpu.regs.rflags & flags::bits::DF) != 0;

    // Check REP count - if zero, skip the operation
    if rep && rep_count(vcpu, addr_size) == 0 {
        normalize_zero_rep_count(vcpu, addr_size);
        vcpu.regs.rip += length;
        return Ok(None);
    }

    // I/O permission precedes the source-memory read architecturally.
    vcpu.check_io_permission(port, size)?;

    // Read data from DS:RSI; FS/GS segment overrides provide nonzero bases in
    // long mode, while other segment bases are handled for legacy modes.
    let addr = vcpu.segment_linear(
        vcpu.get_segment_base(segment_override),
        si_addr(vcpu, addr_size),
    );
    let val = vcpu.read_mem(addr, size)?;
    let mut data = Vec::with_capacity(size as usize);
    for i in 0..size {
        data.push((val >> (i * 8)) as u8);
    }

    // Update RSI
    update_si(vcpu, addr_size, size, df);

    // Handle REP prefix
    if rep {
        let remaining = dec_rep_count(vcpu, addr_size);
        if remaining == 0 {
            vcpu.regs.rip += length;
        }
        // RIP stays the same if remaining > 0 (will re-execute)
    } else {
        vcpu.regs.rip += length;
    }

    Ok(Some(VcpuExit::IoOut { port, data }))
}

fn si_addr(vcpu: &X86_64Vcpu, addr_size: u8) -> u64 {
    match addr_size {
        2 => vcpu.regs.rsi & 0xFFFF,
        4 => vcpu.regs.rsi & 0xFFFF_FFFF,
        _ => vcpu.regs.rsi,
    }
}

fn update_si(vcpu: &mut X86_64Vcpu, addr_size: u8, size: u8, df: bool) {
    match addr_size {
        2 => {
            let si = vcpu.regs.rsi as u16;
            let delta = size as u16;
            let si = if df {
                si.wrapping_sub(delta)
            } else {
                si.wrapping_add(delta)
            };
            vcpu.regs.rsi = (vcpu.regs.rsi & !0xFFFF) | si as u64;
        }
        4 => {
            let esi = vcpu.regs.rsi as u32;
            let delta = size as u32;
            let esi = if df {
                esi.wrapping_sub(delta)
            } else {
                esi.wrapping_add(delta)
            };
            vcpu.regs.rsi = esi as u64;
        }
        _ => {
            let delta = size as u64;
            if df {
                vcpu.regs.rsi = vcpu.regs.rsi.wrapping_sub(delta);
            } else {
                vcpu.regs.rsi = vcpu.regs.rsi.wrapping_add(delta);
            }
        }
    }
}

/// OUTSW/OUTSD (0x6F) - Output word/dword from DS:[RSI] to port DX
pub fn outsw(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let operands = StringPort::new(vcpu, ctx, ax_eax_size(ctx.op_size));
    string_output(vcpu, operands, ctx.cursor as u64)
}
