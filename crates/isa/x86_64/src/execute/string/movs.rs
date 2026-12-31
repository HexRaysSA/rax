//! Move string instructions: MOVSB, MOVSW, MOVSD, MOVSQ.

use rax_contracts::VcpuExit;
use rax_core::error::Result;

use super::blocks::{RepeatedString, StringSource};
use super::{
    StringAddressSize, address_size, advance_index, dec_count, index, normalize_count,
    normalize_index, rep_count,
};
use crate::cpu::{InsnContext, X86_64Vcpu};
use crate::flags;

#[inline(always)]
fn movs_source_segment_base(vcpu: &X86_64Vcpu, segment_override: Option<u8>) -> u64 {
    if !vcpu.sregs.cs.l {
        return vcpu.get_segment_base(segment_override);
    }

    match segment_override {
        Some(0x64) => vcpu.sregs.fs.base,
        Some(0x65) => vcpu.sregs.gs.base,
        _ => 0,
    }
}

#[inline(always)]
fn movs_destination_segment_base(vcpu: &X86_64Vcpu) -> u64 {
    if vcpu.sregs.cs.l {
        0
    } else {
        vcpu.sregs.es.base
    }
}

/// MOVSB (0xA4)
pub fn movsb(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    movs_common(vcpu, ctx, 1)
}

/// MOVSW/MOVSD/MOVSQ (0xA5)
pub fn movs(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let op_size = ctx.op_size;
    movs_common(vcpu, ctx, op_size)
}

/// Shared MOVS implementation for all operand sizes (1/2/4/8).
///
/// Runs forward `REP MOVS` in [`blocks`](super::blocks) if it can; otherwise falls
/// back to the element-by-element loop. Both paths produce identical
/// architectural state (RSI/RDI/RCX and memory) and fault behavior.
#[inline]
fn movs_common(
    vcpu: &mut X86_64Vcpu,
    ctx: &mut InsnContext,
    op_size: u8,
) -> Result<Option<VcpuExit>> {
    let is_rep = ctx.rep_prefix.is_some();
    let delta = op_size as u64;

    let addr_size = address_size(vcpu, ctx);
    // Source segment base. ES:[RDI] is NOT overridable; only the DS:[RSI] source
    // honors a segment-override prefix (FS/GS produce a non-zero base in 64-bit
    // mode).
    let src_base = movs_source_segment_base(vcpu, ctx.segment_override);

    // Fast path: REP-prefixed, forward (DF==0), count > 1, with 64-bit addresses
    // and without a source segment base. The slow loop defines what the blocks
    // of native code have to leave in all other cases.
    // Destination is always ES:[RDI] (not overridable); long mode ignores ES.base.
    let dst_base = movs_destination_segment_base(vcpu);
    if is_rep
        && !vcpu.user_single_step_enabled()
        && !vcpu.mmu.mem_rec_on()
        && !vcpu.jit_mem_trace_active()
        && src_base == 0
        && dst_base == 0
        && addr_size == StringAddressSize::Addr64
        && (vcpu.regs.rflags & flags::bits::DF) == 0
        && vcpu.regs.rcx > 1
    {
        vcpu.run_string_in_registers(&RepeatedString {
            size: op_size,
            addresses: addr_size,
            is_down: false,
            source: StringSource::Segment(src_base),
            destination_base: dst_base,
        })?;
        // The blocks end in front of an element in a page with code or a
        // device. The slow loop below resumes from the current registers.
    }

    // Slow path: element-by-element, bit-for-bit identical to the original loop.
    // Also serves as the tail/fallback for the fast path (RCX is already 0 when
    // the fast path fully completed, so this loop is a no-op in that case).
    let count = if is_rep {
        rep_count(vcpu.regs.rcx, addr_size)
    } else {
        1
    };
    if is_rep && count == 0 {
        vcpu.regs.rsi = normalize_index(vcpu.regs.rsi, addr_size);
        vcpu.regs.rdi = normalize_index(vcpu.regs.rdi, addr_size);
        vcpu.regs.rcx = normalize_count(vcpu.regs.rcx, addr_size);
    }
    for _ in 0..count {
        if is_rep && rep_count(vcpu.regs.rcx, addr_size) == 0 {
            break;
        }
        let src = vcpu.segment_linear(src_base, index(vcpu.regs.rsi, addr_size));
        let dst = vcpu.segment_linear(dst_base, index(vcpu.regs.rdi, addr_size));
        let val = vcpu.read_mem(src, op_size)?;
        vcpu.write_mem(dst, val, op_size)?;
        let forward = vcpu.regs.rflags & flags::bits::DF == 0;
        vcpu.regs.rsi = advance_index(vcpu.regs.rsi, delta, forward, addr_size);
        vcpu.regs.rdi = advance_index(vcpu.regs.rdi, delta, forward, addr_size);
        if is_rep {
            vcpu.regs.rcx = dec_count(vcpu.regs.rcx, addr_size);
            if rep_count(vcpu.regs.rcx, addr_size) != 0 {
                vcpu.user_repeat_step_trap()?;
            }
        }
    }
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use vm_memory::{GuestAddress, GuestMemoryMmap};

    use crate::cpu::MAX_INSN_LEN;

    const EFER_LMA: u64 = 1 << 10;

    fn test_vcpu() -> X86_64Vcpu {
        let mem =
            Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x10000)]).unwrap());
        X86_64Vcpu::new(0, mem)
    }

    fn context(opcode: u8) -> InsnContext {
        let mut bytes = [0; MAX_INSN_LEN];
        bytes[0] = opcode;
        InsnContext {
            bytes,
            bytes_len: 1,
            cursor: 1,
            rex: None,
            rex2: None,
            operand_size_override: false,
            address_size_override: false,
            rep_prefix: None,
            op_size: 1,
            rip_relative_offset: 0,
            segment_override: None,
            evex: None,
            opcode,
            has_lock: false,
            aligned_operand: false,
            narrow_address: None,
            boundary_gp: false,
            boundary_fault: None,
        }
    }

    fn enable_long_mode(vcpu: &mut X86_64Vcpu) {
        vcpu.sregs.efer = EFER_LMA;
        vcpu.sregs.cs.l = true;
    }

    fn read_byte(vcpu: &mut X86_64Vcpu, addr: u64) -> u8 {
        let sregs = vcpu.sregs.clone();
        let mut buf = [0];
        vcpu.mmu.read(addr, &mut buf, &sregs).unwrap();
        buf[0]
    }

    fn write_byte(vcpu: &mut X86_64Vcpu, addr: u64, value: u8) {
        let sregs = vcpu.sregs.clone();
        vcpu.mmu.write(addr, &[value], &sregs).unwrap();
    }

    #[test]
    fn a_block_has_the_accesses_of_its_elements() {
        use rax_memory::log::{Contents, Part};

        const COUNT: usize = 0x1200;
        // Upwards, a block ends where one of its two pages ends, which is after
        // 0x100, 0x1000 and 0x1100 bytes. Downwards there are no blocks.
        for (is_down, blocks) in [(false, 4), (true, COUNT)] {
            let mut vcpu = test_vcpu();
            enable_long_mode(&mut vcpu);
            let last = COUNT as u64 - 1;
            let (first, flags) = match is_down {
                true => (last, 2 | flags::bits::DF),
                false => (0, 2),
            };
            vcpu.regs.rflags = flags;
            (vcpu.regs.rsi, vcpu.regs.rdi) = (0x2000 + first, 0x4f00 + first);
            vcpu.regs.rcx = COUNT as u64;
            let expected: Vec<u8> = (0..COUNT).map(|index| (index * 31) as u8).collect();
            for (address, value) in (0x2000..).zip(&expected) {
                write_byte(&mut vcpu, address, *value);
            }
            vcpu.mmu.access_log().set(true);
            let mut ctx = context(0xa4);
            ctx.rep_prefix = Some(0xf3);
            movsb(&mut vcpu, &mut ctx).unwrap();
            assert_eq!(vcpu.regs.rcx, 0);
            let mut copies = [vec![0; COUNT], vec![0; COUNT]];
            let mut count = 0;
            for access in vcpu.mmu.access_log().accesses(Part::Instruction) {
                count += 1;
                let base = if access.is_write { 0x4f00 } else { 0x2000 };
                let at = (access.address - base) as usize;
                let copy = &mut copies[usize::from(access.is_write)];
                match access.contents {
                    Contents::Word { size, value } => {
                        let size = usize::from(size);
                        copy[at..at + size].copy_from_slice(&value.to_le_bytes()[..size]);
                    }
                    Contents::Bytes(bytes) => copy[at..at + bytes.len()].copy_from_slice(bytes),
                }
            }
            assert!(copies.iter().all(|copy| *copy == expected));
            assert_eq!(count, 2 * blocks);
        }
    }

    #[test]
    fn long_mode_movsb_ignores_es_destination_base() {
        let mut vcpu = test_vcpu();
        enable_long_mode(&mut vcpu);
        vcpu.sregs.es.base = 0x1000;
        vcpu.regs.rflags = 0x2;
        vcpu.regs.rsi = 0x2000;
        vcpu.regs.rdi = 0x4000;
        write_byte(&mut vcpu, 0x2000, 0x5a);
        let mut ctx = context(0xa4);

        movsb(&mut vcpu, &mut ctx).unwrap();

        assert_eq!(read_byte(&mut vcpu, 0x4000), 0x5a);
        assert_eq!(read_byte(&mut vcpu, 0x5000), 0);
        assert_eq!(vcpu.regs.rsi, 0x2001);
        assert_eq!(vcpu.regs.rdi, 0x4001);
    }

    #[test]
    fn long_mode_movsb_ignores_ds_source_override_base() {
        let mut vcpu = test_vcpu();
        enable_long_mode(&mut vcpu);
        vcpu.sregs.ds.base = 0x1000;
        vcpu.regs.rflags = 0x2;
        vcpu.regs.rsi = 0x2000;
        vcpu.regs.rdi = 0x4000;
        write_byte(&mut vcpu, 0x2000, 0x5a);
        write_byte(&mut vcpu, 0x3000, 0xa5);
        let mut ctx = context(0xa4);
        ctx.segment_override = Some(0x3e);

        movsb(&mut vcpu, &mut ctx).unwrap();

        assert_eq!(read_byte(&mut vcpu, 0x4000), 0x5a);
    }

    #[test]
    fn long_mode_movsb_honors_fs_source_override_base() {
        let mut vcpu = test_vcpu();
        enable_long_mode(&mut vcpu);
        vcpu.sregs.fs.base = 0x1000;
        vcpu.regs.rflags = 0x2;
        vcpu.regs.rsi = 0x2000;
        vcpu.regs.rdi = 0x4000;
        write_byte(&mut vcpu, 0x2000, 0x5a);
        write_byte(&mut vcpu, 0x3000, 0xa5);
        let mut ctx = context(0xa4);
        ctx.segment_override = Some(0x64);

        movsb(&mut vcpu, &mut ctx).unwrap();

        assert_eq!(read_byte(&mut vcpu, 0x4000), 0xa5);
    }

    #[test]
    fn non_long_mode_movsb_uses_es_destination_base() {
        let mut vcpu = test_vcpu();
        vcpu.sregs.es.base = 0x1000;
        vcpu.regs.rflags = 0x2;
        vcpu.regs.rsi = 0x2000;
        vcpu.regs.rdi = 0x4000;
        write_byte(&mut vcpu, 0x2000, 0x5a);
        let mut ctx = context(0xa4);

        movsb(&mut vcpu, &mut ctx).unwrap();

        assert_eq!(read_byte(&mut vcpu, 0x4000), 0);
        assert_eq!(read_byte(&mut vcpu, 0x5000), 0x5a);
    }
}
