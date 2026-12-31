//! Stack frame instructions: ENTER, LEAVE, BOUND, and EVEX dispatch.

use rax_contracts::VcpuExit;
use rax_core::error::Result;
use rax_model_x86_64::simd::register_fields::{evex_rm_is_general, evex_vvvv_is_unused};

use crate::cpu::{EvexPrefix, InsnContext, X86_64Vcpu};
use crate::decode::{MemoryOperand, Operand};
use crate::linear::is_canonical_range;

/// Size of a stack element of ENTER and LEAVE.
pub(crate) fn frame_op_size(vcpu: &X86_64Vcpu, ctx: &InsnContext) -> u8 {
    let in_long_mode = (vcpu.sregs.efer & 0x400) != 0;
    let in_64bit_mode = in_long_mode && vcpu.sregs.cs.l;

    if in_64bit_mode {
        if ctx.any_rex_w() || !ctx.operand_size_override {
            8
        } else {
            2
        }
    } else {
        let default_16bit = !vcpu.sregs.cs.db;
        let is_16bit = default_16bit ^ ctx.operand_size_override;
        if is_16bit { 2 } else { 4 }
    }
}

fn wrapping_stack_sub(value: u64, delta: u64, address_size: u8) -> u64 {
    match address_size {
        2 => u64::from((value as u16).wrapping_sub(delta as u16)),
        4 => u64::from((value as u32).wrapping_sub(delta as u32)),
        8 => value.wrapping_sub(delta),
        _ => unreachable!("validated x86 stack-address size"),
    }
}

fn stack_linear_address(vcpu: &X86_64Vcpu, offset: u64) -> u64 {
    if vcpu.sregs.cs.l {
        offset
    } else {
        vcpu.segment_linear(vcpu.sregs.ss.base, offset)
    }
}

fn long_mode_stack_range_is_canonical(vcpu: &X86_64Vcpu, address: u64, size: u8) -> bool {
    !vcpu.sregs.cs.l || is_canonical_range(address, size.into())
}

/// ENTER imm16, imm8 (0xC8) - Create stack frame
pub fn enter(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let frame = FrameSize {
        bytes: ctx.consume_u16()?,
        nesting_level: ctx.consume_u8()? & 0x1F,
        op_size: frame_op_size(vcpu, ctx),
    };
    enter_frame(vcpu, frame, ctx.cursor as u64)
}

/// Operands of ENTER.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FrameSize {
    /// Bytes for the variables of the procedure.
    pub(crate) bytes: u16,
    /// Number of frame pointers in the new frame, below 32.
    pub(crate) nesting_level: u8,
    /// Size of a frame pointer in bytes.
    pub(crate) op_size: u8,
}

/// ENTER with `length` bytes.
pub(crate) fn enter_frame(
    vcpu: &mut X86_64Vcpu,
    frame: FrameSize,
    length: u64,
) -> Result<Option<VcpuExit>> {
    let FrameSize {
        bytes,
        nesting_level,
        op_size,
    } = frame;
    let delta = op_size as u64;
    let stack_address_size = if vcpu.sregs.cs.l {
        8
    } else if vcpu.sregs.ss.db {
        4
    } else {
        2
    };
    let old_rbp = vcpu.regs.rbp;
    let old_bp = vcpu.get_reg(5, op_size);
    let mut stack_pointer =
        wrapping_stack_sub(vcpu.stack_pointer_offset(), delta, stack_address_size);
    let mut stack_address = stack_linear_address(vcpu, stack_pointer);
    if !long_mode_stack_range_is_canonical(vcpu, stack_address, op_size) {
        vcpu.inject_exception(12, Some(0))?;
        return Ok(None);
    }
    vcpu.write_mem(stack_address, old_bp, op_size)?;
    // A 32-bit frame pointer is a copy of ESP, whose upper half a push with a
    // 16-bit stack pointer leaves alone (Intel SDM Vol. 2A, ENTER).
    let frame_ptr = if stack_address_size == 2 {
        (vcpu.regs.rsp & 0xFFFF_0000) | stack_pointer
    } else {
        stack_pointer
    };

    let mut parent_offset = match stack_address_size {
        2 => old_rbp & 0xFFFF,
        4 => old_rbp & 0xFFFF_FFFF,
        8 => old_rbp,
        _ => unreachable!("validated x86 stack-address size"),
    };
    for _ in 1..nesting_level {
        parent_offset = wrapping_stack_sub(parent_offset, delta, stack_address_size);
        let parent_address = stack_linear_address(vcpu, parent_offset);
        if !long_mode_stack_range_is_canonical(vcpu, parent_address, op_size) {
            vcpu.inject_exception(12, Some(0))?;
            return Ok(None);
        }
        let parent = vcpu.read_mem(parent_address, op_size)?;
        stack_pointer = wrapping_stack_sub(stack_pointer, delta, stack_address_size);
        stack_address = stack_linear_address(vcpu, stack_pointer);
        if !long_mode_stack_range_is_canonical(vcpu, stack_address, op_size) {
            vcpu.inject_exception(12, Some(0))?;
            return Ok(None);
        }
        vcpu.write_mem(stack_address, parent, op_size)?;
    }
    if nesting_level != 0 {
        stack_pointer = wrapping_stack_sub(stack_pointer, delta, stack_address_size);
        stack_address = stack_linear_address(vcpu, stack_pointer);
        if !long_mode_stack_range_is_canonical(vcpu, stack_address, op_size) {
            vcpu.inject_exception(12, Some(0))?;
            return Ok(None);
        }
        vcpu.write_mem(stack_address, frame_ptr, op_size)?;
    }

    let final_sp = wrapping_stack_sub(stack_pointer, u64::from(bytes), stack_address_size);
    let final_address = stack_linear_address(vcpu, final_sp);
    if !long_mode_stack_range_is_canonical(vcpu, final_address, 1) {
        vcpu.inject_exception(12, Some(0))?;
        return Ok(None);
    }
    // Intel SDM Vol. 3C §31.4.4 specifies a write check for the byte at the
    // final stack pointer without an actual data write.
    vcpu.mmu
        .preflight_write_range(final_address, 1, &vcpu.sregs)?;

    vcpu.set_reg(5, frame_ptr, op_size);
    vcpu.set_stack_pointer_offset(final_sp);
    vcpu.regs.rip += length;
    Ok(None)
}

/// LEAVE (0xC9)
pub fn leave(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let op_size = frame_op_size(vcpu, ctx);
    let old_rsp = vcpu.regs.rsp;
    vcpu.set_stack_pointer_offset(vcpu.regs.rbp);
    let address = vcpu.stack_pointer_offset();
    if !long_mode_stack_range_is_canonical(vcpu, address, op_size) {
        vcpu.regs.rsp = old_rsp;
        vcpu.inject_exception(12, Some(0))?;
        return Ok(None);
    }
    if vcpu.sregs.cs.l && address & (u64::from(op_size) - 1) != 0 && vcpu.alignment_checks_enabled()
    {
        vcpu.regs.rsp = old_rsp;
        vcpu.inject_exception(17, Some(0))?;
        return Ok(None);
    }
    let popped = match op_size {
        2 => vcpu.pop16().map(u64::from),
        4 => vcpu.pop32().map(u64::from),
        8 => vcpu.pop64(),
        _ => unreachable!(),
    };
    let value = match popped {
        Ok(value) => value,
        Err(error) => {
            vcpu.regs.rsp = old_rsp;
            return Err(error);
        }
    };
    vcpu.set_reg(5, value, op_size);
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}

fn evex_vsib_memory_extensions(ctx: &InsnContext, map: u8, pp: u8, opcode_offset: usize) -> bool {
    let bytes = &ctx.bytes[..ctx.bytes_len];
    map == 2
        && pp == 1
        && bytes
            .get(opcode_offset)
            .is_some_and(|opcode| matches!(opcode, 0x90..=0x93 | 0xA0..=0xA3))
        && bytes
            .get(opcode_offset + 1)
            .is_some_and(|modrm| modrm >> 6 != 3 && modrm & 7 == 4)
}

/// Opcode and ModR/M byte behind an EVEX prefix. A byte that cannot be fetched
/// reads as a register form of an unused opcode; its handler reports the fault.
fn evex_opcode_and_modrm(ctx: &InsnContext) -> (u8, u8) {
    let bytes = &ctx.bytes[..ctx.bytes_len];
    let byte = |offset, absent| bytes.get(ctx.cursor + offset).copied().unwrap_or(absent);
    (byte(0, 0), byte(1, 0xC0))
}

/// Whether a vector instruction has an operand that EVEX.B4 or EVEX.X4 extends
/// to R16 to R31 on a CPU with APX: the base and the index of an address, or a
/// general register in ModRM.rm (APX 355828-007US, Table 3.3).
fn evex_extends_general_register(map: u8, p1: u8, opcode: u8, modrm: u8) -> bool {
    let has_memory_operand = modrm >> 6 != 3;
    let x4_is_clear = p1 & 0x04 != 0;
    has_memory_operand || (x4_is_clear && evex_rm_is_general(map, p1 & 3, opcode))
}

/// Whether 62H outside 64-bit mode starts an EVEX prefix. R and X, which have
/// to be 1 there, take the place of ModRM.mod of BOUND, which has no register
/// form (Intel SDM Vol. 2, Table 2-41).
fn looks_like_evex_prefix(vcpu: &X86_64Vcpu, ctx: &InsnContext) -> bool {
    if ctx.cursor + 3 > ctx.bytes_len {
        return false;
    }

    let p0 = ctx.bytes[ctx.cursor];
    let p1 = ctx.bytes[ctx.cursor + 1];
    if p0 & 0xC0 != 0xC0 {
        return false;
    }
    let mm = p0 & 0x07;
    let promoted_cmpccxadd = mm == 2
        && ctx
            .bytes
            .get(ctx.cursor + 3)
            .copied()
            .is_some_and(|opcode| matches!(opcode, 0xE0..=0xEF));
    let apx_mode = (mm == 4 && vcpu.apx_enabled()) || promoted_cmpccxadd;
    let vsib_memory_extensions = evex_vsib_memory_extensions(ctx, mm, p1 & 3, ctx.cursor + 3);
    let supported_map = matches!(mm, 1 | 2 | 3 | 5 | 6) || apx_mode;

    supported_map
        && ((p0 & 0x08) == 0 || apx_mode || vsib_memory_extensions)
        && ((p1 & 0x04) != 0 || apx_mode || vsib_memory_extensions)
}

/// Whether the opcode 62 in front of the cursor begins an EVEX prefix. Otherwise it
/// is BOUND.
///
/// In 64-bit mode BOUND is invalid and 0x62 is always an EVEX/APX prefix.
/// In protected and compatibility mode, valid EVEX payloads still decode as
/// EVEX; otherwise 0x62 remains the legacy BOUND opcode.
pub(crate) fn has_evex_prefix(vcpu: &X86_64Vcpu, ctx: &InsnContext) -> bool {
    is_64_bit_mode(vcpu) || (vcpu.has_vector_prefixes() && looks_like_evex_prefix(vcpu, ctx))
}

fn is_64_bit_mode(vcpu: &X86_64Vcpu) -> bool {
    vcpu.is_ia32e_mode() && vcpu.sregs.cs.l
}

/// Move the three bytes of an EVEX prefix behind 62 into `ctx`. Returns false if
/// the instruction raises #UD.
pub(crate) fn consume_evex_prefix(vcpu: &X86_64Vcpu, ctx: &mut InsnContext) -> Result<bool> {
    let in_64bit_mode = is_64_bit_mode(vcpu);

    // Address-size and segment overrides are the only legacy prefixes that
    // may precede VEX/EVEX (including APX extended EVEX). Inspect the raw
    // prefix bytes: the generic scanner intentionally applies x86's
    // last-REX rule, so a later 67H or segment override can clear ctx.rex and
    // must not hide an earlier forbidden REX. Reject every other legacy byte
    // before decoding the EVEX payload or allowing stale extension state to
    // reach decode_modrm().
    let opcode_offset = ctx.cursor.saturating_sub(1).min(ctx.bytes_len);
    let has_forbidden_legacy_prefix = ctx.bytes[..opcode_offset]
        .iter()
        .any(|byte| !matches!(byte, 0x26 | 0x2E | 0x36 | 0x3E | 0x64 | 0x65 | 0x67));
    if has_forbidden_legacy_prefix || ctx.has_any_rex() {
        return Ok(false);
    }

    // Decode 3-byte EVEX payload.
    let p0 = ctx.consume_u8()?;
    let p1 = ctx.consume_u8()?;
    let p2 = ctx.consume_u8()?;

    let mm = p0 & 0x07; // mm field (opcode map)
    let promoted_cmpccxadd = mm == 2
        && ctx
            .bytes
            .get(ctx.cursor)
            .copied()
            .is_some_and(|opcode| matches!(opcode, 0xE0..=0xEF));
    let apx_mode = mm == 4 || promoted_cmpccxadd;
    let vsib_memory_extensions = evex_vsib_memory_extensions(ctx, mm, p1 & 3, ctx.cursor);

    // Validate EVEX format:
    // P0 bit 3 is fixed zero for standard EVEX, but APX MAP4 and promoted
    // CMPccXADD reuse it as B4. P1 bit 2 is fixed one for standard EVEX,
    // but those APX encodings reuse it as X4. Existing EVEX VSIB gather/
    // scatter memory forms also accept B4; their unused X4 is ignored.
    // The VSIB handler checks APX enablement only for an actual EGPR base.
    // The other vector instructions accept both bits on a CPU with APX.
    let (opcode, modrm) = evex_opcode_and_modrm(ctx);
    let b4 = (p0 & 0x08) != 0;
    let x4 = (p1 & 0x04) != 0; // inverted
    let accepts_extensions = apx_mode
        || vsib_memory_extensions
        || (in_64bit_mode
            && vcpu.apx_enabled()
            && evex_extends_general_register(mm, p1, opcode, modrm));
    if (b4 || !x4) && !accepts_extensions {
        return Ok(false);
    }

    // Outside 64-bit mode, B and R' have no effect, R and X are 1 by the
    // BOUND check, and V' has to be 1. The highest vvvv bit has no effect
    // if vvvv selects a register; otherwise the form check sees it (Intel
    // SDM Vol. 2, Table 2-41). All of these fields are inverted.
    let ignored = |field: u8| if in_64bit_mode { 0 } else { field };
    let vvvv_high = if evex_vvvv_is_unused(mm, p1 & 3, opcode, modrm) {
        0
    } else {
        ignored(0x40)
    };
    if !in_64bit_mode && p2 & 0x08 == 0 {
        return Ok(false);
    }

    // Decode P0: R X B R' 0 m m m
    let r = (p0 & 0x80) != 0; // R bit (inverted)
    let x = (p0 & 0x40) != 0; // X bit (inverted)
    let b = (p0 | ignored(0x20)) & 0x20 != 0; // B bit (inverted)
    let r_prime = (p0 | ignored(0x10)) & 0x10 != 0; // R' bit (inverted)

    // Decode P1: W v v v v 1 p p
    let w = (p1 & 0x80) != 0; // W bit
    let vvvv = ((p1 | vvvv_high) >> 3) & 0x0F; // vvvv field (inverted)
    let pp = p1 & 0x03; // pp field (implied prefix)

    // Decode P2: z L' L b V' a a a
    let z = (p2 & 0x80) != 0; // z bit (zeroing)
    let ll = (p2 >> 5) & 0x03; // L'L field
    let broadcast = (p2 & 0x10) != 0; // b bit
    let v_prime = (p2 & 0x08) != 0; // V' bit (inverted)
    let aaa = p2 & 0x07; // aaa field (opmask)

    // For APX mode, including promoted CMPccXADD in map 2, P2[2] is NF (No
    // Flags) and P2[4], the broadcast bit, is ND (New Data Destination).
    // Vector instructions keep the ordinary EVEX opmask and broadcast
    // meanings.
    let nf = apx_mode && (p2 & 0x04) != 0;
    let nd = apx_mode && broadcast;

    // Store EVEX prefix in context
    ctx.evex = Some(EvexPrefix {
        r,
        x,
        b,
        r_prime,
        mm,
        w,
        vvvv,
        pp,
        z,
        ll,
        broadcast,
        v_prime,
        aaa,
        // APX-specific fields
        b4,
        x4,
        nd,
        nf,
        apx_mode,
    });

    // Set operand size based on W bit
    ctx.op_size = if w { 8 } else { 4 };

    // Set implied prefix flags based on pp
    match pp {
        1 => ctx.operand_size_override = true, // 66
        2 => ctx.rep_prefix = Some(0xF3),      // F3
        3 => ctx.rep_prefix = Some(0xF2),      // F2
        _ => {}
    }
    Ok(true)
}

/// BOUND (legacy/compatibility) or EVEX prefix (0x62)
pub fn bound_or_evex(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    if has_evex_prefix(vcpu, ctx) {
        if !consume_evex_prefix(vcpu, ctx)? {
            return vcpu.inject_undefined_instruction();
        }
        let map = ctx.evex.map_or(0, |evex| evex.mm);
        return vcpu.execute_evex(ctx, map);
    }
    let (register, Operand::Memory(operand)) = ctx.parse_modrm(vcpu)? else {
        return vcpu.inject_undefined_instruction();
    };
    let is_16_bit = !vcpu.sregs.cs.db ^ ctx.operand_size_override;
    let op_size = if is_16_bit { 2 } else { 4 };
    check_bounds(vcpu, register, &operand, op_size, ctx.cursor as u64)
}

/// BOUND with `length` bytes: compare the signed index in `register` with the
/// lower and upper bound at `operand`, which have `op_size` bytes each.
pub(crate) fn check_bounds(
    vcpu: &mut X86_64Vcpu,
    register: u8,
    operand: &MemoryOperand,
    op_size: u8,
    length: u64,
) -> Result<Option<VcpuExit>> {
    let signed = |value: u64| match op_size {
        2 => i32::from(value as i16),
        _ => value as i32,
    };
    let address = operand.linear_address(vcpu);
    let index = signed(vcpu.get_reg(register, op_size));
    let lower = signed(vcpu.read_mem(address, op_size)?);
    let upper_address = vcpu.segment_linear(address, u64::from(op_size));
    let upper = signed(vcpu.read_mem(upper_address, op_size)?);
    if index < lower || index > upper {
        vcpu.inject_exception(5, None)?;
        return Ok(None);
    }
    vcpu.regs.rip += length;
    Ok(None)
}
