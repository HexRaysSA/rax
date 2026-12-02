//! Fault-precise native lowering for near `RET` (`C3`/`C2 imm16`) and near
//! indirect `JMP r/m` (`FF /4`) in both 64-bit and flat 32-bit modes.
//!
//! Each instruction validates its target (and performs any guest MMU load)
//! BEFORE mutating architectural `RSP`, writing `GuestRegs.exit_pc`, or
//! incrementing `GuestRegs.retired_count`. Any memory fault, MMIO/non-RAM hit,
//! or non-canonical 64-bit target deoptimizes cleanly at the exact instruction
//! PC with zero committed state change.

use std::collections::HashMap;

use crate::smir::ir::flags::FlagUpdate;
use crate::smir::ir::ops::OpKind;
use crate::smir::ir::types::{
    Address, ArchReg, BlockId, GuestAddr, MemWidth, OpWidth, SignExtend, SrcOperand, VReg, X86Reg,
};
use crate::smir::ir::{SmirBlock, Terminator, X86InstructionBytes};
use crate::smir::lift::x86_64::X86LiftMode;
use crate::smir::lower::regalloc::PhysReg;
use crate::smir::lower::{
    LowerError, X86_GUEST_CR4_OFFSET, X86_GUEST_EXIT_PC_OFFSET, X86_GUEST_RETIRED_COUNT_OFFSET,
    X86_STATE_PTR_AT_RBP,
};

use super::{X86_64Lowerer, X86Cond, X86Emitter, match_x86_stack_address};

/// Validated shape of a native near `RET` (`C3`) or `RET imm16` (`C2 iw`) block.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct X86NearReturnShape {
    pub(crate) guest_pc: GuestAddr,
    pub(crate) stack_addr: Address,
    pub(crate) width: MemWidth,
    pub(crate) stack_width: OpWidth,
    pub(crate) pop_total: i32,
}

/// Validate exact source bytes of a near `RET` (`C3` or `C2 iw`) without `66h`
/// (operand-size override) or `F0h` (`LOCK`). Returns `Some(imm16)` on match.
fn near_ret_source_pop_imm(
    instruction: &X86InstructionBytes,
    lift_mode: X86LiftMode,
) -> Option<u16> {
    let non64 = lift_mode != X86LiftMode::Mode64;
    let bytes = instruction.as_slice();
    let mut cursor = 0usize;
    loop {
        let &byte = bytes.get(cursor)?;
        match byte {
            0x66 | 0xF0 | 0xD5 => return None,
            0xF2 | 0xF3 | 0x2E | 0x36 | 0x3E | 0x26 | 0x64 | 0x65 | 0x67 => {
                cursor += 1;
            }
            0x40..=0x4F if !non64 => {
                cursor += 1;
            }
            _ => break,
        }
    }
    match bytes.get(cursor..)? {
        [0xC3] => Some(0),
        [0xC2, lo, hi] => Some(u16::from_le_bytes([*lo, *hi])),
        _ => None,
    }
}

/// Validate exact source bytes of a near indirect `JMP r/m` (`FF /4`) without
/// `66h` (operand-size override) or `F0h` (`LOCK`).
fn near_indirect_jmp_source_valid(
    instruction: &X86InstructionBytes,
    lift_mode: X86LiftMode,
    expect_mem: bool,
) -> bool {
    let non64 = lift_mode != X86LiftMode::Mode64;
    let bytes = instruction.as_slice();
    let mut cursor = 0usize;
    loop {
        let Some(&byte) = bytes.get(cursor) else {
            return false;
        };
        match byte {
            0x66 | 0xF0 => return false,
            0xF2 | 0xF3 | 0x2E | 0x36 | 0x3E | 0x26 | 0x64 | 0x65 | 0x67 => {
                cursor += 1;
            }
            0x40..=0x4F if !non64 => {
                cursor += 1;
            }
            0xD5 if !non64 => {
                let Some(&payload) = bytes.get(cursor + 1) else {
                    return false;
                };
                // REX2.M0 must be 0 (legacy map 0) for Group 5 `0xFF`.
                if (payload & 0x80) != 0 {
                    return false;
                }
                cursor += 2;
            }
            _ => break,
        }
    }
    match bytes.get(cursor..).unwrap_or_default() {
        [0xFF, modrm, ..] => (modrm >> 3) & 7 == 4 && ((modrm >> 6) != 3) == expect_mem,
        _ => false,
    }
}

/// Validate the exact single-instruction retirement block emitted by the strict
/// x86 lifter for near `RET` (`C3`) or `RET imm16` (`C2 iw`) in Mode64, Mode32,
/// or Mode16 (including non-flat SS segmentation and 16-bit stack width).
pub(crate) fn x86_near_return_terminal_shape_valid(
    block: &SmirBlock,
    x86_instruction_bytes: &HashMap<(BlockId, GuestAddr), X86InstructionBytes>,
    lift_mode: X86LiftMode,
) -> Option<X86NearReturnShape> {
    if !block.phis.is_empty() || block.ops.len() != 2 {
        return None;
    }
    let Terminator::Return { values } = &block.terminator else {
        return None;
    };
    if !values.is_empty() {
        return None;
    }
    let instruction = x86_instruction_bytes.get(&(block.id, block.guest_pc))?;
    let imm = near_ret_source_pop_imm(instruction, lift_mode)?;

    let (expected_width, ptr_size) = match lift_mode {
        X86LiftMode::Mode64 => (MemWidth::B8, 8i64),
        X86LiftMode::Mode32 => (MemWidth::B4, 4i64),
        X86LiftMode::Mode16 => (MemWidth::B2, 2i64),
    };
    let expected_pop_total = ptr_size + i64::from(imm);
    let rsp = VReg::Arch(ArchReg::X86(X86Reg::Rsp));

    let load = &block.ops[0];
    let add = &block.ops[1];
    if load.x86_hint.is_some()
        || add.x86_hint.is_some()
        || load.guest_pc != block.guest_pc
        || add.guest_pc != block.guest_pc
    {
        return None;
    }

    let OpKind::Load {
        dst: VReg::Virtual(_),
        addr,
        width,
        sign: SignExtend::Zero,
    } = &load.kind
    else {
        return None;
    };
    if *width != expected_width {
        return None;
    }
    let (stack_width, _) = match_x86_stack_address(addr)?;
    let stack_width_ok = match lift_mode {
        X86LiftMode::Mode64 => stack_width == OpWidth::W64,
        X86LiftMode::Mode32 | X86LiftMode::Mode16 => {
            matches!(stack_width, OpWidth::W32 | OpWidth::W16)
        }
    };
    if !stack_width_ok {
        return None;
    }

    let OpKind::Add {
        dst,
        src1,
        src2: SrcOperand::Imm(pop_total),
        width: add_w,
        flags: FlagUpdate::None,
    } = &add.kind
    else {
        return None;
    };
    if *dst != rsp || *src1 != rsp || *add_w != stack_width || *pop_total != expected_pop_total {
        return None;
    }

    Some(X86NearReturnShape {
        guest_pc: block.guest_pc,
        stack_addr: addr.clone(),
        width: expected_width,
        stack_width,
        pop_total: expected_pop_total as i32,
    })
}

/// Validate a single-instruction register-indirect near `JMP r` (`FF /4`)
/// terminal block.
pub(crate) fn x86_near_indirect_branch_terminal_shape_valid(
    block: &SmirBlock,
    x86_instruction_bytes: &HashMap<(BlockId, GuestAddr), X86InstructionBytes>,
    lift_mode: X86LiftMode,
) -> bool {
    if !block.phis.is_empty() || !block.ops.is_empty() {
        return false;
    }
    let Terminator::IndirectBranch {
        target,
        possible_targets,
    } = &block.terminator
    else {
        return false;
    };
    if !possible_targets.is_empty()
        || !matches!(target, VReg::Arch(ArchReg::X86(reg)) if reg.gpr_index().is_some())
    {
        return false;
    }
    x86_instruction_bytes
        .get(&(block.id, block.guest_pc))
        .is_some_and(|insn| near_indirect_jmp_source_valid(insn, lift_mode, false))
}

/// Validate a single-instruction memory-indirect near `JMP [mem]` (`FF /4`)
/// terminal block.
pub(crate) fn x86_near_indirect_branch_mem_terminal_shape_valid(
    block: &SmirBlock,
    x86_instruction_bytes: &HashMap<(BlockId, GuestAddr), X86InstructionBytes>,
    lift_mode: X86LiftMode,
) -> bool {
    if !block.phis.is_empty() || !block.ops.is_empty() {
        return false;
    }
    let Terminator::IndirectBranchMem {
        addr,
        possible_targets,
    } = &block.terminator
    else {
        return false;
    };
    if !possible_targets.is_empty() || !addr.is_x86_state_backed_shape() {
        return false;
    }
    x86_instruction_bytes
        .get(&(block.id, block.guest_pc))
        .is_some_and(|insn| near_indirect_jmp_source_valid(insn, lift_mode, true))
}

impl X86_64Lowerer {
    // Near control transfers use RAX/RCX/RDX and only clobber status flags.
    // Stack slots from RSP upwards are RDX, RCX, status flags, guest RAX.
    fn save_near_control_scratch(&mut self) {
        self.code.emit_u8(0x50); // push rax
        if super::jit_fast_tlb::host_supports_lahf_lm() {
            self.code.emit_bytes(&[0x9f, 0x0f, 0x90, 0xc0, 0x50]); // lahf; seto al; push rax
        } else {
            self.code.emit_u8(0x9c); // pushfq
        }
        self.code.emit_bytes(&[0x51, 0x52]); // push rcx; push rdx
    }

    fn restore_near_control_scratch(&mut self) {
        self.code.emit_bytes(&[0x5a, 0x59]); // pop rdx; pop rcx
        if super::jit_fast_tlb::host_supports_lahf_lm() {
            self.code.emit_bytes(&[0x58, 0x04, 0x7f, 0x9e]); // pop rax; add al, 127; sahf
        } else {
            self.code.emit_u8(0x9d); // popfq
        }
        self.code.emit_u8(0x58); // pop rax
    }

    #[inline]
    pub(crate) fn x86_lift_mode(&self) -> X86LiftMode {
        if self.x86_mode16 {
            X86LiftMode::Mode16
        } else if self.x86_mode32 {
            X86LiftMode::Mode32
        } else {
            X86LiftMode::Mode64
        }
    }
    /// Emit a Mode64 canonicality check on `rdx` respecting `GuestRegs.cr4`
    /// bit 12 (`CR4.LA57`), comparing against the original target value at
    /// `[rsp + orig_rsp_offset]`. Clobbers `rcx` and `rdx` (preserving the
    /// original value at `[rsp + orig_rsp_offset]`) and flags. Returns the
    /// placeholder offset of the `jne` branch taken when `rdx` is non-canonical.
    fn emit_mode64_canonical_check_rdx(&mut self, orig_rsp_offset: u8) -> usize {
        // mov ecx, 16 (48-bit canonical shift)
        self.code.emit_u8(0xB9);
        self.code.emit_u32(16);
        // test dword ptr [rax + cr4], 0x1000 (CR4.LA57)
        self.code.emit_bytes(&[0xF7, 0x80]);
        self.code.emit_u32(X86_GUEST_CR4_OFFSET as u32);
        self.code.emit_u32(1 << 12);
        // jz +5 (skip `mov ecx, 7`)
        self.code.emit_bytes(&[0x74, 0x05]);
        // mov ecx, 7 (57-bit canonical shift)
        self.code.emit_u8(0xB9);
        self.code.emit_u32(7);
        // shl rdx, cl; sar rdx, cl
        self.code.emit_bytes(&[0x48, 0xD3, 0xE2]);
        self.code.emit_bytes(&[0x48, 0xD3, 0xFA]);
        // cmp rdx, [rsp + orig_rsp_offset]
        if orig_rsp_offset == 0 {
            self.code.emit_bytes(&[0x48, 0x3B, 0x14, 0x24]);
        } else {
            self.code
                .emit_bytes(&[0x48, 0x3B, 0x54, 0x24, orig_rsp_offset]);
        }
        self.emit_jcc_placeholder(X86Cond::Ne)
    }

    /// Lower a validated near `RET` (`C3`) or `RET imm16` (`C2 iw`) block
    /// natively: load the return address via the guest MMU, verify Mode64
    /// canonicality before mutating `RSP`, commit `RSP += pop_total`, publish
    /// `GuestRegs.exit_pc`, increment `retired_count`, and return cleanly to
    /// the trampoline.
    pub(crate) fn emit_x86_near_return(
        &mut self,
        shape: &X86NearReturnShape,
    ) -> Result<(), LowerError> {
        if !self.jit_fault_deopt_guards || !self.mem_helpers {
            return Err(LowerError::UnsupportedOp {
                op: "native near RET requires JIT fault-deopt guards and MMU helpers".to_string(),
            });
        }

        // Reserve 16-byte aligned host-stack slot for the popped return address.
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -16);
        }
        self.emit_jit_mem_op(
            shape.guest_pc,
            true,
            None,
            Some(16),
            None,
            None,
            None,
            &shape.stack_addr,
            shape.width,
            SignExtend::Zero,
            16,
        )?;

        // Stack now: [rsp+0] = target_pc (zero-extended), [rsp+8] = pad.
        self.save_near_control_scratch();
        // The popped guest target is above the four scratch slots.
        self.code
            .emit_bytes(&[0x48, 0x8B, 0x45, X86_STATE_PTR_AT_RBP as u8]); // mov rax, [rbp+state]
        self.code.emit_bytes(&[0x48, 0x8B, 0x54, 0x24, 0x20]); // mov rdx, [rsp+32]

        let is_mode64 = !self.x86_mode32 && !self.x86_mode16;
        let noncanonical = is_mode64.then(|| self.emit_mode64_canonical_check_rdx(0x20));

        // Commit guest RSP (`GuestRegs.gpr[4]` at offset 32).
        match shape.stack_width {
            OpWidth::W16 => {
                // add word [rax+32], imm16 (preserves RSP[63:16] and wraps SP mod 2^16)
                self.code.emit_bytes(&[0x66, 0x81, 0x40, 0x20]);
                self.code.emit_u16(shape.pop_total as u16);
            }
            OpWidth::W32 => {
                // mov ecx, dword [rax+32]; add ecx, pop_total; mov qword [rax+32], rcx
                self.code.emit_bytes(&[0x8B, 0x48, 0x20]);
                self.code.emit_bytes(&[0x81, 0xC1]);
                self.code.emit_i32(shape.pop_total);
                self.code.emit_bytes(&[0x48, 0x89, 0x48, 0x20]);
            }
            _ => {
                // add qword [rax+32], pop_total
                self.code.emit_bytes(&[0x48, 0x81, 0x40, 0x20]);
                self.code.emit_i32(shape.pop_total);
            }
        }

        // Publish dynamic target into `GuestRegs.exit_pc`.
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_mr(
                PhysReg::Rax,
                X86_GUEST_EXIT_PC_OFFSET,
                PhysReg::Rdx,
                OpWidth::W64,
            );
        }

        // Retire this RET instruction before returning.
        if self.x86_instruction_retirement {
            self.code.emit_bytes(&[0x48, 0x83, 0x80]);
            self.code.emit_u32(X86_GUEST_RETIRED_COUNT_OFFSET as u32);
            self.code.emit_u8(1);
        }

        self.restore_near_control_scratch();
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
        }
        self.emit_epilogue_with_ret(None);

        if let Some(deopt_jcc) = noncanonical {
            self.patch_rel32_to_current(deopt_jcc)?;
            self.restore_near_control_scratch();
            {
                let mut emitter = X86Emitter::new(&mut self.code);
                emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
            }
            self.emit_native_exit(shape.guest_pc);
        }
        Ok(())
    }

    /// Lower a JIT near register-indirect `JMP r` (`FF /4`) natively, setting
    /// `GuestRegs.exit_pc` and retiring only after validating canonicality.
    pub(crate) fn emit_x86_near_indirect_branch(
        &mut self,
        guest_pc: GuestAddr,
        target: VReg,
    ) -> Result<(), LowerError> {
        let enc = self.jit_arch_enc(target)?;

        self.save_near_control_scratch();
        self.code
            .emit_bytes(&[0x48, 0x8B, 0x45, X86_STATE_PTR_AT_RBP as u8]); // mov rax, [rbp+state]

        // Load target GPR into RDX.
        match enc {
            0 => self.code.emit_bytes(&[0x48, 0x8B, 0x54, 0x24, 0x18]), // mov rdx, [rsp+24] (RAX)
            1 => self.code.emit_bytes(&[0x48, 0x8B, 0x54, 0x24, 0x08]), // mov rdx, [rsp+8]  (RCX)
            2 => self.code.emit_bytes(&[0x48, 0x8B, 0x14, 0x24]),       // mov rdx, [rsp+0]  (RDX)
            4 | 5 | 16..=31 => {
                // State-backed RSP, RBP, or APX R16..R31 in `GuestRegs.gpr[enc]`.
                self.emit_struct_mov(
                    PhysReg::Rax,
                    PhysReg::Rdx.encoding(),
                    i32::from(enc) * 8,
                    false,
                );
            }
            3 | 6..=15 => {
                let src = self.get_reg(target)?;
                let mut emitter = X86Emitter::new(&mut self.code);
                emitter.emit_mov_rr(PhysReg::Rdx, src, OpWidth::W64);
            }
            _ => {
                return Err(LowerError::InvalidOperand {
                    op: "IndirectBranch".to_string(),
                    operand: format!("invalid x86 GPR encoding {enc}"),
                });
            }
        }

        let noncanonical = if self.x86_mode16 {
            self.code.emit_bytes(&[0x0F, 0xB7, 0xD2]); // movzx edx, dx (zero-extend 16-bit IP)
            None
        } else if self.x86_mode32 {
            self.code.emit_bytes(&[0x89, 0xD2]); // mov edx, edx (zero-extend 32-bit EIP)
            None
        } else {
            self.code.emit_u8(0x52); // push rdx (preserve original at [rsp+0])
            let jcc = self.emit_mode64_canonical_check_rdx(0);
            self.code.emit_u8(0x5A); // pop rdx (flag-neutral; restores original target_pc)
            Some(jcc)
        };

        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_mr(
                PhysReg::Rax,
                X86_GUEST_EXIT_PC_OFFSET,
                PhysReg::Rdx,
                OpWidth::W64,
            );
        }
        if self.x86_instruction_retirement {
            self.code.emit_bytes(&[0x48, 0x83, 0x80]);
            self.code.emit_u32(X86_GUEST_RETIRED_COUNT_OFFSET as u32);
            self.code.emit_u8(1);
        }
        self.restore_near_control_scratch();
        self.emit_epilogue_with_ret(None);

        if let Some(deopt_jcc) = noncanonical {
            self.patch_rel32_to_current(deopt_jcc)?;
            self.code.emit_u8(0x5A); // pop extra pushed target rdx
            self.restore_near_control_scratch();
            self.emit_native_exit(guest_pc);
        }
        Ok(())
    }

    /// Lower a JIT near memory-indirect `JMP [mem]` (`FF /4`) natively,
    /// reading the target via the guest MMU before committing `exit_pc` or
    /// `retired_count`.
    pub(crate) fn emit_x86_near_indirect_branch_mem(
        &mut self,
        guest_pc: GuestAddr,
        addr: &Address,
    ) -> Result<(), LowerError> {
        if !self.jit_fault_deopt_guards || !self.mem_helpers || !addr.is_x86_state_backed_shape() {
            return Err(LowerError::UnsupportedOp {
                op: "native IndirectBranchMem requires JIT MMU helpers and state-backed address"
                    .to_string(),
            });
        }
        let width = if self.x86_mode16 {
            MemWidth::B2
        } else if self.x86_mode32 {
            MemWidth::B4
        } else {
            MemWidth::B8
        };

        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -16);
        }
        self.emit_jit_mem_op(
            guest_pc,
            true,
            None,
            Some(16),
            None,
            None,
            None,
            addr,
            width,
            SignExtend::Zero,
            16,
        )?;

        self.save_near_control_scratch();
        self.code
            .emit_bytes(&[0x48, 0x8B, 0x45, X86_STATE_PTR_AT_RBP as u8]); // mov rax, [rbp+state]
        self.code.emit_bytes(&[0x48, 0x8B, 0x54, 0x24, 0x20]); // mov rdx, [rsp+32]

        let noncanonical = (!self.x86_mode32 && !self.x86_mode16)
            .then(|| self.emit_mode64_canonical_check_rdx(0x20));

        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_mr(
                PhysReg::Rax,
                X86_GUEST_EXIT_PC_OFFSET,
                PhysReg::Rdx,
                OpWidth::W64,
            );
        }
        if self.x86_instruction_retirement {
            self.code.emit_bytes(&[0x48, 0x83, 0x80]);
            self.code.emit_u32(X86_GUEST_RETIRED_COUNT_OFFSET as u32);
            self.code.emit_u8(1);
        }
        self.restore_near_control_scratch();
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
        }
        self.emit_epilogue_with_ret(None);

        if let Some(deopt_jcc) = noncanonical {
            self.patch_rel32_to_current(deopt_jcc)?;
            self.restore_near_control_scratch();
            {
                let mut emitter = X86Emitter::new(&mut self.code);
                emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
            }
            self.emit_native_exit(guest_pc);
        }
        Ok(())
    }
}
