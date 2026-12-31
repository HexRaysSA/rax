//! Fault-precise native lowering for near `RET` (`C3`/`C2 imm16`) and near
//! indirect `JMP r/m` (`FF /4`) in 64-bit, 32-bit and 16-bit code.
//!
//! Each instruction validates its target (and performs any guest MMU load)
//! BEFORE mutating architectural `RSP`, writing `GuestRegs.exit_pc`, or
//! incrementing `GuestRegs.retired_count`. Any memory fault, MMIO/non-RAM hit,
//! non-canonical 64-bit target, or other target beyond the limit of CS
//! deoptimizes cleanly at the exact instruction PC with zero committed state
//! change.

use std::collections::HashMap;

use crate::regalloc::PhysReg;
use crate::{LowerError, X86_GUEST_CR4_OFFSET, X86_GUEST_EXIT_PC_OFFSET};
use rax_smir::abi::x86_64::X86_GUEST_NEAR_TARGET_LIMIT_OFFSET;
use rax_smir::ir::flags::FlagUpdate;
use rax_smir::ir::ops::{OpKind, SmirOp};
use rax_smir::ir::types::{
    Address, ArchReg, BlockId, DispSize, GuestAddr, MemWidth, OpWidth, SignExtend, SrcOperand,
    VReg, X86Reg,
};
use rax_smir::ir::{SmirBlock, Terminator, X86InstructionBytes, X86LiftMode};

use super::{X86_64Lowerer, X86Cond, X86Emitter, match_x86_stack_address};

/// Validated shape of a native near `RET` (`C3`) or `RET imm16` (`C2 iw`) block.
#[derive(Clone, Debug, PartialEq)]
pub struct X86NearReturnShape {
    pub(crate) guest_pc: GuestAddr,
    pub(crate) stack_addr: Address,
    pub(crate) width: MemWidth,
    pub(crate) stack_width: OpWidth,
    pub(crate) pop_total: i32,
    /// The block starts with the APX guard of a REX2 encoding.
    pub(crate) requires_apx: bool,
}

/// Source encoding of a near control transfer in legacy map 0.
struct NearControlSource<'a> {
    /// Operand size of the transfer. 64-bit code forces 64 bits regardless of
    /// `66h` and REX.W (Intel SDM Vol. 1 §6.4.7).
    width: MemWidth,
    /// The encoding has a REX2 prefix.
    requires_apx: bool,
    /// Opcode and operand bytes after the prefixes.
    opcode: &'a [u8],
}

impl NearControlSource<'_> {
    /// Operations of `block` after the APX guard that a REX2 encoding starts
    /// with.
    fn semantic_ops<'b>(&self, block: &'b SmirBlock) -> Option<&'b [SmirOp]> {
        if !self.requires_apx {
            return Some(&block.ops);
        }
        match block.ops.split_first() {
            Some((guard, rest)) if guard.is_x86_apx_guard() && guard.guest_pc == block.guest_pc => {
                Some(rest)
            }
            _ => None,
        }
    }
}

/// Split the exact source bytes of a near control transfer. `F0h` (`LOCK`) and
/// REX2 encodings of map 1 have no such form.
fn near_control_source(
    instruction: &X86InstructionBytes,
    lift_mode: X86LiftMode,
) -> Option<NearControlSource<'_>> {
    let mode64 = lift_mode == X86LiftMode::Mode64;
    let bytes = instruction.as_slice();
    let mut cursor = 0usize;
    let mut operand_size_override = false;
    let mut requires_apx = false;
    loop {
        match *bytes.get(cursor)? {
            0xF0 => return None,
            0x66 => operand_size_override = true,
            0xF2 | 0xF3 | 0x2E | 0x36 | 0x3E | 0x26 | 0x64 | 0x65 | 0x67 => {}
            0x40..=0x4F if mode64 => {}
            0xD5 if mode64 => {
                // REX2.M0 selects map 1.
                if bytes.get(cursor + 1)? & 0x80 != 0 {
                    return None;
                }
                requires_apx = true;
                cursor += 1;
            }
            _ => break,
        }
        cursor += 1;
    }
    let width = match (lift_mode, operand_size_override) {
        (X86LiftMode::Mode64, _) => MemWidth::B8,
        (X86LiftMode::Mode32, false) | (X86LiftMode::Mode16, true) => MemWidth::B4,
        (X86LiftMode::Mode32, true) | (X86LiftMode::Mode16, false) => MemWidth::B2,
    };
    Some(NearControlSource {
        width,
        requires_apx,
        opcode: &bytes[cursor..],
    })
}

/// Validate the exact source bytes of a near indirect `JMP r/m` (`FF /4`)
/// whose block has no operation besides an APX guard.
fn near_indirect_jmp_source_valid(
    block: &SmirBlock,
    instruction: &X86InstructionBytes,
    lift_mode: X86LiftMode,
    expect_mem: bool,
) -> bool {
    let Some(source) = near_control_source(instruction, lift_mode) else {
        return false;
    };
    matches!(source.semantic_ops(block), Some([]))
        && matches!(
            source.opcode,
            [0xFF, modrm, ..]
                if (modrm >> 3) & 7 == 4 && ((modrm >> 6) != 3) == expect_mem
        )
}

/// Validate the exact single-instruction retirement block emitted by the strict
/// x86 lifter for near `RET` (`C3`) or `RET imm16` (`C2 iw`) in Mode64, Mode32,
/// or Mode16 (including non-flat SS segmentation and 16-bit stack width).
pub fn x86_near_return_terminal_shape_valid(
    block: &SmirBlock,
    x86_instruction_bytes: &HashMap<(BlockId, GuestAddr), X86InstructionBytes>,
    lift_mode: X86LiftMode,
) -> Option<X86NearReturnShape> {
    if !block.phis.is_empty() {
        return None;
    }
    let Terminator::Return { values } = &block.terminator else {
        return None;
    };
    let [target] = values.as_slice() else {
        return None;
    };
    let instruction = x86_instruction_bytes.get(&(block.id, block.guest_pc))?;
    let source = near_control_source(instruction, lift_mode)?;
    let imm = match source.opcode {
        [0xC3] => 0,
        [0xC2, lo, hi] => u16::from_le_bytes([*lo, *hi]),
        _ => return None,
    };
    let expected_pop_total = i64::from(source.width.bytes()) + i64::from(imm);
    let rsp = VReg::Arch(ArchReg::X86(X86Reg::Rsp));

    let [load, add] = source.semantic_ops(block)? else {
        return None;
    };
    if load.x86_hint.is_some()
        || add.x86_hint.is_some()
        || load.guest_pc != block.guest_pc
        || add.guest_pc != block.guest_pc
    {
        return None;
    }

    let OpKind::Load {
        dst: loaded @ VReg::Virtual(_),
        addr,
        width,
        sign: SignExtend::Zero,
    } = &load.kind
    else {
        return None;
    };
    if loaded != target || *width != source.width {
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
        width: source.width,
        stack_width,
        pop_total: expected_pop_total as i32,
        requires_apx: source.requires_apx,
    })
}

/// Validate a single-instruction register-indirect near `JMP r` (`FF /4`)
/// terminal block.
pub fn x86_near_indirect_branch_terminal_shape_valid(
    block: &SmirBlock,
    x86_instruction_bytes: &HashMap<(BlockId, GuestAddr), X86InstructionBytes>,
    lift_mode: X86LiftMode,
) -> bool {
    if !block.phis.is_empty() {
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
        .is_some_and(|insn| near_indirect_jmp_source_valid(block, insn, lift_mode, false))
}

/// Validate a single-instruction memory-indirect near `JMP [mem]` (`FF /4`)
/// terminal block.
pub fn x86_near_indirect_branch_mem_terminal_shape_valid(
    block: &SmirBlock,
    x86_instruction_bytes: &HashMap<(BlockId, GuestAddr), X86InstructionBytes>,
    lift_mode: X86LiftMode,
) -> bool {
    if !block.phis.is_empty() {
        return false;
    }
    let Terminator::IndirectBranchMem {
        addr,
        possible_targets,
    } = &block.terminator
    else {
        return false;
    };
    possible_targets.is_empty()
        && addr.is_x86_state_backed_shape()
        && x86_instruction_bytes
            .get(&(block.id, block.guest_pc))
            .is_some_and(|insn| near_indirect_jmp_source_valid(block, insn, lift_mode, true))
}

/// Validate a near indirect `CALL` or `JMP` (`FF /2`, `FF /4`) with a 16-bit
/// target outside 64-bit code. The lifter loads the target into a virtual
/// register, so the block runs through a stack frame.
pub fn x86_staged_indirect_branch_terminal_shape_valid(
    block: &SmirBlock,
    x86_instruction_bytes: &HashMap<(BlockId, GuestAddr), X86InstructionBytes>,
    lift_mode: X86LiftMode,
) -> bool {
    let Terminator::IndirectBranch {
        target: VReg::Virtual(_),
        possible_targets,
    } = &block.terminator
    else {
        return false;
    };
    if !possible_targets.is_empty() || !block.phis.is_empty() || block.ops.is_empty() {
        return false;
    }
    x86_instruction_bytes
        .get(&(block.id, block.guest_pc))
        .and_then(|insn| near_control_source(insn, lift_mode))
        .is_some_and(|source| {
            source.width == MemWidth::B2
                && matches!(source.opcode, [0xFF, modrm, ..] if matches!((modrm >> 3) & 7, 2 | 4))
        })
}

impl X86_64Lowerer {
    // Near control transfers use RAX/RCX/RDX and only clobber status flags.
    // Stack slots from RSP upwards are RDX, RCX, status flags, guest RAX.
    pub(super) fn save_near_control_scratch(&mut self) {
        self.code.emit_u8(0x50); // push rax
        if self.take_parked_flags() {
            self.emit_push_parked_flags();
        } else if super::jit::host_supports_lahf_lm() {
            self.code.emit_bytes(&[0x9f, 0x0f, 0x90, 0xc0, 0x50]); // lahf; seto al; push rax
        } else {
            self.code.emit_u8(0x9c); // pushfq
        }
        self.code.emit_bytes(&[0x51, 0x52]); // push rcx; push rdx
    }

    pub(super) fn restore_near_control_scratch(&mut self) {
        self.code.emit_bytes(&[0x5a, 0x59]); // pop rdx; pop rcx
        if super::jit::host_supports_lahf_lm() {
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

    /// Operand width of `MOV` to and from control and debug registers. It
    /// follows the code segment and ignores the operand size prefix.
    pub(crate) fn system_register_width(&self) -> OpWidth {
        match self.x86_lift_mode() {
            X86LiftMode::Mode64 => OpWidth::W64,
            X86LiftMode::Mode32 | X86LiftMode::Mode16 => OpWidth::W32,
        }
    }

    /// Check the target in RDX. It has to be canonical in 64-bit code and within
    /// the limit of CS elsewhere, or the transfer itself raises #GP. RAX holds
    /// the state pointer, whose CR4.LA57 selects between 48 and 57 bits. Changes
    /// RCX and the flags. Returns the `rel32` position of the jump for a target
    /// that is refused.
    fn emit_near_target_check(&mut self) -> usize {
        const LA57: i64 = 1 << 12;
        if self.x86_lift_mode() != X86LiftMode::Mode64 {
            self.code.emit_bytes(&[0x48, 0x3B, 0x90]); // cmp rdx, [rax + disp32]
            self.code.emit_i32(X86_GUEST_NEAR_TARGET_LIMIT_OFFSET);
            return self.emit_jcc_placeholder(X86Cond::A);
        }
        // Bits 63:47 or 63:56 are equal exactly if they are 0 or -1.
        let rcx = PhysReg::Rcx;
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_rr(rcx, PhysReg::Rdx, OpWidth::W64);
        emitter.emit_sar_ri(rcx, 47, OpWidth::W64);
        let cr4 = X86_GUEST_CR4_OFFSET;
        emitter.emit_test_mi_disp(PhysReg::Rax, cr4, DispSize::Auto, LA57, OpWidth::W32);
        self.code.emit_bytes(&[0x74, 0x04]); // jz over the 4-byte SAR
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_sar_ri(rcx, 56 - 47, OpWidth::W64);
        emitter.emit_inc(rcx, OpWidth::W64);
        emitter.emit_cmp_ri(rcx, 1, OpWidth::W64);
        self.emit_jcc_placeholder(X86Cond::A)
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
        if shape.requires_apx {
            self.emit_x86_require_apx_guard(shape.guest_pc)?;
        }
        if shape.pop_total as u32 == shape.width.bytes()
            && self.has_stack_links(shape.width, shape.stack_width)
        {
            let pin = self.take_transfer_pin();
            self.emit_local_return(shape.width.bytes() as u8, pin);
            self.emit_return_link(shape.guest_pc, pin);
            return Ok(());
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

        self.save_near_control_scratch();
        self.emit_load_state_ptr_rax();
        self.emit_load_held_near_target();
        let noncanonical = self.emit_near_target_check();
        self.emit_adjust_guest_rsp(shape.stack_width, shape.pop_total);
        self.emit_leave_at_near_target(16);
        self.emit_refuse_near_target(noncanonical, shape.guest_pc, 16)
    }

    /// Load the word above the near control scratch into RDX. A memory access
    /// has left the target of the transfer there.
    pub(super) fn emit_load_held_near_target(&mut self) {
        X86Emitter::new(&mut self.code).emit_mov_rm(PhysReg::Rdx, PhysReg::Rsp, 0x20, OpWidth::W64);
    }

    /// Load a guest register that holds the target of a transfer into RDX. RAX
    /// holds the state pointer, and the near control scratch is on the stack.
    pub(super) fn emit_load_near_target_register(
        &mut self,
        target: VReg,
    ) -> Result<(), LowerError> {
        let index = self.jit_arch_enc(target)?;
        let (rdx, rsp) = (PhysReg::Rdx, PhysReg::Rsp);
        let source = match index {
            0 => (rsp, 0x18),
            1 => (rsp, 0x08),
            2 => (rsp, 0),
            4 | 5 | 16..=31 => (PhysReg::Rax, i32::from(index) * 8),
            _ => {
                let source = self.get_reg(target)?;
                X86Emitter::new(&mut self.code).emit_mov_rr(rdx, source, OpWidth::W64);
                return Ok(());
            }
        };
        X86Emitter::new(&mut self.code).emit_mov_rm(rdx, source.0, source.1, OpWidth::W64);
        Ok(())
    }

    /// Add `delta` to the guest stack pointer. RAX holds the state pointer. RCX
    /// and the flags are free.
    pub(super) fn emit_adjust_guest_rsp(&mut self, stack_width: OpWidth, delta: i32) {
        const GUEST_RSP: i32 = 4 * 8;
        let (rax, rcx) = (PhysReg::Rax, PhysReg::Rcx);
        let mut emitter = X86Emitter::new(&mut self.code);
        if stack_width == OpWidth::W32 {
            emitter.emit_mov_rm(rcx, rax, GUEST_RSP, OpWidth::W32);
            emitter.emit_lea(rcx, rcx, delta);
            emitter.emit_mov_rr(rcx, rcx, OpWidth::W32);
            emitter.emit_mov_mr(rax, GUEST_RSP, rcx, OpWidth::W64);
        } else {
            // A 16-bit stack pointer wraps and keeps the bits above it.
            let delta = i64::from(delta);
            emitter.emit_alu_mi_disp(0, rax, GUEST_RSP, DispSize::Auto, delta, stack_width);
        }
    }

    /// Complete the transfer to the guest PC in RDX and leave the region. RAX
    /// holds the state pointer. The near control scratch is on the stack, with
    /// `popped` bytes of the transfer above it.
    pub(super) fn emit_leave_at_near_target(&mut self, popped: i32) {
        if self.emit_jump_link(self.unpublished_retirement + 1) {
            return;
        }
        X86Emitter::new(&mut self.code).emit_mov_mr(
            PhysReg::Rax,
            X86_GUEST_EXIT_PC_OFFSET,
            PhysReg::Rdx,
            OpWidth::W64,
        );
        self.retire_near_control();
        self.restore_near_control_scratch();
        if popped != 0 {
            X86Emitter::new(&mut self.code).emit_lea(PhysReg::Rsp, PhysReg::Rsp, popped);
        }
        self.emit_chained_epilogue();
    }

    /// Target of the check at `jump`: leave the region at `guest_pc`, before the
    /// transfer. The stack is that of [`Self::emit_leave_at_near_target`].
    fn emit_refuse_near_target(
        &mut self,
        jump: usize,
        guest_pc: GuestAddr,
        popped: i32,
    ) -> Result<(), LowerError> {
        self.patch_rel32_to_current(jump)?;
        self.restore_near_control_scratch();
        if popped != 0 {
            X86Emitter::new(&mut self.code).emit_lea(PhysReg::Rsp, PhysReg::Rsp, popped);
        }
        self.emit_native_exit(guest_pc);
        Ok(())
    }

    /// Leave the region at `guest_pc` if the transfer to the target in RDX raises
    /// #GP, and continue otherwise. The registers and the stack are those of
    /// [`Self::emit_leave_at_near_target`]. Both ways restore the scratch
    /// registers.
    pub(super) fn emit_check_near_target(
        &mut self,
        guest_pc: GuestAddr,
        popped: i32,
    ) -> Result<(), LowerError> {
        let refused = self.emit_near_target_check();
        self.restore_near_control_scratch();
        self.code.emit_u8(0xE9); // jmp .canonical
        let canonical = self.code.position();
        self.code.emit_u32(0);
        self.emit_refuse_near_target(refused, guest_pc, popped)?;
        self.patch_rel32_to_current(canonical)
    }

    /// Count the transfer and the completed instructions in front of it. RAX
    /// holds the state pointer, and the guest flags are on the stack.
    fn retire_near_control(&mut self) {
        if self.x86_instruction_retirement {
            self.emit_add_retired_count(PhysReg::Rax, self.unpublished_retirement + 1);
        }
    }

    fn near_branch_pc(&self, source: BlockId) -> GuestAddr {
        self.block_guest_pcs
            .get(&source)
            .copied()
            .unwrap_or(self.guest_base)
    }

    /// Operand size of the near branch that ends `source`. Without source bytes
    /// it is the default of the code segment.
    fn near_branch_width(&self, source: BlockId, guest_pc: GuestAddr) -> MemWidth {
        let mode = self.x86_lift_mode();
        self.x86_instruction_bytes
            .get(&(source, guest_pc))
            .and_then(|instruction| near_control_source(instruction, mode))
            .map_or(
                match mode {
                    X86LiftMode::Mode64 => MemWidth::B8,
                    X86LiftMode::Mode32 => MemWidth::B4,
                    X86LiftMode::Mode16 => MemWidth::B2,
                },
                |source| source.width,
            )
    }

    /// Lower a JIT near register-indirect `JMP r` (`FF /4`) natively, setting
    /// `GuestRegs.exit_pc` and retiring only after validating canonicality.
    pub(crate) fn emit_x86_near_indirect_branch(
        &mut self,
        source: BlockId,
        target: VReg,
    ) -> Result<(), LowerError> {
        let guest_pc = self.near_branch_pc(source);
        let width = self.near_branch_width(source, guest_pc);
        if self.has_links() {
            return self.emit_register_jump_link(guest_pc, target, width);
        }
        self.save_near_control_scratch();
        self.emit_load_state_ptr_rax();
        self.emit_load_near_target_register(target)?;
        match width {
            MemWidth::B2 => self.code.emit_bytes(&[0x0F, 0xB7, 0xD2]), // movzx edx, dx
            MemWidth::B4 => self.code.emit_bytes(&[0x89, 0xD2]),       // mov edx, edx
            _ => {}
        }
        let noncanonical = self.emit_near_target_check();
        self.emit_leave_at_near_target(0);
        self.emit_refuse_near_target(noncanonical, guest_pc, 0)
    }

    /// Lower a JIT near memory-indirect `JMP [mem]` (`FF /4`) natively,
    /// reading the target via the guest MMU before committing `exit_pc` or
    /// `retired_count`.
    pub(crate) fn emit_x86_near_indirect_branch_mem(
        &mut self,
        source: BlockId,
        addr: &Address,
    ) -> Result<(), LowerError> {
        let guest_pc = self.near_branch_pc(source);
        if !self.jit_fault_deopt_guards || !self.mem_helpers || !addr.is_x86_state_backed_shape() {
            return Err(LowerError::UnsupportedOp {
                op: "native IndirectBranchMem requires JIT MMU helpers and state-backed address"
                    .to_string(),
            });
        }
        let width = self.near_branch_width(source, guest_pc);
        if self.has_links() {
            let pin = self.take_transfer_pin();
            if self.emit_lent_jump_link(guest_pc, addr, width, pin) {
                return Ok(());
            }
        }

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
        if self.has_links() {
            self.emit_held_jump_link(guest_pc);
            return Ok(());
        }

        self.save_near_control_scratch();
        self.emit_load_state_ptr_rax();
        self.emit_load_held_near_target();
        let noncanonical = self.emit_near_target_check();
        self.emit_leave_at_near_target(16);
        self.emit_refuse_near_target(noncanonical, guest_pc, 16)
    }
}

#[cfg(test)]
#[test]
fn near_return_admission_requires_the_loaded_target() {
    use rax_smir::ir::types::SourceArch;
    use rax_smir::lift::{LiftContext, x86_64::X86_64Lifter};
    let mut lift = LiftContext::new(SourceArch::X86_64);
    let f = X86_64Lifter::strict()
        .lift_function_from_slice(0x1000, &[0xc3], &mut lift)
        .unwrap();
    let mut block = f.entry_block().unwrap().clone();
    let accepts = |block: &SmirBlock| {
        x86_near_return_terminal_shape_valid(block, &f.x86_instruction_bytes, X86LiftMode::Mode64)
            .is_some()
    };
    assert!(accepts(&block));
    for values in [vec![], vec![VReg::virt(999)], vec![VReg::Imm(0)]] {
        block.terminator = Terminator::Return { values };
        assert!(!accepts(&block));
    }
}
