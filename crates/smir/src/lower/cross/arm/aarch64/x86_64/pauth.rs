//! Lookups of pointer authentication results, before the CPU computes them.

use rax_model_arm::aarch64::pauth_instruction::PauthModifier;

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::abi::aarch64::pauth_results::{
    A64_PAUTH_RESULT_BITS, A64PauthDestination, A64PauthLookup, A64PauthResult,
};
use crate::ir::ops::X86AluEncoding;
use crate::ir::types::{ArchReg, ArmReg, DispSize, OpWidth, VReg};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;
use crate::lower::x86_64::X86Cond;

use super::runtime_call::Position;
use super::{A64_PC_OFFSET, ACC, ADDR, Aarch64X86_64Lowerer, B0, HI, RHS, STATE};

/// Opcode of the 8-bit form of ADD.
const ADD_OPCODE: u8 = 0x00;
/// Opcode of the 8-bit form of CMP.
const CMP_OPCODE: u8 = 0x38;

fn general(number: u8) -> VReg {
    match number {
        31 => VReg::Imm(0),
        number => VReg::Arch(ArchReg::Arm(ArmReg::X(number))),
    }
}

fn operand(operand: PauthModifier) -> VReg {
    match operand {
        PauthModifier::Zero => VReg::Imm(0),
        PauthModifier::Register(number) => general(number),
        PauthModifier::Sp => VReg::Arch(ArchReg::Arm(ArmReg::Sp)),
    }
}

impl Aarch64X86_64Lowerer {
    /// Execute the pointer authentication instruction `raw`. Its result comes
    /// from the table of recorded results, or from the CPU, which records it.
    /// `target` receives the address that a branch continues at, or that of a
    /// load.
    pub(super) fn lower_recorded_pauth(
        &mut self,
        position: Position,
        raw: u32,
        lookup: A64PauthLookup,
        target: Option<VReg>,
    ) -> Result<(), LowerError> {
        let pointer = self.read_gpr(operand(lookup.pointer), ADDR)?;
        let modifier = self.read_gpr(operand(lookup.modifier), B0)?;

        // The address of the entry, as `A64PauthResults::slot` computes it.
        const { assert!(size_of::<A64PauthResult>() == 32) };
        let entry = RHS;
        let slot_bits = i64::from(lookup.slot_bits());
        let mut e = self.asm();
        e.emit_mov_rr(entry, pointer, OpWidth::W32);
        e.emit_shr_ri(entry, 2, OpWidth::W32);
        e.emit_mov_rr(ACC, modifier, OpWidth::W32);
        e.emit_shr_ri(ACC, 3, OpWidth::W32);
        e.emit_xor_rr(entry, ACC, OpWidth::W32);
        e.emit_xor_ri(entry, slot_bits, OpWidth::W32);
        e.emit_and_ri(entry, (1 << A64_PAUTH_RESULT_BITS) - 1, OpWidth::W32);
        e.emit_shl_ri(entry, 5, OpWidth::W32);
        e.emit_mov_rm(
            HI,
            STATE,
            Aarch64GuestRegs::PAUTH_RESULTS_PTR_OFFSET,
            OpWidth::W64,
        );
        e.emit_test_rr(HI, HI, OpWidth::W64);
        let mut unknown = vec![self.emit_jcc_placeholder(X86Cond::E)];

        let mut e = self.asm();
        e.emit_add_rr(entry, HI, OpWidth::W64);
        e.emit_mov_rm(
            HI,
            STATE,
            Aarch64GuestRegs::PAUTH_ENVIRONMENT_OFFSET,
            OpWidth::W64,
        );
        e.emit_or_ri(HI, i64::from(lookup.operation), OpWidth::W64);
        for (register, offset) in [
            (pointer, 0),
            (modifier, A64PauthResult::MODIFIER_OFFSET),
            (HI, A64PauthResult::OPERATION_OFFSET),
        ] {
            self.asm().emit_alu_mem_disp(
                CMP_OPCODE,
                register,
                entry,
                offset,
                DispSize::Auto,
                OpWidth::W64,
                X86AluEncoding::RegRm,
            );
            unknown.push(self.emit_jcc_placeholder(X86Cond::Ne));
        }
        self.asm()
            .emit_mov_rm(ACC, entry, A64PauthResult::VALUE_OFFSET, OpWidth::W64);
        let result = match lookup.destination {
            A64PauthDestination::Register(31) => None,
            A64PauthDestination::Register(number) => Some(general(number)),
            A64PauthDestination::Branch { .. } | A64PauthDestination::Address => target,
        };
        if lookup.destination == (A64PauthDestination::Branch { link: true }) {
            let next = position.guest_pc.wrapping_add(4);
            self.emit_mov_imm(HI, next as i64, OpWidth::W64);
            self.write_gpr(general(30), HI)?;
        }
        if let Some(result) = result {
            self.write_gpr(result, ACC)?;
        }
        self.emit_cold_path(unknown, move |s| {
            s.emit_instruction_helper(position, raw)?;
            s.emit_branch_target(target)
        });
        Ok(())
    }

    /// Copy the address that the CPU continues at after a branch to `target`.
    pub(super) fn emit_branch_target(&mut self, target: Option<VReg>) -> Result<(), LowerError> {
        let Some(target) = target else { return Ok(()) };
        self.asm()
            .emit_mov_rm(ACC, STATE, A64_PC_OFFSET, OpWidth::W64);
        self.write_gpr(target, ACC)
    }
}
