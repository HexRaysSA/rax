//! Pointer authentication: lookups of recorded results in regions with a table
//! of them, and full guest-state helper calls under the identity-map trampoline.

use rax_model_arm::aarch64::pauth_instruction::PauthModifier;

use super::fast_tlb::{FastTlbAccess, SlowBranchKind};
use super::operand_table::Operand;
use super::*;
use crate::abi::aarch64::Aarch64GuestRegs;
use crate::abi::aarch64::pauth_results::{
    A64_PAUTH_RESULT_BITS, A64PauthDestination, A64PauthLookup, A64PauthResult,
};

/// An instruction whose result native code looks up before the CPU computes it.
#[derive(Clone, Copy, Debug)]
pub(super) struct RecordedPauth {
    raw: u32,
    lookup: A64PauthLookup,
    /// The value that receives the address of a branch or a load.
    target: Option<VReg>,
}

impl RecordedPauth {
    pub(super) fn of(raw: u32, target: Option<VReg>) -> Option<Self> {
        let lookup = A64PauthLookup::of(raw)?;
        Some(Self {
            raw,
            lookup,
            target,
        })
    }

    fn general(number: u8) -> VReg {
        match number {
            31 => VReg::Imm(0),
            number => VReg::Arch(ArchReg::Arm(ArmReg::X(number))),
        }
    }

    fn operand(operand: PauthModifier) -> VReg {
        match operand {
            PauthModifier::Zero => VReg::Imm(0),
            PauthModifier::Register(number) => Self::general(number),
            PauthModifier::Sp => VReg::Arch(ArchReg::Arm(ArmReg::Sp)),
        }
    }

    fn pointer(&self) -> VReg {
        Self::operand(self.lookup.pointer)
    }

    fn modifier(&self) -> VReg {
        Self::operand(self.lookup.modifier)
    }

    /// What receives the result.
    fn result(&self) -> Option<VReg> {
        match self.lookup.destination {
            A64PauthDestination::Register(31) => None,
            A64PauthDestination::Register(number) => Some(Self::general(number)),
            A64PauthDestination::Branch { .. } | A64PauthDestination::Address => self.target,
        }
    }

    /// X30 of a branch with link.
    fn link(&self) -> Option<VReg> {
        let links = self.lookup.destination == A64PauthDestination::Branch { link: true };
        links.then(|| Self::general(30))
    }

    /// The registers that the lookup names.
    pub(super) fn operands(&self) -> impl Iterator<Item = Operand> {
        let read = [self.pointer(), self.modifier()]
            .into_iter()
            .filter(|register| !matches!(register, VReg::Imm(_)))
            .map(|register| (register, false));
        let written = [self.result(), self.link()].into_iter().flatten();
        read.chain(written.map(|register| (register, true)))
    }
}

impl Aarch64Lowerer {
    /// Execute an instruction with a recorded result. If the table has none for
    /// its operands, the CPU executes and records it. Keeps NZCV.
    pub(super) fn lower_recorded_pauth(
        &mut self,
        guest_pc: u64,
        recorded: RecordedPauth,
    ) -> Result<(), LowerError> {
        const { assert!(size_of::<A64PauthResult>() == 32) };
        let results = Aarch64GuestRegs::PAUTH_RESULTS_PTR_OFFSET as u32 / 8;
        let environment = Aarch64GuestRegs::PAUTH_ENVIRONMENT_OFFSET as u32 / 8;
        let operands = recorded.operands().map(|(register, _)| register);
        let avoid = self.physical_registers(operands);
        let scratches = self.take_scratches(&avoid, 3, true)?;
        let [entry, field, value] = [0, 1, 2].map(|index| scratches.registers[index]);
        let stack_bytes = scratches.stack_bytes();
        let mut unknown = Vec::with_capacity(4);
        let mut leave_unless_zero = |this: &mut Self| {
            unknown.push((this.code.position(), SlowBranchKind::Cbnz(field)));
            this.emit(0xb500_0000 | u32::from(field)); // cbnz field, <unknown>
        };

        // The offset of the entry `A64PauthResults::slot`.
        let pointer = self.emit_stored_register(field, recorded.pointer(), stack_bytes)?;
        self.emit_bitfield(entry, pointer, 0b10, 2, 63, OpWidth::W64)?;
        let modifier = self.emit_stored_register(field, recorded.modifier(), stack_bytes)?;
        // eor entry, entry, modifier, lsr #3
        self.emit_logic_shifted(entry, entry, modifier, 0b10, false, 0b01, 3, OpWidth::W64)?;
        let slot_bits = i64::from(recorded.lookup.slot_bits());
        self.emit_mov_imm(field, slot_bits, OpWidth::W64)?;
        self.emit_logic_reg_n(entry, entry, field, 0b10, false, OpWidth::W64)?;
        // ubfiz entry, entry, #5, #A64_PAUTH_RESULT_BITS
        let last_bit = A64_PAUTH_RESULT_BITS - 1;
        self.emit_bitfield(entry, entry, 0b10, 64 - 5, last_bit, OpWidth::W64)?;
        self.emit_ldst_unsigned(field, A64_STATE_REG, 3, 0b01, results);
        let no_table = (self.code.position(), SlowBranchKind::Cbz(field));
        self.emit(0xb400_0000 | u32::from(field)); // cbz field, <unknown>
        self.emit_addsub_reg(entry, entry, field, false, false, OpWidth::W64)?;

        for (register, offset) in [
            (recorded.pointer(), 0),
            (recorded.modifier(), A64PauthResult::MODIFIER_OFFSET),
        ] {
            self.emit_ldst_unsigned(field, entry, 3, 0b01, offset as u32 / 8);
            let operand = self.emit_stored_register(value, register, stack_bytes)?;
            self.emit_logic_reg_n(field, field, operand, 0b10, false, OpWidth::W64)?;
            leave_unless_zero(self);
        }
        let operation = A64PauthResult::OPERATION_OFFSET as u32 / 8;
        self.emit_ldst_unsigned(field, entry, 3, 0b01, operation);
        self.emit_ldst_unsigned(value, A64_STATE_REG, 3, 0b01, environment);
        self.emit_logic_reg_n(field, field, value, 0b10, false, OpWidth::W64)?;
        // The low byte of the environment is 0.
        let operation = i64::from(recorded.lookup.operation);
        self.emit_addsub_imm(field, field, operation, true, false, OpWidth::W64)?;
        leave_unless_zero(self);
        unknown.push(no_table);

        if let Some(result) = recorded.result() {
            let value = A64PauthResult::VALUE_OFFSET as u32 / 8;
            self.emit_ldst_unsigned(field, entry, 3, 0b01, value);
            self.emit_deliver_loaded(field, result, stack_bytes)?;
        }
        if let Some(link) = recorded.link() {
            let next = guest_pc.wrapping_add(4);
            self.emit_mov_imm(field, next as i64, OpWidth::W64)?;
            self.emit_deliver_loaded(field, link, stack_bytes)?;
        }
        let helper = FastTlbAccess::Instruction {
            raw: recorded.raw,
            target: recorded.target,
        };
        self.finish_inline_access(guest_pc, &Address::Absolute(0), unknown, scratches, helper);
        Ok(())
    }

    /// Enable only with `Aarch64PauthRuntime::run` or an equivalent scoped ABI.
    pub fn set_pauth_helpers(&mut self, enabled: bool) {
        self.pauth_helpers = enabled;
    }

    pub(super) fn emit_pauth_control_exit(&mut self) -> Result<(), LowerError> {
        self.emit_push_scratch(9);
        self.emit_mov_imm(9, A64_EXIT_VALID, OpWidth::W64)?;
        self.emit_ldst_unsigned(9, A64_STATE_REG, 3, 0, A64_GUEST_EXIT_FLAGS_OFFSET / 8);
        self.emit_pop_scratch(9);
        self.emit(0xd65f_03c0);
        Ok(())
    }

    fn pauth_spill(&mut self) -> Result<(), LowerError> {
        self.emit_mem_helper_spill()?;
        if self.pauth_fp_helpers && !self.mem_helper_fp_state {
            self.emit_simd_spill_all();
            self.emit_sysreg(9, ArmReg::Fpcr, true)?;
            self.emit_ldst_unsigned(
                9,
                A64_STATE_REG,
                3,
                0,
                Aarch64GuestRegs::FPCR_OFFSET as u32 / 8,
            );
            self.emit_sysreg(9, ArmReg::Fpsr, true)?;
            self.emit_ldst_unsigned(
                9,
                A64_STATE_REG,
                3,
                0,
                Aarch64GuestRegs::FPSR_OFFSET as u32 / 8,
            );
            self.emit_ldst_unsigned(
                9,
                A64_STATE_REG,
                3,
                1,
                Aarch64GuestRegs::HOST_FPCR_OFFSET as u32 / 8,
            );
            self.emit_sysreg(9, ArmReg::Fpcr, false)?;
            self.emit_mov_imm(9, 0, OpWidth::W64)?;
            self.emit_sysreg(9, ArmReg::Fpsr, false)?;
        }
        Ok(())
    }

    fn pauth_reload(&mut self) -> Result<(), LowerError> {
        if self.pauth_fp_helpers && !self.mem_helper_fp_state {
            self.emit_simd_reload_all();
            self.emit_ldst_unsigned(
                9,
                A64_STATE_REG,
                3,
                1,
                Aarch64GuestRegs::FPCR_OFFSET as u32 / 8,
            );
            self.emit_sysreg(9, ArmReg::Fpcr, false)?;
            self.emit_ldst_unsigned(
                9,
                A64_STATE_REG,
                3,
                1,
                Aarch64GuestRegs::FPSR_OFFSET as u32 / 8,
            );
            self.emit_sysreg(9, ArmReg::Fpsr, false)?;
        }
        self.emit_mem_helper_reload()
    }

    pub(super) fn lower_pauth_helper(
        &mut self,
        phase: u64,
        raw: u32,
        pc: u64,
        features: u64,
    ) -> Result<(), LowerError> {
        if !self.pauth_helpers {
            return Err(LowerError::UnsupportedOp {
                op: "AArch64 PAuth scoped helper ABI is disabled".into(),
            });
        }
        self.pauth_spill()?;
        self.emit_ldst_unsigned(
            9,
            A64_STATE_REG,
            3,
            1,
            Aarch64GuestRegs::PAUTH_FN_OFFSET as u32 / 8,
        );
        let absent = self.code.position();
        self.emit(0xb400_0009); // cbz x9, absent
        self.emit_push_scratch(30); // host trampoline LR, not guest X30
        self.emit_mov_reg(0, A64_STATE_REG, OpWidth::W64)?;
        self.emit_mov_imm(1, phase as i64, OpWidth::W64)?;
        self.emit_mov_imm(2, i64::from(raw), OpWidth::W64)?;
        self.emit_mov_imm(3, pc as i64, OpWidth::W64)?;
        self.emit_mov_imm(4, features as i64, OpWidth::W64)?;
        self.emit_blr_reg(9);
        self.emit_pop_scratch(30);
        let failed = self.code.position();
        self.emit(0xb400_0000); // cbz x0, failed
        self.pauth_reload()?;
        let done = self.code.position();
        self.emit(0x1400_0000);
        self.patch_compare_branch_to_current(failed, 0, false)?;
        self.pauth_reload()?;
        // The helper has already recorded the exact fault/limit PC and exit.
        self.emit(0xd65f_03c0);
        self.patch_compare_branch_to_current(absent, 9, false)?;
        self.pauth_reload()?;
        self.emit_native_exit(pc)?;
        self.patch_branch_to_current(done)
    }
}
