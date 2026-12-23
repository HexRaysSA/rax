//! Register file and banked-register access

use crate::aarch32::cpu::{ArmMemory, ProcessorMode, Psr, compute_n_flag, compute_z_flag};
use crate::aarch32::execute::instructions::*;
use rax_model_arm::decoder::DecodedInsn;

impl<'a, M: ArmMemory> Executor<'a, M> {
    /// Architectural `ALUWritePC` (`ARM DDI 0406C.d` §A2.3.2 / `ARM DDI 0100I` §A2.4.2):
    /// - In Thumb state: always stays in Thumb (`CPSR.T = 1`) and masks `& !1`.
    /// - In ARM state on `ARMv7+` (`alu_pc_interworks()`): interworks (`BXWritePC`).
    /// - In ARM state on `ARMv4..=ARMv6K`: never interworks (`CPSR.T = 0`) and masks `& !3`.
    #[inline]
    pub(crate) fn alu_write_pc(&mut self, value: u32) -> ExecResult {
        if self.cpu.cpsr.t {
            ExecResult::Branch(value & !1)
        } else if self.cpu.core_profile().alu_pc_interworks() {
            if (value & 1) != 0 {
                self.cpu.cpsr.t = true;
                ExecResult::Branch(value & !1)
            } else {
                ExecResult::Branch(value)
            }
        } else {
            ExecResult::Branch(value & !3)
        }
    }

    /// Set register value, handling PC writes as branches (`ALUWritePC`).
    #[inline]
    pub(crate) fn set_reg(&mut self, r: usize, value: u32) -> ExecResult {
        if r == 15 {
            self.alu_write_pc(value)
        } else {
            self.cpu.regs[r] = value;
            ExecResult::Continue
        }
    }

    /// Set register value, with S bit handling for PC (exception return).
    pub(crate) fn set_reg_with_s(&mut self, r: usize, value: u32, s_bit: bool) -> ExecResult {
        let r = crate::aarch32::cpu::aarch32_reg_index(r);
        if r == 15 {
            if s_bit && !self.cpu.is_user_or_system() {
                if !self.exception_return_mode_admitted(self.current_spsr_bits()) {
                    return ExecResult::Undefined;
                }
                // Exception return
                self.exception_return();
                return self.exception_return_branch(value);
            }
            self.alu_write_pc(value)
        } else {
            self.cpu.regs[r] = value;
            ExecResult::Continue
        }
    }

    pub(crate) fn read_user_bank_reg(&self, r: usize) -> u32 {
        match r {
            8..=12 if ProcessorMode::from_bits(self.cpu.cpsr.mode) == Some(ProcessorMode::Fiq) => {
                self.cpu.regs_usr_high[r - 8]
            }
            13 => self.cpu.regs_usr[0],
            14 => self.cpu.regs_usr[1],
            15 => self.cpu.get_pc(),
            _ => self.cpu.regs[r],
        }
    }

    pub(crate) fn write_user_bank_reg(&mut self, r: usize, value: u32) {
        match r {
            8..=12 if ProcessorMode::from_bits(self.cpu.cpsr.mode) == Some(ProcessorMode::Fiq) => {
                self.cpu.regs_usr_high[r - 8] = value;
            }
            13 => self.cpu.regs_usr[0] = value,
            14 => self.cpu.regs_usr[1] = value,
            _ => self.cpu.regs[r] = value,
        }
    }

    /// Update APSR flags for logical operations (N, Z, C from shifter).
    pub(crate) fn set_flags_logical(&mut self, result: u32) {
        self.cpu.cpsr.n = compute_n_flag(result);
        self.cpu.cpsr.z = compute_z_flag(result);
        self.cpu.cpsr.c = self.cpu.carry_out;
    }

    /// Update APSR flags for arithmetic operations (N, Z, C, V).
    pub(crate) fn set_flags_arithmetic(&mut self, result: u32) {
        self.cpu.cpsr.n = compute_n_flag(result);
        self.cpu.cpsr.z = compute_z_flag(result);
        self.cpu.cpsr.c = self.cpu.carry_out;
        self.cpu.cpsr.v = self.cpu.overflow;
    }

    pub(crate) fn write_current_spsr_by_mask(&mut self, value: u32, mask: u32) {
        let features = self.cpu.pstate_features;
        let profile = self.cpu.core_profile();
        let have_it = self.cpu.supports_thumb2();
        if let Some(spsr) = self.cpu.get_current_spsr_mut() {
            if (mask & 8) != 0 {
                spsr.n = (value >> 31) != 0;
                spsr.z = ((value >> 30) & 1) != 0;
                spsr.c = ((value >> 29) & 1) != 0;
                spsr.v = ((value >> 28) & 1) != 0;
                if profile.has_edsp() {
                    spsr.q = ((value >> 27) & 1) != 0;
                }
                if profile.has_jazelle_dbx() {
                    spsr.j = ((value >> 24) & 1) != 0;
                }
                if have_it {
                    spsr.it_state = (spsr.it_state & !3) | ((value >> 25) & 3) as u8;
                }
            }
            if (mask & 4) != 0 {
                if profile.has_v6_media() {
                    spsr.ge = ((value >> 16) & 0xF) as u8;
                }
                if !features.is_empty() {
                    spsr.il = value & (1 << 20) != 0;
                    spsr.pan = value & (1 << 22) != 0;
                }
                if features.contains(rax_model_arm::common::features::ArmFeatures::SSBS) {
                    spsr.ssbs = value & (1 << 23) != 0;
                }
                if features.contains(rax_model_arm::common::features::ArmFeatures::DIT) {
                    spsr.dit = value & (1 << 21) != 0;
                }
            }
            if (mask & 2) != 0 {
                if have_it {
                    spsr.it_state = (spsr.it_state & 3) | (((value >> 10) & 63) << 2) as u8;
                }
                if profile.has_v6_media() {
                    spsr.e = ((value >> 9) & 1) != 0;
                    spsr.a = ((value >> 8) & 1) != 0;
                }
            }
            if (mask & 1) != 0 {
                spsr.i = ((value >> 7) & 1) != 0;
                spsr.f = ((value >> 6) & 1) != 0;
                if profile.has_thumb1() {
                    spsr.t = ((value >> 5) & 1) != 0;
                }
                spsr.mode = (value & 0x1F) as u8;
            }
        }
    }

    pub(crate) fn write_cpsr_by_mask(&mut self, value: u32, mask: u32) -> ExecResult {
        let profile = self.cpu.core_profile();
        let new_mode = (value & 31) as u8;
        if mask & 1 != 0
            && self.cpu.is_privileged()
            && self.cpu.configured_hyp_control_write_unavailable(new_mode)
        {
            return ExecResult::Undefined;
        }
        if (mask & 8) != 0 {
            self.cpu.cpsr.n = (value >> 31) != 0;
            self.cpu.cpsr.z = ((value >> 30) & 1) != 0;
            self.cpu.cpsr.c = ((value >> 29) & 1) != 0;
            self.cpu.cpsr.v = ((value >> 28) & 1) != 0;
            if profile.has_edsp() {
                self.cpu.cpsr.q = ((value >> 27) & 1) != 0;
            }
        }
        // CPSRWriteByInstr: GE[3:0] at any privilege (ARMv6+).
        if (mask & 4) != 0 {
            if profile.has_v6_media() {
                self.cpu.cpsr.ge = ((value >> 16) & 0xF) as u8;
            }
            use rax_model_arm::common::features::ArmFeatures;
            if self.cpu.pstate_features.contains(ArmFeatures::SSBS) {
                self.cpu.cpsr.ssbs = value & (1 << 23) != 0;
            }
            if !self.cpu.pstate_features.is_empty() && self.cpu.is_privileged() {
                self.cpu.cpsr.pan = value & (1 << 22) != 0;
            }
            if self.cpu.pstate_features.contains(ArmFeatures::DIT) {
                self.cpu.cpsr.dit = value & (1 << 21) != 0;
            }
        }
        if (mask & 2) != 0 && profile.has_v6_media() {
            self.cpu.cpsr.e = ((value >> 9) & 1) != 0;
            if self.cpu.is_privileged() {
                self.cpu.cpsr.a = ((value >> 8) & 1) != 0;
            }
        }
        if (mask & 1) != 0 && self.cpu.is_privileged() {
            self.cpu.cpsr.i = ((value >> 7) & 1) != 0;
            self.cpu.cpsr.f = ((value >> 6) & 1) != 0;

            if let Some(mode) = ProcessorMode::from_bits(new_mode) {
                let mode_supported = !profile.is_pre_v6()
                    || !matches!(mode, ProcessorMode::Monitor | ProcessorMode::Hyp);
                if mode_supported && self.cpu.cpsr.mode != mode as u8 {
                    self.cpu.change_mode(mode);
                }
            }
        }
        ExecResult::Continue
    }

    pub(crate) fn set_banked_sp(&mut self, mode_bits: u8, value: u32) {
        if mode_bits == self.cpu.cpsr.mode {
            self.cpu.regs[13] = value;
            return;
        }
        match ProcessorMode::from_bits(mode_bits) {
            Some(ProcessorMode::User) | Some(ProcessorMode::System) => {
                self.cpu.regs_usr[0] = value;
            }
            Some(ProcessorMode::Fiq) => self.cpu.regs_fiq[5] = value,
            Some(ProcessorMode::Irq) => self.cpu.regs_irq[0] = value,
            Some(ProcessorMode::Supervisor) => self.cpu.regs_svc[0] = value,
            Some(ProcessorMode::Monitor) => self.cpu.regs_mon[0] = value,
            Some(ProcessorMode::Abort) => self.cpu.regs_abt[0] = value,
            Some(ProcessorMode::Undefined) => self.cpu.regs_und[0] = value,
            Some(ProcessorMode::Hyp) => self.cpu.sp_hyp = value,
            _ => self.cpu.regs[13] = value,
        }
    }

    /// Raw bits of the current mode's SPSR (CPSR if none).
    pub(crate) fn current_spsr_bits(&self) -> u32 {
        match ProcessorMode::from_bits(self.cpu.cpsr.mode) {
            Some(ProcessorMode::Fiq) => self.cpu.spsr_fiq.to_u32(),
            Some(ProcessorMode::Irq) => self.cpu.spsr_irq.to_u32(),
            Some(ProcessorMode::Supervisor) => self.cpu.spsr_svc.to_u32(),
            Some(ProcessorMode::Monitor) => self.cpu.spsr_mon.to_u32(),
            Some(ProcessorMode::Abort) => self.cpu.spsr_abt.to_u32(),
            Some(ProcessorMode::Undefined) => self.cpu.spsr_und.to_u32(),
            Some(ProcessorMode::Hyp) => self.cpu.spsr_hyp.to_u32(),
            _ => self.cpu.cpsr.to_u32(),
        }
    }

    /// Write CPSR including the mode field (exception-return semantics).
    pub(crate) fn write_cpsr_all(&mut self, mut value: u32) {
        if self.cpu.core_profile().is_pre_v6() {
            value &= self.cpu.core_profile().psr_implemented_mask();
        }
        if self.restore_armv8_return_status(Psr::from_u32(value)) {
            return;
        }
        let new_mode = (value & 0x1F) as u8;
        if let Some(mode) = ProcessorMode::from_bits(new_mode) {
            if self.cpu.cpsr.mode == ProcessorMode::Monitor as u8 {
                self.cpu.set_nonsecure(self.cpu.cp15.scr & 1 != 0);
            }
            self.cpu.change_mode(mode);
        }
        self.cpu.cpsr = Psr::from_u32(value);
    }

    // =========================================================================
    // AArch32 media / DSP (A32 encodings; operation derived from the raw word)
    // =========================================================================

    /// (Rd, Rn, Rm) for 3-register media ops (A32 / T32 layouts).
    pub(crate) fn media_regs(&self, insn: &DecodedInsn) -> (usize, usize, usize) {
        let raw = insn.raw;
        if insn.state.is_thumb() {
            (
                ((raw >> 8) & 0xF) as usize,
                ((raw >> 16) & 0xF) as usize,
                (raw & 0xF) as usize,
            )
        } else {
            (
                ((raw >> 12) & 0xF) as usize,
                ((raw >> 16) & 0xF) as usize,
                (raw & 0xF) as usize,
            )
        }
    }

    /// (Rd, Ra, Rm, Rn) for 4-register DSP multiplies (A32 / T32 layouts).
    pub(crate) fn dsp4_regs(&self, insn: &DecodedInsn) -> (usize, usize, usize, usize) {
        let raw = insn.raw;
        if insn.state.is_thumb() {
            (
                ((raw >> 8) & 0xF) as usize,  // Rd = hw2[11:8]
                ((raw >> 12) & 0xF) as usize, // Ra = hw2[15:12]
                (raw & 0xF) as usize,         // Rm = hw2[3:0]
                ((raw >> 16) & 0xF) as usize, // Rn = hw1[3:0]
            )
        } else {
            (
                ((raw >> 16) & 0xF) as usize, // Rd = bits[19:16]
                ((raw >> 12) & 0xF) as usize, // Ra = bits[15:12]
                ((raw >> 8) & 0xF) as usize,  // Rm = bits[11:8]
                (raw & 0xF) as usize,         // Rn = bits[3:0]
            )
        }
    }
}
