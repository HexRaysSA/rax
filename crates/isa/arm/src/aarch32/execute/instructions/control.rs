//! Branch, exception, and system instruction execution

use crate::aarch32::cpu::{ArmMemory, MemoryError, ProcessorMode, Psr, expand_imm_c};
use crate::aarch32::execute::instructions::*;
use rax_core::guest::Aarch32Isa;
use rax_model_arm::decoder::DecodedInsn;

impl<'a, M: ArmMemory> Executor<'a, M> {
    pub(crate) fn exec_bl(&mut self, insn: &DecodedInsn) -> ExecResult {
        // The return address is the instruction after this BL. In Thumb state
        // LR must carry bit0 = 1 so the eventual `BX LR` resumes in Thumb.
        if insn.state.is_thumb() {
            self.cpu.regs[14] = self.cpu.regs[15].wrapping_add(4) | 1;
        } else {
            self.cpu.regs[14] = self.cpu.regs[15].wrapping_add(4);
        }

        if let Some(target) = self.decode_branch_target(insn) {
            ExecResult::Branch(target)
        } else {
            ExecResult::Undefined
        }
    }

    /// Interworking indirect branch write (`BX`, `BLX Rm`, `BXJ` fallback).
    ///
    /// Per `ARM DDI 0100I` §A4.1.10, `CPSR.T = target[0]` and `PC = target & !1`
    /// (preserving `target[1]` when `target[0] == 0` so `target[1:0] == 0b10`
    /// raises an A32 PC alignment fault on fetch).
    #[inline]
    pub(crate) fn bx_write_pc(&mut self, target: u32) -> ExecResult {
        self.cpu.cpsr.t = (target & 1) != 0;
        ExecResult::Branch(target & !1)
    }

    pub(crate) fn exec_bx(&mut self, insn: &DecodedInsn) -> ExecResult {
        if let Some(m) = self.decode_reg_operand(insn, 0) {
            let target = self.reg(m);
            self.bx_write_pc(target)
        } else {
            ExecResult::Undefined
        }
    }

    /// `BXJ Rm`: Branch and Exchange Jazelle (`ARMv5TEJ+`).
    ///
    /// - Without hardware Jazelle DBX (`ARMv7`/`ARMv8`) or when disabled
    ///   (`JMCR.JE == 0`), falls back to `BX Rm` (`CPSR.J = 0`).
    /// - When `JMCR.JE == 1 && JOSCR.CV == 0`, saves `R14 = Rm`,
    ///   sets `CPSR.J = 0, CPSR.T = 0`, and branches to `Mem32[R5 - 4] & !3`
    ///   (faulting cleanly with a precise Data Abort before mutating `R14`/`CPSR`
    ///   if `[R5 - 4]` faults).
    /// - When `JMCR.JE == 1 && JOSCR.CV == 1`, enters hardware
    ///   Jazelle DBX state (`CPSR.J = 1, CPSR.T = 0, R14 = Rm, PC = Rm`).
    pub(crate) fn exec_bxj(&mut self, insn: &DecodedInsn) -> ExecResult {
        let Some(m) = self.decode_reg_operand(insn, 0) else {
            return ExecResult::Undefined;
        };
        if m == 15 {
            return ExecResult::Undefined;
        }
        let target = self.reg(m);
        if !self.cpu.core_profile().has_jazelle_dbx() {
            self.cpu.cpsr.j = false;
            return self.bx_write_pc(target);
        }

        let je = self.cpu.jazelle.enabled();
        let cv = self.cpu.jazelle.config_valid();

        if !je {
            self.cpu.cpsr.j = false;
            return self.bx_write_pc(target);
        }

        if !cv {
            let vec_addr = self.cpu.regs[5].wrapping_sub(4);
            return match crate::aarch32::execute::jazelle::stack_cache::jazelle_read_word(
                self.cpu, &self.mem, vec_addr,
            ) {
                Ok(handler) => {
                    self.cpu.jazelle.joscr |= crate::aarch32::execute::jazelle::JOSCR_CV;
                    self.cpu.regs[14] = target;
                    self.cpu.cpsr.j = false;
                    self.cpu.cpsr.t = false;
                    ExecResult::Branch(handler & !3)
                }
                Err(crate::aarch32::execute::jazelle::stack_cache::JazelleAccessError::Data {
                    addr,
                    err,
                    ..
                })
                | Err(
                    crate::aarch32::execute::jazelle::stack_cache::JazelleAccessError::Prefetch {
                        addr,
                        err,
                    },
                ) => {
                    if matches!(err, MemoryError::Unaligned(_))
                        && self.cpu.core_profile().is_pre_v6()
                    {
                        self.cpu.cp15.dfsr = 0x01;
                        self.cpu.cp15.dfar = addr;
                    }
                    ExecResult::MemoryFault(err)
                }
            };
        }

        self.cpu.cpsr.j = true;
        self.cpu.cpsr.t = false;
        self.cpu.regs[14] = target;
        ExecResult::Branch(target)
    }

    pub(crate) fn exec_blx(&mut self, insn: &DecodedInsn) -> ExecResult {
        let thumb = insn.state.is_thumb();

        if let Some(m) = self.decode_reg_operand(insn, 0) {
            // BLX Rm: target state comes from bit0 of Rm. Read the target
            // BEFORE writing LR (`blx lr`). The register form is 2 bytes in
            // Thumb, 4 in ARM.
            let target = self.reg(m);
            let ret = self.cpu.regs[15].wrapping_add(if thumb { 2 } else { 4 });
            self.cpu.regs[14] = if thumb { ret | 1 } else { ret };
            self.bx_write_pc(target)
        } else if let Some(target) = self.decode_branch_target(insn) {
            // BLX (immediate): always toggles instruction set. The 4-byte
            // encoding exists in both states.
            let ret = self.cpu.regs[15].wrapping_add(4);
            self.cpu.regs[14] = if thumb { ret | 1 } else { ret };
            if thumb {
                // Thumb → ARM: the branch target is word-aligned.
                self.cpu.cpsr.t = false;
                let align = self.cpu.regs[15].wrapping_add(4) & 3;
                ExecResult::Branch(target.wrapping_sub(align))
            } else {
                // ARM → Thumb.
                self.cpu.cpsr.t = true;
                ExecResult::Branch(target & !1)
            }
        } else {
            ExecResult::Undefined
        }
    }

    /// Thumb-1 16-bit `BL`/`BLX(1)` first halfword (`H = 0b10`, `0xF000..=0xF7FF`):
    /// `LR = PC + (SignExtend(offset_11) << 12)` (`ARM DDI 0100I` §A7.1.17).
    pub(crate) fn exec_t16_bl_prefix(&mut self, insn: &DecodedInsn) -> ExecResult {
        let offset_hi = match insn.operands.first() {
            Some(rax_model_arm::decoder::Operand::Imm(imm)) => imm.value as i32 as u32,
            _ => return ExecResult::Undefined,
        };
        let pc_read = self.cpu.regs[15].wrapping_add(4);
        self.cpu.regs[14] = pc_read.wrapping_add(offset_hi);
        ExecResult::Continue
    }

    /// Thumb-1 16-bit `BL` second halfword (`H = 0b11`, `0xF800..=0xFFFF`):
    /// `temp = next_insn_addr; PC = (LR + (offset_11 << 1)) & !1; LR = temp | 1`
    /// (`ARM DDI 0100I` §A7.1.17).
    pub(crate) fn exec_t16_bl_suffix(&mut self, insn: &DecodedInsn) -> ExecResult {
        let offset_lo = match insn.operands.first() {
            Some(rax_model_arm::decoder::Operand::Imm(imm)) => imm.value as u32,
            _ => return ExecResult::Undefined,
        };
        let next_insn = self.cpu.regs[15].wrapping_add(2);
        let target = self.cpu.regs[14].wrapping_add(offset_lo) & !1;
        self.cpu.regs[14] = next_insn | 1;
        self.cpu.cpsr.t = true;
        ExecResult::Branch(target)
    }

    /// Thumb-1 16-bit `BLX(1)` second halfword (`H = 0b01`, `0xE800..=0xEFFE` even, `ARMv5T+`):
    /// `temp = next_insn_addr; PC = (LR + (offset_11 << 1)) & !3; CPSR.T = 0; LR = temp | 1`
    /// (`ARM DDI 0100I` §A7.1.18).
    pub(crate) fn exec_t16_blx_suffix(&mut self, insn: &DecodedInsn) -> ExecResult {
        let offset_lo = match insn.operands.first() {
            Some(rax_model_arm::decoder::Operand::Imm(imm)) => imm.value as u32,
            _ => return ExecResult::Undefined,
        };
        let next_insn = self.cpu.regs[15].wrapping_add(2);
        let target = self.cpu.regs[14].wrapping_add(offset_lo) & !3;
        self.cpu.regs[14] = next_insn | 1;
        self.cpu.cpsr.t = false;
        ExecResult::Branch(target)
    }

    pub(crate) fn exec_cbz(&mut self, insn: &DecodedInsn) -> ExecResult {
        // Thumb-2 only
        let n = (insn.raw & 0x7) as usize;
        if self.reg(n) == 0 {
            if let Some(target) = self.decode_branch_target(insn) {
                return ExecResult::Branch(target);
            }
        }
        ExecResult::Continue
    }

    pub(crate) fn exec_cbnz(&mut self, insn: &DecodedInsn) -> ExecResult {
        // Thumb-2 only
        let n = (insn.raw & 0x7) as usize;
        if self.reg(n) != 0 {
            if let Some(target) = self.decode_branch_target(insn) {
                return ExecResult::Branch(target);
            }
        }
        ExecResult::Continue
    }

    pub(crate) fn exec_clrex(&mut self, _insn: &DecodedInsn) -> ExecResult {
        self.exclusive_monitor.clear();
        self.mem.clear_exclusive();
        ExecResult::Continue
    }

    // =========================================================================
    // System Operations
    // =========================================================================

    /// SVC: A1's imm24, T1's imm8.
    pub(crate) fn exec_svc(&mut self, insn: &DecodedInsn) -> ExecResult {
        let imm = if insn.state.is_thumb() {
            insn.raw & 0xFF
        } else {
            insn.raw & 0x00FF_FFFF
        };
        ExecResult::Exception(ExceptionType::SupervisorCall(imm))
    }

    pub(crate) fn exec_hvc(&mut self, insn: &DecodedInsn) -> ExecResult {
        let context = self.cpu.fp_control_context();
        let enabled = if context.have_el3 {
            self.cpu.cp15.scr & (1 << 8) != 0
        } else {
            self.cpu.cp15.hcr & (1 << 29) == 0
        };
        if !context.el2_enabled || !matches!(context.current_el, 1 | 2) || !enabled {
            return ExecResult::Exception(ExceptionType::UndefinedInstruction);
        }
        let immediate = if insn.state.is_thumb() {
            ((insn.raw >> 4) & 0xf000) | (insn.raw & 0xfff)
        } else {
            ((insn.raw >> 4) & 0xfff0) | (insn.raw & 0xf)
        };
        ExecResult::Exception(ExceptionType::HypervisorCall(immediate as u16))
    }

    pub(crate) fn exec_eret(&mut self, insn: &DecodedInsn) -> ExecResult {
        let undef = ExecResult::Exception(ExceptionType::UndefinedInstruction);
        let context = self.cpu.fp_control_context();
        let hyp = context.current_el == 2;
        // SUBS PC, LR, #0 is also allocated in Thumb-2 without EL2.
        if !insn.state.is_thumb() && !context.have_el2 && self.cpu.fp_access_context.is_none() {
            return undef;
        }
        let Some(mut saved) = self.cpu.get_current_spsr().cloned() else {
            return undef;
        };
        let target = if hyp {
            self.cpu.cp15.elr_hyp
        } else {
            self.cpu.regs[14]
        };
        if self.restore_armv8_return_status(saved.clone()) {
            return self.exception_return_branch(target);
        }
        let Some(mode) = ProcessorMode::from_bits(saved.mode) else {
            return undef;
        };
        let monitor = self.cpu.cpsr.mode == ProcessorMode::Monitor as u8;
        let ns = self.cpu.cp15.scr & 1 != 0;
        if (!context.secure && mode == ProcessorMode::Monitor)
            || (!context.secure
                && mode == ProcessorMode::Fiq
                && self.cpu.cp15.nsacr & (1 << 19) != 0)
            || (mode == ProcessorMode::Hyp && (!context.have_el2 || !ns || !(hyp || monitor)))
        {
            return undef;
        }
        if self.cpu.fp_access_context.is_none() && !context.have_el2 {
            if context.have_el3 && !context.secure {
                if self.cpu.cp15.scr & (1 << 5) == 0 {
                    saved.a = self.cpu.cpsr.a;
                }
                if self.cpu.cp15.scr & (1 << 4) == 0 {
                    saved.f = self.cpu.cpsr.f;
                }
            }
            if saved.f && self.cpu.cp15.sctlr.bits() & (1 << 27) != 0 {
                saved.f = self.cpu.cpsr.f;
            }
        }
        if monitor {
            self.cpu.set_nonsecure(ns);
        }
        self.cpu.change_mode(mode);
        self.cpu.cpsr = Psr::restored(saved.to_u32());
        self.exception_return_branch(target)
    }

    /// BKPT: A1's imm12:imm4 (bits 19:8 and 3:0), T1's imm8.
    pub(crate) fn exec_bkpt(&mut self, insn: &DecodedInsn) -> ExecResult {
        let imm = if insn.state.is_thumb() {
            insn.raw & 0xFF
        } else {
            ((insn.raw >> 4) & 0xFFF0) | (insn.raw & 0xF)
        };
        ExecResult::Exception(ExceptionType::Breakpoint(imm as u16))
    }

    /// MRS: A1 keeps Rd in bits 15:12 and R in bit 22, T1 Rd in 11:8 and
    /// R in 20.
    pub(crate) fn exec_mrs(&mut self, insn: &DecodedInsn) -> ExecResult {
        let (d, r) = if insn.state.is_thumb() {
            (((insn.raw >> 8) & 0xF) as usize, (insn.raw >> 20) & 1)
        } else {
            (((insn.raw >> 12) & 0xF) as usize, (insn.raw >> 22) & 1)
        };

        let value = if r != 0 {
            if let Some(spsr) = self.cpu.get_current_spsr() {
                spsr.to_u32() & self.cpu.readable_spsr_bits()
            } else {
                return ExecResult::Undefined;
            }
        } else {
            self.cpu.cpsr.to_u32() & !Psr::EXECUTION_STATE
        };

        self.cpu.regs[d] = value;
        ExecResult::Continue
    }

    /// MSR: A1 (immediate) and A1 (register) keep R in bit 22, the mask in
    /// bits 19:16, and Rn in 3:0; T1 (register only) R in bit 20, the mask
    /// in 11:8, and Rn in 19:16.
    pub(crate) fn exec_msr(&mut self, insn: &DecodedInsn) -> ExecResult {
        if insn.state.is_thumb() {
            let r = (insn.raw >> 20) & 1;
            let mask = (insn.raw >> 8) & 0xF;
            let value = self.reg(((insn.raw >> 16) & 0xF) as usize);
            if r != 0 {
                self.write_current_spsr_by_mask(value, mask);
            } else {
                return self.write_cpsr_by_mask(value, mask);
            }
            return ExecResult::Continue;
        }
        let r = (insn.raw >> 22) & 1;
        let mask = (insn.raw >> 16) & 0xF;

        let value = if (insn.raw >> 25) & 1 != 0 {
            let imm12 = insn.raw & 0xFFF;
            expand_imm_c(imm12, self.cpu.cpsr.c).0
        } else {
            let n = (insn.raw & 0xF) as usize;
            self.reg(n)
        };

        if r != 0 {
            self.write_current_spsr_by_mask(value, mask);
        } else {
            return self.write_cpsr_by_mask(value, mask);
        }

        ExecResult::Continue
    }

    /// Execute IT (If-Then) instruction (Thumb-2).
    ///
    /// IT{x{y{z}}} cond
    ///
    /// Sets up IT state for conditional execution of up to 4 following instructions.
    /// The condition and mask determine which instructions execute and which are skipped.
    pub(crate) fn exec_it(&mut self, insn: &DecodedInsn) -> ExecResult {
        // IT instruction encoding (16-bit Thumb):
        // Bits 7:4 = firstcond (base condition code)
        // Bits 3:0 = mask (determines T/E pattern)
        let firstcond = ((insn.raw >> 4) & 0xF) as u8;
        let mask = (insn.raw & 0xF) as u8;

        // Mask of 0 is not allowed (would be NOP)
        if mask == 0 {
            return ExecResult::Undefined;
        }

        // Set IT state in CPSR
        self.cpu.cpsr.set_it_state(firstcond, mask);

        ExecResult::Continue
    }

    // =========================================================================
    // Coprocessor Operations
    // =========================================================================

    /// Whether SETEND exists in the current mode. SCTLR.SED disables it on
    /// ARMv8, and HSCTLR.SED does in Hyp mode.
    pub(crate) fn has_setend(&self) -> bool {
        let control = if self.cpu.cpsr.mode == ProcessorMode::Hyp as u8 {
            &self.cpu.cp15.hsctlr
        } else {
            &self.cpu.cp15.sctlr
        };
        !(control.sed() && self.cpu.core_profile().isa == Aarch32Isa::V8A32)
    }

    /// SETEND (ARMv6): the byte order of data accesses. A1 has E in bit 9
    /// and T1 in bit 3.
    pub(crate) fn exec_setend(&mut self, insn: &DecodedInsn) -> ExecResult {
        if !self.has_setend() {
            return ExecResult::Exception(ExceptionType::UndefinedInstruction);
        }
        let e_bit = if insn.state.is_thumb() { 3 } else { 9 };
        self.cpu.cpsr.e = insn.raw >> e_bit & 1 != 0;
        ExecResult::Continue
    }

    /// CPS: change processor state (ARMv6). NOP in user mode. A1 keeps imod
    /// in bits 19:18, M in 17, and A, I, F in 8:6; T2 imod in 10:9, M in
    /// 8, and A, I, F in 7:5; both the mode in 4:0. T1 has im (imod 1:im)
    /// in bit 4 and A, I, F in 2:0, and no mode.
    pub(crate) fn exec_cps(&mut self, insn: &DecodedInsn) -> ExecResult {
        if self.cpu.is_user_or_system() && self.cpu.cpsr.mode == ProcessorMode::User as u8 {
            return ExecResult::Continue;
        }
        let raw = insn.raw;
        let (imod, m, aif) = if insn.state.is_thumb() && insn.size == 2 {
            (0b10 | (raw >> 4) & 1, 0, 0)
        } else if insn.state.is_thumb() {
            ((raw >> 9) & 0x3, (raw >> 8) & 1, 5)
        } else {
            ((raw >> 18) & 0x3, (raw >> 17) & 1, 6)
        };
        let mode_bits = (raw & 31) as u8;
        if m != 0 && self.cpu.configured_hyp_control_write_unavailable(mode_bits) {
            return ExecResult::Undefined;
        }
        let (a, i, f) = (
            (raw >> (aif + 2)) & 1,
            (raw >> (aif + 1)) & 1,
            (raw >> aif) & 1,
        );
        match imod {
            0b10 => {
                // CPSIE: enable = clear mask bits
                if a == 1 {
                    self.cpu.cpsr.a = false;
                }
                if i == 1 {
                    self.cpu.cpsr.i = false;
                }
                if f == 1 {
                    self.cpu.cpsr.f = false;
                }
            }
            0b11 => {
                // CPSID: disable = set mask bits
                if a == 1 {
                    self.cpu.cpsr.a = true;
                }
                if i == 1 {
                    self.cpu.cpsr.i = true;
                }
                if f == 1 {
                    self.cpu.cpsr.f = true;
                }
            }
            _ => {}
        }
        if m == 1 {
            if let Some(mode) = ProcessorMode::from_bits(mode_bits) {
                self.cpu.change_mode(mode);
            }
        }
        ExecResult::Continue
    }
}
