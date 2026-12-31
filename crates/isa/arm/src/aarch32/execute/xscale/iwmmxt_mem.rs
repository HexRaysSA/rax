//! Wireless MMX (`iwMMXt` / `iwMMXt2`) memory load/store instructions:
//! `WLDRB`, `WSTRB`, `WLDRH`, `WSTRH`, `WLDRW` (`wRd` and `cond=0xF` `wCx`),
//! `WSTRW` (`wRd` and `cond=0xF` `wCx`), `WLDRD`, `WSTRD`, and `iwMMXt2`
//! `cond=0xF` register-offset `[Rn, +/-Rm, LSL #shift]` `WLDRD` / `WSTRD`.

use crate::aarch32::cpu::{ArmMemory, MemoryError};
use crate::aarch32::execute::instructions::{ExecResult, Executor};
use crate::aarch32::profile::UnalignedModel;
use rax_model_arm::aarch32::xscale::XscaleState;
use rax_model_arm::decoder::DecodedInsn;

impl<'a, M: ArmMemory> Executor<'a, M> {
    /// Execute `LDC` / `STC` (both conditional and `cond == 0xF`) on `CP0` or `CP1`.
    pub(crate) fn exec_xscale_ldc_stc(&mut self, insn: &DecodedInsn) -> ExecResult {
        if insn.state.is_thumb() {
            return ExecResult::Undefined;
        }
        let profile = self.cpu.core_profile();
        if !profile.has_iwmmxt() || !self.cpu.xscale.iwmmxt_enabled() {
            return ExecResult::Undefined;
        }

        let raw = insn.raw;
        let is_uncond = (raw >> 28) == 0xF;
        let p = ((raw >> 24) & 1) != 0;
        let u = ((raw >> 23) & 1) != 0;
        let n = ((raw >> 22) & 1) != 0;
        let w = ((raw >> 21) & 1) != 0;
        let load = ((raw >> 20) & 1) != 0;
        let rn = ((raw >> 16) & 0xF) as usize;
        let crd = ((raw >> 12) & 0xF) as usize;
        let cp = ((raw >> 8) & 0xF) as u8;
        let imm8 = raw & 0xFF;

        // Unallocated unindexed LDC/STC (`P == 0 && W == 0`).
        if !p && !w {
            return ExecResult::Undefined;
        }
        // Writeback onto R15 is UNPREDICTABLE/Undefined.
        if (w || !p) && rn == 15 {
            return ExecResult::Undefined;
        }

        let base = self.reg(rn);

        // Compute offset and distinguish `cond == 0xF` control-reg vs `iwMMXt2` reg-offset:
        enum Target {
            WrByte(usize),
            WrHalf(usize),
            WrWord(usize),
            WrDword(usize),
            ControlWord(usize),
        }

        let (target, offset): (Target, u32) = if is_uncond {
            if cp != 1 {
                return ExecResult::Undefined;
            }
            if !n {
                // `cond == 0xF, cp == 1, N == 0`: `WLDRW` / `WSTRW` of a control register.
                // Linux saves `wCSSF`, `wCASF` and `wCGR0..wCGR3` with them.
                let exists = if load {
                    XscaleState::can_write_control(crd)
                } else {
                    self.cpu.xscale.control(crd).is_some()
                };
                if !exists {
                    return ExecResult::Undefined;
                }
                (Target::ControlWord(crd), imm8 * 4)
            } else {
                // `cond == 0xF, cp == 1, N == 1`: `iwMMXt2` register-offset `WLDRD` / `WSTRD`!
                if !profile.has_iwmmxt2() || (imm8 & 0xC0) != 0 {
                    return ExecResult::Undefined;
                }
                let rm = (imm8 & 0xF) as usize;
                if rm == 15 || ((w || !p) && rm == rn) {
                    return ExecResult::Undefined;
                }
                let shift = (imm8 >> 4) & 0x3;
                (Target::WrDword(crd), self.reg(rm) << shift)
            }
        } else {
            match (cp, n) {
                (0, false) => (Target::WrByte(crd), imm8),
                (0, true) => (Target::WrHalf(crd), imm8),
                (1, false) => (Target::WrWord(crd), imm8 * 4),
                (1, true) => (Target::WrDword(crd), imm8 * 4),
                _ => return ExecResult::Undefined,
            }
        };

        let offset_addr = if u {
            base.wrapping_add(offset)
        } else {
            base.wrapping_sub(offset)
        };
        let addr = if p { offset_addr } else { base };

        // Alignment check prior to memory access & base writeback:
        let align_mask = match target {
            Target::WrByte(_) => 0,
            Target::WrHalf(_) => 1,
            Target::WrWord(_) | Target::ControlWord(_) => 3,
            // Intel 251793-002: WLDRD/WSTRD require word (4-byte) alignment (or 8-byte when strict,
            // word-aligned 32-bit pairs in EABI/OABI structs — enforce word alignment & 3 != 0!).
            Target::WrDword(_) => 3,
        };
        if (addr & align_mask) != 0
            && (self.cpu.cp15.sctlr.a()
                || (matches!(target, Target::WrDword(_))
                    && profile.unaligned == UnalignedModel::PreV6RotateAndAlign
                    && !self.mem.linux_user_unaligned_fixup()))
        {
            if profile.is_pre_v6() {
                self.cpu.cp15.dfsr = 0x01;
                self.cpu.cp15.dfar = addr;
            }
            return ExecResult::MemoryFault(MemoryError::Unaligned(addr));
        }

        let hw_unaligned = profile.unaligned == UnalignedModel::PreV6RotateAndAlign
            && !self.mem.linux_user_unaligned_fixup();

        if load {
            match target {
                Target::WrByte(d) => match self.mem.read_byte(addr) {
                    Ok(b) => {
                        self.cpu.xscale.wr[d] = u64::from(b);
                        self.cpu.xscale.mark_mup();
                    }
                    Err(e) => return ExecResult::MemoryFault(e),
                },
                Target::WrHalf(d) => {
                    let read_addr = if hw_unaligned { addr & !1 } else { addr };
                    match self.mem.read_halfword(read_addr) {
                        Ok(h) => {
                            self.cpu.xscale.wr[d] = u64::from(h);
                            self.cpu.xscale.mark_mup();
                        }
                        Err(e) => return ExecResult::MemoryFault(e),
                    }
                }
                Target::WrWord(d) => {
                    let read_addr = if hw_unaligned { addr & !3 } else { addr };
                    match self.mem.read_word(read_addr) {
                        Ok(val) => {
                            self.cpu.xscale.wr[d] = u64::from(val);
                            self.cpu.xscale.mark_mup();
                        }
                        Err(e) => return ExecResult::MemoryFault(e),
                    }
                }
                Target::ControlWord(number) => {
                    let read_addr = if hw_unaligned { addr & !3 } else { addr };
                    match self.mem.read_word(read_addr) {
                        Ok(val) => self.cpu.xscale.set_control(number, val),
                        Err(e) => return ExecResult::MemoryFault(e),
                    }
                }
                Target::WrDword(d) => {
                    let read_addr = if hw_unaligned { addr & !3 } else { addr };
                    let lo = match self.mem.read_word(read_addr) {
                        Ok(v) => v,
                        Err(e) => return ExecResult::MemoryFault(e),
                    };
                    let hi = match self.mem.read_word(read_addr.wrapping_add(4)) {
                        Ok(v) => v,
                        Err(e) => return ExecResult::MemoryFault(e),
                    };
                    self.cpu.xscale.wr[d] = (u64::from(hi) << 32) | u64::from(lo);
                    self.cpu.xscale.mark_mup();
                }
            }
        } else {
            match target {
                Target::WrByte(d) => {
                    if let Err(e) = self.mem.write_byte(addr, self.cpu.xscale.wr[d] as u8) {
                        return ExecResult::MemoryFault(e);
                    }
                }
                Target::WrHalf(d) => {
                    let write_addr = if hw_unaligned { addr & !1 } else { addr };
                    if let Err(e) = self
                        .mem
                        .write_halfword(write_addr, self.cpu.xscale.wr[d] as u16)
                    {
                        return ExecResult::MemoryFault(e);
                    }
                }
                Target::WrWord(d) => {
                    let write_addr = if hw_unaligned { addr & !3 } else { addr };
                    if let Err(e) = self
                        .mem
                        .write_word(write_addr, self.cpu.xscale.wr[d] as u32)
                    {
                        return ExecResult::MemoryFault(e);
                    }
                }
                Target::ControlWord(number) => {
                    let write_addr = if hw_unaligned { addr & !3 } else { addr };
                    let val = self.cpu.xscale.control(number).unwrap_or_default();
                    if let Err(e) = self.mem.write_word(write_addr, val) {
                        return ExecResult::MemoryFault(e);
                    }
                }
                Target::WrDword(d) => {
                    let write_addr = if hw_unaligned { addr & !3 } else { addr };
                    let val = self.cpu.xscale.wr[d];
                    if let Err(e) = self.mem.write_word(write_addr, val as u32) {
                        return ExecResult::MemoryFault(e);
                    }
                    if let Err(e) = self
                        .mem
                        .write_word(write_addr.wrapping_add(4), (val >> 32) as u32)
                    {
                        return ExecResult::MemoryFault(e);
                    }
                }
            }
        }

        if !p || w {
            self.cpu.regs[rn] = offset_addr;
        }
        ExecResult::Continue
    }
}
