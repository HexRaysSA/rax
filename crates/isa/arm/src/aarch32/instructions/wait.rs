//! Standalone WFE, WFI, SEV and SEVL admission after the predicate.

use super::*;
use rax_core::guest::Aarch32Isa;

impl<M: ArmMemory> Executor<'_, M> {
    pub(super) fn standalone_wait_hint(
        &mut self,
        insn: &DecodedInsn,
        interrupt_pending: bool,
        interrupt_unmasked: bool,
    ) -> Option<ExecResult> {
        if self.cpu.fp_access_context.is_some() {
            return None; // The enclosing PE handles its wait and event state.
        }
        if self.cpu.core_profile().is_pre_v6() {
            // In ARMv4/ARMv5, A32 0x_320_F0xx is an MSR immediate with empty field mask (NOP);
            // Thumb-1 0xBFxx was already rejected by admit_pre_v6_unconditional.
            return match insn.mnemonic {
                Mnemonic::WFE
                | Mnemonic::WFI
                | Mnemonic::SEV
                | Mnemonic::SEVL
                | Mnemonic::YIELD
                | Mnemonic::NOP
                | Mnemonic::HINT => Some(ExecResult::Continue),
                _ => None,
            };
        }
        let wfe = insn.mnemonic == Mnemonic::WFE;
        let sev = insn.mnemonic == Mnemonic::SEV;
        if wfe || sev {
            match self.cpu.configured_fp_isa {
                Some(Aarch32Isa::V6T2) => return Some(ExecResult::Continue),
                Some(Aarch32Isa::V6) => return Some(ExecResult::Undefined),
                Some(Aarch32Isa::V6K) if insn.state.is_thumb() => {
                    return Some(ExecResult::Undefined);
                }
                _ => {}
            }
        }
        match insn.mnemonic {
            Mnemonic::SEV | Mnemonic::SEVL => {
                let local = !sev;
                if sev || self.cpu.configured_fp_isa == Some(Aarch32Isa::V8A32) {
                    self.cpu.send_event(local);
                }
                return Some(ExecResult::Continue);
            }
            Mnemonic::WFE | Mnemonic::WFI => {}
            _ => return None,
        }
        let ready = if wfe {
            self.cpu.take_event() || interrupt_unmasked
        } else {
            interrupt_pending
        };
        if ready {
            return Some(ExecResult::Continue);
        }
        let control = 1 << if wfe { 14 } else { 13 };
        if (self.cpu.cp15.id_pfr1 >> 12) & 15 != 0
            && self.cpu.cp15.hcr & control != 0
            && self.cpu.cpsr.mode != ProcessorMode::Hyp as u8
            && !self.cpu.is_secure()
        {
            // DDI0406C.d A8.8.425–426 and B1.14.1. The syndrome's TI bit
            // distinguishes WFE from WFI. CV is zero for Thumb.
            let condition = if insn.state.is_thumb() { 0 } else { 0x1e0_0000 };
            let syndrome =
                (1 << 26) | (u32::from(insn.size == 4) << 25) | condition | u32::from(wfe);
            Some(ExecResult::Exception(ExceptionType::HypervisorTrap {
                syndrome,
                undefined: false,
            }))
        } else {
            Some(ExecResult::Halt)
        }
    }
}
