//! Shared call-frame policy for direct and SMIR eBPF execution.

use rax_state::ebpf::MM_STACK_START;

use crate::{EbpfConfig, EbpfDialect, EbpfTrap, FRAME_PTR_REG, INSN_SIZE};

/// Shadow call-stack frame saved across BPF-to-BPF local calls. Native code
/// pushes and pops these records, so the field order is part of its ABI.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EbpfCallFrame {
    /// Saved callee-preserved registers `r6, r7, r8, r9`.
    pub caller_saved_regs: [u64; 4],
    /// Saved frame pointer `r10`.
    pub frame_pointer: u64,
    /// Return PC (byte address of instruction following `CALL`).
    pub return_pc: u64,
}

/// How a call names its target; the reference interpreter orders its frame
/// push and target check differently for each form.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallForm {
    /// `CALLX` (register target).
    Register,
    /// `CALL_IMM` resolved through a legacy (V0-V2) function registry.
    Registry,
    /// `CALL_IMM` with a PC-relative immediate (RFC 9669 `src=1`, SBPF
    /// V3/V4 `src=1`).
    Relative,
}

impl CallForm {
    /// Form of a lifted SMIR call: register calls are indirect; direct guest
    /// targets are registry entries only in versions without static syscalls.
    pub fn of_guest_call(dialect: EbpfDialect, indirect: bool) -> Self {
        match (indirect, dialect.sbpf_version()) {
            (true, _) => Self::Register,
            (false, Some(version)) if !version.static_syscalls() => Self::Registry,
            (false, _) => Self::Relative,
        }
    }
}

impl EbpfConfig {
    /// Enter a call at `fault_pc` in the reference order, leaving every
    /// register and frame unchanged when it traps.
    ///
    /// Anza `Interpreter::step` pushes the frame before checking a register
    /// or registry target (`CallDepthExceeded` precedes
    /// `CallOutsideTextSegment`), but resolves a V3/V4 relative call only
    /// when its target lies in the text; an unresolved relative call is an
    /// unsupported instruction (`UnsupportedSyscall` here) without a frame.
    /// RFC 9669 defines no order; its calls check the target first.
    pub fn enter_call(
        &self,
        form: CallForm,
        regs: &mut [u64; 11],
        frames: &mut Vec<EbpfCallFrame>,
        fault_pc: u64,
        target_pc: u64,
        return_pc: u64,
        key: u32,
    ) -> std::result::Result<(), EbpfTrap> {
        match (self.dialect, form) {
            (EbpfDialect::Solana(_), CallForm::Register | CallForm::Registry) => {
                let saved_frame_pointer = regs[FRAME_PTR_REG as usize];
                self.push_frame(regs, frames, fault_pc, return_pc)?;
                if let Err(trap) = self.validate_target_pc(fault_pc, target_pc) {
                    frames.pop();
                    regs[FRAME_PTR_REG as usize] = saved_frame_pointer;
                    return Err(trap);
                }
                Ok(())
            }
            (EbpfDialect::Solana(_), CallForm::Relative) => {
                if self.validate_target_pc(fault_pc, target_pc).is_err() {
                    return Err(EbpfTrap::UnsupportedSyscall { pc: fault_pc, key });
                }
                self.push_frame(regs, frames, fault_pc, return_pc)
            }
            (EbpfDialect::Rfc9669, _) => {
                self.validate_target_pc(fault_pc, target_pc)?;
                self.push_frame(regs, frames, fault_pc, return_pc)
            }
        }
    }

    pub fn initial_frame_pointer(&self) -> u64 {
        let stack_size = if self
            .dialect
            .sbpf_version()
            .is_some_and(|v| v.manual_stack_frame_bump())
        {
            self.stack_frame_size
                .saturating_mul(self.max_call_depth as u64)
        } else {
            self.stack_frame_size
        };
        MM_STACK_START.saturating_add(stack_size)
    }

    pub fn validate_target_pc(
        &self,
        fault_pc: u64,
        target_pc: u64,
    ) -> std::result::Result<(), EbpfTrap> {
        if target_pc % (INSN_SIZE as u64) != 0 {
            return Err(EbpfTrap::CallOutsideTextSegment {
                pc: fault_pc,
                target_pc,
            });
        }
        if let Some((start, end)) = self.text_range
            && (target_pc < start
                || target_pc
                    .checked_add(INSN_SIZE as u64)
                    .is_none_or(|next_pc| next_pc > end))
        {
            return Err(EbpfTrap::CallOutsideTextSegment {
                pc: fault_pc,
                target_pc,
            });
        }
        Ok(())
    }

    fn push_frame(
        &self,
        regs: &mut [u64; 11],
        frames: &mut Vec<EbpfCallFrame>,
        fault_pc: u64,
        return_pc: u64,
    ) -> std::result::Result<(), EbpfTrap> {
        if frames.len() + 1 >= self.max_call_depth {
            return Err(EbpfTrap::CallDepthExceeded { pc: fault_pc });
        }
        let frame = EbpfCallFrame {
            caller_saved_regs: [regs[6], regs[7], regs[8], regs[9]],
            frame_pointer: regs[FRAME_PTR_REG as usize],
            return_pc,
        };
        frames.push(frame);

        let frame_pointer = &mut regs[FRAME_PTR_REG as usize];
        *frame_pointer = frame_pointer.wrapping_add(self.frame_pointer_step());
        Ok(())
    }

    /// Amount a call adds to `r10`, modulo 2^64: one frame up in SBPF V0, V3
    /// and V4 (two with V0 frame gaps), one frame down in RFC 9669, and zero
    /// in V1 and V2, where the program moves the frame pointer itself.
    pub fn frame_pointer_step(&self) -> u64 {
        match self.dialect {
            EbpfDialect::Solana(version) if version.manual_stack_frame_bump() => 0,
            EbpfDialect::Solana(version)
                if version.stack_frame_gaps() && self.enable_stack_frame_gaps =>
            {
                self.stack_frame_size.wrapping_mul(2)
            }
            EbpfDialect::Solana(_) => self.stack_frame_size,
            EbpfDialect::Rfc9669 => self.stack_frame_size.wrapping_neg(),
        }
    }
}
