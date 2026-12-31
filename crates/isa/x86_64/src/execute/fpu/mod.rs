//! x87 FPU instructions: the escapes `D8`-`DF`.
//!
//! The direct engine executes x87 instructions with the same code as SMIR:
//! `x87_form` (the SMIR lifter's encoding table) classifies each escape, and
//! `SmirInterpreter::x86_x87_data_step` executes data operations on the exact
//! binary80 registers, with precision control, rounding control, exception
//! flags, masked responses, and stack faults. This module adds what belongs to
//! the direct engine: the availability checks (#NM, then #MF for waiting
//! instructions) in their architectural order, guest memory with the engine's
//! own fault reporting, the environment and state images, and RFLAGS for
//! FCMOVcc and the FCOMI family.

use crate::cpu::{InsnContext, X86_64Vcpu};
use crate::linear::is_canonical_range;
use rax_contracts::VcpuExit;
use rax_core::error::{Error, MemoryAccessKind, Result};
use rax_smir::ir::memory::MemoryError;
use rax_smir::ir::ops::{X86X87ControlKind, X86X87DataKind, X86X87EnvWidth};
use rax_smir::ir::types::Condition;
use rax_smir::lift::x86_64::{X87Form, x87_form};
use rax_smir_interpreter::interpret::{SmirInterpreter, X87Memory};

const CR0_MP: u64 = 1 << 1;
const CR0_EM: u64 = 1 << 2;
const CR0_NE: u64 = 1 << 5;
const CR0_TS: u64 = 1 << 3;
const EFER_LME: u64 = 1 << 8;
const EFER_LMA: u64 = 1 << 10;
const FSW_ES: u16 = 1 << 7;

const RFLAGS_CF: u64 = 1 << 0;
const RFLAGS_PF: u64 = 1 << 2;
const RFLAGS_AF: u64 = 1 << 4;
const RFLAGS_ZF: u64 = 1 << 6;
const RFLAGS_SF: u64 = 1 << 7;
const RFLAGS_OF: u64 = 1 << 11;

macro_rules! escapes {
    ($($name:ident = $opcode:literal),* $(,)?) => {
        $(
            #[doc = concat!("x87 escape `", stringify!($opcode), "`.")]
            pub fn $name(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
                escape(vcpu, ctx, $opcode)
            }
        )*
    };
}

escapes!(
    escape_d8 = 0xD8,
    escape_d9 = 0xD9,
    escape_da = 0xDA,
    escape_db = 0xDB,
    escape_dc = 0xDC,
    escape_dd = 0xDD,
    escape_de = 0xDE,
    escape_df = 0xDF,
);

/// Deliver x87 device-not-available before a decoded instruction observes or
/// commits architectural state. Encoding and LOCK/REX2 validity are resolved
/// by the caller and common decoder first, preserving #UD priority.
fn require_x87_available(vcpu: &mut X86_64Vcpu) -> Result<bool> {
    if vcpu.sregs.cr0 & (CR0_EM | CR0_TS) != 0 {
        vcpu.inject_exception(7, None)?;
        return Ok(false);
    }
    Ok(true)
}

/// Deliver the two pre-execution faults shared by waiting x87 operations.
/// Device-not-available has priority over a pending floating-point error.
fn require_waiting_x87_available(vcpu: &mut X86_64Vcpu) -> Result<bool> {
    if !require_x87_available(vcpu)? {
        return Ok(false);
    }
    Ok(!deliver_pending_error(vcpu)?)
}

/// WAIT/FWAIT (0x9B): deliver a pending floating-point error. Unlike an escape
/// it raises #NM only if both CR0.MP and CR0.TS are set (SDM Vol. 3, 2.5).
pub fn fwait(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    const MONITORED_SWITCH: u64 = CR0_MP | CR0_TS;
    if vcpu.sregs.cr0 & MONITORED_SWITCH == MONITORED_SWITCH {
        vcpu.inject_exception(7, None)?;
        return Ok(None);
    }
    if deliver_pending_error(vcpu)? {
        return Ok(None);
    }
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}

/// Raise #MF for a pending unmasked x87 exception. Without CR0.NE the error
/// goes to an external interrupt controller, which the PC does not model.
fn deliver_pending_error(vcpu: &mut X86_64Vcpu) -> Result<bool> {
    let pending = vcpu.sregs.cr0 & CR0_NE != 0 && vcpu.fpu.status_word & FSW_ES != 0;
    if pending {
        vcpu.inject_exception(16, None)?;
    }
    Ok(pending)
}

/// Whether a control operation is one of the non-waiting instructions
/// (FNINIT, FNCLEX, FNSTSW, FNSTCW, FNSTENV, FNSAVE; SDM Vol. 1, 8.3.11 and
/// 8.7), which ignore a pending unmasked exception.
fn is_non_waiting(kind: X86X87ControlKind) -> bool {
    matches!(
        kind,
        X86X87ControlKind::Init
            | X86X87ControlKind::ClearExceptions
            | X86X87ControlKind::StoreStatusAx
            | X86X87ControlKind::StoreStatusWord
            | X86X87ControlKind::StoreControlWord
            | X86X87ControlKind::StoreEnvironment(_)
            | X86X87ControlKind::SaveState(_)
    )
}

/// The MMU checks individual translated pages, but its noncanonical error is
/// always #GP. Classify the entire x87 operand before translation so an SS
/// reference raises #SS even when only a later byte is noncanonical.
#[inline]
fn noncanonical_operand(vcpu: &X86_64Vcpu, addr: u64, len: usize) -> bool {
    if vcpu.sregs.efer & (EFER_LME | EFER_LMA) != (EFER_LME | EFER_LMA) || len == 0 {
        return false;
    }
    !is_canonical_range(addr, len as u64)
}

/// Guest memory for the shared x87 core. A fault is kept as the engine's own
/// error, which the escape returns exactly as a direct memory access would.
struct DirectMemory<'a> {
    vcpu: &'a mut X86_64Vcpu,
    fault: Option<Error>,
    noncanonical: bool,
}

impl X87Memory for DirectMemory<'_> {
    fn read_x87(&mut self, addr: u64, buf: &mut [u8]) -> std::result::Result<(), MemoryError> {
        if noncanonical_operand(self.vcpu, addr, buf.len()) {
            self.noncanonical = true;
            return Err(MemoryError::AccessViolation { addr, write: false });
        }
        let checked = self
            .vcpu
            .check_alignment(addr, data_alignment(buf.len()), MemoryAccessKind::Read)
            .and_then(|()| self.vcpu.read_bytes(addr, buf.len()));
        match checked {
            Ok(bytes) => {
                buf.copy_from_slice(&bytes);
                Ok(())
            }
            Err(error) => {
                self.fault = Some(error);
                Err(MemoryError::AccessViolation { addr, write: false })
            }
        }
    }

    fn write_x87(&mut self, addr: u64, data: &[u8]) -> std::result::Result<(), MemoryError> {
        if noncanonical_operand(self.vcpu, addr, data.len()) {
            self.noncanonical = true;
            return Err(MemoryError::AccessViolation { addr, write: true });
        }
        self.vcpu
            .check_alignment(addr, data_alignment(data.len()), MemoryAccessKind::Write)
            .and_then(|()| self.vcpu.write_bytes(addr, data))
            .map_err(|error| {
                self.fault = Some(error);
                MemoryError::AccessViolation { addr, write: true }
            })
    }
}

/// Alignment of an x87 operand with `length` bytes. An operand of 80 bits needs
/// 8 bytes (Intel SDM 086 Vol. 3A, Table 7-7).
fn data_alignment(length: usize) -> u8 {
    length.min(8) as u8
}

/// Bytes of a field of the environment image, which is also its alignment (Intel
/// SDM 086 Vol. 3A, Table 7-7).
fn field_bytes(width: X86X87EnvWidth) -> u8 {
    match width {
        X86X87EnvWidth::W16 => 2,
        X86X87EnvWidth::W32 => 4,
    }
}

/// The FCMOVcc condition over the architectural (materialized) flags.
fn fcmov_condition(vcpu: &mut X86_64Vcpu, condition: Condition) -> Result<bool> {
    vcpu.materialize_flags();
    let flags = vcpu.regs.rflags;
    let (cf, pf, zf) = (
        flags & RFLAGS_CF != 0,
        flags & RFLAGS_PF != 0,
        flags & RFLAGS_ZF != 0,
    );
    Ok(match condition {
        Condition::Ult => cf,
        Condition::Eq => zf,
        Condition::Ule => cf || zf,
        Condition::Parity => pf,
        Condition::Uge => !cf,
        Condition::Ne => !zf,
        Condition::Ugt => !cf && !zf,
        Condition::NoParity => !pf,
        other => {
            return Err(Error::Emulator(format!(
                "x87 FCMOV has no condition {other:?}"
            )));
        }
    })
}

/// Execute one x87 escape instruction.
fn escape(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext, opcode: u8) -> Result<Option<VcpuExit>> {
    let modrm = ctx.consume_u8()?;
    let is_memory = modrm >> 6 != 3;
    let addr = if is_memory {
        Some(vcpu.decode_fpu_modrm_addr_with_stack_segment(ctx, modrm)?)
    } else {
        None
    };
    let default_16 = !vcpu.sregs.cs.l && !vcpu.sregs.cs.db;
    let operand_16 = ctx.operand_size_override != default_16;
    let form = x87_form(opcode, is_memory, modrm, operand_16);
    execute_escape(vcpu, [opcode, modrm], form, addr, ctx.cursor as u64)
}

/// Execute the x87 instruction with the opcode and ModRM byte `encoding`. A
/// memory operand is at the linear address `addr`, which is in the stack segment
/// if the flag is set. `length` is that of the instruction.
pub(crate) fn execute_escape(
    vcpu: &mut X86_64Vcpu,
    encoding: [u8; 2],
    form: X87Form,
    addr: Option<(u64, bool)>,
    length: u64,
) -> Result<Option<VcpuExit>> {
    let [opcode, modrm] = encoding;
    match form {
        X87Form::Invalid => {
            vcpu.inject_exception(6, None)?;
            return Ok(None);
        }
        X87Form::NoOperation => {
            // FNOP waits; the obsolete FNENI, FNDISI, and FNSETPM do not.
            let waits = opcode == 0xD9;
            let available = if waits {
                require_waiting_x87_available(vcpu)?
            } else {
                require_x87_available(vcpu)?
            };
            if !available {
                return Ok(None);
            }
        }
        X87Form::Data(kind) => {
            if !require_waiting_x87_available(vcpu)? {
                return Ok(None);
            }
            let condition = match kind {
                X86X87DataKind::ConditionalMove(condition) => {
                    Some(fcmov_condition(vcpu, condition)?)
                }
                _ => None,
            };
            let mut state = vcpu.fpu.to_x87();
            let guest_pc = vcpu.regs.rip;
            let fop = (u16::from(opcode & 7) << 8) | u16::from(modrm);
            let mut memory = DirectMemory {
                vcpu,
                fault: None,
                noncanonical: false,
            };
            let result = SmirInterpreter::x86_x87_data_step(
                &mut state,
                &mut memory,
                guest_pc,
                kind,
                addr.map(|(linear, _)| linear),
                modrm & 7,
                fop,
                condition,
            );
            let eflags = match result {
                Ok(eflags) => eflags,
                Err(error) => {
                    if memory.noncanonical {
                        let stack_segment = addr.is_some_and(|(_, ss)| ss);
                        memory
                            .vcpu
                            .inject_exception(if stack_segment { 12 } else { 13 }, Some(0))?;
                        return Ok(None);
                    }
                    return Err(memory.fault.take().unwrap_or_else(|| {
                        Error::Emulator(format!("x87 memory access failed: {error}"))
                    }));
                }
            };
            vcpu.fpu.load_x87(&state);
            if let Some(update) = eflags {
                // FCOMI, FCOMIP, FUCOMI, FUCOMIP: OF, SF, and AF are cleared
                // even when an unmasked exception leaves ZF, PF, and CF.
                vcpu.materialize_flags();
                vcpu.regs.rflags &= !(RFLAGS_OF | RFLAGS_SF | RFLAGS_AF);
                if let Some(codes) = update.codes {
                    vcpu.regs.rflags &= !(RFLAGS_ZF | RFLAGS_PF | RFLAGS_CF);
                    if codes & 0x4000 != 0 {
                        vcpu.regs.rflags |= RFLAGS_ZF;
                    }
                    if codes & 0x0400 != 0 {
                        vcpu.regs.rflags |= RFLAGS_PF;
                    }
                    if codes & 0x0100 != 0 {
                        vcpu.regs.rflags |= RFLAGS_CF;
                    }
                }
            }
        }
        X87Form::Control(kind) => {
            let available = if is_non_waiting(kind) {
                require_x87_available(vcpu)?
            } else {
                require_waiting_x87_available(vcpu)?
            };
            if !available {
                return Ok(None);
            }
            if !control(vcpu, kind, addr)? {
                return Ok(None);
            }
        }
    }
    vcpu.regs.rip += length;
    Ok(None)
}

/// Execute an environment or control operation. Memory is read in full
/// before any state changes, and stores complete before FNSTENV masks the
/// exceptions or FNSAVE reinitializes, so a fault changes nothing.
fn control(
    vcpu: &mut X86_64Vcpu,
    kind: X86X87ControlKind,
    addr: Option<(u64, bool)>,
) -> Result<bool> {
    let address = || {
        addr.map(|(linear, _)| linear)
            .ok_or_else(|| Error::Emulator(format!("x87 {kind:?} requires a memory operand")))
    };
    let operand = match kind {
        X86X87ControlKind::StoreStatusWord | X86X87ControlKind::StoreControlWord => {
            Some((2, 2, MemoryAccessKind::Write))
        }
        X86X87ControlKind::LoadControlWord => Some((2, 2, MemoryAccessKind::Read)),
        X86X87ControlKind::LoadEnvironment(width) => {
            let environment = SmirInterpreter::x86_x87_environment_len(width);
            Some((environment, field_bytes(width), MemoryAccessKind::Read))
        }
        X86X87ControlKind::StoreEnvironment(width) => {
            let environment = SmirInterpreter::x86_x87_environment_len(width);
            Some((environment, field_bytes(width), MemoryAccessKind::Write))
        }
        X86X87ControlKind::RestoreState(width) => {
            let environment = SmirInterpreter::x86_x87_environment_len(width);
            Some((environment + 80, field_bytes(width), MemoryAccessKind::Read))
        }
        X86X87ControlKind::SaveState(width) => {
            let environment = SmirInterpreter::x86_x87_environment_len(width);
            Some((
                environment + 80,
                field_bytes(width),
                MemoryAccessKind::Write,
            ))
        }
        _ => None,
    };
    if let Some((len, alignment, access)) = operand {
        let (linear, stack_segment) =
            addr.ok_or_else(|| Error::Emulator(format!("x87 {kind:?} requires a memory operand")))?;
        if noncanonical_operand(vcpu, linear, len) {
            vcpu.inject_exception(if stack_segment { 12 } else { 13 }, Some(0))?;
            return Ok(false);
        }
        vcpu.check_alignment(linear, alignment, access)?;
    }
    let mut state = vcpu.fpu.to_x87();
    match kind {
        X86X87ControlKind::Init => state.init(),
        X86X87ControlKind::ClearExceptions => state.clear_exceptions(),
        X86X87ControlKind::StoreStatusAx => {
            vcpu.regs.rax = (vcpu.regs.rax & !0xFFFF) | u64::from(state.status_word);
        }
        X86X87ControlKind::StoreStatusWord => {
            vcpu.write_bytes(address()?, &state.status_word.to_le_bytes())?;
        }
        X86X87ControlKind::StoreControlWord => {
            vcpu.write_bytes(address()?, &state.control_word.to_le_bytes())?;
        }
        X86X87ControlKind::LoadControlWord => {
            let bytes = vcpu.read_bytes(address()?, 2)?;
            state.set_control_word(u16::from_le_bytes([bytes[0], bytes[1]]));
        }
        X86X87ControlKind::LoadEnvironment(width) => {
            let len = SmirInterpreter::x86_x87_environment_len(width);
            let image = vcpu.read_bytes(address()?, len)?;
            SmirInterpreter::restore_x86_x87_environment(&mut state, &image, width);
        }
        X86X87ControlKind::StoreEnvironment(width) => {
            let (image, len) = SmirInterpreter::x86_x87_environment_image(&state, width);
            vcpu.write_bytes(address()?, &image[..len])?;
            // The image keeps the old FCW; then every exception is masked.
            state.set_control_word(state.control_word | 0x003F);
        }
        X86X87ControlKind::RestoreState(width) => {
            let len = SmirInterpreter::x86_x87_environment_len(width) + 80;
            let image = vcpu.read_bytes(address()?, len)?;
            SmirInterpreter::restore_x86_x87_state(&mut state, &image, width);
        }
        X86X87ControlKind::SaveState(width) => {
            let (image, len) = SmirInterpreter::x86_x87_state_image(&state, width);
            vcpu.write_bytes(address()?, &image[..len])?;
            state.init();
        }
        X86X87ControlKind::EnterMmx
        | X86X87ControlKind::EmptyMmx
        | X86X87ControlKind::Wait
        | X86X87ControlKind::NoOperation { .. } => {
            return Err(Error::Emulator(format!(
                "{kind:?} is not an x87 escape form"
            )));
        }
    }
    vcpu.fpu.load_x87(&state);
    Ok(true)
}
