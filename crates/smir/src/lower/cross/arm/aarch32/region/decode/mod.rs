//! From decoded A32 and T32 instructions to region operations.
//!
//! The operand rules are those of the direct interpreter, which stays the
//! reference for encodings the architecture leaves UNPREDICTABLE. The runtime
//! executes the system instructions, the arithmetic and the transfers of core
//! registers that have no inline form. Every other form that this module does
//! not recognise becomes a callout, so a missing case costs speed and not
//! correctness.

mod alu;
mod control;
mod media;
mod memory;
mod multiply;
mod product;
mod scalar;
mod simd;
mod sync;
mod vector;

use super::RegionConfig;
use super::op::{CalloutFlow, Insn, ItState, Op, Value};
use rax_model_arm::decoder::{Condition, DecodedInsn, Mnemonic, Operand};

/// The operands of one instruction and the rules that apply to it.
struct Decoder<'a> {
    insn: &'a DecodedInsn,
    raw: u32,
    pc: u32,
    thumb: bool,
    in_it: bool,
    config: &'a RegionConfig,
}

/// Turns the instruction at `pc` into a region instruction.
///
/// `it` is CPSR.IT before it. The caller has checked that the core admits
/// the encoding; an instruction it rejects must use [`callout`].
pub fn decode(insn: &DecodedInsn, pc: u32, it: ItState, config: &RegionConfig) -> Insn {
    let thumb = insn.state.is_thumb();
    let in_it = thumb && it.is_active() && insn.mnemonic != Mnemonic::IT;
    let condition = if in_it {
        Some(it.condition())
    } else {
        insn.cond
    };
    let decoder = Decoder {
        insn,
        raw: insn.raw,
        pc,
        thumb,
        in_it,
        config,
    };
    let op = decoder
        .op()
        .or_else(|| decoder.system())
        .unwrap_or(Op::Callout(decoder.callout_flow()));
    let mut result = Insn {
        pc,
        size: insn.size,
        it,
        // `ConditionHolds` is true for 0b1111, which an IT instruction can
        // name although it is UNPREDICTABLE.
        condition: condition
            .filter(|condition| !matches!(condition, Condition::AL | Condition::NV)),
        op,
    };
    if in_it && !it.is_last() && result.op.is_control() {
        // A branch that is not the last instruction of its IT block leaves
        // the block's state behind, which only the interpreter tracks.
        result.condition = None;
        result.op = Op::Callout(CalloutFlow::Ends);
    }
    result
}

/// An instruction the interpreter runs, after which the region ends. It
/// suits encodings the core rejects.
pub fn callout(insn: &DecodedInsn, pc: u32, it: ItState) -> Insn {
    Insn {
        pc,
        size: insn.size,
        it,
        condition: None,
        op: Op::Callout(CalloutFlow::Ends),
    }
}

impl Decoder<'_> {
    fn op(&self) -> Option<Op> {
        self.alu()
            .or_else(|| self.multiply())
            .or_else(|| self.media())
            .or_else(|| self.memory())
            .or_else(|| self.control())
            .or_else(|| self.synchronization())
            .or_else(|| self.simd())
    }

    /// An instruction for the runtime, whose effects are all in the CPU and in
    /// RAM.
    fn system(&self) -> Option<Op> {
        let is_system = match self.insn.mnemonic {
            Mnemonic::SVC
            | Mnemonic::HVC
            | Mnemonic::BKPT
            | Mnemonic::ERET
            | Mnemonic::RFE
            | Mnemonic::SRS
            | Mnemonic::SEV
            | Mnemonic::SEVL
            | Mnemonic::ISB
            | Mnemonic::CPS
            | Mnemonic::MRS
            | Mnemonic::MSR
            | Mnemonic::VMRS
            | Mnemonic::VMSR
            | Mnemonic::MRRC
            | Mnemonic::MCRR => true,
            Mnemonic::MRC | Mnemonic::MCR => {
                !self.uses_debug_channel() && !self.waits_for_interrupt()
            }
            _ => {
                self.returns_from_exception()
                    || self.transfers_user_registers()
                    || self.uses_registers_only()
                    || transfers_core_registers(self.insn.mnemonic)
                    || synchronizes_core_registers(self.insn.mnemonic)
            }
        };
        is_system.then(|| Op::System(self.callout_flow()))
    }

    /// Whether an MCR or MRC transfers a word of the debug communications
    /// channel, whose other end has to see it at its time. Only the cores
    /// with Jazelle have the channel here.
    fn uses_debug_channel(&self) -> bool {
        let selects_debug = self.field(8, 4) == 14 && self.field(21, 3) == 0;
        selects_debug && self.config.profile.has_jazelle_dbx()
    }

    /// Whether the instruction is MCR p15, 0, Rt, c7, c0, 4, the WFI of the
    /// cores before ARMv7.
    fn waits_for_interrupt(&self) -> bool {
        self.insn.mnemonic == Mnemonic::MCR
            && self.field(8, 4) == 15
            && self.raw & 0x00ef_00ef == 0x0007_0080
    }

    /// Whether the instruction has the form of an A32 LDM or STM with the S
    /// bit.
    fn transfers_user_registers(&self) -> bool {
        !self.thumb && self.field(28, 4) != 15 && self.field(25, 3) == 0b100 && self.bit(22)
    }

    /// Whether the instruction is data processing, a multiplication, a media
    /// instruction or a branch, which access no memory. Without a native form
    /// it has UNPREDICTABLE operands, or it rotates the PC through the carry.
    fn uses_registers_only(&self) -> bool {
        // BXJ can start Java bytecode.
        let has_other_effects = matches!(
            self.insn.mnemonic,
            Mnemonic::BXJ
                | Mnemonic::SMC
                | Mnemonic::HLT
                | Mnemonic::UDF
                | Mnemonic::UNDEFINED
                | Mnemonic::UNKNOWN
                | Mnemonic::WFE
                | Mnemonic::WFI
        );
        if has_other_effects {
            return false;
        }
        match (self.thumb, self.insn.size) {
            (false, _) => {
                // Multiplies share the class of extra loads and stores.
                let is_multiply = self.field(4, 4) == 0b1001 && !self.bit(24);
                self.field(28, 4) != 15
                    && match self.field(25, 3) {
                        0b000 => !(self.bit(4) && self.bit(7)) || is_multiply,
                        0b001 | 0b101 => true,
                        0b011 => self.bit(4),
                        _ => false,
                    }
            }
            // Shifts and immediates, data processing, additions to the PC or
            // the SP, IT, and branches.
            (true, 2) => {
                matches!(
                    self.field(12, 4),
                    0b0000..=0b0011 | 0b1010 | 0b1101 | 0b1110
                ) || self.field(11, 5) == 0b01000
                    || matches!(self.field(8, 8), 0b1011_0000 | 0b1011_1111)
            }
            // Data processing with a shifted register, with an immediate or
            // a branch, and with registers or a multiplication.
            (true, _) => {
                self.field(25, 7) == 0b111_0101
                    || self.field(27, 5) == 0b11110
                    || self.field(25, 7) == 0b111_1101
            }
        }
    }

    /// Whether an instruction without a native form goes on with the next
    /// one. The runtime checks the CPU after each callout, so a wrong answer
    /// costs speed only.
    fn callout_flow(&self) -> CalloutFlow {
        let ends = match self.insn.mnemonic {
            Mnemonic::SVC
            | Mnemonic::HVC
            | Mnemonic::SMC
            | Mnemonic::BKPT
            | Mnemonic::HLT
            | Mnemonic::UDF
            | Mnemonic::UNDEFINED
            | Mnemonic::UNKNOWN
            | Mnemonic::RFE
            | Mnemonic::ERET
            | Mnemonic::WFI
            | Mnemonic::WFE
            | Mnemonic::B
            | Mnemonic::BCC
            | Mnemonic::BL
            | Mnemonic::BLX
            | Mnemonic::BX
            | Mnemonic::BXJ
            | Mnemonic::CBZ
            | Mnemonic::CBNZ
            | Mnemonic::TBB
            | Mnemonic::TBH => true,
            _ => self.returns_from_exception() || self.waits_for_interrupt(),
        };
        if ends {
            CalloutFlow::Ends
        } else {
            CalloutFlow::Falls
        }
    }

    /// Whether the instruction restores the CPSR: a data-processing
    /// instruction with the S bit and the PC as its destination, or an LDM
    /// with `^` and the PC in its list.
    fn returns_from_exception(&self) -> bool {
        if self.thumb || self.field(28, 4) == 15 {
            return false;
        }
        // TST, TEQ, CMP and CMN have no destination.
        let writes_pc = self.field(12, 4) == 15 && self.field(23, 2) != 2;
        match self.field(25, 3) {
            // Multiplies and extra loads and stores share this class.
            0b000 => self.bit(20) && writes_pc && !(self.bit(4) && self.bit(7)),
            0b001 => self.bit(20) && writes_pc,
            0b100 => self.bit(20) && self.bit(22) && self.bit(15),
            _ => false,
        }
    }

    /// The value of register `n` as an ordinary source.
    fn source(&self, n: u32) -> Value {
        match core_register(n) {
            Some(register) => Value::Reg(register),
            None => Value::Const(self.pc_value()),
        }
    }

    /// The PC as an ordinary source operand reads it.
    fn pc_value(&self) -> u32 {
        self.pc.wrapping_add(if self.thumb { 4 } else { 8 })
    }

    /// The first `N` register operands of a T32 instruction.
    fn thumb_registers<const N: usize>(&self) -> Option<[u32; N]> {
        let mut registers = self
            .insn
            .operands
            .iter()
            .filter_map(|operand| match operand {
                Operand::Reg(register) => Some(u32::from(register.num)),
                _ => None,
            });
        let mut result = [0; N];
        for slot in &mut result {
            *slot = registers.next()?;
        }
        Some(result)
    }

    /// Bits `lsb + width - 1 : lsb` of the encoding.
    fn field(&self, lsb: u32, width: u32) -> u32 {
        self.raw >> lsb & ((1 << width) - 1)
    }

    fn bit(&self, position: u32) -> bool {
        self.raw >> position & 1 != 0
    }
}

/// Whether an instruction does nothing but load or store core registers, or
/// branches to an address from a table. Without a native form it has
/// UNPREDICTABLE operands, for example a base register that is the PC or an
/// empty register list.
pub fn transfers_core_registers(mnemonic: Mnemonic) -> bool {
    matches!(
        mnemonic,
        Mnemonic::LDR
            | Mnemonic::LDRB
            | Mnemonic::LDRH
            | Mnemonic::LDRSB
            | Mnemonic::LDRSH
            | Mnemonic::STR
            | Mnemonic::STRB
            | Mnemonic::STRH
            | Mnemonic::LDP
            | Mnemonic::STP
            | Mnemonic::LDM
            | Mnemonic::LDMIA
            | Mnemonic::LDMIB
            | Mnemonic::LDMDA
            | Mnemonic::LDMDB
            | Mnemonic::STM
            | Mnemonic::STMIA
            | Mnemonic::STMIB
            | Mnemonic::STMDA
            | Mnemonic::STMDB
            | Mnemonic::PUSH
            | Mnemonic::POP
            | Mnemonic::TBB
            | Mnemonic::TBH
    )
}

/// Whether an instruction swaps core registers with memory, transfers them
/// exclusively or orders its access with others.
pub fn synchronizes_core_registers(mnemonic: Mnemonic) -> bool {
    matches!(
        mnemonic,
        Mnemonic::SWP
            | Mnemonic::LDXR
            | Mnemonic::LDXRB
            | Mnemonic::LDXRH
            | Mnemonic::LDXP
            | Mnemonic::LDAXR
            | Mnemonic::LDAXRB
            | Mnemonic::LDAXRH
            | Mnemonic::LDAXP
            | Mnemonic::STXR
            | Mnemonic::STXRB
            | Mnemonic::STXRH
            | Mnemonic::STXP
            | Mnemonic::STLXR
            | Mnemonic::STLXRB
            | Mnemonic::STLXRH
            | Mnemonic::STLXP
            | Mnemonic::LDAR
            | Mnemonic::LDARB
            | Mnemonic::LDARH
            | Mnemonic::STLR
            | Mnemonic::STLRB
            | Mnemonic::STLRH
    )
}

/// The core register an operand names, or `None` for the PC. The decoder
/// names SP 31 in some T32 forms.
fn core_register(n: u32) -> Option<u8> {
    match n {
        31 => Some(13),
        0..=14 => Some(n as u8),
        _ => None,
    }
}
