//! From decoded A32 and T32 instructions to region operations.
//!
//! The operand rules are those of the direct interpreter, which stays the
//! reference for encodings the architecture leaves UNPREDICTABLE. Every form
//! this module does not recognise becomes a callout, so a missing case costs
//! speed and not correctness.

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
    let op = decoder.op().unwrap_or(Op::Callout(decoder.callout_flow()));
    let mut result = Insn {
        pc,
        size: insn.size,
        it,
        condition: condition.filter(|&condition| condition != Condition::AL),
        op,
    };
    if condition == Some(Condition::NV) || in_it && !it.is_last() && result.op.is_control() {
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
            _ => self.returns_from_exception(),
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

/// The core register an operand names, or `None` for the PC. The decoder
/// names SP 31 in some T32 forms.
fn core_register(n: u32) -> Option<u8> {
    match n {
        31 => Some(13),
        0..=14 => Some(n as u8),
        _ => None,
    }
}
