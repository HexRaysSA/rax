//! Lift generated opcodes that have no dedicated DecodedInsn variant.
//!
//! Each family handles its own match in a separate stack frame. An unmatched
//! family emits nothing. Only a complete miss reports an unsupported opcode.

use super::HexagonLifter;
use crate::isa::hexagon::opcode::{DecodedOp, opcode_name};
use crate::smir::ir::ops::{OpKind, SmirOp};
use crate::smir::ir::types::{GuestAddr, OpId, VReg};
use crate::smir::lift::{LiftContext, LiftError};

mod comparison;
mod complex;
mod compound;
mod floating;
mod halfword_multiply;
mod hvx_arithmetic;
mod hvx_float;
mod hvx_lanes;
mod hvx_products;
mod hvx_widen;
mod multiply;
mod operands;
mod pack;
mod packed;
mod packed_alu;
mod packed_compare;
mod packed_shifts;
mod products;
mod rounding;
mod scalar_alu;
mod shifts;

#[derive(Clone, Copy)]
struct Registers {
    rs: VReg,
    rt: VReg,
    ru: VReg,
    rd_n: u8,
    rx_n: u8,
    rd: VReg,
    rx: VReg,
}

struct OpcodeEmitter<'a> {
    lifter: &'a mut HexagonLifter,
    ctx: &'a mut LiftContext,
    dop: &'a DecodedOp,
    regs: Registers,
    immext: Option<u32>,
    addr: GuestAddr,
    op_id: &'a mut u16,
    ops: Vec<SmirOp>,
}

impl HexagonLifter {
    pub(crate) fn lift_generated_op(
        &mut self,
        dop: &DecodedOp,
        addr: GuestAddr,
        ctx: &mut LiftContext,
        op_id: &mut u16,
    ) -> Result<Vec<SmirOp>, LiftError> {
        crate::isa::hexagon::decode::check_opcode(dop, self.isa).map_err(|why| {
            LiftError::Unsupported {
                addr,
                mnemonic: why.to_string(),
            }
        })?;
        let field = |letter: u8| dop.field(letter).map_or(0, |f| f.value as u8);
        let rd_n = field(b'd');
        let rx_n = field(b'x');
        let regs = Registers {
            rs: self.hex_reg(field(b's')),
            rt: self.hex_reg(field(b't')),
            ru: self.hex_reg(field(b'u')),
            rd_n,
            rx_n,
            rd: self.hex_reg(rd_n),
            rx: self.hex_reg(rx_n),
        };

        // The extender belongs to this instruction, even when no family matches.
        let mut emitter = OpcodeEmitter {
            lifter: self,
            immext: ctx.take_extended_imm(),
            ctx,
            dop,
            regs,
            addr,
            op_id,
            ops: Vec::new(),
        };

        if emitter.scalar_alu()
            || emitter.shifts()
            || emitter.pack()
            || emitter.multiply()
            || emitter.hvx_float()
            || emitter.hvx_arithmetic()
            || emitter.hvx_widen()
            || emitter.hvx_products()
            || emitter.halfword_multiply()
            || emitter.compound()
            || emitter.comparison()
            || emitter.rounding()
            || emitter.packed_alu()
            || emitter.packed_compare()
            || emitter.packed_shifts()
            || emitter.complex()
            || emitter.floating()
        {
            Ok(emitter.ops)
        } else {
            Err(LiftError::Unsupported {
                addr,
                mnemonic: opcode_name(dop.opcode).to_string(),
            })
        }
    }
}

impl OpcodeEmitter<'_> {
    fn emit(&mut self, kind: OpKind) {
        self.ops
            .push(SmirOp::new(OpId(*self.op_id), self.addr, kind));
        *self.op_id += 1;
    }

    fn field(&self, letter: u8) -> u8 {
        self.dop.field(letter).map_or(0, |f| f.value as u8)
    }

    fn signed_imm(&self, letter: u8) -> i32 {
        let Some(field) = self.dop.field(letter) else {
            return 0;
        };
        if let Some(ext) = self.immext {
            return (((ext & 0x03ff_ffff) << 6) | (field.value & 0x3f)) as i32;
        }
        let shift = 32u8.saturating_sub(field.bits);
        ((field.value << shift) as i32) >> shift
    }

    fn unsigned_imm(&self, letter: u8) -> u32 {
        let Some(field) = self.dop.field(letter) else {
            return 0;
        };
        match self.immext {
            Some(ext) => ((ext & 0x03ff_ffff) << 6) | (field.value & 0x3f),
            None => field.value,
        }
    }
}
