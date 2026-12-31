//! Data-processing instructions.

use super::super::op::{AluKind, Dest, Op, Operand2, PcWrite, ShiftKind, Value};
use super::{Decoder, core_register};
use rax_model_arm::ExecutionState;
use rax_model_arm::aarch32::arithmetic::shift_c;
use rax_model_arm::decoder::{Mnemonic, Operand, ShiftAmount, ShiftType};

/// The register and shifter operands of a data-processing instruction.
struct AluOperands {
    rd: u32,
    rn: Value,
    operand2: Operand2,
}

impl Decoder<'_> {
    pub(super) fn alu(&self) -> Option<Op> {
        if let Some(op) = self.thumb_address() {
            return Some(op);
        }
        let mnemonic = self.insn.mnemonic;
        match mnemonic {
            Mnemonic::MOVZ => return self.move_wide(),
            Mnemonic::MOVK => return self.move_top(),
            Mnemonic::NEG | Mnemonic::NEGS => return self.negate(),
            Mnemonic::LSL | Mnemonic::LSLS => return self.shift(ShiftType::LSL),
            Mnemonic::LSR | Mnemonic::LSRS => return self.shift(ShiftType::LSR),
            Mnemonic::ASR | Mnemonic::ASRS => return self.shift(ShiftType::ASR),
            Mnemonic::ROR | Mnemonic::RORS => return self.shift(ShiftType::ROR),
            _ => {}
        }
        if self.is_exception_return() {
            return self.thumb_exception_return();
        }
        let (kind, compare) = alu_kind(mnemonic)?;
        let operands = self.alu_operands()?;
        let flags = compare || self.sets_flags();
        let dest = if compare {
            Dest::None
        } else {
            self.alu_dest(operands.rd, flags)?
        };
        Some(Op::Alu {
            kind,
            dest,
            rn: operands.rn,
            operand2: operands.operand2,
            // A return takes the flags from the SPSR.
            flags: flags && dest != Dest::Pc(PcWrite::Return),
        })
    }

    /// Whether the instruction sets the flags. T16 forms do so only outside
    /// an IT block.
    pub(super) fn sets_flags(&self) -> bool {
        self.insn.sets_flags && !(self.in_it && self.insn.size == 2)
    }

    /// SUBS PC, LR, #imm8 of T32.
    fn is_exception_return(&self) -> bool {
        self.thumb && self.insn.size == 4 && self.raw & 0xffff_ff00 == 0xf3de_8f00
    }

    fn thumb_exception_return(&self) -> Option<Op> {
        let value = self.field(0, 8);
        // The encoding with zero is that of ERET.
        let is_native = self.has_native_return() && (value != 0 || !self.config.eret_keeps_masks);
        is_native.then_some(Op::Alu {
            kind: AluKind::Sub,
            dest: Dest::Pc(PcWrite::Return),
            rn: Value::Reg(14),
            operand2: Operand2::Const { value, carry: None },
            flags: false,
        })
    }

    /// Whether native code can return from an exception in the current mode.
    pub(super) fn has_native_return(&self) -> bool {
        self.config.changes_state && self.config.saved_status.is_some()
    }

    /// The destination of a data-processing result. A flag-setting write to
    /// the PC is an exception return in A32 code. In T32 code it is
    /// UNPREDICTABLE.
    pub(super) fn alu_dest(&self, rd: u32, flags: bool) -> Option<Dest> {
        let has_native_return = !self.thumb && self.has_native_return();
        match core_register(rd) {
            Some(rd) => Some(Dest::Reg(rd)),
            None if flags => has_native_return.then_some(Dest::Pc(PcWrite::Return)),
            None => Some(Dest::Pc(self.alu_pc_write())),
        }
    }

    /// `ALUWritePC`.
    fn alu_pc_write(&self) -> PcWrite {
        if self.thumb {
            PcWrite::Thumb
        } else if self.config.profile.alu_pc_interworks() {
            PcWrite::Interwork
        } else {
            PcWrite::Arm
        }
    }

    /// ADR in T32: the base is the word-aligned PC.
    fn thumb_address(&self) -> Option<Op> {
        if !self.thumb {
            return None;
        }
        let base = self.pc_value() & !3;
        let (rd, value) = match self.insn.operands.as_slice() {
            [Operand::Reg(rd), Operand::Label(offset)] if self.insn.mnemonic == Mnemonic::ADD => {
                (rd.num, base.wrapping_add(*offset as u32))
            }
            [Operand::Reg(rd), Operand::Reg(rn), Operand::Imm(imm)]
                if rn.num == 15 && self.insn.size == 4 && self.bit(25) =>
            {
                let imm = imm.value as u32;
                match self.insn.mnemonic {
                    Mnemonic::ADD => (rd.num, base.wrapping_add(imm)),
                    Mnemonic::SUB => (rd.num, base.wrapping_sub(imm)),
                    _ => return None,
                }
            }
            _ => return None,
        };
        Some(move_constant(
            Dest::Reg(core_register(u32::from(rd))?),
            value,
        ))
    }

    /// MOVW of A32.
    fn move_wide(&self) -> Option<Op> {
        if self.thumb {
            return None;
        }
        let rd = core_register(self.field(12, 4))?;
        let value = self.field(16, 4) << 12 | self.field(0, 12);
        Some(move_constant(Dest::Reg(rd), value))
    }

    fn move_top(&self) -> Option<Op> {
        let (rd, value) = if self.thumb {
            let [rd] = self.thumb_registers()?;
            let Some(Operand::Imm(imm)) = self.insn.operands.last() else {
                return None;
            };
            (rd, imm.value as u16)
        } else {
            let value = self.field(16, 4) << 12 | self.field(0, 12);
            (self.field(12, 4), value as u16)
        };
        Some(Op::MoveTop {
            rd: core_register(rd)?,
            value,
        })
    }

    /// RSBS Rd, Rm, #0 of T16.
    fn negate(&self) -> Option<Op> {
        if !self.thumb {
            return None;
        }
        let [rd, rm] = self.thumb_registers()?;
        Some(Op::Alu {
            kind: AluKind::Rsb,
            dest: Dest::Reg(core_register(rd)?),
            rn: self.source(rm),
            operand2: Operand2::Const {
                value: 0,
                carry: None,
            },
            flags: self.sets_flags(),
        })
    }

    /// The shift instructions of T32, which A32 encodes as MOV.
    fn shift(&self, kind: ShiftType) -> Option<Op> {
        if !self.thumb {
            return None;
        }
        let [rd, rm] = self.thumb_registers()?;
        let rm = core_register(rm)?;
        let operand2 = match self.insn.operands.last() {
            Some(Operand::Imm(imm)) => shifted(rm, kind, imm.value as u32)?,
            Some(Operand::Reg(rs)) if self.insn.operands.len() == 3 => Operand2::ShiftReg {
                rm,
                kind: shift_kind(kind)?,
                rs: core_register(u32::from(rs.num))?,
            },
            _ => return None,
        };
        let flags = self.sets_flags();
        Some(Op::Alu {
            kind: AluKind::Mov,
            dest: self.alu_dest(rd, flags)?,
            rn: Value::Const(0),
            operand2,
            flags,
        })
    }

    fn alu_operands(&self) -> Option<AluOperands> {
        if self.thumb {
            self.thumb_alu_operands()
        } else {
            self.arm_alu_operands()
        }
    }

    fn arm_alu_operands(&self) -> Option<AluOperands> {
        let rd = self.field(12, 4);
        let rn = self.field(16, 4);
        if self.bit(25) {
            let rotate = self.field(8, 4) * 2;
            let value = self.field(0, 8).rotate_right(rotate);
            let carry = (rotate != 0).then_some(value >> 31 != 0);
            return Some(AluOperands {
                rd,
                rn: self.source(rn),
                operand2: Operand2::Const { value, carry },
            });
        }
        let rm = self.field(0, 4);
        let kind = ShiftType::from_bits(self.field(5, 2) as u8);
        if self.bit(4) {
            // The PC reads differently here, and the shift is not constant.
            let pc = self
                .pc
                .wrapping_add(self.config.profile.reg_shift_pc_offset);
            return Some(AluOperands {
                rd,
                rn: core_register(rn).map_or(Value::Const(pc), Value::Reg),
                operand2: Operand2::ShiftReg {
                    rm: core_register(rm)?,
                    kind: shift_kind(kind)?,
                    rs: core_register(self.field(8, 4))?,
                },
            });
        }
        let amount = self.field(7, 5);
        let (kind, amount) = match (kind, amount) {
            (ShiftType::LSR | ShiftType::ASR, 0) => (kind, 32),
            (ShiftType::ROR, 0) => (ShiftType::RRX, 1),
            _ => (kind, amount),
        };
        Some(AluOperands {
            rd,
            rn: self.source(rn),
            operand2: self.shifted_source(rm, kind, amount)?,
        })
    }

    fn thumb_alu_operands(&self) -> Option<AluOperands> {
        let (last, leading) = self.insn.operands.split_last()?;
        let operand2 = match last {
            Operand::Imm(imm) => {
                let value = imm.value as u32;
                Operand2::Const {
                    value,
                    carry: self.thumb_immediate_carry(value),
                }
            }
            Operand::Reg(rm) => match self.source(u32::from(rm.num)) {
                Value::Reg(rm) => Operand2::Reg(rm),
                Value::Const(value) => Operand2::Const { value, carry: None },
            },
            Operand::ShiftedReg(shifted) => {
                let ShiftAmount::Immediate(amount) = shifted.amount else {
                    return None;
                };
                self.shifted_source(
                    u32::from(shifted.reg.num),
                    shifted.shift_type,
                    u32::from(amount),
                )?
            }
            _ => return None,
        };
        let mut registers = leading.iter().filter_map(|operand| match operand {
            Operand::Reg(register) => Some(u32::from(register.num)),
            _ => None,
        });
        let first = registers.next();
        let second = registers.next();
        let compare = matches!(
            self.insn.mnemonic,
            Mnemonic::CMP | Mnemonic::CMN | Mnemonic::TST | Mnemonic::TEQ
        );
        let (rd, rn) = match (first, second) {
            (Some(rd), Some(rn)) => (rd, self.source(rn)),
            (Some(rn), None) if compare => (15, self.source(rn)),
            (Some(rd), None) if !compare => (rd, Value::Const(0)),
            _ => return None,
        };
        Some(AluOperands { rd, rn, operand2 })
    }

    /// The carry of `ThumbExpandImm_C`: rotated immediates produce bit 31.
    fn thumb_immediate_carry(&self, value: u32) -> Option<bool> {
        let rotated = self.insn.state == ExecutionState::Thumb2
            && (self.field(26, 1) << 3 | self.field(12, 3)) >= 4;
        rotated.then_some(value >> 31 != 0)
    }

    /// Register `rm` shifted by a constant; the PC folds to a constant.
    fn shifted_source(&self, rm: u32, kind: ShiftType, amount: u32) -> Option<Operand2> {
        match self.source(rm) {
            Value::Reg(rm) => shifted(rm, kind, amount),
            Value::Const(value) if amount == 0 => Some(Operand2::Const { value, carry: None }),
            Value::Const(value) if kind != ShiftType::RRX => {
                let (value, carry) = shift_c(value, kind, amount, false);
                Some(Operand2::Const {
                    value,
                    carry: Some(carry),
                })
            }
            Value::Const(_) => None,
        }
    }
}

/// The operation of a mnemonic, and whether it only compares.
fn alu_kind(mnemonic: Mnemonic) -> Option<(AluKind, bool)> {
    let kind = match mnemonic {
        Mnemonic::AND | Mnemonic::ANDS => AluKind::And,
        Mnemonic::EOR | Mnemonic::EORS => AluKind::Eor,
        Mnemonic::SUB | Mnemonic::SUBS => AluKind::Sub,
        Mnemonic::RSB | Mnemonic::RSBS => AluKind::Rsb,
        Mnemonic::ADD | Mnemonic::ADDS => AluKind::Add,
        Mnemonic::ADC | Mnemonic::ADCS => AluKind::Adc,
        Mnemonic::SBC | Mnemonic::SBCS => AluKind::Sbc,
        Mnemonic::RSC | Mnemonic::RSCS => AluKind::Rsc,
        Mnemonic::ORR | Mnemonic::ORRS => AluKind::Orr,
        Mnemonic::MOV | Mnemonic::MOVS => AluKind::Mov,
        Mnemonic::BIC | Mnemonic::BICS => AluKind::Bic,
        Mnemonic::MVN | Mnemonic::MVNS => AluKind::Mvn,
        Mnemonic::ORN | Mnemonic::ORNS => AluKind::Orn,
        Mnemonic::TST => return Some((AluKind::And, true)),
        Mnemonic::TEQ => return Some((AluKind::Eor, true)),
        Mnemonic::CMP => return Some((AluKind::Sub, true)),
        Mnemonic::CMN => return Some((AluKind::Add, true)),
        _ => return None,
    };
    Some((kind, false))
}

/// A move of a constant that leaves the flags alone.
pub(super) fn move_constant(dest: Dest, value: u32) -> Op {
    Op::Alu {
        kind: AluKind::Mov,
        dest,
        rn: Value::Const(0),
        operand2: Operand2::Const { value, carry: None },
        flags: false,
    }
}

pub(super) fn shift_kind(kind: ShiftType) -> Option<ShiftKind> {
    match kind {
        ShiftType::LSL => Some(ShiftKind::Lsl),
        ShiftType::LSR => Some(ShiftKind::Lsr),
        ShiftType::ASR => Some(ShiftKind::Asr),
        ShiftType::ROR => Some(ShiftKind::Ror),
        ShiftType::RRX => None,
    }
}

/// A register shifted by a constant, with the interpreter's meaning of an
/// amount: zero leaves the value and the carry unchanged.
fn shifted(rm: u8, kind: ShiftType, amount: u32) -> Option<Operand2> {
    if kind == ShiftType::RRX {
        return Some(Operand2::Rrx { rm });
    }
    let kind = shift_kind(kind)?;
    let largest = match kind {
        ShiftKind::Lsl | ShiftKind::Ror => 31,
        ShiftKind::Lsr | ShiftKind::Asr => 32,
    };
    match amount {
        0 => Some(Operand2::Reg(rm)),
        amount if amount <= largest => Some(Operand2::Shift {
            rm,
            kind,
            amount: amount as u8,
        }),
        _ => None,
    }
}
