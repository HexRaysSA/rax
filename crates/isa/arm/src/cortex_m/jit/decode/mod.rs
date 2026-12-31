//! Typed decoding of the M-profile Thumb instruction set for native code.
//!
//! [`decode`] follows the A5 tables of the Armv7-M ARM (DDI 0403E.e) in the
//! same order and with the same register restrictions as the interpreter in
//! `cortex_m::execute`: an encoding the interpreter reports as UNDEFINED (or
//! UNPREDICTABLE, which it treats alike) decodes to [`Exit::Undefined`]. The
//! result depends only on the encoding, its address, the ITSTATE it executes
//! with, and the implemented extensions, so a region stays valid for as long
//! as its instruction bytes do.

mod memory;

use super::kind::{
    Addr, AluOp, Decoded, Exit, Extend, Features, HalfProduct, Kind, LongAcc, Operand, Parallel,
    Special, Unary,
};
use crate::cortex_m::execute::alu::{Shift, decode_imm_shift, thumb_expand_imm_c};

/// The context an encoding is decoded in.
struct Decoder {
    /// `R[15]`: the instruction address plus 4.
    pc: u32,
    it: u32,
    features: Features,
}

type Decode = Result<Kind, Exit>;
const UNDEFINED: Decode = Err(Exit::Undefined);

/// Whether the first halfword `hw1` starts a 32-bit instruction (A5.1).
pub(super) fn is_wide(hw1: u16) -> bool {
    hw1 >> 11 >= 0b11101
}

/// Decodes the instruction at `address`: `insn` is one halfword, or
/// `hw1 << 16 | hw2`. `it` is the ITSTATE it executes with.
pub(super) fn decode(insn: u32, wide: bool, address: u32, it: u32, features: Features) -> Decoded {
    let decoder = Decoder {
        pc: address.wrapping_add(4),
        it,
        features,
    };
    let kind = if wide {
        decoder.wide(insn)
    } else {
        decoder.narrow(insn)
    };
    Decoded {
        kind: kind.unwrap_or_else(Kind::Exit),
        wide,
        insn,
    }
}

/// SP or PC: UNPREDICTABLE as most operands.
fn bad(r: u8) -> bool {
    r == 13 || r == 15
}

fn field(insn: u32, lsb: u32, width: u32) -> u8 {
    ((insn >> lsb) & ((1 << width) - 1)) as u8
}

fn imm(value: u32) -> Operand {
    Operand::Imm { value, carry: None }
}

fn reg(m: u8) -> Operand {
    Operand::Reg {
        m,
        shift: Shift::Lsl,
        amount: 0,
    }
}

/// A flag-neutral `d = n op value`.
fn alu_plain(op: AluOp, d: u8, n: u8, value: u32) -> Kind {
    Kind::Alu {
        op,
        d: Some(d),
        n,
        operand: imm(value),
        s: false,
    }
}

impl Decoder {
    fn in_it(&self) -> bool {
        self.it & 0xF != 0
    }

    fn outside_it(&self) -> Result<(), Exit> {
        if self.in_it() {
            Err(Exit::Undefined)
        } else {
            Ok(())
        }
    }

    fn last_in_it(&self) -> Result<(), Exit> {
        if self.in_it() && self.it & 0xF != 8 {
            Err(Exit::Undefined)
        } else {
            Ok(())
        }
    }

    fn pc_aligned(&self) -> u32 {
        self.pc & !3
    }

    // ------------------------------------------------------------------
    // 16-bit instructions (A5.2)
    // ------------------------------------------------------------------

    fn narrow(&self, insn: u32) -> Decode {
        match insn >> 10 {
            0b000000..=0b001111 => self.narrow_shift_add_move(insn),
            0b010000 => self.narrow_data_processing(insn),
            0b010001 => self.narrow_special(insn),
            0b010010 | 0b010011 => Ok(Kind::Load {
                t: field(insn, 8, 3),
                addr: Addr::Const(self.pc_aligned().wrapping_add((insn & 0xFF) << 2)),
                size: 4,
                signed: false,
                writeback: None,
            }),
            0b010100..=0b100111 => Ok(self.narrow_load_store(insn)),
            0b101000 | 0b101001 => Ok(Kind::Const {
                d: field(insn, 8, 3),
                value: self.pc_aligned().wrapping_add((insn & 0xFF) << 2),
            }),
            0b101010 | 0b101011 => Ok(alu_plain(
                AluOp::Add,
                field(insn, 8, 3),
                13,
                (insn & 0xFF) << 2,
            )),
            0b101100..=0b101111 => self.narrow_misc(insn),
            0b110000 | 0b110001 => self.narrow_multiple(insn, false),
            0b110010 | 0b110011 => self.narrow_multiple(insn, true),
            0b110100..=0b110111 => self.narrow_branch(insn),
            0b111000 | 0b111001 => {
                self.last_in_it()?;
                let offset = (((insn & 0x7FF) << 21) as i32 >> 20) as u32;
                Ok(Kind::Branch {
                    target: self.pc.wrapping_add(offset) & !1,
                })
            }
            _ => UNDEFINED,
        }
    }

    fn narrow_shift_add_move(&self, insn: u32) -> Decode {
        let s = !self.in_it();
        let op = (insn >> 9) & 0x1F;
        let (d, n, m) = (field(insn, 0, 3), field(insn, 3, 3), field(insn, 6, 3));
        let dn = field(insn, 8, 3);
        let imm8 = insn & 0xFF;
        Ok(match op {
            0b00000..=0b01011 => {
                let imm5 = (insn >> 6) & 0x1F;
                if op >> 2 == 0 && imm5 == 0 {
                    // MOV (register) T2: MOVS, not permitted in an IT block.
                    self.outside_it()?;
                }
                let (shift, amount) = decode_imm_shift(op >> 2, imm5);
                Kind::Alu {
                    op: AluOp::Mov,
                    d: Some(d),
                    n: 0,
                    operand: Operand::Reg {
                        m: n,
                        shift,
                        amount: amount as u8,
                    },
                    s,
                }
            }
            0b01100..=0b01111 => Kind::Alu {
                op: if op & 1 == 0 { AluOp::Add } else { AluOp::Sub },
                d: Some(d),
                n,
                operand: if op & 2 == 0 {
                    reg(m)
                } else {
                    imm(u32::from(m))
                },
                s,
            },
            0b10000..=0b10011 => Kind::Alu {
                op: AluOp::Mov,
                d: Some(dn),
                n: 0,
                operand: imm(imm8),
                s,
            },
            0b10100..=0b10111 => Kind::Alu {
                op: AluOp::Sub,
                d: None,
                n: dn,
                operand: imm(imm8),
                s: true,
            },
            _ => Kind::Alu {
                op: if op >> 2 == 0b110 {
                    AluOp::Add
                } else {
                    AluOp::Sub
                },
                d: Some(dn),
                n: dn,
                operand: imm(imm8),
                s,
            },
        })
    }

    fn narrow_data_processing(&self, insn: u32) -> Decode {
        let s = !self.in_it();
        let (dn, m) = (field(insn, 0, 3), field(insn, 3, 3));
        let alu = |op, d, s| Kind::Alu {
            op,
            d,
            n: dn,
            operand: reg(m),
            s,
        };
        let shift = |shift| Kind::ShiftReg {
            shift,
            d: dn,
            n: dn,
            m,
            s,
        };
        Ok(match (insn >> 6) & 0xF {
            0b0000 => alu(AluOp::And, Some(dn), s),
            0b0001 => alu(AluOp::Eor, Some(dn), s),
            0b0010 => shift(Shift::Lsl),
            0b0011 => shift(Shift::Lsr),
            0b0100 => shift(Shift::Asr),
            0b0101 => alu(AluOp::Adc, Some(dn), s),
            0b0110 => alu(AluOp::Sbc, Some(dn), s),
            0b0111 => shift(Shift::Ror),
            0b1000 => alu(AluOp::And, None, true),
            0b1001 => Kind::Alu {
                op: AluOp::Rsb,
                d: Some(dn),
                n: m,
                operand: imm(0),
                s,
            },
            0b1010 => alu(AluOp::Sub, None, true),
            0b1011 => alu(AluOp::Add, None, true),
            0b1100 => alu(AluOp::Orr, Some(dn), s),
            0b1101 => Kind::Mul { d: dn, n: dn, m, s },
            0b1110 => alu(AluOp::Bic, Some(dn), s),
            _ => alu(AluOp::Mvn, Some(dn), s),
        })
    }

    fn narrow_special(&self, insn: u32) -> Decode {
        let m = field(insn, 3, 4);
        let dn = (((insn >> 4) & 8) | (insn & 7)) as u8;
        match (insn >> 6) & 0xF {
            0b0000..=0b0011 => {
                if dn == 15 && m == 15 {
                    return UNDEFINED;
                }
                if dn == 15 {
                    self.last_in_it()?;
                    return Ok(Kind::BranchRegister { m, offset: self.pc });
                }
                if m == 15 {
                    return Ok(alu_plain(AluOp::Add, dn, dn, self.pc));
                }
                Ok(Kind::Alu {
                    op: AluOp::Add,
                    d: Some(dn),
                    n: dn,
                    operand: reg(m),
                    s: false,
                })
            }
            0b0100 => UNDEFINED,
            0b0101..=0b0111 => {
                if (dn < 8 && m < 8) || dn == 15 || m == 15 {
                    return UNDEFINED;
                }
                Ok(Kind::Alu {
                    op: AluOp::Sub,
                    d: None,
                    n: dn,
                    operand: reg(m),
                    s: true,
                })
            }
            0b1000..=0b1011 => {
                if dn == 15 {
                    self.last_in_it()?;
                    return Ok(if m == 15 {
                        Kind::Branch {
                            target: self.pc & !1,
                        }
                    } else {
                        Kind::BranchRegister { m, offset: 0 }
                    });
                }
                if m == 15 {
                    return Ok(Kind::Const {
                        d: dn,
                        value: self.pc,
                    });
                }
                Ok(Kind::Alu {
                    op: AluOp::Mov,
                    d: Some(dn),
                    n: 0,
                    operand: reg(m),
                    s: false,
                })
            }
            op => {
                if insn & 7 != 0 {
                    return UNDEFINED;
                }
                self.last_in_it()?;
                let link = op & 0b0010 != 0;
                if link && m == 15 {
                    return UNDEFINED;
                }
                Ok(Kind::BranchExchange {
                    m: (m != 15).then_some(m),
                    link,
                })
            }
        }
    }

    fn narrow_load_store(&self, insn: u32) -> Kind {
        let t = field(insn, 0, 3);
        let n = field(insn, 3, 3);
        let op_b = (insn >> 9) & 7;
        let imm5 = ((insn >> 6) & 0x1F) as i32;
        let (t, addr, size, load, signed) = match insn >> 12 {
            0b0101 => {
                let addr = Addr::Index {
                    n,
                    m: field(insn, 6, 3),
                    shift: 0,
                };
                let (size, load, signed) = match op_b {
                    0b000 => (4, false, false),
                    0b001 => (2, false, false),
                    0b010 => (1, false, false),
                    0b011 => (1, true, true),
                    0b100 => (4, true, false),
                    0b101 => (2, true, false),
                    0b110 => (1, true, false),
                    _ => (2, true, true),
                };
                (t, addr, size, load, signed)
            }
            op_a => {
                let load = op_b & 0b100 != 0;
                let (t, n, offset, size) = match op_a {
                    0b0110 => (t, n, imm5 << 2, 4),
                    0b0111 => (t, n, imm5, 1),
                    0b1000 => (t, n, imm5 << 1, 2),
                    _ => (field(insn, 8, 3), 13, ((insn & 0xFF) << 2) as i32, 4),
                };
                (t, Addr::Offset { n, offset }, size, load, false)
            }
        };
        if load {
            Kind::Load {
                t,
                addr,
                size,
                signed,
                writeback: None,
            }
        } else {
            Kind::Store {
                t,
                addr,
                size,
                writeback: None,
            }
        }
    }

    fn narrow_misc(&self, insn: u32) -> Decode {
        let op = (insn >> 5) & 0x7F;
        let (d, m) = (field(insn, 0, 3), field(insn, 3, 3));
        match op {
            0b0110011 => self.cps(insn),
            0b0000000..=0b0000011 => Ok(alu_plain(AluOp::Add, 13, 13, (insn & 0x7F) << 2)),
            0b0000100..=0b0000111 => Ok(alu_plain(AluOp::Sub, 13, 13, (insn & 0x7F) << 2)),
            0b0001000..=0b0001111
            | 0b0011000..=0b0011111
            | 0b1001000..=0b1001111
            | 0b1011000..=0b1011111 => {
                if !self.features.thumb2 {
                    return UNDEFINED;
                }
                self.outside_it()?;
                let offset = ((insn >> 2) & 0x3E) | ((insn >> 3) & 0x40);
                Ok(Kind::CompareBranch {
                    n: d,
                    nonzero: insn & 0x800 != 0,
                    target: self.pc.wrapping_add(offset) & !1,
                })
            }
            0b0010000..=0b0010111 => {
                let kind = (op >> 1) & 3;
                Ok(Kind::Extend {
                    d,
                    n: None,
                    m,
                    rotate: 0,
                    what: if kind & 1 == 0 {
                        Extend::Half
                    } else {
                        Extend::Byte
                    },
                    signed: kind & 2 == 0,
                })
            }
            0b0100000..=0b0101111 => {
                push(((insn & 0xFF) | ((insn & 0x100) << 6)) as u16).ok_or(Exit::Undefined)
            }
            0b1010000..=0b1010011 | 0b1010110..=0b1010111 => Ok(Kind::Unary {
                d,
                m,
                op: match (op >> 1) & 3 {
                    0 => Unary::Rev,
                    1 => Unary::Rev16,
                    _ => Unary::Revsh,
                },
            }),
            0b1100000..=0b1101111 => self.pop(((insn & 0xFF) | ((insn & 0x100) << 7)) as u16),
            0b1110000..=0b1110111 => Err(Exit::Breakpoint),
            0b1111000..=0b1111111 => self.it_and_hints(insn),
            _ => UNDEFINED,
        }
    }

    fn cps(&self, insn: u32) -> Decode {
        let (disable, primask, faultmask) = (insn & 0x10 != 0, insn & 2 != 0, insn & 1 != 0);
        if insn & 0xC != 0 || (!primask && !faultmask) {
            return UNDEFINED;
        }
        self.outside_it()?;
        Ok(Kind::Cps {
            disable,
            primask,
            faultmask,
        })
    }

    fn it_and_hints(&self, insn: u32) -> Decode {
        let (first_cond, mask) = ((insn >> 4) & 0xF, insn & 0xF);
        if mask == 0 {
            return hint(first_cond);
        }
        if !self.features.thumb2
            || first_cond == 0xF
            || (first_cond == 0xE && mask.count_ones() != 1)
        {
            return UNDEFINED;
        }
        self.outside_it()?;
        Ok(Kind::It(((first_cond << 4) | mask) as u8))
    }

    fn pop(&self, list: u16) -> Decode {
        if list == 0 || list & 0xC000 == 0xC000 {
            return UNDEFINED;
        }
        if list & 0x8000 != 0 {
            self.last_in_it()?;
        }
        Ok(load_multiple(
            13,
            list,
            0,
            Some(4 * list.count_ones() as i32),
        ))
    }

    fn narrow_multiple(&self, insn: u32, load: bool) -> Decode {
        let n = field(insn, 8, 3);
        let list = (insn & 0xFF) as u16;
        if list == 0 {
            return UNDEFINED;
        }
        let end = 4 * list.count_ones() as i32;
        Ok(if load {
            let writeback = (list & (1 << n) == 0).then_some(end);
            load_multiple(n, list, 0, writeback)
        } else {
            store_multiple(n, list, 0, Some(end))
        })
    }

    fn narrow_branch(&self, insn: u32) -> Decode {
        let cond = field(insn, 8, 4);
        match cond {
            0b1110 => UNDEFINED,
            0b1111 => Err(Exit::Supervisor),
            _ => {
                self.outside_it()?;
                let offset = (((insn & 0xFF) << 24) as i32 >> 23) as u32;
                Ok(Kind::BranchCond {
                    cond,
                    target: self.pc.wrapping_add(offset) & !1,
                })
            }
        }
    }
}

/// NOP, YIELD, WFE, WFI, SEV; the unallocated hints execute as NOPs.
fn hint(number: u32) -> Decode {
    match number {
        1 => Ok(Kind::Yield),
        2 => Ok(Kind::WaitForEvent),
        3 => Err(Exit::Sleep),
        4 => Ok(Kind::SendEvent),
        _ => Ok(Kind::Nop),
    }
}

fn load_multiple(n: u8, list: u16, start: i32, writeback: Option<i32>) -> Kind {
    Kind::LoadMulti {
        n,
        list,
        start,
        writeback,
    }
}

fn store_multiple(n: u8, list: u16, start: i32, writeback: Option<i32>) -> Kind {
    Kind::StoreMulti {
        n,
        list,
        start,
        writeback,
    }
}

fn push(list: u16) -> Option<Kind> {
    if list == 0 {
        return None;
    }
    let bytes = 4 * list.count_ones() as i32;
    Some(store_multiple(13, list, -bytes, Some(-bytes)))
}

// ----------------------------------------------------------------------
// 32-bit instructions (A5.3)
// ----------------------------------------------------------------------

/// The special-register numbers MRS and MSR accept (Table B5-1).
fn special_register(sysm: u32) -> Option<Special> {
    Some(match sysm {
        0..=3 | 5..=7 => Special::Psr {
            apsr: sysm & 4 == 0,
            ipsr: sysm & 1 != 0,
        },
        8 => Special::Msp,
        9 => Special::Psp,
        16 => Special::Primask,
        17 | 18 => Special::Basepri,
        19 => Special::Faultmask,
        20 => Special::Control,
        _ => return None,
    })
}

/// B T4 / BL offset: `S:I1:I2:imm10:imm11:'0'` with `I = NOT(J XOR S)`.
fn branch_offset24(insn: u32) -> u32 {
    let hw1 = insn >> 16;
    let s = (hw1 >> 10) & 1;
    let i1 = !(((insn >> 13) & 1) ^ s) & 1;
    let i2 = !(((insn >> 11) & 1) ^ s) & 1;
    let imm = (s << 24) | (i1 << 23) | (i2 << 22) | ((hw1 & 0x3FF) << 12) | ((insn & 0x7FF) << 1);
    ((imm << 7) as i32 >> 7) as u32
}

impl Decoder {
    fn wide(&self, insn: u32) -> Decode {
        let op1 = (insn >> 27) & 3;
        let op2 = (insn >> 20) & 0x7F;
        let op = (insn >> 15) & 1;
        if !self.features.thumb2 && !(op1 == 0b10 && op == 1) {
            return UNDEFINED;
        }
        match op1 {
            0b01 => {
                if op2 & 0b1100100 == 0 {
                    self.load_store_multiple(insn)
                } else if op2 & 0b1100100 == 0b0000100 {
                    self.load_store_dual_exclusive(insn)
                } else if op2 & 0b1100000 == 0b0100000 {
                    self.shifted_register(insn)
                } else {
                    UNDEFINED
                }
            }
            0b10 if op == 1 => self.branches_misc(insn),
            0b10 if op2 & 0b0100000 == 0 => self.modified_immediate(insn),
            0b10 => self.plain_immediate(insn),
            _ => {
                if op2 & 0b1110001 == 0 {
                    self.store_single(insn)
                } else if op2 & 0b1100111 == 0b0000001 {
                    self.load_narrow(insn, 1)
                } else if op2 & 0b1100111 == 0b0000011 {
                    self.load_narrow(insn, 2)
                } else if op2 & 0b1100111 == 0b0000101 {
                    self.load_word(insn)
                } else if op2 & 0b1110000 == 0b0100000 {
                    self.register(insn)
                } else if op2 & 0b1111000 == 0b0110000 {
                    self.multiply(insn)
                } else if op2 & 0b1111000 == 0b0111000 {
                    self.long_multiply_divide(insn)
                } else {
                    UNDEFINED
                }
            }
        }
    }

    fn branches_misc(&self, insn: u32) -> Decode {
        let op = (insn >> 20) & 0x7F;
        let op1 = (insn >> 12) & 7;
        if !self.features.thumb2
            && !(op1 & 0b101 == 0b101 || (op1 & 0b101 == 0 && op & 0b0111000 == 0b0111000))
        {
            return UNDEFINED;
        }
        match op1 {
            0b000 | 0b010 => {
                if op & 0b0111000 != 0b0111000 {
                    return self.branch_conditional(insn);
                }
                match op {
                    0b0111000 | 0b0111001 => self.msr(insn),
                    0b0111010 => {
                        if (insn >> 8) & 7 != 0 {
                            return UNDEFINED;
                        }
                        match insn & 0xFF {
                            number @ 0..=4 => hint(number),
                            _ => Ok(Kind::Nop),
                        }
                    }
                    0b0111011 => match (insn >> 4) & 0xF {
                        0b0010 => Ok(Kind::ClearExclusive),
                        0b0100 | 0b0101 => Ok(Kind::Barrier),
                        0b0110 => Ok(Kind::InstructionBarrier),
                        _ => UNDEFINED,
                    },
                    0b0111110 | 0b0111111 => mrs(insn),
                    _ => UNDEFINED,
                }
            }
            0b001 | 0b011 => {
                self.last_in_it()?;
                Ok(Kind::Branch {
                    target: self.pc.wrapping_add(branch_offset24(insn)) & !1,
                })
            }
            0b101 | 0b111 => {
                self.last_in_it()?;
                Ok(Kind::BranchLink {
                    target: self.pc.wrapping_add(branch_offset24(insn)) & !1,
                })
            }
            _ => UNDEFINED,
        }
    }

    fn branch_conditional(&self, insn: u32) -> Decode {
        self.outside_it()?;
        let hw1 = insn >> 16;
        let s = (hw1 >> 10) & 1;
        let j1 = (insn >> 13) & 1;
        let j2 = (insn >> 11) & 1;
        let imm =
            (s << 20) | (j2 << 19) | (j1 << 18) | ((hw1 & 0x3F) << 12) | ((insn & 0x7FF) << 1);
        let offset = ((imm << 11) as i32 >> 11) as u32;
        Ok(Kind::BranchCond {
            cond: ((hw1 >> 6) & 0xF) as u8,
            target: self.pc.wrapping_add(offset) & !1,
        })
    }

    fn msr(&self, insn: u32) -> Decode {
        let n = field(insn, 16, 4);
        let mask = (insn >> 10) & 3;
        let sysm = insn & 0xFF;
        let Some(to) = special_register(sysm) else {
            return UNDEFINED;
        };
        if bad(n)
            || mask == 0
            || (mask != 0b10 && sysm > 3)
            || (mask & 1 != 0 && !self.features.dsp)
        {
            return UNDEFINED;
        }
        Ok(match to {
            Special::Psr { apsr: true, .. } => Kind::MsrApsr {
                n,
                nzcvq: mask & 2 != 0,
                ge: mask & 1 != 0,
            },
            // Writes to IPSR and EPSR are ignored.
            Special::Psr { .. } => Kind::Msr {
                n,
                to: Special::Zero,
            },
            Special::Basepri if sysm == 18 => Kind::Msr {
                n,
                to: Special::BasepriMax,
            },
            to => Kind::Msr { n, to },
        })
    }

    // ------------------------------------------------------------------
    // Data processing
    // ------------------------------------------------------------------

    /// The common rules of A5.3.1 and A5.3.11.
    fn data_processing(&self, insn: u32, operand: Operand) -> Decode {
        let hw1 = insn >> 16;
        let s = hw1 & 0x10 != 0;
        let n = field(insn, 16, 4);
        let d = field(insn, 8, 4);
        let m_bad = matches!(operand, Operand::Reg { m, .. } if bad(m));
        let op = match (hw1 >> 5) & 0xF {
            0b0000 => AluOp::And,
            0b0001 => AluOp::Bic,
            0b0010 if n == 15 => AluOp::Mov,
            0b0010 => AluOp::Orr,
            0b0011 if n == 15 => AluOp::Mvn,
            0b0011 => AluOp::Orn,
            0b0100 => AluOp::Eor,
            0b1000 => AluOp::Add,
            0b1010 => AluOp::Adc,
            0b1011 => AluOp::Sbc,
            0b1101 => AluOp::Sub,
            0b1110 => AluOp::Rsb,
            _ => return UNDEFINED,
        };
        let compare = d == 15 && matches!(op, AluOp::And | AluOp::Eor | AluOp::Add | AluOp::Sub);
        if d == 15 && !(compare && s) {
            return UNDEFINED;
        }
        let invalid = match op {
            AluOp::Add | AluOp::Sub => n == 15 || m_bad || (d == 13 && n != 13),
            AluOp::Mov | AluOp::Mvn => bad(d) || m_bad,
            _ => (bad(d) && !compare) || bad(n) || m_bad,
        };
        if invalid {
            return UNDEFINED;
        }
        Ok(Kind::Alu {
            op,
            d: (!compare).then_some(d),
            n,
            operand,
            s,
        })
    }

    fn modified_immediate(&self, insn: u32) -> Decode {
        let imm12 = ((insn >> 15) & 0x800) | ((insn >> 4) & 0x700) | (insn & 0xFF);
        // The carry in is unchanged exactly when the constant is not rotated.
        let (value, _) = thumb_expand_imm_c(imm12, false).ok_or(Exit::Undefined)?;
        let carry = (imm12 >> 10 != 0).then_some(value >> 31 != 0);
        self.data_processing(insn, Operand::Imm { value, carry })
    }

    fn shifted_register(&self, insn: u32) -> Decode {
        let hw1 = insn >> 16;
        let op = (hw1 >> 5) & 0xF;
        let s = hw1 & 0x10 != 0;
        let (n, d, m) = (field(insn, 16, 4), field(insn, 8, 4), field(insn, 0, 4));
        let ty = (insn >> 4) & 3;
        let imm5 = ((insn >> 10) & 0x1C) | ((insn >> 6) & 3);
        if insn & 0x8000 != 0 {
            return UNDEFINED;
        }
        let (shift, amount) = decode_imm_shift(ty, imm5);
        let operand = Operand::Reg {
            m,
            shift,
            amount: amount as u8,
        };
        if op == 0b0110 {
            if !self.features.dsp || s || ty & 1 != 0 || bad(d) || bad(n) || bad(m) {
                return UNDEFINED;
            }
            return Ok(Kind::Pack {
                d,
                n,
                m,
                shift,
                amount: amount as u8,
                tb: ty & 2 != 0,
            });
        }
        if op == 0b0010 && n == 15 {
            let plain_move = ty == 0 && imm5 == 0;
            let invalid = if plain_move && !s {
                d == 15 || m == 15 || (d == 13 && m == 13)
            } else {
                bad(d) || bad(m)
            };
            if invalid {
                return UNDEFINED;
            }
            return Ok(Kind::Alu {
                op: AluOp::Mov,
                d: Some(d),
                n: 0,
                operand,
                s,
            });
        }
        if n == 13
            && d == 13
            && matches!(op, 0b1000 | 0b1101)
            && (shift != Shift::Lsl || amount > 3)
        {
            return UNDEFINED;
        }
        self.data_processing(insn, operand)
    }

    fn plain_immediate(&self, insn: u32) -> Decode {
        let op = (insn >> 20) & 0x1F;
        let (n, d) = (field(insn, 16, 4), field(insn, 8, 4));
        let imm12 = ((insn >> 15) & 0x800) | ((insn >> 4) & 0x700) | (insn & 0xFF);
        let imm5 = (((insn >> 10) & 0x1C) | ((insn >> 6) & 3)) as u8;
        let low5 = field(insn, 0, 5);
        match op {
            0b00000 | 0b01010 => {
                let sub = op == 0b01010;
                if d == 15 || (d == 13 && n != 13) {
                    return UNDEFINED;
                }
                if n == 15 {
                    let base = self.pc_aligned();
                    let value = if sub {
                        base.wrapping_sub(imm12)
                    } else {
                        base.wrapping_add(imm12)
                    };
                    return Ok(Kind::Const { d, value });
                }
                let op = if sub { AluOp::Sub } else { AluOp::Add };
                Ok(alu_plain(op, d, n, imm12))
            }
            0b00100 | 0b01100 => {
                if bad(d) {
                    return UNDEFINED;
                }
                let imm16 = (((insn >> 4) & 0xF000) | imm12) as u16;
                Ok(if op == 0b00100 {
                    Kind::Const {
                        d,
                        value: u32::from(imm16),
                    }
                } else {
                    Kind::Movt { d, imm16 }
                })
            }
            0b10000 | 0b10010 | 0b11000 | 0b11010 => {
                if bad(d) || bad(n) || insn & 0x20 != 0 {
                    return UNDEFINED;
                }
                let signed = op & 0b01000 == 0;
                let sh = op & 0b00010 != 0;
                if sh && imm5 == 0 {
                    if !self.features.dsp || insn & 0x30 != 0 {
                        return UNDEFINED;
                    }
                    return Ok(Kind::Saturate16 {
                        d,
                        n,
                        signed,
                        bits: field(insn, 0, 4) + u8::from(signed),
                    });
                }
                let (shift, amount) = decode_imm_shift(if sh { 2 } else { 0 }, u32::from(imm5));
                Ok(Kind::Saturate {
                    d,
                    n,
                    shift,
                    amount: amount as u8,
                    signed,
                    bits: low5 + u8::from(signed),
                })
            }
            0b10100 | 0b11100 => {
                if bad(d) || bad(n) || imm5 + low5 > 31 || insn & 0x20 != 0 {
                    return UNDEFINED;
                }
                Ok(Kind::BitField {
                    d,
                    n,
                    lsb: imm5,
                    width: low5 + 1,
                    signed: op == 0b10100,
                })
            }
            0b10110 => {
                if bad(d) || n == 13 || low5 < imm5 || insn & 0x20 != 0 {
                    return UNDEFINED;
                }
                Ok(Kind::BitInsert {
                    d,
                    n: (n != 15).then_some(n),
                    lsb: imm5,
                    width: low5 - imm5 + 1,
                })
            }
            _ => UNDEFINED,
        }
    }

    fn register(&self, insn: u32) -> Decode {
        if (insn >> 12) & 0xF != 0xF {
            return UNDEFINED;
        }
        let op1 = field(insn, 20, 4);
        let op2 = field(insn, 4, 4);
        let (n, d, m) = (field(insn, 16, 4), field(insn, 8, 4), field(insn, 0, 4));
        if op1 < 8 && op2 == 0 {
            if bad(d) || bad(n) || bad(m) {
                return UNDEFINED;
            }
            return Ok(Kind::ShiftReg {
                shift: Shift::from_type(u32::from(op1 >> 1)),
                d,
                n,
                m,
                s: op1 & 1 != 0,
            });
        }
        if op1 < 6 && op2 & 0b1000 != 0 {
            let add = n != 15;
            let dual = op1 & 0b0110 == 0b0010;
            if op2 & 0b0100 != 0
                || bad(d)
                || bad(m)
                || n == 13
                || ((add || dual) && !self.features.dsp)
            {
                return UNDEFINED;
            }
            return Ok(Kind::Extend {
                d,
                n: add.then_some(n),
                m,
                rotate: (op2 & 3) * 8,
                what: match op1 >> 1 {
                    0 => Extend::Half,
                    1 => Extend::DualByte,
                    _ => Extend::Byte,
                },
                signed: op1 & 1 == 0,
            });
        }
        if op1 & 0b1000 != 0 && op2 & 0b1000 == 0 {
            let op = Parallel {
                signed: op2 & 0b0100 == 0,
                op: op1 & 7,
                kind: op2 & 3,
            };
            if !self.features.dsp
                || op.kind == 3
                || matches!(op.op, 0b011 | 0b111)
                || bad(d)
                || bad(n)
                || bad(m)
            {
                return UNDEFINED;
            }
            return Ok(Kind::Parallel { d, n, m, op });
        }
        if op1 & 0b1100 == 0b1000 && op2 & 0b1100 == 0b1000 {
            return self.misc_operations(op1 & 3, op2 & 3, n, d, m);
        }
        UNDEFINED
    }

    fn misc_operations(&self, op1: u8, op2: u8, n: u8, d: u8, m: u8) -> Decode {
        if bad(d) || bad(n) || bad(m) {
            return UNDEFINED;
        }
        let unary = |op| {
            // Rm is encoded in both register fields.
            if n == m {
                Ok(Kind::Unary { d, m, op })
            } else {
                UNDEFINED
            }
        };
        match (op1, op2) {
            (0b00, _) if self.features.dsp => Ok(Kind::SaturatingAdd {
                d,
                n,
                m,
                double: op2 & 1 != 0,
                subtract: op2 & 2 != 0,
            }),
            (0b01, 0b00) => unary(Unary::Rev),
            (0b01, 0b01) => unary(Unary::Rev16),
            (0b01, 0b10) => unary(Unary::Rbit),
            (0b01, _) => unary(Unary::Revsh),
            (0b11, 0b00) => unary(Unary::Clz),
            (0b10, 0b00) if self.features.dsp => Ok(Kind::Select { d, n, m }),
            _ => UNDEFINED,
        }
    }

    fn multiply(&self, insn: u32) -> Decode {
        let op1 = (insn >> 20) & 7;
        let op2 = (insn >> 4) & 3;
        let (a, d) = (field(insn, 12, 4), field(insn, 8, 4));
        let (n, m) = (field(insn, 16, 4), field(insn, 0, 4));
        if insn & 0xC0 != 0 || bad(d) || bad(n) || bad(m) || a == 13 {
            return UNDEFINED;
        }
        if op1 != 0 && !self.features.dsp {
            return UNDEFINED;
        }
        let acc = (a != 15).then_some(a);
        Ok(match (op1, op2) {
            (0b000, 0b00) if acc.is_none() => Kind::Mul { d, n, m, s: false },
            (0b000, 0b00 | 0b01) => {
                if acc.is_none() {
                    return UNDEFINED;
                }
                Kind::MulAcc {
                    d,
                    n,
                    m,
                    a,
                    subtract: op2 == 1,
                }
            }
            (0b001, _) => Kind::HalfMul {
                d,
                n,
                m,
                a: acc,
                product: HalfProduct::Single {
                    n_top: op2 & 2 != 0,
                    m_top: op2 & 1 != 0,
                },
            },
            (0b010 | 0b100, 0b00 | 0b01) => Kind::HalfMul {
                d,
                n,
                m,
                a: acc,
                product: HalfProduct::Dual {
                    subtract: op1 == 0b100,
                    exchange: op2 & 1 != 0,
                },
            },
            (0b011, 0b00 | 0b01) => Kind::WideMul {
                d,
                n,
                m,
                a: acc,
                m_top: op2 & 1 != 0,
            },
            (0b101 | 0b110, 0b00 | 0b01) => {
                if op1 == 0b110 && acc.is_none() {
                    return UNDEFINED;
                }
                Kind::HighMul {
                    d,
                    n,
                    m,
                    a: acc,
                    subtract: op1 == 0b110,
                    round: op2 & 1 != 0,
                }
            }
            (0b111, 0b00) => Kind::AbsDiffSum { d, n, m, a: acc },
            _ => return UNDEFINED,
        })
    }

    fn long_multiply_divide(&self, insn: u32) -> Decode {
        let op1 = (insn >> 20) & 7;
        let op2 = (insn >> 4) & 0xF;
        let (lo, hi) = (field(insn, 12, 4), field(insn, 8, 4));
        let (n, m) = (field(insn, 16, 4), field(insn, 0, 4));
        if bad(n) || bad(m) {
            return UNDEFINED;
        }
        if matches!((op1, op2), (0b001 | 0b011, 0b1111)) {
            if lo != 0xF || bad(hi) {
                return UNDEFINED;
            }
            return Ok(Kind::Div {
                d: hi,
                n,
                m,
                signed: op1 == 0b001,
            });
        }
        if bad(lo) || bad(hi) || lo == hi {
            return UNDEFINED;
        }
        let long = |signed, acc| Kind::LongMul {
            lo,
            hi,
            n,
            m,
            signed,
            acc,
        };
        let halves = |product| Kind::HalfMulLong {
            lo,
            hi,
            n,
            m,
            product,
        };
        let (kind, dsp) = match (op1, op2) {
            (0b000, 0) => (long(true, LongAcc::None), false),
            (0b010, 0) => (long(false, LongAcc::None), false),
            (0b100, 0) => (long(true, LongAcc::Pair), false),
            (0b110, 0) => (long(false, LongAcc::Pair), false),
            (0b110, 0b0110) => (long(false, LongAcc::Halves), true),
            (0b100, 0b1000..=0b1011) => (
                halves(HalfProduct::Single {
                    n_top: op2 & 2 != 0,
                    m_top: op2 & 1 != 0,
                }),
                true,
            ),
            (0b100 | 0b101, 0b1100 | 0b1101) => (
                halves(HalfProduct::Dual {
                    subtract: op1 == 0b101,
                    exchange: op2 & 1 != 0,
                }),
                true,
            ),
            _ => return UNDEFINED,
        };
        if dsp && !self.features.dsp {
            return UNDEFINED;
        }
        Ok(kind)
    }
}

fn mrs(insn: u32) -> Decode {
    let d = field(insn, 8, 4);
    if bad(d) {
        return UNDEFINED;
    }
    let from = special_register(insn & 0xFF).ok_or(Exit::Undefined)?;
    Ok(Kind::Mrs { d, from })
}
