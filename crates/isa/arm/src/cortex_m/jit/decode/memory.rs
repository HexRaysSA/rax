//! The 32-bit loads and stores.

use super::super::kind::{Addr, Exit, Kind, Writeback};
use super::{Decode, Decoder, UNDEFINED, bad, field, load_multiple, push, store_multiple};

impl Decoder {
    fn literal(&self, insn: u32) -> Addr {
        let imm12 = insn & 0xFFF;
        let base = self.pc_aligned();
        Addr::Const(if insn & (1 << 23) != 0 {
            base.wrapping_add(imm12)
        } else {
            base.wrapping_sub(imm12)
        })
    }

    pub(super) fn load_word(&self, insn: u32) -> Decode {
        let op1 = (insn >> 23) & 3;
        let op2 = (insn >> 6) & 0x3F;
        let (n, t) = (field(insn, 16, 4), field(insn, 12, 4));
        let (addr, writeback) = if n == 15 {
            if op1 & 2 != 0 {
                return UNDEFINED;
            }
            (self.literal(insn), None)
        } else if op1 == 0b01 {
            (offset(n, (insn & 0xFFF) as i32), None)
        } else if op1 == 0b00 && op2 == 0 {
            (register_offset(insn, n)?, None)
        } else if op1 == 0b00 && (op2 & 0b100100 == 0b100100 || op2 & 0b111100 == 0b110000) {
            immediate8(insn, n)?
        } else if op1 == 0b00 && op2 & 0b111100 == 0b111000 {
            if bad(t) {
                return UNDEFINED;
            }
            (offset(n, (insn & 0xFF) as i32), None)
        } else {
            return UNDEFINED;
        };
        if writeback.is_some() && n == t {
            return UNDEFINED;
        }
        if t == 15 {
            self.last_in_it()?;
            if matches!(addr, Addr::Const(address) if address & 3 != 0) {
                return Err(Exit::Unaligned);
            }
            return Ok(Kind::LoadPc { addr, writeback });
        }
        Ok(Kind::Load {
            t,
            addr,
            size: 4,
            signed: false,
            writeback,
        })
    }

    pub(super) fn load_narrow(&self, insn: u32, size: u8) -> Decode {
        let op1 = (insn >> 23) & 3;
        let op2 = (insn >> 6) & 0x3F;
        let (n, t) = (field(insn, 16, 4), field(insn, 12, 4));
        // `hint` marks the forms that are PLD, PLI or unallocated hints when
        // the target is the PC.
        let ((addr, writeback), hint) = if n == 15 {
            ((self.literal(insn), None), true)
        } else if op1 & 1 != 0 {
            ((offset(n, (insn & 0xFFF) as i32), None), true)
        } else if op2 == 0 {
            ((register_offset(insn, n)?, None), true)
        } else if op2 & 0b111100 == 0b110000 {
            (immediate8(insn, n)?, true)
        } else if op2 & 0b100100 == 0b100100 {
            (immediate8(insn, n)?, false)
        } else if op2 & 0b111100 == 0b111000 {
            ((offset(n, (insn & 0xFF) as i32), None), false)
        } else {
            return UNDEFINED;
        };
        if t == 15 {
            return if hint { Ok(Kind::Nop) } else { UNDEFINED };
        }
        if t == 13 || (writeback.is_some() && n == t) {
            return UNDEFINED;
        }
        Ok(Kind::Load {
            t,
            addr,
            size,
            signed: op1 & 2 != 0,
            writeback,
        })
    }

    pub(super) fn store_single(&self, insn: u32) -> Decode {
        let op1 = (insn >> 21) & 7;
        let (n, t) = (field(insn, 16, 4), field(insn, 12, 4));
        let size = match op1 & 3 {
            0 => 1,
            1 => 2,
            2 => 4,
            _ => return UNDEFINED,
        };
        if n == 15 {
            return UNDEFINED;
        }
        let (addr, writeback) = if op1 & 4 != 0 {
            (offset(n, (insn & 0xFFF) as i32), None)
        } else if insn & 0x800 != 0 {
            immediate8(insn, n)?
        } else if (insn >> 6) & 0x3F == 0 {
            (register_offset(insn, n)?, None)
        } else {
            return UNDEFINED;
        };
        if t == 15 || (t == 13 && size != 4) || (writeback.is_some() && n == t) {
            return UNDEFINED;
        }
        Ok(Kind::Store {
            t,
            addr,
            size,
            writeback,
        })
    }

    pub(super) fn load_store_multiple(&self, insn: u32) -> Decode {
        let op = (insn >> 23) & 3;
        let wback = insn & (1 << 21) != 0;
        let load = insn & (1 << 20) != 0;
        let n = field(insn, 16, 4);
        let list = insn as u16;
        let count = list.count_ones();
        match (op, load) {
            (0b01, true) if wback && n == 13 => {
                if count < 2 || list & 0x2000 != 0 {
                    return UNDEFINED;
                }
                return self.pop(list);
            }
            (0b10, false) if wback && n == 13 => {
                if count < 2 || list & 0xA000 != 0 {
                    return UNDEFINED;
                }
                return push(list).ok_or(Exit::Undefined);
            }
            (0b01 | 0b10, _) => {}
            _ => return UNDEFINED,
        }
        if n == 15 || count < 2 || list & 0x2000 != 0 || (wback && list & (1 << n) != 0) {
            return UNDEFINED;
        }
        if load {
            if list & 0xC000 == 0xC000 {
                return UNDEFINED;
            }
            if list & 0x8000 != 0 {
                self.last_in_it()?;
            }
        } else if list & 0x8000 != 0 {
            return UNDEFINED;
        }
        let bytes = 4 * count as i32;
        let (start, end) = if op == 0b01 {
            (0, bytes)
        } else {
            (-bytes, -bytes)
        };
        let writeback = wback.then_some(end);
        Ok(if load {
            load_multiple(n, list, start, writeback)
        } else {
            store_multiple(n, list, start, writeback)
        })
    }

    pub(super) fn load_store_dual_exclusive(&self, insn: u32) -> Decode {
        let op1 = (insn >> 23) & 3;
        let op2 = (insn >> 20) & 3;
        let op3 = (insn >> 4) & 0xF;
        let (n, t, t2) = (field(insn, 16, 4), field(insn, 12, 4), field(insn, 8, 4));
        if op1 & 2 != 0 || op2 & 2 != 0 {
            return self.load_store_dual(insn, op2 & 1 != 0, n, t, t2);
        }
        let word_offset = ((insn & 0xFF) << 2) as u16;
        match (op1, op2) {
            (0b00, 0b00) => {
                let d = t2;
                if bad(d) || bad(t) || n == 15 || d == n || d == t {
                    return UNDEFINED;
                }
                Ok(Kind::StoreExclusive {
                    d,
                    t,
                    n,
                    offset: word_offset,
                    size: 4,
                })
            }
            (0b00, 0b01) => {
                if bad(t) || n == 15 || t2 != 0xF {
                    return UNDEFINED;
                }
                Ok(Kind::LoadExclusive {
                    t,
                    n,
                    offset: word_offset,
                    size: 4,
                })
            }
            (0b01, 0b00) => {
                let d = field(insn, 0, 4);
                let size = match op3 {
                    0b0100 => 1,
                    0b0101 => 2,
                    _ => return UNDEFINED,
                };
                if t2 != 0xF || bad(d) || bad(t) || n == 15 || d == n || d == t {
                    return UNDEFINED;
                }
                Ok(Kind::StoreExclusive {
                    d,
                    t,
                    n,
                    offset: 0,
                    size,
                })
            }
            _ => match op3 {
                0b0000 | 0b0001 => {
                    let m = field(insn, 0, 4);
                    if (insn >> 8) & 0xFF != 0xF0 || n == 13 || bad(m) {
                        return UNDEFINED;
                    }
                    self.last_in_it()?;
                    Ok(Kind::TableBranch {
                        n: (n != 15).then_some(n),
                        m,
                        halfwords: op3 == 1,
                    })
                }
                0b0100 | 0b0101 => {
                    if t2 != 0xF || insn & 0xF != 0xF || bad(t) || n == 15 {
                        return UNDEFINED;
                    }
                    Ok(Kind::LoadExclusive {
                        t,
                        n,
                        offset: 0,
                        size: if op3 == 0b0100 { 1 } else { 2 },
                    })
                }
                _ => UNDEFINED,
            },
        }
    }

    fn load_store_dual(&self, insn: u32, load: bool, n: u8, t: u8, t2: u8) -> Decode {
        let (p, u, w) = (
            insn & (1 << 24) != 0,
            insn & (1 << 23) != 0,
            insn & (1 << 21) != 0,
        );
        let imm32 = ((insn & 0xFF) << 2) as i32;
        if bad(t) || bad(t2) || (w && (n == t || n == t2)) || (load && t == t2) {
            return UNDEFINED;
        }
        if n == 15 && (!load || w || !p) {
            return UNDEFINED;
        }
        let delta = if u { imm32 } else { -imm32 };
        let addr = if n == 15 {
            Addr::Const(self.pc_aligned().wrapping_add_signed(delta))
        } else {
            offset(n, if p { delta } else { 0 })
        };
        let writeback = w.then_some(Writeback { n, delta });
        Ok(if load {
            Kind::LoadDual {
                t,
                t2,
                addr,
                writeback,
            }
        } else {
            Kind::StoreDual {
                t,
                t2,
                addr,
                writeback,
            }
        })
    }
}

fn offset(n: u8, offset: i32) -> Addr {
    Addr::Offset { n, offset }
}

/// The register-offset forms: `[Rn, Rm, LSL #imm2]`.
fn register_offset(insn: u32, n: u8) -> Result<Addr, Exit> {
    let m = field(insn, 0, 4);
    if bad(m) {
        return Err(Exit::Undefined);
    }
    Ok(Addr::Index {
        n,
        m,
        shift: field(insn, 4, 2),
    })
}

/// The forms with an 8-bit offset: `P`, `U` and `W` are hw2 bits 10, 9 and 8.
/// P = W = 0 is UNDEFINED.
fn immediate8(insn: u32, n: u8) -> Result<(Addr, Option<Writeback>), Exit> {
    let (p, u, w) = (insn & 0x400 != 0, insn & 0x200 != 0, insn & 0x100 != 0);
    if !p && !w {
        return Err(Exit::Undefined);
    }
    let imm8 = (insn & 0xFF) as i32;
    let delta = if u { imm8 } else { -imm8 };
    Ok((
        offset(n, if p { delta } else { 0 }),
        w.then_some(Writeback { n, delta }),
    ))
}
