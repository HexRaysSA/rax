//! Andes and T-Head vendor instructions.

use rax_model_riscv::vector::sext5;
use rax_model_riscv::{Insn, Op, Trap};

use super::{sign_extend, word};
use crate::cpu::RiscVCpu;

pub(super) fn andes_bitfield(a: u64, msb: u8, lsb: u8, signed: bool) -> u64 {
    if msb < lsb {
        return 0;
    }
    let width = (msb - lsb + 1) as u32;
    let mask = if width >= 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    };
    let v = (a >> lsb) & mask;
    if signed && width > 0 && width < 64 && (v & (1u64 << (width - 1))) != 0 {
        v | !mask
    } else {
        v
    }
}

pub(super) fn andes_byte_scan(op: Op, a: u64, b: u64, rv32: bool) -> u64 {
    let n = if rv32 { 4 } else { 8 };
    let byte = |v: u64, i: usize| ((v >> (i * 8)) & 0xff) as u8;
    let no_match = n as u64;
    match op {
        Op::NdsFfb => {
            let needle = (b & 0xff) as u8;
            (0..n)
                .find(|&i| byte(a, i) == needle)
                .map(|i| i as u64)
                .unwrap_or(no_match)
        }
        Op::NdsFfmism => (0..n)
            .find(|&i| byte(a, i) != byte(b, i))
            .map(|i| i as u64)
            .unwrap_or(no_match),
        Op::NdsFfzmism => (0..n)
            .find(|&i| {
                let ax = byte(a, i);
                let bx = byte(b, i);
                ax == 0 || bx == 0 || ax != bx
            })
            .map(|i| i as u64)
            .unwrap_or(no_match),
        Op::NdsFlmism => (0..n)
            .rev()
            .find(|&i| byte(a, i) != byte(b, i))
            .map(|i| i as u64)
            .unwrap_or(no_match),
        _ => unreachable!(),
    }
}

#[derive(Clone, Copy)]
pub(super) struct TheadMemKind {
    load: bool,
    size: usize,
    signed: bool,
    pre: bool,
}

impl TheadMemKind {
    const fn load(size: usize, signed: bool) -> Self {
        Self {
            load: true,
            size,
            signed,
            pre: false,
        }
    }

    const fn store(size: usize) -> Self {
        Self {
            load: false,
            size,
            signed: false,
            pre: false,
        }
    }

    const fn auto_load(size: usize, signed: bool, pre: bool) -> Self {
        Self {
            load: true,
            size,
            signed,
            pre,
        }
    }

    const fn auto_store(size: usize, pre: bool) -> Self {
        Self {
            load: false,
            size,
            signed: false,
            pre,
        }
    }
}

pub(super) fn thead_auto_mem(op: Op) -> Option<TheadMemKind> {
    use Op::*;
    Some(match op {
        ThLbia => TheadMemKind::auto_load(1, true, false),
        ThLbib => TheadMemKind::auto_load(1, true, true),
        ThLbuia => TheadMemKind::auto_load(1, false, false),
        ThLbuib => TheadMemKind::auto_load(1, false, true),
        ThLhia => TheadMemKind::auto_load(2, true, false),
        ThLhib => TheadMemKind::auto_load(2, true, true),
        ThLhuia => TheadMemKind::auto_load(2, false, false),
        ThLhuib => TheadMemKind::auto_load(2, false, true),
        ThLwia => TheadMemKind::auto_load(4, true, false),
        ThLwib => TheadMemKind::auto_load(4, true, true),
        ThLwuia => TheadMemKind::auto_load(4, false, false),
        ThLwuib => TheadMemKind::auto_load(4, false, true),
        ThLdia => TheadMemKind::auto_load(8, false, false),
        ThLdib => TheadMemKind::auto_load(8, false, true),
        ThSbia => TheadMemKind::auto_store(1, false),
        ThSbib => TheadMemKind::auto_store(1, true),
        ThShia => TheadMemKind::auto_store(2, false),
        ThShib => TheadMemKind::auto_store(2, true),
        ThSwia => TheadMemKind::auto_store(4, false),
        ThSwib => TheadMemKind::auto_store(4, true),
        ThSdia => TheadMemKind::auto_store(8, false),
        ThSdib => TheadMemKind::auto_store(8, true),
        _ => return None,
    })
}

pub(super) fn thead_reg_mem(op: Op) -> Option<TheadMemKind> {
    use Op::*;
    Some(match op {
        ThLrb | ThLurb => TheadMemKind::load(1, true),
        ThLrbu | ThLurbu => TheadMemKind::load(1, false),
        ThLrh | ThLurh => TheadMemKind::load(2, true),
        ThLrhu | ThLurhu => TheadMemKind::load(2, false),
        ThLrw | ThLurw => TheadMemKind::load(4, true),
        ThLrwu | ThLurwu => TheadMemKind::load(4, false),
        ThLrd | ThLurd => TheadMemKind::load(8, false),
        ThSrb | ThSurb => TheadMemKind::store(1),
        ThSrh | ThSurh => TheadMemKind::store(2),
        ThSrw | ThSurw => TheadMemKind::store(4),
        ThSrd | ThSurd => TheadMemKind::store(8),
        _ => return None,
    })
}

pub(super) fn thead_pair_mem(op: Op) -> Option<TheadMemKind> {
    use Op::*;
    Some(match op {
        ThLdd => TheadMemKind::load(8, false),
        ThLwd => TheadMemKind::load(4, true),
        ThLwud => TheadMemKind::load(4, false),
        ThSdd => TheadMemKind::store(8),
        ThSwd => TheadMemKind::store(4),
        _ => return None,
    })
}

pub(super) fn thead_fmem(op: Op) -> Option<TheadMemKind> {
    use Op::*;
    Some(match op {
        ThFlrd | ThFlurd => TheadMemKind::load(8, false),
        ThFlrw | ThFlurw => TheadMemKind::load(4, false),
        ThFsrd | ThFsurd => TheadMemKind::store(8),
        ThFsrw | ThFsurw => TheadMemKind::store(4),
        _ => return None,
    })
}

/// Offset of an indexed access: `rs2`, or its low 32 bits for the forms with an
/// unsigned word index, shifted left by `amount`.
fn thead_offset(op: Op, rs2: u64, amount: u32) -> u64 {
    use Op::*;
    let index = match op {
        ThLurb | ThLurbu | ThLurh | ThLurhu | ThLurw | ThLurwu | ThLurd | ThSurb | ThSurh
        | ThSurw | ThSurd | ThFlurw | ThFlurd | ThFsurw | ThFsurd => u64::from(rs2 as u32),
        _ => rs2,
    };
    index.wrapping_shl(amount)
}

pub(super) fn thead_extract(a: u64, msb: u8, lsb: u8, xbits: u32, signed: bool) -> u64 {
    if msb < lsb || lsb as u32 >= xbits {
        return 0;
    }
    let hi = (msb as u32).min(xbits - 1);
    let lo = lsb as u32;
    let width = hi - lo + 1;
    let mask = if width >= 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    };
    let v = (a >> lo) & mask;
    if signed && width < 64 && (v & (1u64 << (width - 1))) != 0 {
        v | !mask
    } else {
        v
    }
}

pub(super) fn thead_ff(a: u64, xbits: u32, one: bool) -> u64 {
    if xbits == 32 {
        let v = a as u32;
        if one {
            v.leading_zeros() as u64
        } else {
            (!v).leading_zeros() as u64
        }
    } else if one {
        a.leading_zeros() as u64
    } else {
        (!a).leading_zeros() as u64
    }
}

pub(super) fn thead_tstnbz(a: u64, rv32: bool) -> u64 {
    let n = if rv32 { 4 } else { 8 };
    let mut out = 0u64;
    for i in 0..n {
        if ((a >> (i * 8)) & 0xff) == 0 {
            out |= 0xffu64 << (i * 8);
        }
    }
    out
}

pub(super) fn thead_mac(op: Op, rd: u64, a: u64, b: u64) -> u64 {
    match op {
        Op::ThMula => rd.wrapping_add(a.wrapping_mul(b)),
        Op::ThMuls => rd.wrapping_sub(a.wrapping_mul(b)),
        Op::ThMulah => {
            let p = (a as i16 as i32).wrapping_mul(b as i16 as i32) as u32;
            word((rd as u32).wrapping_add(p))
        }
        Op::ThMulsh => {
            let p = (a as i16 as i32).wrapping_mul(b as i16 as i32) as u32;
            word((rd as u32).wrapping_sub(p))
        }
        Op::ThMulaw => {
            let p = (a as i32 as i64).wrapping_mul(b as i32 as i64) as u32;
            word((rd as u32).wrapping_add(p))
        }
        Op::ThMulsw => {
            let p = (a as i32 as i64).wrapping_mul(b as i32 as i64) as u32;
            word((rd as u32).wrapping_sub(p))
        }
        _ => unreachable!(),
    }
}

pub(super) fn thead_packl(a: u64, b: u64, xbits: u32) -> u64 {
    let half = xbits / 2;
    let mask = if half >= 64 {
        u64::MAX
    } else {
        (1u64 << half) - 1
    };
    ((b & mask) << half) | (a & mask)
}

pub(super) fn thead_packhl(a: u64, b: u64, xbits: u32) -> u64 {
    let half = xbits / 2;
    let q = half / 2;
    let mask = if q >= 64 { u64::MAX } else { (1u64 << q) - 1 };
    ((b & mask) << q) | ((a >> half) & mask)
}

impl RiscVCpu {
    pub(super) fn exec_thead_auto_mem(&mut self, insn: &Insn) -> Result<(), Trap> {
        let kind = thead_auto_mem(insn.op).expect("T-Head auto memory op");
        let inc = (sext5(insn.rs2) as i64).wrapping_shl(insn.imm as u32) as u64;
        let old_base = self.x(insn.rs1);
        let new_base = old_base.wrapping_add(inc) & self.xmask();
        let addr = if kind.pre { new_base } else { old_base };

        // The base changes only after the access, so an instruction that faults
        // can be restarted.
        if kind.load {
            self.load(insn.rd, addr, 0, kind.size, kind.signed)?;
        } else {
            let updated = kind.pre && insn.rd == insn.rs1 && insn.rs1 != 0;
            let value = if updated { new_base } else { self.x(insn.rd) };
            self.store(addr, 0, value, kind.size)?;
        }
        self.set_x(insn.rs1, new_base);
        Ok(())
    }

    pub(super) fn exec_thead_reg_mem(&mut self, insn: &Insn) -> Result<(), Trap> {
        let kind = thead_reg_mem(insn.op).expect("T-Head indexed memory op");
        let offset = thead_offset(insn.op, self.x(insn.rs2), insn.imm as u32);
        let addr = self.x(insn.rs1).wrapping_add(offset) & self.xmask();
        if kind.load {
            self.load(insn.rd, addr, 0, kind.size, kind.signed)
        } else {
            self.store(addr, 0, self.x(insn.rd), kind.size)
        }
    }

    pub(super) fn exec_thead_pair_mem(&mut self, insn: &Insn) -> Result<(), Trap> {
        let kind = thead_pair_mem(insn.op).expect("T-Head pair memory op");
        let addr = self.x(insn.rs1).wrapping_add(insn.imm as u64) & self.xmask();
        if kind.load {
            // The first destination can be the base, which a restart after a
            // fault of the second access needs.
            let second = addr.wrapping_add(kind.size as u64) & self.xmask();
            let values = [
                self.load_value(addr, kind.size)?,
                self.load_value(second, kind.size)?,
            ];
            for (register, value) in [insn.rd, insn.rs2].into_iter().zip(values) {
                let extended = if kind.signed {
                    sign_extend(value, kind.size)
                } else {
                    value
                };
                self.set_x(register, extended);
            }
            Ok(())
        } else {
            self.store(addr, 0, self.x(insn.rd), kind.size)?;
            self.store(
                addr.wrapping_add(kind.size as u64),
                0,
                self.x(insn.rs2),
                kind.size,
            )
        }
    }

    pub(super) fn exec_thead_fmem(&mut self, insn: &Insn) -> Result<(), Trap> {
        let kind = thead_fmem(insn.op).expect("T-Head FP indexed memory op");
        let offset = thead_offset(insn.op, self.x(insn.rs2), insn.imm as u32);
        let addr = self.x(insn.rs1).wrapping_add(offset) & self.xmask();
        match (kind.load, kind.size) {
            (true, 4) => {
                let bits = self.load_value(addr, 4)?;
                self.set_f(insn.rd, 0xffff_ffff_0000_0000 | bits);
                Ok(())
            }
            (true, 8) => {
                let bits = self.load_value(addr, 8)?;
                self.set_f(insn.rd, bits);
                Ok(())
            }
            (false, 4) => self.store_bytes(addr, &(self.f(insn.rd) as u32).to_le_bytes()),
            (false, 8) => self.store_bytes(addr, &self.f(insn.rd).to_le_bytes()),
            _ => unreachable!(),
        }
    }
}
