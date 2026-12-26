//! Integer arithmetic, bit manipulation, and Zcmp and Zcmt instructions.

use rax_model_riscv::{Insn, Op, Trap};

use crate::cpu::RiscVCpu;

impl RiscVCpu {
    #[inline]
    fn shamt(&self, v: u64) -> u32 {
        (v & (self.xbits() as u64 - 1)) as u32
    }
    #[inline]
    pub(super) fn sll(&self, a: u64, sh: u64) -> u64 {
        let s = self.shamt(sh);
        if self.rv32() {
            ((a as u32) << s) as u64
        } else {
            a << s
        }
    }
    #[inline]
    pub(super) fn srl(&self, a: u64, sh: u64) -> u64 {
        let s = self.shamt(sh);
        if self.rv32() {
            ((a as u32) >> s) as u64
        } else {
            a >> s
        }
    }
    #[inline]
    pub(super) fn sra(&self, a: u64, sh: u64) -> u64 {
        let s = self.shamt(sh);
        if self.rv32() {
            (((a as u32 as i32) >> s) as u32) as u64
        } else {
            ((a as i64) >> s) as u64
        }
    }
    #[inline]
    pub(super) fn rol(&self, a: u64, sh: u64) -> u64 {
        let s = self.shamt(sh);
        if self.rv32() {
            (a as u32).rotate_left(s) as u64
        } else {
            a.rotate_left(s)
        }
    }
    #[inline]
    pub(super) fn ror(&self, a: u64, sh: u64) -> u64 {
        let s = self.shamt(sh);
        if self.rv32() {
            (a as u32).rotate_right(s) as u64
        } else {
            a.rotate_right(s)
        }
    }
    #[inline]
    pub(super) fn clz(&self, a: u64) -> u64 {
        if self.rv32() {
            (a as u32).leading_zeros() as u64
        } else {
            a.leading_zeros() as u64
        }
    }
    #[inline]
    pub(super) fn ctz(&self, a: u64) -> u64 {
        if self.rv32() {
            (a as u32).trailing_zeros() as u64
        } else {
            a.trailing_zeros() as u64
        }
    }

    // ---------------------------------------------------------------
    // M-extension helpers (XLEN-aware high-multiply and divide).
    // ---------------------------------------------------------------

    pub(super) fn mulh(&self, a: u64, b: u64) -> u64 {
        if self.rv32() {
            (((a as i32 as i64) * (b as i32 as i64)) >> 32) as u32 as u64
        } else {
            (((a as i64 as i128) * (b as i64 as i128)) >> 64) as u64
        }
    }
    pub(super) fn mulhsu(&self, a: u64, b: u64) -> u64 {
        if self.rv32() {
            (((a as i32 as i64) * (b as u32 as i64)) >> 32) as u32 as u64
        } else {
            (((a as i64 as i128) * (b as u128 as i128)) >> 64) as u64
        }
    }
    pub(super) fn mulhu(&self, a: u64, b: u64) -> u64 {
        if self.rv32() {
            (((a as u32 as u64) * (b as u32 as u64)) >> 32) as u32 as u64
        } else {
            (((a as u128) * (b as u128)) >> 64) as u64
        }
    }
    pub(super) fn div(&self, a: u64, b: u64) -> u64 {
        if self.rv32() {
            let (x, y) = (a as i32, b as i32);
            let r = if y == 0 {
                -1
            } else if x == i32::MIN && y == -1 {
                i32::MIN
            } else {
                x / y
            };
            r as u32 as u64
        } else {
            let (x, y) = (a as i64, b as i64);
            let r = if y == 0 {
                -1
            } else if x == i64::MIN && y == -1 {
                i64::MIN
            } else {
                x / y
            };
            r as u64
        }
    }
    pub(super) fn divu(&self, a: u64, b: u64) -> u64 {
        if self.rv32() {
            let (x, y) = (a as u32, b as u32);
            (if y == 0 { u32::MAX } else { x / y }) as u64
        } else {
            if b == 0 { u64::MAX } else { a / b }
        }
    }
    pub(super) fn rem(&self, a: u64, b: u64) -> u64 {
        if self.rv32() {
            let (x, y) = (a as i32, b as i32);
            let r = if y == 0 {
                x
            } else if x == i32::MIN && y == -1 {
                0
            } else {
                x % y
            };
            r as u32 as u64
        } else {
            let (x, y) = (a as i64, b as i64);
            let r = if y == 0 {
                x
            } else if x == i64::MIN && y == -1 {
                0
            } else {
                x % y
            };
            r as u64
        }
    }
    pub(super) fn remu(&self, a: u64, b: u64) -> u64 {
        if self.rv32() {
            let (x, y) = (a as u32, b as u32);
            (if y == 0 { x } else { x % y }) as u64
        } else {
            if b == 0 { a } else { a % b }
        }
    }

    pub(super) fn exec_zcmp_stack(&mut self, insn: &Insn, _pc: u64) -> Result<(), Trap> {
        let Some(count) = zcmp_reg_count(insn.rd) else {
            return Err(Trap::illegal(insn.raw));
        };
        let slotsize = if self.rv32() { 4 } else { 8 };
        let stack_adj = insn.imm as u64;
        match insn.op {
            Op::CmPush => {
                let old_sp = self.x(2);
                let new_sp = old_sp.wrapping_sub(stack_adj) & self.xmask();
                for slot in 0..count {
                    let reg =
                        zcmp_reg_at(count - 1 - slot).expect("slot checked by zcmp_reg_count");
                    let off = stack_adj.wrapping_sub(((slot + 1) * slotsize) as u64);
                    self.store(new_sp, off, self.x(reg), slotsize)?;
                }
                self.set_x(2, new_sp);
            }
            Op::CmPop | Op::CmPopRetz | Op::CmPopRet => {
                let sp = self.x(2);
                let mut restored_ra = self.x(1);
                for slot in 0..count {
                    let reg =
                        zcmp_reg_at(count - 1 - slot).expect("slot checked by zcmp_reg_count");
                    let off = stack_adj.wrapping_sub(((slot + 1) * slotsize) as u64);
                    let addr = sp.wrapping_add(off) & self.xmask();
                    let val = self.load_value(addr, slotsize)?;
                    if reg == 1 {
                        restored_ra = val;
                    }
                    self.set_x(reg, val);
                }
                self.set_x(2, sp.wrapping_add(stack_adj));
                if matches!(insn.op, Op::CmPopRetz) {
                    self.set_x(10, 0);
                }
                if matches!(insn.op, Op::CmPopRet | Op::CmPopRetz) {
                    self.pc = restored_ra & !1 & self.xmask();
                }
            }
            _ => unreachable!(),
        }
        Ok(())
    }

    pub(super) fn exec_zcmt(&mut self, insn: &Insn, pc: u64) -> Result<(), Trap> {
        if self.jvt & 0x3f != 0 {
            return Err(Trap::illegal(insn.raw));
        }
        let entry_size = if self.rv32() { 4 } else { 8 };
        let addr = (self.jvt & !0x3f)
            .wrapping_add((insn.imm as u64).wrapping_mul(entry_size as u64))
            & self.xmask();
        let target = self.fetch_table_entry(addr, entry_size)?;
        if matches!(insn.op, Op::CmJalt) {
            self.set_x(1, pc.wrapping_add(insn.len as u64));
        }
        self.pc = target & !1 & self.xmask();
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        self.jit.observe_jump(insn, pc, self.pc);
        Ok(())
    }
}

fn zcmp_reg_count(rlist: u8) -> Option<usize> {
    match rlist {
        4 => Some(1),
        5 => Some(2),
        6 => Some(3),
        7..=14 => Some((rlist - 3) as usize),
        15 => Some(13),
        _ => None,
    }
}

fn zcmp_reg_at(slot: usize) -> Option<u8> {
    match slot {
        0 => Some(1),                          // ra
        1 => Some(8),                          // s0/fp
        2 => Some(9),                          // s1
        3..=12 => Some(18 + (slot as u8 - 3)), // s2..s11
        _ => None,
    }
}

/// 32-bit word division/remainder (RV64 DIVW/DIVUW/REMW/REMUW), sign-extended.
pub(super) fn divw(a: u32, b: u32, signed: bool, rem: bool) -> u64 {
    if signed {
        let (x, y) = (a as i32, b as i32);
        let r = if rem {
            if y == 0 {
                x
            } else if x == i32::MIN && y == -1 {
                0
            } else {
                x % y
            }
        } else if y == 0 {
            -1
        } else if x == i32::MIN && y == -1 {
            i32::MIN
        } else {
            x / y
        };
        r as i64 as u64
    } else {
        let r = if rem {
            if b == 0 { a } else { a % b }
        } else if b == 0 {
            u32::MAX
        } else {
            a / b
        };
        r as i32 as i64 as u64
    }
}

/// `ctz`/`clz` of a 32-bit value with the all-zero special case (== 32).
pub(super) fn clz_ctz_w(v: u32, ctz: bool) -> u64 {
    if ctz {
        v.trailing_zeros() as u64
    } else {
        v.leading_zeros() as u64
    }
}

/// Zbb `orc.b`: each byte becomes 0xFF if any of its bits are set, else 0x00.
pub(super) fn orc_b(a: u64, xmask: u64) -> u64 {
    let mut out = 0u64;
    for i in 0..8 {
        let byte = (a >> (i * 8)) & 0xff;
        if byte != 0 {
            out |= 0xffu64 << (i * 8);
        }
    }
    out & xmask
}

/// Xsoteria `grev`/`grevi`: 32-bit generalized bit-reverse (standard RISC-V
/// bitmanip GREV). The control takes the low 5 bits; each stage conditionally
/// swaps bit groups of width 1, 2, 4, 8, 16. `grev32(x, 31)` is a full bit
/// reverse; `grev32(x, 24)` is `rev8` (whole-word byte swap).
pub(super) fn grev32(rs1: u32, ctrl: u32) -> u32 {
    let mut x = rs1;
    let s = ctrl & 31;
    if s & 1 != 0 {
        x = ((x & 0x5555_5555) << 1) | ((x & 0xAAAA_AAAA) >> 1);
    }
    if s & 2 != 0 {
        x = ((x & 0x3333_3333) << 2) | ((x & 0xCCCC_CCCC) >> 2);
    }
    if s & 4 != 0 {
        x = ((x & 0x0F0F_0F0F) << 4) | ((x & 0xF0F0_F0F0) >> 4);
    }
    if s & 8 != 0 {
        x = ((x & 0x00FF_00FF) << 8) | ((x & 0xFF00_FF00) >> 8);
    }
    if s & 16 != 0 {
        x = (x << 16) | (x >> 16);
    }
    x
}

/// Xsoteria `fls`: find last (most-significant) set bit, 1-based; `fls(0) == 0`,
/// `fls(1) == 1`, `fls(0x8000_0000) == 32`. Equivalent to `32 - clz`.
pub(super) fn fls32(rs1: u32) -> u64 {
    (32 - rs1.leading_zeros()) as u64
}

/// Zbb `rev8`: reverse byte order across the whole register.
pub(super) fn rev8(a: u64, rv32: bool) -> u64 {
    if rv32 {
        (a as u32).swap_bytes() as u64
    } else {
        a.swap_bytes()
    }
}

/// Zbkb `brev8`: reverse the bit order within each byte.
pub(super) fn brev8(a: u64) -> u64 {
    let mut out = 0u64;
    for i in 0..8 {
        let byte = ((a >> (i * 8)) & 0xff) as u8;
        out |= (byte.reverse_bits() as u64) << (i * 8);
    }
    out
}

/// Zbkb `zip` for RV32: lower-half bits go to even positions, upper-half bits
/// go to odd positions.
pub(super) fn zip32(a: u32) -> u32 {
    let mut out = 0u32;
    for i in 0..16 {
        out |= ((a >> i) & 1) << (i * 2);
        out |= ((a >> (i + 16)) & 1) << (i * 2 + 1);
    }
    out
}

/// Zbkb `unzip`, the inverse of [`zip32`].
pub(super) fn unzip32(a: u32) -> u32 {
    let mut out = 0u32;
    for i in 0..16 {
        out |= ((a >> (i * 2)) & 1) << i;
        out |= ((a >> (i * 2 + 1)) & 1) << (i + 16);
    }
    out
}

/// Carry-less multiply (low XLEN bits).
pub(super) fn clmul(a: u64, b: u64, xbits: u32) -> u64 {
    let mut out: u64 = 0;
    for i in 0..xbits {
        if (b >> i) & 1 != 0 {
            out ^= a << i;
        }
    }
    mask_xbits(out, xbits)
}

/// Carry-less multiply high (bits [2*XLEN-1 : XLEN]).
pub(super) fn clmulh(a: u64, b: u64, xbits: u32) -> u64 {
    let mut out: u64 = 0;
    for i in 1..xbits {
        if (b >> i) & 1 != 0 {
            out ^= a >> (xbits - i);
        }
    }
    mask_xbits(out, xbits)
}

/// Carry-less multiply reversed.
pub(super) fn clmulr(a: u64, b: u64, xbits: u32) -> u64 {
    let mut out: u64 = 0;
    for i in 0..xbits {
        if (b >> i) & 1 != 0 {
            out ^= a >> (xbits - i - 1);
        }
    }
    mask_xbits(out, xbits)
}

#[inline]
fn mask_xbits(v: u64, xbits: u32) -> u64 {
    if xbits >= 64 {
        v
    } else {
        v & ((1u64 << xbits) - 1)
    }
}
