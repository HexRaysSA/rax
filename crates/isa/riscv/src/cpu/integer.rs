use super::*;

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
        Ok(())
    }
}
