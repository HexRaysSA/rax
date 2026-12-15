//! Register pairs, predicates, widening and arithmetic helpers.

use super::{OpcodeEmitter, Registers};
use crate::smir::ir::flags::FlagUpdate;
use crate::smir::ir::ops::OpKind;
use crate::smir::ir::types::{Condition, OpWidth, SrcOperand, VReg};

impl OpcodeEmitter<'_> {
    // read a 64-bit register pair (even := low, odd := high) into a
    // fresh W64 temp = (R(odd) << 32) | R(even).
    pub(super) fn read_pair(&mut self, reg: u8) -> VReg {
        let even = reg & !1;
        let hi = self.ctx.alloc_vreg();
        let pair = self.ctx.alloc_vreg();
        self.emit(OpKind::Shl {
            dst: hi,
            src: self.lifter.hex_reg(even + 1),
            amount: SrcOperand::Imm(32),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        });
        self.emit(OpKind::Or {
            dst: pair,
            src1: hi,
            src2: SrcOperand::Reg(self.lifter.hex_reg(even)),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        });
        pair
    }

    // write a W64 temp `val` into a register pair `reg`.
    pub(super) fn write_pair(&mut self, reg: u8, val: VReg) {
        let even = reg & !1;
        let v = val;
        let hi = self.ctx.alloc_vreg();
        self.emit(OpKind::Mov {
            dst: self.lifter.hex_reg(even),
            src: SrcOperand::Reg(v),
            width: OpWidth::W32,
        });
        self.emit(OpKind::Shr {
            dst: hi,
            src: v,
            amount: SrcOperand::Imm(32),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        });
        self.emit(OpKind::Mov {
            dst: self.lifter.hex_reg(even + 1),
            src: SrcOperand::Reg(hi),
            width: OpWidth::W32,
        });
    }

    // a binary W64 op of two pair temps -> dst pair.
    pub(super) fn pair_binop(&mut self, mk: impl FnOnce(VReg, VReg, VReg) -> OpKind) {
        let Registers { rd_n, .. } = self.regs;
        let a = self.read_pair(self.field(b's'));
        let b = self.read_pair(self.field(b't'));
        let r = self.ctx.alloc_vreg();
        self.emit(mk(r, a, b));
        self.write_pair(rd_n, r);
    }

    // write a 32-bit value temp into Rd.
    pub(super) fn set_r(&mut self, val: VReg) {
        let Registers { rd, .. } = self.regs;
        let v = val;
        self.emit(OpKind::Mov {
            dst: rd,
            src: SrcOperand::Reg(v),
            width: OpWidth::W32,
        });
    }

    // write a FULL-BYTE predicate (`f8BITSOF`: 0xff if true else 0x00)
    // from a condition-bearing flag set. Compares `a` vs `b` (W32) and sets
    // predicate Pd to 0xff/0x00 matching the Hexagon hardware predicate byte.
    pub(super) fn cmp_set_pred(&mut self, pred: u8, a: VReg, b: SrcOperand, cond: Condition) {
        self.emit(OpKind::Cmp {
            src1: a,
            src2: b,
            width: OpWidth::W32,
        });
        let truth = self.ctx.alloc_vreg();
        self.emit(OpKind::SetCC {
            dst: truth,
            cond: cond,
            width: OpWidth::W32,
        });
        // Expand 0/1 -> 0x00/0xff: negate gives 0x00/0xffffffff, mask byte.
        self.pred_full(pred, truth);
    }

    // expand a 0/1 truth vreg to a full predicate byte (0x00/0xff,
    // i.e. f8BITSOF) and store it into predicate register P{pred}. The
    // negate (`0 - truth`) yields 0x00/0xffffffff; masking the low byte gives
    // 0x00/0xff — the architectural Hexagon scalar-compare predicate value.
    pub(super) fn pred_full(&mut self, pred: u8, truth: VReg) {
        let neg = self.ctx.alloc_vreg();
        self.emit(OpKind::Neg {
            dst: neg,
            src: truth,
            width: OpWidth::W32,
            flags: FlagUpdate::None,
        });
        self.emit(OpKind::And {
            dst: self.lifter.hex_pred(pred),
            src1: neg,
            src2: SrcOperand::Imm(0xff),
            width: OpWidth::W32,
            flags: FlagUpdate::None,
        });
    }

    // read predicate `P{pred}` AS A BRANCH/SELECT CONDITION — the
    // Hexagon `if (Pu)`/mux forms test `fLSBOLD(Pu)`, i.e. ONLY bit 0. With
    // the full-byte predicate this must be masked: yields a fresh temp =
    // `P{pred} & 1` (a clean 0/1 condition for Select/CMove).
    pub(super) fn pred_cond(&mut self, pred: u8) -> VReg {
        let c = self.ctx.alloc_vreg();
        self.emit(OpKind::And {
            dst: c,
            src1: self.lifter.hex_pred(pred),
            src2: SrcOperand::Imm(1),
            width: OpWidth::W32,
            flags: FlagUpdate::None,
        });
        c
    }

    // extract a 16-bit half of `reg` (W32) and sign/zero-extend it
    // to a full 32-bit value in a fresh temp. `high` selects bits 31:16
    // (true) vs 15:0 (false); `uns` selects unsigned (zero) extension.
    //   signed low  -> SignExtend(W16->W32)         = (Rs as i16) as i32
    //   signed high -> Sar(Rs, 16, W32)             = (Rs as i32) >> 16
    //   unsigned low  -> And(Rs, 0xffff)            = Rs & 0xffff
    //   unsigned high -> Shr(Rs, 16, W32)           = Rs >> 16
    pub(super) fn half_ext(&mut self, reg: VReg, high: bool, uns: bool) -> VReg {
        let v = self.ctx.alloc_vreg();
        match (high, uns) {
            (false, false) => self.emit(OpKind::SignExtend {
                dst: v,
                src: reg,
                from_width: OpWidth::W16,
                to_width: OpWidth::W32,
            }),
            (true, false) => self.emit(OpKind::Sar {
                dst: v,
                src: reg,
                amount: SrcOperand::Imm(16),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            }),
            (false, true) => self.emit(OpKind::And {
                dst: v,
                src1: reg,
                src2: SrcOperand::Imm(0xffff),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            }),
            (true, true) => self.emit(OpKind::Shr {
                dst: v,
                src: reg,
                amount: SrcOperand::Imm(16),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            }),
        };
        v
    }

    // Signed half-lane `n` (0..3) of a register pair whose even base is
    // `base`, sign-extended to a full W64 temp. Half N lives in register
    // R(base + N/2), high half when N is odd. Used by the pair-sourced
    // vmpy2es/vdmpy* families (fGETHALF over a 64-bit pair).
    pub(super) fn pair_half_w64(&mut self, base: u8, n: u8) -> VReg {
        let reg = self.lifter.hex_reg((base & !1) + (n / 2));
        let h = self.half_ext(reg, n % 2 == 1, false);
        let w = self.ctx.alloc_vreg();
        self.emit(OpKind::SignExtend {
            dst: w,
            src: h,
            from_width: OpWidth::W32,
            to_width: OpWidth::W64,
        });
        w
    }

    // Signed 16x16 product (full i64) of pair-half `sn` of Rss and pair-half
    // `tn` of Rtt, optionally `:<<1` scaled. Returns a W64 temp.
    pub(super) fn pair_mpy16_w64(&mut self, sn: u8, tn: u8, s1: bool) -> VReg {
        let a = self.pair_half_w64(self.field(b's'), sn);
        let b = self.pair_half_w64(self.field(b't'), tn);
        let p = self.ctx.alloc_vreg();
        self.emit(OpKind::MulS {
            dst_lo: p,
            dst_hi: None,
            src1: a,
            src2: SrcOperand::Reg(b),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        });
        if s1 {
            let s = self.ctx.alloc_vreg();
            self.emit(OpKind::Shl {
                dst: s,
                src: p,
                amount: SrcOperand::Imm(1),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            });
            s
        } else {
            p
        }
    }

    // W64 add of two temps -> fresh temp.
    pub(super) fn add_w64(&mut self, a: VReg, b: VReg) -> VReg {
        let r = self.ctx.alloc_vreg();
        self.emit(OpKind::Add {
            dst: r,
            src1: a,
            src2: SrcOperand::Reg(b),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        });
        r
    }

    // Byte lane `n` of register `reg` (W32), {signed,unsigned}-extended to
    // a full W64 temp. fGETBYTE / fGETUBYTE over a 32-bit word.
    //   signed:   ((reg >> 8n) & 0xff) as i8 as i64
    //   unsigned: ((reg >> 8n) & 0xff) as i64
    pub(super) fn byte_w64(&mut self, reg: VReg, n: u8, uns: bool) -> VReg {
        let shifted = self.ctx.alloc_vreg();
        self.emit(OpKind::Shr {
            dst: shifted,
            src: reg,
            amount: SrcOperand::Imm((n as i64) * 8),
            width: OpWidth::W32,
            flags: FlagUpdate::None,
        });
        let w = self.ctx.alloc_vreg();
        if uns {
            let m = self.ctx.alloc_vreg();
            self.emit(OpKind::And {
                dst: m,
                src1: shifted,
                src2: SrcOperand::Imm(0xff),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            });
            self.emit(OpKind::ZeroExtend {
                dst: w,
                src: m,
                from_width: OpWidth::W8,
                to_width: OpWidth::W64,
            });
        } else {
            self.emit(OpKind::SignExtend {
                dst: w,
                src: shifted,
                from_width: OpWidth::W8,
                to_width: OpWidth::W64,
            });
        }
        w
    }

    // Byte lane `n` (0..7) of a register pair (even base `base`),
    // {signed,unsigned}-extended to W64. Byte N is in register R(base+N/4).
    pub(super) fn pair_byte_w64(&mut self, base: u8, n: u8, uns: bool) -> VReg {
        let reg = self.lifter.hex_reg((base & !1) + (n / 4));
        self.byte_w64(reg, n % 4, uns)
    }

    // Signed 8x8 product (full i64) of byte lane `a` of `ra` (signedness
    // `ua`) and byte lane `b` of `rb` (signedness `ub`). The sem always
    // uses `mpy16ss(getbyte,..)`, i.e. a signed product of the (already
    // sign/zero-extended) byte values, so a signed W64 multiply is exact.
    pub(super) fn byte_mpy_w64(&mut self, va: VReg, vb: VReg) -> VReg {
        let p = self.ctx.alloc_vreg();
        self.emit(OpKind::MulS {
            dst_lo: p,
            dst_hi: None,
            src1: va,
            src2: SrcOperand::Reg(vb),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        });
        p
    }

    // SatN(signed-32, sticky OVF) of a W64 temp -> fresh temp.
    pub(super) fn sat32_w64(&mut self, v: VReg) -> VReg {
        let r = self.ctx.alloc_vreg();
        self.emit(OpKind::SatN {
            dst: r,
            src: SrcOperand::Reg(v),
            sat_bits: 32,
            signed: true,
            set_ovf: true,
            width: OpWidth::W64,
        });
        r
    }

    // W64 sub of two temps -> fresh temp.
    pub(super) fn sub_w64(&mut self, a: VReg, b: VReg) -> VReg {
        let r = self.ctx.alloc_vreg();
        self.emit(OpKind::Sub {
            dst: r,
            src1: a,
            src2: SrcOperand::Reg(b),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        });
        r
    }

    // Sign-extend a full 32-bit register to a W64 temp (`Rx as i32 as i64`).
    pub(super) fn word_se_w64(&mut self, reg: VReg) -> VReg {
        let w = self.ctx.alloc_vreg();
        self.emit(OpKind::SignExtend {
            dst: w,
            src: reg,
            from_width: OpWidth::W32,
            to_width: OpWidth::W64,
        });
        w
    }
}
