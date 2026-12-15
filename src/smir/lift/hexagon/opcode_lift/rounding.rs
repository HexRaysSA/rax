//! Rounding, saturation, conditional transfers and masks.

use super::{OpcodeEmitter, Registers};
use crate::isa::hexagon::opcode::Opcode;
use crate::smir::ir::flags::FlagUpdate;
use crate::smir::ir::ops::OpKind;
use crate::smir::ir::types::{Condition, OpWidth, SrcOperand};

impl OpcodeEmitter<'_> {
    pub(super) fn rounding(&mut self) -> bool {
        let op = self.dop.opcode;
        let Registers {
            rs,
            rt,
            rd_n,
            rx_n,
            rd,
            ..
        } = self.regs;
        match op {
            // round-to-nearest half-up (A4_round_ri/rr[_sat])
            // fRNDN(Rs,N) = sxt32->64(Rs) + (N? 1<<(N-1) : 0);  result >>N.
            // _sat: sat32(rndn) THEN >>N.
            Opcode::A4_round_ri
            | Opcode::A4_round_rr
            | Opcode::A4_round_ri_sat
            | Opcode::A4_round_rr_sat => {
                let sat = matches!(op, Opcode::A4_round_ri_sat | Opcode::A4_round_rr_sat);
                let imm_n = matches!(op, Opcode::A4_round_ri | Opcode::A4_round_ri_sat);
                // sxt32->64(Rs)
                let s64 = self.ctx.alloc_vreg();
                self.emit(OpKind::SignExtend {
                    dst: s64,
                    src: rs,
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                });
                if imm_n {
                    let n = self.unsigned_imm(b'i') & 0x1f;
                    let bias: i64 = if n == 0 { 0 } else { 1i64 << (n - 1) };
                    let rnd = self.ctx.alloc_vreg();
                    self.emit(OpKind::Add {
                        dst: rnd,
                        src1: s64,
                        src2: SrcOperand::Imm(bias),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    let val = if sat {
                        let s = self.ctx.alloc_vreg();
                        self.emit(OpKind::SatN {
                            dst: s,
                            src: SrcOperand::Reg(rnd),
                            sat_bits: 32,
                            signed: true,
                            set_ovf: true,
                            width: OpWidth::W64,
                        });
                        s
                    } else {
                        rnd
                    };
                    self.emit(OpKind::Sar {
                        dst: rd,
                        src: val,
                        amount: SrcOperand::Imm(n as i64),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                } else {
                    // N = Rt & 0x1f; bias = (N==0)?0:(1<<(N-1)) = (1<<N)>>1, but
                    // for N==0 (1<<0)>>1 = 0, so bias = (1<<N) >> 1 works for all N.
                    let n = self.ctx.alloc_vreg();
                    self.emit(OpKind::And {
                        dst: n,
                        src1: rt,
                        src2: SrcOperand::Imm(0x1f),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                    let one = self.ctx.alloc_vreg();
                    self.emit(OpKind::Mov {
                        dst: one,
                        src: SrcOperand::Imm(1),
                        width: OpWidth::W64,
                    });
                    let oneshl = self.ctx.alloc_vreg();
                    self.emit(OpKind::Shl {
                        dst: oneshl,
                        src: one,
                        amount: SrcOperand::Reg(n),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    let bias = self.ctx.alloc_vreg();
                    self.emit(OpKind::Shr {
                        dst: bias,
                        src: oneshl,
                        amount: SrcOperand::Imm(1),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    let rnd = self.ctx.alloc_vreg();
                    self.emit(OpKind::Add {
                        dst: rnd,
                        src1: s64,
                        src2: SrcOperand::Reg(bias),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    let val = if sat {
                        let s = self.ctx.alloc_vreg();
                        self.emit(OpKind::SatN {
                            dst: s,
                            src: SrcOperand::Reg(rnd),
                            sat_bits: 32,
                            signed: true,
                            set_ovf: true,
                            width: OpWidth::W64,
                        });
                        s
                    } else {
                        rnd
                    };
                    self.emit(OpKind::Sar {
                        dst: rd,
                        src: val,
                        amount: SrcOperand::Reg(n),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                }
            }

            // A2_roundsat: Rd = high word of sat64(Rss + 0x8000_0000)
            // fADDSAT64(tmp, Rss, 0x80000000); Rd = word1(tmp).  Reuse the same
            // sign-based 64-bit saturating-add model as A2_addpsat, with a const.
            Opcode::A2_roundsat => {
                let a = self.read_pair(self.field(b's'));
                let b = self.ctx.alloc_vreg();
                self.emit(OpKind::Mov {
                    dst: b,
                    src: SrcOperand::Imm(0x8000_0000),
                    width: OpWidth::W64,
                });
                let sum = self.ctx.alloc_vreg();
                self.emit(OpKind::Add {
                    dst: sum,
                    src1: a,
                    src2: SrcOperand::Reg(b),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                // overflow = (~(a^b) & (a^sum)) < 0
                let axb = self.ctx.alloc_vreg();
                self.emit(OpKind::Xor {
                    dst: axb,
                    src1: a,
                    src2: SrcOperand::Reg(b),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let naxb = self.ctx.alloc_vreg();
                self.emit(OpKind::Not {
                    dst: naxb,
                    src: axb,
                    width: OpWidth::W64,
                });
                let axs = self.ctx.alloc_vreg();
                self.emit(OpKind::Xor {
                    dst: axs,
                    src1: a,
                    src2: SrcOperand::Reg(sum),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let ov = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: ov,
                    src1: naxb,
                    src2: SrcOperand::Reg(axs),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let ovf_p = self.ctx.alloc_vreg();
                self.emit(OpKind::Cmp {
                    src1: ov,
                    src2: SrcOperand::Imm(0),
                    width: OpWidth::W64,
                });
                self.emit(OpKind::SetCC {
                    dst: ovf_p,
                    cond: Condition::Slt,
                    width: OpWidth::W64,
                });
                // clamp = (a<0)? i64::MIN : i64::MAX
                let a_neg = self.ctx.alloc_vreg();
                self.emit(OpKind::Cmp {
                    src1: a,
                    src2: SrcOperand::Imm(0),
                    width: OpWidth::W64,
                });
                self.emit(OpKind::SetCC {
                    dst: a_neg,
                    cond: Condition::Slt,
                    width: OpWidth::W64,
                });
                let cmin = self.ctx.alloc_vreg();
                self.emit(OpKind::Mov {
                    dst: cmin,
                    src: SrcOperand::Imm(i64::MIN),
                    width: OpWidth::W64,
                });
                let cmax = self.ctx.alloc_vreg();
                self.emit(OpKind::Mov {
                    dst: cmax,
                    src: SrcOperand::Imm(i64::MAX),
                    width: OpWidth::W64,
                });
                let clamp = self.ctx.alloc_vreg();
                self.emit(OpKind::Select {
                    dst: clamp,
                    cond: a_neg,
                    src_true: cmin,
                    src_false: cmax,
                    width: OpWidth::W64,
                });
                let tmp = self.ctx.alloc_vreg();
                self.emit(OpKind::Select {
                    dst: tmp,
                    cond: ovf_p,
                    src_true: clamp,
                    src_false: sum,
                    width: OpWidth::W64,
                });
                // Rd = word1(tmp) = tmp >> 32
                let hi = self.ctx.alloc_vreg();
                self.emit(OpKind::Shr {
                    dst: hi,
                    src: tmp,
                    amount: SrcOperand::Imm(32),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                self.set_r(hi);
                // sticky OVF
                let big = self.ctx.alloc_vreg();
                self.emit(OpKind::Mov {
                    dst: big,
                    src: SrcOperand::Imm(0x8000_0000),
                    width: OpWidth::W64,
                });
                let zero = self.ctx.alloc_vreg();
                self.emit(OpKind::Mov {
                    dst: zero,
                    src: SrcOperand::Imm(0),
                    width: OpWidth::W64,
                });
                let ovf_drv = self.ctx.alloc_vreg();
                self.emit(OpKind::Select {
                    dst: ovf_drv,
                    cond: ovf_p,
                    src_true: big,
                    src_false: zero,
                    width: OpWidth::W64,
                });
                let sink = self.ctx.alloc_vreg();
                self.emit(OpKind::SatN {
                    dst: sink,
                    src: SrcOperand::Reg(ovf_drv),
                    sat_bits: 32,
                    signed: true,
                    set_ovf: true,
                    width: OpWidth::W64,
                });
            }

            // convergent rounding (A4_cround_ri/rr, A7_croundd_ri/rr)
            // conv_round(a,n): src=sxt(a); rndbit = (a & ((1<<(n-1))-1))==0
            //   ? ((1<<n)&src)>>1 : (1<<(n-1));  result = (src + rndbit) >> n.
            // A zero shift is the identity. The register forms use a dynamic mask.
            Opcode::A4_cround_ri | Opcode::A7_croundd_ri => {
                let is64 = op == Opcode::A7_croundd_ri;
                let w = if is64 { OpWidth::W64 } else { OpWidth::W32 };
                let nmask = if is64 { 0x3f } else { 0x1f };
                let n = self.unsigned_imm(b'i') & nmask;
                if n == 0 {
                    // identity
                    if is64 {
                        let v = self.read_pair(self.field(b's'));
                        self.write_pair(rd_n, v);
                    } else {
                        self.set_r(rs);
                    }
                } else {
                    // src = sign-extended source value (W32 -> already signed for
                    // the >>; for W64 read the pair).
                    let src = if is64 {
                        self.read_pair(self.field(b's'))
                    } else {
                        let v = self.ctx.alloc_vreg();
                        self.emit(OpKind::SignExtend {
                            dst: v,
                            src: rs,
                            from_width: OpWidth::W32,
                            to_width: OpWidth::W64,
                        });
                        v
                    };
                    // op width for the arithmetic: always W64 (matches i128/i64 sem,
                    // 32-bit case is sxt to 64 then >>n keeps the result in range).
                    let aw = OpWidth::W64;
                    // tie = (low (n-1) bits of source == 0).  For the 32-bit form
                    // the sem tests `a` (the raw u32) low bits; for 64-bit it tests
                    // `src` low bits. Use the *source* value's low bits.
                    let low_src = if is64 {
                        src
                    } else {
                        // 32-bit: the tie test uses the raw u32 low bits; sxt does
                        // not change the low n-1 (<31) bits, so `src` is fine.
                        src
                    };
                    let tie_bits: i64 = (1i64 << (n - 1)) - 1;
                    let masked = self.ctx.alloc_vreg();
                    self.emit(OpKind::And {
                        dst: masked,
                        src1: low_src,
                        src2: SrcOperand::Imm(tie_bits),
                        width: aw,
                        flags: FlagUpdate::None,
                    });
                    let is_tie = self.ctx.alloc_vreg();
                    self.emit(OpKind::Cmp {
                        src1: masked,
                        src2: SrcOperand::Imm(0),
                        width: aw,
                    });
                    self.emit(OpKind::SetCC {
                        dst: is_tie,
                        cond: Condition::Eq,
                        width: aw,
                    });
                    // tie rndbit = ((1<<n) & src) >> 1
                    let bitn = self.ctx.alloc_vreg();
                    self.emit(OpKind::And {
                        dst: bitn,
                        src1: src,
                        src2: SrcOperand::Imm(1i64 << n),
                        width: aw,
                        flags: FlagUpdate::None,
                    });
                    let tie_rnd = self.ctx.alloc_vreg();
                    self.emit(OpKind::Shr {
                        dst: tie_rnd,
                        src: bitn,
                        amount: SrcOperand::Imm(1),
                        width: aw,
                        flags: FlagUpdate::None,
                    });
                    // non-tie rndbit = 1<<(n-1)
                    let nt_rnd = self.ctx.alloc_vreg();
                    self.emit(OpKind::Mov {
                        dst: nt_rnd,
                        src: SrcOperand::Imm(1i64 << (n - 1)),
                        width: aw,
                    });
                    let rndbit = self.ctx.alloc_vreg();
                    self.emit(OpKind::Select {
                        dst: rndbit,
                        cond: is_tie,
                        src_true: tie_rnd,
                        src_false: nt_rnd,
                        width: aw,
                    });
                    let summ = self.ctx.alloc_vreg();
                    self.emit(OpKind::Add {
                        dst: summ,
                        src1: src,
                        src2: SrcOperand::Reg(rndbit),
                        width: aw,
                        flags: FlagUpdate::None,
                    });
                    let res = self.ctx.alloc_vreg();
                    self.emit(OpKind::Sar {
                        dst: res,
                        src: summ,
                        amount: SrcOperand::Imm(n as i64),
                        width: aw,
                        flags: FlagUpdate::None,
                    });
                    if is64 {
                        self.write_pair(rd_n, res);
                    } else {
                        self.set_r(res);
                    }
                }
            }

            // clip to signed (#u+1)-bit range (A7_clip)
            // maxv=(1<<U)-1, minv=-(1<<U) (i32 wrapping); Rd=min(maxv,max(Rs,minv)).
            // Plain clamp, no USR:OVF.
            Opcode::A7_clip => {
                let u = self.unsigned_imm(b'i');
                let maxv = (1i32.wrapping_shl(u)).wrapping_sub(1) as i64;
                let minv = (1i32.wrapping_shl(u)).wrapping_neg() as i64;
                // hi = max(Rs, minv): Rs < minv ? minv : Rs
                let minc = self.ctx.alloc_vreg();
                self.emit(OpKind::Mov {
                    dst: minc,
                    src: SrcOperand::Imm(minv),
                    width: OpWidth::W32,
                });
                let lt_min = self.ctx.alloc_vreg();
                self.emit(OpKind::Cmp {
                    src1: rs,
                    src2: SrcOperand::Imm(minv),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::SetCC {
                    dst: lt_min,
                    cond: Condition::Slt,
                    width: OpWidth::W32,
                });
                let hi = self.ctx.alloc_vreg();
                self.emit(OpKind::Select {
                    dst: hi,
                    cond: lt_min,
                    src_true: minc,
                    src_false: rs,
                    width: OpWidth::W32,
                });
                // result = min(hi, maxv): hi > maxv ? maxv : hi
                let maxc = self.ctx.alloc_vreg();
                self.emit(OpKind::Mov {
                    dst: maxc,
                    src: SrcOperand::Imm(maxv),
                    width: OpWidth::W32,
                });
                let gt_max = self.ctx.alloc_vreg();
                self.emit(OpKind::Cmp {
                    src1: hi,
                    src2: SrcOperand::Imm(maxv),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::SetCC {
                    dst: gt_max,
                    cond: Condition::Sgt,
                    width: OpWidth::W32,
                });
                self.emit(OpKind::Select {
                    dst: rd,
                    cond: gt_max,
                    src_true: maxc,
                    src_false: hi,
                    width: OpWidth::W32,
                });
            }

            // A4_combineii: Rdd = combine(#s8, #U6)
            // word0 = #U6 (field I, unsigned, extendable); word1 = #s8 (field i,
            // signed, NOT extendable here).
            Opcode::A4_combineii => {
                let lo = self.unsigned_imm(b'I'); // extendable via immext if present
                // hi = signed s8 from field 'i', no immext.
                let hi = match self.dop.field(b'i') {
                    Some(f) => {
                        let shift = 32u8.saturating_sub(f.bits);
                        ((f.value << shift) as i32) >> shift
                    }
                    None => 0,
                };
                self.emit(OpKind::Mov {
                    dst: self.lifter.hex_reg(rd_n & !1),
                    src: SrcOperand::Imm(lo as i64),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::Mov {
                    dst: self.lifter.hex_reg((rd_n & !1) + 1),
                    src: SrcOperand::Imm(hi as i64),
                    width: OpWidth::W32,
                });
            }

            // predicated scalar ALU/logic (A2_p*[new], cancel on false)
            // if (cond) Rd = op(...);  else CANCEL (Rd unchanged).  For a
            // standalone packet `.new` reads the old architectural predicate, so
            // both forms read hex_pred(u).  Implemented via Select(dst=Rd,
            // cond=Pu, true=computed, false=Rd) — keeping Rd on the dead path.
            Opcode::A2_paddt
            | Opcode::A2_paddf
            | Opcode::A2_paddtnew
            | Opcode::A2_paddfnew
            | Opcode::A2_paddit
            | Opcode::A2_paddif
            | Opcode::A2_padditnew
            | Opcode::A2_paddifnew
            | Opcode::A2_psubt
            | Opcode::A2_psubf
            | Opcode::A2_psubtnew
            | Opcode::A2_psubfnew
            | Opcode::A2_pandt
            | Opcode::A2_pandf
            | Opcode::A2_pandtnew
            | Opcode::A2_pandfnew
            | Opcode::A2_port
            | Opcode::A2_porf
            | Opcode::A2_portnew
            | Opcode::A2_porfnew
            | Opcode::A2_pxort
            | Opcode::A2_pxorf
            | Opcode::A2_pxortnew
            | Opcode::A2_pxorfnew => {
                let sense_true = matches!(
                    op,
                    Opcode::A2_paddt
                        | Opcode::A2_paddtnew
                        | Opcode::A2_paddit
                        | Opcode::A2_padditnew
                        | Opcode::A2_psubt
                        | Opcode::A2_psubtnew
                        | Opcode::A2_pandt
                        | Opcode::A2_pandtnew
                        | Opcode::A2_port
                        | Opcode::A2_portnew
                        | Opcode::A2_pxort
                        | Opcode::A2_pxortnew
                );
                // compute the value into a temp.
                let v = self.ctx.alloc_vreg();
                match op {
                    Opcode::A2_paddt
                    | Opcode::A2_paddf
                    | Opcode::A2_paddtnew
                    | Opcode::A2_paddfnew => self.emit(OpKind::Add {
                        dst: v,
                        src1: rs,
                        src2: SrcOperand::Reg(rt),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    }),
                    Opcode::A2_paddit
                    | Opcode::A2_paddif
                    | Opcode::A2_padditnew
                    | Opcode::A2_paddifnew => {
                        let imm = self.signed_imm(b'i');
                        self.emit(OpKind::Add {
                            dst: v,
                            src1: rs,
                            src2: SrcOperand::Imm(imm as i64),
                            width: OpWidth::W32,
                            flags: FlagUpdate::None,
                        });
                    }
                    // sub(Rt,Rs) per spec operand order
                    Opcode::A2_psubt
                    | Opcode::A2_psubf
                    | Opcode::A2_psubtnew
                    | Opcode::A2_psubfnew => self.emit(OpKind::Sub {
                        dst: v,
                        src1: rt,
                        src2: SrcOperand::Reg(rs),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    }),
                    Opcode::A2_pandt
                    | Opcode::A2_pandf
                    | Opcode::A2_pandtnew
                    | Opcode::A2_pandfnew => self.emit(OpKind::And {
                        dst: v,
                        src1: rs,
                        src2: SrcOperand::Reg(rt),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    }),
                    Opcode::A2_port | Opcode::A2_porf | Opcode::A2_portnew | Opcode::A2_porfnew => {
                        self.emit(OpKind::Or {
                            dst: v,
                            src1: rs,
                            src2: SrcOperand::Reg(rt),
                            width: OpWidth::W32,
                            flags: FlagUpdate::None,
                        })
                    }
                    _ => self.emit(OpKind::Xor {
                        dst: v,
                        src1: rs,
                        src2: SrcOperand::Reg(rt),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    }),
                }
                let cond = self.pred_cond(self.field(b'u'));
                let (st, sf) = if sense_true { (v, rd) } else { (rd, v) };
                self.emit(OpKind::Select {
                    dst: rd,
                    cond,
                    src_true: st,
                    src_false: sf,
                    width: OpWidth::W32,
                });
            }

            // C2 conditional move of immediate (cancel on false)
            Opcode::C2_cmoveit
            | Opcode::C2_cmoveif
            | Opcode::C2_cmovenewit
            | Opcode::C2_cmovenewif => {
                let sense_true = matches!(op, Opcode::C2_cmoveit | Opcode::C2_cmovenewit);
                let imm = self.signed_imm(b'i');
                let v = self.ctx.alloc_vreg();
                self.emit(OpKind::Mov {
                    dst: v,
                    src: SrcOperand::Imm(imm as i64),
                    width: OpWidth::W32,
                });
                let cond = self.pred_cond(self.field(b'u'));
                let (st, sf) = if sense_true { (v, rd) } else { (rd, v) };
                self.emit(OpKind::Select {
                    dst: rd,
                    cond,
                    src_true: st,
                    src_false: sf,
                    width: OpWidth::W32,
                });
            }

            // predicated halfword-shift / extend (A4_p{aslh,asrh,sxt,zxt})
            Opcode::A4_paslht
            | Opcode::A4_paslhf
            | Opcode::A4_paslhtnew
            | Opcode::A4_paslhfnew
            | Opcode::A4_pasrht
            | Opcode::A4_pasrhf
            | Opcode::A4_pasrhtnew
            | Opcode::A4_pasrhfnew
            | Opcode::A4_psxtbt
            | Opcode::A4_psxtbf
            | Opcode::A4_psxtbtnew
            | Opcode::A4_psxtbfnew
            | Opcode::A4_psxtht
            | Opcode::A4_psxthf
            | Opcode::A4_psxthtnew
            | Opcode::A4_psxthfnew
            | Opcode::A4_pzxtbt
            | Opcode::A4_pzxtbf
            | Opcode::A4_pzxtbtnew
            | Opcode::A4_pzxtbfnew
            | Opcode::A4_pzxtht
            | Opcode::A4_pzxthf
            | Opcode::A4_pzxthtnew
            | Opcode::A4_pzxthfnew => {
                let sense_true = matches!(
                    op,
                    Opcode::A4_paslht
                        | Opcode::A4_paslhtnew
                        | Opcode::A4_pasrht
                        | Opcode::A4_pasrhtnew
                        | Opcode::A4_psxtbt
                        | Opcode::A4_psxtbtnew
                        | Opcode::A4_psxtht
                        | Opcode::A4_psxthtnew
                        | Opcode::A4_pzxtbt
                        | Opcode::A4_pzxtbtnew
                        | Opcode::A4_pzxtht
                        | Opcode::A4_pzxthtnew
                );
                let v = self.ctx.alloc_vreg();
                match op {
                    Opcode::A4_paslht
                    | Opcode::A4_paslhf
                    | Opcode::A4_paslhtnew
                    | Opcode::A4_paslhfnew => self.emit(OpKind::Shl {
                        dst: v,
                        src: rs,
                        amount: SrcOperand::Imm(16),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    }),
                    Opcode::A4_pasrht
                    | Opcode::A4_pasrhf
                    | Opcode::A4_pasrhtnew
                    | Opcode::A4_pasrhfnew => self.emit(OpKind::Sar {
                        dst: v,
                        src: rs,
                        amount: SrcOperand::Imm(16),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    }),
                    Opcode::A4_psxtbt
                    | Opcode::A4_psxtbf
                    | Opcode::A4_psxtbtnew
                    | Opcode::A4_psxtbfnew => self.emit(OpKind::SignExtend {
                        dst: v,
                        src: rs,
                        from_width: OpWidth::W8,
                        to_width: OpWidth::W32,
                    }),
                    Opcode::A4_psxtht
                    | Opcode::A4_psxthf
                    | Opcode::A4_psxthtnew
                    | Opcode::A4_psxthfnew => self.emit(OpKind::SignExtend {
                        dst: v,
                        src: rs,
                        from_width: OpWidth::W16,
                        to_width: OpWidth::W32,
                    }),
                    Opcode::A4_pzxtbt
                    | Opcode::A4_pzxtbf
                    | Opcode::A4_pzxtbtnew
                    | Opcode::A4_pzxtbfnew => self.emit(OpKind::And {
                        dst: v,
                        src1: rs,
                        src2: SrcOperand::Imm(0xff),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    }),
                    _ => self.emit(OpKind::And {
                        dst: v,
                        src1: rs,
                        src2: SrcOperand::Imm(0xffff),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    }),
                }
                let cond = self.pred_cond(self.field(b'u'));
                let (st, sf) = if sense_true { (v, rd) } else { (rd, v) };
                self.emit(OpKind::Select {
                    dst: rd,
                    cond,
                    src_true: st,
                    src_false: sf,
                    width: OpWidth::W32,
                });
            }

            // conditional word combine into a pair (C2_ccombinew{t,f}[new])
            // if (cond) { Rdd.w0 = Rt; Rdd.w1 = Rs; } else CANCEL.
            Opcode::C2_ccombinewt
            | Opcode::C2_ccombinewf
            | Opcode::C2_ccombinewnewt
            | Opcode::C2_ccombinewnewf => {
                let rs = self.lifter.combine_high(
                    &mut self.ops,
                    self.op_id,
                    self.addr,
                    self.ctx,
                    rd_n,
                    rs,
                );
                let sense_true = matches!(op, Opcode::C2_ccombinewt | Opcode::C2_ccombinewnewt);
                let cond = self.pred_cond(self.field(b'u'));
                let even = rd_n & !1;
                // low word := cond ? Rt : low; high word := cond ? Rs : high.
                let (lt, lf) = if sense_true {
                    (rt, self.lifter.hex_reg(even))
                } else {
                    (self.lifter.hex_reg(even), rt)
                };
                self.emit(OpKind::Select {
                    dst: self.lifter.hex_reg(even),
                    cond,
                    src_true: lt,
                    src_false: lf,
                    width: OpWidth::W32,
                });
                let (ht, hf) = if sense_true {
                    (rs, self.lifter.hex_reg(even + 1))
                } else {
                    (self.lifter.hex_reg(even + 1), rs)
                };
                self.emit(OpKind::Select {
                    dst: self.lifter.hex_reg(even + 1),
                    cond,
                    src_true: ht,
                    src_false: hf,
                    width: OpWidth::W32,
                });
            }

            // C2_vmux: Rdd.b[i] = (Pu bit i) ? Rss.b[i] : Rtt.b[i] (i=0..7)
            // Per-byte blend of two 64-bit pairs by the 8-bit predicate Pu. Now
            // that the SMIR predicate carries the full byte, expand bit i to a
            // byte mask and blend: out.b = (m & ss.b) | (~m & tt.b).
            Opcode::C2_vmux => {
                let pu = self.lifter.hex_pred(self.field(b'u'));
                let ss = self.read_pair(self.field(b's'));
                let tt = self.read_pair(self.field(b't'));
                let acc = self.w64_zero();
                for i in 0u8..8 {
                    // bit = (Pu >> i) & 1
                    let bit = self.ctx.alloc_vreg();
                    self.emit(OpKind::Shr {
                        dst: bit,
                        src: pu,
                        amount: SrcOperand::Imm(i as i64),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                    let b1 = self.ctx.alloc_vreg();
                    self.emit(OpKind::And {
                        dst: b1,
                        src1: bit,
                        src2: SrcOperand::Imm(1),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                    let sb = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfx {
                        dst: sb,
                        src: ss,
                        lsb: i * 8,
                        width_bits: 8,
                        sign_extend: false,
                        op_width: OpWidth::W64,
                    });
                    let tb = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfx {
                        dst: tb,
                        src: tt,
                        lsb: i * 8,
                        width_bits: 8,
                        sign_extend: false,
                        op_width: OpWidth::W64,
                    });
                    let byte = self.ctx.alloc_vreg();
                    self.emit(OpKind::Select {
                        dst: byte,
                        cond: b1,
                        src_true: sb,
                        src_false: tb,
                        width: OpWidth::W64,
                    });
                    let next = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfi {
                        dst: next,
                        dst_in: acc,
                        src: byte,
                        lsb: i * 8,
                        width_bits: 8,
                        op_width: OpWidth::W64,
                    });
                    self.emit(OpKind::Mov {
                        dst: acc,
                        src: SrcOperand::Reg(next),
                        width: OpWidth::W64,
                    });
                }
                self.write_pair(rd_n, acc);
            }

            // C2_mask: Rdd.b[i] = (Pt bit i) ? 0xff : 0x00 (i=0..7)
            // Byte-expand the 8-bit predicate Pt into a 64-bit pair.
            Opcode::C2_mask => {
                let pt = self.lifter.hex_pred(self.field(b't'));
                let acc = self.w64_zero();
                for i in 0u8..8 {
                    let bit = self.ctx.alloc_vreg();
                    self.emit(OpKind::Shr {
                        dst: bit,
                        src: pt,
                        amount: SrcOperand::Imm(i as i64),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                    let b1 = self.ctx.alloc_vreg();
                    self.emit(OpKind::And {
                        dst: b1,
                        src1: bit,
                        src2: SrcOperand::Imm(1),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                    // byte = b1 ? 0xff : 0x00 -> Neg(b1) & 0xff
                    let neg = self.ctx.alloc_vreg();
                    self.emit(OpKind::Neg {
                        dst: neg,
                        src: b1,
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    let byte = self.ctx.alloc_vreg();
                    self.emit(OpKind::And {
                        dst: byte,
                        src1: neg,
                        src2: SrcOperand::Imm(0xff),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    let next = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfi {
                        dst: next,
                        dst_in: acc,
                        src: byte,
                        lsb: i * 8,
                        width_bits: 8,
                        op_width: OpWidth::W64,
                    });
                    self.emit(OpKind::Mov {
                        dst: acc,
                        src: SrcOperand::Reg(next),
                        width: OpWidth::W64,
                    });
                }
                self.write_pair(rd_n, acc);
            }

            // C2_vitpack: Rd = (Ps & 0x55) | (Pt & 0xAA)
            // Interleaves bits 0,2,4,6 of Ps with bits 1,3,5,7 of Pt.
            Opcode::C2_vitpack => {
                let a = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: a,
                    src1: self.lifter.hex_pred(self.field(b's')),
                    src2: SrcOperand::Imm(0x55),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                let b = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: b,
                    src1: self.lifter.hex_pred(self.field(b't')),
                    src2: SrcOperand::Imm(0xaa),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::Or {
                    dst: rd,
                    src1: a,
                    src2: SrcOperand::Reg(b),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }

            // immediate-width extract/insert on pairs (S2/S4)
            // S2_extractup: Rdd = zxt(width, Rss >> off).
            // S4_extractp:  Rdd = sxt(width, Rss >> off).
            Opcode::S2_extractup | Opcode::S4_extractp => {
                let width = self.unsigned_imm(b'i');
                let offset = self.unsigned_imm(b'I');
                let signed = op == Opcode::S4_extractp;
                let src = self.read_pair(self.field(b's'));
                let shifted = self.ctx.alloc_vreg();
                self.emit(OpKind::Shr {
                    dst: shifted,
                    src,
                    amount: SrcOperand::Imm(offset as i64),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let r = self.ctx.alloc_vreg();
                if width == 0 {
                    self.emit(OpKind::Mov {
                        dst: r,
                        src: SrcOperand::Imm(0),
                        width: OpWidth::W64,
                    });
                } else if width >= 64 {
                    self.emit(OpKind::Mov {
                        dst: r,
                        src: SrcOperand::Reg(shifted),
                        width: OpWidth::W64,
                    });
                } else if signed {
                    // sxt: (x << (64-width)) >> (64-width) arithmetic.
                    let sh = (64 - width) as i64;
                    let up = self.ctx.alloc_vreg();
                    self.emit(OpKind::Shl {
                        dst: up,
                        src: shifted,
                        amount: SrcOperand::Imm(sh),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    self.emit(OpKind::Sar {
                        dst: r,
                        src: up,
                        amount: SrcOperand::Imm(sh),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                } else {
                    let mask: i64 = ((1u128 << width) - 1) as i64;
                    self.emit(OpKind::And {
                        dst: r,
                        src1: shifted,
                        src2: SrcOperand::Imm(mask),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                }
                self.write_pair(rd_n, r);
            }
            // S4_extract: Rd = sxt(width, (u32)Rs >> off)  (32-bit, signed).
            Opcode::S4_extract => {
                let width = self.unsigned_imm(b'i');
                let offset = self.unsigned_imm(b'I');
                let shifted = self.ctx.alloc_vreg();
                self.emit(OpKind::Shr {
                    dst: shifted,
                    src: rs,
                    amount: SrcOperand::Imm(offset as i64),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                if width == 0 {
                    self.emit(OpKind::Mov {
                        dst: rd,
                        src: SrcOperand::Imm(0),
                        width: OpWidth::W32,
                    });
                } else if width >= 32 {
                    self.set_r(shifted);
                } else {
                    let sh = (32 - width) as i64;
                    let up = self.ctx.alloc_vreg();
                    self.emit(OpKind::Shl {
                        dst: up,
                        src: shifted,
                        amount: SrcOperand::Imm(sh),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                    self.emit(OpKind::Sar {
                        dst: rd,
                        src: up,
                        amount: SrcOperand::Imm(sh),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                }
            }
            // S2_insertp: Rxx = (Rxx & ~(mask<<off)) | ((Rss & mask) << off), 64-bit.
            Opcode::S2_insertp => {
                let width = self.unsigned_imm(b'i');
                let offset = self.unsigned_imm(b'I');
                let mask: i64 = if width >= 64 {
                    -1i64
                } else {
                    ((1u128 << width) - 1) as i64
                };
                let src = self.read_pair(self.field(b's'));
                let sm = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: sm,
                    src1: src,
                    src2: SrcOperand::Imm(mask),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let sml = self.ctx.alloc_vreg();
                self.emit(OpKind::Shl {
                    dst: sml,
                    src: sm,
                    amount: SrcOperand::Imm(offset as i64),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let xx = self.read_pair(self.field(b'x'));
                let clear_mask: i64 = !((mask as u64).wrapping_shl(offset)) as i64;
                let kept = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: kept,
                    src1: xx,
                    src2: SrcOperand::Imm(clear_mask),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::Or {
                    dst: r,
                    src1: kept,
                    src2: SrcOperand::Reg(sml),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                self.write_pair(rx_n, r);
            }

            _ => return false,
        }
        true
    }
}
