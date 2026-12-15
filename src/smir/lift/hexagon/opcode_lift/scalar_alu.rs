//! Scalar and pair ALU, logical, compare and predicate instructions.

use super::{OpcodeEmitter, Registers};
use crate::isa::hexagon::opcode::Opcode;
use crate::smir::ir::flags::FlagUpdate;
use crate::smir::ir::ops::OpKind;
use crate::smir::ir::types::{Condition, OpWidth, SrcOperand};

impl OpcodeEmitter<'_> {
    pub(super) fn scalar_alu(&mut self) -> bool {
        let op = self.dop.opcode;
        let Registers {
            rs, rt, rd_n, rd, ..
        } = self.regs;
        match op {
            // A2 64-bit pair logical / arithmetic
            Opcode::A2_addp => self.pair_binop(|r, a, b| OpKind::Add {
                dst: r,
                src1: a,
                src2: SrcOperand::Reg(b),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            }),
            // sub(Rtt,Rss): note operand order.
            Opcode::A2_subp => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::Sub {
                    dst: r,
                    src1: b,
                    src2: SrcOperand::Reg(a),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                self.write_pair(rd_n, r);
            }
            Opcode::A2_andp => self.pair_binop(|r, a, b| OpKind::And {
                dst: r,
                src1: a,
                src2: SrcOperand::Reg(b),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            }),
            Opcode::A2_orp => self.pair_binop(|r, a, b| OpKind::Or {
                dst: r,
                src1: a,
                src2: SrcOperand::Reg(b),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            }),
            Opcode::A2_xorp => self.pair_binop(|r, a, b| OpKind::Xor {
                dst: r,
                src1: a,
                src2: SrcOperand::Reg(b),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            }),
            Opcode::A4_andnp => {
                // and(Rtt, ~Rss)
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::AndNot {
                    dst: r,
                    src1: b,
                    src2: SrcOperand::Reg(a),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                self.write_pair(rd_n, r);
            }
            Opcode::A4_ornp => {
                // or(Rtt, ~Rss)
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let na = self.ctx.alloc_vreg();
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::Not {
                    dst: na,
                    src: a,
                    width: OpWidth::W64,
                });
                self.emit(OpKind::Or {
                    dst: r,
                    src1: b,
                    src2: SrcOperand::Reg(na),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                self.write_pair(rd_n, r);
            }
            Opcode::A2_negp => {
                let a = self.read_pair(self.field(b's'));
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::Neg {
                    dst: r,
                    src: a,
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                self.write_pair(rd_n, r);
            }
            Opcode::A2_notp => {
                let a = self.read_pair(self.field(b's'));
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::Not {
                    dst: r,
                    src: a,
                    width: OpWidth::W64,
                });
                self.write_pair(rd_n, r);
            }
            // sxtw: Rdd = sign-extend(Rs) to 64.
            Opcode::A2_sxtw => {
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::SignExtend {
                    dst: r,
                    src: rs,
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                });
                self.write_pair(rd_n, r);
            }

            // A2 saturating ALU ops (USR:OVF sticky overflow via SatN)
            //
            // The sem (sem/alu.rs) computes the arithmetic in i64 then calls
            // `sat_n`/`satu_n`, which clamp AND set USR:OVF on clobber. We
            // compose the (sign-extended) i64 arithmetic into a W64 temp and
            // then `SatN`, which performs the same clamp + sticky OVF.

            // Rd = sat(Rss): clamp the signed 64-bit pair to s32. The pair temp
            // already holds the full 64-bit value; SatN reads it as i64 (no
            // sign-re-extension needed since width=W64).
            Opcode::A2_sat => {
                let a = self.read_pair(self.field(b's'));
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::SatN {
                    dst: r,
                    src: SrcOperand::Reg(a),
                    sat_bits: 32,
                    signed: true,
                    set_ovf: true,
                    width: OpWidth::W64,
                });
                self.set_r(r);
            }

            // Rd = sat{b,h}(Rs) / satu{b,h}(Rs): sign-extend Rs (s32) to a W64
            // temp, then clamp to the {signed,unsigned} {8,16}-bit range. The
            // sem feeds `s(ctx) as i32 as i64` to sat_n/satu_n.
            Opcode::A2_satb | Opcode::A2_sath | Opcode::A2_satub | Opcode::A2_satuh => {
                let (bits, signed) = match op {
                    Opcode::A2_satb => (8u8, true),
                    Opcode::A2_sath => (16u8, true),
                    Opcode::A2_satub => (8u8, false),
                    Opcode::A2_satuh => (16u8, false),
                    _ => unreachable!(),
                };
                let w = self.ctx.alloc_vreg();
                self.emit(OpKind::SignExtend {
                    dst: w,
                    src: rs,
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                });
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::SatN {
                    dst: r,
                    src: SrcOperand::Reg(w),
                    sat_bits: bits,
                    signed,
                    set_ovf: true,
                    width: OpWidth::W64,
                });
                self.set_r(r);
            }

            // Rd = add(Rs,Rt):sat — sext32(Rs)+sext32(Rt) in W64, clamp to s32.
            Opcode::A2_addsat => {
                let ws = self.ctx.alloc_vreg();
                let wt = self.ctx.alloc_vreg();
                self.emit(OpKind::SignExtend {
                    dst: ws,
                    src: rs,
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                });
                self.emit(OpKind::SignExtend {
                    dst: wt,
                    src: rt,
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                });
                let sum = self.ctx.alloc_vreg();
                self.emit(OpKind::Add {
                    dst: sum,
                    src1: ws,
                    src2: SrcOperand::Reg(wt),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::SatN {
                    dst: r,
                    src: SrcOperand::Reg(sum),
                    sat_bits: 32,
                    signed: true,
                    set_ovf: true,
                    width: OpWidth::W64,
                });
                self.set_r(r);
            }

            // Rd = sub(Rt,Rs):sat — NOTE operand order: sext32(Rt)-sext32(Rs).
            Opcode::A2_subsat => {
                let ws = self.ctx.alloc_vreg();
                let wt = self.ctx.alloc_vreg();
                self.emit(OpKind::SignExtend {
                    dst: ws,
                    src: rs,
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                });
                self.emit(OpKind::SignExtend {
                    dst: wt,
                    src: rt,
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                });
                let diff = self.ctx.alloc_vreg();
                self.emit(OpKind::Sub {
                    dst: diff,
                    src1: wt,
                    src2: SrcOperand::Reg(ws),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::SatN {
                    dst: r,
                    src: SrcOperand::Reg(diff),
                    sat_bits: 32,
                    signed: true,
                    set_ovf: true,
                    width: OpWidth::W64,
                });
                self.set_r(r);
            }

            // Rd = neg(Rs):sat — neg of sext32(Rs) in W64, clamp to s32 (only
            // INT_MIN saturates / sets OVF).
            Opcode::A2_negsat => {
                let w = self.ctx.alloc_vreg();
                self.emit(OpKind::SignExtend {
                    dst: w,
                    src: rs,
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                });
                let neg = self.ctx.alloc_vreg();
                self.emit(OpKind::Neg {
                    dst: neg,
                    src: w,
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::SatN {
                    dst: r,
                    src: SrcOperand::Reg(neg),
                    sat_bits: 32,
                    signed: true,
                    set_ovf: true,
                    width: OpWidth::W64,
                });
                self.set_r(r);
            }

            // Rd = abs(Rs):sat — abs of sext32(Rs) in W64, clamp to s32 (only
            // INT_MIN saturates / sets OVF). abs(x) computed as
            // (x ^ (x>>63)) - (x>>63) [two's-complement absolute value].
            Opcode::A2_abssat => {
                let w = self.ctx.alloc_vreg();
                self.emit(OpKind::SignExtend {
                    dst: w,
                    src: rs,
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                });
                // mask = w >> 63 (arithmetic): 0 if w>=0, -1 if w<0.
                let mask = self.ctx.alloc_vreg();
                self.emit(OpKind::Sar {
                    dst: mask,
                    src: w,
                    amount: SrcOperand::Imm(63),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let xored = self.ctx.alloc_vreg();
                self.emit(OpKind::Xor {
                    dst: xored,
                    src1: w,
                    src2: SrcOperand::Reg(mask),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let abs = self.ctx.alloc_vreg();
                self.emit(OpKind::Sub {
                    dst: abs,
                    src1: xored,
                    src2: SrcOperand::Reg(mask),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::SatN {
                    dst: r,
                    src: SrcOperand::Reg(abs),
                    sat_bits: 32,
                    signed: true,
                    set_ovf: true,
                    width: OpWidth::W64,
                });
                self.set_r(r);
            }

            // Rd = asl(Rs,#u5):sat — (sext32(Rs) << u5) in W64, clamp to s32.
            // Matches sem `let a = (s as i32 as i64) << ui(); sat_n(a, 32)`.
            Opcode::S2_asl_i_r_sat => {
                let w = self.ctx.alloc_vreg();
                self.emit(OpKind::SignExtend {
                    dst: w,
                    src: rs,
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                });
                let sh = self.ctx.alloc_vreg();
                self.emit(OpKind::Shl {
                    dst: sh,
                    src: w,
                    amount: SrcOperand::Imm(self.unsigned_imm(b'i') as i64),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::SatN {
                    dst: r,
                    src: SrcOperand::Reg(sh),
                    sat_bits: 32,
                    signed: true,
                    set_ovf: true,
                    width: OpWidth::W64,
                });
                self.set_r(r);
            }

            // A2 min/max (32-bit, signed/unsigned) and pair forms
            Opcode::A2_max => {
                // max(Rs,Rt) = Rs > Rt ? Rs : Rt (signed)
                let c = self.ctx.alloc_vreg();
                self.emit(OpKind::Cmp {
                    src1: rs,
                    src2: SrcOperand::Reg(rt),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::SetCC {
                    dst: c,
                    cond: Condition::Sgt,
                    width: OpWidth::W32,
                });
                self.emit(OpKind::Select {
                    dst: rd,
                    cond: c,
                    src_true: rs,
                    src_false: rt,
                    width: OpWidth::W32,
                });
            }
            Opcode::A2_maxu => {
                let c = self.ctx.alloc_vreg();
                self.emit(OpKind::Cmp {
                    src1: rs,
                    src2: SrcOperand::Reg(rt),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::SetCC {
                    dst: c,
                    cond: Condition::Ugt,
                    width: OpWidth::W32,
                });
                self.emit(OpKind::Select {
                    dst: rd,
                    cond: c,
                    src_true: rs,
                    src_false: rt,
                    width: OpWidth::W32,
                });
            }
            // min(Rs,Rt) computed as min(Rt,Rs): Rt < Rs ? Rt : Rs (matches sem).
            Opcode::A2_min => {
                let c = self.ctx.alloc_vreg();
                self.emit(OpKind::Cmp {
                    src1: rt,
                    src2: SrcOperand::Reg(rs),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::SetCC {
                    dst: c,
                    cond: Condition::Slt,
                    width: OpWidth::W32,
                });
                self.emit(OpKind::Select {
                    dst: rd,
                    cond: c,
                    src_true: rt,
                    src_false: rs,
                    width: OpWidth::W32,
                });
            }
            Opcode::A2_minu => {
                let c = self.ctx.alloc_vreg();
                self.emit(OpKind::Cmp {
                    src1: rt,
                    src2: SrcOperand::Reg(rs),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::SetCC {
                    dst: c,
                    cond: Condition::Ult,
                    width: OpWidth::W32,
                });
                self.emit(OpKind::Select {
                    dst: rd,
                    cond: c,
                    src_true: rt,
                    src_false: rs,
                    width: OpWidth::W32,
                });
            }
            Opcode::A2_maxp => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let c = self.ctx.alloc_vreg();
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::Cmp {
                    src1: a,
                    src2: SrcOperand::Reg(b),
                    width: OpWidth::W64,
                });
                self.emit(OpKind::SetCC {
                    dst: c,
                    cond: Condition::Sgt,
                    width: OpWidth::W64,
                });
                self.emit(OpKind::Select {
                    dst: r,
                    cond: c,
                    src_true: a,
                    src_false: b,
                    width: OpWidth::W64,
                });
                self.write_pair(rd_n, r);
            }
            Opcode::A2_maxup => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let c = self.ctx.alloc_vreg();
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::Cmp {
                    src1: a,
                    src2: SrcOperand::Reg(b),
                    width: OpWidth::W64,
                });
                self.emit(OpKind::SetCC {
                    dst: c,
                    cond: Condition::Ugt,
                    width: OpWidth::W64,
                });
                self.emit(OpKind::Select {
                    dst: r,
                    cond: c,
                    src_true: a,
                    src_false: b,
                    width: OpWidth::W64,
                });
                self.write_pair(rd_n, r);
            }
            Opcode::A2_minp => {
                // min(Rtt,Rss)
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let c = self.ctx.alloc_vreg();
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::Cmp {
                    src1: b,
                    src2: SrcOperand::Reg(a),
                    width: OpWidth::W64,
                });
                self.emit(OpKind::SetCC {
                    dst: c,
                    cond: Condition::Slt,
                    width: OpWidth::W64,
                });
                self.emit(OpKind::Select {
                    dst: r,
                    cond: c,
                    src_true: b,
                    src_false: a,
                    width: OpWidth::W64,
                });
                self.write_pair(rd_n, r);
            }
            Opcode::A2_minup => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let c = self.ctx.alloc_vreg();
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::Cmp {
                    src1: b,
                    src2: SrcOperand::Reg(a),
                    width: OpWidth::W64,
                });
                self.emit(OpKind::SetCC {
                    dst: c,
                    cond: Condition::Ult,
                    width: OpWidth::W64,
                });
                self.emit(OpKind::Select {
                    dst: r,
                    cond: c,
                    src_true: b,
                    src_false: a,
                    width: OpWidth::W64,
                });
                self.write_pair(rd_n, r);
            }

            // A2 immediate logical / sub-reverse / halfword shifts
            Opcode::A2_orir => {
                let imm = self.signed_imm(b'i');
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::Or {
                    dst: r,
                    src1: rs,
                    src2: SrcOperand::Imm(imm as i64),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.set_r(r);
            }
            Opcode::A2_subri => {
                // Rd = #s10 - Rs
                let imm = self.signed_imm(b'i');
                let tmp = self.ctx.alloc_vreg();
                self.emit(OpKind::Mov {
                    dst: tmp,
                    src: SrcOperand::Imm(imm as i64),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::Sub {
                    dst: rd,
                    src1: tmp,
                    src2: SrcOperand::Reg(rs),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
            Opcode::A2_aslh => {
                self.emit(OpKind::Shl {
                    dst: rd,
                    src: rs,
                    amount: SrcOperand::Imm(16),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
            Opcode::A2_asrh => {
                self.emit(OpKind::Sar {
                    dst: rd,
                    src: rs,
                    amount: SrcOperand::Imm(16),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
            // A2 combine (pair + halfword) and A4 combine reg/imm
            // combine(Rs,Rt): word1 (high) = Rs, word0 (low) = Rt.
            Opcode::A2_combinew => {
                let rs = self.lifter.combine_high(
                    &mut self.ops,
                    self.op_id,
                    self.addr,
                    self.ctx,
                    rd_n,
                    rs,
                );
                self.emit(OpKind::Mov {
                    dst: self.lifter.hex_reg(rd_n & !1),
                    src: SrcOperand::Reg(rt),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::Mov {
                    dst: self.lifter.hex_reg((rd_n & !1) + 1),
                    src: SrcOperand::Reg(rs),
                    width: OpWidth::W32,
                });
            }
            // combine(#s8,#S8): high (word1) = field i (extendable), low = field I.
            Opcode::A2_combineii => {
                let hi = self.signed_imm(b'i');
                let lo = {
                    // field I is not extendable here (sem passes None); replicate.
                    match self.dop.field(b'I') {
                        Some(f) => {
                            let shift = 32u8.saturating_sub(f.bits);
                            ((f.value << shift) as i32) >> shift
                        }
                        None => 0,
                    }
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
            // A4_combineri: combine(Rs,#s8) -> word1=Rs, word0=#s8 (extendable).
            Opcode::A4_combineri => {
                let rs = self.lifter.combine_high(
                    &mut self.ops,
                    self.op_id,
                    self.addr,
                    self.ctx,
                    rd_n,
                    rs,
                );
                let lo = self.signed_imm(b'i');
                self.emit(OpKind::Mov {
                    dst: self.lifter.hex_reg(rd_n & !1),
                    src: SrcOperand::Imm(lo as i64),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::Mov {
                    dst: self.lifter.hex_reg((rd_n & !1) + 1),
                    src: SrcOperand::Reg(rs),
                    width: OpWidth::W32,
                });
            }
            // A4_combineir: combine(#s8,Rs) -> word1=#s8 (extendable), word0=Rs.
            Opcode::A4_combineir => {
                let hi = self.signed_imm(b'i');
                self.emit(OpKind::Mov {
                    dst: self.lifter.hex_reg(rd_n & !1),
                    src: SrcOperand::Reg(rs),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::Mov {
                    dst: self.lifter.hex_reg((rd_n & !1) + 1),
                    src: SrcOperand::Imm(hi as i64),
                    width: OpWidth::W32,
                });
            }
            // Halfword combine (single-word result): Rd = (Rt.X << 16) | Rs.Y.
            Opcode::A2_combine_hh
            | Opcode::A2_combine_hl
            | Opcode::A2_combine_lh
            | Opcode::A2_combine_ll => {
                let (t_hi, s_hi) = match op {
                    Opcode::A2_combine_hh => (true, true),
                    Opcode::A2_combine_hl => (true, false),
                    Opcode::A2_combine_lh => (false, true),
                    _ => (false, false),
                };
                // hi_part = (t_hi ? Rt>>16 : Rt&0xffff) << 16
                let hi_src = self.ctx.alloc_vreg();
                if t_hi {
                    self.emit(OpKind::Shr {
                        dst: hi_src,
                        src: rt,
                        amount: SrcOperand::Imm(16),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                } else {
                    self.emit(OpKind::And {
                        dst: hi_src,
                        src1: rt,
                        src2: SrcOperand::Imm(0xffff),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                }
                let hi_sh = self.ctx.alloc_vreg();
                self.emit(OpKind::Shl {
                    dst: hi_sh,
                    src: hi_src,
                    amount: SrcOperand::Imm(16),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                // lo_part = s_hi ? Rs>>16 : Rs&0xffff
                let lo = self.ctx.alloc_vreg();
                if s_hi {
                    self.emit(OpKind::Shr {
                        dst: lo,
                        src: rs,
                        amount: SrcOperand::Imm(16),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                } else {
                    self.emit(OpKind::And {
                        dst: lo,
                        src1: rs,
                        src2: SrcOperand::Imm(0xffff),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                }
                self.emit(OpKind::Or {
                    dst: rd,
                    src1: hi_sh,
                    src2: SrcOperand::Reg(lo),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }

            // A4 logical with negated operand (single word)
            Opcode::A4_andn => {
                // and(Rt, ~Rs)
                self.emit(OpKind::AndNot {
                    dst: rd,
                    src1: rt,
                    src2: SrcOperand::Reg(rs),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
            Opcode::A4_orn => {
                // or(Rt, ~Rs)
                let ns = self.ctx.alloc_vreg();
                self.emit(OpKind::Not {
                    dst: ns,
                    src: rs,
                    width: OpWidth::W32,
                });
                self.emit(OpKind::Or {
                    dst: rd,
                    src1: rt,
                    src2: SrcOperand::Reg(ns),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }

            // A4 compare-into-register (rcmp): Rd = (cond) ? 1 : 0
            Opcode::A4_rcmpeq => {
                self.emit(OpKind::Cmp {
                    src1: rs,
                    src2: SrcOperand::Reg(rt),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::SetCC {
                    dst: rd,
                    cond: Condition::Eq,
                    width: OpWidth::W32,
                });
            }
            Opcode::A4_rcmpneq => {
                self.emit(OpKind::Cmp {
                    src1: rs,
                    src2: SrcOperand::Reg(rt),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::SetCC {
                    dst: rd,
                    cond: Condition::Ne,
                    width: OpWidth::W32,
                });
            }
            Opcode::A4_rcmpeqi => {
                let imm = self.signed_imm(b'i');
                self.emit(OpKind::Cmp {
                    src1: rs,
                    src2: SrcOperand::Imm(imm as i64),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::SetCC {
                    dst: rd,
                    cond: Condition::Eq,
                    width: OpWidth::W32,
                });
            }
            Opcode::A4_rcmpneqi => {
                let imm = self.signed_imm(b'i');
                self.emit(OpKind::Cmp {
                    src1: rs,
                    src2: SrcOperand::Imm(imm as i64),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::SetCC {
                    dst: rd,
                    cond: Condition::Ne,
                    width: OpWidth::W32,
                });
            }

            // C2/C4 scalar register & pair compares -> predicate
            Opcode::C4_cmpneq => self.cmp_set_pred(rd_n, rs, SrcOperand::Reg(rt), Condition::Ne),
            Opcode::C4_cmplte => self.cmp_set_pred(rd_n, rs, SrcOperand::Reg(rt), Condition::Sle),
            Opcode::C4_cmplteu => self.cmp_set_pred(rd_n, rs, SrcOperand::Reg(rt), Condition::Ule),
            Opcode::C4_cmpneqi => {
                let imm = self.signed_imm(b'i');
                self.cmp_set_pred(rd_n, rs, SrcOperand::Imm(imm as i64), Condition::Ne);
            }
            Opcode::C4_cmpltei => {
                let imm = self.signed_imm(b'i');
                self.cmp_set_pred(rd_n, rs, SrcOperand::Imm(imm as i64), Condition::Sle);
            }
            Opcode::C4_cmplteui => {
                let imm = self.unsigned_imm(b'i');
                self.cmp_set_pred(rd_n, rs, SrcOperand::Imm(imm as i64), Condition::Ule);
            }
            // C4_addipc: Rd = fREAD_PC() + #u6. `fREAD_PC` is this PACKET's start
            // PC, which the lifter knows (`self.lifter.packet_start_pc`) — fold it into
            // a compile-time constant. The #u6 immediate is constant-extensible.
            Opcode::C4_addipc => {
                let imm = self.unsigned_imm(b'i');
                let val = (self.lifter.packet_start_pc as u32).wrapping_add(imm);
                self.emit(OpKind::Mov {
                    dst: rd,
                    src: SrcOperand::Imm(val as i32 as i64),
                    width: OpWidth::W32,
                });
            }
            Opcode::C2_cmpeqp => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                self.emit(OpKind::Cmp {
                    src1: a,
                    src2: SrcOperand::Reg(b),
                    width: OpWidth::W64,
                });
                let truth = self.ctx.alloc_vreg();
                self.emit(OpKind::SetCC {
                    dst: truth,
                    cond: Condition::Eq,
                    width: OpWidth::W64,
                });
                self.pred_full(rd_n, truth);
            }
            Opcode::C2_cmpgtp => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                self.emit(OpKind::Cmp {
                    src1: a,
                    src2: SrcOperand::Reg(b),
                    width: OpWidth::W64,
                });
                let truth = self.ctx.alloc_vreg();
                self.emit(OpKind::SetCC {
                    dst: truth,
                    cond: Condition::Sgt,
                    width: OpWidth::W64,
                });
                self.pred_full(rd_n, truth);
            }
            Opcode::C2_cmpgtup => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                self.emit(OpKind::Cmp {
                    src1: a,
                    src2: SrcOperand::Reg(b),
                    width: OpWidth::W64,
                });
                let truth = self.ctx.alloc_vreg();
                self.emit(OpKind::SetCC {
                    dst: truth,
                    cond: Condition::Ugt,
                    width: OpWidth::W64,
                });
                self.pred_full(rd_n, truth);
            }

            // C2/C4 bit-test compares -> predicate
            Opcode::C2_bitsset => {
                // (Rs & Rt) == Rt
                let m = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: m,
                    src1: rs,
                    src2: SrcOperand::Reg(rt),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.cmp_set_pred(rd_n, m, SrcOperand::Reg(rt), Condition::Eq);
            }
            Opcode::C4_nbitsset => {
                let m = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: m,
                    src1: rs,
                    src2: SrcOperand::Reg(rt),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.cmp_set_pred(rd_n, m, SrcOperand::Reg(rt), Condition::Ne);
            }
            Opcode::C2_bitsclr => {
                let m = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: m,
                    src1: rs,
                    src2: SrcOperand::Reg(rt),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.cmp_set_pred(rd_n, m, SrcOperand::Imm(0), Condition::Eq);
            }
            Opcode::C4_nbitsclr => {
                let m = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: m,
                    src1: rs,
                    src2: SrcOperand::Reg(rt),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.cmp_set_pred(rd_n, m, SrcOperand::Imm(0), Condition::Ne);
            }
            Opcode::C2_bitsclri => {
                let imm = self.unsigned_imm(b'i');
                let m = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: m,
                    src1: rs,
                    src2: SrcOperand::Imm(imm as i64),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.cmp_set_pred(rd_n, m, SrcOperand::Imm(0), Condition::Eq);
            }
            Opcode::C4_nbitsclri => {
                let imm = self.unsigned_imm(b'i');
                let m = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: m,
                    src1: rs,
                    src2: SrcOperand::Imm(imm as i64),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.cmp_set_pred(rd_n, m, SrcOperand::Imm(0), Condition::Ne);
            }

            // C2 mux family: Rd = (Pu.lsb) ? a : b
            Opcode::C2_mux => {
                let cond = self.pred_cond(self.field(b'u'));
                self.emit(OpKind::Select {
                    dst: rd,
                    cond,
                    src_true: rs,
                    src_false: rt,
                    width: OpWidth::W32,
                });
            }
            Opcode::C2_muxir => {
                // Pu ? Rs : #s8
                let imm = self.signed_imm(b'i');
                let cond = self.pred_cond(self.field(b'u'));
                let fv = self.ctx.alloc_vreg();
                self.emit(OpKind::Mov {
                    dst: fv,
                    src: SrcOperand::Imm(imm as i64),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::Select {
                    dst: rd,
                    cond,
                    src_true: rs,
                    src_false: fv,
                    width: OpWidth::W32,
                });
            }
            Opcode::C2_muxri => {
                // Pu ? #s8 : Rs
                let imm = self.signed_imm(b'i');
                let cond = self.pred_cond(self.field(b'u'));
                let tv = self.ctx.alloc_vreg();
                self.emit(OpKind::Mov {
                    dst: tv,
                    src: SrcOperand::Imm(imm as i64),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::Select {
                    dst: rd,
                    cond,
                    src_true: tv,
                    src_false: rs,
                    width: OpWidth::W32,
                });
            }
            Opcode::C2_muxii => {
                // Pu ? #s8(i, ext) : #S8(I)
                let a = self.signed_imm(b'i');
                let b = match self.dop.field(b'I') {
                    Some(f) => {
                        let shift = 32u8.saturating_sub(f.bits);
                        ((f.value << shift) as i32) >> shift
                    }
                    None => 0,
                };
                let cond = self.pred_cond(self.field(b'u'));
                let tv = self.ctx.alloc_vreg();
                let fv = self.ctx.alloc_vreg();
                self.emit(OpKind::Mov {
                    dst: tv,
                    src: SrcOperand::Imm(a as i64),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::Mov {
                    dst: fv,
                    src: SrcOperand::Imm(b as i64),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::Select {
                    dst: rd,
                    cond,
                    src_true: tv,
                    src_false: fv,
                    width: OpWidth::W32,
                });
            }

            // C2/C4 predicate logic (operate on 0/1 predicate truth)
            Opcode::C2_and => {
                self.emit(OpKind::And {
                    dst: self.lifter.hex_pred(rd_n),
                    src1: self.lifter.hex_pred(self.field(b's')),
                    src2: SrcOperand::Reg(self.lifter.hex_pred(self.field(b't'))),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
            Opcode::C2_or => {
                self.emit(OpKind::Or {
                    dst: self.lifter.hex_pred(rd_n),
                    src1: self.lifter.hex_pred(self.field(b's')),
                    src2: SrcOperand::Reg(self.lifter.hex_pred(self.field(b't'))),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
            Opcode::C2_xor => {
                self.emit(OpKind::Xor {
                    dst: self.lifter.hex_pred(rd_n),
                    src1: self.lifter.hex_pred(self.field(b's')),
                    src2: SrcOperand::Reg(self.lifter.hex_pred(self.field(b't'))),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
            // Invert all eight predicate bits, including per-lane vector masks.
            Opcode::C2_not => {
                self.emit(OpKind::Xor {
                    dst: self.lifter.hex_pred(rd_n),
                    src1: self.lifter.hex_pred(self.field(b's')),
                    src2: SrcOperand::Imm(0xff),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
            Opcode::C2_andn => {
                // Pt & ~Ps  -> Pt & (Ps ^ 0xff)
                let nps = self.ctx.alloc_vreg();
                self.emit(OpKind::Xor {
                    dst: nps,
                    src1: self.lifter.hex_pred(self.field(b's')),
                    src2: SrcOperand::Imm(0xff),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::And {
                    dst: self.lifter.hex_pred(rd_n),
                    src1: self.lifter.hex_pred(self.field(b't')),
                    src2: SrcOperand::Reg(nps),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
            Opcode::C2_orn => {
                // Pt | ~Ps  -> Pt | (Ps ^ 0xff)
                let nps = self.ctx.alloc_vreg();
                self.emit(OpKind::Xor {
                    dst: nps,
                    src1: self.lifter.hex_pred(self.field(b's')),
                    src2: SrcOperand::Imm(0xff),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::Or {
                    dst: self.lifter.hex_pred(rd_n),
                    src1: self.lifter.hex_pred(self.field(b't')),
                    src2: SrcOperand::Reg(nps),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }

            // C2 predicate <-> GPR transfers
            // Rd = zero-extend(Ps): the GPR receives the FULL predicate byte
            // (0..0xff). Now that the SMIR predicate stores the full byte, this is
            // a plain byte-masked move (`Rd = Ps & 0xff`).
            Opcode::C2_tfrpr => {
                self.emit(OpKind::And {
                    dst: rd,
                    src1: self.lifter.hex_pred(self.field(b's')),
                    src2: SrcOperand::Imm(0xff),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
            // Pd = fGETUBYTE(0,Rs) (low byte): the predicate receives the full low
            // byte of Rs (`Pd = Rs & 0xff`), matching the interpreter's 8-bit set_p.
            Opcode::C2_tfrrp => {
                self.emit(OpKind::And {
                    dst: self.lifter.hex_pred(rd_n),
                    src1: rs,
                    src2: SrcOperand::Imm(0xff),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }

            _ => return false,
        }
        true
    }
}
