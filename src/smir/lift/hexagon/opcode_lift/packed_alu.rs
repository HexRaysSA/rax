//! Packed arithmetic, absolute values and clipping.

use super::packed::LaneOp;
use super::{OpcodeEmitter, Registers};
use crate::isa::hexagon::opcode::Opcode;
use crate::smir::ir::flags::FlagUpdate;
use crate::smir::ir::ops::OpKind;
use crate::smir::ir::types::{Condition, OpWidth, SrcOperand};

impl OpcodeEmitter<'_> {
    pub(super) fn packed_alu(&mut self) -> bool {
        let op = self.dop.opcode;
        let Registers {
            rs, rd_n, rx_n, rd, ..
        } = self.regs;
        match op {
            // rounded arithmetic shift right (S2_asr_i_r_rnd)
            // Rd = ((sxt(Rs) >> N) + 1) >> 1   (arithmetic, in i64).
            Opcode::S2_asr_i_r_rnd => {
                let n = self.unsigned_imm(b'i') & 0x1f;
                let s64 = self.ctx.alloc_vreg();
                self.emit(OpKind::SignExtend {
                    dst: s64,
                    src: rs,
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                });
                let inner = self.ctx.alloc_vreg();
                self.emit(OpKind::Sar {
                    dst: inner,
                    src: s64,
                    amount: SrcOperand::Imm(n as i64),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let plus1 = self.ctx.alloc_vreg();
                self.emit(OpKind::Add {
                    dst: plus1,
                    src1: inner,
                    src2: SrcOperand::Imm(1),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::Sar {
                    dst: rd,
                    src: plus1,
                    amount: SrcOperand::Imm(1),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
            }
            // rounded arithmetic shift right of a pair (S2_asr_i_p_rnd)
            // tmp = asr64(Rss, N); rnd = tmp & 1; Rdd = asr64(tmp,1) + rnd.
            Opcode::S2_asr_i_p_rnd => {
                let n = self.unsigned_imm(b'i') & 0x3f;
                let src = self.read_pair(self.field(b's'));
                let tmp = self.ctx.alloc_vreg();
                self.emit(OpKind::Sar {
                    dst: tmp,
                    src,
                    amount: SrcOperand::Imm(n as i64),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let rnd = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: rnd,
                    src1: tmp,
                    src2: SrcOperand::Imm(1),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let half = self.ctx.alloc_vreg();
                self.emit(OpKind::Sar {
                    dst: half,
                    src: tmp,
                    amount: SrcOperand::Imm(1),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::Add {
                    dst: r,
                    src1: half,
                    src2: SrcOperand::Reg(rnd),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                self.write_pair(rd_n, r);
            }

            // count-leading-bits + immediate / norm (S4_clb*)
            // clb(Rs)   = max( clz(Rs), clz(~Rs) )    [redundant sign-bit count]
            // S4_clbaddi:  Rd = clb32(Rs)  + #s6
            // S4_clbpaddi: Rd = clb64(Rss) + #s6
            // S4_clbpnorm: Rd = (Rss==0) ? 0 : clb64(Rss) - 1
            Opcode::S4_clbaddi | Opcode::S4_clbpaddi | Opcode::S4_clbpnorm => {
                let is64 = matches!(op, Opcode::S4_clbpaddi | Opcode::S4_clbpnorm);
                let w = if is64 { OpWidth::W64 } else { OpWidth::W32 };
                let src = if is64 {
                    self.read_pair(self.field(b's'))
                } else {
                    rs
                };
                let clz_s = self.ctx.alloc_vreg();
                self.emit(OpKind::Clz {
                    dst: clz_s,
                    src,
                    width: w,
                });
                let notv = self.ctx.alloc_vreg();
                self.emit(OpKind::Not {
                    dst: notv,
                    src,
                    width: w,
                });
                let clz_n = self.ctx.alloc_vreg();
                self.emit(OpKind::Clz {
                    dst: clz_n,
                    src: notv,
                    width: w,
                });
                // clb = max(clz_s, clz_n)
                let gt = self.ctx.alloc_vreg();
                self.emit(OpKind::Cmp {
                    src1: clz_s,
                    src2: SrcOperand::Reg(clz_n),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::SetCC {
                    dst: gt,
                    cond: Condition::Sgt,
                    width: OpWidth::W32,
                });
                let clb = self.ctx.alloc_vreg();
                self.emit(OpKind::Select {
                    dst: clb,
                    cond: gt,
                    src_true: clz_s,
                    src_false: clz_n,
                    width: OpWidth::W32,
                });
                match op {
                    Opcode::S4_clbaddi | Opcode::S4_clbpaddi => {
                        let imm = self.signed_imm(b'i');
                        self.emit(OpKind::Add {
                            dst: rd,
                            src1: clb,
                            src2: SrcOperand::Imm(imm as i64),
                            width: OpWidth::W32,
                            flags: FlagUpdate::None,
                        });
                    }
                    // clbpnorm: (Rss==0) ? 0 : clb - 1
                    _ => {
                        let m1 = self.ctx.alloc_vreg();
                        self.emit(OpKind::Sub {
                            dst: m1,
                            src1: clb,
                            src2: SrcOperand::Imm(1),
                            width: OpWidth::W32,
                            flags: FlagUpdate::None,
                        });
                        let iszero = self.ctx.alloc_vreg();
                        self.emit(OpKind::Cmp {
                            src1: src,
                            src2: SrcOperand::Imm(0),
                            width: w,
                        });
                        self.emit(OpKind::SetCC {
                            dst: iszero,
                            cond: Condition::Eq,
                            width: w,
                        });
                        let zero = self.ctx.alloc_vreg();
                        self.emit(OpKind::Mov {
                            dst: zero,
                            src: SrcOperand::Imm(0),
                            width: OpWidth::W32,
                        });
                        self.emit(OpKind::Select {
                            dst: rd,
                            cond: iszero,
                            src_true: zero,
                            src_false: m1,
                            width: OpWidth::W32,
                        });
                    }
                }
            }

            // ================= SWAR vector ALU (A2_v*/A2_sv*) =================
            // Per-lane add/sub/avg/min/max/abs over byte/half/word lanes of a
            // 64-bit pair (`v*`) or the two halfwords of a 32-bit reg (`sv*`).
            // Saturating forms feed the FULL pre-clamp lane value to SatN with
            // set_ovf:true (matching ctx.sat_n/satu_n).  Read EXACTLY from
            // sem/vecalu.rs (operand order, signedness, rounding).

            // vector add (byte/half/word, signed & saturating)
            Opcode::A2_vaddh => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 4, 16, true, LaneOp::Add, None);
                self.write_pair(rd_n, r);
            }
            Opcode::A2_vaddhs => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 4, 16, true, LaneOp::Add, Some(true));
                self.write_pair(rd_n, r);
            }
            Opcode::A2_vadduhs => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 4, 16, false, LaneOp::Add, Some(false));
                self.write_pair(rd_n, r);
            }
            Opcode::A2_vaddw => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 2, 32, true, LaneOp::Add, None);
                self.write_pair(rd_n, r);
            }
            Opcode::A2_vaddws => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 2, 32, true, LaneOp::Add, Some(true));
                self.write_pair(rd_n, r);
            }
            Opcode::A2_vaddub => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 8, 8, false, LaneOp::Add, None);
                self.write_pair(rd_n, r);
            }
            Opcode::A2_vaddubs => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 8, 8, false, LaneOp::Add, Some(false));
                self.write_pair(rd_n, r);
            }
            // vector sub (byte/half/word) — lane(Rtt) - lane(Rss)
            Opcode::A2_vsubh => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 4, 16, true, LaneOp::Sub, None);
                self.write_pair(rd_n, r);
            }
            Opcode::A2_vsubhs => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 4, 16, true, LaneOp::Sub, Some(true));
                self.write_pair(rd_n, r);
            }
            Opcode::A2_vsubuhs => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 4, 16, false, LaneOp::Sub, Some(false));
                self.write_pair(rd_n, r);
            }
            Opcode::A2_vsubw => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 2, 32, true, LaneOp::Sub, None);
                self.write_pair(rd_n, r);
            }
            Opcode::A2_vsubws => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 2, 32, true, LaneOp::Sub, Some(true));
                self.write_pair(rd_n, r);
            }
            Opcode::A2_vsubub => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 8, 8, false, LaneOp::Sub, None);
                self.write_pair(rd_n, r);
            }
            Opcode::A2_vsububs => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 8, 8, false, LaneOp::Sub, Some(false));
                self.write_pair(rd_n, r);
            }
            // vector average (signed/unsigned, +rnd, +crnd)
            // Non-rounded/rounded avg don't saturate; navg*r/navg*cr DO sat.
            Opcode::A2_vavgh => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 4, 16, true, LaneOp::Average, None);
                self.write_pair(rd_n, r);
            }
            Opcode::A2_vavghr => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 4, 16, true, LaneOp::RoundAverage, None);
                self.write_pair(rd_n, r);
            }
            Opcode::A2_vavghcr => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 4, 16, true, LaneOp::ConvergentAverage, None);
                self.write_pair(rd_n, r);
            }
            Opcode::A2_vavgw => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 2, 32, true, LaneOp::Average, None);
                self.write_pair(rd_n, r);
            }
            Opcode::A2_vavgwr => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 2, 32, true, LaneOp::RoundAverage, None);
                self.write_pair(rd_n, r);
            }
            Opcode::A2_vavgwcr => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 2, 32, true, LaneOp::ConvergentAverage, None);
                self.write_pair(rd_n, r);
            }
            Opcode::A2_vavgub => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 8, 8, false, LaneOp::Average, None);
                self.write_pair(rd_n, r);
            }
            Opcode::A2_vavgubr => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 8, 8, false, LaneOp::RoundAverage, None);
                self.write_pair(rd_n, r);
            }
            Opcode::A2_vavguh => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 4, 16, false, LaneOp::Average, None);
                self.write_pair(rd_n, r);
            }
            Opcode::A2_vavguhr => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 4, 16, false, LaneOp::RoundAverage, None);
                self.write_pair(rd_n, r);
            }
            Opcode::A2_vavguw => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 2, 32, false, LaneOp::Average, None);
                self.write_pair(rd_n, r);
            }
            Opcode::A2_vavguwr => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 2, 32, false, LaneOp::RoundAverage, None);
                self.write_pair(rd_n, r);
            }
            // vector negative average: (lane(Rtt)-lane(Rss))>>1
            // navgh/navgw NO sat; navg*r / navg*cr DO sat (signed).
            Opcode::A2_vnavgh => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 4, 16, true, LaneOp::NegativeAverage, None);
                self.write_pair(rd_n, r);
            }
            Opcode::A2_vnavghr => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r =
                    self.packed_binary(a, b, 4, 16, true, LaneOp::RoundNegativeAverage, Some(true));
                self.write_pair(rd_n, r);
            }
            Opcode::A2_vnavghcr => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(
                    a,
                    b,
                    4,
                    16,
                    true,
                    LaneOp::ConvergentNegativeAverage,
                    Some(true),
                );
                self.write_pair(rd_n, r);
            }
            Opcode::A2_vnavgw => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 2, 32, true, LaneOp::NegativeAverage, None);
                self.write_pair(rd_n, r);
            }
            Opcode::A2_vnavgwr => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r =
                    self.packed_binary(a, b, 2, 32, true, LaneOp::RoundNegativeAverage, Some(true));
                self.write_pair(rd_n, r);
            }
            Opcode::A2_vnavgwcr => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(
                    a,
                    b,
                    2,
                    32,
                    true,
                    LaneOp::ConvergentNegativeAverage,
                    Some(true),
                );
                self.write_pair(rd_n, r);
            }
            // vector min/max (b/h/w, signed/unsigned) — max(Rtt,Rss)
            Opcode::A2_vmaxh => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 4, 16, true, LaneOp::Max, None);
                self.write_pair(rd_n, r);
            }
            Opcode::A2_vmaxuh => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 4, 16, false, LaneOp::Max, None);
                self.write_pair(rd_n, r);
            }
            Opcode::A2_vmaxw => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 2, 32, true, LaneOp::Max, None);
                self.write_pair(rd_n, r);
            }
            Opcode::A2_vmaxuw => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 2, 32, false, LaneOp::Max, None);
                self.write_pair(rd_n, r);
            }
            Opcode::A2_vmaxb => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 8, 8, true, LaneOp::Max, None);
                self.write_pair(rd_n, r);
            }
            Opcode::A2_vmaxub => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 8, 8, false, LaneOp::Max, None);
                self.write_pair(rd_n, r);
            }
            Opcode::A2_vminh => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 4, 16, true, LaneOp::Min, None);
                self.write_pair(rd_n, r);
            }
            Opcode::A2_vminuh => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 4, 16, false, LaneOp::Min, None);
                self.write_pair(rd_n, r);
            }
            Opcode::A2_vminw => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 2, 32, true, LaneOp::Min, None);
                self.write_pair(rd_n, r);
            }
            Opcode::A2_vminuw => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 2, 32, false, LaneOp::Min, None);
                self.write_pair(rd_n, r);
            }
            Opcode::A2_vminb => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 8, 8, true, LaneOp::Min, None);
                self.write_pair(rd_n, r);
            }
            Opcode::A2_vminub => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 8, 8, false, LaneOp::Min, None);
                self.write_pair(rd_n, r);
            }
            // vector abs (half/word, +sat) — abs(lane(Rss))
            Opcode::A2_vabsh | Opcode::A2_vabshsat => {
                let sat = op == Opcode::A2_vabshsat;
                let a = self.read_pair(self.field(b's'));
                let acc = self.w64_zero();
                for i in 0u8..4 {
                    let lane = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfx {
                        dst: lane,
                        src: a,
                        lsb: i * 16,
                        width_bits: 16,
                        sign_extend: true,
                        op_width: OpWidth::W64,
                    });
                    let av = self.abs_w64(lane);
                    let v = if sat { self.satn_w64(av, 16, true) } else { av };
                    let next = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfi {
                        dst: next,
                        dst_in: acc,
                        src: v,
                        lsb: i * 16,
                        width_bits: 16,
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
            Opcode::A2_vabsw | Opcode::A2_vabswsat => {
                let sat = op == Opcode::A2_vabswsat;
                let a = self.read_pair(self.field(b's'));
                let acc = self.w64_zero();
                for i in 0u8..2 {
                    let lane = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfx {
                        dst: lane,
                        src: a,
                        lsb: i * 32,
                        width_bits: 32,
                        sign_extend: true,
                        op_width: OpWidth::W64,
                    });
                    let av = self.abs_w64(lane);
                    let v = if sat { self.satn_w64(av, 32, true) } else { av };
                    let next = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfi {
                        dst: next,
                        dst_in: acc,
                        src: v,
                        lsb: i * 32,
                        width_bits: 32,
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
            // vconj: halves 0,2 pass; halves 1,3 = sat16(-lane)
            Opcode::A2_vconj => {
                let a = self.read_pair(self.field(b's'));
                let acc = self.w64_zero();
                for i in 0u8..4 {
                    let lane = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfx {
                        dst: lane,
                        src: a,
                        lsb: i * 16,
                        width_bits: 16,
                        sign_extend: true,
                        op_width: OpWidth::W64,
                    });
                    let v = if i % 2 == 1 {
                        let neg = self.ctx.alloc_vreg();
                        self.emit(OpKind::Neg {
                            dst: neg,
                            src: lane,
                            width: OpWidth::W64,
                            flags: FlagUpdate::None,
                        });
                        self.satn_w64(neg, 16, true)
                    } else {
                        lane
                    };
                    let next = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfi {
                        dst: next,
                        dst_in: acc,
                        src: v,
                        lsb: i * 16,
                        width_bits: 16,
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
            // paired-halfword sv* forms: two halfword lanes of a W32 reg
            // Operands are 32-bit regs zero-extended into a W64 temp; result is
            // the low word.
            Opcode::A2_svaddh => {
                let a = self.word_zext(b's');
                let b = self.word_zext(b't');
                let r = self.packed_binary(a, b, 2, 16, true, LaneOp::Add, None);
                self.set_r(r);
            }
            Opcode::A2_svaddhs => {
                let a = self.word_zext(b's');
                let b = self.word_zext(b't');
                let r = self.packed_binary(a, b, 2, 16, true, LaneOp::Add, Some(true));
                self.set_r(r);
            }
            Opcode::A2_svadduhs => {
                let a = self.word_zext(b's');
                let b = self.word_zext(b't');
                let r = self.packed_binary(a, b, 2, 16, false, LaneOp::Add, Some(false));
                self.set_r(r);
            }
            Opcode::A2_svsubh => {
                let a = self.word_zext(b's');
                let b = self.word_zext(b't');
                let r = self.packed_binary(a, b, 2, 16, true, LaneOp::Sub, None);
                self.set_r(r);
            }
            Opcode::A2_svsubhs => {
                let a = self.word_zext(b's');
                let b = self.word_zext(b't');
                let r = self.packed_binary(a, b, 2, 16, true, LaneOp::Sub, Some(true));
                self.set_r(r);
            }
            Opcode::A2_svsubuhs => {
                let a = self.word_zext(b's');
                let b = self.word_zext(b't');
                let r = self.packed_binary(a, b, 2, 16, false, LaneOp::Sub, Some(false));
                self.set_r(r);
            }
            Opcode::A2_svavgh => {
                let a = self.word_zext(b's');
                let b = self.word_zext(b't');
                let r = self.packed_binary(a, b, 2, 16, true, LaneOp::Average, None);
                self.set_r(r);
            }
            Opcode::A2_svavghs => {
                let a = self.word_zext(b's');
                let b = self.word_zext(b't');
                let r = self.packed_binary(a, b, 2, 16, true, LaneOp::RoundAverage, None);
                self.set_r(r);
            }
            Opcode::A2_svnavgh => {
                let a = self.word_zext(b's');
                let b = self.word_zext(b't');
                let r = self.packed_binary(a, b, 2, 16, true, LaneOp::NegativeAverage, None);
                self.set_r(r);
            }

            // A5_vaddhubs: 4 bytes, byte i = satu8(half(Rss,i)+half(Rtt,i))
            Opcode::A5_vaddhubs => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let acc = self.w64_zero();
                for i in 0u8..4 {
                    let la = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfx {
                        dst: la,
                        src: a,
                        lsb: i * 16,
                        width_bits: 16,
                        sign_extend: true,
                        op_width: OpWidth::W64,
                    });
                    let lb = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfx {
                        dst: lb,
                        src: b,
                        lsb: i * 16,
                        width_bits: 16,
                        sign_extend: true,
                        op_width: OpWidth::W64,
                    });
                    let s = self.add_w64(la, lb);
                    let sat = self.satn_w64(s, 8, false);
                    let next = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfi {
                        dst: next,
                        dst_in: acc,
                        src: sat,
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
                self.set_r(acc);
            }

            // A7_vclip: clamp each of 2 words to signed (1<<u..) range
            Opcode::A7_vclip => {
                let u = self.unsigned_imm(b'i');
                let maxv = (1i32.wrapping_shl(u)).wrapping_sub(1) as i64;
                let minv = (1i32.wrapping_shl(u)).wrapping_neg() as i64;
                let src = self.read_pair(self.field(b's'));
                let acc = self.w64_zero();
                for i in 0u8..2 {
                    let lane = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfx {
                        dst: lane,
                        src,
                        lsb: i * 32,
                        width_bits: 32,
                        sign_extend: true,
                        op_width: OpWidth::W64,
                    });
                    let lt = self.ctx.alloc_vreg();
                    self.emit(OpKind::Cmp {
                        src1: lane,
                        src2: SrcOperand::Imm(minv),
                        width: OpWidth::W64,
                    });
                    self.emit(OpKind::SetCC {
                        dst: lt,
                        cond: Condition::Slt,
                        width: OpWidth::W64,
                    });
                    let minc = self.ctx.alloc_vreg();
                    self.emit(OpKind::Mov {
                        dst: minc,
                        src: SrcOperand::Imm(minv),
                        width: OpWidth::W64,
                    });
                    let hi = self.ctx.alloc_vreg();
                    self.emit(OpKind::Select {
                        dst: hi,
                        cond: lt,
                        src_true: minc,
                        src_false: lane,
                        width: OpWidth::W64,
                    });
                    let gt = self.ctx.alloc_vreg();
                    self.emit(OpKind::Cmp {
                        src1: hi,
                        src2: SrcOperand::Imm(maxv),
                        width: OpWidth::W64,
                    });
                    self.emit(OpKind::SetCC {
                        dst: gt,
                        cond: Condition::Sgt,
                        width: OpWidth::W64,
                    });
                    let maxc = self.ctx.alloc_vreg();
                    self.emit(OpKind::Mov {
                        dst: maxc,
                        src: SrcOperand::Imm(maxv),
                        width: OpWidth::W64,
                    });
                    let v = self.ctx.alloc_vreg();
                    self.emit(OpKind::Select {
                        dst: v,
                        cond: gt,
                        src_true: maxc,
                        src_false: hi,
                        width: OpWidth::W64,
                    });
                    let next = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfi {
                        dst: next,
                        dst_in: acc,
                        src: v,
                        lsb: i * 32,
                        width_bits: 32,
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

            // ================= M-family SWAR vabsdiff / vradd =================
            // M2_vabsdiffh/w, M6_vabsdiffb/ub: |lane(Rtt) - lane(Rss)| per lane.
            Opcode::M2_vabsdiffh => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 4, 16, true, LaneOp::AbsDiff, None);
                self.write_pair(rd_n, r);
            }
            Opcode::M2_vabsdiffw => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 2, 32, true, LaneOp::AbsDiff, None);
                self.write_pair(rd_n, r);
            }
            Opcode::M6_vabsdiffb => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 8, 8, true, LaneOp::AbsDiff, None);
                self.write_pair(rd_n, r);
            }
            Opcode::M6_vabsdiffub => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.packed_binary(a, b, 8, 8, false, LaneOp::AbsDiff, None);
                self.write_pair(rd_n, r);
            }
            // M2_vraddh / vradduh: Rd = sum over 4 halves of (lane(Rss)+lane(Rtt)).
            Opcode::M2_vraddh | Opcode::M2_vradduh => {
                let signed = op == Opcode::M2_vraddh;
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let acc = self.w64_zero();
                for i in 0u8..4 {
                    let la = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfx {
                        dst: la,
                        src: a,
                        lsb: i * 16,
                        width_bits: 16,
                        sign_extend: signed,
                        op_width: OpWidth::W64,
                    });
                    let lb = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfx {
                        dst: lb,
                        src: b,
                        lsb: i * 16,
                        width_bits: 16,
                        sign_extend: signed,
                        op_width: OpWidth::W64,
                    });
                    let s = self.add_w64(la, lb);
                    let next = self.add_w64(acc, s);
                    self.emit(OpKind::Mov {
                        dst: acc,
                        src: SrcOperand::Reg(next),
                        width: OpWidth::W64,
                    });
                }
                self.set_r(acc);
            }

            // ================= reduce-add of unsigned bytes (A2_vraddub*) =====
            // word0 = sum bytes 0..3 of (Rss+Rtt); word1 = sum bytes 4..7.
            // *_acc adds into the old Rxx word lanes.
            Opcode::A2_vraddub | Opcode::A2_vraddub_acc => {
                let acc_form = op == Opcode::A2_vraddub_acc;
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let (xx, base) = if acc_form {
                    (self.read_pair(self.field(b'x')), rx_n)
                } else {
                    (self.w64_zero(), rd_n)
                };
                let res = self.w64_zero();
                for w in 0u8..2 {
                    let mut sum = {
                        let s = self.ctx.alloc_vreg();
                        self.emit(OpKind::Bfx {
                            dst: s,
                            src: xx,
                            lsb: w * 32,
                            width_bits: 32,
                            sign_extend: true,
                            op_width: OpWidth::W64,
                        });
                        s
                    };
                    for k in 0u8..4 {
                        let i = w * 4 + k;
                        let la = self.ctx.alloc_vreg();
                        self.emit(OpKind::Bfx {
                            dst: la,
                            src: a,
                            lsb: i * 8,
                            width_bits: 8,
                            sign_extend: false,
                            op_width: OpWidth::W64,
                        });
                        let lb = self.ctx.alloc_vreg();
                        self.emit(OpKind::Bfx {
                            dst: lb,
                            src: b,
                            lsb: i * 8,
                            width_bits: 8,
                            sign_extend: false,
                            op_width: OpWidth::W64,
                        });
                        let s1 = self.add_w64(sum, la);
                        sum = self.add_w64(s1, lb);
                    }
                    let next = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfi {
                        dst: next,
                        dst_in: res,
                        src: sum,
                        lsb: w * 32,
                        width_bits: 32,
                        op_width: OpWidth::W64,
                    });
                    self.emit(OpKind::Mov {
                        dst: res,
                        src: SrcOperand::Reg(next),
                        width: OpWidth::W64,
                    });
                }
                self.write_pair(base, res);
            }
            // A2_vrsadub*: word0 = sum |ubyte(Rss,i)-ubyte(Rtt,i)| i=0..3; w1 i=4..7.
            Opcode::A2_vrsadub | Opcode::A2_vrsadub_acc => {
                let acc_form = op == Opcode::A2_vrsadub_acc;
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let (xx, base) = if acc_form {
                    (self.read_pair(self.field(b'x')), rx_n)
                } else {
                    (self.w64_zero(), rd_n)
                };
                let res = self.w64_zero();
                for w in 0u8..2 {
                    let mut sum = {
                        let s = self.ctx.alloc_vreg();
                        self.emit(OpKind::Bfx {
                            dst: s,
                            src: xx,
                            lsb: w * 32,
                            width_bits: 32,
                            sign_extend: true,
                            op_width: OpWidth::W64,
                        });
                        s
                    };
                    for k in 0u8..4 {
                        let i = w * 4 + k;
                        let la = self.ctx.alloc_vreg();
                        self.emit(OpKind::Bfx {
                            dst: la,
                            src: a,
                            lsb: i * 8,
                            width_bits: 8,
                            sign_extend: false,
                            op_width: OpWidth::W64,
                        });
                        let lb = self.ctx.alloc_vreg();
                        self.emit(OpKind::Bfx {
                            dst: lb,
                            src: b,
                            lsb: i * 8,
                            width_bits: 8,
                            sign_extend: false,
                            op_width: OpWidth::W64,
                        });
                        let diff = self.sub_w64(la, lb);
                        let ad = self.abs_w64(diff);
                        sum = self.add_w64(sum, ad);
                    }
                    let next = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfi {
                        dst: next,
                        dst_in: res,
                        src: sum,
                        lsb: w * 32,
                        width_bits: 32,
                        op_width: OpWidth::W64,
                    });
                    self.emit(OpKind::Mov {
                        dst: res,
                        src: SrcOperand::Reg(next),
                        width: OpWidth::W64,
                    });
                }
                self.write_pair(base, res);
            }

            _ => return false,
        }
        true
    }
}
