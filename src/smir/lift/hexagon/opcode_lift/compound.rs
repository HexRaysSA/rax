//! Compound arithmetic, logical and accumulating shifts.

use super::{OpcodeEmitter, Registers};
use crate::isa::hexagon::opcode::Opcode;
use crate::smir::ir::flags::FlagUpdate;
use crate::smir::ir::ops::OpKind;
use crate::smir::ir::types::{Condition, OpWidth, SrcOperand};

impl OpcodeEmitter<'_> {
    pub(super) fn compound(&mut self) -> bool {
        let op = self.dop.opcode;
        let Registers {
            rs,
            rt,
            ru,
            rd_n,
            rx_n,
            rd,
            rx,
        } = self.regs;
        match op {
            // M4 accumulating logical (single word): Rx OP (Rs OP2 Rt).
            Opcode::M4_and_and
            | Opcode::M4_and_or
            | Opcode::M4_and_xor
            | Opcode::M4_and_andn
            | Opcode::M4_or_and
            | Opcode::M4_or_or
            | Opcode::M4_or_xor
            | Opcode::M4_or_andn
            | Opcode::M4_xor_and
            | Opcode::M4_xor_or
            | Opcode::M4_xor_andn => {
                // inner = Rs OP2 Rt  (andn -> Rs & ~Rt).
                let inner = self.ctx.alloc_vreg();
                match op {
                    Opcode::M4_and_and | Opcode::M4_or_and | Opcode::M4_xor_and => {
                        self.emit(OpKind::And {
                            dst: inner,
                            src1: rs,
                            src2: SrcOperand::Reg(rt),
                            width: OpWidth::W32,
                            flags: FlagUpdate::None,
                        });
                    }
                    Opcode::M4_and_or | Opcode::M4_or_or | Opcode::M4_xor_or => {
                        self.emit(OpKind::Or {
                            dst: inner,
                            src1: rs,
                            src2: SrcOperand::Reg(rt),
                            width: OpWidth::W32,
                            flags: FlagUpdate::None,
                        });
                    }
                    Opcode::M4_and_xor | Opcode::M4_or_xor => {
                        // inner = Rs ^ Rt (xor-inner opcodes: and_xor, or_xor).
                        self.emit(OpKind::Xor {
                            dst: inner,
                            src1: rs,
                            src2: SrcOperand::Reg(rt),
                            width: OpWidth::W32,
                            flags: FlagUpdate::None,
                        });
                    }
                    // andn forms (and_andn, or_andn, xor_andn): inner = Rs & ~Rt.
                    _ => {
                        self.emit(OpKind::AndNot {
                            dst: inner,
                            src1: rs,
                            src2: SrcOperand::Reg(rt),
                            width: OpWidth::W32,
                            flags: FlagUpdate::None,
                        });
                    }
                }
                // outer = Rx OP inner
                match op {
                    Opcode::M4_and_and
                    | Opcode::M4_and_or
                    | Opcode::M4_and_xor
                    | Opcode::M4_and_andn => self.emit(OpKind::And {
                        dst: rx,
                        src1: rx,
                        src2: SrcOperand::Reg(inner),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    }),
                    Opcode::M4_or_and
                    | Opcode::M4_or_or
                    | Opcode::M4_or_xor
                    | Opcode::M4_or_andn => self.emit(OpKind::Or {
                        dst: rx,
                        src1: rx,
                        src2: SrcOperand::Reg(inner),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    }),
                    _ => self.emit(OpKind::Xor {
                        dst: rx,
                        src1: rx,
                        src2: SrcOperand::Reg(inner),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    }),
                }
            }

            // S2 immediate single-word shift-accumulate (Rx OP shift(Rs,#u5))
            Opcode::S2_asl_i_r_acc
            | Opcode::S2_asl_i_r_nac
            | Opcode::S2_asl_i_r_and
            | Opcode::S2_asl_i_r_or
            | Opcode::S2_asl_i_r_xacc
            | Opcode::S2_asr_i_r_acc
            | Opcode::S2_asr_i_r_nac
            | Opcode::S2_asr_i_r_and
            | Opcode::S2_asr_i_r_or
            | Opcode::S2_lsr_i_r_acc
            | Opcode::S2_lsr_i_r_nac
            | Opcode::S2_lsr_i_r_and
            | Opcode::S2_lsr_i_r_or
            | Opcode::S2_lsr_i_r_xacc
            | Opcode::S6_rol_i_r_acc
            | Opcode::S6_rol_i_r_nac
            | Opcode::S6_rol_i_r_and
            | Opcode::S6_rol_i_r_or
            | Opcode::S6_rol_i_r_xacc => {
                let n = self.unsigned_imm(b'i');
                let sh = self.ctx.alloc_vreg();
                // shifted = asl/asr/lsr/rol(Rs, #n) over 32 bits.
                match op {
                    Opcode::S2_asl_i_r_acc
                    | Opcode::S2_asl_i_r_nac
                    | Opcode::S2_asl_i_r_and
                    | Opcode::S2_asl_i_r_or
                    | Opcode::S2_asl_i_r_xacc => self.emit(OpKind::Shl {
                        dst: sh,
                        src: rs,
                        amount: SrcOperand::Imm(n as i64),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    }),
                    Opcode::S2_asr_i_r_acc
                    | Opcode::S2_asr_i_r_nac
                    | Opcode::S2_asr_i_r_and
                    | Opcode::S2_asr_i_r_or => self.emit(OpKind::Sar {
                        dst: sh,
                        src: rs,
                        amount: SrcOperand::Imm(n as i64),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    }),
                    Opcode::S2_lsr_i_r_acc
                    | Opcode::S2_lsr_i_r_nac
                    | Opcode::S2_lsr_i_r_and
                    | Opcode::S2_lsr_i_r_or
                    | Opcode::S2_lsr_i_r_xacc => self.emit(OpKind::Shr {
                        dst: sh,
                        src: rs,
                        amount: SrcOperand::Imm(n as i64),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    }),
                    // rol forms
                    _ => self.emit(OpKind::Rol {
                        dst: sh,
                        src: rs,
                        amount: SrcOperand::Imm(n as i64),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    }),
                }
                // Rx OP= shifted.
                match op {
                    Opcode::S2_asl_i_r_acc
                    | Opcode::S2_asr_i_r_acc
                    | Opcode::S2_lsr_i_r_acc
                    | Opcode::S6_rol_i_r_acc => self.emit(OpKind::Add {
                        dst: rx,
                        src1: rx,
                        src2: SrcOperand::Reg(sh),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    }),
                    Opcode::S2_asl_i_r_nac
                    | Opcode::S2_asr_i_r_nac
                    | Opcode::S2_lsr_i_r_nac
                    | Opcode::S6_rol_i_r_nac => self.emit(OpKind::Sub {
                        dst: rx,
                        src1: rx,
                        src2: SrcOperand::Reg(sh),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    }),
                    Opcode::S2_asl_i_r_and
                    | Opcode::S2_asr_i_r_and
                    | Opcode::S2_lsr_i_r_and
                    | Opcode::S6_rol_i_r_and => self.emit(OpKind::And {
                        dst: rx,
                        src1: rx,
                        src2: SrcOperand::Reg(sh),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    }),
                    Opcode::S2_asl_i_r_or
                    | Opcode::S2_asr_i_r_or
                    | Opcode::S2_lsr_i_r_or
                    | Opcode::S6_rol_i_r_or => self.emit(OpKind::Or {
                        dst: rx,
                        src1: rx,
                        src2: SrcOperand::Reg(sh),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    }),
                    // xacc forms (asl/lsr/rol xor-accumulate)
                    _ => self.emit(OpKind::Xor {
                        dst: rx,
                        src1: rx,
                        src2: SrcOperand::Reg(sh),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    }),
                }
            }

            // S2 immediate pair shift-accumulate (Rxx OP shift(Rss,#u6))
            Opcode::S2_asl_i_p_acc
            | Opcode::S2_asl_i_p_nac
            | Opcode::S2_asl_i_p_and
            | Opcode::S2_asl_i_p_or
            | Opcode::S2_asl_i_p_xacc
            | Opcode::S2_asr_i_p_acc
            | Opcode::S2_asr_i_p_nac
            | Opcode::S2_asr_i_p_and
            | Opcode::S2_asr_i_p_or
            | Opcode::S2_lsr_i_p_acc
            | Opcode::S2_lsr_i_p_nac
            | Opcode::S2_lsr_i_p_and
            | Opcode::S2_lsr_i_p_or
            | Opcode::S2_lsr_i_p_xacc
            | Opcode::S6_rol_i_p_acc
            | Opcode::S6_rol_i_p_nac
            | Opcode::S6_rol_i_p_and
            | Opcode::S6_rol_i_p_or
            | Opcode::S6_rol_i_p_xacc => {
                let n = self.unsigned_imm(b'i');
                let a = self.read_pair(self.field(b's'));
                let sh = self.ctx.alloc_vreg();
                match op {
                    Opcode::S2_asl_i_p_acc
                    | Opcode::S2_asl_i_p_nac
                    | Opcode::S2_asl_i_p_and
                    | Opcode::S2_asl_i_p_or
                    | Opcode::S2_asl_i_p_xacc => self.emit(OpKind::Shl {
                        dst: sh,
                        src: a,
                        amount: SrcOperand::Imm(n as i64),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    }),
                    Opcode::S2_asr_i_p_acc
                    | Opcode::S2_asr_i_p_nac
                    | Opcode::S2_asr_i_p_and
                    | Opcode::S2_asr_i_p_or => self.emit(OpKind::Sar {
                        dst: sh,
                        src: a,
                        amount: SrcOperand::Imm(n as i64),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    }),
                    Opcode::S2_lsr_i_p_acc
                    | Opcode::S2_lsr_i_p_nac
                    | Opcode::S2_lsr_i_p_and
                    | Opcode::S2_lsr_i_p_or
                    | Opcode::S2_lsr_i_p_xacc => self.emit(OpKind::Shr {
                        dst: sh,
                        src: a,
                        amount: SrcOperand::Imm(n as i64),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    }),
                    _ => self.emit(OpKind::Rol {
                        dst: sh,
                        src: a,
                        amount: SrcOperand::Imm(n as i64),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    }),
                }
                let x = self.read_pair(rx_n);
                let r = self.ctx.alloc_vreg();
                match op {
                    Opcode::S2_asl_i_p_acc
                    | Opcode::S2_asr_i_p_acc
                    | Opcode::S2_lsr_i_p_acc
                    | Opcode::S6_rol_i_p_acc => self.emit(OpKind::Add {
                        dst: r,
                        src1: x,
                        src2: SrcOperand::Reg(sh),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    }),
                    Opcode::S2_asl_i_p_nac
                    | Opcode::S2_asr_i_p_nac
                    | Opcode::S2_lsr_i_p_nac
                    | Opcode::S6_rol_i_p_nac => self.emit(OpKind::Sub {
                        dst: r,
                        src1: x,
                        src2: SrcOperand::Reg(sh),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    }),
                    Opcode::S2_asl_i_p_and
                    | Opcode::S2_asr_i_p_and
                    | Opcode::S2_lsr_i_p_and
                    | Opcode::S6_rol_i_p_and => self.emit(OpKind::And {
                        dst: r,
                        src1: x,
                        src2: SrcOperand::Reg(sh),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    }),
                    Opcode::S2_asl_i_p_or
                    | Opcode::S2_asr_i_p_or
                    | Opcode::S2_lsr_i_p_or
                    | Opcode::S6_rol_i_p_or => self.emit(OpKind::Or {
                        dst: r,
                        src1: x,
                        src2: SrcOperand::Reg(sh),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    }),
                    _ => self.emit(OpKind::Xor {
                        dst: r,
                        src1: x,
                        src2: SrcOperand::Reg(sh),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    }),
                }
                self.write_pair(rx_n, r);
            }

            // S2/S4 bit-manip extras (clb/clbnorm, *p count, brevp, packhl,
            // swiz, parity, popcountp, register set/clr/toggle, mask)
            // clb = max(clz(Rs), clz(~Rs)).
            Opcode::S2_clb => {
                let nz = self.ctx.alloc_vreg();
                let n = self.ctx.alloc_vreg();
                let nz_n = self.ctx.alloc_vreg();
                self.emit(OpKind::Clz {
                    dst: nz,
                    src: rs,
                    width: OpWidth::W32,
                });
                self.emit(OpKind::Not {
                    dst: n,
                    src: rs,
                    width: OpWidth::W32,
                });
                self.emit(OpKind::Clz {
                    dst: nz_n,
                    src: n,
                    width: OpWidth::W32,
                });
                let c = self.ctx.alloc_vreg();
                self.emit(OpKind::Cmp {
                    src1: nz,
                    src2: SrcOperand::Reg(nz_n),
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
                    src_true: nz,
                    src_false: nz_n,
                    width: OpWidth::W32,
                });
            }
            // clbnorm = (Rs == 0) ? 0 : clb(Rs) - 1.
            Opcode::S2_clbnorm => {
                let nz = self.ctx.alloc_vreg();
                let n = self.ctx.alloc_vreg();
                let nz_n = self.ctx.alloc_vreg();
                self.emit(OpKind::Clz {
                    dst: nz,
                    src: rs,
                    width: OpWidth::W32,
                });
                self.emit(OpKind::Not {
                    dst: n,
                    src: rs,
                    width: OpWidth::W32,
                });
                self.emit(OpKind::Clz {
                    dst: nz_n,
                    src: n,
                    width: OpWidth::W32,
                });
                let cmax = self.ctx.alloc_vreg();
                let c = self.ctx.alloc_vreg();
                self.emit(OpKind::Cmp {
                    src1: nz,
                    src2: SrcOperand::Reg(nz_n),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::SetCC {
                    dst: c,
                    cond: Condition::Ugt,
                    width: OpWidth::W32,
                });
                self.emit(OpKind::Select {
                    dst: cmax,
                    cond: c,
                    src_true: nz,
                    src_false: nz_n,
                    width: OpWidth::W32,
                });
                // clb - 1
                let dec = self.ctx.alloc_vreg();
                self.emit(OpKind::Sub {
                    dst: dec,
                    src1: cmax,
                    src2: SrcOperand::Imm(1),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                // zero = (Rs == 0)
                let z = self.ctx.alloc_vreg();
                self.emit(OpKind::Cmp {
                    src1: rs,
                    src2: SrcOperand::Imm(0),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::SetCC {
                    dst: z,
                    cond: Condition::Eq,
                    width: OpWidth::W32,
                });
                let zero = self.ctx.alloc_vreg();
                self.emit(OpKind::Mov {
                    dst: zero,
                    src: SrcOperand::Imm(0),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::Select {
                    dst: rd,
                    cond: z,
                    src_true: zero,
                    src_false: dec,
                    width: OpWidth::W32,
                });
            }
            // cl0p/cl1p/clbp on a 64-bit pair -> 32-bit count.
            // cl0 = count leading zeros (Clz); cl1 = count leading ones = Clz(~x).
            Opcode::S2_cl0p => {
                let a = self.read_pair(self.field(b's'));
                self.emit(OpKind::Clz {
                    dst: rd,
                    src: a,
                    width: OpWidth::W64,
                });
            }
            Opcode::S2_cl1p => {
                let a = self.read_pair(self.field(b's'));
                let n = self.ctx.alloc_vreg();
                self.emit(OpKind::Not {
                    dst: n,
                    src: a,
                    width: OpWidth::W64,
                });
                self.emit(OpKind::Clz {
                    dst: rd,
                    src: n,
                    width: OpWidth::W64,
                });
            }
            Opcode::S2_clbp => {
                let a = self.read_pair(self.field(b's'));
                let nz = self.ctx.alloc_vreg();
                let n = self.ctx.alloc_vreg();
                let nz_n = self.ctx.alloc_vreg();
                self.emit(OpKind::Clz {
                    dst: nz,
                    src: a,
                    width: OpWidth::W64,
                });
                self.emit(OpKind::Not {
                    dst: n,
                    src: a,
                    width: OpWidth::W64,
                });
                self.emit(OpKind::Clz {
                    dst: nz_n,
                    src: n,
                    width: OpWidth::W64,
                });
                let c = self.ctx.alloc_vreg();
                self.emit(OpKind::Cmp {
                    src1: nz,
                    src2: SrcOperand::Reg(nz_n),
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
                    src_true: nz,
                    src_false: nz_n,
                    width: OpWidth::W32,
                });
            }
            // ct0p/ct1p: count trailing zeros/ones of a 64-bit pair.
            Opcode::S2_ct0p => {
                let a = self.read_pair(self.field(b's'));
                self.emit(OpKind::Ctz {
                    dst: rd,
                    src: a,
                    width: OpWidth::W64,
                });
            }
            Opcode::S2_ct1p => {
                let a = self.read_pair(self.field(b's'));
                let n = self.ctx.alloc_vreg();
                self.emit(OpKind::Not {
                    dst: n,
                    src: a,
                    width: OpWidth::W64,
                });
                self.emit(OpKind::Ctz {
                    dst: rd,
                    src: n,
                    width: OpWidth::W64,
                });
            }
            // brevp: bit-reverse a 64-bit pair.
            Opcode::S2_brevp => {
                let a = self.read_pair(self.field(b's'));
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::Rbit {
                    dst: r,
                    src: a,
                    width: OpWidth::W64,
                });
                self.write_pair(rd_n, r);
            }
            // popcountp: 32-bit population count of a 64-bit pair.
            Opcode::S5_popcountp => {
                let a = self.read_pair(self.field(b's'));
                self.emit(OpKind::Popcnt {
                    dst: rd,
                    src: a,
                    width: OpWidth::W64,
                });
            }
            // parity: Rd = popcount(Rs & Rt) & 1.
            Opcode::S4_parity => {
                let m = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: m,
                    src1: rs,
                    src2: SrcOperand::Reg(rt),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                let pc = self.ctx.alloc_vreg();
                self.emit(OpKind::Popcnt {
                    dst: pc,
                    src: m,
                    width: OpWidth::W32,
                });
                self.emit(OpKind::And {
                    dst: rd,
                    src1: pc,
                    src2: SrcOperand::Imm(1),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
            // parityp: Rd = popcount(Rss & Rtt) & 1.
            Opcode::S2_parityp => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let m = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: m,
                    src1: a,
                    src2: SrcOperand::Reg(b),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let pc = self.ctx.alloc_vreg();
                self.emit(OpKind::Popcnt {
                    dst: pc,
                    src: m,
                    width: OpWidth::W64,
                });
                self.emit(OpKind::And {
                    dst: rd,
                    src1: pc,
                    src2: SrcOperand::Imm(1),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
            // S2_mask: Rd = ((1<<width)-1) << offset  (width=#u5(i), off=#U5(I)).
            // width/offset are UNEXTENDED 5-bit fields — read them via `fld`, NOT
            // the extender-aware `fimm_u`. This matches the interpreter (which reads
            // them without immext) and keeps both shift amounts in 0..=31: a guest
            // A4_ext before S2_mask could otherwise drive them past 63 and panic the
            // host on `1u64 << width` in overflow-checked builds. (#106)
            Opcode::S2_mask => {
                let width = self.field(b'i');
                let offset = self.field(b'I');
                let m: i64 = (((1u64 << width) - 1) << offset) as u32 as i64;
                self.emit(OpKind::Mov {
                    dst: rd,
                    src: SrcOperand::Imm(m),
                    width: OpWidth::W32,
                });
            }
            // S2_packhl: Rdd = [Rs.h0, Rt.h0, Rs.h1, Rt.h1] little-endian halves.
            // out.h0 = Rt.l, out.h1 = Rs.l, out.h2 = Rt.h, out.h3 = Rs.h.
            Opcode::S2_packhl => {
                let rs_lo = self.ctx.alloc_vreg();
                let rt_lo = self.ctx.alloc_vreg();
                let rs_hi = self.ctx.alloc_vreg();
                let rt_hi = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: rs_lo,
                    src1: rs,
                    src2: SrcOperand::Imm(0xffff),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::And {
                    dst: rt_lo,
                    src1: rt,
                    src2: SrcOperand::Imm(0xffff),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::Shr {
                    dst: rs_hi,
                    src: rs,
                    amount: SrcOperand::Imm(16),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::Shr {
                    dst: rt_hi,
                    src: rt,
                    amount: SrcOperand::Imm(16),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                // low word = (Rs.l << 16) | Rt.l
                let lo_sh = self.ctx.alloc_vreg();
                let lo = self.ctx.alloc_vreg();
                self.emit(OpKind::Shl {
                    dst: lo_sh,
                    src: rs_lo,
                    amount: SrcOperand::Imm(16),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::Or {
                    dst: lo,
                    src1: lo_sh,
                    src2: SrcOperand::Reg(rt_lo),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                // high word = (Rs.h << 16) | Rt.h
                let hi_sh = self.ctx.alloc_vreg();
                let hi = self.ctx.alloc_vreg();
                self.emit(OpKind::Shl {
                    dst: hi_sh,
                    src: rs_hi,
                    amount: SrcOperand::Imm(16),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::Or {
                    dst: hi,
                    src1: hi_sh,
                    src2: SrcOperand::Reg(rt_hi),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::Mov {
                    dst: self.lifter.hex_reg(rd_n & !1),
                    src: SrcOperand::Reg(lo),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::Mov {
                    dst: self.lifter.hex_reg((rd_n & !1) + 1),
                    src: SrcOperand::Reg(hi),
                    width: OpWidth::W32,
                });
            }
            // A2_swiz: byte-reverse Rs into Rd (Bswap over 32 bits).
            Opcode::A2_swiz => {
                self.emit(OpKind::Bswap {
                    dst: rd,
                    src: rs,
                    width: OpWidth::W32,
                });
            }
            // S4 compound add/sub/and/or with immediate and shift
            // Rd = Rs + Ru + #s6
            Opcode::S4_addaddi => {
                let imm = self.signed_imm(b'i');
                let t = self.ctx.alloc_vreg();
                self.emit(OpKind::Add {
                    dst: t,
                    src1: rs,
                    src2: SrcOperand::Reg(ru),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::Add {
                    dst: rd,
                    src1: t,
                    src2: SrcOperand::Imm(imm as i64),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
            // Rd = Rs - Ru + #s6
            Opcode::S4_subaddi => {
                let imm = self.signed_imm(b'i');
                let t = self.ctx.alloc_vreg();
                self.emit(OpKind::Sub {
                    dst: t,
                    src1: rs,
                    src2: SrcOperand::Reg(ru),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::Add {
                    dst: rd,
                    src1: t,
                    src2: SrcOperand::Imm(imm as i64),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
            // Rx = #u8 OP (Rx SHIFT #U5)  (i extendable, I shift amount).
            Opcode::S4_addi_asl_ri
            | Opcode::S4_addi_lsr_ri
            | Opcode::S4_subi_asl_ri
            | Opcode::S4_subi_lsr_ri
            | Opcode::S4_andi_asl_ri
            | Opcode::S4_andi_lsr_ri
            | Opcode::S4_ori_asl_ri
            | Opcode::S4_ori_lsr_ri => {
                let imm = self.unsigned_imm(b'i');
                let sh = self.field(b'I') as u32;
                let shifted = self.ctx.alloc_vreg();
                let left = matches!(
                    op,
                    Opcode::S4_addi_asl_ri
                        | Opcode::S4_subi_asl_ri
                        | Opcode::S4_andi_asl_ri
                        | Opcode::S4_ori_asl_ri
                );
                if left {
                    self.emit(OpKind::Shl {
                        dst: shifted,
                        src: rx,
                        amount: SrcOperand::Imm(sh as i64),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                } else {
                    self.emit(OpKind::Shr {
                        dst: shifted,
                        src: rx,
                        amount: SrcOperand::Imm(sh as i64),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                }
                // imm OP shifted  (note: for add/sub the imm is the LHS).
                match op {
                    Opcode::S4_addi_asl_ri | Opcode::S4_addi_lsr_ri => {
                        self.emit(OpKind::Add {
                            dst: rx,
                            src1: shifted,
                            src2: SrcOperand::Imm(imm as i64),
                            width: OpWidth::W32,
                            flags: FlagUpdate::None,
                        });
                    }
                    Opcode::S4_subi_asl_ri | Opcode::S4_subi_lsr_ri => {
                        let iv = self.ctx.alloc_vreg();
                        self.emit(OpKind::Mov {
                            dst: iv,
                            src: SrcOperand::Imm(imm as i64),
                            width: OpWidth::W32,
                        });
                        self.emit(OpKind::Sub {
                            dst: rx,
                            src1: iv,
                            src2: SrcOperand::Reg(shifted),
                            width: OpWidth::W32,
                            flags: FlagUpdate::None,
                        });
                    }
                    Opcode::S4_andi_asl_ri | Opcode::S4_andi_lsr_ri => {
                        self.emit(OpKind::And {
                            dst: rx,
                            src1: shifted,
                            src2: SrcOperand::Imm(imm as i64),
                            width: OpWidth::W32,
                            flags: FlagUpdate::None,
                        });
                    }
                    _ => {
                        self.emit(OpKind::Or {
                            dst: rx,
                            src1: shifted,
                            src2: SrcOperand::Imm(imm as i64),
                            width: OpWidth::W32,
                            flags: FlagUpdate::None,
                        });
                    }
                }
            }
            // Rx = Rx | (Rs & #s10)
            Opcode::S4_or_andi => {
                let imm = self.signed_imm(b'i');
                let t = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: t,
                    src1: rs,
                    src2: SrcOperand::Imm(imm as i64),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::Or {
                    dst: rx,
                    src1: rx,
                    src2: SrcOperand::Reg(t),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
            // Rx = Ru | (Rx & #s10)
            Opcode::S4_or_andix => {
                let imm = self.signed_imm(b'i');
                let t = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: t,
                    src1: rx,
                    src2: SrcOperand::Imm(imm as i64),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::Or {
                    dst: rx,
                    src1: ru,
                    src2: SrcOperand::Reg(t),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
            // Rx = Rx | (Rs | #s10)
            Opcode::S4_or_ori => {
                let imm = self.signed_imm(b'i');
                let t = self.ctx.alloc_vreg();
                self.emit(OpKind::Or {
                    dst: t,
                    src1: rs,
                    src2: SrcOperand::Imm(imm as i64),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::Or {
                    dst: rx,
                    src1: rx,
                    src2: SrcOperand::Reg(t),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }

            _ => return false,
        }
        true
    }
}
