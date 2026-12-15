//! Packed comparisons, bounds checks and carry arithmetic.

use super::{OpcodeEmitter, Registers};
use crate::isa::hexagon::opcode::Opcode;
use crate::smir::ir::flags::FlagUpdate;
use crate::smir::ir::ops::OpKind;
use crate::smir::ir::types::{Condition, OpWidth, SrcOperand};

impl OpcodeEmitter<'_> {
    pub(super) fn packed_compare(&mut self) -> bool {
        let op = self.dop.opcode;
        let Registers { rs, rt, rd_n, .. } = self.regs;
        match op {
            // ================= vector compares -> predicate (A2/A4 vcmp*) =====
            // Each lane's truth replicates across its predicate bits (1/2/4 bits
            // per byte/half/word lane). Compose Pd directly as a W32 value, then
            // the SetCC-free path: build the bitmask via Select+Or.
            Opcode::A2_vcmpbeq
            | Opcode::A2_vcmpbgtu
            | Opcode::A4_vcmpbgt
            | Opcode::A4_vcmpbeqi
            | Opcode::A4_vcmpbgti
            | Opcode::A4_vcmpbgtui
            | Opcode::A2_vcmpheq
            | Opcode::A2_vcmphgt
            | Opcode::A2_vcmphgtu
            | Opcode::A4_vcmpheqi
            | Opcode::A4_vcmphgti
            | Opcode::A4_vcmphgtui
            | Opcode::A2_vcmpweq
            | Opcode::A2_vcmpwgt
            | Opcode::A2_vcmpwgtu
            | Opcode::A4_vcmpweqi
            | Opcode::A4_vcmpwgti
            | Opcode::A4_vcmpwgtui
            | Opcode::A4_vcmpbeq_any
            | Opcode::A6_vcmpbeq_notany => {
                let a = self.read_pair(self.field(b's'));
                // element bits, lane count, group-mask, signed-extract, condition,
                // and the per-lane second operand (Rtt lane, or an immediate temp).
                // bits/lanes per element.
                let (bits, lanes): (u8, u8) = match op {
                    Opcode::A2_vcmpbeq
                    | Opcode::A2_vcmpbgtu
                    | Opcode::A4_vcmpbgt
                    | Opcode::A4_vcmpbeqi
                    | Opcode::A4_vcmpbgti
                    | Opcode::A4_vcmpbgtui
                    | Opcode::A4_vcmpbeq_any
                    | Opcode::A6_vcmpbeq_notany => (8, 8),
                    Opcode::A2_vcmpheq
                    | Opcode::A2_vcmphgt
                    | Opcode::A2_vcmphgtu
                    | Opcode::A4_vcmpheqi
                    | Opcode::A4_vcmphgti
                    | Opcode::A4_vcmphgtui => (16, 4),
                    _ => (32, 2),
                };
                // signed extraction of the source lane.
                let signed = matches!(
                    op,
                    Opcode::A2_vcmpbeq
                        | Opcode::A4_vcmpbgt
                        | Opcode::A4_vcmpbeqi
                        | Opcode::A4_vcmpbgti
                        | Opcode::A2_vcmpheq
                        | Opcode::A2_vcmphgt
                        | Opcode::A4_vcmpheqi
                        | Opcode::A4_vcmphgti
                        | Opcode::A2_vcmpweq
                        | Opcode::A2_vcmpwgt
                        | Opcode::A4_vcmpweqi
                        | Opcode::A4_vcmpwgti
                        | Opcode::A4_vcmpbeq_any
                        | Opcode::A6_vcmpbeq_notany
                );
                // condition.
                let cond = match op {
                    Opcode::A2_vcmpbeq
                    | Opcode::A4_vcmpbeqi
                    | Opcode::A2_vcmpheq
                    | Opcode::A4_vcmpheqi
                    | Opcode::A2_vcmpweq
                    | Opcode::A4_vcmpweqi
                    | Opcode::A4_vcmpbeq_any
                    | Opcode::A6_vcmpbeq_notany => Condition::Eq,
                    // signed >
                    Opcode::A4_vcmpbgt
                    | Opcode::A4_vcmpbgti
                    | Opcode::A2_vcmphgt
                    | Opcode::A4_vcmphgti
                    | Opcode::A2_vcmpwgt
                    | Opcode::A4_vcmpwgti => Condition::Sgt,
                    // unsigned >
                    _ => Condition::Ugt,
                };
                // second operand: register Rtt (vector form) or immediate.
                let imm_form = matches!(
                    op,
                    Opcode::A4_vcmpbeqi
                        | Opcode::A4_vcmpbgti
                        | Opcode::A4_vcmpbgtui
                        | Opcode::A4_vcmpheqi
                        | Opcode::A4_vcmphgti
                        | Opcode::A4_vcmphgtui
                        | Opcode::A4_vcmpweqi
                        | Opcode::A4_vcmpwgti
                        | Opcode::A4_vcmpwgtui
                );
                let imm_signed = matches!(
                    op,
                    Opcode::A4_vcmpbgti
                        | Opcode::A4_vcmpheqi
                        | Opcode::A4_vcmphgti
                        | Opcode::A4_vcmpweqi
                        | Opcode::A4_vcmpwgti
                );
                let imm_val: i64 = if imm_form {
                    if imm_signed {
                        self.signed_imm(b'i') as i64
                    } else {
                        self.unsigned_imm(b'i') as i64
                    }
                } else {
                    0
                };
                let bsrc = if imm_form {
                    None
                } else {
                    Some(self.read_pair(self.field(b't')))
                };
                // group mask per element width: byte->1<<i, half->0b11<<2i, word->0xf<<4i.
                let any = matches!(op, Opcode::A4_vcmpbeq_any | Opcode::A6_vcmpbeq_notany);
                let p = self.ctx.alloc_vreg();
                self.emit(OpKind::Mov {
                    dst: p,
                    src: SrcOperand::Imm(0),
                    width: OpWidth::W32,
                });
                for i in 0u8..lanes {
                    let la = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfx {
                        dst: la,
                        src: a,
                        lsb: i * bits,
                        width_bits: bits,
                        sign_extend: signed,
                        op_width: OpWidth::W64,
                    });
                    let b2 = if let Some(bp) = bsrc {
                        let lb = self.ctx.alloc_vreg();
                        self.emit(OpKind::Bfx {
                            dst: lb,
                            src: bp,
                            lsb: i * bits,
                            width_bits: bits,
                            sign_extend: signed,
                            op_width: OpWidth::W64,
                        });
                        SrcOperand::Reg(lb)
                    } else {
                        SrcOperand::Imm(imm_val)
                    };
                    let truth = self.ctx.alloc_vreg();
                    self.emit(OpKind::Cmp {
                        src1: la,
                        src2: b2,
                        width: OpWidth::W64,
                    });
                    self.emit(OpKind::SetCC {
                        dst: truth,
                        cond,
                        width: OpWidth::W64,
                    });
                    // group mask
                    let gm: i64 = match bits {
                        8 => 1i64 << i,
                        16 => 0b11i64 << (i * 2),
                        _ => 0x0fi64 << (i * 4),
                    };
                    let grp = self.ctx.alloc_vreg();
                    self.emit(OpKind::Mov {
                        dst: grp,
                        src: SrcOperand::Imm(gm),
                        width: OpWidth::W32,
                    });
                    let z = self.ctx.alloc_vreg();
                    self.emit(OpKind::Mov {
                        dst: z,
                        src: SrcOperand::Imm(0),
                        width: OpWidth::W32,
                    });
                    let setbits = self.ctx.alloc_vreg();
                    self.emit(OpKind::Select {
                        dst: setbits,
                        cond: truth,
                        src_true: grp,
                        src_false: z,
                        width: OpWidth::W32,
                    });
                    let np = self.ctx.alloc_vreg();
                    self.emit(OpKind::Or {
                        dst: np,
                        src1: p,
                        src2: SrcOperand::Reg(setbits),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                    self.emit(OpKind::Mov {
                        dst: p,
                        src: SrcOperand::Reg(np),
                        width: OpWidth::W32,
                    });
                }
                // any/notany: collapse to 0xff if any byte matched, else 0; notany inverts.
                let pd = self.lifter.hex_pred(self.field(b'd'));
                if any {
                    let nz = self.ctx.alloc_vreg();
                    self.emit(OpKind::Cmp {
                        src1: p,
                        src2: SrcOperand::Imm(0),
                        width: OpWidth::W32,
                    });
                    self.emit(OpKind::SetCC {
                        dst: nz,
                        cond: Condition::Ne,
                        width: OpWidth::W32,
                    });
                    let all = self.ctx.alloc_vreg();
                    self.emit(OpKind::Mov {
                        dst: all,
                        src: SrcOperand::Imm(0xff),
                        width: OpWidth::W32,
                    });
                    let zero = self.ctx.alloc_vreg();
                    self.emit(OpKind::Mov {
                        dst: zero,
                        src: SrcOperand::Imm(0),
                        width: OpWidth::W32,
                    });
                    let v = self.ctx.alloc_vreg();
                    self.emit(OpKind::Select {
                        dst: v,
                        cond: nz,
                        src_true: all,
                        src_false: zero,
                        width: OpWidth::W32,
                    });
                    if op == Opcode::A6_vcmpbeq_notany {
                        let inv = self.ctx.alloc_vreg();
                        self.emit(OpKind::Not {
                            dst: inv,
                            src: v,
                            width: OpWidth::W32,
                        });
                        // keep only low 8 bits (predicate is a byte) — mask to 0xff.
                        self.emit(OpKind::And {
                            dst: pd,
                            src1: inv,
                            src2: SrcOperand::Imm(0xff),
                            width: OpWidth::W32,
                            flags: FlagUpdate::None,
                        });
                    } else {
                        self.emit(OpKind::Mov {
                            dst: pd,
                            src: SrcOperand::Reg(v),
                            width: OpWidth::W32,
                        });
                    }
                } else {
                    // Full per-lane predicate mask (byte->1<<i, half->0b11<<2i,
                    // word->0x0f/0xf0), matching the sem byte exactly. The SMIR
                    // predicate now stores the full byte, so write `p` directly
                    // (already confined to the low 8 bits).
                    self.emit(OpKind::Mov {
                        dst: pd,
                        src: SrcOperand::Reg(p),
                        width: OpWidth::W32,
                    });
                }
            }

            // A4_boundscheck_hi/lo: Pd = (src>=w0(Rtt)) && (src<w1(Rtt))
            // src = uword(Rss, hi?1:0); compare unsigned.
            Opcode::A4_boundscheck_hi | Opcode::A4_boundscheck_lo => {
                let hi = op == Opcode::A4_boundscheck_hi;
                let ss = self.read_pair(self.field(b's'));
                let tt = self.read_pair(self.field(b't'));
                let src = self.ctx.alloc_vreg();
                self.emit(OpKind::Bfx {
                    dst: src,
                    src: ss,
                    lsb: if hi { 32 } else { 0 },
                    width_bits: 32,
                    sign_extend: false,
                    op_width: OpWidth::W64,
                });
                let lo = self.ctx.alloc_vreg();
                self.emit(OpKind::Bfx {
                    dst: lo,
                    src: tt,
                    lsb: 0,
                    width_bits: 32,
                    sign_extend: false,
                    op_width: OpWidth::W64,
                });
                let up = self.ctx.alloc_vreg();
                self.emit(OpKind::Bfx {
                    dst: up,
                    src: tt,
                    lsb: 32,
                    width_bits: 32,
                    sign_extend: false,
                    op_width: OpWidth::W64,
                });
                // ge_lo = src >= lo (unsigned); lt_hi = src < up (unsigned)
                let ge_lo = self.ctx.alloc_vreg();
                self.emit(OpKind::Cmp {
                    src1: src,
                    src2: SrcOperand::Reg(lo),
                    width: OpWidth::W64,
                });
                self.emit(OpKind::SetCC {
                    dst: ge_lo,
                    cond: Condition::Uge,
                    width: OpWidth::W64,
                });
                let lt_hi = self.ctx.alloc_vreg();
                self.emit(OpKind::Cmp {
                    src1: src,
                    src2: SrcOperand::Reg(up),
                    width: OpWidth::W64,
                });
                self.emit(OpKind::SetCC {
                    dst: lt_hi,
                    cond: Condition::Ult,
                    width: OpWidth::W64,
                });
                let both = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: both,
                    src1: ge_lo,
                    src2: SrcOperand::Reg(lt_hi),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                // Pd = f8BITSOF(both): 0xff if true. Multiply low bit by 0xff.
                let p = self.ctx.alloc_vreg();
                self.emit(OpKind::Mov {
                    dst: p,
                    src: SrcOperand::Imm(0),
                    width: OpWidth::W32,
                });
                let mask = self.ctx.alloc_vreg();
                self.emit(OpKind::Mov {
                    dst: mask,
                    src: SrcOperand::Imm(0xff),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::Select {
                    dst: p,
                    cond: both,
                    src_true: mask,
                    src_false: p,
                    width: OpWidth::W32,
                });
                self.emit(OpKind::Mov {
                    dst: self.lifter.hex_pred(self.field(b'd')),
                    src: SrcOperand::Reg(p),
                    width: OpWidth::W32,
                });
            }

            // A6_vminub_RdP: Rdd = per-byte min(Rtt,Rss); Pe[i]=(Rtt[i]>Rss[i])
            Opcode::A6_vminub_RdP => {
                let ss = self.read_pair(self.field(b's'));
                let tt = self.read_pair(self.field(b't'));
                let acc = self.w64_zero();
                let p = self.ctx.alloc_vreg();
                self.emit(OpKind::Mov {
                    dst: p,
                    src: SrcOperand::Imm(0),
                    width: OpWidth::W32,
                });
                for i in 0u8..8 {
                    let bs = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfx {
                        dst: bs,
                        src: ss,
                        lsb: i * 8,
                        width_bits: 8,
                        sign_extend: false,
                        op_width: OpWidth::W64,
                    });
                    let bt = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfx {
                        dst: bt,
                        src: tt,
                        lsb: i * 8,
                        width_bits: 8,
                        sign_extend: false,
                        op_width: OpWidth::W64,
                    });
                    // min(bt, bs)
                    let mn = self.minmax_w64(bt, bs, false);
                    let next = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfi {
                        dst: next,
                        dst_in: acc,
                        src: mn,
                        lsb: i * 8,
                        width_bits: 8,
                        op_width: OpWidth::W64,
                    });
                    self.emit(OpKind::Mov {
                        dst: acc,
                        src: SrcOperand::Reg(next),
                        width: OpWidth::W64,
                    });
                    // Pe bit i = (bt > bs)
                    let gt = self.ctx.alloc_vreg();
                    self.emit(OpKind::Cmp {
                        src1: bt,
                        src2: SrcOperand::Reg(bs),
                        width: OpWidth::W64,
                    });
                    self.emit(OpKind::SetCC {
                        dst: gt,
                        cond: Condition::Sgt,
                        width: OpWidth::W64,
                    });
                    let bit = self.ctx.alloc_vreg();
                    self.emit(OpKind::Shl {
                        dst: bit,
                        src: gt,
                        amount: SrcOperand::Imm(i as i64),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                    let np = self.ctx.alloc_vreg();
                    self.emit(OpKind::Or {
                        dst: np,
                        src1: p,
                        src2: SrcOperand::Reg(bit),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                    self.emit(OpKind::Mov {
                        dst: p,
                        src: SrcOperand::Reg(np),
                        width: OpWidth::W32,
                    });
                }
                self.write_pair(rd_n, acc);
                // Pe = full per-byte mask (bit i = Rtt[i] > Rss[i]), matching the
                // sem byte; the SMIR predicate now stores the full byte.
                self.emit(OpKind::Mov {
                    dst: self.lifter.hex_pred(self.field(b'e')),
                    src: SrcOperand::Reg(p),
                    width: OpWidth::W32,
                });
            }

            // A4_addp_c / A4_subp_c: 64-bit add-with-carry-predicate
            // Rdd = Rss + Rtt' + P.lsb; P = carry-out. sub: Rtt' = ~Rtt.
            Opcode::A4_addp_c | Opcode::A4_subp_c => {
                let is_sub = op == Opcode::A4_subp_c;
                let ss = self.read_pair(self.field(b's'));
                let tt0 = self.read_pair(self.field(b't'));
                let tt = if is_sub {
                    let n = self.ctx.alloc_vreg();
                    self.emit(OpKind::Not {
                        dst: n,
                        src: tt0,
                        width: OpWidth::W64,
                    });
                    n
                } else {
                    tt0
                };
                let px = self.field(b'x');
                let cin = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: cin,
                    src1: self.lifter.hex_pred(px),
                    src2: SrcOperand::Imm(1),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                let cin64 = self.ctx.alloc_vreg();
                self.emit(OpKind::ZeroExtend {
                    dst: cin64,
                    src: cin,
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                });
                // sum = ss + tt
                let s1 = self.add_w64(ss, tt);
                let sum = self.add_w64(s1, cin64);
                self.write_pair(rd_n, sum);
                // carry-out detection: unsigned overflow of the two adds.
                // c1 = (s1 < ss) ; c2 = (sum < s1) ; carry = c1 | c2.
                let c1 = self.ctx.alloc_vreg();
                self.emit(OpKind::Cmp {
                    src1: s1,
                    src2: SrcOperand::Reg(ss),
                    width: OpWidth::W64,
                });
                self.emit(OpKind::SetCC {
                    dst: c1,
                    cond: Condition::Ult,
                    width: OpWidth::W64,
                });
                let c2 = self.ctx.alloc_vreg();
                self.emit(OpKind::Cmp {
                    src1: sum,
                    src2: SrcOperand::Reg(s1),
                    width: OpWidth::W64,
                });
                self.emit(OpKind::SetCC {
                    dst: c2,
                    cond: Condition::Ult,
                    width: OpWidth::W64,
                });
                let carry = self.ctx.alloc_vreg();
                self.emit(OpKind::Or {
                    dst: carry,
                    src1: c1,
                    src2: SrcOperand::Reg(c2),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                // Pd = f8BITSOF(carry)
                let pz = self.ctx.alloc_vreg();
                self.emit(OpKind::Mov {
                    dst: pz,
                    src: SrcOperand::Imm(0),
                    width: OpWidth::W32,
                });
                let m = self.ctx.alloc_vreg();
                self.emit(OpKind::Mov {
                    dst: m,
                    src: SrcOperand::Imm(0xff),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::Select {
                    dst: pz,
                    cond: carry,
                    src_true: m,
                    src_false: pz,
                    width: OpWidth::W32,
                });
                self.emit(OpKind::Mov {
                    dst: self.lifter.hex_pred(px),
                    src: SrcOperand::Reg(pz),
                    width: OpWidth::W32,
                });
            }

            // convergent rounding register forms (A4_cround_rr/croundd_rr)
            // Same as the _ri forms but n = Rt & mask (data-dependent). Compose
            // with runtime shifts; n==0 handled via Select(identity).
            Opcode::A4_cround_rr | Opcode::A7_croundd_rr => {
                let is64 = op == Opcode::A7_croundd_rr;
                let nmask = if is64 { 0x3f } else { 0x1f };
                // n = Rt & mask
                let n = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: n,
                    src1: rt,
                    src2: SrcOperand::Imm(nmask),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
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
                // tie = (src & ((1<<(n-1))-1)) == 0. Compute (1<<(n-1)) via 1<<n>>1.
                // For n==0 the whole op is identity, so guard at the end.
                let one = self.ctx.alloc_vreg();
                self.emit(OpKind::Mov {
                    dst: one,
                    src: SrcOperand::Imm(1),
                    width: OpWidth::W64,
                });
                let oneN = self.ctx.alloc_vreg();
                self.emit(OpKind::Shl {
                    dst: oneN,
                    src: one,
                    amount: SrcOperand::Reg(n),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                }); // 1<<n
                let halfbit = self.ctx.alloc_vreg();
                self.emit(OpKind::Shr {
                    dst: halfbit,
                    src: oneN,
                    amount: SrcOperand::Imm(1),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                }); // 1<<(n-1) for n>=1
                let tiemask = self.ctx.alloc_vreg();
                self.emit(OpKind::Sub {
                    dst: tiemask,
                    src1: halfbit,
                    src2: SrcOperand::Imm(1),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                }); // (1<<(n-1))-1
                let masked = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: masked,
                    src1: src,
                    src2: SrcOperand::Reg(tiemask),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let is_tie = self.ctx.alloc_vreg();
                self.emit(OpKind::Cmp {
                    src1: masked,
                    src2: SrcOperand::Imm(0),
                    width: OpWidth::W64,
                });
                self.emit(OpKind::SetCC {
                    dst: is_tie,
                    cond: Condition::Eq,
                    width: OpWidth::W64,
                });
                // tie rndbit = ((1<<n) & src) >> 1
                let bitn = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: bitn,
                    src1: oneN,
                    src2: SrcOperand::Reg(src),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let tie_rnd = self.ctx.alloc_vreg();
                self.emit(OpKind::Shr {
                    dst: tie_rnd,
                    src: bitn,
                    amount: SrcOperand::Imm(1),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let rndbit = self.ctx.alloc_vreg();
                self.emit(OpKind::Select {
                    dst: rndbit,
                    cond: is_tie,
                    src_true: tie_rnd,
                    src_false: halfbit,
                    width: OpWidth::W64,
                });
                let summ = self.add_w64(src, rndbit);
                let shifted = self.ctx.alloc_vreg();
                self.emit(OpKind::Sar {
                    dst: shifted,
                    src: summ,
                    amount: SrcOperand::Reg(n),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                // n==0 -> identity (return src).
                let n_is0 = self.ctx.alloc_vreg();
                self.emit(OpKind::Cmp {
                    src1: n,
                    src2: SrcOperand::Imm(0),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::SetCC {
                    dst: n_is0,
                    cond: Condition::Eq,
                    width: OpWidth::W32,
                });
                let res = self.ctx.alloc_vreg();
                self.emit(OpKind::Select {
                    dst: res,
                    cond: n_is0,
                    src_true: src,
                    src_false: shifted,
                    width: OpWidth::W64,
                });
                if is64 {
                    self.write_pair(rd_n, res);
                } else {
                    self.set_r(res);
                }
            }

            _ => return false,
        }
        true
    }
}
