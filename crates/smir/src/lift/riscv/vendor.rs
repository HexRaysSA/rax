//! Vendor instructions: T-Head XThead*, Andes XAndesPerf, Hazard3 Xh3bextm and
//! Xsoteria bit manipulation.

use crate::ir::flags::FlagUpdate;
use crate::ir::ops::{OpKind, SmirOp};
use crate::lift::riscv::*;
use crate::lift::{ControlFlow, LiftContext, LiftError};
use rax_model_riscv::{Insn as RvInsn, Isa as RvIsa, Op as RvOp, decode as rv_decode};

/// Bits above a binary32 value in a floating-point register.
const BOX_SINGLE: i64 = 0xffff_ffff_0000_0000u64 as i64;

/// Register file and format of a memory access.
#[derive(Clone, Copy)]
enum Access {
    Load(MemWidth, SignExtend),
    Store(MemWidth),
    FloatLoad(MemWidth),
    FloatStore(MemWidth),
}

const LB: Access = Access::Load(MemWidth::B1, SignExtend::Sign);
const LBU: Access = Access::Load(MemWidth::B1, SignExtend::Zero);
const LH: Access = Access::Load(MemWidth::B2, SignExtend::Sign);
const LHU: Access = Access::Load(MemWidth::B2, SignExtend::Zero);
const LW: Access = Access::Load(MemWidth::B4, SignExtend::Sign);
const LWU: Access = Access::Load(MemWidth::B4, SignExtend::Zero);
const LD: Access = Access::Load(MemWidth::B8, SignExtend::Zero);
const SB: Access = Access::Store(MemWidth::B1);
const SH: Access = Access::Store(MemWidth::B2);
const SW: Access = Access::Store(MemWidth::B4);
const SD: Access = Access::Store(MemWidth::B8);

/// How an instruction forms its address.
#[derive(Clone, Copy)]
enum Mode {
    /// `rs1 + imm`
    Offset,
    /// `rs1`, which is then incremented by `sext(imm5) << imm2`.
    PostIncrement,
    /// `rs1` after the increment.
    PreIncrement,
    /// `rs1 + (rs2 << imm2)`, or `rs1 + (rs2[31:0] << imm2)` for the
    /// instructions of [`has_word_index`].
    Indexed,
    /// `rd` and `rs2` at consecutive addresses from `rs1 + imm`.
    Pair,
}

fn memory_access(op: RvOp) -> Option<(Access, Mode)> {
    use Mode::*;
    Some(match op {
        RvOp::NdsLbgp => (LB, Offset),
        RvOp::NdsLbugp => (LBU, Offset),
        RvOp::NdsLhgp => (LH, Offset),
        RvOp::NdsLhugp => (LHU, Offset),
        RvOp::NdsLwgp => (LW, Offset),
        RvOp::NdsLwugp => (LWU, Offset),
        RvOp::NdsLdgp => (LD, Offset),
        RvOp::NdsSbgp => (SB, Offset),
        RvOp::NdsShgp => (SH, Offset),
        RvOp::NdsSwgp => (SW, Offset),
        RvOp::NdsSdgp => (SD, Offset),

        RvOp::ThLbia => (LB, PostIncrement),
        RvOp::ThLbib => (LB, PreIncrement),
        RvOp::ThLbuia => (LBU, PostIncrement),
        RvOp::ThLbuib => (LBU, PreIncrement),
        RvOp::ThLhia => (LH, PostIncrement),
        RvOp::ThLhib => (LH, PreIncrement),
        RvOp::ThLhuia => (LHU, PostIncrement),
        RvOp::ThLhuib => (LHU, PreIncrement),
        RvOp::ThLwia => (LW, PostIncrement),
        RvOp::ThLwib => (LW, PreIncrement),
        RvOp::ThLwuia => (LWU, PostIncrement),
        RvOp::ThLwuib => (LWU, PreIncrement),
        RvOp::ThLdia => (LD, PostIncrement),
        RvOp::ThLdib => (LD, PreIncrement),
        RvOp::ThSbia => (SB, PostIncrement),
        RvOp::ThSbib => (SB, PreIncrement),
        RvOp::ThShia => (SH, PostIncrement),
        RvOp::ThShib => (SH, PreIncrement),
        RvOp::ThSwia => (SW, PostIncrement),
        RvOp::ThSwib => (SW, PreIncrement),
        RvOp::ThSdia => (SD, PostIncrement),
        RvOp::ThSdib => (SD, PreIncrement),

        RvOp::ThLrb | RvOp::ThLurb => (LB, Indexed),
        RvOp::ThLrbu | RvOp::ThLurbu => (LBU, Indexed),
        RvOp::ThLrh | RvOp::ThLurh => (LH, Indexed),
        RvOp::ThLrhu | RvOp::ThLurhu => (LHU, Indexed),
        RvOp::ThLrw | RvOp::ThLurw => (LW, Indexed),
        RvOp::ThLrwu | RvOp::ThLurwu => (LWU, Indexed),
        RvOp::ThLrd | RvOp::ThLurd => (LD, Indexed),
        RvOp::ThSrb | RvOp::ThSurb => (SB, Indexed),
        RvOp::ThSrh | RvOp::ThSurh => (SH, Indexed),
        RvOp::ThSrw | RvOp::ThSurw => (SW, Indexed),
        RvOp::ThSrd | RvOp::ThSurd => (SD, Indexed),
        RvOp::ThFlrw | RvOp::ThFlurw => (Access::FloatLoad(MemWidth::B4), Indexed),
        RvOp::ThFlrd | RvOp::ThFlurd => (Access::FloatLoad(MemWidth::B8), Indexed),
        RvOp::ThFsrw | RvOp::ThFsurw => (Access::FloatStore(MemWidth::B4), Indexed),
        RvOp::ThFsrd | RvOp::ThFsurd => (Access::FloatStore(MemWidth::B8), Indexed),

        RvOp::ThLdd => (LD, Pair),
        RvOp::ThLwd => (LW, Pair),
        RvOp::ThLwud => (LWU, Pair),
        RvOp::ThSdd => (SD, Pair),
        RvOp::ThSwd => (SW, Pair),
        _ => return None,
    })
}

/// Whether an indexed access takes the low 32 bits of `rs2` as an unsigned
/// index.
fn has_word_index(op: RvOp) -> bool {
    matches!(
        op,
        RvOp::ThLurb
            | RvOp::ThLurbu
            | RvOp::ThLurh
            | RvOp::ThLurhu
            | RvOp::ThLurw
            | RvOp::ThLurwu
            | RvOp::ThLurd
            | RvOp::ThSurb
            | RvOp::ThSurh
            | RvOp::ThSurw
            | RvOp::ThSurd
            | RvOp::ThFlurw
            | RvOp::ThFlurd
            | RvOp::ThFsurw
            | RvOp::ThFsurd
    )
}

/// Cache maintenance without an effect on the state the emulator models.
fn is_cache_hint(op: RvOp) -> bool {
    matches!(
        op,
        RvOp::ThDcacheCall
            | RvOp::ThDcacheCiall
            | RvOp::ThDcacheIall
            | RvOp::ThDcacheCpa
            | RvOp::ThDcacheCipa
            | RvOp::ThDcacheIpa
            | RvOp::ThDcacheCva
            | RvOp::ThDcacheCiva
            | RvOp::ThDcacheIva
            | RvOp::ThDcacheCsw
            | RvOp::ThDcacheCisw
            | RvOp::ThDcacheIsw
            | RvOp::ThDcacheCpal1
            | RvOp::ThDcacheCval1
            | RvOp::ThL2cacheCall
            | RvOp::ThL2cacheCiall
            | RvOp::ThL2cacheIall
            | RvOp::ThIpush
            | RvOp::ThIpop
    )
}

fn x(n: u8) -> VReg {
    match n {
        0 => VReg::Imm(0),
        n => VReg::Arch(ArchReg::RiscV(RiscVReg::X(n))),
    }
}

fn f(n: u8) -> VReg {
    VReg::Arch(ArchReg::RiscV(RiscVReg::F(n)))
}

/// Operations of one instruction. Methods work at XLEN unless they name a
/// width.
struct Sequence<'a> {
    ctx: &'a mut LiftContext,
    addr: GuestAddr,
    width: OpWidth,
    ops: Vec<SmirOp>,
}

impl Sequence<'_> {
    fn push(&mut self, kind: OpKind) {
        self.ops
            .push(SmirOp::new(self.ctx.next_op_id(), self.addr, kind));
    }

    fn temporary(&mut self) -> VReg {
        self.ctx.alloc_vreg()
    }

    fn mov(&mut self, dst: VReg, src: impl Into<SrcOperand>) {
        let width = self.width;
        self.push(OpKind::Mov {
            dst,
            src: src.into(),
            width,
        });
    }

    fn add(&mut self, dst: VReg, src1: VReg, src2: impl Into<SrcOperand>, width: OpWidth) {
        self.push(OpKind::Add {
            dst,
            src1,
            src2: src2.into(),
            width,
            flags: FlagUpdate::None,
        });
    }

    fn sub(&mut self, dst: VReg, src1: VReg, src2: impl Into<SrcOperand>, width: OpWidth) {
        self.push(OpKind::Sub {
            dst,
            src1,
            src2: src2.into(),
            width,
            flags: FlagUpdate::None,
        });
    }

    fn and(&mut self, dst: VReg, src1: VReg, src2: impl Into<SrcOperand>) {
        let width = self.width;
        self.push(OpKind::And {
            dst,
            src1,
            src2: src2.into(),
            width,
            flags: FlagUpdate::None,
        });
    }

    fn and_not(&mut self, dst: VReg, src1: VReg, src2: impl Into<SrcOperand>) {
        let width = self.width;
        self.push(OpKind::AndNot {
            dst,
            src1,
            src2: src2.into(),
            width,
            flags: FlagUpdate::None,
        });
    }

    fn or(&mut self, dst: VReg, src1: VReg, src2: impl Into<SrcOperand>, width: OpWidth) {
        self.push(OpKind::Or {
            dst,
            src1,
            src2: src2.into(),
            width,
            flags: FlagUpdate::None,
        });
    }

    fn xor(&mut self, dst: VReg, src1: VReg, src2: impl Into<SrcOperand>) {
        let width = self.width;
        self.push(OpKind::Xor {
            dst,
            src1,
            src2: src2.into(),
            width,
            flags: FlagUpdate::None,
        });
    }

    fn not(&mut self, dst: VReg, src: VReg) {
        let width = self.width;
        self.push(OpKind::Not { dst, src, width });
    }

    fn shl(&mut self, dst: VReg, src: VReg, amount: impl Into<SrcOperand>, width: OpWidth) {
        self.push(OpKind::Shl {
            dst,
            src,
            amount: amount.into(),
            width,
            flags: FlagUpdate::None,
        });
    }

    fn shr(&mut self, dst: VReg, src: VReg, amount: impl Into<SrcOperand>, width: OpWidth) {
        self.push(OpKind::Shr {
            dst,
            src,
            amount: amount.into(),
            width,
            flags: FlagUpdate::None,
        });
    }

    fn sar(&mut self, dst: VReg, src: VReg, amount: i64) {
        let width = self.width;
        self.push(OpKind::Sar {
            dst,
            src,
            amount: SrcOperand::Imm(amount),
            width,
            flags: FlagUpdate::None,
        });
    }

    fn ror(&mut self, dst: VReg, src: VReg, amount: i64, width: OpWidth) {
        self.push(OpKind::Ror {
            dst,
            src,
            amount: SrcOperand::Imm(amount),
            width,
            flags: FlagUpdate::None,
        });
    }

    /// The low half of a product.
    fn mul(&mut self, dst: VReg, src1: VReg, src2: VReg, width: OpWidth) {
        self.push(OpKind::MulU {
            dst_lo: dst,
            dst_hi: None,
            src1,
            src2: SrcOperand::Reg(src2),
            width,
            flags: FlagUpdate::None,
        });
    }

    fn clz(&mut self, dst: VReg, src: VReg) {
        let width = self.width;
        self.push(OpKind::Clz { dst, src, width });
    }

    fn bswap(&mut self, dst: VReg, src: VReg, width: OpWidth) {
        self.push(OpKind::Bswap { dst, src, width });
    }

    fn sign_extend(&mut self, dst: VReg, src: VReg, from_width: OpWidth) {
        let to_width = self.width;
        self.push(OpKind::SignExtend {
            dst,
            src,
            from_width,
            to_width,
        });
    }

    /// `dst` is the sign-extended low 32 bits of `src`.
    fn word(&mut self, dst: VReg, src: VReg) {
        if self.width == OpWidth::W64 {
            self.sign_extend(dst, src, OpWidth::W32);
        } else {
            self.mov(dst, src);
        }
    }

    /// `dst = if a cond b { value } else { other }`
    fn select(
        &mut self,
        dst: VReg,
        (a, cond, b): (VReg, Condition, i64),
        value: VReg,
        other: VReg,
    ) {
        let holds = self.compare(a, cond, b);
        let width = self.width;
        self.push(OpKind::Select {
            dst,
            cond: holds,
            src_true: value,
            src_false: other,
            width,
        });
    }

    fn compare(&mut self, a: VReg, cond: Condition, b: i64) -> VReg {
        let width = self.width;
        self.push(OpKind::Cmp {
            src1: a,
            src2: SrcOperand::Imm(b),
            width,
        });
        let holds = self.temporary();
        self.push(OpKind::SetCC {
            dst: holds,
            cond,
            width: OpWidth::W8,
        });
        holds
    }

    /// `byte` in every byte of a register.
    fn splat(&self, byte: u8) -> i64 {
        let all = u64::from(byte) * 0x0101_0101_0101_0101;
        (all & self.width.mask()) as i64
    }

    /// Bits `lsb..=msb` of `src`, extended.
    fn extract(&mut self, dst: VReg, src: VReg, msb: u32, lsb: u32, signed: bool) {
        let bits = self.width.bits();
        if msb < lsb || lsb >= bits {
            return self.mov(dst, 0);
        }
        let left = (bits - 1).saturating_sub(msb);
        let mut value = src;
        if left != 0 {
            value = self.temporary();
            let width = self.width;
            self.shl(value, src, i64::from(left), width);
        }
        let right = i64::from(left + lsb);
        if signed {
            self.sar(dst, value, right);
        } else {
            let width = self.width;
            self.shr(dst, value, right, width);
        }
    }

    /// A value whose lowest set bit is in the first zero byte of `src`. Bytes
    /// after that one can have bits set as well.
    fn first_zero_byte(&mut self, src: VReg) -> VReg {
        let (borrowed, candidates, zeros) = (self.temporary(), self.temporary(), self.temporary());
        let (ones, tops) = (self.splat(0x01), self.splat(0x80));
        let width = self.width;
        self.sub(borrowed, src, ones, width);
        self.and_not(candidates, borrowed, src);
        self.and(zeros, candidates, tops);
        zeros
    }

    /// Index of the byte that holds the lowest set bit, or the number of bytes
    /// in a register when `src` is zero.
    fn lowest_byte(&mut self, dst: VReg, src: VReg) {
        let bit = self.temporary();
        let width = self.width;
        self.push(OpKind::Ctz {
            dst: bit,
            src,
            width,
        });
        self.shr(dst, bit, 3, width);
    }

    /// Exchange the groups of `bits` bits selected by `low` with the groups
    /// above them.
    fn swap_groups(&mut self, dst: VReg, src: VReg, bits: i64, low: i64) {
        let (down, up, raised, lowered) = (
            self.temporary(),
            self.temporary(),
            self.temporary(),
            self.temporary(),
        );
        let width = self.width;
        self.and(up, src, low);
        self.shl(raised, up, bits, width);
        self.shr(down, src, bits, width);
        self.and(lowered, down, low);
        self.or(dst, raised, lowered, width);
    }

    /// Generalized bit reversal by a constant.
    fn reverse_constant(&mut self, dst: VReg, src: VReg, control: i64) {
        let mut value = src;
        for (bits, low) in REVERSAL_STAGES {
            if control & bits != 0 {
                let next = self.temporary();
                self.swap_groups(next, value, bits, low);
                value = next;
            }
        }
        self.mov(dst, value);
    }

    /// Generalized bit reversal by a register. A stage whose control bit is 0
    /// shifts by 0, so its difference is 0.
    fn reverse_variable(&mut self, dst: VReg, src: VReg, control: VReg) {
        let width = self.width;
        let mut value = src;
        for (bits, low) in REVERSAL_STAGES {
            let amount = self.temporary();
            self.and(amount, control, bits);
            let (down, mixed, difference) = (self.temporary(), self.temporary(), self.temporary());
            self.shr(down, value, amount, width);
            self.xor(mixed, down, value);
            self.and(difference, mixed, low);
            let (up, partly, next) = (self.temporary(), self.temporary(), self.temporary());
            self.shl(up, difference, amount, width);
            self.xor(partly, value, difference);
            self.xor(next, partly, up);
            value = next;
        }
        self.mov(dst, value);
    }

    /// `rs1 + (rs2 << amount)`
    fn shifted_sum(&mut self, dst: VReg, base: VReg, index: VReg, amount: i64) {
        let width = self.width;
        if amount == 0 {
            return self.add(dst, base, index, width);
        }
        let scaled = self.temporary();
        self.shl(scaled, index, amount, width);
        self.add(dst, base, scaled, width);
    }

    /// Multiply 16- or 32-bit halves and add to or subtract from the low word
    /// of the accumulator.
    fn accumulate_word(&mut self, dst: VReg, a: VReg, b: VReg, subtract: bool) {
        let (product, sum) = (self.temporary(), self.temporary());
        self.mul(product, a, b, OpWidth::W32);
        if subtract {
            self.sub(sum, dst, product, OpWidth::W32);
        } else {
            self.add(sum, dst, product, OpWidth::W32);
        }
        self.word(dst, sum);
    }

    /// Integer instructions without memory access. Returns false for others.
    /// The last operation writes `rd`, which can be a source as well.
    fn integer(&mut self, d: &RvInsn) -> bool {
        let (dst, a, b) = (x(d.rd), x(d.rs1), x(d.rs2));
        let width = self.width;
        let bits = i64::from(width.bits());
        let (field_msb, field_lsb) = (u32::from(d.rs2), d.imm as u32);
        match d.op {
            RvOp::ThAddsl => self.shifted_sum(dst, a, b, d.imm),
            RvOp::ThSrri => self.ror(dst, a, d.imm & (bits - 1), width),
            RvOp::ThSrriw => {
                let rotated = self.temporary();
                self.ror(rotated, a, d.imm & 31, OpWidth::W32);
                self.word(dst, rotated);
            }
            RvOp::ThExt | RvOp::NdsBfos => self.extract(dst, a, field_msb, field_lsb, true),
            RvOp::ThExtu | RvOp::NdsBfoz => self.extract(dst, a, field_msb, field_lsb, false),
            RvOp::ThFf0 => {
                let inverted = self.temporary();
                self.not(inverted, a);
                self.clz(dst, inverted);
            }
            RvOp::ThFf1 | RvOp::Clz => self.clz(dst, a),
            RvOp::ThRev => self.bswap(dst, a, width),
            RvOp::ThRevw => {
                let reversed = self.temporary();
                self.bswap(reversed, a, OpWidth::W32);
                self.word(dst, reversed);
            }
            RvOp::ThTstNbz => {
                // Adding 0x7f to the low 7 bits carries into bit 7 unless they
                // are zero.
                let (low, tops) = (self.splat(0x7f), self.splat(0x80));
                let (masked, carried, set, zero) = (
                    self.temporary(),
                    self.temporary(),
                    self.temporary(),
                    self.temporary(),
                );
                self.and(masked, a, low);
                self.add(carried, masked, low, width);
                self.or(set, carried, a, width);
                let inverted = self.temporary();
                self.not(inverted, set);
                self.and(zero, inverted, tops);
                let (ones, filled) = (self.temporary(), self.temporary());
                self.shr(ones, zero, 7, width);
                self.sub(filled, zero, ones, width);
                self.or(dst, filled, zero, width);
            }
            RvOp::ThTst if d.imm >= bits => self.mov(dst, 0),
            RvOp::ThTst => {
                let shifted = self.temporary();
                self.shr(shifted, a, d.imm, width);
                self.and(dst, shifted, 1);
            }
            RvOp::ThAndn => self.and_not(dst, a, b),
            RvOp::ThOrn => {
                let inverted = self.temporary();
                self.not(inverted, b);
                self.or(dst, a, inverted, width);
            }
            RvOp::ThXorn => {
                let differing = self.temporary();
                self.xor(differing, a, b);
                self.not(dst, differing);
            }
            RvOp::ThPackl => self.pack(dst, a, b, bits / 2),
            RvOp::ThPackh => self.pack(dst, a, b, 8),
            RvOp::ThPackhl => {
                let upper = self.temporary();
                self.shr(upper, a, bits / 2, width);
                self.pack(dst, upper, b, bits / 4);
            }
            RvOp::NdsAddigp => self.add(dst, a, d.imm, width),
            RvOp::NdsLeaH => self.shifted_sum(dst, a, b, 1),
            RvOp::NdsLeaW => self.shifted_sum(dst, a, b, 2),
            RvOp::NdsLeaD => self.shifted_sum(dst, a, b, 3),
            RvOp::NdsLeaBZe | RvOp::NdsLeaHZe | RvOp::NdsLeaWZe | RvOp::NdsLeaDZe => {
                let index = self.temporary();
                self.push(OpKind::ZeroExtend {
                    dst: index,
                    src: b,
                    from_width: OpWidth::W32,
                    to_width: width,
                });
                let amount = match d.op {
                    RvOp::NdsLeaBZe => 0,
                    RvOp::NdsLeaHZe => 1,
                    RvOp::NdsLeaWZe => 2,
                    _ => 3,
                };
                self.shifted_sum(dst, a, index, amount);
            }
            RvOp::NdsFfb => {
                let (byte, repeated, differing) =
                    (self.temporary(), self.temporary(), self.temporary());
                self.and(byte, b, 0xff);
                let ones = VReg::Imm(self.splat(0x01));
                self.mul(repeated, byte, ones, width);
                self.xor(differing, a, repeated);
                let zeros = self.first_zero_byte(differing);
                self.lowest_byte(dst, zeros);
            }
            RvOp::NdsFfmism => {
                let differing = self.temporary();
                self.xor(differing, a, b);
                self.lowest_byte(dst, differing);
            }
            RvOp::NdsFfzmism => {
                // Equal bytes are zero in both operands or in neither.
                let (differing, found) = (self.temporary(), self.temporary());
                self.xor(differing, a, b);
                let zeros = self.first_zero_byte(a);
                self.or(found, differing, zeros, width);
                self.lowest_byte(dst, found);
            }
            RvOp::NdsFlmism => {
                let (differing, leading, bytes, index) = (
                    self.temporary(),
                    self.temporary(),
                    self.temporary(),
                    self.temporary(),
                );
                self.xor(differing, a, b);
                self.clz(leading, differing);
                self.shr(bytes, leading, 3, width);
                self.sub(index, VReg::Imm(bits / 8 - 1), bytes, width);
                let none = VReg::Imm(bits / 8);
                self.select(dst, (differing, Condition::Eq, 0), none, index);
            }
            RvOp::H3Bextm | RvOp::H3Bextmi => {
                let shifted = self.temporary();
                if d.op == RvOp::H3Bextmi {
                    self.shr(shifted, a, i64::from(d.rs2), width);
                } else {
                    let amount = self.temporary();
                    self.and(amount, b, 31);
                    self.shr(shifted, a, amount, width);
                }
                self.and(dst, shifted, (1 << (d.imm & 0xf)) - 1);
            }
            RvOp::Grev => self.reverse_variable(dst, a, b),
            RvOp::Grevi => self.reverse_constant(dst, a, d.imm & 31),
            RvOp::Bitci => self.and_not(dst, a, 1 << (d.imm & 31)),
            RvOp::Bitsi => self.or(dst, a, 1 << (d.imm & 31), width),
            RvOp::Bitc | RvOp::Bits => {
                let (amount, bit) = (self.temporary(), self.temporary());
                self.and(amount, b, 31);
                self.shl(bit, VReg::Imm(1), amount, width);
                if d.op == RvOp::Bitc {
                    self.and_not(dst, a, bit);
                } else {
                    self.or(dst, a, bit, width);
                }
            }
            RvOp::Pcnt => self.push(OpKind::Popcnt {
                dst,
                src: a,
                width: OpWidth::W32,
            }),
            RvOp::Fls => {
                let leading = self.temporary();
                self.clz(leading, a);
                self.sub(dst, VReg::Imm(bits), leading, width);
            }
            RvOp::ThMveqz => self.select(dst, (b, Condition::Eq, 0), a, dst),
            RvOp::ThMvnez => self.select(dst, (b, Condition::Ne, 0), a, dst),
            RvOp::ThMula | RvOp::ThMuls => {
                let product = self.temporary();
                self.mul(product, a, b, width);
                if d.op == RvOp::ThMula {
                    self.add(dst, dst, product, width);
                } else {
                    self.sub(dst, dst, product, width);
                }
            }
            RvOp::ThMulaw => self.accumulate_word(dst, a, b, false),
            RvOp::ThMulsw => self.accumulate_word(dst, a, b, true),
            RvOp::ThMulah | RvOp::ThMulsh => {
                let halves = (self.temporary(), self.temporary());
                self.sign_extend(halves.0, a, OpWidth::W16);
                self.sign_extend(halves.1, b, OpWidth::W16);
                self.accumulate_word(dst, halves.0, halves.1, d.op == RvOp::ThMulsh);
            }
            _ => return false,
        }
        true
    }

    /// The low `bits` bits of `high` above those of `low`.
    fn pack(&mut self, dst: VReg, low: VReg, high: VReg, bits: i64) {
        let mask = (1i64 << bits) - 1;
        let (lower, upper, raised) = (self.temporary(), self.temporary(), self.temporary());
        let width = self.width;
        self.and(lower, low, mask);
        self.and(upper, high, mask);
        self.shl(raised, upper, bits, width);
        self.or(dst, raised, lower, width);
    }

    /// Moves between the upper half of a floating-point register and an
    /// integer register. Returns false for other instructions.
    fn float_move(&mut self, d: &RvInsn) -> bool {
        match d.op {
            RvOp::ThFmvXHw => {
                if d.rd != 0 {
                    self.shr(x(d.rd), f(d.rs1), 32, OpWidth::W64);
                }
            }
            RvOp::ThFmvHwX => {
                let (low, high) = (self.temporary(), self.temporary());
                self.push(OpKind::ZeroExtend {
                    dst: low,
                    src: f(d.rd),
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                });
                self.shl(high, x(d.rs1), 32, OpWidth::W64);
                self.or(f(d.rd), low, high, OpWidth::W64);
            }
            _ => return false,
        }
        true
    }

    fn load(&mut self, dst: VReg, addr: Address, width: MemWidth, sign: SignExtend) {
        self.push(OpKind::Load {
            dst,
            addr,
            width,
            sign,
        });
    }

    /// Access register `n` at `addr`.
    fn access(&mut self, access: Access, n: u8, addr: Address) {
        match access {
            Access::Load(MemWidth::B8, sign) if self.width == OpWidth::W32 => {
                // Only the low word of the doubleword fits the register.
                let value = self.temporary();
                self.load(value, addr, MemWidth::B8, sign);
                if n != 0 {
                    self.mov(x(n), value);
                }
            }
            Access::Load(width, sign) => {
                // `x0` suppresses the register write but not the access.
                let dst = if n == 0 { self.temporary() } else { x(n) };
                self.load(dst, addr, width, sign);
            }
            Access::Store(width) => self.push(OpKind::Store {
                src: x(n),
                addr,
                width,
            }),
            Access::FloatLoad(MemWidth::B4) => {
                let value = self.temporary();
                self.load(value, addr, MemWidth::B4, SignExtend::Zero);
                self.or(f(n), value, BOX_SINGLE, OpWidth::W64);
            }
            Access::FloatLoad(width) => self.load(f(n), addr, width, SignExtend::Zero),
            Access::FloatStore(width) => self.push(OpKind::Store {
                src: f(n),
                addr,
                width,
            }),
        }
    }

    fn memory(&mut self, d: &RvInsn, access: Access, mode: Mode) {
        let base = x(d.rs1);
        let width = self.width;
        // The base changes only after the access, so a fault leaves the
        // instruction restartable.
        match mode {
            Mode::Offset => {
                let register = match access {
                    Access::Store(_) => d.rs2,
                    _ => d.rd,
                };
                self.access(access, register, offset(base, d.imm));
            }
            Mode::PostIncrement => {
                self.access(access, d.rd, Address::Direct(base));
                if d.rs1 != 0 {
                    self.add(base, base, increment(d), width);
                }
            }
            Mode::PreIncrement => {
                let updated = self.temporary();
                self.add(updated, base, increment(d), width);
                match access {
                    Access::Store(width) if d.rd == d.rs1 && d.rd != 0 => {
                        self.push(OpKind::Store {
                            src: updated,
                            addr: Address::Direct(updated),
                            width,
                        });
                    }
                    _ => self.access(access, d.rd, Address::Direct(updated)),
                }
                if d.rs1 != 0 {
                    self.mov(base, updated);
                }
            }
            Mode::Indexed => {
                let sum = self.temporary();
                let mut index = x(d.rs2);
                if has_word_index(d.op) && width == OpWidth::W64 {
                    index = self.temporary();
                    self.push(OpKind::ZeroExtend {
                        dst: index,
                        src: x(d.rs2),
                        from_width: OpWidth::W32,
                        to_width: OpWidth::W64,
                    });
                }
                self.shifted_sum(sum, base, index, d.imm);
                self.access(access, d.rd, Address::Direct(sum));
            }
            Mode::Pair => self.pair(d, access),
        }
    }

    fn pair(&mut self, d: &RvInsn, access: Access) {
        let base = x(d.rs1);
        match access {
            Access::Load(width, sign) => {
                // Both accesses precede the register writes: a fault of the
                // second one repeats the instruction, which needs the base.
                let values = [self.temporary(), self.temporary()];
                for (index, value) in values.into_iter().enumerate() {
                    let displacement = d.imm + index as i64 * i64::from(width.bytes());
                    self.load(value, offset(base, displacement), width, sign);
                }
                for (n, value) in [d.rd, d.rs2].into_iter().zip(values) {
                    if n != 0 {
                        self.mov(x(n), value);
                    }
                }
            }
            Access::Store(width) => {
                let size = i64::from(width.bytes());
                self.access(access, d.rd, offset(base, d.imm));
                self.access(access, d.rs2, offset(base, d.imm + size));
            }
            Access::FloatLoad(_) | Access::FloatStore(_) => {}
        }
    }
}

/// Stages of a 32-bit reversal: group size and the lower group of each pair.
const REVERSAL_STAGES: [(i64, i64); 5] = [
    (1, 0x5555_5555),
    (2, 0x3333_3333),
    (4, 0x0f0f_0f0f),
    (8, 0x00ff_00ff),
    (16, 0x0000_ffff),
];

fn offset(base: VReg, offset: i64) -> Address {
    Address::BaseOffset {
        base,
        offset,
        disp_size: DispSize::Auto,
    }
}

/// Signed 5-bit immediate of the T-Head increments, scaled.
fn increment(d: &RvInsn) -> i64 {
    let immediate = i64::from(((d.rs2 << 3) as i8) >> 3);
    immediate << (d.imm & 3)
}

impl RiscVLifter {
    /// Instructions of the custom-0, custom-1 and custom-2 opcodes.
    pub(super) fn lift_vendor(
        &mut self,
        insn: u32,
        addr: GuestAddr,
        ctx: &mut LiftContext,
    ) -> Result<(Vec<SmirOp>, ControlFlow), LiftError> {
        let isa = RvIsa {
            xsoteria: self.extensions.xsoteria,
            xandes: self.extensions.xandes,
            xthead: self.extensions.xthead,
            xhazard3: self.extensions.xhazard3,
            ..self.decoder_isa()
        };
        let d = rv_decode(insn, self.rv_xlen(), &isa);
        if d.is_illegal() {
            return Err(LiftError::InvalidEncoding {
                addr,
                bytes: insn.to_le_bytes().to_vec(),
            });
        }
        if matches!(
            d.op,
            RvOp::ThVmaqa | RvOp::ThVmaqau | RvOp::ThVmaqasu | RvOp::ThVmaqaus
        ) {
            return self.emit_rv_vector(insn, &d, addr, ctx);
        }

        let mut sequence = Sequence {
            width: self.op_width(),
            ctx,
            addr,
            ops: Vec::new(),
        };
        let mut control_flow = ControlFlow::NextInsn;
        if let Some((access, mode)) = memory_access(d.op) {
            sequence.memory(&d, access, mode);
        } else if matches!(d.op, RvOp::ThSync | RvOp::ThSyncS) {
            sequence.push(OpKind::Fence {
                kind: FenceKind::Full,
            });
        } else if matches!(
            d.op,
            RvOp::NdsBbc | RvOp::NdsBbs | RvOp::NdsBeqc | RvOp::NdsBnec
        ) {
            control_flow = self.lift_andes_branch(&d, &mut sequence)?;
        } else if !is_cache_hint(d.op) && !sequence.float_move(&d) {
            let known = if d.rd == 0 {
                // Only the result is dropped; the operation must be known.
                let discarded = sequence.ops.len();
                let known = sequence.integer(&d);
                sequence.ops.truncate(discarded);
                known
            } else {
                sequence.integer(&d)
            };
            if !known {
                return Err(LiftError::Unsupported {
                    addr,
                    mnemonic: format!("{:?}", d.op),
                });
            }
        }
        Ok((sequence.ops, control_flow))
    }

    /// Branches on one bit or on equality with a constant.
    fn lift_andes_branch(
        &self,
        d: &RvInsn,
        sequence: &mut Sequence<'_>,
    ) -> Result<ControlFlow, LiftError> {
        let addr = sequence.addr;
        let taken = addr.wrapping_add(d.imm as u64);
        // As for the base branches, a misaligned target traps only when taken.
        if !self.extensions.c && taken & 0x3 != 0 {
            return Err(LiftError::Unsupported {
                addr,
                mnemonic: "branch with misaligned IALIGN=32 target".to_string(),
            });
        }
        let source = x(d.rs1);
        let (value, constant) = match d.op {
            RvOp::NdsBeqc | RvOp::NdsBnec => (source, i64::from(d.rs2)),
            _ => {
                let bit = sequence.temporary();
                sequence.and(bit, source, 1i64 << (d.rs2 & 63));
                (bit, 0)
            }
        };
        let equal = matches!(d.op, RvOp::NdsBeqc | RvOp::NdsBbc);
        let cond = sequence.compare(
            value,
            if equal { Condition::Eq } else { Condition::Ne },
            constant,
        );
        Ok(ControlFlow::CondBranchReg {
            cond,
            taken,
            not_taken: addr + 4,
        })
    }
}
