//! Symbolic execution of the operations of one instruction.
//!
//! [`Builder`] keeps the current value of every guest and virtual register as a
//! description of its bytes or bits. This file has the state, the scalar
//! operations, the moves between registers and lanes, and the memory accesses.
//! The other files of this directory add the operations that compute with whole
//! vectors.

mod compress;
mod convert;
mod crypto;
mod estimate;
mod extension;
mod fixup;
mod four;
mod fp;
mod gather;
mod integer;
mod intersect;
mod mask;
mod memory;
mod polynomial;
mod shift;
mod shuffle;
mod sm;
mod special;
mod sse4;
mod strings;
mod three_d_now;
mod x87;

use std::collections::BTreeMap;

use crate::abi::aarch64::x86_guest::X86A64ExtState;
use crate::ir::flags::{FlagSet, FlagUpdate};
use crate::ir::ops::{OpKind, SmirOp, X86OpHint};
use crate::ir::types::{
    ArchReg, Condition, OpWidth, ShiftOp, SignExtend, SrcOperand, VReg, X86Reg,
};

use super::emit::{Failure, FpFlags, Home, Program, zmm_offset};
use super::encoding::needs_fp16;
use super::graph::{
    Bit, Bits, Byte, File, Graph, Id, Inline, NoInline, Op, Piece, Vector, X_ADD, X_AND, X_BIC,
    X_EOR, X_ORR, X_SUB, ZERO_BITS, ZERO_PIECE, constant_bits, constant_value,
};
use super::{AF_HOME, HostFeatures, PF_HOME, Pin, Settings, ZeroParts};
use compress::PackedAccess;
use gather::SeparateElements;
use intersect::PairIntersection;
use memory::{AlignmentCheck, ElementLoads, MaskedLoads};
use sse4::WordMinimum;

/// Storage of a scalar register.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum ScalarKey {
    /// RAX..R31.
    Gpr(u8),
    K(u8),
    Virtual(u32),
}

/// Storage of a vector register.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum VectorKey {
    /// XMMn to ZMMn.
    Zmm(u8),
    Mm(u8),
    Virtual(u32),
}

/// Positions of CF, PF, AF, ZF, SF and OF in RFLAGS.
const FLAG_POSITIONS: [usize; 6] = [0, 2, 4, 6, 7, 11];

/// Value of the guest flags.
#[derive(Clone, Copy)]
enum Flags {
    /// Not changed by the instruction.
    Guest,
    /// CF, PF, AF, ZF, SF and OF.
    Known([Bit; 6]),
    /// Result of a floating-point comparison.
    Fp(FpFlags),
    /// Result of a subtraction whose flags no operation has asked for yet.
    Compare { left: Bits, right: Bits },
}

/// The state of the symbolic execution.
pub(super) struct Builder {
    features: HostFeatures,
    exact_fp: bool,
    mode32: bool,
    x87_enabled: bool,
    live_flags: FlagSet,
    p: Program,
    scalars: BTreeMap<ScalarKey, Bits>,
    vectors: BTreeMap<VectorKey, Vector>,
    flags: Flags,
    /// New x87 tag word.
    tags: Option<u16>,
    /// The last check of the alignment of an operand.
    alignment: Option<AlignmentCheck>,
    /// The translation for the memory operand, if there is one.
    pub(super) pin: Option<Pin>,
    elements: ElementLoads,
    masked: MaskedLoads,
    separate: SeparateElements,
}

fn scalar_key(reg: VReg) -> Option<ScalarKey> {
    match reg {
        VReg::Virtual(id) => Some(ScalarKey::Virtual(id.0)),
        VReg::Arch(ArchReg::X86(X86Reg::K(n))) if n < 8 => Some(ScalarKey::K(n)),
        VReg::Arch(ArchReg::X86(reg)) => reg.gpr_index().map(ScalarKey::Gpr),
        _ => None,
    }
}

fn vector_key(reg: VReg) -> Option<VectorKey> {
    match reg {
        VReg::Virtual(id) => Some(VectorKey::Virtual(id.0)),
        VReg::Arch(ArchReg::X86(X86Reg::Xmm(n) | X86Reg::Ymm(n) | X86Reg::Zmm(n))) if n < 32 => {
            Some(VectorKey::Zmm(n))
        }
        VReg::Arch(ArchReg::X86(X86Reg::Mm(n))) if n < 8 => Some(VectorKey::Mm(n)),
        _ => None,
    }
}

fn is_xmm(reg: VReg) -> bool {
    matches!(reg, VReg::Arch(ArchReg::X86(X86Reg::Xmm(_))))
}

/// Whether the hint marks a legacy SSE operation, which keeps bits 511:128 of
/// its destination.
fn is_legacy(hint: &Option<X86OpHint>) -> bool {
    matches!(hint, Some(X86OpHint::SseOp { .. }))
}

/// Number of pieces that `bytes` bytes occupy.
fn pieces(bytes: u32) -> usize {
    bytes.div_ceil(16) as usize
}

impl Builder {
    /// Later code reads `live_flags`, and the parts in `zero` are zero in front
    /// of the instruction.
    pub(super) fn new(settings: Settings, live_flags: FlagSet, zero: ZeroParts) -> Self {
        let mut p = Program {
            zero,
            ..Program::default()
        };
        p.graph.merges_lanes = settings.features.afp;
        Self {
            features: settings.features,
            exact_fp: settings.exact_fp,
            mode32: settings.mode32,
            x87_enabled: settings.x87_enabled,
            live_flags,
            p,
            scalars: BTreeMap::new(),
            vectors: BTreeMap::new(),
            flags: Flags::Guest,
            tags: None,
            alignment: None,
            pin: None,
            elements: ElementLoads::default(),
            masked: MaskedLoads::default(),
            separate: SeparateElements::default(),
        }
    }

    /// Execute all operations and collect what the instruction changes.
    pub(super) fn build(mut self, ops: &[SmirOp]) -> Inline<Program> {
        self.elements.collect(ops);
        self.masked.collect(ops);
        self.separate.collect(ops);
        let packed = PackedAccess::find(ops);
        let minimum = WordMinimum::find(ops);
        let pair = PairIntersection::find(ops);
        let mut index = 0;
        while let Some(op) = ops.get(index) {
            if let Some(access) = packed.as_ref().filter(|it| it.operations.start == index) {
                self.packed_access(access)?;
                index = access.operations.end;
            } else if let Some(minimum) = minimum.as_ref().filter(|it| it.operations.start == index)
            {
                self.word_minimum(minimum)?;
                index = minimum.operations.end;
            } else if let Some(pair) = pair.as_ref().filter(|it| it.operations.start == index) {
                self.pair_intersection(pair)?;
                index = pair.operations.end;
            } else {
                self.execute(op)?;
                index += 1;
            }
        }
        self.finish_separate_elements()?;
        self.finish_masked_stores()?;
        self.finish()?;
        if self.p.x87.is_some() && !self.p.has_only_x87() {
            return Err(NoInline);
        }
        let needs_fp16 = self.p.graph.nodes.iter().any(|node| match node.op {
            Op::Insn { word, .. } | Op::FpInsn { word, .. } => needs_fp16(word),
            _ => false,
        });
        if needs_fp16 && !self.features.fp16 {
            return Err(NoInline);
        }
        Ok(self.p)
    }

    fn graph(&mut self) -> &mut Graph {
        &mut self.p.graph
    }

    // ---------------------------------------------------------------------
    // Registers
    // ---------------------------------------------------------------------

    fn read_scalar(&mut self, reg: VReg) -> Inline<Bits> {
        if let VReg::Imm(value) = reg {
            return Ok(constant_bits(value as u64));
        }
        let Some(key) = scalar_key(reg) else {
            // The low 64 bits of a vector register.
            let piece = self.read_vector(reg)?[0];
            return Ok(lane_bits(&piece, 0, 8));
        };
        if let Some(bits) = self.scalars.get(&key) {
            return Ok(*bits);
        }
        let op = match key {
            ScalarKey::Gpr(n @ 0..16) => Op::Gpr(n),
            ScalarKey::Gpr(n) => Op::ExtWord {
                offset: X86A64ExtState::EGPR_OFFSET as u16 + 8 * u16::from(n - 16),
                bytes: 8,
            },
            ScalarKey::K(n) => Op::ExtWord {
                offset: X86A64ExtState::K_OFFSET as u16 + 8 * u16::from(n),
                bytes: 8,
            },
            // The low 64 bits of a vector. A register that no operation of the
            // instruction has written is refused.
            ScalarKey::Virtual(_) => {
                let piece = self.read_vector(reg)?[0];
                return Ok(lane_bits(&piece, 0, 8));
            }
        };
        let id = self.graph().add(op, &[], File::X, 8);
        Ok(self.graph().bits(id))
    }

    /// Write the low `width` bits. A narrow write to a guest register keeps the
    /// others, any other write clears them.
    fn write_scalar(&mut self, reg: VReg, bits: &Bits, width: OpWidth) -> Inline<()> {
        let key = scalar_key(reg).ok_or(NoInline)?;
        let keeps =
            !matches!(key, ScalarKey::Virtual(_)) && matches!(width, OpWidth::W8 | OpWidth::W16);
        let rest = if keeps {
            self.read_scalar(reg)?
        } else {
            ZERO_BITS
        };
        let count = width.bits() as usize;
        let value = std::array::from_fn(|bit| if bit < count { bits[bit] } else { rest[bit] });
        self.scalars.insert(key, value);
        Ok(())
    }

    /// The register that holds a scalar.
    fn scalar_id(&mut self, reg: VReg) -> Inline<Id> {
        let bits = self.read_scalar(reg)?;
        self.graph().scalar(&bits)
    }

    fn read_operand(&mut self, operand: &SrcOperand) -> Inline<Bits> {
        match operand {
            SrcOperand::Reg(reg) => self.read_scalar(*reg),
            SrcOperand::Imm(value) | SrcOperand::Imm64(value) => Ok(constant_bits(*value as u64)),
            _ => Err(NoInline),
        }
    }

    fn read_vector(&mut self, reg: VReg) -> Inline<Vector> {
        let key = vector_key(reg).ok_or(NoInline)?;
        if let Some(vector) = self.vectors.get(&key) {
            return Ok(*vector);
        }
        self.initial_vector(key).ok_or(NoInline)
    }

    /// The value of a guest register at the start of the instruction.
    fn initial_vector(&mut self, key: VectorKey) -> Option<Vector> {
        match key {
            VectorKey::Zmm(n) => Some(std::array::from_fn(|piece| {
                if self.p.zero.contains(n, piece) {
                    return ZERO_PIECE;
                }
                let op = if n < 16 && piece == 0 {
                    Op::Xmm(n)
                } else {
                    Op::ExtVector {
                        offset: zmm_offset(n, piece as u8),
                        bytes: 16,
                    }
                };
                let id = self.graph().add(op, &[], File::V, 16);
                self.graph().piece(id)
            })),
            VectorKey::Mm(n) => {
                let op = Op::ExtVector {
                    offset: X86A64ExtState::MM_OFFSET as u16 + 8 * u16::from(n),
                    bytes: 8,
                };
                let id = self.graph().add(op, &[], File::V, 8);
                let low = self.graph().piece(id);
                Some([low, ZERO_PIECE, ZERO_PIECE, ZERO_PIECE])
            }
            VectorKey::Virtual(_) => None,
        }
    }

    /// The registers with the first `bytes` bytes of a vector.
    fn vector_ids(&mut self, reg: VReg, bytes: u32) -> Inline<Vec<Id>> {
        let vector = self.read_vector(reg)?;
        vector[..pieces(bytes)]
            .iter()
            .map(|piece| self.graph().register(piece))
            .collect()
    }

    /// Write a complete vector. With `legacy`, an XMM destination keeps bits
    /// 511:128.
    fn write_vector(&mut self, reg: VReg, value: &Vector, legacy: bool) -> Inline<()> {
        let key = vector_key(reg).ok_or(NoInline)?;
        let mut value = *value;
        if let VectorKey::Mm(_) = key {
            value[0][8..].fill(Byte::Const(0));
            value[1..].fill(ZERO_PIECE);
        } else if legacy && is_xmm(reg) {
            let old = self.read_vector(reg)?;
            value[1..].copy_from_slice(&old[1..]);
        }
        self.vectors.insert(key, value);
        Ok(())
    }

    /// Write `bytes` bytes from registers and clear the rest.
    fn write_ids(&mut self, reg: VReg, ids: &[Id], bytes: u32, legacy: bool) -> Inline<()> {
        let mut value = [ZERO_PIECE; 4];
        for (piece, id) in value.iter_mut().zip(ids) {
            *piece = self.graph().piece(*id);
        }
        if bytes < 16 {
            value[0][bytes as usize..].fill(Byte::Const(0));
        }
        self.write_vector(reg, &value, legacy)
    }

    /// Apply a computation to each piece of two vectors.
    fn map2(
        &mut self,
        op: &SmirOp,
        (dst, src1, src2): (VReg, VReg, VReg),
        bytes: u32,
        mut compute: impl FnMut(&mut Graph, Id, Id) -> Id,
    ) -> Inline<()> {
        let left = self.vector_ids(src1, bytes)?;
        let right = self.vector_ids(src2, bytes)?;
        let result: Vec<Id> = left
            .iter()
            .zip(&right)
            .map(|(left, right)| compute(self.graph(), *left, *right))
            .collect();
        self.write_ids(dst, &result, bytes, is_legacy(&op.x86_hint))
    }

    /// Apply a computation to each piece of a vector.
    fn map1(
        &mut self,
        op: &SmirOp,
        (dst, src): (VReg, VReg),
        bytes: u32,
        mut compute: impl FnMut(&mut Graph, Id) -> Id,
    ) -> Inline<()> {
        let source = self.vector_ids(src, bytes)?;
        let result: Vec<Id> = source
            .iter()
            .map(|source| compute(self.graph(), *source))
            .collect();
        self.write_ids(dst, &result, bytes, is_legacy(&op.x86_hint))
    }

    // ---------------------------------------------------------------------
    // Operations
    // ---------------------------------------------------------------------

    fn execute(&mut self, op: &SmirOp) -> Inline<()> {
        if self.scalar_op(op)?
            || self.lane_op(op)?
            || self.memory_op(op)?
            || self.shuffle_op(op)?
            || self.integer_op(op)?
            || self.shift_op(op)?
            || self.fp_op(op)?
            || self.special_op(op)?
            || self.four_step_op(op)?
            || self.three_d_now_op(op)?
            || self.extension_op(op)?
            || self.compress_op(op)?
            || self.fixup_op(op)?
            || self.string_op(op)?
            || self.sse4a_op(op)?
            || self.estimate_op(op)?
            || self.polynomial_op(op)?
            || self.convert_op(op)?
            || self.mask_op(op)?
            || self.crypto_op(op)?
            || self.sm_op(op)?
            || self.x87_op(op)?
        {
            Ok(())
        } else {
            Err(NoInline)
        }
    }

    /// Scalar operations. Like the functions for the other groups, returns
    /// whether `op` belongs to the group.
    fn scalar_op(&mut self, op: &SmirOp) -> Inline<bool> {
        let quiet = |flags: &FlagUpdate| matches!(flags, FlagUpdate::None);
        match &op.kind {
            OpKind::Mov { dst, src, width } => {
                let value = self.read_operand(src)?;
                self.write_scalar(*dst, &value, *width)?;
            }
            OpKind::And {
                dst,
                src1,
                src2,
                width,
                flags,
            } if quiet(flags) => self.bitwise(*dst, *src1, src2, *width, X_AND)?,
            OpKind::Or {
                dst,
                src1,
                src2,
                width,
                flags,
            } if quiet(flags) => self.bitwise(*dst, *src1, src2, *width, X_ORR)?,
            OpKind::Xor {
                dst,
                src1,
                src2,
                width,
                flags,
            } if quiet(flags) => self.bitwise(*dst, *src1, src2, *width, X_EOR)?,
            OpKind::AndNot {
                dst,
                src1,
                src2,
                width,
                flags,
            } if quiet(flags) => self.bitwise(*dst, *src1, src2, *width, X_BIC)?,
            OpKind::Not { dst, src, width } => {
                let ones = SrcOperand::Imm(-1);
                self.bitwise(*dst, *src, &ones, *width, X_EOR)?;
            }
            OpKind::Shl {
                dst,
                src,
                amount: SrcOperand::Imm(amount),
                width,
                flags,
            } if quiet(flags) => {
                self.constant_shift(*dst, *src, *amount, *width, ShiftOp::Lsl)?;
            }
            OpKind::Shr {
                dst,
                src,
                amount: SrcOperand::Imm(amount),
                width,
                flags,
            } if quiet(flags) => {
                self.constant_shift(*dst, *src, *amount, *width, ShiftOp::Lsr)?;
            }
            OpKind::Sar {
                dst,
                src,
                amount: SrcOperand::Imm(amount),
                width,
                flags,
            } if quiet(flags) => {
                self.constant_shift(*dst, *src, *amount, *width, ShiftOp::Asr)?;
            }
            OpKind::Add {
                dst,
                src1,
                src2,
                width,
                flags,
            } if quiet(flags) => self.add_or_subtract(*dst, *src1, src2, *width, X_ADD)?,
            OpKind::Sub {
                dst,
                src1,
                src2,
                width,
                flags,
            } if quiet(flags) => self.add_or_subtract(*dst, *src1, src2, *width, X_SUB)?,
            OpKind::Neg {
                dst,
                src,
                width,
                flags,
            } if quiet(flags) => {
                let source = self.read_scalar(*src)?;
                if source[1..] == ZERO_BITS[1..] {
                    // Zero or minus one.
                    let ones = constant_bits(u64::MAX);
                    let value = self.graph().mux(source[0], &ones, &ZERO_BITS);
                    self.write_scalar(*dst, &value, *width)?;
                } else {
                    self.add_or_subtract(
                        *dst,
                        VReg::Imm(0),
                        &SrcOperand::Reg(*src),
                        *width,
                        X_SUB,
                    )?;
                }
            }
            OpKind::MulU {
                dst_lo,
                dst_hi: None,
                src1,
                src2,
                width: OpWidth::W64,
                flags,
            }
            | OpKind::MulS {
                dst_lo,
                dst_hi: None,
                src1,
                src2,
                width: OpWidth::W64,
                flags,
            } if quiet(flags) => self.multiply(*dst_lo, *src1, src2)?,
            OpKind::ZeroExtend {
                dst,
                src,
                from_width,
                to_width,
            } if op.x86_hint.is_none() => {
                let mut value = self.read_scalar(*src)?;
                value[from_width.bits() as usize..].fill(Bit::Const(false));
                self.write_scalar(*dst, &value, *to_width)?;
            }
            OpKind::SignExtend {
                dst,
                src,
                from_width,
                to_width,
            } if op.x86_hint.is_none() => {
                let mut value = self.read_scalar(*src)?;
                let count = from_width.bits() as usize;
                let sign = value[count - 1];
                value[count..].fill(sign);
                self.write_scalar(*dst, &value, *to_width)?;
            }
            OpKind::Truncate {
                dst, src, to_width, ..
            } if matches!(dst, VReg::Virtual(_)) => {
                let value = self.read_scalar(*src)?;
                self.write_scalar(*dst, &value, *to_width)?;
            }
            OpKind::Select {
                dst,
                cond,
                src_true,
                src_false,
                width,
            } => {
                let condition = self.read_scalar(*cond)?;
                let on = self.read_scalar(*src_true)?;
                let off = self.read_scalar(*src_false)?;
                let bit = single_bit(&condition).or_else(|| self.graph().any_mask_lane(&condition));
                let value = match bit {
                    Some(bit) => self.graph().mux(bit, &on, &off),
                    None => {
                        let is_clear = self.all_clear(&condition)?;
                        self.graph().mux(is_clear, &off, &on)
                    }
                };
                self.write_scalar(*dst, &value, *width)?;
            }
            OpKind::Cmp { src1, src2, .. } => {
                let left = self.read_scalar(*src1)?;
                let right = self.read_operand(src2)?;
                self.flags = Flags::Compare { left, right };
            }
            OpKind::SetCC { dst, cond, width } => {
                let bit = self.condition(*cond)?;
                let mut value = ZERO_BITS;
                value[0] = bit;
                self.write_scalar(*dst, &value, *width)?;
            }
            OpKind::ReadFlags { dst } => {
                let value = self.read_flags()?;
                self.write_scalar(*dst, &value, OpWidth::W64)?;
            }
            OpKind::WriteFlags { src } => {
                let value = self.read_scalar(*src)?;
                self.write_flags(&value)?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Bitwise operation `word` of two scalars.
    fn bitwise(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
        word: u32,
    ) -> Inline<()> {
        let left = self.read_scalar(src1)?;
        let right = self.read_operand(src2)?;
        let value = self.combine(&left, &right, width.bits() as usize, word)?;
        self.write_scalar(dst, &value, width)
    }

    fn combine(&mut self, left: &Bits, right: &Bits, count: usize, word: u32) -> Inline<Bits> {
        // Fold every bit that has a constant or two equal operands.
        let fold = |left: Bit, right: Bit| -> Option<Bit> {
            let (zero, one) = (Bit::Const(false), Bit::Const(true));
            match word {
                X_AND if left == zero || right == zero => Some(zero),
                X_AND if left == one || left == right => Some(right),
                X_AND if right == one => Some(left),
                X_ORR if left == one || right == one => Some(one),
                X_ORR if left == zero || left == right => Some(right),
                X_ORR if right == zero => Some(left),
                X_EOR if left == right => Some(zero),
                X_EOR if left == zero => Some(right),
                X_EOR if right == zero => Some(left),
                X_BIC if left == zero || right == one || left == right => Some(zero),
                X_BIC if right == zero => Some(left),
                _ => match (left, right) {
                    (Bit::Const(left), Bit::Const(right)) => Some(Bit::Const(match word {
                        X_EOR => left != right,
                        _ => left && !right,
                    })),
                    _ => None,
                },
            }
        };
        let folded: Vec<Option<Bit>> = (0..count).map(|bit| fold(left[bit], right[bit])).collect();
        if folded.iter().all(Option::is_some) {
            let mut value = ZERO_BITS;
            for (bit, folded) in value.iter_mut().zip(folded) {
                *bit = folded.unwrap_or(Bit::Const(false));
            }
            return Ok(value);
        }
        if let Some(value) = self.combine_vectors(left, right, &folded, word) {
            return Ok(value);
        }
        let left_id = self.graph().scalar(left)?;
        let right_id = self.graph().scalar(right)?;
        let id = self.graph().x3(word, left_id, right_id);
        let bytes = self.graph().node(left_id).bytes;
        let other = self.graph().node(right_id).bytes;
        let used = match word {
            X_AND => bytes.min(other),
            X_BIC => bytes,
            _ => bytes.max(other),
        };
        self.graph().set_bytes(id, used);
        let mut value = self.graph().bits(id);
        value[count..].fill(Bit::Const(false));
        Ok(value)
    }

    /// Apply bitwise operation `word` in the vector registers if the operands
    /// come from the same places of them. `folded` has the bits that are known
    /// without an instruction.
    fn combine_vectors(
        &mut self,
        left: &Bits,
        right: &Bits,
        folded: &[Option<Bit>],
        word: u32,
    ) -> Option<Bits> {
        let base = match word {
            X_AND => super::encoding::AND,
            X_ORR => super::encoding::ORR,
            X_EOR => super::encoding::EOR,
            _ => super::encoding::BIC,
        };
        let graph = self.graph();
        // The same operation on the same registers has only one node, so this
        // may be repeated for each bit.
        let mut value = ZERO_BITS;
        for (index, folded) in folded.iter().enumerate() {
            value[index] = match (*folded, left[index], right[index]) {
                (Some(bit), ..) => bit,
                (None, Bit::Of(left, from), Bit::Of(right, other))
                    if from == other && graph.is_vector(left) && graph.is_vector(right) =>
                {
                    Bit::Of(graph.bitwise(base, left, right), from)
                }
                _ => return None,
            };
        }
        Some(value)
    }

    fn constant_shift(
        &mut self,
        dst: VReg,
        src: VReg,
        amount: i64,
        width: OpWidth,
        shift: ShiftOp,
    ) -> Inline<()> {
        let count = width.bits() as usize;
        let amount = usize::try_from(amount).map_err(|_| NoInline)?;
        if amount >= count {
            return Err(NoInline);
        }
        let source = self.read_scalar(src)?;
        let mut value = ZERO_BITS;
        for (bit, value) in value[..count].iter_mut().enumerate() {
            *value = match shift {
                ShiftOp::Lsl if bit >= amount => source[bit - amount],
                ShiftOp::Lsr if bit + amount < count => source[bit + amount],
                ShiftOp::Asr => source[(bit + amount).min(count - 1)],
                _ => Bit::Const(false),
            };
        }
        self.write_scalar(dst, &value, width)
    }

    fn add_or_subtract(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
        word: u32,
    ) -> Inline<()> {
        let left = self.read_scalar(src1)?;
        let right = self.read_operand(src2)?;
        let value = match (constant_value(&left), constant_value(&right)) {
            (Some(left), Some(right)) => constant_bits(if word == X_ADD {
                left.wrapping_add(right)
            } else {
                left.wrapping_sub(right)
            }),
            (_, Some(0)) => left,
            _ => {
                let left = self.graph().scalar(&left)?;
                let right = self.graph().scalar(&right)?;
                let id = self.graph().x3(word, left, right);
                self.graph().bits(id)
            }
        };
        self.write_scalar(dst, &value, width)
    }

    fn multiply(&mut self, dst: VReg, src1: VReg, src2: &SrcOperand) -> Inline<()> {
        let left = self.read_scalar(src1)?;
        let right = self.read_operand(src2)?;
        if let Some(product) = self.multiply_vector_lanes(&left, &right)? {
            return self.write_scalar(dst, &product, OpWidth::W64);
        }
        let left = self.graph().scalar(&left)?;
        let right = self.graph().scalar(&right)?;
        // MADD Xd, Xn, Xm, XZR.
        let id = self.graph().x3(0x9b00_7c00, left, right);
        let value = self.graph().bits(id);
        self.write_scalar(dst, &value, OpWidth::W64)
    }

    // ---------------------------------------------------------------------
    // Flags
    // ---------------------------------------------------------------------

    /// CF, PF, AF, ZF, SF and OF.
    fn flag_bits(&mut self) -> Inline<[Bit; 6]> {
        match self.flags {
            Flags::Known(bits) => Ok(bits),
            Flags::Guest => {
                let nzcv = self.graph().add(Op::Nzcv, &[], File::X, 4);
                let auxiliary = self.graph().add(Op::Gpr(AF_HOME), &[], File::X, 8);
                let parity = self.graph().add(Op::Gpr(PF_HOME), &[], File::X, 8);
                let mut folded = self.graph().ubfx(parity, 0, 8);
                for shift in [4, 2, 1] {
                    // EOR Xd, Xn, Xn, LSR #shift.
                    let word = X_EOR | (1 << 22) | (shift << 10);
                    folded = self.graph().x3(word, folded, folded);
                }
                let one = self.graph().imm(1);
                let even = self.graph().x3(X_EOR, folded, one);
                Ok([
                    Bit::Of(nzcv, 29),
                    Bit::Of(even, 0),
                    Bit::Of(auxiliary, 4),
                    Bit::Of(nzcv, 30),
                    Bit::Of(nzcv, 31),
                    Bit::Of(nzcv, 28),
                ])
            }
            Flags::Fp(_) | Flags::Compare { .. } => Err(NoInline),
        }
    }

    fn read_flags(&mut self) -> Inline<Bits> {
        let known = self.flag_bits()?;
        let others = self.graph().add(Op::OtherFlags, &[], File::X, 8);
        let mut value: Bits = std::array::from_fn(|bit| Bit::Of(others, bit as u8));
        for (position, bit) in FLAG_POSITIONS.iter().zip(known) {
            value[*position] = bit;
        }
        Ok(value)
    }

    fn write_flags(&mut self, value: &Bits) -> Inline<()> {
        let others = self.graph().add(Op::OtherFlags, &[], File::X, 8);
        let unchanged = value.iter().enumerate().all(|(index, bit)| {
            FLAG_POSITIONS.contains(&index) || *bit == Bit::Of(others, index as u8)
        });
        if !unchanged {
            return Err(NoInline);
        }
        self.flags = Flags::Known(FLAG_POSITIONS.map(|position| value[position]));
        Ok(())
    }

    fn condition(&mut self, condition: Condition) -> Inline<Bit> {
        let Flags::Compare { left, right } = self.flags else {
            return Err(NoInline);
        };
        match condition {
            Condition::Eq => {
                let difference = self.combine(&left, &right, 64, X_EOR)?;
                if difference == ZERO_BITS {
                    return Ok(Bit::Const(true));
                }
                let id = self.graph().scalar(&difference)?;
                Ok(self.graph().is_zero(id))
            }
            _ => Err(NoInline),
        }
    }

    // ---------------------------------------------------------------------
    // Lanes
    // ---------------------------------------------------------------------

    fn lane_op(&mut self, op: &SmirOp) -> Inline<bool> {
        match &op.kind {
            OpKind::VMov { dst, src, width } => {
                let source = self.read_vector(*src)?;
                let is_guest = matches!(dst, VReg::Arch(ArchReg::X86(_)));
                let count = width.bytes() as usize;
                let rest = match op.x86_hint {
                    Some(X86OpHint::SseMov { .. }) => self.read_vector(*dst)?,
                    Some(X86OpHint::VexOp { .. } | X86OpHint::EvexOp { .. }) if is_guest => {
                        [ZERO_PIECE; 4]
                    }
                    _ => source,
                };
                let value = std::array::from_fn(|piece| {
                    std::array::from_fn(|byte| {
                        if 16 * piece + byte < count {
                            source[piece][byte]
                        } else {
                            rest[piece][byte]
                        }
                    })
                });
                self.write_vector(*dst, &value, false)?;
            }
            OpKind::VBroadcast {
                dst,
                scalar,
                elem,
                lanes,
            } => {
                let scalar = self.read_scalar(*scalar)?;
                let lane = self.lane_bytes(&scalar, elem.bytes())?;
                let count = u32::from(*lanes) * elem.bytes();
                let value = std::array::from_fn(|piece| {
                    std::array::from_fn(|byte| {
                        if 16 * piece as u32 + (byte as u32) < count {
                            lane[byte % lane.len()]
                        } else {
                            Byte::Const(0)
                        }
                    })
                });
                self.write_vector(*dst, &value, false)?;
            }
            OpKind::VInsertLane {
                dst,
                vec,
                scalar,
                lane,
                elem,
            } => {
                let mut value = self.read_vector(*vec)?;
                let scalar = self.read_scalar(*scalar)?;
                let bytes = self.lane_bytes(&scalar, elem.bytes())?;
                let start = usize::from(*lane) * bytes.len();
                if start >= 64 {
                    return Err(NoInline);
                }
                value[start / 16][start % 16..start % 16 + bytes.len()].copy_from_slice(&bytes);
                self.write_vector(*dst, &value, false)?;
            }
            OpKind::VExtractLane {
                dst,
                vec,
                lane,
                elem,
                sign,
            } => {
                let vector = self.read_vector(*vec)?;
                let size = elem.bytes() as usize;
                let start = usize::from(*lane) * size;
                if start >= 64 {
                    return Err(NoInline);
                }
                let mut value = lane_bits(&vector[start / 16], start % 16, size);
                if *sign == SignExtend::Sign {
                    let top = value[8 * size - 1];
                    value[8 * size..].fill(top);
                }
                self.write_scalar(*dst, &value, OpWidth::W64)?;
            }
            OpKind::X86MovMask {
                dst,
                src,
                elem,
                lanes,
                dst_width,
            } => {
                let vector = self.read_vector(*src)?;
                let size = elem.bytes() as usize;
                let mut value = ZERO_BITS;
                for (lane, value) in value[..usize::from(*lanes)].iter_mut().enumerate() {
                    let top = (lane + 1) * size - 1;
                    *value = Graph::bit_of_byte(vector[top / 16][top % 16], 7);
                }
                self.write_scalar(*dst, &value, *dst_width)?;
            }
            OpKind::X86MovdQ {
                dst,
                src,
                width,
                zero_upper,
            } => {
                let bytes = width.bits() as usize / 8;
                if vector_key(*dst).is_some_and(|key| !matches!(key, VectorKey::Virtual(_))) {
                    let scalar = self.read_scalar(*src)?;
                    let low = self.lane_bytes(&scalar, bytes as u32)?;
                    let mut value = if *zero_upper {
                        [ZERO_PIECE; 4]
                    } else {
                        self.read_vector(*dst)?
                    };
                    value[0] = ZERO_PIECE;
                    value[0][..bytes].copy_from_slice(&low);
                    self.write_vector(*dst, &value, false)?;
                } else {
                    let vector = self.read_vector(*src)?;
                    let value = lane_bits(&vector[0], 0, bytes);
                    self.write_scalar(*dst, &value, *width)?;
                }
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// The low `size` bytes of a scalar.
    fn lane_bytes(&mut self, scalar: &Bits, size: u32) -> Inline<Vec<Byte>> {
        let count = 8 * size as usize;
        let direct: Option<Vec<Byte>> = scalar[..count]
            .chunks_exact(8)
            .map(|bits| self.graph().byte_of_bits(bits))
            .collect();
        if let Some(bytes) = direct {
            return Ok(bytes);
        }
        let mut low = *scalar;
        low[count..].fill(Bit::Const(false));
        let id = self.graph().scalar(&low)?;
        let bits = self.graph().bits(id);
        bits[..count]
            .chunks_exact(8)
            .map(|bits| self.graph().byte_of_bits(bits).ok_or(NoInline))
            .collect()
    }

    // ---------------------------------------------------------------------
    // Results
    // ---------------------------------------------------------------------

    /// Collect the registers and flags that the instruction changes.
    fn finish(&mut self) -> Inline<()> {
        let mut outputs: Vec<(Home, Id)> = Vec::new();
        for (key, value) in std::mem::take(&mut self.vectors) {
            let Some(initial) = self.initial_vector(key) else {
                continue;
            };
            let count = if matches!(key, VectorKey::Mm(_)) {
                1
            } else {
                4
            };
            for piece in 0..count {
                if value[piece] == initial[piece] {
                    continue;
                }
                if let (VectorKey::Zmm(n), 1..) = (key, piece) {
                    self.p.zero.set(n, piece, value[piece] == ZERO_PIECE);
                }
                let home = match key {
                    VectorKey::Zmm(n) if n < 16 && piece == 0 => Home::Xmm(n),
                    VectorKey::Zmm(n) => Home::ExtVector {
                        offset: zmm_offset(n, piece as u8),
                        bytes: 16,
                    },
                    VectorKey::Mm(n) => Home::ExtVector {
                        offset: X86A64ExtState::MM_OFFSET as u16 + 8 * u16::from(n),
                        bytes: 8,
                    },
                    VectorKey::Virtual(_) => continue,
                };
                let graph = self.graph();
                graph.destination = match home {
                    Home::Xmm(n) => Some(graph.add(Op::Xmm(n), &[], File::V, 16)),
                    _ => None,
                };
                let id = graph.register(&value[piece])?;
                graph.destination = None;
                outputs.push((home, id));
            }
        }
        for (key, value) in std::mem::take(&mut self.scalars) {
            let (home, reg) = match key {
                ScalarKey::Gpr(n) if n < 16 => (Home::Gpr(n), X86Reg::gpr(n)),
                ScalarKey::Gpr(n) => (
                    Home::ExtWord {
                        offset: X86A64ExtState::EGPR_OFFSET as u16 + 8 * u16::from(n - 16),
                        bytes: 8,
                    },
                    X86Reg::gpr(n),
                ),
                ScalarKey::K(n) => (
                    Home::ExtWord {
                        offset: X86A64ExtState::K_OFFSET as u16 + 8 * u16::from(n),
                        bytes: 8,
                    },
                    X86Reg::K(n),
                ),
                ScalarKey::Virtual(_) => continue,
            };
            // `scalars` is empty here, so this is the initial value.
            if self.read_scalar(VReg::Arch(ArchReg::X86(reg)))? == value {
                continue;
            }
            let id = self.graph().scalar(&value)?;
            outputs.push((home, id));
        }
        if let Some(tags) = self.tags {
            let id = self.graph().imm(u64::from(tags));
            outputs.push((
                Home::ExtWord {
                    offset: X86A64ExtState::FTW_OFFSET as u16,
                    bytes: 2,
                },
                id,
            ));
        }
        self.finish_flags(&mut outputs)?;
        outputs.sort_by_key(|(home, _)| *home);
        self.p.outputs.extend(outputs);
        Ok(())
    }

    fn finish_flags(&mut self, outputs: &mut Vec<(Home, Id)>) -> Inline<()> {
        let needs_pf = self.live_flags.contains(FlagSet::PF);
        let needs_af = self.live_flags.contains(FlagSet::AF);
        match self.flags {
            Flags::Guest => {}
            Flags::Compare { .. } => return Err(NoInline),
            Flags::Fp(flags) => {
                self.p.fp_flags = Some(FpFlags {
                    needs_pf,
                    needs_af,
                    ..flags
                });
            }
            Flags::Known(flags @ [cf, pf, af, zf, sf, of]) => {
                if !self.finish_zero_tests(&flags, outputs) {
                    let mut nzcv = ZERO_BITS;
                    nzcv[28..32].copy_from_slice(&[of, cf, zf, sf]);
                    let id = self.graph().scalar(&nzcv)?;
                    outputs.push((Home::Nzcv, id));
                }
                if needs_pf {
                    // Three has even parity, one has not.
                    let mut parity = ZERO_BITS;
                    parity[..2].copy_from_slice(&[Bit::Const(true), pf]);
                    let id = self.graph().scalar(&parity)?;
                    outputs.push((Home::Gpr(PF_HOME), id));
                }
                if needs_af {
                    let mut auxiliary = ZERO_BITS;
                    auxiliary[4] = af;
                    let id = self.graph().scalar(&auxiliary)?;
                    outputs.push((Home::Gpr(AF_HOME), id));
                }
            }
        }
        Ok(())
    }

    /// Set NZCV with comparisons if the live ones of ZF and CF only tell whether
    /// registers are zero and those of SF and OF are clear. Returns false if they
    /// need another sequence.
    fn finish_zero_tests(
        &mut self,
        [cf, _, _, zf, sf, of]: &[Bit; 6],
        outputs: &mut Vec<(Home, Id)>,
    ) -> bool {
        const CLEAR: Bit = Bit::Const(false);
        let live = self.live_flags;
        let sf_is_live = live.contains(FlagSet::SF);
        if sf_is_live && *sf != CLEAR || live.contains(FlagSet::OF) && *of != CLEAR {
            return false;
        }
        let zero = self.graph().tested_for_zero(*zf);
        let carry = self.graph().tested_for_zero(*cf);
        let cf_is_live = live.contains(FlagSet::CF);
        if !live.contains(FlagSet::ZF) {
            let Some(id) = carry.filter(|_| cf_is_live && !sf_is_live) else {
                return false;
            };
            // The comparison can set N.
            outputs.push((Home::CarryTest, id));
            return true;
        }
        let Some(zero) = zero else { return false };
        let cf_is_missing = cf_is_live && *cf != Bit::Const(true);
        let sf_is_wrong = sf_is_live && self.graph().node(zero).bytes == 8;
        if (cf_is_missing || sf_is_wrong) && !self.features.flagm2 {
            return false;
        }
        if cf_is_missing {
            let (Bit::Of(count, position), Some(_)) = (*cf, carry) else {
                return false;
            };
            // The carry flag is bit 1.
            let (rotation, mask) = (position - 1, 0b0010);
            outputs.push((Home::FlagBits { rotation, mask }, count));
        }
        if sf_is_wrong {
            let (rotation, mask) = (0, 0b1000);
            let clear = self.graph().imm(0);
            outputs.push((Home::FlagBits { rotation, mask }, clear));
        }
        outputs.push((Home::ZeroTest, zero));
        true
    }

    /// Run the helper if `id` is not zero.
    fn helper_if_nonzero(&mut self, id: Id) {
        self.p.checks.push((id, Failure::Helper));
    }
}

/// The bit that decides whether `bits` is not zero, unless this depends on
/// several bits.
fn single_bit(bits: &Bits) -> Option<Bit> {
    if bits.contains(&Bit::Const(true)) {
        return Some(Bit::Const(true));
    }
    let mut variable = bits.iter().filter(|bit| matches!(bit, Bit::Of(..)));
    match (variable.next(), variable.next()) {
        (None, _) => Some(Bit::Const(false)),
        (Some(bit), None) => Some(*bit),
        _ => None,
    }
}

/// `size` bytes of a piece from byte `start` on, zero-extended.
fn lane_bits(piece: &Piece, start: usize, size: usize) -> Bits {
    std::array::from_fn(|bit| {
        if bit < 8 * size {
            Graph::bit_of_byte(piece[start + bit / 8], (bit % 8) as u8)
        } else {
            Bit::Const(false)
        }
    })
}
