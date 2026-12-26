//! Advanced SIMD operations: dispatch, callback calls, moves between registers
//! and bitwise logic.
//!
//! Each family of operations has a `lower_vector_*` function. It returns `false`
//! without emitting code if x86-64 has no short sequence for the operation or if
//! the host lacks the instructions for it. `simd_op_fn` executes the operation
//! then.
//!
//! Integer elements beyond the ones an operation asks for do no harm, so inline
//! code computes whole registers and clears the unused part of the result.

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::abi::aarch64::x86_64::{
    A64SimdOpCode, encode_shift_op, encode_vec_cmp, encode_vec_permute, encode_vec_reduce,
    encode_vec_unary, encode_vlane_op, pack_arm_long, pack_arm_narrow, pack_arm_saturating,
    pack_simd_meta,
};
use crate::ir::ops::{ArmSimdPart, ArmSimdSaturatingKind, OpKind};
use crate::ir::types::{
    ArchReg, ArmReg, OpWidth, SignExtend, SrcOperand, VReg, VecElementType, VecWidth,
};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;

use super::access::{Outcome, Receiver};
use super::asm::{
    INSERTPS, PAND, PANDN, POR, PSHUFB, PSHUFD, PSHUFHW, PSHUFLW, PSRLDQ, PUNPCKHBW, PUNPCKHQDQ,
    PUNPCKLBW, PUNPCKLQDQ, PXOR, Sse, X0, X1, X2, X3,
};
use super::{ACC, ADDR, Aarch64X86_64Lowerer, B0, HI, RHS};

/// Offsets in `A64SimdOpArgs`.
const RESULT: i32 = 0;
const SOURCES: [i32; 3] = [16, 32, 48];

/// A call of `simd_op_fn(STATE, args, operation, arg0, arg1) -> ok`.
#[derive(Clone, Debug)]
pub(super) struct VectorCall {
    operation: A64SimdOpCode,
    arg0: u64,
    arg1: u64,
    /// Replaces `arg1`.
    amount: Option<SrcOperand>,
    dst: VReg,
    /// Whether the old value of `dst` is an operand.
    reads_dst: bool,
    sources: [Option<VReg>; 3],
}

impl VectorCall {
    fn new(operation: A64SimdOpCode, arg0: u64, dst: VReg, sources: [Option<VReg>; 3]) -> Self {
        Self {
            operation,
            arg0,
            arg1: 0,
            amount: None,
            dst,
            reads_dst: false,
            sources,
        }
    }
}

fn unsupported(op: impl Into<String>) -> LowerError {
    LowerError::UnsupportedOp { op: op.into() }
}

fn invalid(op: &str, operand: String) -> LowerError {
    LowerError::InvalidOperand {
        op: op.into(),
        operand,
    }
}

/// Bytes of `lanes` elements, or `None` if no register can hold them.
pub(super) fn vector_extent(elem: VecElementType, lanes: u8) -> Option<usize> {
    let bytes = usize::from(lanes) * elem.bytes() as usize;
    (1..=16).contains(&bytes).then_some(bytes)
}

fn checked_extent(elem: VecElementType, lanes: u8) -> Result<usize, LowerError> {
    vector_extent(elem, lanes)
        .ok_or_else(|| unsupported(format!("AArch64 vector extent elem={elem:?} lanes={lanes}")))
}

fn register_bytes(width: VecWidth) -> Result<usize, LowerError> {
    match width {
        VecWidth::V64 => Ok(8),
        VecWidth::V128 => Ok(16),
        other => Err(unsupported(format!("AArch64 vector width {other:?}"))),
    }
}

/// Repeat the low `bytes` of `value`.
pub(super) fn splat(value: u64, bytes: u32) -> u128 {
    let bits = bytes * 8;
    let mut result = u128::from(value) & (u128::MAX >> (128 - bits));
    let mut filled = bits;
    while filled < 128 {
        result |= result << filled;
        filled *= 2;
    }
    result
}

/// The call that executes `kind`.
pub(super) fn vector_call(kind: &OpKind) -> Result<VectorCall, LowerError> {
    use A64SimdOpCode as Op;
    let meta = |elem, lanes, subop, flags, aux| {
        checked_extent(elem, lanes)?;
        Ok::<u64, LowerError>(pack_simd_meta(elem, lanes, subop, flags, aux))
    };
    let call = match kind {
        OpKind::VAdd {
            dst,
            src1,
            src2,
            elem,
            lanes,
        }
        | OpKind::VSub {
            dst,
            src1,
            src2,
            elem,
            lanes,
        }
        | OpKind::VMul {
            dst,
            src1,
            src2,
            elem,
            lanes,
        }
        | OpKind::VDiv {
            dst,
            src1,
            src2,
            elem,
            lanes,
        }
        | OpKind::VMax {
            dst,
            src1,
            src2,
            elem,
            lanes,
        } => {
            // Bit 0 of the flags selects a signed maximum.
            let (operation, flags) = match kind {
                OpKind::VAdd { .. } => (Op::VAdd, 0),
                OpKind::VSub { .. } => (Op::VSub, 0),
                OpKind::VMul { .. } => (Op::VMul, 0),
                OpKind::VDiv { .. } => (Op::VDiv, 0),
                _ => (Op::VMax, 1),
            };
            let arg0 = meta(*elem, *lanes, 0, flags, 0)?;
            VectorCall::new(operation, arg0, *dst, [Some(*src1), Some(*src2), None])
        }
        OpKind::VMin {
            dst,
            src1,
            src2,
            elem,
            lanes,
            signed,
        } => {
            let arg0 = meta(*elem, *lanes, 0, u8::from(*signed), 0)?;
            VectorCall::new(Op::VMin, arg0, *dst, [Some(*src1), Some(*src2), None])
        }
        OpKind::VFMinMaxNm {
            dst,
            src1,
            src2,
            elem,
            lanes,
            min,
        } => {
            let arg0 = meta(*elem, *lanes, 0, u8::from(*min) << 1, 0)?;
            VectorCall::new(Op::VFMinMaxNm, arg0, *dst, [Some(*src1), Some(*src2), None])
        }
        OpKind::VFma {
            dst,
            src1,
            src2,
            acc,
            elem,
            lanes,
            negate_product,
            negate_acc,
        } => {
            let flags = u8::from(*negate_product) | u8::from(*negate_acc) << 1;
            let arg0 = meta(*elem, *lanes, 0, flags, 0)?;
            VectorCall::new(Op::VFma, arg0, *dst, [Some(*src1), Some(*src2), Some(*acc)])
        }
        OpKind::VUnary {
            dst,
            src,
            elem,
            lanes,
            op,
        } => {
            let arg0 = meta(*elem, *lanes, encode_vec_unary(*op), 0, 0)?;
            VectorCall::new(Op::VUnary, arg0, *dst, [Some(*src), None, None])
        }
        OpKind::VReduce {
            dst,
            src,
            elem,
            lanes,
            op,
        } => {
            let arg0 = meta(*elem, *lanes, encode_vec_reduce(*op), 0, 0)?;
            VectorCall::new(Op::VReduce, arg0, *dst, [Some(*src), None, None])
        }
        OpKind::VPermute2 {
            dst,
            src1,
            src2,
            elem,
            lanes,
            kind,
        } => {
            let arg0 = meta(*elem, *lanes, encode_vec_permute(*kind), 0, 0)?;
            VectorCall::new(Op::VPermute2, arg0, *dst, [Some(*src1), Some(*src2), None])
        }
        OpKind::VTableLookup {
            dst,
            table,
            num_tables,
            index,
            lanes,
            is_tbx,
        } => {
            let first = table_register(*table, *num_tables, *lanes)?;
            let arg0 = pack_simd_meta(
                VecElementType::I8,
                *lanes,
                first,
                u8::from(*is_tbx),
                *num_tables,
            );
            VectorCall {
                reads_dst: *is_tbx,
                ..VectorCall::new(Op::VTableLookup, arg0, *dst, [Some(*index), None, None])
            }
        }
        OpKind::VAddSubSat {
            dst,
            src1,
            src2,
            elem,
            lanes,
            subtract,
            signed,
        } => {
            let flags = u8::from(*subtract) | u8::from(*signed) << 1;
            let arg0 = meta(*elem, *lanes, 0, flags, 0)?;
            VectorCall::new(Op::VAddSubSat, arg0, *dst, [Some(*src1), Some(*src2), None])
        }
        OpKind::VLane { set_ovf: true, .. } => {
            return Err(unsupported("AArch64 VLane with Hexagon USR.OVF"));
        }
        OpKind::VLane {
            dst,
            src1,
            src2,
            elem,
            lanes,
            op,
            signed,
            set_ovf: false,
        } => {
            let arg0 = meta(*elem, *lanes, encode_vlane_op(*op), u8::from(*signed), 0)?;
            VectorCall::new(Op::VLane, arg0, *dst, [Some(*src1), Some(*src2), None])
        }
        OpKind::VNavg {
            dst,
            src1,
            src2,
            elem,
            lanes,
            signed,
        } => {
            let arg0 = meta(*elem, *lanes, 0, u8::from(*signed), 0)?;
            VectorCall::new(Op::VNavg, arg0, *dst, [Some(*src1), Some(*src2), None])
        }
        OpKind::VShift {
            dst,
            src,
            amount,
            shift,
            elem,
            lanes,
        }
        | OpKind::VShiftAcc {
            dst,
            src,
            amount,
            shift,
            elem,
            lanes,
        } => {
            let accumulates = matches!(kind, OpKind::VShiftAcc { .. });
            let operation = if accumulates {
                Op::VShiftAcc
            } else {
                Op::VShift
            };
            let arg0 = meta(*elem, *lanes, encode_shift_op(*shift), 0, 0)?;
            VectorCall {
                amount: Some(amount.clone()),
                reads_dst: accumulates,
                ..VectorCall::new(operation, arg0, *dst, [Some(*src), None, None])
            }
        }
        OpKind::VCmp {
            dst,
            src1,
            src2,
            cond,
            elem,
            lanes,
        } => {
            let arg0 = meta(*elem, *lanes, encode_vec_cmp(*cond), 0, 0)?;
            VectorCall::new(Op::VCmp, arg0, *dst, [Some(*src1), Some(*src2), None])
        }
        OpKind::VInterleave {
            dst,
            src1,
            src2,
            elem,
            lanes,
            block_lanes,
            high,
        } => {
            let arg0 = meta(*elem, *lanes, 0, u8::from(*high), *block_lanes)?;
            VectorCall::new(
                Op::VInterleave,
                arg0,
                *dst,
                [Some(*src1), Some(*src2), None],
            )
        }
        OpKind::VShuffle {
            dst,
            src1,
            src2,
            indices,
            elem,
            lanes,
        } => {
            let arg0 = meta(*elem, *lanes, 0, u8::from(src2.is_some()), 0)?;
            let sources = [Some(*src1), *src2, Some(*indices)];
            VectorCall::new(Op::VShuffle, arg0, *dst, sources)
        }
        OpKind::VByteShuffle {
            dst,
            src,
            control,
            lanes,
            block_lanes,
        } => {
            let arg0 = meta(VecElementType::I8, *lanes, 0, 0, *block_lanes)?;
            VectorCall::new(
                Op::VByteShuffle,
                arg0,
                *dst,
                [Some(*src), Some(*control), None],
            )
        }
        OpKind::VHorizontalBin {
            dst,
            src1,
            src2,
            elem,
            lanes,
            block_lanes,
            subtract,
            saturating,
        } => {
            let flags = u8::from(*subtract) | u8::from(*saturating) << 1;
            let arg0 = meta(*elem, *lanes, 0, flags, *block_lanes)?;
            VectorCall::new(
                Op::VHorizontalBin,
                arg0,
                *dst,
                [Some(*src1), Some(*src2), None],
            )
        }
        OpKind::ArmSimdSaturating(op) => {
            if !op.shape_valid() {
                return Err(invalid("ArmSimdSaturating", format!("{op:?}")));
            }
            let (arg0, arg1) = pack_arm_saturating(op);
            VectorCall {
                arg1,
                reads_dst: op.kind == ArmSimdSaturatingKind::MixedAccumulate,
                ..VectorCall::new(
                    Op::ArmSimdSaturating,
                    arg0,
                    op.dst,
                    [Some(op.src1), op.src2, None],
                )
            }
        }
        OpKind::ArmSimdLong(op) => {
            if !op.shape_valid() {
                return Err(invalid("ArmSimdLong", format!("{op:?}")));
            }
            let (arg0, arg1) = pack_arm_long(op);
            let sources = [Some(op.src1), op.src2, None];
            VectorCall {
                arg1,
                reads_dst: op.reads_destination(),
                ..VectorCall::new(Op::ArmSimdLong, arg0, op.dst, sources)
            }
        }
        OpKind::ArmSimdNarrow(op) => {
            if !op.shape_valid() {
                return Err(invalid("ArmSimdNarrow", format!("{op:?}")));
            }
            let (arg0, arg1) = pack_arm_narrow(op);
            VectorCall {
                arg1,
                reads_dst: op.part == ArmSimdPart::UpperHalf,
                ..VectorCall::new(
                    Op::ArmSimdNarrow,
                    arg0,
                    op.dst,
                    [Some(op.src1), op.src2, None],
                )
            }
        }
        other => return Err(unsupported(format!("AArch64 SIMD op {other:?}"))),
    };
    Ok(call)
}

/// The number of the first table register of a valid table lookup.
pub(super) fn table_register(table: VReg, tables: u8, lanes: u8) -> Result<u8, LowerError> {
    let VReg::Arch(ArchReg::Arm(ArmReg::V(first))) = table else {
        return Err(unsupported(format!(
            "AArch64 VTableLookup non-architectural table {table:?}"
        )));
    };
    if first >= 32 || !(1..=4).contains(&tables) || lanes > 16 {
        return Err(invalid(
            "VTableLookup",
            format!("table=V{first} num_tables={tables} lanes={lanes}"),
        ));
    }
    Ok(first)
}

fn element_width(elem: VecElementType) -> OpWidth {
    match elem.bytes() {
        1 => OpWidth::W8,
        2 => OpWidth::W16,
        4 => OpWidth::W32,
        _ => OpWidth::W64,
    }
}

/// Byte offset of a lane.
fn lane_offset(op: &str, elem: VecElementType, lane: u8) -> Result<i32, LowerError> {
    let bytes = elem.bytes() as i32;
    let offset = i32::from(lane) * bytes;
    if offset + bytes > 16 {
        return Err(invalid(
            op,
            format!("lane {lane} out of bounds for {elem:?}"),
        ));
    }
    Ok(offset)
}

impl Aarch64X86_64Lowerer {
    pub(super) fn is_vector(kind: &OpKind) -> bool {
        matches!(
            kind,
            OpKind::VMov { .. }
                | OpKind::VAnd { .. }
                | OpKind::VAndNot { .. }
                | OpKind::VOr { .. }
                | OpKind::VXor { .. }
                | OpKind::VBitSelect { .. }
                | OpKind::VAdd { .. }
                | OpKind::VSub { .. }
                | OpKind::VMul { .. }
                | OpKind::VDiv { .. }
                | OpKind::VMax { .. }
                | OpKind::VMin { .. }
                | OpKind::VFMinMaxNm { .. }
                | OpKind::VFma { .. }
                | OpKind::VUnary { .. }
                | OpKind::VReduce { .. }
                | OpKind::VPermute2 { .. }
                | OpKind::VTableLookup { .. }
                | OpKind::VAddSubSat { .. }
                | OpKind::VLane { .. }
                | OpKind::VNavg { .. }
                | OpKind::VShift { .. }
                | OpKind::VShiftAcc { .. }
                | OpKind::VCmp { .. }
                | OpKind::VInterleave { .. }
                | OpKind::VShuffle { .. }
                | OpKind::VByteShuffle { .. }
                | OpKind::VHorizontalBin { .. }
                | OpKind::VBroadcast { .. }
                | OpKind::VInsertLane { .. }
                | OpKind::VExtractLane { .. }
                | OpKind::ArmSimdSaturating(_)
                | OpKind::ArmSimdLong(_)
                | OpKind::ArmSimdNarrow(_)
        )
    }

    pub(super) fn lower_vector(&mut self, guest_pc: u64, kind: &OpKind) -> Result<(), LowerError> {
        let inline = self.lower_vector_move(kind)?
            || self.lower_vector_integer(kind)?
            || self.lower_vector_shift(kind)?
            || self.lower_vector_permutation(kind)?
            || self.lower_vector_resize(guest_pc, kind)?
            || self.lower_vector_float(guest_pc, kind)?;
        if inline {
            return Ok(());
        }
        let call = vector_call(kind)?;
        self.emit_vector_helper(guest_pc, &call)
    }

    pub(super) fn emit_vector_helper(
        &mut self,
        guest_pc: u64,
        call: &VectorCall,
    ) -> Result<(), LowerError> {
        let block = Self::frame_mem(self.call_block());
        let old = call.reads_dst.then_some(call.dst);
        let operands = [(old, RESULT)]
            .into_iter()
            .chain(call.sources.into_iter().zip(SOURCES));
        for (operand, offset) in operands {
            if let Some(vreg) = operand {
                let source = self.read_vector(vreg, X0)?;
                self.store_vector128(block.offset(offset), source);
            }
        }
        match &call.amount {
            Some(amount) => self.load_src_to(amount, B0, OpWidth::W64)?,
            None => self.emit_mov_imm(B0, call.arg1 as i64, OpWidth::W64),
        }
        self.emit_mov_imm(RHS, call.arg0 as i64, OpWidth::W64);
        self.emit_mov_imm(HI, call.operation as u64 as i64, OpWidth::W64);
        self.asm().emit_lea(ADDR, block.base, block.disp);
        self.emit_checked_call(
            guest_pc,
            Aarch64GuestRegs::SIMD_OP_FN_OFFSET,
            Receiver::State,
            Outcome::Status,
            None,
        )?;
        self.load_vector128(X0, block.offset(RESULT));
        self.write_vector(call.dst, X0)
    }

    /// Register for a result of `bytes` bytes. A shorter result is computed in a
    /// scratch register, because clearing the rest takes another instruction.
    pub(super) fn extent_register(&self, dst: VReg, bytes: usize, scratch: PhysReg) -> PhysReg {
        if bytes == 16 {
            self.dst_vector(dst, scratch)
        } else {
            scratch
        }
    }

    /// Publish the low `bytes` bytes of `src`, which is not `X3`, and clear the
    /// rest. Changes `X3`.
    pub(super) fn write_extent(
        &mut self,
        dst: VReg,
        src: PhysReg,
        bytes: usize,
    ) -> Result<(), LowerError> {
        match bytes {
            16 => self.write_vector(dst, src),
            8 => self.write_vector_low(dst, src),
            4 => self.write_vector_scalar(dst, src, OpWidth::W32, X3),
            2 => self.write_vector_scalar(dst, src, OpWidth::W16, X3),
            1 => self.write_vector_scalar(dst, src, OpWidth::W8, X3),
            _ => {
                self.load_constant(X3, (1 << (8 * bytes)) - 1);
                self.vector_op(PAND, X3, X3, src);
                self.write_vector(dst, X3)
            }
        }
    }

    /// Compute `dst = src1 op src2` for elements in `bytes` bytes.
    pub(super) fn lower_lanewise(
        &mut self,
        op: Sse,
        dst: VReg,
        src1: VReg,
        src2: VReg,
        bytes: usize,
    ) -> Result<bool, LowerError> {
        let first = self.read_vector(src1, X0)?;
        let second = if src2 == src1 {
            first
        } else {
            self.read_vector(src2, X1)?
        };
        let work = self.extent_register(dst, bytes, X2);
        self.vector_op(op, work, first, second);
        self.write_extent(dst, work, bytes)?;
        Ok(true)
    }

    /// Moves and bitwise logic, which leave RFLAGS alone.
    fn lower_vector_move(&mut self, kind: &OpKind) -> Result<bool, LowerError> {
        match *kind {
            OpKind::VMov { dst, src, width } => {
                let bytes = register_bytes(width)?;
                let work = self.dst_vector(dst, X0);
                let source = self.read_vector(src, work)?;
                self.write_vector_bytes(dst, source, bytes)?;
            }
            OpKind::VAnd {
                dst,
                src1,
                src2,
                width,
            } => return self.lower_lanewise(PAND, dst, src1, src2, register_bytes(width)?),
            // `!src1 & src2`
            OpKind::VAndNot {
                dst,
                src1,
                src2,
                width,
            } => return self.lower_lanewise(PANDN, dst, src1, src2, register_bytes(width)?),
            OpKind::VOr {
                dst,
                src1,
                src2,
                width,
            } if src1 == src2 => {
                let bytes = register_bytes(width)?;
                let source = self.read_vector(src1, X0)?;
                self.write_vector_bytes(dst, source, bytes)?;
            }
            OpKind::VOr {
                dst,
                src1,
                src2,
                width,
            } => return self.lower_lanewise(POR, dst, src1, src2, register_bytes(width)?),
            OpKind::VXor {
                dst,
                src1,
                src2,
                width,
            } if src1 == src2 => {
                register_bytes(width)?;
                let work = self.dst_vector(dst, X2);
                self.zero_vector(work);
                self.write_vector(dst, work)?;
            }
            OpKind::VXor {
                dst,
                src1,
                src2,
                width,
            } => return self.lower_lanewise(PXOR, dst, src1, src2, register_bytes(width)?),
            OpKind::VBitSelect {
                dst,
                mask,
                src_true,
                src_false,
                width,
            } => {
                let bytes = register_bytes(width)?;
                let mask = self.read_vector(mask, X0)?;
                let source = self.read_vector(src_true, X1)?;
                self.vector_op(PAND, X2, mask, source);
                let source = self.read_vector(src_false, X1)?;
                self.vector_op(PANDN, X3, mask, source);
                let work = self.extent_register(dst, bytes, X2);
                self.vector_op(POR, work, X2, X3);
                self.write_vector_bytes(dst, work, bytes)?;
            }
            OpKind::VBroadcast {
                dst,
                scalar,
                elem,
                lanes,
            } => self.lower_broadcast(dst, scalar, elem, lanes)?,
            OpKind::VInsertLane {
                dst,
                vec,
                scalar,
                lane,
                elem,
            } => self.lower_insert_lane(dst, vec, scalar, lane, elem)?,
            OpKind::VExtractLane {
                dst,
                vec,
                lane,
                elem,
                sign,
            } => {
                let signed = matches!(sign, SignExtend::Sign);
                self.lower_extract_lane(dst, vec, lane, elem, signed)?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn lower_broadcast(
        &mut self,
        dst: VReg,
        scalar: VReg,
        elem: VecElementType,
        lanes: u8,
    ) -> Result<(), LowerError> {
        let bytes = checked_extent(elem, lanes)?;
        if let VReg::Imm(value) = scalar {
            let work = self.dst_vector(dst, X2);
            let value = splat(value as u64, elem.bytes()) & (u128::MAX >> (128 - 8 * bytes));
            self.load_constant(work, value);
            return self.write_vector(dst, work);
        }
        let source = self.read_vector(scalar, X0)?;
        let work = self.extent_register(dst, bytes, X2);
        self.emit_splat_lane(work, source, elem, 0);
        self.write_extent(dst, work, bytes)
    }

    /// Copy one element of `src` to all elements of `dst`. Uses `X3` for bytes.
    pub(super) fn emit_splat_lane(
        &mut self,
        dst: PhysReg,
        src: PhysReg,
        elem: VecElementType,
        lane: u8,
    ) {
        match elem.bytes() {
            1 if self.host.sse42 => {
                self.load_constant(X3, splat(u64::from(lane), 1));
                self.vector_op(PSHUFB, dst, src, X3);
            }
            1 => {
                let half = if lane < 8 { PUNPCKLBW } else { PUNPCKHBW };
                self.vector_op(half, dst, src, src);
                self.emit_splat_lane(dst, dst, VecElementType::I16, lane % 8);
            }
            2 => {
                // Bring the element to the low half, then copy its doubleword.
                let doubled = (lane % 4) * 0b0101_0101;
                if lane < 4 {
                    self.sse_imm(PSHUFLW, dst, src, doubled);
                    self.sse_imm(PSHUFD, dst, dst, 0);
                } else {
                    self.sse_imm(PSHUFHW, dst, src, doubled);
                    self.sse_imm(PSHUFD, dst, dst, 0b1010_1010);
                }
            }
            4 => self.sse_imm(PSHUFD, dst, src, (lane % 4) * 0b0101_0101),
            _ => {
                let half = if lane == 0 { PUNPCKLQDQ } else { PUNPCKHQDQ };
                self.vector_op(half, dst, src, src);
            }
        }
    }

    fn lower_insert_lane(
        &mut self,
        dst: VReg,
        vec: VReg,
        scalar: VReg,
        lane: u8,
        elem: VecElementType,
    ) -> Result<(), LowerError> {
        let offset = lane_offset("VInsertLane", elem, lane)?;
        let vector = self.read_vector(vec, X0)?;
        let value = self.read_gpr(scalar, ACC)?;
        let bytes = elem.bytes();
        if bytes != 2 && !self.host.sse42 {
            let block = Self::frame_mem(self.call_block());
            self.store_vector128(block, vector);
            let width = element_width(elem);
            self.asm()
                .emit_mov_mr(block.base, block.disp + offset, value, width);
            self.load_vector128(X2, block);
            return self.write_vector(dst, X2);
        }
        self.copy_vector(X2, vector);
        self.emit_insert_element(X2, value, bytes, lane);
        self.write_vector(dst, X2)
    }

    /// PINSRB, PINSRW, PINSRD or PINSRQ.
    pub(super) fn emit_insert_element(
        &mut self,
        vector: PhysReg,
        value: PhysReg,
        bytes: u32,
        lane: u8,
    ) {
        let mut e = self.asm();
        e.code.emit_u8(0x66);
        e.emit_rex(bytes == 8, vector, None, value);
        e.code.emit_u8(0x0F);
        match bytes {
            1 => e.code.emit_bytes(&[0x3A, 0x20]),
            2 => e.code.emit_u8(0xC4),
            _ => e.code.emit_bytes(&[0x3A, 0x22]),
        }
        e.emit_modrm_rr(vector, value);
        e.code.emit_u8(lane);
    }

    fn lower_extract_lane(
        &mut self,
        dst: VReg,
        vec: VReg,
        lane: u8,
        elem: VecElementType,
        signed: bool,
    ) -> Result<(), LowerError> {
        let offset = lane_offset("VExtractLane", elem, lane)?;
        let bytes = elem.bytes();
        let to_vector = self.is_vector_value(dst) && !signed && bytes >= 4;
        if to_vector && bytes == 8 {
            let source = self.read_vector(vec, X0)?;
            if lane == 0 {
                return self.write_vector_low(dst, source);
            }
            self.vector_op(PUNPCKHQDQ, X2, source, source);
            return self.write_vector_low(dst, X2);
        }
        if to_vector && self.host.sse42 {
            let source = self.read_vector(vec, X0)?;
            let work = self.dst_vector(dst, X2);
            // Copies the element to element 0 and clears the others.
            self.sse_imm(INSERTPS, work, source, lane << 6 | 0b1110);
            return self.write_vector(dst, work);
        }
        let work = self.dst_gpr(dst, ACC);
        match self.home(vec) {
            Some(home) if home.is_xmm() => {
                self.emit_extract_element(work, home, bytes, lane);
                if signed && bytes < 8 {
                    self.asm()
                        .emit_movsx(work, work, element_width(elem), OpWidth::W64);
                }
            }
            Some(_) => {
                let vector = self.read_vector(vec, X0)?;
                let block = Self::frame_mem(self.call_block());
                self.store_vector128(block, vector);
                self.emit_host_load(work, block.offset(offset), i64::from(bytes), signed);
            }
            None => {
                let slot = self.vector_slot_mem(vec)?;
                self.emit_host_load(work, slot.offset(offset), i64::from(bytes), signed);
            }
        }
        self.write_gpr(dst, work)
    }

    /// Copy one element to a general register, zero-extended. Uses `X2`.
    pub(super) fn emit_extract_element(
        &mut self,
        dst: PhysReg,
        vector: PhysReg,
        bytes: u32,
        lane: u8,
    ) {
        if bytes == 2 {
            // PEXTRW r32, xmm, imm8
            self.asm()
                .emit_sse_fp_to_int_rr(0x66, 0xC5, dst, vector, OpWidth::W32);
            self.code.emit_u8(lane);
            return;
        }
        if bytes == 8 {
            let source = if lane == 0 {
                vector
            } else {
                self.vector_op(PUNPCKHQDQ, X2, vector, vector);
                X2
            };
            return self.vector_to_gpr(dst, source);
        }
        if lane == 0 && bytes == 4 {
            return self.vector_to_gpr32(dst, vector);
        }
        if bytes == 4 {
            self.sse_imm(PSHUFD, X2, vector, lane);
            return self.vector_to_gpr32(dst, X2);
        }
        self.copy_vector(X2, vector);
        self.vector_shift_imm(PSRLDQ, X2, lane);
        self.vector_to_gpr32(dst, X2);
        self.asm().emit_movzx(dst, dst, OpWidth::W8, OpWidth::W32);
    }
}
