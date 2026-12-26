//! Permutations of lanes, bitwise operations and narrowing.
//!
//! A permutation with a constant index only changes the symbolic value of the
//! destination. [`super::super::select`] finds the instructions for it when a
//! later operation needs the register.

use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{VReg, VecElementType, VecWidth, X86NarrowMode};

use super::super::encoding::{
    AND, BIC, EOR, MLA, ORR, SQXTN, SQXTUN, TRN1, UPPER, UQXTN, XTN, lane_size,
};
use super::super::graph::{
    ANY_PIECE, Byte, Graph, Id, Inline, NoInline, Piece, Vector, ZERO_PIECE,
};
use super::{Builder, is_legacy, pieces};

/// Lane sources of a permutation.
enum Pick {
    Zero,
    First(usize),
    Second(usize),
}

/// The value of a constant lane.
fn constant_lane(bytes: &[Byte]) -> Option<u64> {
    let mut value = 0;
    for (index, byte) in bytes.iter().enumerate() {
        let Byte::Const(byte) = byte else { return None };
        value |= u64::from(*byte) << (8 * index);
    }
    Some(value)
}

/// Lanes `0..count` of `vector` if all of them are constant.
fn constant_lanes(vector: &Vector, lane: usize, count: usize) -> Option<Vec<u64>> {
    vector
        .as_flattened()
        .chunks_exact(lane)
        .take(count)
        .map(constant_lane)
        .collect()
}

impl Builder {
    pub(super) fn shuffle_op(&mut self, op: &SmirOp) -> Inline<bool> {
        match &op.kind {
            OpKind::VShuffle {
                dst,
                src1,
                src2,
                indices,
                elem,
                lanes,
            } => {
                let (lane, lanes) = (elem.bytes() as usize, usize::from(*lanes));
                let indices = self.read_vector(*indices)?;
                let indices = constant_lanes(&indices, lane, lanes).ok_or(NoInline)?;
                let has_second = src2.is_some();
                self.permute(op, *dst, *src1, *src2, lane, lanes, |to| {
                    let index = usize::try_from(indices[to]).unwrap_or(usize::MAX);
                    if index < lanes {
                        Pick::First(index)
                    } else if has_second && index < 2 * lanes {
                        Pick::Second(index - lanes)
                    } else {
                        Pick::Zero
                    }
                })?;
            }
            OpKind::VPermute {
                dst,
                src1,
                src2,
                indices,
                elem,
                width,
                ..
            } => {
                let ids = self.table_permute(*src1, *src2, *indices, *elem, *width)?;
                self.write_ids(*dst, &ids, width.bytes(), false)?;
            }
            OpKind::X86PermuteBytesWords {
                dst,
                table1,
                table2,
                indices,
                mask,
                elem,
                width,
                zeroing,
                ..
            } => {
                let ids = self.table_permute(*table1, *table2, *indices, *elem, *width)?;
                self.write_masked(*dst, &ids, *elem, *width, *mask, *zeroing, false)?;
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
                let block = usize::from(*block_lanes);
                let offset = if *high { block / 2 } else { 0 };
                let (lane, lanes) = (elem.bytes() as usize, usize::from(*lanes));
                self.permute(op, *dst, *src1, Some(*src2), lane, lanes, |to| {
                    let from = to / block * block + offset + to % block / 2;
                    if to % 2 == 0 {
                        Pick::First(from)
                    } else {
                        Pick::Second(from)
                    }
                })?;
            }
            OpKind::VByteShuffle {
                dst,
                src,
                control,
                lanes,
                block_lanes,
            } => self.shuffle_bytes(op, *dst, *src, *control, *lanes, *block_lanes)?,
            OpKind::X86PackedAlignRight {
                dst,
                high,
                low,
                width,
                amount,
            } => {
                let count = width.bytes() as usize;
                let (block, amount) = (count.min(16), usize::from(*amount));
                self.permute(op, *dst, *low, Some(*high), 1, count, |to| {
                    let base = to / block * block;
                    let from = to % block + amount;
                    if from < block {
                        Pick::First(base + from)
                    } else if from < 2 * block {
                        Pick::Second(base + from - block)
                    } else {
                        Pick::Zero
                    }
                })?;
            }
            OpKind::X86PackedShuffleImm {
                dst,
                src,
                width,
                elem,
                imm,
                high_words,
            } => {
                let lane = elem.bytes() as usize;
                let lanes = width.lanes(*elem) as usize;
                let field = |position: usize| usize::from(imm >> (2 * position) & 3);
                self.permute(op, *dst, *src, None, lane, lanes, |to| {
                    let group = to / 4 * 4;
                    // PSHUFLW and PSHUFHW copy the other half of each block.
                    let is_moved = high_words.is_none_or(|high| high == (to / 4 % 2 == 1));
                    Pick::First(if is_moved { group + field(to % 4) } else { to })
                })?;
            }
            OpKind::VBitSelect {
                dst,
                mask,
                src_true,
                src_false,
                width,
            } => self.select_bits(*dst, *mask, *src_true, *src_false, *width)?,
            OpKind::VAnd {
                dst,
                src1,
                src2,
                width,
            } => self.bitwise_vectors(op, (*dst, *src1, *src2), *width, AND)?,
            OpKind::VAndNot {
                dst,
                src1,
                src2,
                width,
            } => self.bitwise_vectors(op, (*dst, *src2, *src1), *width, BIC)?,
            OpKind::VOr {
                dst,
                src1,
                src2,
                width,
            } => self.bitwise_vectors(op, (*dst, *src1, *src2), *width, ORR)?,
            OpKind::VXor {
                dst,
                src1,
                src2,
                width,
            } => self.bitwise_vectors(op, (*dst, *src1, *src2), *width, EOR)?,
            OpKind::VPackSat {
                dst,
                src1,
                src2,
                src_elem,
                to_unsigned,
                src_lanes,
                block_lanes,
            } => {
                let bytes = u32::from(*src_lanes) * src_elem.bytes();
                let mode = if *to_unsigned { SQXTUN } else { SQXTN };
                let word = mode | (lane_size(src_elem.bytes() / 2) << 22);
                let high = self.vector_ids(*src1, bytes)?;
                let low = self.vector_ids(*src2, bytes)?;
                let block = u32::from(*block_lanes) * src_elem.bytes();
                let ids: Vec<Id> = match block {
                    16 => low
                        .iter()
                        .zip(&high)
                        .map(|(low, high)| self.graph().narrow_pair(word, *low, *high))
                        .collect(),
                    8 => {
                        let mut both = self.graph().piece(low[0]);
                        let upper = self.graph().piece(high[0]);
                        both[8..].copy_from_slice(&upper[..8]);
                        let both = self.graph().register(&both)?;
                        vec![self.graph().narrow(word, both)]
                    }
                    _ => return Err(NoInline),
                };
                self.write_ids(*dst, &ids, 2 * bytes, is_legacy(&op.x86_hint))?;
            }
            OpKind::X86NarrowInt {
                dst,
                src,
                mask,
                src_elem,
                dst_elem,
                width,
                mode,
                zeroing,
            } => {
                let ids = self.narrow_lanes(*src, *src_elem, *dst_elem, *width, *mode)?;
                let lanes = width.lanes(*src_elem);
                self.write_masked_lanes(
                    *dst,
                    &ids,
                    (dst_elem.bytes(), lanes),
                    *mask,
                    *zeroing,
                    false,
                )?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Define `lanes` lanes of `dst` as copies of lanes of one or two vectors.
    #[allow(clippy::too_many_arguments)]
    fn permute(
        &mut self,
        op: &SmirOp,
        dst: VReg,
        first: VReg,
        second: Option<VReg>,
        lane: usize,
        lanes: usize,
        pick: impl Fn(usize) -> Pick,
    ) -> Inline<()> {
        let first = self.read_vector(first)?;
        let second = match second {
            Some(second) => self.read_vector(second)?,
            None => [ZERO_PIECE; 4],
        };
        let mut value = [ZERO_PIECE; 4];
        let targets = value.as_flattened_mut().chunks_exact_mut(lane);
        for (to, target) in targets.enumerate().take(lanes) {
            let (source, from) = match pick(to) {
                Pick::Zero => continue,
                Pick::First(from) => (&first, from),
                Pick::Second(from) => (&second, from),
            };
            let start = from * lane;
            let bytes = source
                .as_flattened()
                .get(start..start + lane)
                .ok_or(NoInline)?;
            target.copy_from_slice(bytes);
        }
        self.write_vector(dst, &value, is_legacy(&op.x86_hint))
    }

    /// Select lanes of one or two tables, with the index modulo the number of
    /// table lanes.
    fn table_permute(
        &mut self,
        table1: VReg,
        table2: Option<VReg>,
        indices: VReg,
        elem: VecElementType,
        width: VecWidth,
    ) -> Inline<Vec<Id>> {
        let (lane, bytes) = (elem.bytes(), width.bytes());
        let lanes = (bytes / lane) as usize;
        let table_lanes = if table2.is_some() { 2 * lanes } else { lanes };
        let index_vector = self.read_vector(indices)?;
        if let Some(indices) = constant_lanes(&index_vector, lane as usize, lanes) {
            let first = self.read_vector(table1)?;
            let second = match table2 {
                Some(table) => self.read_vector(table)?,
                None => first,
            };
            let mut value = [ZERO_PIECE; 4];
            let targets = value.as_flattened_mut().chunks_exact_mut(lane as usize);
            for (index, target) in indices.iter().zip(targets) {
                let from = *index as usize & (table_lanes - 1);
                let (table, from) = if from < lanes {
                    (&first, from)
                } else {
                    (&second, from - lanes)
                };
                let start = from * lane as usize;
                target.copy_from_slice(&table.as_flattened()[start..start + lane as usize]);
            }
            return value[..pieces(bytes)]
                .iter()
                .map(|piece| self.graph().register(piece))
                .collect();
        }
        let mut tables = self.vector_ids(table1, bytes)?;
        if let Some(table2) = table2 {
            tables.extend(self.vector_ids(table2, bytes)?);
        }
        let indices = self.vector_ids(indices, bytes)?;
        Ok(indices
            .into_iter()
            .map(|index| {
                let index = self
                    .graph()
                    .byte_indexes(index, lane, table_lanes as u64 - 1);
                self.graph().look_up_bytes(&tables, index)
            })
            .collect())
    }

    fn shuffle_bytes(
        &mut self,
        op: &SmirOp,
        dst: VReg,
        src: VReg,
        control: VReg,
        lanes: u8,
        block_lanes: u8,
    ) -> Inline<()> {
        let (count, block) = (usize::from(lanes), usize::from(block_lanes));
        let control_vector = self.read_vector(control)?;
        if let Some(controls) = constant_lanes(&control_vector, 1, count) {
            return self.permute(op, dst, src, None, 1, count, |to| {
                let control = controls[to] as usize;
                if control & 0x80 != 0 {
                    Pick::Zero
                } else {
                    Pick::First(to / block * block + control % block)
                }
            });
        }
        if !matches!(block, 8 | 16) {
            return Err(NoInline);
        }
        // An index with bit 7 set stays outside the table.
        let index_bits = 0x80 | (block as u64 - 1);
        self.map2(
            op,
            (dst, src, control),
            count as u32,
            |graph, source, index| {
                let bits = graph.splat(1, index_bits);
                let index = graph.and(index, bits);
                graph.table(&[source], index)
            },
        )
    }

    fn select_bits(
        &mut self,
        dst: VReg,
        mask: VReg,
        on: VReg,
        off: VReg,
        width: VecWidth,
    ) -> Inline<()> {
        let count = width.bytes() as usize;
        let mask = self.read_vector(mask)?;
        let on = self.read_vector(on)?;
        let off = self.read_vector(off)?;
        let mut value = [ZERO_PIECE; 4];
        for piece in 0..pieces(width.bytes()) {
            let is_constant = mask[piece]
                .iter()
                .all(|byte| matches!(byte, Byte::Const(0 | 0xff)));
            if is_constant {
                for byte in 0..16 {
                    value[piece][byte] = if mask[piece][byte] == Byte::Const(0) {
                        off[piece][byte]
                    } else {
                        on[piece][byte]
                    };
                }
                continue;
            }
            let mask = self.graph().register(&mask[piece])?;
            let on = self.graph().register(&on[piece])?;
            let off = self.graph().register(&off[piece])?;
            let selected = self.graph().select(mask, on, off);
            value[piece] = self.graph().piece(selected);
        }
        value.as_flattened_mut()[count..].fill(Byte::Const(0));
        self.write_vector(dst, &value, false)
    }

    /// Bitwise operation `word`, `BIC` clears the bits of the second source.
    fn bitwise_vectors(
        &mut self,
        op: &SmirOp,
        registers: (VReg, VReg, VReg),
        width: VecWidth,
        word: u32,
    ) -> Inline<()> {
        self.map2(op, registers, width.bytes(), |graph, left, right| {
            graph.bitwise(word, left, right)
        })
    }

    /// Narrow all lanes of a vector and pack them together.
    fn narrow_lanes(
        &mut self,
        src: VReg,
        src_elem: VecElementType,
        dst_elem: VecElementType,
        width: VecWidth,
        mode: X86NarrowMode,
    ) -> Inline<Vec<Id>> {
        let (mut lane, target) = (src_elem.bytes(), dst_elem.bytes());
        if mode == X86NarrowMode::Truncate {
            let source = self.read_vector(src)?;
            let mut value = [ZERO_PIECE; 4];
            let lanes = width.lanes(src_elem) as usize;
            let from = source.as_flattened().chunks_exact(lane as usize);
            let to = value.as_flattened_mut().chunks_exact_mut(target as usize);
            for (from, to) in from.zip(to).take(lanes) {
                to.copy_from_slice(&from[..target as usize]);
            }
            return value[..pieces(lanes as u32 * target)]
                .iter()
                .map(|piece| self.graph().register(piece))
                .collect();
        }
        let base = match mode {
            X86NarrowMode::Truncate => XTN,
            X86NarrowMode::SignedSaturate => SQXTN,
            X86NarrowMode::UnsignedSaturate => UQXTN,
        };
        let mut ids = self.vector_ids(src, width.bytes())?;
        while lane > target {
            lane /= 2;
            let word = base | (lane_size(lane) << 22);
            ids = ids
                .chunks(2)
                .map(|pair| match pair {
                    [low, high] => self.graph().narrow_pair(word, *low, *high),
                    _ => self.graph().narrow(word, pair[0]),
                })
                .collect();
        }
        Ok(ids)
    }

    /// Write the lanes of a vector that `mask` selects. The others keep the old
    /// value or become zero.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn write_masked(
        &mut self,
        dst: VReg,
        ids: &[Id],
        elem: VecElementType,
        width: VecWidth,
        mask: Option<VReg>,
        zeroing: bool,
        legacy: bool,
    ) -> Inline<()> {
        let shape = (elem.bytes(), width.lanes(elem));
        self.write_masked_lanes(dst, ids, shape, mask, zeroing, legacy)
    }

    pub(super) fn write_masked_lanes(
        &mut self,
        dst: VReg,
        ids: &[Id],
        (lane, lanes): (u32, u32),
        mask: Option<VReg>,
        zeroing: bool,
        legacy: bool,
    ) -> Inline<()> {
        let Some(mask) = mask else {
            return self.write_ids(dst, ids, lane * lanes, legacy);
        };
        let conditions = self.read_scalar(mask)?;
        let old = if zeroing {
            [ZERO_PIECE; 4]
        } else {
            self.read_vector(dst)?
        };
        let lane_bytes = lane as usize;
        let per_piece = 16 / lane_bytes;
        let mut value = [ZERO_PIECE; 4];
        for (index, id) in ids.iter().enumerate() {
            let result = self.graph().piece(*id);
            let first = index * per_piece;
            let conditions = (0..per_piece)
                .map(|offset| (first + offset < lanes as usize).then(|| conditions[first + offset]))
                .collect::<Vec<_>>();
            value[index] = self.select_lanes(&conditions, lane, &result, &old[index])?;
        }
        self.write_vector(dst, &value, legacy)
    }

    /// Lanes of `on` whose condition is set and lanes of `off` for the others.
    /// A lane without a condition becomes zero.
    pub(super) fn select_lanes(
        &mut self,
        conditions: &[Option<super::Bit>],
        lane: u32,
        on: &Piece,
        off: &Piece,
    ) -> Inline<Piece> {
        let lane_bytes = lane as usize;
        let mut value = ZERO_PIECE;
        let (mut left, mut right) = (ANY_PIECE, ANY_PIECE);
        let mut variable = vec![None; conditions.len()];
        for (index, condition) in conditions.iter().enumerate() {
            let range = index * lane_bytes..(index + 1) * lane_bytes;
            match condition {
                None => {}
                Some(super::Bit::Const(true)) => {
                    value[range.clone()].copy_from_slice(&on[range]);
                }
                Some(super::Bit::Const(false)) => {
                    value[range.clone()].copy_from_slice(&off[range]);
                }
                Some(condition) => {
                    left[range.clone()].copy_from_slice(&on[range.clone()]);
                    right[range.clone()].copy_from_slice(&off[range]);
                    variable[index] = Some(*condition);
                }
            }
        }
        if variable.iter().all(Option::is_none) {
            return Ok(value);
        }
        let selected = self.graph().masked(&variable, lane, &left, &right)?;
        for (index, byte) in value.iter_mut().enumerate() {
            if variable[index / lane_bytes].is_some() {
                *byte = Byte::Of(selected, index as u8);
            }
        }
        Ok(value)
    }
}

impl Graph {
    /// Narrow the lanes of `low` and `high` into one register.
    pub(super) fn narrow_pair(&mut self, word: u32, low: Id, high: Id) -> Id {
        let result = self.narrow(word, low);
        self.tied(word | UPPER, result, &[high])
    }

    /// Narrow the lanes of `source` into the low half of a register.
    pub(super) fn narrow(&mut self, word: u32, source: Id) -> Id {
        let id = self.v2(word, source);
        self.set_bytes(id, 8);
        id
    }

    /// Turn indexes of `lane`-byte lanes into indexes of their bytes. Only the
    /// index bits in `bits` have an effect.
    fn byte_indexes(&mut self, index: Id, lane: u32, bits: u64) -> Id {
        let bits = self.splat(lane, bits);
        let index = self.and(index, bits);
        if lane == 1 {
            return index;
        }
        // There is no multiplication of 64-bit lanes.
        let (index, size) = if lane == 8 {
            (self.v3s(TRN1, 4, index, index), 4)
        } else {
            (index, lane)
        };
        let factor = self.splat(1, u64::from(lane));
        let offsets = self.constant(std::array::from_fn(|byte| byte as u8 % lane as u8));
        self.tied_s(MLA, size, offsets, &[index, factor])
    }

    /// Bytes `index` of up to eight table registers. All indexes must be inside
    /// the tables.
    fn look_up_bytes(&mut self, tables: &[Id], index: Id) -> Id {
        if tables.len() <= 4 {
            return self.table(tables, index);
        }
        let (low, high) = tables.split_at(4);
        let first = self.table(low, index);
        let flip = self.splat(1, 0x40);
        let index = self.eor(index, flip);
        let second = self.table(high, index);
        self.orr(first, second)
    }
}
