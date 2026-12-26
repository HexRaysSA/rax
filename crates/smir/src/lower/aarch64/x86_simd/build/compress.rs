//! `VCOMPRESS` and `VEXPAND`.
//!
//! Both instructions connect the elements that a mask selects with elements that
//! are adjacent. The number of selected elements below an element is its position
//! on the adjacent side, so running sums of the mask give the indexes of the
//! table lookups. An expansion can use them directly. A compression needs the
//! inverse permutation, which moves every selected index down by the number of
//! gaps below it, one power of two at a time.

use std::ops::Range;

use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{Address, SrcOperand, VReg, VecElementType};

use super::super::emit::StoreAccess;
use super::super::encoding::{ADD, BIC, CMHI, CMHS, CMTST, SHL, SUB};
use super::super::graph::{
    Bit, Byte, Graph, Id, Inline, NoInline, ZERO_BITS, ZERO_PIECE, constant_bits,
};
use super::super::memory::Miss;
use super::{Builder, pieces};

/// Limit of the search for the first element, after the operations that create
/// the vector of an expansion.
const VECTOR_OPERATIONS: usize = 4;

/// Elements in memory of one instruction, which the lifter accesses one by one.
pub(super) struct PackedAccess {
    /// The operations for all elements.
    pub(super) operations: Range<usize>,
    /// Address of the first element.
    base: VReg,
    mask: Option<VReg>,
    /// Source of a compression or destination of an expansion.
    vector: VReg,
    elem: VecElementType,
    lanes: u32,
    is_store: bool,
}

impl PackedAccess {
    /// Find the operations of `VCOMPRESS` or `VEXPAND` with a memory operand.
    pub(super) fn find(ops: &[SmirOp]) -> Option<Self> {
        let start = ops
            .windows(2)
            .position(|pair| matches!(pair[0].kind, OpKind::Lea { .. }) && is_zero(&pair[1]))?;
        let OpKind::Lea { dst: base, .. } = ops[start].kind else {
            return None;
        };
        let OpKind::Mov { dst: mut count, .. } = ops[start + 1].kind else {
            return None;
        };
        // An expansion first creates the vector that it inserts the elements in.
        let mut position = (start + 2..ops.len().min(start + 2 + VECTOR_OPERATIONS))
            .find(|position| Element::parse(&ops[*position..], base, count).is_some())?;
        let mut access: Option<Self> = None;
        while let Some(element) = Element::parse(&ops[position..], base, count) {
            let lane = access.as_ref().map_or(0, |access| access.lanes);
            let end = position + element.operations;
            let access = access.get_or_insert(Self {
                operations: position..position,
                base,
                mask: element.mask,
                vector: element.vector,
                elem: element.elem,
                lanes: 0,
                is_store: element.is_store,
            });
            let continues = element.lane == lane
                && element.mask == access.mask
                && element.vector == access.vector
                && element.elem == access.elem
                && element.is_store == access.is_store;
            if !continues {
                return None;
            }
            access.lanes += 1;
            access.operations.end = end;
            position = end;
            count = element.next_count;
        }
        access.filter(|access| access.lanes.is_power_of_two() && access.lanes > 1)
    }
}

fn is_zero(op: &SmirOp) -> bool {
    matches!(
        op.kind,
        OpKind::Mov {
            src: SrcOperand::Imm(0),
            ..
        }
    )
}

/// The operations for one element.
struct Element {
    operations: usize,
    lane: u32,
    mask: Option<VReg>,
    vector: VReg,
    elem: VecElementType,
    is_store: bool,
    /// Register with the number of selected elements up to this one.
    next_count: VReg,
}

impl Element {
    fn parse(ops: &[SmirOp], base: VReg, count: VReg) -> Option<Self> {
        let mut rest = ops.iter().map(|op| &op.kind);
        let (mask, lane, condition) = match rest.next()? {
            OpKind::Mov {
                dst,
                src: SrcOperand::Imm(1),
                ..
            } => (None, None, *dst),
            OpKind::Shr {
                dst: shifted,
                src,
                amount: SrcOperand::Imm(lane),
                ..
            } => match rest.next()? {
                OpKind::And {
                    dst,
                    src1,
                    src2: SrcOperand::Imm(1),
                    ..
                } if src1 == shifted => (Some(*src), Some(*lane), *dst),
                _ => return None,
            },
            _ => return None,
        };
        let OpKind::VExtractLane {
            dst: scalar,
            vec: vector,
            lane: element,
            elem,
            ..
        } = rest.next()?
        else {
            return None;
        };
        if lane.is_some_and(|lane| lane != i64::from(*element)) {
            return None;
        }
        let is_element = |address: &Address| {
            *address
                == Address::BaseIndexScale {
                    base: Some(base),
                    index: count,
                    scale: elem.bytes() as u8,
                    disp: 0,
                    disp_size: crate::ir::types::DispSize::Auto,
                }
        };
        let is_store = match rest.next()? {
            OpKind::PredStore {
                src: SrcOperand::Reg(src),
                cond,
                addr,
                width,
            } => {
                let is_same = src == scalar && *cond == condition && is_element(addr);
                if !is_same || width.bytes() != elem.bytes() {
                    return None;
                }
                true
            }
            OpKind::PredLoad {
                dst,
                cond,
                addr,
                width,
                ..
            } => {
                let is_same = dst == scalar && *cond == condition && is_element(addr);
                if !is_same || width.bytes() != elem.bytes() {
                    return None;
                }
                match rest.next()? {
                    OpKind::VInsertLane {
                        dst,
                        vec,
                        scalar: inserted,
                        lane,
                        elem: inserted_elem,
                    } if dst == vector
                        && vec == vector
                        && inserted == scalar
                        && lane == element
                        && inserted_elem == elem => {}
                    _ => return None,
                }
                false
            }
            _ => return None,
        };
        let OpKind::Add {
            dst: incremented,
            src1,
            src2: SrcOperand::Imm(1),
            ..
        } = rest.next()?
        else {
            return None;
        };
        let next_count = match rest.next()? {
            OpKind::Select {
                dst,
                cond,
                src_true,
                src_false,
                ..
            } if *src1 == count
                && *cond == condition
                && src_true == incremented
                && *src_false == count =>
            {
                *dst
            }
            _ => return None,
        };
        Some(Self {
            operations: ops.len() - rest.len(),
            lane: u32::from(*element),
            mask,
            vector: *vector,
            elem: *elem,
            is_store,
            next_count,
        })
    }
}

/// Result of a compression.
struct Compressed {
    values: Vec<Id>,
    /// Lane masks of the elements that have a value. The others are not defined.
    present: Vec<Id>,
}

/// Running sums of the selected lanes of one byte vector.
struct Counts {
    /// Number of selected lanes up to each lane, including it.
    inclusive: Id,
    /// The same without the lane.
    exclusive: Id,
}

impl Builder {
    pub(super) fn compress_op(&mut self, op: &SmirOp) -> Inline<bool> {
        match &op.kind {
            OpKind::VCompress {
                dst,
                src,
                mask,
                elem,
                width,
                zeroing,
            } => {
                let source = self.vector_ids(*src, width.bytes())?;
                let Some(mask) = mask else {
                    self.write_ids(*dst, &source, width.bytes(), false)?;
                    return Ok(true);
                };
                let conditions = self.read_scalar(*mask)?;
                let conditions = &conditions[..width.lanes(*elem) as usize];
                let old = self.vector_ids(*dst, width.bytes())?;
                let result = self.compress(&source, conditions, elem.bytes())?;
                let results: Vec<Id> = result
                    .values
                    .iter()
                    .zip(&result.present)
                    .zip(old)
                    .map(|((value, present), old)| {
                        if *zeroing {
                            self.graph().and(*value, *present)
                        } else {
                            self.graph().select(*present, *value, old)
                        }
                    })
                    .collect();
                self.write_ids(*dst, &results, width.bytes(), false)?;
            }
            OpKind::VExpand {
                dst,
                src,
                mask,
                elem,
                width,
                zeroing,
            } => {
                let mut values = self.vector_ids(*src, width.bytes())?;
                if let Some(mask) = mask {
                    let conditions = self.read_scalar(*mask)?;
                    let conditions = &conditions[..width.lanes(*elem) as usize];
                    values = self.expand(&values, conditions, elem.bytes())?;
                }
                self.write_masked(*dst, &values, *elem, *width, *mask, *zeroing, false)?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Access all elements of a compression or an expansion at once.
    pub(super) fn packed_access(&mut self, access: &PackedAccess) -> Inline<()> {
        let lane = access.elem.bytes();
        let bytes = lane * access.lanes;
        let address = self.scalar_id(access.base)?;
        let conditions = match access.mask {
            Some(mask) => self.read_scalar(mask)?,
            None => constant_bits(u64::MAX),
        };
        let conditions = &conditions[..access.lanes as usize];
        if access.is_store {
            let mut data = self.vector_ids(access.vector, bytes)?;
            let mut mask = None;
            if access.mask.is_some() {
                let result = self.compress(&data, conditions, lane)?;
                let mut present = ZERO_BITS;
                for (index, bit) in present[..conditions.len()].iter_mut().enumerate() {
                    let last = ((index as u32 + 1) * lane - 1) as usize;
                    let last = Byte::Of(result.present[last / 16], (last % 16) as u8);
                    *bit = Graph::bit_of_byte(last, 7);
                }
                mask = Some((self.graph().scalar(&present)?, lane));
                data = result.values;
            }
            self.p.stores.push(StoreAccess {
                address,
                bytes,
                miss: Miss::Bytes,
                data,
                mask,
            });
            return Ok(());
        }
        // A masked-off element must not fault, so the helper runs the
        // instruction if a part of the operand is not accessible.
        let mut values = self.load(address, bytes, Miss::Helper)?;
        let old = self.read_vector(access.vector)?;
        if access.mask.is_some() {
            values = self.expand(&values, conditions, lane)?;
        }
        let mut result = old;
        for (index, value) in values.iter().enumerate() {
            let value = self.graph().piece(*value);
            let first = index * (16 / lane) as usize;
            let conditions: Vec<Option<Bit>> = (0..(16 / lane) as usize)
                .map(|offset| conditions.get(first + offset).copied())
                .collect();
            result[index] = self.select_lanes(&conditions, lane, &value, &old[index])?;
        }
        self.write_vector(access.vector, &result, false)
    }

    /// Byte lanes with all ones for each condition that is set. The lanes after
    /// the last condition are zero.
    fn condition_bytes(&mut self, conditions: &[Bit], lane: u32) -> Inline<Vec<Id>> {
        let per_piece = (16 / lane) as usize;
        conditions
            .chunks(per_piece)
            .map(|conditions| {
                let conditions: Vec<Option<Bit>> = (0..per_piece)
                    .map(|index| conditions.get(index).copied())
                    .collect();
                let ones = [Byte::Const(0xff); 16];
                let active = self.select_lanes(&conditions, lane, &ones, &ZERO_PIECE)?;
                self.graph().register(&active)
            })
            .collect()
    }

    /// Move the elements at the start of `source` to the selected lanes. The
    /// other lanes are not defined.
    fn expand(&mut self, source: &[Id], conditions: &[Bit], lane: u32) -> Inline<Vec<Id>> {
        let active = self.condition_bytes(conditions, 1)?;
        let graph = self.graph();
        let mut positions = Vec::new();
        let mut before: Option<Id> = None;
        for active in active {
            let mut counts = graph.running_counts(active, conditions.len().min(16));
            if let Some(before) = before {
                counts.inclusive = graph.sum(1, counts.inclusive, before);
                counts.exclusive = graph.sum(1, counts.exclusive, before);
            }
            before = Some(graph.duplicate(1, counts.inclusive, 15));
            positions.push(counts.exclusive);
        }
        (0..source.len())
            .map(|piece| {
                let position = positions[piece / lane as usize];
                let part = piece % lane as usize;
                let index = graph.bytes_of_lanes(position, part, lane);
                Ok(graph.table(source, index))
            })
            .collect()
    }

    /// Move the selected elements of `source` to the start of the result.
    fn compress(&mut self, source: &[Id], conditions: &[Bit], lane: u32) -> Inline<Compressed> {
        if conditions.len() > 16 {
            return self.compress_groups(source, conditions, lane);
        }
        let active = self.condition_bytes(conditions, 1)?;
        let &[active] = &active[..] else {
            return Err(NoInline);
        };
        let graph = self.graph();
        let lanes = conditions.len();
        let counts = graph.running_counts(active, lanes);
        let order = graph.packed_order(active, counts.exclusive, lanes);
        let total = graph.duplicate(1, counts.inclusive, lanes as u32 - 1);
        let numbers = graph.constant(std::array::from_fn(|index| index as u8));
        let present = graph.v3s(CMHI, 1, total, numbers);
        let mut result = Compressed {
            values: Vec::new(),
            present: Vec::new(),
        };
        for piece in 0..source.len() {
            let index = graph.bytes_of_lanes(order, piece, lane);
            result.values.push(graph.table(source, index));
            let lanes = graph.repeat_lanes(present, piece, lane);
            graph.set_mask_lane(lanes, lane as u8);
            result.present.push(lanes);
        }
        Ok(result)
    }

    /// The same for more than 16 elements. Each register is compressed on its
    /// own, and a second lookup closes the gaps between them. All counts are
    /// numbers of bytes.
    fn compress_groups(
        &mut self,
        source: &[Id],
        conditions: &[Bit],
        lane: u32,
    ) -> Inline<Compressed> {
        let active = self.condition_bytes(conditions, lane)?;
        if active.len() != source.len() || pieces(conditions.len() as u32 * lane) != active.len() {
            return Err(NoInline);
        }
        let graph = self.graph();
        let mut groups = Vec::new();
        // First result byte after each group, and the size of the gap that the
        // group leaves.
        let mut ends: Vec<Id> = Vec::new();
        let mut gaps = Vec::new();
        let sixteen = graph.splat(1, 16);
        for (source, active) in source.iter().zip(active) {
            let counts = graph.running_counts(active, 16);
            let order = graph.packed_order(active, counts.exclusive, 16);
            groups.push(graph.table(&[*source], order));
            let count = graph.duplicate(1, counts.inclusive, 15);
            gaps.push(graph.v3s(SUB, 1, sixteen, count));
            ends.push(match ends.last() {
                Some(end) => graph.sum(1, *end, count),
                None => count,
            });
        }
        let total = *ends.last().ok_or(NoInline)?;
        let mut result = Compressed {
            values: Vec::new(),
            present: Vec::new(),
        };
        for piece in 0..groups.len() {
            let numbers = graph.constant(std::array::from_fn(|index| (16 * piece + index) as u8));
            let mut index = numbers;
            for (end, gap) in ends.iter().zip(&gaps).take(groups.len() - 1) {
                let is_after = graph.v3s(CMHS, 1, numbers, *end);
                let gap = graph.and(is_after, *gap);
                index = graph.v3s(ADD, 1, index, gap);
            }
            result.values.push(graph.table(&groups, index));
            let present = graph.v3s(CMHI, 1, total, numbers);
            graph.set_mask_lane(present, lane as u8);
            result.present.push(present);
        }
        Ok(result)
    }
}

impl Graph {
    /// Count the set lanes of a byte mask, whose lanes from `lanes` on are zero.
    fn running_counts(&mut self, active: Id, lanes: usize) -> Counts {
        let one = self.splat(1, 1);
        let ones = self.and(active, one);
        let mut sums = ones;
        for distance in [1, 2, 4] {
            if distance < lanes {
                let below = self.shl(SHL, 8, sums, 8 * distance as u32);
                sums = self.sum(1, sums, below);
            }
        }
        if lanes > 8 {
            // Add the sum of the low half to the lanes of the high half.
            let mut of_low_half = [0xff; 16];
            of_low_half[8..].fill(7);
            let of_low_half = self.constant(of_low_half);
            let below = self.table(&[sums], of_low_half);
            sums = self.sum(1, sums, below);
        }
        Counts {
            inclusive: sums,
            exclusive: self.v3s(SUB, 1, sums, ones),
        }
    }

    /// Numbers of the lanes that a byte mask selects, in ascending order from
    /// lane 0 on. `below` has the number of selected lanes below each lane. The
    /// lanes after the last number are zero.
    fn packed_order(&mut self, active: Id, below: Id, lanes: usize) -> Id {
        // Each byte has the number of a lane in its low half and the distance
        // that it still has to move in its high half.
        let numbers = self.constant(std::array::from_fn(|index| index as u8 * 17));
        let below = self.shl(SHL, 1, below, 4);
        let state = self.v3s(SUB, 1, numbers, below);
        let mut state = self.and(state, active);
        let zero = self.zero();
        for step in 0..lanes.ilog2() {
            let bit = self.splat(1, 16 << step);
            let moves = self.v3s(CMTST, 1, state, bit);
            let stays = self.bitwise(BIC, state, moves);
            let moving = self.and(state, moves);
            let moved = self.extract(moving, zero, 1 << step);
            state = self.orr(stays, moved);
        }
        let low = self.splat(1, 15);
        self.and(state, low)
    }

    /// Part `part` of a vector that repeats each byte of `lanes` `lane` times.
    fn repeat_lanes(&mut self, lanes: Id, part: usize, lane: u32) -> Id {
        if lane == 1 && part == 0 {
            return lanes;
        }
        let first = part * (16 / lane) as usize;
        let pattern = self.constant(std::array::from_fn(|byte| {
            (first + byte / lane as usize) as u8
        }));
        self.table(&[lanes], pattern)
    }

    /// Part `part` of the byte indexes that belong to the lane numbers in the
    /// bytes of `lanes`.
    fn bytes_of_lanes(&mut self, lanes: Id, part: usize, lane: u32) -> Id {
        let repeated = self.repeat_lanes(lanes, part, lane);
        if lane == 1 {
            return repeated;
        }
        let first = self.shl(SHL, 1, repeated, lane.trailing_zeros());
        let offsets = self.constant(std::array::from_fn(|byte| (byte as u32 % lane) as u8));
        self.orr(first, offsets)
    }
}
