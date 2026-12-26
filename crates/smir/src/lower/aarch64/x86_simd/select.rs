//! Instruction selection for symbolic vectors and scalars.
//!
//! [`Graph::register`] turns a description of sixteen bytes into a node that
//! computes them, and [`Graph::scalar`] does the same for 64 bits. Both look for
//! the shortest known sequence: a register that already holds the value, a
//! permutation instruction, lane inserts, and finally a table lookup with a
//! constant index.

use super::encoding::{
    ADDP, ADDV, BIC, CMTST, REV32, REV64, SSHLL, TRN1, TRN2, UPPER, USHLL, UZP1, UZP2, ZIP1, ZIP2,
};
use super::graph::{
    ANY_PIECE, Bit, Bits, Byte, Graph, Id, Inline, NoInline, Op, Piece, X_AND, X_EOR, X_ORR,
    ZERO_BITS, constant_bits, constant_value,
};

/// `REV16 Vd.16B, Vn.16B`.
const REV16: u32 = 0x4e20_1800;
/// `ADDP Dd, Vn.2D`.
const ADDP_PAIR: u32 = 0x5ef1_b800;

/// One lane of a permutation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lane {
    Any,
    Zero,
    /// Lane of a V register.
    Of(Id, u8),
}

/// Operand of a permutation instruction. `None` is a register of zeros.
type Source = Option<Id>;

impl Lane {
    fn is(self, source: Source, index: usize) -> bool {
        match self {
            Lane::Any => true,
            Lane::Zero => source.is_none(),
            Lane::Of(id, from) => source == Some(id) && usize::from(from) == index,
        }
    }

    fn is_any_or_zero(self) -> bool {
        matches!(self, Lane::Any | Lane::Zero)
    }
}

/// Split `piece` into lanes of `lane` bytes. Constants other than zero do not
/// form lanes.
fn lanes(piece: &Piece, lane: usize) -> Option<Vec<Lane>> {
    piece
        .chunks_exact(lane)
        .map(|chunk| {
            let mut value = Lane::Any;
            for (offset, byte) in chunk.iter().enumerate() {
                let found = match *byte {
                    Byte::Any => continue,
                    Byte::Const(0) => Lane::Zero,
                    Byte::Const(_) => return None,
                    Byte::Of(id, from) => {
                        let start = usize::from(from).checked_sub(offset)?;
                        if start % lane != 0 {
                            return None;
                        }
                        Lane::Of(id, (start / lane) as u8)
                    }
                };
                if value == Lane::Any {
                    value = found;
                } else if value != found {
                    return None;
                }
            }
            Some(value)
        })
        .collect()
}

/// Nodes that `piece` takes bytes from, in the order of their first use.
fn sources(piece: &Piece) -> Vec<Id> {
    let mut found = Vec::new();
    for byte in piece {
        if let Byte::Of(id, _) = byte {
            if !found.contains(id) {
                found.push(*id);
            }
        }
    }
    found
}

/// Whether a register with the bytes `whole` can stand for `piece`.
fn matches(piece: &Piece, whole: &Piece) -> bool {
    piece
        .iter()
        .zip(whole)
        .all(|(wanted, actual)| *wanted == Byte::Any || wanted == actual)
}

/// Consecutive bits of a scalar that come from consecutive bits of a node.
#[derive(Clone, Copy, Debug)]
struct Run {
    at: u32,
    len: u32,
    id: Id,
    from: u32,
}

impl Graph {
    // ---------------------------------------------------------------------
    // Vectors
    // ---------------------------------------------------------------------

    /// The V register that holds `piece`.
    pub(super) fn register(&mut self, piece: &Piece) -> Inline<Id> {
        if let Some(id) = self.pieces.get(piece) {
            return Ok(*id);
        }
        let id = self.select_piece(piece)?;
        self.pieces.insert(*piece, id);
        Ok(id)
    }

    fn select_piece(&mut self, piece: &Piece) -> Inline<Id> {
        let sources = sources(piece);
        for id in &sources {
            if self.is_vector(*id) && matches(piece, &self.piece(*id)) {
                return Ok(*id);
            }
        }
        if sources.is_empty() {
            return Ok(self.constant(piece.map(|byte| match byte {
                Byte::Const(value) => value,
                _ => 0,
            })));
        }
        if let Some(id) = self.merge_scalar(piece, &sources) {
            return Ok(id);
        }
        if sources.iter().any(|id| self.as_mux(*id).is_some()) {
            return self.select_lanes_by_mask(piece);
        }
        if sources.iter().any(|id| !self.is_vector(*id)) {
            return self.insert_scalars(piece);
        }
        let has_constant = |byte: &Byte| matches!(byte, Byte::Const(1..));
        if piece.iter().any(has_constant) {
            let constant = self.constant(piece.map(|byte| match byte {
                Byte::Const(value) => value,
                _ => 0,
            }));
            let rest = self.register(&piece.map(|byte| match byte {
                Byte::Const(_) => Byte::Const(0),
                byte => byte,
            }))?;
            return Ok(self.orr(rest, constant));
        }
        self.permute(piece, &sources)
    }

    /// The result of a scalar floating-point instruction in front of the lanes of
    /// another register, if the instruction can write both.
    fn merge_scalar(&mut self, piece: &Piece, sources: &[Id]) -> Option<Id> {
        let [scalar, rest] = *sources else {
            return None;
        };
        if !self.is_vector(rest) {
            return None;
        }
        let computed = usize::from(self.node(scalar).merge?.computed);
        let mut merged = self.piece(rest);
        merged[..computed].copy_from_slice(&self.piece(scalar)[..computed]);
        if !matches(piece, &merged) {
            return None;
        }
        self.merged(scalar, rest)
    }

    /// A vector that contains lanes from X registers.
    fn insert_scalars(&mut self, piece: &Piece) -> Inline<Id> {
        let is_scalar = |graph: &Self, byte: &Byte| match byte {
            Byte::Of(id, _) => !graph.is_vector(*id),
            _ => false,
        };
        // Largest lane size for which every lane with a scalar byte is one field
        // of one X register.
        let field = |graph: &Self, chunk: &[Byte]| -> Option<Option<(Id, u8)>> {
            if !chunk.iter().any(|byte| is_scalar(graph, byte)) {
                return Some(None);
            }
            let (offset, first) =
                chunk
                    .iter()
                    .enumerate()
                    .find_map(|(offset, byte)| match byte {
                        Byte::Of(id, from) => Some((offset as u8, (*id, *from))),
                        _ => None,
                    })?;
            let (id, start) = (first.0, first.1.checked_sub(offset)?);
            let node_bytes = graph.node(id).bytes;
            let complete = chunk.iter().enumerate().all(|(index, byte)| {
                let from = start + index as u8;
                match byte {
                    Byte::Any => true,
                    Byte::Const(0) => from >= node_bytes,
                    byte => *byte == Byte::Of(id, from),
                }
            });
            (complete && !graph.is_vector(id)).then_some(Some((id, start)))
        };
        let mut found = None;
        for lane in [8usize, 4, 2, 1] {
            let fields: Option<Vec<_>> = piece
                .chunks_exact(lane)
                .map(|chunk| field(self, chunk))
                .collect();
            if let Some(fields) = fields {
                found = Some((lane, fields));
                break;
            }
        }
        let (lane, fields) = found.ok_or(NoInline)?;
        let size = lane as u32;
        let values: Vec<Option<Id>> = fields
            .iter()
            .map(|field| {
                field.map(|(id, start)| {
                    if start == 0 {
                        id
                    } else {
                        self.ubfx(id, 8 * u32::from(start), 8 * size)
                    }
                })
            })
            .collect();
        let mut rest = *piece;
        for (index, value) in values.iter().enumerate() {
            if value.is_some() {
                rest[index * lane..(index + 1) * lane].fill(Byte::Any);
            }
        }
        let first = values.iter().flatten().next().copied().ok_or(NoInline)?;
        let is_splat = values.iter().enumerate().all(|(index, value)| match value {
            Some(value) => *value == first,
            None => rest[index * lane..(index + 1) * lane]
                .iter()
                .all(|byte| *byte == Byte::Any),
        });
        if is_splat && values.iter().flatten().count() > 1 {
            return Ok(self.duplicate(size, first, 0));
        }
        let mut next = 0;
        let mut result = if rest[lane..]
            .iter()
            .all(|byte| matches!(byte, Byte::Any | Byte::Const(0)))
            && values[0].is_some()
        {
            // FMOV clears the rest of the register.
            next = 1;
            let bytes = size.max(4);
            let low = if size < 4 {
                self.ubfx(first, 0, 8 * size)
            } else {
                first
            };
            let word = if bytes == 8 { 0x9e67_0000 } else { 0x1e27_0000 };
            let id = self.vector(word, &[low]);
            self.set_bytes(id, size as u8);
            id
        } else if rest.iter().all(|byte| *byte == Byte::Any) {
            self.duplicate(size, first, 0)
        } else {
            self.register(&rest)?
        };
        for (index, value) in values.iter().enumerate().skip(next) {
            if let Some(value) = value {
                result = self.insert(size, result, index as u32, *value, 0);
            }
        }
        Ok(result)
    }

    /// A vector that contains lanes selected by a condition.
    fn select_lanes_by_mask(&mut self, piece: &Piece) -> Inline<Id> {
        for lane in [8usize, 4, 2, 1] {
            let conditions: Option<Vec<Option<Bit>>> = piece
                .chunks_exact(lane)
                .map(|chunk| self.lane_condition(chunk))
                .collect();
            let Some(conditions) = conditions else {
                continue;
            };
            let (mut on, mut off, mut rest) = (ANY_PIECE, ANY_PIECE, *piece);
            for index in 0..16 {
                if conditions[index / lane].is_none() {
                    continue;
                }
                rest[index] = Byte::Any;
                let Byte::Of(id, from) = piece[index] else {
                    // The lane does not depend on the condition here.
                    on[index] = piece[index];
                    off[index] = piece[index];
                    continue;
                };
                let Some(mux) = self.as_mux(id) else {
                    on[index] = piece[index];
                    off[index] = piece[index];
                    continue;
                };
                let range = 8 * usize::from(from)..8 * usize::from(from) + 8;
                let on_bits: Vec<Bit> = mux.on[range.clone()].to_vec();
                let off_bits: Vec<Bit> = mux.off[range].to_vec();
                on[index] = self.byte_of_bits(&on_bits).ok_or(NoInline)?;
                off[index] = self.byte_of_bits(&off_bits).ok_or(NoInline)?;
            }
            let selected = self.masked(&conditions, lane as u32, &on, &off)?;
            if rest.iter().all(|byte| *byte == Byte::Any) {
                return Ok(selected);
            }
            for (index, byte) in rest.iter_mut().enumerate() {
                if conditions[index / lane].is_some() {
                    *byte = Byte::Of(selected, index as u8);
                }
            }
            return self.register(&rest);
        }
        Err(NoInline)
    }

    /// The condition that selects a lane, `Some(None)` if it has none, or
    /// `None` if there is more than one.
    fn lane_condition(&self, chunk: &[Byte]) -> Option<Option<Bit>> {
        let mut found = None;
        for byte in chunk {
            let Byte::Of(id, _) = byte else { continue };
            let Some(mux) = self.as_mux(*id) else {
                continue;
            };
            match found {
                None => found = Some(mux.condition),
                Some(condition) if condition == mux.condition => {}
                Some(_) => return None,
            }
        }
        Some(found)
    }

    /// Lanes of `on` where the condition holds, lanes of `off` elsewhere.
    pub(super) fn masked(
        &mut self,
        conditions: &[Option<Bit>],
        lane: u32,
        on: &Piece,
        off: &Piece,
    ) -> Inline<Id> {
        let zero = |piece: &Piece| {
            piece
                .iter()
                .all(|byte| matches!(byte, Byte::Any | Byte::Const(0)))
        };
        let ones = |piece: &Piece| {
            piece
                .iter()
                .all(|byte| matches!(byte, Byte::Any | Byte::Const(0xff)))
        };
        let mask = self.lane_mask(conditions, lane)?;
        if zero(off) {
            if ones(on) {
                return Ok(mask);
            }
            let on = self.register(on)?;
            return Ok(self.and(on, mask));
        }
        if zero(on) {
            let off = self.register(off)?;
            return Ok(self.bitwise(BIC, off, mask));
        }
        let on = self.register(on)?;
        let off = self.register(off)?;
        Ok(self.select(mask, on, off))
    }

    /// All ones in every lane whose condition is set and zero in the others.
    /// Lanes without a condition can have any value.
    pub(super) fn lane_mask(&mut self, conditions: &[Option<Bit>], lane: u32) -> Inline<Id> {
        let bits: Vec<Option<(Id, u32)>> = conditions
            .iter()
            .map(|condition| match condition {
                None => Ok(None),
                Some(Bit::Of(id, bit)) => Ok(Some((*id, u32::from(*bit)))),
                Some(Bit::Const(_)) => Err(NoInline),
            })
            .collect::<Inline<_>>()?;
        let (id, _) = bits.iter().flatten().next().copied().ok_or(NoInline)?;
        if self.is_vector(id) {
            // Bring the byte with the condition to the top of its lane.
            let mut piece = ANY_PIECE;
            for (index, bit) in bits.iter().enumerate() {
                let Some((id, bit)) = bit else { continue };
                if bit % 8 != 7 || !self.is_vector(*id) {
                    return Err(NoInline);
                }
                piece[(index + 1) * lane as usize - 1] = Byte::Of(*id, (bit / 8) as u8);
            }
            let signs = self.register(&piece)?;
            // Only the top byte of each lane is known to be a mask byte.
            return Ok(self.sign_mask(lane, signs));
        }
        if self.as_mux(id).is_some() || bits.iter().flatten().any(|(other, _)| *other != id) {
            return Err(NoInline);
        }
        let positions = || bits.iter().flatten().map(|(_, bit)| *bit);
        let (low, high) = (
            positions().min().unwrap_or(0),
            positions().max().unwrap_or(0),
        );
        // Test one bit of the same scalar in every lane.
        let source = if high < 8 * lane {
            Some((self.duplicate(lane, id, 0), 0))
        } else if high - low < 8 * lane {
            let field = self.ubfx(id, low, high - low + 1);
            Some((self.duplicate(lane, field, 0), low))
        } else {
            None
        };
        if let Some((source, low)) = source {
            let mut tests = [0u8; 16];
            for (index, bit) in bits.iter().enumerate() {
                if let Some((_, bit)) = bit {
                    let start = index * lane as usize;
                    let value = 1u64 << (bit - low);
                    tests[start..start + lane as usize]
                        .copy_from_slice(&value.to_le_bytes()[..lane as usize]);
                }
            }
            let tests = self.constant(tests);
            return Ok(self.v3s(CMTST, lane, source, tests));
        }
        if lane != 1 {
            return Err(NoInline);
        }
        // Sixteen byte lanes need two bytes of the scalar.
        let first = low / 8 * 8;
        let field = self.ubfx(id, first, 64 - first);
        let register = self.vector(0x9e67_0000, &[field]);
        self.set_bytes(register, 8);
        let mut bytes = ANY_PIECE;
        let mut tests = [0u8; 16];
        for (index, bit) in bits.iter().enumerate() {
            if let Some((_, bit)) = bit {
                bytes[index] = Byte::Of(register, ((bit - first) / 8) as u8);
                tests[index] = 1 << (bit % 8);
            }
        }
        let source = self.register(&bytes)?;
        let tests = self.constant(tests);
        Ok(self.v3s(CMTST, 1, source, tests))
    }

    // ---------------------------------------------------------------------
    // Permutations
    // ---------------------------------------------------------------------

    /// A vector whose bytes come from V registers or are zero.
    fn permute(&mut self, piece: &Piece, sources: &[Id]) -> Inline<Id> {
        if let Some(id) = self.widen(piece)? {
            return Ok(id);
        }
        for lane in [8, 4, 2, 1] {
            let Some(lanes) = lanes(piece, lane) else {
                continue;
            };
            if let Some(id) = self.single_permutation(&lanes, lane as u32, sources) {
                return Ok(id);
            }
        }
        for lane in [8, 4, 2, 1] {
            let Some(lanes) = lanes(piece, lane) else {
                continue;
            };
            if let Some(id) = self.insert_lanes(&lanes, lane as u32, sources) {
                return Ok(id);
            }
        }
        if let Some(id) = self.blend(piece, sources) {
            return Ok(id);
        }
        self.look_up(piece, sources)
    }

    /// Zero or sign extension of consecutive lanes.
    fn widen(&mut self, piece: &Piece) -> Inline<Option<Id>> {
        let Some(Byte::Of(source, start)) = piece.iter().copied().find(|b| *b != Byte::Any) else {
            return Ok(None);
        };
        if piece[0] != Byte::Of(source, start) {
            return Ok(None);
        }
        for (narrow, factor) in [(4, 2), (2, 4), (1, 8), (2, 2), (1, 4), (1, 2)] {
            let wide = narrow * factor;
            let first = usize::from(start) / narrow;
            // The source lanes have to be a complete half, quarter or eighth of
            // the register.
            if usize::from(start) % (16 / factor) != 0 {
                continue;
            }
            let low_bytes_match = piece.iter().enumerate().all(|(index, byte)| {
                index % wide >= narrow
                    || *byte
                        == Byte::Of(
                            source,
                            ((first + index / wide) * narrow + index % wide) as u8,
                        )
            });
            if !low_bytes_match {
                continue;
            }
            let upper = |fill: &dyn Fn(usize) -> Byte| {
                piece
                    .iter()
                    .enumerate()
                    .all(|(index, byte)| index % wide < narrow || *byte == fill(index / wide))
            };
            let signed = if upper(&|_| Byte::Const(0)) {
                false
            } else {
                let signs = self.sign_bytes(source);
                let top = |lane: usize| Byte::Of(signs, ((first + lane + 1) * narrow - 1) as u8);
                if !upper(&top) {
                    continue;
                }
                true
            };
            return Ok(Some(
                self.widen_lanes(source, first, narrow, factor, signed),
            ));
        }
        Ok(None)
    }

    /// Extend lanes `first..` of `narrow` bytes to `factor` times their size.
    /// `first` is a multiple of the number of lanes in the result.
    fn widen_lanes(
        &mut self,
        source: Id,
        first: usize,
        narrow: usize,
        factor: usize,
        signed: bool,
    ) -> Id {
        let half = 8 / narrow;
        let upper = first / half;
        let base = if signed { SSHLL } else { USHLL };
        let word = if upper != 0 { base | UPPER } else { base };
        let wide = self.shl(word, narrow as u32, source, 0);
        if factor == 2 {
            return wide;
        }
        self.widen_lanes(wide, first % half, 2 * narrow, factor / 2, signed)
    }

    /// A permutation that one instruction can do.
    fn single_permutation(&mut self, lanes: &[Lane], lane: u32, sources: &[Id]) -> Option<Id> {
        let count = lanes.len();
        let half = count / 2;
        let has_zero = lanes.contains(&Lane::Zero);

        if let [source] = *sources {
            let index = lanes.iter().find_map(|lane| match lane {
                Lane::Of(_, index) => Some(usize::from(*index)),
                _ => None,
            })?;
            if lanes.iter().all(|lane| lane.is(Some(source), index)) {
                return Some(self.duplicate(lane, source, index as u32));
            }
            if lanes[1..].iter().all(|lane| lane.is_any_or_zero()) && lanes[0] != Lane::Zero {
                // DUP to a scalar register clears the rest.
                let imm5 = (index as u32 * 2 + 1) * lane;
                let id = self.v2(0x5e00_0400 | (imm5 << 16), source);
                self.set_bytes(id, lane as u8);
                return Some(id);
            }
            if !has_zero {
                for (word, group) in [(REV64, 8), (REV32, 4), (REV16, 2)] {
                    let last = group / lane as usize;
                    if last >= 2
                        && lanes
                            .iter()
                            .enumerate()
                            .all(|(index, lane)| lane.is(Some(source), index ^ (last - 1)))
                    {
                        return Some(self.v2s(word, lane, source));
                    }
                }
            }
        }

        let pairs: Vec<(Source, Source)> = match (sources, has_zero) {
            ([a], false) => vec![(Some(*a), Some(*a))],
            ([a], true) => vec![(Some(*a), None), (None, Some(*a))],
            ([a, b], false) => vec![(Some(*a), Some(*b)), (Some(*b), Some(*a))],
            _ => return None,
        };
        let interleaved = |pair: (Source, Source), from: &dyn Fn(usize) -> usize| {
            lanes.iter().enumerate().all(|(index, lane)| {
                lane.is(
                    if index % 2 == 0 { pair.0 } else { pair.1 },
                    from(index / 2),
                )
            })
        };
        let concatenated = |pair: (Source, Source), from: &dyn Fn(usize) -> usize| {
            lanes.iter().enumerate().all(|(index, lane)| {
                lane.is(
                    if index < half { pair.0 } else { pair.1 },
                    from(index % half),
                )
            })
        };
        for pair in pairs {
            let word = if interleaved(pair, &|index| index) {
                Some(ZIP1)
            } else if interleaved(pair, &|index| index + half) {
                Some(ZIP2)
            } else if concatenated(pair, &|index| 2 * index) {
                Some(UZP1)
            } else if concatenated(pair, &|index| 2 * index + 1) {
                Some(UZP2)
            } else if interleaved(pair, &|index| 2 * index) {
                Some(TRN1)
            } else if interleaved(pair, &|index| 2 * index + 1) {
                Some(TRN2)
            } else {
                None
            };
            if let Some(word) = word {
                let (n, m) = (self.source(pair.0), self.source(pair.1));
                return Some(self.v3s(word, lane, n, m));
            }
            for shift in 1..count {
                let is_window = lanes.iter().enumerate().all(|(index, lane)| {
                    let from = index + shift;
                    if from < count {
                        lane.is(pair.0, from)
                    } else {
                        lane.is(pair.1, from - count)
                    }
                });
                if is_window {
                    let (n, m) = (self.source(pair.0), self.source(pair.1));
                    return Some(self.extract(n, m, shift as u32 * lane));
                }
            }
        }
        None
    }

    fn source(&mut self, source: Source) -> Id {
        match source {
            Some(id) => id,
            None => self.zero(),
        }
    }

    /// Replace one lane of a register, or two if lanes are at least 4 bytes.
    fn insert_lanes(&mut self, lanes: &[Lane], lane: u32, sources: &[Id]) -> Option<Id> {
        let limit = if lane >= 4 { 2 } else { 1 };
        let moved = |base: Id| -> Vec<usize> {
            (0..lanes.len())
                .filter(|index| !lanes[*index].is(Some(base), *index))
                .collect()
        };
        let (base, moved) = sources
            .iter()
            .map(|source| (*source, moved(*source)))
            .min_by_key(|(source, moved)| (moved.len(), Some(*source) != self.destination))?;
        // Several zero lanes are one AND.
        let zeros = moved
            .iter()
            .filter(|index| lanes[**index] == Lane::Zero)
            .count();
        if moved.len() > limit || (zeros == moved.len() && zeros > 0) {
            return None;
        }
        let mut result = base;
        for index in moved {
            let (from, from_lane) = match lanes[index] {
                Lane::Of(id, from) => (id, from),
                _ => (self.zero(), 0),
            };
            result = self.insert(lane, result, index as u32, from, u32::from(from_lane));
        }
        Some(result)
    }

    /// Bytes that keep their position, from one or two registers.
    fn blend(&mut self, piece: &Piece, sources: &[Id]) -> Option<Id> {
        let in_place = piece.iter().enumerate().all(|(index, byte)| match byte {
            Byte::Of(_, from) => usize::from(*from) == index,
            _ => true,
        });
        if !in_place {
            return None;
        }
        let first = sources[0];
        let mask = self.constant(piece.map(|byte| match byte {
            Byte::Of(id, _) if id == first => 0xff,
            _ => 0,
        }));
        let has_zero = piece.contains(&Byte::Const(0));
        match (sources, has_zero) {
            ([source], _) => Some(self.and(*source, mask)),
            ([on, off], false) => Some(self.select(mask, *on, *off)),
            _ => None,
        }
    }

    /// Table lookups with constant indexes.
    fn look_up(&mut self, piece: &Piece, sources: &[Id]) -> Inline<Id> {
        if sources.len() > 2 {
            // Combine the first two registers with the others.
            let of = |ids: &[Id]| {
                piece.map(|byte| match byte {
                    Byte::Of(id, _) if !ids.contains(&id) => Byte::Const(0),
                    byte => byte,
                })
            };
            let left = self.register(&of(&sources[..2]))?;
            let right = self.register(&of(&sources[2..]))?;
            return Ok(self.orr(left, right));
        }
        let index = self.constant(piece.map(|byte| match byte {
            Byte::Of(id, from) if id == sources[0] => from,
            Byte::Of(_, from) => 16 + from,
            _ => 0xff,
        }));
        Ok(self.table(sources, index))
    }

    // ---------------------------------------------------------------------
    // Scalars
    // ---------------------------------------------------------------------

    /// The X register that holds `bits`.
    pub(super) fn scalar(&mut self, bits: &Bits) -> Inline<Id> {
        if let Some(id) = self.scalars.get(bits) {
            return Ok(*id);
        }
        let id = self.select_scalar(bits)?;
        self.scalars.insert(*bits, id);
        Ok(id)
    }

    fn select_scalar(&mut self, bits: &Bits) -> Inline<Id> {
        if let Some(value) = constant_value(bits) {
            return Ok(self.imm(value));
        }
        let first = bits.iter().find_map(|bit| match bit {
            Bit::Of(id, _) => Some(*id),
            Bit::Const(_) => None,
        });
        let first = first.ok_or(NoInline)?;
        if !self.is_vector(first) && *bits == self.bits(first) && self.as_mux(first).is_none() {
            return Ok(first);
        }
        let is_untracked =
            |bit: &Bit| matches!(bit, Bit::Of(id, _) if self.node(*id).op == Op::OtherFlags);
        if bits.iter().any(is_untracked) {
            return Err(NoInline);
        }
        let is_mux = |graph: &Self, bit: &Bit| match bit {
            Bit::Of(id, _) => graph.as_mux(*id).is_some(),
            Bit::Const(_) => false,
        };
        if bits.iter().any(|bit| is_mux(self, bit)) {
            return self.select_by_condition(bits);
        }
        if let Some(id) = self.sign_extended(bits)? {
            return Ok(id);
        }

        // Single bits of vector lanes are a comparison mask.
        let singles: Vec<(u32, Id, u32)> = (0..64)
            .filter_map(|at| match bits[at] {
                Bit::Of(id, from) if self.is_vector(id) => {
                    let continues = |other: usize, step: i32| {
                        bits.get(other) == Some(&Bit::Of(id, (i32::from(from) + step) as u8))
                    };
                    let alone =
                        !(at > 0 && from > 0 && continues(at - 1, -1)) && !continues(at + 1, 1);
                    alone.then_some((at as u32, id, u32::from(from)))
                }
                _ => None,
            })
            .collect();
        if singles.len() > 2 {
            let mut rest = *bits;
            for (at, ..) in &singles {
                rest[*at as usize] = Bit::Const(false);
            }
            let mask = self.move_mask(&singles)?;
            if rest == ZERO_BITS {
                return Ok(mask);
            }
            let rest = self.scalar(&rest)?;
            return Ok(self.x3(X_ORR, rest, mask));
        }

        let mut constant = 0;
        let mut runs: Vec<Run> = Vec::new();
        for (at, bit) in (0u32..).zip(bits) {
            match *bit {
                Bit::Const(value) => constant |= u64::from(value) << at,
                Bit::Of(id, from) => {
                    let from = u32::from(from);
                    if let Some(run) = runs.last_mut() {
                        if run.id == id && run.at + run.len == at && run.from + run.len == from {
                            run.len += 1;
                            continue;
                        }
                    }
                    runs.push(Run {
                        at,
                        len: 1,
                        id,
                        from,
                    });
                }
            }
        }
        if runs.len() > 8 {
            return Err(NoInline);
        }
        let mut result = None;
        for run in runs {
            let (source, from) = self.scalar_field(run)?;
            result = Some(match result {
                None if from == 0 => self.ubfiz(source, run.at, run.len),
                _ => {
                    let field = self.ubfx(source, from, run.len);
                    match result {
                        None => self.ubfiz(field, run.at, run.len),
                        Some(result) => self.or_shifted(result, field, run.at),
                    }
                }
            });
        }
        let result = result.ok_or(NoInline)?;
        if constant == 0 {
            return Ok(result);
        }
        let constant = self.imm(constant);
        Ok(self.x3(X_ORR, result, constant))
    }

    /// The X register and first bit of the field of `run`.
    fn scalar_field(&mut self, run: Run) -> Inline<(Id, u32)> {
        if !self.is_vector(run.id) {
            return Ok((run.id, run.from));
        }
        let (first, last) = (run.from, run.from + run.len - 1);
        let lane = [1u32, 2, 4, 8]
            .into_iter()
            .find(|lane| first / (8 * lane) == last / (8 * lane));
        let lane = lane.ok_or(NoInline)?;
        let index = first / (8 * lane);
        Ok((self.umov(lane, run.id, index), first - 8 * lane * index))
    }

    /// A field that is sign-extended to 64 or to 32 bits.
    fn sign_extended(&mut self, bits: &Bits) -> Inline<Option<Id>> {
        let Bit::Of(id, from) = bits[0] else {
            return Ok(None);
        };
        let consecutive = |bit: usize| {
            usize::from(from) + bit < 128 && bits[bit] == Bit::Of(id, from + bit as u8)
        };
        let len = (1..64).take_while(|bit| consecutive(*bit)).count() + 1;
        let top = bits[len - 1];
        let end = (len..64).take_while(|bit| bits[*bit] == top).count() + len;
        let zero_above = bits[end..].iter().all(|bit| *bit == Bit::Const(false));
        if end == len || !matches!(end, 32 | 64) || !zero_above {
            return Ok(None);
        }
        let run = Run {
            at: 0,
            len: len as u32,
            id,
            from: u32::from(from),
        };
        let lane = run.len / 8;
        let aligned = run.len % 8 == 0 && run.from % run.len == 0;
        let extended = if self.is_vector(id) && matches!(lane, 1 | 2 | 4) && aligned {
            self.smov(lane, id, run.from / run.len)
        } else {
            let (source, from) = self.scalar_field(run)?;
            self.sbfx(source, from, run.len)
        };
        Ok(Some(self.ubfx_to(extended, end as u32)))
    }

    /// The low `end` bits of `id`.
    fn ubfx_to(&mut self, id: Id, end: u32) -> Id {
        if end == 64 { id } else { self.ubfx(id, 0, end) }
    }

    /// A scalar that depends on one condition.
    fn select_by_condition(&mut self, bits: &Bits) -> Inline<Id> {
        let mut condition = None;
        let (mut on, mut off) = (*bits, *bits);
        for (index, bit) in bits.iter().enumerate() {
            let Bit::Of(id, from) = *bit else { continue };
            let Some(mux) = self.as_mux(id) else { continue };
            if condition.is_some_and(|condition| condition != mux.condition) {
                return Err(NoInline);
            }
            condition = Some(mux.condition);
            on[index] = mux.on[usize::from(from)];
            off[index] = mux.off[usize::from(from)];
        }
        let condition = condition.ok_or(NoInline)?;
        let mask = self.scalar(&[condition; 64])?;
        let off_id = self.scalar(&off)?;
        if on == constant_bits(u64::MAX) && off == ZERO_BITS {
            return Ok(mask);
        }
        let on_id = self.scalar(&on)?;
        if off == ZERO_BITS {
            return Ok(self.x3(X_AND, on_id, mask));
        }
        let changed = self.x3(X_EOR, on_id, off_id);
        let changed = self.x3(X_AND, changed, mask);
        Ok(self.x3(X_EOR, changed, off_id))
    }

    /// Collect single bits of vector registers: bit `from` of `id` becomes bit
    /// `at` of the result.
    fn move_mask(&mut self, bits: &[(u32, Id, u32)]) -> Inline<Id> {
        // Lane size that puts every bit at the top of its lane.
        let lane = [8u32, 4, 2, 1]
            .into_iter()
            .find(|lane| bits.iter().all(|(_, _, from)| (from + 1) % (8 * lane) == 0));
        let mut lane = lane.ok_or(NoInline)?;
        let mut masks: Vec<Vec<Option<(u32, Id, u32)>>> = Vec::new();
        // Group the bits by register, in the order of their positions.
        let count = (16 / lane) as usize;
        for bit in bits {
            let index = ((bit.2 + 1) / (8 * lane) - 1) as usize;
            let position = masks.iter().position(|lanes| {
                lanes
                    .iter()
                    .flatten()
                    .next()
                    .is_some_and(|other| other.1 == bit.1)
                    && lanes[index].is_none()
            });
            let group = match position {
                Some(position) => &mut masks[position],
                None => {
                    masks.push(vec![None; count]);
                    masks.last_mut().ok_or(NoInline)?
                }
            };
            group[index] = Some(*bit);
        }
        // Registers of masks with the result position of each lane.
        let mut registers: Vec<(Id, Vec<Option<u32>>)> = masks
            .into_iter()
            .map(|lanes| {
                let id = lanes.iter().flatten().next().map_or(0, |bit| bit.1);
                (id, lanes.iter().map(|bit| bit.map(|bit| bit.0)).collect())
            })
            .collect();
        while registers.len() > 1 && lane > 1 {
            // The upper half of a lane keeps its top bit.
            lane /= 2;
            registers = registers
                .chunks(2)
                .map(|pair| {
                    let (first, second) = (&pair[0], pair.get(1));
                    let mut positions = first.1.clone();
                    let other = match second {
                        Some((id, others)) => {
                            positions.extend(others);
                            *id
                        }
                        None => {
                            positions.extend(vec![None; first.1.len()]);
                            first.0
                        }
                    };
                    let id = self.v3s(UZP2, lane, first.0, other);
                    if u32::from(self.node(first.0).mask_lane) >= 2 * lane
                        && u32::from(self.node(other).mask_lane) >= 2 * lane
                    {
                        self.nodes[id as usize].mask_lane = lane as u8;
                    }
                    (id, positions)
                })
                .collect();
        }
        if let Some((field, lowest, len)) = self.collect_registers(&registers, lane) {
            return Ok(self.ubfiz(field, lowest, len));
        }
        let mut result = None;
        for (id, positions) in registers {
            let lowest = positions.iter().flatten().copied().min().unwrap_or(0);
            let highest = positions.iter().flatten().copied().max().unwrap_or(0);
            let field = self.collect_lanes(id, lane, &positions, lowest, highest)?;
            result = Some(match result {
                None => self.ubfiz(field, lowest, highest - lowest + 1),
                Some(result) => self.or_shifted(result, field, lowest),
            });
        }
        result.ok_or(NoInline)
    }

    /// Sixteen bytes of each of several registers to consecutive bits. Returns the
    /// register with these bits, the result position of the first one and their
    /// number.
    fn collect_registers(
        &mut self,
        registers: &[(Id, Vec<Option<u32>>)],
        lane: u32,
    ) -> Option<(Id, u32, u32)> {
        if lane != 1 || !(2..=4).contains(&registers.len()) {
            return None;
        }
        let positions = || {
            let positions = registers.iter().flat_map(|(_, positions)| positions);
            (0u32..).zip(positions)
        };
        let (index, first) = positions().find_map(|(index, at)| Some((index, (*at)?)))?;
        let lowest = first.checked_sub(index)?;
        let count = 16 * registers.len() as u32;
        let is_consecutive =
            positions().all(|(index, at)| at.is_none_or(|at| at == lowest + index));
        if !is_consecutive || lowest + count > 64 {
            return None;
        }
        let mut sums: Vec<Id> = registers
            .iter()
            .map(|(id, positions)| {
                let weights = std::array::from_fn(|index| match positions[index] {
                    Some(_) => 1 << (index % 8),
                    None => 0,
                });
                let (signs, weights) = (self.sign_mask(1, *id), self.constant(weights));
                self.and(signs, weights)
            })
            .collect();
        // Each sum halves the number of bytes, down to one for eight bits.
        for _ in 0..3 {
            sums = sums
                .chunks(2)
                .map(|pair| self.v3s(ADDP, 1, pair[0], pair[pair.len() - 1]))
                .collect();
        }
        let bytes = if count > 32 { 8 } else { 4 };
        Some((self.umov(bytes, sums[0], 0), lowest, count))
    }

    /// Set bit `positions[n] - lowest` of the result if lane n of `id` is
    /// negative.
    fn collect_lanes(
        &mut self,
        id: Id,
        lane: u32,
        positions: &[Option<u32>],
        lowest: u32,
        highest: u32,
    ) -> Inline<Id> {
        let signs = self.sign_mask(lane, id);
        let span = highest - lowest;
        if span < 8 * lane {
            let mut weights = [0u8; 16];
            for (index, position) in positions.iter().enumerate() {
                if let Some(position) = position {
                    let value = 1u64 << (position - lowest);
                    let start = index * lane as usize;
                    weights[start..start + lane as usize]
                        .copy_from_slice(&value.to_le_bytes()[..lane as usize]);
                }
            }
            let weights = self.constant(weights);
            let bits = self.and(signs, weights);
            let sum = if lane == 8 {
                self.v2(ADDP_PAIR, bits)
            } else {
                self.v2s(ADDV, lane, bits)
            };
            let bytes = (span + 1).div_ceil(8) as u8;
            let result = self.umov(lane.max(4), sum, 0);
            self.set_bytes(result, bytes);
            return Ok(result);
        }
        // Sixteen bytes to sixteen consecutive bits.
        let consecutive = positions
            .iter()
            .enumerate()
            .all(|(index, position)| position.is_none_or(|at| at == lowest + index as u32));
        if lane != 1 || !consecutive {
            return Err(NoInline);
        }
        let weights = self.constant(std::array::from_fn(|index| {
            if positions[index].is_some() {
                1 << (index % 8)
            } else {
                0
            }
        }));
        let mut bits = self.and(signs, weights);
        for _ in 0..3 {
            bits = self.v3s(ADDP, 1, bits, bits);
        }
        Ok(self.umov(2, bits, 0))
    }
}
