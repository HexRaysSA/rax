//! Moves of lanes within and between vectors, exchange networks and table
//! lookups. The placement of every block is fixed unless a scalar selects it.
use super::*;
use VecElementType::{I8, I16};

/// Exchange network over a pair of vectors.
struct Network {
    from: [VReg; 2],
    to: [VReg; 2],
    deal: bool,
}

impl Network {
    /// The operation for each block of both results, if the network with these
    /// distances only needs one for every block.
    fn moves(&self, distances: u32) -> Option<Vec<Move>> {
        let mut steps: Vec<u32> = (0..7).filter(|bit| distances >> bit & 1 != 0).collect();
        if self.deal {
            steps.reverse();
        }
        // The position of each byte of the results among those of both sources.
        let mut order = [0, 1].map(|line| std::array::from_fn::<_, 128, _>(|n| 128 * line + n));
        for bit in steps {
            let distance = 1 << bit;
            for n in (0..128).filter(|n| n & distance == 0) {
                let [first, second] = &mut order;
                std::mem::swap(&mut first[n + distance], &mut second[n]);
            }
        }
        let blocks = order.as_flattened().chunks_exact(16);
        blocks.map(Move::find).collect()
    }
}

/// One operation that puts the bytes of up to two blocks in another order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Move {
    Block(usize),
    /// Lanes of this width from the low or the high halves in turn.
    Zip(u8, bool, [usize; 2]),
    /// Even or odd lanes of the first block and then of the second.
    Gather(u8, bool, [usize; 2]),
}

impl Move {
    /// The operation for a block with the given bytes of the sources.
    fn find(bytes: &[usize]) -> Option<Self> {
        let first = bytes[0] / 16;
        let last = bytes[15] / 16;
        let is = |from: &dyn Fn(usize) -> usize| (0..16).all(|n| bytes[n] == from(n));
        if is(&|n| 16 * first + n) {
            return Some(Self::Block(first));
        }
        for width in [1, 2, 4, 8] {
            let (bits, lanes) = (8 * width as u8, 16 / width);
            // Block and lane that a lane of the result comes from.
            for high in [false, true] {
                let start = if high { lanes / 2 } else { 0 };
                let sources = [first, last];
                if is(&|n| {
                    let (lane, byte) = (n / width, n % width);
                    16 * sources[lane % 2] + (start + lane / 2) * width + byte
                }) {
                    return Some(Self::Zip(bits, high, sources));
                }
                if width < 8
                    && is(&|n| {
                        let (lane, byte) = (n / width, n % width);
                        let from = 2 * (lane % (lanes / 2)) + usize::from(high);
                        16 * sources[2 * lane / lanes] + from * width + byte
                    })
                {
                    return Some(Self::Gather(bits, high, sources));
                }
            }
        }
        None
    }

    fn emit(self, k: &mut Kernel, source: impl Fn(&mut Kernel, usize) -> V) -> V {
        match self {
            Self::Block(block) => source(k, block),
            Self::Zip(bits, high, blocks) => {
                let [a, b] = blocks.map(|block| source(k, block));
                if high {
                    k.zip_high(bits, a, b)
                } else {
                    k.zip_low(bits, a, b)
                }
            }
            Self::Gather(bits, odd, blocks) => {
                let [a, b] = blocks.map(|block| source(k, block));
                k.gather(bits, odd, a, b)
            }
        }
    }
}

/// One block of 64 bytes that start at byte 0 or 64 of a line.
fn half_line(k: &mut Kernel, table: usize, start: Scalar, block: usize) -> V {
    match start {
        Scalar::Constant(bytes) => k.load(table, bytes as usize / 16 + block),
        Scalar::Cell(start) => k.window(table, start, block),
    }
}

fn narrow(elem: VecElementType) -> Option<u8> {
    matches!(elem, I8 | I16).then(|| element(elem)).flatten()
}

impl<H: Host> Compiler<'_, H> {
    fn unpack(
        &mut self,
        dst: [VReg; 2],
        src: VReg,
        elem: VecElementType,
        widen: impl Fn(&mut Kernel, u8, bool, V) -> V,
        acc: bool,
    ) -> Option<()> {
        if dst[0] == dst[1] {
            return None;
        }
        let bits = narrow(elem)?;
        let input = self.vector(src)?;
        let old = [self.previous(dst[0], acc)?, self.previous(dst[1], acc)?];
        self.crossing(dst, |k, block| {
            let mut half = |side: usize| {
                let lanes = k.load(input, 4 * side + block / 2);
                let wide = widen(k, bits, block % 2 != 0, lanes);
                match old[side] {
                    Some(old) => {
                        let old = k.load(old, block);
                        k.or(old, wide)
                    }
                    None => wide,
                }
            };
            Some([half(0), half(1)])
        })
    }

    /// The lanes of a line with twice the width, in the pair `dst`.
    fn extend_line(
        &mut self,
        dst: [VReg; 2],
        src: VReg,
        elem: VecElementType,
        signed: bool,
    ) -> Option<()> {
        let machine = self.host.vector_machine()?;
        if machine == Machine::Neon {
            let extend =
                |k: &mut Kernel, bits, high, lanes| k.extend_half(bits, signed, high, lanes);
            return self.unpack(dst, src, elem, extend, false);
        }
        if dst[0] == dst[1] {
            return None;
        }
        let bits = narrow(elem)?;
        let input = self.vector(src)?;
        let spans = [
            self.vectors.allocate(Vector)?,
            self.vectors.allocate(Vector)?,
        ];
        // The host extends lanes when it loads them, in blocks of any size.
        let mut kernel = Kernel::new(machine, true);
        let blocks = kernel.blocks();
        for block in 0..blocks {
            for (side, &span) in spans.iter().enumerate() {
                let value = kernel.load_extended(bits, signed, input, side * blocks + block);
                kernel.store(cell(span)?, block, value);
            }
        }
        self.finish_blocks(kernel, [(dst[0], spans[0]), (dst[1], spans[1])])
    }

    /// Bytes `start` to `start + 127` of the pair with `low` in front.
    fn align_blocks(
        &mut self,
        dst: VReg,
        high: VReg,
        low: VReg,
        amount: &SrcOperand,
        left: bool,
    ) -> Option<()> {
        let inputs = [self.vector(low)?, self.vector(high)?];
        let amount: Value = match self.settled(amount, true)? {
            SrcOperand::Reg(source) => source.into(),
            SrcOperand::Imm(value) | SrcOperand::Imm64(value) => {
                let offset = value as usize & 127;
                let start = if left { 128 - offset } else { offset };
                return self.crossing([dst], |k, block| {
                    let first = start / 16 + block;
                    let mut part = |index: usize| match index {
                        0..BLOCKS => k.load(inputs[0], index),
                        _ => k.load(inputs[1], index - BLOCKS),
                    };
                    if start % 16 == 0 {
                        return Some([part(first)]);
                    }
                    let (a, b) = (part(first), part(first + 1));
                    Some([k.extract(a, b, (start % 16) as u8)])
                });
            }
            _ => return None,
        };
        let e = Expr::default();
        let offset = e.bin(And, amount, 127);
        let start = if left {
            e.bin(Sub, 128, offset)
        } else {
            offset
        };
        let [Scalar::Cell(start)] = self.scalars(e, [start])? else {
            return None;
        };
        // Lines are allocated downwards. A copy of the pair without a gap
        // allows a load at any offset.
        let upper = cell(self.vectors.allocate(Vector)?)?;
        let lower = cell(self.vectors.allocate(Vector)?)?;
        if lower + 2 * BLOCKS != upper {
            return None;
        }
        let mut copy = Kernel::new(self.host.vector_machine()?, true);
        for block in 0..copy.blocks() {
            for (from, to) in [(inputs[0], lower), (inputs[1], upper)] {
                let value = copy.load(from, block);
                copy.store(to, block, value);
            }
        }
        self.finish_blocks(copy, [])?;
        self.crossing([dst], |k, block| Some([k.window(lower, start, block)]))
    }

    fn delta_blocks(&mut self, dst: VReg, src: VReg, control: VReg, ascending: bool) -> Option<()> {
        let inputs = [self.vector(src)?, self.vector(control)?];
        let mut kernel = Kernel::new(self.host.vector_machine()?, true);
        let k = &mut kernel;
        let blocks = 0..k.blocks();
        let mut values: Vec<V> = blocks
            .clone()
            .map(|block| k.load(inputs[0], block))
            .collect();
        for step in 0..7u32 {
            let bit = if ascending { step } else { 6 - step };
            let previous = values.clone();
            // Bytes that take the value at the distance 1 << bit.
            let mut taken = |k: &mut Kernel, block: usize, neighbor| {
                let control = k.load(inputs[1], block);
                values[block] = k.choose_by_bit(control, bit, neighbor, previous[block]);
            };
            let distance = (1 << bit) / (8 * k.cells());
            if distance == 0 {
                for block in blocks.clone() {
                    let neighbor = k.exchange_lanes(8 << bit, previous[block]);
                    taken(k, block, neighbor);
                }
            } else {
                // Both blocks of a pair are only needed for each other.
                for block in blocks.clone().filter(|block| block & distance == 0) {
                    taken(k, block, previous[block + distance]);
                    taken(k, block + distance, previous[block]);
                }
            }
        }
        let span = self.vectors.allocate(Vector)?;
        for (block, value) in values.into_iter().enumerate() {
            kernel.store(cell(span)?, block, value);
        }
        self.finish_blocks(kernel, [(dst, span)])
    }

    /// Exchange blocks of the first line with those of the second one that
    /// are `distance` blocks in front of them.
    fn exchange(
        &mut self,
        from: [usize; 2],
        to: [usize; 2],
        distance: usize,
        enabled: Scalar,
    ) -> Option<()> {
        let machine = self.host.vector_machine()?;
        let mut kernel = Kernel::new(machine, false);
        let k = &mut kernel;
        // Longer blocks need the same operations for all blocks of a line.
        let mut results = Vec::with_capacity(2 * BLOCKS);
        for block in 0..BLOCKS {
            let own = from.map(|line| k.load(line, block));
            let mask = k.splat(64, enabled);
            let other = [
                (block & distance != 0).then(|| k.load(from[1], block - distance)),
                (block & distance == 0).then(|| k.load(from[0], block + distance)),
            ];
            for side in [0, 1] {
                let other = other[side].unwrap_or(own[side]);
                results.push((to[side], block, k.select(mask, other, own[side])));
            }
        }
        for (line, block, value) in results {
            k.store(line, block, value);
        }
        let kernel = kernel.widened();
        if kernel.blocks() < BLOCKS {
            return self.finish_blocks(kernel, []);
        }

        let mut kernel = Kernel::new(machine, false);
        let k = &mut kernel;
        for block in (0..BLOCKS).filter(|block| block & distance == 0) {
            let a = k.load(from[0], block + distance);
            let b = k.load(from[1], block);
            // The lines can be the same, so read both blocks before a store.
            let mask = k.splat(64, enabled);
            let (first, second) = (k.select(mask, b, a), k.select(mask, a, b));
            k.store(to[0], block + distance, first);
            k.store(to[1], block, second);
            if from != to {
                let a = k.load(from[0], block);
                let b = k.load(from[1], block + distance);
                k.store(to[0], block, a);
                k.store(to[1], block + distance, b);
            }
        }
        self.finish_blocks(kernel, [])
    }

    /// Compute each block of the results of a network with one operation.
    fn move_blocks(&mut self, network: &Network, from: [usize; 2], moves: Vec<Move>) -> Option<()> {
        let mut kernel = Kernel::new(self.host.vector_machine()?, false);
        let mut spans = [self.vectors.allocate(Vector)?; 2];
        spans[1] = self.vectors.allocate(Vector)?;
        for (block, step) in moves.into_iter().enumerate() {
            let source =
                |k: &mut Kernel, block: usize| k.load(from[block / BLOCKS], block % BLOCKS);
            let value = step.emit(&mut kernel, source);
            kernel.store(cell(spans[block / BLOCKS])?, block % BLOCKS, value);
        }
        self.finish_blocks(
            kernel,
            [(network.to[0], spans[0]), (network.to[1], spans[1])],
        )
    }

    fn network_blocks(&mut self, network: Network, amount: &SrcOperand) -> Option<()> {
        if network.to[0] == network.to[1] {
            return None;
        }
        let from = [self.vector(network.from[0])?, self.vector(network.from[1])?];
        // A mask for each distance from one byte to 64 bytes.
        let masks = match self.settled(amount, true)? {
            SrcOperand::Reg(source) => {
                let e = Expr::default();
                let masks = std::array::from_fn(|bit| e.negate(e.bit(source.into(), bit as u32)));
                self.scalars::<7>(e, masks)?
            }
            SrcOperand::Imm(value) | SrcOperand::Imm64(value) => {
                if let Some(moves) = network.moves(value as u32) {
                    return self.move_blocks(&network, from, moves);
                }
                let mask = |bit| 0u64.wrapping_sub(value as u64 >> bit & 1);
                std::array::from_fn(|bit| Scalar::Constant(mask(bit)))
            }
            _ => return None,
        };
        let spans = [
            self.vectors.allocate(Vector)?,
            self.vectors.allocate(Vector)?,
        ];
        let to = [cell(spans[0])?, cell(spans[1])?];
        let mut current = from;
        if network.deal {
            for bit in (4..7).rev() {
                self.exchange(current, to, 1 << (bit - 4), masks[bit])?;
                current = to;
            }
        }
        let mut kernel = Kernel::new(self.host.vector_machine()?, true);
        let k = &mut kernel;
        for block in 0..k.blocks() {
            let mut pair = current.map(|line| k.load(line, block));
            for step in 0..4 {
                let bit = if network.deal { 3 - step } else { step };
                let [a, b] = pair;
                let exchanged = [k.merge(8 << bit, a, b), k.merge_high(8 << bit, a, b)];
                pair = if masks[bit] == Scalar::Constant(u64::MAX) {
                    exchanged
                } else {
                    let mask = k.splat(64, masks[bit]);
                    [0, 1].map(|side| k.select(mask, exchanged[side], pair[side]))
                };
            }
            // Both results replace lines that this kernel does not read again.
            for (line, value) in to.into_iter().zip(pair) {
                k.store(line, block, value);
            }
        }
        self.finish_blocks(kernel, [])?;
        if !network.deal {
            for bit in 4..7 {
                self.exchange(to, to, 1 << (bit - 4), masks[bit])?;
            }
        }
        self.bind_vector(network.to[0], spans[0])?;
        self.bind_vector(network.to[1], spans[1])
    }

    /// Lookups in the bank of a 128-byte table that the selector names.
    fn lookup_blocks(&mut self, op: &OpKind) -> Option<()> {
        let (dst, second, indices, table, selector, nomatch, acc) = match *op {
            K::VLut {
                dst,
                src_idx,
                table,
                ref sel,
                nomatch,
                oracc,
            } => (dst, None, src_idx, table, sel, nomatch, oracc),
            K::VLut16 {
                dst_lo,
                dst_hi,
                src_idx,
                table,
                ref sel,
                nomatch,
                oracc,
            } if dst_lo != dst_hi => (dst_lo, Some(dst_hi), src_idx, table, sel, nomatch, oracc),
            _ => return None,
        };
        // Bits of an index that count within a bank.
        let (row_bits, width) = if second.is_some() { (4u8, 32) } else { (5, 16) };
        let limit = (1u64 << (8 - row_bits)) - 1;
        let e = Expr::default();
        let selector = match self.settled(selector, false)? {
            SrcOperand::Reg(source) => e.bin(And, source, limit),
            SrcOperand::Imm(value) | SrcOperand::Imm64(value) => (value as u64 & limit).into(),
            _ => return None,
        };
        // Bit 0 selects a half of the table and bit 1 the odd entries.
        let parts = if let Value::Constant(selector) = selector {
            [
                (selector & 1) << 6,
                (selector >> 1 & 1) * u64::from(width / 2),
                selector << row_bits,
            ]
            .map(Value::from)
        } else {
            [
                e.bin(Shl, e.bit(selector, 0), 6),
                e.bin(Mul, e.bit(selector, 1), u64::from(width / 2)),
                e.bin(Shl, selector, u64::from(row_bits)),
            ]
        };
        let [half, parity, bank] = self.scalars(e, parts)?;
        let table = self.vector(table)?;
        let indices = self.vector(indices)?;
        let old = [
            self.previous(dst, acc)?,
            self.previous(second.unwrap_or(dst), acc)?,
        ];
        let entries = move |k: &mut Kernel, block: usize| {
            let [a, b] = [0, 1].map(|next| {
                let lanes = half_line(k, table, half, block + next);
                k.shift(Shift::Right(false), width, lanes, parity)
            });
            k.gather_even(width / 2, a, b)
        };
        // Matching indices are below the number of rows.
        let rows = move |k: &mut Kernel, block| {
            let indices = k.load(indices, block);
            if nomatch {
                let limit = k.fill(8, (1 << row_bits) - 1);
                k.and(indices, limit)
            } else {
                let bank = k.splat(8, bank);
                k.xor(indices, bank)
            }
        };
        let merge_old = move |k: &mut Kernel, side: usize, block, value| match old[side] {
            Some(old) => {
                let old = k.load(old, block);
                k.or(old, value)
            }
            None => value,
        };
        if let Some(high) = second {
            return self.crossing([dst, high], |k, block| {
                let (a, b) = (entries(k, 0), entries(k, 2));
                let (low, upper) = (k.gather_even(8, a, b), k.gather_odd(8, a, b));
                let rows = rows(k, block);
                let (low, upper) = (k.lookup(low, rows), k.lookup(upper, rows));
                let results = [k.merge(8, low, upper), k.merge_high(8, low, upper)];
                Some([0, 1].map(|side| merge_old(k, side, block, results[side])))
            });
        }
        self.crossing([dst], |k, block| {
            let (first, last) = (entries(k, 0), entries(k, 2));
            let rows = rows(k, block);
            let sixteen = k.fill(8, 16);
            let upper = k.xor(rows, sixteen);
            let (a, b) = (k.lookup(first, rows), k.lookup(last, upper));
            let value = k.or(a, b);
            Some([merge_old(k, 0, block, value)])
        })
    }

    pub(super) fn permute_blocks(&mut self, op: &OpKind) -> Option<()> {
        match *op {
            K::VWidenExt {
                dst_lo,
                dst_hi,
                src,
                src_elem,
                signed,
                interleave,
            } => {
                if !interleave {
                    return self.extend_line([dst_lo, dst_hi], src, src_elem, signed);
                }
                if dst_lo == dst_hi {
                    return None;
                }
                let bits = narrow(src_elem)?;
                let inputs = [self.vector(src)?];
                let results = [(dst_lo, Vector), (dst_hi, Vector)];
                self.vertical(inputs, results, |k, [a]| {
                    Some([k.even(bits, signed, a), k.odd(bits, signed, a)])
                })
            }
            K::VUnpackOAcc {
                dst_lo,
                dst_hi,
                src,
                src_elem,
            } => {
                let insert = |k: &mut Kernel, bits, high, lanes| {
                    let zero = k.fill(bits, 0);
                    if high {
                        k.zip_high(bits, zero, lanes)
                    } else {
                        k.zip_low(bits, zero, lanes)
                    }
                };
                self.unpack([dst_lo, dst_hi], src, src_elem, insert, true)
            }
            K::VPack {
                dst,
                src1,
                src2,
                elem,
                odd,
            } => {
                let bits = narrow(elem)?;
                let inputs = [self.vector(src2)?, self.vector(src1)?];
                self.crossing([dst], |k, block| {
                    let input = inputs[block / 4];
                    let a = k.load(input, 2 * (block % 4));
                    let b = k.load(input, 2 * (block % 4) + 1);
                    Some([if odd {
                        k.gather_odd(bits, a, b)
                    } else {
                        k.gather_even(bits, a, b)
                    }])
                })
            }
            K::VPackSat {
                dst,
                src1,
                src2,
                src_elem,
                to_unsigned,
                src_lanes,
                block_lanes,
            } => {
                let bits = lane_bits(src_elem, src_lanes)? as u8 / 2;
                if src_lanes != block_lanes || bits < 8 {
                    return None;
                }
                let inputs = [self.vector(src2)?, self.vector(src1)?];
                self.crossing([dst], |k, block| {
                    let input = inputs[block / 4];
                    let a = k.load(input, 2 * (block % 4));
                    let b = k.load(input, 2 * (block % 4) + 1);
                    Some([k.pack_sat(bits, !to_unsigned, a, b)])
                })
            }
            K::VShuffleEO {
                dst,
                src1,
                src2,
                elem,
                odd,
            } => {
                let bits = narrow(elem)?;
                let inputs = [self.vector(src1)?, self.vector(src2)?];
                self.vertical(inputs, [(dst, Vector)], |k, [u, v]| {
                    Some([if odd {
                        k.merge_high(bits, v, u)
                    } else {
                        k.merge(bits, v, u)
                    }])
                })
            }
            K::VShuffleEOPair {
                dst_lo,
                dst_hi,
                src1,
                src2,
                elem,
            } if dst_lo != dst_hi => {
                let bits = narrow(elem)?;
                let inputs = [self.vector(src1)?, self.vector(src2)?];
                let results = [(dst_lo, Vector), (dst_hi, Vector)];
                self.vertical(inputs, results, |k, [u, v]| {
                    Some([k.merge(bits, v, u), k.merge_high(bits, v, u)])
                })
            }
            K::VSwap {
                dst_lo,
                dst_hi,
                mask_q,
                src1,
                src2,
            } if dst_lo != dst_hi => {
                let inputs = [
                    self.line(mask_q, Predicate)?,
                    self.vector(src1)?,
                    self.vector(src2)?,
                ];
                let results = [(dst_lo, Vector), (dst_hi, Vector)];
                self.vertical(inputs, results, |k, [mask, u, v]| {
                    Some([k.select(mask, u, v), k.select(mask, v, u)])
                })
            }
            K::VInsertWordR { dst, scalar } => {
                let input = self.vector(dst)?;
                let [scalar] = self.scalars(Expr::default(), [scalar.into()])?;
                let mut block = 0;
                self.vertical([input], [(dst, Vector)], |k, [old]| {
                    block += 1;
                    if block != 1 {
                        return Some([old]);
                    }
                    Some([k.with_first_word(old, scalar)])
                })
            }
            K::VAlign {
                dst,
                src1,
                src2,
                ref amount,
                left,
            } => self.align_blocks(dst, src1, src2, amount, left),
            K::VDealB4W { dst, src1, src2 } => {
                let inputs = [self.vector(src2)?, self.vector(src1)?];
                self.crossing([dst], |k, block| {
                    let [a, b] = [0, 2].map(|part| {
                        let first = 4 * (block % 2) + part;
                        let x = k.load(inputs[block / 4], first);
                        let y = k.load(inputs[block / 4], first + 1);
                        if block & 2 == 0 {
                            k.gather_even(16, x, y)
                        } else {
                            k.gather_odd(16, x, y)
                        }
                    });
                    Some([k.gather_even(8, a, b)])
                })
            }
            K::VShuffle2 {
                dst,
                src,
                elem,
                deal,
            } => {
                let bits = narrow(elem)?;
                let input = self.vector(src)?;
                self.crossing([dst], |k, block| {
                    let (first, second) = if deal {
                        (2 * (block % 4), 2 * (block % 4) + 1)
                    } else {
                        (block / 2, block / 2 + 4)
                    };
                    let (a, b) = (k.load(input, first), k.load(input, second));
                    Some([match (deal, block < 4, block % 2 == 0) {
                        (true, true, _) => k.gather_even(bits, a, b),
                        (true, false, _) => k.gather_odd(bits, a, b),
                        (false, _, true) => k.zip_low(bits, a, b),
                        (false, _, false) => k.zip_high(bits, a, b),
                    }])
                })
            }
            K::VDelta {
                dst,
                src,
                control,
                ascending,
            } => self.delta_blocks(dst, src, control, ascending),
            K::VShuffleDeal {
                dst_y,
                dst_x,
                ref amount,
                deal,
            } => {
                let network = Network {
                    from: [dst_x, dst_y],
                    to: [dst_x, dst_y],
                    deal,
                };
                self.network_blocks(network, amount)
            }
            K::VShuffVdd {
                dst_lo,
                dst_hi,
                src_lo,
                src_hi,
                ref amount,
            }
            | K::VDealVdd {
                dst_lo,
                dst_hi,
                src_lo,
                src_hi,
                ref amount,
            } => {
                let network = Network {
                    from: [src_lo, src_hi],
                    to: [dst_lo, dst_hi],
                    deal: matches!(op, K::VDealVdd { .. }),
                };
                self.network_blocks(network, amount)
            }
            K::VLut4 { dst, src, table } => {
                let [table] = self.scalars(Expr::default(), [table.into()])?;
                let inputs = [self.vector(src)?];
                self.vertical(inputs, [(dst, Vector)], |k, [a]| {
                    // Both byte positions of the entry in the top two bits.
                    let entry = k.shr(16, false, a, 14);
                    let factor = k.fill(16, 0x0202);
                    let first = k.mul(16, entry, factor);
                    let second = k.fill(16, 0x0100);
                    let bytes = k.add(16, first, second);
                    let table = k.splat(64, table);
                    Some([k.shuffle(table, bytes)])
                })
            }
            K::VLut { .. } | K::VLut16 { .. } => self.lookup_blocks(op),
            _ => None,
        }
    }
}
