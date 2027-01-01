//! Longer blocks for code that combines blocks from different places. Such
//! code is written for blocks of 128 bits. Adjacent results mostly have the
//! same operations, so one operation on a longer block computes all of them.
//! Its operands are blocks of the frame or an arrangement of their parts.
use super::{Kernel, NONE, Node, Op, V};
use std::collections::{BTreeMap, HashMap};

/// Greatest number of narrow blocks in a longer one.
const PARTS: usize = 4;

/// Values of the narrow code in the parts of a longer block.
type Tuple = [V; PARTS];

/// A longer block, and the part of it that has a narrow value. None if all
/// parts have it.
type Natural = (V, Option<u8>);

struct Widening {
    narrow: Kernel,
    wide: Kernel,
    parts: usize,
    tuples: HashMap<Tuple, Option<V>>,
    naturals: HashMap<V, Option<Natural>>,
}

/// Whether an operation of narrow code without operands has the same value in
/// a block of any size.
fn is_uniform(op: Op) -> bool {
    matches!(
        op,
        Op::Fill(..) | Op::Table(_) | Op::Splat(..) | Op::Repeat { .. }
    )
}

/// Whether each part of a result only depends on the same part of the
/// operands. Shifts take the count from the first part.
fn is_local(op: Op) -> bool {
    !matches!(
        op,
        Op::Store(_)
            | Op::Write(_)
            | Op::FirstWord
            | Op::Parts(_)
            | Op::Deal
            | Op::Permute
            | Op::Exchange(128..)
    )
}

/// Whether the low half of a result comes from the first operand and the high
/// one from the second.
fn has_half_operands(op: Op) -> bool {
    matches!(
        op,
        Op::PackSat { .. } | Op::Even(32) | Op::Odd(32) | Op::ZipLow(64) | Op::ZipHigh(64)
    )
}

impl Widening {
    fn node(&self, id: V) -> Node {
        self.narrow.nodes[id as usize]
    }

    /// The operation of a tuple on longer blocks.
    fn tuple(&mut self, values: Tuple) -> Option<V> {
        if let Some(&known) = self.tuples.get(&values) {
            return known;
        }
        let result = self.combine(values).or_else(|| self.arrange(values));
        self.tuples.insert(values, result);
        result
    }

    fn combine(&mut self, values: Tuple) -> Option<V> {
        let used = &values[..self.parts];
        let first = self.node(used[0]);
        let equal = used.iter().all(|&id| id == used[0]);
        if first.from[0] == NONE {
            let op = match first.op {
                op if equal && is_uniform(op) => op,
                Op::Load(cell) if equal => Op::LoadPart(cell),
                Op::Window { cell, start } if equal => Op::WindowPart { cell, start },
                Op::Window { cell, start } => {
                    let follows = |(part, &id): (usize, &V)| {
                        let cell = cell + part * self.narrow.size;
                        self.node(id).op == Op::Window { cell, start }
                    };
                    if !used.iter().enumerate().all(follows) {
                        return None;
                    }
                    first.op
                }
                _ => return None,
            };
            return Some(self.wide.push(op, &[]));
        }
        if !is_local(first.op) || used.iter().any(|&id| self.node(id).op != first.op) {
            return None;
        }
        if has_half_operands(first.op)
            && let Some(value) = self.dealt(values)
        {
            return Some(value);
        }
        let mut operands = [NONE; 3];
        let count = first.from.iter().filter(|&&id| id != NONE).count();
        for slot in 0..count {
            let sources = values.map(|id| self.node(id).from[slot]);
            let counts = matches!(first.op, Op::LeftBy(_) | Op::RightBy(..)) && slot == 1;
            if counts && sources[..self.parts].iter().any(|&id| id != sources[0]) {
                return None;
            }
            operands[slot] = self.tuple(sources)?;
        }
        Some(self.wide.push(first.op, &operands[..count]))
    }

    /// Values whose operands lie in a row. The operation then takes whole
    /// blocks of them, and its results only need another order.
    fn dealt(&mut self, values: Tuple) -> Option<V> {
        let mut row = [NONE; 2 * PARTS];
        for (part, &id) in values[..self.parts].iter().enumerate() {
            let [a, b, _] = self.node(id).from;
            row[2 * part] = a;
            row[2 * part + 1] = b;
        }
        let blocks = [0, self.parts].map(|start| {
            let used = &row[start..start + self.parts];
            std::array::from_fn(|part| used.get(part).copied().unwrap_or(used[0]))
        });
        let [a, b] = blocks.map(|block| self.tuple(block));
        let (a, b) = (a?, b?);
        if self.is_arranged(a) || self.is_arranged(b) {
            return None;
        }
        let op = self.node(values[0]).op;
        let results = self.wide.push(op, &[a, b]);
        Some(self.wide.deal(results))
    }

    /// Whether the value needs parts in another order.
    fn is_arranged(&self, value: V) -> bool {
        let mut pending = vec![value];
        let mut seen = vec![false; value as usize + 1];
        while let Some(id) = pending.pop() {
            let node = &self.wide.nodes[id as usize];
            if matches!(node.op, Op::Parts(_) | Op::Deal | Op::Permute) {
                return true;
            }
            for &from in node.from.iter().filter(|&&from| from != NONE) {
                if !std::mem::replace(&mut seen[from as usize], true) {
                    pending.push(from);
                }
            }
        }
        false
    }

    /// The operation of one value on a longer block from the frame.
    fn natural(&mut self, id: V) -> Option<Natural> {
        if let Some(&known) = self.naturals.get(&id) {
            return known;
        }
        let result = self.find_natural(id);
        self.naturals.insert(id, result);
        result
    }

    fn find_natural(&mut self, id: V) -> Option<Natural> {
        let Node { op, from } = self.node(id);
        if from[0] == NONE {
            return match op {
                Op::Load(cell) => {
                    let part = cell % self.wide.size / self.narrow.size;
                    let start = cell / self.wide.size * self.wide.size;
                    Some((self.wide.push(Op::Load(start), &[]), Some(part as u8)))
                }
                op if is_uniform(op) => Some((self.wide.push(op, &[]), None)),
                _ => None,
            };
        }
        if !is_local(op) {
            return None;
        }
        let mut operands = [NONE; 3];
        let mut place = None;
        let count = from.iter().filter(|&&id| id != NONE).count();
        for slot in 0..count {
            let (value, part) = self.natural(from[slot])?;
            if place.is_some() && part.is_some() && place != part {
                return None;
            }
            place = place.or(part);
            operands[slot] = value;
        }
        if matches!(op, Op::LeftBy(_) | Op::RightBy(..)) && self.natural(from[1])?.1.is_some() {
            return None;
        }
        Some((self.wide.push(op, &operands[..count]), place))
    }

    /// The parts of at most two longer blocks.
    fn arrange(&mut self, values: Tuple) -> Option<V> {
        let mut sources: Vec<V> = Vec::with_capacity(2);
        let mut order = [0; PARTS];
        for (index, &id) in values[..self.parts].iter().enumerate() {
            let (value, part) = self.natural(id)?;
            let known = sources.iter().position(|&source| source == value);
            let source = known.unwrap_or(sources.len());
            if known.is_none() {
                sources.push(value);
            }
            let part = part.map_or(index, usize::from);
            order[index] = (source * self.parts + part) as u8;
        }
        match *sources {
            [a] => self.wide.parts(a, a, order),
            [a, b] => self.wide.parts(a, b, order),
            _ => None,
        }
    }
}

impl Kernel {
    /// The even lanes of 64 bits, and then the odd ones.
    fn deal(&mut self, a: V) -> V {
        if !self.long() {
            return self.push(Op::Deal, &[a]);
        }
        let order = self.push(Op::Numbers([0, 2, 4, 6, 1, 3, 5, 7]), &[]);
        self.push(Op::Permute, &[order, a])
    }

    /// Parts of 128 bits from two blocks in a row. None if this needs more
    /// than two instructions.
    fn parts(&mut self, a: V, b: V, order: [u8; PARTS]) -> Option<V> {
        let count = (self.size / 2) as u8;
        let used = usize::from(count);
        let is = |other: &dyn Fn(u8) -> u8| (0..count).all(|n| order[n as usize] == other(n));
        if is(&|n| n) {
            return Some(a);
        }
        if is(&|n| count + n) {
            return Some(b);
        }
        if count == 2 {
            return Some(self.push(Op::Parts(order), &[a, b]));
        }
        // One instruction takes two parts from each operand, those of the
        // first one in front. Another one takes parts in a row.
        let second = |part: u8| part >= count;
        let sides = order.map(second);
        let halves = |sides: [bool; PARTS]| sides[0] == sides[1] && sides[2] == sides[3];
        if halves(sides) {
            let [first, last] = [sides[0], sides[2]].map(|side| if side { b } else { a });
            let order = std::array::from_fn(|n| order[n] % count + count * u8::from(n >= 2));
            return Some(self.push(Op::Parts(order), &[first, last]));
        }
        if is(&|n| order[0] + n) {
            return Some(self.push(Op::Parts(order), &[a, b]));
        }
        if sides[..used].iter().filter(|&&side| side).count() != 2 {
            return None;
        }
        let mut gathered = [0; PARTS];
        let mut places = [0; PARTS];
        let mut next = [0, 2];
        for (n, &part) in order.iter().enumerate() {
            let place = &mut next[usize::from(second(part))];
            gathered[*place] = part;
            places[n] = *place as u8 + if n < 2 { 0 } else { count };
            *place += 1;
        }
        let both = self.push(Op::Parts(gathered), &[a, b]);
        Some(self.push(Op::Parts(places), &[both, both]))
    }

    /// The same results in the longest blocks for which this needs fewer
    /// instructions.
    pub(in super::super) fn widened(self) -> Self {
        let mut size = self.machine.longest();
        while size > self.size {
            let shorter = |wide: &Self| match (wide.length(), self.length()) {
                (Some(length), Some(old)) => length < old,
                (length, _) => length.is_some(),
            };
            if let Some(wide) = self.with_blocks(size).filter(shorter) {
                return wide;
            }
            size /= 2;
        }
        self
    }

    fn with_blocks(&self, size: usize) -> Option<Self> {
        let mut narrow = self.clone();
        let parts = size / self.size;
        let mut stores: BTreeMap<usize, [Option<V>; PARTS]> = BTreeMap::new();
        for node in &self.nodes {
            match node.op {
                Op::Store(cell) => {
                    let block = stores.entry(cell / size).or_default();
                    let part = &mut block[cell % size / self.size];
                    if part.replace(node.from[0]).is_some() {
                        return None;
                    }
                }
                Op::Write(_) => return None,
                _ => {}
            }
        }
        let mut blocks = Vec::with_capacity(stores.len());
        for (block, values) in stores {
            let mut tuple = [NONE; PARTS];
            for (part, value) in values[..parts].iter().enumerate() {
                // A part without a result keeps its contents.
                let old = Op::Load(block * size + part * self.size);
                tuple[part] = value.unwrap_or_else(|| narrow.push(old, &[]));
            }
            // The other places repeat a value, so that no tuple is invalid.
            let first = tuple[0];
            tuple[parts..].fill(first);
            blocks.push((block * size, tuple));
        }
        let mut state = Widening {
            narrow,
            wide: Self::sized(self.machine, size),
            parts,
            tuples: HashMap::new(),
            naturals: HashMap::new(),
        };
        // A store can replace what another one needs, so it is behind all loads.
        let mut results = Vec::with_capacity(blocks.len());
        for (cell, tuple) in blocks {
            results.push((cell, state.tuple(tuple)?));
        }
        for (cell, value) in results {
            state.wide.push(Op::Store(cell), &[value]);
        }
        Some(state.wide)
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{COUNT, OFFSET, RESULT, execute, machines, random};
    use super::super::{Hosts, LINE, Machine, Scalar};
    use super::*;
    use std::collections::BTreeSet;

    const BLOCKS: usize = 8;

    /// The block sizes of the host.
    fn sizes() -> BTreeSet<usize> {
        machines().into_iter().map(Machine::longest).collect()
    }

    /// Check that longer blocks have the same results. Returns the number of
    /// instructions for each block size of the host.
    fn lengths(label: &str, build: impl Fn(&mut Kernel)) -> Vec<(usize, usize)> {
        let mut state = 0x1234_5678_9abc_def1;
        let mut frame: Vec<u64> = (0..COUNT + 2).map(|_| random(&mut state)).collect();
        frame[COUNT] = 0u64.wrapping_sub(state & 1);
        frame[OFFSET] = state >> 8 & 127;
        let mut lengths: Vec<(usize, usize)> = Vec::new();
        let mut expected = Vec::new();
        for machine in machines() {
            let mut kernel = Kernel::new(machine, false);
            build(&mut kernel);
            if lengths.is_empty() {
                expected = frame.clone();
                execute(&kernel, Hosts::default(), &mut expected);
                lengths.push((2, kernel.length().expect("registers")));
            }
            let wide = kernel.widened();
            let mut result = frame.clone();
            execute(&wide, Hosts::default(), &mut result);
            assert_eq!(result, expected, "{label} on {machine:?}");
            if wide.size > 2 {
                lengths.push((wide.size, wide.length().expect("registers")));
            }
        }
        lengths
    }

    /// All block sizes of the host occur, and longer ones need less code.
    fn all_sizes(label: &str, build: impl Fn(&mut Kernel)) {
        let lengths = lengths(label, build);
        let found = lengths.iter().map(|&(size, _)| size);
        assert!(found.eq(sizes()), "{label}: {lengths:?}");
        assert!(
            lengths.is_sorted_by(|a, b| a.1 > b.1),
            "{label}: {lengths:?}"
        );
    }

    /// A block of the first two lines.
    fn source(k: &mut Kernel, block: usize) -> V {
        k.load(block / BLOCKS * LINE, block % BLOCKS)
    }

    #[test]
    fn longer_blocks_have_the_results_of_short_ones() {
        for start in 0..=128usize {
            all_sizes(&format!("bytes from {start}"), |k| {
                for block in 0..BLOCKS {
                    let first = start / 16 + block;
                    let a = source(k, first);
                    let value = match start % 16 {
                        0 => a,
                        distance => {
                            let b = source(k, first + 1);
                            k.extract(a, b, distance as u8)
                        }
                    };
                    k.store(RESULT, block, value);
                }
            });
        }
        for bits in [8, 16] {
            for signed in [false, true] {
                all_sizes("extension", |k| {
                    for block in 0..BLOCKS {
                        let lanes = source(k, 4 + block / 2);
                        let value = k.extend_half(bits, signed, block % 2 != 0, lanes);
                        k.store(RESULT, block, value);
                    }
                });
            }
            all_sizes("even lanes", |k| {
                for block in 0..BLOCKS {
                    let (a, b) = (source(k, 2 * block), source(k, 2 * block + 1));
                    let value = k.gather_even(bits, a, b);
                    k.store(RESULT, block, value);
                }
            });
        }
        all_sizes("lookup", |k| {
            let table = k.load(0, 3);
            let other = k.window(LINE, OFFSET, 1);
            for block in 0..BLOCKS {
                let index = k.load(2 * LINE, block);
                let nibble = k.fill(8, 15);
                let index = k.and(index, nibble);
                let (a, b) = (k.shuffle(table, index), k.shuffle(other, index));
                let value = k.sub(8, a, b);
                k.store(RESULT, block, value);
            }
        });
        all_sizes("window", |k| {
            for block in 0..BLOCKS {
                let value = k.window(0, OFFSET, block);
                k.store(RESULT, block, value);
            }
        });
    }

    /// Each line has blocks of the other one, and both replace them.
    #[test]
    fn longer_blocks_exchange_their_parts() {
        for distance in [1, 2, 4] {
            for to in [[0, LINE], [2 * LINE, RESULT]] {
                let label = format!("exchange at {distance} to {to:?}");
                let lengths = lengths(&label, |k| {
                    let mut results = Vec::new();
                    for block in (0..BLOCKS).filter(|block| block & distance == 0) {
                        let a = k.load(0, block + distance);
                        let b = k.load(LINE, block);
                        let mask = k.splat(64, Scalar::Cell(COUNT));
                        results.push((to[0], block + distance, k.select(mask, b, a)));
                        results.push((to[1], block, k.select(mask, a, b)));
                    }
                    for (line, block, value) in results {
                        k.store(line, block, value);
                    }
                });
                assert!(!lengths.is_empty());
            }
        }
    }

    #[test]
    fn a_shift_takes_its_count_from_the_right_part() {
        for equal in [false, true] {
            let lengths = lengths("shift", |k| {
                for block in 0..BLOCKS {
                    let count = k.load(LINE, if equal { 0 } else { block });
                    let limit = k.fill(64, 15);
                    let count = k.and(count, limit);
                    let value = k.load(0, block);
                    let value = if k.neon() {
                        k.add(8, value, count)
                    } else {
                        k.push(Op::LeftBy(16), &[value, count])
                    };
                    k.store(RESULT, block, value);
                }
            });
            // Different counts are not possible in one instruction.
            let sizes = if equal { sizes().len() } else { 1 };
            assert_eq!(lengths.len(), sizes);
        }
    }

    #[test]
    fn random_code_has_the_same_results_in_longer_blocks() {
        let mut state = 0x0fed_cba9_8765_4321;
        let mut long = 0;
        for round in 0..400 {
            // Equal operations and operands with a common pattern are likely.
            let seed = random(&mut state);
            let lengths = lengths(&format!("round {round}"), |k| {
                let mut state = seed;
                let choice = random(&mut state);
                let step = [0, 1, 1, 2, 3, 5][random(&mut state) as usize % 6];
                let start = random(&mut state) as usize % 16;
                let mut results = Vec::new();
                for block in 0..BLOCKS {
                    let other = random(&mut state);
                    let kind = if other.is_multiple_of(16) {
                        other >> 8
                    } else {
                        choice
                    };
                    let a = source(k, (start + step * block) % 16);
                    let b = source(k, ((kind >> 8) as usize + step * block) % 16);
                    let both = match kind % 5 {
                        0 => k.zip_low(8, a, b),
                        1 if block % 2 == 0 => k.zip_low(32, a, b),
                        1 => k.zip_high(32, a, b),
                        2 => k.extract(a, b, 5),
                        3 => k.sub(16, a, b),
                        _ => k.greater(8, true, a, b),
                    };
                    let line = if kind & 1 << 20 == 0 { RESULT } else { 0 };
                    results.push((line, block, k.xor(both, b)));
                }
                for (line, block, value) in results {
                    k.store(line, block, value);
                }
            });
            long += lengths.len() - 1;
        }
        println!("{long} longer kernels of {:?}", machines());
        assert!(sizes().len() == 1 || long > 100, "{long}");
    }
}
