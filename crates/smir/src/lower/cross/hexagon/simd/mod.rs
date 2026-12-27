//! Vector operations of a region in SIMD registers of the host.
//!
//! A [`Kernel`] is straight-line code over blocks of the 128-byte lines in
//! the frame. The mapping modules build one per SMIR operation from lane
//! operations. The builder in [`lanes`] turns lane operations that a host
//! lacks into several others, so every [`Op`] is a short instruction
//! sequence. An operation without a mapping keeps its loop over 64-bit cells.
use super::*;
use std::collections::HashMap;
use std::ops::Range;

#[cfg(target_arch = "aarch64")]
mod aarch64;
mod assign;
mod floats;
mod lanes;
mod qfloat;
#[cfg(test)]
mod tests;
#[cfg(target_arch = "x86_64")]
mod x86_64;

#[cfg(target_arch = "aarch64")]
use aarch64 as host;
pub(super) use floats::power_of_two;
pub(super) use lanes::Shift;
#[cfg(target_arch = "x86_64")]
use x86_64 as host;

/// Instruction set of the emitted vector code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Machine {
    Neon,
    /// AVX2 with the conversions of F16C.
    Avx2,
}

impl Machine {
    /// The instruction set of this host, or None without a suitable one.
    pub(super) fn detect() -> Option<Self> {
        #[cfg(target_arch = "aarch64")]
        {
            Some(Self::Neon)
        }
        #[cfg(target_arch = "x86_64")]
        {
            let suitable = std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("f16c");
            suitable.then_some(Self::Avx2)
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            None
        }
    }
}

/// Index of the node that produces a value.
pub(super) type V = u32;

/// One operation on a block. The first number is the width of a lane in
/// bits, and a flag tells whether lanes are signed. A block of 256 bits
/// treats both halves alike.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Op {
    /// Block at a frame cell.
    Load(usize),
    /// Block at a frame cell plus the byte offset in the cell `start`.
    Window {
        cell: usize,
        start: usize,
    },
    /// Low bits of a scalar cell in every lane.
    Splat(u8, usize),
    /// Bits of a line in every lane, from a byte of the given cell on.
    Repeat {
        bits: u8,
        cell: usize,
        byte: u8,
    },
    Fill(u8, u64),
    Table([u8; 16]),
    Store(usize),
    And,
    Or,
    Xor,
    /// First operand without the bits of the second.
    Clear,
    /// Second operand where the first is set, otherwise the third. Every
    /// byte of the first is 0x00 or 0xff.
    Select,
    Add(u8),
    Sub(u8),
    AddSat(u8, bool),
    SubSat(u8, bool),
    /// Low half of the products.
    Mul(u8),
    Min(u8, bool),
    Max(u8, bool),
    /// (a + b) >> 1, or (a + b + 1) >> 1 with rounding. No overflow.
    Average {
        bits: u8,
        signed: bool,
        round: bool,
    },
    /// (a - b) >> 1 without overflow.
    HalvingSub(u8, bool),
    Difference(u8, bool),
    Equal(u8),
    Greater(u8, bool),
    Abs(u8),
    CountZeros(u8),
    /// Copies of the sign bit behind the sign bit.
    CountSigns(u8),
    /// Set bits of every byte.
    CountOnes,
    ShiftLeft(u8, u8),
    ShiftRight(u8, u8, bool),
    /// Shift every lane by the low 64 bits of the second operand.
    LeftBy(u8),
    RightBy(u8, bool),
    /// Shift by the lanes of the second operand. NEON takes the count from
    /// the low byte and shifts to the right if it is negative.
    LeftLanes(u8, bool),
    RightLanes(u8, bool),
    ZipLow(u8),
    ZipHigh(u8),
    /// Even or odd lanes of the first operand and then of the second.
    Even(u8),
    Odd(u8),
    /// Even or odd lanes of the operands in turn.
    EvenPairs(u8),
    OddPairs(u8),
    /// Halfwords of the first operand, with odd ones from the second.
    BlendOdd,
    /// Bytes of the first operand at the indices in the second. An index
    /// with bit 7 yields zero, all others are below 16.
    Shuffle,
    /// Bytes of two operands in a row from the given one on.
    Extract(u8),
    /// Products of the lanes in the low or the high half, in lanes of twice
    /// the width.
    Products {
        bits: u8,
        signed: bool,
        high: bool,
    },
    /// 64-bit products of the even words.
    EvenProducts(bool),
    /// Sums of two signed products of halfwords.
    MulAdd,
    /// High half of the products of halfwords.
    HighProducts(bool),
    /// (a * b + 0x4000) >> 15 for signed halfwords, modulo 2^16.
    RoundedProducts,
    /// Saturated (2 * a * b) >> 16 for signed halfwords.
    DoubledProducts {
        round: bool,
    },
    /// Sums of adjacent lanes in lanes of twice the width.
    PairSums(u8, bool),
    /// Signed lanes of both operands, saturated to `bits`.
    PackSat {
        bits: u8,
        signed: bool,
    },
    /// Binary32 arithmetic, rounded to nearest even.
    FloatAdd,
    FloatSub,
    FloatMul,
    /// Binary32 from binary16. NEON takes the four lanes in the low half,
    /// AVX2 the low half of every word, whose high half is zero.
    FloatWiden,
    /// Binary16 from binary32, in the layout that `FloatWiden` takes.
    FloatNarrow,
    FloatFromWords,
    FloatToWords,
}

const NONE: V = V::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Node {
    op: Op,
    from: [V; 3],
}

/// One operation with its registers.
#[derive(Clone, Copy, Debug)]
pub(super) struct Instruction {
    pub(super) op: Op,
    pub(super) to: u8,
    pub(super) from: [u8; 3],
}

/// Scalar operand of a kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Scalar {
    Cell(usize),
    Constant(u64),
}

#[derive(Clone, Debug)]
pub(super) struct Kernel {
    machine: Machine,
    /// Blocks have 256 bits.
    pub(super) wide: bool,
    nodes: Vec<Node>,
    known: HashMap<Node, V>,
}

/// Frame cells of a line.
pub(super) const LINE: usize = crate::abi::hexagon::vectors::VECTOR_CELLS;

impl Kernel {
    /// `vertical` states that every result block only depends on the same
    /// block of the operands.
    pub(super) fn new(machine: Machine, vertical: bool) -> Self {
        Self {
            machine,
            wide: vertical && machine == Machine::Avx2,
            nodes: Vec::new(),
            known: HashMap::new(),
        }
    }

    /// Frame cells of one block.
    pub(super) fn cells(&self) -> usize {
        if self.wide { 4 } else { 2 }
    }

    /// Blocks of a line.
    pub(super) fn blocks(&self) -> usize {
        LINE / self.cells()
    }

    fn push(&mut self, op: Op, from: &[V]) -> V {
        let mut operands = [NONE; 3];
        operands[..from.len()].copy_from_slice(from);
        let node = Node { op, from: operands };
        let id = self.nodes.len() as V;
        if !matches!(op, Op::Store(_)) {
            if let Some(&known) = self.known.get(&node) {
                return known;
            }
            self.known.insert(node, id);
        }
        self.nodes.push(node);
        id
    }

    /// One block of the line at a cell. No kernel reads what it stores.
    pub(super) fn load(&mut self, cell: usize, block: usize) -> V {
        self.push(Op::Load(cell + block * self.cells()), &[])
    }

    /// One block from the byte offset in the cell `start` on.
    pub(super) fn window(&mut self, cell: usize, start: usize, block: usize) -> V {
        let cell = cell + block * self.cells();
        self.push(Op::Window { cell, start }, &[])
    }

    /// Bits of the first cell of a line in every lane.
    pub(super) fn repeat(&mut self, bits: u8, cell: usize, byte: u8) -> V {
        self.push(Op::Repeat { bits, cell, byte }, &[])
    }

    pub(super) fn store(&mut self, cell: usize, block: usize, value: V) {
        self.push(Op::Store(cell + block * self.cells()), &[value]);
    }

    /// Frame cells of scalars that the code reads.
    pub(super) fn scalars(&mut self) -> impl Iterator<Item = &mut usize> {
        self.nodes.iter_mut().filter_map(|node| match &mut node.op {
            Op::Splat(_, cell) | Op::Window { start: cell, .. } => Some(cell),
            _ => None,
        })
    }

    /// Cells in all lines that the code reads.
    pub(super) fn inputs(&self) -> impl Iterator<Item = usize> + '_ {
        self.nodes.iter().filter_map(|node| match node.op {
            Op::Load(cell) | Op::Window { cell, .. } | Op::Repeat { cell, .. } => Some(cell),
            _ => None,
        })
    }

    /// Frame cells that a leaf loads.
    fn loaded(&self, op: Op) -> Option<Range<usize>> {
        match op {
            Op::Load(cell) => Some(cell..cell + self.cells()),
            // The offset is less than a line.
            Op::Window { cell, .. } => Some(cell..cell + LINE + self.cells()),
            Op::Splat(_, cell) | Op::Repeat { cell, .. } => Some(cell..cell + 1),
            _ => None,
        }
    }

    /// Frame cells that the code reads, lines and scalars.
    pub(super) fn reads(&self) -> impl Iterator<Item = Range<usize>> + '_ {
        let starts = self.nodes.iter().filter_map(|node| match node.op {
            Op::Window { start, .. } => Some(start..start + 1),
            _ => None,
        });
        let loads = self.nodes.iter().filter_map(|node| self.loaded(node.op));
        loads.chain(starts)
    }

    /// Frame cells that the code writes.
    pub(super) fn writes(&self) -> impl Iterator<Item = Range<usize>> + '_ {
        self.nodes.iter().filter_map(|node| match node.op {
            Op::Store(cell) => Some(cell..cell + self.cells()),
            _ => None,
        })
    }

    /// Whether the result in the line at `from` can go to the line at `to`,
    /// which the code may read. A leaf is loaded in front of any of its uses,
    /// so none may follow a store to its cells.
    pub(super) fn can_store_to(&self, from: usize, to: usize) -> bool {
        self.nodes.iter().enumerate().all(|(at, node)| {
            let Op::Store(cell) = node.op else {
                return true;
            };
            if !(from..from + LINE).contains(&cell) {
                return true;
            }
            let start = cell - from + to;
            let end = start + self.cells();
            let operands = self.nodes[at + 1..].iter().flat_map(|later| later.from);
            let mut leaves = operands
                .filter(|&id| id != NONE)
                .filter_map(|id| self.loaded(self.nodes[id as usize].op));
            leaves.all(|cells| cells.end <= start || end <= cells.start)
        })
    }

    /// Whether `rename` finds all accesses to the line.
    pub(super) fn can_rename(&self, from: usize) -> bool {
        self.nodes.iter().all(|node| match node.op {
            Op::Window { cell, .. } => {
                let cells = self.loaded(node.op).expect("cells of a leaf");
                cells.end <= from || from + LINE <= cell
            }
            _ => true,
        })
    }

    /// Access the line at `to` instead of the one at `from`.
    pub(super) fn rename(&mut self, from: usize, to: usize) {
        for node in &mut self.nodes {
            if let Op::Load(cell) | Op::Store(cell) | Op::Repeat { cell, .. } = &mut node.op
                && (from..from + LINE).contains(cell)
            {
                *cell = *cell - from + to;
            }
        }
    }

    /// Whether the host has enough registers for the code.
    pub(super) fn fits(&self) -> bool {
        self.assign(&host::REGISTERS).is_some()
    }

    pub(super) fn emit(&self, code: &mut CodeBuffer) -> Option<()> {
        host::emit(code, &self.assign(&host::REGISTERS)?, self.wide);
        Some(())
    }
}
