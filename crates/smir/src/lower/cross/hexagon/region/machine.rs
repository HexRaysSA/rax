//! Instruction selection interface of a region. The allocator assigns the
//! physical registers, and each host emits its own instructions for them.
use super::super::*;
use super::Probe;
use super::float::FloatCode;
use super::values::{Id, Micro};

/// Number of a general register of the host.
pub(super) type Phys = u8;

#[derive(Clone, Copy, Debug)]
pub(super) enum Operand {
    Register(Phys),
    Constant(u64),
    /// Register shifted to the left, for a machine that has SHIFTED_OPERANDS.
    Shifted(Phys, u8),
}

/// Condition of a branch, a selection or an exit.
#[derive(Clone, Copy, Debug)]
pub(super) enum Test {
    NotZero(Phys),
    Zero(Phys),
    Bit(Phys, u8),
    ClearBit(Phys, u8),
    Compare(Condition, OpWidth, Phys, Operand),
}

impl Test {
    /// Condition that the flags of `set_flags` have if the test holds.
    pub(super) fn condition(self) -> Condition {
        match self {
            Test::NotZero(_) | Test::Bit(..) => Condition::Ne,
            Test::Zero(_) | Test::ClearBit(..) => Condition::Eq,
            Test::Compare(condition, ..) => condition,
        }
    }

    /// The opposite of a test for zero or for a bit.
    pub(super) fn negated(self) -> Option<Self> {
        Some(match self {
            Test::NotZero(register) => Test::Zero(register),
            Test::Zero(register) => Test::NotZero(register),
            Test::Bit(register, bit) => Test::ClearBit(register, bit),
            Test::ClearBit(register, bit) => Test::Bit(register, bit),
            Test::Compare(..) => return None,
        })
    }
}

/// Home of a value in the whole region.
#[derive(Clone, Copy, Debug)]
pub(super) enum Place {
    Register(Phys),
    Cell(usize),
}

/// Places of the page address of a stream and of the distance from guest to
/// host addresses on this page.
#[derive(Clone, Copy, Debug)]
pub(super) struct Recent {
    pub(super) page: Place,
    pub(super) distance: Place,
}

impl Recent {
    /// The cell of a distance that also has a register, while its page has
    /// none. Both cells have to describe the same page at every exit.
    pub(super) fn second_place(self) -> Option<usize> {
        match (self.page, self.distance) {
            (Place::Cell(page), Place::Register(_)) => Some(page + 1),
            _ => None,
        }
    }
}

/// Position in the code that is bound once and may be used before that.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Label(pub(super) usize);

/// Frame register, code and budget are the arguments of a region. Methods
/// may use the reserved scratch registers of the host, but no other register
/// that they do not name.
pub(super) trait Machine {
    /// Registers for values of one packet.
    const TEMPORARIES: &'static [Phys];
    /// Registers that hold guest registers in the whole region.
    const PINNED: &'static [Phys];
    /// Temporaries that chunk loops overwrite.
    const LOOP_REGISTERS: &'static [Phys];
    /// Register that always reads as zero in stores.
    const ZERO: Option<Phys>;
    /// Register that `scratch` operations of the commit may use.
    const SCRATCH: Phys;
    /// `binary` takes a shifted operand for sums, differences and bitwise
    /// operations.
    const SHIFTED_OPERANDS: bool;
    /// Operations with values, tests for zero or for a bit, and conditional
    /// accesses do not change the condition flags.
    const KEEPS_FLAGS: bool;

    fn position(&self) -> usize;
    fn label(&mut self) -> Label;
    fn bind(&mut self, label: Label);
    /// Resolve every branch. None if one of them is out of range.
    fn finish(&mut self) -> Option<()>;

    /// Save the callee-saved registers and take over the arguments. The
    /// loader behind that notes the vector lines that the region can change,
    /// loads the pinned registers and jumps to a packet. Returns its
    /// position, where linked regions enter.
    fn prologue(&mut self, pinned: &[(Phys, usize)], lines: u64) -> usize;
    /// Emit the ends of the region. Both store the changed registers. `link`
    /// continues in the region that is linked to the address from `leave`,
    /// if there is one and the budget covers its packets. Otherwise it
    /// returns the exit number and the identity, like `epilogue`.
    fn ends(&mut self, changed: &[(Phys, usize)], identity: u16, link: Label, epilogue: Label);
    fn exit(&mut self, number: u32, epilogue: Label);
    /// Exit for a guest address, or for the one in the NEXT_PC cell.
    fn leave(&mut self, number: u32, pc: Option<u32>, link: Label);
    /// Take packets from the budget, or leave if it does not cover them.
    fn charge(&mut self, packets: u32, exhausted: Label);
    /// The budget with `charged` packets that were taken from it before.
    fn budget(&mut self, dst: Phys, charged: u32);

    /// None of these four changes the condition flags.
    fn constant(&mut self, dst: Phys, value: u64);
    fn copy(&mut self, dst: Phys, src: Phys);
    fn load_cell(&mut self, dst: Phys, cell: usize);
    fn store_cell(&mut self, cell: usize, src: Phys);

    /// The destination of a value may be one of its operands.
    fn encodable(op: Binary, width: OpWidth, value: u64) -> bool;
    fn binary(&mut self, op: Binary, width: OpWidth, dst: Phys, a: Phys, b: Operand);
    /// Set the condition flags for `truth`, `select` and `jump_flags`, which
    /// keep them. They hold the condition of the test, and all others for the
    /// operands of a comparison.
    fn set_flags(&mut self, test: Test);
    fn truth(&mut self, dst: Phys, condition: Condition);
    fn select(&mut self, dst: Phys, condition: Condition, a: Phys, b: Phys);
    fn count_zeros(&mut self, dst: Phys, leading: bool, width: OpWidth, src: Phys);
    fn byte_reverse(&mut self, dst: Phys, width: OpWidth, src: Phys);
    fn bit_reverse(&mut self, dst: Phys, width: OpWidth, src: Phys);
    fn field(&mut self, dst: Phys, src: Phys, lsb: u8, bits: u8, signed: bool);
    fn row(&mut self, dst: Phys, base: usize, mask: u64, index: Phys);
    /// Store a register in the cell that `row` would read.
    fn store_row(&mut self, base: usize, mask: u64, index: Phys, src: Phys);

    fn jump(&mut self, label: Label);
    fn jump_if(&mut self, test: Test, sense: bool, label: Label);
    fn jump_flags(&mut self, condition: Condition, sense: bool, label: Label);

    fn replay(&mut self, body: &[Micro], count: usize) -> Option<()>;
    /// Emit a kernel, which only uses the frame, the reserved scratch
    /// registers and vector registers that the caller does not keep. Lines of
    /// guest memory are at the host addresses in `hosts`.
    fn vectors(&mut self, kernel: &simd::Kernel, hosts: &[(Id, Phys)]) -> Option<()>;
    fn copy_line(&mut self, to: usize, from: usize);
    fn fence(&mut self);

    /// Compute in the floating point registers of the host. The destination
    /// can be one of the operands. `float_slow` is the rest of this code for
    /// special numbers and calls `function` for the arguments from `FLOAT`.
    fn float(&mut self, dst: Phys, code: &FloatCode);
    fn float_slow(&mut self, code: &FloatCode, function: Label);
    /// Store the operands behind the first cell of `REQUEST`, and call
    /// `function` with the arguments there. The destination can be one of the
    /// operands.
    fn request(&mut self, dst: Phys, number: u32, operands: [Phys; 2], function: Label);
    /// Emit a function that calls `callee` with the address of the cells from
    /// `arguments` and a number. It keeps all registers of the region.
    fn function(&mut self, arguments: usize, callee: *const ());

    /// Find the page of an address in the table of plain RAM pages. Returns
    /// the register with the distance from guest to host addresses on it,
    /// which is `scratch` or a reserved one. `scratch` differs from `address`
    /// and is undefined after a miss.
    fn find_page(&mut self, scratch: Phys, address: Phys, probe: Probe, miss: Label) -> Phys;
    /// The distance on the page of a stream, or `other` if the access needs
    /// another page.
    fn recall_page(
        &mut self,
        scratch: Phys,
        address: Phys,
        probe: Probe,
        recent: Recent,
        other: Label,
    ) -> Phys;
    /// Give the page to a stream that `find_page` has just found. The code
    /// can continue behind `recall_page` then.
    fn keep_page(&mut self, recent: Recent, distance: Phys);
    /// Add a distance to a guest address.
    fn host_address(&mut self, dst: Phys, address: Phys, distance: Phys);
    /// Zero-extended data at a host address, or zero for host address zero.
    /// The address of a scalar has its natural alignment.
    ///
    /// These four accesses take their place in the order of all accesses if
    /// other processors use the memory (`Options::ordered`).
    fn fetch(&mut self, dst: Phys, host: Phys, bytes: u32, optional: bool);
    /// `fetch` at the sum of a guest address and a distance. The destination
    /// can be the register of the address. `scratch` is undefined afterwards.
    fn fetch_near(&mut self, dst: Phys, scratch: Phys, address: Phys, distance: Phys, bytes: u32);
    fn fetch_line(&mut self, host: Phys, to: usize, optional: bool);
    fn store(&mut self, host: Phys, src: Phys, bytes: u32, optional: bool);
    /// Only bytes selected by the mask span are written.
    fn store_line(&mut self, host: Phys, from: usize, mask: Option<usize>, optional: bool);

    /// Accesses to the elements of a gather or a scatter, which can have any
    /// alignment and no order among themselves.
    fn fetch_element(&mut self, dst: Phys, host: Phys, bytes: u32);
    fn store_element(&mut self, host: Phys, src: Phys, bytes: u32);
    /// Add a register, which is undefined afterwards, to an aligned element.
    /// Two scatters of different threads add to it atomically (V69 HVX PRM
    /// §3.8).
    fn add_element(&mut self, host: Phys, addend: Phys, bytes: u32);
    /// Order all elements in between behind the accesses before `begin`, and
    /// in front of those after `end`. A group has only loads or only stores.
    fn begin_elements(&mut self, store: bool);
    fn end_elements(&mut self, store: bool);
}

/// Replay a recorded chunk loop with a packet emitter.
pub(super) fn replay(host: &mut impl Host, body: &[Micro], count: usize) -> Option<()> {
    let start = host.begin_chunks();
    for &micro in body {
        match micro {
            Micro::Load(reg, cell) => host.load(reg, cell),
            Micro::Store(cell, reg) => host.store(cell, reg),
            Micro::Immediate(reg, value) => host.immediate(reg, value),
            Micro::Copy(dst, src, width) => host.copy(dst, src, width),
            Micro::Binary(op, width) => host.binary(op, width),
            Micro::Compare(condition, width) => host.compare(condition, width)?,
            Micro::Select => host.select(),
            Micro::CountZeros(leading, width) => host.count_zeros(leading, width),
            Micro::ByteReverse(width) => host.byte_reverse(width),
            Micro::BitReverse(width) => {
                if !host.bit_reverse(width) {
                    return None;
                }
            }
            Micro::IndexedChunk(base) => host.indexed_chunk(base),
            Micro::LoadBin(bins) => host.load_bin(bins),
            Micro::StoreBin(bins) => host.store_bin(bins),
            Micro::ChunkIndex(reg) => host.chunk_index(reg),
            Micro::LoadChunk(reg, base) => host.load_chunk(reg, base),
            Micro::StoreChunk(base, reg) => host.store_chunk(base, reg),
        }
    }
    host.end_chunks(start, count)
}

/// Unbound branch and the position of its instruction.
pub(super) struct Fixup {
    pub(super) at: usize,
    pub(super) label: Label,
}

/// Branch targets of one region.
#[derive(Default)]
pub(super) struct Labels {
    positions: Vec<Option<usize>>,
    pub(super) fixups: Vec<Fixup>,
}

impl Labels {
    pub(super) fn create(&mut self) -> Label {
        self.positions.push(None);
        Label(self.positions.len() - 1)
    }

    pub(super) fn bind(&mut self, label: Label, position: usize) {
        debug_assert!(self.positions[label.0].is_none());
        self.positions[label.0] = Some(position);
    }

    pub(super) fn position(&self, label: Label) -> Option<usize> {
        self.positions[label.0]
    }

    pub(super) fn branch(&mut self, at: usize, label: Label) {
        self.fixups.push(Fixup { at, label });
    }
}
