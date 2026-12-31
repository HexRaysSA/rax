//! Values of one packet. The scalar lowering drives this module through the
//! same accumulator interface as the machine emitters. Frame cells that hold
//! scalars become names of values here, so only register files, loop operands
//! and vector lines are left in the frame when a region is emitted.
use super::super::float::{FloatOp, Kind, STATUS};
use super::super::memory::{ADDRESS, Action, ENABLED, GUARD_ADDRESS, VALUE};
use super::super::*;
use super::loops::Premise;
use super::streams::Stream;
use super::{
    ACCESSES, COUNTERS, Counter, FLOAT_FLAGS, LOCKED, PageAccess, Probe, Purpose, RANGES,
    RESERVED_BYTES, RESERVED_HOST, VECTOR_CELLS,
};
use OpWidth::{W32, W64};
use rax_model_hexagon::memory_access::width_bytes;
use std::collections::{HashMap, HashSet};

/// Index of the step that produces the value.
pub(super) type Id = u32;

/// A computation without side effects. Equal computations share one step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Value {
    Constant(u64),
    /// Register cell at packet entry.
    Home(usize),
    /// Packets that the budget still covers in front of this one.
    Budget,
    Binary(Binary, OpWidth, Id, Id),
    Compare(Condition, OpWidth, Id, Id),
    /// First value if the condition is not zero, otherwise the second.
    Select(Id, Id, Id),
    CountZeros(bool, OpWidth, Id),
    ByteReverse(OpWidth, Id),
    BitReverse(OpWidth, Id),
    /// `bits` bits from bit `lsb` upwards, extended to 64 bits.
    Field {
        source: Id,
        lsb: u8,
        bits: u8,
        signed: bool,
    },
}

/// One operation of a chunk loop. The packet emitters replay these on the
/// frame, using only their documented scratch registers.
#[derive(Clone, Copy, Debug)]
pub(super) enum Micro {
    Load(Reg, usize),
    Store(usize, Reg),
    Immediate(Reg, u64),
    Copy(Reg, Reg, OpWidth),
    Binary(Binary, OpWidth),
    Compare(Condition, OpWidth),
    Select,
    CountZeros(bool, OpWidth),
    ByteReverse(OpWidth),
    BitReverse(OpWidth),
    IndexedChunk(usize),
    LoadBin(vectors::Bins),
    StoreBin(vectors::Bins),
    ChunkIndex(Reg),
    LoadChunk(Reg, usize),
    StoreChunk(usize, Reg),
}

#[derive(Clone, Debug)]
pub(super) enum Step {
    Value(Value),
    /// Read a frame cell that an earlier loop wrote.
    Cell(usize),
    /// Read cell `base + (index & mask)`.
    Row {
        base: usize,
        mask: u64,
        index: Id,
    },
    Put(usize, Id),
    Loop {
        body: Vec<Micro>,
        count: usize,
    },
    /// Vector operation in SIMD registers.
    Vectors(simd::Kernel),
    /// Copy one vector line between two frame spans.
    CopyLine {
        to: usize,
        from: usize,
    },
    Fence,
    /// Operation in the floating point registers of the host. An operation
    /// that rounds needs `STATUS` of USR. The new flags are in the upper half
    /// of a narrow result, and in FLOAT_FLAGS behind one of 64 bits.
    Float {
        op: FloatOp,
        operands: [Id; 3],
        status: Option<Id>,
    },
    /// Answer to a request to the translation buffer of a Monitor. See
    /// `system::request`.
    Request {
        number: u32,
        operands: [Id; 2],
    },
    /// Leave the packet before any architectural effect if not zero.
    Guard(Id),
    /// The same for two enabled writes of one register. Their exception
    /// precedes those of all accesses.
    Exclude(Id),
    /// Host address of a checked access, or zero if it is disabled.
    Translate {
        address: Id,
        enabled: Option<Id>,
        probe: Probe,
        /// Accesses that expect the same page.
        stream: Option<Stream>,
    },
    /// Data at a translated address, or zero if the access is disabled.
    Fetch {
        host: Id,
        enabled: Option<Id>,
        bytes: u32,
    },
    /// Fetched data with the bytes that the store in front of the load changes,
    /// if the two have some in common. See `overlaps`.
    Forward {
        data: Id,
        /// Host addresses.
        load: Id,
        store: Id,
        /// Value of the store with its bytes in the order of memory.
        stored: Id,
        /// Bytes of the load and of the store.
        bytes: u32,
        size: u32,
        /// Both can be disabled, and then have the same host address.
        optional: bool,
    },
    FetchLine {
        host: Id,
        enabled: Option<Id>,
        to: usize,
    },
    /// Leave the packet if the condition is not zero, because the frame does
    /// not have the range of a gather or a scatter at this address.
    Confine {
        outside: Id,
        address: Id,
        scatter: bool,
    },
    /// Read all enabled elements into a line. The other bytes become zero.
    Gather {
        elements: Elements,
        to: usize,
    },
    /// Translate the enabled elements of a scatter for `Store::Elements`.
    Locate(Elements),
}

/// Elements of a gather or a scatter, whose addresses and byte enables are
/// lines of the frame.
#[derive(Clone, Copy, Debug)]
pub(super) struct Elements {
    /// Bytes of an element, two or four.
    pub(super) bytes: u32,
    /// Two addresses per chunk of 64 data bits. The second line is only used
    /// for halfwords.
    pub(super) addresses: [usize; 2],
    pub(super) mask: usize,
    /// A scatter that adds to memory. It clears the low bits of the addresses
    /// and has no mask.
    pub(super) add: bool,
    pub(super) scatter: bool,
    /// The vCPU can transfer the elements instead of the code (`SERVED`).
    pub(super) served: bool,
}

/// Guest memory written when the packet commits, in slot order.
#[derive(Clone, Copy, Debug)]
pub(super) enum Store {
    Scalar {
        host: Id,
        value: Id,
        enabled: Option<Id>,
        bytes: u32,
        release: bool,
    },
    Line {
        host: Id,
        from: usize,
        mask: Option<usize>,
        enabled: Option<Id>,
    },
    /// Elements of a line at the addresses that `Step::Locate` found, or
    /// their sums with memory.
    Elements { elements: Elements, from: usize },
}

struct Loop {
    body: Vec<Micro>,
    /// Cells read before the loop writes them.
    inputs: Vec<usize>,
    written: HashSet<usize>,
}

/// The second access is prepared with the first one already issued.
#[derive(Clone, Copy)]
pub(super) struct Issued {
    pub(super) address: Id,
    pub(super) host: Id,
    pub(super) enabled: Option<Id>,
    pub(super) bytes: u32,
    write: bool,
}

pub(super) struct Recorder {
    pub(super) steps: Vec<Step>,
    pub(super) stores: Vec<Store>,
    known: HashMap<Value, Id>,
    /// Upper bound of the significant bits of each step.
    significant: Vec<u8>,
    pub(super) cells: HashMap<usize, Id>,
    memory: HashSet<usize>,
    registers: [Option<Id>; 3],
    active: Option<Loop>,
    issued: Vec<Issued>,
    gathered: bool,
    /// A scatter was issued. The packet has no other access behind it.
    scattered: bool,
    /// A memory update stores its result after the last leaf.
    update: Option<(Id, u32)>,
    arguments: usize,
    pub(super) lock: Option<Lock>,
    direct_bit_reverse: bool,
    /// Scalars in memory start with their most significant byte. The bytes of
    /// vector lines and of vector elements keep their order in memory.
    big_endian: bool,
    vectors: Option<simd::Machine>,
    /// A run can end behind every packet (`Options::single`).
    pub(super) single: bool,
    /// The packet ends the copy of a loop.
    pub(super) premise: Option<Premise>,
    /// Registers with a value that the copy of a loop takes as given.
    pub(super) given: HashMap<usize, u64>,
    /// Registers that count shifts of vectors or select lanes, and whether they
    /// select their order.
    pub(super) amounts: Vec<(usize, bool)>,
    pub(super) supported: bool,
}

/// Effect of a packet on the reservation in the frame.
#[derive(Clone, Copy, Debug)]
pub(super) enum Lock {
    /// A load-locked instruction reserves these bytes.
    Reserve { host: Id, address: Id, bytes: u32 },
    /// A store-conditional instruction ends its reservation.
    Release,
}

/// First cell for loop operands that have a register cell as their name.
/// These cells only live from one `Put` to the end of the next loop.
pub(super) const ARGUMENTS: usize = super::ARGUMENTS;

fn scratch(reg: Reg) -> usize {
    match reg {
        A => 0,
        B => 1,
        C => 2,
    }
}

pub(super) fn low_mask(bits: u32) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1 << bits) - 1
    }
}

fn compare(condition: Condition, width: OpWidth, a: u64, b: u64) -> Option<bool> {
    use Condition::*;
    let (a, b, x, y) = if width == W32 {
        let (a, b) = (a as u32, b as u32);
        (
            u64::from(a),
            u64::from(b),
            i64::from(a as i32),
            i64::from(b as i32),
        )
    } else {
        (a, b, a as i64, b as i64)
    };
    Some(match condition {
        Eq => a == b,
        Ne => a != b,
        Ult => a < b,
        Ule => a <= b,
        Ugt => a > b,
        Uge => a >= b,
        Slt => x < y,
        Sle => x <= y,
        Sgt => x > y,
        Sge => x >= y,
        _ => return None,
    })
}

pub(super) fn inverted(condition: Condition) -> Option<Condition> {
    use Condition::*;
    Some(match condition {
        Eq => Ne,
        Ne => Eq,
        Ult => Uge,
        Uge => Ult,
        Ule => Ugt,
        Ugt => Ule,
        Slt => Sge,
        Sge => Slt,
        Sle => Sgt,
        Sgt => Sle,
        _ => return None,
    })
}

pub(super) fn fold(op: Binary, width: OpWidth, a: u64, b: u64) -> u64 {
    if width == W32 {
        let (a, b) = (a as u32, b as u32);
        return u64::from(match op {
            Add => a.wrapping_add(b),
            Sub => a.wrapping_sub(b),
            And => a & b,
            Or => a | b,
            Xor => a ^ b,
            Mul => a.wrapping_mul(b),
            Shl => a.wrapping_shl(b),
            Shr => a.wrapping_shr(b),
            Sar => (a as i32).wrapping_shr(b) as u32,
            Rol => a.rotate_left(b & 31),
            Ror => a.rotate_right(b & 31),
        });
    }
    match op {
        Add => a.wrapping_add(b),
        Sub => a.wrapping_sub(b),
        And => a & b,
        Or => a | b,
        Xor => a ^ b,
        Mul => a.wrapping_mul(b),
        Shl => a.wrapping_shl(b as u32),
        Shr => a.wrapping_shr(b as u32),
        Sar => (a as i64).wrapping_shr(b as u32) as u64,
        Rol => a.rotate_left(b as u32 & 63),
        Ror => a.rotate_right(b as u32 & 63),
    }
}

/// Registers that outlive the packet. OLD_PRED names the same registers as
/// PRED, because the packet writes only become visible at its end.
fn home(cell: usize) -> Option<usize> {
    match cell {
        0..OLD_PRED => Some(cell),
        OLD_PRED..CLAIMS => Some(cell - OLD_PRED + PRED),
        CONTROL_START..CONTROL_END => Some(cell),
        RESERVED_HOST..ARGUMENTS => Some(cell),
        _ => None,
    }
}

const CONTROL_START: usize = crate::abi::hexagon::frame::CONTROL;
const CONTROL_END: usize = CONTROL_START + 32;

impl Recorder {
    pub(super) fn new(
        direct_bit_reverse: bool,
        big_endian: bool,
        vectors: Option<simd::Machine>,
    ) -> Self {
        Self {
            steps: Vec::new(),
            stores: Vec::new(),
            known: HashMap::new(),
            significant: Vec::new(),
            cells: HashMap::new(),
            memory: HashSet::new(),
            registers: [None; 3],
            active: None,
            issued: Vec::new(),
            gathered: false,
            scattered: false,
            update: None,
            arguments: 0,
            lock: None,
            direct_bit_reverse,
            big_endian,
            vectors,
            single: false,
            premise: None,
            given: HashMap::new(),
            amounts: Vec::new(),
            supported: true,
        }
    }

    pub(super) fn step(&mut self, step: Step, significant: u8) -> Id {
        let id = self.steps.len() as Id;
        self.steps.push(step);
        self.significant.push(significant);
        id
    }

    pub(super) fn constant(&mut self, value: u64) -> Id {
        self.value(Value::Constant(value))
    }

    pub(super) fn as_constant(&self, id: Id) -> Option<u64> {
        match self.steps[id as usize] {
            Step::Value(Value::Constant(value)) => Some(value),
            _ => None,
        }
    }

    pub(super) fn as_value(&self, id: Id) -> Option<Value> {
        match self.steps[id as usize] {
            Step::Value(value) => Some(value),
            _ => None,
        }
    }

    pub(super) fn bits(&self, id: Id) -> u32 {
        u32::from(self.significant[id as usize])
    }

    pub(super) fn field(&mut self, source: Id, lsb: u32, bits: u32, signed: bool) -> Id {
        self.value(Value::Field {
            source,
            lsb: lsb as u8,
            bits: bits as u8,
            signed,
        })
    }

    pub(super) fn word(&mut self, id: Id) -> Id {
        self.field(id, 0, 32, false)
    }

    /// Return an existing or simplified value where that is possible.
    pub(super) fn value(&mut self, value: Value) -> Id {
        if let Some(constant) = self.established(value) {
            return self.constant(constant);
        }
        if let Some(id) = self.simplify(value) {
            return id;
        }
        if let Some(&id) = self.known.get(&value) {
            return id;
        }
        let significant = self.significant_bits(value);
        let id = self.step(Step::Value(value), significant);
        self.known.insert(value, id);
        id
    }

    fn significant_bits(&self, value: Value) -> u8 {
        let limit = |width: OpWidth| if width == W32 { 32 } else { 64 };
        let bits = match value {
            Value::Constant(value) => 64 - value.leading_zeros(),
            Value::Home(PRED..OLD_PRED) => 8,
            Value::Home(RESERVED_HOST | COUNTERS..ARGUMENTS) => 64,
            Value::Home(_) | Value::Budget => 32,
            Value::Binary(op, width, a, b) => {
                let (x, y) = (self.bits(a), self.bits(b));
                let bits = match op {
                    And => x.min(y),
                    Or | Xor => x.max(y),
                    Add => x.max(y) + 1,
                    Mul => x + y,
                    Shr if width == W64 => match self.as_constant(b) {
                        Some(count) => x.saturating_sub(count as u32 & 63),
                        None => x,
                    },
                    Shl => match self.as_constant(b) {
                        Some(count) => x + (count as u32 & 63),
                        None => 64,
                    },
                    _ => 64,
                };
                bits.min(limit(width))
            }
            Value::Compare(..) => 1,
            Value::Select(_, a, b) => self.bits(a).max(self.bits(b)),
            Value::CountZeros(..) => 7,
            Value::ByteReverse(width, _) | Value::BitReverse(width, _) => limit(width),
            Value::Field { signed: true, .. } => 64,
            Value::Field {
                source, lsb, bits, ..
            } => u32::from(bits).min(self.bits(source).saturating_sub(lsb.into())),
        };
        bits.min(64) as u8
    }

    fn simplify(&mut self, value: Value) -> Option<Id> {
        match value {
            Value::Binary(op, width, a, b) => self.simplify_binary(op, width, a, b),
            Value::Compare(condition, width, a, b) => {
                if let (Some(x), Some(y)) = (self.as_constant(a), self.as_constant(b)) {
                    let result = compare(condition, width, x, y)?;
                    return Some(self.constant(u64::from(result)));
                }
                if width == W32 {
                    let (low, other) = (self.low(a), self.low(b));
                    if (low, other) != (a, b) {
                        return Some(self.value(Value::Compare(condition, width, low, other)));
                    }
                }
                // A comparison of a truth value with zero or one.
                if self.bits(a) == 1
                    && let Some(y @ 0..=1) = self.as_constant(b)
                {
                    match (condition, y) {
                        (Condition::Ne | Condition::Ugt, 0) | (Condition::Eq, 1) => return Some(a),
                        (Condition::Eq | Condition::Ule, 0) | (Condition::Ne, 1) => {
                            return self.not(a);
                        }
                        _ => {}
                    }
                }
                None
            }
            Value::Select(condition, a, b) => self.simplify_select(condition, a, b),
            Value::Field {
                source,
                lsb,
                bits,
                signed,
            } => self.simplify_field(source, lsb.into(), bits.into(), signed),
            Value::ByteReverse(width, a) => {
                let value = self.as_constant(a)?;
                Some(self.constant(if width == W32 {
                    (value as u32).swap_bytes().into()
                } else {
                    value.swap_bytes()
                }))
            }
            _ => None,
        }
    }

    fn simplify_binary(&mut self, op: Binary, width: OpWidth, a: Id, b: Id) -> Option<Id> {
        let (x, y) = (self.as_constant(a), self.as_constant(b));
        if let (Some(x), Some(y)) = (x, y) {
            return Some(self.constant(fold(op, width, x, y)));
        }
        // Constants go to the right, where both machines take immediates.
        if x.is_some() && matches!(op, Add | And | Or | Xor | Mul) {
            return Some(self.value(Value::Binary(op, width, b, a)));
        }
        if x == Some(0) && matches!(op, Shl | Shr | Sar) {
            return Some(a);
        }
        let ones = low_mask(if width == W32 { 32 } else { 64 });
        if matches!(op, Sub) && x.is_some_and(|x| x & ones == ones) {
            let ones = self.constant(ones);
            return Some(self.value(Value::Binary(Xor, width, b, ones)));
        }
        let narrow = width == W64 || self.bits(a) <= 32;
        let same = |this: &mut Self| {
            if narrow { a } else { this.word(a) }
        };
        if a == b {
            match op {
                And | Or => return Some(same(self)),
                Xor | Sub => return Some(self.constant(0)),
                _ => {}
            }
        }
        if let Some(value) = self.combine_selections(op, width, a, b) {
            return Some(value);
        }
        let y = y?;
        match (op, y) {
            (Add | Sub | Or | Xor | Shl | Shr | Sar | Rol | Ror, 0) | (Mul, 1) => {
                return Some(same(self));
            }
            (And | Mul, 0) => return Some(self.constant(0)),
            (Or, u64::MAX) if width == W64 => return Some(b),
            (Mul, _) if y.is_power_of_two() && (width == W64 || y < 1 << 32) => {
                let count = self.constant(u64::from(y.trailing_zeros()));
                return Some(self.value(Value::Binary(Shl, width, a, count)));
            }
            _ => {}
        }
        let effective = y & if width == W64 { u64::MAX } else { 0xffff_ffff };
        match op {
            And => {
                if let Some(value) = self.simplify_mask(a, effective) {
                    return Some(value);
                }
                let known = low_mask(self.bits(a));
                if effective & known == known {
                    return Some(same(self));
                }
                if (effective & known).wrapping_add(1).is_power_of_two() {
                    let bits = (effective & known).trailing_ones();
                    if bits != 0 {
                        return Some(self.field(a, 0, bits, false));
                    }
                }
                // (x & m) & n
                if let Some(Value::Binary(And, inner, source, mask)) = self.as_value(a)
                    && let Some(mask) = self.as_constant(mask)
                {
                    let limit = if inner == W32 { 0xffff_ffff } else { u64::MAX };
                    let mask = self.constant(mask & effective & limit);
                    return Some(self.value(Value::Binary(And, W64, source, mask)));
                }
                None
            }
            Add | Sub => {
                let signed = |op: Binary, value: u64| match op {
                    Sub => value.wrapping_neg(),
                    _ => value,
                };
                let addend = signed(op, y);
                // (x + c) + d, for register updates with several increments.
                if let Some(Value::Binary(inner @ (Add | Sub), first_width, source, first)) =
                    self.as_value(a)
                    && (first_width == W64 || width == W32)
                    && let Some(first) = self.as_constant(first)
                {
                    let sum = self.constant(signed(inner, first).wrapping_add(addend));
                    return Some(self.value(Value::Binary(Add, width, source, sum)));
                }
                // Address calculations subtract a constant in several ways.
                // Use one of them, so equal addresses are equal values.
                let addend = if width == W32 {
                    i64::from(addend as i32)
                } else {
                    addend as i64
                };
                let canonical = if addend < 0 { Sub } else { Add };
                let size = addend.unsigned_abs();
                if (canonical, size) == (op, y) {
                    return None;
                }
                let size = self.constant(size);
                Some(self.value(Value::Binary(canonical, width, a, size)))
            }
            Xor if y == 1 && self.bits(a) == 1 => self.not(a),
            Shr if width == W64 => {
                let count = y as u32 & 63;
                if let Some(Value::Binary(Shl, W64, source, left)) = self.as_value(a)
                    && let Some(left) = self.as_constant(left)
                    && left <= u64::from(count)
                    && left < 64
                {
                    return Some(self.field(source, count - left as u32, 64 - count, false));
                }
                (count != 0).then(|| self.field(a, count, 64 - count, false))
            }
            Sar if width == W64 => {
                let count = y as u32 & 63;
                if let Some(Value::Binary(Shl, W64, source, left)) = self.as_value(a)
                    && let Some(left) = self.as_constant(left)
                    && left <= u64::from(count)
                    && left < 64
                {
                    return Some(self.field(source, count - left as u32, 64 - count, true));
                }
                (count != 0).then(|| self.field(a, count, 64 - count, true))
            }
            _ => None,
        }
    }

    fn unsupported(&mut self) -> Id {
        self.supported = false;
        self.constant(0)
    }

    fn register(&mut self, reg: Reg) -> Id {
        match self.registers[scratch(reg)] {
            Some(id) => id,
            None => self.unsupported(),
        }
    }

    fn set(&mut self, id: Id) {
        self.registers[scratch(A)] = Some(id);
    }

    /// Current value of a cell, which is its entry value at first.
    pub(super) fn cell(&mut self, cell: usize) -> Id {
        if let Some(&id) = self.cells.get(&cell) {
            return id;
        }
        if let Some((counter, high)) = Counter::of_control(cell) {
            let value = self.counter(counter);
            return self.field(value, if high { 32 } else { 0 }, 32, false);
        }
        if let Some(home) = home(cell) {
            return self.value(Value::Home(home));
        }
        match cell {
            CLAIMS | CONFLICT | STICKY | FRAME_FAULT | P3_SELECTED => self.constant(0),
            _ if self.memory.contains(&cell) => {
                let id = self.step(Step::Cell(cell), 64);
                self.cells.insert(cell, id);
                id
            }
            _ => self.unsupported(),
        }
    }

    fn micro(&mut self, micro: Micro) -> bool {
        let Some(active) = &mut self.active else {
            return false;
        };
        match micro {
            Micro::Load(_, cell)
                if !active.written.contains(&cell) && !active.inputs.contains(&cell) =>
            {
                active.inputs.push(cell);
            }
            Micro::Store(cell, _) => {
                active.written.insert(cell);
            }
            _ => {}
        }
        active.body.push(micro);
        true
    }

    /// Leave a locked access to the vCPU while that holds or shares the
    /// reservation monitor, and a store-conditional instruction with another
    /// size than its reservation. Returns whether a store-conditional
    /// instruction has a reservation. It accesses no memory without one.
    fn guard_locked(&mut self, store: bool, bytes: u32) -> Option<Id> {
        let held = self.value(Value::Home(LOCKED));
        if !store {
            self.step(Step::Guard(held), 0);
            return None;
        }
        let host = self.value(Value::Home(RESERVED_HOST));
        let zero = self.constant(0);
        let exists = self.value(Value::Compare(Condition::Ne, W64, host, zero));
        let reserved = self.value(Value::Home(RESERVED_BYTES));
        let bytes = self.constant(bytes.into());
        let differs = self.value(Value::Compare(Condition::Ne, W32, reserved, bytes));
        let needed = self.value(Value::Select(exists, differs, held));
        self.step(Step::Guard(needed), 0);
        Some(exists)
    }

    /// Issue a gather or a scatter. False if it needs the vCPU.
    fn issue_elements(&mut self, plan: memory::Indexed) -> bool {
        // An earlier store of the packet could overlap with an element of the
        // gather. The elements of a scatter are written behind it.
        if plan.gather().is_some() && self.issued.iter().any(|issued| issued.write) {
            return false;
        }
        let line = |span: vectors::Span| span.base(VECTOR_CELLS);
        let (Some(first), Some(mask)) = (line(plan.first), line(plan.mask)) else {
            return false;
        };
        let (bytes, second) = match plan.second.map(line) {
            Some(Some(second)) => (2, second),
            Some(None) => return false,
            None => (4, first),
        };
        let elements = Elements {
            bytes,
            addresses: [first, second],
            mask,
            add: matches!(
                plan.direction,
                memory::IndexDirection::Scatter { add: true, .. }
            ),
            scatter: plan.gather().is_none(),
            served: self.single,
        };

        let (address, limit) = (self.cell(ADDRESS), self.cell(VALUE));
        let (address, limit) = (self.word(address), self.word(limit));
        let scatter = elements.scatter;
        // An invalid modifier or region is an exception, like a range that no
        // mapping contains.
        let zero = self.constant(0);
        let enabled = self.cell(ENABLED);
        let invalid = self.value(Value::Compare(Condition::Eq, W64, enabled, zero));
        let confine = Step::Confine {
            outside: invalid,
            address,
            scatter,
        };
        self.step(confine, 0);
        let range = RANGES + if scatter { 2 } else { 0 };
        let start = self.value(Value::Home(range));
        let last = self.value(Value::Home(range + 1));
        let distance = self.value(Value::Binary(Sub, W32, address, start));
        let end = self.value(Value::Binary(Add, W64, distance, limit));
        let span = self.value(Value::Binary(Sub, W32, last, start));
        let outside = self.value(Value::Compare(Condition::Ugt, W64, end, span));
        let confine = Step::Confine {
            outside,
            address,
            scatter,
        };
        self.step(confine, 0);
        match plan.direction {
            memory::IndexDirection::Gather(reply) => {
                let Some(to) = line(reply) else {
                    return false;
                };
                self.step(Step::Gather { elements, to }, 0);
                self.gathered = true;
            }
            memory::IndexDirection::Scatter { source, .. } => {
                let Some(from) = line(source) else {
                    return false;
                };
                self.step(Step::Locate(elements), 0);
                self.stores.push(Store::Elements { elements, from });
                self.scattered = true;
            }
        }
        true
    }

    /// Value of a scalar whose bytes were read from memory by the host, or
    /// the reverse. The host reads and writes the least significant byte first.
    fn ordered(&mut self, data: Id, bytes: u32) -> Id {
        match bytes {
            _ if !self.big_endian => data,
            2 => {
                let word = self.value(Value::ByteReverse(W32, data));
                self.field(word, 16, 16, false)
            }
            4 => self.value(Value::ByteReverse(W32, data)),
            8 => self.value(Value::ByteReverse(W64, data)),
            _ => data,
        }
    }

    /// Issue a request of the packet. False if it needs the vCPU.
    fn issue(&mut self, kind: TransferKind) -> bool {
        if self.scattered {
            return false;
        }
        if let TransferKind::Indexed(plan) = kind {
            return self.issue_elements(plan);
        }
        let enabled = self.cell(ENABLED);
        let mut enabled = match self.as_constant(enabled) {
            Some(1) => None,
            Some(_) => return false,
            None => Some(self.test(enabled)),
        };
        let address = self.cell(ADDRESS);
        let address = self.word(address);
        use PageAccess::{Locked, Read, Write};
        let (access, bytes, purpose) = match kind {
            TransferKind::Scalar(action, width) => {
                let (access, purpose) = match action {
                    Action::Load => (Read, Purpose::Scalar),
                    Action::LoadBytes => (Read, Purpose::Bytes),
                    Action::Store => (Write, Purpose::Scalar),
                    Action::Release => (Write, Purpose::Bytes),
                    Action::ModifyRead => (Write, Purpose::Modify),
                    Action::ModifyWrite => return false,
                };
                (access, width_bytes(width), purpose)
            }
            TransferKind::ZeroLine => (Write, 32, Purpose::ZeroLine),
            TransferKind::Vector(line) if line.is_load() => (Read, 128, Purpose::Line),
            TransferKind::Vector(_) if self.gathered => (Write, 128, Purpose::GatheredLine),
            TransferKind::Vector(_) => (Write, 128, Purpose::Line),
            TransferKind::LoadLocked(width) => (Locked, width_bytes(width), Purpose::Exclusive),
            TransferKind::StoreConditional(width) => {
                (Write, width_bytes(width), Purpose::Exclusive)
            }
            _ => return false,
        };
        let aligned = match kind {
            TransferKind::Vector(line) => line.aligned(),
            _ => true,
        };
        let write = access == Write;
        let locked = purpose == Purpose::Exclusive;
        if locked {
            if !self.issued.is_empty() || enabled.is_some() {
                return false;
            }
            enabled = self.guard_locked(write, bytes);
        }
        let slot = self.issued.len();
        if slot == ACCESSES {
            return false;
        }
        // A scalar load sees the store in front of it. No packet has another
        // access that reads memory behind a store.
        let earlier = self.issued.iter().copied().find(|access| access.write);
        let reads = !write || purpose == Purpose::Modify;
        let loads = matches!(
            kind,
            TransferKind::Scalar(Action::Load | Action::LoadBytes, _)
        );
        if earlier.is_some() && reads && !loads {
            return false;
        }
        if aligned && !locked && !matches!(kind, TransferKind::Vector(_)) {
            // The lifter guards the same address that it accesses.
            let guard = self.cell(GUARD_ADDRESS);
            let guard = self.word(guard);
            if guard != address {
                return false;
            }
        }
        let host = self.step(
            Step::Translate {
                address,
                enabled,
                probe: Probe {
                    access,
                    bytes,
                    aligned,
                    purpose,
                    slot: slot as u8,
                },
                stream: None,
            },
            64,
        );
        let issued = Issued {
            address,
            host,
            enabled,
            bytes,
            write,
        };
        self.issued.push(issued);
        match kind {
            TransferKind::Scalar(action @ (Action::Load | Action::LoadBytes), _) => {
                let mut data = self.step(
                    Step::Fetch {
                        host,
                        enabled,
                        bytes,
                    },
                    (bytes * 8) as u8,
                );
                if let Some(store) = earlier {
                    let Some(&Store::Scalar { value, .. }) = self.stores.last() else {
                        return false;
                    };
                    data = self.forward(&issued, &store, value, data);
                }
                // The first byte of a sequence of bytes is always the lowest.
                if action == Action::Load {
                    data = self.ordered(data, bytes);
                }
                self.cells.insert(VALUE, data);
            }
            TransferKind::Scalar(Action::ModifyRead, _) => {
                let data = self.step(
                    Step::Fetch {
                        host,
                        enabled,
                        bytes,
                    },
                    (bytes * 8) as u8,
                );
                let data = self.ordered(data, bytes);
                self.cells.insert(VALUE, data);
                self.update = Some((host, bytes));
            }
            TransferKind::LoadLocked(_) => {
                let fetch = Step::Fetch {
                    host,
                    enabled: None,
                    bytes,
                };
                let data = self.step(fetch, (bytes * 8) as u8);
                let data = self.ordered(data, bytes);
                self.cells.insert(VALUE, data);
                self.lock = Some(Lock::Reserve {
                    host,
                    address,
                    bytes,
                });
            }
            TransferKind::StoreConditional(_) => {
                // Both are zero without a reservation.
                let reserved = self.value(Value::Home(RESERVED_HOST));
                let other = Value::Compare(Condition::Ne, W64, host, reserved);
                let other = self.value(other);
                self.step(Step::Guard(other), 0);
                let value = self.cell(VALUE);
                let value = self.ordered(value, bytes);
                self.stores.push(Store::Scalar {
                    host,
                    value,
                    enabled,
                    bytes,
                    release: false,
                });
                // The status is zero after a store.
                let zero = self.constant(0);
                let status = self.value(Value::Compare(Condition::Eq, W64, reserved, zero));
                self.cells.insert(VALUE, status);
                self.lock = Some(Lock::Release);
            }
            TransferKind::Scalar(action @ (Action::Store | Action::Release), _) => {
                let value = self.cell(VALUE);
                let value = self.ordered(value, bytes);
                self.stores.push(Store::Scalar {
                    host,
                    value,
                    enabled,
                    bytes,
                    release: action == Action::Release,
                });
            }
            TransferKind::ZeroLine => {
                let zero = self.constant(0);
                for offset in (0..32).step_by(8) {
                    let offset = self.constant(offset);
                    let host = self.value(Value::Binary(Add, W64, host, offset));
                    self.stores.push(Store::Scalar {
                        host,
                        value: zero,
                        enabled,
                        bytes: 8,
                        release: false,
                    });
                }
            }
            TransferKind::Vector(line) => match line.spans() {
                (to, None) if line.is_load() => {
                    self.step(Step::FetchLine { host, enabled, to }, 0);
                }
                (from, mask) => self.stores.push(Store::Line {
                    host,
                    from,
                    mask,
                    enabled,
                }),
            },
            _ => return false,
        }
        true
    }

    /// Leave the packet for the exceptions that its arithmetic has found so
    /// far, unless an earlier exit has tested the same value.
    fn guard_exceptions(&mut self) {
        for cell in [CONFLICT, FRAME_FAULT] {
            let fault = self.cell(cell);
            if self.as_constant(fault) == Some(0) {
                continue;
            }
            let step = if cell == CONFLICT {
                Step::Exclude(fault)
            } else {
                Step::Guard(fault)
            };
            let known = self
                .steps
                .iter()
                .any(|step| matches!(*step, Step::Exclude(id) | Step::Guard(id) if id == fault));
            if !known {
                self.step(step, 0);
            }
        }
    }

    /// Add the exits and the store of a memory update after the last leaf.
    pub(super) fn complete(&mut self) -> bool {
        if self.active.is_some() {
            return false;
        }
        self.guard_exceptions();
        if let Some((host, bytes)) = self.update.take() {
            let (address, guard) = (self.cell(ADDRESS), self.cell(GUARD_ADDRESS));
            if self.word(address) != self.word(guard) {
                return false;
            }
            let value = self.cell(VALUE);
            let value = self.ordered(value, bytes);
            self.stores.push(Store::Scalar {
                host,
                value,
                enabled: None,
                bytes,
                release: false,
            });
        }
        self.supported
    }
}

impl Host for Recorder {
    fn load(&mut self, reg: Reg, cell: usize) {
        if !self.micro(Micro::Load(reg, cell)) {
            let id = self.cell(cell);
            self.registers[scratch(reg)] = Some(id);
        }
    }

    fn store(&mut self, cell: usize, reg: Reg) {
        if !self.micro(Micro::Store(cell, reg)) {
            let id = self.register(reg);
            self.cells.insert(cell, id);
        }
    }

    fn immediate(&mut self, reg: Reg, value: u64) {
        if !self.micro(Micro::Immediate(reg, value)) {
            let id = self.constant(value);
            self.registers[scratch(reg)] = Some(id);
        }
    }

    fn copy(&mut self, dst: Reg, src: Reg, width: OpWidth) {
        if !self.micro(Micro::Copy(dst, src, width)) {
            let mut id = self.register(src);
            if width == W32 {
                id = self.word(id);
            }
            self.registers[scratch(dst)] = Some(id);
        }
    }

    fn binary(&mut self, op: Binary, width: OpWidth) {
        if !self.micro(Micro::Binary(op, width)) {
            let (a, b) = (self.register(A), self.register(B));
            let id = self.value(Value::Binary(op, width, a, b));
            self.set(id);
        }
    }

    fn compare(&mut self, condition: Condition, width: OpWidth) -> Option<()> {
        // Both machines implement these ten conditions.
        inverted(condition)?;
        if !self.micro(Micro::Compare(condition, width)) {
            let (a, b) = (self.register(A), self.register(B));
            let id = self.value(Value::Compare(condition, width, a, b));
            self.set(id);
        }
        Some(())
    }

    fn select(&mut self) {
        if !self.micro(Micro::Select) {
            let (a, b, c) = (self.register(A), self.register(B), self.register(C));
            let id = self.value(Value::Select(c, a, b));
            self.set(id);
        }
    }

    fn count_zeros(&mut self, leading: bool, width: OpWidth) {
        if !self.micro(Micro::CountZeros(leading, width)) {
            let a = self.register(A);
            let id = self.value(Value::CountZeros(leading, width, a));
            self.set(id);
        }
    }

    fn byte_reverse(&mut self, width: OpWidth) {
        if !self.micro(Micro::ByteReverse(width)) {
            let a = self.register(A);
            let id = self.value(Value::ByteReverse(width, a));
            self.set(id);
        }
    }

    fn bit_reverse(&mut self, width: OpWidth) -> bool {
        if !self.direct_bit_reverse {
            return false;
        }
        if !self.micro(Micro::BitReverse(width)) {
            let a = self.register(A);
            let id = self.value(Value::BitReverse(width, a));
            self.set(id);
        }
        true
    }

    fn cabac_row(&mut self) {
        let index = self.register(A);
        let id = self.step(
            Step::Row {
                base: FIRST_TEMP,
                mask: CABAC_ROWS as u64 - 1,
                index,
            },
            64,
        );
        self.set(id);
        self.supported &= self.active.is_none();
    }

    fn indexed_chunk(&mut self, base: usize) {
        if !self.micro(Micro::IndexedChunk(base)) {
            let index = self.register(A);
            let id = self.step(
                Step::Row {
                    base,
                    mask: 15,
                    index,
                },
                64,
            );
            self.set(id);
        }
    }

    fn load_bin(&mut self, bins: vectors::Bins) {
        self.supported &= self.micro(Micro::LoadBin(bins));
    }

    fn store_bin(&mut self, bins: vectors::Bins) {
        self.supported &= self.micro(Micro::StoreBin(bins));
    }

    fn begin_chunks(&mut self) -> usize {
        self.supported &= self.active.is_none();
        self.active = Some(Loop {
            body: Vec::new(),
            inputs: Vec::new(),
            written: HashSet::new(),
        });
        0
    }

    fn chunk_index(&mut self, reg: Reg) {
        self.supported &= self.micro(Micro::ChunkIndex(reg));
    }

    fn load_chunk(&mut self, reg: Reg, base: usize) {
        self.supported &= self.micro(Micro::LoadChunk(reg, base));
    }

    fn store_chunk(&mut self, base: usize, reg: Reg) {
        self.supported &= self.micro(Micro::StoreChunk(base, reg));
    }

    fn end_chunks(&mut self, _start: usize, count: usize) -> Option<()> {
        let mut active = self.active.take()?;
        for &cell in &active.inputs {
            let value = self.cell(cell);
            // A register cell must keep its entry value until the packet
            // commits, so its loop operand gets a private cell.
            let private = if active.written.contains(&cell) {
                if home(cell).is_some() {
                    return None;
                }
                cell
            } else {
                let private = ARGUMENTS + self.arguments;
                self.arguments += 1;
                if self.arguments > super::ARGUMENT_CELLS {
                    return None;
                }
                for micro in &mut active.body {
                    if let Micro::Load(_, name) = micro
                        && *name == cell
                    {
                        *name = private;
                    }
                }
                private
            };
            self.step(Step::Put(private, value), 0);
        }
        if active.written.iter().any(|&cell| home(cell).is_some()) {
            return None;
        }
        for cell in active.written {
            self.cells.remove(&cell);
            self.memory.insert(cell);
        }
        self.step(
            Step::Loop {
                body: active.body,
                count,
            },
            0,
        );
        self.registers = [None; 3];
        Some(())
    }

    fn fence(&mut self) {
        self.step(Step::Fence, 0);
    }

    fn computes(&self, op: FloatOp) -> bool {
        self.vectors.is_some() && self.active.is_none() && op.available()
    }

    fn float(&mut self, op: FloatOp, first: usize) -> Option<()> {
        let mut operands = [0, 1, 2].map(|index| self.cell(first + index));
        if !op.wide_operands() {
            // The host only reads the low halves.
            operands = operands.map(|operand| self.low(operand));
        }
        let status = op.rounds().then(|| {
            let usr = self.cell(first + 3);
            let mask = self.constant(STATUS.into());
            self.value(Value::Binary(And, W32, usr, mask))
        });
        let step = Step::Float {
            op,
            operands,
            status,
        };
        let (result, flags) = if !op.raises() {
            let bits = if op.wide() { 64 } else { 32 };
            (self.step(step, bits), self.constant(0))
        } else if op.wide() {
            let result = self.step(step, 64);
            (result, self.step(Step::Cell(FLOAT_FLAGS), 6))
        } else {
            let both = self.step(step, 38);
            let result = if matches!(op.shape().0, Kind::Compare(_)) {
                self.field(both, 0, 1, false)
            } else {
                self.word(both)
            };
            (result, self.field(both, 32, 6, false))
        };
        self.registers = [Some(result), Some(flags), None];
        Some(())
    }

    fn vector_machine(&self) -> Option<simd::Machine> {
        self.vectors
    }

    fn constant_amount(&mut self, cell: usize, order: bool) -> Option<u64> {
        if self.active.is_some() {
            return None;
        }
        let id = self.cell(cell);
        if let Some(Value::Home(cell)) = self.as_value(id) {
            self.amounts.push((cell, order));
        }
        self.as_constant(id)
    }

    fn vectors(&mut self, mut kernel: simd::Kernel) -> bool {
        if self.active.is_some() || !kernel.fits() {
            return false;
        }
        // The kernel reads its scalars from private cells.
        let mut names: Vec<(usize, usize)> = Vec::new();
        for cell in kernel.scalars() {
            let private = match names.iter().find(|(name, _)| name == cell) {
                Some(&(_, private)) => private,
                None => {
                    let private = ARGUMENTS + self.arguments + names.len();
                    names.push((*cell, private));
                    private
                }
            };
            *cell = private;
        }
        if self.arguments + names.len() > super::ARGUMENT_CELLS {
            return false;
        }
        self.arguments += names.len();
        for (cell, private) in names {
            let value = self.cell(cell);
            self.step(Step::Put(private, value), 0);
        }
        self.step(Step::Vectors(kernel), 0);
        true
    }

    fn boundary(&mut self, kind: TransferKind) -> usize {
        // Both are precise, so test them before the next access.
        self.guard_exceptions();
        let issued = self.active.is_none() && self.issue(kind);
        self.supported &= issued;
        self.registers = [None; 3];
        if !issued {
            // Keep the leaf well formed. The packet runs on the vCPU.
            let zero = self.constant(0);
            self.cells.insert(VALUE, zero);
        }
        self.steps.len()
    }

    fn finish(&mut self) -> usize {
        self.registers = [None; 3];
        self.steps.len()
    }
}

/// Every step that a later step or the commit needs, in program order.
pub(super) fn inputs(step: &Step, mut visit: impl FnMut(Id)) {
    match *step {
        Step::Value(value) => match value {
            Value::Constant(_) | Value::Home(_) | Value::Budget => {}
            Value::Binary(_, _, a, b) | Value::Compare(_, _, a, b) => {
                visit(a);
                visit(b);
            }
            Value::Select(c, a, b) => {
                visit(c);
                visit(a);
                visit(b);
            }
            Value::CountZeros(_, _, a)
            | Value::ByteReverse(_, a)
            | Value::BitReverse(_, a)
            | Value::Field { source: a, .. } => visit(a),
        },
        Step::Row { index, .. } => visit(index),
        Step::Put(_, a) | Step::Guard(a) | Step::Exclude(a) => visit(a),
        Step::Translate {
            address,
            enabled,
            stream,
            ..
        } => {
            visit(address);
            let distance = stream.and_then(|stream| stream.known);
            distance.into_iter().chain(enabled).for_each(visit);
        }
        Step::Fetch { host, enabled, .. } | Step::FetchLine { host, enabled, .. } => {
            visit(host);
            enabled.into_iter().for_each(visit);
        }
        Step::Forward {
            data,
            load,
            store,
            stored,
            ..
        } => [data, load, store, stored].into_iter().for_each(visit),
        Step::Confine {
            outside, address, ..
        } => {
            visit(outside);
            visit(address);
        }
        Step::Float {
            operands, status, ..
        } => {
            operands.into_iter().for_each(&mut visit);
            status.into_iter().for_each(visit);
        }
        Step::Request { operands, .. } => operands.into_iter().for_each(visit),
        Step::Cell(_)
        | Step::Loop { .. }
        | Step::Vectors(_)
        | Step::CopyLine { .. }
        | Step::Gather { .. }
        | Step::Locate(_)
        | Step::Fence => {}
    }
}

/// Steps with an effect besides their value.
pub(super) fn effect(step: &Step) -> bool {
    match step {
        Step::Value(_)
        | Step::Cell(_)
        | Step::Row { .. }
        | Step::Fetch { .. }
        | Step::Request { .. }
        | Step::Forward { .. } => false,
        // The flags of a wide result are in a cell.
        Step::Float { op, .. } => op.wide() && op.raises(),
        _ => true,
    }
}
