//! Every register pair of every arithmetic, branch and memory form, with
//! operands at the boundaries of the widths.
//!
//! Random programs rarely combine a register pair with a boundary value, and
//! which host instructions a form needs depends on both. Each program here is
//! a sequence of cases. A case loads its registers from the frame, executes
//! one instruction and stores the result to the frame or to a data region.

use std::collections::HashSet;

use rax_model_ebpf::decode::{BinAluOp, EbpfOp, EbpfSrc, decode_insn};
use rax_smir::ir::memory::SmirMemory;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

use super::random::{DIALECTS, Random};
use super::*;

const MEMORY_BYTES: usize = 0x1_2000;
const FRAME: u64 = 0x1_0000;
const FRAME_BYTES: usize = 0x1000;
/// Data that memory cases address.
const DATA: u64 = 0x1_0800;

/// Offsets from the frame pointer of the values that a case loads.
const LEFT: i16 = -8;
const RIGHT: i16 = -16;
const ACCUMULATOR: i16 = -24;

/// Initial contents of the data region, eight bytes at a time. Both halves
/// are equal, so that a 32-bit exchange can succeed in either byte order.
const PATTERN: u64 = 0x8765_0001_8765_0001;

const EDGES: [u64; 16] = [
    0,
    1,
    u64::MAX,
    1 << 63,
    (1 << 63) - 1,
    0x7fff_ffff,
    0x8000_0000,
    0xffff_ffff,
    0xffff_ffff_8000_0000,
    0x1_0000_0000,
    31,
    32,
    63,
    64,
    0x0123_4567_89ab_cdef,
    0x8080_8080_8080_8080,
];

/// Immediates at the boundaries of host encodings. Zero comes last, because
/// division by it ends an SBPF program.
const IMMEDIATES: [i32; 24] = [
    1,
    -1,
    2,
    8,
    31,
    32,
    63,
    127,
    128,
    -128,
    -129,
    255,
    256,
    4095,
    4096,
    -4096,
    0xffff,
    0x1_0000,
    0x00ff_00ff,
    0x5555_5555,
    0x1234_5678,
    i32::MAX,
    i32::MIN,
    0,
];

const OFFSETS: [i16; 24] = [
    0,
    1,
    -1,
    7,
    8,
    127,
    128,
    -128,
    -129,
    255,
    256,
    -256,
    -257,
    2047,
    4095,
    4096,
    8191,
    16_384,
    32_760,
    32_761,
    i16::MAX,
    -4096,
    -4097,
    i16::MIN,
];

/// The tests that share the forms between them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    /// Arithmetic on registers only.
    Register,
    /// Arithmetic with an immediate.
    Immediate,
    BranchRegister,
    BranchImmediate,
    Memory,
    Atomic,
}

/// The fields that select one operation, and that operation on registers 1
/// and 2.
#[derive(Clone, Copy, Debug)]
struct Form {
    opcode: u8,
    offset: i16,
    imm: i32,
    op: EbpfOp,
}

/// The test for `op`, when it has the operands that [`forms`] looks for:
/// registers 1 and 2, no displacement, and one as the immediate and as the
/// branch distance.
fn shape(op: EbpfOp) -> Option<Shape> {
    let shape = match op {
        EbpfOp::Neg { .. } | EbpfOp::Endian { .. } => Shape::Register,
        EbpfOp::BinAlu { src, .. } => match src {
            EbpfSrc::Reg(2) => Shape::Register,
            EbpfSrc::Imm(1) => Shape::Immediate,
            _ => return None,
        },
        EbpfOp::JumpCond {
            offset_insns: 1,
            src,
            ..
        } => match src {
            EbpfSrc::Reg(2) => Shape::BranchRegister,
            EbpfSrc::Imm(1) => Shape::BranchImmediate,
            _ => return None,
        },
        EbpfOp::LoadReg {
            base: 2, off: 0, ..
        }
        | EbpfOp::StoreReg { src: 2, off: 0, .. }
        | EbpfOp::StoreImm { off: 0, imm: 1, .. } => Shape::Memory,
        EbpfOp::Atomic { src: 2, off: 0, .. } => Shape::Atomic,
        _ => return None,
    };
    Some(shape)
}

/// The forms of `dialect` with the shape `wanted`, once per operation.
fn forms(dialect: EbpfDialect, endian: Endian, wanted: Shape) -> Vec<Form> {
    // Offsets select signed forms, and immediates widths and atomic operators.
    const SELECTORS: [i32; 13] = [
        1, 16, 32, 64, 0, 0x40, 0x41, 0x50, 0x51, 0xa0, 0xa1, 0xe1, 0xf1,
    ];
    let mut seen = HashSet::new();
    let mut forms = Vec::new();
    for opcode in 0..=u8::MAX {
        // RFC 9669 reserves the source field of immediate forms.
        for src in [2, 0] {
            for offset in [0, 1, 8, 16, 32] {
                for imm in SELECTORS {
                    let bytes = slot(endian, opcode, 1, src, offset, imm);
                    let Ok(insn) = decode_insn(&bytes, dialect, endian) else {
                        continue;
                    };
                    if shape(insn.op) == Some(wanted) && seen.insert(insn.op) {
                        forms.push(Form {
                            opcode,
                            offset,
                            imm,
                            op: insn.op,
                        });
                    }
                }
            }
        }
    }
    forms
}

/// Memory of a run, and the host instructions that native code may use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Host {
    /// Private memory, on which atomics are ordinary loads and stores.
    Private,
    /// Shared memory, on which they are host atomics.
    Shared,
    /// Shared memory without the single-instruction atomics of AArch64.
    SharedExclusive,
}

enum Memory {
    Private(FlatMemory),
    /// Shared RAM with its store observers, which `EbpfVcpu` also holds: each
    /// access would create them again.
    Shared(GuestMemoryMmap, SharedRam),
}

impl Memory {
    fn new(host: Host) -> Self {
        match host {
            Host::Private => Self::Private(FlatMemory::new(MEMORY_BYTES)),
            Host::Shared | Host::SharedExclusive => {
                let ranges = [(GuestAddress(0), MEMORY_BYTES)];
                let memory = GuestMemoryMmap::from_ranges(&ranges).unwrap();
                let observers = SharedRam::new(&memory);
                Self::Shared(memory, observers)
            }
        }
    }

    fn as_dyn(&mut self) -> &mut dyn EbpfMemory {
        match self {
            Self::Private(memory) => memory,
            Self::Shared(memory, _) => memory,
        }
    }

    fn load(&mut self, address: usize, bytes: &[u8]) {
        match self {
            Self::Private(memory) => memory.load(address, bytes),
            Self::Shared(memory, _) => {
                let address = GuestAddress(address as u64);
                memory.write_slice(bytes, address).unwrap();
            }
        }
    }

    fn read(&mut self, address: usize, bytes: &mut [u8]) {
        let address = address as u64;
        match self {
            Self::Private(memory) => SmirMemory::read(memory, address, bytes).unwrap(),
            Self::Shared(memory, _) => memory.read_slice(bytes, GuestAddress(address)).unwrap(),
        }
    }
}

/// A program under construction.
struct Cases {
    dialect: EbpfDialect,
    endian: Endian,
    program: Vec<u8>,
    /// Offset of the next result from the frame pointer.
    result: i16,
}

impl Cases {
    fn new(dialect: EbpfDialect, endian: Endian) -> Self {
        Self {
            dialect,
            endian,
            program: Vec::new(),
            result: ACCUMULATOR - 8,
        }
    }

    /// SBPF V2 moved the loads and stores to other opcodes.
    fn moved(&self) -> bool {
        self.dialect == EbpfDialect::Solana(SbpfVersion::V2)
    }

    /// Append an instruction and return whether the dialect has it with these
    /// operands.
    fn push(&mut self, opcode: u8, dst: u8, src: u8, offset: i16, imm: i32) -> bool {
        let bytes = slot(self.endian, opcode, dst, src, offset, imm);
        let valid = decode_insn(&bytes, self.dialect, self.endian).is_ok();
        if valid {
            self.program.extend(bytes);
        }
        valid
    }

    /// Load `register` from the frame.
    fn load(&mut self, register: u8, offset: i16) {
        let opcode = if self.moved() { 0x9c } else { 0x79 };
        assert!(self.push(opcode, register, 10, offset, 0));
    }

    /// Store `register` as the next result.
    fn store(&mut self, register: u8) {
        let opcode = if self.moved() { 0x9f } else { 0x7b };
        assert!(self.push(opcode, 10, register, self.result, 0));
        self.result -= 8;
    }

    /// Store a constant as the next result.
    fn mark(&mut self) {
        let opcode = if self.moved() { 0x97 } else { 0x7a };
        assert!(self.push(opcode, 10, 0, self.result, 1));
        self.result -= 8;
    }

    /// Run the cases in private memory.
    fn run(self, values: &[[u64; 3]]) {
        self.run_on(Host::Private, values);
    }

    /// Run the cases with every triple of `values` in the frame and compare
    /// the registers, the frame and the data with the interpreter.
    fn run_on(mut self, host: Host, values: &[[u64; 3]]) {
        assert!(-i32::from(self.result) <= FRAME_BYTES as i32);
        assert!(self.push(0x95, 0, 0, 0, 0));
        let config = EbpfConfig {
            dialect: self.dialect,
            endian: self.endian,
            ..EbpfConfig::default()
        };
        let mut jit = EbpfJit::new(EAGER);
        if host == Host::SharedExclusive {
            jit.cache.large_system_extensions = false;
        }
        let mut memories = [(); 2].map(|()| {
            let mut memory = Memory::new(host);
            memory.load(0, &self.program);
            memory
        });
        for values in values {
            let [expected, native] = &mut memories;
            let expected = self.outcome(&config, expected, values, |cpu, memory| cpu.run(memory));
            let native = self.outcome(&config, native, values, |cpu, memory| jit.run(cpu, memory));
            assert!(
                expected == native,
                "{host:?} {:?} {:?} {values:x?}\n\
                 expected {:x?}\nnative   {:x?}\nmemory {:x?}\n{}",
                self.dialect,
                self.endian,
                expected.0,
                native.0,
                (expected.1.iter().zip(&native.1)).position(|(left, right)| left != right),
                self.listing(),
            );
        }
        assert_eq!(jit.stats().interpreted_instructions, 0);
        // Everything is in reach of the inline accesses.
        assert_eq!(jit.stats().runtime_accesses, 0);
    }

    /// Exit, registers, and memory from the lowest byte of the frame on.
    fn outcome(
        &self,
        config: &EbpfConfig,
        memory: &mut Memory,
        values: &[u64; 3],
        run: impl FnOnce(&mut EbpfCpu, &mut dyn EbpfMemory) -> EbpfExit,
    ) -> (Observation, Vec<u8>) {
        let bytes = |value: u64| match self.endian {
            Endian::Little => value.to_le_bytes(),
            Endian::Big => value.to_be_bytes(),
        };
        let start = FRAME as usize - FRAME_BYTES;
        let mut contents = vec![0; FRAME_BYTES];
        for (offset, value) in [LEFT, RIGHT, ACCUMULATOR].into_iter().zip(values) {
            let position = FRAME_BYTES - usize::from(offset.unsigned_abs());
            contents[position..position + 8].copy_from_slice(&bytes(*value));
        }
        contents.extend(bytes(PATTERN).repeat((MEMORY_BYTES - FRAME as usize) / 8));
        memory.load(start, &contents);

        let mut cpu = EbpfCpu::new(config.clone());
        cpu.regs.r = std::array::from_fn(|index| 0x1111_1111_1111_1111 * index as u64);
        cpu.regs.r[10] = FRAME;
        let exit = run(&mut cpu, memory.as_dyn());
        memory.read(start, &mut contents);
        (observe(exit, &cpu), contents)
    }

    fn listing(&self) -> String {
        let mut text = String::new();
        for (index, bytes) in self.program.chunks(8).enumerate() {
            let insn = decode_insn(bytes, self.dialect, self.endian).map(|insn| insn.op);
            text += &format!("{:#x}: {bytes:02x?} {insn:?}\n", index * 8);
        }
        text
    }
}

/// Pairs of boundary values; every value meets itself and five others.
fn pairs() -> Vec<[u64; 3]> {
    let mut pairs = Vec::new();
    for (index, left) in EDGES.into_iter().enumerate() {
        for distance in [0, 1, 2, 5, 8, 11] {
            pairs.push([left, EDGES[(index + distance) % EDGES.len()], 0]);
        }
    }
    pairs
}

#[test]
fn the_tests_cover_every_form_that_computes_or_accesses_memory() {
    for (dialect, endian) in DIALECTS {
        let counts = [
            Shape::Register,
            Shape::Immediate,
            Shape::BranchRegister,
            Shape::BranchImmediate,
            Shape::Memory,
            Shape::Atomic,
        ]
        .map(|shape| forms(dialect, endian, shape).len());
        // V2 replaces NEG, LE and the old multiplications and divisions by
        // HOR64 and the PQR class. V3 undoes that and adds JMP32.
        let expected = match dialect {
            EbpfDialect::Rfc9669 => [44, 28, 22, 22, 15, 20],
            EbpfDialect::Solana(SbpfVersion::V0 | SbpfVersion::V1) => [32, 24, 11, 11, 12, 0],
            EbpfDialect::Solana(SbpfVersion::V2) => [33, 31, 11, 11, 12, 0],
            EbpfDialect::Solana(SbpfVersion::V3 | SbpfVersion::V4) => [32, 24, 22, 22, 12, 0],
        };
        assert_eq!(counts, expected, "{dialect:?} {endian:?}");
    }
}

#[test]
fn arithmetic_with_every_register_pair() {
    let pairs = pairs();
    for (dialect, endian) in DIALECTS {
        for form in forms(dialect, endian, Shape::Register) {
            let mut cases = Cases::new(dialect, endian);
            for dst in 0..10 {
                for src in 0..=10 {
                    cases.load(dst, LEFT);
                    if src != 10 {
                        cases.load(src, RIGHT);
                    }
                    if cases.push(form.opcode, dst, src, form.offset, form.imm) {
                        cases.store(dst);
                    }
                }
            }
            cases.run(&pairs);
        }
    }
}

#[test]
fn arithmetic_with_boundary_immediates() {
    let values = EDGES.map(|value| [value, 0, 0]);
    for (dialect, endian) in DIALECTS {
        for form in forms(dialect, endian, Shape::Immediate) {
            let mut cases = Cases::new(dialect, endian);
            for imm in IMMEDIATES {
                for dst in 0..10 {
                    cases.load(dst, LEFT);
                    if cases.push(form.opcode, dst, 0, form.offset, imm) {
                        cases.store(dst);
                    }
                }
            }
            cases.run(&values);
        }
    }
}

/// Native code joins a copy with the operation on it, which then reads another
/// register than it writes. The divisors differ in how products replace them.
#[test]
fn immediates_with_another_destination() {
    let values = EDGES.map(|value| [value, 0, 0]);
    for (dialect, endian) in DIALECTS {
        for form in forms(dialect, endian, Shape::Immediate) {
            let mut cases = Cases::new(dialect, endian);
            for imm in [7, 8, 10, 28, 1000, -3, -8, -10] {
                for dst in 0..10 {
                    for src in [0, 3, 9] {
                        cases.load(src, LEFT);
                        assert!(cases.push(0xbf, dst, src, 0, 0));
                        if cases.push(form.opcode, dst, 0, form.offset, imm) {
                            cases.store(dst);
                            cases.store(src);
                        }
                    }
                }
            }
            cases.run(&values);
        }
    }
}

/// Divisors and dividends of every length. A product replaces most of these
/// divisions, and its shifts and corrections depend on the divisor.
#[test]
fn divisions_by_constants_of_every_length() {
    let mut random = Random(0xd1f1_de5e);
    let mut dividends = EDGES.map(|value| [value, 0, 0]).to_vec();
    for bits in 1..=64 {
        let value = random.next() >> (64 - bits);
        dividends.push([value, 0, 0]);
        dividends.push([value.wrapping_neg(), 0, 0]);
    }
    for (dialect, endian) in DIALECTS {
        let divides = |form: &Form| {
            matches!(
                form.op,
                EbpfOp::BinAlu {
                    op: BinAluOp::Udiv { .. }
                        | BinAluOp::Sdiv { .. }
                        | BinAluOp::Urem { .. }
                        | BinAluOp::Srem { .. },
                    ..
                }
            )
        };
        let forms = forms(dialect, endian, Shape::Immediate);
        let forms: Vec<Form> = forms.into_iter().filter(divides).collect();
        assert!(forms.len() >= 4, "{dialect:?}");
        for form in forms {
            let mut cases = Cases::new(dialect, endian);
            for bits in 2..=32 {
                // The highest bit of the shortest ones is always set.
                let magnitude = random.next() as u32 >> (32 - bits) | 1 << (bits - 1);
                for imm in [magnitude, magnitude.wrapping_neg()] {
                    for (dst, src) in [(0, 0), (0, 3), (4, 0), (random.below(10) as u8, 9)] {
                        cases.load(src, LEFT);
                        assert!(cases.push(0xbf, dst, src, 0, 0));
                        assert!(cases.push(form.opcode, dst, 0, form.offset, imm as i32));
                        cases.store(dst);
                    }
                }
            }
            cases.run(&dividends);
        }
    }
}

/// A load can leave less to do for a byte swap behind it.
#[test]
fn byte_swaps_of_loaded_values() {
    let values = EDGES.map(|value| [value, 0, 0]);
    for (dialect, endian) in DIALECTS {
        let loads = forms(dialect, endian, Shape::Memory).into_iter();
        let loads: Vec<Form> = loads
            .filter(|form| matches!(form.op, EbpfOp::LoadReg { .. }))
            .collect();
        let swaps = forms(dialect, endian, Shape::Register).into_iter();
        let mut cases = Cases::new(dialect, endian);
        for swap in swaps.filter(|form| matches!(form.op, EbpfOp::Endian { .. })) {
            for load in &loads {
                for (loaded, swapped) in [(1, 1), (0, 0), (1, 2)] {
                    cases.load(swapped, LEFT);
                    assert!(cases.push(load.opcode, loaded, 10, LEFT, 0));
                    assert!(cases.push(swap.opcode, swapped, 0, swap.offset, swap.imm));
                    cases.store(swapped);
                }
            }
        }
        cases.run(&values);
    }
}

#[test]
fn branches_with_every_register_pair() {
    let pairs = pairs();
    for (dialect, endian) in DIALECTS {
        for form in forms(dialect, endian, Shape::BranchRegister) {
            let mut cases = Cases::new(dialect, endian);
            for dst in 0..=10 {
                for src in 0..=10 {
                    if dst != 10 {
                        cases.load(dst, LEFT);
                    }
                    if src != 10 {
                        cases.load(src, RIGHT);
                    }
                    assert!(cases.push(form.opcode, dst, src, 1, 0));
                    cases.mark();
                }
            }
            cases.run(&pairs);
        }
    }
}

#[test]
fn branches_with_boundary_immediates() {
    let values = EDGES.map(|value| [value, 0, 0]);
    for (dialect, endian) in DIALECTS {
        for form in forms(dialect, endian, Shape::BranchImmediate) {
            let mut cases = Cases::new(dialect, endian);
            for dst in 0..10 {
                for imm in IMMEDIATES {
                    cases.load(dst, LEFT);
                    assert!(cases.push(form.opcode, dst, 0, 1, imm));
                    cases.mark();
                }
            }
            cases.run(&values);
        }
    }
}

/// Access the data through `base`, with `offset` in the instruction, at an
/// address that no other case uses.
fn access(cases: &mut Cases, form: Form, base: u8, value: u8, number: usize, offset: i16) {
    if matches!(form.op, EbpfOp::Atomic { .. }) {
        cases.load(0, ACCUMULATOR);
    }
    if value != 10 {
        cases.load(value, RIGHT);
    }
    cases.load(base, LEFT);
    // base += 16 * number - offset
    let distance = 16 * number as i32 - i32::from(offset);
    assert!(cases.push(0x07, base, 0, 0, distance));
    let (dst, src, imm) = match form.op {
        EbpfOp::LoadReg { .. } => (value, base, 0),
        EbpfOp::StoreImm { .. } => (base, 0, IMMEDIATES[number % IMMEDIATES.len()]),
        _ => (base, value, form.imm),
    };
    if !cases.push(form.opcode, dst, src, offset, imm) {
        return;
    }
    match form.op {
        EbpfOp::LoadReg { .. } => cases.store(value),
        EbpfOp::Atomic { .. } => {
            cases.store(value);
            cases.store(0);
        }
        _ => {}
    }
}

/// Run each form of `shape` with every register pair, once per rotation of
/// the offsets.
fn accesses(host: Host, shape: Shape, rotations: &[usize], values: &[[u64; 3]]) {
    for (dialect, endian) in DIALECTS {
        for form in forms(dialect, endian, shape) {
            for rotation in rotations {
                let mut cases = Cases::new(dialect, endian);
                for number in 0..110 {
                    let (base, value) = (number as u8 / 11, number as u8 % 11);
                    let offset = OFFSETS[(number + rotation) % OFFSETS.len()];
                    access(&mut cases, form, base, value, number, offset);
                }
                cases.run_on(host, values);
            }
        }
    }
}

#[test]
fn loads_and_stores_with_every_register_pair() {
    let values = [
        [DATA, 0x0123_4567_89ab_cdef, 0],
        [DATA + 1, 0xfedc_ba98_7654_3210, 0],
        [DATA + 6, u64::MAX, 0],
    ];
    accesses(Host::Private, Shape::Memory, &[0, 5, 10, 15], &values);
    accesses(Host::Shared, Shape::Memory, &[2], &values);
}

#[test]
fn atomics_with_every_register_pair() {
    // The accumulator matches the data, or differs in one half.
    let values = [
        [DATA, 0x0123_4567_89ab_cdef, PATTERN],
        [DATA, PATTERN, PATTERN ^ 1],
        [DATA, u64::MAX, PATTERN ^ 1 << 40],
    ];
    for host in [Host::Private, Host::Shared, Host::SharedExclusive] {
        accesses(host, Shape::Atomic, &[0, 7], &values);
    }
}
