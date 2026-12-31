//! Random guest instructions, compared before and after optimization.
//!
//! The programs of the parent module consist of scalar operations. Those here
//! come from the lifters, so they also contain floating-point, vector, system
//! and memory operations with the operands that guest code gives them. The
//! comparison covers the whole register state: every general-purpose, vector
//! and control register, the status flags, memory and the accesses to it.
//!
//! `RAX_LIFT_PROGRAMS` sets the number of programs per guest and `RAX_LIFT_SEED`
//! the first seed.

use std::collections::HashMap;

use rax_core::guest::HexagonIsa;
use rax_smir::ir::flags::FlagUpdate;
use rax_smir::ir::memory::{FlatMemory, SmirMemory};
use rax_smir::ir::ops::{OpKind, SmirOp};
use rax_smir::ir::types::{
    ArchReg, ArmReg, BlockId, Condition, FunctionId, GuestAddr, HexagonReg, OpId, OpWidth,
    RiscVReg, SourceArch, SrcOperand, VReg, X86Reg,
};
use rax_smir::ir::validate::FunctionShape;
use rax_smir::ir::{SmirBlock, SmirFunction, Terminator};
use rax_smir::lift::arm::aarch64::Aarch64Lifter;
use rax_smir::lift::hexagon::HexagonLifter;
use rax_smir::lift::riscv::{RiscVExtensions, RiscVLifter};
use rax_smir::lift::x86_64::X86_64Lifter;
use rax_smir::lift::{ControlFlow, LiftContext, SmirLifter};
use rax_smir::optimize::{
    OptLevel, RegionContract, optimize_function, optimize_region, pass_names, run_passes,
};

use super::accesses::{Access, RecordedMemory, different_accesses};
use super::program::Random;
use super::{environment, listing};
use crate::context::{ArchRegState, SmirContext, VecValue};
use crate::interpret::{BlockResult, SmirInterpreter};

/// Programs per guest in an ordinary test run.
const PROGRAMS: u64 = 400;
/// Instruction classes and different instructions in one program.
const CLASSES: usize = 4;
const INSTRUCTIONS: usize = 8;
/// Distance between two instructions of a program. The longest ones, a packet
/// and an x86 instruction, fit into it.
const INSTRUCTION_SPACE: u64 = 16;
/// Blocks that one run executes before it counts as endless.
const BLOCK_LIMIT: usize = 64;
/// Largest number of times that a loop runs.
const MAX_TRIPS: u64 = 5;
/// Registers that most operands name, to make instructions depend on each
/// other.
pub(super) const CLOSE_REGISTERS: u32 = 4;
/// Data that the programs load and store; the base registers point to its
/// middle.
pub(super) const DATA: u64 = 0x10_0000;
pub(super) const DATA_SIZE: usize = 0x800;
const BASE: u64 = DATA + DATA_SIZE as u64 / 2;
/// The base register of every AArch64 and RISC-V memory access.
const BASE_REGISTER: u32 = 5;

const CLOSED: RegionContract<'static> = RegionContract {
    single_entry: true,
    callouts: None,
    stops_after: None,
    keep_blocks: false,
};

/// A class of instruction words: fixed bits and bits that vary.
struct Class {
    fixed: u32,
    random: u32,
    /// Bits 5 to 9 name the base register of a memory access.
    memory: bool,
    /// Bits 16 to 20 name a source register.
    second_source: bool,
}

const fn class(fixed: u32, random: u32) -> Class {
    Class {
        fixed,
        random,
        memory: false,
        second_source: false,
    }
}

const fn with_two_sources(fixed: u32, random: u32) -> Class {
    Class {
        second_source: true,
        ..class(fixed, random)
    }
}

const fn access(fixed: u32, random: u32) -> Class {
    Class {
        memory: true,
        ..class(fixed, random)
    }
}

/// Instruction classes of Arm ARM DDI 0487, C4.1.
const AARCH64: &[Class] = &[
    // Data processing with an immediate.
    class(0x1100_0000, 0xe07f_ffff),
    class(0x1200_0000, 0xe07f_ffff),
    class(0x1280_0000, 0xe07f_ffff),
    class(0x1300_0000, 0xe07f_ffff),
    with_two_sources(0x1380_0000, 0x805f_ffff),
    // Data processing with registers.
    with_two_sources(0x0a00_0000, 0xe0ff_ffff),
    with_two_sources(0x0b00_0000, 0xe0df_ffff),
    with_two_sources(0x0b20_0000, 0xe01f_ffff),
    with_two_sources(0x1a00_0000, 0xe01f_03ff),
    with_two_sources(0x3a40_0000, 0xc01f_fbef),
    with_two_sources(0x1a80_0000, 0xc01f_f7ff),
    with_two_sources(0x1ac0_0000, 0x801f_3fff),
    class(0x5ac0_0000, 0x8000_1fff),
    with_two_sources(0x1b00_0000, 0x80e0_ffff),
    // Flag manipulation and moves to and from NZCV, FPCR and FPSR.
    class(0xba00_0400, 0x001f_83ef),
    class(0x3a00_080d, 0x0000_43e0),
    class(0xd500_401f, 0x0000_0060),
    class(0xd51b_4200, 0x0020_001f),
    class(0xd51b_4400, 0x0020_003f),
    class(0xd51b_4400, 0x0000_001f),
    // Scalar floating point.
    class(0x1e20_4000, 0x00df_83ff),
    with_two_sources(0x1e20_0800, 0x00df_f3ff),
    with_two_sources(0x1f00_0000, 0x00ff_ffff),
    with_two_sources(0x1e20_2000, 0x00df_03f8),
    with_two_sources(0x1e20_0400, 0x00df_f3ff),
    with_two_sources(0x1e20_0c00, 0x00df_f3ff),
    class(0x1e20_1000, 0x00df_e01f),
    class(0x1e20_0000, 0x80df_03ff),
    class(0x1e00_0000, 0x80df_ffff),
    // Advanced SIMD.
    with_two_sources(0x0e00_0000, 0x61ff_ffff),
    class(0x0e00_0000, 0x61ff_ffff),
    class(0x0e20_0800, 0x61df_f3ff),
    with_two_sources(0x5e00_0000, 0x21ff_ffff),
    // Loads and stores.
    access(0x2800_0000, 0xc7c7_ffff),
    access(0x3900_0000, 0xc4c0_3fff),
    access(0x3800_0000, 0xc4df_ffff),
    access(0x3820_0000, 0xc4ff_ffff),
    access(0x0800_0000, 0xc07f_ffff),
];

/// Major opcodes of the RISC-V unprivileged ISA, table "RISC-V base opcode
/// map".
const RISCV: &[Class] = &[
    class(0x13, 0xffff_ff80),
    class(0x1b, 0xffff_ff80),
    class(0x37, 0xffff_ff80),
    class(0x17, 0xffff_ff80),
    with_two_sources(0x33, 0x41ff_ff80),
    with_two_sources(0x33, 0xffff_ff80),
    with_two_sources(0x3b, 0x43ff_ff80),
    // CSR accesses to fflags, frm, fcsr, vstart, vxsat, vxrm and vcsr.
    class(0x0000_1073, 0x00ff_ff80),
    class(0x0010_1073, 0x002f_ff80),
    class(0x0080_1073, 0x007f_ff80),
    // Scalar floating point.
    with_two_sources(0x53, 0xffff_ff80),
    with_two_sources(0x43, 0xffff_ff8c),
    // Vector configuration and arithmetic.
    class(0x7057, 0x01ff_ff80),
    with_two_sources(0x57, 0xffff_ff80),
    // Loads, stores and atomics.
    access(0x03, 0x000f_ff80),
    access(0x07, 0x000f_ff80),
    access(0x23, 0x01ff_ff80),
    access(0x27, 0x01ff_ff80),
    access(0x2f, 0xffff_ff80),
];

fn percent(random: &mut Random, probability: usize) -> bool {
    random.below(100) < probability
}

/// Replace most of the register numbers in the fields at `shifts`.
fn bring_registers_close(random: &mut Random, mut word: u32, shifts: &[u32]) -> u32 {
    for &shift in shifts {
        if percent(random, 85) {
            let register = random.next() as u32 % CLOSE_REGISTERS;
            word = (word & !(0x1f << shift)) | register << shift;
        }
    }
    word
}

fn aarch64_instruction(kind: &mut Random, random: &mut Random) -> Vec<u8> {
    let class = &AARCH64[kind.below(AARCH64.len())];
    let word = class.fixed | (random.next() as u32 & class.random);
    let word = match (class.memory, class.second_source) {
        (true, _) => {
            let word = bring_registers_close(random, word, &[0, 10]);
            (word & !(0x1f << 5)) | BASE_REGISTER << 5
        }
        (false, true) => bring_registers_close(random, word, &[0, 5, 16]),
        (false, false) => bring_registers_close(random, word, &[0, 5]),
    };
    word.to_le_bytes().to_vec()
}

fn riscv_instruction(kind: &mut Random, random: &mut Random) -> Vec<u8> {
    if percent(kind, 15) {
        // Compressed instructions; the quadrant 0b11 does not exist.
        let half = random.next() as u16;
        return (half & !3 | random.below(3) as u16).to_le_bytes().to_vec();
    }
    let class = &RISCV[kind.below(RISCV.len())];
    let word = class.fixed | (random.next() as u32 & class.random);
    let word = match (class.memory, class.second_source) {
        (true, _) => {
            let word = bring_registers_close(random, word, &[7, 20]);
            (word & !(0x1f << 15)) | BASE_REGISTER << 15
        }
        (false, true) => bring_registers_close(random, word, &[7, 15, 20]),
        (false, false) => bring_registers_close(random, word, &[7, 15]),
    };
    word.to_le_bytes().to_vec()
}

fn x86_instruction(kind: &mut Random, random: &mut Random) -> Vec<u8> {
    let mut bytes = Vec::new();
    let prefix = [0x66, 0xf2, 0xf3];
    // VEX and EVEX exclude the other prefixes.
    match kind.below(10) {
        0 => bytes.extend([0xc5, kind.next() as u8 | 0x80 | 0x60]),
        1 | 2 => {
            let map = 1 + kind.below(3) as u8;
            // Inverted R, X and B select the low registers.
            bytes.extend([0xc4, 0xe0 | map, kind.next() as u8 | 0x60]);
        }
        3 => {
            let map = 1 + kind.below(3) as u8;
            let third = kind.next() as u8 & 0xf3 | 0x64;
            let last = kind.next() as u8 & !0x10 | 0x08;
            bytes.extend([0x62, 0xf0 | map, third, last]);
        }
        _ => {
            if percent(kind, 35) {
                bytes.push(prefix[kind.below(prefix.len())]);
            }
            if percent(kind, 35) {
                bytes.push(0x40 | kind.next() as u8 & 0x08);
            }
            match kind.below(8) {
                0..=2 => {}
                3..=5 => bytes.push(0x0f),
                6 => bytes.extend([0x0f, 0x38]),
                _ => bytes.extend([0x0f, 0x3a]),
            }
        }
    }
    bytes.push(kind.next() as u8);
    let register = random.next() as u8 & 0x18 | random.below(4) as u8;
    let (mode, base) = if percent(random, 75) {
        (0xc0, random.below(4) as u8)
    } else {
        // An access at RSI or RDI without displacement, or with a byte one.
        ([0x00, 0x40][random.below(2)], 6 + random.below(2) as u8)
    };
    bytes.push(mode | register << 3 & 0x38 | base);
    bytes.extend(random.next().to_le_bytes());
    bytes
}

/// A packet of one to three instructions.
fn hexagon_packet(kind: &mut Random, random: &mut Random) -> Vec<u8> {
    let words = 1 + kind.below(3);
    let mut bytes = Vec::with_capacity(4 * words);
    for index in 0..words {
        // Bits 21 to 31 and 5 to 7 select most operations. The parse field in
        // bits 14 and 15 ends the packet at the last word.
        let operation = kind.next() as u32 & 0xffe0_00e0;
        let operands = random.next() as u32 & 0x001f_3f1f;
        let word = bring_registers_close(random, operation | operands, &[0, 8, 16]);
        let parse = if index + 1 == words { 0xc000 } else { 0x4000 };
        bytes.extend((word & !0xc000 | parse).to_le_bytes());
    }
    bytes
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Guest {
    X86,
    Aarch64,
    RiscV32,
    RiscV64,
    Hexagon,
}

impl Guest {
    /// A register that instructions with close registers do not name.
    fn counter(self) -> VReg {
        VReg::Arch(match self {
            Guest::X86 => ArchReg::X86(X86Reg::R15),
            Guest::Aarch64 => ArchReg::Arm(ArmReg::X(28)),
            Guest::RiscV32 | Guest::RiscV64 => ArchReg::RiscV(RiscVReg::X(27)),
            Guest::Hexagon => ArchReg::Hexagon(HexagonReg::R(27)),
        })
    }

    /// The registers of this guest that hold addresses and loop counters.
    fn width(self) -> OpWidth {
        match self {
            Guest::RiscV32 | Guest::Hexagon => OpWidth::W32,
            Guest::X86 | Guest::Aarch64 | Guest::RiscV64 => OpWidth::W64,
        }
    }
}

/// One lifter with its state, for one program.
pub(super) struct Source {
    guest: Guest,
    lifter: Box<dyn SmirLifter>,
    context: LiftContext,
}

impl Source {
    pub(super) fn new(guest: Guest) -> Self {
        let (lifter, arch): (Box<dyn SmirLifter>, _) = match guest {
            Guest::X86 => (Box::new(X86_64Lifter::strict()), SourceArch::X86_64),
            Guest::Aarch64 => (Box::new(Aarch64Lifter::strict()), SourceArch::Aarch64),
            Guest::RiscV32 => {
                let extensions = RiscVExtensions {
                    zilsd: true,
                    ..RiscVExtensions::rv64gc()
                };
                (
                    Box::new(RiscVLifter::new_rv32(extensions)),
                    SourceArch::RiscV32,
                )
            }
            Guest::RiscV64 => (Box::new(RiscVLifter::rv64gc()), SourceArch::RiscV64),
            Guest::Hexagon => (
                Box::new(HexagonLifter::new(HexagonIsa::V69)),
                SourceArch::Hexagon,
            ),
        };
        Self {
            guest,
            lifter,
            context: LiftContext::new(arch),
        }
    }

    /// Operations of the instruction `bytes` at `pc`, if the lifter accepts it
    /// and it continues at the next instruction.
    pub(super) fn lift(&mut self, bytes: &[u8], pc: GuestAddr) -> Option<Vec<SmirOp>> {
        if self.guest == Guest::Hexagon {
            return self.lift_packet(bytes, pc);
        }
        let lifted = self.lifter.lift_insn(pc, bytes, &mut self.context).ok()?;
        let continues = matches!(
            lifted.control_flow,
            ControlFlow::Fallthrough | ControlFlow::NextInsn
        );
        (continues && !lifted.ops.is_empty()).then_some(lifted.ops)
    }

    /// [`lift`](Self::lift) for all words of a Hexagon packet.
    fn lift_packet(&mut self, bytes: &[u8], pc: GuestAddr) -> Option<Vec<SmirOp>> {
        let mut ops = Vec::new();
        for (index, word) in bytes.chunks(4).enumerate() {
            let pc = pc + 4 * index as u64;
            // The lifter starts a new packet after an error.
            let lifted = self.lifter.lift_insn(pc, word, &mut self.context).ok()?;
            let ends = 4 * (index + 1) == bytes.len();
            if ends && !matches!(lifted.control_flow, ControlFlow::Fallthrough) {
                return None;
            }
            ops.extend(lifted.ops);
        }
        Some(ops)
    }

    /// An instruction of the class that `kind` selects, with random operands,
    /// if it is valid. It rarely ends the program.
    pub(super) fn instruction(&mut self, kind: u64, random: &mut Random) -> Option<Vec<u8>> {
        let mut kind = Random::new(kind);
        let bytes = match self.guest {
            Guest::X86 => x86_instruction(&mut kind, random),
            Guest::Aarch64 => aarch64_instruction(&mut kind, random),
            Guest::RiscV32 | Guest::RiscV64 => riscv_instruction(&mut kind, random),
            Guest::Hexagon => hexagon_packet(&mut kind, random),
        };
        let ops = self.lift(&bytes, 0x1000)?;
        (usually_completes(&ops, self.guest, random.next()) || percent(random, 2)).then_some(bytes)
    }

    /// The instructions of one program. They come from few classes, so that
    /// one class writes state several times that another one reads.
    fn instructions(&mut self, random: &mut Random) -> Vec<Vec<u8>> {
        let mut kinds = Vec::new();
        while kinds.len() < CLASSES {
            let kind = random.next();
            if (0..8).any(|_| self.instruction(kind, random).is_some()) {
                kinds.push(kind);
            }
        }
        let mut instructions = Vec::new();
        while instructions.len() < INSTRUCTIONS {
            instructions.extend(self.instruction(kinds[random.below(CLASSES)], random));
        }
        instructions
    }
}

/// Bits that often form a special floating-point value in some format.
fn vector_bits(random: &mut Random) -> u64 {
    const DOUBLES: [u64; 8] = [
        0x0000_0000_0000_0000,
        0x8000_0000_0000_0000,
        0x3ff0_0000_0000_0000,
        0x7ff0_0000_0000_0000,
        0x7ff8_0000_0000_0000,
        0x7ff0_0000_0000_0001,
        0x0000_0000_0000_0001,
        0x43e0_0000_0000_0000,
    ];
    const SINGLES: [u32; 6] = [
        0x3f80_0000,
        0x8000_0001,
        0x7fc0_0000,
        0x7f80_0001,
        0xff80_0000,
        0x4f00_0000,
    ];
    match random.below(5) {
        0 => DOUBLES[random.below(DOUBLES.len())],
        1 => {
            let single = |random: &mut Random| u64::from(SINGLES[random.below(SINGLES.len())]);
            single(random) << 32 | single(random)
        }
        2 => 0xffff_ffff_0000_0000 | u64::from(SINGLES[random.below(SINGLES.len())]),
        3 => (random.below(2000) as f64 / 16.0 - 60.0).to_bits(),
        _ => random.next(),
    }
}

fn context(random: &mut Random, guest: Guest) -> SmirContext {
    let mut context = match guest {
        Guest::X86 => SmirContext::new_x86_64(),
        Guest::Aarch64 => SmirContext::new_aarch64(),
        Guest::RiscV32 | Guest::RiscV64 => SmirContext::new_riscv(),
        Guest::Hexagon => SmirContext::new_hexagon(),
    };
    match &mut context.arch_regs {
        ArchRegState::X86_64(state) => {
            state.gpr = std::array::from_fn(|_| random.value());
            state.gpr[4] = BASE;
            state.gpr[6] = BASE;
            state.gpr[7] = BASE;
            for register in &mut state.xmm {
                let mut value: VecValue = Default::default();
                value[..8].fill_with(|| vector_bits(random));
                *register = value;
            }
            state.mm = std::array::from_fn(|_| vector_bits(random));
            state.k = std::array::from_fn(|_| random.value());
            state.mxcsr = 0x1f80 | (random.below(4) as u32) << 13;
            // OSFXSR, OSXMMEXCPT and OSXSAVE; x87, SSE, AVX and AVX-512 state.
            state.cr4 = 0x4_0600;
            state.xcr0 = 0xe7;
        }
        ArchRegState::Aarch64(state) => {
            state.x = std::array::from_fn(|_| random.value());
            state.x[BASE_REGISTER as usize] = BASE;
            state.sp = BASE;
            state.v = std::array::from_fn(|_| [vector_bits(random), vector_bits(random)]);
            // Rounding mode, flush to zero and default NaN.
            state.fpcr = (random.next() as u32) & 0x03c0_0000;
        }
        ArchRegState::RiscV(state) => {
            state.x = std::array::from_fn(|_| random.value() & guest.width().mask());
            state.x[0] = 0;
            state.x[2] = BASE;
            state.x[BASE_REGISTER as usize] = BASE;
            state.f = std::array::from_fn(|_| vector_bits(random));
            state.fcsr = (random.below(5) as u32) << 5;
            for register in &mut state.v {
                register[..8].copy_from_slice(&vector_bits(random).to_le_bytes());
                register[8..].copy_from_slice(&vector_bits(random).to_le_bytes());
            }
            // SEW of 8 to 64 bits with LMUL 1.
            let sew = random.below(4) as u64;
            state.vtype = sew << 3;
            state.vl = random.below((16 >> sew) + 1) as u64;
        }
        ArchRegState::Hexagon(state) => {
            state.r = std::array::from_fn(|_| random.value() as u32);
            state.r[2] = BASE as u32;
            state.p = std::array::from_fn(|_| [0, 0xff, 0x0f, 0xa5][random.below(4)]);
        }
        _ => unreachable!("the guests above have these register files"),
    }
    context.write_vreg(guest.counter(), 1 + random.next() % MAX_TRIPS);
    context
}

/// Every register and flag, after the pending flags are computed.
fn snapshot(guest: Guest, context: &mut SmirContext) -> String {
    context.flags.materialize_all();
    let flags = &context.flags.materialized;
    let flags = match guest {
        Guest::X86 => format!("{flags:?}"),
        Guest::Aarch64 => format!("{:?}", (flags.sf, flags.zf, flags.cf, flags.of)),
        Guest::RiscV32 | Guest::RiscV64 | Guest::Hexagon => String::new(),
    };
    // The register file keeps an older copy of flags that are pending.
    match &mut context.arch_regs {
        ArchRegState::X86_64(state) => state.rflags = 0,
        ArchRegState::Aarch64(state) => state.nzcv = 0,
        _ => {}
    }
    format!("{flags} {:?}", context.arch_regs)
}

#[derive(Debug, PartialEq, Eq)]
struct Outcome {
    exit: String,
    state: String,
    memory: Vec<u8>,
    accesses: Vec<Access>,
}

fn is_memory_fault(exit: &str) -> bool {
    exit.starts_with("MemoryFault")
}

/// The registers, flags and memory that `seed` stands for.
pub(super) fn initial_state(guest: Guest, seed: u64) -> (SmirContext, FlatMemory) {
    let mut random = Random::new(seed);
    let mut context = context(&mut random, guest);
    let flags = random.next();
    context.flags.materialized.cf = flags & 1 != 0;
    context.flags.materialized.zf = flags & 2 != 0;
    context.flags.materialized.sf = flags & 4 != 0;
    context.flags.materialized.of = flags & 8 != 0;
    let mut memory = FlatMemory::with_base(DATA, DATA_SIZE);
    for offset in (0..DATA_SIZE as u64).step_by(8) {
        let bits = vector_bits(&mut random).to_le_bytes();
        memory.write(DATA + offset, &bits).expect("inside the data");
    }
    (context, memory)
}

/// Interpret `function`. `None` means that it does not end in time.
fn run(function: &SmirFunction, guest: Guest, seed: u64) -> Option<Outcome> {
    let (mut context, memory) = initial_state(guest, seed);
    let mut memory = RecordedMemory::new(memory);
    let mut interpreter = SmirInterpreter::new();
    interpreter.add_function(function.clone());
    let blocks: HashMap<GuestAddr, &SmirBlock> = function
        .blocks
        .iter()
        .map(|block| (block.guest_pc, block))
        .collect();
    let mut pc = function.entry_block().unwrap().guest_pc;
    let exit = (0..BLOCK_LIMIT).find_map(|_| {
        context.pc = pc;
        match interpreter.execute_block(&mut context, &mut memory, blocks[&pc]) {
            BlockResult::Continue(next) => {
                pc = next;
                None
            }
            BlockResult::Exit(exit) => Some(exit),
        }
    })?;
    let mut data = vec![0; DATA_SIZE];
    memory
        .memory
        .read(DATA, &mut data)
        .expect("inside the data");
    Some(Outcome {
        exit: format!("{exit:?}"),
        state: snapshot(guest, &mut context),
        memory: data,
        accesses: memory.accesses,
    })
}

/// Whether `ops` alone run to their end from most initial states.
fn usually_completes(ops: &[SmirOp], guest: Guest, seed: u64) -> bool {
    let mut function = SmirFunction::new(FunctionId(0), BlockId(0), 0x1000);
    let mut block = SmirBlock::new(BlockId(0), 0x1000);
    block.ops = ops.to_vec();
    block.terminator = Terminator::Return { values: Vec::new() };
    function.add_block(block);
    (0..3).all(|input| {
        run(&function, guest, seed ^ input)
            .is_some_and(|outcome| outcome.exit.starts_with("Return"))
    })
}

/// End `block` with a branch back to `head` while a counter is not zero.
fn close_loop(block: &mut SmirBlock, guest: Guest, pc: GuestAddr, head: BlockId, exit: BlockId) {
    let counter = guest.counter();
    let decrement = OpKind::Sub {
        dst: counter,
        src1: counter,
        src2: SrcOperand::Imm(1),
        width: guest.width(),
        flags: FlagUpdate::None,
    };
    block.ops.push(SmirOp::new(OpId(u16::MAX), pc, decrement));
    block.terminator = Terminator::CondBranch {
        cond: counter,
        true_target: head,
        false_target: exit,
    };
}

/// Two arms between a head and a tail, with random instructions in each. The
/// tail often closes a loop.
fn program(random: &mut Random, guest: Guest) -> SmirFunction {
    let mut source = Source::new(guest);
    // An instruction that occurs again exposes a result that the optimizer
    // reuses although something in between changes it.
    let instructions = source.instructions(random);
    let mut function = SmirFunction::new(FunctionId(0), BlockId(0), 0x1000);
    function.attrs.precise_memory_exits = percent(random, 75);
    let loops = percent(random, 50);
    for index in 0..4u32 {
        let start = 0x1000 + 0x400 * u64::from(index);
        let mut block = SmirBlock::new(BlockId(index), start);
        for position in 0..random.below(8) as u64 {
            let bytes = &instructions[random.below(INSTRUCTIONS)];
            let ops = source.lift(bytes, start + INSTRUCTION_SPACE * position);
            block.ops.extend(ops.unwrap_or_default());
        }
        block.terminator = match index {
            0 => {
                let cond = VReg::virt(u32::MAX - 1);
                let bit_zero = |register| OpKind::And {
                    dst: cond,
                    src1: VReg::Arch(register),
                    src2: SrcOperand::Imm(1),
                    width: guest.width(),
                    flags: FlagUpdate::None,
                };
                let kind = match guest {
                    Guest::RiscV32 | Guest::RiscV64 => bit_zero(ArchReg::RiscV(RiscVReg::X(1))),
                    Guest::Hexagon => bit_zero(ArchReg::Hexagon(HexagonReg::R(1))),
                    Guest::X86 | Guest::Aarch64 => OpKind::TestCondition {
                        dst: cond,
                        cond: [
                            Condition::Eq,
                            Condition::Slt,
                            Condition::Ult,
                            Condition::Ule,
                        ][random.below(4)],
                    },
                };
                block
                    .ops
                    .push(SmirOp::new(OpId(u16::MAX), start + 0x210, kind));
                Terminator::CondBranch {
                    cond,
                    true_target: BlockId(1),
                    false_target: BlockId(2),
                }
            }
            1 | 2 => Terminator::Branch { target: BlockId(3) },
            _ => Terminator::Return { values: Vec::new() },
        };
        if index == 3 && loops {
            let head = BlockId(random.below(4) as u32);
            close_loop(&mut block, guest, start + 0x210, head, BlockId(4));
        }
        function.add_block(block);
    }
    if loops {
        let mut exit = SmirBlock::new(BlockId(4), 0x2000);
        exit.terminator = Terminator::Return { values: Vec::new() };
        function.add_block(exit);
    }
    function
}

/// The first difference between a run of `original` and of its optimized form.
fn difference(
    original: &SmirFunction,
    guest: Guest,
    seed: u64,
    transform: &dyn Fn(&mut SmirFunction),
) -> Option<String> {
    let mut optimized = original.clone();
    transform(&mut optimized);
    if let Err(message) = FunctionShape::of(original).check(&optimized) {
        return Some(message);
    }
    let expected = run(original, guest, seed)?;
    // Counters and random numbers differ between two runs of one program.
    if run(original, guest, seed).as_ref() != Some(&expected) {
        return None;
    }
    let Some(actual) = run(&optimized, guest, seed) else {
        return Some("endless execution".into());
    };
    if expected.exit != actual.exit {
        return Some(format!("{} instead of {}", actual.exit, expected.exit));
    }
    if let Some(text) = different_accesses(&expected.accesses, &actual.accesses) {
        return Some(text);
    }
    if expected.memory != actual.memory {
        return Some("memory differs".into());
    }
    let precise = original.attrs.precise_memory_exits || !is_memory_fault(&expected.exit);
    (precise && expected.state != actual.state)
        .then(|| differing_fields(&expected.state, &actual.state))
}

/// The register values that differ between two snapshots, by their fields.
fn differing_fields(expected: &str, actual: &str) -> String {
    let mut text = String::new();
    let mut field = "flags";
    let mut position = 0;
    for (left, right) in expected.split(' ').zip(actual.split(' ')) {
        if left.ends_with(':') {
            (field, position) = (left, 0);
            continue;
        }
        if left != right {
            text += &format!("{field} value {position}: {right} instead of {left}\n");
        }
        position += 1;
    }
    text
}

fn assert_equivalent(
    original: &SmirFunction,
    guest: Guest,
    seed: u64,
    name: &str,
    transform: &dyn Fn(&mut SmirFunction),
) {
    let differs = |function: &SmirFunction| {
        (0..2).find_map(|input| {
            difference(function, guest, seed ^ input, transform).map(|text| (input, text))
        })
    };
    if differs(original).is_none() {
        return;
    }
    let mut smallest = original.clone();
    let mut progress = true;
    while progress {
        progress = false;
        for block in 0..smallest.blocks.len() {
            // The words of one packet stay together.
            let position = |op: &SmirOp| op.guest_pc / INSTRUCTION_SPACE;
            let mut instructions: Vec<u64> =
                smallest.blocks[block].ops.iter().map(position).collect();
            instructions.dedup();
            for instruction in instructions {
                let mut candidate = smallest.clone();
                candidate.blocks[block]
                    .ops
                    .retain(|op| position(op) != instruction);
                if differs(&candidate).is_some() {
                    smallest = candidate;
                    progress = true;
                }
            }
        }
    }
    let (input, message) = differs(&smallest).expect("the reduced program differs");
    let mut optimized = smallest.clone();
    transform(&mut optimized);
    panic!(
        "seed {seed} input {input} {guest:?} after {name}\noriginal:\n{}optimized:\n{}{message}",
        listing(&smallest),
        listing(&optimized),
    );
}

/// Compare `original` with the result of every pass and of every pipeline.
fn check_passes(original: &SmirFunction, guest: Guest, seed: u64) {
    let compare = |name: &str, transform: &dyn Fn(&mut SmirFunction)| {
        assert_equivalent(original, guest, seed, name, transform);
    };
    for pass in pass_names() {
        compare(pass, &|function| {
            run_passes(function, &[pass], &CLOSED).expect("the pass is registered");
        });
    }
    compare("O1", &|function| {
        optimize_function(function, OptLevel::O1);
    });
    compare("O2", &|function| {
        optimize_function(function, OptLevel::O2);
    });
    compare("O2 of a region", &|function| {
        optimize_region(function, OptLevel::O2, &CLOSED);
    });
}

/// Check the lifter output before any optimization can remove an operand or
/// its encoding hint. Host-specific gates may still reject generic candidates.
#[test]
fn lifted_operands_and_jit_classes_agree() {
    for guest in [
        Guest::X86,
        Guest::Aarch64,
        Guest::RiscV32,
        Guest::RiscV64,
        Guest::Hexagon,
    ] {
        let mut checked = 0;
        for seed in 0..512 {
            let mut source = Source::new(guest);
            let mut random = Random::new(seed);
            let Some(bytes) = source.instruction(random.next(), &mut random) else {
                continue;
            };
            let Some(ops) = source.lift(&bytes, 0x1000) else {
                continue;
            };
            let mut block = SmirBlock::new(BlockId(0), 0x1000);
            block.ops = ops;
            let mut function = SmirFunction::new(FunctionId(0), block.id, block.guest_pc);
            function.add_block(block);
            rax_smir::ir::validate::validate_for_arch(&function, source.context.arch)
                .unwrap_or_else(|why| panic!("{guest:?} seed {seed} {bytes:02x?}: {why}"));
            for op in &function.blocks[0].ops {
                if op.x86_hint.is_none() {
                    assert_eq!(op.is_jit_safe(), op.kind.is_jit_safe(), "{op:?}");
                } else if op.is_jit_safe() {
                    assert!(op.kind.is_jit_safe(), "{op:?}");
                }
                if op.kind.reads_memory() || op.kind.writes_memory() {
                    assert!(op.kind.has_side_effects(), "{op:?}");
                }
                checked += 1;
            }
        }
        assert!(checked > 0, "no operations checked for {guest:?}");
    }
}

fn compare_programs(guest: Guest) {
    let first = environment("RAX_LIFT_SEED", 0);
    for seed in first..first + environment("RAX_LIFT_PROGRAMS", PROGRAMS) {
        let original = program(&mut Random::new(seed), guest);
        check_passes(&original, guest, seed);
    }
}

/// Compare one block of `instructions` for many initial states.
fn compare_instructions(guest: Guest, instructions: &[&[u8]]) {
    let mut source = Source::new(guest);
    let mut block = SmirBlock::new(BlockId(0), 0x1000);
    for (index, bytes) in instructions.iter().enumerate() {
        let ops = source.lift(bytes, 0x1000 + INSTRUCTION_SPACE * index as u64);
        let ops = ops.unwrap_or_else(|| panic!("the lifter rejects {bytes:02x?}"));
        block.ops.extend(ops);
    }
    block.terminator = Terminator::Return { values: Vec::new() };
    let mut function = SmirFunction::new(FunctionId(0), BlockId(0), 0x1000);
    function.add_block(block);
    for seed in 0..64 {
        check_passes(&function, guest, seed);
    }
}

fn compare_words(guest: Guest, words: &[u32]) {
    let bytes: Vec<[u8; 4]> = words.iter().map(|word| word.to_le_bytes()).collect();
    let instructions: Vec<&[u8]> = bytes.iter().map(|word| &word[..]).collect();
    compare_instructions(guest, &instructions);
}

/// `cmp; fcmp; cmp`: the last comparison replaces the flags of FCMP.
#[test]
fn a_comparison_after_a_floating_point_one_stays() {
    compare_words(Guest::Aarch64, &[0xeb01_001f, 0x1e61_2000, 0xeb01_001f]);
}

/// `test al, imm8; sahf; test al, imm8`: SAHF writes five status flags.
#[test]
fn a_comparison_after_sahf_stays() {
    let test: &[u8] = &[0xa8, 0xc8];
    compare_instructions(Guest::X86, &[test, &[0x9e], test]);
}

/// A write to the low part of a vector register leaves an earlier write to the
/// complete register observable.
#[test]
fn a_vector_write_before_a_partial_one_stays() {
    let vmovaps: &[u8] = &[0xc5, 0xfc, 0x28, 0xca];
    let pblendvb: &[u8] = &[0x66, 0x0f, 0x38, 0x10, 0xcb];
    let blendvps: &[u8] = &[0x66, 0x0f, 0x38, 0x14, 0xcb];
    let movhps: &[u8] = &[0x0f, 0x16, 0xcb];
    for partial in [pblendvb, blendvps, movhps] {
        compare_instructions(Guest::X86, &[vmovaps, partial]);
    }
    // ADD V2.2D before FMOV D2, INS V2.D[1] and INS V2.B[3].
    for partial in [0x9e67_0002, 0x4e18_1c02, 0x4e07_1c02] {
        compare_words(Guest::Aarch64, &[0x4ee1_8402, partial]);
    }
}

/// `msr fpcr, x0; fadd; msr fpcr, x1`: the addition rounds in the mode that the
/// first write selects.
#[test]
fn a_rounding_mode_that_an_operation_reads_stays() {
    const FIRST: u32 = 0xd51b_4400;
    const SECOND: u32 = 0xd51b_4401;
    for operation in [0x1e61_2802, 0x1e67_c002, 0x4e61_d402, 0x1f41_0802] {
        compare_words(Guest::Aarch64, &[FIRST, operation, SECOND]);
    }
}

#[test]
fn optimized_x86_instructions_match_the_original() {
    compare_programs(Guest::X86);
}

#[test]
fn optimized_aarch64_instructions_match_the_original() {
    compare_programs(Guest::Aarch64);
}

/// `cmp x0, x1; msr nzcv, x2` in front of a reader of the flags and of the same
/// comparison: the move replaces the flags of the first one.
#[test]
fn a_move_to_the_flags_ends_an_earlier_comparison() {
    const COMPARE: u32 = 0xeb01_001f;
    const MOVE: u32 = 0xd51b_4202;
    // CSET X3, EQ; CSEL X3, X0, X1, HI; ADC X3, X0, X1; CCMP X0, X1, #0, LT.
    for reader in [0x9a9f_17e3, 0x9a81_8003, 0x9a01_0003, 0xfa41_b000] {
        compare_words(Guest::Aarch64, &[COMPARE, MOVE, reader]);
        compare_words(Guest::Aarch64, &[COMPARE, MOVE, COMPARE, reader]);
        compare_words(Guest::Aarch64, &[COMPARE, MOVE, reader, COMPARE]);
    }
}

#[test]
fn optimized_rv32_instructions_match_the_original() {
    compare_programs(Guest::RiscV32);
}

#[test]
fn optimized_rv64_instructions_match_the_original() {
    compare_programs(Guest::RiscV64);
}

/// `r1:0 = vrmaxh(r3:2, r4)` and its relatives keep an address in the upper word of
/// a pair, which lies outside of an operation with 32 bits.
#[test]
fn a_reduction_with_an_index_reads_the_upper_word() {
    for operation in [1, 2, 5, 6] {
        for is_unsigned in [0, 1] {
            compare_words(
                Guest::Hexagon,
                &[0xcb22_c400 | is_unsigned << 13 | operation << 5],
            );
        }
    }
}

#[test]
fn optimized_hexagon_packets_match_the_original() {
    compare_programs(Guest::Hexagon);
}
