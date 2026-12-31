//! Random programs in every dialect, byte order and memory.
//!
//! Seeds are fixed. Each program runs in the interpreter and natively, once
//! without interruption and once in slices of random length; the exit, the
//! registers, the frames, the instruction count and all of memory must agree.

use rax_model_ebpf::decode::decode_insn;
use rax_smir::ir::memory::SmirMemory;
use rax_state::ebpf::{MM_BYTECODE_START, MM_HEAP_START, MM_INPUT_START};
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

use super::*;
use crate::memory::smir::SbpfMemoryMapping;

pub(super) const DIALECTS: [(EbpfDialect, Endian); 7] = [
    (EbpfDialect::Rfc9669, Endian::Little),
    (EbpfDialect::Rfc9669, Endian::Big),
    (EbpfDialect::Solana(SbpfVersion::V0), Endian::Little),
    (EbpfDialect::Solana(SbpfVersion::V1), Endian::Little),
    (EbpfDialect::Solana(SbpfVersion::V2), Endian::Little),
    (EbpfDialect::Solana(SbpfVersion::V3), Endian::Little),
    (EbpfDialect::Solana(SbpfVersion::V4), Endian::Little),
];

/// `splitmix64`.
pub(super) struct Random(pub(super) u64);

impl Random {
    pub(super) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    pub(super) fn below(&mut self, limit: u64) -> u64 {
        self.next() % limit
    }

    fn chance(&mut self, percent: u64) -> bool {
        self.below(100) < percent
    }

    fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.below(items.len() as u64) as usize]
    }

    /// A value near a boundary of some operand width, or any value.
    fn operand(&mut self) -> u64 {
        const EDGES: [u64; 12] = [
            0,
            1,
            2,
            0x7f,
            0x80,
            0x7fff_ffff,
            0x8000_0000,
            0xffff_ffff,
            0x7fff_ffff_ffff_ffff,
            0x8000_0000_0000_0000,
            0xffff_ffff_8000_0000,
            u64::MAX,
        ];
        match self.below(3) {
            0 => self.next(),
            1 => self.pick(&EDGES),
            _ => self.below(64),
        }
    }
}

/// Memory a program runs in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Space {
    /// Private flat memory, with its guest base.
    Flat(u64),
    /// Shared guest RAM at address zero.
    Shared,
    /// The segments of an SBPF program.
    Segments,
}

/// Bytes of the flat memories.
const FLAT_BYTES: usize = 0x1_0000;

/// Offset of the program in a flat memory.
const FLAT_TEXT: u64 = 0x400;

enum Memory {
    Flat(FlatMemory, u64),
    /// Shared RAM with its store observers, which `EbpfVcpu` also holds: each
    /// access would create them again.
    Shared(GuestMemoryMmap, SharedRam),
    Segments(SbpfMemoryMapping),
}

impl Memory {
    fn as_dyn(&mut self) -> &mut dyn EbpfMemory {
        match self {
            Self::Flat(memory, _) => memory,
            Self::Shared(memory, _) => memory,
            Self::Segments(memory) => memory,
        }
    }

    fn contents(&mut self) -> Vec<u8> {
        let mut bytes = vec![0; FLAT_BYTES];
        match self {
            Self::Flat(memory, base) => SmirMemory::read(memory, *base, &mut bytes).unwrap(),
            Self::Shared(memory, _) => memory.read_slice(&mut bytes, GuestAddress(0)).unwrap(),
            Self::Segments(memory) => {
                bytes.clear();
                for start in [MM_STACK_START, MM_HEAP_START, MM_INPUT_START] {
                    bytes.extend_from_slice(memory.region_slice(start).unwrap());
                }
            }
        }
        bytes
    }
}

#[derive(Debug)]
struct Case {
    config: EbpfConfig,
    space: Space,
    program: Vec<u8>,
    /// Address of the first instruction.
    text: u64,
    registers: [u64; 11],
    /// Legacy function keys and addresses.
    functions: Vec<(u32, u64)>,
}

/// Helper keys that the CPU knows.
const HELPERS: [i32; 5] = [1, 2, 3, 4, 5];
/// Keys of the registered functions; the first one is also a helper.
const FUNCTIONS: [u32; 3] = [5, 0x1000, 0x2000];

impl Case {
    fn new(dialect: EbpfDialect, endian: Endian, space: Space, seed: u64) -> Self {
        let mut random = Random(seed);
        let slots = 8 + random.below(40);
        let (text, data, frame) = match space {
            Space::Flat(base) => {
                let aligned = base.next_multiple_of(8);
                (aligned + FLAT_TEXT, aligned + 0xc000, aligned + 0x8000)
            }
            Space::Shared => (FLAT_TEXT, 0xc000, 0x8000),
            Space::Segments => (MM_BYTECODE_START, MM_HEAP_START + 0x800, 0),
        };
        let mut config = EbpfConfig {
            dialect,
            endian,
            max_call_depth: random.pick(&[2, 5, 64]),
            max_instructions: Some(random.pick(&[50, 500, 3000])),
            ..EbpfConfig::default()
        };
        if space == Space::Segments || random.chance(50) {
            config.text_range = Some((text, text + slots * 8));
        }
        config.stack_frame_size = if space == Space::Segments {
            random.pick(&[4096, 4096, 512, 16])
        } else {
            random.pick(&[256, 1000, 1024, 4096])
        };
        config.enable_stack_frame_gaps = random.chance(80);
        let function = |random: &mut Random| text + random.below(slots) * 8;
        let functions: Vec<(u32, u64)> = FUNCTIONS
            .into_iter()
            .map(|key| (key, function(&mut random)))
            .collect();

        let mut registers = std::array::from_fn(|_| random.operand());
        registers[1] = match space {
            Space::Segments => MM_INPUT_START + random.below(64),
            _ => data + 0x3ff0 + random.below(24),
        };
        registers[7] = functions[0].1 + random.below(2);
        registers[8] = text + random.below(slots) * 8;
        registers[9] = data;
        registers[10] = if space == Space::Segments {
            config.initial_frame_pointer()
        } else {
            frame
        };

        let mut program = Vec::new();
        while (program.len() as u64) < slots * 8 {
            let position = program.len() as u64 / 8;
            program.extend(instruction(&mut random, &config, position, slots));
        }
        program.truncate(slots as usize * 8);
        if random.chance(90) {
            let start = program.len() - 8;
            program[start..].copy_from_slice(&slot(endian, 0x95, 0, 0, 0, 0));
        }
        Self {
            config,
            space,
            program,
            text,
            registers,
            functions,
        }
    }

    fn memory(&self) -> Memory {
        let mut random = Random(0x5eed);
        let mut bytes: Vec<u8> = (0..FLAT_BYTES).map(|_| random.next() as u8).collect();
        // Straight-line overruns meet opcodes that no dialect defines.
        bytes[..0x1000].fill(0xff);
        match self.space {
            Space::Flat(base) => {
                let start = (self.text - base) as usize;
                bytes[start..start + self.program.len()].copy_from_slice(&self.program);
                let mut memory = FlatMemory::with_base(base, FLAT_BYTES);
                memory.load(0, &bytes);
                Memory::Flat(memory, base)
            }
            Space::Shared => {
                let start = FLAT_TEXT as usize;
                bytes[start..start + self.program.len()].copy_from_slice(&self.program);
                let ranges = [(GuestAddress(0), FLAT_BYTES)];
                let memory = GuestMemoryMmap::from_ranges(&ranges).unwrap();
                memory.write_slice(&bytes, GuestAddress(0)).unwrap();
                let observers = SharedRam::new(&memory);
                Memory::Shared(memory, observers)
            }
            Space::Segments => {
                let version = self.config.dialect.sbpf_version().unwrap();
                let rodata = if version.enable_lower_rodata_vaddr() {
                    0
                } else {
                    MM_BYTECODE_START + 0x1_0000
                };
                let mut memory = SbpfMemoryMapping::new_solana_with_config(
                    &self.config,
                    &self.program,
                    rodata,
                    &bytes[0x1000..0x1100],
                    0x4000,
                    0x1000,
                    &bytes[0x2000..0x2050],
                )
                .unwrap();
                memory
                    .write_bytes(MM_HEAP_START, &bytes[0x3000..0x4000])
                    .unwrap();
                Memory::Segments(memory)
            }
        }
    }

    fn cpu(&self) -> EbpfCpu {
        let mut cpu = EbpfCpu::new(self.config.clone());
        cpu.regs.r = self.registers;
        cpu.regs.pc = self.text;
        for &(key, target) in &self.functions {
            cpu.register_function(key, target);
        }
        let data = self.registers[9];
        cpu.register_syscall(1, |registers, _| {
            let sum = |total: u64, value: &u64| total.wrapping_add(*value);
            Ok(registers.iter().fold(0, sum))
        });
        cpu.register_syscall(2, move |registers, memory| {
            registers[3] = registers[3].wrapping_add(1);
            memory
                .write_bytes(data, &registers[1].to_le_bytes())
                .map_err(|fault| EbpfTrap::MemoryFault { pc: 0, fault })?;
            Ok(registers[2])
        });
        cpu.register_syscall(3, |registers, _| {
            registers[0] = 7;
            if registers[1] & 3 == 0 {
                return Err(EbpfTrap::UnsupportedSyscall { pc: 3, key: 3 });
            }
            Ok(registers[1])
        });
        // Moves the frame that native code may be tracking.
        cpu.register_syscall(4, |registers, _| {
            registers[10] = registers[10].wrapping_add(8);
            Ok(1)
        });
        cpu.register_syscall(5, |registers, _| Ok(registers[5] ^ 5));
        cpu.register_btf_helper(1, |registers, _| Ok(registers[4].wrapping_mul(3)));
        cpu
    }

    fn describe(&self) -> String {
        let config = &self.config;
        let mut text = format!("{config:x?}\n{:x?} {:x?}\n", self.space, self.registers);
        let mut offset = 0;
        while offset < self.program.len() {
            let end = (offset + 16).min(self.program.len());
            let bytes = &self.program[offset..end];
            let decoded = decode_insn(bytes, config.dialect, config.endian);
            let address = self.text + offset as u64;
            text += &format!("{address:#x}: {:02x?} {decoded:?}\n", &bytes[..8]);
            offset += decoded.map_or(8, |insn| usize::from(insn.size));
        }
        text
    }
}

/// Bytes of a random instruction that decodes, one or two slots.
fn instruction(random: &mut Random, config: &EbpfConfig, position: u64, slots: u64) -> Vec<u8> {
    let endian = config.endian;
    let decodes = |bytes: &[u8]| decode_insn(bytes, config.dialect, endian).is_ok();
    loop {
        // Division, loads and stores share classes with much else.
        let opcode = random.next() as u8;
        let class = opcode & 7;
        let jumps = class == 5 || (class == 6 && !matches!(opcode, 0x36..=0x3e | 0xb6..=0xbe));
        let accesses = matches!(class, 0..=3) || opcode & 0xf0 >= 0x80 && class >= 4;
        // R7 to R9 hold the addresses that calls and accesses need.
        let writable = if random.chance(90) { 7 } else { 10 };
        let mut dst = random.below(writable) as u8;
        let mut src = random.below(11) as u8;
        let mut offset = 0;
        let mut imm = random.operand() as i32;
        if jumps {
            // Mostly forward, so that programs end; sometimes out of the text.
            let forward = (slots - position) as i64;
            let backward = position as i64 + 2;
            let distance = if random.chance(80) {
                random.below(forward as u64 + 1) as i64
            } else {
                -(random.below(backward as u64) as i64)
            };
            offset = distance as i16;
            if opcode == 0x85 {
                offset = 0;
                src = random.pick(&[0, 1, 2]);
                imm = match (src, random.below(4)) {
                    (1, _) => distance as i32,
                    (_, 0) => random.pick(&FUNCTIONS) as i32,
                    (_, 1) => random.pick(&HELPERS),
                    (_, 2) => random.below(8) as i32,
                    _ => random.pick(&FUNCTIONS) as i32,
                };
            }
            if opcode == 0x8d {
                (dst, src, imm) = random.pick(&[(7, 0, 0), (0, 7, 0), (0, 0, 7), (8, 0, 0)]);
            }
            if opcode == 0x95 && random.chance(60) {
                continue;
            }
        } else if accesses && random.chance(90) {
            // One operand is the base, depending on the direction.
            let base = random.pick(&[9, 9, 9, 9, 10, 10, 10, 1, 1, 8]);
            if matches!(class, 1) || random.chance(30) && class >= 4 {
                src = base;
            } else {
                dst = base;
            }
            offset = match random.below(4) {
                0 => -(random.below(64) as i16),
                1 => random.below(64) as i16 & !7,
                2 => -(random.below(0x1010) as i16),
                _ => -8 * random.below(16) as i16,
            };
            if class == 3 && random.chance(80) {
                let operations = [0, 1, 0x40, 0x41, 0x50, 0x51, 0xa0, 0xa1, 0xe1, 0xf1];
                imm = random.pick(&operations);
            }
        } else if random.chance(30) {
            // Signed division and the sign-extending moves encode in `offset`.
            offset = random.pick(&[1, 8, 16, 32]);
        }
        if class == 4 && opcode & 0xf0 == 0xd0 || class == 7 && opcode & 0xf0 == 0xd0 {
            offset = 0;
            imm = random.pick(&[16, 32, 64]);
        }
        let first = slot(endian, opcode, dst, src, offset, imm);
        if opcode == 0x18 {
            let source = if random.chance(80) { 0 } else { 4 };
            let mut bytes = slot(endian, opcode, dst, source, 0, imm).to_vec();
            bytes.extend(slot(endian, 0, 0, 0, 0, random.operand() as i32));
            if decodes(&bytes) {
                return bytes;
            }
        }
        if decodes(&first) {
            return first.to_vec();
        }
        // Rarely keep an instruction that traps in the decoder.
        if random.below(20_000) == 0 {
            return first.to_vec();
        }
    }
}

/// State after the last exit, frames, memory, and the state at every exit to
/// the host before it.
type Outcome = (
    Observation,
    Vec<rax_model_ebpf::EbpfCallFrame>,
    Vec<u8>,
    Vec<Observation>,
);

fn outcome(
    exit: EbpfExit,
    cpu: &EbpfCpu,
    memory: &mut Memory,
    resumed: Vec<Observation>,
) -> Outcome {
    let frames = cpu.call_frames.clone();
    (observe(exit, cpu), frames, memory.contents(), resumed)
}

/// Run a program until it ends. The host performs the helpers without a
/// handler: it supplies the result and moves the frame pointer now and then.
fn run_to_end(
    cpu: &mut EbpfCpu,
    mut run: impl FnMut(&mut EbpfCpu) -> EbpfExit,
) -> (EbpfExit, Vec<Observation>) {
    let mut resumed = Vec::new();
    loop {
        let exit = run(cpu);
        if !matches!(exit, EbpfExit::Syscall { .. } | EbpfExit::BtfHelper { .. }) {
            return (exit, resumed);
        }
        resumed.push(observe(exit, cpu));
        let registers = &mut cpu.regs.r;
        registers[0] = registers[1] ^ resumed.len() as u64;
        registers[6] = registers[6].rotate_left(8);
        if resumed.len() % 4 == 3 {
            registers[10] = registers[10].wrapping_sub(16);
        }
    }
}

fn run_interpreter(case: &Case) -> Outcome {
    let mut memory = case.memory();
    let mut cpu = case.cpu();
    let (exit, resumed) = run_to_end(&mut cpu, |cpu| cpu.run(memory.as_dyn()));
    outcome(exit, &cpu, &mut memory, resumed)
}

fn run_native(
    case: &Case,
    options: EbpfJitOptions,
    slices: Option<&mut Random>,
) -> (Outcome, EbpfJitStats) {
    let mut memory = case.memory();
    let mut cpu = case.cpu();
    let mut jit = EbpfJit::new(options);
    let (exit, resumed) = match slices {
        None => run_to_end(&mut cpu, |cpu| jit.run(cpu, memory.as_dyn())),
        Some(random) => {
            let longest = random.pick(&[1, 3, 10, 40]);
            run_to_end(&mut cpu, |cpu| {
                loop {
                    let length = 1 + random.below(longest);
                    let before = cpu.insn_count;
                    let exit = jit.run_bounded(cpu, memory.as_dyn(), length);
                    let executed = cpu.insn_count - before;
                    match exit {
                        Some(exit) => {
                            assert!(executed <= length);
                            break exit;
                        }
                        None => assert_eq!(executed, length),
                    }
                }
            })
        }
    };
    let outcome = outcome(exit, &cpu, &mut memory, resumed);
    (outcome, *jit.stats())
}

fn compare(case: &Case, seed: u64, how: &str, expected: &Outcome, native: &Outcome) {
    let differing = expected
        .2
        .iter()
        .zip(&native.2)
        .position(|(left, right)| left != right);
    let exits = expected.3.iter().zip(&native.3);
    if let Some((left, right)) = exits.into_iter().find(|(left, right)| left != right) {
        let case = case.describe();
        panic!("seed {seed:#x} {how}\nexpected {left:x?}\nnative   {right:x?}\n{case}");
    }
    assert!(
        (&expected.0, &expected.1, differing) == (&native.0, &native.1, None),
        "seed {seed:#x} {how}\nexpected {:x?} {:x?}\nnative   {:x?} {:x?}\nmemory {differing:x?}\n{}",
        expected.0,
        expected.1,
        native.0,
        native.1,
        case.describe(),
    );
}

/// Run `seeds` programs per dialect in `space`.
fn differential(space: Space, seeds: u64) {
    differential_from(space, 0, seeds);
}

/// Run the `seeds` programs per dialect from the one with number `first` on.
fn differential_from(space: Space, first: u64, seeds: u64) {
    for (index, (dialect, endian)) in DIALECTS.into_iter().enumerate() {
        if space == Space::Segments && !dialect.is_solana() {
            continue;
        }
        let mut native_instructions = 0;
        let mut instructions = 0;
        for number in (first..).take(seeds as usize) {
            let seed = (index as u64) << 32 | number;
            let case = Case::new(dialect, endian, space, seed);
            let expected = run_interpreter(&case);
            let (native, stats) = run_native(&case, EAGER, None);
            compare(&case, seed, "uninterrupted", &expected, &native);
            assert_eq!(stats.rejections, 0, "seed {seed:#x}\n{}", case.describe());
            native_instructions += stats.native_instructions;
            instructions += stats.native_instructions + stats.interpreted_instructions;
            let mut slices = Random(seed ^ 0xa5a5);
            let (native, _) = run_native(&case, EAGER, Some(&mut slices));
            compare(&case, seed, "in slices", &expected, &native);
        }
        // Exhausted budgets and programs that rewrite themselves leave some
        // instructions to the interpreter.
        assert!(
            native_instructions * 10 > instructions * 9,
            "{dialect:?} {endian:?}: {native_instructions} of {instructions} native"
        );
    }
}

const SEEDS: u64 = 400;

#[test]
fn flat_memory_at_zero() {
    differential(Space::Flat(0), SEEDS);
}

#[test]
fn flat_memory_above_zero() {
    differential(Space::Flat(0x7_0000_1000), SEEDS);
}

#[test]
fn flat_memory_without_direct_access() {
    // The host address of an odd base has another alignment.
    differential(Space::Flat(0x7_0000_1004), SEEDS / 2);
}

#[test]
fn shared_guest_ram() {
    differential(Space::Shared, SEEDS / 2);
}

#[test]
fn sbpf_segments() {
    differential(Space::Segments, SEEDS);
}

/// `RAX_EBPF_SEED=<first>,<programs>` runs other programs than the tests
/// above, `<programs>` of each dialect in every memory.
#[test]
#[ignore = "longer runs with chosen seeds"]
fn programs_of_other_seeds() {
    let text = std::env::var("RAX_EBPF_SEED").unwrap_or_else(|_| "1000,20".to_owned());
    let (first, seeds) = text.split_once(',').expect("<first>,<programs>");
    let first: u64 = first.parse().expect("a number");
    let seeds: u64 = seeds.parse().expect("a number");
    // The seeds of a dialect have the lower half for themselves.
    assert!(first.checked_add(seeds).is_some_and(|end| end <= 1 << 32));
    let spaces = [
        Space::Flat(0),
        Space::Flat(0x7_0000_1000),
        Space::Flat(0x7_0000_1004),
        Space::Shared,
        Space::Segments,
    ];
    for space in spaces {
        differential_from(space, first, seeds);
    }
}

#[test]
fn verified_execution() {
    let options = EbpfJitOptions {
        verify: true,
        ..EAGER
    };
    for (index, (dialect, endian)) in DIALECTS.into_iter().enumerate() {
        for number in 0..SEEDS / 4 {
            let seed = (index as u64) << 32 | 0x8000_0000 | number;
            let space = match number % 4 {
                0 => Space::Shared,
                1 | 2 if dialect.is_solana() => Space::Segments,
                _ => Space::Flat(0),
            };
            let case = Case::new(dialect, endian, space, seed);
            let expected = run_interpreter(&case);
            let (native, _) = run_native(&case, options, None);
            compare(&case, seed, "verified", &expected, &native);
            let mut slices = Random(seed ^ 0xa5a5);
            let (native, _) = run_native(&case, options, Some(&mut slices));
            compare(&case, seed, "verified in slices", &expected, &native);
        }
    }
}
