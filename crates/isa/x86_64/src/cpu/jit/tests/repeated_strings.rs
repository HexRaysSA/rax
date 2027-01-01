//! Loops with REP MOVS and REP STOS for every address size and direction, with
//! segment bases, and with operands that overlap. Native code has to leave the
//! registers, the memory and the fault of the elements in their order, which the
//! interpreter executes one after the other.

use rax_contracts::VCpu;
use vm_memory::{Bytes, GuestAddress};

use super::batches::repeats_native_code;
use super::census::differential::differences;
use super::census::machine::{Machine, Mode};
use super::fault_delivery::interpret_to_halt;
use super::mode_changes::{
    IDT, KERNEL, KERNEL_CODE, NARROW_PROGRAM_CODE, PROGRAM, PROGRAM_CODE, PROGRAM_DATA,
    PROGRAM_STACK, kernel_machine, run_to_halt, segment, write,
};
use crate::flags;

const PAGE_DIRECTORY: u64 = 0x3000;
const PAGE_TABLE: u64 = 0xA000;
/// Eight pages of the operands in the programs with paging.
const PAGED: u64 = 0x60_0000;
/// The frames below them.
const FRAMES: u64 = 0x20_0000;
/// The operands without paging, which are in the middle of [`UNPAGED_WINDOW`].
const UNPAGED: u64 = 0x5_0000;
const UNPAGED_WINDOW: (u64, usize) = (0x4_0000, 0x2_0000);
const PAGED_WINDOW: (u64, usize) = (FRAMES, 0x6000);

const USER: u64 = 7;
const READ_ONLY: u64 = 5;
const ABSENT: u64 = 0;
/// Entries of the page table. The seventh page is the second one once more.
const PAGES: [u64; 8] = [
    ABSENT,
    FRAMES | USER,
    (FRAMES + 0x3000) | USER,
    (FRAMES + 0x1000) | USER,
    (FRAMES + 0x5000) | READ_ONLY,
    (FRAMES + 0x2000) | USER,
    FRAMES | USER,
    ABSENT,
];

const PAGE_FAULT: u64 = 14;
const STATUS_FLAGS: u64 = 0x8D5;
const NARROW_ADDRESS: u8 = 0x67;
const FS: u8 = 0x64;
/// Bits above the registers of a narrow address size, which it ignores.
const ABOVE: u64 = 0x5A5A_0005_5A5A_0000;

/// How an instruction forms its addresses.
#[derive(Clone, Copy, Debug)]
pub(super) struct Addressing {
    pub name: &'static str,
    pub mode: Mode,
    /// 32-bit code of a 64-bit kernel.
    is_compatible: bool,
    pub prefixes: &'static [u8],
    /// Width of the index registers and the count.
    pub bits: u32,
    /// Bases of DS or FS, and of ES, without those of an operand that wraps.
    pub bases: [u64; 2],
}

const fn addressing(
    name: &'static str,
    mode: Mode,
    is_compatible: bool,
    prefixes: &'static [u8],
    bits: u32,
    bases: [u64; 2],
) -> Addressing {
    Addressing {
        name,
        mode,
        is_compatible,
        prefixes,
        bits,
        bases,
    }
}

pub(super) const ADDRESSINGS: [Addressing; 9] = {
    use Mode::{Long, Protected32, Real16};
    const FLAT: [u64; 2] = [0; 2];
    const PAGED_BASES: [u64; 2] = [PAGED - 0x340, PAGED - 0x100];
    const BASES: [u64; 2] = [UNPAGED - 0x340, UNPAGED - 0x100];
    let with_fs: &[u8] = &[FS];
    let narrow: &[u8] = &[NARROW_ADDRESS];
    [
        addressing("64-bit code", Long, false, &[], 64, FLAT),
        addressing("64-bit code with FS", Long, false, with_fs, 64, [0x1238, 0]),
        addressing("64-bit code with 67h", Long, false, narrow, 32, FLAT),
        addressing(
            "64-bit code with FS and 67h",
            Long,
            false,
            &[FS, NARROW_ADDRESS],
            32,
            [0x1238, 0],
        ),
        addressing("32-bit code", Long, true, &[], 32, FLAT),
        addressing(
            "32-bit code with bases",
            Long,
            true,
            &[],
            32,
            [0x1238, 0x2_0341],
        ),
        addressing("32-bit code with 67h", Long, true, narrow, 16, PAGED_BASES),
        addressing(
            "32-bit code without paging",
            Protected32,
            false,
            &[],
            32,
            FLAT,
        ),
        addressing("real mode", Real16, false, &[], 16, BASES),
    ]
};

impl Addressing {
    pub fn is_64_bit(self) -> bool {
        self.mode == Mode::Long && !self.is_compatible
    }

    pub fn has_paging(self) -> bool {
        self.mode == Mode::Long
    }

    /// Linear address of the pages with the operands.
    pub fn operands(self) -> u64 {
        if self.has_paging() { PAGED } else { UNPAGED }
    }

    /// Physical address of the byte at `offset` from [`Addressing::operands`] on.
    pub fn physical(self, offset: u64) -> u64 {
        if self.has_paging() {
            PAGES[(offset >> 12) as usize] & !0xFFF | offset & 0xFFF
        } else {
            UNPAGED.wrapping_add(offset)
        }
    }

    pub fn window(self) -> (u64, usize) {
        if self.has_paging() {
            PAGED_WINDOW
        } else {
            UNPAGED_WINDOW
        }
    }

    pub fn mask(self) -> u64 {
        u64::MAX >> (64 - self.bits)
    }

    /// Value of an index register or a count whose upper bits do not matter.
    pub fn register(self, value: u64) -> u64 {
        value & self.mask() | ABOVE & !self.mask() & self.register_mask()
    }

    /// Bits that the instructions in front of the string can move.
    pub fn register_mask(self) -> u64 {
        if self.is_64_bit() {
            u64::MAX
        } else {
            u32::MAX.into()
        }
    }

    /// `L: MOV RSI, RBX; MOV RDI, RDX; MOV RCX, RBP`, the string instruction,
    /// `DEC EAX; JNZ L; HLT` with the registers of the code size.
    fn program(self, string: Move) -> Vec<u8> {
        let mut code = Vec::new();
        for registers in [0xF3, 0xFA, 0xCD] {
            if self.is_64_bit() {
                code.push(0x48);
            }
            code.extend_from_slice(&[0x8B, registers]);
        }
        code.extend(self.prefixes);
        let other_size = if self.mode.is_16_bit() { 4 } else { 2 };
        if string.size == other_size {
            code.push(0x66);
        }
        code.push(0xF3);
        if string.size == 8 {
            code.push(0x48);
        }
        code.push(string.opcode + u8::from(string.size > 1));
        let distance = -(code.len() as i8) - 4;
        code.extend_from_slice(&[0xFF, 0xC8, 0x75, distance as u8, 0xF4]);
        code
    }

    /// First address of a program.
    pub fn program_start(self) -> u64 {
        match self.mode {
            Mode::Real16 => 0x4000,
            _ if self.has_paging() => PROGRAM,
            _ => 0x10_0000,
        }
    }

    /// A machine in front of the program `code`.
    pub fn machine(self, code: &[u8]) -> Machine {
        let mut machine;
        if self.has_paging() {
            machine = kernel_machine();
            write(&machine, PROGRAM, code);
            write(&machine, KERNEL, &[0xF4]);
            let directory = PAGE_DIRECTORY + 8 * (PAGED >> 21);
            write(&machine, directory, &(PAGE_TABLE | USER).to_le_bytes());
            for (entry, address) in PAGES.iter().zip((PAGE_TABLE..).step_by(8)) {
                write(&machine, address, &entry.to_le_bytes());
            }
            let gate = KERNEL & 0xFFFF
                | u64::from(KERNEL_CODE) << 16
                | 0x8E << 40
                | (KERNEL >> 16 & 0xFFFF) << 48;
            write(&machine, IDT + 16 * PAGE_FAULT, &gate.to_le_bytes());
            let cpu = &mut machine.cpu;
            let code = if self.is_compatible {
                NARROW_PROGRAM_CODE
            } else {
                PROGRAM_CODE
            };
            cpu.sregs.cs = segment(code);
            cpu.sregs.ss = segment(PROGRAM_DATA);
            cpu.sregs.ds = segment(PROGRAM_DATA);
            cpu.sregs.es = segment(PROGRAM_DATA);
            cpu.sregs.fs = segment(PROGRAM_DATA);
            cpu.regs.rsp = PROGRAM_STACK;
            cpu.regs.rip = PROGRAM;
        } else {
            machine = Machine::new(self.mode);
            machine.load(code);
        }
        self.set_bases(&mut machine, self.bases);
        machine
    }

    pub fn set_bases(self, machine: &mut Machine, [source, destination]: [u64; 2]) {
        let sregs = &mut machine.cpu.sregs;
        let place = |segment: &mut rax_state::x86_64::Segment, base| {
            segment.base = base;
            if self.mode.is_16_bit() {
                segment.selector = (base >> 4) as u16;
            }
        };
        if self.prefixes.first() == Some(&FS) {
            place(&mut sregs.fs, source);
        } else if !self.is_64_bit() {
            place(&mut sregs.ds, source);
            place(&mut sregs.es, destination);
        }
    }
}

/// A repeated string instruction.
#[derive(Clone, Copy, Debug)]
struct Move {
    name: &'static str,
    opcode: u8,
    /// Bytes of an element.
    size: u64,
}

const fn string(name: &'static str, opcode: u8, size: u64) -> Move {
    Move { name, opcode, size }
}

const MOVSB: Move = string("MOVSB", 0xA4, 1);
const MOVSD: Move = string("MOVSD", 0xA4, 4);
const STOSB: Move = string("STOSB", 0xAA, 1);
const STOSD: Move = string("STOSD", 0xAA, 4);
const STRINGS: [Move; 8] = [
    MOVSB,
    string("MOVSW", 0xA4, 2),
    MOVSD,
    string("MOVSQ", 0xA4, 8),
    STOSB,
    string("STOSW", 0xAA, 2),
    STOSD,
    string("STOSQ", 0xAA, 8),
];

/// The operands of the instruction in one run of the program.
#[derive(Clone, Copy, Debug)]
struct Operands {
    /// Lowest bytes, from [`Addressing::operands`] on.
    source: u64,
    destination: u64,
    count: u64,
    is_down: bool,
    bases: [u64; 2],
}

/// Set the registers of the program for `passes` passes with the same operands.
/// The accumulator counts the passes.
fn place(
    machine: &mut Machine,
    addressing: Addressing,
    string: Move,
    operands: Operands,
    passes: u64,
) {
    addressing.set_bases(machine, operands.bases);
    let first = match operands.is_down {
        true => operands.count.saturating_sub(1) * string.size,
        false => 0,
    };
    let index = |lowest: u64, base: u64| {
        let linear = addressing.operands() + lowest + first;
        addressing.register(linear.wrapping_sub(base))
    };
    let cpu = &mut machine.cpu;
    let regs = &mut cpu.regs;
    regs.rip = addressing.program_start();
    regs.rax = passes;
    regs.rbx = index(operands.source, operands.bases[0]);
    regs.rdx = index(operands.destination, operands.bases[1]);
    regs.rbp = addressing.register(operands.count);
    (regs.rsi, regs.rdi, regs.rcx) = [ABOVE & addressing.register_mask(); 3].into();
    let direction = if operands.is_down { flags::bits::DF } else { 0 };
    regs.rflags = regs.rflags & !(flags::bits::DF | STATUS_FLAGS) | direction;
    cpu.halted = false;
    let (address, length) = addressing.window();
    let bytes: Vec<u8> = (0..length as u32)
        .map(|index| (index.wrapping_mul(0x9E37_79B1) >> 24) as u8)
        .collect();
    write(machine, address, &bytes);
}

/// Restore what the last run and a fault at its end have changed.
pub(super) fn leave_kernel(machine: &mut Machine, program: &Machine) {
    machine.cpu.sregs = program.cpu.sregs.clone();
    machine.cpu.regs = program.cpu.regs.clone();
    machine.cpu.lazy_flags = Default::default();
}

fn contents(machine: &Machine, (address, length): (u64, usize)) -> Vec<u8> {
    let mut bytes = vec![0; length];
    let address = GuestAddress(address);
    machine.memory.read_slice(&mut bytes, address).unwrap();
    bytes
}

/// Runs the program of an addressing and a string natively and in the
/// interpreter.
struct Comparison {
    addressing: Addressing,
    string: Move,
    /// Machines in front of the first instruction.
    program: Machine,
    native: Machine,
    direct: Machine,
}

impl Comparison {
    fn new(addressing: Addressing, string: Move, bases: [u64; 2]) -> Self {
        const WARM_UP: u64 = 1000;
        let code = addressing.program(string);
        let [program, mut native, direct] = [(); 3].map(|()| addressing.machine(&code));
        // An empty string, because one with elements can be anywhere with other
        // bases than those of the addressing.
        let operands = Operands {
            source: 0x1100,
            destination: 0x2100,
            count: 0,
            is_down: false,
            bases,
        };
        place(&mut native, addressing, string, operands, WARM_UP);
        run_to_halt(string.name, &mut native);
        Self {
            addressing,
            string,
            program,
            native,
            direct,
        }
    }

    /// Compare the results of `passes` passes. Returns whether the instruction
    /// has raised an exception.
    fn run(&mut self, operands: Operands, passes: u64) -> bool {
        /// The run loop needs the interpreter for a few instructions at the
        /// start and at the end.
        const FEW: u64 = 8;
        let (addressing, string) = (self.addressing, self.string);
        let name = format!("{} in {}, {operands:x?}", string.name, addressing.name);
        for machine in [&mut self.native, &mut self.direct] {
            leave_kernel(machine, &self.program);
            place(machine, addressing, string, operands, passes);
        }
        let steps = self.native.cpu.run_loop_steps;
        run_to_halt(&name, &mut self.native);
        let steps = self.native.cpu.run_loop_steps - steps;
        interpret_to_halt(&name, &mut self.direct);

        let stack = (0x30_0000 - 0x40, 0x40);
        let found = differences(&self.native, &self.direct, 0, &[stack]);
        assert!(found.is_empty(), "{name}: {found:?}");
        let sregs = [&self.native, &self.direct].map(|machine| &machine.cpu.sregs);
        assert_eq!(sregs[0], sregs[1], "{name}");
        let window = addressing.window();
        let memory = [&self.native, &self.direct].map(|machine| contents(machine, window));
        let first = (0..window.1).find(|&index| memory[0][index] != memory[1][index]);
        assert_eq!(first, None, "{name}: first different byte");

        let has_faulted = self.native.cpu.regs.rip == KERNEL + 1;
        assert!(
            has_faulted || steps < FEW || repeats_native_code(),
            "{name}: the run loop has made {steps} steps"
        );
        has_faulted
    }
}

/// Lowest source and destination of strings that overlap or are apart, and
/// whether an exception can end them.
fn places() -> Vec<(u64, u64)> {
    const DISTANCES: [u64; 14] = [0, 1, 2, 3, 4, 7, 8, 16, 24, 31, 63, 64, 100, 0x200];
    let mut places = vec![
        (0x1013, 0x2007),
        // Through the ends of pages whose frames are not adjacent.
        (0x1F90, 0x2F88),
        (0x2F81, 0x1FC2),
        // To and from an absent page, upwards or downwards.
        (0x6F80, 0x2100),
        (0x2100, 0x6F80),
        (0x0FC0, 0x2100),
        (0x2100, 0x0FC0),
        // To a read-only page, and from it.
        (0x1100, 0x3F80),
        (0x1100, 0x4FD0),
        (0x3FA0, 0x1100),
    ];
    for distance in DISTANCES {
        places.push((0x1100, 0x1100 + distance));
        places.push((0x1100 + distance, 0x1100));
    }
    // Two linear addresses of the same memory.
    for distance in [0, 1, 8, 40, 64, 100] {
        places.push((0x1100, 0x6100 + distance));
        places.push((0x6100 + distance, 0x1100));
    }
    places
}

#[test]
fn repeated_strings_have_the_results_of_their_elements() {
    // Every place has one count of each row.
    const COUNTS: [[u64; 5]; 3] = [
        [1, 7, 16, 63, 200],
        [2, 15, 33, 64, 1100],
        [3, 0, 31, 65, 400],
    ];
    let (mut ends, mut faults) = (0, 0);
    for (first, addressing) in (0..).zip(ADDRESSINGS) {
        for (second, string) in (0..).zip(STRINGS) {
            if string.size == 8 && !addressing.is_64_bit() {
                continue;
            }
            let mut comparison = Comparison::new(addressing, string, addressing.bases);
            for (index, (source, destination)) in (first + second..).zip(places()) {
                for (row, is_down) in COUNTS.iter().flat_map(|row| [(row, false), (row, true)]) {
                    let operands = Operands {
                        source,
                        destination,
                        count: row[(index + usize::from(is_down)) % row.len()],
                        is_down,
                        bases: addressing.bases,
                    };
                    if comparison.run(operands, 2) {
                        faults += 1;
                    } else {
                        ends += 1;
                    }
                }
            }
        }
    }
    assert!(ends > 8000 && faults > 800, "{ends} ends, {faults} faults");
}

/// Instructions that the interpreter has completed for native code. On x86-64
/// hosts, native code ends in front of them and the run loop counts them.
pub(super) fn interpreter_calls(machine: &Machine) -> u64 {
    #[cfg(target_arch = "aarch64")]
    return machine.cpu.jit_host.interpreter_calls;
    #[cfg(target_arch = "x86_64")]
    return machine.cpu.run_loop_steps;
}

/// Neither host executes the elements of a long string one by one.
#[test]
fn long_strings_run_in_blocks() {
    const FIRST: u64 = 0x1200;
    const COUNT: u64 = 1500;
    const PASSES: u64 = 20;
    if repeats_native_code() {
        return;
    }
    for addressing in ADDRESSINGS {
        for string in [MOVSB, STOSB] {
            let mut comparison = Comparison::new(addressing, string, addressing.bases);
            for (destination, is_down) in [
                (0x2100, false),
                (0x2100, true),
                (FIRST + 7, false),
                (FIRST - 7, true),
                (FIRST + 100, false),
                (FIRST - 100, true),
                (FIRST - 7, false),
                (FIRST + 7, true),
            ] {
                let operands = Operands {
                    source: FIRST,
                    destination,
                    count: COUNT,
                    is_down,
                    bases: addressing.bases,
                };
                let name = format!("{} in {}, {operands:x?}", string.name, addressing.name);
                comparison.run(operands, 1);
                let calls = interpreter_calls(&comparison.native);
                let blocks = comparison.native.cpu.string_blocks;
                assert!(!comparison.run(operands, PASSES), "{name}");
                let calls = interpreter_calls(&comparison.native) - calls;
                let blocks = comparison.native.cpu.string_blocks - blocks;
                assert!(calls < 8, "{name}: {calls} calls of the interpreter");
                assert!(blocks <= PASSES, "{name}: {blocks} blocks");
                if cfg!(target_arch = "x86_64") && is_down {
                    assert_eq!(blocks, PASSES, "{name}: blocks of the helper");
                }
            }
        }
    }
}

/// Index registers that wrap in the middle of the string, at the end of a page
/// and at other places. In 32-bit code, the linear address wraps as well, so that
/// the elements are still adjacent. Otherwise, they go on at the start of the
/// segment, which has a page only without paging.
#[test]
fn repeated_strings_wrap_their_index_registers() {
    for addressing in ADDRESSINGS {
        if addressing.bits == 64 {
            continue;
        }
        for string in STRINGS {
            if string.size == 8 {
                continue;
            }
            // Offset 0 of the segment is at this distance from the operands.
            for wraps_at in [0x1000, 0x1010, 0x1230, 0x1801] {
                if addressing.mode.is_16_bit() && wraps_at % 16 != 0 {
                    continue;
                }
                let end = addressing.operands() + wraps_at;
                let mut wrapping = end.wrapping_sub(1 << addressing.bits);
                if !addressing.is_64_bit() {
                    wrapping &= u64::from(u32::MAX);
                }
                for (bases, source, destination) in [
                    ([wrapping, addressing.bases[1]], wraps_at - 0x81, 0x2100),
                    ([addressing.bases[0], wrapping], 0x2100, wraps_at - 0x7E),
                    ([wrapping; 2], wraps_at - 0x40, wraps_at - 0x60),
                ] {
                    let mut comparison = Comparison::new(addressing, string, bases);
                    for count in [3, 40, 90, 300] {
                        for is_down in [false, true] {
                            let operands = Operands {
                                source,
                                destination,
                                count,
                                is_down,
                                bases,
                            };
                            comparison.run(operands, 2);
                        }
                    }
                }
            }
        }
    }
}

/// The first elements of a string make the second page of its source absent. Its
/// source and its destination have the same places in the TLB, so that every
/// block needs its own page walks.
#[test]
fn a_string_can_remove_the_next_page_of_its_source() {
    const SOURCE: u64 = 0x70_0800;
    const DESTINATION: u64 = 0x170_0800;
    /// Translates the pages of [`DESTINATION`]. The first one is [`PAGE_TABLE`],
    /// at the entries for the pages of [`SOURCE`].
    const OTHER_TABLE: u64 = 0x20_8000;
    const ACCESSED: u64 = 0x20;
    const FIRST_PAGE: u64 = FRAMES | USER | ACCESSED;

    let addressing = ADDRESSINGS[0];
    let mut comparison = Comparison::new(addressing, MOVSB, addressing.bases);
    let machines = [&mut comparison.native, &mut comparison.direct];
    for machine in machines {
        leave_kernel(machine, &comparison.program);
        write(machine, FRAMES, &[0; 0x2000]);
        write(machine, FRAMES + 0x800, &FIRST_PAGE.to_le_bytes());
        for (address, entry) in [
            (PAGE_TABLE + 0x800, FIRST_PAGE),
            (PAGE_TABLE + 0x808, (FRAMES + 0x3000) | USER),
            (OTHER_TABLE + 0x800, PAGE_TABLE | USER),
            (OTHER_TABLE + 0x808, (FRAMES + 0x1000) | USER),
            (PAGE_DIRECTORY + 8 * (DESTINATION >> 21), OTHER_TABLE | USER),
        ] {
            write(machine, address, &entry.to_le_bytes());
        }
        let cpu = &mut machine.cpu;
        cpu.halted = false;
        let regs = &mut cpu.regs;
        regs.rip = PROGRAM;
        (regs.rax, regs.rbx, regs.rdx, regs.rbp) = (2, SOURCE, DESTINATION, 0x1000);
    }
    let Comparison { native, direct, .. } = &mut comparison;
    run_to_halt("native code", native);
    interpret_to_halt("the interpreter", direct);

    let stack = (0x30_0000 - 0x40, 0x40);
    let found = differences(native, direct, 0, &[stack]);
    assert!(found.is_empty(), "{found:?}");
    let regs = &native.cpu.regs;
    assert_eq!((regs.rip, regs.rcx), (KERNEL + 1, 0x800));
    assert_eq!(native.cpu.sregs.cr2, SOURCE + 0x800);
    for page in [PAGE_TABLE, FRAMES, FRAMES + 0x1000] {
        let [native, direct] =
            [&*native, &*direct].map(|machine| contents(machine, (page, 0x1000)));
        assert!(native == direct, "page {page:#x}");
    }
}

/// Time of one pass in the fastest of several runs.
#[test]
#[ignore = "measurement"]
fn measure_repeated_strings() {
    const RUNS: usize = 15;
    const COUNT: u64 = 20_000;
    /// Destinations that are apart from the source. The second one reaches into
    /// another page if it is long.
    const APART: [u64; 2] = [0x2040, 0x2A40];
    let places = [
        ("apart upwards", APART[0], false),
        ("apart downwards", APART[0], true),
        ("into another page upwards", APART[1], false),
        ("into another page downwards", APART[1], true),
        ("repeating 4 bytes upwards", 0x1044, false),
        ("repeating 64 bytes upwards", 0x1080, false),
        ("over the source downwards", 0x1048, true),
        ("over the source by 128 bytes downwards", 0x10C0, true),
    ];
    for addressing in ADDRESSINGS {
        for string in [MOVSD, MOVSB, STOSD, STOSB] {
            for (place_name, destination, is_down) in places {
                if string.opcode == STOSB.opcode && !APART.contains(&destination) {
                    continue;
                }
                for bytes in [16, 128, 0xF00] {
                    if bytes == 0xF00 && !APART.contains(&destination)
                        || bytes != 0xF00 && destination == APART[1]
                    {
                        continue;
                    }
                    let operands = Operands {
                        source: 0x1040,
                        destination,
                        count: bytes / string.size,
                        is_down,
                        bases: addressing.bases,
                    };
                    let mut machine = addressing.machine(&addressing.program(string));
                    let mut run = |passes| {
                        place(&mut machine, addressing, string, operands, passes);
                        let start = std::time::Instant::now();
                        run_to_halt(string.name, &mut machine);
                        start.elapsed().as_nanos() as f64 / passes as f64
                    };
                    run(1000);
                    let nanoseconds = (0..RUNS).map(|_| run(COUNT)).fold(f64::INFINITY, f64::min);
                    println!(
                        "[string] {} in {}, {bytes} bytes {place_name}: {nanoseconds:.1} ns per pass",
                        string.name, addressing.name,
                    );
                }
            }
        }
    }
}
