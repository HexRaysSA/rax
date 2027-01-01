//! Loops with REP LODS and with REPE and REPNE CMPS and SCAS for every address size and
//! direction. Native code has to end at the same element as the interpreter, which
//! executes one after the other, with the registers, the flags and the fault of that
//! element. The tests also derive the element from the operands.

use rax_core::guest::TsoPolicy;
use rax_memory::ordering::run_guest;
use vm_memory::{Bytes, GuestAddress};

use super::batches::repeats_native_code;
use super::census::differential::differences;
use super::census::machine::Machine;
use super::fault_delivery::interpret_to_halt;
use super::mode_changes::{KERNEL, run_to_halt, write};
use super::repeated_strings::{ADDRESSINGS, Addressing, interpreter_calls, leave_kernel};
use crate::flags::bits;

const REPNE: u8 = 0xF2;
const REPE: u8 = 0xF3;
const CMPS: u8 = 0xA6;
const LODS: u8 = 0xAC;
const SCAS: u8 = 0xAE;

const STATUS_FLAGS: u64 = 0x8D5;
/// Bytes between the stack of the program and the place of its operands.
const STACK_BYTES: u64 = 0x40;
/// Offsets of the operands from the stack pointer.
const PASSES: u64 = 0;
const FLAGS: u64 = 8;
const ACCUMULATOR: u64 = 16;
/// Most elements of an operand that a test writes.
const WRITTEN: u64 = 3000;

/// A repeated string instruction that only reads.
#[derive(Clone, Copy, Debug)]
struct Search {
    name: &'static str,
    repeat: u8,
    opcode: u8,
    /// Bytes of an element.
    size: u64,
}

const fn search(name: &'static str, repeat: u8, opcode: u8, size: u64) -> Search {
    Search {
        name,
        repeat,
        opcode,
        size,
    }
}

const SEARCHES: [Search; 20] = [
    search("REPE CMPSB", REPE, CMPS, 1),
    search("REPE CMPSW", REPE, CMPS, 2),
    search("REPE CMPSD", REPE, CMPS, 4),
    search("REPE CMPSQ", REPE, CMPS, 8),
    search("REPNE CMPSB", REPNE, CMPS, 1),
    search("REPNE CMPSW", REPNE, CMPS, 2),
    search("REPNE CMPSD", REPNE, CMPS, 4),
    search("REPNE CMPSQ", REPNE, CMPS, 8),
    search("REPE SCASB", REPE, SCAS, 1),
    search("REPE SCASW", REPE, SCAS, 2),
    search("REPE SCASD", REPE, SCAS, 4),
    search("REPE SCASQ", REPE, SCAS, 8),
    search("REPNE SCASB", REPNE, SCAS, 1),
    search("REPNE SCASW", REPNE, SCAS, 2),
    search("REPNE SCASD", REPNE, SCAS, 4),
    search("REPNE SCASQ", REPNE, SCAS, 8),
    search("REP LODSB", REPE, LODS, 1),
    search("REP LODSW", REPE, LODS, 2),
    search("REP LODSD", REPE, LODS, 4),
    search("REP LODSQ", REPE, LODS, 8),
];

impl Search {
    fn compares(self) -> bool {
        self.opcode != LODS
    }

    /// `L: MOV RSI, RBX; MOV RDI, RDX; MOV RCX, RBP; MOV RAX, [RSP + 16]`, the string
    /// instruction, `PUSHF; POP [RSP + 8]; DEC DWORD [RSP]; JNZ L; HLT` with the
    /// registers of the code size.
    fn program(self, addressing: Addressing) -> Vec<u8> {
        let is_64_bit = addressing.is_64_bit();
        let is_16_bit = addressing.mode.is_16_bit();
        let wide: &[u8] = if is_64_bit { &[0x48] } else { &[] };
        // Accesses to the stack use 32-bit addresses.
        let (operand, address): (&[u8], &[u8]) = if is_16_bit {
            (&[0x66], &[0x67])
        } else {
            (&[], &[])
        };
        let mut code = Vec::new();
        for registers in [0xF3, 0xFA, 0xCD] {
            code.extend([wide, &[0x8B, registers]].concat());
        }
        code.extend(
            [
                operand,
                address,
                wide,
                &[0x8B, 0x44, 0x24, ACCUMULATOR as u8],
            ]
            .concat(),
        );

        code.extend(addressing.prefixes);
        if self.size == if is_16_bit { 4 } else { 2 } {
            code.push(0x66);
        }
        code.push(self.repeat);
        if self.size == 8 {
            code.push(0x48);
        }
        code.push(self.opcode + u8::from(self.size > 1));

        code.push(0x9C);
        code.extend([address, &[0x8F, 0x44, 0x24, FLAGS as u8]].concat());
        code.extend([operand, address, &[0xFF, 0x0C, 0x24]].concat());
        let distance = -(code.len() as i8) - 2;
        code.extend([0x75, distance as u8, 0xF4]);
        code
    }
}

/// The operands of the instruction in one run of the program.
#[derive(Clone, Copy, Debug)]
struct Operands {
    /// First elements, from [`Addressing::operands`] on.
    source: u64,
    destination: u64,
    count: u64,
    /// Number of elements in front of the one that ends the comparison.
    end: u64,
    is_down: bool,
}

impl Operands {
    /// Elements that the instruction completes without a fault.
    fn completed(self, search: Search) -> u64 {
        if search.compares() {
            self.count.min(self.end.saturating_add(1))
        } else {
            self.count
        }
    }

    fn offset(self, first: u64, index: u64, size: u64) -> u64 {
        if self.is_down {
            first.wrapping_sub(index * size)
        } else {
            first + index * size
        }
    }
}

/// Value of the element `index` of an operand. All bytes are different.
fn element(index: u64) -> u64 {
    0x0F1E_2D3C_4B5A_6978 ^ (index % 7).wrapping_mul(0x0101_0101_0101_0101)
}

/// Set the operands in memory and the registers for `passes` passes.
fn place(
    machine: &mut Machine,
    addressing: Addressing,
    search: Search,
    operands: Operands,
    passes: u32,
) {
    let size = search.size;
    let accumulator = element(0);
    let mut write_element = |first: u64, index: u64, value: u64| {
        let offset = operands.offset(first, index, size);
        let bytes = &value.to_le_bytes()[..size as usize];
        let end = machine.memory_end();
        let is_present = |offset: u64| {
            if addressing.has_paging() {
                (0x1000..0x7000).contains(&offset)
            } else {
                addressing.physical(offset) < end
            }
        };
        if offset % 0x1000 + size <= 0x1000 {
            if is_present(offset) {
                write(machine, addressing.physical(offset), bytes);
            }
            return;
        }
        for (byte, value) in (0..size).zip(bytes) {
            let offset = offset.wrapping_add(byte);
            if is_present(offset) {
                write(machine, addressing.physical(offset), &[*value]);
            }
        }
    };
    for index in 0..operands
        .count
        .min(operands.end.saturating_add(40))
        .min(WRITTEN)
    {
        let left = if search.opcode == SCAS {
            accumulator
        } else {
            element(index)
        };
        // The elements that are different have one different byte.
        let ends = index == operands.end;
        let is_equal = ends == (search.repeat == REPNE);
        let difference = 0x80_u64 >> (index % 8) << (8 * (index % size));
        let right = if is_equal { left } else { left ^ difference };
        write_element(operands.source, index, left);
        write_element(operands.destination, index, right);
    }

    let index = |offset: u64, base: u64| {
        let linear = addressing.operands() + offset;
        addressing.register(linear.wrapping_sub(base))
    };
    let cpu = &mut machine.cpu;
    let regs = &mut cpu.regs;
    regs.rip = addressing.program_start();
    regs.rbx = index(operands.source, addressing.bases[0]);
    regs.rdx = index(operands.destination, addressing.bases[1]);
    regs.rbp = addressing.register(operands.count);
    let unused = addressing.register(0);
    (regs.rax, regs.rsi, regs.rdi, regs.rcx) = (unused, unused, unused, unused);
    let direction = if operands.is_down { bits::DF } else { 0 };
    regs.rflags = regs.rflags & !(bits::DF | STATUS_FLAGS) | direction;
    regs.rsp -= STACK_BYTES;
    cpu.halted = false;
    let stack = cpu.sregs.ss.base + cpu.regs.rsp;
    write(machine, stack + PASSES, &u64::from(passes).to_le_bytes());
    write(machine, stack + FLAGS, &[0; 8]);
    write(machine, stack + ACCUMULATOR, &accumulator.to_le_bytes());
}

/// Run the program often enough for native code.
fn warm_up(machine: &mut Machine, addressing: Addressing, search: Search) {
    const PASSES: u32 = 1000;
    let operands = Operands {
        source: 0x1100,
        destination: 0x3100,
        count: 1,
        end: 0,
        is_down: false,
    };
    place(machine, addressing, search, operands, PASSES);
    run_to_halt(search.name, machine);
}

/// Runs the program of an addressing and a string natively and in the interpreter.
struct Comparison {
    addressing: Addressing,
    search: Search,
    /// Machines in front of the first instruction.
    program: Machine,
    native: Machine,
    direct: Machine,
}

impl Comparison {
    fn new(addressing: Addressing, search: Search) -> Self {
        let code = search.program(addressing);
        let [program, mut native, direct] = [(); 3].map(|()| addressing.machine(&code));
        warm_up(&mut native, addressing, search);
        Self {
            addressing,
            search,
            program,
            native,
            direct,
        }
    }

    /// Compare the results of two passes. Returns whether the instruction has raised
    /// an exception.
    fn run(&mut self, operands: Operands) -> bool {
        /// The run loop needs the interpreter for a few instructions at the start and
        /// at the end.
        const FEW: u64 = 8;
        let (addressing, search) = (self.addressing, self.search);
        let name = format!("{} in {}, {operands:x?}", search.name, addressing.name);
        for machine in [&mut self.native, &mut self.direct] {
            leave_kernel(machine, &self.program);
            place(machine, addressing, search, operands, 2);
        }
        let steps = self.native.cpu.run_loop_steps;
        run_to_halt(&name, &mut self.native);
        let steps = self.native.cpu.run_loop_steps - steps;
        interpret_to_halt(&name, &mut self.direct);

        let program = &self.program.cpu;
        let stack = program.sregs.ss.base + program.regs.rsp - STACK_BYTES;
        let stacks = [(0x30_0000 - 0x40, 0x40), (stack, 0x20)];
        let found = differences(&self.native, &self.direct, 0, &stacks);
        assert!(found.is_empty(), "{name}: {found:?}");

        let cpu = &self.native.cpu;
        let has_faulted = cpu.regs.rip == KERNEL + 1;
        assert!(
            has_faulted || steps < FEW || repeats_native_code(),
            "{name}: the run loop has made {steps} steps"
        );
        // Behind the last element that the test has written, a comparison can end anywhere.
        let ends_as_written = operands.completed(search) <= WRITTEN;
        if !has_faulted && ends_as_written {
            let completed = operands.completed(search);
            let left = cpu.regs.rcx & addressing.mask();
            assert_eq!(left, operands.count - completed, "{name}: elements left");
            if search.compares() && completed != 0 {
                let flags: u64 = self
                    .native
                    .memory
                    .read_obj(GuestAddress(stack + FLAGS))
                    .unwrap();
                let ends = operands.end < operands.count;
                let is_equal = ends == (search.repeat == REPNE);
                assert_eq!(flags & bits::ZF != 0, is_equal, "{name}: ZF");
            }
        }
        has_faulted
    }
}

/// Run one of `part` addressings and strings with every place, count and end. Returns
/// the number of strings that end and of those that fault.
fn compare_strings(part: usize) -> (usize, usize) {
    /// First elements of the source and the destination upwards. The elements that a run
    /// compares do not overlap.
    const UPWARDS: [(u64, u64); 8] = [
        (0x1100, 0x3100),
        (0x1013, 0x3007),
        // Through the ends of pages whose frames are not adjacent.
        (0x1F90, 0x3F88),
        (0x1FC2, 0x3FC1),
        (0x1FF8, 0x3FF0),
        (0x1230, 0x3FE3),
        // Into an absent page.
        (0x2200, 0x6F80),
        (0x6F79, 0x3200),
    ];
    const DOWNWARDS: [(u64, u64); 5] = [
        (0x1800, 0x3800),
        (0x1C13, 0x4031),
        (0x2028, 0x4C07),
        // Into an absent page.
        (0x1040, 0x3800),
        (0x3C00, 0x1031),
    ];
    const COUNTS: [u64; 12] = [0, 1, 2, 7, 8, 15, 16, 17, 33, 64, 100, 1000];
    const ENDS: [u64; 13] = [0, 1, 3, 7, 8, 14, 15, 16, 31, 32, 70, 500, u64::MAX];
    let (mut ends, mut faults) = (0, 0);
    for (first, addressing) in (0..).zip(ADDRESSINGS) {
        for (second, search) in (0..).zip(SEARCHES) {
            if search.size == 8 && !addressing.is_64_bit() || (first + second) % part != 0 {
                continue;
            }
            let mut comparison = Comparison::new(addressing, search);
            let upwards = UPWARDS.map(|place| (place, false));
            let downwards = DOWNWARDS.map(|place| (place, true));
            let places = upwards.into_iter().chain(downwards);
            let operands = places.flat_map(|((source, destination), is_down)| {
                ENDS.map(|end| Operands {
                    source,
                    destination,
                    count: 0,
                    end,
                    is_down,
                })
            });
            for (index, mut operands) in (first + second..).zip(operands) {
                // Counts that end the instruction at the element or behind it, and the
                // complete range of the register, as in the search for the end of a
                // string. Without an end, such a string has to leave its pages.
                let exact = operands.end.saturating_add(1).min(200);
                let third = if search.compares()
                    && index % 2 == 0
                    && (operands.end < 1000 || addressing.has_paging())
                {
                    addressing.mask()
                } else {
                    exact + 9
                };
                for count in [COUNTS[index % COUNTS.len()], exact, third] {
                    operands.count = count;
                    let has_faulted = comparison.run(operands);
                    faults += usize::from(has_faulted);
                    ends += usize::from(!has_faulted);
                }
            }
        }
    }
    (ends, faults)
}

#[test]
fn repeated_comparisons_end_at_the_element_of_the_interpreter() {
    let (ends, faults) = compare_strings(1);
    assert!(
        ends > 50_000 && faults > 3000,
        "{ends} ends, {faults} faults"
    );
}

/// Native code reads one element after the other if other threads run CPUs of the guest.
#[test]
fn repeated_comparisons_of_several_cpus_match_the_interpreter() {
    let _ordering = run_guest(Some(TsoPolicy::Auto), true);
    let (ends, faults) = compare_strings(3);
    assert!(
        ends > 16_000 && faults > 1000,
        "{ends} ends, {faults} faults"
    );
}

/// A block reads more bytes than it compares. Behind the memory of the machine, the host
/// has pages without access.
#[test]
fn repeated_comparisons_read_nothing_behind_the_memory() {
    let addressing = ADDRESSINGS
        .into_iter()
        .find(|addressing| !addressing.has_paging() && addressing.bits == 32)
        .unwrap();
    for search in SEARCHES {
        if search.size == 8 {
            continue;
        }
        let mut comparison = Comparison::new(addressing, search);
        let mut native = Machine::in_front_of_a_guard_page(addressing.mode);
        native.load(&search.program(addressing));
        warm_up(&mut native, addressing, search);
        comparison.native = native;
        let end_of_memory = comparison.native.memory_end() - addressing.operands();
        for elements in 1..=40 {
            let last = end_of_memory - elements * search.size;
            for (source, destination) in [(last, 0x3100), (0x1100, last)] {
                for (count, end) in [
                    (elements, u64::MAX),
                    (elements, elements / 2),
                    (addressing.mask(), elements - 1),
                ] {
                    if search.compares() || count == elements {
                        let operands = Operands {
                            source,
                            destination,
                            count,
                            end,
                            is_down: false,
                        };
                        assert!(!comparison.run(operands), "{operands:x?}");
                    }
                }
            }
        }
    }
}

/// Neither host needs the interpreter or the runtime for a string in a page.
#[test]
fn repeated_comparisons_do_not_leave_native_code() {
    if repeats_native_code() {
        return;
    }
    for addressing in ADDRESSINGS {
        for search in SEARCHES {
            if search.size == 8 && !addressing.is_64_bit() {
                continue;
            }
            let mut comparison = Comparison::new(addressing, search);
            let operands = Operands {
                source: 0x1100,
                destination: 0x3100,
                count: 200,
                end: 150,
                is_down: false,
            };
            comparison.run(operands);
            let calls = interpreter_calls(&comparison.native);
            comparison.run(operands);
            let calls = interpreter_calls(&comparison.native) - calls;
            assert!(calls < 8, "{} in {}: {calls}", search.name, addressing.name);
        }
    }
}

/// Nanoseconds of one pass in the fastest of several runs of native code.
fn fastest_pass(
    addressing: Addressing,
    search: Search,
    operands: Operands,
    [runs, passes]: [u32; 2],
) -> f64 {
    let mut machine = addressing.machine(&search.program(addressing));
    let program = addressing.machine(&search.program(addressing));
    let mut run = |passes: u32| {
        leave_kernel(&mut machine, &program);
        place(&mut machine, addressing, search, operands, passes);
        let start = std::time::Instant::now();
        run_to_halt(search.name, &mut machine);
        start.elapsed().as_nanos() as f64 / f64::from(passes)
    };
    run(2000);
    (0..runs).map(|_| run(passes)).fold(f64::INFINITY, f64::min)
}

/// Whether native code compares several elements at once. The code for it on an AArch64
/// host makes a mask of each block with `SHRN V16.8B, V16.8H, #4`, which no other part of
/// the program needs.
#[cfg(target_arch = "aarch64")]
fn compares_blocks(comparison: &mut Comparison) -> bool {
    const MAKE_MASK: u32 = 0x0F0C_8610;
    let regions = comparison.native.cpu.jit_cache.values().flatten();
    let has_mask = regions.map(|region| {
        let (base, len) = region.exec.mapping_bounds();
        // SAFETY: the mapping belongs to the region and is readable.
        let code = unsafe { std::slice::from_raw_parts(base, len) };
        code.chunks_exact(4)
            .any(|word| word == MAKE_MASK.to_le_bytes())
    });
    let has_mask: Vec<bool> = has_mask.collect();
    assert!(!has_mask.is_empty(), "the program has no region");
    has_mask.contains(&true)
}

/// Whether native code compares several elements at once. An x86-64 host leaves a string
/// whose count reaches over the end of the page to the runtime if it does not, also if
/// the string ends in front of it.
#[cfg(target_arch = "x86_64")]
fn compares_blocks(comparison: &mut Comparison) -> bool {
    use std::cell::Cell;

    use crate::cpu::jit::rax_jit_string_op;
    use rax_smir::abi::x86_64::GuestRegs;

    thread_local! {
        static CALLS: Cell<u32> = const { Cell::new(0) };
    }

    /// # Safety
    /// As for [`rax_jit_string_op`].
    unsafe extern "C" fn counted(state: *mut GuestRegs, tag: u64) -> u64 {
        CALLS.set(CALLS.get() + 1);
        // SAFETY: the caller guarantees what the function needs.
        unsafe { rax_jit_string_op(state, tag) }
    }

    let states = &mut comparison.native.cpu.jit_guest_regs_pool;
    assert!(!states.is_empty(), "native code has not run");
    for state in states {
        state.string_op_fn = counted as usize as u64;
    }
    CALLS.set(0);
    let operands = Operands {
        source: 0x1100,
        destination: 0x3100,
        count: comparison.addressing.mask(),
        end: 100,
        is_down: false,
    };
    assert!(!comparison.run(operands));
    CALLS.get() == 0
}

/// The parts of a block have no order, which other CPUs of the guest could notice.
#[test]
fn only_a_single_cpu_compares_blocks() {
    if repeats_native_code() {
        return;
    }
    for has_others in [false, true] {
        let _ordering = has_others.then(|| run_guest(Some(TsoPolicy::Auto), true));
        for addressing in ADDRESSINGS {
            for search in SEARCHES {
                if !search.compares() || search.size == 8 && !addressing.is_64_bit() {
                    continue;
                }
                // An x86-64 host needs the runtime for FS with an index of 32 bits. The
                // operand of SCAS has no FS.
                let needs_runtime = cfg!(target_arch = "x86_64")
                    && addressing.prefixes.len() == 2
                    && search.opcode == CMPS;
                let mut comparison = Comparison::new(addressing, search);
                assert_eq!(
                    compares_blocks(&mut comparison),
                    !has_others && !needs_runtime,
                    "{} in {}, other CPUs: {has_others}",
                    search.name,
                    addressing.name,
                );
            }
        }
    }
}

/// Time of one pass in the fastest of several runs.
#[test]
#[ignore = "measurement"]
fn measure_repeated_comparisons() {
    /// Nanoseconds of a run.
    const RUN: f64 = 800_000.0;
    let measure = |addressing, search, operands| {
        let time = fastest_pass(addressing, search, operands, [1, 100]);
        let passes = (RUN / time).clamp(20.0, 20_000.0) as u32;
        fastest_pass(addressing, search, operands, [15, passes])
    };
    for addressing in ADDRESSINGS {
        for search in SEARCHES {
            if ![1, 4].contains(&search.size) {
                continue;
            }
            for bytes in [0, 4, 8, 16, 32, 100, 1000] {
                let elements = bytes / search.size;
                let mut operands = Operands {
                    source: 0x1040,
                    destination: 0x3040,
                    count: elements,
                    end: u64::MAX,
                    is_down: false,
                };
                let complete = measure(addressing, search, operands);
                operands.count = u64::MAX >> (64 - addressing.bits);
                operands.end = elements;
                let ends = search
                    .compares()
                    .then(|| measure(addressing, search, operands));
                println!(
                    "[string] {} in {}, {bytes} bytes: {complete:.1} ns with this count, {:.1} ns \
                     with an unlimited one",
                    search.name,
                    addressing.name,
                    ends.unwrap_or(f64::NAN),
                );
            }
        }
    }
}
