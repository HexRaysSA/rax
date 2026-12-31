//! Regions with vector, MMX and x87 registers, with gathers and scatters, and with
//! instructions that change controls of the CPU. A chain goes on behind each of
//! them, and the next region sees the new state.

use vm_memory::{Bytes, GuestAddress};

use super::batches::repeats_native_code;
use super::census::machine::{Machine, Mode};
use super::mode_changes::chained::{check_batches, check_strides, check_whole_program};
use super::mode_changes::{
    Build, GDT, IDT, KERNEL, KERNEL_CODE, PROGRAM, assert_same, kernel_machine, restart,
    run_to_halt, write,
};
use super::*;

/// Operand of the instructions, zero before the first pass.
const BUFFER: u64 = 0x21_0000;
/// Address behind the mapped memory.
const MEMORY_END: u64 = 0x40_0000;
/// Even, so that whatever a pass inverts has its old value at the end.
const PASSES: u64 = 600;
/// No pass of a program has more instructions.
const PASS: u64 = 24;

const PAGE_FAULT: u64 = 14;
const X87_FAULT: u64 = 16;
const HANDLERS: u64 = KERNEL + 0x100;

/// A loop with a function call. The regions of a pass begin at its start, in the
/// function and behind the call.
#[derive(Clone, Copy)]
struct Program {
    name: &'static str,
    /// In front of the loop.
    prologue: &'static [u8],
    /// In the loop, in front of the call.
    before: &'static [u8],
    /// In the loop, behind the call.
    behind: &'static [u8],
    prepare: fn(&mut Machine),
    /// Whether the instructions are also those of a 32-bit program.
    is_narrow: bool,
}

const fn program(name: &'static str, before: &'static [u8], behind: &'static [u8]) -> Program {
    Program {
        name,
        prologue: &[],
        before,
        behind,
        prepare: |_| {},
        is_narrow: true,
    }
}

impl Program {
    const fn starts_with(mut self, prologue: &'static [u8]) -> Self {
        self.prologue = prologue;
        self
    }

    const fn prepared_by(mut self, prepare: fn(&mut Machine)) -> Self {
        self.prepare = prepare;
        self
    }

    const fn only_in_64_bit_code(mut self) -> Self {
        self.is_narrow = false;
        self
    }

    fn code(&self) -> Vec<u8> {
        let mut code = self.prologue.to_vec();
        let start = code.len();
        code.extend_from_slice(&[0x83, 0xC6, 1]); // ADD ESI, 1
        code.extend_from_slice(self.before);
        code.push(0xE8); // CALL
        let next = PROGRAM + code.len() as u64 + 4;
        code.extend_from_slice(&((KERNEL - next) as u32).to_le_bytes());
        code.extend_from_slice(self.behind);
        code.extend_from_slice(&[0xFF, 0xCF, 0x75]); // DEC EDI; JNZ
        let distance = start as i64 - (code.len() as i64 + 1);
        code.push(i8::try_from(distance).unwrap() as u8);
        code.push(0xF4); // HLT
        code
    }

    fn machine(&self, mode: Mode) -> Machine {
        let mut machine = match mode {
            Mode::Long => kernel_machine(),
            _ => Machine::new(mode),
        };
        write(&machine, PROGRAM, &self.code());
        write(&machine, KERNEL, &[0x83, 0xC6, 100, 0xC3]); // ADD ESI, 100; RET
        let regs = &mut machine.cpu.regs;
        (regs.rip, regs.rbx) = (PROGRAM, BUFFER);
        (regs.rsi, regs.rdi) = (0, PASSES);
        (self.prepare)(&mut machine);
        machine
    }

    /// The program in the modes that have it, with their names.
    fn builds(self) -> Vec<(String, Build)> {
        let modes: &[Mode] = if self.is_narrow {
            &[Mode::Long, Mode::Protected32]
        } else {
            &[Mode::Long]
        };
        let build = |&mode: &Mode| -> (String, Build) {
            let name = format!("{} in {}", self.name, mode.name());
            (name, Box::new(move || self.machine(mode)))
        };
        modes.iter().map(build).collect()
    }
}

/// Let an exception of 64-bit code run `handler`.
fn handle(machine: &Machine, vector: u64, handler: &[u8]) {
    let address = HANDLERS + 0x40 * vector;
    let gate = address & 0xFFFF
        | u64::from(KERNEL_CODE) << 16
        | 0x8E << 40
        | (address >> 16 & 0xFFFF) << 48;
    let entry = IDT + 16 * vector;
    write(machine, entry, &gate.to_le_bytes());
    write(machine, entry + 8, &(address >> 32).to_le_bytes());
    write(machine, address, handler);
}

fn allow_control(machine: &mut Machine, bit: u32) {
    machine.cpu.sregs.cr4 |= 1 << bit;
}

fn write_table_pointers(machine: &mut Machine) {
    for (offset, base, limit) in [(0, GDT, 0x37u16), (16, IDT, 0xFFF)] {
        write(machine, BUFFER + offset, &limit.to_le_bytes());
        write(machine, BUFFER + offset + 2, &base.to_le_bytes());
    }
}

/// An available 64-bit TSS at selector 38h.
fn write_task_descriptor(machine: &mut Machine) {
    write(machine, GDT + 0x38, &0x0000_8900_7000_0067u64.to_le_bytes());
    write(machine, GDT + 0x40, &0u64.to_le_bytes());
    machine.cpu.sregs.gdt.limit = 0x47;
}

const PROGRAMS: [Program; 34] = [
    // PADDD MM0, MM1; behind the call, PADDD MM1, MM2
    program("MMX", &[0x0F, 0xFE, 0xC1], &[0x0F, 0xFE, 0xCA]),
    // FLD1; behind the call, FADDP
    program("x87", &[0xD9, 0xE8], &[0xDE, 0xC1]).starts_with(&[0xDB, 0xE3, 0xD9, 0xEE]),
    // PADDD MM0, MM1; behind the call, EMMS; FLD1; FSTP ST0
    program(
        "MMX and x87",
        &[0x0F, 0xFE, 0xC1],
        &[0x0F, 0x77, 0xD9, 0xE8, 0xDD, 0xD8],
    )
    .starts_with(&[0xDB, 0xE3]),
    // PADDD XMM0, XMM1; behind the call, PADDD XMM1, XMM2
    program("SSE", &[0x66, 0x0F, 0xFE, 0xC1], &[0x66, 0x0F, 0xFE, 0xCA]),
    // VPCMPEQD YMM2, YMM2, YMM2; VPGATHERDD YMM0, [RBX + YMM1 * 4], YMM2;
    // behind the call, VPADDD YMM3, YMM3, YMM0
    program(
        "AVX2 gather",
        &[0xC5, 0xED, 0x76, 0xD2, 0xC4, 0xE2, 0x6D, 0x90, 0x04, 0x8B],
        &[0xC5, 0xE5, 0xFE, 0xD8],
    ),
    // KXNORW K1, K1, K1; VPGATHERDD ZMM0 {K1}, [RBX + ZMM1 * 4]; behind the
    // call, VPADDD ZMM3, ZMM3, ZMM0
    program(
        "AVX-512 gather",
        &[
            0xC5, 0xF4, 0x46, 0xC9, 0x62, 0xF2, 0x7D, 0x49, 0x90, 0x04, 0x8B,
        ],
        &[0x62, 0xF1, 0x65, 0x48, 0xFE, 0xD8],
    ),
    // KXNORW K1, K1, K1; VPSCATTERDD [RBX + ZMM1 * 4] {K1}, ZMM3; behind the
    // call, VPADDD ZMM3, ZMM3, [RBX]
    program(
        "AVX-512 scatter",
        &[
            0xC5, 0xF4, 0x46, 0xC9, 0x62, 0xF2, 0x7D, 0x49, 0xA0, 0x1C, 0x8B,
        ],
        &[0x62, 0xF1, 0x65, 0x48, 0xFE, 0x1B],
    ),
    // XOR ECX, ECX; XGETBV; behind the call, ADD EBP, EAX
    program("XGETBV", &[0x31, 0xC9, 0x0F, 0x01, 0xD0], &[0x01, 0xC5]),
    // MOV EAX, 7; XOR EDX, EDX; XSAVE [RBX]; behind the call, PADDD XMM0, XMM1;
    // MOV EAX, 7; XOR EDX, EDX; XRSTOR [RBX]
    program(
        "XSAVE and XRSTOR",
        &[0xB8, 7, 0, 0, 0, 0x31, 0xD2, 0x0F, 0xAE, 0x23],
        &[
            0x66, 0x0F, 0xFE, 0xC1, 0xB8, 7, 0, 0, 0, 0x31, 0xD2, 0x0F, 0xAE, 0x2B,
        ],
    ),
    // The same with XSAVES and XRSTORS, and with PADDD MM0, MM1
    program(
        "XSAVES and XRSTORS",
        &[0xB8, 7, 0, 0, 0, 0x31, 0xD2, 0x0F, 0xC7, 0x2B],
        &[
            0x0F, 0xFE, 0xC1, 0xB8, 7, 0, 0, 0, 0x31, 0xD2, 0x0F, 0xC7, 0x1B,
        ],
    ),
    // FXSAVE [RBX]; behind the call, FXRSTOR [RBX]
    program(
        "FXSAVE and FXRSTOR",
        &[0x0F, 0xAE, 0x03],
        &[0x0F, 0xAE, 0x0B],
    ),
    // XOR ECX, ECX; XGETBV; XOR EAX, 200h; XSETBV: PKRU on and off
    program(
        "XSETBV",
        &[
            0x31, 0xC9, 0x0F, 0x01, 0xD0, 0x35, 0, 2, 0, 0, 0x0F, 0x01, 0xD1,
        ],
        &[],
    )
    // A 32-bit CPU has no APX.
    .prepared_by(|machine| machine.cpu.xcr0 = 0x2E7),
    // The same with 80000h, which is APX; behind the call, ADD R16, RSI
    program(
        "XSETBV of APX",
        &[
            0x31, 0xC9, 0x0F, 0x01, 0xD0, 0x35, 0, 0, 8, 0, 0x0F, 0x01, 0xD1,
        ],
        &[0xD5, 0x18, 0x01, 0xF0],
    )
    .only_in_64_bit_code(),
    // MOV RAX, CR0; XOR EAX, 8; MOV CR0, RAX: TS on and off; behind the call,
    // CLTS; PADDD XMM0, XMM1
    program(
        "MOV CR0 and CLTS",
        &[0x0F, 0x20, 0xC0, 0x83, 0xF0, 8, 0x0F, 0x22, 0xC0],
        &[0x0F, 0x06, 0x66, 0x0F, 0xFE, 0xC1],
    ),
    // MOV RAX, CR3; MOV CR3, RAX
    program(
        "MOV CR3",
        &[0x0F, 0x20, 0xD8, 0x0F, 0x22, 0xD8],
        &[0x89, 0x33],
    ),
    // MOV RAX, CR3; MOV RCX, 1 << 63; OR RAX, RCX; MOV CR3, RAX: no flush
    program(
        "MOV CR3 with PCIDs",
        &[
            0x0F, 0x20, 0xD8, 0x48, 0xB9, 0, 0, 0, 0, 0, 0, 0, 0x80, 0x48, 0x09, 0xC8, 0x0F, 0x22,
            0xD8,
        ],
        &[0x89, 0x33],
    )
    .prepared_by(|machine| allow_control(machine, 17))
    .only_in_64_bit_code(),
    // MOV RAX, CR4; XOR EAX, 80h; MOV CR4, RAX: global pages on and off
    program(
        "MOV CR4",
        &[0x0F, 0x20, 0xE0, 0x35, 0x80, 0, 0, 0, 0x0F, 0x22, 0xE0],
        &[0x89, 0x33],
    ),
    // MOV RAX, CR8; XOR EAX, 1; MOV CR8, RAX
    program(
        "MOV CR8",
        &[
            0x44, 0x0F, 0x20, 0xC0, 0x83, 0xF0, 1, 0x44, 0x0F, 0x22, 0xC0,
        ],
        &[0x44, 0x0F, 0x20, 0xC0],
    )
    .only_in_64_bit_code(),
    // MOV EAX, 0Bh; LMSW AX; behind the call, CLTS
    program(
        "LMSW",
        &[0xB8, 0x0B, 0, 0, 0, 0x0F, 0x01, 0xF0],
        &[0x0F, 0x06],
    ),
    // MOV RAX, DR0; XOR EAX, 1; MOV DR0, RAX
    program(
        "MOV DR",
        &[0x0F, 0x21, 0xC0, 0x83, 0xF0, 1, 0x0F, 0x23, 0xC0],
        &[],
    ),
    // MOV ECX, C0000082h; RDMSR; XOR EAX, 1000h; WRMSR
    program(
        "WRMSR of LSTAR",
        &[
            0xB9, 0x82, 0, 0, 0xC0, 0x0F, 0x32, 0x35, 0, 0x10, 0, 0, 0x0F, 0x30,
        ],
        &[0x0F, 0x32],
    ),
    // The same with C0000080h and SCE of EFER
    program(
        "WRMSR of EFER",
        &[
            0xB9, 0x80, 0, 0, 0xC0, 0x0F, 0x32, 0x83, 0xF0, 1, 0x0F, 0x30,
        ],
        &[0x0F, 0x32],
    ),
    // The same with C0000100h, the base of FS; behind the call,
    // MOV EBP, FS:[RBX]
    program(
        "WRMSR of the base of FS",
        &[
            0xB9, 0, 1, 0, 0xC0, 0x0F, 0x32, 0x83, 0xF0, 0x10, 0x0F, 0x30,
        ],
        &[0x64, 0x8B, 0x2B],
    )
    .prepared_by(|machine| write(machine, BUFFER, &[1; 0x20]))
    .only_in_64_bit_code(),
    // XOR ECX, ECX; RDPKRU; XOR EAX, 0Ch; WRPKRU
    program(
        "WRPKRU",
        &[
            0x31, 0xC9, 0x0F, 0x01, 0xEE, 0x83, 0xF0, 0x0C, 0x0F, 0x01, 0xEF,
        ],
        &[0x0F, 0x01, 0xEE],
    )
    .prepared_by(|machine| allow_control(machine, 22))
    .only_in_64_bit_code(),
    // INVLPG [RBX]; behind the call, MOV [RBX], ESI
    program("INVLPG", &[0x0F, 0x01, 0x3B], &[0x89, 0x33]),
    // MOV EAX, 2; INVPCID RAX, [RBX]; behind the call, MOV [RBX + 40h], ESI
    program(
        "INVPCID",
        &[0xB8, 2, 0, 0, 0, 0x66, 0x0F, 0x38, 0x82, 0x03],
        &[0x89, 0x73, 0x40],
    )
    .only_in_64_bit_code(),
    // LGDT [RBX]; LIDT [RBX + 16]
    program(
        "LGDT and LIDT",
        &[0x0F, 0x01, 0x13, 0x0F, 0x01, 0x5B, 16],
        &[],
    )
    .prepared_by(write_table_pointers),
    // XOR EAX, EAX; LLDT AX
    program("LLDT", &[0x31, 0xC0, 0x0F, 0x00, 0xD0], &[]),
    // AND BYTE [503Dh], ~2: not busy; MOV EAX, 38h; LTR AX
    program(
        "LTR",
        &[
            0x80, 0x24, 0x25, 0x3D, 0x50, 0, 0, 0xFD, 0xB8, 0x38, 0, 0, 0, 0x0F, 0x00, 0xD8,
        ],
        &[],
    )
    .prepared_by(write_task_descriptor)
    .only_in_64_bit_code(),
    // XOR EAX, EAX; CPUID; ADD EBP, EDX
    program("CPUID", &[0x31, 0xC0, 0x0F, 0xA2, 0x01, 0xD5], &[]),
    // WBINVD; INVD
    program("WBINVD and INVD", &[0x0F, 0x09, 0x0F, 0x08], &[]),
    // SWAPGS; behind the call, RDGSBASE RBP
    program(
        "SWAPGS",
        &[0x0F, 0x01, 0xF8],
        &[0xF3, 0x48, 0x0F, 0xAE, 0xCD],
    )
    .only_in_64_bit_code(),
    // STAC; behind the call, CLAC
    program("STAC and CLAC", &[0x0F, 0x01, 0xCB], &[0x0F, 0x01, 0xCA])
        .prepared_by(|machine| allow_control(machine, 21)),
    // CLI; behind the call, STI; NOP
    program("CLI and STI", &[0xFA], &[0xFB, 0x90]),
];

#[test]
fn a_chain_goes_on_behind_every_instruction() {
    for (name, build) in PROGRAMS.into_iter().flat_map(Program::builds) {
        check_whole_program(&name, &build);
    }
}

#[test]
fn a_chain_ends_at_every_instruction() {
    for (name, build) in PROGRAMS.into_iter().flat_map(Program::builds) {
        check_strides(&name, &build, PASS);
    }
}

#[test]
fn batches_have_their_exact_length() {
    for (name, build) in PROGRAMS.into_iter().flat_map(Program::builds) {
        check_batches(&name, &build);
    }
}

/// Return behind the instruction of six bytes that has faulted.
const SKIP: [u8; 11] = [
    0x48, 0x83, 0xC4, 8, // ADD RSP, 8
    0x48, 0x83, 0x04, 0x24, 6, // ADD QWORD [RSP], 6
    0x48, 0xCF, // IRETQ
];

/// A gather completes the elements in front of the one that faults, and the
/// handler finds them in the registers. MMX and x87 instructions check for an
/// exception of an earlier x87 instruction.
const FAULTING: [Program; 3] = [
    // Four elements are behind the end of the page.
    program(
        "a gather that faults",
        &[0xC5, 0xED, 0x76, 0xD2, 0xC4, 0xE2, 0x6D, 0x90, 0x04, 0x8B],
        &[0xC5, 0xE5, 0xFE, 0xD8],
    )
    .prepared_by(|machine| {
        machine.cpu.regs.rbx = MEMORY_END - 16;
        handle(machine, PAGE_FAULT, &SKIP);
    })
    .only_in_64_bit_code(),
    // FNINIT; FLDCW [RBX]; FLD1; FLDZ; FDIVP; behind the call, PADDD MM0, MM1
    program(
        "a pending exception and MMX",
        &[0xDB, 0xE3, 0xD9, 0x2B, 0xD9, 0xE8, 0xD9, 0xEE, 0xDE, 0xF9],
        &[0x0F, 0xFE, 0xC1],
    )
    .prepared_by(|machine| {
        write(machine, BUFFER, &0x037Bu16.to_le_bytes());
        // FNCLEX; IRETQ
        handle(machine, X87_FAULT, &[0xDB, 0xE2, 0x48, 0xCF]);
    })
    .only_in_64_bit_code(),
    // The same with FLD1
    program(
        "a pending exception and x87",
        &[0xDB, 0xE3, 0xD9, 0x2B, 0xD9, 0xE8, 0xD9, 0xEE, 0xDE, 0xF9],
        &[0xD9, 0xE8],
    )
    .prepared_by(|machine| {
        write(machine, BUFFER, &0x037Bu16.to_le_bytes());
        handle(machine, X87_FAULT, &[0xDB, 0xE2, 0x48, 0xCF]);
    })
    .only_in_64_bit_code(),
];

#[test]
fn faults_of_extended_instructions_stay_in_native_code() {
    /// Instructions of the run loop at the start and at the end.
    const FEW: u64 = 8;
    for program in FAULTING {
        let name = program.name;
        let build = move || program.machine(Mode::Long);
        let (mut machine, mut direct) = (build(), build());
        run_to_halt(name, &mut machine);
        while !direct.cpu.halted {
            direct.cpu.step_with_faults().unwrap();
        }
        direct.cpu.materialize_flags();
        assert_eq!(machine.cpu.regs.rsi, PASSES * 101, "{name}");
        assert_eq!(machine.cpu.insn_count, direct.cpu.insn_count, "{name}");
        assert_same(name, &machine, &direct);

        restart(&mut machine, &build);
        let steps = machine.cpu.run_loop_steps;
        run_to_halt(name, &mut machine);
        let steps = machine.cpu.run_loop_steps - steps;
        assert!(steps < FEW || repeats_native_code(), "{name}: {steps}");
    }
}

/// The memory of the last scatter and of the last XSAVE is that of the
/// interpreter.
#[test]
fn stores_of_chained_instructions_reach_the_memory() {
    for (name, build) in PROGRAMS.into_iter().flat_map(Program::builds) {
        let (mut machine, mut direct) = (build(), build());
        run_to_halt(&name, &mut machine);
        while !direct.cpu.halted {
            direct.cpu.step().unwrap();
        }
        let [native, interpreted] = [&machine, &direct].map(|machine| {
            let mut bytes = vec![0; 0x1000];
            let memory = &machine.memory;
            memory.read_slice(&mut bytes, GuestAddress(BUFFER)).unwrap();
            bytes
        });
        assert_eq!(native, interpreted, "{name}");
    }
}

/// Time of one pass in the fastest of several runs.
#[test]
#[ignore = "measurement"]
fn measure_chained_instructions() {
    const RUNS: usize = 20;
    const COUNT: u64 = 50_000;
    for (name, build) in PROGRAMS.into_iter().flat_map(Program::builds) {
        let mut machine = build();
        run_to_halt(&name, &mut machine);
        let times = (0..RUNS).map(|_| {
            restart(&mut machine, &build);
            machine.cpu.regs.rdi = COUNT;
            let start = std::time::Instant::now();
            run_to_halt(&name, &mut machine);
            start.elapsed().as_nanos() / u128::from(COUNT)
        });
        let nanoseconds = times.min().unwrap();
        println!("[chained] {name}: {nanoseconds} ns per pass");
    }
}
