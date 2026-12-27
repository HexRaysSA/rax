//! A program in virtual-8086 mode under a monitor in protected mode, with native
//! code and in the interpreter.

use rax_contracts::{VCpu, VcpuExit};
use vm_memory::{Bytes, GuestAddress};

use super::census::differential::differences;
use super::census::machine::{Machine, Mode};
use crate::execute::system::x86_real_mode_segment;
use crate::flags::bits::{IOPL_MASK, VM};

const CR4_VME: u64 = 1 << 0;

pub(super) const GDT: u64 = 0x2_0000;
pub(super) const IDT: u64 = 0x2_1000;
pub(super) const HANDLERS: u64 = 0x2_2000;
pub(super) const HANDLER_SIZE: u64 = 0x10;
pub(super) const MONITOR_STACK: u32 = 0x3_0000;
const MONITOR_CODE: u16 = 0x08;
pub(super) const MONITOR_DATA: u16 = 0x10;

/// Segments of the program.
const CODE: u16 = 0x4000;
const STACK: u16 = 0x5000;
/// Lowest value of DS, which the program changes in every pass.
const DATA: u16 = 0x6000;
/// Offsets of a function and of an 8086 interrupt handler.
const FUNCTION: u16 = 0x200;
const HANDLER_8086: u16 = 0x210;

const UNDEFINED: usize = 6;
const GENERAL_PROTECTION: usize = 13;
pub(super) const PAGE_FAULT: usize = 14;
/// Counter of the monitor for the page faults of the program.
pub(super) const PAGE_FAULTS: u64 = 0x2_F800;
/// Software interrupts through the IDT, and through the vector table with VME.
const MONITOR_INTERRUPT: usize = 0x30;
const PROGRAM_INTERRUPT: usize = 0x31;
const VECTORS: usize = 0x32;

const PASSES: u64 = 3000;

/// The program without its last branch. The instructions that depend on IOPL
/// have three bytes, so that the monitor can skip them.
const BODY: &[&[u8]] = &[
    &[0x89, 0xE5],                         // MOV BP, SP
    &[0x89, 0xC8],                         // MOV AX, CX
    &[0x25, 0xFF, 0x07],                   // AND AX, 7FFh
    &[0x05, 0x00, (DATA >> 8) as u8],      // ADD AX, DATA
    &[0x8E, 0xD8],                         // MOV DS, AX
    &[0x01, 0x0E, 0x10, 0x00],             // ADD [10h], CX
    &[0x1E, 0x07],                         // PUSH DS; POP ES
    &[0x26, 0x03, 0x1E, 0x10, 0x00],       // ADD BX, ES:[10h]
    &[0x66, 0x1E, 0x66, 0x0F, 0xA1],       // PUSH DS; POP FS with 32 bits
    &[0x64, 0x13, 0x1E, 0x12, 0x00],       // ADC BX, FS:[12h]
    &[0xC7, 0x06, 0x22, 0x00, 0x00, 0x61], // MOV WORD [22h], 6100h
    &[0xC4, 0x06, 0x20, 0x00],             // LES AX, [20h]
    &[0x26, 0x01, 0x07],                   // ADD ES:[BX], AX
    &[0x0F, 0xB5, 0x06, 0x20, 0x00],       // LGS AX, [20h]
    &[0x65, 0x11, 0x0E, 0x30, 0x00],       // ADC GS:[30h], CX
    &[0x16, 0x17],                         // PUSH SS; POP SS
    &[0x3E, 0x3E, 0xFA],                   // CLI
    &[0x3E, 0x3E, 0x9C],                   // PUSHF
    &[0x3E, 0x3E, 0xFB],                   // STI
    &[0x3E, 0x3E, 0x9D],                   // POPF
    &[0x3E, 0xCD, MONITOR_INTERRUPT as u8],
    &[0x3E, 0xCD, PROGRAM_INTERRUPT as u8],
    &[
        0x9A,
        FUNCTION as u8,
        (FUNCTION >> 8) as u8,
        0x00,
        (CODE >> 8) as u8,
    ],
    &[0x8C, 0xD0, 0x8E, 0xD0], // MOV AX, SS; MOV SS, AX
    &[0x89, 0xEC],             // MOV SP, BP
    &[0x49],                   // DEC CX
];

/// A gate for a 32-bit interrupt handler that a program at level 3 can call.
pub(super) fn interrupt_gate(offset: u64) -> u64 {
    offset & 0xFFFF | u64::from(MONITOR_CODE) << 16 | 0xEE << 40 | (offset >> 16) << 48
}

fn machine(iopl: u64, extensions: bool) -> Machine {
    machine_with(BODY, iopl, extensions)
}

/// A machine whose program runs `body`, which ends with a decrement of CX.
fn machine_with(body: &[&[u8]], iopl: u64, extensions: bool) -> Machine {
    let mut machine = Machine::new(Mode::Virtual8086);
    let write = |address: u64, bytes: &[u8]| {
        machine
            .memory
            .write_slice(bytes, GuestAddress(address))
            .unwrap();
    };

    let descriptors = [0_u64, 0x00CF_9B00_0000_FFFF, 0x00CF_9300_0000_FFFF];
    write(GDT, descriptors.map(u64::to_le_bytes).as_flattened());
    for vector in 0..VECTORS {
        let handler = HANDLERS + vector as u64 * HANDLER_SIZE;
        let gate = interrupt_gate(handler).to_le_bytes();
        write(IDT + 8 * vector as u64, &gate);
        let code: &[u8] = match vector {
            // ADD ESP, 4; ADD DWORD [ESP], 3; INC EDI; IRETD.
            GENERAL_PROTECTION => &[0x83, 0xC4, 0x04, 0x83, 0x04, 0x24, 0x03, 0x47, 0xCF],
            // INC ESI; IRETD.
            MONITOR_INTERRUPT | PROGRAM_INTERRUPT => &[0x46, 0xCF],
            // ADD ESP, 4; ADD DWORD [ESP], 5; INC DWORD SS:[PAGE_FAULTS]; IRETD.
            PAGE_FAULT => &[
                0x83, 0xC4, 0x04, 0x83, 0x04, 0x24, 0x05, 0x36, 0xFF, 0x05, 0x00, 0xF8, 0x02, 0x00,
                0xCF,
            ],
            // HLT.
            _ => &[0xF4],
        };
        write(handler, code);
    }
    // The program has its own handler for one interrupt.
    let vector = u32::from(HANDLER_8086) | u32::from(CODE) << 16;
    write(4 * PROGRAM_INTERRUPT as u64, &vector.to_le_bytes());

    let mut code = body.concat();
    let next = code.len() + 4;
    code.extend([0x0F, 0x85]); // JNZ to the start
    code.extend((-(next as i16)).to_le_bytes());
    code.extend([0x0F, 0x0B]); // UD2
    let base = u64::from(CODE) << 4;
    write(base, &code);
    // INC DX; RETF. And INC DX; IRET.
    write(base + u64::from(FUNCTION), &[0x42, 0xCB]);
    write(base + u64::from(HANDLER_8086), &[0x42, 0xCF]);

    let tss = machine.cpu.sregs.tr.base;
    let ports = 0x88_u16;
    let redirection = tss + u64::from(ports) - 32;
    write(tss + 4, &MONITOR_STACK.to_le_bytes());
    write(tss + 8, &MONITOR_DATA.to_le_bytes());
    write(tss + 0x66, &ports.to_le_bytes());
    let bit = 1_u8 << (MONITOR_INTERRUPT & 7);
    write(redirection + MONITOR_INTERRUPT as u64 / 8, &[bit]);

    machine.reset_cpu();
    let cpu = &mut machine.cpu;
    cpu.sregs.gdt.base = GDT;
    cpu.sregs.gdt.limit = 31;
    // The task register needs a selector, but nothing reads its descriptor.
    cpu.sregs.tr.selector = 0x18;
    cpu.sregs.idt.base = IDT;
    cpu.sregs.idt.limit = 8 * VECTORS as u16 - 1;
    if extensions {
        cpu.sregs.cr4 |= CR4_VME;
    }
    let segment = |selector| x86_real_mode_segment(selector, true);
    cpu.sregs.cs = segment(CODE);
    cpu.sregs.ss = segment(STACK);
    cpu.sregs.ds = segment(DATA);
    cpu.regs.rip = 0;
    cpu.regs.rsp = 0x1000;
    cpu.regs.rcx = PASSES;
    for register in [3, 6, 7] {
        cpu.set_reg(register, 0, 4);
    }
    cpu.regs.rflags = cpu.regs.rflags & !IOPL_MASK | iopl << 12;
    machine
}

/// Run the program of `machine` in native code and in the interpreter, compare the
/// machines and return the second one.
pub(super) fn run_to_the_end(machine: impl Fn() -> Machine, context: &str) -> Machine {
    let mut native = machine();
    let mut direct = machine();
    while !native.cpu.halted {
        let exit = native.cpu.run().unwrap();
        assert!(matches!(exit, VcpuExit::Hlt), "{context}: {exit:?}");
    }
    assert!(
        native.cpu.jit_cache.values().any(Option::is_some),
        "{context}: no native code"
    );
    while !direct.cpu.halted {
        direct.cpu.step_with_faults().unwrap();
    }

    // UD2 has stopped the program.
    let stop = HANDLERS + UNDEFINED as u64 * HANDLER_SIZE + 1;
    assert_eq!(direct.cpu.regs.rip, stop, "{context}");
    assert_eq!(direct.cpu.regs.rcx & 0xFFFF, 0, "{context}");
    assert_eq!(direct.cpu.regs.rflags & VM, 0, "{context}");

    let memory = [(0, 0x40_0000)];
    let found = differences(&native, &direct, 0, &memory);
    assert!(found.is_empty(), "{context}: {found:#?}");
    assert_eq!(native.cpu.sregs, direct.cpu.sregs, "{context}");
    direct
}

/// Turn on paging. The program owns its segments, and all other pages belong to
/// the supervisor.
pub(super) fn protect_the_monitor(machine: &mut Machine) {
    const CR0_PG: u64 = 1 << 31;
    const DIRECTORY: u64 = 0x10_0000;
    const TABLE: u64 = 0x10_1000;
    /// Present, writable, accessed and dirty.
    const SUPERVISOR: u32 = 0x63;
    const USER: u32 = 0x67;
    const PROGRAM: std::ops::Range<u32> = 0x40..0x80;

    let write = |address: u64, entry: u32| {
        let address = GuestAddress(address);
        machine.memory.write_obj(entry, address).unwrap();
    };
    write(DIRECTORY, TABLE as u32 | USER);
    for page in 0..0x400 {
        let rights = if PROGRAM.contains(&page) {
            USER
        } else {
            SUPERVISOR
        };
        write(TABLE + 4 * u64::from(page), page << 12 | rights);
    }
    machine.cpu.sregs.cr0 |= CR0_PG;
    machine.cpu.sregs.cr3 = DIRECTORY;
    machine.cpu.mmu.flush_tlb_after_control_write(3, DIRECTORY);
}

/// The monitor uses its stack in every pass, and then the program stores to the
/// same page. Native code must not use the translation of the monitor for it.
#[test]
fn the_program_cannot_write_to_the_pages_of_the_monitor() {
    const STORE: &[&[u8]] = &[
        &[0xB8, 0x00, 0x2F],             // MOV AX, 2F00h
        &[0x8E, 0xE8],                   // MOV GS, AX
        &[0x65, 0x89, 0x0E, 0x00, 0x04], // MOV GS:[400h], CX
        &[0x49],                         // DEC CX
    ];
    let body = [&BODY[..BODY.len() - 1], STORE].concat();
    for (iopl, extensions) in [(0, false), (0, true), (3, false), (3, true)] {
        let context = format!("IOPL {iopl}, VME {extensions}");
        let machine = || {
            let mut machine = machine_with(&body, iopl, extensions);
            protect_the_monitor(&mut machine);
            machine
        };
        let machine = run_to_the_end(machine, &context);

        let read = |address| -> u32 { machine.memory.read_obj(GuestAddress(address)).unwrap() };
        assert_eq!(read(PAGE_FAULTS), PASSES as u32, "{context}");
        assert_eq!(read(0x2_F400), 0, "{context}");
        // The error code of the last page fault: a write at CPL 3 to a present page.
        assert_eq!(read(u64::from(MONITOR_STACK) - 40), 7, "{context}");
        assert_eq!(machine.cpu.sregs.cr2, 0x2_F400, "{context}");
    }
}

/// Every IOPL and VME decide which instructions the program can execute and
/// which ones the monitor receives.
#[test]
fn native_code_and_the_interpreter_agree_under_a_monitor() {
    for extensions in [false, true] {
        for iopl in 0..4 {
            let context = format!("IOPL {iopl}, VME {extensions}");
            let direct = run_to_the_end(|| machine(iopl, extensions), &context);
            let interrupts = direct.cpu.regs.rsi;
            let refused = direct.cpu.regs.rdi;
            let expected = match (iopl, extensions) {
                (3, false) => (2 * PASSES, 0),
                (3, true) => (PASSES, 0),
                // CLI, PUSHF, STI, POPF and both interrupts.
                (_, false) => (0, 6 * PASSES),
                // Only the interrupt whose redirection bit is set.
                (_, true) => (0, PASSES),
            };
            assert_eq!((interrupts, refused), expected, "{context}");
        }
    }
}
