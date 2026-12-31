//! Kernel code with CR4.SMAP that reaches a user page only while RFLAGS.AC is set
//! (Intel SDM Vol. 3A, "Determination of Access Rights").
//!
//! IRET, POPF, SYSCALL and SYSRET change AC as well as STAC and CLAC, and lead to
//! other regions. The access behind each of them has to see the new flag, also if
//! an access before it has found the same page.

use rax_contracts::VcpuExit;
use vm_memory::{Bytes, GuestAddress};

use super::batches::repeats_native_code;
use super::census::differential::differences;
use super::census::machine::{Machine, Mode};
use crate::flags::bits::AC;

const CR4_SMAP: u64 = 1 << 21;
const PAGE_DIRECTORY: u64 = 0x3000;
/// Present, writable, large and without the user bit.
const SUPERVISOR_PAGE: u64 = 0x83;

const GDT: u64 = 0x5000;
const IDT: u64 = 0x6000;
const STACK: u64 = 0x9000;
const FAULTS: u64 = 0xA000;
const HANDLERS: u64 = 0xB000;
const SYSTEM_CALL: u64 = 0xB100;
const KERNEL: u64 = 0x10_0000;
/// The operand and the user code are in the only user page.
const DATA: u64 = 0x20_0000;
const USER: u64 = 0x20_1000;

const CODE_SELECTOR: u8 = 0x10;
const DATA_SELECTOR: u8 = 0x18;
const PAGE_FAULT: u8 = 14;
/// Software interrupts whose handlers clear and set AC in the frame.
const CLEAR: u8 = 0x60;
const SET: u8 = 0x61;

/// Instructions between two accesses, and whether they leave AC set.
type Change = (&'static str, bool, Vec<u8>);

/// `code` with `value` at its end.
fn with(code: &[u8], value: u32) -> Vec<u8> {
    [code, &value.to_le_bytes()].concat()
}

fn changes() -> Vec<Change> {
    let image = |is_set: bool| 0x2 | if is_set { AC as u32 } else { 0 };
    // IRETQ to the next instruction: MOV RAX, RSP; PUSH SS; PUSH RAX; PUSH image;
    // PUSH CS; LEA RCX, [RIP + 3]; PUSH RCX; IRETQ
    let interrupt_return = |is_set| {
        let mut code = with(
            &[0x48, 0x89, 0xE0, 0x6A, DATA_SELECTOR, 0x50, 0x68],
            image(is_set),
        );
        code.extend([0x6A, CODE_SELECTOR, 0x48, 0x8D, 0x0D, 3, 0, 0, 0, 0x51]);
        code.extend([0x48, 0xCF]);
        code
    };
    // PUSH image; POPFQ
    let pop_flags = |is_set| [with(&[0x68], image(is_set)), vec![0x9D]].concat();
    // LEA R9, [RIP + 2]; SYSCALL, whose handler jumps to R9 with AC clear
    let system_call = vec![0x4C, 0x8D, 0x0D, 2, 0, 0, 0, 0x0F, 0x05];
    // LEA R9, [RIP + 14]; MOV ECX, USER; MOV R11D, image; SYSRETQ
    let user_call = |is_set| {
        let mut code = vec![0x4C, 0x8D, 0x0D, 14, 0, 0, 0];
        code.extend(with(&[0xB9], USER as u32));
        code.extend(with(&[0x41, 0xBB], image(is_set)));
        code.extend([0x48, 0x0F, 0x07]);
        code
    };
    // MOV EAX, CS; XOR EAX, 30h; PUSH RAX; LEA RCX, [RIP + 6]; PUSH RCX; CLAC;
    // RETFQ. This changes between the two code segments.
    let far_return = vec![
        0x8C, 0xC8, 0x83, 0xF0, 0x30, 0x50, 0x48, 0x8D, 0x0D, 6, 0, 0, 0, 0x51, 0x0F, 0x01, 0xCA,
        0x48, 0xCB,
    ];
    vec![
        ("STAC", true, vec![0x0F, 0x01, 0xCB]),
        ("IRETQ clears", false, interrupt_return(false)),
        ("POPFQ clears", false, pop_flags(false)),
        ("SYSCALL", false, system_call),
        ("INT clears", false, vec![0xCD, CLEAR]),
        ("user code with AC", false, user_call(true)),
        ("CLAC", false, vec![0x0F, 0x01, 0xCA]),
        ("IRETQ sets", true, interrupt_return(true)),
        ("user code without AC", false, user_call(false)),
        ("CLAC and POPFQ", true, {
            [&[0x0F, 0x01, 0xCA], &pop_flags(true)[..]].concat()
        }),
        ("CLAC and INT", true, vec![0x0F, 0x01, 0xCA, 0xCD, SET]),
        ("CLAC and far RET", false, far_return),
    ]
}

/// A loop with an access behind each of `changes`.
fn machine(changes: &[Change], passes: u64) -> Machine {
    let mut machine = Machine::new(Mode::Long);
    let write = |address: u64, bytes: &[u8]| {
        machine
            .memory
            .write_slice(bytes, GuestAddress(address))
            .unwrap();
    };
    write(PAGE_DIRECTORY, &SUPERVISOR_PAGE.to_le_bytes());
    for (selector, descriptor) in [
        (CODE_SELECTOR, 0x00AF_9B00_0000_FFFFu64),
        (DATA_SELECTOR, 0x00CF_9300_0000_FFFF),
        (CODE_SELECTOR ^ 0x30, 0x00AF_9B00_0000_FFFF),
    ] {
        write(GDT + u64::from(selector), &descriptor.to_le_bytes());
    }

    let ac = AC as u32;
    // INC DWORD [FAULTS]; OR DWORD [RSP + 24], AC; ADD RSP, 8; IRETQ
    let mut page_fault = with(&[0xFF, 0x04, 0x25], FAULTS as u32);
    page_fault.extend(with(&[0x81, 0x4C, 0x24, 0x18], ac));
    page_fault.extend([0x48, 0x83, 0xC4, 8, 0x48, 0xCF]);
    // AND DWORD [RSP + 16], !AC and OR DWORD [RSP + 16], AC; IRETQ
    let mut clear = with(&[0x81, 0x64, 0x24, 0x10], !ac);
    clear.extend([0x48, 0xCF]);
    let mut set = with(&[0x81, 0x4C, 0x24, 0x10], ac);
    set.extend([0x48, 0xCF]);
    for (index, (vector, code)) in [(PAGE_FAULT, page_fault), (CLEAR, clear), (SET, set)]
        .into_iter()
        .enumerate()
    {
        let handler = HANDLERS + 0x40 * index as u64;
        write(handler, &code);
        let gate = handler | u64::from(CODE_SELECTOR) << 16 | 0x8E << 40;
        write(IDT + 16 * u64::from(vector), &gate.to_le_bytes());
        write(IDT + 16 * u64::from(vector) + 8, &[0; 8]);
    }
    write(SYSTEM_CALL, &[0x41, 0xFF, 0xE1]); // JMP R9
    // ADD EDX, [RBX]; SYSCALL
    write(USER, &[0x03, 0x13, 0x0F, 0x05]);
    write(FAULTS, &[0; 8]);

    let mut code = Vec::new();
    for (_, _, change) in changes {
        code.extend(change);
        code.extend([0x03, 0x13, 0x01, 0x53, 0x08]); // ADD EDX, [RBX]; ADD [RBX + 8], EDX
    }
    code.extend([0x83, 0xEF, 1, 0x0F, 0x85]); // SUB EDI, 1; JNZ to the start
    code = with(&code, (code.len() as u32 + 4).wrapping_neg());
    code.push(0xF4);
    write(KERNEL, &code);

    let cpu = &mut machine.cpu;
    let sregs = &mut cpu.sregs;
    (sregs.gdt.base, sregs.gdt.limit) = (GDT, 0x27);
    (sregs.idt.base, sregs.idt.limit) = (IDT, 0xFFF);
    sregs.cs.selector = CODE_SELECTOR.into();
    sregs.ss.selector = DATA_SELECTOR.into();
    sregs.cr4 |= CR4_SMAP;
    sregs.star = u64::from(CODE_SELECTOR) << 48 | u64::from(CODE_SELECTOR) << 32;
    sregs.lstar = SYSTEM_CALL;
    sregs.fmask = AC;
    (cpu.regs.rip, cpu.regs.rsp) = (KERNEL, STACK);
    (cpu.regs.rbx, cpu.regs.rdi) = (DATA, passes);
    machine
}

/// Faults of `machine` after its loop. Each repeats the access with AC set.
fn faults(machine: &Machine) -> u32 {
    machine.memory.read_obj(GuestAddress(FAULTS)).unwrap()
}

#[test]
fn every_change_of_ac_changes_the_access_rights() {
    const PASSES: u64 = 1500;
    const RESULTS: [(u64, usize); 2] = [(FAULTS, 8), (DATA, 0x10)];
    let changes = changes();
    // Each one alone, behind STAC, and all of them one after another.
    let mut programs: Vec<Vec<Change>> = changes
        .iter()
        .map(|change| vec![changes[0].clone(), change.clone()])
        .collect();
    programs.push(changes);
    for program in programs {
        let names: Vec<&str> = program.iter().map(|&(name, ..)| name).collect();
        let refused = program.iter().filter(|(_, is_set, _)| !is_set).count();
        let mut native = machine(&program, PASSES);
        let mut direct = machine(&program, PASSES);
        while !native.cpu.halted {
            // The run loop also returns `Hlt` at the end of a time slice.
            let exit = native.cpu.run_loop();
            assert!(matches!(exit, Ok(VcpuExit::Hlt)), "{names:?}: {exit:?}");
        }
        direct.cpu.jit_disabled_by_embedder = true;
        while !direct.cpu.halted {
            let exit = direct.cpu.run_loop();
            assert!(matches!(exit, Ok(VcpuExit::Hlt)), "{names:?}: {exit:?}");
        }
        let expected = refused as u64 * PASSES;
        assert_eq!(u64::from(faults(&direct)), expected, "{names:?}");
        let found = differences(&native, &direct, 0, &RESULTS);
        assert!(found.is_empty(), "{names:?}: {found:#?}");
        let retired = native.cpu.insn_count;
        assert_eq!(retired, direct.cpu.insn_count, "{names:?}");
        let interpreted = native.cpu.interpreted;
        assert!(
            interpreted < retired / 2 || repeats_native_code(),
            "{names:?}: {interpreted} of {retired} interpreted"
        );
    }
}
