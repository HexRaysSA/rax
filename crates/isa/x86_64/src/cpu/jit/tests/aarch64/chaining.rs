//! Regions that continue in other regions, and regions that return after their
//! entry in the region table is gone.

use std::sync::Arc;

use rax_contracts::{VCpu, VcpuExit};
use rax_state::snapshot::SystemRegisters;
use vm_memory::{Bytes, GuestAddress};

use super::super::census::machine::{Machine, Mode};
use super::{Pair, execute, run_region};
use crate::cpu::X86_64Vcpu;

const CODE: u64 = 0x10_0000;
const FIRST: u64 = CODE + 0x100;
const SECOND: u64 = CODE + 0x200;
const PASSES: u64 = 200;
const PAGE_FAULT: u8 = 14;

/// CALL to `target` from `pc`.
fn call(pc: u64, target: u64) -> [u8; 5] {
    let distance = target.wrapping_sub(pc + 5) as u32;
    let [a, b, c, d] = distance.to_le_bytes();
    [0xE8, a, b, c, d]
}

/// A loop that calls a function without and one with vector code. `events` are
/// instructions in the loop and at the end of each function.
fn load_functions(pair: &mut Pair, events: [&[u8]; 3]) {
    let mut main = Vec::new();
    main.extend_from_slice(&call(CODE, FIRST));
    main.extend_from_slice(&call(CODE + 5, SECOND));
    main.extend_from_slice(events[0]);
    // DEC ECX; JNZ to the first call.
    main.extend_from_slice(&[0xFF, 0xC9, 0x75]);
    main.push(0u8.wrapping_sub(main.len() as u8 + 1));
    // ADD RAX, RBX; ADC RDX, RAX; the event; RET.
    let first = [
        &[0x48, 0x01, 0xD8, 0x48, 0x11, 0xC2][..],
        events[1],
        &[0xC3],
    ]
    .concat();
    // Vector code; CMP RAX, RDX; the event; RET.
    let second = [&VECTOR_CODE[..], &[0x48, 0x39, 0xD0], events[2], &[0xC3]].concat();
    pair.load(CODE, &main);
    pair.both(|machine| {
        for (address, code) in [(FIRST, &first), (SECOND, &second)] {
            machine
                .memory
                .write_slice(code, GuestAddress(address))
                .unwrap();
        }
        let end = machine.mode.data() * 2;
        let regs = &mut machine.cpu.regs;
        regs.rcx = PASSES;
        regs.r12 = end - PASSES / 2 * 8;
        regs.xmm[0] = [1.1f64.to_bits(), 1e-3f64.to_bits()];
        regs.xmm[1] = [1.000_1f64.to_bits(), 1.25f64.to_bits()];
        regs.xmm[2] = [0, 3f64.to_bits()];
    });
}

/// Control passes between regions that keep XMM registers in host registers and
/// regions that do not. The state has to be right wherever it becomes visible.
#[test]
fn regions_with_and_without_vectors_call_each_other() {
    const EVENTS: [(&str, &[u8]); 5] = [
        ("nothing", &[]),
        ("smsw edi", &[0x0F, 0x01, 0xE7]),
        ("stmxcsr [r8]", &[0x41, 0x0F, 0xAE, 0x18]),
        // LAHF; ADD [R8], RAX.
        ("add [r8], rax", &[0x9F, 0x49, 0x01, 0x00]),
        // The load reaches the end of the memory.
        (
            "mov r9, [r12]; add r12, 8",
            &[0x4D, 0x8B, 0x0C, 0x24, 0x49, 0x83, 0xC4, 0x08],
        ),
    ];
    for (name, event) in EVENTS {
        for place in 0..3 {
            let mut pair = Pair::new(Mode::Long);
            let mut events = [&[][..]; 3];
            events[place] = event;
            for round in 0..2 {
                load_functions(&mut pair, events);
                let label = format!("{name} in {place}, round {round}");
                let stop = pair.assert_agrees(PASSES * 20, &label);
                assert_ne!(stop.reason, "limit", "{label}");
            }
        }
    }
}

#[test]
fn calls_between_both_kinds_of_regions_stay_in_native_code() {
    let mut pair = Pair::new(Mode::Long);
    // Verified runs are shorter.
    pair.native.cpu.jit_host.verify = false;
    load_functions(&mut pair, [&[]; 3]);
    execute(&mut pair.native, 40, true);
    let before = pair.native.cpu.insn_count;
    assert!(run_region(&mut pair.native.cpu, 1000));
    let retired = pair.native.cpu.insn_count - before;
    assert!(retired > 900, "one entry retired {retired} instructions");
}

/// MULPD XMM0, XMM1; ADDPD XMM2, XMM0.
const VECTOR_CODE: [u8; 8] = [0x66, 0x0F, 0x59, 0xC1, 0x66, 0x0F, 0x58, 0xD0];

/// A loop of `event` and `transfer`, which leads to a handler of `event` in the
/// kernel, INC R8 and `back`.
fn load_transfers(pair: &mut Pair, events: [&[u8]; 2], transfer: &[u8], back: &[u8]) {
    let mut main = [events[0], transfer, &[0xFF, 0xCF, 0x75]].concat();
    main.push(0u8.wrapping_sub(main.len() as u8 + 1));
    let handler = [events[1], &[0x49, 0xFF, 0xC0], back].concat();
    pair.load(CODE, &main);
    pair.both(|machine| {
        let memory = &machine.memory;
        memory.write_slice(&handler, GuestAddress(FIRST)).unwrap();
        let end = machine.mode.data() * 2;
        let regs = &mut machine.cpu.regs;
        (regs.rdi, regs.r8) = (PASSES, 0);
        regs.r12 = end - PASSES / 2 * 8;
        regs.xmm[0] = [1.1f64.to_bits(), 1e-3f64.to_bits()];
        regs.xmm[1] = [1.000_1f64.to_bits(), 1.25f64.to_bits()];
    });
}

/// Run the loop of [`load_transfers`] with several events, after `set_up`.
fn assert_transfers_agree(transfer: &[u8], back: &[u8], set_up: impl Fn(&mut Machine)) {
    /// MOV R9, [R12]; ADD R12, 8. The load reaches the end of the memory.
    const LOAD: [u8; 8] = [0x4D, 0x8B, 0x0C, 0x24, 0x49, 0x83, 0xC4, 0x08];
    const EVENTS: [(&str, [&[u8]; 2]); 2] = [
        ("a load in front", [&LOAD, &[]]),
        ("a load in the handler", [&VECTOR_CODE, &LOAD]),
    ];
    assert_vector_transfers_agree(transfer, back, &set_up);
    assert_transfers_with_events_agree(&EVENTS, transfer, back, &set_up);
}

/// Like [`assert_transfers_agree`], but only with events that do not fault.
fn assert_vector_transfers_agree(transfer: &[u8], back: &[u8], set_up: &dyn Fn(&mut Machine)) {
    const EVENTS: [(&str, [&[u8]; 2]); 4] = [
        ("nothing", [&[], &[]]),
        ("vectors in front", [&VECTOR_CODE, &[]]),
        ("vectors in the handler", [&[], &VECTOR_CODE]),
        ("vectors in both", [&VECTOR_CODE, &VECTOR_CODE]),
    ];
    assert_transfers_with_events_agree(&EVENTS, transfer, back, set_up);
}

fn assert_transfers_with_events_agree(
    events: &[(&str, [&[u8]; 2])],
    transfer: &[u8],
    back: &[u8],
    set_up: &dyn Fn(&mut Machine),
) {
    for &(name, events) in events {
        let mut pair = Pair::new(Mode::Long);
        for round in 0..2 {
            load_transfers(&mut pair, events, transfer, back);
            pair.both(&set_up);
            let label = format!("{name}, round {round}");
            let stop = pair.assert_agrees(PASSES * 20, &label);
            assert_ne!(stop.reason, "limit", "{label}");
        }
        // Every region exists now.
        pair.native.cpu.jit_host.verify = false;
        load_transfers(&mut pair, events, transfer, back);
        pair.both(&set_up);
        let before = pair.native.cpu.insn_count;
        assert!(run_region(&mut pair.native.cpu, PASSES * 2));
        let retired = pair.native.cpu.insn_count - before;
        assert!(retired > PASSES, "{name}: one entry retired {retired}");
    }
}

const SYSCALL: [u8; 2] = [0x0F, 0x05];
const SYSRETQ: [u8; 3] = [0x48, 0x0F, 0x07];
const IRETQ: [u8; 2] = [0x48, 0xCF];

/// Run user code whose system calls lead to `FIRST`.
fn set_system_call_handler(machine: &mut Machine) {
    let sregs = &mut machine.cpu.sregs;
    sregs.cs.selector |= 3;
    sregs.ss.selector |= 3;
    sregs.star = (0x10 << 48) | (0x08 << 32);
    sregs.lstar = FIRST;
    sregs.fmask = 0x200;
}

/// Another privilege level has its own regions and translation tables, and
/// native code goes on there.
#[test]
fn system_calls_and_returns_stay_in_native_code() {
    assert_transfers_agree(&SYSCALL, &SYSRETQ, set_system_call_handler);
}

/// What native code has changed without the vCPU reaches the other privilege
/// level.
#[test]
fn system_calls_and_returns_keep_the_native_state() {
    // SWAPGS; MOV R9, GS:[0].
    const SWAP: [u8; 12] = [0x0F, 0x01, 0xF8, 0x65, 0x4C, 0x8B, 0x0C, 0x25, 0, 0, 0, 0];
    const EVENTS: [(&str, [&[u8]; 2]); 5] = [
        // STC; STD, and CLD; CMC in the kernel.
        ("flags", [&[0xF9, 0xFD], &[0xFC, 0xF5]]),
        ("GS base", [&[], &SWAP]),
        // CMP R8D, EDI, whose parity and adjust flags native code keeps apart.
        ("lazy flags", [&[0x41, 0x39, 0xF8], &[0x41, 0x39, 0xF8]]),
        ("vectors and flags", [&VECTOR_CODE, &[0xF9]]),
        // STI; the next instruction is INC R8.
        ("interrupt flag", [&[], &[0xFB]]),
    ];
    let set_up = |machine: &mut Machine| {
        set_system_call_handler(machine);
        let data = machine.mode.data();
        let memory = &machine.memory;
        memory.write_obj(1u64, GuestAddress(data)).unwrap();
        memory.write_obj(2u64, GuestAddress(data + 8)).unwrap();
        machine.cpu.sregs.gs.base = data;
        machine.cpu.kernel_gs_base = data + 8;
    };
    assert_transfers_with_events_agree(&EVENTS, &SYSCALL, &SYSRETQ, &set_up);
    // STI directly in front of the return.
    let back = [&[0xFB][..], &SYSRETQ].concat();
    assert_transfers_with_events_agree(&EVENTS[..1], &SYSCALL, &back, &set_up);
}

/// Instructions of a loop with `transfer` and `back` that reach the interpreter
/// in one native run, and the number of passes in it.
fn count_interpreter_calls(
    transfer: &[u8],
    back: &[u8],
    set_up: impl Fn(&mut Machine),
) -> (u64, u64) {
    let mut pair = Pair::new(Mode::Long);
    pair.native.cpu.jit_host.verify = false;
    for _ in 0..2 {
        load_transfers(&mut pair, [&VECTOR_CODE, &[]], transfer, back);
        pair.both(&set_up);
        execute(&mut pair.native, PASSES * 20, true);
    }
    load_transfers(&mut pair, [&VECTOR_CODE, &[]], transfer, back);
    pair.both(&set_up);
    let cpu = &mut pair.native.cpu;
    let before = cpu.jit_host.interpreter_calls;
    assert!(run_region(cpu, PASSES * 2));
    (cpu.jit_host.interpreter_calls - before, cpu.regs.r8)
}

#[test]
fn system_calls_and_returns_need_no_interpreter() {
    let (calls, passes) = count_interpreter_calls(&SYSCALL, &SYSRETQ, set_system_call_handler);
    assert!(passes > PASSES / 8, "{passes} passes");
    assert_eq!(calls, 0, "{passes} passes");

    // Only INT 80h needs it.
    let (calls, passes) = count_interpreter_calls(&[0xCD, 0x80], &IRETQ, |machine| {
        set_handler(machine, 0x80);
    });
    assert!(passes > PASSES / 8, "{passes} passes");
    assert!(calls <= passes + 1, "{calls} calls in {passes} passes");
}

/// The interpreter delivers the exceptions of the transfers.
#[test]
fn transfers_that_fault_reach_their_handler() {
    const INVALID_OPCODE: u8 = 6;
    const GENERAL_PROTECTION: u8 = 13;
    const NESTED_TASK: u64 = 1 << 14;
    // ADD RSP, 8 releases the error code. ADD QWORD PTR [RSP], length skips the
    // instruction.
    const RELEASE: [u8; 4] = [0x48, 0x83, 0xC4, 0x08];
    let skip = |length: usize| [0x48, 0x83, 0x04, 0x24, length as u8];
    type Change = fn(&mut Machine);
    let cases: [(&str, &[u8], u8, Change); 4] = [
        (
            "SYSCALL without EFER.SCE",
            &SYSCALL,
            INVALID_OPCODE,
            |machine| {
                machine.cpu.sregs.efer &= !1;
            },
        ),
        (
            "SYSRET to a noncanonical address",
            &SYSRETQ,
            GENERAL_PROTECTION,
            |machine| {
                machine.cpu.regs.rcx = 1 << 47;
            },
        ),
        ("IRETQ with NT", &IRETQ, GENERAL_PROTECTION, |machine| {
            machine.cpu.regs.rflags |= NESTED_TASK;
        }),
        (
            "IRETQ to a null selector",
            &IRETQ,
            GENERAL_PROTECTION,
            |machine| {
                let frame = GuestAddress(machine.cpu.regs.rsp);
                machine.memory.write_slice(&[0; 40], frame).unwrap();
            },
        ),
    ];
    for (name, transfer, vector, change) in cases {
        let release = if vector == INVALID_OPCODE {
            &[][..]
        } else {
            &RELEASE
        };
        let back = [release, &skip(transfer.len()), &IRETQ].concat();
        let mut pair = Pair::new(Mode::Long);
        for round in 0..2 {
            load_transfers(&mut pair, [&[], &[]], transfer, &back);
            pair.both(|machine| {
                set_handler(machine, vector);
                change(machine);
            });
            let label = format!("{name}, round {round}");
            let stop = pair.assert_agrees(PASSES * 20, &label);
            assert_eq!(stop.reason, "end", "{label}");
            assert_eq!(pair.native.cpu.regs.r8, PASSES, "{label}");
        }
    }
}

/// IRETQ from the kernel to 64-bit user code and to compatibility mode, and
/// back with SYSCALL.
#[test]
fn interrupt_returns_reach_user_code_of_both_modes() {
    const THIRD: u64 = CODE + 0x300;
    const GDT: u64 = 0x5000;
    const USER_CODE: u64 = 0x1B;
    const USER_DATA: u64 = 0x23;
    const COMPATIBILITY_CODE: u64 = 0x2B;
    // PUSH R14, R15, RFLAGS, R13 and R10; IRETQ.
    const ENTER: [u8; 11] = [
        0x41, 0x56, 0x41, 0x57, 0x9C, 0x41, 0x55, 0x41, 0x52, 0x48, 0xCF,
    ];
    // INC ESI; SYSCALL.
    const LONG: [u8; 4] = [0xFF, 0xC6, 0x0F, 0x05];
    // INC ESI; JMP FAR to the 64-bit code at `THIRD`.
    let [a, b, c, d] = (THIRD as u32).to_le_bytes();
    let compatible = [0xFF, 0xC6, 0xEA, a, b, c, d, USER_CODE as u8, 0];
    // INC R8; DEC EDI; JNZ to `CODE`; HLT.
    let mut handler = vec![0x49, 0xFF, 0xC0, 0xFF, 0xCF, 0x0F, 0x85];
    let distance = CODE.wrapping_sub(FIRST + handler.len() as u64 + 4) as u32;
    handler.extend_from_slice(&distance.to_le_bytes());
    handler.push(0xF4);

    for (selector, user) in [(USER_CODE, &LONG[..]), (COMPATIBILITY_CODE, &compatible)] {
        let mut pair = Pair::new(Mode::Long);
        for round in 0..2 {
            pair.load(CODE, &ENTER);
            pair.both(|machine| {
                set_handler(machine, 0x80);
                let programs = [(FIRST, &handler[..]), (SECOND, user), (THIRD, &SYSCALL)];
                for (address, code) in programs {
                    let memory = &machine.memory;
                    memory.write_slice(code, GuestAddress(address)).unwrap();
                }
                let descriptors = [
                    0x00AF_FB00_0000_FFFFu64,
                    0x00CF_F300_0000_FFFF,
                    0x00CF_FB00_0000_FFFF,
                ];
                for (address, descriptor) in (GDT + 0x18..).step_by(8).zip(descriptors) {
                    let memory = &machine.memory;
                    memory.write_obj(descriptor, GuestAddress(address)).unwrap();
                }
                let cpu = &mut machine.cpu;
                cpu.sregs.gdt.limit = 0x2F;
                cpu.sregs.star = 0x08 << 32;
                cpu.sregs.lstar = FIRST;
                let regs = &mut cpu.regs;
                (regs.rdi, regs.rsi, regs.r8) = (PASSES, 0, 0);
                (regs.r10, regs.r13) = (SECOND, selector);
                (regs.r14, regs.r15) = (USER_DATA, regs.rsp);
            });
            let label = format!("selector {selector:#x}, round {round}");
            let stop = pair.assert_agrees(PASSES * 20, &label);
            assert_eq!(stop.reason, "end", "{label}");
            let regs = &pair.native.cpu.regs;
            assert_eq!((regs.rsi, regs.r8), (PASSES, PASSES), "{label}");
        }
    }
}

/// The run loop has to know about a new TF before the next instruction.
#[test]
fn a_return_that_sets_the_trap_flag_ends_native_code() {
    const TF: u64 = 1 << 8;
    // INC RBX; JMP to it.
    const USER: [u8; 5] = [0x48, 0xFF, 0xC3, 0xEB, 0xFB];
    let mut pair = Pair::new(Mode::Long);
    pair.native.cpu.jit_host.verify = false;
    // The user code has a region, which runs without TF.
    for flags in [2, TF | 2] {
        pair.load(SECOND, &USER);
        assert!(run_region(&mut pair.native.cpu, PASSES));
        pair.load(CODE, &SYSRETQ);
        let cpu = &mut pair.native.cpu;
        (cpu.regs.rcx, cpu.regs.r11) = (SECOND, flags);
        let before = cpu.insn_count;
        assert!(run_region(cpu, PASSES));
        let retired = cpu.insn_count - before;
        assert_eq!(retired == 1, flags & TF != 0, "{retired}");
        if flags & TF != 0 {
            assert_eq!((cpu.regs.rip, cpu.regs.rflags), (SECOND, flags));
        }
    }
}

/// Make the code at `FIRST` the handler of `vector`.
fn set_handler(machine: &mut Machine, vector: u8) {
    const GDT: u64 = 0x5000;
    const IDT: u64 = 0x6000;
    let write = |address: u64, value: u64| {
        machine
            .memory
            .write_obj(value, GuestAddress(address))
            .unwrap();
    };
    write(GDT + 0x08, 0x00AF_9B00_0000_FFFF);
    write(GDT + 0x10, 0x00CF_9300_0000_FFFF);
    // Present interrupt gate for selector 8.
    let gate = (FIRST & 0xFFFF) | (8 << 16) | (0x8E << 40) | ((FIRST >> 16) << 48);
    write(IDT + u64::from(vector) * 16, gate);
    let sregs = &mut machine.cpu.sregs;
    (sregs.gdt.base, sregs.gdt.limit) = (GDT, 0x17);
    (sregs.idt.base, sregs.idt.limit) = (IDT, 0xFFF);
}

#[test]
fn software_interrupts_and_returns_stay_in_native_code() {
    const VECTOR: u8 = 0x80;
    // INT 80h and IRETQ.
    assert_transfers_agree(&[0xCD, VECTOR], &[0x48, 0xCF], |machine| {
        set_handler(machine, VECTOR);
    });
}

/// The handler replaces the address without a page and repeats the access.
#[test]
fn page_faults_of_accesses_and_returns_stay_in_native_code() {
    // MOV R12, R13; and MOV R9, [R12] or MOV [R12], R9.
    const ACCESSES: [[u8; 7]; 2] = [
        [0x4D, 0x89, 0xEC, 0x4D, 0x8B, 0x0C, 0x24],
        [0x4D, 0x89, 0xEC, 0x4D, 0x89, 0x0C, 0x24],
    ];
    // MOV R12, R14; ADD RSP, 8; IRETQ.
    const BACK: [u8; 9] = [0x4D, 0x89, 0xF4, 0x48, 0x83, 0xC4, 0x08, 0x48, 0xCF];
    for access in ACCESSES {
        assert_vector_transfers_agree(&access, &BACK, &|machine| {
            set_handler(machine, PAGE_FAULT);
            let data = machine.mode.data();
            let regs = &mut machine.cpu.regs;
            (regs.r13, regs.r14) = (data * 2, data);
        });
    }
}

/// The handler of a call to an address without a page returns to a function.
#[test]
fn page_faults_of_fetches_and_returns_stay_in_native_code() {
    // CALL R13.
    const CALL: [u8; 3] = [0x41, 0xFF, 0xD5];
    // ADD RSP, 8; MOV [RSP], R14; IRETQ.
    const BACK: [u8; 10] = [0x48, 0x83, 0xC4, 0x08, 0x4C, 0x89, 0x34, 0x24, 0x48, 0xCF];
    const RET: u8 = 0xC3;
    assert_vector_transfers_agree(&CALL, &BACK, &|machine| {
        set_handler(machine, PAGE_FAULT);
        machine.memory.write_obj(RET, GuestAddress(SECOND)).unwrap();
        let end = machine.mode.data() * 2;
        let regs = &mut machine.cpu.regs;
        (regs.r13, regs.r14) = (end, SECOND);
    });
}

/// A run that ends in front of a call's target does not try to execute it.
#[test]
fn a_limit_ends_native_code_before_a_fetch_faults() {
    // CALL R13.
    const CALL: [u8; 3] = [0x41, 0xFF, 0xD5];
    let mut pair = Pair::new(Mode::Long);
    for limit in 1..8 {
        load_transfers(&mut pair, [&[]; 2], &CALL, &[0xF4]);
        pair.both(|machine| {
            set_handler(machine, PAGE_FAULT);
            let end = machine.mode.data() * 2;
            machine.cpu.regs.r13 = end;
        });
        let stop = pair.assert_agrees(limit, &format!("limit {limit}"));
        let cr2 = pair.native.cpu.sregs.cr2;
        assert_eq!(cr2 != 0, limit > 1, "{limit}: {stop:?}, CR2 {cr2:#x}");
    }
}

/// The run loop looks after interrupts behind a long native run. It counts the
/// code that follows like that behind a short one.
#[test]
fn code_behind_long_native_runs_becomes_native() {
    // MOV ECX, 20000; L: DEC ECX; JNZ L; JMP RAX.
    const PROGRAM: [u8; 11] = [0xB9, 0x20, 0x4E, 0, 0, 0xFF, 0xC9, 0x75, 0xFC, 0xFF, 0xE0];
    // INC RBX; HLT.
    const TARGET: [u8; 4] = [0x48, 0xFF, 0xC3, 0xF4];
    const RUNS: u64 = 200;
    let mut machine = Machine::new(Mode::Long);
    machine.reset_cpu();
    for (address, code) in [(CODE, &PROGRAM[..]), (SECOND, &TARGET)] {
        let memory = &machine.memory;
        memory.write_slice(code, GuestAddress(address)).unwrap();
    }
    let cpu = &mut machine.cpu;
    cpu.regs.rbx = 0;
    for run in 0..RUNS {
        cpu.halted = false;
        (cpu.regs.rip, cpu.regs.rax) = (CODE, SECOND);
        // The run loop also returns after a time.
        while !cpu.halted {
            assert!(matches!(cpu.run().unwrap(), VcpuExit::Hlt));
        }
        assert_eq!(cpu.regs.rbx, run + 1);
    }
    let region = cpu.jit_cache.get(&cpu.jit_cache_key(SECOND));
    assert!(region.is_some_and(Option::is_some));
}

/// Second address space, whose tables are a copy of the first ones.
fn copy_address_space(machine: &Machine) -> u64 {
    const PML4: u64 = 0x1000;
    const COPY: u64 = 0x8000;
    let entry: u64 = machine.memory.read_obj(GuestAddress(PML4)).unwrap();
    machine.memory.write_obj(entry, GuestAddress(COPY)).unwrap();
    COPY
}

/// Compile the region at RIP, run it, and load CR3 with `cr3`.
fn leave_region_behind(cpu: &mut X86_64Vcpu, cr3: u64) -> Arc<super::super::super::JitRegion> {
    let key = cpu.jit_cache_key(cpu.regs.rip);
    let region = cpu.jit_compile_hot_translation(key, true).unwrap();
    cpu.jit_run_cached_region(&region, 100);
    cpu.sregs.cr3 = cr3;
    cpu.mmu.flush_tlb_after_control_write(3, cr3);
    region
}

/// Code that nobody has written to needs no comparison in another address
/// space.
#[test]
fn stores_decide_whether_code_is_compared() {
    // INC RAX; JMP -5.
    const LOOP: [u8; 5] = [0x48, 0xFF, 0xC0, 0xEB, 0xFB];
    let mut machine = Machine::new(Mode::Long);
    let pc = machine.load(&LOOP);
    let other = copy_address_space(&machine);
    let memory = Arc::clone(&machine.memory);
    let cpu = &mut machine.cpu;
    let region = leave_region_behind(cpu, other);
    let key = cpu.jit_cache_key(pc);
    let is_unwritten = |cpu: &mut X86_64Vcpu| {
        let found = cpu.jit_unwritten_translation(key, true);
        found.is_some_and(|found| Arc::ptr_eq(&found, &region))
    };
    let is_equal = |cpu: &mut X86_64Vcpu| {
        let found = cpu.jit_match_translation(key, true);
        found.is_some_and(|found| Arc::ptr_eq(&found, &region))
    };
    assert!(is_unwritten(cpu));

    let mut peer = X86_64Vcpu::new(1, memory);
    peer.sregs = cpu.sregs.clone();
    let store = |cpu: &mut X86_64Vcpu, value: u8| {
        let sregs: SystemRegisters = cpu.sregs.clone();
        cpu.mmu.write_u8(pc + 2, value, &sregs).unwrap();
        cpu.drain_smc();
    };
    for by_peer in [false, true] {
        // The same byte again, and then another one.
        for (value, equal) in [(0xC0, true), (0xC1, false), (0xC0, true)] {
            let writer = if by_peer { &mut peer } else { &mut *cpu };
            store(writer, value);
            let label = format!("byte {value:#x}, by a peer: {by_peer}");
            assert!(!is_unwritten(cpu), "{label}");
            assert_eq!(is_equal(cpu), equal, "{label}");
            // The comparison starts a new count.
            assert_eq!(is_unwritten(cpu), equal, "{label}");
        }
    }
}

/// A region returns only for the physical pages from which it comes.
#[test]
fn regions_belong_to_physical_pages() {
    const PAGE_DIRECTORY: u64 = 0x3000;
    const LARGE_PAGE: u64 = 0xE7;
    const SIZE: u64 = 0x20_0000;
    /// Third entry of the page directory.
    const ALIAS: u64 = 2 * SIZE;
    let mut machine = Machine::new(Mode::Long);
    let pc = machine.load(&[0x48, 0xFF, 0xC0, 0xEB, 0xFB]);
    let map = |frame: u64| {
        let entry = GuestAddress(PAGE_DIRECTORY + 2 * 8);
        machine.memory.write_obj(frame | LARGE_PAGE, entry).unwrap();
    };
    map(0);
    let cpu = &mut machine.cpu;
    cpu.regs.rip = ALIAS + pc;
    let cr3 = cpu.sregs.cr3;
    let region = leave_region_behind(cpu, cr3);
    let key = cpu.jit_cache_key(ALIAS + pc);
    let found = cpu.jit_unwritten_translation(key, true).unwrap();
    assert!(Arc::ptr_eq(&found, &region));

    // The operands of the machine are there, and not the code.
    map(SIZE);
    cpu.mmu.invlpg(ALIAS + pc);
    assert!(cpu.jit_unwritten_translation(key, true).is_none());
    assert!(cpu.jit_match_translation(key, true).is_none());
    assert!(!cpu.jit_check_source_frames(&region));
}

/// 32-bit code with a flat segment returns as well.
#[test]
fn flat_32_bit_regions_return_for_the_same_code() {
    // INC EAX; JMP -3.
    let mut machine = Machine::new(Mode::Protected32);
    let pc = machine.load(&[0x40, 0xEB, 0xFD]);
    let cpu = &mut machine.cpu;
    let key = cpu.jit_cache_key(pc);
    let region = cpu.jit_compile_hot_translation(key, true).unwrap();
    let found = cpu.jit_match_translation(key, true).unwrap();
    assert!(Arc::ptr_eq(&found, &region));
    // A base makes the instruction pointer different from the address.
    cpu.sregs.cs.base = 0x1000;
    cpu.regs.rip = pc - 0x1000;
    let key = cpu.jit_cache_key(cpu.regs.rip);
    assert!(cpu.jit_match_translation(key, true).is_none());
}

/// Programs load data into pages that have had code. Only the first store finds
/// out.
#[test]
fn a_page_that_has_become_data_is_written_by_native_code() {
    // CALL RBX, which returns; L: MOV [RBX + RCX*8], RAX; DEC ECX; JNZ L.
    const PROGRAM: [u8; 10] = [0xFF, 0xD3, 0x48, 0x89, 0x04, 0xCB, 0xFF, 0xC9, 0x75, 0xF8];
    const RET: u8 = 0xC3;
    let mut pair = Pair::new(Mode::Long);
    pair.native.cpu.jit_host.verify = false;
    pair.load(CODE, &PROGRAM);
    pair.both(|machine| {
        let data = machine.mode.data();
        machine.memory.write_obj(RET, GuestAddress(data)).unwrap();
        machine.cpu.regs.rcx = PASSES;
    });
    let stop = pair.assert_agrees(PASSES * 4, "stores");
    assert_eq!(stop.reason, "end");
    let calls = pair.native.cpu.jit_host.interpreter_calls;
    assert!(calls < 10, "{calls} interpreter calls");
}
