//! Budgets, chaining, requests and changes of the execution environment.

use std::sync::Arc;

use rax_state::x86_64::Segment;
use vm_memory::{Bytes, GuestAddress};

use super::super::census::machine::{Machine, Mode};
use super::memory::{ALIAS, ALIAS_ENTRY, LARGE_PAGE};
use super::{HLT, Pair, execute, region_at_rip, run_region};

const CODE: u64 = 0x10_0000;

/// `main` calls `f` in a loop. F: INC RAX; ADD RBX, RAX; RET. Main: CALL F;
/// LEA RDX, [RIP + G]; CALL RDX; DEC RCX; JNZ main; JMP end. G: XOR RBX, RCX;
/// RET.
const CALLS: [u8; 32] = [
    0x48, 0xFF, 0xC0, 0x48, 0x01, 0xC3, 0xC3, // f
    0xE8, 0xF4, 0xFF, 0xFF, 0xFF, // main
    0x48, 0x8D, 0x15, 0x09, 0x00, 0x00, 0x00, // lea
    0xFF, 0xD2, // call rdx
    0x48, 0xFF, 0xC9, // dec rcx
    0x75, 0xED, // jnz main
    0xEB, 0x04, // jmp end
    0x48, 0x31, 0xCB, 0xC3, // g
];
const MAIN: u64 = CODE + 7;
/// Instructions of one iteration of `CALLS`.
const ITERATION: u64 = 10;

fn load_calls(pair: &mut Pair, iterations: u64) {
    pair.load(CODE, &CALLS);
    pair.both(|machine| {
        let regs = &mut machine.cpu.regs;
        (regs.rip, regs.rcx) = (MAIN, iterations);
    });
}

#[test]
fn every_budget_stops_at_its_last_instruction() {
    let mut pair = Pair::new(Mode::Long);
    for budget in 1..4 * ITERATION {
        load_calls(&mut pair, 3);
        let label = format!("budget {budget}");
        let stop = pair.assert_agrees(budget, &label);
        let all = 3 * ITERATION + 1;
        assert!(
            stop.retired == budget || stop.retired >= all - ITERATION,
            "{label}: {stop:?}"
        );
        assert!(stop.retired <= budget);
    }
}

#[test]
fn calls_and_returns_stay_in_native_code() {
    let mut pair = Pair::new(Mode::Long);
    // Verified runs are shorter.
    pair.native.cpu.jit_host.verify = false;
    load_calls(&mut pair, 100_000);
    // The first runs find the regions of the callees.
    execute(&mut pair.native, 10 * ITERATION, true);
    let cpu = &mut pair.native.cpu;
    let before = cpu.insn_count;
    assert!(run_region(cpu, 50_000));
    let retired = cpu.insn_count - before;
    assert!(
        retired > 49_000,
        "one entry retired only {retired} instructions"
    );
    execute(&mut pair.direct, 10 * ITERATION + retired, false);
    assert_eq!(pair.differences(), [""; 0]);
}

/// Native code searches the region table before it returns to the dispatcher.
#[test]
fn an_empty_jump_cache_does_not_end_native_code() {
    let mut pair = Pair::new(Mode::Long);
    // Verified runs are shorter.
    pair.native.cpu.jit_host.verify = false;
    load_calls(&mut pair, 100_000);
    execute(&mut pair.native, 10 * ITERATION, true);
    let cpu = &mut pair.native.cpu;
    cpu.jit_host.invalidate_code();
    let before = cpu.insn_count;
    assert!(run_region(cpu, 50_000));
    let retired = cpu.insn_count - before;
    assert!(
        retired > 49_000,
        "one entry retired only {retired} instructions"
    );
}

#[test]
fn a_request_ends_an_endless_loop() {
    let mut machine = Machine::new(Mode::Long);
    // INC RAX; JMP -5.
    machine.load(&[0x48, 0xFF, 0xC0, 0xEB, 0xFB]);
    let kick = Arc::clone(&machine.cpu.kick);
    let region = region_at_rip(&mut machine.cpu).unwrap();
    std::thread::scope(|scope| {
        scope.spawn(|| {
            std::thread::sleep(std::time::Duration::from_millis(20));
            kick.raise(1);
        });
        machine.cpu.jit_run_cached_region(&region, u64::MAX >> 1);
    });
    assert!(machine.cpu.kick.is_pending());
    assert!(machine.cpu.insn_count > 1000);
    // A pending request does not keep the CPU from making progress.
    let before = machine.cpu.insn_count;
    machine.cpu.jit_run_cached_region(&region, u64::MAX >> 1);
    assert!((1..100).contains(&(machine.cpu.insn_count - before)));
}

/// A return to an address without code must not find anything in the jump
/// cache, whatever its bits are.
#[test]
fn returns_to_addresses_without_code_fault_precisely() {
    // CALL next; next: MOV [RSP], RAX; RET.
    const BYTES: [u8; 10] = [0xE8, 0, 0, 0, 0, 0x48, 0x89, 0x04, 0x24, 0xC3];
    let mut pair = Pair::new(Mode::Long);
    for target in [
        0,
        0x3FF,
        1 << 63,
        (1 << 63) | 0x3FF,
        !0,
        !0x3FF,
        0x7FFF_FFFF_FFFF,
        0x40_0000,
    ] {
        for _ in 0..2 {
            pair.load(CODE, &BYTES);
            pair.both(|machine| machine.cpu.regs.rax = target);
            pair.assert_agrees(10, &format!("return to {target:#x}"));
        }
    }
}

/// The target of an indirect transfer does not have to exist.
#[test]
fn transfers_to_addresses_without_code_fault_precisely() {
    // INC ECX in front of the transfer keeps the region going.
    const TRANSFERS: [(&str, &[u8]); 6] = [
        ("jmp rax", &[0xFF, 0xC1, 0xFF, 0xE0]),
        ("call rax", &[0xFF, 0xC1, 0xFF, 0xD0]),
        ("jmp [rbx]", &[0xFF, 0xC1, 0x48, 0x89, 0x03, 0xFF, 0x23]),
        ("call [rbx]", &[0xFF, 0xC1, 0x48, 0x89, 0x03, 0xFF, 0x13]),
        ("push rax; ret", &[0xFF, 0xC1, 0x50, 0xC3]),
        ("push rax; ret 8", &[0xFF, 0xC1, 0x50, 0xC2, 0x08, 0x00]),
    ];
    let mut pair = Pair::new(Mode::Long);
    let mut pc = CODE;
    for (name, code) in TRANSFERS {
        for target in [
            0x40_0000,
            0x3F_FFFF,
            0x7FFF_FFFF_FFFF,
            0x8000_0000_0000,
            0xFFFF_7FFF_FFFF_FFFF,
            0xFFFF_8000_0000_0000,
            1 << 63,
            !0,
        ] {
            for _ in 0..2 {
                pair.load(pc, code);
                pair.both(|machine| machine.cpu.regs.rax = target);
                pair.assert_agrees(10, &format!("{name} to {target:#x}"));
            }
        }
        pc += 0x40;
    }
}

#[test]
fn mode16_indirect_jumps_use_the_lifted_word_target() {
    // INC CX, JMP AX or JMP [BX], INC DX, HLT. The jump skips INC DX.
    for modrm in [0xe0, 0x27] {
        let mut pair = Pair::new(Mode::Real16);
        pair.load(0x4000, &[0x41, 0xff, modrm, 0x42]);
        pair.both(|machine| {
            let target = 0xdead_4004u32;
            machine.cpu.regs.rax = u64::from(target);
            machine
                .memory
                .write_slice(&target.to_le_bytes(), GuestAddress(machine.cpu.regs.rbx))
                .unwrap();
        });
        let cpu = &mut pair.native.cpu;
        let before = cpu.insn_count;
        let calls = cpu.jit_host.interpreter_calls;
        assert!(run_region(cpu, 2));
        assert_eq!(cpu.insn_count - before, 2);
        assert_eq!(cpu.jit_host.interpreter_calls, calls);
        assert_eq!(cpu.regs.rip, 0x4004);
        assert_eq!(execute(&mut pair.direct, 2, false).reason, "end");
        assert_eq!(pair.differences(), [""; 0]);
    }
}

/// The instruction pointer has 32 or 16 bits outside 64-bit code.
#[test]
fn the_instruction_pointer_wraps() {
    // INC EAX in front of the end of the segment, INC ECX at its start, and
    // INC EDX behind its end.
    for (mode, base, end) in [
        (Mode::Protected32, CODE + 0x10, 1u64 << 32),
        (Mode::Real16, 0x2_0000, 1 << 16),
    ] {
        let last = (base + end) & 0xFFFF_FFFF;
        for start in 1..8 {
            // One-byte INC, and MOV ESI, imm across the end.
            for crossing in [false, true] {
                let mut pair = Pair::new(mode);
                pair.both(|machine| {
                    machine.reset_cpu();
                    let mut write = |code: &[u8], address| {
                        machine
                            .memory
                            .write_slice(code, GuestAddress(address))
                            .unwrap();
                    };
                    if mode == Mode::Real16 {
                        write(&[0x42; 8], last);
                    }
                    write(&[0x41, 0x41, 0x41, 0x41, 0x41, 0x41, HLT], base);
                    write(&[0x40; 8], last - 8);
                    if crossing {
                        write(&[0xBE], last - 2);
                    }
                    let cpu = &mut machine.cpu;
                    cpu.sregs.cs.base = base;
                    cpu.regs.rip = end - start;
                    (cpu.regs.rax, cpu.regs.rcx, cpu.regs.rdx) = (0, 0, 0);
                });
                let label = format!("{} from {start}, crossing {crossing}", mode.name());
                pair.assert_agrees(30, &label);
            }
        }
    }
}

/// Jumps, calls and returns between the end and the start of a code segment,
/// and a call whose return address is the first one of the segment.
#[test]
fn branches_and_calls_cross_the_end_of_the_segment() {
    const ITERATIONS: u64 = 20;
    /// Instructions of one iteration.
    const LENGTH: u64 = 14;
    // Offsets from the wrap.
    const LOOP: i64 = -0x20;
    const FIRST_FUNCTION: i64 = -0x18;
    const END: i64 = -0x10;
    const START: i64 = 0;
    const MIDDLE: i64 = 0x10;
    const SECOND_FUNCTION: i64 = 0x20;
    for (mode, base, end) in [
        (Mode::Protected32, CODE + 0x10, 1u64 << 32),
        (Mode::Real16, 0x2_0000, 1 << 16),
    ] {
        let word = if mode == Mode::Real16 { 2 } else { 4 };
        let jump = |opcode: u8, from: i64, to: i64| vec![opcode, (to - from - 2) as u8];
        let call = |from: i64, to: i64| {
            let distance = to - from - 1 - word as i64;
            [&[0xE8], &distance.to_le_bytes()[..word]].concat()
        };
        let last_call = -1 - word as i64;
        let parts: [(i64, Vec<u8>); 7] = [
            // INC EAX; DEC EBX; JZ end; JMP middle
            (
                LOOP,
                [
                    vec![0x40, 0x4B],
                    jump(0x74, LOOP + 2, END),
                    jump(0xEB, LOOP + 4, MIDDLE),
                ]
                .concat(),
            ),
            // INC EDX; RET
            (FIRST_FUNCTION, vec![0x42, 0xC3]),
            (END, vec![HLT]),
            (last_call, call(last_call, SECOND_FUNCTION)),
            // INC EDI; JMP loop
            (START, [vec![0x47], jump(0xEB, START + 1, LOOP)].concat()),
            // INC ECX; CALL first function; JMP last call
            (
                MIDDLE,
                [
                    vec![0x41],
                    call(MIDDLE + 1, FIRST_FUNCTION),
                    jump(0xEB, MIDDLE + 2 + word as i64, last_call),
                ]
                .concat(),
            ),
            // INC ESI; RET
            (SECOND_FUNCTION, vec![0x46, 0xC3]),
        ];
        let mut pair = Pair::new(mode);
        for limit in (1..2 * LENGTH).chain([10_000]) {
            pair.both(|machine| {
                machine.reset_cpu();
                for (offset, code) in &parts {
                    let distance = if *offset < 0 { end } else { 0 };
                    let address = base.wrapping_add(distance).wrapping_add_signed(*offset);
                    let address = GuestAddress(address & 0xFFFF_FFFF);
                    machine.memory.write_slice(code, address).unwrap();
                }
                let cpu = &mut machine.cpu;
                cpu.sregs.cs.base = base;
                let regs = &mut cpu.regs;
                regs.rip = end.wrapping_add_signed(LOOP);
                (regs.rax, regs.rbx, regs.rcx) = (0, ITERATIONS, 0);
                (regs.rdx, regs.rsi, regs.rdi) = (0, 0, 0);
            });
            let label = format!("{}, limit {limit}", mode.name());
            let stop = pair.assert_agrees(limit, &label);
            if limit > ITERATIONS * LENGTH {
                assert_eq!(stop.reason, "end", "{label}");
                let regs = &pair.native.cpu.regs;
                let counts = [regs.rcx, regs.rdx, regs.rsi, regs.rdi];
                assert_eq!(counts, [ITERATIONS - 1; 4], "{label}");
                assert_eq!(regs.rax, ITERATIONS, "{label}");
            }
        }
    }
}

/// The fallback address of XBEGIN is a sum of 32 bits outside 64-bit mode. The
/// form with a displacement of 16 bits does not truncate it, unlike a near jump
/// (Intel SDM Vol. 2D, XBEGIN).
#[test]
fn xbegin_continues_at_a_fallback_address_of_32_bits() {
    // XBEGIN; INC EDX, which nothing executes.
    const SHORT: &[u8] = &[0xC7, 0xF8, 0x00, 0x80, 0x42];
    const NEAR: &[u8] = &[0xC7, 0xF8, 0x00, 0x80, 0xFF, 0xFF, 0x42];
    const PC: u64 = 0x5000;
    let with_prefix = |code: &[u8]| [&[0x66], code].concat();
    let cases = [
        (Mode::Real16, SHORT.to_vec()),
        (Mode::Real16, with_prefix(NEAR)),
        (Mode::Protected32, with_prefix(SHORT)),
        (Mode::Protected32, NEAR.to_vec()),
        (Mode::Long, with_prefix(SHORT)),
        (Mode::Long, NEAR.to_vec()),
    ];
    for (mode, code) in cases {
        // The displacement is -0x8000 from the end of the instruction.
        let end = PC + code.len() as u64 - 1;
        let mut fallback = end.wrapping_sub(0x8000);
        if mode != Mode::Long {
            fallback &= 0xFFFF_FFFF;
        }
        let mut pair = Pair::new(mode);
        let base = if mode == Mode::Long { 0 } else { CODE };
        for limit in [0xFFFF, u32::MAX] {
            pair.load(base + PC, &code);
            pair.both(|machine| {
                (machine.cpu.sregs.cs.base, machine.cpu.sregs.cs.limit) = (base, limit);
                (machine.cpu.regs.rip, machine.cpu.regs.rax) = (PC, 1);
            });
            let label = format!("{} {code:02x?} limit {limit:#x}", mode.name());
            let stop = pair.assert_agrees(1, &label);
            // 64-bit code ignores the limit.
            let continues = mode == Mode::Long || fallback <= u64::from(limit);
            let expected = if continues { (fallback, 0) } else { (PC, 1) };
            assert_eq!(stop.retired, u64::from(continues), "{label}");
            let regs = &pair.native.cpu.regs;
            assert_eq!((regs.rip, regs.rax), expected, "{label}");
        }
    }
}

/// A near branch to an offset behind the limit of CS raises #GP itself, whether
/// its target is part of the region or not. Another limit at the same base needs
/// another region.
#[test]
fn near_branches_respect_the_limit_of_the_code_segment() {
    const PC: u64 = 0x1000;
    const LIMIT: u32 = 0x101F;
    /// INC EDX in front of each branch keeps the region going. EAX, the word at
    /// `[EBX]` and the displacements name offset 0x1020 or, with one less, the
    /// last one in the segment.
    const BRANCHES: [(&str, &[u8]); 10] = [
        ("jmp rel8", &[0x42, 0xEB, 0x1D]),
        ("jmp rel32", &[0x42, 0xE9, 0x1A, 0, 0, 0]),
        ("jz rel8", &[0x42, 0x39, 0xC0, 0x74, 0x1B]),
        ("call rel32", &[0x42, 0xE8, 0x1A, 0, 0, 0]),
        ("jecxz", &[0x42, 0xE3, 0x1D]),
        ("jmp eax", &[0x42, 0xFF, 0xE0]),
        ("call eax", &[0x42, 0xFF, 0xD0]),
        ("jmp [ebx]", &[0x42, 0xFF, 0x23]),
        ("call [ebx]", &[0x42, 0xFF, 0x13]),
        ("push eax; ret", &[0x42, 0x50, 0xC3]),
    ];
    let mut pair = Pair::new(Mode::Protected32);
    let mut base = CODE;
    for (name, branch) in BRANCHES {
        // Nothing reports the new code to the CPU.
        base += 0x1000;
        for limit in [LIMIT, LIMIT + 1, u32::MAX, LIMIT] {
            for _ in 0..2 {
                // HLT at every possible target.
                let mut code = [HLT; 0x22];
                code[..branch.len()].copy_from_slice(branch);
                pair.load(base + PC, &code);
                pair.both(|machine| {
                    let data = machine.mode.data();
                    let cpu = &mut machine.cpu;
                    (cpu.sregs.cs.base, cpu.sregs.cs.limit) = (base, limit);
                    (cpu.regs.rip, cpu.regs.rcx) = (PC, 0);
                    (cpu.regs.rax, cpu.regs.rbx) = (PC + 0x20, data);
                    let target = (PC as u32 + 0x20).to_le_bytes();
                    machine
                        .memory
                        .write_slice(&target, GuestAddress(data))
                        .unwrap();
                });
                let label = format!("{name} limit {limit:#x}");
                let stop = pair.assert_agrees(8, &label);
                let faults = limit == LIMIT;
                assert_eq!(
                    stop.reason.contains("GeneralProtection"),
                    faults,
                    "{label}: {stop:?}"
                );
                let rip = pair.native.cpu.regs.rip;
                assert_eq!(rip <= PC + branch.len() as u64, faults, "{label}: {rip:#x}");
            }
        }
    }
}

/// Code runs up to the last byte of the segment. The instruction that begins
/// behind it or crosses the end raises #GP.
#[test]
fn code_behind_the_limit_of_the_code_segment_faults() {
    const PC: u64 = 0x2000;
    let mut pair = Pair::new(Mode::Protected32);
    // INC EDX; MOV ESI, imm32; INC EDX.
    let code = [&[0x42u8; 6][..], &[0xBE, 1, 2, 3, 4], &[0x42; 6]].concat();
    for length in 1..code.len() as u64 {
        for _ in 0..2 {
            pair.load(CODE + PC, &code);
            pair.both(|machine| {
                let cpu = &mut machine.cpu;
                cpu.sregs.cs.base = CODE;
                cpu.sregs.cs.limit = (PC + length - 1) as u32;
                (cpu.regs.rip, cpu.regs.rdx) = (PC, 0);
            });
            let label = format!("{length} bytes");
            let stop = pair.assert_agrees(30, &label);
            assert!(
                stop.reason.contains("GeneralProtection"),
                "{label}: {stop:?}"
            );
            let complete = match length {
                0..6 => length,
                6..11 => 6,
                _ => length - 4,
            };
            assert_eq!(stop.retired, complete, "{label}");
        }
    }
}

/// The interpreter repeats a call of native code that faults, so the first
/// attempt must not leave anything behind.
#[test]
fn interpreter_calls_that_fault_change_nothing() {
    /// Instructions of 32-bit code that access memory at ESP, EBX, ESI or EDI.
    const CALLS: [(&str, &[u8]); 13] = [
        ("popa", &[0x61]),
        ("popa word", &[0x66, 0x61]),
        ("pusha", &[0x60]),
        ("enter 16, 3", &[0xC8, 0x10, 0x00, 0x03]),
        ("bound eax, [ebx]", &[0x62, 0x03]),
        ("les ecx, [ebx]", &[0xC4, 0x0B]),
        ("lss esp, [ebx]", &[0x0F, 0xB2, 0x23]),
        ("pop ds", &[0x1F]),
        ("retf", &[0xCB]),
        ("iret", &[0xCF]),
        ("fldenv [ebx]", &[0xD9, 0x23]),
        ("frstor [ebx]", &[0xDD, 0x23]),
        ("cmpxchg8b [ebx]", &[0x0F, 0xC7, 0x0B]),
    ];
    // Compatibility mode has paging, so that memory has an end.
    let mut pair = Pair::new(Mode::Long);
    let end = pair.native.mode.data() * 2;
    let mut pc = CODE;
    for (name, call) in CALLS {
        // INC EAX; the instruction; INC EDX.
        let code = [&[0x40], call, &[0x42]].concat();
        for distance in 0..120 {
            pair.load(pc, &code);
            pair.both(|machine| {
                let cpu = &mut machine.cpu;
                (cpu.sregs.cs.l, cpu.sregs.cs.db, cpu.sregs.ss.db) = (false, true, true);
                let regs = &mut cpu.regs;
                let address = end - distance;
                (regs.rsp, regs.rbp, regs.rbx) = (address, address, address);
                (regs.rcx, regs.rsi, regs.rdi) = (0x1111, 0x2222, 0x3333);
            });
            pair.assert_agrees(10, &format!("{name} {distance} bytes in front of the end"));
        }
        pc += 0x40;
    }
}

/// A repeated store overwrites itself before it faults. The fault belongs to the
/// instruction that is no longer in memory. The store can also reach the program
/// through another mapping of the last 2 MiB, and it can begin in the page in
/// front of the program.
#[test]
fn string_instructions_that_overwrite_themselves_fault() {
    const PROGRAM: [u64; 2] = [0x40_0000 - 0x20, 0x40_0000 - 0x1000];
    const LAST_PAGES: u64 = 0x20_0000;
    let places = PROGRAM
        .map(|pc| [(pc, 0), (pc, ALIAS - LAST_PAGES)])
        .concat();
    // The interpreter copies long strings itself, and native code the others.
    for count in [0x28, 0x100, 0x1100] {
        // From in front of the program, from its start and from its middle.
        for start in [-0x10i64, 0, 2, 3] {
            // INC EAX; REP STOSB or REP MOVSB; INC EDX.
            for opcode in [0xAA, 0xA4] {
                for &(pc, mapping) in &places {
                    let mut pair = Pair::new(Mode::Long);
                    pair.load(pc, &[0xFF, 0xC0, 0xF3, opcode, 0xFF, 0xC2]);
                    pair.both(|machine| {
                        let source = machine.mode.data();
                        let nops = [0x90; 0x1100];
                        let memory = &machine.memory;
                        memory.write_slice(&nops, GuestAddress(source)).unwrap();
                        let entry = LAST_PAGES | LARGE_PAGE;
                        let address = GuestAddress(ALIAS_ENTRY);
                        memory.write_obj(entry, address).unwrap();
                        let regs = &mut machine.cpu.regs;
                        // The stores put NOPs behind INC EAX.
                        (regs.rax, regs.rcx, regs.rsi) = (0x8F, count, source);
                        regs.rdi = pc.wrapping_add_signed(start) + mapping;
                    });
                    let label = format!(
                        "{opcode:#x} at {pc:#x} from {start}, count {count:#x}, \
                         mapping {mapping:#x}"
                    );
                    let stop = pair.assert_agrees(0x2000, &label);
                    let end = pc.wrapping_add_signed(start) + count;
                    let faults = stop.reason.contains("PageFault");
                    assert!(faults || end <= 0x40_0000, "{label}: {stop:?}");
                }
            }
        }
    }
}

/// The same EIP names different code after the base of CS changes.
#[test]
fn regions_follow_the_base_of_the_code_segment() {
    // JMP main; F: INC EAX or DEC EAX; RET; main: CALL F; HLT.
    fn code(operation: u8) -> [u8; 10] {
        [
            0xEB, 0x02, operation, 0xC3, 0xE8, 0xF9, 0xFF, 0xFF, 0xFF, HLT,
        ]
    }
    const BASES: [u64; 2] = [CODE, CODE + 0x4000];
    let mut pair = Pair::new(Mode::Protected32);
    pair.both(|machine| {
        for (base, operation) in BASES.into_iter().zip([0x40, 0x48]) {
            let base = GuestAddress(base);
            machine.memory.write_slice(&code(operation), base).unwrap();
        }
    });
    for round in 0..6 {
        let base = BASES[round & 1];
        pair.both(|machine| {
            machine.reset_cpu();
            let cpu = &mut machine.cpu;
            cpu.sregs.cs.base = base;
            // The stack segment has its own base, and calls use it.
            cpu.sregs.ss.base = 0x1000;
            (cpu.regs.rip, cpu.regs.rax) = (0, 100);
        });
        let stop = pair.assert_agrees(100, &format!("code at {base:#x}"));
        assert_eq!(stop.retired, 4);
        let expected = if round & 1 == 0 { 101 } else { 99 };
        assert_eq!(pair.native.cpu.regs.rax, expected, "round {round}");
    }
}

/// Data segments with different bases, also as segment overrides.
#[test]
fn accesses_use_the_bases_of_their_segments() {
    // For each segment: ADD EAX, prefix:[EBX + 4]; ADD prefix:[EBX + 8], EAX.
    let mut code = Vec::new();
    for prefix in [
        &[][..],
        &[0x26],
        &[0x2E],
        &[0x36],
        &[0x3E],
        &[0x64],
        &[0x65],
    ] {
        code.extend_from_slice(prefix);
        code.extend_from_slice(&[0x03, 0x43, 0x04]);
        code.extend_from_slice(prefix);
        code.extend_from_slice(&[0x01, 0x43, 0x08]);
    }
    // MOVSD; STOSD; LODS dword FS:[ESI]; PUSH EAX; POP ECX; ADD EAX, [EBP + 4].
    code.extend_from_slice(&[0xA5, 0xAB, 0x64, 0xAD, 0x50, 0x59, 0x03, 0x45, 0x04]);
    let mut pair = Pair::new(Mode::Protected32);
    for _ in 0..2 {
        pair.load(CODE, &code);
        pair.both(|machine| {
            let sregs = &mut machine.cpu.sregs;
            let segments: [&mut Segment; 5] = [
                &mut sregs.ds,
                &mut sregs.es,
                &mut sregs.ss,
                &mut sregs.fs,
                &mut sregs.gs,
            ];
            for (index, segment) in segments.into_iter().enumerate() {
                segment.base = 0x1_0000 * (index as u64 + 1);
            }
        });
        let stop = pair.assert_agrees(100, "segment bases");
        assert_eq!(stop.reason, "end");
    }
}

/// POPF changes flags that native code relies on or only stores.
#[test]
fn popf_changes_of_system_flags_match_the_interpreter() {
    // PUSHFQ; XOR [RSP], RDX; POPFQ; NOP; PUSHFQ; POP RAX; ADD ECX, 1; NOP.
    const BYTES: [u8; 13] = [
        0x9C, 0x48, 0x31, 0x14, 0x24, 0x9D, 0x90, 0x9C, 0x58, 0x83, 0xC1, 0x01, 0x90,
    ];
    let mut pair = Pair::new(Mode::Long);
    // Every defined flag alone and all of them together, without VM.
    let defined = [0, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 18, 19, 20, 21];
    let changes = defined.iter().map(|bit| 1u64 << bit);
    for change in changes.chain([0x3C_7FD5 & !0x100, 0]) {
        for privilege in [0, 3] {
            pair.load(CODE, &BYTES);
            pair.both(|machine| {
                let cpu = &mut machine.cpu;
                cpu.regs.rdx = change;
                cpu.sregs.cs.selector |= privilege;
                cpu.sregs.ss.selector |= privilege;
            });
            let label = format!("POPF change={change:#x} CPL={privilege}");
            pair.assert_agrees(20, &label);
        }
    }
}

/// Address spaces with the same code share its translation.
#[test]
fn translations_move_to_other_address_spaces() {
    const OTHER_PML4: u64 = 0x8000;
    let mut machine = Machine::new(Mode::Long);
    // INC RAX; JMP -5.
    machine.load(&[0x48, 0xFF, 0xC0, 0xEB, 0xFB]);
    let entry: u64 = machine.memory.read_obj(GuestAddress(0x1000)).unwrap();
    machine
        .memory
        .write_obj(entry, GuestAddress(OTHER_PML4))
        .unwrap();
    let cpu = &mut machine.cpu;
    let key = cpu.jit_cache_key(cpu.regs.rip);
    let region = cpu.jit_compile_hot_translation(key, true).unwrap();
    cpu.jit_run_cached_region(&region, 100);
    assert_eq!(cpu.insn_count, 100);

    cpu.sregs.cr3 = OTHER_PML4;
    cpu.mmu.flush_tlb();
    let other = cpu.jit_cache_key(cpu.regs.rip);
    assert_ne!(key, other);
    let reused = cpu.jit_match_translation(other, true).unwrap();
    assert!(Arc::ptr_eq(&region, &reused));
    cpu.jit_run_cached_region(&reused, 100);
    assert_eq!(cpu.insn_count, 200);

    // Different bytes at the address need a new translation.
    let pc = cpu.regs.rip & !0x3F;
    machine
        .memory
        .write_obj(0xC1u8, GuestAddress(pc + 2))
        .unwrap();
    assert!(machine.cpu.jit_match_translation(other, true).is_none());
}

/// Devices and the host store to RAM without the CPU, and nobody counts these
/// stores.
#[test]
fn translations_do_not_return_after_a_store_from_outside_the_cpu() {
    let mut machine = Machine::new(Mode::Long);
    // INC RAX; JMP -5.
    machine.load(&[0x48, 0xFF, 0xC0, 0xEB, 0xFB]);
    let cpu = &mut machine.cpu;
    let entry = cpu.regs.rip;
    let key = cpu.jit_cache_key(entry);
    let region = cpu.jit_compile_hot_translation(key, true).unwrap();
    let reused = cpu.jit_unwritten_translation(key, true).unwrap();
    assert!(Arc::ptr_eq(&region, &reused));

    // INC RCX.
    machine
        .memory
        .write_obj(0xC1u8, GuestAddress(entry + 2))
        .unwrap();
    assert!(machine.cpu.jit_unwritten_translation(key, true).is_none());
}
