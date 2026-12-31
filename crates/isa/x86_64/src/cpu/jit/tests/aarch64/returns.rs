//! Near returns to the code behind their calls, in the region with the call.

use vm_memory::{Bytes, GuestAddress};

use super::super::super::profile::InsnClass;
use super::super::census::machine::Mode;
use super::{HLT, Pair, execute, host_code, region_at_rip, run_region};

const CODE: u64 = 0x10_0000;

/// ADDPS XMM0, XMM1.
const ADDPS: [u8; 3] = [0x0F, 0x58, 0xC1];
/// Number of bytes of CALL rel32.
const CALL_LENGTH: usize = 5;
/// Instructions of one level of [`recursion`] without vector code.
const LEVEL: u64 = 7;

/// CALL to the offset `target` from the offset `position`.
fn call(position: usize, target: usize) -> [u8; CALL_LENGTH] {
    let distance = target.wrapping_sub(position + CALL_LENGTH) as u32;
    let [a, b, c, d] = distance.to_le_bytes();
    [0xE8, a, b, c, d]
}

/// Two functions that call each other EDI times, one or both with vector code
/// behind the call, and the offset of a call to the first one. The code is the
/// same in 32-bit and in 64-bit mode.
fn recursion(vectors: [bool; 2]) -> (Vec<u8>, usize) {
    /// INC EAX; TEST EDI, EDI; JZ; DEC EDI.
    const FRONT: usize = 8;
    /// ADC EBX, EAX uses the flags of the callee.
    const ADD: [u8; 2] = [0x11, 0xC3];
    let extra = vectors.map(|is_used| if is_used { &ADDPS[..] } else { &[] });
    let length = |code: &[u8]| FRONT + CALL_LENGTH + ADD.len() + code.len() + 1;
    let starts = [0, length(extra[0])];
    let mut code = Vec::new();
    for (index, extra) in extra.into_iter().enumerate() {
        let skipped = (CALL_LENGTH + ADD.len() + extra.len() + 2) as u8;
        code.extend_from_slice(&[0xFF, 0xC0, 0x85, 0xFF, 0x74, skipped, 0xFF, 0xCF]);
        code.extend_from_slice(&call(code.len(), starts[1 - index]));
        code.extend_from_slice(&ADD);
        code.extend_from_slice(extra);
        code.push(0xC3);
    }
    let main = code.len();
    code.extend_from_slice(&call(main, 0));
    (code, main)
}

fn load_recursion(pair: &mut Pair, vectors: [bool; 2], depth: u64) {
    let (code, main) = recursion(vectors);
    pair.load(CODE, &code);
    pair.both(|machine| {
        let regs = &mut machine.cpu.regs;
        (regs.rip, regs.rdi) = (CODE + main as u64, depth);
        (regs.rax, regs.rbx) = (0, 0xFFFF_FF00);
        regs.xmm[0] = [0x3F80_0000_3F80_0000; 2];
        regs.xmm[1] = [0x3E80_0000_3F00_0000; 2];
    });
}

/// More calls than the return table has entries, and returns between regions
/// that keep different state in host registers.
#[test]
fn deep_recursion_agrees_with_the_interpreter() {
    for mode in [Mode::Long, Mode::Protected32] {
        for vectors in [[false; 2], [false, true], [true, false], [true; 2]] {
            let mut pair = Pair::new(mode);
            for depth in [0, 1, 2, 5, 1023, 1024, 1025, 1500] {
                for round in 0..2 {
                    load_recursion(&mut pair, vectors, depth);
                    let label = format!("{mode:?} {vectors:?} depth {depth} round {round}");
                    let stop = pair.assert_agrees(20_000, &label);
                    assert_eq!(stop.reason, "end", "{label}");
                }
            }
        }
    }
}

/// The returns of a recursion have no backward edge between them.
#[test]
fn every_budget_stops_between_two_returns() {
    const DEPTH: u64 = 9;
    for vectors in [[false; 2], [true, false]] {
        let mut pair = Pair::new(Mode::Long);
        for budget in 1..(DEPTH + 1) * (LEVEL + 1) {
            load_recursion(&mut pair, vectors, DEPTH);
            let label = format!("{vectors:?} budget {budget}");
            let stop = pair.assert_agrees(budget, &label);
            assert!(stop.retired <= budget, "{label}: {stop:?}");
        }
    }
}

#[test]
fn a_recursion_stays_in_native_code() {
    const DEPTH: u64 = 100;
    let mut pair = Pair::new(Mode::Long);
    // Verified runs are shorter.
    pair.native.cpu.jit_host.verify = false;
    for _ in 0..3 {
        load_recursion(&mut pair, [false; 2], DEPTH);
        execute(&mut pair.native, 10_000, true);
    }
    load_recursion(&mut pair, [false; 2], DEPTH);
    let cpu = &mut pair.native.cpu;
    let (before, calls) = (cpu.insn_count, cpu.jit_host.interpreter_calls);
    assert!(run_region(cpu, 10_000));
    let retired = cpu.insn_count - before;
    assert!(retired >= DEPTH * LEVEL, "one entry retired {retired}");
    assert_eq!(cpu.jit_host.interpreter_calls, calls);
}

/// The return address decides, not the call that has used the stack slot.
#[test]
fn a_function_that_changes_its_return_address_returns_there() {
    // Main: CALL f; INC EBX; join: DEC ECX; JNZ main; HLT. Other: ADD EBX, 100h;
    // JMP join. f: LEA RAX, [other]; TEST CL, 1; CMOVZ RAX, [RSP]; MOV [RSP], RAX;
    // RET.
    const BYTES: [u8; 40] = [
        0xE8, 0x0F, 0, 0, 0, 0xFF, 0xC3, 0xFF, 0xC9, 0x75, 0xF5, 0xF4, // main
        0x81, 0xC3, 0, 1, 0, 0, 0xEB, 0xF3, // other
        0x48, 0x8D, 0x05, 0xF1, 0xFF, 0xFF, 0xFF, 0xF6, 0xC1, 1, // f
        0x48, 0x0F, 0x44, 0x04, 0x24, 0x48, 0x89, 0x04, 0x24, 0xC3,
    ];
    const PASSES: u64 = 50;
    let mut pair = Pair::new(Mode::Long);
    for round in 0..2 {
        pair.load(CODE, &BYTES);
        pair.both(|machine| (machine.cpu.regs.rcx, machine.cpu.regs.rbx) = (PASSES, 0));
        let label = format!("round {round}");
        let stop = pair.assert_agrees(10_000, &label);
        assert_eq!(stop.reason, "end", "{label}");
        let expected = PASSES / 2 * 0x101;
        assert_eq!(pair.native.cpu.regs.rbx, expected, "{label}");
    }
}

/// The callee changes the instruction to which it returns.
#[test]
fn a_return_finds_code_that_the_callee_has_changed() {
    // Main: CALL f; MOV EAX, 1; ADD EBX, EAX; DEC ECX; JNZ main; HLT. f: ADD DWORD
    // PTR [immediate of the MOV], 1; RET.
    const BYTES: [u8; 25] = [
        0xE8, 0x0C, 0, 0, 0, 0xB8, 1, 0, 0, 0, 0x01, 0xC3, 0xFF, 0xC9, 0x75, 0xF0,
        0xF4, // main
        0x83, 0x05, 0xEE, 0xFF, 0xFF, 0xFF, 1, 0xC3, // f
    ];
    const PASSES: u64 = 60;
    let mut pair = Pair::new(Mode::Long);
    pair.load(CODE, &BYTES);
    pair.both(|machine| (machine.cpu.regs.rcx, machine.cpu.regs.rbx) = (PASSES, 0));
    let stop = pair.assert_agrees(10_000, "changed code");
    assert_eq!(stop.reason, "end");
    let expected: u64 = (2..PASSES + 2).sum();
    assert_eq!(pair.native.cpu.regs.rbx, expected);
}

/// The host changes the code of the caller while the guest is in the callee, so
/// that the region with the call is gone when the callee returns.
#[test]
fn a_return_does_not_reach_a_region_that_has_been_dropped() {
    // CALL f; INC EBX; HLT. f: 100 times INC EAX; RET.
    const RETURN: u64 = CODE + CALL_LENGTH as u64;
    let mut bytes = call(0, 0x40).to_vec();
    bytes.extend_from_slice(&[0xFF, 0xC3, 0xF4]);
    bytes.resize(0x40, 0x90);
    for _ in 0..100 {
        bytes.extend_from_slice(&[0xFF, 0xC0]);
    }
    bytes.push(0xC3);
    let mut pair = Pair::new(Mode::Long);
    for round in 0..3 {
        pair.load(CODE, &bytes);
        pair.both(|machine| (machine.cpu.regs.rax, machine.cpu.regs.rbx) = (0, 0));
        // A run that ends in the callee, or in front of it.
        execute(&mut pair.native, 90, true);
        execute(&mut pair.direct, 90, false);
        // DEC EBX.
        pair.both(|machine| {
            machine
                .memory
                .write_slice(&[0xFF, 0xCB], GuestAddress(RETURN))
                .unwrap();
            machine.cpu.invalidate_code_page(CODE);
        });
        let label = format!("round {round}");
        let stop = pair.assert_agrees(1000, &label);
        assert_eq!(stop.reason, "end", "{label}");
        assert_eq!(pair.native.cpu.regs.rbx, 0xFFFF_FFFF, "{label}");
    }
}

/// Host registers hold the vector state of a caller while a callee without vector
/// code runs, unless the callee needs the runtime.
#[test]
fn callees_without_vector_code_keep_the_vector_state() {
    const PASSES: u64 = 40;
    // The runtime runs all callees except the first one.
    let callees: [(&str, &[u8]); 5] = [
        ("inc eax", &[0xFF, 0xC0]),
        ("smsw eax", &[0x0F, 0x01, 0xE0]),
        ("fxsave [rbx]", &[0x0F, 0xAE, 0x03]),
        ("fxrstor [rbx]", &[0x0F, 0xAE, 0x0B]),
        (
            "test edi, 1; jz over; smsw eax; over:",
            &[0xF7, 0xC7, 1, 0, 0, 0, 0x74, 3, 0x0F, 0x01, 0xE0],
        ),
    ];
    for (name, callee) in callees {
        // ADDPS; CALL f; ADDPS; DEC EDI; JNZ start.
        let start = [
            &ADDPS[..],
            &call(3, 0x40),
            &ADDPS,
            &[0xFF, 0xCF, 0x75, 0xF1],
        ]
        .concat();
        let mut code = start;
        code.push(HLT);
        code.resize(0x40, 0x90);
        code.extend_from_slice(callee);
        code.push(0xC3);
        let mut pair = Pair::new(Mode::Long);
        for round in 0..3 {
            pair.load(CODE, &code);
            pair.both(|machine| {
                let regs = &mut machine.cpu.regs;
                regs.rdi = PASSES;
                regs.xmm[0] = [0x3F80_0000_3F80_0000; 2];
                regs.xmm[1] = [0x3E80_0000_3F00_0000; 2];
                // An image for FXRSTOR.
                let mut image = [0u8; 512];
                image[24..28].copy_from_slice(&0x1F80u32.to_le_bytes());
                image[160..176].copy_from_slice(&[0x3F; 16]);
                let place = GuestAddress(regs.rbx);
                machine.memory.write_slice(&image, place).unwrap();
            });
            let label = format!("{name}, round {round}");
            let stop = pair.assert_agrees(10_000, &label);
            assert_eq!(stop.reason, "end", "{label}");
        }
    }
}

/// A function often has vector code in a branch that it rarely takes.
#[test]
fn only_vector_code_that_runs_loads_the_vector_state() {
    // TEST EDI, EDI; JZ over; ADDPS; over: INC EAX.
    let branch = [&[0x85, 0xFF, 0x74, 3][..], &ADDPS, &[0xFF, 0xC0, HLT]].concat();
    // INC EAX; start: ADDPS; DEC EDI; JNZ start.
    let repeated = [&[0xFF, 0xC0][..], &ADDPS, &[0xFF, 0xCF, 0x75, 0xF9, HLT]].concat();
    // start: ADDPS; CALL f; DEC EDI; JNZ start; HLT; f: INC EAX; RET.
    let call = [
        &ADDPS[..],
        &call(3, 13),
        &[0xFF, 0xCF, 0x75, 0xF4, HLT, 0xFF, 0xC0, 0xC3],
    ]
    .concat();
    let mut pair = Pair::new(Mode::Long);
    // Verified runs are shorter.
    pair.native.cpu.jit_host.verify = false;
    for (name, code, passes, loads) in [
        ("branch over", &branch, 0, 0),
        ("branch", &branch, 1, 1),
        ("loop", &repeated, 100, 1),
        ("loop with a call", &call, 100, 1),
    ] {
        pair.load(CODE, code);
        pair.native.cpu.invalidate_code_page(CODE);
        // The first pass compiles the callee.
        for expected in [None, Some(loads)] {
            pair.both(|machine| {
                let regs = &mut machine.cpu.regs;
                (regs.rip, regs.rdi) = (CODE, passes);
            });
            let before = pair.native.cpu.jit_host.vector_entries;
            let stop = pair.assert_agrees(1000, name);
            assert_eq!(stop.reason, "end", "{name}");
            if let Some(expected) = expected {
                let entries = pair.native.cpu.jit_host.vector_entries - before;
                assert_eq!(entries, expected, "{name}");
            }
        }
    }
}

/// The host predicts where a return goes from its last call. A host call without
/// a return would make it wrong for the callers of the current function.
#[test]
fn only_code_that_returns_uses_a_host_call() {
    // BL. The functions of the runtime are behind BLR.
    let is_call = |word: &u32| word & 0xFC00_0000 == 0x9400_0000;
    let mut pair = Pair::new(Mode::Long);
    for (name, code, class) in [
        ("cpuid", &[0x0F, 0xA2][..], InsnClass::Helper),
        ("syscall", &[0x0F, 0x05], InsnClass::Native),
        ("sysretq", &[0x48, 0x0F, 0x07], InsnClass::Native),
        ("iretq", &[0x48, 0xCF], InsnClass::Native),
    ] {
        pair.load(CODE, code);
        let cpu = &mut pair.native.cpu;
        cpu.invalidate_code_page(CODE);
        let region = region_at_rip(cpu).unwrap();
        assert_eq!(region.profile.class_at(CODE), Some(class), "{name}");
        let returns = class == InsnClass::Helper;
        // One call at the entry of the region is that of the routine that looks at
        // the budget.
        let calls = host_code(&region).into_iter().filter(is_call);
        assert_eq!(calls.count() > 1, returns, "{name}");
    }
}

#[test]
fn the_code_behind_a_call_belongs_to_the_region() {
    let mut pair = Pair::new(Mode::Long);
    // CALL +0x40; INC EBX; HLT.
    pair.load(CODE, &[&call(0, 0x40)[..], &[0xFF, 0xC3]].concat());
    let region = region_at_rip(&mut pair.native.cpu).unwrap();
    let class = |offset: u64| region.profile.class_at(CODE + offset);
    assert_eq!(class(0), Some(InsnClass::Native));
    assert_eq!(class(CALL_LENGTH as u64), Some(InsnClass::Native));
    // The callee is no part of it.
    assert_eq!(class(0x40), None);
}
