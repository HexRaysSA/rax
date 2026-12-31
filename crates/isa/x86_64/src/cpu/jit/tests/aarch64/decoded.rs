//! Instructions that the runtime completes. It has decoded them when it compiled
//! the region.

use rax_contracts::VcpuExit;
use vm_memory::{Bytes, GuestAddress, GuestMemory};

use super::super::super::profile::InsnClass;
use super::super::census::machine::{Machine, Mode};
use super::{HLT, Pair, execute, region_at_rip, run_region};

const CODE: u64 = 0x10_0000;
const PASSES: u64 = 20;
const LIMIT: u64 = 10_000;

/// System instructions that do not end the run of the CPU, with what they need
/// in front of them. RBX is the address of a buffer with 64-byte alignment.
const INSTRUCTIONS: [(&str, &[u8]); 24] = [
    (
        "mov eax, 1; push rbx; cpuid; pop rbx",
        &[0xB8, 1, 0, 0, 0, 0x53, 0x0F, 0xA2, 0x5B],
    ),
    ("rdtsc", &[0x0F, 0x31]),
    ("rdtscp", &[0x0F, 0x01, 0xF9]),
    ("invlpg [rbx]", &[0x0F, 0x01, 0x3B]),
    ("sgdt [rbx]", &[0x0F, 0x01, 0x03]),
    ("sidt [rbx]", &[0x0F, 0x01, 0x0B]),
    (
        "sgdt [rbx]; lgdt [rbx]",
        &[0x0F, 0x01, 0x03, 0x0F, 0x01, 0x13],
    ),
    ("smsw eax", &[0x0F, 0x01, 0xE0]),
    ("smsw eax; lmsw ax", &[0x0F, 0x01, 0xE0, 0x0F, 0x01, 0xF0]),
    ("sldt eax", &[0x0F, 0x00, 0xC0]),
    ("str eax", &[0x0F, 0x00, 0xC8]),
    ("verr cx", &[0x0F, 0x00, 0xE1]),
    ("verw cx", &[0x0F, 0x00, 0xE9]),
    ("lar eax, ecx", &[0x0F, 0x02, 0xC1]),
    ("lsl eax, ecx", &[0x0F, 0x03, 0xC1]),
    ("xor ecx, ecx; xgetbv", &[0x31, 0xC9, 0x0F, 0x01, 0xD0]),
    ("clts", &[0x0F, 0x06]),
    (
        "mov rax, cr3; mov cr3, rax",
        &[0x0F, 0x20, 0xD8, 0x0F, 0x22, 0xD8],
    ),
    (
        "mov rax, cr0; mov cr0, rax",
        &[0x0F, 0x20, 0xC0, 0x0F, 0x22, 0xC0],
    ),
    (
        "mov rax, dr7; mov dr6, rcx",
        &[0x0F, 0x21, 0xF8, 0x0F, 0x23, 0xF1],
    ),
    (
        "fxsave [rbx]; fxrstor [rbx]",
        &[0x0F, 0xAE, 0x03, 0x0F, 0xAE, 0x0B],
    ),
    (
        "or eax, -1; or edx, -1; xsave [rbx]; xrstor [rbx]",
        &[
            0x83, 0xC8, 0xFF, 0x83, 0xCA, 0xFF, 0x0F, 0xAE, 0x23, 0x0F, 0xAE, 0x2B,
        ],
    ),
    (
        "mov rbp, rsp; enter 16, 2; leave",
        &[0x48, 0x89, 0xE5, 0xC8, 0x10, 0, 2, 0xC9],
    ),
    ("xor eax, eax; mov es, eax", &[0x31, 0xC0, 0x8E, 0xC0]),
];

/// ADDPS XMM0, XMM1.
const ADDPS: [u8; 3] = [0x0F, 0x58, 0xC1];
/// XOR EAX, EAX; XOR ECX, ECX; XOR EDX, EDX: what depends on the time.
const CLEAR: [u8; 6] = [0x31, 0xC0, 0x31, 0xC9, 0x31, 0xD2];

/// `body` in a loop of EDI passes. With `vectors`, vector registers have values
/// that the instructions around it use.
fn looped(body: &[u8], vectors: bool) -> Vec<u8> {
    let around: &[u8] = if vectors { &ADDPS } else { &[] };
    let mut code = [around, body, around, &CLEAR, &[0xFF, 0xCF]].concat();
    let distance = (code.len() + 2) as u8;
    code.extend([0x75, distance.wrapping_neg()]);
    code
}

fn set_up(machine: &mut Machine) {
    let regs = &mut machine.cpu.regs;
    regs.rdi = PASSES;
    regs.xmm[0] = [0x3F80_0000_4000_0000, 0x4040_0000_4080_0000];
    regs.xmm[1] = [0x3E80_0000_3F00_0000; 2];
    regs.xmm[15] = [0x1234_5678_9ABC_DEF0, 0x0FED_CBA9_8765_4321];
    regs.ymm_high[0] = [5, 6];
    // XSAVE keeps the reserved bytes of its header, and XRSTOR refuses them if
    // they are not zero.
    let header = GuestAddress(regs.rbx + 512);
    machine.memory.write_slice(&[0; 64], header).unwrap();
}

/// Replace the code of the last program.
fn load(pair: &mut Pair, code: &[u8]) {
    pair.load(CODE, code);
    pair.both(|machine| {
        machine.cpu.invalidate_code_page(CODE);
        set_up(machine);
    });
}

fn enter_user_mode(machine: &mut Machine) {
    let sregs = &mut machine.cpu.sregs;
    sregs.cs.selector |= 3;
    sregs.ss.selector |= 3;
}

#[test]
fn system_instructions_need_no_interpreter() {
    let mut pair = Pair::new(Mode::Long);
    for (name, body) in INSTRUCTIONS {
        for vectors in [false, true] {
            let code = looped(body, vectors);
            for round in 0..2 {
                load(&mut pair, &code);
                pair.native.cpu.jit_host.verify = false;
                let calls = pair.native.cpu.jit_host.interpreter_calls;
                let label = format!("{name}, vectors {vectors}, round {round}");
                let stop = pair.assert_agrees(LIMIT, &label);
                assert_eq!(stop.reason, "end", "{label}");
                // Accesses that miss the TLB are not this module's concern.
                if round == 1 {
                    let calls = pair.native.cpu.jit_host.interpreter_calls - calls;
                    assert!(calls <= 1, "{label}: {calls}");
                }
            }
        }
    }
}

/// Without a descriptor table the exceptions stop the CPU, and the state in
/// front of the instruction shows.
#[test]
fn system_instructions_fault_like_in_the_interpreter() {
    let mut pair = Pair::new(Mode::Long);
    let mut faults = 0;
    for (name, body) in INSTRUCTIONS {
        for vectors in [false, true] {
            load(&mut pair, &looped(body, vectors));
            pair.both(enter_user_mode);
            let label = format!("{name}, vectors {vectors}");
            let stop = pair.assert_agrees(LIMIT, &label);
            faults += u32::from(stop.reason != "end");
        }
    }
    assert!(faults >= 10, "{faults}");
}

/// Without CR4.DE, DR4 and DR5 are DR6 and DR7, which the runtime reads. These
/// values enable no breakpoint.
fn set_debug_registers(machine: &mut Machine) {
    let sregs = &mut machine.cpu.sregs;
    (sregs.dr6, sregs.dr7) = (0x28, 0x300);
}

/// The store changes the instruction behind it, a read of DR4 or DR5, in each
/// pass.
#[test]
fn a_changed_instruction_is_decoded_again() {
    // XOR BYTE PTR [modrm], 8; MOV RAX, DR4 or DR5; ADD EBX, EAX; DEC EDI; JNZ.
    const BYTES: [u8; 16] = [
        0x80, 0x35, 0x02, 0, 0, 0, 0x08, 0x0F, 0x21, 0xE8, 0x01, 0xC3, 0xFF, 0xCF, 0x75, 0xF0,
    ];
    let mut pair = Pair::new(Mode::Long);
    pair.load(CODE, &BYTES);
    pair.both(|machine| {
        set_debug_registers(machine);
        let regs = &mut machine.cpu.regs;
        (regs.rdi, regs.rbx) = (PASSES, 0);
    });
    let stop = pair.assert_agrees(LIMIT, "changed instruction");
    assert_eq!(stop.reason, "end");
    assert_eq!(pair.native.cpu.regs.rbx, PASSES / 2 * 0x328);
}

/// The host changes the page of the instruction between two runs.
#[test]
fn an_instruction_in_a_changed_page_is_decoded_again() {
    let mut pair = Pair::new(Mode::Long);
    // INC EDX; MOV RAX, DR4, then INC EDX; MOV RAX, DR5.
    pair.load(CODE, &[0xFF, 0xC2, 0x0F, 0x21, 0xE0]);
    pair.both(set_debug_registers);
    pair.assert_agrees(LIMIT, "first");
    assert_eq!(pair.native.cpu.regs.rax, 0x28);
    pair.both(|machine| {
        let slot = GuestAddress(CODE + 4);
        machine.memory.write_slice(&[0xE8], slot).unwrap();
        machine.cpu.invalidate_code_page(CODE);
        machine.cpu.regs.rip = CODE;
    });
    pair.assert_agrees(LIMIT, "second");
    assert_eq!(pair.native.cpu.regs.rax, 0x300);
}

/// HLT and port I/O end the run of the CPU with their exit.
#[test]
fn an_instruction_can_end_the_run() {
    // HLT, and INC ECX; OUT 80h, AL.
    for (code, count) in [(&[HLT][..], 1), (&[0xFF, 0xC1, 0xE6, 0x80], 2)] {
        let mut machine = Machine::new(Mode::Long);
        machine.cpu.jit_host.verify = false;
        let place = GuestAddress(CODE);
        machine.memory.write_slice(code, place).unwrap();
        machine.cpu.regs.rip = CODE;
        let region = region_at_rip(&mut machine.cpu).unwrap();
        let end = CODE + code.len() as u64;
        let last = end - if code == [HLT] { 1 } else { 2 };
        assert_eq!(region.profile.class_at(last), Some(InsnClass::Helper));

        // The region goes on behind the instruction with zeros.
        assert!(run_region(&mut machine.cpu, 1000), "{code:02x?}");
        let cpu = &mut machine.cpu;
        let exit = cpu.jit_callout_exit.take();
        assert!(
            matches!(exit, Some(VcpuExit::Hlt | VcpuExit::IoOut { .. })),
            "{exit:?}"
        );
        assert_eq!(cpu.halted, matches!(exit, Some(VcpuExit::Hlt)));
        assert_eq!((cpu.regs.rip, cpu.insn_count), (end, count));
        assert_eq!(cpu.jit_host.interpreter_calls, 0);
    }
}

/// The last bytes of the window can hide a part of an instruction, so the
/// interpreter fetches it.
#[test]
fn an_instruction_at_the_end_of_memory_runs() {
    let mut machine = Machine::new(Mode::Long);
    let start = machine.memory.last_addr().0 + 1 - 4;
    // INC ECX; SLDT with its last byte behind the memory.
    let code = [0xFF, 0xC1, 0x0F, 0x00];
    machine
        .memory
        .write_slice(&code, GuestAddress(start))
        .unwrap();
    machine.reset_cpu();
    machine.cpu.regs.rip = start;
    let stop = execute(&mut machine, 10, true);
    let rip = machine.cpu.regs.rip;
    assert_eq!((stop.retired, rip), (1, start + 2), "{stop:?}");
}
