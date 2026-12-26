//! Total store order and atomic accesses of native code.

use std::sync::atomic::{AtomicU64, Ordering};

use rax_memory::ordering::HostOrdering;
use rax_state::x86_64::Registers;
use vm_memory::{Bytes, GuestAddress};

use super::super::census::machine::{Machine, Mode};
use super::{programs, region_at_rip, run_region};
use crate::cpu::X86_64Vcpu;

/// MOV EAX, [RBX]; MOV [RBX + 8], EAX; and a jump to itself.
const LOAD_AND_STORE: [u8; 7] = [0x8B, 0x03, 0x89, 0x43, 0x08, 0xEB, 0xFE];

/// Host instructions of the region for `code` under `ordering`.
fn host_code(code: &[u8], ordering: HostOrdering) -> Vec<u32> {
    let mut machine = Machine::new(Mode::Long);
    machine.load(code);
    machine.cpu.mmu.set_host_ordering(ordering);
    let region = region_at_rip(&mut machine.cpu).expect("the program has a region");
    let (base, len) = region.exec.mapping_bounds();
    // SAFETY: the mapping belongs to the region and is readable.
    let bytes = unsafe { std::slice::from_raw_parts(base, len) };
    bytes
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().expect("four bytes")))
        .collect()
}

fn is_ldapr_w(word: u32) -> bool {
    word & 0xFFFF_FC00 == 0xB8BF_C000
}

fn is_stlr_w(word: u32) -> bool {
    word & 0xFFFF_FC00 == 0x889F_FC00
}

/// DMB with any domain and access type.
fn is_dmb(word: u32) -> bool {
    word & 0xFFFF_F0FF == 0xD503_30BF
}

#[test]
fn native_code_orders_accesses_only_if_software_has_to() {
    for ordering in [HostOrdering::Relaxed, HostOrdering::HardwareTso] {
        let code = host_code(&LOAD_AND_STORE, ordering);
        assert!(
            !code
                .iter()
                .any(|word| is_ldapr_w(*word) || is_stlr_w(*word) || is_dmb(*word)),
            "{ordering:?}"
        );
    }
    let code = host_code(&LOAD_AND_STORE, HostOrdering::AcquireRelease);
    assert!(code.iter().any(|word| is_ldapr_w(*word)));
    assert!(code.iter().any(|word| is_stlr_w(*word)));
    let code = host_code(&LOAD_AND_STORE, HostOrdering::Barriers);
    assert!(code.iter().filter(|word| is_dmb(**word)).count() >= 2);
    assert!(
        !code
            .iter()
            .any(|word| is_ldapr_w(*word) || is_stlr_w(*word))
    );
}

#[test]
fn regions_of_different_orderings_do_not_replace_each_other() {
    let mut machine = Machine::new(Mode::Long);
    machine.load(&LOAD_AND_STORE);
    let cpu = &mut machine.cpu;
    let mut keys = Vec::new();
    for ordering in [
        HostOrdering::Relaxed,
        HostOrdering::AcquireRelease,
        HostOrdering::Barriers,
    ] {
        cpu.mmu.set_host_ordering(ordering);
        keys.push(cpu.jit_cache_key(cpu.regs.rip));
    }
    assert!(keys[0] != keys[1] && keys[1] != keys[2] && keys[0] != keys[2]);
    // Code for hardware with total store order needs nothing special.
    cpu.mmu.set_host_ordering(HostOrdering::HardwareTso);
    assert_eq!(cpu.jit_cache_key(cpu.regs.rip), keys[0]);
}

#[test]
fn ordered_programs_match_the_interpreter() {
    let acquire_release: fn(&mut X86_64Vcpu) =
        |cpu| cpu.mmu.set_host_ordering(HostOrdering::AcquireRelease);
    let barriers: fn(&mut X86_64Vcpu) = |cpu| cpu.mmu.set_host_ordering(HostOrdering::Barriers);
    for mode in [Mode::Long, Mode::Protected32] {
        programs::compare_scalar(mode, 300, acquire_release);
        programs::compare_scalar(mode, 300, barriers);
    }
}

/// Shared data of the programs in [`run_concurrently`], which starts as zeros.
const DATA: u64 = 0x20_0000;
const DATA_SIZE: usize = 0x2000;

/// Run two programs at the same time, each in its own CPU, until they reach
/// their last byte, a HLT. The CPUs share the memory, start from `registers`
/// and return their own.
fn run_concurrently(
    programs: [&[u8]; 2],
    ordering: HostOrdering,
    registers: impl Fn(&mut Registers),
) -> (Machine, [Registers; 2]) {
    let first = Machine::new(Mode::Long);
    let memory = &first.memory;
    memory
        .write_slice(&[0; DATA_SIZE], GuestAddress(DATA))
        .unwrap();
    let (mut regs, sregs) = (first.cpu.regs.clone(), &first.cpu.sregs);
    registers(&mut regs);
    let started = AtomicU64::new(0);
    let run = |id: u32, code: &[u8]| {
        let entry = 0x10_0000 + 0x1_0000 * u64::from(id);
        memory.write_slice(code, GuestAddress(entry)).unwrap();
        let mut regs = regs.clone();
        let last = entry + code.len() as u64 - 1;
        let started = &started;
        move || {
            let mut cpu = X86_64Vcpu::new(id, memory.clone());
            regs.rip = entry;
            cpu.regs = regs;
            cpu.sregs = sregs.clone();
            cpu.mmu.set_host_ordering(ordering);
            // The interpreter cannot repeat what the other thread observed.
            cpu.jit_host.verify = false;
            started.fetch_add(1, Ordering::SeqCst);
            while started.load(Ordering::SeqCst) != 2 {
                std::hint::spin_loop();
            }
            while cpu.regs.rip != last {
                if !run_region(&mut cpu, u64::MAX >> 1) {
                    cpu.step().unwrap();
                }
            }
            cpu.regs.clone()
        }
    };
    let [zero, one] = [run(0, programs[0]), run(1, programs[1])];
    let results = std::thread::scope(|scope| {
        [scope.spawn(zero), scope.spawn(one)].map(|thread| thread.join().unwrap())
    });
    (first, results)
}

/// One thread stores to two cache lines in program order, the other one loads
/// from them in the opposite order. Total store order forbids that the second
/// load is older than the first one. Without ordering, Apple CPUs violate this.
fn message_passing_violations(ordering: HostOrdering) -> u64 {
    const ROUNDS: u64 = 400_000;
    const FLAG: u64 = DATA + 0x1080;
    // L: INC RAX; MOV [RBX], RAX; MOV [RCX], RAX; CMP RAX, RDX; JNE L; HLT.
    const WRITER: [u8; 15] = [
        0x48, 0xFF, 0xC0, 0x48, 0x89, 0x03, 0x48, 0x89, 0x01, 0x48, 0x39, 0xD0, 0x75, 0xF2, 0xF4,
    ];
    // L: MOV RAX, [RCX]; MOV RSI, [RBX]; CMP RSI, RAX; ADC RDI, 0; CMP RAX, RDX;
    // JNE L; HLT. RDI counts loads of data that are older than the flag.
    const READER: [u8; 19] = [
        0x48, 0x8B, 0x01, 0x48, 0x8B, 0x33, 0x48, 0x39, 0xC6, 0x48, 0x83, 0xD7, 0x00, 0x48, 0x39,
        0xD0, 0x75, 0xEE, 0xF4,
    ];
    let (_, [_, reader]) = run_concurrently([&WRITER, &READER], ordering, |regs| {
        (regs.rax, regs.rbx, regs.rcx) = (0, DATA, FLAG);
        (regs.rdx, regs.rdi) = (ROUNDS, 0);
    });
    reader.rdi
}

#[test]
fn ordered_native_code_passes_messages_in_program_order() {
    println!(
        "[ordering] violations without ordering: {}",
        message_passing_violations(HostOrdering::Relaxed)
    );
    for ordering in [HostOrdering::AcquireRelease, HostOrdering::Barriers] {
        assert_eq!(message_passing_violations(ordering), 0, "{ordering:?}");
    }
}

#[test]
fn concurrent_atomic_additions_lose_no_update() {
    const ROUNDS: u64 = 200_000;
    // L: XOR EAX, EAX; CMPNOXADD [RBX], RAX, RCX; LOCK ADD [RBX + 8], RCX;
    // DEC RDX; JNZ L; HLT. A difference to zero never overflows, so CMPNOXADD
    // always adds.
    const CODE: [u8; 18] = [
        0x31, 0xC0, 0xC4, 0xE2, 0xF1, 0xE1, 0x03, 0xF0, 0x48, 0x01, 0x4B, 0x08, 0x48, 0xFF, 0xCA,
        0x75, 0xEF, 0xF4,
    ];
    let (machine, _) = run_concurrently([&CODE, &CODE], HostOrdering::AcquireRelease, |regs| {
        (regs.rbx, regs.rcx, regs.rdx) = (DATA, 1, ROUNDS);
    });
    for address in [DATA, DATA + 8] {
        let sum: u64 = machine.memory.read_obj(GuestAddress(address)).unwrap();
        assert_eq!(sum, 2 * ROUNDS, "{address:#x}");
    }
}
