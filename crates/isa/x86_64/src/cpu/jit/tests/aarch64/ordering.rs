//! Total store order and atomic accesses of native code.

use std::sync::atomic::{AtomicU64, Ordering};

use rax_memory::ordering::{HostOrdering, host_supports_lrcpc};
use rax_state::x86_64::Registers;
use vm_memory::{Bytes, GuestAddress};

use super::super::census::machine::{Machine, Mode};
use super::{HLT, programs, region_at_rip, run_region};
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
    if host_supports_lrcpc() {
        let code = host_code(&LOAD_AND_STORE, HostOrdering::AcquireRelease);
        assert!(code.iter().any(|word| is_ldapr_w(*word)));
        assert!(code.iter().any(|word| is_stlr_w(*word)));
    }
    // A host without FEAT_LRCPC has barriers for both.
    for ordering in [HostOrdering::AcquireRelease, HostOrdering::Barriers] {
        let has_barriers = ordering == HostOrdering::Barriers || !host_supports_lrcpc();
        if has_barriers {
            let code = host_code(&LOAD_AND_STORE, ordering);
            assert!(code.iter().filter(|word| is_dmb(**word)).count() >= 2);
            assert!(
                !code
                    .iter()
                    .any(|word| is_ldapr_w(*word) || is_stlr_w(*word))
            );
        }
    }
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
        HostOrdering::HardwareTso,
    ] {
        cpu.mmu.set_host_ordering(ordering);
        let key = cpu.jit_cache_key(cpu.regs.rip);
        assert!(!keys.contains(&key), "{ordering:?}");
        keys.push(key);
    }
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
    run_concurrently_in(true, programs, ordering, registers)
}

/// [`run_concurrently`] in native code or in the interpreter.
fn run_concurrently_in(
    native: bool,
    programs: [&[u8]; 2],
    ordering: HostOrdering,
    registers: impl Fn(&mut Registers),
) -> (Machine, [Registers; 2]) {
    /// All state components of [`Machine`].
    const VECTOR_STATE: u64 = 0x2E7;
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
            cpu.xcr0 |= VECTOR_STATE;
            cpu.mmu.set_host_ordering(ordering);
            // The interpreter cannot repeat what the other thread observed.
            cpu.jit_host.verify = false;
            started.fetch_add(1, Ordering::SeqCst);
            while started.load(Ordering::SeqCst) != 2 {
                std::hint::spin_loop();
            }
            let mut steps = 0_u64;
            while cpu.regs.rip != last {
                if !native || !run_region(&mut cpu, u64::MAX >> 1) {
                    cpu.step().unwrap();
                    steps += 1;
                }
            }
            // On a busy host, one program can end before the other one starts,
            // which then has a single pass and its first step.
            assert!(
                !native || steps <= 1 + cpu.insn_count / 8,
                "the interpreter ran {steps} of {} instructions of program {id}",
                cpu.insn_count
            );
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

/// First variable of the programs below, whose address is in RBX.
const FIRST: u64 = DATA;
/// Second variable, whose address is in RCX.
const SECOND: u64 = DATA + 0x1080;
/// 32 private bytes of each program, whose address is in R11.
const SCRATCH: [u64; 2] = [DATA + 0x800, DATA + 0x1800];

/// Code for a store of RAX to the address in RBX (3) or RCX (1), which can
/// change RSI, RDI, R10, RSP, XMM0, XMM1, K1 and the scratch memory of the
/// program. The variable contained RAX - 1 before.
type Store = fn(u8) -> Vec<u8>;

/// Code for a load to RAX (0) or RSI (6), the first operand, from the address
/// in RBX or RCX. It can change the same registers as a store, but not RAX if
/// it loads to RSI.
type Load = fn(u8, u8) -> Vec<u8>;

/// MOVQ XMM0, RAX.
const TO_VECTOR: [u8; 5] = [0x66, 0x48, 0x0F, 0x6E, 0xC0];
/// PCMPEQD XMM1, XMM1.
const ALL_ONES: [u8; 4] = [0x66, 0x0F, 0x76, 0xC9];
/// KXNORW K1, K1, K1.
const ALL_ELEMENTS: [u8; 4] = [0xC5, 0xF4, 0x46, 0xC9];
/// MOV [R11], RAX.
const TO_SCRATCH: [u8; 3] = [0x49, 0x89, 0x03];
/// MOV R10, RCX; MOV ECX, 4 and MOV RCX, R10.
const COUNT_OF_FOUR: [u8; 8] = [0x49, 0x89, 0xCA, 0xB9, 4, 0, 0, 0];
const RESTORE_RCX: [u8; 3] = [0x4C, 0x89, 0xD1];

/// MOVQ `to`, XMM0.
fn from_vector(to: u8) -> [u8; 5] {
    [0x66, 0x48, 0x0F, 0x7E, 0xC0 | to]
}

/// MOV `to`, [R11].
fn from_scratch(to: u8) -> [u8; 3] {
    [0x49, 0x8B, 0x03 | to << 3]
}

/// MOV `to`, `from` for registers without an extension.
fn copy(to: u8, from: u8) -> [u8; 3] {
    [0x48, 0x89, 0xC0 | from << 3 | to]
}

const RSP: u8 = 4;
const RSI: u8 = 6;
const RDI: u8 = 7;

const STORES: [(&str, Store); 17] = [
    ("MOV", |base| vec![0x48, 0x89, base]),
    ("INC", |base| vec![0x48, 0xFF, base]),
    ("LOCK INC", |base| vec![0xF0, 0x48, 0xFF, base]),
    ("XCHG", |base| {
        [&copy(RSI, 0)[..], &[0x48, 0x87, 0x30 | base]].concat()
    }),
    // LEA RSP, [base + 8]; PUSH RAX.
    ("PUSH", |base| vec![0x48, 0x8D, 0x60 | base, 8, 0x50]),
    // BSWAP RSI; MOVBE [base], RSI.
    ("MOVBE", |base| {
        let store = [0x48, 0x0F, 0xCE, 0x48, 0x0F, 0x38, 0xF1, 0x30 | base];
        [&copy(RSI, 0)[..], &store].concat()
    }),
    ("STOSQ", |base| {
        [&copy(RDI, base)[..], &[0x48, 0xAB]].concat()
    }),
    ("REP STOSQ", |base| {
        let store = [0xF3, 0x48, 0xAB];
        [&copy(RDI, base)[..], &COUNT_OF_FOUR, &store, &RESTORE_RCX].concat()
    }),
    // MOV RSI, R11.
    ("MOVSQ", |base| {
        let from = [0x4C, 0x89, 0xDE];
        [&TO_SCRATCH[..], &from, &copy(RDI, base), &[0x48, 0xA5]].concat()
    }),
    ("REP MOVSQ", |base| {
        let from = [0x4C, 0x89, 0xDE];
        let store = [0xF3, 0x48, 0xA5];
        let operands = [&TO_SCRATCH[..], &from, &copy(RDI, base)].concat();
        [&operands[..], &COUNT_OF_FOUR, &store, &RESTORE_RCX].concat()
    }),
    // FILD QWORD PTR [R11]; FISTP QWORD PTR [base].
    ("FISTP", |base| {
        [&TO_SCRATCH[..], &[0x41, 0xDF, 0x2B, 0xDF, 0x38 | base]].concat()
    }),
    ("MOVQ", |base| {
        [&TO_VECTOR[..], &[0x66, 0x0F, 0xD6, base]].concat()
    }),
    ("MOVUPS", |base| {
        [&TO_VECTOR[..], &[0x0F, 0x11, base]].concat()
    }),
    ("VMOVUPS YMM", |base| {
        [&TO_VECTOR[..], &[0xC5, 0xFC, 0x11, base]].concat()
    }),
    ("VMOVUPS ZMM", |base| {
        [&TO_VECTOR[..], &[0x62, 0xF1, 0x7C, 0x48, 0x11, base]].concat()
    }),
    ("VMASKMOVPS", |base| {
        let store = [0xC4, 0xE2, 0x71, 0x2E, base];
        [&TO_VECTOR[..], &ALL_ONES, &store].concat()
    }),
    // VMOVDQU64 [base]{K1}, XMM0.
    ("VMOVDQU64", |base| {
        let store = [0x62, 0xF1, 0xFE, 0x09, 0x7F, base];
        [&TO_VECTOR[..], &ALL_ELEMENTS, &store].concat()
    }),
];

const LOADS: [(&str, Load); 16] = [
    ("MOV", |to, base| vec![0x48, 0x8B, to << 3 | base]),
    // XOR to, to; ADD to, [base].
    ("ADD", |to, base| {
        vec![0x31, 0xC0 | to << 3 | to, 0x48, 0x03, to << 3 | base]
    }),
    // XOR to, to; LOCK XADD [base], to.
    ("LOCK XADD", |to, base| {
        let load = [0xF0, 0x48, 0x0F, 0xC1, to << 3 | base];
        [&[0x31, 0xC0 | to << 3 | to][..], &load].concat()
    }),
    ("POP", |to, base| {
        [&copy(RSP, base)[..], &[0x58 + to]].concat()
    }),
    // BSWAP to.
    ("MOVBE", |to, base| {
        let load = [0x48, 0x0F, 0x38, 0xF0, to << 3 | base];
        [&load[..], &[0x48, 0x0F, 0xC8 + to]].concat()
    }),
    // LODSQ loads to RAX, which R10 keeps for a load to RSI.
    ("LODSQ", |to, base| {
        let mut code = [&[0x49, 0x89, 0xC2][..], &copy(RSI, base), &[0x48, 0xAD]].concat();
        if to == RSI {
            code.extend(copy(RSI, 0));
            code.extend([0x4C, 0x89, 0xD0]);
        }
        code
    }),
    // MOV RDI, R11.
    ("MOVSQ", |to, base| {
        let load = [0x4C, 0x89, 0xDF, 0x48, 0xA5];
        [&copy(RSI, base)[..], &load, &from_scratch(to)].concat()
    }),
    ("REP MOVSQ", |to, base| {
        let destination = [0x4C, 0x89, 0xDF];
        let load = [0xF3, 0x48, 0xA5];
        let operands = [&copy(RSI, base)[..], &destination, &COUNT_OF_FOUR].concat();
        [&operands[..], &load, &RESTORE_RCX, &from_scratch(to)].concat()
    }),
    // FILD QWORD PTR [base]; FISTP QWORD PTR [R11].
    ("FILD", |to, base| {
        [
            &[0xDF, 0x28 | base, 0x41, 0xDF, 0x3B][..],
            &from_scratch(to),
        ]
        .concat()
    }),
    ("MOVQ", |to, base| {
        [&[0xF3, 0x0F, 0x7E, base][..], &from_vector(to)].concat()
    }),
    ("MOVUPS", |to, base| {
        [&[0x0F, 0x10, base][..], &from_vector(to)].concat()
    }),
    ("VMOVUPS YMM", |to, base| {
        [&[0xC5, 0xFC, 0x10, base][..], &from_vector(to)].concat()
    }),
    ("VMOVUPS ZMM", |to, base| {
        let load = [0x62, 0xF1, 0x7C, 0x48, 0x10, base];
        [&load[..], &from_vector(to)].concat()
    }),
    ("VMASKMOVPS", |to, base| {
        let load = [0xC4, 0xE2, 0x71, 0x2C, base];
        [&ALL_ONES[..], &load, &from_vector(to)].concat()
    }),
    // VMOVDQU64 XMM0{K1}{z}, [base].
    ("VMOVDQU64", |to, base| {
        let load = [0x62, 0xF1, 0xFE, 0x89, 0x6F, base];
        [&ALL_ELEMENTS[..], &load, &from_vector(to)].concat()
    }),
    // PXOR XMM2, XMM2; VPGATHERQQ XMM0, [base + XMM2], XMM1.
    ("VPGATHERQQ", |to, base| {
        let load = [
            0x66,
            0x0F,
            0xEF,
            0xD2,
            0xC4,
            0xE2,
            0xF1,
            0x91,
            0x04,
            0x10 | base,
        ];
        [&ALL_ONES[..], &load, &from_vector(to)].concat()
    }),
];

const RBX: u8 = 3;
const RCX: u8 = 1;

/// MOV R11, `scratch`; a loop around `body`, which ends when RAX equals RDX; HLT.
fn repeated(scratch: u64, body: &[u8]) -> Vec<u8> {
    let mut code = vec![0x49, 0xBB];
    code.extend(scratch.to_le_bytes());
    let start = code.len();
    code.extend(body);
    // CMP RAX, RDX; JNE start.
    code.extend([0x48, 0x39, 0xD0, 0x0F, 0x85]);
    let distance = start as i32 - (code.len() as i32 + 4);
    code.extend(distance.to_le_bytes());
    code.push(HLT);
    code
}

/// INC RAX.
const NEXT: [u8; 3] = [0x48, 0xFF, 0xC0];

/// The hosts that need instructions for total store order, and the interpreter.
const ORDERED: [(bool, HostOrdering); 3] = [
    (true, HostOrdering::AcquireRelease),
    (true, HostOrdering::Barriers),
    (false, HostOrdering::Barriers),
];

/// Whichever instructions store the data and the flag and load them again, the
/// data is never older than the flag (Intel SDM Vol. 3A, 10.2.3.2: "Neither
/// Loads Nor Stores Are Reordered with Like Operations"; 10.2.4.1 states the
/// same for the stores of whole string operations).
#[test]
fn every_kind_of_access_passes_messages_in_program_order() {
    const ROUNDS: u64 = 4000;
    // Each kind takes each of the two places, because the steps through the
    // lists have no common divisor with their lengths.
    for index in 0..2 * STORES.len() {
        let (first_store, store_data) = STORES[index % STORES.len()];
        let (second_store, store_flag) = STORES[(index * 5 + 3) % STORES.len()];
        let (first_load, load_flag) = LOADS[index % LOADS.len()];
        let (second_load, load_data) = LOADS[(index * 7 + 2) % LOADS.len()];
        let writer = [&NEXT[..], &store_data(RBX), &store_flag(RCX)].concat();
        // CMP RSI, RAX; ADC R15, 0.
        let compare = [0x48, 0x39, 0xC6, 0x49, 0x83, 0xD7, 0x00];
        let reader = [&load_flag(0, RCX)[..], &load_data(RSI, RBX), &compare].concat();
        let programs = [repeated(SCRATCH[0], &writer), repeated(SCRATCH[1], &reader)];
        for (native, ordering) in ORDERED {
            let programs = [&programs[0][..], &programs[1]];
            let (_, [_, reader]) = run_concurrently_in(native, programs, ordering, |regs| {
                (regs.rax, regs.rbx, regs.rcx) = (0, FIRST, SECOND);
                (regs.rdx, regs.r15) = (ROUNDS, 0);
            });
            assert_eq!(
                reader.r15, 0,
                "{first_store}, {second_store}; {first_load}, {second_load} \
                 (native={native}, {ordering:?})"
            );
        }
    }
}

/// A store, a fence and a load of another variable stay in this order: of two
/// CPUs that do this, one observes the store of the other one (Intel SDM
/// Vol. 3A, 10.2.3.9 and 10.2.5).
#[test]
fn every_kind_of_access_stays_on_its_side_of_a_fence() {
    const ROUNDS: u64 = 4000;
    /// What each CPU has loaded behind each of its stores.
    const LOGS: [u64; 2] = [0x22_0000, 0x26_0000];
    const FENCES: [(&str, &[u8]); 3] = [
        ("MFENCE", &[0x0F, 0xAE, 0xF0]),
        // LOCK OR DWORD PTR [R11 + 32], 0.
        ("LOCK OR", &[0xF0, 0x41, 0x83, 0x4B, 0x20, 0x00]),
        // XCHG [R11 + 32], R10.
        ("XCHG", &[0x4D, 0x87, 0x53, 0x20]),
    ];
    for index in 0..2 * STORES.len() {
        let (store_name, store) = STORES[index % STORES.len()];
        let (load_name, load) = LOADS[(index * 7 + 2) % LOADS.len()];
        let (fence_name, fence) = FENCES[index % FENCES.len()];
        let programs: [Vec<u8>; 2] = std::array::from_fn(|cpu| {
            let (own, other) = [(RBX, RCX), (RCX, RBX)][cpu];
            // MOV R12, log; MOV [R12 + RAX * 8], RSI.
            let mut body = vec![0x49, 0xBC];
            body.extend(LOGS[cpu].to_le_bytes());
            body.extend([&NEXT[..], &store(own), fence, &load(RSI, other)].concat());
            body.extend([0x49, 0x89, 0x34, 0xC4]);
            repeated(SCRATCH[cpu], &body)
        });
        for (native, ordering) in ORDERED {
            let programs = [&programs[0][..], &programs[1]];
            let (machine, _) = run_concurrently_in(native, programs, ordering, |regs| {
                (regs.rax, regs.rbx, regs.rcx) = (0, FIRST, SECOND);
                regs.rdx = ROUNDS;
            });
            let logs = LOGS.map(|log| {
                let mut bytes = vec![0; (ROUNDS as usize + 1) * 8];
                machine
                    .memory
                    .read_slice(&mut bytes, GuestAddress(log))
                    .unwrap();
                let values = bytes.chunks_exact(8);
                let values = values.map(|value| u64::from_le_bytes(value.try_into().unwrap()));
                values.collect::<Vec<_>>()
            });
            for (own, other) in [(&logs[0], &logs[1]), (&logs[1], &logs[0])] {
                for round in 1..=ROUNDS {
                    // The next store of the other CPU is behind this load, so
                    // the load behind that store observes the store of `round`.
                    let next = own[round as usize] as usize + 1;
                    assert!(
                        other.get(next).is_none_or(|seen| *seen >= round),
                        "{store_name}, {fence_name}, {load_name} in round {round} \
                         (native={native}, {ordering:?})"
                    );
                }
            }
        }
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
