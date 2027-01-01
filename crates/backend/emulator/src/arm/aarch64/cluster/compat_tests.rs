//! Two vCPUs on their own threads, at least one of which runs a 32-bit program at EL0
//! in native code. The kernel of the other one changes its code and its translations,
//! and both use the same exclusive monitors.
use super::coherency_tests::{
    CODE, DSB_ISH, FRAMES, ISB, LIMIT, PAGE, SHARED, Stop, TLBI_VMALLE1IS, WINDOW,
    descriptor_address, machines, read, run, run_until_stopped, set_registers, wait_until,
    write_words,
};
use super::*;
use crate::arm::aarch64::Aarch64Vcpu;
use rax_contracts::VCpu;
use std::time::Instant;
use vm_memory::Bytes;

/// The page of the program of each CPU, which EL0 can only read.
const PROGRAMS: [u64; 2] = [0x2_0000, 0x2_1000];
/// The same pages for the stores of the kernel.
const ALIASES: [u64; 2] = [0x11_0000, 0x11_1000];
const VECTORS: u64 = 0x4000;
/// Where the kernel is after an SVC of a program.
const CALLED: u64 = VECTORS + 0x600;

/// AP[2:1] of a page that EL0 can also store to.
const USER: u64 = 1 << 6;
/// AP[2:1] of a page that no level can store to.
const USER_READ_ONLY: u64 = 3 << 6;

/// `SPSR_EL1` for a return to EL0 with all interrupts masked.
const A32: u64 = 0x1d0;
const T32: u64 = 0x1f0;

/// What a CPU executes.
enum Program {
    /// At EL1.
    A64(Vec<u32>),
    A32(Vec<u32>),
    T32(Vec<u16>),
}

impl Program {
    fn is_aarch32(&self) -> bool {
        !matches!(self, Self::A64(_))
    }
}

/// Two CPUs that are about to execute `programs`. An SVC ends one.
fn cluster(programs: [&Program; 2]) -> ([Aarch64Vcpu; 2], Arc<GuestMemoryMmap>) {
    const RETURN: [u32; 4] = [
        0xd518_402a, // msr elr_el1, x10
        0xd518_400b, // msr spsr_el1, x11
        0xd518_c00c, // msr vbar_el1, x12
        0xd69f_03e0, // eret
    ];
    let kernels = programs.map(|program| match program {
        Program::A64(words) => words.as_slice(),
        _ => &RETURN,
    });
    let (mut cpus, memory) = machines(kernels);
    write_words(&memory, CALLED, &[0x1400_0000]); // b .
    let map = |page: u64, descriptor: u64| {
        let address = GuestAddress(descriptor_address(page));
        memory.write_obj(descriptor, address).unwrap();
    };
    map(SHARED, SHARED | PAGE | USER);
    map(WINDOW, FRAMES[0] | PAGE | USER);
    for (id, program) in programs.into_iter().enumerate() {
        map(PROGRAMS[id], PROGRAMS[id] | PAGE | USER_READ_ONLY);
        map(ALIASES[id], PROGRAMS[id] | PAGE);
        let (bytes, state): (Vec<u8>, u64) = match program {
            Program::A64(_) => continue,
            Program::A32(words) => {
                let bytes = words.iter().flat_map(|word| word.to_le_bytes());
                (bytes.collect(), A32)
            }
            Program::T32(halfwords) => {
                let bytes = halfwords.iter().flat_map(|half| half.to_le_bytes());
                (bytes.collect(), T32)
            }
        };
        memory
            .write_slice(&bytes, GuestAddress(PROGRAMS[id]))
            .unwrap();
        set_registers(
            &mut cpus[id],
            &[(10, PROGRAMS[id]), (11, state), (12, VECTORS)],
        );
    }
    (cpus, memory)
}

/// Runs `cpu` to `end`.
fn run_to(cpu: &mut Aarch64Vcpu, end: u64, context: &str) {
    let start = Instant::now();
    while cpu.current_pc() != end {
        assert!(start.elapsed() < LIMIT, "{context}: no end");
        run(cpu, 10_000);
    }
}

fn assert_native(cpu: &Aarch64Vcpu) {
    let instructions = cpu.cpu.native_aarch32_instructions();
    assert!(instructions > 1000, "{instructions} native instructions");
}

/// Adds R0 to the word at R1 and to the doubleword at R6 with exclusive pairs, one at a
/// time.
fn additions() -> [Program; 3] {
    let a32 = vec![
        0xe191_2f9f, // ldrex r2, [r1]
        0xe282_2001, // add r2, r2, #1
        0xe181_3f92, // strex r3, r2, [r1]
        0xe353_0000, // cmp r3, #0
        0x1aff_fffa, // bne .-16
        0xe1b6_4f9f, // ldrexd r4, r5, [r6]
        0xe294_4001, // adds r4, r4, #1
        0xe2a5_5000, // adc r5, r5, #0
        0xe1a6_3f94, // strexd r3, r4, r5, [r6]
        0xe353_0000, // cmp r3, #0
        0x1aff_fff9, // bne .-20
        0xe250_0001, // subs r0, r0, #1
        0x1aff_fff2, // bne .-48
        0xef00_0000, // svc #0
    ];
    let t32 = vec![
        0xe851, 0x2f00, // ldrex r2, [r1]
        0x3201, // adds r2, #1
        0xe841, 0x2300, // strex r3, r2, [r1]
        0x2b00, // cmp r3, #0
        0xd1f8, // bne .-12
        0xe8d6, 0x457f, // ldrexd r4, r5, [r6]
        0x3401, // adds r4, #1
        0xf145, 0x0500, // adc r5, r5, #0
        0xe8c6, 0x4573, // strexd r3, r4, r5, [r6]
        0x2b00, // cmp r3, #0
        0xd1f6, // bne .-16
        0x3801, // subs r0, #1
        0xd1ed, // bne .-34
        0xdf00, // svc #0
    ];
    let a64 = vec![
        0x885f_7c22, // ldxr w2, [x1]
        0x1100_0442, // add w2, w2, #1
        0x8803_7c22, // stxr w3, w2, [x1]
        0x35ff_ffa3, // cbnz w3, .-12
        0xc85f_7cc4, // ldxr x4, [x6]
        0x9100_0484, // add x4, x4, #1
        0xc803_7cc4, // stxr w3, x4, [x6]
        0x35ff_ffa3, // cbnz w3, .-12
        0xf100_0400, // subs x0, x0, #1
        0x54ff_fee1, // b.ne .-36
        0x1400_0000, // b .
    ];
    [Program::A32(a32), Program::T32(t32), Program::A64(a64)]
}

#[test]
fn exclusive_additions_of_32_bit_programs_are_all_counted() {
    const ADDITIONS: u64 = 40_000;
    let programs = additions();
    for pair in [[0, 1], [1, 0], [0, 2], [2, 1]] {
        let context = format!("programs {pair:?}");
        let pair = pair.map(|index: usize| &programs[index]);
        let (cpus, memory) = cluster(pair);
        // The addition has a carry into the upper word.
        let start = u64::from(u32::MAX) - ADDITIONS;
        let doubleword = GuestAddress(SHARED + 8);
        memory.store(start, doubleword, Ordering::Release).unwrap();
        std::thread::scope(|scope| {
            for (id, mut cpu) in cpus.into_iter().enumerate() {
                let is_aarch32 = pair[id].is_aarch32();
                let end = if is_aarch32 {
                    CALLED
                } else {
                    CODE[id] + 32 + 40
                };
                let context = &context;
                set_registers(&mut cpu, &[(0, ADDITIONS), (1, SHARED), (6, SHARED + 8)]);
                scope.spawn(move || {
                    run_to(&mut cpu, end, context);
                    if is_aarch32 {
                        assert_native(&cpu);
                    }
                });
            }
        });
        assert_eq!(read(&memory, SHARED), 2 * ADDITIONS, "{context}: words");
        let sum = read(&memory, SHARED + 8);
        assert_eq!(sum, start + 2 * ADDITIONS, "{context}: doublewords");
    }
}

/// How a CPU adds one to a word at R1, a byte at R9 and a doubleword at R6. Exclusive pairs
/// can have another access in between.
#[derive(Clone, Copy, Debug)]
enum Addition {
    A32(Option<u32>),
    A64(Option<u32>),
    /// A64 instructions that are atomic on their own. X5 is one.
    Atomic,
}

impl Addition {
    /// The sequences for the three values. Each one loads, adds and stores again until the
    /// store succeeds.
    fn sequences(self) -> Vec<u32> {
        let pairs: [(u32, &[u32], u32); 3] = match self {
            Self::A32(_) => [
                // ldrex r2, [r1]; add r2, r2, #1; strex r3, r2, [r1]
                (0xe191_2f9f, &[0xe282_2001], 0xe181_3f92),
                // ldrexb r2, [r9]; add r2, r2, #1; strexb r3, r2, [r9]
                (0xe1d9_2f9f, &[0xe282_2001], 0xe1c9_3f92),
                // ldrexd r4, r5, [r6]; adds r4, r4, #1; adc r5, r5, #0;
                // strexd r3, r4, r5, [r6]
                (0xe1b6_4f9f, &[0xe294_4001, 0xe2a5_5000], 0xe1a6_3f94),
            ],
            Self::A64(_) => [
                // ldxr w2, [x1]; add w2, w2, #1; stxr w3, w2, [x1]
                (0x885f_7c22, &[0x1100_0442], 0x8803_7c22),
                // ldxrb w2, [x9]; add w2, w2, #1; stxrb w3, w2, [x9]
                (0x085f_7d22, &[0x1100_0442], 0x0803_7d22),
                // ldxr x4, [x6]; add x4, x4, #1; stxr w3, x4, [x6]
                (0xc85f_7cc4, &[0x9100_0484], 0xc803_7cc4),
            ],
            // stadd w5, [x1]; staddb w5, [x9]; stadd x5, [x6]
            Self::Atomic => return vec![0xb825_003f, 0x3825_013f, 0xf825_00df],
        };
        let mut words = Vec::new();
        for (load, addition, store) in pairs {
            let start = words.len();
            words.push(load);
            if let Self::A32(between) | Self::A64(between) = self {
                words.extend(between);
            }
            words.extend(addition);
            words.push(store);
            let branch = if matches!(self, Self::A32(_)) {
                words.push(0xe353_0000); // cmp r3, #0
                bne(words.len() - start)
            } else {
                // cbnz w3
                0x3500_0003 | backwards(words.len() - start, 19) << 5
            };
            words.push(branch);
        }
        words
    }

    /// The sequences R0 times.
    fn program(self) -> Program {
        let mut words = self.sequences();
        if let Self::A32(_) = self {
            words.push(0xe250_0001); // subs r0, r0, #1
            words.push(bne(words.len()));
            words.push(0xef00_0000); // svc #0
            return Program::A32(words);
        }
        words.push(0xf100_0400); // subs x0, x0, #1
        words.push(0x5400_0001 | backwards(words.len(), 19) << 5); // b.ne
        words.push(0x1400_0000); // b .
        Program::A64(words)
    }
}

/// The immediate of a branch over `words` instructions to a lower address.
fn backwards(words: usize, bits: u32) -> u32 {
    (words as u32).wrapping_neg() & ((1 << bits) - 1)
}

/// The A32 instruction `BNE` over `words` instructions to a lower address.
fn bne(words: usize) -> u32 {
    0x1a00_0000 | backwards(words + 2, 24)
}

/// Every way to have a monitor meets every other one: the comparison of the value, the
/// monitor of the memory system, open granules and that of the host.
#[test]
fn additions_of_every_kind_exclude_each_other() {
    const ADDITIONS: u64 = 8_000;
    const WORD: u64 = SHARED;
    /// The CPUs add to different bytes of one word.
    const BYTES: u64 = SHARED + 4;
    const DOUBLEWORD: u64 = SHARED + 8;
    /// In the page of the other values, but in other granules.
    const OWN: u64 = SHARED + 0x200;
    let kinds = [
        Addition::A32(None),
        Addition::A32(Some(0xe598_7000)), // ldr r7, [r8]
        Addition::A32(Some(0xe58e_7000)), // str r7, [lr]
        Addition::A64(None),
        Addition::A64(Some(0xb940_0107)), // ldr w7, [x8]
        Addition::A64(Some(0xb900_01c7)), // str w7, [x14]
        Addition::Atomic,
    ];
    let programs = kinds.map(Addition::program);
    for first in 0..kinds.len() {
        for second in first..kinds.len() {
            let context = format!("{:?} and {:?}", kinds[first], kinds[second]);
            let pair = [&programs[first], &programs[second]];
            let (cpus, memory) = cluster(pair);
            // The additions have a carry out of the word and into the upper one.
            let start = u64::from(u32::MAX) - ADDITIONS;
            memory.write_obj(start, GuestAddress(WORD)).unwrap();
            memory.write_obj(start, GuestAddress(DOUBLEWORD)).unwrap();
            std::thread::scope(|scope| {
                for (id, mut cpu) in cpus.into_iter().enumerate() {
                    let index = id as u64;
                    let registers = [
                        (0, ADDITIONS),
                        (1, WORD),
                        (5, 1),
                        (6, DOUBLEWORD),
                        (8, WINDOW),
                        (9, BYTES + index),
                        (14, OWN + 0x80 * index),
                    ];
                    set_registers(&mut cpu, &registers);
                    let end = match pair[id] {
                        Program::A64(words) => CODE[id] + 32 + 4 * (words.len() as u64 - 1),
                        _ => CALLED,
                    };
                    let (context, is_aarch32) = (&context, pair[id].is_aarch32());
                    scope.spawn(move || {
                        run_to(&mut cpu, end, context);
                        if is_aarch32 {
                            assert_native(&cpu);
                        } else {
                            assert!(cpu.cpu.bounded_native_runs() > 0, "{context}: native");
                        }
                    });
                }
            });
            let sum = start + 2 * ADDITIONS;
            assert_eq!(read(&memory, DOUBLEWORD), sum, "{context}: doubleword");
            let bytes = (ADDITIONS & 0xff) * 0x101;
            let expected = u64::from(sum as u32) | bytes << 32;
            let found = read(&memory, WORD);
            assert_eq!(found, expected, "{context}: {found:#x}, not {expected:#x}");
        }
    }
}

#[test]
fn a_store_exclusive_of_a_32_bit_program_fails_after_an_equal_value() {
    const ROUNDS: u64 = 5_000;
    /// Counts the stores of the other CPU.
    const COUNTER: u64 = SHARED + 0x40;
    // Loads, waits for a store that began after the load, and stops if the
    // store-exclusive succeeds.
    let own_program = Program::A32(vec![
        0xe191_2e9f, // ldaex r2, [r1]
        0xe595_6000, // ldr r6, [r5]
        0xf57f_f05b, // dmb ish
        0xe595_7000, // ldr r7, [r5]
        0xe047_7006, // sub r7, r7, r6
        0xe357_0002, // cmp r7, #2
        0x3aff_fffb, // blo .-12
        0xe181_4f92, // strex r4, r2, [r1]
        0xe354_0000, // cmp r4, #0
        0x0a00_0001, // beq .+12
        0xe250_0001, // subs r0, r0, #1
        0x1aff_fff3, // bne .-44
        0xef00_0000, // svc #0
    ]);
    // Stores another value and the old one again.
    let other_program = Program::A32(vec![
        0xe581_8000, // str r8, [r1]
        0xe581_9000, // str r9, [r1]
        0xe287_7001, // add r7, r7, #1
        0xe185_fc97, // stl r7, [r5]
        0xeaff_fffa, // b .-16
    ]);
    let ([mut own, mut other], memory) = cluster([&own_program, &other_program]);
    set_registers(&mut own, &[(0, ROUNDS), (1, SHARED), (5, COUNTER)]);
    let registers = [(1, SHARED), (5, COUNTER), (7, 0), (8, 1), (9, 0)];
    set_registers(&mut other, &registers);
    let stop = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let _stop = Stop(&stop);
        let runner = scope.spawn(|| run_until_stopped(other, &stop));
        wait_until("stores", || read(&memory, COUNTER) > 10_000);
        run_to(&mut own, CALLED, "rounds");
        drop(_stop);
        assert_eq!(own.cpu.get_x(0) as u32, 0, "a store-exclusive succeeded");
        assert_native(&own);
        assert_native(&runner.join().unwrap());
    });
}

#[test]
fn no_old_instruction_of_a_32_bit_program_runs_after_the_dsb_that_removes_it() {
    let patch = Program::A64(vec![
        0xb900_00a4, // str w4, [x5]
        0xd50b_7b25, // dc cvau, x5
        DSB_ISH,
        0xd50b_7525, // ic ivau, x5
        DSB_ISH,
        ISB,
        0x1400_0000, // b .
    ]);
    // The patch replaces the store itself. A CPU may still store a register that an old
    // instruction wrote before the DSB.
    let store = Program::A32(vec![
        0xe581_2000, // str r2, [r1]
        0xeaff_fffd, // b .-4
    ]);
    let ([mut own, mut other], memory) = cluster([&patch, &store]);
    let values: [_; 8] = std::array::from_fn(|index| (2 + index, 10 + index as u64));
    set_registers(&mut other, &values);
    set_registers(&mut other, &[(1, SHARED)]);
    let stop = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let _stop = Stop(&stop);
        let runner = scope.spawn(|| run_until_stopped(other, &stop));
        for round in 1..300 {
            let (register, value) = values[round % values.len()];
            let instruction = 0xe581_0000 | (register as u64) << 12; // str r<register>, [r1]
            set_registers(&mut own, &[(4, instruction), (5, ALIASES[1])]);
            own.set_current_pc(CODE[0] + 32).unwrap();
            run(&mut own, 6);
            memory
                .store(u64::MAX, GuestAddress(SHARED), Ordering::Release)
                .unwrap();
            let mut stored = u32::MAX;
            wait_until("new instruction", || {
                stored = read(&memory, SHARED) as u32;
                stored != u32::MAX
            });
            for _ in 0..500 {
                assert_eq!(
                    u64::from(stored),
                    value,
                    "round {round}: an old instruction"
                );
                std::hint::spin_loop();
                stored = read(&memory, SHARED) as u32;
            }
        }
        drop(_stop);
        assert_native(&runner.join().unwrap());
    });
}

#[test]
fn no_store_of_a_32_bit_program_reaches_a_page_after_the_dsb_that_unmaps_it() {
    let remap = Program::A64(vec![
        0xf900_00a4, // str x4, [x5]
        DSB_ISH,
        TLBI_VMALLE1IS,
        DSB_ISH,
        ISB,
        0x1400_0000, // b .
    ]);
    let store = Program::T32(vec![
        0x6008, // str r0, [r1]
        0x3001, // adds r0, #1
        0xe7fc, // b .-4
    ]);
    let ([mut own, mut other], memory) = cluster([&remap, &store]);
    set_registers(&mut other, &[(0, 1), (1, WINDOW)]);
    let stop = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let _stop = Stop(&stop);
        let runner = scope.spawn(|| run_until_stopped(other, &stop));
        for round in 0..500 {
            let [old, new] = [round % 2, 1 - round % 2].map(|index| FRAMES[index]);
            let before = read(&memory, old);
            wait_until("stores before", || read(&memory, old) != before);
            let descriptor = new | PAGE | USER;
            set_registers(
                &mut own,
                &[(4, descriptor), (5, descriptor_address(WINDOW))],
            );
            own.set_current_pc(CODE[0] + 32).unwrap();
            run(&mut own, 5);
            let last = read(&memory, old);
            for _ in 0..500 {
                assert_eq!(read(&memory, old), last, "round {round}: late store");
                std::hint::spin_loop();
            }
        }
        drop(_stop);
        assert_native(&runner.join().unwrap());
    });
}
