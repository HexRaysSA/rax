//! Jazelle memory, thread state and batches of steps of the user-mode
//! AArch32 CPU.

use rax_isa_arm::aarch32::cpu::{ArmMemory, MemoryError};
use rax_isa_arm::aarch32::execute::jazelle::{JMCR_JE, JOSCR_CV};
use rax_isa_arm::aarch32::jit::RegionJit;
use rax_isa_arm::aarch32::profile::Aarch32CoreProfile;
use rax_user_core::mm::{AddressSpace, Mapping, Perms, SpaceConfig};

use super::{A32Exit, A32Steps, A32UserCpu, UserA32Memory};

#[test]
fn jazelle_user_store_checks_the_second_page_before_commit() {
    let space = AddressSpace::new(SpaceConfig {
        va_limit: 1 << 32,
        arena_bytes: 0x10000,
        reserved_phys: vec![],
    })
    .unwrap();
    space
        .map(0x1000, 4096, Mapping::anonymous(Perms::READ | Perms::WRITE))
        .unwrap();
    space
        .map(0x2000, 4096, Mapping::anonymous(Perms::READ))
        .unwrap();
    let mut mem = UserA32Memory::new(space);
    mem.write_word(0x1ffc, 7).unwrap();
    let error = mem
        .write_jazelle_words(&[(0x1ffc, 42), (0x2000, 99)])
        .unwrap_err();
    assert_eq!(error, (0x2000, MemoryError::PermissionDenied(0x2000)));
    assert_eq!(mem.read_word(0x1ffc).unwrap(), 7);
}

const CODE: u64 = 0x1_0000;
const DATA: u64 = 0x2_0000;

/// A CPU in front of `program` with one page of data at [`DATA`].
fn cpu_with_program(program: &[u32], iterations: u32) -> A32UserCpu {
    let space = AddressSpace::new(SpaceConfig {
        va_limit: 1 << 32,
        arena_bytes: 0x10000,
        reserved_phys: vec![],
    })
    .unwrap();
    for (address, perms) in [
        (CODE, Perms::READ | Perms::EXEC),
        (DATA, Perms::READ | Perms::WRITE),
    ] {
        space.map(address, 4096, Mapping::anonymous(perms)).unwrap();
    }
    let code: Vec<u8> = program.iter().flat_map(|word| word.to_le_bytes()).collect();
    space.write_raw(CODE, &code).unwrap();
    let mut cpu = A32UserCpu::new(&space);
    cpu.set_pc(CODE);
    let core = cpu.core_mut();
    core.regs[1] = DATA as u32;
    core.regs[4] = iterations;
    core.regs[5] = DATA as u32;
    cpu
}

/// What [`A32UserCpu::step_instructions`] describes, one instruction a call.
fn single_steps(cpu: &mut A32UserCpu, budget: u64, until: Option<u64>) -> A32Steps {
    let mut steps = A32Steps::default();
    for _ in 0..budget {
        let single = cpu.step_instructions(1, until);
        steps.completed += single.completed;
        steps.exit = single.exit;
        if steps.exit.is_some() || until == Some(cpu.pc()) {
            break;
        }
    }
    steps
}

#[test]
fn batches_of_instructions_end_where_single_steps_do() {
    // loop: add r0, r0, #1; ldrex r2, [r1]; add r2, r2, r0;
    // strex r3, r2, [r1]; add r7, r7, r3; str r2, [r5], #4; tst r0, #63;
    // svceq #7; subs r4, r4, #1; bne loop; wfi; svc #0
    let program = [
        0xe280_0001,
        0xe191_2f9f,
        0xe082_2000,
        0xe181_3f92,
        0xe087_7003,
        0xe485_2004,
        0xe310_003f,
        0x0f00_0007,
        0xe254_4001,
        0x1aff_fff5,
        0xe320_f003,
        0xef00_0000,
    ];
    let end = CODE + 12 * 4;
    let plans: [&[(u64, Option<u64>)]; 4] = [
        &[(100_000, None)],
        &[(131, None), (64, None), (1, None), (0, None), (977, None)],
        &[(700, Some(CODE + 4 * 4)), (301, None), (5, Some(CODE))],
        &[(900, Some(CODE + 9 * 4)), (900, Some(1 << 33))],
    ];
    // The second program stores past the end of its page.
    for iterations in [1000, 2000] {
        for plan in plans {
            let mut batched = cpu_with_program(&program, iterations);
            let mut stepped = cpu_with_program(&program, iterations);
            stepped.set_jit(false);
            let mut events = 0;
            for (turn, &(budget, until)) in plan.iter().cycle().take(400).enumerate() {
                let context = format!("{iterations} turn {turn}: {budget} until {until:x?}");
                if until == Some(stepped.pc()) {
                    assert_eq!(batched.step_instruction(), None, "{context}");
                    assert_eq!(stepped.step_instruction(), None, "{context}");
                }
                let steps = if turn % 3 != 0 {
                    batched.continue_instructions(budget, until)
                } else {
                    batched.step_instructions(budget, until)
                };
                assert_eq!(
                    steps,
                    single_steps(&mut stepped, budget, until),
                    "{context}"
                );
                assert_eq!(batched.core().regs, stepped.core().regs, "{context}");
                assert_eq!(
                    batched.core().cpsr.to_u32(),
                    stepped.core().cpsr.to_u32(),
                    "{context}"
                );
                match steps.exit {
                    None | Some(A32Exit::Yield | A32Exit::Svc { imm: 7, .. }) => (),
                    Some(A32Exit::Svc { .. }) => assert_eq!(batched.pc(), end, "{context}"),
                    Some(A32Exit::Fault(fault)) => assert_eq!(fault.addr, DATA + 4096),
                    Some(other) => panic!("{context}: {other:?}"),
                }
                events += u32::from(steps.exit.is_some());
                if batched.pc() == end || matches!(steps.exit, Some(A32Exit::Fault(_))) {
                    break;
                }
            }
            assert!(events > 0);
            let mut pages = [[0; 4096]; 2];
            batched.space().read(DATA, &mut pages[0]).unwrap();
            stepped.space().read(DATA, &mut pages[1]).unwrap();
            assert!(pages[0] == pages[1]);
            assert_eq!(batched.core().regs[7], 0, "STREX succeeds");
            if RegionJit::supported() {
                assert!(batched.jit_native_executions() > 0);
            }
        }
    }
}

#[test]
fn stores_end_reservations_as_in_the_interpreter() {
    const ITERATIONS: u32 = 400;
    let program = [
        0xe191_0f9f, // loop: ldrex r0, [r1]
        0xe581_0000, // str r0, [r1]
        0xe181_2f90, // strex r2, r0, [r1]
        0xe086_6002, // add r6, r6, r2
        0xe191_0f9f, // ldrex r0, [r1]
        0xe585_0000, // str r0, [r5]
        0xe280_0001, // add r0, r0, #1
        0xe181_2f90, // strex r2, r0, [r1]
        0xe087_7002, // add r7, r7, r2
        0xe1b1_0e9f, // ldaexd r0, r1, [r1]
        0xe1a5_2e90, // stlexd r2, r0, r1, [r5]
        0xe088_8002, // add r8, r8, r2
        0xe1a0_100a, // mov r1, r10
        0xe254_4001, // subs r4, r4, #1
        0x1aff_fff0, // bne loop
        0xef00_0000, // svc #0
    ];
    let other = DATA + 0x2000;
    let run = |native: bool, quantum: u64| {
        let mut cpu = cpu_with_program(&program, ITERATIONS);
        cpu.set_jit(native);
        cpu.space()
            .map(other, 4096, Mapping::anonymous(Perms::READ | Perms::WRITE))
            .unwrap();
        cpu.core_mut().regs[5] = other as u32;
        cpu.core_mut().regs[10] = DATA as u32;
        let exit = loop {
            if let Some(exit) = cpu.step_instructions(quantum, None).exit {
                break exit;
            }
        };
        assert!(matches!(exit, A32Exit::Svc { .. }), "{exit:?}");
        let mut words = [[0; 16]; 2];
        cpu.space().read(DATA, &mut words[0]).unwrap();
        cpu.space().read(other, &mut words[1]).unwrap();
        (cpu.core().regs, cpu.core().cpsr.to_u32(), words)
    };
    let expected = run(false, 1);
    // Only a store to the reserved word and an exclusive store of another
    // address fail.
    assert_eq!(expected.0[6..9], [ITERATIONS, 0, ITERATIONS]);
    for quantum in [7, 64, 100_000] {
        assert_eq!(run(true, quantum), expected, "{quantum}");
    }
}

/// Runs each CPU on its own thread to its system call.
fn run_in_parallel(space: &AddressSpace, cpus: Vec<A32UserCpu>) -> Vec<A32UserCpu> {
    std::thread::scope(|scope| {
        let threads: Vec<_> = cpus
            .into_iter()
            .map(|mut cpu| {
                let participant = space.ebr_domain().register();
                scope.spawn(move || {
                    loop {
                        let _pin = participant.pin();
                        match cpu.run(10_000) {
                            A32Exit::Yield => {}
                            A32Exit::Svc { .. } => return cpu,
                            exit => panic!("{exit:?}"),
                        }
                    }
                })
            })
            .collect();
        threads
            .into_iter()
            .map(|thread| thread.join().unwrap())
            .collect()
    })
}

/// Threads count with exclusive pairs of each size and in memory that a lock
/// protects. All counters share a page. Threads in the interpreter take part
/// with their reservations.
#[test]
fn exclusive_pairs_of_parallel_threads_are_atomic() {
    const ROUNDS: u32 = 3000;
    const START: u64 = 0xffff_ff00;
    let program = [
        0xe190_5f9f, // word: ldrex r5, [r0]
        0xe285_5001, // add r5, r5, #1
        0xe180_6f95, // strex r6, r5, [r0]
        0xe336_0000, // teq r6, #0
        0x1aff_fffa, // bne word
        0xe1d1_5f9f, // byte: ldrexb r5, [r1]
        0xe285_5001, // add r5, r5, #1
        0xe1c1_6f95, // strexb r6, r5, [r1]
        0xe336_0000, // teq r6, #0
        0x1aff_fffa, // bne byte
        0xe1f2_5f9f, // halfword: ldrexh r5, [r2]
        0xe285_5001, // add r5, r5, #1
        0xe1e2_6f95, // strexh r6, r5, [r2]
        0xe336_0000, // teq r6, #0
        0x1aff_fffa, // bne halfword
        0xe1b3_8f9f, // doubleword: ldrexd r8, r9, [r3]
        0xe298_8001, // adds r8, r8, #1
        0xe2a9_9000, // adc r9, r9, #0
        0xe1a3_6f98, // strexd r6, r8, r9, [r3]
        0xe336_0000, // teq r6, #0
        0x1aff_fff9, // bne doubleword
        0xe19a_5f9f, // lock: ldrex r5, [r10]
        0xe335_0000, // teq r5, #0
        0x1aff_fffc, // bne lock
        0xe18a_6f9c, // strex r6, r12, [r10]
        0xe336_0000, // teq r6, #0
        0x1aff_fff9, // bne lock
        0xf57f_f05b, // dmb ish
        0xe59a_7004, // ldr r7, [r10, #4]
        0xe287_7001, // add r7, r7, #1
        0xe58a_7004, // str r7, [r10, #4]
        0xf57f_f05b, // dmb ish
        0xe3a0_7000, // mov r7, #0
        0xe58a_7000, // str r7, [r10]
        0xe254_4001, // subs r4, r4, #1
        0x1aff_ffdb, // bne word
        0xef00_0000, // svc #0
    ];
    let addresses = [0, 5, 10, 16, 32].map(|offset| DATA + offset);
    let [word, byte, halfword, doubleword, lock] = addresses;
    for natives in [[true, true, true, true], [true, true, false, false]] {
        let first = cpu_with_program(&program, 0);
        let space = first.space().clone();
        space.write_raw(doubleword, &START.to_le_bytes()).unwrap();
        let cpus = natives
            .into_iter()
            .map(|is_native| {
                let mut cpu = A32UserCpu::new(&space);
                cpu.set_jit(is_native);
                cpu.set_pc(CODE);
                let registers = &mut cpu.core_mut().regs;
                for (register, address) in [0, 1, 2, 3, 10].into_iter().zip(addresses) {
                    registers[register] = address as u32;
                }
                registers[4] = ROUNDS;
                registers[12] = 1;
                cpu
            })
            .collect();
        let cpus = run_in_parallel(&space, cpus);

        let read = |address, length: usize| {
            let mut bytes = [0; 8];
            space.read(address, &mut bytes[..length]).unwrap();
            u64::from_le_bytes(bytes)
        };
        let total = u64::from(ROUNDS) * natives.len() as u64;
        assert_eq!(read(word, 4), total);
        assert_eq!(read(byte, 1), total & 0xff);
        assert_eq!(read(halfword, 2), total & 0xffff);
        assert_eq!(read(doubleword, 8), START + total);
        assert_eq!((read(lock, 4), read(lock + 4, 4)), (0, total));

        // At the end of a run the interpreter can make a reservation, after
        // which it also makes the next stores to the page.
        let all_native = natives == [true; 4] && RegionJit::supported();
        for stats in cpus.iter().filter_map(|cpu| cpu.jit.stats()) {
            let calls = stats.callouts + stats.system;
            let is_native = stats.native_instructions > 50 * calls.max(1000);
            assert!(is_native || !all_native, "{stats:?}");
        }
    }
}

/// Threads take a lock with exclusive accesses and release it with an ordinary
/// store. A reserved word shares the page of the counter that the lock
/// protects.
#[test]
fn stores_of_parallel_threads_are_not_lost() {
    const THREADS: u32 = 3;
    const ROUNDS: u32 = 3000;
    let program = [
        0xe190_5f9f, // loop: ldrex r5, [r0]
        0xe355_0000, // cmp r5, #0
        0x1aff_fffc, // bne loop
        0xe3a0_6001, // mov r6, #1
        0xe180_5f96, // strex r5, r6, [r0]
        0xe355_0000, // cmp r5, #0
        0x1aff_fff8, // bne loop
        0xf57f_f05b, // dmb ish
        0xe591_7000, // ldr r7, [r1]
        0xe287_7001, // add r7, r7, #1
        0xe581_7000, // str r7, [r1]
        0xf57f_f05b, // dmb ish
        0xe3a0_6000, // mov r6, #0
        0xe580_6000, // str r6, [r0]
        0xe192_7f9f, // again: ldrex r7, [r2]
        0xe287_7001, // add r7, r7, #1
        0xe182_5f97, // strex r5, r7, [r2]
        0xe355_0000, // cmp r5, #0
        0x1aff_fffa, // bne again
        0xe593_7000, // ldr r7, [r3]
        0xe287_7001, // add r7, r7, #1
        0xe583_7000, // str r7, [r3]
        0xe25c_c001, // subs r12, r12, #1
        0x1aff_ffe7, // bne loop
        0xef00_0000, // svc #0
    ];
    let first = cpu_with_program(&program, 0);
    let space = first.space().clone();
    let protected = DATA + 0x2000;
    let private = |id: u32| protected + 0x1000 * u64::from(id + 1);
    space
        .map(
            protected,
            4096 * u64::from(THREADS + 1),
            Mapping::anonymous(Perms::READ | Perms::WRITE),
        )
        .unwrap();
    let cpus = (0..THREADS)
        .map(|id| {
            let mut cpu = A32UserCpu::new(&space);
            cpu.set_pc(CODE);
            let registers = &mut cpu.core_mut().regs;
            registers[0] = DATA as u32;
            registers[1] = protected as u32;
            registers[2] = protected as u32 + 64;
            registers[3] = private(id) as u32;
            registers[12] = ROUNDS;
            cpu
        })
        .collect();
    run_in_parallel(&space, cpus);
    let word = |address| {
        let mut bytes = [0; 4];
        space.read(address, &mut bytes).unwrap();
        u32::from_le_bytes(bytes)
    };
    let total = THREADS * ROUNDS;
    assert_eq!((word(protected), word(protected + 64)), (total, total));
    for id in 0..THREADS {
        assert_eq!(word(private(id)), ROUNDS, "thread {id}");
    }
}

/// One thread replaces an instruction and announces it. Another waits for the
/// announcement in a loop that never leaves native code. After its ISB it has
/// to execute the new instruction (ARM DDI 0406C.d, A3.5.4), although it runs
/// compiled code of the old one.
#[test]
fn an_instruction_barrier_shows_code_of_another_thread() {
    const VERSIONS: u32 = 300;
    let reader = [
        0xe591_0000, // wait: ldr r0, [r1]
        0xe150_0004, // cmp r0, r4
        0x1aff_fffc, // bne wait
        0xf57f_f06f, // isb
        0xe3a0_8040, // mov r8, #64
        0xe12f_ff36, // call: blx r6
        0xe150_0004, // cmp r0, r4
        0x1289_9001, // addne r9, r9, #1
        0xe258_8001, // subs r8, r8, #1
        0x1aff_fffa, // bne call
        0xe581_4004, // str r4, [r1, #4]
        0xe284_4001, // add r4, r4, #1
        0xe154_0007, // cmp r4, r7
        0x1aff_fff1, // bne wait
        0xef00_0000, // svc #0
    ];
    let writer = [
        0xe085_3004, // patch: add r3, r5, r4
        0xe586_3000, // str r3, [r6]
        0xf57f_f04f, // dsb sy
        0xe581_4000, // str r4, [r1]
        0xe591_0004, // acknowledge: ldr r0, [r1, #4]
        0xe150_0004, // cmp r0, r4
        0x1aff_fffc, // bne acknowledge
        0xe284_4001, // add r4, r4, #1
        0xe154_0007, // cmp r4, r7
        0x1aff_fff5, // bne patch
        0xef00_0000, // svc #0
    ];
    /// movw r0, #0
    const MOVE: u32 = 0xe300_0000;
    /// bx lr
    const RETURN: u32 = 0xe12f_ff1e;
    let function = CODE + 0x1000;
    let first = cpu_with_program(&reader, 0);
    let space = first.space().clone();
    let words =
        |words: &[u32]| -> Vec<u8> { words.iter().flat_map(|word| word.to_le_bytes()).collect() };
    space.write_raw(CODE + 0x200, &words(&writer)).unwrap();
    let writable_code = Perms::READ | Perms::WRITE | Perms::EXEC;
    space
        .map(function, 4096, Mapping::anonymous(writable_code))
        .unwrap();
    space.write_raw(function, &words(&[MOVE, RETURN])).unwrap();
    let cpus = [CODE, CODE + 0x200]
        .into_iter()
        .map(|entry| {
            let mut cpu = A32UserCpu::new(&space);
            cpu.set_pc(entry);
            let registers = &mut cpu.core_mut().regs;
            registers[1] = DATA as u32;
            registers[4] = 1;
            registers[5] = MOVE;
            registers[6] = function as u32;
            registers[7] = VERSIONS;
            cpu
        })
        .collect();
    let cpus = run_in_parallel(&space, cpus);
    assert_eq!(cpus[0].core().regs[4], VERSIONS);
    assert_eq!(cpus[0].core().regs[9], 0, "calls of an old version");
}

/// Like the last test, but the writer waits for an answer only after 64 versions. In
/// between, it runs a loop whose native code translates the page of the function in front
/// of it. When the reader compiles the function, such a loop has to end: a store through
/// the old translation would leave the compiled code behind.
#[test]
fn a_loop_of_stores_loses_a_page_that_another_thread_compiles() {
    const VERSIONS: u32 = 0x8000;
    let reader = [
        0xe591_2000, // next: ldr r2, [r1]
        0xf57f_f06f, // isb
        0xe12f_ff36, // blx r6
        0xe150_0002, // cmp r0, r2
        0x3289_9001, // addlo r9, r9, #1
        0xe202_a03f, // and r10, r2, #63
        0xe35a_003f, // cmp r10, #63
        0x1aff_fff7, // bne next
        0xe282_0001, // add r0, r2, #1
        0xe581_0004, // str r0, [r1, #4]
        0xe150_0007, // cmp r0, r7
        0x1aff_fff3, // bne next
        0xef00_0000, // svc #0
    ];
    let writer = [
        0xe7cb_3014, // patch: bfi r3, r4, #0, #12
        0xe1a0_8624, // lsr r8, r4, #12
        0xe7d3_3818, // bfi r3, r8, #16, #4
        0xe586_3000, // str r3, [r6]
        0xf57f_f05b, // dmb ish
        0xe581_4000, // str r4, [r1]
        0xe284_4001, // add r4, r4, #1
        0xe314_003f, // tst r4, #63
        0x1aff_fff6, // bne patch
        0xe591_0004, // acknowledge: ldr r0, [r1, #4]
        0xe150_0004, // cmp r0, r4
        0x1aff_fffc, // bne acknowledge
        0xe154_0007, // cmp r4, r7
        0x1aff_fff1, // bne patch
        0xef00_0000, // svc #0
    ];
    /// movw r0, #0
    const MOVE: u32 = 0xe300_0000;
    /// bx lr
    const RETURN: u32 = 0xe12f_ff1e;
    let function = CODE + 0x1000;
    let first = cpu_with_program(&reader, 0);
    let space = first.space().clone();
    let words =
        |words: &[u32]| -> Vec<u8> { words.iter().flat_map(|word| word.to_le_bytes()).collect() };
    space.write_raw(CODE + 0x200, &words(&writer)).unwrap();
    let writable_code = Perms::READ | Perms::WRITE | Perms::EXEC;
    space
        .map(function, 4096, Mapping::anonymous(writable_code))
        .unwrap();
    space.write_raw(function, &words(&[MOVE, RETURN])).unwrap();
    let cpus = [CODE, CODE + 0x200]
        .into_iter()
        .map(|entry| {
            let mut cpu = A32UserCpu::new(&space);
            cpu.set_pc(entry);
            let registers = &mut cpu.core_mut().regs;
            registers[1] = DATA as u32;
            registers[3] = MOVE;
            registers[6] = function as u32;
            registers[7] = VERSIONS;
            cpu
        })
        .collect();
    let cpus = run_in_parallel(&space, cpus);
    let [reader, writer] = [&cpus[0], &cpus[1]];
    assert_eq!(writer.core().regs[4], VERSIONS);
    assert_eq!(reader.core().regs[9], 0, "calls of an old version");
    if let Some(stats) = reader.jit.stats().filter(|_| RegionJit::supported()) {
        assert!(stats.invalidated > 20, "{stats:?}");
    }
}

#[test]
fn stores_stay_native_beside_another_thread() {
    // loop: str r0, [r1, #4]; add r0, r0, #1; strb r0, [r1]; subs r4, r4, #1;
    // bne loop; svc #0
    let program = [
        0xe581_0004,
        0xe280_0001,
        0xe5c1_0000,
        0xe254_4001,
        0x1aff_fffa,
        0xef00_0000,
    ];
    let mut cpu = cpu_with_program(&program, 20_000);
    let space = cpu.space().clone();
    let mut other = cpu.clone_thread();
    let participant = space.ebr_domain().register();
    let _pin = participant.pin();
    assert!(matches!(cpu.run(u64::MAX), A32Exit::Svc { .. }));
    if let Some(stats) = cpu.jit.stats().filter(|_| RegionJit::supported()) {
        assert!(stats.native_instructions > 99_000, "{stats:?}");
        assert!(stats.callouts + stats.system < 100, "{stats:?}");
    }

    // A reservation of the other thread on the page ends at the store.
    let mut memory = [0; 4];
    other.mem.load_exclusive(DATA as u32 + 4, 4);
    cpu.set_pc(CODE);
    cpu.core_mut().regs[4] = 3;
    assert!(matches!(cpu.run(u64::MAX), A32Exit::Svc { .. }));
    let stored = other.mem.store_exclusive(DATA as u32 + 4, 4, 7);
    assert_eq!(stored, Some(Ok(false)));
    space.read(DATA + 4, &mut memory).unwrap();
    assert_eq!(u32::from_le_bytes(memory), 20_002);
}

#[test]
fn data_stays_little_endian_after_a_write_of_the_e_bit() {
    // mov r2, #0x200; loop: msr cpsr_x, r2; ldr r0, [r1]; vldr d1, [r1];
    // vstr d1, [r1, #8]; str r0, [r1, #16]; mrs r3, cpsr; subs r4, r4, #1;
    // bne loop; svc #0
    let program = [
        0xe3a0_2c02,
        0xe122_f002,
        0xe591_0000,
        0xed91_1b00,
        0xed81_1b02,
        0xe581_0010,
        0xe10f_3000,
        0xe254_4001,
        0x1aff_fff7,
        0xef00_0000,
    ];
    for jit in [true, false] {
        let mut cpu = cpu_with_program(&program, 200);
        cpu.set_jit(jit);
        let bytes: Vec<u8> = (1..9).collect();
        cpu.space().write_raw(DATA, &bytes).unwrap();
        assert!(matches!(cpu.run(u64::MAX), A32Exit::Svc { .. }));
        let core = cpu.core();
        assert_eq!(core.regs[0], 0x0403_0201, "{jit}");
        assert_eq!(core.vfp.dregs[1], 0x0807_0605_0403_0201, "{jit}");
        assert_eq!(core.regs[3] & 0x200, 0, "{jit}");
        let mut stored = [0; 12];
        cpu.space().read(DATA + 8, &mut stored).unwrap();
        assert_eq!(stored[..8], bytes, "{jit}");
        assert_eq!(stored[8..], bytes[..4], "{jit}");
    }
}

/// Loops of A32 and T32 code with a system call in each round, which is in an IT
/// block in T32 code. R0 has the number of calls and R3 that of rounds.
const CALLS: [(bool, &[u32]); 2] = [
    (
        false,
        &[
            0xe283_3001, // loop: add r3, r3, #1
            0xe313_0001, // tst r3, #1
            0x1280_0001, // addne r0, r0, #1
            0x1f00_0005, // svcne #5
            0xe254_4001, // subs r4, r4, #1
            0x1aff_fff9, // bne loop
            0xef00_0000, // svc #0
        ],
    ),
    (
        true,
        &[
            0x3301,      // loop: adds r3, #1
            0x0f01_f013, // tst.w r3, #1
            0xbf1c,      // itt ne
            0x3001,      // addne r0, #1
            0xdf05,      // svcne #5
            0x3c01,      // subs r4, #1
            0xd1f7,      // bne loop
            0xdf00,      // svc #0
        ],
    ),
];

/// A CPU in front of one of [`CALLS`].
fn cpu_with_calls(is_thumb: bool, program: &[u32], rounds: u32) -> A32UserCpu {
    let mut cpu = cpu_with_program(&[], rounds);
    let code: Vec<u8> = program
        .iter()
        .flat_map(|&word| {
            let is_halfword = is_thumb && word >> 16 == 0;
            let length = if is_halfword { 2 } else { 4 };
            word.to_le_bytes().into_iter().take(length)
        })
        .collect();
    cpu.space().write_raw(CODE, &code).unwrap();
    cpu.core_mut().cpsr.t = is_thumb;
    cpu
}

#[test]
fn system_calls_end_a_run_without_the_interpreter() {
    const ROUNDS: u32 = 400;
    for (is_thumb, program) in CALLS {
        for budget in [9, 50, u64::MAX] {
            let mut native = cpu_with_calls(is_thumb, program, ROUNDS);
            let mut interpreted = cpu_with_calls(is_thumb, program, ROUNDS);
            interpreted.set_jit(false);
            let mut calls = 0;
            loop {
                let steps = native.continue_instructions(budget, None);
                let expected = interpreted.continue_instructions(budget, None);
                let context = format!("thumb={is_thumb}, runs of {budget}, call {calls}");
                assert_eq!(steps.completed, expected.completed, "{context}");
                assert_eq!(steps.exit, expected.exit, "{context}");
                assert_eq!(native.core().regs, interpreted.core().regs, "{context}");
                let status = [&native, &interpreted].map(|cpu| cpu.core().cpsr.to_u32());
                assert_eq!(status[0], status[1], "{context}");
                match steps.exit {
                    None => {}
                    Some(A32Exit::Svc { imm: 5, .. }) => calls += 1,
                    Some(A32Exit::Svc { imm: 0, .. }) => break,
                    exit => panic!("{exit:?}, {context}"),
                }
            }
            assert_eq!(calls, ROUNDS / 2);
            assert_eq!(native.core().regs[0], ROUNDS / 2);
            let stats = native.jit.stats().filter(|_| RegionJit::supported());
            if let Some(stats) = stats.filter(|stats| stats.verified_instructions == 0) {
                assert_eq!(stats.callouts, 0, "{stats:?}");
                assert!(stats.system > 100, "{stats:?}");
            }
        }
    }
}

/// The time of a round of [`CALLS`], half of which make a system call. Run with
/// `--ignored --nocapture --test-threads=1`.
#[test]
#[ignore = "measurement"]
fn measure_system_calls() {
    const ROUNDS: u32 = 1_000_000;
    for (is_thumb, program) in CALLS {
        for is_native in [true, false] {
            let mut cpu = cpu_with_calls(is_thumb, program, 0);
            cpu.set_jit(is_native);
            let mut run = || {
                cpu.set_pc(CODE);
                cpu.core_mut().regs[4] = ROUNDS;
                let start = std::time::Instant::now();
                let is_last = |exit| match exit {
                    A32Exit::Svc { imm, .. } => imm == 0,
                    exit => panic!("{exit:?}"),
                };
                while !is_last(cpu.run(u64::MAX)) {}
                start.elapsed().as_nanos() as f64 / f64::from(ROUNDS)
            };
            let mut samples = [(); 9].map(|()| run());
            samples.sort_by(f64::total_cmp);
            println!(
                "[timing] host={} thumb={is_thumb} native={is_native} half a system call: \
                 ns/round min={:.1} median={:.1} max={:.1}",
                std::env::consts::ARCH,
                samples[0],
                samples[4],
                samples[8],
            );
        }
    }
}

#[test]
fn code_written_between_batches_takes_effect() {
    // loop: add r0, r0, #1; b loop
    let mut cpu = cpu_with_program(&[0xe280_0001, 0xeaff_fffd], 0);
    let steps = cpu.step_instructions(10_000, None);
    assert_eq!((steps.completed, steps.exit), (10_000, None));
    assert_eq!(cpu.core().regs[0], 5000);
    // add r0, r0, #3
    cpu.space()
        .write_raw(CODE, &0xe280_0003_u32.to_le_bytes())
        .unwrap();
    let steps = cpu.step_instructions(10_000, None);
    assert_eq!((steps.completed, steps.exit), (10_000, None));
    assert_eq!(cpu.core().regs[0], 5000 + 3 * 5000);
}

#[test]
fn cloned_arm926_user_thread_keeps_the_selected_vfp_and_jazelle_configuration() {
    let space = AddressSpace::new(SpaceConfig {
        va_limit: 1 << 32,
        arena_bytes: 0x10000,
        reserved_phys: vec![],
    })
    .unwrap();
    for has_vfp in [false, true] {
        let mut parent = A32UserCpu::new(&space);
        let profile = Aarch32CoreProfile::arm926ejs(has_vfp);
        parent.configure_core_profile(profile);
        parent.core_mut().jazelle.jmcr = JMCR_JE;
        parent.core_mut().jazelle.joscr = JOSCR_CV;
        let child = parent.clone_thread();
        assert_eq!(child.core().core_profile(), profile);
        assert_eq!(child.core().jazelle, parent.core().jazelle);
    }
}
