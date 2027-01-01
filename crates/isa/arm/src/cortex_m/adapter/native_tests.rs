//! Native execution through the vCPU interface: budgets, exits, and memory
//! that several processors and the host change.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

use super::*;
use crate::cortex_m::jit::Stats;
use crate::cortex_m::jit::tests::stress::{Generator, budget as budget_of};
use crate::cortex_m::jit::tests::{Random, compile_after, randomize, stores_directly};
use rax_state::snapshot::CortexMRegisters;

const HANDLER: u32 = 0x800;
const CODE: u32 = 0x1000;
const DATA: u32 = 0x4000;
const STACK: u32 = 0x9000;

fn memory() -> Arc<GuestMemoryMmap> {
    let memory =
        Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x1_0000)]).unwrap());
    for exception in 2..16 {
        let vector = HANDLER | 1;
        memory
            .write_slice(&vector.to_le_bytes(), GuestAddress(4 * exception))
            .unwrap();
    }
    memory
}

fn write_code(memory: &GuestMemoryMmap, address: u32, code: &[u16]) {
    let bytes: Vec<u8> = code.iter().flat_map(|half| half.to_le_bytes()).collect();
    memory
        .write_slice(&bytes, GuestAddress(address.into()))
        .unwrap();
}

fn word(memory: &GuestMemoryMmap, address: u32) -> u32 {
    memory.read_obj(GuestAddress(address.into())).unwrap()
}

fn bytes(memory: &GuestMemoryMmap) -> Vec<u8> {
    let mut bytes = vec![0; 0x1_0000];
    memory.read_slice(&mut bytes, GuestAddress(0)).unwrap();
    bytes
}

fn vcpu(id: u32, memory: &Arc<GuestMemoryMmap>, registers: &[(usize, u32)]) -> CortexMVcpu {
    let mut vcpu = CortexMVcpu::new(id, memory.clone());
    let mut regs = CortexMRegisters::default();
    regs.pc = CODE;
    regs.msp = STACK - 0x400 * id;
    for &(register, value) in registers {
        regs.r[register] = value;
    }
    vcpu.set_state(&CpuState::cortex_m(regs, Default::default()))
        .unwrap();
    vcpu
}

fn registers(vcpu: &CortexMVcpu) -> CortexMRegisters {
    match vcpu.get_state().unwrap() {
        CpuState::CortexM(state) => state.regs,
        other => panic!("expected Cortex-M state, got {other:?}"),
    }
}

/// `None` with `RAX_NO_JIT`.
fn stats(vcpu: &CortexMVcpu) -> Option<Stats> {
    vcpu.cpu.jit.as_ref().map(|jit| jit.stats)
}

/// The instructions of native code. If code is compiled after no `arrivals`, the
/// interpreter executed only the first instructions of the `starts` that are
/// also stops, which no region contains.
fn count_native(vcpu: &CortexMVcpu, arrivals: u32, starts: u64) -> u64 {
    let Some(stats) = stats(vcpu) else {
        return 0;
    };
    assert_eq!(stats.interpreted, 0);
    assert!(arrivals != 0 || stats.cold == starts, "{starts}: {stats:?}");
    stats.native
}

/// Whether every run of a region ends after a few passes and is repeated.
fn is_verifying() -> bool {
    std::env::var_os("RAX_JIT_VERIFY").is_some()
}

/// Copies words, counts them and sleeps:
///
/// ```text
/// loop: ldr r3, [r0], #4
///       str r3, [r1], #4
///       bl count
///       subs r2, #1
///       bne loop
///       wfi
///       b .
/// count: ldr r4, [r5]
///       adds r4, #1
///       str r4, [r5]
///       bx lr
/// ```
const COPY: [u16; 14] = [
    0xF850, 0x3B04, 0xF841, 0x3B04, 0xF000, 0xF804, 0x3A01, 0xD1F7, 0xBF30, 0xE7FE, 0x682C, 0x3401,
    0x602C, 0x4770,
];

fn copying(words: u32) -> (CortexMVcpu, Arc<GuestMemoryMmap>) {
    let memory = memory();
    write_code(&memory, CODE, &COPY);
    for index in 0..words {
        memory
            .write_obj(index * 3 + 1, GuestAddress(u64::from(DATA + 4 * index)))
            .unwrap();
    }
    let registers = [
        (0, DATA),
        (1, DATA + 0x1000),
        (2, words),
        (5, DATA + 0x2000),
    ];
    (vcpu(0, &memory, &registers), memory)
}

#[test]
fn run_executes_natively_until_the_exit() {
    const WORDS: u32 = 900;
    let (mut vcpu, memory) = copying(WORDS);
    assert!(matches!(vcpu.run().unwrap(), VcpuExit::Hlt));
    for index in 0..WORDS {
        assert_eq!(word(&memory, DATA + 0x1000 + 4 * index), index * 3 + 1);
    }
    assert_eq!(word(&memory, DATA + 0x2000), WORDS);
    let instructions = u64::from(WORDS) * 9 + 1;
    assert_eq!(vcpu.instruction_count(), instructions);
    assert_eq!(registers(&vcpu).pc, CODE + 18);
    if let Some(stats) = stats(&vcpu) {
        assert!(stats.native > instructions * 9 / 10, "{stats:?}");
    }
    // The processor stays asleep until it is woken.
    assert!(matches!(vcpu.run().unwrap(), VcpuExit::Hlt));
    assert_eq!(vcpu.instruction_count(), instructions);
}

/// The budget runner retires what single steps retire, for every way a run
/// can stop.
#[test]
fn budgets_agree_with_single_steps() {
    use rax_contracts::budget::{self, ErrorRetirement};

    // adds r0, #1; cmp r0, #50; bne .-4, and then one of the endings.
    let endings: [&[u16]; 6] = [
        &[0xBF30],         // wfi
        &[0xDF01, 0xE7FE], // svc #1; b .
        &[0xBE00],         // bkpt
        &[0xDE00],         // udf
        &[0x6808],         // ldr r0, [r1] outside of memory
        &[0xE891, 0x000C], // ldm r1, {r2, r3} at an odd address
    ];
    for (ending, code) in endings.into_iter().enumerate() {
        for limit in [1, 2, 7, 100, 151, 152, 153, 1000] {
            let mut program = vec![0x3001, 0x2832, 0xD1FC];
            program.extend(code);
            let prepare = || {
                let memory = memory();
                write_code(&memory, CODE, &program);
                // adds r7, #1; bx lr
                write_code(&memory, HANDLER, &[0x3701, 0x4770]);
                let address = if ending == 5 { DATA + 1 } else { 0x2000_0000 };
                vcpu(0, &memory, &[(1, address)])
            };
            let mut native = prepare();
            let mut stepped = prepare();
            for run in 0..12 {
                let describe = |run: RetirementRun| (run.retired, format!("{:?}", run.stop));
                let actual = describe(native.run_retirement_budget(limit).unwrap());
                let by_steps =
                    budget::run(&mut stepped, limit, ErrorRetirement::NoRetirement).unwrap();
                let expected = describe(by_steps);
                assert_eq!(
                    actual, expected,
                    "ending {ending}, budget {limit}, run {run}"
                );
                assert_eq!(
                    native.capture_private().unwrap().data,
                    stepped.capture_private().unwrap().data
                );
            }
        }
    }
}

/// Random programs with exclusives, exceptions and stores into their code do
/// the same in both engines. Single steps between the runs leave reservations
/// and changed code to native code.
#[test]
fn random_programs_agree_with_single_steps() {
    use rax_contracts::budget::{self, ErrorRetirement};

    const PROGRAMS: u32 = 40;
    let mut random = Random::new(0x2BAD_CAFE);
    for variant in [
        CortexMVariant::CortexM0,
        CortexMVariant::CortexM3,
        CortexMVariant::CortexM4,
    ] {
        let mut generator = Generator::new(variant, &mut random);
        let mut native_instructions = 0;
        for number in 0..PROGRAMS {
            let program = generator.program(&mut random);
            let prepare = || {
                let memory = memory();
                write_code(&memory, HANDLER, &[0xBE00; ((DATA - HANDLER) / 2) as usize]);
                for (address, code) in &program {
                    write_code(&memory, *address, code);
                }
                let vcpu = CortexMVcpu::with_variant(0, memory.clone(), variant);
                (vcpu, memory)
            };
            let (mut native, native_memory) = prepare();
            let (mut stepped, stepped_memory) = prepare();
            let arrivals = random.below(8);
            compile_after(&mut native.cpu, arrivals);
            let mut running = false;
            for round in 0..40 {
                if !running {
                    randomize(&mut native.cpu, &mut random.clone());
                    randomize(&mut stepped.cpu, &mut random);
                    for vcpu in [&mut native, &mut stepped] {
                        vcpu.wake();
                        vcpu.set_current_pc(CODE.into()).unwrap();
                    }
                }
                for _ in 0..random.below(4) {
                    let [first, second] =
                        [&mut native, &mut stepped].map(|vcpu| format!("{:?}", vcpu.step_insn()));
                    assert_eq!(first, second);
                }
                let limit = budget_of(&mut random);
                let actual = native.run_retirement_budget(limit).unwrap();
                let expected =
                    budget::run(&mut stepped, limit, ErrorRetirement::NoRetirement).unwrap();
                running = matches!(actual.stop, RetirementStop::BudgetExhausted);
                let context = || {
                    format!("{variant:?} program {number}, round {round} of {limit}: {program:x?}")
                };
                assert_eq!(
                    (actual.retired, format!("{:?}", actual.stop)),
                    (expected.retired, format!("{:?}", expected.stop)),
                    "{}",
                    context()
                );
                let [first, second] =
                    [&native, &stepped].map(|vcpu| format!("{:x?}", registers(vcpu)));
                assert_eq!(first, second, "{}", context());
                let [first, second] =
                    [&native, &stepped].map(|vcpu| vcpu.capture_private().unwrap().data);
                assert_eq!(first, second, "{}", context());
                assert!(
                    bytes(&native_memory) == bytes(&stepped_memory),
                    "memory of {}",
                    context()
                );
            }
            native_instructions += count_native(&native, arrivals, 0);
        }
        println!("{variant:?}: {native_instructions} native instructions");
        if std::env::var_os("RAX_NO_JIT").is_none() {
            assert!(native_instructions > u64::from(PROGRAMS) * 100);
        }
    }
}

/// A run that has to stop in front of an instruction uses native code for the
/// others, wherever that instruction is, and then continues behind it.
#[test]
fn batches_stop_in_front_of_an_instruction() {
    // loop: adds r0, #1; adds r1, #1; subs r2, #1; bne loop; wfi
    let code = [0x3001, 0x3101, 0x3A01, 0xD1FB, 0xBF30];
    const ROUNDS: u32 = 1000;
    let memory = memory();
    write_code(&memory, CODE, &code);
    let mut vcpu = vcpu(0, &memory, &[(2, ROUNDS)]);
    let mut attempted = 0;
    let mut run = |vcpu: &mut CortexMVcpu, budget: u64, until: Option<u32>| {
        let result = vcpu.step_insns(budget, until.map(u64::from), &mut attempted);
        (attempted, format!("{:?}", result.unwrap()))
    };
    // Nothing executes if the first instruction is already the last.
    for (budget, until) in [(0, None), (100, Some(CODE))] {
        assert_eq!(run(&mut vcpu, budget, until), (CODE.into(), "None".into()));
        assert_eq!(vcpu.instruction_count(), 0);
    }
    // One pass at a time ends in the middle of the loop.
    for pass in 1..=100 {
        let _ = run(&mut vcpu, 1 << 20, Some(CODE + 4));
        assert_eq!(registers(&vcpu).pc, CODE + 4);
        assert_eq!(registers(&vcpu).r[..3], [pass, pass, ROUNDS - pass + 1]);
        assert!(run(&mut vcpu, 1, None).1 == "None");
    }
    let before = stats(&vcpu);
    let exit = run(&mut vcpu, 1 << 20, Some(CODE + 8));
    assert_eq!(exit.1, "None");
    assert_eq!(registers(&vcpu).pc, CODE + 8);
    assert_eq!(registers(&vcpu).r[..3], [ROUNDS, ROUNDS, 0]);
    if let (Some(before), Some(after)) = (before, stats(&vcpu)) {
        assert!(after.native - before.native > 3000, "{before:?} {after:?}");
    }
    // The address of an instruction that exits is not the address after it.
    assert_eq!(
        run(&mut vcpu, 5, None),
        ((CODE + 8).into(), "Some(Hlt)".into())
    );
    assert_eq!(registers(&vcpu).pc, CODE + 10);
}

/// Batches of random programs that stop at random instructions do what single
/// steps do.
#[test]
fn random_batches_agree_with_single_steps() {
    const PROGRAMS: u32 = 60;
    let mut random = Random::new(0x0BA7_C4E5);
    let mut generator = Generator::new(CortexMVariant::CortexM4, &mut random);
    let mut native_instructions = 0;
    let mut stops = 0;
    let mut stops_at_ranges = 0;
    for number in 0..PROGRAMS {
        let program = generator.program(&mut random);
        let prepare = || {
            let memory = memory();
            write_code(&memory, HANDLER, &[0xBE00; ((DATA - HANDLER) / 2) as usize]);
            for (address, code) in &program {
                write_code(&memory, *address, code);
            }
            (CortexMVcpu::new(0, memory.clone()), memory)
        };
        let (mut native, native_memory) = prepare();
        let (mut stepped, stepped_memory) = prepare();
        let arrivals = random.below(4);
        compile_after(&mut native.cpu, arrivals);
        let mut visited = vec![u64::from(CODE)];
        let mut running = false;
        // The last half of the rounds has other stops from time to time.
        let mut ranges = Arc::new(StopRanges::default());
        let mut starts_at_stops = 0;
        for round in 0..40 {
            if !running {
                randomize(&mut native.cpu, &mut random.clone());
                randomize(&mut stepped.cpu, &mut random);
                for vcpu in [&mut native, &mut stepped] {
                    vcpu.wake();
                    vcpu.set_current_pc(CODE.into()).unwrap();
                }
            }
            let budget = budget_of(&mut random);
            let until = (random.below(3) != 0)
                .then(|| visited[random.below(visited.len() as u32) as usize]);
            if round >= 20 && round % 4 == 0 {
                let count = random.below(3);
                ranges = Arc::new(StopRanges::new((0..count).map(|_| {
                    let first = visited[random.below(visited.len() as u32) as usize];
                    (first, first + u64::from(random.below(6)))
                })));
                assert!(native.set_stop_ranges(&ranges));
            }
            let mut attempted = 0;
            let result = native.step_insns(budget, until, &mut attempted);
            let mut expected = (0, Ok(None));
            for step in 0..budget {
                expected.0 = stepped.current_pc();
                let is_stop = step != 0 && ranges.contains(expected.0);
                stops_at_ranges += u32::from(is_stop);
                if is_stop || until == Some(expected.0) {
                    stops += 1;
                    break;
                }
                // There is no instruction if EPSR.T is clear, only a fault.
                let is_start_at_stop = ranges.contains(expected.0) && stepped.cpu.thumb_state();
                starts_at_stops += u64::from(is_start_at_stop);
                visited.push(expected.0);
                expected.1 = stepped.step_insn();
                if !matches!(expected.1, Ok(None)) {
                    break;
                }
            }
            running = matches!(expected.1, Ok(None));
            visited.drain(..visited.len().saturating_sub(64));
            let context = || {
                format!(
                    "program {number}, round {round} of {budget} to {until:x?} and {ranges:x?}: \
                     {program:x?}"
                )
            };
            assert_eq!(
                format!("{result:?}"),
                format!("{:?}", expected.1),
                "{}",
                context()
            );
            if !running {
                assert_eq!(attempted, expected.0, "{}", context());
            }
            let [first, second] =
                [&native, &stepped].map(|vcpu| vcpu.capture_private().unwrap().data);
            let [actual, wanted] = [&native, &stepped]
                .map(registers)
                .map(|r| format!("{r:x?}"));
            assert_eq!(actual, wanted, "{}", context());
            assert_eq!(first, second, "{}", context());
            assert!(
                bytes(&native_memory) == bytes(&stepped_memory),
                "memory of {}",
                context()
            );
        }
        native_instructions += count_native(&native, arrivals, starts_at_stops);
    }
    println!("{native_instructions} native instructions, {stops} stops");
    assert!(stops > PROGRAMS);
    assert!(stops_at_ranges > PROGRAMS / 2, "{stops_at_ranges}");
    if std::env::var_os("RAX_NO_JIT").is_none() {
        assert!(native_instructions > u64::from(PROGRAMS) * 100);
    }
}

/// Two processors that run the same random program in turns on one memory.
/// Each changes the data, the code and the reservations of the other between
/// two of its runs.
#[test]
fn processors_that_take_turns_agree_with_single_steps() {
    use rax_contracts::budget::{self, ErrorRetirement};

    const PROGRAMS: u32 = 30;
    let mut random = Random::new(0x7047_0E75);
    let mut generator = Generator::new(CortexMVariant::CortexM4, &mut random);
    let mut native_instructions = 0;
    for number in 0..PROGRAMS {
        let program = generator.program(&mut random);
        let prepare = || {
            let memory = memory();
            write_code(&memory, HANDLER, &[0xBE00; ((DATA - HANDLER) / 2) as usize]);
            for (address, code) in &program {
                write_code(&memory, *address, code);
            }
            let vcpus = [0, 1].map(|id| CortexMVcpu::new(id, memory.clone()));
            (vcpus, memory)
        };
        let (mut native, native_memory) = prepare();
        let (mut stepped, stepped_memory) = prepare();
        let arrivals = random.below(4);
        for vcpu in &mut native {
            compile_after(&mut vcpu.cpu, arrivals);
        }
        let mut running = [false; 2];
        for turn in 0..120 {
            let id = turn % 2;
            if !running[id] {
                randomize(&mut native[id].cpu, &mut random.clone());
                randomize(&mut stepped[id].cpu, &mut random);
                for vcpu in [&mut native[id], &mut stepped[id]] {
                    vcpu.wake();
                    vcpu.set_current_pc(CODE.into()).unwrap();
                }
            }
            let limit = budget_of(&mut random).min(400);
            let actual = native[id].run_retirement_budget(limit).unwrap();
            let expected =
                budget::run(&mut stepped[id], limit, ErrorRetirement::NoRetirement).unwrap();
            running[id] = matches!(actual.stop, RetirementStop::BudgetExhausted);
            let context =
                || format!("program {number}, turn {turn} of {limit} instructions: {program:x?}");
            assert_eq!(
                (actual.retired, format!("{:?}", actual.stop)),
                (expected.retired, format!("{:?}", expected.stop)),
                "{}",
                context()
            );
            // The private state holds the reservation, which a turn of one
            // processor can clear for the other.
            for (first, second) in native.iter().zip(&stepped) {
                assert_eq!(
                    format!("{:x?}", registers(first)),
                    format!("{:x?}", registers(second)),
                    "{}",
                    context()
                );
                assert_eq!(
                    first.capture_private().unwrap().data,
                    second.capture_private().unwrap().data,
                    "{}",
                    context()
                );
            }
            assert!(
                bytes(&native_memory) == bytes(&stepped_memory),
                "memory of {}",
                context()
            );
        }
        for vcpu in &native {
            native_instructions += count_native(vcpu, arrivals, 0);
        }
    }
    println!("{native_instructions} native instructions");
    if std::env::var_os("RAX_NO_JIT").is_none() {
        assert!(native_instructions > u64::from(PROGRAMS) * 200);
    }
}

#[test]
fn a_zero_budget_does_nothing() {
    let (mut vcpu, _) = copying(10);
    let run = vcpu.run_retirement_budget(0).unwrap();
    assert_eq!(run.retired, 0);
    assert!(matches!(run.stop, RetirementStop::BudgetExhausted));
    assert_eq!(vcpu.instruction_count(), 0);
}

/// The host writes code and data through the shared memory between two runs.
#[test]
fn the_host_replaces_code_between_runs() {
    let memory = memory();
    // loop: adds r0, #1; adds r1, #1; b loop
    write_code(&memory, CODE, &[0x3001, 0x3101, 0xE7FC]);
    let mut vcpu = vcpu(0, &memory, &[]);
    vcpu.run_retirement_budget(3000).unwrap();
    assert_eq!(registers(&vcpu).r[..2], [1000, 1000]);
    // adds r1, #2
    write_code(&memory, CODE + 2, &[0x3102]);
    vcpu.run_retirement_budget(3000).unwrap();
    assert_eq!(registers(&vcpu).r[..2], [2000, 3000]);
    // The host also moves the PC.
    vcpu.set_current_pc((CODE + 2).into()).unwrap();
    vcpu.run_retirement_budget(2).unwrap();
    assert_eq!(registers(&vcpu).r[..2], [2000, 3002]);
}

/// A reservation of the host-visible monitor ends with a native store.
#[test]
fn stores_clear_the_reservation() {
    // loop: ldrex r0, [r1]; str r2, [r1, r3]; strex r4, r0, [r1]
    // adds r5, r5, r4; subs r6, #1; bne loop; wfi
    let code = [
        0xE851, 0x0F00, 0x50CA, 0xE841, 0x0400, 0x192D, 0x3E01, 0xD1F7, 0xBF30,
    ];
    // In the granule of the reservation, in its page, and in another page.
    for (offset, fails) in [(4, true), (0x100, false), (0x1000, false)] {
        let memory = memory();
        write_code(&memory, CODE, &code);
        let mut vcpu = vcpu(0, &memory, &[(1, DATA), (3, offset), (6, 200)]);
        assert!(matches!(vcpu.run().unwrap(), VcpuExit::Hlt));
        assert_eq!(
            registers(&vcpu).r[5],
            if fails { 200 } else { 0 },
            "offset {offset:#x}"
        );
        assert!(vcpu.exclusive.get().is_none());
    }
}

/// The reservation of an exclusive load that the interpreter executes also
/// ends with a native store, whose page native code has written before.
#[test]
fn native_stores_clear_the_reservation_of_the_interpreter() {
    let code = [
        0x600A, // loop: str r2, [r1]
        0x3E01, // subs r6, #1
        0xD1FC, // bne loop
        0xE851, 0x0F00, // ldrex r0, [r1]
        0x50CA, // str r2, [r1, r3]
        0xE841, 0x0400, // strex r4, r0, [r1]
        0xBF30, // wfi
    ];
    let ldrex = CODE + 6;
    for (offset, fails) in [(4, true), (0x100, false)] {
        let memory = memory();
        write_code(&memory, CODE, &code);
        let mut vcpu = vcpu(0, &memory, &[(1, DATA), (3, offset), (6, 200)]);
        // Stores to the page of the reservation run natively before the
        // exclusive load, which is a single step.
        vcpu.run_retirement_budget(600).unwrap();
        assert_eq!(registers(&vcpu).pc, ldrex);
        assert!(vcpu.step_insn().unwrap().is_none());
        assert!(vcpu.exclusive.get().is_some());
        compile_after(&mut vcpu.cpu, 1);
        assert!(matches!(vcpu.run().unwrap(), VcpuExit::Hlt));
        assert_eq!(
            registers(&vcpu).r[4],
            u32::from(fails),
            "offset {offset:#x}"
        );
    }
}

/// The frame of an exception ends the reservations of other processors in it,
/// also when earlier frames did not have to be reported.
#[test]
fn frames_end_the_reservations_of_other_processors() {
    let memory = memory();
    // loop: svc #0; b loop
    write_code(&memory, CODE, &[0xDF00, 0xE7FD]);
    // bx lr
    write_code(&memory, HANDLER, &[0x4770]);
    let mut first = vcpu(0, &memory, &[]);
    let second = vcpu(1, &memory, &[]);
    for reserved in [STACK - 0x20, STACK - 4, STACK] {
        for _ in 0..3 {
            first.run_retirement_budget(300).unwrap();
            let address = u64::from(reserved);
            let bytes = second.exclusive.read_exclusive(&memory, address, 4);
            // One round of the loop.
            first.run_retirement_budget(3).unwrap();
            let is_kept = second
                .exclusive
                .write_exclusive(&memory, address, &bytes.unwrap());
            assert_eq!(is_kept.unwrap(), reserved == STACK, "{reserved:#x}");
        }
    }
    assert_eq!(registers(&first).pc, CODE);
}

/// Every processor adds to one counter with exclusives while the others do.
#[test]
fn processors_add_atomically() {
    const PROCESSORS: u32 = 4;
    const ROUNDS: u32 = 5000;
    // retry: ldrex r0, [r1]; adds r0, #1; strex r2, r0, [r1]; cmp r2, #0
    // bne retry; ldr r7, [r3]; adds r7, #1; str r7, [r3]; subs r4, #1
    // bne retry; wfi
    let code = [
        0xE851, 0x0F00, 0x3001, 0xE841, 0x0200, 0x2A00, 0xD1F8, 0x681F, 0x3701, 0x601F, 0x3C01,
        0xD1F3, 0xBF30,
    ];
    let memory = memory();
    write_code(&memory, CODE, &code);
    let mut vcpus: Vec<_> = (0..PROCESSORS)
        .map(|id| {
            let own = DATA + 0x100 + 4 * id;
            vcpu(id, &memory, &[(1, DATA), (3, own), (4, ROUNDS)])
        })
        .collect();
    std::thread::scope(|scope| {
        for vcpu in &mut vcpus {
            scope.spawn(|| assert!(matches!(vcpu.run().unwrap(), VcpuExit::Hlt)));
        }
    });
    assert_eq!(word(&memory, DATA), PROCESSORS * ROUNDS);
    for id in 0..PROCESSORS {
        assert_eq!(word(&memory, DATA + 0x100 + 4 * id), ROUNDS);
    }
}

/// Stores R3, which it increments, until the word at R2 is not zero:
///
/// ```text
/// loop: str r3, [r1]
///       adds r3, #1
///       ldr r4, [r2]
///       cmp r4, #0
///       beq loop
///       wfi
/// ```
const COUNTING: [u16; 6] = [0x600B, 0x3301, 0x6814, 0x2C00, 0xD0FA, 0xBF30];

/// Processors on one memory store directly. That ends for a page when one of
/// them reserves a word in it, and begins again after many reported stores.
#[test]
fn a_reservation_ends_the_direct_stores_to_its_page() {
    let memory = memory();
    write_code(&memory, CODE, &COUNTING);
    // ldrex r0, [r1]; strex r2, r0, [r1]
    let exclusives = CODE + 0x100;
    write_code(&memory, exclusives, &[0xE851, 0x0F00, 0xE841, 0x0200]);
    let mut first = vcpu(0, &memory, &[(1, DATA), (2, DATA + 0x1000)]);
    let mut second = vcpu(1, &memory, &[(1, DATA), (2, 7)]);
    second.set_current_pc(exclusives.into()).unwrap();
    let mut store = |rounds: u64, is_direct: bool| {
        first.run_retirement_budget(5 * rounds).unwrap();
        let actual = stores_directly(&mut first.cpu, DATA);
        assert_eq!(actual.unwrap_or(is_direct), is_direct);
    };
    store(100, true);
    for (stores, fails) in [(20, 1), (0, 0), (100, 1)] {
        assert!(second.step_insn().unwrap().is_none());
        if stores != 0 {
            store(stores, false);
        }
        assert!(second.step_insn().unwrap().is_none());
        assert_eq!(registers(&second).r[2], fails, "after {stores} stores");
        second.set_current_pc(exclusives.into()).unwrap();
        store(20, false);
        store(300, true);
    }
}

/// The same while the stores continue in another thread.
#[test]
fn direct_stores_end_the_reservations_of_other_processors() {
    let memory = memory();
    write_code(&memory, CODE, &COUNTING);
    let mut storing = vcpu(0, &memory, &[(1, DATA), (2, DATA + 0x1000)]);
    let reserving = vcpu(1, &memory, &[]).exclusive;
    let wait_until = |distance: u32| {
        let start = word(&memory, DATA);
        while word(&memory, DATA).wrapping_sub(start) < distance {
            std::thread::yield_now();
        }
    };
    std::thread::scope(|scope| {
        let worker = scope.spawn(|| storing.run().unwrap());
        let kept = (0..300).find(|round| {
            // Most reservations meet direct stores, some meet reported ones.
            wait_until(if round % 8 == 0 { 10 } else { 2000 });
            let bytes = reserving.read_exclusive(&memory, DATA.into(), 4).unwrap();
            wait_until(1);
            reserving
                .write_exclusive(&memory, DATA.into(), &bytes)
                .unwrap()
        });
        let stop = 1u32.to_le_bytes();
        rax_memory::reservations::write(&memory, u64::from(DATA) + 0x1000, &stop).unwrap();
        assert!(matches!(worker.join().unwrap(), VcpuExit::Hlt));
        assert_eq!(kept, None, "a reservation outlived a store in this round");
    });
}

/// A processor in a native loop sees that another one replaced its code. The
/// second processor is created while the first one runs.
#[test]
fn a_new_processor_changes_running_code() {
    let memory = memory();
    // loop: ldr r0, [r1]; adds r0, #1; str r0, [r1]; b loop
    write_code(&memory, CODE, &[0x6808, 0x3001, 0x6008, 0xE7FB]);
    // strh r2, [r3]; wfi
    write_code(&memory, CODE + 0x100, &[0x801A, 0xBF30]);
    let mut first = vcpu(0, &memory, &[(1, DATA)]);
    let running = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let worker = scope.spawn(|| {
            running.store(true, Ordering::Release);
            first.run().unwrap()
        });
        while !running.load(Ordering::Acquire) || word(&memory, DATA) < 10_000 {
            std::thread::yield_now();
        }
        // The first instruction of the loop becomes WFI. The first processor
        // knows of the second one when `vcpu` returns, so a single write is
        // enough.
        let mut second = vcpu(1, &memory, &[(2, 0xBF30), (3, CODE)]);
        second.set_current_pc((CODE + 0x100).into()).unwrap();
        second.run().unwrap();
        assert!(matches!(worker.join().unwrap(), VcpuExit::Hlt));
    });
    assert_eq!(registers(&first).pc, CODE + 2);
}

/// A processor that stores directly because it is alone does so in announced
/// sessions, for which a new processor waits.
#[test]
fn a_new_processor_waits_for_direct_stores() {
    let memory = memory();
    write_code(&memory, CODE, &COUNTING);
    let mut first = vcpu(0, &memory, &[(1, DATA), (2, DATA + 0x1000)]);
    first.run_retirement_budget(5_000).unwrap();
    if stores_directly(&mut first.cpu, DATA).is_none() {
        // Nothing runs natively.
        return;
    }
    // The processor has given up its pointers since the last session.
    let has_new_revocation = first.exclusive.begin_direct_stores();
    assert!(!has_new_revocation);
    let second = std::thread::scope(|scope| {
        let worker = scope.spawn(|| vcpu(1, &memory, &[]));
        std::thread::sleep(std::time::Duration::from_millis(20));
        let has_waited = !worker.is_finished();
        let is_revoked = first.exclusive.take_revocation();
        first.exclusive.end_direct_stores();
        assert!(has_waited && is_revoked);
        worker.join().unwrap()
    });

    // A store after the reservation of the new processor ends it, whichever
    // way the first one stores.
    let bytes = second
        .exclusive
        .read_exclusive(&memory, DATA.into(), 4)
        .unwrap();
    first.run_retirement_budget(5).unwrap();
    let is_kept = second
        .exclusive
        .write_exclusive(&memory, DATA.into(), &bytes);
    assert!(!is_kept.unwrap());
}

/// Reservations of processors that are created while another one stores
/// directly.
#[test]
fn direct_stores_end_the_reservations_of_new_processors() {
    let memory = memory();
    write_code(&memory, CODE, &COUNTING);
    let stop = u64::from(DATA) + 0x1000;
    for round in 0..200 {
        memory.write_obj(0u32, GuestAddress(stop)).unwrap();
        let mut storing = vcpu(0, &memory, &[(1, DATA), (2, DATA + 0x1000)]);
        let start = word(&memory, DATA);
        let passes = || word(&memory, DATA).wrapping_sub(start);
        std::thread::scope(|scope| {
            let worker = scope.spawn(|| storing.run().unwrap());
            while passes() < 2_000 {
                std::thread::yield_now();
            }
            let reserving = vcpu(1, &memory, &[]).exclusive;
            let bytes = reserving.read_exclusive(&memory, DATA.into(), 4).unwrap();
            let reserved = passes();
            while passes() == reserved {
                std::hint::spin_loop();
            }
            let is_kept = reserving.write_exclusive(&memory, DATA.into(), &bytes);
            rax_memory::reservations::write(&memory, stop, &1u32.to_le_bytes()).unwrap();
            assert!(matches!(worker.join().unwrap(), VcpuExit::Hlt));
            assert!(!is_kept.unwrap(), "round {round}");
        });
    }
}

/// Guest memory with a second region that starts and ends inside pages. Its
/// guest pages are not host pages.
fn unaligned_memory() -> Arc<GuestMemoryMmap> {
    let regions = [
        (GuestAddress(0), 0x1_0800),
        (GuestAddress(0x2000_0400), 0x4000),
    ];
    Arc::new(GuestMemoryMmap::<()>::from_ranges(&regions).unwrap())
}

/// A store to another granule of the reserved page does not let the next store
/// pass the monitor.
#[test]
fn every_store_to_the_reserved_page_reaches_the_monitor() {
    let code = [
        0xE851, 0x0F00, // loop: ldrex r0, [r1]
        0x50CA, // str r2, [r1, r3]
        0x604A, // str r2, [r1, #4]
        0xE841, 0x0400, // strex r4, r0, [r1]
        0x192D, // adds r5, r5, r4
        0x3E01, // subs r6, #1
        0xD1F6, // bne loop
        0xBF30, // wfi
    ];
    for address in [DATA, 0x2000_1000, 0x2000_1BC0, 0x2000_1C00, 0x2000_1F00] {
        let memory = unaligned_memory();
        write_code(&memory, CODE, &code);
        let mut vcpu = vcpu(0, &memory, &[(1, address), (3, 0x80), (6, 200)]);
        assert!(matches!(vcpu.run().unwrap(), VcpuExit::Hlt));
        assert_eq!(registers(&vcpu).r[5], 200, "{address:#x}");
    }
}

/// The program of a processor that waits for new code. It counts the passes
/// through its loop, whose divisions make them long. The host replaces the
/// instruction behind the ISB before it sets the flag.
fn waiting_program() -> (Vec<u16>, u32) {
    let mut code = [0xFB93, 0xF3F5].repeat(250); // sdiv r3, r3, r5
    let back = |from: usize| 0xE000 | 0usize.wrapping_sub(from + 2) as u16 & 0x7FF;
    let start = code.len();
    code.extend([
        0x3701, // adds r7, #1
        0x608F, // str r7, [r1, #8]
        0x68C8, // ldr r0, [r1, #12]
        0xB948, // cbnz r0, end
        0x6808, // ldr r0, [r1]
        0x42B0, // cmp r0, r6
        0xD000, // beq ready
        back(start + 7),
        0xF3BF,
        0x8F6F, // ready: isb
        0x3201, // adds r2, #1, which the host replaces
        0x604A, // str r2, [r1, #4]
        0x3601, // adds r6, #1
        back(start + 13),
        0xBF30, // end: wfi
    ]);
    (code, 2 * (start as u32 + 10))
}

/// Runs [`waiting_program`] at `start` while another thread replaces its
/// instruction, either as a second processor or as a device. Returns how often
/// the old instruction was executed, and what native code did.
fn replace_waiting_code(start: u32, by_device: bool) -> (u32, Option<Stats>) {
    const ROUNDS: u32 = 60;
    let (code, replaced) = waiting_program();
    let memory = unaligned_memory();
    write_code(&memory, start, &code);
    let mut waiting = vcpu(0, &memory, &[(1, DATA), (3, 0x7FFF_FFFF), (5, 1), (6, 1)]);
    waiting.set_current_pc(start.into()).unwrap();
    compile_after(&mut waiting.cpu, 1);
    let _other = (!by_device).then(|| vcpu(1, &memory, &[]));
    let device = rax_memory::reservations::DeviceMemory::new(memory.clone());
    let write = |address: u32, bytes: &[u8]| {
        if by_device {
            device.write(address.into(), bytes).unwrap();
        } else {
            rax_memory::reservations::write(&memory, address.into(), bytes).unwrap();
        }
    };
    let wait_for = |address: u32, ready: &dyn Fn(u32) -> bool| loop {
        let value = word(&memory, address);
        if ready(value) {
            return value;
        }
        std::thread::yield_now();
    };
    let mut stale = 0;
    std::thread::scope(|scope| {
        let worker = scope.spawn(|| waiting.run().unwrap());
        let mut sum = 0;
        for round in 1..=ROUNDS {
            // The changed code is compiled again after at most 256 passes.
            let passes = word(&memory, DATA + 8);
            wait_for(DATA + 8, &|now| now.wrapping_sub(passes) > 300);
            // adds r2, #1, or adds r2, #2
            let added = 1 + round % 2;
            write(start + replaced, &(0x3200 | added as u16).to_le_bytes());
            write(DATA, &round.to_le_bytes());
            let new = wait_for(DATA + 4, &|now| now != sum);
            stale += u32::from(new - sum != added);
            sum = new;
        }
        write(DATA + 12, &1u32.to_le_bytes());
        assert!(matches!(worker.join().unwrap(), VcpuExit::Hlt));
    });
    (stale, stats(&waiting))
}

/// Code in a whole page, in the incomplete last page of a region, and in a page
/// that is not a host page.
const WAITING_PLACES: [u32; 3] = [CODE, 0x1_0000, 0x2000_1900];

/// After an ISB a processor executes the code that another one wrote before it
/// set a flag, wherever that code is in memory.
#[test]
fn an_isb_makes_new_code_visible() {
    for start in WAITING_PLACES {
        let (stale, stats) = replace_waiting_code(start, false);
        // Other processors cannot report writes to code in incomplete pages.
        if let Some(stats) = stats {
            assert_eq!(stats.native > 10_000, start == CODE, "{stats:?}");
        }
        assert_eq!(stale, 0, "old instructions executed at {start:#x}");
    }
}

/// A device can replace code while the only processor runs it. There is no
/// other processor then, so the monitors of the memory do not tell that it is
/// shared.
#[test]
fn an_isb_makes_code_from_a_device_visible() {
    if is_verifying() {
        // The device changes memory between the two runs that are compared.
        return;
    }
    for start in WAITING_PLACES {
        let (stale, stats) = replace_waiting_code(start, true);
        if let Some(stats) = stats {
            assert!(stats.native > 10_000, "{stats:?}");
        }
        assert_eq!(stale, 0, "old instructions executed at {start:#x}");
    }
}

/// The pages of a processor's code are known to everybody who writes memory,
/// but its own stores beside the code do not interrupt it.
#[test]
fn stores_beside_code_do_not_leave_native_code() {
    const ROUNDS: u32 = 10_000;
    let code = [
        0x600B, // loop: str r3, [r1]
        0x3301, // adds r3, #1
        0xE850, 0x4F00, // ldrex r4, [r0]
        0x3401, // adds r4, #1
        0xE840, 0x4500, // strex r5, r4, [r0]
        0x4293, // cmp r3, r2
        0xD1F6, // bne loop
        0xBF30, // wfi
    ];
    // In the page of the code, and in the words behind it.
    for [exclusive, plain] in [[0x900, 0x800], [0x18, 0x1C]] {
        let memory = memory();
        write_code(&memory, CODE, &code);
        let registers = [(0, CODE + exclusive), (1, CODE + plain), (2, ROUNDS)];
        let mut vcpu = vcpu(0, &memory, &registers);
        assert!(matches!(vcpu.run().unwrap(), VcpuExit::Hlt));
        assert_eq!(word(&memory, CODE + plain), ROUNDS - 1);
        assert_eq!(word(&memory, CODE + exclusive), ROUNDS);
        if let Some(stats) = stats(&vcpu) {
            assert!(stats.native > 6 * u64::from(ROUNDS), "{stats:?}");
            assert!(stats.entries < 100 || is_verifying(), "{stats:?}");
        }
    }
}

/// Accesses across the regions of guest memory and at their ends.
#[test]
fn memory_regions_end_natively() {
    let regions = [
        (GuestAddress(0), 0x3000),
        (GuestAddress(0x3000), 0x1000),
        (GuestAddress(0x5000), 0x800),
    ];
    let memory = Arc::new(GuestMemoryMmap::<()>::from_ranges(&regions).unwrap());
    // ldr r0, [r1]; str r0, [r1]; adds r2, #1; b .-6
    write_code(&memory, CODE, &[0x6808, 0x6008, 0x3201, 0xE7FB]);
    for (address, valid) in [
        (0x2FFC, true),
        (0x2FFE, true),
        (0x3FFC, true),
        (0x3FFD, false),
        (0x4FFF, false),
        (0x5000, true),
        (0x57FC, true),
        (0x57FE, false),
        (0x5800, false),
    ] {
        let mut native = vcpu(0, &memory, &[(1, 0x100)]);
        native.run_retirement_budget(400).unwrap();
        let mut state = registers(&native);
        state.r[1] = address;
        native
            .set_state(&CpuState::cortex_m(state, Default::default()))
            .unwrap();
        let run = native.run_retirement_budget(400).unwrap();
        if valid {
            assert_eq!(run.retired, 400, "{address:#x}");
            assert!(matches!(run.stop, RetirementStop::BudgetExhausted));
        } else {
            let mut stepped = vcpu(1, &memory, &[(1, address)]);
            let expected = stepped.step_insn().unwrap_err();
            assert_eq!(run.retired, 0, "{address:#x}");
            assert_eq!(
                format!("{:?}", run.stop),
                format!("{:?}", RetirementStop::Fault(expected))
            );
        }
    }
}
