//! [`VCpu::step_insns`] does what as many calls of [`VCpu::step_insn`] do.

use std::sync::Arc;

use rax_contracts::{StopRanges, VCpu, budget};
use rax_core::error::{GuestMemoryFault, MemoryAccessKind};
use rax_isa_riscv::RiscVConfig;
use rax_memory::FlatTranslation;
use rax_state::snapshot::CpuState;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

use super::RiscVVcpu;
use crate::riscv::test_asm::{ECALL, add, addi, andi, bne, jump, lw, sw, write_words};

const RAM_LEN: usize = 0x1_0000;
const PROGRAM: u64 = 0x1000;
const DATA: u64 = 0x8000;
const TOTAL: u64 = 0x3000;

/// Identity translation of the first [`RAM_LEN`] bytes.
struct Identity;

impl FlatTranslation for Identity {
    fn translate(&self, address: u64, access: MemoryAccessKind) -> Result<u64, GuestMemoryFault> {
        if address < RAM_LEN as u64 {
            return Ok(address);
        }
        Err(GuestMemoryFault::unmapped(address, 1, access))
    }
}

/// Adds words until it loads one above RAM. Every 300 passes end in `call`.
fn program(call: u32) -> [u32; 13] {
    [
        addi(6, 0, 300),
        lw(7, 5, 0),
        add(8, 8, 7),
        addi(9, 9, 1),
        sw(8, 10),
        addi(5, 5, 4),
        andi(12, 9, 16),
        bne(12, 0, 8),
        addi(13, 13, 1),
        addi(6, 6, -1),
        bne(6, 0, -36),
        call,
        jump(-48),
    ]
}

fn at(index: u64) -> u64 {
    PROGRAM + 4 * index
}

fn hart(is_process: bool, is_native: bool) -> (RiscVVcpu, Arc<GuestMemoryMmap>) {
    let memory = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), RAM_LEN)]).unwrap());
    for index in 0..(RAM_LEN as u64 - DATA) / 4 {
        let value = (index as u32).wrapping_mul(0x9e37_79b9);
        memory
            .write_obj(value, GuestAddress(DATA + 4 * index))
            .unwrap();
    }
    let config = RiscVConfig::rv64gc();
    let mut hart = if is_process {
        write_words(&memory, PROGRAM, &program(ECALL));
        RiscVVcpu::new_user(0, memory.clone(), config, Arc::new(Identity))
    } else {
        // An environment call would end the machine.
        write_words(&memory, PROGRAM, &program(addi(14, 14, 1)));
        RiscVVcpu::new_embedded(0, memory.clone(), config)
    };
    hart.set_jit_enabled(is_native);
    let CpuState::RiscV(mut state) = hart.get_state().unwrap() else {
        panic!("expected RISC-V state");
    };
    state.regs.pc = PROGRAM;
    state.regs.x[5] = DATA;
    state.regs.x[10] = TOTAL;
    hart.update_state(&CpuState::RiscV(state)).unwrap();
    (hart, memory)
}

/// What `step_insns` is defined to do. The second result is the address of the
/// instruction that caused the exit or error.
fn single_steps(hart: &mut RiscVVcpu, budget: u64, until: Option<u64>) -> (String, Option<u64>) {
    for index in 0..budget {
        let pc = hart.current_pc();
        if until == Some(pc) || index != 0 && hart.stop_ranges.contains(pc) {
            break;
        }
        let result = hart.step_insn();
        if !matches!(result, Ok(None)) {
            return (format!("{result:?}"), Some(pc));
        }
    }
    ("Ok(None)".into(), None)
}

fn assert_same(actual: &RiscVVcpu, expected: &RiscVVcpu, step: &str) {
    let registers = |hart: &RiscVVcpu| format!("{:x?}", hart.get_state().unwrap());
    assert_eq!(registers(actual), registers(expected), "{step}");
    assert_eq!(
        actual.instruction_count(),
        expected.instruction_count(),
        "{step}"
    );
}

#[test]
fn batches_stop_where_single_steps_do() {
    let plans: [&[(u64, Option<u64>)]; 5] = [
        &[(100_000, None)],
        &[(777, None), (12, None), (1, None), (4099, None), (0, None)],
        &[(5000, Some(at(9))), (3000, None), (3, Some(at(8)))],
        &[(9000, Some(at(8))), (9000, Some(at(12))), (900, None)],
        &[(20_000, Some(at(11))), (900, Some(1 << 40))],
    ];
    let stops: [&[(u64, u64)]; 4] = [
        &[],
        &[(at(4), at(4))],
        &[(at(1), at(2)), (at(9), at(12))],
        &[(at(8), at(8)), (0, PROGRAM - 1)],
    ];
    let cases = stops
        .into_iter()
        .flat_map(|ranges| plans.into_iter().map(move |plan| (ranges, plan)));
    for is_process in [false, true] {
        for (number, (ranges, plan)) in cases.clone().enumerate() {
            let (mut batched, batched_memory) = hart(is_process, true);
            let (mut stepped, stepped_memory) = hart(is_process, false);
            let stop_ranges = Arc::new(StopRanges::new(ranges.iter().copied()));
            assert!(batched.set_stop_ranges(&stop_ranges));
            assert!(stepped.set_stop_ranges(&stop_ranges));
            let mut errors = 0;
            for (batch, &(budget, until)) in plan.iter().cycle().take(200).enumerate() {
                let step = format!(
                    "process {is_process} budget {budget} until {until:x?} stops {ranges:x?}"
                );
                if until == Some(stepped.current_pc()) {
                    assert_eq!(
                        format!("{:?}", batched.step_insn()),
                        format!("{:?}", stepped.step_insn()),
                        "{step}"
                    );
                }
                let mut attempted = 0;
                // Nothing changes between these batches, but it may stay unsaid.
                let actual = if (batch + number) % 3 != 0 {
                    batched.continue_insns(budget, until, &mut attempted)
                } else {
                    batched.step_insns(budget, until, &mut attempted)
                };
                let (expected, last) = single_steps(&mut stepped, budget, until);
                assert_eq!(format!("{actual:?}"), expected, "{step}");
                assert_eq!(
                    attempted,
                    last.unwrap_or(stepped.current_pc()),
                    "{step} {expected}"
                );
                assert_eq!(
                    batched.take_user_trap(),
                    stepped.take_user_trap(),
                    "{step} {expected}"
                );
                assert_same(&batched, &stepped, &step);
                errors += u32::from(actual.is_err() || last.is_some() && !is_process);
                if errors == 2 {
                    break;
                }
            }
            let bytes = |memory: &GuestMemoryMmap| {
                let mut bytes = vec![0; RAM_LEN];
                memory.read_slice(&mut bytes, GuestAddress(0)).unwrap();
                bytes
            };
            assert!(bytes(&batched_memory) == bytes(&stepped_memory));
            assert!(batched.jit_stats().native_executions != 0);
        }
    }
}

/// The same for runs with a budget. The other hart runs each instruction with a
/// budget of its own.
#[test]
fn a_budget_ends_in_front_of_a_stop() {
    let stops: [&[(u64, u64)]; 4] = [
        &[(at(4), at(4))],
        &[(at(1), at(2)), (at(9), at(12))],
        &[(at(11), at(11)), (0, PROGRAM - 1)],
        &[(1 << 40, 1 << 41)],
    ];
    for ranges in stops {
        let (mut native, native_memory) = hart(false, true);
        let (mut stepped, stepped_memory) = hart(false, false);
        let stops = Arc::new(StopRanges::new(ranges.iter().copied()));
        let mut reached = 0;
        for budget in [100, 777, 1, 12, 4099].into_iter().cycle().take(200) {
            let step = format!("budget {budget} stops {ranges:x?}");
            let run = native.run_retirement_budget_until(budget, &stops).unwrap();
            let expected = budget::run_until(&mut stepped, budget, &stops).unwrap();
            assert_eq!(run.retired, expected.retired, "{step}");
            assert_eq!(
                format!("{:?}", run.stop),
                format!("{:?}", expected.stop),
                "{step}"
            );
            assert_same(&native, &stepped, &step);
            reached += u32::from(stops.contains(native.current_pc()));
        }
        assert_eq!(reached != 0, ranges[0].0 < 1 << 40, "{ranges:x?}");
        let bytes = |memory: &GuestMemoryMmap| {
            let mut bytes = vec![0; RAM_LEN];
            memory.read_slice(&mut bytes, GuestAddress(0)).unwrap();
            bytes
        };
        assert!(bytes(&native_memory) == bytes(&stepped_memory));
        assert!(native.jit_stats().native_executions != 0, "{ranges:x?}");
        // The stops of a budget are not those of the owner.
        assert!(native.stop_ranges.is_empty());
    }
}

const TIGHT_LOOP: [u32; 4] = [addi(9, 9, 1), lw(7, 5, 0), sw(9, 10), jump(-12)];

/// Short batches are native if there is nothing to compare first.
#[test]
fn a_short_batch_goes_on_with_the_native_code_of_the_last_one() {
    for is_process in [false, true] {
        let (mut batched, batched_memory) = hart(is_process, true);
        let (mut stepped, stepped_memory) = hart(is_process, false);
        for memory in [&batched_memory, &stepped_memory] {
            write_words(memory, PROGRAM, &TIGHT_LOOP);
        }
        let mut compare = |continues: bool, budget: u64, first_word: Option<u32>| {
            for memory in [&batched_memory, &stepped_memory] {
                if let Some(word) = first_word {
                    write_words(memory, PROGRAM, &[word]);
                }
            }
            let before = batched.jit_stats().native_executions;
            let mut attempted = 0;
            let actual = if continues {
                batched.continue_insns(budget, None, &mut attempted)
            } else {
                batched.step_insns(budget, None, &mut attempted)
            };
            let (expected, _) = single_steps(&mut stepped, budget, None);
            let step = format!("process {is_process} budget {budget} continues {continues}");
            assert_eq!(format!("{actual:?}"), expected, "{step}");
            assert_same(&batched, &stepped, &step);
            batched.jit_stats().native_executions - before
        };
        compare(false, 1000, None);
        for (continues, budget, is_native) in
            [(false, 12, false), (true, 12, true), (false, 16, true)]
        {
            let runs: u64 = (0..30).map(|_| compare(continues, budget, None)).sum();
            assert_eq!(runs != 0, is_native, "{continues} {budget}: {runs}");
        }
        // The change before a batch without native code is not forgotten.
        compare(false, 4, Some(addi(9, 9, 5)));
        compare(true, 1000, None);
    }
}

#[test]
fn the_caller_can_change_code_between_batches() {
    for is_process in [false, true] {
        let (mut batched, batched_memory) = hart(is_process, true);
        let (mut stepped, stepped_memory) = hart(is_process, false);
        for increment in 1..=8 {
            for memory in [&batched_memory, &stepped_memory] {
                write_words(memory, at(3), &[addi(9, 9, increment)]);
            }
            let step = format!("process {is_process} increment {increment}");
            let mut attempted = 0;
            let actual = batched.step_insns(1000, None, &mut attempted);
            let (expected, _) = single_steps(&mut stepped, 1000, None);
            assert_eq!(format!("{actual:?}"), expected, "{step}");
            assert_same(&batched, &stepped, &step);
        }
        assert!(batched.jit_stats().native_executions != 0);
    }
}

/// Every call runs a function up to its return address.
#[test]
fn another_end_address_keeps_the_code_of_other_functions() {
    let (mut hart, _) = hart(false, true);
    let mut run = |until: u64| {
        let mut attempted = 0;
        let result = hart.step_insns(3000, Some(until), &mut attempted);
        assert!(matches!(result, Ok(None)));
        // Pass the end address.
        assert!(matches!(hart.step_insn(), Ok(None)));
        hart.jit_stats().compilations
    };
    let ends = [at(11), at(12)];
    for _ in 0..8 {
        ends.map(&mut run);
    }
    let before = run(ends[0]);
    for _ in 0..4 {
        ends.map(&mut run);
    }
    // One of them is code for the instruction at the end address.
    let after = run(ends[0]);
    assert!(after - before <= 1, "{before} {after}");
}
