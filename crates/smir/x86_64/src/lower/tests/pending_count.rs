//! Count of completed instructions in regions with branches, joins and loops.
//!
//! A program consists of a few simple instructions. The tests execute it step by
//! step as well, which gives the exact count of every exit.

use std::collections::HashMap;

use super::compact::{PC, count};
use super::*;
use crate::SmirLowerer;
use rax_smir::ir::X86LiftMode;

/// Counter of the loops at the start.
#[cfg(target_arch = "x86_64")]
const ITERATIONS: u32 = 6;

/// Targets are numbers of steps.
#[derive(Clone, Copy, Debug)]
enum Step {
    /// `inc r`, for R8 to R11. CF does not change.
    Increment(u8),
    /// `mov r15, [rbx + slot * 8]`
    Load(u8),
    /// `ror rax, 1`. CF is the highest bit of the result.
    Rotate,
    /// `jc target` or `jnc target`, to a later step.
    IfCarry(bool, usize),
    /// `jmp target`, to a later step.
    Jump(usize),
    /// `dec ecx; jg target`, to an earlier step or to itself.
    Repeat(usize),
    /// `hlt`, where the region leaves.
    Leave,
}

/// Machine code of the steps, and the offset of each.
fn assemble(steps: &[Step]) -> (Vec<u8>, Vec<usize>) {
    let length = |step: &Step| match step {
        Step::Increment(_) | Step::Rotate => 3,
        Step::Load(_) => 4,
        Step::IfCarry(..) => 6,
        Step::Jump(_) => 5,
        Step::Repeat(_) => 8,
        Step::Leave => 1,
    };
    let mut offsets = Vec::new();
    let mut end = 0;
    for step in steps {
        offsets.push(end);
        end += length(step);
    }
    let mut code = Vec::new();
    for step in steps {
        let target = match *step {
            Step::Increment(register) => {
                code.extend([0x49, 0xFF, 0xC0 | register & 7]);
                continue;
            }
            Step::Load(slot) => {
                code.extend([0x4C, 0x8B, 0x7B, 8 * slot]);
                continue;
            }
            Step::Rotate => {
                code.extend([0x48, 0xD1, 0xC8]);
                continue;
            }
            Step::Leave => {
                code.push(0xF4);
                continue;
            }
            Step::IfCarry(carry, target) => {
                code.extend([0x0F, if carry { 0x82 } else { 0x83 }]);
                target
            }
            Step::Jump(target) => {
                code.push(0xE9);
                target
            }
            Step::Repeat(target) => {
                code.extend([0xFF, 0xC9, 0x0F, 0x8F]);
                target
            }
        };
        let distance = offsets[target] as i32 - (code.len() as i32 + 4);
        code.extend(distance.to_le_bytes());
    }
    (code, offsets)
}

fn lower(steps: &[Step], compact: bool, budgeted: bool) -> (Vec<u8>, usize) {
    let (code, offsets) = assemble(steps);
    let mut lifter = X86_64Lifter::strict();
    lifter.set_mode(X86LiftMode::Mode64);
    lifter.set_interpreter_frontiers(true);
    lifter.set_instruction_retirement(true);
    let mut context = LiftContext::new(SourceArch::X86_64);
    let function = lifter
        .lift_function_from_slice(PC, &code, &mut context)
        .unwrap_or_else(|error| panic!("{steps:?}: {error:?}"));
    let pcs: HashMap<_, _> = function
        .blocks
        .iter()
        .map(|block| (block.id, block.guest_pc))
        .collect();
    let leaves = |pc: u64| {
        steps
            .iter()
            .zip(&offsets)
            .any(|(step, &offset)| matches!(step, Step::Leave) && PC + offset as u64 == pc)
    };
    let mut lowerer = X86_64Lowerer::new();
    lowerer.set_compact_code(compact);
    lowerer.set_mem_helpers(true);
    lowerer.set_jit_fault_deopt_guards(true);
    lowerer.set_native_exits(
        pcs.iter()
            .filter(|&(_, &pc)| leaves(pc))
            .map(|(&block, &pc)| (block, pc))
            .collect(),
    );
    if budgeted {
        let mut edges = HashMap::new();
        for block in &function.blocks {
            for target in block.terminator.successors() {
                if pcs[&target] <= block.guest_pc {
                    edges.insert((block.id, target), pcs[&target]);
                }
            }
        }
        lowerer.set_native_exit_edges(edges);
        lowerer.set_budgeted_native_exit_edges(true);
    }
    let result = lowerer
        .lower_function(&function)
        .unwrap_or_else(|error| panic!("{steps:?}: {error:?}"));
    assert!(result.relocations.is_empty());
    (lowerer.finalize().expect("finalize"), result.entry_offset)
}

/// Updates of the count on the edges. The exits add `exits` different numbers.
fn updates(steps: &[Step], exits: usize) -> usize {
    // `lea rcx, [rcx + disp8]` between a load and a store of the count.
    count(&lower(steps, false, false).0, &[0x48, 0x8D, 0x49]) - exits
}

#[test]
fn exits_add_the_count_of_the_way_to_them() {
    let steps = [
        Step::Increment(0),
        Step::Rotate,
        Step::IfCarry(true, 5),
        Step::Increment(1),
        Step::Leave,
        Step::Increment(2),
        Step::Increment(3),
        Step::Leave,
    ];
    assert_eq!(updates(&steps, 2), 0);
}

#[test]
fn one_edge_into_a_join_counts() {
    let steps = [
        Step::Rotate,
        Step::IfCarry(true, 4),
        Step::Increment(0),
        Step::Increment(1),
        Step::Increment(2),
        Step::Leave,
    ];
    assert_eq!(updates(&steps, 1), 1);
    // Both ways complete the same number of instructions.
    let steps = [
        Step::Rotate,
        Step::IfCarry(true, 4),
        Step::Increment(0),
        Step::Jump(6),
        Step::Increment(1),
        Step::Increment(2),
        Step::Increment(3),
        Step::Leave,
    ];
    assert_eq!(updates(&steps, 1), 0);
}

#[test]
fn a_loop_counts_once_per_iteration() {
    let steps = [
        Step::Increment(0),
        Step::Increment(1),
        Step::Load(0),
        Step::Increment(2),
        Step::Repeat(1),
        Step::Increment(3),
        Step::Leave,
    ];
    assert_eq!(updates(&steps, 1), 1);
}

#[cfg(target_arch = "x86_64")]
mod native {
    use super::super::compact::native::{BASE, Memory, STATUS, state};
    use super::*;
    use crate::admission::{ExecMem, GuestRegs};

    /// What a region leaves behind.
    #[derive(Debug, PartialEq, Eq)]
    struct Outcome {
        exit_pc: u64,
        retired: u64,
        rax: u64,
        rcx: u64,
        counters: [u64; 4],
    }

    /// Execute the steps. The load with number `refused`, from 1, does not
    /// complete. An edge to an earlier step leaves behind `budget` instructions
    /// or more.
    fn execute(
        steps: &[Step],
        start: &GuestRegs,
        budget: Option<u64>,
        refused: usize,
    ) -> (Outcome, usize) {
        let (_, offsets) = assemble(steps);
        let mut outcome = Outcome {
            exit_pc: 0,
            retired: start.retired_count,
            rax: start.gpr[0],
            rcx: start.gpr[1],
            counters: std::array::from_fn(|index| start.gpr[8 + index]),
        };
        let mut carry = start.rflags & 1 != 0;
        let mut loads = 0;
        let mut index = 0;
        loop {
            outcome.exit_pc = PC + offsets[index] as u64;
            let mut next = index + 1;
            match steps[index] {
                Step::Increment(register) => {
                    let counter = &mut outcome.counters[usize::from(register)];
                    *counter = counter.wrapping_add(1);
                }
                Step::Load(_) => {
                    loads += 1;
                    if loads == refused {
                        return (outcome, loads);
                    }
                }
                Step::Rotate => {
                    outcome.rax = outcome.rax.rotate_right(1);
                    carry = outcome.rax >> 63 != 0;
                }
                Step::IfCarry(taken, target) => {
                    if carry == taken {
                        next = target;
                    }
                }
                Step::Jump(target) => next = target,
                Step::Repeat(target) => {
                    let counter = (outcome.rcx as u32).wrapping_sub(1);
                    outcome.rcx = u64::from(counter);
                    outcome.retired += 1;
                    if counter as i32 > 0 {
                        next = target;
                        let retired = outcome.retired + 1 - start.retired_count;
                        if budget.is_some_and(|budget| retired >= budget) {
                            outcome.retired += 1;
                            outcome.exit_pc = PC + offsets[target] as u64;
                            return (outcome, loads);
                        }
                    }
                }
                Step::Leave => return (outcome, loads),
            }
            outcome.retired += 1;
            index = next;
        }
    }

    /// SplitMix64.
    struct Random(u64);

    impl Random {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut value = self.0;
            value = (value ^ value >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            value = (value ^ value >> 27).wrapping_mul(0x94D0_49BB_1331_11EB);
            value ^ value >> 31
        }

        fn below(&mut self, count: usize) -> usize {
            (self.next() % count as u64) as usize
        }
    }

    fn program(random: &mut Random) -> Vec<Step> {
        let length = 6 + random.below(30);
        let mut steps: Vec<Step> = (0..length)
            .map(|index| {
                let later = index + 1 + random.below(length - index);
                match random.below(16) {
                    0..=4 => Step::Increment(random.below(4) as u8),
                    5..=6 => Step::Load(random.below(4) as u8),
                    7..=9 => Step::Rotate,
                    10..=12 => Step::IfCarry(random.below(2) == 0, later),
                    13 => Step::Jump(later),
                    14 => Step::Repeat(random.below(index + 1)),
                    _ => Step::Leave,
                }
            })
            .collect();
        steps.push(Step::Leave);
        steps
    }

    #[test]
    fn every_exit_of_a_random_program_has_the_exact_count() {
        for seed in 0..1500u64 {
            let mut random = Random(seed << 20);
            let steps = program(&mut random);
            let mut start = state();
            start.gpr[0] = random.next();
            start.gpr[1] = u64::from(ITERATIONS);
            start.gpr[3] = BASE;
            start.retired_count = 0x1_0000_0000;
            for (compact, budget) in [
                (false, None),
                (true, None),
                (false, Some(1)),
                (true, Some(9)),
                (false, Some(22)),
                (true, Some(23)),
                (false, Some(1000)),
            ] {
                let (code, entry) = lower(&steps, compact, budget.is_some());
                let exec = ExecMem::new(&code).expect("executable memory");
                let mut refused = 0;
                loop {
                    let (expected, loads) = execute(&steps, &start, budget, refused);
                    let mut memory = Memory::new();
                    memory.refused = refused;
                    let mut state = start.clone();
                    state.permit_loops(budget.unwrap_or(0), false);
                    state.ctx = (&mut memory as *mut Memory) as u64;
                    exec.run(entry, &mut state);
                    let actual = Outcome {
                        exit_pc: state.exit_pc,
                        retired: state.retired_count,
                        rax: state.gpr[0],
                        rcx: state.gpr[1],
                        counters: std::array::from_fn(|index| state.gpr[8 + index]),
                    };
                    let context = format!(
                        "seed={seed} compact={compact} budget={budget:?} refused={refused} {steps:?}"
                    );
                    assert_eq!(actual, expected, "{context}");
                    assert_eq!(memory.accesses, loads, "{context}");
                    assert_eq!(state.rflags & !STATUS, start.rflags & !STATUS, "{context}");
                    if refused == loads || refused == 8 {
                        break;
                    }
                    refused += 1;
                }
            }
        }
    }
}
