//! Connects the calls and returns of a region.
//!
//! A return is an indirect jump. When the region also contains the callers of
//! the procedure, the addresses after their calls are likely targets, so
//! generated code compares the target with them before it leaves the region.
//! Other indirect jumps have the targets that the interpreter observed. The
//! comparison decides, so a wrong prediction costs time and nothing else.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use rax_model_riscv::{Insn, Op};
use rax_smir::lift::ControlFlow;

use super::executed::Executed;
use super::plan::Plan;
use super::region::{Graph, Planned};

/// Most targets a jump is compared with.
const MAX_TARGETS: usize = 6;

/// Link registers of the calling convention: `ra` and the alternate `t0`.
fn is_link(register: u8) -> bool {
    matches!(register, 1 | 5)
}

/// Register to which the jump `insn` writes the return address, if it is a call.
fn call_register(insn: &Insn) -> Option<u8> {
    match insn.op {
        Op::CmJalt => Some(1),
        _ => Some(insn.rd).filter(|&register| is_link(register)),
    }
}

/// Whether the jump `insn` is a call.
pub(super) fn is_call(insn: &Insn) -> bool {
    call_register(insn).is_some()
}

/// Register through which the instruction returns from a procedure.
fn return_register(insn: &Insn) -> Option<u8> {
    match insn.op {
        Op::Jalr if insn.rd == 0 && insn.imm == 0 && is_link(insn.rs1) => Some(insn.rs1),
        Op::CmPopRet | Op::CmPopRetz => Some(1),
        _ => None,
    }
}

/// Whether the indirect jump `insn` is a return.
pub(super) fn is_return(insn: &Insn) -> bool {
    return_register(insn).is_some()
}

fn control_flow(planned: &Planned) -> Option<&ControlFlow> {
    match &planned.plan {
        Plan::Native { lifted, .. } => Some(&lifted.control_flow),
        Plan::Callout { .. } => None,
    }
}

/// Target of a `jalr` whose base the instruction before it computes from the
/// PC. The pair is how code calls procedures that `jal` cannot reach.
pub(super) fn far_target(graph: &Graph, pc: u64) -> Option<u64> {
    let jump = &graph.instructions.get(&pc)?.insn;
    if jump.op != Op::Jalr {
        return None;
    }
    let base_pc = pc.wrapping_sub(4) & graph.mask;
    let base = &graph.instructions.get(&base_pc)?.insn;
    if base.op != Op::Auipc || base.rd == 0 || base.rd != jump.rs1 {
        return None;
    }
    let target = base_pc
        .wrapping_add(base.imm as u64)
        .wrapping_add(jump.imm as u64);
    Some(target & graph.mask & !1)
}

/// Likely targets of the indirect jump at `pc`, unless it is a return: the one
/// that the code computes, or the ones where the interpreter often went.
fn indirect_targets(graph: &Graph, executed: Option<&Executed>, pc: u64) -> Vec<u64> {
    if let Some(target) = far_target(graph, pc) {
        return vec![target];
    }
    executed.map_or_else(Vec::new, |executed| executed.jump_targets(pc))
}

/// Whether the region has an indirect jump, other than a return, whose target the
/// code does not compute.
pub(super) fn guesses_jumps(graph: &Graph) -> bool {
    graph.instructions.iter().any(|(&pc, planned)| {
        let is_indirect = matches!(
            control_flow(planned),
            Some(ControlFlow::IndirectBranch { .. })
        );
        is_indirect && !is_return(&planned.insn) && far_target(graph, pc).is_none()
    })
}

/// Procedures that the call at `pc` can enter.
fn called_procedures(
    graph: &Graph,
    executed: Option<&Executed>,
    pc: u64,
    planned: &Planned,
) -> Vec<u64> {
    match control_flow(planned) {
        Some(ControlFlow::Branch { target } | ControlFlow::DirectBranch(target)) => {
            vec![*target & graph.mask]
        }
        Some(ControlFlow::IndirectBranch { .. }) => indirect_targets(graph, executed, pc),
        _ => Vec::new(),
    }
}

/// Instructions of a procedure that connect it with others.
#[derive(Default)]
struct Procedure {
    returns: Vec<u64>,
    calls: Vec<u64>,
}

/// Follow the procedure at `start`, which returns through the register `link`.
/// Calls inside the procedure are assumed to return.
fn procedure(graph: &Graph, executed: Option<&Executed>, start: u64, link: u8) -> Procedure {
    let mut found = Procedure::default();
    let mut visited = BTreeSet::new();
    let mut pending = vec![start];
    while let Some(pc) = pending.pop() {
        let Some(planned) = graph.instructions.get(&pc) else {
            continue;
        };
        if !visited.insert(pc) {
            continue;
        }
        let next = graph.next(pc, &planned.insn);
        if return_register(&planned.insn) == Some(link) {
            found.returns.push(pc);
            continue;
        }
        if is_call(&planned.insn) {
            found.calls.push(pc);
        }
        let Some(flow) = control_flow(planned) else {
            if matches!(
                planned.plan,
                Plan::Callout {
                    falls_through: true
                }
            ) {
                pending.push(next);
            }
            continue;
        };
        match flow {
            ControlFlow::Fallthrough | ControlFlow::NextInsn => pending.push(next),
            ControlFlow::Branch { target } | ControlFlow::DirectBranch(target) => {
                pending.push(if is_call(&planned.insn) {
                    next
                } else {
                    target & graph.mask
                });
            }
            ControlFlow::CondBranchReg {
                taken, not_taken, ..
            } => pending.extend([taken & graph.mask, not_taken & graph.mask]),
            ControlFlow::IndirectBranch { .. } => {
                if is_call(&planned.insn) {
                    pending.push(next);
                } else {
                    pending.extend(indirect_targets(graph, executed, pc));
                }
            }
            _ => {}
        }
    }
    found
}

/// Likely targets of the indirect jumps of the region, by the PC of the jump.
/// Return addresses and targets that the region does not contain yet are part of
/// the result, so that the region can grow by the code there.
pub(super) fn jump_targets(graph: &Graph, executed: Option<&Executed>) -> BTreeMap<u64, Vec<u64>> {
    let mut targets: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    let mut procedures: HashMap<(u64, u8), Vec<u64>> = HashMap::new();
    let mut add = |jump: u64, target: u64| {
        let known = targets.entry(jump).or_default();
        if known.len() < MAX_TARGETS && !known.contains(&target) {
            known.push(target);
        }
    };
    for (&pc, planned) in &graph.instructions {
        if matches!(
            control_flow(planned),
            Some(ControlFlow::IndirectBranch { .. })
        ) {
            for target in indirect_targets(graph, executed, pc) {
                add(pc, target);
            }
        }
        let Some(link) = call_register(&planned.insn) else {
            continue;
        };
        let return_address = graph.next(pc, &planned.insn);
        for procedure in called_procedures(graph, executed, pc, planned) {
            for &jump in procedures
                .entry((procedure, link))
                .or_insert_with(|| self::procedure(graph, executed, procedure, link).returns)
                .iter()
            {
                add(jump, return_address);
            }
        }
    }
    targets
}

/// The procedure that the call at `pc` enters if the code computes its address.
fn certain_procedure(graph: &Graph, pc: u64) -> Option<u64> {
    let planned = graph.instructions.get(&pc)?;
    match control_flow(planned)? {
        ControlFlow::Branch { target } | ControlFlow::DirectBranch(target) => {
            Some(target & graph.mask)
        }
        ControlFlow::IndirectBranch { .. } => far_target(graph, pc),
        _ => None,
    }
}

/// The calls of procedures that call themselves inside the region, also through
/// others: the PC of each call and its return address. O(P * C) for `P`
/// procedures with `C` calls.
pub(super) fn recursive_calls(graph: &Graph, executed: Option<&Executed>) -> HashMap<u64, u64> {
    let calls: Vec<(u64, u64)> = graph
        .instructions
        .iter()
        .filter(|(_, planned)| is_call(&planned.insn))
        .filter_map(|(&pc, _)| Some((pc, certain_procedure(graph, pc)?)))
        .collect();
    let mut callees: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    for &(pc, start) in &calls {
        let link = call_register(&graph.instructions[&pc].insn);
        callees.entry(start).or_insert_with(|| {
            let found = procedure(graph, executed, start, link.unwrap_or(1));
            let inner = found.calls.into_iter();
            inner
                .filter_map(|pc| certain_procedure(graph, pc))
                .collect()
        });
    }

    let calls_itself = |start: u64| {
        let mut reached = BTreeSet::new();
        let mut pending = vec![start];
        while let Some(caller) = pending.pop() {
            for &callee in callees.get(&caller).into_iter().flatten() {
                if callee == start {
                    return true;
                }
                if reached.insert(callee) {
                    pending.push(callee);
                }
            }
        }
        false
    };
    let recursive: BTreeSet<u64> = callees
        .keys()
        .copied()
        .filter(|&start| calls_itself(start))
        .collect();
    calls
        .into_iter()
        .filter(|(_, start)| recursive.contains(start))
        .map(|(pc, _)| (pc, graph.next(pc, &graph.instructions[&pc].insn)))
        .collect()
}
