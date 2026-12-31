//! Regions of real guest programs, in the shapes that the region compilers of
//! the x86-64, AArch64 and RISC-V guests hand to the optimizer.
//!
//! The programs are the checked-in Linux fixtures. A missing fixture fails the
//! test instead of skipping it.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::PathBuf;

use crate::ir::types::{GuestAddr, SourceArch};
use crate::ir::validate::{FunctionShape, validate};
use crate::ir::{SmirBlock, SmirFunction};
use crate::lift::{ControlFlow, LiftContext, SmirLifter};

use super::super::pipeline::optimize_unchecked;
use super::*;

/// Guest instructions in one region, as in the AArch64 region compiler.
const REGION_INSTRUCTIONS: usize = 512;

/// Blocks of `region` after which the native code of `guest` can stop. The
/// attributes of x86-64 regions cover their loops.
pub(super) fn stops(guest: &str, region: &SmirFunction) -> HashSet<BlockId> {
    let can_stop = |block: &&SmirBlock| match guest {
        "x86_64" => false,
        "aarch64" => block
            .terminator
            .successors()
            .iter()
            .any(|target| target.0 <= block.id.0),
        _ => true,
    };
    let stops = region.blocks.iter().filter(can_stop);
    stops.map(|block| block.id).collect()
}

/// The contract of the region compiler of `guest`.
pub(super) fn contract<'a>(guest: &str, stops: &'a HashSet<BlockId>) -> RegionContract<'a> {
    RegionContract {
        single_entry: true,
        callouts: None,
        stops_after: Some(stops),
        keep_blocks: guest != "x86_64",
    }
}

/// Executable segment of a little-endian ELF64 program.
struct Program {
    base: GuestAddr,
    code: Vec<u8>,
}

fn program(arch: &str, name: &str) -> Program {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/user/linux/bin")
        .join(arch)
        .join(name);
    let image = std::fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    let field = |offset: usize, size: usize| {
        image[offset..offset + size]
            .iter()
            .rev()
            .fold(0u64, |value, &byte| (value << 8) | u64::from(byte))
    };
    assert_eq!(&image[..6], b"\x7fELF\x02\x01", "{}", path.display());
    let headers = field(0x20, 8) as usize;
    let header_size = field(0x36, 2) as usize;
    (0..field(0x38, 2) as usize)
        .map(|index| headers + index * header_size)
        .find(|&header| field(header, 4) == 1 && field(header + 4, 4) & 1 != 0)
        .map(|header| {
            let offset = field(header + 8, 8) as usize;
            let size = field(header + 0x20, 8) as usize;
            Program {
                base: field(header + 0x10, 8),
                code: image[offset..offset + size].to_vec(),
            }
        })
        .unwrap_or_else(|| panic!("{}: no executable segment", path.display()))
}

impl Program {
    fn bytes(&self, pc: GuestAddr) -> Option<&[u8]> {
        let offset = usize::try_from(pc.checked_sub(self.base)?).ok()?;
        self.code.get(offset..).filter(|bytes| !bytes.is_empty())
    }

    /// Heads of loops: targets of backward branches found by a linear sweep.
    fn loop_heads(
        &self,
        lifter: &mut dyn SmirLifter,
        arch: SourceArch,
        step: u64,
    ) -> Vec<GuestAddr> {
        let mut context = LiftContext::new(arch);
        let mut heads = BTreeMap::new();
        let mut pc = self.base;
        while let Some(bytes) = self.bytes(pc) {
            let Ok(lifted) = lifter.lift_insn(pc, bytes, &mut context) else {
                pc += step;
                continue;
            };
            for target in lifted.control_flow.direct_targets() {
                if target <= pc && self.bytes(target).is_some() {
                    heads.insert(target, ());
                }
            }
            pc += (lifted.bytes_consumed as u64).max(step);
        }
        heads.into_keys().collect()
    }
}

/// Region of one-instruction blocks, as the x86-64 region compiler lifts it.
fn x86_region(program: &Program, entry: GuestAddr) -> Option<SmirFunction> {
    let mut lifter = crate::lift::x86_64::X86_64Lifter::strict();
    lifter.set_interpreter_frontiers(true);
    lifter.set_instruction_retirement(true);
    let mut context = LiftContext::new(SourceArch::X86_64);
    let bytes = program.bytes(entry)?;
    let window = &bytes[..bytes.len().min(4096)];
    let mut function = lifter
        .lift_function_from_slice(entry, window, &mut context)
        .ok()?;
    function.attrs.yield_backward_edges = true;
    function.attrs.precise_memory_exits = true;
    function.attrs.x86_instruction_retirement = false;
    Some(function)
}

/// Region of basic blocks, as the AArch64 and RISC-V region compilers build it.
/// An instruction that does not lift becomes an exit.
fn block_region(
    program: &Program,
    lifter: &mut dyn SmirLifter,
    arch: SourceArch,
    entry: GuestAddr,
) -> Option<SmirFunction> {
    let mut context = LiftContext::new(arch);
    let mut lifted = BTreeMap::new();
    let mut leaders = HashSet::from([entry]);
    let mut queue = VecDeque::from([entry]);
    while let Some(mut pc) = queue.pop_front() {
        while !lifted.contains_key(&pc) && lifted.len() < REGION_INSTRUCTIONS {
            let Some(instruction) = program
                .bytes(pc)
                .and_then(|bytes| lifter.lift_insn(pc, bytes, &mut context).ok())
            else {
                break;
            };
            let next = pc + instruction.bytes_consumed as u64;
            let targets = instruction.control_flow.direct_targets();
            let ends = instruction.control_flow.ends_block();
            lifted.insert(pc, instruction);
            if ends {
                leaders.extend(targets.iter().copied());
                queue.extend(targets);
                break;
            }
            pc = next;
        }
    }
    if !lifted.contains_key(&entry) {
        return None;
    }

    let mut ids: HashMap<GuestAddr, BlockId> = HashMap::new();
    let mut id = |pc: GuestAddr| {
        let next = BlockId(ids.len() as u32);
        *ids.entry(pc).or_insert(next)
    };
    let mut function = SmirFunction::new(FunctionId(0), id(entry), entry);
    function.attrs.preserve_interpreter_frontiers = true;
    function.attrs.precise_memory_exits = true;
    function.attrs.yield_backward_edges = arch == SourceArch::RiscV64;
    let mut built = HashSet::new();
    let mut pending = VecDeque::from([entry]);
    while let Some(head) = pending.pop_front() {
        if !built.insert(head) {
            continue;
        }
        let mut block = SmirBlock::new(id(head), head);
        let mut pc = head;
        block.terminator = loop {
            let Some(instruction) = lifted.get(&pc) else {
                if pc == head {
                    break Terminator::Return { values: Vec::new() };
                }
                pending.push_back(pc);
                break Terminator::Branch { target: id(pc) };
            };
            if pc != head && leaders.contains(&pc) {
                pending.push_back(pc);
                break Terminator::Branch { target: id(pc) };
            }
            block.ops.extend(instruction.ops.iter().cloned());
            let next = pc + instruction.bytes_consumed as u64;
            match &instruction.control_flow {
                ControlFlow::Fallthrough | ControlFlow::NextInsn => pc = next,
                ControlFlow::Branch { target } | ControlFlow::DirectBranch(target) => {
                    pending.push_back(*target);
                    break Terminator::Branch {
                        target: id(*target),
                    };
                }
                ControlFlow::CondBranch {
                    cond,
                    target,
                    fallthrough,
                } => {
                    let value = context.alloc_vreg();
                    block.push_op(SmirOp::new(
                        OpId(0),
                        pc,
                        OpKind::TestCondition {
                            dst: value,
                            cond: *cond,
                        },
                    ));
                    pending.extend([*target, *fallthrough]);
                    break Terminator::CondBranch {
                        cond: value,
                        true_target: id(*target),
                        false_target: id(*fallthrough),
                    };
                }
                ControlFlow::CondBranchReg {
                    cond,
                    taken,
                    not_taken,
                } => {
                    pending.extend([*taken, *not_taken]);
                    break Terminator::CondBranch {
                        cond: *cond,
                        true_target: id(*taken),
                        false_target: id(*not_taken),
                    };
                }
                ControlFlow::IndirectBranch { target } => {
                    break Terminator::IndirectBranch {
                        target: *target,
                        possible_targets: Vec::new(),
                    };
                }
                _ => break Terminator::Return { values: Vec::new() },
            }
        };
        for (index, op) in block.ops.iter_mut().enumerate() {
            op.id = OpId(index as u16);
        }
        function.add_block(block);
    }
    Some(function)
}

/// Guest architectures with a corpus.
pub(super) const GUESTS: [&str; 3] = ["x86_64", "aarch64", "riscv64"];

/// The programs that the measurements read: the fixtures, or the ELF files at
/// the absolute paths in `RAX_OPT_FILES`, separated by spaces.
pub(super) fn measured_programs() -> Vec<String> {
    match std::env::var("RAX_OPT_FILES") {
        Ok(files) => files.split_whitespace().map(str::to_string).collect(),
        Err(_) => ["events", "aio", "admin", "epoll", "exec"]
            .map(str::to_string)
            .to_vec(),
    }
}

/// The region of the program `name` that starts at `entry`.
pub(super) fn region_at(guest: &str, name: &str, entry: GuestAddr) -> Option<SmirFunction> {
    let program = program(guest, name);
    match guest {
        "x86_64" => x86_region(&program, entry),
        "aarch64" => {
            let mut lifter = crate::lift::arm::aarch64::Aarch64Lifter::new();
            block_region(&program, &mut lifter, SourceArch::Aarch64, entry)
        }
        _ => {
            let mut lifter = crate::lift::riscv::RiscVLifter::rv64gc();
            block_region(&program, &mut lifter, SourceArch::RiscV64, entry)
        }
    }
}

/// One region for every loop head of the fixture programs in `names`.
pub(super) fn corpus(guest: &str, names: &[&str]) -> Vec<SmirFunction> {
    let mut regions = Vec::new();
    for name in names {
        let program = program(guest, name);
        match guest {
            "x86_64" => {
                let mut sweep = crate::lift::x86_64::X86_64Lifter::strict();
                let heads = program.loop_heads(&mut sweep, SourceArch::X86_64, 1);
                regions.extend(heads.iter().filter_map(|&head| x86_region(&program, head)));
            }
            "aarch64" => {
                let mut lifter = crate::lift::arm::aarch64::Aarch64Lifter::new();
                let heads = program.loop_heads(&mut lifter, SourceArch::Aarch64, 4);
                regions.extend(heads.iter().filter_map(|&head| {
                    block_region(&program, &mut lifter, SourceArch::Aarch64, head)
                }));
            }
            _ => {
                let mut lifter = crate::lift::riscv::RiscVLifter::rv64gc();
                let heads = program.loop_heads(&mut lifter, SourceArch::RiscV64, 2);
                regions.extend(heads.iter().filter_map(|&head| {
                    block_region(&program, &mut lifter, SourceArch::RiscV64, head)
                }));
            }
        }
    }
    assert!(!regions.is_empty(), "no regions for {guest}");
    regions
}

fn op_count(regions: &[SmirFunction]) -> usize {
    regions.iter().map(SmirFunction::op_count).sum()
}

#[test]
fn every_pass_keeps_the_shape_of_real_regions() {
    for guest in GUESTS {
        for region in corpus(guest, &["events"]) {
            assert_eq!(
                validate(&region),
                Ok(()),
                "{guest} {:#x}",
                region.guest_range.0
            );
            let shape = FunctionShape::of(&region);
            let check = |name: &str, optimized: &SmirFunction| {
                let result = shape.check(optimized);
                assert_eq!(result, Ok(()), "{guest} {:#x} {name}", region.guest_range.0);
            };
            let stops = stops(guest, &region);
            let contract = contract(guest, &stops);
            for name in pass_names() {
                let mut optimized = region.clone();
                run_passes(&mut optimized, &[name], &contract).expect("the pass is registered");
                check(name, &optimized);
            }
            for level in [OptLevel::O1, OptLevel::O2] {
                let mut optimized = region.clone();
                optimize_region(&mut optimized, level, &contract);
                check(&format!("{level:?}"), &optimized);
            }
        }
    }
}

/// Prints the optimized region `RAX_OPT_INDEX` of guest `RAX_OPT_GUEST`, or the
/// one of the A64 instructions in `RAX_OPT_WORDS`.
#[test]
#[ignore = "prints one region; run with --ignored --nocapture"]
fn print_region() {
    let mut guest = std::env::var("RAX_OPT_GUEST").unwrap_or_else(|_| "aarch64".into());
    let mut region = if let Ok(words) = std::env::var("RAX_OPT_WORDS") {
        guest = "aarch64".into();
        let words = words.split_whitespace().flat_map(|word| {
            let word = u32::from_str_radix(word.trim_start_matches("0x"), 16);
            word.expect("a hexadecimal instruction word").to_le_bytes()
        });
        let program = Program {
            base: 0x1000,
            code: words.collect(),
        };
        let mut lifter = crate::lift::arm::aarch64::Aarch64Lifter::new();
        block_region(&program, &mut lifter, SourceArch::Aarch64, program.base)
            .expect("the first instruction lifts")
    } else {
        let index: usize = std::env::var("RAX_OPT_INDEX")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(0);
        corpus(&guest, &["events"]).swap_remove(index)
    };
    let stops = stops(&guest, &region);
    optimize_region(&mut region, OptLevel::O2, &contract(&guest, &stops));
    for block in &region.blocks {
        println!("{:?} @ {:#x}", block.id, block.guest_pc);
        for op in &block.ops {
            println!("  {:#x} {:?}", op.guest_pc, op.kind);
        }
        println!("  -> {:?}", block.terminator);
    }
}

/// Prints what passes over whole regions could still improve.
#[test]
#[ignore = "measurement; run with --ignored --nocapture"]
fn measure_opportunities_in_real_regions() {
    use super::super::analysis::effects::Effects;
    use super::super::analysis::graph::{EntryKind, Graph, Structure};
    use super::super::analysis::registers::RegisterTable;

    for guest in GUESTS {
        let (mut invariant, mut looped, mut edges) = (0, 0, 0);
        let (mut adjacent, mut adjacent_arranged) = (0, 0);
        let (mut threadable, mut tests, mut convertible, mut costly) = (0, 0, 0, 0);
        for mut region in corpus(guest, &["events", "aio", "admin", "epoll", "exec"]) {
            let stops = stops(guest, &region);
            optimize_region(&mut region, OptLevel::O2, &contract(guest, &stops));
            let graph = Graph::new(&region);
            let entry = graph.position(region.entry).unwrap();
            let structure = Structure::new(&graph, entry);
            let mut table = RegisterTable::default();
            let mut effects = Effects::default();
            effects.reset(region.blocks.len(), region.op_count());
            for (index, block) in region.blocks.iter().enumerate() {
                effects.collect(index, block, &region.attrs, &mut table);
            }
            let mut in_loop = HashSet::new();
            for head in 0..graph.len() {
                if !structure.is_reachable(head)
                    || structure.entry_kind(head) != EntryKind::LoopHead
                {
                    continue;
                }
                let body = structure.loop_body(&graph, head);
                let mut written = HashSet::new();
                for &block in &body {
                    let effects = effects.block(block as usize);
                    for op in effects.ops() {
                        written.extend(effects.destinations(op).iter().copied());
                    }
                }
                for &block in &body {
                    if !in_loop.insert(block) {
                        continue;
                    }
                    let effects = effects.block(block as usize);
                    for (op, effect) in region.blocks[block as usize].ops.iter().zip(effects.ops())
                    {
                        looped += 1;
                        let destinations = effects.destinations(effect);
                        let hoistable = !effect.required
                            && !op.kind.reads_memory()
                            && effect.flags_written.is_empty()
                            && effect.flags_read.is_empty()
                            && !destinations.is_empty()
                            && destinations
                                .iter()
                                .all(|&number| matches!(table.register(number), VReg::Virtual(_)))
                            && effects
                                .sources(effect)
                                .iter()
                                .all(|number| !written.contains(number));
                        invariant += usize::from(hoistable);
                    }
                }
            }
            let next = |region: &SmirFunction| {
                region
                    .blocks
                    .windows(2)
                    .filter(|pair| pair[0].terminator.successors().contains(&pair[1].id))
                    .count()
            };
            adjacent += next(&region);
            let mut arranged = region.clone();
            arrange_blocks(&mut arranged, &|_| None);
            adjacent_arranged += next(&arranged);
            edges += (0..graph.len())
                .filter(|&block| !graph.successors(block).is_empty())
                .count();
            // A block that only tests the flags again after another test.
            for block in &region.blocks {
                let Terminator::CondBranch { .. } = block.terminator else {
                    continue;
                };
                tests += 1;
                let only_tests = block.ops.iter().all(|op| {
                    matches!(op.kind, OpKind::TestCondition { .. } | OpKind::SetCC { .. })
                });
                threadable += usize::from(only_tests);
            }
            // A branch around a few operations that could run in any case.
            let skippable = |block: usize, join: usize| {
                graph.predecessors(block).len() == 1
                    && graph.successors(block) == [join as u32]
                    && !graph.exits(block)
                    && region.blocks[block].ops.len() <= 4
                    && region.blocks[block]
                        .ops
                        .iter()
                        .zip(effects.block(block).ops())
                        .all(|(op, effect)| {
                            !effect.required
                                && !op.kind.reads_memory()
                                && effect.flags_written.is_empty()
                        })
            };
            for block in 0..graph.len() {
                if let &[first, second] = graph.successors(block) {
                    let (first, second) = (first as usize, second as usize);
                    let converts = skippable(first, second) || skippable(second, first);
                    convertible += usize::from(converts);
                }
            }
            // Only these results are cheaper to keep than to compute again.
            for block in &region.blocks {
                costly += block
                    .ops
                    .iter()
                    .filter(|op| {
                        matches!(
                            op.kind,
                            OpKind::MulU { .. }
                                | OpKind::MulS { .. }
                                | OpKind::DivU { .. }
                                | OpKind::DivS { .. }
                        )
                    })
                    .count();
            }
        }
        println!(
            "[opportunities] guest={guest} loop ops={looped} invariant temporaries={invariant} \
             blocks with successors={edges} followed by one={adjacent} arranged={adjacent_arranged} \
             branches={tests} that only test flags={threadable} around few ops={convertible} \
             products and quotients={costly}"
        );
    }
}

/// Prints how many accesses lie close to an earlier one of the same block.
#[test]
#[ignore = "measurement; run with --ignored --nocapture"]
fn measure_access_runs_in_real_regions() {
    for guest in GUESTS {
        let (mut ops, mut accesses) = (0, 0);
        let mut following = [0; 3];
        for mut region in corpus(guest, &["events", "aio", "admin", "epoll", "exec"]) {
            let stops = stops(guest, &region);
            optimize_region(&mut region, OptLevel::O2, &contract(guest, &stops));
            ops += region.op_count();
            for block in &region.blocks {
                accesses += block
                    .ops
                    .iter()
                    .filter(|op| op.kind.reads_memory() || op.kind.writes_memory())
                    .count();
                for (limit, count) in [64, 512, 4096].into_iter().zip(&mut following) {
                    let kinds = block.ops.iter().map(|op| &op.kind);
                    let runs = access_runs(kinds, limit, |_| false, |_| true);
                    *count += runs.iter().map(|run| run.accesses.len() - 1).sum::<usize>();
                }
            }
        }
        println!(
            "[accesses] guest={guest} ops={ops} accesses={accesses} \
             following another within 64/512/4096 bytes={following:?}"
        );
    }
}

/// Regions of the guests that `RAX_OPT_GUEST` selects, all without it, with the
/// blocks after which their code can stop.
fn measured_regions() -> Vec<(&'static str, Vec<SmirFunction>, Vec<HashSet<BlockId>>)> {
    let selected = std::env::var("RAX_OPT_GUEST").ok();
    GUESTS
        .into_iter()
        .filter(|&guest| selected.as_deref().is_none_or(|name| name == guest))
        .map(|guest| {
            let regions = corpus(guest, &["events", "aio", "admin", "epoll", "exec"]);
            let stops = regions.iter().map(|region| stops(guest, region)).collect();
            (guest, regions, stops)
        })
        .collect()
}

/// Least time of several pipeline runs over `regions` without the passes in
/// `without`, with the result of one. `RAX_OPT_ROUNDS` sets the number of runs,
/// for example to have time for a profiler.
fn time_pipeline<'a>(
    regions: &[SmirFunction],
    level: OptLevel,
    without: &[&str],
    contract: impl Fn(usize) -> RegionContract<'a>,
) -> (std::time::Duration, Vec<SmirFunction>, OptStats) {
    let rounds: usize = std::env::var("RAX_OPT_ROUNDS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(5);
    let mut best = std::time::Duration::MAX;
    let mut result = (Vec::new(), OptStats::new());
    for _ in 0..rounds {
        let mut optimized = regions.to_vec();
        let mut total = OptStats::new();
        let start = std::time::Instant::now();
        for (index, region) in optimized.iter_mut().enumerate() {
            total.merge(&optimize_unchecked(
                region,
                level,
                &contract(index),
                without,
            ));
        }
        best = best.min(start.elapsed());
        result = (optimized, total);
    }
    (best, result.0, result.1)
}

/// Prints the size of the optimized regions and the time of the pipeline.
/// `RAX_OPT_LEVEL`, one of `O1`, `O2` and `region`, selects one configuration;
/// `region` is that of the region compilers.
#[test]
#[ignore = "measurement; run with --ignored --nocapture"]
fn measure_pipeline_on_real_regions() {
    let selected = std::env::var("RAX_OPT_LEVEL").ok();
    for (guest, regions, stops) in measured_regions() {
        let blocks: usize = regions.iter().map(|region| region.blocks.len()).sum();
        println!(
            "[optimizer] guest={guest} regions={} blocks={blocks} ops={}",
            regions.len(),
            op_count(&regions)
        );
        for (name, level) in [
            ("O1", OptLevel::O1),
            ("O2", OptLevel::O2),
            ("region", OptLevel::O2),
        ] {
            if selected.as_deref().is_some_and(|selected| selected != name) {
                continue;
            }
            let (time, optimized, stats) =
                time_pipeline(&regions, level, &[], |index| match name {
                    "region" => contract(guest, &stops[index]),
                    _ => RegionContract::default(),
                });
            println!(
                "[optimizer] guest={guest} level={name} ops={} time={:.2} ms {stats:?}",
                op_count(&optimized),
                time.as_secs_f64() * 1e3
            );
        }
    }
}

/// Prints how many more operations are left and how much time is saved without
/// each pass.
#[test]
#[ignore = "measurement; run with --ignored --nocapture"]
fn measure_each_pass_on_real_regions() {
    for (guest, regions, stops) in measured_regions() {
        let run = |without: &[&str]| {
            let (time, optimized, _) = time_pipeline(&regions, OptLevel::O2, without, |index| {
                contract(guest, &stops[index])
            });
            (time.as_secs_f64() * 1e3, op_count(&optimized))
        };
        let (time, ops) = run(&[]);
        println!("[pass] guest={guest} all passes: ops={ops} time={time:.2} ms");
        for name in pass_names() {
            let (other_time, other_ops) = run(&[name]);
            println!(
                "[pass] guest={guest} without {name}: ops={:+} time={:+.2} ms",
                other_ops as i64 - ops as i64,
                other_time - time
            );
        }
    }
}
