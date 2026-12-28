//! Native lowering of real regions before and after optimization.
//!
//! The optimizer may only produce operations that the region compilers accept.
//! These tests lower the regions for both hosts, whatever the host of the test
//! is, because nothing here runs the code.

use std::collections::{HashMap, HashSet};

use super::pairs::shape;
use super::regions::{contract, corpus, measured_programs, region_at, stops};
use super::*;
use crate::ir::types::SourceArch;
use crate::lift::{ControlFlow, LiftContext, SmirLifter};
use crate::lower::SmirLowerer;
use crate::lower::aarch64::{A64LinkedRegion, Aarch64Lowerer};
use crate::lower::cross::arm::aarch64::x86_64::Aarch64X86_64Lowerer;
use crate::lower::cross::riscv::aarch64::RiscVAarch64Lowerer;
use crate::lower::cross::riscv::x86_64::RiscVX86_64Lowerer;
use crate::runtime::admission::{
    is_aarch64_hybrid_native_safe_excluding, is_aarch64_x86_64_native_safe_with_fallbacks,
};

const PROGRAMS: [&str; 5] = ["events", "aio", "admin", "epoll", "exec"];

/// Words that `optimized_encodings_stay_native` lifts for every guest.
const RANDOM_WORDS: usize = 60_000;

/// Blocks that return, with the guest PC at which execution goes on.
fn exits(region: &SmirFunction) -> HashMap<BlockId, u64> {
    let returns = region
        .blocks
        .iter()
        .filter(|block| matches!(block.terminator, Terminator::Return { .. }));
    returns.map(|block| (block.id, block.guest_pc)).collect()
}

/// Backward edges of an AArch64 region, on which native code can stop, with the
/// guest PC of their targets.
fn loop_edges(region: &SmirFunction) -> HashMap<(BlockId, BlockId), u64> {
    let mut edges = HashMap::new();
    for block in &region.blocks {
        for target in block.terminator.successors() {
            if target.0 <= block.id.0 {
                let pc = region
                    .get_block(target)
                    .expect("the target exists")
                    .guest_pc;
                edges.insert((block.id, target), pc);
            }
        }
    }
    edges
}

/// Guest instructions of every block that has operations left.
fn instruction_counts(region: &SmirFunction) -> HashMap<BlockId, u64> {
    let count = |block: &SmirBlock| {
        let instructions = block.ops.chunk_by(|a, b| a.guest_pc == b.guest_pc);
        (block.id, instructions.count() as u64)
    };
    region.blocks.iter().map(count).collect()
}

/// The parameters of an AArch64 region that other regions branch to.
fn linked_region(region: &SmirFunction) -> A64LinkedRegion {
    A64LinkedRegion {
        entry_pc: region.entry_block().unwrap().guest_pc,
        longest_pass: instruction_counts(region).values().sum(),
        ..A64LinkedRegion::default()
    }
}

/// Native code of a region.
struct Code {
    bytes: Vec<u8>,
    /// Offset of the last block. The code in front of it is on the paths that
    /// normally run, and the slow paths follow the last block.
    last_block: usize,
}

fn lower(mut lowerer: impl SmirLowerer, region: &SmirFunction) -> Option<Code> {
    let result = lowerer.lower_function(region).ok()?;
    Some(Code {
        bytes: lowerer.finalize().ok()?,
        last_block: result.block_offsets.values().copied().max().unwrap_or(0),
    })
}

type Compile = fn(&SmirFunction) -> Option<Code>;

/// Native code, or `None` when the region compiler refuses `region`.
const COMPILERS: [(&str, &str, Compile); 4] = [
    ("riscv64", "aarch64", |region| {
        let mut lowerer = RiscVAarch64Lowerer::new();
        lowerer.set_return_pcs(exits(region));
        lowerer.set_fast_tlb(true);
        lower(lowerer, region)
    }),
    ("riscv64", "x86_64", |region| {
        let mut lowerer = RiscVX86_64Lowerer::new();
        lowerer.set_return_pcs(exits(region));
        lowerer.set_fast_tlb(true);
        lower(lowerer, region)
    }),
    ("aarch64", "aarch64", |region| {
        let exits = exits(region);
        if !is_aarch64_hybrid_native_safe_excluding(region, &exits, true, &HashSet::new()) {
            return None;
        }
        let mut lowerer = Aarch64Lowerer::new();
        lowerer.set_hybrid_state_regs(true);
        lowerer.set_mem_helpers(true);
        lowerer.set_fast_tlb(true);
        lowerer.set_atomic_pair_helpers(true);
        lowerer.set_shared_state_transfer(true);
        lowerer.set_aarch64_control_exits(true);
        lowerer.set_native_exits(exits);
        lowerer.set_budgeted_native_exit_edges(true);
        lowerer.set_native_exit_edges(loop_edges(region));
        lowerer.set_block_insn_counts(instruction_counts(region), false);
        lowerer.set_linked_region(linked_region(region));
        lower(lowerer, region)
    }),
    ("aarch64", "x86_64", |region| {
        let exits = exits(region);
        let callouts = HashSet::new();
        if !is_aarch64_x86_64_native_safe_with_fallbacks(region, &exits, true, true, &callouts) {
            return None;
        }
        let mut lowerer = Aarch64X86_64Lowerer::new();
        lowerer.set_hot_gpr_cache(true);
        lowerer.set_fast_tlb(true);
        lowerer.set_atomic_helpers(true);
        lowerer.set_atomic_pair_helpers(true);
        lowerer.set_native_exits(exits);
        lowerer.set_budgeted_native_exit_edges(true);
        lowerer.set_native_exit_edges(loop_edges(region));
        lowerer.set_block_insn_counts(instruction_counts(region));
        lowerer.set_linked_region(linked_region(region));
        lower(lowerer, region)
    }),
];

/// A function that executes `ops` and leaves at the next instruction.
fn alone(ops: &[SmirOp]) -> SmirFunction {
    let pc = ops[0].guest_pc;
    let mut builder = FunctionBuilder::new(FunctionId(0), pc);
    // A block that returns is an exit and has no code of its own.
    let exit = builder.create_block(pc + 4);
    builder.set_terminator(Terminator::Branch { target: exit });
    builder.switch_to_block(exit);
    builder.set_terminator(Terminator::Return { values: Vec::new() });
    let mut function = builder.finish();
    function.attrs.precise_memory_exits = true;
    function.attrs.preserve_interpreter_frontiers = true;
    function.blocks[0].ops = ops.to_vec();
    function
}

/// The different instructions of `regions`, each in a function of its own.
fn instructions(regions: &[SmirFunction]) -> Vec<SmirFunction> {
    let mut seen = HashSet::new();
    let mut functions = Vec::new();
    for block in regions.iter().flat_map(|region| &region.blocks) {
        for ops in block
            .ops
            .chunk_by(|left, right| left.guest_pc == right.guest_pc)
        {
            let kinds: Vec<&OpKind> = ops.iter().map(|op| &op.kind).collect();
            // The values of immediates matter, but not the numbers of temporaries.
            let mut text = format!("{kinds:?}");
            let mut temporaries = Vec::new();
            for register in ops.iter().flat_map(|op| op.kind.dests()) {
                if let VReg::Virtual(_) = register
                    && !temporaries.contains(&register)
                {
                    text = text.replace(
                        &format!("{register:?}"),
                        &format!("temporary {}", temporaries.len()),
                    );
                    temporaries.push(register);
                }
            }
            if seen.insert(text) {
                functions.push(alone(ops));
            }
        }
    }
    functions
}

/// Prints the instructions that take the most native code after optimization,
/// apart from slow paths: bytes in all regions, bytes of one instruction, how
/// often it occurs, and its operations. `RAX_OPT_GUEST` selects one guest and
/// `RAX_OPT_LIMIT` the number of lines.
#[test]
#[ignore = "measurement; run with --ignored --nocapture"]
fn measure_native_code_of_instructions() {
    let selected = std::env::var("RAX_OPT_GUEST").ok();
    let limit = std::env::var("RAX_OPT_LIMIT")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(40);
    for (guest, host, compile) in COMPILERS {
        if selected.as_deref().is_some_and(|name| name != guest) {
            continue;
        }
        let size = |ops: &[SmirOp]| compile(&alone(ops)).map(|code| code.last_block);
        let nothing = SmirOp::new(OpId(0), 0x1000, OpKind::Nop);
        let empty = size(&[nothing]).expect("a function without effects compiles");
        // Bytes and occurrences of every shape.
        let mut costs: HashMap<String, (usize, usize)> = HashMap::new();
        for region in corpus(guest, &PROGRAMS) {
            let region = optimized(guest, &region);
            for block in &region.blocks {
                for ops in block
                    .ops
                    .chunk_by(|left, right| left.guest_pc == right.guest_pc)
                {
                    let Some(bytes) = size(ops) else {
                        continue;
                    };
                    let shapes = ops.iter().map(|op| shape(&op.kind));
                    let cost = costs
                        .entry(shapes.collect::<Vec<_>>().join("; "))
                        .or_default();
                    cost.0 += bytes.saturating_sub(empty);
                    cost.1 += 1;
                }
            }
        }
        let total: usize = costs.values().map(|(bytes, _)| bytes).sum();
        println!("[native code] guest={guest} host={host} bytes={total}");
        let mut costs: Vec<_> = costs.into_iter().collect();
        costs.sort_by(|a, b| b.1.0.cmp(&a.1.0).then_with(|| a.0.cmp(&b.0)));
        for (name, (bytes, count)) in costs.into_iter().take(limit) {
            println!("  {bytes:7} {:5} {count:5} {name}", bytes / count);
        }
    }
}

/// A lowerer recognizes many instructions by their exact operations. A rewrite
/// inside one instruction must not turn it into a longer sequence.
#[test]
fn optimized_instructions_are_not_longer() {
    for (guest, host, compile) in COMPILERS {
        let instructions = instructions(&corpus(guest, &PROGRAMS));
        let mut longer = Vec::new();
        let mut sizes = HashSet::new();
        let mut compared = 0;
        let mut changed = 0;
        for instruction in &instructions {
            let size = |function| compile(function).map(|code| code.bytes.len());
            let Some(before) = size(instruction) else {
                continue;
            };
            let mut optimized = instruction.clone();
            optimize_function(&mut optimized, OptLevel::O2);
            let after = size(&optimized);
            sizes.insert(before);
            compared += 1;
            changed += usize::from(after != Some(before));
            if after.is_none_or(|after| after > before) {
                longer.push(format!(
                    "{before} bytes:\n{}{after:?} bytes:\n{}",
                    kinds(instruction),
                    kinds(&optimized)
                ));
            }
        }
        println!(
            "[admission] guest={guest} host={host} instructions={compared} changed={changed} \
             longer={}",
            longer.len()
        );
        assert!(compared > 500, "{guest} on {host}: {compared} instructions");
        // One size for all would mean that no instruction was lowered.
        assert!(sizes.len() > 5, "{guest} on {host}: sizes {sizes:?}");
        assert!(
            longer.is_empty(),
            "{guest} on {host}: {} of {compared} instructions\n{}",
            longer.len(),
            longer.join("\n")
        );
    }
}

/// Random instruction words that `guest` can lift without leaving its block.
///
/// Compilers rarely emit some encodings, such as an operand that shifts the
/// zero register, so the fixture programs do not contain them.
fn random_instructions(guest: &str) -> Vec<SmirFunction> {
    let (mut lifter, arch): (Box<dyn SmirLifter>, _) = if guest == "aarch64" {
        (
            Box::new(crate::lift::arm::aarch64::Aarch64Lifter::new()),
            SourceArch::Aarch64,
        )
    } else {
        (
            Box::new(crate::lift::riscv::RiscVLifter::rv64gc()),
            SourceArch::RiscV64,
        )
    };
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut functions = Vec::new();
    for number in 0..RANDOM_WORDS {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let mut word = (state >> 32) as u32;
        // Registers 0 and 31 are the zero registers. The fields hold them in
        // every second word.
        if number % 2 == 0 {
            word = match (guest, state % 3) {
                ("aarch64", 0) => word | 31 << 5,
                ("aarch64", 1) => word | 31 << 16,
                ("aarch64", _) => word | 31 << 5 | 31 << 16,
                (_, 0) => word & !(31 << 15),
                (_, 1) => word & !(31 << 20),
                (_, _) => word & !(31 << 15 | 31 << 20),
            };
        }
        let mut context = LiftContext::new(arch);
        let Ok(lifted) = lifter.lift_insn(0x1000, &word.to_le_bytes(), &mut context) else {
            continue;
        };
        let falls_through = matches!(
            lifted.control_flow,
            ControlFlow::Fallthrough | ControlFlow::NextInsn
        );
        if falls_through && !lifted.ops.is_empty() {
            functions.push(alone(&lifted.ops));
        }
    }
    functions
}

/// No optimized instruction may fall back to the interpreter, whatever its
/// registers and immediates are.
#[test]
fn optimized_encodings_stay_native() {
    for guest in ["riscv64", "aarch64"] {
        let instructions = random_instructions(guest);
        for (_, host, compile) in COMPILERS.into_iter().filter(|entry| entry.0 == guest) {
            let mut compared = 0;
            let mut longer = 0;
            let mut refused = Vec::new();
            for instruction in &instructions {
                let Some(before) = compile(instruction) else {
                    continue;
                };
                compared += 1;
                let mut optimized = instruction.clone();
                optimize_function(&mut optimized, OptLevel::O2);
                let Some(after) = compile(&optimized) else {
                    refused.push(format!("{}\n{}", kinds(instruction), kinds(&optimized)));
                    continue;
                };
                longer += usize::from(after.last_block > before.last_block);
            }
            println!(
                "[admission] guest={guest} host={host} random-instructions={compared} \
                 longer={longer} refused={}",
                refused.len()
            );
            assert!(
                compared * 10 > RANDOM_WORDS,
                "{guest} on {host}: {compared} of {RANDOM_WORDS} words"
            );
            assert!(
                refused.is_empty(),
                "{guest} on {host}: {} of {compared} instructions\n{}",
                refused.len(),
                refused[..refused.len().min(20)].join("\n")
            );
            // The exceptions extract fields of the zero register, which
            // compilers do not emit.
            assert!(
                longer * 1000 < compared,
                "{guest} on {host}: {longer} of {compared} instructions are longer"
            );
        }
    }
}

/// The operations of a function made by [`alone`], one per line.
fn kinds(function: &SmirFunction) -> String {
    let ops = &function.blocks[0].ops;
    let kinds = ops.iter().map(|op| format!("  {:?}\n", op.kind));
    kinds.collect()
}

fn optimized(guest: &str, region: &SmirFunction) -> SmirFunction {
    let mut optimized = region.clone();
    let stops = stops(guest, region);
    optimize_region(&mut optimized, OptLevel::O2, &contract(guest, &stops));
    optimized
}

/// Prints one region before and after optimization, with its native code in
/// hexadecimal. `RAX_OPT_CODE` holds guest, host and entry, as in
/// `riscv64:x86_64:1009aca`, and `RAX_OPT_FILES` other programs than the
/// fixtures. Prints nothing without `RAX_OPT_CODE`, because CI runs ignored tests.
#[test]
#[ignore = "prints one region; run with --ignored --nocapture"]
fn print_code_of_a_region() {
    let Ok(request) = std::env::var("RAX_OPT_CODE") else {
        return;
    };
    let [guest, host, entry] = request.split(':').collect::<Vec<_>>()[..] else {
        panic!("{request}: expected guest:host:entry");
    };
    let entry = u64::from_str_radix(entry, 16).expect("a hexadecimal entry");
    let (_, _, compile) = COMPILERS
        .into_iter()
        .find(|compiler| (compiler.0, compiler.1) == (guest, host))
        .expect("a guest and a host with a region compiler");
    let region = measured_programs()
        .iter()
        .find_map(|name| region_at(guest, name, entry))
        .expect("a region with this entry");
    let optimized = optimized(guest, &region);
    for (name, region) in [("before", &region), ("after", &optimized)] {
        for block in &region.blocks {
            println!("{name}: {:?} @ {:#x}", block.id, block.guest_pc);
            for op in &block.ops {
                println!("{name}:   {:#x} {:?}", op.guest_pc, op.kind);
            }
            println!("{name}:   -> {:?}", block.terminator);
        }
        let code = compile(region).expect("the region compiler accepts the region");
        let bytes = code.bytes.iter().map(|byte| format!("0x{byte:02x} "));
        println!("{name}-code: {}", bytes.collect::<String>());
    }
}

/// `cargo test ... -- optimized_regions_stay_native --nocapture` prints the
/// number of regions and the size of their code. `RAX_OPT_LARGER`, for example
/// `riscv64:x86_64`, also lists the regions whose blocks became longer.
#[test]
fn optimized_regions_stay_native() {
    for (guest, host, compile) in COMPILERS {
        let regions = corpus(guest, &PROGRAMS);
        let mut native = 0;
        let mut only_optimized = 0;
        let mut larger = 0;
        // All code, and the code in front of the last block.
        let (mut bytes_before, mut bytes_after) = ([0; 2], [0; 2]);
        for region in &regions {
            let optimized = optimized(guest, region);
            let Some(before) = compile(region) else {
                only_optimized += usize::from(compile(&optimized).is_some());
                continue;
            };
            let after = compile(&optimized).unwrap_or_else(|| {
                panic!(
                    "{guest} on {host}: the optimized region at {:#x} is not native",
                    region.guest_range.0
                )
            });
            native += 1;
            if after.last_block > before.last_block {
                larger += 1;
                if let Ok(wanted) = std::env::var("RAX_OPT_LARGER")
                    && wanted == format!("{guest}:{host}")
                {
                    println!(
                        "{:#x} {} {}",
                        region.guest_range.0, before.last_block, after.last_block
                    );
                }
            }
            for (total, code) in [(&mut bytes_before, before), (&mut bytes_after, after)] {
                total[0] += code.bytes.len();
                total[1] += code.last_block;
            }
        }
        println!(
            "[admission] guest={guest} host={host} regions={} native={native} \
             only-optimized={only_optimized} larger={larger} bytes={bytes_before:?} \
             optimized-bytes={bytes_after:?}",
            regions.len()
        );
        assert!(
            native * 10 > regions.len() * 9,
            "{guest} on {host}: only {native} of {} regions",
            regions.len()
        );
    }
}
