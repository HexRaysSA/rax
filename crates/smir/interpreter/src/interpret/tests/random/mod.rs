//! Random programs that compare the interpretation of a function with that of
//! its optimized forms.
//!
//! Every program runs unoptimized, after each optimizer pass alone, after a
//! random sequence of passes, after the pipelines of both levels, and after the
//! pipeline for a region in which some blocks are callouts and native code may
//! stop after others. The runs must make the same memory accesses in the same
//! order and end with the same exit, registers, status flags and memory. They
//! must also agree at the exits inside a program: at a memory fault when the
//! function promises precise memory exits, and on every edge where native code
//! may stop. The default contract also lets control enter at any block, so
//! that O2 without a contract runs from every block that it leaves.
//!
//! `RAX_OPT_PROGRAMS` sets the number of programs per guest and `RAX_OPT_SEED`
//! the first seed.

mod accesses;
mod lifted;
mod metadata;
mod program;

use std::collections::{HashMap, HashSet};

use rax_model_ebpf::EbpfTrap;
use rax_smir::ir::flags::FlagUpdate;
use rax_smir::ir::memory::{FlatMemory, SmirMemory};
use rax_smir::ir::ops::{OpKind, SmirOp};
use rax_smir::ir::types::{
    Address, ArchReg, ArmReg, BlockId, DispSize, FunctionId, GuestAddr, MemWidth, OpId, OpWidth,
    SignExtend, SrcOperand, VReg,
};
use rax_smir::ir::validate::FunctionShape;
use rax_smir::ir::{SmirBlock, SmirFunction, Terminator};
use rax_smir::optimize::{
    OptLevel, RegionContract, optimize_function, optimize_region, pass_names, run_passes,
    terminator_reg_uses,
};

use crate::context::{ExitReason, SmirContext};
use crate::interpret::{BlockResult, SmirInterpreter};
use accesses::{Access, RecordedMemory, different_accesses};
use program::{DATA, DATA_SIZE, Guest, Random, Shape, observed_flags, program, registers};

/// Programs per guest in an ordinary test run.
const PROGRAMS: u64 = 1500;
/// Blocks that one run executes before it counts as endless.
const BLOCK_LIMIT: usize = 400;

/// What an exit can observe besides memory.
#[derive(Clone, Debug, PartialEq, Eq)]
struct State {
    registers: Vec<u64>,
    flags: u8,
}

/// Control arrives at a block that some edge of a [`Watch`] targets.
#[derive(Clone, Debug)]
struct Arrival {
    target: GuestAddr,
    /// Native code may stop on this edge.
    exact: bool,
    state: State,
}

#[derive(Debug)]
struct Outcome {
    exit: ExitReason,
    state: State,
    memory: Vec<u8>,
    accesses: Vec<Access>,
    arrivals: Vec<Arrival>,
}

fn context(guest: Guest) -> SmirContext {
    match guest {
        Guest::X86 => SmirContext::new_x86_64(),
        Guest::Aarch64 => SmirContext::new_aarch64(),
        Guest::RiscV => SmirContext::new_riscv(),
        Guest::Hexagon => SmirContext::new_hexagon(),
        Guest::Ebpf => SmirContext::new_ebpf(),
    }
}

fn state(guest: Guest, context: &mut SmirContext) -> State {
    let mut registers: Vec<VReg> = guest.pool();
    registers.push(guest.base());
    registers.extend(guest.counters());
    context.flags.materialize_all();
    let flags = &context.flags.materialized;
    let bits = [flags.cf, flags.zf, flags.sf, flags.of, flags.pf, flags.af];
    let packed = bits
        .iter()
        .enumerate()
        .fold(0, |packed, (bit, &set)| packed | u8::from(set) << bit);
    State {
        registers: registers
            .into_iter()
            .map(|register| context.read_vreg(register))
            .collect(),
        flags: packed & observed_flags(guest).0,
    }
}

/// Whether control goes backward in the address space from `block` to `target`.
fn goes_backward(block: &SmirBlock, target: GuestAddr) -> bool {
    let end = block.ops.last().map_or(block.guest_pc, |op| op.guest_pc);
    target == block.guest_pc || target < end
}

/// Edges on which native code may stop.
#[derive(Default)]
struct Watch {
    backward_edges: bool,
    /// Blocks whose outgoing edges all count.
    stops: HashSet<BlockId>,
    /// Targets of the edges that count.
    targets: HashSet<GuestAddr>,
}

impl Watch {
    fn new(function: &SmirFunction, backward_edges: bool, stops: HashSet<BlockId>) -> Self {
        let mut watch = Self {
            backward_edges,
            stops,
            targets: HashSet::new(),
        };
        let addresses: HashMap<_, _> = function
            .blocks
            .iter()
            .map(|block| (block.id, block.guest_pc))
            .collect();
        for block in &function.blocks {
            for successor in block.successors() {
                if let Some(&target) = addresses.get(&successor)
                    && watch.may_stop(block, target)
                {
                    watch.targets.insert(target);
                }
            }
        }
        watch
    }

    fn may_stop(&self, block: &SmirBlock, target: GuestAddr) -> bool {
        self.stops.contains(&block.id) || (self.backward_edges && goes_backward(block, target))
    }
}

/// Interpret `function` from the block at `entry`. `None` when it exceeds the
/// block limit.
fn execute(
    function: &SmirFunction,
    guest: Guest,
    entry: GuestAddr,
    input: &Input,
    watch: &Watch,
) -> Option<Outcome> {
    let mut interpreter = SmirInterpreter::new();
    interpreter.add_function(function.clone());
    let blocks: HashMap<GuestAddr, &SmirBlock> = function
        .blocks
        .iter()
        .map(|block| (block.guest_pc, block))
        .collect();
    let mut context = context(guest);
    for &(register, value) in &input.registers {
        context.write_vreg(register, value);
    }
    let mut memory = FlatMemory::with_base(DATA, DATA_SIZE);
    memory
        .write(DATA, &input.data)
        .expect("the data fits the memory");
    let mut memory = RecordedMemory::new(memory);

    let mut pc = entry;
    let mut arrivals = Vec::new();
    for _ in 0..BLOCK_LIMIT {
        context.pc = pc;
        let block = blocks[&pc];
        match interpreter.execute_block(&mut context, &mut memory, block) {
            BlockResult::Continue(next) => {
                if watch.targets.contains(&next) {
                    arrivals.push(Arrival {
                        target: next,
                        exact: watch.may_stop(block, next),
                        state: state(guest, &mut context),
                    });
                }
                pc = next;
            }
            BlockResult::Exit(exit) => {
                let mut memory_out = vec![0; DATA_SIZE];
                memory
                    .memory
                    .read(DATA, &mut memory_out)
                    .expect("the data stays readable");
                return Some(Outcome {
                    exit,
                    state: state(guest, &mut context),
                    memory: memory_out,
                    accesses: memory.accesses,
                    arrivals,
                });
            }
        }
    }
    None
}

/// One initial state for a program.
struct Input {
    registers: Vec<(VReg, u64)>,
    data: Vec<u8>,
}

/// The first difference between two runs that the contract of `shape` covers.
/// `blocks` holds the addresses of the blocks in the optimized function.
fn difference(
    shape: Shape,
    blocks: &HashSet<GuestAddr>,
    expected: &Outcome,
    actual: &Outcome,
) -> Option<String> {
    if format!("{:?}", expected.exit) != format!("{:?}", actual.exit) {
        return Some(format!(
            "exit {:?} instead of {:?}",
            actual.exit, expected.exit
        ));
    }
    if let Some(text) = different_accesses(&expected.accesses, &actual.accesses) {
        return Some(text);
    }
    if expected.memory != actual.memory {
        return Some("memory differs".into());
    }
    let memory_fault = matches!(
        expected.exit,
        ExitReason::MemoryFault { .. } | ExitReason::EbpfTrap(EbpfTrap::MemoryFault { .. })
    );
    let precise = shape.precise_memory_exits || !memory_fault;
    if precise && expected.state != actual.state {
        return Some(format!(
            "exit state {:x?} instead of {:x?}",
            actual.state, expected.state
        ));
    }
    // A block that became part of its predecessor has no arrivals of its own.
    // That is only valid when native code cannot stop before it.
    let expected: Vec<&Arrival> = expected
        .arrivals
        .iter()
        .filter(|arrival| arrival.exact || blocks.contains(&arrival.target))
        .collect();
    if expected.len() != actual.arrivals.len() {
        return Some("different path through the watched edges".into());
    }
    for (index, (expected, actual)) in expected.iter().zip(&actual.arrivals).enumerate() {
        if expected.target != actual.target {
            return Some(format!("arrival {index} at {:#x}", actual.target));
        }
        if expected.exact && expected.state != actual.state {
            return Some(format!(
                "arrival {index} at {:#x}: {:x?} instead of {:x?}",
                actual.target, actual.state, expected.state
            ));
        }
    }
    None
}

/// How two runs are compared.
#[derive(Clone, Copy)]
struct Comparison<'a> {
    shape: Shape,
    inputs: &'a [Input],
    /// Blocks that the runs start with. One that the optimizer merged or
    /// removed no longer exists for its callers and is left out.
    entries: &'a [GuestAddr],
    /// Blocks after which native code may stop.
    stops: &'a HashSet<BlockId>,
}

/// Run `original` and `transform(original)` and compare them.
fn check(
    original: &SmirFunction,
    comparison: Comparison<'_>,
    transform: &dyn Fn(&mut SmirFunction),
) -> Option<String> {
    let mut optimized = original.clone();
    transform(&mut optimized);
    if let Err(message) = FunctionShape::of(original).check(&optimized) {
        return Some(message);
    }
    let shape = comparison.shape;
    let watch = Watch::new(
        original,
        shape.yield_backward_edges,
        comparison.stops.clone(),
    );
    let blocks: HashSet<GuestAddr> = optimized
        .blocks
        .iter()
        .map(|block| block.guest_pc)
        .collect();
    let entries = comparison
        .entries
        .iter()
        .filter(|&entry| blocks.contains(entry));
    let mut runs = entries.flat_map(|&entry| comparison.inputs.iter().map(move |i| (entry, i)));
    runs.find_map(|(entry, input)| {
        let run = |function: &SmirFunction| execute(function, shape.guest, entry, input, &watch);
        let expected = run(original)?;
        let text = match run(&optimized) {
            Some(actual) => difference(shape, &blocks, &expected, &actual)?,
            None => "endless execution".into(),
        };
        Some(format!("from {entry:#x}: {text}"))
    })
}

fn listing(function: &SmirFunction) -> String {
    let mut text = String::new();
    for block in &function.blocks {
        text += &format!("{:?} @ {:#x}\n", block.id, block.guest_pc);
        for op in &block.ops {
            text += &format!("  {:#x} {:?}\n", op.guest_pc, op.kind);
        }
        text += &format!("  -> {:?}\n", block.terminator);
    }
    text
}

/// Remove operations while the difference remains.
fn minimize(
    function: &SmirFunction,
    comparison: Comparison<'_>,
    transform: &dyn Fn(&mut SmirFunction),
) -> SmirFunction {
    let mut smallest = function.clone();
    let mut progress = true;
    while progress {
        progress = false;
        for block in 0..smallest.blocks.len() {
            let mut index = smallest.blocks[block].ops.len();
            while index > 0 {
                index -= 1;
                let mut candidate = smallest.clone();
                candidate.blocks[block].ops.remove(index);
                if check(&candidate, comparison, transform).is_some() {
                    smallest = candidate;
                    progress = true;
                }
            }
        }
    }
    smallest
}

/// Fail with a reduced program when `transform` changes what `original` does.
fn assert_equivalent(
    original: &SmirFunction,
    comparison: Comparison<'_>,
    seed: u64,
    name: &str,
    transform: &dyn Fn(&mut SmirFunction),
) {
    if check(original, comparison, transform).is_none() {
        return;
    }
    let smallest = minimize(original, comparison, transform);
    let message = check(&smallest, comparison, transform);
    let mut optimized = smallest.clone();
    transform(&mut optimized);
    panic!(
        "seed {seed} {:?} after {name}: {}\nregisters {:x?}\noriginal:\n{}optimized:\n{}",
        comparison.shape,
        message.unwrap_or_default(),
        comparison.inputs[0].registers,
        listing(&smallest),
        listing(&optimized),
    );
}

fn virtual_registers(registers: Vec<VReg>) -> impl Iterator<Item = VReg> {
    registers
        .into_iter()
        .filter(|register| matches!(register, VReg::Virtual(_)))
}

/// Blocks that can stand for a callout: they continue at one block and share
/// no virtual register with another one. A guest without status flags does not
/// pass flags to them. The result holds about a quarter of them.
fn callouts(random: &mut Random, function: &SmirFunction, guest: Guest) -> HashSet<BlockId> {
    let mut readers: HashMap<VReg, HashSet<BlockId>> = HashMap::new();
    let mut writers: HashMap<VReg, HashSet<BlockId>> = HashMap::new();
    for block in &function.blocks {
        for op in &block.ops {
            for register in virtual_registers(op.kind.source_vregs()) {
                readers.entry(register).or_default().insert(block.id);
            }
            for register in virtual_registers(op.kind.dests()) {
                writers.entry(register).or_default().insert(block.id);
            }
        }
        for register in virtual_registers(terminator_reg_uses(&block.terminator)) {
            readers.entry(register).or_default().insert(block.id);
        }
    }
    let shared = |register: &VReg, block: BlockId| {
        [&readers, &writers]
            .iter()
            .filter_map(|blocks| blocks.get(register))
            .flatten()
            .any(|&other| other != block)
    };
    function
        .blocks
        .iter()
        .filter(|block| {
            block.id != function.entry
                && matches!(block.terminator, Terminator::Branch { .. })
                && block.ops.iter().all(|op| {
                    (guest.has_status_flags() || op.kind.flags_read().is_empty())
                        && virtual_registers(op.kind.source_vregs())
                            .chain(virtual_registers(op.kind.dests()))
                            .all(|register| !shared(&register, block.id))
                })
        })
        .map(|block| block.id)
        .filter(|_| random.below(4) == 0)
        .collect()
}

/// Optimize `function` while the blocks in `callouts` are empty, as a region
/// compiler does whose native code leaves them to the interpreter.
fn with_callouts(
    function: &mut SmirFunction,
    callouts: &HashSet<BlockId>,
    optimize: &dyn Fn(&mut SmirFunction),
) {
    let mut removed = HashMap::new();
    for block in &mut function.blocks {
        if callouts.contains(&block.id) {
            removed.insert(block.id, std::mem::take(&mut block.ops));
        }
    }
    optimize(function);
    for block in &mut function.blocks {
        if let Some(ops) = removed.remove(&block.id) {
            block.ops = ops;
        }
    }
}

fn environment(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

fn compare_programs(guest: Guest) {
    let first = environment("RAX_OPT_SEED", 0);
    let passes = pass_names();
    let mut finished = 0;
    let programs = environment("RAX_OPT_PROGRAMS", PROGRAMS);
    for seed in first..first + programs {
        let mut random = Random::new(seed);
        let shape = Shape {
            guest,
            precise_memory_exits: random.below(2) == 0,
            yield_backward_edges: random.below(2) == 0,
        };
        let original = program(&mut random, shape);
        let inputs: Vec<Input> = (0..3)
            .map(|_| Input {
                registers: registers(&mut random, guest),
                data: (0..DATA_SIZE).map(|_| random.next() as u8).collect(),
            })
            .collect();
        let addresses: Vec<GuestAddr> =
            original.blocks.iter().map(|block| block.guest_pc).collect();
        let (entry, inner) = addresses.split_at(1);
        let ends =
            |input: &Input| execute(&original, guest, entry[0], input, &Watch::default()).is_some();
        finished += usize::from(inputs.iter().any(ends));

        let nowhere = HashSet::new();
        let whole = Comparison {
            shape,
            inputs: &inputs,
            entries: entry,
            stops: &nowhere,
        };
        let compare = |name: &str, transform: &dyn Fn(&mut SmirFunction)| {
            assert_equivalent(&original, whole, seed, name, transform);
        };
        let closed = RegionContract {
            single_entry: true,
            ..RegionContract::default()
        };
        for &pass in &passes {
            compare(pass, &|function| {
                run_passes(function, &[pass], &closed).expect("the pass is registered");
            });
        }
        let sequence: Vec<&str> = (0..8).map(|_| passes[random.below(passes.len())]).collect();
        compare(&sequence.join(", "), &|function| {
            run_passes(function, &sequence, &closed).expect("the passes are registered");
        });
        for level in [OptLevel::O1, OptLevel::O2] {
            compare(&format!("{level:?}"), &|function| {
                optimize_function(function, level);
            });
        }
        let inside = Comparison {
            inputs: &inputs[..1],
            entries: inner,
            ..whole
        };
        assert_equivalent(&original, inside, seed, "O2, entered inside", &|function| {
            optimize_function(function, OptLevel::O2);
        });
        compare("O2 of a region", &|function| {
            optimize_region(function, OptLevel::O2, &closed);
        });
        let callouts = callouts(&mut random, &original, guest);
        let stops = original
            .blocks
            .iter()
            .map(|block| block.id)
            .filter(|_| random.below(8) == 0)
            .collect();
        let contract = RegionContract {
            callouts: Some(&callouts),
            stops_after: Some(&stops),
            keep_blocks: random.below(2) == 0,
            ..closed
        };
        let bounded = Comparison {
            stops: &stops,
            ..whole
        };
        let name = format!("O2 with {contract:?}");
        assert_equivalent(&original, bounded, seed, &name, &|function| {
            with_callouts(function, &callouts, &|function| {
                optimize_region(function, OptLevel::O2, &contract);
                assert!(!contract.keep_blocks || function.blocks.len() == original.blocks.len());
            });
        });
    }
    // Endless programs compare nothing.
    assert!(
        finished as u64 * 10 >= programs * 8,
        "only {finished} of {programs} programs end"
    );
}

/// Changes that keep the final registers and memory, or the result from the
/// entry, but that a device or a caller of an inner block would notice.
#[test]
fn the_comparison_finds_changes_that_the_final_state_hides() {
    let x = |n| VReg::Arch(ArchReg::Arm(ArmReg::X(n)));
    let load = |dst, offset| OpKind::Load {
        dst,
        addr: Address::BaseOffset {
            base: Guest::Aarch64.base(),
            offset,
            disp_size: DispSize::Auto,
        },
        width: MemWidth::B8,
        sign: SignExtend::Zero,
    };
    let mov = |dst, value| OpKind::Mov {
        dst,
        src: SrcOperand::Imm(value),
        width: OpWidth::W64,
    };
    let mut original = SmirFunction::new(FunctionId(0), BlockId(0), 0x1000);
    let mut first = SmirBlock::new(BlockId(0), 0x1000);
    first.ops = vec![
        SmirOp::new(OpId(0), 0x1000, load(VReg::virt(1), 0)),
        SmirOp::new(OpId(1), 0x1004, load(x(1), 8)),
        SmirOp::new(OpId(2), 0x1008, mov(x(0), 5)),
    ];
    first.terminator = Terminator::Branch { target: BlockId(1) };
    original.add_block(first);
    let mut second = SmirBlock::new(BlockId(1), 0x1400);
    let sum = OpKind::Add {
        dst: x(2),
        src1: x(0),
        src2: SrcOperand::Imm(1),
        width: OpWidth::W64,
        flags: FlagUpdate::None,
    };
    second.ops = vec![SmirOp::new(OpId(0), 0x1400, sum)];
    second.terminator = Terminator::Return { values: Vec::new() };
    original.add_block(second);

    let shape = Shape {
        guest: Guest::Aarch64,
        precise_memory_exits: true,
        yield_backward_edges: false,
    };
    let inputs = [Input {
        registers: registers(&mut Random::new(1), Guest::Aarch64),
        data: vec![0; DATA_SIZE],
    }];
    let nowhere = HashSet::new();
    let from = |entry: &GuestAddr, transform: &dyn Fn(&mut SmirFunction)| {
        let comparison = Comparison {
            shape,
            inputs: &inputs,
            entries: std::slice::from_ref(entry),
            stops: &nowhere,
        };
        check(&original, comparison, transform)
    };
    assert_eq!(from(&0x1000, &|_| {}), None);
    assert_eq!(from(&0x1400, &|_| {}), None);

    let lost = from(&0x1000, &|function| {
        function.blocks[0].ops.remove(0);
    });
    assert!(lost.is_some_and(|text| text.contains("access 0 is")));
    let swapped = from(&0x1000, &|function| function.blocks[0].ops.swap(0, 1));
    assert!(swapped.is_some_and(|text| text.contains("access 0 is")));

    // X0 is 5 only for control that comes from the first block.
    let constant = |function: &mut SmirFunction| function.blocks[1].ops[0].kind = mov(x(2), 6);
    assert_eq!(from(&0x1000, &constant), None);
    assert!(from(&0x1400, &constant).is_some_and(|text| text.contains("exit state")));
}

#[test]
fn optimized_x86_programs_match_the_original() {
    compare_programs(Guest::X86);
}

#[test]
fn optimized_aarch64_programs_match_the_original() {
    compare_programs(Guest::Aarch64);
}

#[test]
fn optimized_riscv_programs_match_the_original() {
    compare_programs(Guest::RiscV);
}

#[test]
fn optimized_hexagon_programs_match_the_original() {
    compare_programs(Guest::Hexagon);
}

#[test]
fn optimized_ebpf_programs_match_the_original() {
    compare_programs(Guest::Ebpf);
}
