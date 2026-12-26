//! Register and flag metadata of operations, compared with their execution.
//!
//! The optimizer relies on `OpKind::dests`, `OpKind::source_vregs`,
//! `OpKind::flags_written`, `OpKind::flags_must_write` and
//! `OpKind::flags_read`. Each test executes the operations of random guest
//! instructions one by one and checks that
//!
//! - an operation changes no register or flag that its metadata omits, and
//! - a different value in a register or flag that it does not list as a source
//!   has no influence on its results.
//!
//! `RAX_LIFT_PROGRAMS` and `RAX_LIFT_SEED` select the instructions as in the
//! parent's comparison of lifted programs.

use std::collections::BTreeMap;

use rax_smir::ir::flags::FlagSet;
use rax_smir::ir::memory::{FlatMemory, MemoryError, SmirMemory};
use rax_smir::ir::ops::{OpKind, SmirOp};
use rax_smir::ir::types::{
    ArchReg, ArmReg, BlockId, FunctionId, OpId, OpWidth, RiscVReg, SrcOperand, VReg, X86Reg,
};
use rax_smir::ir::{SmirBlock, SmirFunction, Terminator};
use rax_smir::optimize::{RegionContract, run_passes};

use super::environment;
use super::lifted::{CLOSE_REGISTERS, DATA, DATA_SIZE, Guest, Source, initial_state};
use super::program::Random;
use crate::context::{ArchRegState, SmirContext};
use crate::interpret::SmirInterpreter;

/// Instructions per guest in an ordinary test run.
const INSTRUCTIONS: u64 = 3000;

/// General-purpose and vector registers of `guest`.
fn data_registers(guest: Guest) -> Vec<VReg> {
    let registers: Vec<ArchReg> = match guest {
        Guest::X86 => (0..32)
            .map(X86Reg::gpr)
            .chain((0..32).map(X86Reg::Zmm))
            .chain((0..8).map(X86Reg::Mm))
            .chain((0..8).map(X86Reg::K))
            .map(ArchReg::X86)
            .collect(),
        Guest::Aarch64 => (0..31)
            .map(ArmReg::X)
            .chain((0..32).map(ArmReg::V))
            .chain([ArmReg::Sp])
            .map(ArchReg::Arm)
            .collect(),
        // No operation names a vector register: only `RvVector` uses them, and
        // the optimizer keeps every one of these operations in its place.
        Guest::RiscV32 | Guest::RiscV64 => (1..32)
            .map(RiscVReg::X)
            .chain((0..32).map(RiscVReg::F))
            .map(ArchReg::RiscV)
            .collect(),
        // The operations of a packet have no effect of their own: they read
        // the registers from before the packet, and its last one commits.
        Guest::Hexagon => Vec::new(),
    };
    registers.into_iter().map(VReg::Arch).collect()
}

/// The register that stands for every name of the same storage.
fn storage(register: VReg) -> VReg {
    match register {
        VReg::Arch(ArchReg::X86(X86Reg::Xmm(index) | X86Reg::Ymm(index))) => {
            VReg::Arch(ArchReg::X86(X86Reg::Zmm(index)))
        }
        _ => register,
    }
}

/// Whether `register` is another name of the status flags.
fn names_flags(register: VReg) -> bool {
    matches!(
        register,
        VReg::Arch(ArchReg::X86(X86Reg::Rflags) | ArchReg::Arm(ArmReg::Nzcv | ArmReg::Pstate))
    )
}

/// Registers, flags and memory between two operations.
struct Machine {
    context: SmirContext,
    memory: FlatMemory,
}

impl Machine {
    /// The state after `ops` ran, or `None` when one of them ends the program.
    fn after(guest: Guest, seed: u64, ops: &[SmirOp]) -> Option<Self> {
        let (context, memory) = initial_state(guest, seed);
        let mut machine = Self { context, memory };
        ops.iter().all(|op| machine.execute(op)).then_some(machine)
    }

    /// Whether `op` completes.
    fn execute(&mut self, op: &SmirOp) -> bool {
        self.context.pc = op.guest_pc;
        let result: Result<(), MemoryError> =
            SmirInterpreter::new().execute_op(&mut self.context, &mut self.memory, op);
        result.is_ok() && self.context.exit_reason.is_none()
    }

    fn value(&self, register: VReg) -> Vec<u64> {
        match (register, &self.context.arch_regs) {
            (VReg::Arch(ArchReg::X86(X86Reg::Zmm(index))), ArchRegState::X86_64(state)) => {
                state.xmm[usize::from(index)][..8].to_vec()
            }
            (VReg::Arch(ArchReg::Arm(ArmReg::V(index))), ArchRegState::Aarch64(state)) => {
                state.v[usize::from(index)].to_vec()
            }
            _ => vec![self.context.read_vreg(register)],
        }
    }

    /// Change every part of `register`.
    fn disturb(&mut self, register: VReg, random: &mut Random) {
        match (register, &mut self.context.arch_regs) {
            (VReg::Arch(ArchReg::X86(X86Reg::Zmm(index))), ArchRegState::X86_64(state)) => {
                for word in &mut state.xmm[usize::from(index)][..8] {
                    *word ^= random.next() | 1;
                }
            }
            (VReg::Arch(ArchReg::Arm(ArmReg::V(index))), ArchRegState::Aarch64(state)) => {
                for word in &mut state.v[usize::from(index)] {
                    *word ^= random.next() | 1;
                }
            }
            _ => {
                let value = self.context.read_vreg(register) ^ (random.next() | 1);
                self.context.write_vreg(register, value);
            }
        }
    }

    fn flags(&mut self) -> FlagSet {
        self.context.flags.materialize_all();
        let flags = &self.context.flags.materialized;
        [
            (flags.cf, FlagSet::CF),
            (flags.zf, FlagSet::ZF),
            (flags.sf, FlagSet::SF),
            (flags.of, FlagSet::OF),
            (flags.pf, FlagSet::PF),
            (flags.af, FlagSet::AF),
        ]
        .into_iter()
        .filter(|&(set, _)| set)
        .fold(FlagSet::EMPTY, |all, (_, flag)| all.union(flag))
    }

    /// Invert `flags`.
    fn invert_flags(&mut self, flags: FlagSet) {
        self.context.flags.materialize_all();
        let state = &mut self.context.flags.materialized;
        for (value, flag) in [
            (&mut state.cf, FlagSet::CF),
            (&mut state.zf, FlagSet::ZF),
            (&mut state.sf, FlagSet::SF),
            (&mut state.of, FlagSet::OF),
            (&mut state.pf, FlagSet::PF),
            (&mut state.af, FlagSet::AF),
        ] {
            *value ^= flags.contains(flag);
        }
    }

    fn data(&mut self) -> Vec<u8> {
        let mut bytes = vec![0; DATA_SIZE];
        self.memory.read(DATA, &mut bytes).expect("inside the data");
        bytes
    }
}

/// Flags in which `left` and `right` differ.
fn different_flags(left: FlagSet, right: FlagSet) -> FlagSet {
    left.difference(right).union(right.difference(left))
}

/// Flags that some guest instruction can observe.
fn observable_flags(guest: Guest) -> FlagSet {
    match guest {
        Guest::X86 => FlagSet::ALL_X86,
        Guest::Aarch64 => FlagSet::NZCV,
        Guest::RiscV32 | Guest::RiscV64 | Guest::Hexagon => FlagSet::EMPTY,
    }
}

/// Whether the optimizer treats `kind` as an operation that can read or change
/// any register.
fn has_unknown_effects(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::ArmPauth(..)
            | OpKind::Syscall { .. }
            | OpKind::Swi { .. }
            | OpKind::WriteSysReg { .. }
            | OpKind::Undefined { .. }
            | OpKind::Breakpoint
            | OpKind::X86FxSave { .. }
            | OpKind::X86FxRstor { .. }
            | OpKind::X86XSave { .. }
            | OpKind::X86XRstor { .. }
    )
}

/// Whether dead-code elimination removes a write to `register` before `op`.
fn replaces(op: &SmirOp, register: VReg) -> bool {
    let write = OpKind::Mov {
        dst: register,
        src: SrcOperand::Imm(0),
        width: OpWidth::W64,
    };
    let mut block = SmirBlock::new(BlockId(0), op.guest_pc);
    block.ops = vec![SmirOp::new(OpId(u16::MAX), op.guest_pc, write), op.clone()];
    block.terminator = Terminator::Return { values: Vec::new() };
    let mut function = SmirFunction::new(FunctionId(0), BlockId(0), op.guest_pc);
    function.add_block(block);
    run_passes(&mut function, &["dead-code"], &RegionContract::default())
        .expect("the pass is registered");
    let first = function.blocks[0].ops.first();
    first.is_none_or(|first| first.id != OpId(u16::MAX))
}

/// What the metadata of the operations omits, with one example each.
type Omissions = BTreeMap<(String, String), String>;

struct Probe<'a> {
    guest: Guest,
    seed: u64,
    ops: &'a [SmirOp],
    registers: &'a [VReg],
}

impl Probe<'_> {
    /// Check the operation at `index`. Returns whether it completes.
    fn check(&self, index: usize, random: &mut Random, omissions: &mut Omissions) -> bool {
        let op = &self.ops[index];
        let start = || Machine::after(self.guest, self.seed, &self.ops[..index]);
        let run = |change: &dyn Fn(&mut Machine)| {
            let mut machine = start()?;
            change(&mut machine);
            machine.execute(op).then_some(machine)
        };
        let (Some(mut before), Some(mut after), Some(again)) =
            (start(), run(&|_| {}), run(&|_| {}))
        else {
            return false;
        };
        let values = |machine: &Machine| -> Vec<Vec<u64>> {
            self.registers
                .iter()
                .map(|&register| machine.value(register))
                .collect()
        };
        // Counters and random numbers differ between two runs.
        if has_unknown_effects(&op.kind) || values(&after) != values(&again) {
            return true;
        }
        let mut report = |omission: String| {
            let name = format!("{:?}", op.kind);
            let name = name.split([' ', '(']).next().unwrap_or_default().to_owned();
            omissions
                .entry((name, omission))
                .or_insert_with(|| format!("seed {} {:?}", self.seed, op.kind));
        };

        let destinations: Vec<VReg> = op.kind.dests().into_iter().map(storage).collect();
        let sources: Vec<VReg> = op.kind.source_vregs().into_iter().map(storage).collect();
        for &register in self.registers {
            if before.value(register) != after.value(register) && !destinations.contains(&register)
            {
                report("a written register".into());
            }
        }
        let observable = observable_flags(self.guest);
        let writes_all_flags = destinations.iter().any(|&register| names_flags(register));
        let changed = different_flags(before.flags(), after.flags());
        if !writes_all_flags {
            let hidden = changed
                .difference(op.kind.flags_written())
                .intersection(observable);
            if !hidden.is_empty() {
                report(format!("written flags {hidden:?}"));
            }
        }

        // Registers that the instruction does not list as sources.
        let bytes = after.data();
        let results = values(&after);
        let flags = after.flags();
        let compare = |machine: &mut Machine, except: Option<VReg>| {
            values(machine)
                .iter()
                .zip(&results)
                .zip(self.registers)
                .all(|((left, right), register)| left == right || Some(*register) == except)
                && machine.data() == bytes
        };
        for _ in 0..3 {
            let register = self.close_register(random);
            if sources.contains(&register) || destinations.contains(&register) {
                continue;
            }
            let noise = random.next();
            let disturbed = run(&|machine| machine.disturb(register, &mut Random::new(noise)));
            let same = disturbed.is_some_and(|mut machine| {
                compare(&mut machine, Some(register))
                    && different_flags(machine.flags(), flags)
                        .intersection(observable)
                        .is_empty()
            });
            if !same {
                report("a source register".into());
            }
        }

        // Destinations whose old value the optimizer considers overwritten.
        for name in op.kind.dests() {
            let register = storage(name);
            if !matches!(name, VReg::Arch(_))
                || sources.contains(&register)
                || !self.registers.contains(&register)
                || !replaces(op, name)
            {
                continue;
            }
            let noise = random.next();
            let disturbed = run(&|machine| machine.disturb(register, &mut Random::new(noise)));
            if !disturbed.is_some_and(|mut machine| compare(&mut machine, None)) {
                report("the parts of a destination that it keeps".into());
            }
        }

        // Flags that it does not list.
        let reads_all_flags = sources.iter().any(|&register| names_flags(register));
        let unread = observable.difference(op.kind.flags_read());
        if !reads_all_flags && !unread.is_empty() {
            let disturbed = run(&|machine| machine.invert_flags(unread));
            let same = disturbed.is_some_and(|mut machine| {
                let differing = different_flags(machine.flags(), flags);
                compare(&mut machine, None)
                    && differing
                        .intersection(op.kind.flags_must_write())
                        .intersection(observable)
                        .is_empty()
            });
            if !same {
                report("source flags".into());
            }
        }
        true
    }

    /// A register that the instruction is likely to name.
    fn close_register(&self, random: &mut Random) -> VReg {
        if random.below(4) == 0 {
            return self.registers[random.below(self.registers.len())];
        }
        let file = random.below(self.registers.len() / 32) * 32;
        self.registers[file + random.below(CLOSE_REGISTERS as usize)]
    }
}

fn check_metadata(guest: Guest) {
    let first = environment("RAX_LIFT_SEED", 0);
    let registers = data_registers(guest);
    let mut omissions = Omissions::new();
    for seed in first..first + environment("RAX_LIFT_PROGRAMS", INSTRUCTIONS) {
        let mut random = Random::new(seed ^ 0x6d65_7461);
        let mut source = Source::new(guest);
        let kind = random.next();
        let Some(ops) = source
            .instruction(kind, &mut random)
            .and_then(|bytes| source.lift(&bytes, 0x1000))
        else {
            continue;
        };
        let probe = Probe {
            guest,
            seed,
            ops: &ops,
            registers: &registers,
        };
        for index in 0..ops.len() {
            if !probe.check(index, &mut random, &mut omissions) {
                break;
            }
        }
    }
    let listing: String = omissions
        .iter()
        .map(|((name, omission), example)| format!("{name} omits {omission}: {example}\n"))
        .collect();
    assert!(listing.is_empty(), "\n{listing}");
}

#[test]
fn x86_operations_name_their_registers_and_flags() {
    check_metadata(Guest::X86);
}

#[test]
fn aarch64_operations_name_their_registers_and_flags() {
    check_metadata(Guest::Aarch64);
}

#[test]
fn rv32_operations_name_their_registers_and_flags() {
    check_metadata(Guest::RiscV32);
}

#[test]
fn rv64_operations_name_their_registers_and_flags() {
    check_metadata(Guest::RiscV64);
}
