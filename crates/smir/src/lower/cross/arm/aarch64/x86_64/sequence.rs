//! Guest instructions that stand for several A64 ones, see [`ArmSequence`].
//!
//! The sequences are made for AArch64 hosts, whose registers have the names of
//! those of the guest. Here, each step has the code of the same instruction of
//! the guest. The registers that the sequence uses for values of its own are
//! temporaries of the lowerer while it lowers a step, see [`Renaming`].
//!
//! A step that needs the runtime gives up the whole instruction, which the
//! runtime then executes from the start. So a register of the guest that changes
//! before such a step is a temporary too, and gets its value after the last one.

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::ir::ops::{
    ARM_SEQUENCE_ADDRESS, ARM_SEQUENCE_FIELDS, ARM_SEQUENCE_TAGS, ARM_SEQUENCE_TEMPORARIES,
    ArmHostOp, ArmSequence, ArmSequenceAccess, ArmStep, OpKind, SmirOp,
};
use crate::ir::types::{ArchReg, ArmReg, OpWidth, SourceArch, VReg, VRegAllocator, VirtualId};
use crate::lift::arm::aarch64::Aarch64Lifter;
use crate::lift::{ControlFlow, LiftContext, SmirLifter};
use crate::lower::LowerError;
use crate::lower::x86_64::X86Cond;
#[cfg(feature = "jit")]
use crate::runtime::admission::is_aarch64_x86_64_native_safe_instruction;
use rax_model_arm::aarch64::alternate_controls::uses_alternate_controls;

use super::asm::{Mem, X0};
use super::encoded_access::{Transfer, decode};
use super::encoded_instruction::lowers_encoded_instruction;
use super::region::Class;
use super::runtime_call::{CalloutAccess, Position};
use super::tlb::{GuestRange, TlbTable};
use super::{ACC, ADDR, Aarch64X86_64Lowerer, B0};

/// The gate belongs to the runtime. Without it, there is no native code, and the
/// lowerer refuses the steps that it would have to translate.
#[cfg(not(feature = "jit"))]
fn is_aarch64_x86_64_native_safe_instruction(_ops: &[SmirOp], _allow_mem: bool) -> bool {
    false
}

/// The number of the first temporary of a sequence. Those of a function start at
/// 0, and those that the lifter allocates for a step at [`FIRST_OF_STEPS`].
const FIRST_TEMPORARY: u32 = 1 << 31;
const FIRST_VECTOR: u32 = FIRST_TEMPORARY + ARM_SEQUENCE_TEMPORARIES as u32;
const FIRST_OF_STEPS: u32 = FIRST_VECTOR + 32;

/// `STLRB` of register 0 to the address in register 0, without the size.
const STLR: u32 = 0x089f_fc00;

const NZCV: VReg = VReg::Arch(ArchReg::Arm(ArmReg::Nzcv));
const FPSR: VReg = VReg::Arch(ArchReg::Arm(ArmReg::Fpsr));

/// How the instruction of a step names a general-purpose temporary.
fn x(number: u8) -> VReg {
    VReg::Arch(ArchReg::Arm(ArmReg::X(number)))
}

fn v(number: u32) -> VReg {
    VReg::Arch(ArchReg::Arm(ArmReg::V(number as u8)))
}

fn general_temporary(number: u8) -> VirtualId {
    VirtualId(FIRST_TEMPORARY + u32::from(number))
}

fn vector_temporary(number: u32) -> VirtualId {
    VirtualId(FIRST_VECTOR + number)
}

fn bits(mask: u32) -> impl Iterator<Item = u32> {
    (0..32).filter(move |number| mask >> number & 1 != 0)
}

/// One bit for each vector register in `registers`.
fn vector_mask(registers: &[VReg]) -> u32 {
    registers.iter().fold(0, |mask, register| match register {
        VReg::Arch(ArchReg::Arm(ArmReg::V(number))) if *number < 32 => mask | 1 << number,
        _ => mask,
    })
}

/// The registers that stand for temporaries of the lowerer: the first
/// general-purpose ones, and some vector registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Renaming {
    vectors: u32,
}

impl Renaming {
    fn resolve(self, vreg: VReg) -> VReg {
        match vreg {
            VReg::Arch(ArchReg::Arm(ArmReg::X(number))) if number < ARM_SEQUENCE_TEMPORARIES => {
                VReg::Virtual(general_temporary(number))
            }
            VReg::Arch(ArchReg::Arm(ArmReg::V(number)))
                if number < 32 && self.vectors >> number & 1 != 0 =>
            {
                VReg::Virtual(vector_temporary(u32::from(number)))
            }
            _ => vreg,
        }
    }
}

/// When a branch of a sequence is taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Test {
    Always,
    NotZero { general: u8 },
    BitClear { general: u8, bit: u8 },
}

/// The code of a step.
#[derive(Clone, Debug)]
enum Action {
    /// Operations of the lifter.
    Operations(Vec<SmirOp>),
    /// An instruction that the lifter has no operations for.
    Encoded(ArmHostOp),
    /// An access at the host address in a temporary.
    Access {
        address: u8,
        transfer: Transfer,
        /// Whether a later `LDAR` has to wait for the store.
        releases: bool,
    },
    /// The lookup of an element.
    Locate,
    /// [`ArmStep::SelectBits`], which needs BMI2.
    SelectBits,
    /// Continue `distance` steps after this one.
    Skip { test: Test, distance: usize },
    /// Anything but an instruction.
    Transfer,
}

#[derive(Clone, Debug)]
struct Step {
    action: Action,
    /// Vector registers that the step reads and writes, one bit for each.
    reads: u32,
    writes: u32,
    /// Whether the step changes something that is no vector register and that
    /// the guest can see.
    commits: bool,
    /// Whether the runtime may have to execute the instruction instead.
    gives_up: bool,
}

/// The memory of a sequence.
#[derive(Clone, Copy, Debug)]
struct SequenceMemory {
    /// The temporaries with host addresses, one bit for each.
    addresses: u32,
    stores: bool,
}

impl SequenceMemory {
    fn new(sequence: &ArmSequence) -> Option<Self> {
        let stores = sequence.stores_to_memory()?;
        let has_tags = sequence.access.as_ref().is_some_and(|access| access.tags);
        let tags = if has_tags { 1 << ARM_SEQUENCE_TAGS } else { 0 };
        let addresses = 1 << ARM_SEQUENCE_ADDRESS | tags;
        Some(Self { addresses, stores })
    }
}

impl Step {
    /// `memory` is that of the sequence. With `alternates`, FPCR has controls that
    /// operations of the lifter do not follow.
    fn new(step: &ArmStep, memory: Option<SequenceMemory>, alternates: bool) -> Option<Self> {
        let transfer = Self {
            action: Action::Transfer,
            reads: 0,
            writes: 0,
            commits: false,
            gives_up: false,
        };
        Some(match *step {
            ArmStep::Constant { vector, .. } => Self {
                writes: 1 << vector,
                ..transfer
            },
            ArmStep::LoadVector { vector, .. } => Self {
                writes: 1 << vector,
                ..transfer
            },
            ArmStep::StoreVector { vector, .. } => Self {
                reads: 1 << vector,
                commits: true,
                ..transfer
            },
            ArmStep::Load { .. } | ArmStep::Fetch { .. } => transfer,
            ArmStep::Store { .. } | ArmStep::Deliver { .. } => Self {
                commits: true,
                ..transfer
            },
            ArmStep::Locate => Self {
                action: Action::Locate,
                gives_up: true,
                ..transfer
            },
            ArmStep::RequireZero { .. } => Self {
                gives_up: true,
                ..transfer
            },
            ArmStep::SelectBits {
                vector,
                source,
                mask,
                ..
            } => Self {
                action: Action::SelectBits,
                reads: 1 << source | 1 << mask,
                writes: 1 << vector,
                ..transfer
            },
            ArmStep::Instruction { word, general } => {
                if let Some((test, distance)) = decode_branch(word) {
                    return Some(Self {
                        action: Action::Skip { test, distance },
                        ..transfer
                    });
                }
                let is_named = |memory: &SequenceMemory| names_address(step, memory.addresses);
                if let Some(SequenceMemory { stores, .. }) = memory.filter(is_named)
                    && let Some(accessed) = decode(word & !(31 << 5))
                {
                    // General-purpose registers have to be temporaries.
                    let are_renamed = |fields: u32| general & fields == fields;
                    let registers = match accessed {
                        Transfer::General { .. } => are_renamed(1).then_some(0)?,
                        Transfer::GeneralPair { .. } => are_renamed(1 | 1 << 10).then_some(0)?,
                        _ => accessed.vectors()?,
                    };
                    let (reads, writes) = if stores {
                        (registers, 0)
                    } else {
                        // A lane keeps the others.
                        (registers, registers)
                    };
                    return Some(Self {
                        action: Action::Access {
                            address: (word >> 5 & 31) as u8,
                            transfer: accessed,
                            releases: word & 0x3fff_fc00 == STLR,
                        },
                        reads,
                        writes,
                        commits: stores,
                        ..transfer
                    });
                }
                if alternates && uses_alternate_controls(word) {
                    return Self::encoded(word, general);
                }
                // SMIR of scalar arithmetic with half precision calls a function.
                let is_scalar_half = word & 0x7ec0_0000 == 0x1ec0_0000;
                if is_scalar_half && let Some(step) = Self::encoded(word, general) {
                    return Some(step);
                }
                return Self::lifted(word).or_else(|| Self::encoded(word, general));
            }
        })
    }

    fn lifted(word: u32) -> Option<Self> {
        let mut context = LiftContext::new(SourceArch::Aarch64);
        context.vreg_alloc = VRegAllocator::starting_at(FIRST_OF_STEPS);
        let lifted = Aarch64Lifter::new()
            .lift_insn(0, &word.to_le_bytes(), &mut context)
            .ok()?;
        let continues = matches!(
            lifted.control_flow,
            ControlFlow::NextInsn | ControlFlow::Fallthrough
        );
        if !continues || !is_aarch64_x86_64_native_safe_instruction(&lifted.ops, false) {
            return None;
        }
        let collect = |registers: fn(&OpKind) -> Vec<VReg>| -> Vec<VReg> {
            lifted
                .ops
                .iter()
                .flat_map(|op| registers(&op.kind))
                .collect()
        };
        let sources = collect(OpKind::source_vregs);
        let destinations = collect(|kind| kind.dests().into_iter().collect());
        let changes_system = |kind: &OpKind| {
            matches!(kind, OpKind::WriteSysReg { .. }) || !kind.flags_written().is_empty()
        };
        Some(Self {
            reads: vector_mask(&sources),
            writes: vector_mask(&destinations),
            commits: destinations.contains(&NZCV)
                || destinations.contains(&FPSR)
                || lifted.ops.iter().any(|op| changes_system(&op.kind)),
            gives_up: false,
            action: Action::Operations(lifted.ops),
        })
    }

    fn encoded(word: u32, general: u32) -> Option<Self> {
        let operation = ArmHostOp::decode(word).filter(lowers_encoded_instruction)?;
        if operation.writes_flags() || operation.reads_flags() {
            return None;
        }
        // The word names a temporary if it names a general-purpose register.
        if operation.general.is_some() == (general == 0) {
            return None;
        }
        Some(Self {
            reads: vector_mask(&operation.sources()),
            writes: vector_mask(&operation.destinations()),
            commits: false,
            gives_up: true,
            action: Action::Encoded(operation),
        })
    }
}

/// `B`, `CBNZ` of a W register and `TBZ` that skip steps. The distance counts
/// from the branch itself.
fn decode_branch(word: u32) -> Option<(Test, usize)> {
    let general = (word & 31) as u8;
    if word >> 26 == 0b00_0101 {
        return Some((Test::Always, (word & 0x03ff_ffff) as usize));
    }
    if word >> 24 == 0x35 {
        let distance = word >> 5 & 0x7_ffff;
        return Some((Test::NotZero { general }, distance as usize));
    }
    (word >> 24 == 0x36).then(|| {
        let bit = (word >> 19 & 31) as u8;
        (
            Test::BitClear { general, bit },
            (word >> 5 & 0x3fff) as usize,
        )
    })
}

/// Whether the instruction of `step` has one of the temporaries in `addresses` in a
/// field.
fn names_address(step: &ArmStep, addresses: u32) -> bool {
    matches!(step, ArmStep::Instruction { .. }) && general_temporaries(step) & addresses != 0
}

/// The general-purpose temporaries that `step` names, one bit for each.
fn general_temporaries(step: &ArmStep) -> u32 {
    match *step {
        ArmStep::Instruction { word, general } => ARM_SEQUENCE_FIELDS
            .into_iter()
            .filter(|shift| general >> shift & 1 != 0)
            .fold(0, |mask, shift| mask | 1 << (word >> shift & 31)),
        ArmStep::Constant { .. }
        | ArmStep::LoadVector { .. }
        | ArmStep::StoreVector { .. }
        | ArmStep::SelectBits { .. } => 0,
        ArmStep::Locate => 1 << ARM_SEQUENCE_ADDRESS,
        ArmStep::Load { general, .. }
        | ArmStep::Store { general, .. }
        | ArmStep::Fetch { general, .. }
        | ArmStep::Deliver { general, .. }
        | ArmStep::RequireZero { general } => 1 << general,
    }
}

/// When native code looks up the host address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lookup {
    None,
    /// Before the first step. The address is in its temporary.
    First,
    /// In the only step that uses the address.
    Within(usize),
}

/// How to lower a sequence.
#[derive(Clone, Debug)]
struct SequencePlan {
    checks: Vec<Step>,
    steps: Vec<Step>,
    lookup: Lookup,
    general: u32,
    /// Vector registers of the guest that get their values after the last step.
    delayed: u32,
    /// Those whose temporaries start with the old values.
    copied: u32,
}

impl SequencePlan {
    /// `None` if a step has no code, or if the runtime could not execute the
    /// instruction from the start any more when a step needs it. `alternates`
    /// tells whether FPCR sets FIZ, AH or NEP.
    fn new(sequence: &ArmSequence, alternates: bool) -> Option<Self> {
        if !sequence.valid() {
            return None;
        }
        let access = sequence.access.as_ref();
        let memory = SequenceMemory::new(sequence);
        let translate = |steps: &[ArmStep]| -> Option<Vec<Step>> {
            let step = |step| Step::new(step, memory, alternates);
            steps.iter().map(step).collect()
        };
        let checks = translate(&sequence.checks)?;
        let mut steps = translate(&sequence.steps)?;
        if !checks
            .iter()
            .all(|step| matches!(step.action, Action::Operations(_) | Action::Transfer))
        {
            return None;
        }
        let mut skips = false;
        for (index, step) in steps.iter().enumerate() {
            if let Action::Skip { distance, .. } = step.action {
                // The guest may not see which steps are skipped.
                let skipped = sequence.steps.get(index + 1..index + distance)?;
                let is_computed =
                    |step: &ArmStep| matches!(step, ArmStep::Instruction { .. } | ArmStep::Locate);
                if !skipped.iter().all(is_computed) {
                    return None;
                }
                skips = true;
            }
        }
        let address = 1 << ARM_SEQUENCE_ADDRESS;
        let uses: Vec<usize> = (0..steps.len())
            .filter(|&index| access.is_some() && names_address(&sequence.steps[index], address))
            .collect();
        // An exchange, which a release needs, has no address with an index.
        let looks_up = |step: &Step| {
            matches!(
                step.action,
                Action::Access {
                    releases: false,
                    ..
                }
            )
        };
        let lookup = match (access, uses.as_slice()) {
            (None, _) => Lookup::None,
            // This lookup also finds the tags.
            (Some(access), _) if access.tags => Lookup::First,
            (_, &[only]) if !skips && looks_up(&steps[only]) => {
                steps[only].gives_up = true;
                Lookup::Within(only)
            }
            _ => Lookup::First,
        };

        let last = steps.iter().rposition(|step| step.gives_up);
        let committed = steps.iter().position(|step| step.commits);
        if let (Some(last), Some(committed)) = (last, committed)
            && committed < last
        {
            return None;
        }
        let mut delayed = 0;
        let mut copied = 0;
        for number in bits(sequence.vector_destinations) {
            let changes = |step: &Step| step.writes >> number & 1 != 0;
            let Some(first) = steps.iter().position(changes) else {
                continue;
            };
            if last.is_none_or(|last| first >= last) {
                continue;
            }
            delayed |= 1 << number;
            let reads = |step: &Step| step.reads >> number & 1 != 0;
            if skips || steps[..=first].iter().any(reads) {
                copied |= 1 << number;
            }
        }
        let all = sequence.checks.iter().chain(&sequence.steps);
        let mut general = all.fold(0, |mask, step| mask | general_temporaries(step));
        if matches!(lookup, Lookup::Within(_)) {
            general &= !(1 << ARM_SEQUENCE_ADDRESS);
        }
        Some(Self {
            checks,
            steps,
            lookup,
            general,
            delayed,
            copied,
        })
    }
}

/// Whether [`Aarch64X86_64Lowerer`] has code for every step of `sequence`. With
/// FIZ, AH or NEP in FPCR, the runtime may have to execute the instruction.
pub fn lowers_sequence(sequence: &ArmSequence) -> bool {
    SequencePlan::new(sequence, false).is_some()
}

/// A guest instruction for the runtime.
#[derive(Clone)]
struct WholeInstruction {
    position: Position,
    raw: u32,
    access: Option<ArmSequenceAccess>,
    /// Position of its inline code.
    start: Option<usize>,
}

impl WholeInstruction {
    /// Let the runtime execute the instruction, before which no register of the
    /// guest has changed.
    fn emit(&self, lowerer: &mut Aarch64X86_64Lowerer) -> Result<(), LowerError> {
        let Some(access) = &self.access else {
            return lowerer.emit_instruction_helper(self.position, self.raw);
        };
        let address = lowerer.guest_address(&access.address, self.position.guest_pc)?;
        let flags = if access.stores {
            Aarch64GuestRegs::ACCESS_WRITES
        } else {
            0
        };
        let mut callout = CalloutAccess::new(access.bytes, flags);
        if let Some(start) = self.start {
            callout = callout.retried_at(start);
        }
        lowerer.emit_access_callout(self.position, address, callout)
    }
}

/// Jumps that leave a sequence for the runtime.
#[derive(Default)]
struct GivenUp {
    /// Those of a computation after [`Aarch64X86_64Lowerer::begin_float`].
    float: Vec<usize>,
    other: Vec<usize>,
}

impl Aarch64X86_64Lowerer {
    /// The register or temporary that `vreg` stands for.
    pub(super) fn renamed(&self, vreg: VReg) -> VReg {
        self.renaming
            .map_or(vreg, |renaming| renaming.resolve(vreg))
    }

    /// Whether the ordinary path of `sequence` calls no callback that executes
    /// the instruction.
    pub(super) fn has_inline_sequence(&self, sequence: &ArmSequence) -> bool {
        self.plan_sequence(sequence)
            .is_some_and(|plan| self.is_inline(&plan))
    }

    fn plan_sequence(&self, sequence: &ArmSequence) -> Option<SequencePlan> {
        SequencePlan::new(sequence, self.controls.alternates())
    }

    fn is_inline(&self, plan: &SequencePlan) -> bool {
        (plan.lookup == Lookup::None || self.fast_tlb_enabled)
            && plan.steps.iter().all(|step| match &step.action {
                Action::Encoded(operation) => self.has_inline_instruction(operation.raw),
                Action::Locate => self.fast_tlb_enabled,
                Action::SelectBits => self.host.bmi2,
                _ => true,
            })
    }

    pub(super) fn sequence_uses_float_environment(&self, sequence: &ArmSequence) -> bool {
        self.plan_sequence(sequence).is_some_and(|plan| {
            plan.steps.iter().any(|step| match &step.action {
                Action::Operations(ops) => {
                    ops.iter().any(|op| self.uses_float_environment(&op.kind))
                }
                Action::Encoded(operation) => self.encoded_uses_float_environment(operation.raw),
                _ => false,
            })
        })
    }

    /// Lower `sequence`. RFLAGS does not hold NZCV before and after it.
    pub(super) fn lower_sequence(
        &mut self,
        guest_pc: u64,
        sequence: &ArmSequence,
    ) -> Result<(), LowerError> {
        if !lowers_sequence(sequence) {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch64 instruction {:#010x}", sequence.raw),
            });
        }
        let mut instruction = WholeInstruction {
            position: self.position(guest_pc),
            raw: sequence.raw,
            access: sequence.access.clone(),
            start: None,
        };
        let plan = self.plan_sequence(sequence);
        let Some(plan) = plan.filter(|plan| self.is_inline(plan)) else {
            return instruction.emit(self);
        };
        instruction.start = Some(self.code.position());

        let renaming = Renaming {
            vectors: sequence.vector_temporaries | plan.delayed,
        };
        for number in bits(plan.general) {
            self.homes
                .lend(general_temporary(number as u8), Class::General);
        }
        for number in bits(renaming.vectors) {
            self.homes.lend(vector_temporary(number), Class::Vector);
        }
        for number in bits(plan.copied) {
            let old = self.read_vector(v(number), X0)?;
            self.write_vector(VReg::Virtual(vector_temporary(number)), old)?;
        }

        let mut given_up = GivenUp::default();
        self.renaming = Some(renaming);
        self.lower_steps(guest_pc, sequence, &plan, &mut given_up)?;
        self.store_host_nzcv();
        self.set_stored_nzcv();
        self.renaming = None;

        for number in bits(plan.delayed) {
            let value = self.read_vector(VReg::Virtual(vector_temporary(number)), X0)?;
            self.write_vector(v(number), value)?;
        }
        self.homes.reclaim();
        let other = instruction.clone();
        self.emit_float_cold_path(given_up.float, move |s| instruction.emit(s));
        self.emit_cold_path(given_up.other, move |s| other.emit(s));
        Ok(())
    }

    fn lower_steps(
        &mut self,
        guest_pc: u64,
        sequence: &ArmSequence,
        plan: &SequencePlan,
        given_up: &mut GivenUp,
    ) -> Result<(), LowerError> {
        for (step, planned) in sequence.checks.iter().zip(&plan.checks) {
            self.lower_step(guest_pc, step, &planned.action, given_up)?;
        }
        if let Some(general) = sequence.requires_zero {
            let value = self.read_gpr(x(general), ACC)?;
            self.asm().emit_test_rr(value, value, OpWidth::W64);
            given_up.other.push(self.emit_jcc_placeholder(X86Cond::Ne));
        }
        if plan.lookup == Lookup::First
            && let Some(access) = &sequence.access
        {
            if access.tags {
                let used = |number: u8| (plan.general >> number & 1 != 0).then(|| x(number));
                let data = used(ARM_SEQUENCE_ADDRESS);
                let tags = used(ARM_SEQUENCE_TAGS);
                let range = self.sequence_range(guest_pc, access)?;
                self.emit_tag_lookup(range, data, tags, &mut given_up.other)?;
            } else {
                let mem = self.emit_sequence_lookup(guest_pc, access, given_up)?;
                self.set_sequence_address(mem)?;
            }
        }

        // Branches that have not reached their targets.
        let mut branches: Vec<(usize, usize)> = Vec::new();
        for (index, (step, planned)) in sequence.steps.iter().zip(&plan.steps).enumerate() {
            self.join_steps(&mut branches, index)?;
            match &planned.action {
                Action::Skip { test, distance } => {
                    let branch = self.emit_step_branch(*test)?;
                    branches.push((index + distance, branch));
                }
                Action::Access {
                    address,
                    transfer,
                    releases,
                } => {
                    let access = sequence.access.as_ref();
                    let mem = match access.filter(|_| plan.lookup == Lookup::Within(index)) {
                        Some(access) => self.emit_sequence_lookup(guest_pc, access, given_up)?,
                        None => Mem::at(self.read_gpr(x(*address), B0)?, 0),
                    };
                    if sequence.stores_to_memory() == Some(true) {
                        self.emit_encoded_store(*transfer, mem, *releases)?;
                    } else {
                        self.emit_encoded_load(*transfer, mem)?;
                    }
                }
                Action::Locate => {
                    let elements = sequence.elements.ok_or_else(|| LowerError::UnsupportedOp {
                        op: "AArch64 element without an access".into(),
                    })?;
                    let address = self.read_gpr(x(ARM_SEQUENCE_ADDRESS), ADDR)?;
                    let bytes = i64::from(elements.bytes);
                    let (mem, miss) =
                        self.emit_tlb_lookup(guest_pc, address, bytes, elements.stores)?;
                    given_up.other.push(miss);
                    self.set_sequence_address(mem)?;
                }
                action => self.lower_step(guest_pc, step, action, given_up)?,
            }
        }
        self.join_steps(&mut branches, plan.steps.len())
    }

    /// Put the address of `mem` in its temporary.
    fn set_sequence_address(&mut self, mem: Mem) -> Result<(), LowerError> {
        let address = self.dst_gpr(x(ARM_SEQUENCE_ADDRESS), ACC);
        self.emit_address_of(address, mem);
        self.write_gpr(x(ARM_SEQUENCE_ADDRESS), address)
    }

    /// Let the branches to step `index` lead here.
    fn join_steps(
        &mut self,
        branches: &mut Vec<(usize, usize)>,
        index: usize,
    ) -> Result<(), LowerError> {
        for (_, displacement) in branches.extract_if(.., |(target, _)| *target == index) {
            self.patch_rel32_to_current(displacement)?;
        }
        Ok(())
    }

    fn emit_step_branch(&mut self, test: Test) -> Result<usize, LowerError> {
        Ok(match test {
            Test::Always => self.emit_jmp_placeholder(),
            Test::NotZero { general } => {
                let value = self.read_gpr(x(general), ACC)?;
                self.asm().emit_test_rr(value, value, OpWidth::W32);
                self.emit_jcc_placeholder(X86Cond::Ne)
            }
            Test::BitClear { general, bit } => {
                let value = self.read_gpr(x(general), ACC)?;
                self.asm()
                    .emit_test_ri(value, i64::from((1_u32 << bit) as i32), OpWidth::W32);
                self.emit_jcc_placeholder(X86Cond::E)
            }
        })
    }

    /// The guest memory of `access`. Its address is in a guest register or in a scratch
    /// register.
    fn sequence_range(
        &mut self,
        guest_pc: u64,
        access: &ArmSequenceAccess,
    ) -> Result<GuestRange, LowerError> {
        let renaming = self.renaming.take();
        let address = self.guest_address(&access.address, guest_pc)?;
        self.renaming = renaming;
        Ok(GuestRange {
            guest_pc,
            address,
            size: i64::from(access.bytes),
            table: TlbTable::new(access.stores, false),
            aligned: false,
        })
    }

    /// The host memory of `access`, in scratch registers.
    fn emit_sequence_lookup(
        &mut self,
        guest_pc: u64,
        access: &ArmSequenceAccess,
        given_up: &mut GivenUp,
    ) -> Result<Mem, LowerError> {
        let range = self.sequence_range(guest_pc, access)?;
        let (mem, miss) = self.emit_range_lookup(range)?;
        given_up.other.push(miss);
        Ok(mem)
    }

    fn lower_step(
        &mut self,
        guest_pc: u64,
        step: &ArmStep,
        action: &Action,
        given_up: &mut GivenUp,
    ) -> Result<(), LowerError> {
        match action {
            Action::Operations(ops) => {
                for op in ops {
                    let op = SmirOp::new(op.id, guest_pc, op.kind.clone());
                    let destinations: Vec<VReg> = op.kind.dests().into_iter().collect();
                    self.lower_operation(&op, &destinations, &op.kind.source_vregs())?;
                }
                return Ok(());
            }
            Action::Encoded(operation) => {
                let slow = self.emit_inline_instruction(operation.raw)?;
                if self.encoded_uses_float_environment(operation.raw) {
                    given_up.float.extend(slow);
                } else {
                    given_up.other.extend(slow);
                }
                return Ok(());
            }
            Action::Access { .. }
            | Action::Locate
            | Action::SelectBits
            | Action::Skip { .. }
            | Action::Transfer => {}
        }
        match *step {
            ArmStep::SelectBits {
                vector,
                source,
                mask,
                deposits,
            } => {
                let [dst, source, mask] = [vector, source, mask].map(|number| v(number.into()));
                self.emit_select_bits(dst, source, mask, deposits)
            }
            ArmStep::RequireZero { general } => {
                let value = self.read_gpr(x(general), ACC)?;
                self.asm().emit_test_rr(value, value, OpWidth::W64);
                given_up.other.push(self.emit_jcc_placeholder(X86Cond::Ne));
                Ok(())
            }
            ArmStep::Constant { vector, value } => {
                let register = v(u32::from(vector));
                let work = self.dst_vector(register, X0);
                self.load_constant(work, value);
                self.write_vector(register, work)
            }
            ArmStep::Load { general, field } => self.lower_load_field(x(general), field),
            ArmStep::Store { general, field } => self.lower_store_field(x(general), field),
            ArmStep::LoadVector { vector, field } => {
                self.lower_load_vector_field(v(u32::from(vector)), field)
            }
            ArmStep::StoreVector { vector, field } => {
                self.lower_store_vector_field(v(u32::from(vector)), field)
            }
            ArmStep::Fetch { general, register } => {
                let renaming = self.renaming.take();
                let value = self.read_gpr(register, ACC)?;
                self.renaming = renaming;
                self.write_gpr(x(general), value)
            }
            ArmStep::Deliver { general, register } => {
                let value = self.read_gpr(x(general), ACC)?;
                let renaming = self.renaming.take();
                self.write_gpr(register, value)?;
                self.renaming = renaming;
                Ok(())
            }
            ArmStep::Instruction { .. } | ArmStep::Locate => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 step {step:x?}"),
            }),
        }
    }
}

#[cfg(all(test, feature = "jit"))]
mod tests {
    use super::*;
    use crate::ir::ops::ArmCpuField;

    const ADD_V0_V1_V2: u32 = 0x4ea2_8420; // add v0.4s, v1.4s, v2.4s
    const ADD_V0_V0_V2: u32 = 0x4ea2_8400; // add v0.4s, v0.4s, v2.4s
    const FRECPE_V3_V1: u32 = 0x4ea1_d823; // frecpe v3.4s, v1.4s
    const FRECPE_V0_V1: u32 = 0x4ea1_d820; // frecpe v0.4s, v1.4s
    const ST1_V1: u32 = 0x4c00_7c41; // st1 {v1.2d}, [x2]

    fn vector(word: u32) -> ArmStep {
        ArmStep::Instruction { word, general: 0 }
    }

    fn store() -> ArmStep {
        ArmStep::Store {
            general: 1,
            field: ArmCpuField {
                offset: 8,
                bytes: 4,
            },
        }
    }

    fn sequence(steps: Vec<ArmStep>) -> ArmSequence {
        ArmSequence {
            raw: 0,
            checks: Vec::new(),
            requires_zero: None,
            steps,
            access: None,
            elements: None,
            vector_sources: 0b0110,
            vector_destinations: 0b1001,
            vector_temporaries: 1 << 31,
            writes_flags: false,
        }
    }

    fn plan(steps: Vec<ArmStep>) -> Option<SequencePlan> {
        SequencePlan::new(&sequence(steps), false)
    }

    fn gives_up(word: u32) -> bool {
        Step::new(&vector(word), None, false).unwrap().gives_up
    }

    #[test]
    fn alternate_controls_exclude_the_operations_of_the_lifter() {
        const FMUL_V3_V1_V2: u32 = 0x6e22_dc23;
        const FMULX_V3_V1_V2: u32 = 0x4e22_dc23;

        let is_lifted = |word, alternates| {
            let step = Step::new(&vector(word), None, alternates).unwrap();
            matches!(step.action, Action::Operations(_))
        };
        assert!(is_lifted(FMUL_V3_V1_V2, false));
        for word in [FMUL_V3_V1_V2, FMULX_V3_V1_V2] {
            assert!(!is_lifted(word, true), "{word:#010x}");
        }
        // FPCR does not change what an integer addition does.
        assert!(is_lifted(ADD_V0_V1_V2, false) && is_lifted(ADD_V0_V1_V2, true));
    }

    #[test]
    fn branches_name_their_tests_and_distances() {
        for (word, expected) in [
            (0x1400_0002, Some((Test::Always, 2))),
            (0x3500_0061, Some((Test::NotZero { general: 1 }, 3))),
            (
                0x3628_0081,
                Some((Test::BitClear { general: 1, bit: 5 }, 4)),
            ),
            (0x3400_0061, None), // cbz
            (0xb500_0061, None), // cbnz of an X register
            (ADD_V0_V1_V2, None),
        ] {
            assert_eq!(decode_branch(word), expected, "{word:#010x}");
        }
    }

    #[test]
    fn only_registers_of_the_sequence_are_renamed() {
        let renaming = Renaming { vectors: 0b10 };
        for number in 0..ARM_SEQUENCE_TEMPORARIES {
            let temporary = VReg::Virtual(general_temporary(number));
            assert_eq!(renaming.resolve(x(number)), temporary);
        }
        for register in [x(ARM_SEQUENCE_TEMPORARIES), v(0), NZCV, FPSR] {
            assert_eq!(renaming.resolve(register), register);
        }
        let temporary = VReg::Virtual(vector_temporary(1));
        assert_eq!(renaming.resolve(v(1)), temporary);
    }

    #[test]
    fn the_runtime_finds_the_state_before_the_instruction() {
        assert!(gives_up(FRECPE_V3_V1) && !gives_up(ADD_V0_V1_V2));

        // No step needs the runtime after V0 has changed.
        for steps in [
            vec![vector(ADD_V0_V1_V2)],
            vec![vector(FRECPE_V3_V1), vector(ADD_V0_V1_V2)],
            vec![vector(FRECPE_V0_V1)],
        ] {
            let plan = plan(steps).unwrap();
            assert_eq!((plan.delayed, plan.copied), (0, 0));
        }

        let changed_first = plan(vec![vector(ADD_V0_V1_V2), vector(FRECPE_V3_V1)]).unwrap();
        assert_eq!((changed_first.delayed, changed_first.copied), (1, 0));
        // The first step also reads the old value.
        let read_first = plan(vec![vector(ADD_V0_V0_V2), vector(FRECPE_V3_V1)]).unwrap();
        assert_eq!((read_first.delayed, read_first.copied), (1, 1));

        // A field of the CPU has no temporary.
        let field = ArmCpuField {
            offset: 32,
            bytes: 16,
        };
        let store_vector = ArmStep::StoreVector { vector: 1, field };
        for store in [store(), store_vector] {
            assert!(plan(vec![store.clone(), vector(FRECPE_V3_V1)]).is_none());
            assert!(plan(vec![vector(FRECPE_V3_V1), store]).is_some());
        }
        let load_vector = ArmStep::LoadVector { vector: 31, field };
        assert!(plan(vec![load_vector, vector(FRECPE_V3_V1)]).is_some());
    }

    #[test]
    fn a_skipped_change_keeps_the_old_value() {
        let skip_one = ArmStep::Instruction {
            word: 0x3500_0040, // cbnz <0>, +2
            general: 1,
        };
        let steps = vec![skip_one.clone(), vector(ADD_V0_V1_V2), vector(FRECPE_V3_V1)];
        let plan = plan(steps).unwrap();
        assert_eq!((plan.delayed, plan.copied), (1, 1));
        assert_eq!(plan.general, 1);

        // The guest would see whether the store is skipped, and the branch has to
        // end in the sequence.
        assert!(self::plan(vec![skip_one.clone(), store(), vector(ADD_V0_V1_V2)]).is_none());
        assert!(self::plan(vec![skip_one]).is_none());
    }

    #[test]
    fn no_element_is_stored_before_all_are_found() {
        let store_element = ArmStep::Instruction {
            word: ST1_V1,
            general: 1 << 5,
        };
        let with_elements = |steps| {
            let mut sequence = sequence(steps);
            sequence.elements = Some(crate::ir::ops::ArmElementAccess {
                bytes: 8,
                stores: true,
            });
            SequencePlan::new(&sequence, false)
        };
        let found = with_elements(vec![
            ArmStep::Locate,
            vector(ADD_V0_V1_V2),
            ArmStep::Locate,
            store_element.clone(),
        ])
        .unwrap();
        assert_eq!(found.lookup, Lookup::None);
        assert_eq!(
            (found.general, found.delayed),
            (1 << ARM_SEQUENCE_ADDRESS, 1)
        );
        assert!(with_elements(vec![ArmStep::Locate, store_element, ArmStep::Locate]).is_none());
        // No other sequence can look up an address.
        assert!(plan(vec![ArmStep::Locate]).is_none());
    }

    #[test]
    fn a_single_access_looks_up_its_own_address() {
        let access = ArmStep::Instruction {
            word: ST1_V1,
            general: 1 << 5,
        };
        let with_access = |steps| {
            let mut sequence = sequence(steps);
            sequence.access = Some(ArmSequenceAccess {
                address: crate::ir::types::Address::Direct(x(5)),
                bytes: 16,
                stores: true,
                tags: false,
            });
            SequencePlan::new(&sequence, false)
        };
        let single = with_access(vec![vector(ADD_V0_V1_V2), access.clone()]).unwrap();
        assert_eq!(single.lookup, Lookup::Within(1));
        // The lookup may fail, so V0 waits for it.
        assert_eq!((single.general, single.delayed), (0, 1));

        let both = with_access(vec![access.clone(), access.clone()]).unwrap();
        assert_eq!(both.lookup, Lookup::First);
        assert_eq!(both.general, 1 << ARM_SEQUENCE_ADDRESS);

        // A general-purpose register is a temporary. An exchange gets the address
        // from its register.
        let general_access = |word, general| ArmStep::Instruction { word, general };
        for (word, lookup) in [
            (0xf900_0040, Lookup::Within(0)), // str x0, [x2]
            (0xc89f_fc40, Lookup::First),     // stlr x0, [x2]
        ] {
            let plan = with_access(vec![general_access(word, 1 | 1 << 5)]).unwrap();
            assert_eq!(plan.lookup, lookup, "{word:#010x}");
            assert!(with_access(vec![general_access(word, 1 << 5)]).is_none());
        }

        // The runtime cannot repeat an instruction that has stored something.
        let step = vector(FRECPE_V3_V1);
        assert!(with_access(vec![access.clone(), step.clone()]).is_none());
        assert!(with_access(vec![step, access]).is_some());
    }
}
