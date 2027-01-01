//! What a native region does with each guest instruction.
//!
//! The region compiler asks the planner for one instruction at a time. The
//! answer depends only on the instruction, its address and CPU state that is
//! part of the region's cache key, so a census of the instruction set can ask
//! the same questions without compiling a region.

use std::sync::OnceLock;

use super::levels::{changes_level, is_breakpoint, level_change};
use super::streaming::{changes_streaming_mode, streaming_code};
use super::sve_vectors::{has_wide_form, wide_operations};
use super::words::{
    converts_scalable_halves, is_branch, is_interpreted_system, is_scalable,
    is_synchronization_barrier, is_unprivileged_pair, leaves_stream, lifted_word, sets_branch_type,
};
use super::*;
use crate::aarch64::execute::math::FPCR_AHP;
use rax_model_arm::common::fp_access::{FpAccessRequirements, is_streaming_instruction};
use rax_smir::ir::ops::{ArmRuntimeOp, OpKind, SmirOp};
use rax_smir::ir::types::{Address, ArchReg, ArmReg, OpId, OpWidth, SourceArch, SrcOperand, VReg};
use rax_smir::lift::arm::aarch64::Aarch64Lifter;
use rax_smir::lift::{ControlFlow, LiftContext, SmirLifter};

/// Who executes an instruction of a region.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Execution {
    /// Native code, which may call a helper for the operation.
    Native,
    /// The interpreter, called from native code. The region continues after it.
    Callout,
    /// The interpreter, after the region ended at the instruction.
    Exit,
}

/// One guest instruction of a region.
#[derive(Clone, Debug)]
pub(super) struct PlannedInstruction {
    pub(super) raw: u32,
    /// Empty unless the instruction executes natively.
    pub(super) ops: Vec<SmirOp>,
    pub(super) flow: ControlFlow,
    pub(super) execution: Execution,
    pub(super) guard: Option<Guard>,
    /// The PSTATE.BTYPE that the instruction leaves in the CPU.
    pub(super) branch_type: u8,
}

/// A condition under which native code has to leave the instruction to the CPU.
#[derive(Clone, Debug)]
pub(super) struct Guard {
    /// Computes `refused` without side effects.
    pub(super) ops: Vec<SmirOp>,
    /// Not zero if native code must not execute the instruction.
    pub(super) refused: VReg,
    /// What it does then. It leaves before the instruction if there is nothing here.
    pub(super) otherwise: Option<Branch>,
}

/// Operations that execute an instruction and branch to the address in `target`.
#[derive(Clone, Debug)]
pub(super) struct Branch {
    pub(super) ops: Vec<SmirOp>,
    pub(super) target: VReg,
}

impl Guard {
    /// The guard of the instruction at `pc` with the operations and the result of
    /// `condition`.
    fn new(pc: u64, condition: (Vec<OpKind>, VReg)) -> Self {
        let (kinds, refused) = condition;
        let ops = kinds
            .into_iter()
            .map(|kind| SmirOp::new(OpId(0), pc, kind))
            .collect();
        Self {
            ops,
            refused,
            otherwise: None,
        }
    }
}

impl PlannedInstruction {
    /// An instruction that the interpreter executes as `execution` says.
    fn interpreted(raw: u32, execution: Execution) -> Self {
        Self {
            raw,
            ops: Vec::new(),
            flow: ControlFlow::NextInsn,
            execution,
            guard: None,
            branch_type: 0,
        }
    }

    /// Whether native code has the interpreter of a CPU with `features` execute
    /// the instruction every time. The interpreter computes an authentication code
    /// only if the table of results has none.
    #[cfg(test)]
    pub(super) fn calls_interpreter(&self, features: ArmFeatures) -> bool {
        use super::float_functions::is_float_function;
        use super::helper::uses_general_registers;
        use super::streaming::is_streaming_function;
        use super::system::is_event_hint;
        use super::vector_functions::is_vector_function;
        use rax_smir::abi::aarch64::pauth_results::A64PauthLookup;

        self.ops.iter().any(|op| match op.kind {
            OpKind::ArmRuntime(ArmRuntimeOp::Execute { raw, .. }) => {
                A64PauthLookup::of(raw).is_none()
                    && !is_vector_function(raw, features)
                    && !is_float_function(raw, features)
                    && !is_streaming_function(raw)
                    && !is_event_hint(raw)
                    && !changes_level(raw)
                    && !uses_general_registers(raw)
            }
            _ => false,
        })
    }

    /// Whether native code calls a helper whenever it executes the instruction.
    #[cfg(all(test, target_arch = "aarch64"))]
    pub(super) fn calls_helper(&self) -> bool {
        use rax_smir::abi::aarch64::pauth_results::A64PauthLookup;

        self.ops.iter().any(|op| match op.kind {
            // Atomic operations are inline as `ArmHostAccess` only.
            OpKind::AtomicLoad { .. }
            | OpKind::AtomicStore { .. }
            | OpKind::AtomicRmw { .. }
            | OpKind::Cas { .. }
            | OpKind::CasPair { .. }
            | OpKind::LoadExclusive { .. }
            | OpKind::StoreExclusive { .. } => true,
            OpKind::ArmRuntime(ArmRuntimeOp::Execute { raw, .. }) => {
                A64PauthLookup::of(raw).is_none()
            }
            _ => false,
        })
    }

    /// Whether native code calls a helper whenever it executes the instruction.
    /// That depends on the operands and on the extensions of the host, so the
    /// lowerer has to compile the operations.
    #[cfg(all(test, target_arch = "x86_64"))]
    pub(super) fn calls_helper(&self) -> bool {
        use rax_smir::ir::types::{BlockId, FunctionId};
        use rax_smir::ir::{SmirBlock, SmirFunction, Terminator};
        use rax_smir::lower::SmirLowerer;
        use rax_smir::lower::cross::arm::aarch64::x86_64::Aarch64X86_64Lowerer;

        let Some(first) = self.ops.first() else {
            return false;
        };
        let pc = first.guest_pc;
        let entry = BlockId(0);
        let mut block = SmirBlock::new(entry, pc);
        block.ops = self.ops.clone();
        block.terminator = Terminator::Return { values: Vec::new() };
        let mut function = SmirFunction::new(FunctionId(0), entry, pc);
        function.add_block(block);
        let mut lowerer = Aarch64X86_64Lowerer::new();
        lowerer.set_fast_tlb(true);
        lowerer.set_atomic_helpers(true);
        lowerer.set_atomic_pair_helpers(true);
        // Regions are compiled for the value that FPCR has.
        lowerer.set_fpcr(0);
        lowerer.lower_function(&function).unwrap();
        lowerer.hot_helper_calls() != 0
    }

    /// Whether native code writes a field of the CPU for the instruction, other
    /// than those that `RAX_JIT_VERIFY` compares: PSTATE.BTYPE and registers that
    /// the register file has as well.
    pub(super) fn writes_cpu(&self) -> bool {
        let compared = [
            super::system::aarch32_flags_field(),
            super::system::branch_type_field(),
        ];
        let guard = self.guard.as_ref();
        let otherwise = guard.and_then(|guard| guard.otherwise.as_ref());
        let otherwise = otherwise.into_iter().flat_map(|branch| &branch.ops);
        self.ops.iter().chain(otherwise).any(|op| match &op.kind {
            // The interpreter changes the predicates of an SVE instruction, and
            // the upper halves of wide vectors.
            OpKind::ArmRuntime(ArmRuntimeOp::Execute { raw, .. }) => {
                super::streaming::is_streaming_function(*raw) || is_scalable(*raw)
            }
            OpKind::ArmRuntime(ArmRuntimeOp::Store { field, .. }) => !compared.contains(field),
            OpKind::ArmRuntime(ArmRuntimeOp::Sequence(sequence)) => sequence.writes_fields(),
            _ => false,
        })
    }
}

/// Plans the instructions of one region of `cpu`.
pub(super) struct Planner<'a> {
    cpu: &'a AArch64Cpu,
    lifter: Aarch64Lifter,
    context: LiftContext,
    /// Whether `BR` and `BLR` set PSTATE.BTYPE.
    branch_types: bool,
    /// Whether accesses through SP check its alignment.
    sp_checked: bool,
    allow_memory: bool,
    /// The registers for floating point and vectors that instructions may access.
    mode: JitModeTag,
}

impl<'a> Planner<'a> {
    pub(super) fn new(cpu: &'a AArch64Cpu) -> Self {
        let mut lifter = Aarch64Lifter::new();
        lifter.set_memory_tagging(cpu.config.features.has_mte());
        lifter.set_alternate_fp(cpu.has_alternate_fp());
        Self {
            cpu,
            lifter,
            context: LiftContext::new(SourceArch::Aarch64),
            branch_types: cpu.config.features.contains(ArmFeatures::BTI),
            sp_checked: cpu.sp_alignment_enabled(),
            allow_memory: cpu.jit_regions_access_memory(),
            mode: cpu.jit_mode_tag(),
        }
    }

    /// Whether native code may access guest memory.
    pub(super) fn allows_memory(&self) -> bool {
        self.allow_memory
    }

    /// Whether the memory has allocation tags.
    pub(super) fn memory_has_tags(&self) -> bool {
        self.cpu.memory.has_allocation_tags()
    }

    /// Whether accesses through SP check its alignment.
    pub(super) fn checks_sp(&self) -> bool {
        self.sp_checked
    }

    /// Whether native code leaves a PSTATE.BTYPE in the CPU that is not 0.
    pub(super) fn sets_branch_types(&self) -> bool {
        self.branch_types
    }

    /// A new temporary of the region.
    pub(super) fn temporary(&mut self) -> VReg {
        self.context.alloc_vreg()
    }

    /// Decide how the region executes the instruction `raw` at `pc`.
    pub(super) fn plan(&mut self, pc: u64, raw: u32) -> PlannedInstruction {
        // Hints without effect on this CPU, such as the `PACIASP` that most
        // kernel functions start with, are lifted as `NOP`.
        let features = self.cpu.config.features;
        if let Some(planned) = self.plan_level_change(pc, raw) {
            return planned;
        }
        let word = lifted_word(raw, features);
        let is_wide = self.cpu.sve_vl != 128;
        let is_undefined = is_streaming_instruction(raw)
            && (is_wide || !features.contains(ArmFeatures::SME))
            || is_wide && is_scalable(raw) && !has_wide_form(raw, features);
        let mut fp_access = FpAccessRequirements::default();
        fp_access.observe(raw);
        if leaves_stream(word)
            || is_undefined
            || !self.mode.permits(fp_access)
            || self.cpu.forbids_while_streaming(raw)
            || self.cpu.check_instruction_entry(raw).is_err()
        {
            return PlannedInstruction::interpreted(raw, Execution::Exit);
        }
        let interpreted = PlannedInstruction::interpreted(
            raw,
            if jit_strict_host() || is_branch(raw) {
                Execution::Exit
            } else {
                Execution::Callout
            },
        );
        self.plan_native(pc, raw, word).unwrap_or(interpreted)
    }

    /// Native code for the instruction `raw` at `pc` if it changes the exception
    /// level. The CPU executes it for the region, unless there is host code for it and
    /// its [`Guard`] permits that.
    fn plan_level_change(&mut self, pc: u64, raw: u32) -> Option<PlannedInstruction> {
        let is_native = changes_level(raw)
            && self.cpu.jit.takes_exceptions
            && self.cpu.check_instruction_entry(raw).is_ok();
        if !is_native {
            return None;
        }
        let target = self.context.alloc_vreg();
        let execute = ArmRuntimeOp::Execute {
            raw,
            target: Some(target),
        };
        let helped = Branch {
            ops: vec![SmirOp::new(OpId(0), pc, OpKind::ArmRuntime(execute))],
            target,
        };
        let change = level_change(self.cpu, pc, raw, || self.context.alloc_vreg());
        let (Branch { ops, target }, guard) = match change {
            Some(change) => {
                let operations = change.operations.into_iter();
                let ops = operations
                    .map(|kind| SmirOp::new(OpId(0), pc, kind))
                    .collect();
                let mut guard = Guard::new(pc, change.guard);
                guard.otherwise = Some(helped);
                let target = change.target;
                (Branch { ops, target }, Some(guard))
            }
            None => (helped, None),
        };
        Some(PlannedInstruction {
            raw,
            ops,
            flow: ControlFlow::IndirectBranch { target },
            execution: Execution::Native,
            guard,
            branch_type: 0,
        })
    }

    /// Native code for `raw`. `word` is the word to lift in its place.
    fn plan_native(&mut self, pc: u64, raw: u32, word: u32) -> Option<PlannedInstruction> {
        if self.cpu.follows_half_controls(raw) {
            return self.plan_execution(pc, raw);
        }
        let mut planned = self.plan_operations(pc, raw, word)?;
        let is_exact = !self.cpu.follows_alternate_controls(raw)
            || self.cpu.has_exact_alternates(raw, &planned.ops);
        if is_exact {
            Some(planned)
        } else if let Some(operation) = self.cpu.with_hidden_controls(raw, &planned.ops) {
            planned.ops = vec![operation];
            Some(planned)
        } else {
            self.plan_execution(pc, raw)
        }
    }

    /// [`Self::plan_native`], without a regard to FIZ, AH and NEP in FPCR where
    /// the operations of `raw` do not follow them.
    fn plan_operations(&mut self, pc: u64, raw: u32, word: u32) -> Option<PlannedInstruction> {
        use super::host::{general_access, host_instruction, signed_ordered_load};
        use super::ordered::ordered_transfer;
        use super::pairs::compare_and_swap_pair;
        use super::pauth_results::authenticated_load;
        use super::sve::{Equivalent, equivalent};
        use super::sve_predicates::predicate_operations;
        use super::sve_vectors::{hash_operation, vector_operation};
        use super::system::{
            aarch32_flag_operations, has_usual_blocks, system_operations, unmasked_interrupts,
            zero_block,
        };
        use super::tags::{is_tag_block, tag_operations, zeroed_tag_block};
        use super::words::{
            is_ordinary_unprivileged_access, traps_floating_point, without_unused_registers,
        };

        let native = |kinds: Vec<OpKind>| PlannedInstruction {
            raw,
            ops: kinds
                .into_iter()
                .map(|kind| SmirOp::new(OpId(0), pc, kind))
                .collect(),
            flow: ControlFlow::NextInsn,
            execution: Execution::Native,
            guard: None,
            branch_type: 0,
        };
        // The other CPUs of a cluster have to complete its TLBI and IC operations.
        if self.cpu.is_smp() && is_synchronization_barrier(raw) {
            return self.plan_execution(pc, raw);
        }
        // Native code follows FPCR.AHP. On AArch64, it looks at it itself.
        let has_other_halves = cfg!(target_arch = "x86_64") && self.cpu.fpcr & FPCR_AHP != 0;
        if has_other_halves && converts_scalable_halves(raw) {
            return self.plan_execution(pc, raw);
        }
        let accesses = |kind: &OpKind| kind.reads_memory() || kind.writes_memory();
        if self.cpu.sve_vl != 128 && is_scalable(raw) {
            let features = self.cpu.config.features;
            let kinds = wide_operations(raw, features, || self.context.alloc_vreg())
                .filter(|kinds| self.allow_memory || !kinds.iter().any(accesses));
            return kinds.map(native).or_else(|| self.plan_execution(pc, raw));
        }
        if is_streaming_instruction(raw) {
            return self.plan_streaming(pc, raw);
        }
        // On x86-64, code is for one value of FPCR, so only the CPU changes it.
        let system = is_interpreted_system(word)
            || traps_floating_point(raw)
                && (cfg!(target_arch = "x86_64") || self.cpu.fp_trapping_profile());
        if system {
            // A field access of the CPU is no memory access, but the
            // maintenance by address is one.
            let operations = system_operations(self.cpu, raw, || self.context.alloc_vreg())
                .filter(|kinds| self.allow_memory || !kinds.iter().any(OpKind::reads_memory));
            let Some(kinds) = operations.filter(|_| is_interpreted_system(word)) else {
                return self.plan_execution(pc, raw);
            };
            let guard = unmasked_interrupts(raw, || self.context.alloc_vreg());
            let mut planned = native(kinds);
            planned.guard = guard.map(|guard| Guard::new(pc, guard));
            return Some(planned);
        }
        if self.cpu.moves_alternate_controls(raw) {
            return self.plan_execution(pc, raw);
        }
        if self.branch_types && sets_branch_type(raw) {
            return self.plan_typed_branch(pc, raw);
        }
        // An AArch64 host executes the instruction itself. On x86-64, the SMIR of
        // an instruction has the better code, except for scalar arithmetic with
        // half precision. But it does not follow FIZ, AH and NEP.
        let encoded =
            |word| host_instruction(word).map(|operation| native(vec![OpKind::ArmHost(operation)]));
        let is_scalar_half = raw & 0x7ec0_0000 == 0x1ec0_0000;
        let keeps_encoding =
            cfg!(target_arch = "aarch64") || self.cpu.follows_alternate_controls(raw);
        if let Some(kind) = self.cpu.short_estimate(raw, raw) {
            return Some(native(vec![kind]));
        }
        if (keeps_encoding || is_scalar_half)
            && let Some(planned) = encoded(raw)
        {
            return Some(planned);
        }
        match equivalent(raw, self.cpu.config.features) {
            Some(Equivalent::Vector(word)) => {
                if let Some(kind) = self.cpu.short_estimate(raw, word) {
                    return Some(native(vec![kind]));
                }
                let lifted = if keeps_encoding {
                    None
                } else {
                    self.plan_lifted(pc, raw, word)
                };
                return lifted
                    .or_else(|| encoded(word))
                    .or_else(|| Some(native(vec![hash_operation(word)?])))
                    .or_else(|| self.plan_execution(pc, raw));
            }
            Some(Equivalent::Operation(kind)) => {
                return if self.allow_memory || !matches!(kind, OpKind::ArmHostAccess(_)) {
                    Some(native(vec![kind]))
                } else {
                    self.plan_execution(pc, raw)
                };
            }
            None => {}
        }
        let features = self.cpu.config.features;
        let has_tags = self.memory_has_tags();
        if is_tag_block(raw) && self.cpu.current_el == 0 {
            return self.plan_execution(pc, raw);
        }
        if let Some(register) = zeroed_tag_block(raw) {
            if !has_tags {
                return zero_block(self.cpu, Address::Direct(register))
                    .filter(|_| self.allow_memory)
                    .map(native)
                    .or_else(|| self.plan_execution(pc, raw));
            }
            if !has_usual_blocks(self.cpu) {
                return self.plan_execution(pc, raw);
            }
        }
        let has_mte = features.has_mte();
        let operations = tag_operations(raw, has_mte, has_tags, || self.context.alloc_vreg())
            .or_else(|| predicate_operations(raw, features, || self.context.alloc_vreg()))
            .or_else(|| {
                let has_codes = features.contains(ArmFeatures::PACA);
                has_codes.then(|| authenticated_load(raw, || self.context.alloc_vreg()))?
            })
            .or_else(|| {
                let alternates = self.cpu.native_alternates();
                Some(vec![vector_operation(raw, features, alternates)?])
            })
            .or_else(|| {
                let has_transfers = features.contains(ArmFeatures::RCPC3);
                has_transfers
                    .then(|| ordered_transfer(raw, features, || self.context.alloc_vreg()))?
            })
            .or_else(|| signed_ordered_load(raw));
        if let Some(kinds) = operations {
            return if self.allow_memory || !kinds.iter().any(accesses) {
                Some(native(kinds))
            } else {
                self.plan_execution(pc, raw)
            };
        }
        let is_unprivileged_pair = is_unprivileged_pair(raw);
        let has_access = !is_unprivileged_pair || features.contains(ArmFeatures::RCPC3);
        if self.allow_memory
            && has_access
            && let Some(mut access) = general_access(without_unused_registers(raw))
        {
            let is_ordinary =
                access.unprivileged && is_ordinary_unprivileged_access(self.cpu.current_el);
            access.unprivileged &= !is_ordinary;
            // LDTR and STTR have SMIR as well, which is better for an ordinary access.
            if is_unprivileged_pair || !is_ordinary {
                return Some(native(vec![OpKind::ArmHostAccess(access)]));
            }
        }
        if self.allow_memory
            && let Some(kinds) = compare_and_swap_pair(raw, || self.context.alloc_vreg())
        {
            return Some(native(kinds));
        }
        if !is_unprivileged_pair
            && let Some(mut planned) = self
                .plan_lifted(pc, raw, word)
                .or_else(|| self.plan_host_access(pc, raw))
        {
            let flags = aarch32_flag_operations(raw, || self.context.alloc_vreg());
            planned
                .ops
                .extend(flags.into_iter().map(|kind| SmirOp::new(OpId(0), pc, kind)));
            return Some(planned);
        }
        encoded(raw)
            .or_else(|| Some(native(vec![hash_operation(raw)?])))
            .or_else(|| self.plan_execution(pc, raw))
    }

    /// Native code that lets the CPU execute `raw`, if [`ArmRuntimeOp`]
    /// represents it.
    fn plan_execution(&mut self, pc: u64, raw: u32) -> Option<PlannedInstruction> {
        let is_branch = is_branch(raw);
        let branch_type = if is_branch && self.branch_types {
            self.branch_type(pc, raw)?
        } else {
            0
        };
        // The next instruction belongs to another region if the mode changes.
        let ends_region = is_branch || changes_streaming_mode(raw, self.cpu.is_streaming());
        let target = ends_region.then(|| self.context.alloc_vreg());
        let operation = ArmRuntimeOp::Execute { raw, target };
        let valid = operation.valid();
        let kind = OpKind::ArmRuntime(operation);
        let native = valid && (self.allow_memory || !kind.reads_memory());
        let mut kinds = vec![kind];
        if branch_type != 0 {
            // Native code that finds the authenticated address does not call the
            // CPU, which otherwise records the type itself.
            kinds.push(self.store_branch_type(branch_type));
        }
        native.then(|| PlannedInstruction {
            raw,
            ops: kinds
                .into_iter()
                .map(|kind| SmirOp::new(OpId(0), pc, kind))
                .collect(),
            flow: target.map_or(ControlFlow::NextInsn, |target| {
                ControlFlow::IndirectBranch { target }
            }),
            execution: Execution::Native,
            guard: None,
            branch_type,
        })
    }

    /// Native code for the instruction `raw` of SME.
    fn plan_streaming(&mut self, pc: u64, raw: u32) -> Option<PlannedInstruction> {
        let code = streaming_code(self.cpu, raw, || self.context.alloc_vreg());
        let Some(code) = code else {
            return self.plan_execution(pc, raw);
        };
        let mut guard = code.guard.map(|condition| Guard::new(pc, condition));
        let mut kinds = code.operations;
        // The next instruction belongs to another region if the mode changes.
        let ends_region = changes_streaming_mode(raw, self.cpu.is_streaming());
        let mut flow = ControlFlow::NextInsn;
        if ends_region {
            let target = self.context.alloc_vreg();
            kinds.push(OpKind::Mov {
                dst: target,
                src: SrcOperand::Imm(pc.wrapping_add(4) as i64),
                width: OpWidth::W64,
            });
            flow = ControlFlow::IndirectBranch { target };
        }
        if let (true, Some(guard)) = (code.has_function, &mut guard) {
            let target = self.context.alloc_vreg();
            let execute = ArmRuntimeOp::Execute {
                raw,
                target: Some(target),
            };
            guard.otherwise = Some(Branch {
                ops: vec![SmirOp::new(OpId(0), pc, OpKind::ArmRuntime(execute))],
                target,
            });
        }
        let ops = kinds
            .into_iter()
            .map(|kind| SmirOp::new(OpId(0), pc, kind))
            .collect();
        Some(PlannedInstruction {
            raw,
            ops,
            flow,
            execution: Execution::Native,
            guard,
            branch_type: 0,
        })
    }

    /// Native code for `BR` or `BLR` that records the branch type, which is
    /// compared with the instruction at the target.
    fn plan_typed_branch(&mut self, pc: u64, raw: u32) -> Option<PlannedInstruction> {
        let mut planned = self.plan_lifted(pc, raw, raw)?;
        planned.branch_type = self.branch_type(pc, raw)?;
        let kind = self.store_branch_type(planned.branch_type);
        planned.ops.push(SmirOp::new(OpId(0), pc, kind));
        Some(planned)
    }

    /// Whether a branch that sets PSTATE.BTYPE to `branch_type` may lead to
    /// `target` inside the region, which clears the type. If not, the CPU takes the
    /// Branch Target Exception or executes an instruction that needs the type.
    pub(super) fn may_land(&self, target: u64, branch_type: u8) -> bool {
        const BRANCH_TYPE: u64 = 0b11 << 10;
        if branch_type == 0 {
            return true;
        }
        let Some((_, guarded)) = self.cpu.jit_code_page(target & !0xfff) else {
            return false;
        };
        let Some(word) = self.cpu.jit_peek_word(target) else {
            return false;
        };
        let pstate = self.cpu.pstate_bits() & !BRANCH_TYPE | u64::from(branch_type) << 10;
        let environment = self.cpu.pauth_environment();
        !is_breakpoint(word)
            && (!guarded || environment.check_entry(word, pstate, Some(true)).is_ok())
    }

    pub(super) fn store_branch_type(&self, branch_type: u8) -> OpKind {
        OpKind::ArmRuntime(ArmRuntimeOp::Store {
            src: VReg::Imm(i64::from(branch_type)),
            field: super::system::branch_type_field(),
        })
    }

    /// The PSTATE.BTYPE that the branch to a register `raw` at `pc` sets, with
    /// or without authentication.
    fn branch_type(&self, pc: u64, raw: u32) -> Option<u8> {
        // The bits 21 and 22 are 0 for BR, 1 for BLR and 2 for RET.
        let operation = raw >> 21 & 3;
        if operation != 0 {
            return Some(if operation == 1 { 0b10 } else { 0 });
        }
        let (_, guarded) = self.cpu.jit_code_page(pc & !0xfff)?;
        let through_x16_or_x17 = matches!(raw >> 5 & 31, 16 | 17);
        Some(if guarded && !through_x16_or_x17 {
            0b11
        } else {
            0b01
        })
    }

    /// Native code for the SMIR of `word`, which stands for `raw`.
    fn plan_lifted(&mut self, pc: u64, raw: u32, word: u32) -> Option<PlannedInstruction> {
        let lifted = self
            .lifter
            .lift_insn(pc, &word.to_le_bytes(), &mut self.context)
            .ok()?;
        let (mut ops, flow) = (lifted.ops, lifted.control_flow);
        // The callbacks for loads and stores do not know that a misaligned access
        // with acquire or release semantics may have to fault.
        let is_ordered = ops.iter().any(|op| {
            matches!(
                op.kind,
                OpKind::AtomicLoad { .. } | OpKind::AtomicStore { .. }
            )
        });
        let native = !is_ordered
            && ensure_fault_precise_ops(&mut ops, &mut self.context)
            && single_insn_host_safe(&ops, &flow, self.allow_memory);
        native.then_some(PlannedInstruction {
            raw,
            ops,
            flow,
            execution: Execution::Native,
            guard: None,
            branch_type: 0,
        })
    }

    /// Native code that runs the vector load or store `raw` in its original
    /// encoding.
    fn plan_host_access(&mut self, pc: u64, raw: u32) -> Option<PlannedInstruction> {
        if !self.allow_memory {
            return None;
        }
        let operations = super::host::host_access(raw, pc, || self.context.alloc_vreg())?;
        Some(PlannedInstruction {
            raw,
            ops: operations
                .into_iter()
                .map(|kind| SmirOp::new(OpId(0), pc, kind))
                .collect(),
            flow: ControlFlow::NextInsn,
            execution: Execution::Native,
            guard: None,
            branch_type: 0,
        })
    }
}

/// Whether `RAX_JIT_STRICT_HOST` is set, which ends regions where they would
/// otherwise call the interpreter.
fn jit_strict_host() -> bool {
    static STRICT: OnceLock<bool> = OnceLock::new();
    *STRICT.get_or_init(|| std::env::var_os("RAX_JIT_STRICT_HOST").is_some())
}

fn op_writes_flags(kind: &OpKind) -> bool {
    match kind {
        OpKind::Add { flags, .. }
        | OpKind::Sub { flags, .. }
        | OpKind::Adc { flags, .. }
        | OpKind::Sbb { flags, .. }
        | OpKind::Neg { flags, .. }
        | OpKind::Inc { flags, .. }
        | OpKind::Dec { flags, .. }
        | OpKind::MulU { flags, .. }
        | OpKind::MulS { flags, .. }
        | OpKind::And { flags, .. }
        | OpKind::Or { flags, .. }
        | OpKind::Xor { flags, .. }
        | OpKind::AndNot { flags, .. }
        | OpKind::Shl { flags, .. }
        | OpKind::Shr { flags, .. }
        | OpKind::Sar { flags, .. }
        | OpKind::Rol { flags, .. }
        | OpKind::Ror { flags, .. } => flags.updates_any(),
        OpKind::Cmp { .. }
        | OpKind::Cmn { .. }
        | OpKind::Test { .. }
        | OpKind::FCmp { .. }
        | OpKind::WriteFlags { .. }
        | OpKind::WriteSysReg { .. }
        | OpKind::SetCF { .. }
        | OpKind::CmcCF => true,
        _ => false,
    }
}

/// Rewrite the pre-index pattern of one instruction, so that no register or
/// flag changes before its last memory access, which may fault. Returns whether
/// the operations are precise in this sense. Others need the interpreter.
fn ensure_fault_precise_ops(ops: &mut Vec<SmirOp>, ctx: &mut LiftContext) -> bool {
    let Some(last_mem) = ops
        .iter()
        .rposition(|op| op.kind.reads_memory() || op.kind.writes_memory())
    else {
        return true;
    };

    let prefix_pure = ops[..last_mem].iter().all(|op| {
        op.kind
            .dests()
            .iter()
            .all(|d| matches!(d, VReg::Virtual(_)))
            && !op_writes_flags(&op.kind)
    });
    if prefix_pure {
        return true;
    }

    // Common ARM64 pre-index pattern:
    //   ops[0]: Add/Sub { dst: base, src1: base, src2: Imm(off), width: W64, flags: None }
    //   ops[1]: Load / Store / LoadPair / StorePair / VLoad / VStore { addr: Direct(base), .. }
    // Rewrite into:
    //   ops[0]: Add/Sub { dst: tmp, src1: base, src2: Imm(off), .. }
    //   ops[1]: memop { addr: Direct(tmp), .. }
    //   ops[2]: Mov { dst: base, src: Reg(tmp), width: W64 }
    // The operations after them, which extend loaded values, stay as they are.
    if last_mem == 1 {
        let pre_base = match &ops[0].kind {
            OpKind::Add {
                dst,
                src1,
                src2: SrcOperand::Imm(_) | SrcOperand::Imm64(_),
                width: OpWidth::W64,
                flags,
            }
            | OpKind::Sub {
                dst,
                src1,
                src2: SrcOperand::Imm(_) | SrcOperand::Imm64(_),
                width: OpWidth::W64,
                flags,
            } if !flags.updates_any()
                && dst == src1
                && matches!(dst, VReg::Arch(ArchReg::Arm(ArmReg::X(_) | ArmReg::Sp))) =>
            {
                *dst
            }
            _ => return false,
        };
        let mem_uses_base_direct = match &ops[1].kind {
            OpKind::Load { dst, addr, .. } => {
                *dst != pre_base && *addr == Address::Direct(pre_base)
            }
            OpKind::LoadPair {
                dst1, dst2, addr, ..
            } => *dst1 != pre_base && *dst2 != pre_base && *addr == Address::Direct(pre_base),
            OpKind::Store { src, addr, .. } => {
                *src != pre_base && *addr == Address::Direct(pre_base)
            }
            OpKind::StorePair {
                src1, src2, addr, ..
            } => *src1 != pre_base && *src2 != pre_base && *addr == Address::Direct(pre_base),
            OpKind::VLoad { addr, .. } | OpKind::VStore { addr, .. } => {
                *addr == Address::Direct(pre_base)
            }
            _ => false,
        };
        if mem_uses_base_direct {
            let tmp = ctx.alloc_vreg();
            let guest_pc = ops[0].guest_pc;
            match &mut ops[0].kind {
                OpKind::Add { dst, .. } | OpKind::Sub { dst, .. } => *dst = tmp,
                _ => unreachable!(),
            }
            match &mut ops[1].kind {
                OpKind::Load { addr, .. }
                | OpKind::LoadPair { addr, .. }
                | OpKind::Store { addr, .. }
                | OpKind::StorePair { addr, .. }
                | OpKind::VLoad { addr, .. }
                | OpKind::VStore { addr, .. } => *addr = Address::Direct(tmp),
                _ => unreachable!(),
            }
            let writeback = OpKind::Mov {
                dst: pre_base,
                src: SrcOperand::Reg(tmp),
                width: OpWidth::W64,
            };
            let id = OpId(ops.len() as u16);
            ops.insert(2, SmirOp::new(id, guest_pc, writeback));
            return true;
        }
    }

    false
}

/// Whether the host lowerer admits the operations and the control flow of one
/// instruction, before a region is built from them.
#[cfg(target_arch = "x86_64")]
fn single_insn_host_safe(ops: &[SmirOp], cf: &ControlFlow, allow_mem: bool) -> bool {
    use rax_smir::runtime::admission::is_aarch64_x86_64_native_safe_instruction;

    let stays_native = !matches!(
        cf,
        ControlFlow::Trap { .. }
            | ControlFlow::CondTrap { .. }
            | ControlFlow::Syscall
            | ControlFlow::IndirectBranchMem { .. }
    );
    stays_native && is_aarch64_x86_64_native_safe_instruction(ops, allow_mem)
}

/// Whether the host lowerer admits the operations and the control flow of one
/// instruction, before a region is built from them.
#[cfg(target_arch = "aarch64")]
fn single_insn_host_safe(ops: &[SmirOp], cf: &ControlFlow, allow_mem: bool) -> bool {
    use rax_smir::ir::Terminator;
    use rax_smir::ir::types::BlockId;
    use rax_smir::runtime::admission::is_aarch64_hybrid_native_safe_instruction;

    let exit_id = BlockId(1);
    let terminator = match cf {
        ControlFlow::NextInsn | ControlFlow::Fallthrough => Terminator::Branch { target: exit_id },
        ControlFlow::Branch { .. } | ControlFlow::DirectBranch(_) => {
            Terminator::Branch { target: exit_id }
        }
        ControlFlow::CondBranch { .. } => Terminator::CondBranch {
            cond: VReg::Imm(1),
            true_target: exit_id,
            false_target: exit_id,
        },
        ControlFlow::CondBranchReg { cond, .. } => Terminator::CondBranch {
            cond: *cond,
            true_target: exit_id,
            false_target: exit_id,
        },
        ControlFlow::Call { target } => Terminator::Call {
            target: target.clone(),
            args: Vec::new(),
            continuation: exit_id,
        },
        ControlFlow::IndirectBranch { target } => Terminator::IndirectBranch {
            target: *target,
            possible_targets: Vec::new(),
        },
        ControlFlow::Return | ControlFlow::ReturnTo(_) => Terminator::IndirectBranch {
            target: VReg::Arch(ArchReg::Arm(ArmReg::X(30))),
            possible_targets: Vec::new(),
        },
        ControlFlow::Trap { .. }
        | ControlFlow::CondTrap { .. }
        | ControlFlow::Syscall
        | ControlFlow::IndirectBranchMem { .. } => {
            return false;
        }
    };
    is_aarch64_hybrid_native_safe_instruction(ops, &terminator, allow_mem)
}
