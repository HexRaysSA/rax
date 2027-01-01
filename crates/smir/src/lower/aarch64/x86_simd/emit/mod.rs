//! Register assignment and code emission for the dataflow graph of one
//! instruction.
//!
//! Emission starts from the results, so it computes only what they need. The
//! order of the parts is fixed: checks that leave the instruction, loads, checks
//! that select the helper, stores, and last the writes to guest registers. Until
//! the last part that can leave the instruction, every result is in a scratch
//! register. After it, a node can compute its value directly in the guest
//! register that receives it, if nothing needs the old value any more.
//!
//! Fields of the extension state and constants can still be in a register from
//! an earlier instruction, see [`kept`](super::kept). A register with such a
//! value is free, but the pool gives it away last.

mod float;

use crate::abi::aarch64::x86_guest::X86A64ExtState;
use crate::ir::types::{ArmReg, OpWidth};
use crate::lower::LowerError;

use super::super::{A64_STATE_REG, Aarch64Lowerer};
use super::encoding::{BIF, BIT, BSL, TBL1};
use super::graph::{File, FpEnv, Graph, Id, Node, Op};
use super::kept::{KeptValue, KeptValues};
use super::memory::{Data, Miss, Place};
use super::x87::X87Insn;
use super::{SCALAR_HOMES, TMP, ZeroParts};
use float::ActiveEnv;

/// Destination of a result.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum Home {
    /// V0..V15.
    Xmm(u8),
    /// An X register that holds guest state.
    Gpr(u8),
    /// Field of the extension state, from a V register.
    ExtVector {
        offset: u16,
        bytes: u8,
    },
    /// Field of the extension state, from an X register.
    ExtWord {
        offset: u16,
        bytes: u8,
    },
    Nzcv,
    /// NZCV of the comparison of an X register with zero: Z is set for zero, N
    /// is the top bit of the register, C is set and V is clear.
    ZeroTest,
    /// NZCV of the comparison of zero with an X register: C is set for zero.
    CarryTest,
    /// The flags in `mask` (N, Z, C and V from bit 3 to bit 0), from the X
    /// register after a rotation to the right. Needs FEAT_FlagM.
    FlagBits {
        rotation: u8,
        mask: u8,
    },
    Fpcr,
    Fpsr,
}

/// Bit of an X register.
pub(super) type ConditionBit = (Id, u8);

/// A guest memory operand that is read completely.
#[derive(Clone, Copy, Debug)]
pub(super) struct LoadAccess {
    pub(super) address: Id,
    pub(super) bytes: u32,
    pub(super) miss: Miss,
    /// Without the bit, the access does not happen and the result is zero.
    pub(super) condition: Option<ConditionBit>,
}

/// A guest memory operand that is written.
#[derive(Clone, Debug)]
pub(super) struct StoreAccess {
    pub(super) address: Id,
    pub(super) bytes: u32,
    /// Only for stores without a mask.
    pub(super) miss: Miss,
    pub(super) data: Vec<Id>,
    /// Write only the lanes of this size whose bit in the scalar is set.
    pub(super) mask: Option<(Id, u32)>,
}

/// One element of a scatter.
#[derive(Clone, Copy, Debug)]
pub(super) struct ScatterStore {
    pub(super) address: Id,
    /// V register with the element in lane `lane`.
    pub(super) data: Id,
    pub(super) lane: u32,
    pub(super) bytes: u32,
    /// Without the bit, the access does not happen.
    pub(super) condition: Option<ConditionBit>,
}

/// What happens if the value of a check is not zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Failure {
    /// Leave the instruction.
    Exit,
    /// Run the instruction in the helper.
    Helper,
}

/// Flags of a scalar floating-point comparison.
#[derive(Clone, Copy, Debug)]
pub(super) struct FpFlags {
    pub(super) word: u32,
    pub(super) env: FpEnv,
    pub(super) left: Id,
    pub(super) right: Id,
    /// Later code reads PF or AF.
    pub(super) needs_pf: bool,
    pub(super) needs_af: bool,
}

/// Everything that one instruction does.
#[derive(Default)]
pub(super) struct Program {
    pub(super) graph: Graph,
    /// Checks before the loads.
    pub(super) guards: Vec<(Id, Failure)>,
    pub(super) loads: Vec<LoadAccess>,
    /// Checks of loaded values. They do not depend on floating-point results.
    pub(super) checks: Vec<(Id, Failure)>,
    /// Checks of floating-point results. If one is not zero, the instruction
    /// runs in the helper with the FPSR from before the instruction.
    pub(super) result_checks: Vec<Id>,
    pub(super) stores: Vec<StoreAccess>,
    /// Elements that are stored in this order after all their addresses have
    /// been checked.
    pub(super) scatter: Vec<ScatterStore>,
    pub(super) outputs: Vec<(Home, Id)>,
    /// What is zero in front of the instruction and, when it is complete, after
    /// it.
    pub(super) zero: ZeroParts,
    pub(super) fp_flags: Option<FpFlags>,
    /// An x87 data instruction, whose routines need all scratch registers.
    pub(super) x87: Option<X87Insn>,
}

impl Program {
    /// Whether the instruction does nothing besides an x87 data operation and
    /// checks that precede it.
    pub(super) fn has_only_x87(&self) -> bool {
        self.loads.is_empty()
            && self.checks.is_empty()
            && self.result_checks.is_empty()
            && self.stores.is_empty()
            && self.scatter.is_empty()
            && self.outputs.is_empty()
            && self.fp_flags.is_none()
    }
}

/// First scratch V register.
const FIRST_V: u8 = 16;

struct Emitter<'a> {
    lowerer: &'a mut Aarch64Lowerer,
    graph: &'a Graph,
    /// Remaining uses of each node.
    uses: Vec<u32>,
    registers: Vec<Option<u8>>,
    /// The register of the node belongs to the pool.
    owned: Vec<bool>,
    /// Guest register that receives the value of the node.
    targets: Vec<Option<u8>>,
    /// Node of the initial value of each guest register.
    initial_v: [Option<Id>; 16],
    initial_x: [Option<Id>; 32],
    free_v: u32,
    free_x: u32,
    /// Instructions under construction that use the register of the node.
    pins: Vec<u32>,
    /// Copies of values in [`X86A64ExtState::scratch`] and, from slot 16 on, in
    /// [`X86A64ExtState::more_scratch`].
    slots: Vec<Option<u8>>,
    free_slots: u32,
    /// Order in which the nodes got their registers.
    ages: Vec<u32>,
    clock: u32,
    /// The extension state still has all initial values.
    is_ext_initial: bool,
    /// Register with the address of the extension state. Only `STP` needs it.
    ext: Option<u8>,
    /// Number of `STP` instructions that the outputs allow.
    pairs: usize,
    /// Parts that can still leave the instruction.
    pending_exits: usize,
    env: Option<ActiveEnv>,
    /// Nodes that no result needs, but whose exceptions belong to the guest.
    effects: Vec<Id>,
}

/// Whether the node changes the status flags of the guest.
fn raises_exceptions(node: &Node) -> bool {
    matches!(node.op, Op::FpInsn { env, .. } if !env.quiet)
}

/// The value of the node if later instructions can use it again.
fn kept_value(node: &Node) -> Option<KeptValue> {
    match node.op {
        Op::ExtVector { offset, bytes } => KeptValue::field(offset, bytes),
        Op::Const(bytes) => Some(KeptValue::Const(bytes)),
        _ => None,
    }
}

fn exhausted() -> LowerError {
    LowerError::UnsupportedOp {
        op: "x86 vector instruction that needs more scratch registers".to_string(),
    }
}

impl Aarch64Lowerer {
    /// Emit the code of one instruction.
    pub(super) fn emit_x86_program(&mut self, program: &Program) -> Result<(), LowerError> {
        let raises = program.graph.nodes.iter().any(raises_exceptions);
        if raises && !program.scatter.is_empty() {
            return Err(LowerError::UnsupportedOp {
                op: "x86 scatter of floating-point results".to_string(),
            });
        }
        let count = program.graph.nodes.len();
        let mut emitter = Emitter {
            lowerer: self,
            graph: &program.graph,
            uses: vec![0; count],
            registers: vec![None; count],
            owned: vec![false; count],
            targets: vec![None; count],
            initial_v: [None; 16],
            initial_x: [None; 32],
            free_v: 0xffff << FIRST_V,
            free_x: SCALAR_HOMES.iter().fold(0, |mask, n| mask | (1 << n)),
            pins: vec![0; count],
            slots: vec![None; count],
            free_slots: u32::MAX,
            ages: vec![0; count],
            clock: 0,
            is_ext_initial: true,
            ext: None,
            pairs: count_pairs(&program.outputs),
            pending_exits: program.guards.len()
                + program.loads.len()
                + program.checks.len()
                + program.result_checks.len()
                + program.stores.len()
                + program.scatter.len(),
            env: None,
            effects: Vec::new(),
        };
        emitter.count_program(program);
        // Protect the kept values that the instruction uses.
        for index in 0..count {
            if emitter.uses[index] != 0 {
                emitter.adopt(index as Id);
            }
        }
        emitter.run(program)
    }
}

impl Emitter<'_> {
    fn count_program(&mut self, program: &Program) {
        for (index, node) in self.graph.nodes.iter().enumerate() {
            match node.op {
                Op::Xmm(n) => self.initial_v[usize::from(n)] = Some(index as Id),
                Op::Gpr(n) => self.initial_x[usize::from(n)] = Some(index as Id),
                _ => {}
            }
        }
        for (id, _) in program.guards.iter().chain(&program.checks) {
            self.count(*id);
        }
        for load in &program.loads {
            self.count(load.address);
            if let Some((condition, _)) = load.condition {
                self.count(condition);
            }
        }
        for store in &program.scatter {
            self.count(store.address);
            self.count(store.data);
            if let Some((condition, _)) = store.condition {
                self.count(condition);
            }
        }
        for store in &program.stores {
            self.count(store.address);
            for id in &store.data {
                self.count(*id);
            }
            if let Some((mask, _)) = store.mask {
                self.count(mask);
            }
        }
        for id in &program.result_checks {
            self.count(*id);
        }
        for (home, id) in &program.outputs {
            self.count(*id);
            if let Home::Xmm(n) | Home::Gpr(n) = home {
                self.targets[*id as usize].get_or_insert(*n);
            }
        }
        if let Some(flags) = &program.fp_flags {
            self.count(flags.left);
            self.count(flags.right);
        }
        if let Some(operand) = program.x87.and_then(|insn| insn.operand) {
            self.count(operand);
        }
        for (index, node) in self.graph.nodes.iter().enumerate().rev() {
            let is_replaced = node.merge.is_some_and(|merge| merge.is_replaced);
            if raises_exceptions(node) && !is_replaced && self.uses[index] == 0 {
                self.count(index as Id);
                self.effects.push(index as Id);
            }
        }
        self.propagate_targets();
    }

    /// Count one use of `id` and, if it is the first, of its operands.
    fn count(&mut self, id: Id) {
        let mut pending = vec![id];
        while let Some(id) = pending.pop() {
            self.uses[id as usize] += 1;
            if self.uses[id as usize] == 1 {
                pending.extend(&self.graph.node(id).args);
            }
        }
    }

    /// An instruction that modifies its first operand saves a move if that
    /// operand is already in the target register.
    fn propagate_targets(&mut self) {
        for index in (0..self.graph.nodes.len()).rev() {
            let node = &self.graph.nodes[index];
            let Some(target) = self.targets[index] else {
                continue;
            };
            let first = match node.op {
                Op::Insn { tied: true, .. } | Op::FpInsn { tied: true, .. } => node.args[0],
                Op::Select => node.args[2],
                _ => continue,
            };
            if self.uses[first as usize] == 1 && self.graph.node(first).file == node.file {
                self.targets[first as usize].get_or_insert(target);
            }
        }
    }

    fn run(&mut self, program: &Program) -> Result<(), LowerError> {
        for (id, failure) in &program.guards {
            self.check(*id, *failure)?;
        }
        if let Some(insn) = &program.x87 {
            // The guards do not share a node with the operand, so their
            // registers are free again.
            let operand = insn.operand.map(|id| self.value(id)).transpose()?;
            for register in FIRST_V..32 {
                self.lowerer.x86_simd.insn.write_vector(register);
            }
            return self.lowerer.emit_x87_insn(insn, operand);
        }
        for (index, load) in program.loads.iter().enumerate() {
            self.load(index as u8, load)?;
        }
        for (id, failure) in &program.checks {
            self.check(*id, *failure)?;
        }
        if program.graph.nodes.iter().any(raises_exceptions) {
            // A store that faults must not change the status flags.
            for store in &program.stores {
                let address = self.value(store.address)?;
                self.leave_env()?;
                self.lowerer.x86_guest_check_store(address, store.bytes)?;
            }
        }
        self.result_checks(&program.result_checks)?;
        self.stores(&program.stores)?;
        self.scatter(&program.scatter)?;
        for id in std::mem::take(&mut self.effects) {
            self.value(id)?;
            self.release(id);
        }
        self.outputs(program)?;
        self.leave_env()
    }

    // ---------------------------------------------------------------------
    // Registers
    // ---------------------------------------------------------------------

    fn free_mask(&mut self, file: File) -> &mut u32 {
        match file {
            File::V => &mut self.free_v,
            File::X => &mut self.free_x,
        }
    }

    /// Take a register from the pool. If none is free, a value that no
    /// instruction under construction uses moves to memory.
    fn allocate(&mut self, file: File) -> Result<u8, LowerError> {
        if *self.free_mask(file) == 0 {
            let victim = (0..self.graph.nodes.len())
                .filter(|index| self.graph.nodes[*index].file == file && self.can_evict(*index))
                .min_by_key(|index| (!self.is_reproducible(*index), self.ages[*index]))
                .ok_or_else(exhausted)?;
            self.evict(victim)?;
        }
        let register = match file {
            File::V => {
                let free = self.free_v;
                self.kept().coldest(free).ok_or_else(exhausted)?
            }
            File::X => self.free_x.trailing_zeros() as u8,
        };
        *self.free_mask(file) &= !(1 << register);
        if file == File::V {
            self.lowerer.x86_simd.insn.write_vector(register);
        }
        Ok(register)
    }

    fn give_back(&mut self, file: File, register: u8) {
        *self.free_mask(file) |= 1 << register;
    }

    /// The values of earlier instructions, also those that the pool can give
    /// away, and the fields and constants that this instruction loaded.
    fn kept(&mut self) -> &mut KeptValues {
        &mut self.lowerer.x86_simd.insn.kept
    }

    /// Use the register that still holds the value of `id`, if there is one that
    /// is free.
    fn adopt(&mut self, id: Id) -> Option<u8> {
        let value = kept_value(self.graph.node(id))?;
        let register = self.kept().register(value)?;
        if self.free_v & 1 << register == 0 {
            return None;
        }
        self.free_v &= !(1 << register);
        self.kept().insert(value, register);
        self.own(id);
        self.registers[id as usize] = Some(register);
        Some(register)
    }

    /// Load the value of a field or constant and keep it for later code.
    fn define_kept(&mut self, id: Id) -> Result<u8, LowerError> {
        let d = self.define(id)?;
        if d >= FIRST_V
            && let Some(value) = kept_value(self.graph.node(id))
        {
            self.kept().insert(value, d);
            self.lowerer.x86_simd.insn.kept_use.loaded.push(value);
        }
        Ok(d)
    }

    /// Copy a value to a scratch V register.
    fn copy_vector(&mut self, d: u8, n: u8) {
        if d != n {
            self.lowerer.x86_simd.insn.write_vector(d);
            self.lowerer.v_mov(d, n);
        }
    }

    /// Whether the node can lose its register now.
    fn can_evict(&self, index: usize) -> bool {
        self.owned[index] && self.pins[index] == 0
    }

    /// Whether [`Self::value`] can create the value again without a copy.
    fn is_reproducible(&self, index: usize) -> bool {
        match self.graph.nodes[index].op {
            Op::Const(_) | Op::Imm(_) => true,
            Op::ExtVector { .. } | Op::ExtWord { .. } => self.is_ext_initial,
            _ => self.slots[index].is_some(),
        }
    }

    /// Free the register of a node that is still in use.
    fn evict(&mut self, index: usize) -> Result<(), LowerError> {
        let register = self.registers[index].ok_or_else(exhausted)?;
        let file = self.graph.nodes[index].file;
        if !self.is_reproducible(index) {
            if self.free_slots == 0 {
                return Err(exhausted());
            }
            let slot = self.free_slots.trailing_zeros() as u8;
            self.free_slots &= !(1 << slot);
            self.slots[index] = Some(slot);
            self.slot_access(file, register, slot, false);
        }
        self.registers[index] = None;
        self.owned[index] = false;
        self.give_back(file, register);
        Ok(())
    }

    /// Move a register to or from the spill area.
    fn slot_access(&mut self, file: File, register: u8, slot: u8, load: bool) {
        let area = if slot < 16 {
            X86A64ExtState::SCRATCH_OFFSET
        } else {
            X86A64ExtState::MORE_SCRATCH_OFFSET
        };
        let offset = area as u16 + 16 * u16::from(slot % 16);
        match file {
            File::V => self.vector_field(register, offset, 16, load),
            File::X => self.word_field(register, offset, 8, load),
        }
    }

    /// Nothing uses the value of the node any more.
    fn free_slot(&mut self, index: usize) {
        if let Some(slot) = self.slots[index].take() {
            self.free_slots |= 1 << slot;
        }
    }

    /// The register of `id`, which keeps the value until [`Self::unpin`].
    fn pinned_value(&mut self, id: Id) -> Result<u8, LowerError> {
        let register = self.value(id)?;
        self.pins[id as usize] += 1;
        Ok(register)
    }

    fn unpin(&mut self, id: Id) {
        self.pins[id as usize] -= 1;
    }

    fn unpin_operands(&mut self, id: Id) {
        let graph = self.graph;
        for arg in &graph.node(id).args {
            self.unpin(*arg);
        }
    }

    /// The first of `count` consecutive V registers that are free.
    fn free_run(&mut self, count: u8) -> Result<u8, LowerError> {
        let mut holders = [None; 32];
        for index in 0..self.graph.nodes.len() {
            if let Some(register) = self.registers[index] {
                if self.graph.nodes[index].file == File::V && self.can_evict(index) {
                    holders[usize::from(register)] = Some(index);
                }
            }
        }
        let evictions = |first: u8| {
            (first..first + count).try_fold(0, |evictions, register| {
                match holders[usize::from(register)] {
                    _ if self.free_v & (1 << register) != 0 => Some(evictions),
                    Some(_) => Some(evictions + 1),
                    None => None,
                }
            })
        };
        let kept = &self.lowerer.x86_simd.insn.kept;
        let losses = |first: u8| (first..first + count).filter(|n| kept.is_used(*n)).count();
        let (_, _, first) = (FIRST_V..=32 - count)
            .filter_map(|first| Some((evictions(first)?, losses(first), first)))
            .min()
            .ok_or_else(exhausted)?;
        for register in first..first + count {
            if self.free_v & (1 << register) == 0 {
                self.evict(holders[usize::from(register)].ok_or_else(exhausted)?)?;
            }
        }
        Ok(first)
    }

    /// Drop one use of `id`.
    fn release(&mut self, id: Id) {
        let index = id as usize;
        self.uses[index] -= 1;
        if self.uses[index] != 0 {
            return;
        }
        self.free_slot(index);
        if self.owned[index] {
            self.owned[index] = false;
            if let Some(register) = self.registers[index] {
                self.give_back(self.graph.node(id).file, register);
            }
        }
    }

    /// The guest register to compute `id` in, if that is safe: nothing can
    /// leave the instruction any more and nothing needs the old value.
    fn target(&self, id: Id) -> Option<u8> {
        let target = self.targets[id as usize]?;
        if self.pending_exits != 0 {
            return None;
        }
        let initial = match self.graph.node(id).file {
            File::V => self.initial_v[usize::from(target)],
            File::X => self.initial_x[usize::from(target)],
        };
        let is_free = initial.is_none_or(|initial| self.uses[initial as usize] == 0);
        is_free.then_some(target)
    }

    /// Choose the register for the value of `id`. The operands that it can
    /// overwrite must have been released.
    fn define(&mut self, id: Id) -> Result<u8, LowerError> {
        let index = id as usize;
        let register = match self.target(id) {
            Some(target) => target,
            None => {
                let register = self.allocate(self.graph.node(id).file)?;
                self.own(id);
                register
            }
        };
        self.registers[index] = Some(register);
        Ok(register)
    }

    /// The register of the node belongs to the pool from now on.
    fn own(&mut self, id: Id) {
        self.clock += 1;
        self.ages[id as usize] = self.clock;
        self.owned[id as usize] = true;
    }

    /// The register that holds the address of the extension state.
    fn ext(&mut self) -> Result<u8, LowerError> {
        if let Some(register) = self.ext {
            return Ok(register);
        }
        let register = self.allocate(File::X)?;
        self.lowerer.load_ext_pointer(register);
        self.ext = Some(register);
        Ok(register)
    }

    fn insn(&mut self, word: u32, d: u8, operands: &[u8]) {
        let field = |index: usize, shift: u32| {
            operands
                .get(index)
                .map_or(0, |register| u32::from(*register) << shift)
        };
        let word = word | u32::from(d) | field(0, 5) | field(1, 16) | field(2, 10);
        let replacements = self.lowerer.x86_simd.settings.features.replacements;
        let Some(code) = replacements.code(word) else {
            self.lowerer.emit(word);
            return;
        };
        // Some of them are constants.
        for word in code {
            self.lowerer.code.emit_u32(word);
        }
    }

    fn move_register(&mut self, file: File, d: u8, n: u8) -> Result<(), LowerError> {
        match file {
            File::V => self.lowerer.v_mov(d, n),
            File::X if d != n => self.lowerer.emit_mov_reg(d, n, OpWidth::W64)?,
            File::X => {}
        }
        Ok(())
    }

    // ---------------------------------------------------------------------
    // Values
    // ---------------------------------------------------------------------

    /// The register that holds the value of `id`.
    fn value(&mut self, id: Id) -> Result<u8, LowerError> {
        if let Some(register) = self.registers[id as usize] {
            return Ok(register);
        }
        let node = self.graph.node(id);
        if let Some(slot) = self.slots[id as usize] {
            let register = self.define(id)?;
            self.slot_access(node.file, register, slot, true);
            return Ok(register);
        }
        if let Some(register) = self.adopt(id) {
            return Ok(register);
        }
        match node.op {
            Op::Xmm(n) | Op::Gpr(n) => {
                self.registers[id as usize] = Some(n);
                Ok(n)
            }
            Op::ExtVector { offset, bytes } => {
                let d = self.define_kept(id)?;
                self.vector_field(d, offset, bytes, true);
                Ok(d)
            }
            Op::ExtWord { offset, bytes } => {
                let d = self.define(id)?;
                self.word_field(d, offset, bytes, true);
                Ok(d)
            }
            Op::StateWord { offset } => {
                let d = self.define(id)?;
                self.word_access(d, A64_STATE_REG, offset, 8, true);
                Ok(d)
            }
            Op::EstimateEntry { first, bytes } => self.estimate_entry(id, first, bytes),
            Op::Nzcv => {
                let d = self.define(id)?;
                self.lowerer.emit_sysreg(d, ArmReg::Nzcv, true)?;
                Ok(d)
            }
            Op::Fpsr => {
                let d = self.define(id)?;
                self.lowerer.emit_sysreg(d, ArmReg::Fpsr, true)?;
                Ok(d)
            }
            Op::Const(bytes) => {
                let d = self.define_kept(id)?;
                self.lowerer.v_literal(d, bytes);
                Ok(d)
            }
            Op::Imm(value) => {
                let d = self.define(id)?;
                self.lowerer.emit_mov_imm(d, value as i64, OpWidth::W64)?;
                Ok(d)
            }
            Op::Insn { word, tied } => self.instruction(id, word, tied),
            Op::FpInsn { word, tied, env } => {
                for arg in &node.args {
                    self.value(*arg)?;
                }
                self.enter_env(env)?;
                self.instruction(id, word, tied)
            }
            Op::Select => self.selection(id),
            Op::Table => self.table(id),
            Op::Load { .. } | Op::Mux(_) | Op::OtherFlags => Err(LowerError::Internal(format!(
                "x86 vector value {:?} has no register",
                node.op
            ))),
        }
    }

    fn estimate_entry(&mut self, id: Id, first: u16, bytes: u8) -> Result<u8, LowerError> {
        let index = self.operands(id)?[0];
        let offset = X86A64ExtState::ESTIMATE_TABLE_OFFSET as u16;
        self.word_field(TMP, offset, 8, true);
        // ADD has a 12-bit immediate, shifted by 0 or 12 bits.
        let first = 4 * i64::from(first);
        for part in [first & 0xfff, first & !0xfff] {
            if part != 0 {
                self.lowerer
                    .emit_addsub_imm(TMP, TMP, part, false, false, OpWidth::W64)?;
            }
        }
        self.release_operands(id);
        let d = self.define(id)?;
        let word = if bytes == 16 {
            // LDR Qd, [X17, Xindex, LSL #4].
            0x3ce0_7800
        } else {
            // LDR Wd, [X17, Xindex, LSL #2].
            0xb860_7800
        };
        self.insn(word, d, &[TMP, index]);
        self.unpin_operands(id);
        Ok(d)
    }

    fn word_access(&mut self, t: u8, base: u8, offset: u16, bytes: u8, load: bool) {
        let size = u32::from(bytes).trailing_zeros();
        self.lowerer
            .emit_ldst_unsigned(t, base, size, u32::from(load), u32::from(offset) >> size);
    }

    /// Move an X register to or from a field of the extension state.
    fn word_field(&mut self, t: u8, offset: u16, bytes: u8, load: bool) {
        let offset = X86A64ExtState::DISTANCE as u16 + offset;
        self.word_access(t, A64_STATE_REG, offset, bytes, load);
    }

    /// Move a V register to or from a field of the extension state.
    fn vector_field(&mut self, t: u8, offset: u16, bytes: u8, load: bool) {
        let offset = X86A64ExtState::DISTANCE as u32 + u32::from(offset);
        self.lowerer
            .v_ldst(t, A64_STATE_REG, offset, bytes.into(), load);
    }

    /// The registers of all operands. They keep the values until
    /// [`Self::unpin_operands`].
    fn operands(&mut self, id: Id) -> Result<Vec<u8>, LowerError> {
        let graph = self.graph;
        let args = &graph.node(id).args;
        // The computation of one operand can evict another one.
        for arg in args {
            self.value(*arg)?;
        }
        args.iter().map(|arg| self.pinned_value(*arg)).collect()
    }

    fn release_operands(&mut self, id: Id) {
        let graph = self.graph;
        for arg in &graph.node(id).args {
            self.release(*arg);
        }
    }

    fn instruction(&mut self, id: Id, word: u32, tied: bool) -> Result<u8, LowerError> {
        let registers = self.operands(id)?;
        if tied {
            let d = self.take_over(id, 0, &registers)?;
            self.insn(word, d, &registers[1..]);
            self.unpin_operands(id);
            self.release_other_operands(id, 0);
            return Ok(d);
        }
        self.release_operands(id);
        let d = self.define(id)?;
        self.insn(word, d, &registers);
        self.unpin_operands(id);
        Ok(d)
    }

    /// Put operand `index` of `id` into the register for the result, which the
    /// instruction then modifies.
    fn take_over(&mut self, id: Id, index: usize, registers: &[u8]) -> Result<u8, LowerError> {
        let graph = self.graph;
        let node = graph.node(id);
        let operand = node.args[index];
        let current = registers[index];
        let is_other = |register: u8| {
            registers.iter().zip(&node.args).enumerate().any(
                |(other, (other_register, other_id))| {
                    other != index
                        && *other_register == register
                        && graph.node(*other_id).file == node.file
                },
            )
        };
        let last_use = self.uses[operand as usize] == 1;
        // The target is free if this instruction is the last one that reads it.
        let target = self.targets[id as usize].filter(|target| {
            let initial = match node.file {
                File::V => self.initial_v[usize::from(*target)],
                File::X => self.initial_x[usize::from(*target)],
            };
            let own_uses = node
                .args
                .iter()
                .filter(|arg| Some(**arg) == initial)
                .count();
            self.pending_exits == 0
                && initial.is_none_or(|id| self.uses[id as usize] as usize == own_uses)
                && (current == *target || !is_other(*target))
        });
        if let Some(target) = target {
            self.move_register(node.file, target, current)?;
            self.release(operand);
            self.registers[id as usize] = Some(target);
            return Ok(target);
        }
        if last_use && self.owned[operand as usize] {
            // Hand the register over without returning it to the pool.
            self.owned[operand as usize] = false;
            self.uses[operand as usize] = 0;
            self.free_slot(operand as usize);
            self.own(id);
            if node.file == File::V {
                self.lowerer.x86_simd.insn.write_vector(current);
            }
            self.registers[id as usize] = Some(current);
            return Ok(current);
        }
        let d = self.allocate(node.file)?;
        self.move_register(node.file, d, current)?;
        self.release(operand);
        self.own(id);
        self.registers[id as usize] = Some(d);
        Ok(d)
    }

    fn release_other_operands(&mut self, id: Id, taken: usize) {
        let graph = self.graph;
        for (index, arg) in graph.node(id).args.iter().enumerate() {
            if index != taken {
                self.release(*arg);
            }
        }
    }

    /// `BSL`, `BIT` or `BIF`, whichever overwrites a register that is free.
    fn selection(&mut self, id: Id) -> Result<u8, LowerError> {
        let registers = self.operands(id)?;
        let graph = self.graph;
        let args = &graph.node(id).args;
        let target = self.targets[id as usize].filter(|_| self.pending_exits == 0);
        let is_target = |index: usize| Some(registers[index]) == target;
        let is_free =
            |index: usize| self.owned[args[index] as usize] && self.uses[args[index] as usize] == 1;
        let index = if is_target(1) {
            1
        } else if is_target(2) || is_free(2) {
            2
        } else if is_free(1) {
            1
        } else if is_free(0) {
            0
        } else {
            2
        };
        let [mask, on, off] = registers[..] else {
            return Err(LowerError::Internal("selection without operands".into()));
        };
        let d = self.take_over(id, index, &registers)?;
        match index {
            0 => self.insn(BSL, d, &[on, off]),
            1 => self.insn(BIF, d, &[off, mask]),
            _ => self.insn(BIT, d, &[on, mask]),
        }
        self.unpin_operands(id);
        self.release_other_operands(id, index);
        Ok(d)
    }

    /// Table lookup, which needs its tables in consecutive registers.
    fn table(&mut self, id: Id) -> Result<u8, LowerError> {
        let registers = self.operands(id)?;
        let Some((index, tables)) = registers.split_last() else {
            return Err(LowerError::Internal("table lookup without index".into()));
        };
        let count = tables.len() as u8;
        let word = TBL1 | (u32::from(count - 1) << 13);
        let consecutive = tables.windows(2).all(|pair| pair[1] == (pair[0] + 1) % 32);
        if consecutive {
            self.release_operands(id);
            let d = self.define(id)?;
            self.insn(word, d, &[tables[0], *index]);
            self.unpin_operands(id);
            return Ok(d);
        }
        let first = match self.free_run(count) {
            Ok(first) => {
                for (offset, table) in (0u8..).zip(tables) {
                    self.copy_vector(first + offset, *table);
                }
                first
            }
            // The tables themselves can be in the way.
            Err(_) => self.collect_tables(id)?,
        };
        // The copies are only live up to the lookup.
        self.release_operands(id);
        let d = self.define(id)?;
        self.insn(word, d, &[first, *index]);
        self.unpin_operands(id);
        Ok(d)
    }

    /// Move the tables of a lookup, whose operands have pins, out of the way and
    /// then into consecutive registers. Returns the first of them.
    fn collect_tables(&mut self, id: Id) -> Result<u8, LowerError> {
        let graph = self.graph;
        let Some((_, tables)) = graph.node(id).args.split_last() else {
            return Err(LowerError::Internal("table lookup without index".into()));
        };
        for table in tables {
            self.unpin(*table);
        }
        for table in tables {
            if self.can_evict(*table as usize) {
                self.evict(*table as usize)?;
            }
        }
        let count = tables.len() as u8;
        let first = self.free_run(count)?;
        // Offer one register after the other, so that each table returns to its
        // place.
        let run = ((1u32 << count) - 1) << first;
        let others = self.free_v & !run;
        for (register, table) in (first..).zip(tables) {
            self.free_v = 1 << register;
            let current = self.pinned_value(*table)?;
            self.copy_vector(register, current);
        }
        // A register with a copy is free again after the lookup.
        let owned = (0..graph.nodes.len())
            .filter(|index| self.owned[*index] && graph.nodes[*index].file == File::V)
            .filter_map(|index| self.registers[index])
            .fold(0u32, |owned, register| owned | (1 << register));
        self.free_v = others | (run & !owned);
        Ok(first)
    }

    // ---------------------------------------------------------------------
    // Parts of the program
    // ---------------------------------------------------------------------

    fn check(&mut self, id: Id, failure: Failure) -> Result<(), LowerError> {
        let register = self.value(id)?;
        self.leave_env()?;
        match failure {
            Failure::Exit => {
                let id = self.lowerer.x86_simd.insn.id;
                self.lowerer.exit_if_nonzero(register, id);
            }
            Failure::Helper => self.lowerer.use_helper_if_nonzero(register),
        }
        self.release(id);
        self.pending_exits -= 1;
        Ok(())
    }

    fn result_checks(&mut self, checks: &[Id]) -> Result<(), LowerError> {
        if checks.is_empty() {
            return Ok(());
        }
        let saved = self.allocate(File::X)?;
        self.lowerer.emit_sysreg(saved, ArmReg::Fpsr, true)?;
        for id in checks {
            let register = self.value(*id)?;
            self.leave_env()?;
            self.lowerer.restart_in_helper_if_nonzero(register, saved);
            self.release(*id);
            self.pending_exits -= 1;
        }
        self.give_back(File::X, saved);
        Ok(())
    }

    /// The distance of an operand from the pin of the instruction, if it is a
    /// constant that needs no register.
    fn constant_place(&self, address: Id, bytes: u32) -> Option<Place> {
        self.lowerer.x86_simd.insn.pin?;
        match self.graph.node(address).op {
            Op::Imm(distance) => Place::constant(distance, bytes),
            _ => None,
        }
    }

    /// Where an operand is. A register keeps its value until [`Self::unpin_place`].
    fn pinned_place(&mut self, address: Id, bytes: u32) -> Result<Place, LowerError> {
        match self.constant_place(address, bytes) {
            Some(place) => Ok(place),
            None => Ok(Place::Register(self.pinned_value(address)?)),
        }
    }

    fn unpin_place(&mut self, address: Id, place: Place) {
        if let Place::Register(_) = place {
            self.unpin(address);
        }
    }

    fn load(&mut self, index: u8, access: &LoadAccess) -> Result<(), LowerError> {
        let place = self.pinned_place(access.address, access.bytes)?;
        let condition = self.condition(access.condition)?;
        self.leave_env()?;
        self.pending_exits -= 1;
        let graph = self.graph;
        let mut registers = [None; 4];
        let mut nodes = Vec::new();
        for (id, node) in graph.nodes.iter().enumerate() {
            if let Op::Load {
                index: owner,
                piece,
            } = node.op
            {
                if owner == index && self.uses[id] != 0 {
                    registers[usize::from(piece)] = Some(self.define(id as Id)?);
                    self.pins[id] += 1;
                    nodes.push(id as Id);
                }
            }
        }
        if condition.is_some() {
            for register in registers.iter().flatten() {
                self.lowerer.v_literal(*register, [0; 16]);
            }
        }
        let skip = condition.map(|(register, bit)| self.lowerer.skip_if_clear(register, bit));
        self.lowerer
            .x86_guest_load(place, Data::Vector(registers), access.bytes, access.miss)?;
        if let Some(site) = skip {
            self.lowerer.patch_imm14_to_current(site)?;
        }
        for id in nodes {
            self.unpin(id);
        }
        self.unpin_place(access.address, place);
        self.release(access.address);
        if let Some((id, _)) = access.condition {
            self.unpin(id);
            self.release(id);
        }
        Ok(())
    }

    /// The register and the bit of a condition, which keeps its value until
    /// [`Self::unpin`].
    fn condition(
        &mut self,
        condition: Option<ConditionBit>,
    ) -> Result<Option<(u8, u8)>, LowerError> {
        condition
            .map(|(id, bit)| Ok((self.pinned_value(id)?, bit)))
            .transpose()
    }

    /// Check the addresses of all elements and then store them.
    fn scatter(&mut self, stores: &[ScatterStore]) -> Result<(), LowerError> {
        if stores.is_empty() {
            return Ok(());
        }
        self.leave_env()?;
        for store in stores {
            let address = self.pinned_value(store.address)?;
            let condition = self.condition(store.condition)?;
            let skip = condition.map(|(register, bit)| self.lowerer.skip_if_clear(register, bit));
            self.lowerer.x86_guest_check_store(address, store.bytes)?;
            if let Some(site) = skip {
                self.lowerer.patch_imm14_to_current(site)?;
            }
            self.unpin(store.address);
            if let Some((id, _)) = store.condition {
                self.unpin(id);
            }
        }
        self.lowerer.emit_tso_before_store();
        for store in stores {
            let data = self.pinned_value(store.data)?;
            let address = self.pinned_value(store.address)?;
            let condition = self.condition(store.condition)?;
            let skip = condition.map(|(register, bit)| self.lowerer.skip_if_clear(register, bit));
            self.lowerer
                .x86_guest_store_checked(address, data, store.lane, store.bytes)?;
            if let Some(site) = skip {
                self.lowerer.patch_imm14_to_current(site)?;
            }
            for id in [store.data, store.address] {
                self.unpin(id);
                self.release(id);
            }
            if let Some((id, _)) = store.condition {
                self.unpin(id);
                self.release(id);
            }
        }
        self.pending_exits -= stores.len();
        Ok(())
    }

    fn stores(&mut self, stores: &[StoreAccess]) -> Result<(), LowerError> {
        // Compute everything first, because a store cannot be undone.
        for store in stores {
            if self.constant_place(store.address, store.bytes).is_none() {
                self.value(store.address)?;
            }
            for id in &store.data {
                self.value(*id)?;
            }
            if let Some((mask, _)) = store.mask {
                self.value(mask)?;
            }
        }
        if !stores.is_empty() {
            self.leave_env()?;
        }
        for store in stores {
            let place = match store.mask {
                None => self.pinned_place(store.address, store.bytes)?,
                Some(_) => Place::Register(self.pinned_value(store.address)?),
            };
            let mut registers = [None; 4];
            for (slot, id) in registers.iter_mut().zip(&store.data) {
                *slot = Some(self.pinned_value(*id)?);
            }
            let is_scalar = store
                .data
                .first()
                .is_some_and(|id| self.graph.node(*id).file == File::X);
            let data = match registers[0] {
                Some(register) if is_scalar => Data::Scalar(register),
                _ => Data::Vector(registers),
            };
            match (store.mask, place) {
                (Some((mask, lane)), Place::Register(address)) => {
                    let mask = self.value(mask)?;
                    self.lowerer.x86_guest_masked_store(
                        address,
                        registers,
                        store.bytes,
                        mask,
                        lane,
                    )?;
                }
                _ => self
                    .lowerer
                    .x86_guest_store(place, data, store.bytes, store.miss)?,
            }
            self.pending_exits -= 1;
            self.unpin_place(store.address, place);
            for id in &store.data {
                self.unpin(*id);
            }
        }
        for store in stores {
            self.release(store.address);
            for id in &store.data {
                self.release(*id);
            }
            if let Some((mask, _)) = store.mask {
                self.release(mask);
            }
        }
        Ok(())
    }

    fn outputs(&mut self, program: &Program) -> Result<(), LowerError> {
        if let Some(flags) = &program.fp_flags {
            self.fp_flags(flags)?;
        }
        // Moves between registers wait until their target is no longer needed.
        let mut moves: Vec<(File, u8, Id)> = Vec::new();
        let mut outputs = program.outputs.iter().peekable();
        while let Some((home, id)) = outputs.next() {
            if let Some((offset, second)) = outputs
                .peek()
                .and_then(|(next, second)| Some((first_of_pair(*home, *next)?, *second)))
            {
                self.store_pair(offset, [*id, second])?;
                outputs.next();
                continue;
            }
            let register = self.value(*id)?;
            match *home {
                Home::Xmm(n) | Home::Gpr(n) => {
                    if register == n {
                        self.release(*id);
                    } else {
                        moves.push((self.graph.node(*id).file, n, *id));
                        self.finish_moves(&mut moves)?;
                    }
                }
                Home::ExtVector { offset, bytes } => {
                    let register = self.prepare_field_store(offset, *id)?;
                    self.vector_field(register, offset, bytes, false);
                    self.keep_field(offset, bytes, register);
                    self.unpin(*id);
                    self.release(*id);
                }
                Home::ExtWord { offset, bytes } => {
                    let register = self.prepare_field_store(offset, *id)?;
                    self.word_field(register, offset, bytes, false);
                    self.unpin(*id);
                    self.release(*id);
                }
                Home::Nzcv | Home::Fpcr | Home::Fpsr => {
                    let target = match home {
                        Home::Nzcv => ArmReg::Nzcv,
                        Home::Fpcr => ArmReg::Fpcr,
                        _ => ArmReg::Fpsr,
                    };
                    self.lowerer.emit_sysreg(register, target, false)?;
                    self.release(*id);
                }
                // The values of further flags leave NZCV alone.
                Home::ZeroTest => {
                    self.lowerer.emit(0xf100_001f | u32::from(register) << 5); // cmp x, #0
                    self.release(*id);
                }
                Home::CarryTest => {
                    self.lowerer.emit(0xeb00_03ff | u32::from(register) << 16); // cmp xzr, x
                    self.release(*id);
                }
                Home::FlagBits { rotation, mask } => {
                    // RMIF Xn, #rotation, #mask.
                    let fields = u32::from(rotation) << 15 | u32::from(mask);
                    self.lowerer
                        .emit(0xba00_0400 | fields | u32::from(register) << 5);
                    self.release(*id);
                }
            }
        }
        self.finish_moves(&mut moves)?;
        while let Some((file, _, id)) = moves.first().copied() {
            // The moves form a cycle. Break it with a scratch register.
            let from = self.value(id)?;
            let scratch = self.allocate(file)?;
            self.move_register(file, scratch, from)?;
            self.registers[id as usize] = Some(scratch);
            // The initial value of the guest register is not needed any more.
            let initial = match file {
                File::V => &mut self.initial_v[usize::from(from)],
                File::X => &mut self.initial_x[usize::from(from)],
            };
            *initial = None;
            self.finish_moves(&mut moves)?;
        }
        Ok(())
    }

    /// Store two values of 16 bytes at `offset` in the extension state.
    fn store_pair(&mut self, offset: u16, ids: [Id; 2]) -> Result<(), LowerError> {
        let first = self.prepare_field_store(offset, ids[0])?;
        let second = self.prepare_field_store(offset + 16, ids[1])?;
        // `STP` does not reach the state from the registers. The instruction
        // that provides its base pays off for two pairs.
        if self.pairs > 1 {
            let base = self.ext()?;
            self.lowerer
                .v_ldst_pair(first, second, base, offset.into(), false);
        } else {
            self.vector_field(first, offset, 16, false);
            self.vector_field(second, offset + 16, 16, false);
        }
        self.keep_field(offset, 16, first);
        self.keep_field(offset + 16, 16, second);
        for id in ids {
            self.unpin(id);
            self.release(id);
        }
        Ok(())
    }

    /// Record that a field has received the value of `register`.
    fn keep_field(&mut self, offset: u16, bytes: u8, register: u8) {
        let Some(value) = KeptValue::field(offset, bytes) else {
            return;
        };
        self.lowerer.x86_simd.insn.kept_use.stored.push(value);
        if register >= FIRST_V {
            self.kept().insert(value, register);
        } else {
            self.kept().forget_value(value);
        }
    }

    /// The register with the new value of a field of the extension state, which
    /// is pinned. Loads the initial value of the field if a later result still
    /// needs it.
    fn prepare_field_store(&mut self, field: u16, id: Id) -> Result<u8, LowerError> {
        self.is_ext_initial = false;
        let graph = self.graph;
        for (index, node) in graph.nodes.iter().enumerate() {
            let is_field = matches!(
                node.op,
                Op::ExtVector { offset, .. } | Op::ExtWord { offset, .. } if offset == field
            );
            if is_field && self.uses[index] != 0 && self.slots[index].is_none() {
                self.value(index as Id)?;
            }
        }
        self.pinned_value(id)
    }

    /// Emit the moves whose target register nothing needs.
    fn finish_moves(&mut self, moves: &mut Vec<(File, u8, Id)>) -> Result<(), LowerError> {
        loop {
            let ready = moves.iter().position(|(file, target, id)| {
                let initial = match file {
                    File::V => self.initial_v[usize::from(*target)],
                    File::X => self.initial_x[usize::from(*target)],
                };
                initial.is_none_or(|initial| initial != *id && self.uses[initial as usize] == 0)
            });
            let Some(ready) = ready else { return Ok(()) };
            let (file, target, id) = moves.remove(ready);
            let from = self.value(id)?;
            self.move_register(file, target, from)?;
            self.release(id);
        }
    }
}

/// Number of pairs of adjacent fields among consecutive outputs.
fn count_pairs(outputs: &[(Home, Id)]) -> usize {
    let mut pairs = 0;
    let mut rest = outputs;
    while let [(first, _), after_first @ ..] = rest {
        rest = match after_first {
            [(second, _), after_pair @ ..] if first_of_pair(*first, *second).is_some() => {
                pairs += 1;
                after_pair
            }
            _ => after_first,
        };
    }
    pairs
}

/// The offset of the first of two adjacent fields that one `STP` can store.
fn first_of_pair(first: Home, second: Home) -> Option<u16> {
    /// Largest offset in the encoding of `STP Qt1, Qt2`.
    const MAX_OFFSET: u16 = 1008;
    match (first, second) {
        (
            Home::ExtVector { offset, bytes: 16 },
            Home::ExtVector {
                offset: next,
                bytes: 16,
            },
        ) if next == offset + 16 && offset <= MAX_OFFSET => Some(offset),
        _ => None,
    }
}

/// Offset in the extension state of ZMMn bits `128 * piece..`.
pub(super) fn zmm_offset(n: u8, piece: u8) -> u16 {
    let (n, piece) = (u16::from(n), u16::from(piece));
    if n >= 16 {
        X86A64ExtState::ZMM_EXT_OFFSET as u16 + 64 * (n - 16) + 16 * piece
    } else if piece == 1 {
        X86A64ExtState::YMM_HIGH_OFFSET as u16 + 16 * n
    } else {
        debug_assert!(piece >= 2);
        X86A64ExtState::ZMM_HIGH_OFFSET as u16 + 32 * n + 16 * (piece - 2)
    }
}
