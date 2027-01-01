//! Vector, floating-point, MMX and x87 instructions.
//!
//! [`x86_simd`](super::super::x86_simd) lowers these instructions as a whole.
//! This module connects them to the region: it provides the flags in their
//! homes, protects the registers that lazily known flags follow from, and
//! sends control to the interpreter where the lowered code cannot continue.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};

use crate::abi::aarch64::x86_guest::X86A64HelperOp;
use crate::ir::flags::FlagSet;
use crate::ir::ops::SmirOp;
use crate::ir::types::BlockId;
use crate::ir::{SmirBlock, Terminator};
use crate::lower::LowerError;

use super::super::is_x86_vector_op;
use super::super::x86_simd::{
    KeptLoads, KeptUse, KeptValues, LoopValues, X86VectorExit, X86VectorSite, ZeroParts,
};
use super::asm::Label;
use super::control::region_successors;
use super::forwarding::StoredVector;
use super::state::{ALL, MAPPED_GPRS, guest_gpr};
use super::windows::Windows;
use super::{ColdKind, ColdStub, RegionEmitter, TEMPS, liveness, unsupported};

/// What outlives the emission of the vector instructions of a region.
#[derive(Default)]
pub(super) struct VectorState {
    /// Interpreter call for each instruction whose cold code can still leave it.
    callouts: HashMap<u64, Label>,
    /// What the interpreter's path around such an instruction has to load. The
    /// index of the instruction record is the key.
    kept_loads: HashMap<usize, KeptLoads>,
    /// Instructions without cold code, which the interpreter never runs.
    complete: HashSet<BlockId>,
    /// The register that the last access has stored.
    pub(super) stored: Option<StoredVector>,
    /// The state of the vector registers at the current position.
    registers: Registers,
    /// The same at the ends of the blocks that lead to a block, and the number
    /// of these edges. The code of a block removes its entry, so the entry of a
    /// loop head then describes the ends of the loop.
    edges: HashMap<BlockId, (usize, Registers)>,
    /// What was zero on all edges to a block that did not close a loop.
    entered: HashMap<BlockId, ZeroParts>,
    /// Values that instructions loaded and stored, in the order of the code.
    uses: Vec<(BlockId, KeptUse)>,
    /// Loops that have no code yet.
    plan: LoopPlan,
    /// Loops that have code, by their heads.
    loops: HashMap<BlockId, VectorLoop>,
}

/// What the first emission of a region shows about its loops, by their heads.
#[derive(Default)]
pub(super) struct LoopPlan(HashMap<BlockId, PlannedLoop>);

struct PlannedLoop {
    /// The values that each iteration needs in registers.
    values: LoopValues,
    /// The upper register parts that are zero after an iteration, whatever was
    /// zero before it.
    zero: ZeroParts,
    /// An iteration clears parts that may not be zero when the loop begins.
    clears_parts: bool,
}

impl LoopPlan {
    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    fn contains(&self, head: BlockId) -> bool {
        self.0.contains_key(&head)
    }

    /// Loops whose first iteration clears more than the later ones.
    pub(super) fn clearing_loops(&self) -> impl Iterator<Item = BlockId> {
        let loops = self.0.iter();
        loops.filter_map(|(head, planned)| planned.clears_parts.then_some(*head))
    }
}

/// A loop in which each iteration begins with known register contents.
struct VectorLoop {
    /// Start of an iteration. The code in front of it, which every other branch
    /// to the head reaches, loads the kept values.
    label: Label,
    registers: Registers,
    /// Edges to the head that have code or that have contributed to what is
    /// known there, and the number of all edges.
    edges: usize,
    predecessors: usize,
}

/// What is known about the vector registers at one position.
#[derive(Clone, Default)]
struct Registers {
    /// The upper register parts that are zero.
    zero: ZeroParts,
    /// What V16 to V31 hold.
    kept: KeptValues,
}

impl VectorState {
    pub(super) fn new(plan: LoopPlan) -> Self {
        Self {
            plan,
            ..Self::default()
        }
    }

    /// Whether the code of all planned loops is correct: every edge to a head
    /// that came after the code of the head has established the contents of the
    /// registers.
    pub(super) fn has_all_loop_edges(&self) -> bool {
        let mut loops = self.loops.values();
        self.plan.is_empty() && loops.all(|state| state.edges == state.predecessors)
    }

    /// The emitted instructions without cold code.
    pub(super) fn take_complete(&mut self) -> HashSet<BlockId> {
        std::mem::take(&mut self.complete)
    }

    /// Whether the vector instruction `block` has code, and no cold code.
    pub(super) fn is_complete(&self, block: BlockId) -> bool {
        self.complete.contains(&block)
    }

    /// End a block that continues at `successors`.
    pub(super) fn leave_block(&mut self, successors: &[BlockId]) {
        let current = &self.registers;
        for successor in successors {
            match self.edges.entry(*successor) {
                Entry::Vacant(edge) => {
                    edge.insert((1, current.clone()));
                }
                Entry::Occupied(edge) => {
                    let (edges, registers) = edge.into_mut();
                    *edges += 1;
                    registers.zero = registers.zero.intersection(current.zero);
                    registers.kept = registers.kept.intersection(&current.kept);
                }
            }
        }
    }

    /// The interpreter runs an instruction that can change every register.
    pub(super) fn forget_registers(&mut self) {
        self.registers = Registers::default();
    }

    /// Scalar code of a guest instruction can use V16 to V31 as scratch
    /// registers.
    pub(super) fn check_scalar_code(&mut self, code: &[u8]) {
        /// All SIMD and floating-point instructions, also loads and stores,
        /// have these two bits set.
        const VECTOR: u32 = 0b11 << 26;
        /// Loads of structures can write four registers.
        const STRUCTURE_MASK: u32 = 0xbe00_0000;
        const STRUCTURE: u32 = 0x0c00_0000;
        for word in code.chunks_exact(4) {
            let word = u32::from_le_bytes([word[0], word[1], word[2], word[3]]);
            if word & STRUCTURE_MASK == STRUCTURE {
                self.registers.kept.clear();
            } else if word & VECTOR == VECTOR {
                // Rd or Rt, and Rt2 of a pair.
                for register in [word & 31, word >> 10 & 31] {
                    self.registers.kept.forget_register(register as u8);
                }
            }
        }
    }
}

pub(super) fn is_vector_instruction(ops: &[SmirOp]) -> bool {
    ops.iter().any(is_x86_vector_op)
}

impl RegionEmitter<'_> {
    /// Emit the operations of a vector instruction.
    pub(super) fn emit_vector_instruction(
        &mut self,
        block: &SmirBlock,
        live_out: u8,
    ) -> Result<(), LowerError> {
        let forwarded = self.forwarded_load(block);
        let ops = forwarded
            .as_ref()
            .map_or(&block.ops[..], std::slice::from_ref);
        if !matches!(block.terminator, Terminator::Branch { .. }) {
            return Err(unsupported("vector instruction that transfers control"));
        }
        if self.options.no_memory
            && ops
                .iter()
                .any(|op| op.kind.reads_memory() || op.kind.writes_memory())
        {
            return Err(unsupported("inline memory access"));
        }

        let written = ops.iter().fold(FlagSet::EMPTY, |flags, op| {
            flags.union(op.kind.flags_written())
        });
        let uses_flags = written != FlagSet::EMPTY
            || ops.iter().any(|op| op.kind.flags_read() != FlagSet::EMPTY);
        let live = if self.completing.vectors.contains(&block.id) {
            liveness::plan(block, &self.completing).live_around_ops(live_out)[0]
        } else {
            ALL
        };
        if uses_flags {
            self.settle_flags(live);
        } else {
            self.drop_dead_flags(live);
        }
        for reg in ops
            .iter()
            .flat_map(|op| op.kind.dests())
            .filter_map(guest_gpr)
            .filter(|guest| *guest < MAPPED_GPRS)
            .chain(TEMPS)
        {
            self.touch(reg);
        }
        self.state.windows = Windows::NONE;

        let start = self.state;
        let id = self.insn.record as u64;
        let pin = self.page_pin(block.id);
        let recent = if pin.is_none() && forwarded.is_none() {
            self.recent_page_of(block)
        } else {
            None
        };
        let registers = &mut self.vectors.registers;
        let site = X86VectorSite {
            live_flags: FlagSet(live_out),
            zero: registers.zero,
            // After an error the interpreter runs the instruction, and nothing
            // is known any more.
            kept: std::mem::take(&mut registers.kept),
            pin,
            recent,
            id,
        };
        let code = self.asm.lowerer.lower_x86_vector_instruction(ops, site)?;
        *registers = Registers {
            zero: code.zero,
            kept: code.kept,
        };
        self.vectors.uses.push((block.id, code.kept_use));
        let exits = self.asm.lowerer.take_x86_vector_exits();
        if !code.has_cold_code && exits.is_empty() {
            self.vectors.complete.insert(block.id);
        } else {
            if self.completing.vectors.contains(&block.id) {
                // Flags that the interpreter needs count as dead.
                return Err(LowerError::Internal(
                    "vector instruction that leaves".into(),
                ));
            }
            let label = self.asm.label();
            self.cold.push(ColdStub {
                label,
                state: start,
                kind: ColdKind::Callout {
                    record: self.insn.record,
                    access: None,
                },
            });
            self.records[self.insn.record].resumed = true;
            self.vectors.callouts.insert(id, label);
            self.vectors
                .kept_loads
                .insert(self.insn.record, code.kept_loads);
            self.connect_vector_exits(&exits)?;
        }
        self.insn.uses_helper = code.uses_helper;
        Ok(())
    }

    fn connect_vector_exits(&mut self, exits: &[X86VectorExit]) -> Result<(), LowerError> {
        for exit in exits {
            let label = self.vectors.callouts.get(&exit.id).ok_or_else(|| {
                LowerError::Internal("exit of an unknown vector instruction".into())
            })?;
            self.asm.adopt_branch(exit.site, *label);
        }
        Ok(())
    }

    /// Begin the code of a block that `predecessors` edges reach. If nothing
    /// else is planned for the head of a loop, nothing is known there, because
    /// the end of the loop has no code yet.
    pub(super) fn enter_vector_block(&mut self, id: BlockId, predecessors: usize) {
        let vectors = &mut self.vectors;
        let (edges, registers) = vectors.edges.remove(&id).unwrap_or_default();
        vectors.entered.insert(id, registers.zero);
        // A check in the loop would overwrite the kept values.
        let is_checked = self.vector_checks.is_on_entry_to(id);
        let Some(planned) = vectors.plan.0.remove(&id).filter(|_| is_checked) else {
            vectors.registers = if edges == predecessors {
                registers
            } else {
                Registers::default()
            };
            return;
        };
        let lowerer = &mut self.asm.lowerer;
        // More zero parts at the start of an iteration do not lead to fewer of
        // them at its end, so what is zero there stays zero.
        vectors.registers = Registers {
            zero: registers.zero.intersection(planned.zero),
            kept: lowerer.enter_x86_loop(&registers.kept, &planned.values),
        };
        let label = self.asm.label();
        self.asm.bind(label);
        vectors.loops.insert(
            id,
            VectorLoop {
                label,
                registers: vectors.registers.clone(),
                edges,
                predecessors,
            },
        );
    }

    /// Whether `head` has code and is the head of a loop with known register
    /// contents.
    pub(super) fn is_vector_loop(&self, head: BlockId) -> bool {
        self.vectors.loops.contains_key(&head)
    }

    /// Whether `head` is the head of such a loop, which does not have code yet.
    pub(super) fn is_planned_vector_loop(&self, head: BlockId) -> bool {
        self.vectors.plan.contains(head)
    }

    /// Where the next iteration of a loop with known register contents begins, if
    /// the registers have them already. The caller has to branch there.
    pub(super) fn vector_loop_start(&mut self, head: BlockId) -> Option<Label> {
        let vectors = &mut self.vectors;
        let state = vectors.loops.get_mut(&head)?;
        let Registers { zero, kept } = &vectors.registers;
        if !kept.includes(&state.registers.kept) {
            return None;
        }
        state.edges += usize::from(zero.includes(state.registers.zero));
        Some(state.label)
    }

    /// Begin the next iteration of a loop with known register contents. Returns
    /// whether `head` is the head of such a loop.
    pub(super) fn emit_vector_loop_edge(&mut self, head: BlockId) -> bool {
        if !self.is_vector_loop(head) {
            return false;
        }
        self.settle_for(head);
        let vectors = &mut self.vectors;
        let Some(state) = vectors.loops.get_mut(&head) else {
            return false;
        };
        state.edges += usize::from(vectors.registers.zero.includes(state.registers.zero));
        self.asm
            .lowerer
            .continue_x86_loop(&vectors.registers.kept, &state.registers.kept);
        self.asm.b(state.label);
        true
    }

    /// What the emitted code shows about the loops of the region.
    pub(super) fn vector_loop_plan(&self) -> LoopPlan {
        let uses = &self.vectors.uses;
        if uses.is_empty() {
            return LoopPlan::default();
        }
        let order = self.block_order();
        let positions: HashMap<BlockId, usize> =
            (0..).zip(&order).map(|(i, id)| (*id, i)).collect();
        // The last block that branches back to each head.
        let mut ends: HashMap<usize, usize> = HashMap::new();
        for (end, id) in order.iter().enumerate() {
            let Some(block) = self.function.get_block(*id) else {
                continue;
            };
            for target in region_successors(&block.terminator) {
                if let Some(start) = positions.get(&target).filter(|start| **start <= end) {
                    ends.insert(*start, end);
                }
            }
        }
        let position = |(id, _): &(BlockId, KeptUse)| positions[id];
        // See `enter_vector_block`. The slow copy of a page loop seldom runs.
        let runs_seldom = |head: BlockId| {
            self.pages.is_some_and(|pages| {
                pages.role(head).is_some() || pages.has_copies(head) && !pages.is_new(head)
            })
        };
        ends.retain(|start, _| {
            let head = order[*start];
            self.vector_checks.is_on_entry_to(head) && !runs_seldom(head)
        });
        let loops = ends.into_iter().filter_map(|(start, end)| {
            let first = uses.partition_point(|usage| position(usage) < start);
            let instructions = uses[first..]
                .iter()
                .take_while(|usage| position(usage) <= end);
            let values = LoopValues::of_loop(instructions.map(|(_, values)| values));
            let head = order[start];
            let ends = self.vectors.edges.get(&head);
            let zero = ends.map_or(ZeroParts::NONE, |(_, registers)| registers.zero);
            let entered = self.vectors.entered.get(&head).copied();
            let planned = PlannedLoop {
                values,
                zero,
                clears_parts: !entered.unwrap_or_default().includes(zero),
            };
            let is_useful = !planned.values.is_empty() || zero != ZeroParts::NONE;
            is_useful.then_some((head, planned))
        });
        LoopPlan(loops.collect())
    }

    /// Load what the code behind the instruction of a record expects in V16 to
    /// V31 after the interpreter has executed the instruction.
    pub(super) fn load_kept_vectors(&mut self, record: usize) {
        if let Some(loads) = self.vectors.kept_loads.get(&record) {
            self.asm.lowerer.load_kept_x86_values(loads);
        }
    }

    /// Emit the cold code and constants of all vector instructions.
    pub(super) fn emit_vector_tail(&mut self) -> Result<(), LowerError> {
        if !self.uses_vectors {
            return Ok(());
        }
        self.asm.lowerer.emit_x86_vector_tail()?;
        let exits = self.asm.lowerer.take_x86_vector_exits();
        self.connect_vector_exits(&exits)
    }

    /// Descriptors that the code of the region points to.
    pub(super) fn take_helper_ops(&mut self) -> Vec<Box<X86A64HelperOp>> {
        self.asm.lowerer.take_x86_helper_ops()
    }
}
