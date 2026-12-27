//! Block-local register facts of the forward passes.
//!
//! A pass that rewrites a block front to back records each operation it emits.
//! [`Facts`] then answers which operation defined the current value of a
//! register, whether a register still holds the value that an earlier operation
//! read, and which bits of a register are known.

use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{GuestAddr, OpWidth, SrcOperand, VReg};
use crate::optimize::analysis::register_map::RegisterMap;
use crate::optimize::analysis::registers::holds_plain_value;

use super::guest::{Guest, has_plain_operands};
use super::known_bits::KnownBits;
use super::operands::{for_each_scalar_source, reads_register};
use super::transfer::{known_after, scalar_result};

/// Register facts before an operation that has one scalar result.
#[derive(Clone, Copy, Debug)]
pub(super) struct Prior {
    /// The register that the operation writes.
    pub(super) register: VReg,
    /// The operation that wrote it before.
    pub(super) write: Option<usize>,
    pub(super) known: KnownBits,
}

/// What is known about one register.
#[derive(Clone, Copy)]
struct RegisterFacts {
    /// Index of the last operation that wrote the register.
    write: Option<usize>,
    /// Index of the last operation that read the register.
    read: Option<usize>,
    known: KnownBits,
}

impl Default for RegisterFacts {
    fn default() -> Self {
        Self {
            write: None,
            read: None,
            known: KnownBits::UNKNOWN,
        }
    }
}

/// Register facts at one position of a block.
#[derive(Default)]
pub(in crate::optimize) struct Facts {
    registers: RegisterMap<RegisterFacts>,
    /// For each recorded operation with one scalar result, the facts about its
    /// destination that the write replaced.
    prior: Vec<Option<Prior>>,
    /// Index of the last operation at which the interpreter can take over.
    last_exit: Option<usize>,
    /// Definitions before this index are not usable.
    floor: usize,
    /// Memory for the registers of one operation.
    operands: Vec<VReg>,
}

/// Whether `kind` can change registers or flags that its metadata does not
/// list.
pub(in crate::optimize) fn is_barrier(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::ArmPauth(..)
            | OpKind::Syscall { .. }
            | OpKind::Swi { .. }
            | OpKind::WriteSysReg { .. }
            | OpKind::Undefined { .. }
            | OpKind::Breakpoint
    )
}

impl Facts {
    /// Go to the start of a block, where nothing is known. The memory stays
    /// for the facts of that block.
    pub(in crate::optimize) fn clear(&mut self) {
        self.registers.clear();
        self.prior.clear();
        self.last_exit = None;
        self.floor = 0;
    }

    /// Known bits of `register`.
    pub(in crate::optimize) fn known(&self, register: VReg) -> KnownBits {
        match register {
            VReg::Imm(value) => KnownBits::constant(value as u64),
            _ => self
                .registers
                .get(register)
                .map_or(KnownBits::UNKNOWN, |facts| facts.known),
        }
    }

    /// Record `op`, the next operation of the block. `exits` tells whether the
    /// interpreter can take over at `op` and observe the registers before it.
    pub(in crate::optimize) fn record(&mut self, op: &SmirOp, guest: Guest, exits: bool) {
        let index = self.prior.len();
        if is_barrier(&op.kind) {
            self.registers.clear();
            self.last_exit = Some(index);
            self.floor = index + 1;
            self.prior.push(None);
            return;
        }
        if matches!(
            op.kind,
            OpKind::ArmInstructionBegin { .. } | OpKind::ArmInstructionCommit { .. }
        ) {
            // The metadata lists the complete state for liveness. The checks
            // themselves write no general-purpose register.
            self.last_exit = Some(index);
            self.prior.push(None);
            return;
        }
        if exits {
            self.last_exit = Some(index);
        }
        let known = known_after(op, self, guest)
            .filter(|(dest, _)| guest.tracks(*dest))
            .map_or(KnownBits::UNKNOWN, |(_, known)| known);
        // The operations of the scalar subset need no list of their operands.
        let is_scalar = for_each_scalar_source(&op.kind, |&source| {
            self.registers.get_or_default(source).read = Some(index);
        });
        if is_scalar {
            debug_assert!(
                op.kind.source_vregs().iter().all(|&source| {
                    let facts = self.registers.get(source);
                    matches!(source, VReg::Imm(_))
                        || facts.is_some_and(|facts| facts.read == Some(index))
                }),
                "incomplete operands of {:?}",
                op.kind
            );
        } else {
            self.operands.clear();
            op.kind.append_source_vregs(&mut self.operands);
            for &source in &self.operands {
                self.registers.get_or_default(source).read = Some(index);
            }
        }
        if let Some((register, _)) = scalar_result(&op.kind) {
            debug_assert_eq!(op.kind.dests(), [register]);
            let floor = self.floor;
            let facts = self.registers.get_or_default(register);
            self.prior.push(Some(Prior {
                register,
                write: facts.write.filter(|write| *write >= floor),
                known: facts.known,
            }));
            facts.write = Some(index);
            facts.known = known;
            return;
        }
        self.prior.push(None);
        self.operands.clear();
        op.kind.append_dests(&mut self.operands);
        for &dest in &self.operands {
            let facts = self.registers.get_or_default(dest);
            facts.write = Some(index);
            facts.known = KnownBits::UNKNOWN;
        }
        // Loads are the only other operations with known bits.
        if let [dest] = *self.operands {
            self.registers.get_or_default(dest).known = known;
        }
    }

    /// Index of the operation that wrote `register` last.
    pub(in crate::optimize) fn definition_index(&self, register: VReg) -> Option<usize> {
        self.last_write(register)
            .filter(|index| *index >= self.floor)
    }

    fn last_write(&self, register: VReg) -> Option<usize> {
        self.registers.get(register)?.write
    }

    /// Index of the operation whose value of `register` the operation at
    /// `index` read.
    pub(super) fn definition_index_at(&self, register: VReg, index: usize) -> Option<usize> {
        /// Writes of one register that a query walks back over.
        const MAX_WRITES: usize = 16;
        let mut write = self.definition_index(register)?;
        for _ in 0..MAX_WRITES {
            if write < index {
                return Some(write);
            }
            let prior = self.prior.get(write).copied().flatten()?;
            if prior.register != register {
                return None;
            }
            write = prior.write?;
        }
        None
    }

    /// Whether `register` still holds the value that the operation at `index`
    /// read. An operation that overwrites its own source changes it. Status
    /// flags and system registers change without a write to their name, so
    /// nothing is known about them.
    pub(in crate::optimize) fn unchanged_since(&self, register: VReg, index: usize) -> bool {
        let keeps_its_value = matches!(register, VReg::Imm(_)) || holds_plain_value(register);
        keeps_its_value
            && index >= self.floor
            && self.last_write(register).is_none_or(|write| write < index)
    }

    /// Whether the operation at `index` can be dropped once the next operation
    /// stops reading its result in `register`: nothing after it read the
    /// register, and the interpreter cannot take over between the two.
    pub(in crate::optimize) fn is_private_since(&self, register: VReg, index: usize) -> bool {
        self.registers
            .get(register)
            .and_then(|facts| facts.read)
            .is_none_or(|read| read <= index)
            && self.last_exit.is_none_or(|exit| exit < index)
    }

    /// Let the result of the operation at `index` move from its register to
    /// `stand_in`, so that the register holds its previous value again.
    /// Returns the facts that [`Self::restore_result`] needs.
    pub(super) fn withdraw_result(&mut self, index: usize, stand_in: VReg) -> Option<Prior> {
        let prior = self.prior.get(index).copied().flatten()?;
        let facts = self.registers.get_or_default(prior.register);
        let result = Prior {
            register: prior.register,
            write: Some(index),
            known: facts.known,
        };
        facts.write = prior.write;
        facts.known = prior.known;
        let moved = RegisterFacts {
            write: result.write,
            read: None,
            known: result.known,
        };
        self.registers.insert(stand_in, moved);
        Some(result)
    }

    /// Undo [`Self::withdraw_result`].
    pub(super) fn restore_result(&mut self, result: Prior, stand_in: VReg) {
        self.forget(stand_in);
        let facts = self.registers.get_or_default(result.register);
        facts.write = result.write;
        facts.known = result.known;
    }

    /// Drop every fact about `register`.
    pub(super) fn forget(&mut self, register: VReg) {
        self.registers.remove(register);
    }
}

/// The view that a rule has of the operations before the one it rewrites.
#[derive(Clone, Copy)]
pub(in crate::optimize) struct Scope<'a> {
    /// Operations before the current one, already rewritten.
    pub(in crate::optimize) ops: &'a [SmirOp],
    pub(in crate::optimize) facts: &'a Facts,
    pub(in crate::optimize) guest: Guest,
    /// Guest PC of the current operation.
    pub(in crate::optimize) pc: GuestAddr,
}

/// The operation that defined a register.
#[derive(Clone, Copy)]
pub(in crate::optimize) struct Definition<'a> {
    pub(in crate::optimize) index: usize,
    pub(in crate::optimize) kind: &'a OpKind,
}

impl<'a> Scope<'a> {
    pub(in crate::optimize) fn known(&self, register: VReg) -> KnownBits {
        self.facts.known(register)
    }

    /// Value of the low `width` bits of `register`, when all are known.
    pub(in crate::optimize) fn constant(&self, register: VReg, width: OpWidth) -> Option<u64> {
        self.known(register).value(width.mask())
    }

    /// Value of the low `width` bits of a register or immediate operand.
    pub(in crate::optimize) fn operand_constant(
        &self,
        operand: &SrcOperand,
        width: OpWidth,
    ) -> Option<u64> {
        match operand {
            SrcOperand::Reg(register) => self.constant(*register, width),
            SrcOperand::Imm(value) | SrcOperand::Imm64(value) => Some(*value as u64 & width.mask()),
            SrcOperand::Shifted { .. } | SrcOperand::Extended { .. } => None,
        }
    }

    /// The operation whose result is the low `width` bits of `register`.
    ///
    /// The result may be wider than `width`. Rules that depend on discarded
    /// upper bits, such as right shifts, compare the widths themselves.
    pub(in crate::optimize) fn definition(
        &self,
        register: VReg,
        width: OpWidth,
    ) -> Option<Definition<'a>> {
        self.definition_from(self.facts.definition_index(register), register, width)
    }

    /// The definition of the value that the operation at `reader` read from
    /// `register`.
    pub(super) fn definition_before(
        &self,
        reader: usize,
        register: VReg,
        width: OpWidth,
    ) -> Option<Definition<'a>> {
        let index = self.facts.definition_index_at(register, reader);
        self.definition_from(index, register, width)
    }

    /// Value of the low `width` bits that `definition` read from `register`.
    pub(super) fn constant_operand_of(
        &self,
        definition: Definition<'_>,
        register: VReg,
        width: OpWidth,
    ) -> Option<u64> {
        self.facts
            .unchanged_since(register, definition.index)
            .then(|| self.constant(register, width))
            .flatten()
    }

    fn definition_from(
        &self,
        index: Option<usize>,
        register: VReg,
        width: OpWidth,
    ) -> Option<Definition<'a>> {
        if !self.guest.tracks(register) {
            return None;
        }
        let index = index?;
        let op = self.ops.get(index)?;
        let (dest, result_width) = scalar_result(&op.kind)?;
        (dest == register && result_width.bits() >= width.bits() && has_plain_operands(op))
            .then_some(Definition {
                index,
                kind: &op.kind,
            })
    }

    /// Whether the current operation may read `register` in place of the result
    /// of the operation at `index`.
    ///
    /// Outside RISC-V, a virtual register stays inside the guest instruction
    /// that defines it: the lowerers fuse exact sequences whose temporaries
    /// must be private.
    pub(in crate::optimize) fn reusable(&self, register: VReg, index: usize) -> bool {
        if !self.facts.unchanged_since(register, index) {
            return false;
        }
        match register {
            VReg::Imm(_) => true,
            VReg::Virtual(_) => {
                self.guest.shares_temporaries()
                    || self
                        .facts
                        .definition_index(register)
                        .and_then(|definition| self.ops.get(definition))
                        .is_some_and(|op| op.guest_pc == self.pc)
            }
            VReg::Arch(_) => self.guest.tracks(register) && self.guest.may_introduce(register),
        }
    }

    /// `register`, when the current operation may read it in place of the
    /// result of `definition`.
    pub(in crate::optimize) fn reuse(
        &self,
        register: VReg,
        definition: Definition<'_>,
    ) -> Option<VReg> {
        self.reusable(register, definition.index)
            .then_some(register)
    }
}

/// Whether `op` reads and overwrites `register`.
pub(super) fn updates_in_place(op: &SmirOp, register: VReg) -> bool {
    scalar_result(&op.kind).is_some_and(|(dest, _)| dest == register)
        && reads_register(&op.kind, register)
}
