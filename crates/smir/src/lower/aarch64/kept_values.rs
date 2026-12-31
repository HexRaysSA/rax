//! Values that stay in the scratch registers of a crowded region.
//!
//! An operation loads a guest register that its region leaves in the file into a
//! scratch register, or stores its result from one. The scratch register then holds
//! the value until something else takes it, so an operation that comes soon after
//! needs no load. The file has every value as well, for the exits and the callbacks.
//!
//! An operation takes the scratch register whose value the block reads last, and its
//! result can replace one of its own sources. Only computations use this. Accesses to
//! memory and everything that can call the runtime start and end without values.

use crate::ir::ops::{OpKind, SmirOp};
use crate::lower::LowerError;

use super::Aarch64Lowerer;
use super::linked::Scratches;
use super::state_regs::{A64OperandBacking, rewrite_a64_scalar_op_vregs};

/// The next read of a value that no instruction in the rest of the block reads.
const NEVER: usize = usize::MAX;

#[derive(Clone, Debug, Default)]
pub(super) struct KeptValues {
    /// Scratch registers and the place of their value in memory.
    values: Vec<(u8, A64OperandBacking)>,
    /// What the instructions of the block read, with their numbers in ascending order.
    reads: Vec<(usize, A64OperandBacking)>,
    /// The number of the current instruction.
    instruction: usize,
    /// Whether the current instruction leaves the other registers and places alone.
    only_computes: bool,
}

impl KeptValues {
    fn register(&self, place: A64OperandBacking) -> Option<u8> {
        let mut values = self.values.iter();
        let (register, _) = values.find(|&&(_, other)| other == place)?;
        Some(*register)
    }

    /// The number of the next instruction that reads the value at `place`.
    fn next_read(&self, place: A64OperandBacking) -> usize {
        let next = self
            .reads
            .iter()
            .find(|&&(instruction, other)| instruction > self.instruction && other == place);
        next.map_or(NEVER, |&(instruction, _)| instruction)
    }

    /// The number of the next instruction that reads the value in `register`.
    pub(super) fn next_read_of(&self, register: u8) -> usize {
        let values = self.values.iter().filter(|(held, _)| *held == register);
        let next = values.map(|&(_, place)| self.next_read(place)).min();
        next.unwrap_or(NEVER)
    }

    /// Something else is about to use `registers`.
    pub(super) fn drop_registers(&mut self, registers: &[u8]) {
        self.values.retain(|(held, _)| !registers.contains(held));
    }
}

/// An operand of a computation that has no host register of the same name.
#[derive(Clone, Copy, Debug)]
pub(super) struct PlacedOperand {
    pub(super) place: A64OperandBacking,
    pub(super) is_source: bool,
    pub(super) is_result: bool,
}

impl PlacedOperand {
    fn home(self) -> Option<u8> {
        match self.place {
            A64OperandBacking::Phys(home) => Some(home),
            _ => None,
        }
    }
}

/// The registers of the operands of one computation.
pub(super) struct Placement {
    pub(super) registers: Vec<u8>,
    scratches: Scratches,
}

impl Aarch64Lowerer {
    /// Note what the instructions of `ops` read, if their region is crowded.
    pub(super) fn begin_kept_values(&mut self, ops: &[SmirOp]) {
        if self.kept_values().is_none() {
            return;
        }
        let mut reads = Vec::new();
        let instructions = ops.chunk_by(|a, b| a.guest_pc == b.guest_pc);
        for (number, instruction) in instructions.enumerate() {
            for source in instruction.iter().flat_map(|op| op.kind.source_vregs()) {
                if self.is_non_physical_gpr(source)
                    && let Some(place) = self.resolve_hybrid_backing(source)
                {
                    reads.push((number, place));
                }
            }
        }
        if let Some(kept) = self.kept_values_mut() {
            *kept = KeptValues {
                reads,
                ..Default::default()
            };
        }
    }

    /// Note that the next operations are `ops`, those of the instruction with this number
    /// in the operations of [`Self::begin_kept_values`].
    pub(super) fn begin_kept_instruction(&mut self, number: usize, ops: &[SmirOp]) {
        if let Some(kept) = self.kept_values_mut() {
            kept.instruction = number;
            kept.only_computes = ops.iter().all(|op| is_computation(&op.kind));
            if !kept.only_computes {
                kept.values.clear();
            }
        }
    }

    /// The value at `place` is about to change.
    pub(super) fn drop_kept_place(&mut self, place: A64OperandBacking) {
        if let Some(kept) = self.kept_values_mut() {
            kept.values.retain(|&(_, other)| other != place);
        }
    }

    /// Take registers for `operands`, which have a place each, and load the sources.
    /// No register is one of `avoid`. If `can_replace`, the code of the computation
    /// permits a result in the register of any source.
    pub(super) fn place_operands(
        &mut self,
        operands: &[PlacedOperand],
        avoid: &[u8],
        can_replace: bool,
    ) -> Result<Placement, LowerError> {
        let mut registers: Vec<Option<u8>> =
            operands.iter().map(|operand| operand.home()).collect();
        let mut held = Vec::new();
        if let Some(kept) = self.kept_values() {
            for (register, operand) in registers.iter_mut().zip(operands) {
                if register.is_none() && operand.is_source {
                    *register = kept.register(operand.place);
                    held.extend(*register);
                }
            }
        }
        self.hold_scratches(&held);

        let is_open = |registers: &[Option<u8>], position: usize| registers[position].is_none();
        let loaded: Vec<usize> = (0..operands.len())
            .filter(|&position| is_open(&registers, position) && operands[position].is_source)
            .collect();
        let results: Vec<usize> = (0..operands.len())
            .filter(|&position| is_open(&registers, position) && !operands[position].is_source)
            .collect();
        let replaced = match results[..] {
            [_] if can_replace => self.replaced_source(operands, avoid, loaded.len()),
            _ => None,
        };
        let own_results = if replaced.is_some() { 0 } else { results.len() };
        let mut scratches = self.take_scratches(avoid, loaded.len() + own_results, false)?;
        for (&position, &register) in loaded.iter().chain(&results).zip(&scratches.registers) {
            registers[position] = Some(register);
        }
        if let (Some(source), [result]) = (replaced, &results[..]) {
            registers[*result] = registers[source];
        }
        scratches.registers.extend(held);
        let registers = registers.into_iter().collect::<Option<Vec<u8>>>();
        let registers = registers.ok_or_else(|| LowerError::UnsupportedOp {
            op: format!("AArch64 registers for {operands:?}"),
        })?;

        let stack_bytes = scratches.stack_bytes();
        for &position in &loaded {
            self.emit_load_backing(registers[position], operands[position].place, stack_bytes)?;
        }
        Ok(Placement {
            registers,
            scratches,
        })
    }

    /// The source whose register the result of a computation should replace, which loads
    /// `loaded` sources: the one that is read last, unless a scratch register is free
    /// whose value is read even later.
    fn replaced_source(
        &self,
        operands: &[PlacedOperand],
        avoid: &[u8],
        loaded: usize,
    ) -> Option<usize> {
        let next_read = |place| {
            self.kept_values()
                .map_or(NEVER, |kept| kept.next_read(place))
        };
        let (next, source) = operands
            .iter()
            .enumerate()
            .filter(|(_, operand)| operand.is_source && operand.home().is_none())
            .map(|(position, operand)| (next_read(operand.place), position))
            .max()?;
        let free = self.free_scratches(avoid);
        let own = free.get(loaded).map(|&register| {
            self.kept_values()
                .map_or(NEVER, |kept| kept.next_read_of(register))
        });
        own.is_none_or(|own| own < next).then_some(source)
    }

    /// Store the results of a computation and release its registers. Those that were free
    /// before keep their values.
    pub(super) fn release_operands(
        &mut self,
        operands: &[PlacedOperand],
        placement: &Placement,
    ) -> Result<(), LowerError> {
        let stack_bytes = placement.scratches.stack_bytes();
        // The results come first: a source can have had the register or the place of one.
        let (results, sources): (Vec<_>, Vec<_>) = operands
            .iter()
            .zip(&placement.registers)
            .map(|(operand, &register)| (operand.is_result, (register, operand.place)))
            .partition(|&(is_result, _)| is_result);
        for &(_, (register, place)) in &results {
            self.emit_store_backing(register, place, stack_bytes)?;
        }
        self.release_scratches(&placement.scratches);

        let mut values: Vec<(u8, A64OperandBacking)> = Vec::new();
        for (_, (register, place)) in results.into_iter().chain(sources) {
            let is_new =
                |&(other, held): &(u8, A64OperandBacking)| other != register && held != place;
            if self.is_lasting_scratch(register) && values.iter().all(is_new) {
                values.push((register, place));
            }
        }
        if let Some(kept) = self.kept_values_mut() {
            kept.drop_registers(&placement.registers);
            if kept.only_computes {
                kept.values.extend(values);
            }
        }
        Ok(())
    }
}

/// Whether the code for `kind` changes nothing but the flags and its operands, apart from
/// scratch registers that it takes with [`Aarch64Lowerer::take_scratches`] or restores.
fn is_computation(kind: &OpKind) -> bool {
    !matches!(kind, OpKind::ArmRuntime(_))
        && rewrite_a64_scalar_op_vregs(&mut kind.clone(), &|register| register)
}

#[cfg(test)]
mod tests {
    use super::*;

    const X1: A64OperandBacking = A64OperandBacking::StateSlot(8);
    const X2: A64OperandBacking = A64OperandBacking::StateSlot(16);

    #[test]
    fn the_next_read_of_a_value_is_in_a_later_instruction() {
        let mut kept = KeptValues {
            values: vec![(9, X1), (10, X2)],
            reads: vec![(0, X1), (0, X2), (2, X1), (5, X2)],
            ..Default::default()
        };
        assert_eq!([9, 10, 11].map(|r| kept.next_read_of(r)), [2, 5, NEVER]);
        kept.instruction = 2;
        assert_eq!([9, 10, 11].map(|r| kept.next_read_of(r)), [NEVER, 5, NEVER]);
    }

    #[test]
    fn a_taken_register_holds_no_value() {
        let mut kept = KeptValues {
            values: vec![(9, X1), (10, X2)],
            ..Default::default()
        };
        assert_eq!(kept.register(X1), Some(9));
        kept.drop_registers(&[9, 11]);
        assert_eq!([X1, X2].map(|place| kept.register(place)), [None, Some(10)]);
    }
}
