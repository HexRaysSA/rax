//! Code that rarely runs, placed behind the blocks of a function.

use crate::ir::types::BlockId;
use crate::lower::LowerError;
use crate::lower::x86_64::X86Cond;

use super::Aarch64X86_64Lowerer;
use super::homes::LiveTemporary;
use super::sequence::Renaming;
use super::translation::ActiveRun;

type ColdCode = Box<dyn FnOnce(&mut Aarch64X86_64Lowerer) -> Result<(), LowerError> + Send>;

/// A path that jumps leave the ordinary code for. It continues where the
/// ordinary code of the same operation ends.
pub(super) struct ColdPath {
    /// Displacements of the jumps to this path.
    entries: Vec<usize>,
    /// Position in the ordinary code at which it continues.
    resume: usize,
    block: BlockId,
    block_pc: u64,
    operation: usize,
    /// Registers of temporaries during the operation.
    temporaries: Vec<LiveTemporary>,
    /// Runs with a host address behind the operation.
    runs: Vec<ActiveRun>,
    renaming: Option<Renaming>,
    emit: ColdCode,
}

impl Aarch64X86_64Lowerer {
    /// Place the code from `emit` behind the function. The jumps with the
    /// displacements `entries` lead to it, and it continues at the current
    /// position, so this follows the ordinary code of an operation. RFLAGS does
    /// not hold NZCV in it.
    pub(super) fn emit_cold_path(
        &mut self,
        entries: Vec<usize>,
        emit: impl FnOnce(&mut Self) -> Result<(), LowerError> + Send + 'static,
    ) {
        if entries.is_empty() {
            return;
        }
        self.cold_paths.push(ColdPath {
            entries,
            resume: self.code.position(),
            block: self.block,
            block_pc: self.block_pc,
            operation: self.operation,
            temporaries: self.homes.temporaries(),
            runs: self.active_runs.clone(),
            renaming: self.renaming,
            emit: Box::new(emit),
        });
    }

    /// Emit the cold paths, including those that cold paths add.
    pub(super) fn emit_cold_paths(&mut self) -> Result<(), LowerError> {
        self.emitting_cold_path = true;
        let result = self.emit_queued_cold_paths();
        self.emitting_cold_path = false;
        result
    }

    fn emit_queued_cold_paths(&mut self) -> Result<(), LowerError> {
        while !self.cold_paths.is_empty() {
            for path in std::mem::take(&mut self.cold_paths) {
                let entries = self.emit_recent_misses(path.entries)?;
                self.patch_all_to_current(&entries)?;
                self.block = path.block;
                self.block_pc = path.block_pc;
                self.operation = path.operation;
                self.host_nzcv = None;
                self.homes.set_temporaries(path.temporaries);
                self.active_runs = path.runs;
                self.renaming = path.renaming;
                (path.emit)(self)?;
                self.emit_jump_to(path.resume)?;
            }
        }
        Ok(())
    }

    /// Replace each jump of a [`Self::emit_based_lookup`] in `entries` by the one
    /// of a lookup in the whole table, which is emitted here.
    fn emit_recent_misses(&mut self, entries: Vec<usize>) -> Result<Vec<usize>, LowerError> {
        entries
            .into_iter()
            .map(|entry| match self.recent_misses.remove(&entry) {
                Some(miss) => {
                    self.patch_rel32_to_current(entry)?;
                    self.emit_recent_miss(miss)
                }
                None => Ok(entry),
            })
            .collect()
    }

    /// Jump to an earlier position.
    pub(super) fn emit_jump_to(&mut self, position: usize) -> Result<(), LowerError> {
        let displacement = self.emit_jmp_placeholder();
        self.patch_rel32(displacement, position)
    }

    /// Emit a conditional jump and return the position of its displacement.
    pub(super) fn emit_jcc_placeholder(&mut self, cond: X86Cond) -> usize {
        self.asm().emit_jcc_rel32(cond, 0);
        self.code.position() - 4
    }

    /// Emit a jump and return the position of its displacement.
    pub(super) fn emit_jmp_placeholder(&mut self) -> usize {
        self.asm().emit_jmp_rel32(0);
        self.code.position() - 4
    }

    /// Let the jump or call with the given displacement lead to `target`.
    pub(super) fn patch_rel32(
        &mut self,
        displacement: usize,
        target: usize,
    ) -> Result<(), LowerError> {
        let distance = target as i64 - displacement as i64 - 4;
        let distance = i32::try_from(distance).map_err(|_| LowerError::RelocationOutOfRange {
            offset: displacement,
            target,
        })?;
        self.code.patch_i32(displacement, distance);
        Ok(())
    }

    pub(super) fn patch_rel32_to_current(&mut self, displacement: usize) -> Result<(), LowerError> {
        self.patch_rel32(displacement, self.code.position())
    }

    pub(super) fn patch_all_to_current(
        &mut self,
        displacements: &[usize],
    ) -> Result<(), LowerError> {
        for &displacement in displacements {
            self.patch_rel32_to_current(displacement)?;
        }
        Ok(())
    }
}
