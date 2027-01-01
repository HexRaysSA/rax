//! Accesses of a block that share one address translation.
//!
//! The first access of a run translates the whole range that the run touches and
//! keeps the host address of its lowest byte in a temporary. The accesses behind
//! it add a constant to this address. The temporary holds [`NO_ADDRESS`] when
//! the range crosses a page or the page has no entry, and every access then
//! translates its own address out of line. A callback can change the
//! translations and leaves [`NO_ADDRESS`] as well.

use super::Engine;
use super::masm::{Alu, Cc, Gpr, Label, Masm};
use super::recent_pages::{Extent, Operand};
use crate::ir::SmirBlock;
use crate::ir::ops::OpKind;
use crate::ir::types::{Address, MemWidth};
use crate::lower::LowerError;
use crate::lower::runs::{BlockRuns, lowest_address};

/// Stands for a missing translation. Addresses of the host process are positive
/// as signed numbers.
const NO_ADDRESS: u64 = u64::MAX;

/// A run whose range has been translated.
#[derive(Clone, Copy, Debug)]
pub(super) struct ActiveRun {
    run: usize,
    host: Gpr,
    /// The guard of a page loop translated the address, so that no access needs
    /// a check and no callback of the loop ends the translation.
    lasts: bool,
}

/// Host address of an access that shares a translation.
pub(super) struct Shared {
    pub base: Gpr,
    pub offset: i32,
    /// The path without a translation continues here, behind the access and
    /// everything that depends on it.
    pub done: Label,
}

/// The runs of `block`.
pub(super) fn block_runs(block: &SmirBlock) -> BlockRuns {
    BlockRuns::new(block, ends_runs)
}

/// Whether no run contains accesses on both sides of `kind`. The other
/// operations work on registers they name, or have callbacks that end the
/// translation.
fn ends_runs(kind: &OpKind) -> bool {
    match kind {
        OpKind::Load { .. }
        | OpKind::RvFp { .. }
        | OpKind::RvIntCrypto { .. }
        | OpKind::DivU { .. }
        | OpKind::DivS { .. } => false,
        // CBO.ZERO writes the block that contains the address.
        OpKind::Store { width, .. } => *width == MemWidth::B64,
        OpKind::RvVector { .. } => true,
        _ => kind.reads_memory() || kind.writes_memory() || kind.has_side_effects(),
    }
}

impl<'a, M: Masm> Engine<'a, M> {
    /// Host address of the access to `address` at `position` in the current
    /// block, or `None` when the access translates its own address.
    ///
    /// `alone` performs the whole access with a translation of its own. It runs
    /// out of line and must leave the same compile-time state as the code
    /// between this call and [`Shared::done`].
    pub(super) fn shared_address(
        &mut self,
        position: usize,
        address: &Address,
        alone: impl FnOnce(&mut Self) -> Result<(), LowerError> + 'a,
    ) -> Result<Option<Shared>, LowerError> {
        let runs = &self.regions.runs[self.block];
        let Some(member) = runs.member(position) else {
            return Ok(None);
        };
        let run = runs.run(&member);
        let offset = member.offset as i32;
        let active = self.state.runs.iter().find(|a| a.run == member.run);
        if let Some(&ActiveRun { host, lasts, .. }) = active {
            let done = self.m.new_label();
            if lasts {
                return Ok(Some(Shared {
                    base: host,
                    offset,
                    done,
                }));
            }
            let missing = self.cold(move |e| {
                alone(e)?;
                e.m.jump(done);
                Ok(())
            });
            self.m.cmp_imm(true, host, 0);
            self.m.jump_if(Cc::Slt, missing);
            return Ok(Some(Shared {
                base: host,
                offset,
                done,
            }));
        }

        // One temporary stays available for the results in between.
        if position == run.last || self.state.free.len() < 2 {
            return Ok(None);
        }
        let Some(lowest) = lowest_address(address, &member) else {
            return Ok(None);
        };
        let Some(host) = self.state.free.pop() else {
            return Ok(None);
        };
        let stream = runs
            .positions(member.run)
            .map(|position| self.page_stream(position))
            .reduce(|a, b| if a == b { a } else { None })
            .flatten();
        self.state.runs.push(ActiveRun {
            run: member.run,
            host,
            lasts: stream.is_some(),
        });
        let (writes, bytes) = (run.writes, Extent::Range(run.span));
        let positions: Vec<_> = runs.positions(member.run).collect();
        let start = self.address(&lowest, host)?;
        let done = self.m.new_label();
        if let Some(stream) = stream {
            let addend = self.page_addend(stream, M::T1);
            self.m.alu(Alu::Add, true, host, start, addend);
            return Ok(Some(Shared {
                base: host,
                offset,
                done,
            }));
        }
        let lookup = self.lookup(positions.into_iter(), address);
        let missing = self.cold(move |e| {
            e.m.imm(host, NO_ADDRESS);
            alone(e)?;
            e.m.jump(done);
            Ok(())
        });
        let operand = Operand {
            address: start,
            bytes,
            writes,
        };
        let addend = self.translate(operand, lookup, missing);
        self.m.alu(Alu::Add, true, host, start, addend);
        Ok(Some(Shared {
            base: host,
            offset,
            done,
        }))
    }

    /// Return the temporaries of the runs whose last access is at `position`.
    pub(super) fn end_runs(&mut self, position: usize) {
        let runs = &self.regions.runs[self.block];
        let free = &mut self.state.free;
        self.state.runs.retain(|active| {
            let continues = runs.last(active.run) > position;
            if !continues {
                free.push(active.host);
            }
            continues
        });
    }

    /// Require a new translation for every active run whose translation a
    /// callback can end.
    pub(super) fn forget_translations(&mut self) {
        for active in self.state.runs.iter().filter(|active| !active.lasts) {
            self.m.imm(active.host, NO_ADDRESS);
        }
    }

    /// Host addresses that a call has to keep.
    pub(super) fn lasting_translations(&self) -> impl Iterator<Item = Gpr> + '_ {
        let runs = self.state.runs.iter().filter(|active| active.lasts);
        runs.map(|active| active.host)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::ops::SmirOp;
    use crate::ir::types::{ArchReg, BlockId, OpId, RiscVReg, SignExtend, VReg};

    #[test]
    fn a_cache_block_ends_the_runs() {
        let base = VReg::Arch(ArchReg::RiscV(RiscVReg::X(10)));
        let load = OpKind::Load {
            dst: VReg::Arch(ArchReg::RiscV(RiscVReg::X(5))),
            addr: Address::Direct(base),
            width: MemWidth::B8,
            sign: SignExtend::Zero,
        };
        let clear = OpKind::Store {
            src: VReg::Imm(0),
            addr: Address::Direct(base),
            width: MemWidth::B64,
        };
        let mut block = SmirBlock::new(BlockId(0), 0);
        for (index, kind) in [load.clone(), clear, load].into_iter().enumerate() {
            block.push_op(SmirOp::new(OpId(index as u16), index as u64 * 4, kind));
        }
        assert!(block_runs(&block).is_empty());
    }
}
