//! Calls and returns inside a linked region.
//!
//! A return can compare its target with the return address of each call and branch
//! to the equal one. The host guesses the direction of each comparison, and it
//! learns where a function returns from the branches in front of the return. A
//! recursive function has gone through whole subtrees since the call, and the
//! guesses are mostly wrong.
//!
//! The calls of such a function are therefore `BL` instructions, and its returns
//! `RET` instructions. The region compiler chooses them. The host remembers the
//! calls and knows the target of a `RET` in advance. A table behind the code has
//! the address behind the `BL` for each return address of the guest. A return
//! looks its target up and continues there if the entry is the one of this target.
//! Otherwise it goes on with the comparisons, which lead out of the region.
//!
//! A place in front of the return can close a loop, so a return also looks whether
//! the retirement limit covers another pass, and leaves the rest to the loop edges
//! behind its comparisons.
//!
//! None of this changes NZCV.

use crate::hash::FastHashMap;
use crate::ir::SmirBlock;
use crate::ir::types::{ArchReg, ArmReg, BlockId, OpWidth, VReg};
use crate::lower::LowerError;
use crate::lower::return_table::{ENTRY_BYTES, TableIndex};

use super::linked::LINK;
use super::state_regs::A64OperandBacking;
use super::{Aarch64Lowerer, BranchFixup, BranchFixupKind};

/// A call of a function that returns to several places in the region.
#[derive(Clone, Copy, Debug)]
pub struct A64Call {
    /// Guest address of the function.
    pub function: u64,
    /// Guest address behind the call.
    pub return_pc: u64,
    /// The block at `return_pc`.
    pub continuation: BlockId,
}

/// A return of a function to one of its calls in the region.
#[derive(Clone, Copy, Debug)]
pub struct A64Return {
    /// [`A64Call::function`].
    pub function: u64,
    /// What the instruction branches to.
    pub target: VReg,
}

/// The calls and returns of the region that is being lowered.
#[derive(Default)]
pub(super) struct LinkedCalls {
    /// Where native code continues behind the call at the end of a block.
    ends: FastHashMap<BlockId, usize>,
    /// The `ADR` of each return with the function that returns, and the index into
    /// its table.
    returns: Vec<(usize, u64, TableIndex, u8)>,
}

impl Aarch64Lowerer {
    /// Whether the calls of functions with several return places are `BL`
    /// instructions. Their returns need two registers besides `X30`.
    fn has_linked_calls(&self) -> bool {
        self.linked
            .as_ref()
            .is_some_and(|linked| linked.has_scratches(2))
    }

    /// Lower the branch from `source` to the function that it calls. Returns
    /// `false` if this is no call, or an ordinary branch does.
    pub(super) fn lower_linked_call(
        &mut self,
        source: BlockId,
        target: BlockId,
    ) -> Result<bool, LowerError> {
        let linked = self.linked.as_ref();
        let Some(&call) = linked.and_then(|linked| linked.region.calls.get(&source)) else {
            return Ok(false);
        };
        // The edges that end an iteration of a loop with a second copy, and those to
        // its start, have code of their own.
        let has_own_code =
            self.page_edge(target).is_some() || self.starts_page_loop(call.continuation);
        if !self.has_linked_calls() || has_own_code {
            return Ok(false);
        }

        if let Some(&resume_pc) = self.native_exit_edges.get(&(source, target)) {
            self.emit_loop_check(&[], None, resume_pc)?;
        }
        let offset = self.code.position();
        self.emit(0x9400_0000); // bl <target>
        self.branch_fixups.push(BranchFixup {
            offset,
            target,
            kind: BranchFixupKind::Call,
        });
        let end = self.code.position();
        if let Some(linked) = &mut self.linked {
            linked.calls.ends.insert(source, end);
        }
        self.emit_branch_placeholder(call.continuation);
        Ok(true)
    }

    /// Return from a function to one of its calls in the region, if `block` ends
    /// with such an instruction. Native code continues behind this if the target is
    /// another address, or if a loop edge has to look for its limit first.
    pub(super) fn emit_linked_return(&mut self, block: &SmirBlock) -> Result<(), LowerError> {
        let linked = self.linked.as_ref();
        let found = linked.and_then(|linked| linked.region.returns.get(&block.id).copied());
        let Some(A64Return { function, target }) = found else {
            return Ok(());
        };
        // The optimizer may have removed a temporary value.
        let is_defined = match target {
            VReg::Arch(ArchReg::Arm(ArmReg::X(_))) => true,
            VReg::Virtual(_) => block.ops.iter().any(|op| op.kind.dests().contains(&target)),
            _ => false,
        };
        let calls = self.calls_of(function);
        let addresses: Vec<u64> = calls.iter().map(|(_, call)| call.return_pc).collect();
        if !is_defined || !self.has_linked_calls() || addresses.len() < 2 {
            return Ok(());
        }
        let Some(index) = TableIndex::of(&addresses) else {
            return Ok(());
        };

        // A place with a lower number than the return closes a loop.
        let closes_loop = |(_, call): &(BlockId, A64Call)| call.continuation.0 <= block.id.0;
        let exhausted = if calls.iter().any(closes_loop) {
            Some(self.emit_limit_test()?)
        } else {
            None
        };

        let scratches = self.take_scratches(&[LINK], 2, true)?;
        let [entry, value] = [scratches.registers[0], scratches.registers[1]];
        let address = match self.resolve_hybrid_backing(target) {
            Some(A64OperandBacking::Phys(register)) => register,
            Some(backing) => {
                self.emit_load_backing(LINK, backing, 0)?;
                LINK
            }
            None => Self::gpr_arm_or_x86(target)?,
        };
        let table = self.code.position();
        self.emit(0); // adr entry, <table>
        let last_bit = index.shift + index.bits - 1;
        self.emit_bitfield(value, address, 0b10, index.shift, last_bit, OpWidth::W64)?;
        let scale = ENTRY_BYTES.trailing_zeros();
        self.emit_addsub_shifted(entry, entry, value, false, false, 0, scale, OpWidth::W64)?;
        // X30 is free for the distance unless it holds the address.
        let distance = if address == LINK { value } else { LINK };
        if distance == LINK {
            // ldp value, distance, [entry]
            let [rt, rt2, rn] = [value, distance, entry].map(u32::from);
            self.emit(0xa940_0000 | rt2 << 10 | rn << 5 | rt);
        } else {
            self.emit_ldst_unsigned(value, entry, 3, 0b01, 0);
        }
        self.emit_logic_reg_n(value, value, address, 0b10, false, OpWidth::W64)?; // eor
        let other = self.code.position();
        self.emit(0xb500_0000 | u32::from(value)); // cbnz value, <other>
        if distance != LINK {
            self.emit_ldst_unsigned(distance, entry, 3, 0b01, 1);
        }
        self.emit_addsub_reg(entry, entry, distance, false, false, OpWidth::W64)?;
        self.emit(0xd65f_0000 | u32::from(entry) << 5); // ret entry
        self.patch_compare_branch_to_current(other, value, true)?;
        self.release_scratches(&scratches);
        if let Some((site, register)) = exhausted {
            self.patch_test_branch_to_current(site, register, 63, true)?;
        }
        if let Some(linked) = &mut self.linked {
            linked.calls.returns.push((table, function, index, entry));
        }
        Ok(())
    }

    /// The calls of `function` in the order of their addresses.
    fn calls_of(&self, function: u64) -> Vec<(BlockId, A64Call)> {
        let calls = self.linked.iter().flat_map(|linked| &linked.region.calls);
        let mut calls: Vec<(BlockId, A64Call)> = calls
            .filter(|(_, call)| call.function == function)
            .map(|(&block, &call)| (block, call))
            .collect();
        calls.sort_unstable_by_key(|(_, call)| call.return_pc);
        calls.dedup_by_key(|(_, call)| call.return_pc);
        calls
    }

    /// Emit the tables of the returns behind the code.
    pub(super) fn emit_return_tables(&mut self) -> Result<(), LowerError> {
        const NOP: u32 = 0xd503_201f;

        let Some(linked) = &mut self.linked else {
            return Ok(());
        };
        let LinkedCalls { ends, returns } = std::mem::take(&mut linked.calls);
        let mut tables: FastHashMap<u64, usize> = FastHashMap::default();
        for (site, function, index, register) in returns {
            let table = match tables.get(&function) {
                Some(&table) => table,
                None => {
                    while self.code.position() % ENTRY_BYTES != 0 {
                        self.emit(NOP);
                    }
                    let table = self.code.position();
                    self.emit_return_table(function, index, &ends);
                    tables.insert(function, table);
                    table
                }
            };
            let distance = table - site;
            if distance >= 1 << 20 {
                return Err(LowerError::RelocationOutOfRange {
                    offset: site,
                    target: table,
                });
            }
            // adr register, <table>
            let word = 0x1000_0000 | (distance as u32 / 4) << 5 | u32::from(register);
            self.code.patch_u32(site, word);
        }
        Ok(())
    }

    fn emit_return_table(
        &mut self,
        function: u64,
        index: TableIndex,
        ends: &FastHashMap<BlockId, usize>,
    ) {
        let calls = self.calls_of(function);
        let places = calls
            .iter()
            .filter_map(|(block, call)| Some((call.return_pc, *ends.get(block)?)));
        for value in index.entries(self.code.position(), places).concat() {
            self.emit(value as u32);
            self.emit((value >> 32) as u32);
        }
    }
}
