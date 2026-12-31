//! Calls and returns of recursive procedures inside a region.
//!
//! A return compares its target with the return addresses of the calls in the
//! region. The host guesses these branches from those in front of the return, and
//! guesses badly for a procedure that has gone through a tree of calls since its
//! own. The region compiler names the calls of such procedures. They are call
//! instructions of the host, which then knows where the return goes.
//!
//! A return finds its place in a table. If the target has none, or if a request
//! waits and one of the places closes a loop, it goes on with the comparisons,
//! whose edges poll the runtime.

use std::collections::HashMap;

use super::Engine;
use super::masm::{Label, Masm};
use crate::ir::types::{BlockId, VReg};
use crate::ir::{SmirBlock, SmirFunction, Terminator};
use crate::lower::LowerError;
use crate::lower::cross::riscv::lowerer::RegionOptions;

/// The code behind a call instruction of the host.
struct Place {
    label: Label,
    /// The block at the return address of the guest.
    continuation: BlockId,
    is_bound: bool,
}

/// The places to which recursive procedures return, by the guest address.
#[derive(Default)]
pub(super) struct HostCalls {
    places: HashMap<u64, Place>,
}

/// Guest address behind the call of a recursive procedure at the end of `block`.
fn return_address(block: &SmirBlock, options: &RegionOptions) -> Option<u64> {
    let pc = block.ops.last()?.guest_pc;
    options.recursive_calls.get(&pc).copied()
}

/// Whether `block` calls a recursive procedure or returns from one. A loop with
/// such a block is no loop with many iterations, and it can be entered behind each
/// call.
pub(super) fn ends_with_host_call(
    block: &SmirBlock,
    func: &SmirFunction,
    options: &RegionOptions,
) -> bool {
    if options.recursive_calls.is_empty() {
        return false;
    }
    let is_place = |&target: &BlockId| {
        func.get_block(target).is_some_and(|target| {
            let mut places = options.recursive_calls.values();
            places.any(|&address| address == target.guest_pc)
        })
    };
    match &block.terminator {
        Terminator::IndirectBranch {
            possible_targets, ..
        } if possible_targets.iter().any(is_place) => true,
        _ => return_address(block, options).is_some(),
    }
}

impl HostCalls {
    pub fn new<M: Masm>(m: &mut M, func: &SmirFunction, options: &RegionOptions) -> Self {
        let mut calls = Self::default();
        if options.recursive_calls.is_empty() || !options.exits.exact_budget {
            return calls;
        }
        let behind: Vec<u64> = func
            .blocks
            .iter()
            .filter_map(|block| return_address(block, options))
            .collect();
        for block in &func.blocks {
            let Terminator::IndirectBranch {
                possible_targets, ..
            } = &block.terminator
            else {
                continue;
            };
            for &continuation in possible_targets {
                let Some(target) = func.get_block(continuation) else {
                    continue;
                };
                if behind.contains(&target.guest_pc) {
                    calls
                        .places
                        .entry(target.guest_pc)
                        .or_insert_with(|| Place {
                            label: m.new_label(),
                            continuation,
                            is_bound: false,
                        });
                }
            }
        }
        calls
    }
}

impl<'a, M: Masm> Engine<'a, M> {
    /// Lower the jump at the end of `block` to `target` as a call of the host.
    /// Returns `false` if it is no call of a recursive procedure, or if no return
    /// comes back to it.
    pub(super) fn lower_host_call(
        &mut self,
        block: &SmirBlock,
        target: BlockId,
        next: Option<BlockId>,
    ) -> Result<bool, LowerError> {
        let Some(address) = return_address(block, self.options) else {
            return Ok(false);
        };
        let place = match self.host_calls.places.get(&address) {
            Some(place) if !place.is_bound => place,
            _ => return Ok(false),
        };
        let (label, continuation) = (place.label, place.continuation);
        // These edges have code that belongs to the block in front of them.
        if self.counts_iterations(target) || self.counts_iterations(continuation) {
            return Ok(false);
        }

        if let Some(&pc) = self.options.backedges.get(&(block.id, target)) {
            self.emit_backedge_check(pc)?;
        }
        let procedure = self.block_label(target)?;
        self.m.call(procedure);
        self.m.bind(label);
        if let Some(place) = self.host_calls.places.get_mut(&address) {
            place.is_bound = true;
        }
        self.continue_at(continuation, next)?;
        Ok(true)
    }

    /// Return to one of the calls of the host behind which `likely` are. Falls
    /// through when the address in `target` belongs to none.
    pub(super) fn emit_host_return(
        &mut self,
        from: BlockId,
        target: VReg,
        likely: &[BlockId],
    ) -> Result<(), LowerError> {
        let mut places = Vec::new();
        let mut closes_loop = false;
        for &candidate in likely {
            let Some(block) = self.func.get_block(candidate) else {
                continue;
            };
            if let Some(place) = self.host_calls.places.get(&block.guest_pc) {
                places.push((block.guest_pc, place.label));
                closes_loop |= self.options.backedges.contains_key(&(from, candidate));
            }
        }
        // The host guesses a single place without help.
        if places.len() < 2 {
            return Ok(());
        }

        let compare = self.m.new_label();
        if closes_loop {
            self.emit_request_test(compare);
        }
        let address = self.value(target, M::T0)?;
        self.m.return_to(address, &places);
        self.m.bind(compare);
        Ok(())
    }
}
