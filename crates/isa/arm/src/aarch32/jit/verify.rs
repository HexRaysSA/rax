//! Comparison of native code with the interpreter (`RAX_JIT_VERIFY`).

use super::rehearsal::{RehearsedState, StoredByte, rehearse};
use super::{DataUse, PAGE_SIZE, RegionEnv};
use std::collections::HashMap;

/// The addresses and the first four bytes of the instructions that the trial
/// ran, the last ones only if there are many.
fn executed_code<E: RegionEnv>(
    env: &mut E,
    states: &[RehearsedState],
    start: u32,
    executed: usize,
) -> String {
    /// Instructions that are listed.
    const LISTED: usize = 16;
    let first = executed.saturating_sub(LISTED);
    let addresses = std::iter::once(start).chain(states.iter().map(|state| state.regs[15]));
    let mut listing = String::new();
    for address in addresses.take(executed).skip(first) {
        let bytes: Option<Vec<u8>> = (0..4)
            .map(|offset| env.peek(address.wrapping_add(offset)))
            .collect();
        listing.push_str(&format!("{address:x}: {bytes:02x?}  "));
    }
    listing
}

/// A trial of the instructions that native code runs next, up to one that it
/// hands to the interpreter or up to the end of its budget.
pub(super) struct Trial {
    /// The state after each instruction.
    states: Vec<RehearsedState>,
    /// The address of the first instruction.
    start: u32,
    /// The budget of native code at the start.
    budget: i32,
}

impl Trial {
    /// Makes a trial of the `budget` instructions after the current state, if
    /// the environment allows one.
    pub(super) fn begin<E: RegionEnv>(env: &mut E, budget: i32) -> Option<Self> {
        let instructions = u32::try_from(budget).ok()?;
        let start = env.cpu().regs[15];
        let states = rehearse(env, instructions)?;
        Some(Trial {
            states,
            start,
            budget,
        })
    }

    /// Compares the current state with that of the trial, once native code
    /// has `budget` instructions left. Returns the number of instructions
    /// that led to it, or 0 if the trial ended before.
    ///
    /// # Panics
    ///
    /// Panics when native code and the interpreter disagree.
    pub(super) fn compare<E: RegionEnv>(&self, env: &mut E, budget: i32) -> u64 {
        let executed = usize::try_from(self.budget - budget).unwrap_or(0);
        if compare(env, &self.states, self.start, executed) {
            executed as u64
        } else {
            0
        }
    }
}

/// Whether the address of a stored byte still leads to it. It does not if a
/// later instruction of the trial has changed the translation tables. The
/// store was right nevertheless, because the TLB has the old translation until
/// an instruction ends it, which no trial contains.
fn is_at_its_address<E: RegionEnv>(env: &mut E, byte: StoredByte) -> bool {
    let offset = byte.address % PAGE_SIZE as u32;
    env.ram_page(byte.address - offset, DataUse::LOAD)
        .is_some_and(|page| page.addr() + offset as usize == byte.host)
}

/// Checks the state after `executed` instructions from `start`. Returns
/// `false` if the trial ended before them.
fn compare<E: RegionEnv>(
    env: &mut E,
    states: &[RehearsedState],
    start: u32,
    executed: usize,
) -> bool {
    if executed == 0 {
        return true;
    }
    let Some(expected) = states.get(executed - 1) else {
        return false;
    };
    let actual = RehearsedState::new(env.cpu(), expected.stores.clone());
    if actual != *expected {
        let path = executed_code(env, states, start, executed);
        panic!(
            "RAX_JIT_VERIFY A32: state after {executed} instructions from {start:#x} differs\n  \
             code:        {path}\n  interpreter: {expected:x?}\n  native:      {actual:x?}"
        );
    }
    // The last value of each byte.
    let stored: HashMap<usize, StoredByte> = states[..executed]
        .iter()
        .flat_map(|state| state.stores.iter().map(|&byte| (byte.host, byte)))
        .collect();
    for byte in stored.into_values() {
        let StoredByte { address, value, .. } = byte;
        let actual = env.peek(address);
        assert!(
            actual == Some(value) || !is_at_its_address(env, byte),
            "RAX_JIT_VERIFY A32: memory at {address:#x} after {executed} instructions from \
             {start:#x} differs: interpreter {value:#x}, native {actual:x?}"
        );
    }
    true
}
