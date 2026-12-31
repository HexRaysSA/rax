//! Loads with the host address that the last accesses let expect.
//!
//! A load that decides a branch uses the last distance between guest and host
//! addresses of its base register before the entry of the fast TLB has arrived,
//! and compares both while the load is under way. The other loads wait for the
//! entry. See [`crate::optimize::deciding_loads`].
//!
//! The comparison precedes the load, so a wrong distance has no effect. Code out
//! of line replaces it and counts the mistake, because the runtime compiles a
//! program with many of them again without these loads.

use super::Engine;
use super::analysis::{Guest, guest_register};
use super::masm::{Alu, Cc, Gpr, Masm};
use crate::abi::riscv::registers::RiscVGuestRegs as Regs;
use crate::ir::types::{Address, VReg};

/// `sp`, whose accesses seldom decide a branch that is hard to guess.
const STACK_POINTER: usize = 2;

/// The register that selects the object of most accesses to `address`.
fn object_register(address: &Address) -> Option<VReg> {
    match *address {
        Address::Direct(base) | Address::BaseOffset { base, .. } => Some(base),
        Address::BaseIndexScale { base, index, .. } => Some(base.unwrap_or(index)),
        _ => None,
    }
}

impl<M: Masm> Engine<'_, M> {
    /// Offset in the state of the distance that an access to `address` expects, if
    /// one of the loads at `positions` of the current block decides a branch.
    pub(super) fn expected_distance(
        &self,
        mut positions: impl Iterator<Item = usize>,
        address: &Address,
    ) -> Option<i32> {
        let block = self.func.blocks[self.block].id;
        if !positions.any(|position| self.deciding.contains(&(block, position))) {
            return None;
        }
        let number = match guest_register(object_register(address)?) {
            Some(Guest::Int(number)) if number < 32 => number,
            _ => 0,
        };
        (number != STACK_POINTER).then_some(Regs::DISTANCES_OFFSET + 8 * number as i32)
    }

    /// Replace `addend`, the distance in the entry of the TLB, by the expected one
    /// from `slot`. The result is `T1`. Changes `T2` out of line.
    pub(super) fn expect_distance(&mut self, slot: i32, addend: Gpr) -> Gpr {
        let resume = self.m.new_label();
        let other = self.cold(move |e| {
            e.m.mov(M::T1, addend);
            e.m.store(M::T1, M::STATE, slot, 8);
            let mistakes = Regs::DISTANCE_MISTAKES_OFFSET;
            e.m.load(M::T2, M::STATE, mistakes, 8, false);
            e.m.alu_imm(Alu::Add, true, M::T2, M::T2, 1);
            e.m.store(M::T2, M::STATE, mistakes, 8);
            e.m.jump(resume);
            Ok(())
        });
        self.m.load(M::T1, M::STATE, slot, 8, false);
        self.m.cmp(true, addend, M::T1);
        self.m.jump_if(Cc::Ne, other);
        self.m.bind(resume);
        M::T1
    }
}
