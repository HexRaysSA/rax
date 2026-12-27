//! LR and SC.
//!
//! An SC that follows its LR without another memory access in between runs as
//! a compare-and-swap with the value that LR loaded. No instruction between
//! the two shows whether LR read memory at its place or directly before the SC,
//! so a store by another agent that the comparison misses, because it wrote the
//! same value or a later one restored it, counts as older than the LR.
//!
//! The argument ends at the next memory access and where the region is left.
//! The open reservation is then settled: the runtime reserves the address
//! itself if memory still has the value, as if LR executed at that point.
//!
//! An SC without its LR in the region asks the runtime for the reservation that
//! all harts share, unless the hart has none.

use super::analysis::{Graph, forward};
use super::atomics::acquires;
use super::calls::Argument;
use super::masm::{Alu, Cc, Gpr, Label, Masm};
use super::{Engine, unsupported};
use crate::abi::riscv::registers::RiscVGuestRegs as Regs;
use crate::ir::ops::OpKind;
use crate::ir::types::{Address, MemWidth, MemoryOrder, VReg};
use crate::ir::{SmirBlock, SmirFunction};
use crate::lower::LowerError;

/// Bits of [`Regs::reservation`] with the size of an open reservation.
const OPEN: i64 = 0xf;

/// Blocks between an LR and its SC.
pub(super) struct Reservations {
    /// Whether the region has an SC and the host can execute it.
    has_pairs: bool,
    /// Whether the block can start with an open reservation.
    pub open_in: Vec<bool>,
    /// Whether an SC follows the end of the block before any other access.
    store_follows: Vec<bool>,
}

/// What an operation means for an open reservation.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Step {
    /// It only changes registers.
    Keeps,
    Load,
    Store,
    Settles,
}

fn step(kind: &OpKind) -> Step {
    match kind {
        // An LR directly before the SC would still follow the older accesses
        // that a fence between the two orders.
        OpKind::Fence { .. }
        | OpKind::Nop
        | OpKind::Mov { .. }
        | OpKind::Add { .. }
        | OpKind::Sub { .. }
        | OpKind::And { .. }
        | OpKind::Or { .. }
        | OpKind::Xor { .. }
        | OpKind::AndNot { .. }
        | OpKind::Not { .. }
        | OpKind::Neg { .. }
        | OpKind::Shl { .. }
        | OpKind::Shr { .. }
        | OpKind::Sar { .. }
        | OpKind::Cmp { .. }
        | OpKind::SetCC { .. }
        | OpKind::TestCondition { .. }
        | OpKind::Select { .. }
        | OpKind::ZeroExtend { .. }
        | OpKind::SignExtend { .. }
        | OpKind::Truncate { .. } => Step::Keeps,
        OpKind::LoadExclusive { .. } => Step::Load,
        OpKind::StoreExclusive { .. } => Step::Store,
        _ => Step::Settles,
    }
}

impl Reservations {
    /// `settles` has the blocks that settle a reservation before their operations.
    pub fn new(func: &SmirFunction, graph: &Graph, settles: &[bool], inline: bool) -> Self {
        let count = func.blocks.len();
        let mut ops = func.blocks.iter().flat_map(|block| &block.ops);
        let mut result = Self {
            has_pairs: inline && ops.any(|op| step(&op.kind) == Step::Store),
            open_in: vec![false; count],
            store_follows: vec![false; count],
        };
        if !result.has_pairs {
            return result;
        }

        loop {
            let mut changed = false;
            for block in (0..count).rev() {
                let follows = graph.succs[block].iter().any(|&next| {
                    !settles[next] && result.store_is_next(&func.blocks[next], next, 0)
                });
                changed |= follows != result.store_follows[block];
                result.store_follows[block] = follows;
            }
            if !changed {
                break;
            }
        }
        result.open_in = forward(
            graph,
            graph.order[0],
            false,
            |a, b| a | b,
            |block, open| {
                if settles[block] {
                    *open = false;
                }
                for (position, op) in func.blocks[block].ops.iter().enumerate() {
                    *open = match step(&op.kind) {
                        Step::Keeps => *open,
                        Step::Load => {
                            result.store_is_next(&func.blocks[block], block, position + 1)
                        }
                        Step::Store | Step::Settles => false,
                    };
                }
            },
        );
        result
    }

    /// Whether an SC follows the operations before `position` of the block with
    /// this index on some path without another memory access.
    fn store_is_next(&self, block: &SmirBlock, index: usize, position: usize) -> bool {
        let next = block.ops[position..]
            .iter()
            .map(|op| step(&op.kind))
            .find(|&step| step != Step::Keeps);
        match next {
            Some(step) => step == Step::Store,
            None => self.store_follows[index],
        }
    }

    /// Whether the LR at `position` leaves its reservation open.
    fn opens(&self, block: &SmirBlock, index: usize, position: usize) -> bool {
        self.has_pairs && self.store_is_next(block, index, position + 1)
    }
}

fn releases(order: MemoryOrder) -> bool {
    matches!(
        order,
        MemoryOrder::Release | MemoryOrder::AcqRel | MemoryOrder::SeqCst
    )
}

/// Whether the fence at `position` repeats the ordering of an LR or SC next to
/// it that belongs to the same guest instruction.
pub(super) fn is_part_of_reserved_access(block: &SmirBlock, position: usize) -> bool {
    let guest_pc = block.ops[position].guest_pc;
    let order = |position: usize| {
        let op = block.ops.get(position).filter(|op| op.guest_pc == guest_pc);
        match op.map(|op| &op.kind) {
            Some(OpKind::LoadExclusive { order, .. } | OpKind::StoreExclusive { order, .. }) => {
                Some(*order)
            }
            _ => None,
        }
    };
    order(position + 1).is_some_and(releases)
        || position
            .checked_sub(1)
            .and_then(order)
            .is_some_and(acquires)
}

impl<'a, M: Masm> Engine<'a, M> {
    /// Settle a reservation that `kind` must not leave open.
    pub(super) fn settle_before(&mut self, kind: &OpKind) {
        if step(kind) == Step::Settles {
            self.settle_reservation();
        }
    }

    pub(super) fn settle_reservation(&mut self) {
        if !std::mem::take(&mut self.state.open_reservation) {
            return;
        }
        let done = self.m.new_label();
        let settle = self.cold(move |e| {
            e.call(Regs::SETTLE_RESERVATION_FN_OFFSET, &[Argument::Context])?;
            e.m.jump(done);
            Ok(())
        });
        self.jump_if_open(settle);
        self.m.bind(done);
    }

    /// Branch to `open` if a reservation is open. Changes `T1`.
    pub(super) fn jump_if_open(&mut self, open: Label) {
        self.m
            .load(M::T1, M::STATE, Regs::RESERVATION_OFFSET, 8, false);
        self.m.alu_imm(Alu::And, true, M::T1, M::T1, OPEN);
        self.m.cmp_imm(true, M::T1, 0);
        self.m.jump_if(Cc::Ne, open);
    }

    pub(super) fn lower_load_reserved(
        &mut self,
        block: &SmirBlock,
        position: usize,
    ) -> Result<(), LowerError> {
        let OpKind::LoadExclusive {
            dst,
            addr,
            width,
            order,
        } = &block.ops[position].kind
        else {
            return unsupported("LR operands");
        };
        let size = Self::atomic_size(*width)?;
        let index = self.func.blocks.iter().position(|b| b.id == block.id);
        let opens =
            index.is_some_and(|index| self.regions.reservations.opens(block, index, position));
        if releases(*order) {
            self.m.fence();
        }
        let va = self.address(addr, M::T0)?;
        if opens {
            self.open_reservation(va, size);
        } else {
            self.call_load_reserved(va, u64::from(size))?;
            self.m.mov(M::T2, M::T0);
        }
        self.state.open_reservation = opens;
        self.define(*dst, M::T2)?;
        if acquires(*order) {
            self.m.partial_fence(true, false);
        }
        Ok(())
    }

    /// Load the zero-extended value at `va` into `T2` and open a reservation.
    fn open_reservation(&mut self, va: Gpr, size: u32) {
        let done = self.m.new_label();
        let slow = self.cold(move |e| {
            e.call_load_reserved(va, u64::from(size) | Regs::OPENS_RESERVATION)?;
            e.m.mov(M::T2, M::T0);
            e.m.jump(done);
            Ok(())
        });
        // The runtime has to end a reservation that it holds.
        self.m
            .load(M::T1, M::STATE, Regs::RESERVATION_OFFSET, 8, false);
        self.m.cmp_imm(true, M::T1, OPEN);
        self.m.jump_if(Cc::Ugt, slow);
        self.m.test_imm(va, u64::from(size - 1));
        self.m.jump_if(Cc::Ne, slow);
        let table = self.tlb_table(false, M::T1);
        let addend = self.m.probe_tlb(table, va, size, slow);
        self.m.load_indexed(M::T2, va, addend, size, false);
        self.m
            .store(va, M::STATE, Regs::RESERVATION_ADDRESS_OFFSET, 8);
        self.m
            .store(M::T2, M::STATE, Regs::RESERVATION_VALUE_OFFSET, 8);
        self.m.imm(M::T1, u64::from(size));
        self.m.store(M::T1, M::STATE, Regs::RESERVATION_OFFSET, 8);
        self.m.bind(done);
    }

    /// Leaves the zero-extended value in `T0`.
    fn call_load_reserved(&mut self, va: Gpr, size: u64) -> Result<(), LowerError> {
        self.call(
            Regs::LOAD_EXCLUSIVE_FN_OFFSET,
            &[
                Argument::Context,
                Argument::Register(va),
                Argument::Immediate(size),
            ],
        )?;
        self.trap_unless_one(M::T1)
    }

    pub(super) fn lower_store_conditional(
        &mut self,
        status: VReg,
        source: VReg,
        address: &Address,
        width: MemWidth,
        order: MemoryOrder,
    ) -> Result<(), LowerError> {
        let size = Self::atomic_size(width)?;
        let va = self.address(address, M::T0)?;
        let value = self.atomic_operand(source, size, M::T2)?;
        let is_open = std::mem::take(&mut self.state.open_reservation);
        if !is_open && !(self.options.fast_tlb && self.options.inline_reservations) {
            self.call_store_conditional(va, value, size, order)?;
            return self.define(status, M::T0);
        }

        let done = self.m.new_label();
        let other = self.cold(move |e| {
            e.call_store_conditional(va, value, size, order)?;
            e.m.jump(done);
            Ok(())
        });
        if !is_open {
            self.fail_without_reservation(va, size, other);
            self.m.bind(done);
            return self.define(status, M::T0);
        }
        self.m
            .load(M::T1, M::STATE, Regs::RESERVATION_OFFSET, 8, false);
        self.m.cmp_imm(true, M::T1, i64::from(size));
        self.m.jump_if(Cc::Ne, other);
        self.m
            .load(M::T1, M::STATE, Regs::RESERVATION_ADDRESS_OFFSET, 8, false);
        self.m.cmp(true, M::T1, va);
        self.m.jump_if(Cc::Ne, other);

        let miss = self.cold(move |e| {
            e.m.load(M::T1, M::STATE, Regs::RESERVATION_VALUE_OFFSET, 8, false);
            // The callback knows from the open reservation that this is an SC.
            e.call_swap_if_equal(va, M::T1, value, size, order)?;
            e.m.alu_imm(Alu::Xor, true, M::T0, M::T1, 1);
            e.refresh_budget();
            e.m.jump(done);
            Ok(())
        });
        let table = self.tlb_table(true, M::T1);
        let addend = self.m.probe_tlb(table, va, size, miss);
        self.m.alu(Alu::Add, true, M::T1, va, addend);
        self.m
            .load(M::T0, M::STATE, Regs::RESERVATION_VALUE_OFFSET, 8, false);
        self.m.compare_and_swap(size, M::T1, value);
        self.m.set(Cc::Ne, M::T0);
        self.m.imm(M::T1, 0);
        self.m.store(M::T1, M::STATE, Regs::RESERVATION_OFFSET, 8);
        self.m.bind(done);
        self.define(status, M::T0)
    }

    /// Leave the status 1 in `T0` if the hart has no reservation. A trap handler
    /// ends the reservation of the code it returns to with an SC, which seldom
    /// finds one. This SC accesses no memory and orders nothing, but can fault.
    /// Branches to `other` with `T0` and `T2` unchanged if the runtime has to
    /// decide. Changes `T1`.
    fn fail_without_reservation(&mut self, va: Gpr, size: u32, other: Label) {
        self.m
            .jump_if_state(Cc::Ne, Regs::RESERVATION_OFFSET, other);
        self.m.test_imm(va, u64::from(size - 1));
        self.m.jump_if(Cc::Ne, other);
        let table = self.tlb_table(true, M::T1);
        self.m.probe_tlb(table, va, size, other);
        self.m.imm(M::T0, 1);
    }

    /// Execute an SC in the runtime. Leaves its status, 0 on success, in `T0`.
    fn call_store_conditional(
        &mut self,
        va: Gpr,
        value: Gpr,
        size: u32,
        order: MemoryOrder,
    ) -> Result<(), LowerError> {
        let is_ordered = order != MemoryOrder::Relaxed;
        if is_ordered {
            self.m.fence();
        }
        self.call(
            Regs::STORE_EXCLUSIVE_FN_OFFSET,
            &[
                Argument::Context,
                Argument::Register(va),
                Argument::Register(value),
                Argument::Immediate(u64::from(size)),
            ],
        )?;
        self.trap_unless_one(M::T1)?;
        // The callback reports success.
        self.m.cmp_imm(true, M::T0, 0);
        self.m.set(Cc::Eq, M::T0);
        self.refresh_budget();
        if is_ordered {
            self.m.fence();
        }
        Ok(())
    }
}
