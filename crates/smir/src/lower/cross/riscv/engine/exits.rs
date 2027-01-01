//! Region entry, exits, budgets, callouts and chaining.

use std::mem::{offset_of, size_of};
use std::sync::atomic::AtomicU32;

use super::analysis::{FCSR, GUEST_GPRS, KICK, READ_TLB, RegSet, VSTART, VTYPE, WRITE_TLB};
use super::calls::Argument;
use super::masm::{Alu, Cc, Gpr, LEAST_NORMALS, Label, Masm, Shift};
use super::values::{float_offset, state_offset, vector_offset};
use super::vector::decoded;
use super::{Engine, State, analysis, frame};
use crate::abi::recent_pages::RecentPages;
use crate::abi::riscv::address_space::RV_CONTEXT_KINDS;
use crate::abi::riscv::registers::RiscVGuestRegs as Regs;
use crate::abi::riscv::{
    RV_CALLOUT_CHAIN, RV_CALLOUT_NEXT, RV_CHAIN_INDEX_SHIFT, RV_CHAIN_MASK, RV_FAST_TLB_SIZE,
    RvChainEntry, RvFastTlbEntry, RvFastTlbTable,
};
use crate::ir::ops::OpKind;
use crate::ir::types::{BlockId, VReg};
use crate::lower::LowerError;
use crate::lower::cross::riscv::region::RiscVCallout;

/// Table used while the runtime has disarmed the fast TLB. No tag matches.
static EMPTY_TLB: RvFastTlbTable = RvFastTlbTable {
    recent: RecentPages::EMPTY,
    table: [RvFastTlbEntry::INVALID; RV_FAST_TLB_SIZE],
};
/// Exit request word used without a request pointer.
static NO_REQUEST: AtomicU32 = AtomicU32::new(0);
/// Instructions after which a region with exact bounds looks at the exit request. The
/// one comparison at the start of each block then serves for the budget as well as for
/// requests. A region has fewer instructions than that.
pub(in crate::lower::cross::riscv) const SLICE: i32 = 1 << 14;

/// Exits with equal keys share their code after the PC is in `T0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct TailKey {
    dirty: RegSet,
    unboxed: u32,
    counted: u64,
    environment: bool,
    open_reservation: bool,
    reason: u64,
}

fn members(mut set: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        let n = set.trailing_zeros() as usize;
        set &= set.wrapping_sub(1);
        (n < 64).then_some(n)
    })
}

impl<'a, M: Masm> Engine<'a, M> {
    /// Load the pinned registers in `set` from the guest state.
    pub(super) fn load_pins(&mut self, set: RegSet) {
        for n in members(set.g) {
            if let Some(host) = self.regions.int_pins[n] {
                self.m.load(host, M::STATE, state_offset(n), 8, false);
            }
        }
        for n in members(u64::from(set.f)) {
            if let Some(host) = self.regions.float_pins[n] {
                self.m.fload(host, M::STATE, float_offset(n), 8);
            }
        }
        for n in members(u64::from(set.v)) {
            if let Some(host) = self.regions.vector_pins[n] {
                self.m.fload(host, M::STATE, vector_offset(n), 16);
            }
        }
    }

    /// Write the pinned registers in `set` back to the guest state.
    pub(super) fn store_pins(&mut self, set: RegSet) {
        for n in members(set.g) {
            if let Some(host) = self.regions.int_pins[n] {
                self.m.store(host, M::STATE, state_offset(n), 8);
            }
        }
        let mut ones_loaded = false;
        for n in members(u64::from(set.f)) {
            let Some(host) = self.regions.float_pins[n] else {
                continue;
            };
            if self.state.unboxed & (1 << n) == 0 {
                self.m.fstore(host, M::STATE, float_offset(n), 8);
                continue;
            }
            if !ones_loaded {
                self.m.imm(M::T2, u64::MAX);
                ones_loaded = true;
            }
            self.m.fstore(host, M::STATE, float_offset(n), 4);
            self.m.store(M::T2, M::STATE, float_offset(n) + 4, 4);
        }
        for n in members(u64::from(set.v)) {
            if let Some(host) = self.regions.vector_pins[n] {
                self.m.fstore(host, M::STATE, vector_offset(n), 16);
            }
        }
    }

    /// Load a runtime pointer, substituting `fallback` when it is null. Runtimes
    /// that chain regions set the pointers, so that case is out of line.
    fn load_pointer(&mut self, dst: Gpr, offset: i32, fallback: u64) {
        let ready = self.m.new_label();
        let absent = self.cold(move |e| {
            e.m.imm(dst, fallback);
            e.m.jump(ready);
            Ok(())
        });
        self.m.load(dst, M::STATE, offset, 8, false);
        self.m.cmp_imm(true, dst, 0);
        self.m.jump_if(Cc::Eq, absent);
        self.m.bind(ready);
    }

    /// Host register holding the fast TLB table for reads or writes.
    pub(super) fn tlb_table(&mut self, write: bool, scratch: Gpr) -> Gpr {
        let slot = if write { WRITE_TLB } else { READ_TLB };
        match self.regions.int_pins[slot] {
            Some(host) => host,
            None => {
                self.load_tlb_pointer(write, scratch);
                scratch
            }
        }
    }

    fn load_tlb_pointer(&mut self, write: bool, dst: Gpr) {
        let offset = if write {
            Regs::WRITE_TLB_PTR_OFFSET
        } else {
            Regs::READ_TLB_PTR_OFFSET
        };
        self.load_pointer(dst, offset, EMPTY_TLB.address());
    }

    /// Set up everything blocks rely on: pinned registers, retirement counter
    /// and floating-point environment. A state the code cannot run with leaves
    /// at the entry PC before any instruction retires.
    pub(super) fn enter_region(&mut self, entry: usize) -> Result<(), LowerError> {
        let pc = self.func.blocks[entry].guest_pc;
        self.state.pc = pc;
        self.load_retired_count();
        if self.exact_budget {
            self.begin_slice();
        }

        if self.regions.has_vector {
            let resume = self.cold(move |e| e.resume_vector(entry));
            self.m.load(M::T0, M::STATE, state_offset(VSTART), 8, false);
            self.m.cmp_imm(true, M::T0, 0);
            self.m.jump_if(Cc::Ne, resume);
        }
        if let Some(vtype) = self.regions.entry_vtype {
            let bail = self.cold(move |e| e.emit_exit(pc, Regs::EXIT_TRAP));
            self.m.load(M::T0, M::STATE, state_offset(VTYPE), 8, false);
            self.m.cmp_imm(true, M::T0, i64::from(vtype));
            self.m.jump_if(Cc::Ne, bail);
        }
        let singles = self.regions.entry_singles;
        if singles != 0 {
            let bail = self.cold(move |e| e.emit_exit(pc, Regs::EXIT_TRAP));
            for n in members(u64::from(singles)) {
                self.m.load(M::T0, M::STATE, float_offset(n) + 4, 4, true);
                self.m.cmp_imm(true, M::T0, -1);
                self.m.jump_if(Cc::Ne, bail);
            }
        }
        if self.regions.has_floats {
            self.prepare_floats();
        }
        self.load_constants();
        self.load_pins(self.regions.live_in[entry]);
        self.enter_environment(pc, Regs::EXIT_TRAP);
        Ok(())
    }

    /// Begin to collect floating-point flags. The entry function of the runtime
    /// ends that, so the first region with floating-point code of each entry
    /// starts it, and entries without such code save the time for both.
    fn prepare_floats(&mut self) {
        let ready = self.m.new_label();
        let start = self.cold(move |e| {
            e.m.load(M::T0, M::STATE, Regs::FCSR_OFFSET, 8, false);
            e.m.float_prepare(M::T0);
            e.m.imm(M::T0, 1);
            e.m.store(M::T0, M::STATE, Regs::FLOATS_ACTIVE_OFFSET, 8);
            e.m.jump(ready);
            Ok(())
        });
        self.m
            .jump_if_state(Cc::Eq, Regs::FLOATS_ACTIVE_OFFSET, start);
        self.m.bind(ready);
    }

    /// Continue a vector instruction at the region entry from the element in
    /// `vstart`. The blocks assume that `vstart` is 0, so the region ends after
    /// this instruction. Another instruction leaves to the interpreter.
    fn resume_vector(&mut self, entry: usize) -> Result<(), LowerError> {
        let block = &self.func.blocks[entry];
        let pc = block.guest_pc;
        let first = block.ops.first().filter(|op| op.guest_pc == pc);
        let Some(OpKind::RvVector {
            insn, xlen, state, ..
        }) = first.map(|op| &op.kind)
        else {
            return self.emit_exit(pc, Regs::EXIT_TRAP);
        };
        if self.options.exits.callouts.contains_key(&block.id) {
            return self.emit_exit(pc, Regs::EXIT_TRAP);
        }
        self.load_pins(self.regions.live_in[entry]);
        if self.exact_budget {
            self.emit_budget_check(pc, 1)?;
        }
        self.call_vector(&decoded(*insn, *xlen), *xlen, state)?;
        self.state.counted = 0;
        if !self.exact_budget {
            let retired = self.retire_pin();
            self.m.add_keep_flags(retired, retired, 1);
        }
        self.emit_exit(pc.wrapping_add(4), Regs::EXIT_RETURN)
    }

    /// Load the pinned addresses of the fast TLBs.
    pub(super) fn load_tlb_pins(&mut self) {
        for (slot, write) in [(READ_TLB, false), (WRITE_TLB, true)] {
            if let Some(host) = self.regions.int_pins[slot] {
                self.load_tlb_pointer(write, host);
            }
        }
    }

    /// Load pinned values that only the runtime or a change of SUM replaces.
    fn load_constants(&mut self) {
        self.load_tlb_pins();
        if let Some(host) = self.regions.int_pins[KICK] {
            let fallback = NO_REQUEST.as_ptr() as u64;
            self.load_pointer(host, Regs::EXIT_REQUEST_PTR_OFFSET, fallback);
        }
        if let Some(host) = self.regions.least_pin {
            self.m.imm(M::T0, LEAST_NORMALS);
            self.m.fmov_from_gpr(true, host, M::T0);
        }
    }

    /// Load the retired count from the state into the retirement register.
    fn load_retired_count(&mut self) {
        let retire = self.retire_pin();
        self.m
            .load(retire, M::STATE, Regs::RETIRED_COUNT_OFFSET, 8, false);
    }

    /// Begin a slice after the retired count in the retirement register. Changes
    /// `T1` and `T2`.
    fn begin_slice(&mut self) {
        let retire = self.retire_pin();
        self.m.add_keep_flags(M::T1, retire, SLICE);
        self.end_slice_at(M::T1);
    }

    /// End the slice at the retired count in `end`, or earlier if the budget in the
    /// state ends there. Takes the retired count in the retirement register, which
    /// then has the number of instructions that are left. Changes `T2`.
    fn end_slice_at(&mut self, end: Gpr) {
        let retire = self.retire_pin();
        self.m
            .load(M::T2, M::STATE, Regs::RETIREMENT_BUDGET_OFFSET, 8, false);
        self.m.cmp(true, M::T2, end);
        self.m.select(Cc::Ult, M::T2, M::T2, end);
        self.m.cmp(true, M::T2, retire);
        self.m.select(Cc::Ult, M::T2, retire, M::T2);
        self.m.store(M::T2, M::FRAME, frame::BUDGET, 8);
        self.m.alu(Alu::Sub, true, retire, M::T2, retire);
    }

    /// Take over a budget that a callback changed. A callback of a load or a store
    /// can lower it to end native execution at the next block. A store to compiled
    /// code does not rely on that: its callback fails and the interpreter repeats
    /// the instruction. The slice does not get longer, because only its end looks
    /// at requests. Changes `T1` and `T2`.
    pub(super) fn refresh_budget(&mut self) {
        if !self.exact_budget {
            return;
        }
        let retire = self.retire_pin();
        self.m.load(M::T1, M::FRAME, frame::BUDGET, 8, false);
        self.m.alu(Alu::Sub, true, retire, M::T1, retire);
        self.end_slice_at(M::T1);
    }

    /// The end of a slice: begin the next one unless the runtime asks the hart to
    /// leave native code, and jump to the address in `T0`.
    pub(super) fn emit_next_slice(&mut self) {
        self.state = State::default();
        self.m.bind(self.next_slice);
        let retire = self.retire_pin();
        let none = self.m.new_label();
        let requested = self.m.new_label();
        self.m
            .load(M::T1, M::STATE, Regs::EXIT_REQUEST_PTR_OFFSET, 8, false);
        self.m.cmp_imm(true, M::T1, 0);
        self.m.jump_if(Cc::Eq, none);
        self.m.jump_if_word(M::T1, requested);
        self.m.bind(none);
        self.m.load(M::T1, M::FRAME, frame::BUDGET, 8, false);
        self.m.alu(Alu::Sub, true, retire, M::T1, retire);
        self.begin_slice();
        self.m.bind(requested);
        self.m.jump_register(M::T0);
    }

    /// Store the exact retired count. Changes `T1`.
    fn store_retirement(&mut self) {
        let retired = self.retirement(M::T1);
        self.m
            .store(retired, M::STATE, Regs::RETIRED_COUNT_OFFSET, 8);
    }

    /// Number of instructions that have retired before the current one. The
    /// value may be placed in `scratch`.
    pub(super) fn retirement(&mut self, scratch: Gpr) -> Gpr {
        let retire = self.retire_pin();
        if !self.exact_budget {
            return retire;
        }
        self.m.load(scratch, M::FRAME, frame::BUDGET, 8, false);
        self.m.alu(Alu::Sub, true, scratch, scratch, retire);
        if self.state.counted != 0 {
            self.m
                .alu_imm(Alu::Sub, true, scratch, scratch, self.state.counted as i64);
        }
        scratch
    }

    /// Leave the region at `pc`.
    pub(super) fn emit_exit(&mut self, pc: u64, reason: u64) -> Result<(), LowerError> {
        self.m.imm(M::T0, pc);
        self.emit_exit_tail(reason);
        Ok(())
    }

    /// Tell the runtime where the indirect jump at `pc` goes. Changes `T0` and
    /// `T1`.
    pub(super) fn record_jump(&mut self, pc: u64, target: VReg) -> Result<(), LowerError> {
        let target = self.value(target, M::T0)?;
        self.m.store(target, M::STATE, Regs::JUMP_TARGET_OFFSET, 8);
        self.m.imm(M::T1, pc);
        self.m.store(M::T1, M::STATE, Regs::JUMP_PC_OFFSET, 8);
        Ok(())
    }

    pub(super) fn emit_indirect_exit(&mut self, target: VReg) -> Result<(), LowerError> {
        let pc = self.value(target, M::T0)?;
        if pc != M::T0 {
            self.m.mov(M::T0, pc);
        }
        self.emit_exit_tail(Regs::EXIT_RETURN);
        Ok(())
    }

    /// Publish the state and leave. The PC is in `T0`.
    pub(super) fn emit_exit_tail(&mut self, reason: u64) {
        let key = TailKey {
            dirty: self.state.dirty,
            unboxed: self.state.unboxed & self.state.dirty.f,
            counted: self.state.counted,
            environment: self.state.environment,
            open_reservation: self.state.open_reservation,
            reason,
        };
        if let Some(&tail) = self.tails.get(&key) {
            self.m.jump(tail);
            return;
        }
        let tail = self.m.new_label();
        self.m.bind(tail);
        self.tails.insert(key, tail);

        self.m.store(M::T0, M::STATE, Regs::PC_OFFSET, 8);
        self.leave_environment();
        self.store_pins(self.state.dirty);
        self.store_retirement();
        self.m.imm(M::T1, reason);
        self.m.store(M::T1, M::STATE, Regs::EXIT_REASON_OFFSET, 8);
        if reason == Regs::EXIT_RETURN && self.options.exits.chained {
            if self.state.open_reservation {
                // The runtime settles it.
                self.jump_if_open(self.leave);
            }
            self.dispatch_used = true;
            self.m.jump(self.dispatch);
        } else {
            self.m.jump(self.leave);
        }
    }

    /// Take the instructions of a block out of the slice, which covers them.
    pub(super) fn count_covered_block(&mut self, count: u64) -> Result<(), LowerError> {
        let instructions = Self::instructions_of_block(count)?;
        let retire = self.retire_pin();
        self.state.counted = count;
        self.m.add_keep_flags(retire, retire, -instructions);
        Ok(())
    }

    fn instructions_of_block(count: u64) -> Result<i32, LowerError> {
        match i32::try_from(count) {
            Ok(count) if count <= SLICE => Ok(count),
            _ => super::unsupported("block instruction count"),
        }
    }

    /// Start a block only when all of its instructions fit in the budget, and in the
    /// slice or in another one.
    pub(super) fn emit_budget_check(&mut self, pc: u64, count: u64) -> Result<(), LowerError> {
        let count = Self::instructions_of_block(count)?;
        let retire = self.retire_pin();
        self.state.counted = count as u64;
        let enough = self.m.new_label();
        let exhausted = self.cold(move |e| {
            let again = e.m.new_label();
            e.m.add_keep_flags(retire, retire, count);
            e.m.label_address(M::T0, again);
            e.next_slice_used = true;
            e.m.jump(e.next_slice);
            e.m.bind(again);
            e.m.sub_compare(retire, retire, count as u32);
            e.m.jump_if(Cc::Uge, enough);
            e.emit_exit(pc, Regs::EXIT_BUDGET)
        });
        self.m.sub_compare(retire, retire, count as u32);
        self.m.jump_if(Cc::Ult, exhausted);
        self.m.bind(enough);
        Ok(())
    }

    /// Guest address at which the edge from block `from` to `to` polls the runtime.
    /// With exact bounds, every block has its budget check instead, and a slice is
    /// short enough for requests.
    pub(super) fn polled_edge(&self, from: BlockId, to: BlockId) -> Option<u64> {
        if self.exact_budget {
            return None;
        }
        self.options.backedges.get(&(from, to)).copied()
    }

    /// Leave a loop at `pc` when the runtime asks for it or when a budget is
    /// exhausted.
    pub(super) fn emit_backedge_check(&mut self, pc: u64) -> Result<(), LowerError> {
        let stop = self.cold(move |e| e.emit_exit(pc, Regs::EXIT_BUDGET));
        match self.regions.int_pins[KICK] {
            Some(request) => self.m.jump_if_word(request, stop),
            None => {
                let none = self.m.new_label();
                self.m
                    .load(M::T0, M::STATE, Regs::EXIT_REQUEST_PTR_OFFSET, 8, false);
                self.m.cmp_imm(true, M::T0, 0);
                self.m.jump_if(Cc::Eq, none);
                self.m.jump_if_word(M::T0, stop);
                self.m.bind(none);
            }
        }
        let retired = self.retire_pin();
        self.m
            .load(M::T0, M::STATE, Regs::LOOP_BUDGET_OFFSET, 8, false);
        self.m.alu_imm(Alu::Sub, true, M::T0, M::T0, 1);
        self.m.store(M::T0, M::STATE, Regs::LOOP_BUDGET_OFFSET, 8);
        self.m.cmp_imm(true, M::T0, 0);
        self.m.jump_if(Cc::Eq, stop);
        self.m
            .load(M::T0, M::STATE, Regs::RETIREMENT_BUDGET_OFFSET, 8, false);
        self.m.cmp(true, retired, M::T0);
        self.m.jump_if(Cc::Uge, stop);
        Ok(())
    }

    /// Run one instruction in the runtime and continue as its status requires.
    pub(super) fn emit_callout(
        &mut self,
        index: usize,
        callout: RiscVCallout,
        count: u64,
    ) -> Result<(), LowerError> {
        let block = &self.func.blocks[index];
        self.settle_reservation();
        self.leave_environment();
        self.store_pins(self.state.dirty);
        self.store_retirement();
        self.state.dirty = RegSet::default();
        self.state.singles = 0;
        self.state.unboxed = 0;
        self.state.facts = super::vector::Facts::UNKNOWN;
        self.call_callout(callout, count)?;
        let successors: Vec<usize> = analysis::successors(block)
            .iter()
            .filter_map(|&id| self.func.blocks.iter().position(|b| b.id == id))
            .collect();
        let mut live = self.live_after(index);
        if !block.ops.is_empty() || !analysis::terminator_uses(&block.terminator).is_empty() {
            live = RegSet::ALL;
        }
        if self.regions.has_float_environment {
            live.g |= 1 << FCSR;
        }
        debug_assert!(live.g >> GUEST_GPRS == 0);
        self.load_pins(live);
        if self.regions.has_float_environment && !successors.is_empty() {
            let pc = self.func.blocks[successors[0]].guest_pc;
            self.enter_environment(pc, Regs::EXIT_RETURN);
        }
        self.state.counted = if self.exact_budget { count } else { 0 };
        Ok(())
    }

    /// Run one instruction in the runtime that writes only the registers in
    /// `defs` and privileged state. The code after it can rely on everything
    /// that is known before it.
    pub(super) fn emit_callout_between(
        &mut self,
        index: usize,
        callout: RiscVCallout,
        defs: RegSet,
        count: u64,
    ) -> Result<(), LowerError> {
        let environment = self.state.environment;
        self.leave_environment();
        self.store_pins(self.state.dirty);
        self.store_retirement();
        self.call_callout(callout, count)?;
        let mut valid = self.live_after(index).union(self.state.dirty).union(defs);
        if environment {
            valid.g |= 1 << FCSR;
        }
        self.load_pins(valid);
        if environment {
            self.enter_environment(callout.guest_pc, Regs::EXIT_RETURN);
        }
        self.state.counted = if self.exact_budget { count } else { 0 };
        Ok(())
    }

    /// Registers that the successors of block `index` expect in their host
    /// registers.
    fn live_after(&self, index: usize) -> RegSet {
        let blocks = &self.func.blocks;
        analysis::successors(&blocks[index])
            .iter()
            .filter_map(|&id| blocks.iter().position(|block| block.id == id))
            .fold(RegSet::default(), |set, next| {
                set.union(self.regions.live_in[next])
            })
    }

    /// Call the runtime for the instruction of a callout block and reload the
    /// values derived from the runtime. Leaves the region when the instruction
    /// does not continue after itself. Every dirty register is in the state.
    fn call_callout(&mut self, callout: RiscVCallout, count: u64) -> Result<(), LowerError> {
        self.publish_flags();
        self.call_leaf(
            Regs::INSN_FALLBACK_FN_OFFSET,
            &[
                Argument::State,
                Argument::Immediate(callout.guest_pc),
                Argument::Immediate(callout.token),
            ],
        )?;
        // `T0` holds the result of the call.
        self.with_sticky_flags(|e| {
            e.m.load(M::T2, M::STATE, Regs::FCSR_OFFSET, 8, false);
            e.m.float_drop_flags(M::T2);
        });
        let chained = self.options.exits.chained;
        let other = self.cold(move |e| {
            if chained {
                e.dispatch_used = true;
                e.m.cmp_imm(true, M::T0, RV_CALLOUT_CHAIN as i64);
                e.m.jump_if(Cc::Ne, e.leave);
                e.m.load(M::T0, M::STATE, Regs::PC_OFFSET, 8, false);
                e.m.jump(e.dispatch);
            } else {
                e.m.jump(e.leave);
            }
            Ok(())
        });
        self.m.cmp_imm(true, M::T0, RV_CALLOUT_NEXT as i64);
        self.m.jump_if(Cc::Ne, other);

        self.state.counted = 0;
        self.load_retired_count();
        if count != 0 {
            let retire = self.retire_pin();
            self.m.add_keep_flags(retire, retire, count as i32);
        }
        if self.exact_budget {
            // As in `refresh_budget`, the slice goes on.
            self.m.load(M::T1, M::FRAME, frame::BUDGET, 8, false);
            self.end_slice_at(M::T1);
        }
        self.load_constants();
        Ok(())
    }

    /// Enter the region recorded for the PC in `T0` in the current context, or
    /// the one that the runtime then finds there, or return to the runtime. The
    /// entered region builds its own frame, so the host stack depth does not
    /// grow along a chain. The guest state is complete here.
    pub(super) fn emit_dispatch(&mut self) -> Result<(), LowerError> {
        const ENTRY_SIZE: usize = size_of::<RvChainEntry>();
        const ENTRY_SHIFT: u32 = ENTRY_SIZE.trailing_zeros();
        const PC: i32 = offset_of!(RvChainEntry, pc) as i32;
        let leave = self.leave;
        let found = self.m.new_label();
        let displaced = self.m.new_label();
        let other_context = self.m.new_label();
        let unknown = self.m.new_label();
        let enter = self.m.new_label();
        self.state = State::default();
        self.m.bind(self.dispatch);
        self.m
            .load(M::T1, M::STATE, Regs::CHAIN_TABLE_PTR_OFFSET, 8, false);
        self.m.cmp_imm(true, M::T1, 0);
        self.m.jump_if(Cc::Eq, leave);

        // `RvChainEntry::index`. The context stays in `SPARE`.
        self.m
            .load(M::SPARE, M::STATE, Regs::CHAIN_CONTEXT_OFFSET, 8, false);
        self.m
            .shift_imm(Shift::Shr, true, M::T2, M::SPARE, RV_CHAIN_INDEX_SHIFT - 1);
        self.m.alu(Alu::Xor, true, M::T2, M::T2, M::T0);
        self.m.shift_imm(Shift::Shr, true, M::T2, M::T2, 1);
        self.m
            .alu_imm(Alu::And, true, M::T2, M::T2, RV_CHAIN_MASK as i64);
        self.m
            .shift_imm(Shift::Shl, true, M::T2, M::T2, ENTRY_SHIFT);
        self.m.alu(Alu::Add, true, M::T1, M::T1, M::T2);

        self.m.load(M::T2, M::T1, PC, 8, false);
        self.m.cmp(true, M::T2, M::T0);
        self.m.jump_if(Cc::Ne, displaced);
        self.m.bind(found);
        self.m.load(
            M::T2,
            M::T1,
            offset_of!(RvChainEntry, context) as i32,
            8,
            false,
        );
        self.m.cmp(true, M::T2, M::SPARE);
        self.m.jump_if(Cc::Ne, other_context);
        self.m.bind(enter);

        // A chain of regions can form a loop, so it observes exit requests.
        let no_request = self.m.new_label();
        self.m
            .load(M::T0, M::STATE, Regs::EXIT_REQUEST_PTR_OFFSET, 8, false);
        self.m.cmp_imm(true, M::T0, 0);
        self.m.jump_if(Cc::Eq, no_request);
        self.m.jump_if_word(M::T0, leave);
        self.m.bind(no_request);
        self.m
            .load(M::T0, M::STATE, Regs::RETIRED_COUNT_OFFSET, 8, false);
        self.m
            .load(M::T2, M::STATE, Regs::CHAIN_BUDGET_OFFSET, 8, false);
        self.m.cmp(true, M::T0, M::T2);
        self.m.jump_if(Cc::Uge, leave);

        self.m.load(
            M::T2,
            M::T1,
            offset_of!(RvChainEntry, region) as i32,
            8,
            false,
        );
        self.m.store(M::T2, M::STATE, Regs::REGION_TOKEN_OFFSET, 8);
        self.m.load(
            M::T1,
            M::T1,
            offset_of!(RvChainEntry, code) as i32,
            8,
            false,
        );
        self.m.release_frame(self.frame_size);
        self.m.jump_register(M::T1);

        // A region that lost the entry to another one is in the next entry.
        self.m.bind(displaced);
        self.m
            .alu_imm(Alu::Add, true, M::T1, M::T1, ENTRY_SIZE as i64);
        self.m.load(M::T2, M::T1, PC, 8, false);
        self.m.cmp(true, M::T2, M::T0);
        self.m.jump_if(Cc::Eq, found);
        self.m.jump(unknown);

        // Every address space can have the pages of the region.
        self.m.bind(other_context);
        self.m.alu_imm(
            Alu::And,
            true,
            M::SPARE,
            M::SPARE,
            RV_CONTEXT_KINDS as i64 - 1,
        );
        self.m
            .load(M::T0, M::STATE, Regs::GLOBAL_CONTEXT_OFFSET, 8, false);
        self.m.alu(Alu::Or, true, M::T0, M::T0, M::SPARE);
        self.m.cmp(true, M::T2, M::T0);
        self.m.jump_if(Cc::Eq, enter);

        self.m.bind(unknown);
        self.m
            .load(M::T0, M::STATE, Regs::RESOLVE_FN_OFFSET, 8, false);
        self.m.cmp_imm(true, M::T0, 0);
        self.m.jump_if(Cc::Eq, leave);
        self.call_leaf(Regs::RESOLVE_FN_OFFSET, &[Argument::State])?;
        self.m.mov(M::T1, M::T0);
        self.m.cmp_imm(true, M::T1, 0);
        self.m.jump_if(Cc::Ne, enter);
        self.m.jump(leave);
        Ok(())
    }
}
