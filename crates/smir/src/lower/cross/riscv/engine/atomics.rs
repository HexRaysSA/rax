//! Atomic memory operations and reservations.

use super::calls::Argument;
use super::masm::{Alu, Amo, Cc, Gpr, Label, Masm};
use super::{Engine, frame, unsupported};
use crate::abi::riscv::helpers::{RiscVAtomicOpCode, RiscVMemoryOrderCode};
use crate::abi::riscv::registers::RiscVGuestRegs as Regs;
use crate::ir::ops::OpKind;
use crate::ir::types::{Address, AtomicOp, MemWidth, MemoryOrder, VReg};
use crate::lower::LowerError;

fn operation_code(op: AtomicOp) -> u64 {
    (match op {
        AtomicOp::Add => RiscVAtomicOpCode::Add,
        AtomicOp::Sub => RiscVAtomicOpCode::Sub,
        AtomicOp::Neg => RiscVAtomicOpCode::Neg,
        AtomicOp::And => RiscVAtomicOpCode::And,
        AtomicOp::Or => RiscVAtomicOpCode::Or,
        AtomicOp::Xor => RiscVAtomicOpCode::Xor,
        AtomicOp::Nand => RiscVAtomicOpCode::Nand,
        AtomicOp::Max => RiscVAtomicOpCode::Max,
        AtomicOp::Min => RiscVAtomicOpCode::Min,
        AtomicOp::Umax => RiscVAtomicOpCode::Umax,
        AtomicOp::Umin => RiscVAtomicOpCode::Umin,
        AtomicOp::Swap => RiscVAtomicOpCode::Swap,
    }) as u64
}

fn order_code(order: MemoryOrder) -> u64 {
    (match order {
        MemoryOrder::Relaxed => RiscVMemoryOrderCode::Relaxed,
        MemoryOrder::Acquire => RiscVMemoryOrderCode::Acquire,
        MemoryOrder::Release => RiscVMemoryOrderCode::Release,
        MemoryOrder::AcqRel => RiscVMemoryOrderCode::AcqRel,
        MemoryOrder::SeqCst => RiscVMemoryOrderCode::SeqCst,
    }) as u64
}

fn host_operation(op: AtomicOp) -> Option<Amo> {
    Some(match op {
        AtomicOp::Add => Amo::Add,
        AtomicOp::And => Amo::And,
        AtomicOp::Or => Amo::Or,
        AtomicOp::Xor => Amo::Xor,
        AtomicOp::Swap => Amo::Swap,
        AtomicOp::Max => Amo::Max,
        AtomicOp::Min => Amo::Min,
        AtomicOp::Umax => Amo::Umax,
        AtomicOp::Umin => Amo::Umin,
        AtomicOp::Sub | AtomicOp::Neg | AtomicOp::Nand => return None,
    })
}

pub(super) fn acquires(order: MemoryOrder) -> bool {
    matches!(
        order,
        MemoryOrder::Acquire | MemoryOrder::AcqRel | MemoryOrder::SeqCst
    )
}

impl<'a, M: Masm> Engine<'a, M> {
    pub(super) fn atomic_size(width: MemWidth) -> Result<u32, LowerError> {
        match width {
            MemWidth::B1 | MemWidth::B2 | MemWidth::B4 | MemWidth::B8 => Ok(width.bytes()),
            other => unsupported(format_args!("atomic access width {other:?}")),
        }
    }

    /// Low `size` bytes of `reg`, zero-extended.
    pub(super) fn atomic_operand(
        &mut self,
        reg: VReg,
        size: u32,
        scratch: Gpr,
    ) -> Result<Gpr, LowerError> {
        let value = self.value(reg, scratch)?;
        if size == 8 {
            return Ok(value);
        }
        self.m.extend(scratch, value, 8 * size, false);
        Ok(scratch)
    }

    pub(super) fn lower_atomic(&mut self, kind: &'a OpKind) -> Result<(), LowerError> {
        match kind {
            OpKind::AtomicRmw {
                dst,
                addr,
                src,
                op,
                width,
                order,
            } => self.lower_rmw(*dst, addr, *src, *op, *width, *order),
            OpKind::Cas {
                dst,
                success,
                addr,
                expected,
                new_val,
                width,
                order,
            } => {
                let size = Self::atomic_size(*width)?;
                let va = self.address(addr, M::T0)?;
                let new = self.atomic_operand(*new_val, size, M::T2)?;
                let (expected, order) = (*expected, *order);
                if self.inlines_atomic(size) {
                    let done = self.m.new_label();
                    let miss = self.cold(move |e| {
                        e.call_compare_and_swap(va, expected, new, size, order)?;
                        e.m.jump(done);
                        Ok(())
                    });
                    self.atomic_host_address(va, size, miss);
                    let expected = self.atomic_operand(expected, size, M::T0)?;
                    self.m.mov(M::T0, expected);
                    self.m.compare_and_swap(size, M::T1, new);
                    self.m.set(Cc::Eq, M::T1);
                    self.m.bind(done);
                } else {
                    self.call_compare_and_swap(va, expected, new, size, order)?;
                }
                self.define(*dst, M::T0)?;
                self.define(*success, M::T1)
            }
            OpKind::CasPair { .. } => self.lower_cas_pair(kind),
            OpKind::StoreExclusive {
                status,
                src,
                addr,
                width,
                order,
            } => self.lower_store_conditional(*status, *src, addr, *width, *order),
            OpKind::ClearExclusive => {
                self.call(Regs::CLEAR_EXCLUSIVE_FN_OFFSET, &[Argument::Context])
            }
            other => unsupported(format_args!("atomic operation {other:?}")),
        }
    }

    fn lower_rmw(
        &mut self,
        dst: VReg,
        address: &'a Address,
        src: VReg,
        op: AtomicOp,
        width: MemWidth,
        order: MemoryOrder,
    ) -> Result<(), LowerError> {
        let size = Self::atomic_size(width)?;
        let va = self.address(address, M::T0)?;
        let operand = self.atomic_operand(src, size, M::T2)?;
        let target = self.target(dst, M::T0);
        let arguments = [
            Argument::Context,
            Argument::Register(va),
            Argument::Register(operand),
            Argument::Immediate(u64::from(size)),
            Argument::Immediate(operation_code(op)),
            Argument::Immediate(order_code(order)),
        ];
        let done = self.m.new_label();
        if let Some(host) = host_operation(op).filter(|_| self.inlines_atomic(size)) {
            let miss = self.cold(move |e| {
                e.call(Regs::ATOMIC_RMW_FN_OFFSET, &arguments)?;
                e.trap_unless_one(M::T1)?;
                e.m.mov(target, M::T0);
                e.refresh_budget();
                e.m.jump(done);
                Ok(())
            });
            self.atomic_host_address(va, size, miss);
            self.m.amo(host, size, target, M::T1, operand);
        } else {
            self.call(Regs::ATOMIC_RMW_FN_OFFSET, &arguments)?;
            self.trap_unless_one(M::T1)?;
            self.m.mov(target, M::T0);
            self.refresh_budget();
        }
        self.m.bind(done);
        self.define(dst, target)
    }

    pub(super) fn inlines_atomic(&self, size: u32) -> bool {
        self.options.fast_tlb && self.options.inline_atomics && size >= 4 && self.m.has_atomics()
    }

    /// Put the host address of the aligned `size`-byte value at `va` into `T1`,
    /// or branch to `miss`. Only the slow path reports a misaligned address.
    fn atomic_host_address(&mut self, va: Gpr, size: u32, miss: Label) {
        self.m.test_imm(va, u64::from(size - 1));
        self.m.jump_if(Cc::Ne, miss);
        let table = self.tlb_table(true, M::T1);
        let addend = self.m.probe_tlb(table, va, size, miss);
        self.m.alu(Alu::Add, true, M::T1, va, addend);
    }

    /// Leaves the old value in `T0` and the success flag in `T1`.
    fn call_compare_and_swap(
        &mut self,
        va: Gpr,
        expected: VReg,
        new: Gpr,
        size: u32,
        order: MemoryOrder,
    ) -> Result<(), LowerError> {
        let expected = self.atomic_operand(expected, size, M::T1)?;
        self.call_swap_if_equal(va, expected, new, size, order)?;
        self.m.store(M::T1, M::FRAME, frame::RESULT, 8);
        self.refresh_budget();
        self.m.load(M::T1, M::FRAME, frame::RESULT, 8, false);
        Ok(())
    }

    /// Compare and swap zero-extended values in the runtime. Leaves the old
    /// value in `T0` and the success flag in `T1`.
    pub(super) fn call_swap_if_equal(
        &mut self,
        va: Gpr,
        expected: Gpr,
        new: Gpr,
        size: u32,
        order: MemoryOrder,
    ) -> Result<(), LowerError> {
        self.call(
            Regs::CAS_FN_OFFSET,
            &[
                Argument::Context,
                Argument::Register(va),
                Argument::Register(expected),
                Argument::Register(new),
                Argument::Immediate(u64::from(size)),
                Argument::Immediate(order_code(order)),
            ],
        )?;
        self.finish_compare_and_swap()
    }

    /// Turn status 0 (fault), 1 (mismatch) or 2 (swapped) in `T1` into the
    /// success flag 0 or 1.
    fn finish_compare_and_swap(&mut self) -> Result<(), LowerError> {
        let pc = self.state.pc;
        let trap = self.cold(move |e| e.emit_exit(pc, Regs::EXIT_TRAP));
        self.m.alu_imm(Alu::Sub, true, M::T1, M::T1, 1);
        self.m.cmp_imm(true, M::T1, 1);
        self.m.jump_if(Cc::Ugt, trap);
        Ok(())
    }

    fn lower_cas_pair(&mut self, kind: &'a OpKind) -> Result<(), LowerError> {
        let OpKind::CasPair {
            dst_lo,
            dst_hi,
            success,
            addr,
            expected_lo,
            expected_hi,
            new_lo,
            new_hi,
            order,
            failure_order,
        } = kind
        else {
            return unsupported("pair compare-and-swap operands");
        };
        let required = if acquires(*order) {
            MemoryOrder::Acquire
        } else {
            MemoryOrder::Relaxed
        };
        if *failure_order != required {
            return unsupported(format_args!(
                "pair compare-and-swap failure order {failure_order:?} for {order:?}"
            ));
        }
        let va = self.address(addr, M::T0)?;
        let arguments = [
            Argument::Context,
            Argument::Register(va),
            Argument::Value(*expected_lo),
            Argument::Value(*expected_hi),
            Argument::Value(*new_lo),
            Argument::Value(*new_hi),
            Argument::Immediate(order_code(*order)),
            Argument::Immediate(order_code(*failure_order)),
            Argument::FrameAddress(frame::RESULT),
        ];
        if self.inlines_atomic(16) && self.m.has_pair_swap() {
            let done = self.m.new_label();
            let miss = self.cold(move |e| {
                e.call_compare_and_swap_pair(&arguments)?;
                e.m.jump(done);
                Ok(())
            });
            self.atomic_host_address(va, 16, miss);
            self.m.mov(M::T2, M::T1);
            let low = self.value(*new_lo, M::T0)?;
            self.m.store(low, M::FRAME, frame::RESULT, 8);
            for (word, register) in [
                (*expected_lo, M::T0),
                (*expected_hi, M::T1),
                (*new_hi, M::SPARE),
            ] {
                let value = self.value(word, register)?;
                self.m.mov(register, value);
            }
            self.m.compare_and_swap_pair(frame::RESULT);
            self.m.set(Cc::Eq, M::T2);
            self.m.bind(done);
        } else {
            self.call_compare_and_swap_pair(&arguments)?;
        }
        self.define(*dst_lo, M::T0)?;
        self.define(*dst_hi, M::T1)?;
        self.define(*success, M::T2)
    }

    /// Leaves the old value in `T0` and `T1` and the success flag in `T2`.
    fn call_compare_and_swap_pair(&mut self, arguments: &[Argument]) -> Result<(), LowerError> {
        /// The call has read its stack arguments.
        const SUCCESS: i32 = frame::OUTGOING;
        self.call(Regs::CAS_PAIR_FN_OFFSET, arguments)?;
        self.finish_compare_and_swap()?;
        self.m.store(M::T1, M::FRAME, SUCCESS, 8);
        self.refresh_budget();
        self.m.load(M::T1, M::FRAME, frame::RESULT, 8, false);
        self.m.load(M::T2, M::FRAME, SUCCESS, 8, false);
        Ok(())
    }
}
