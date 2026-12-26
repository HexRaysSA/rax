//! Atomic accesses of a staged block.
//!
//! The write table of the inline TLB holds pages of guest RAM that the guest can
//! read and write. A hit therefore runs as a `LOCK` instruction of the host on
//! the RAM itself, as the memory helpers do it. A miss calls the helper.

use super::super::jit::{AccessHelper, SharedCode};
use super::super::{X86_64Lowerer, X86Cond, X86Emitter};
use super::frame::{Location, StagedBlock, VALUE, unsupported};
use super::memory::{Access, scalar_width};
use crate::LowerError;
use crate::regalloc::PhysReg;
use rax_smir::abi::x86_64::X86AtomicRmwOp;
use rax_smir::ir::ops::{OpKind, X86AluEncoding};
use rax_smir::ir::types::{Address, AtomicOp, DispSize, MemWidth, OpWidth, VReg};

/// Atomic access with the locations of its operands. It leaves the previous
/// value in RAX.
#[derive(Clone, Copy, Debug)]
pub(super) enum Atomic {
    ReadModifyWrite {
        operation: X86AtomicRmwOp,
        operand: Location,
    },
    CompareExchange {
        expected: Location,
        new: Location,
    },
}

fn operation(op: AtomicOp) -> Result<X86AtomicRmwOp, LowerError> {
    Ok(match op {
        AtomicOp::Add => X86AtomicRmwOp::Add,
        AtomicOp::Sub => X86AtomicRmwOp::Sub,
        AtomicOp::Neg => X86AtomicRmwOp::Neg,
        AtomicOp::And => X86AtomicRmwOp::And,
        AtomicOp::Or => X86AtomicRmwOp::Or,
        AtomicOp::Xor => X86AtomicRmwOp::Xor,
        AtomicOp::Swap => X86AtomicRmwOp::Swap,
        AtomicOp::Nand => X86AtomicRmwOp::Nand,
        AtomicOp::Max | AtomicOp::Min | AtomicOp::Umax | AtomicOp::Umin => {
            return Err(unsupported(format!("atomic {op:?}")));
        }
    })
}

impl StagedBlock<'_> {
    pub(super) fn atomic_operation(&mut self, kind: &OpKind) -> Result<(), LowerError> {
        match kind {
            OpKind::AtomicRmw {
                dst: dst @ VReg::Virtual(_),
                addr,
                src,
                op,
                width,
                ..
            } => {
                let atomic = Atomic::ReadModifyWrite {
                    operation: operation(*op)?,
                    operand: self.locate(*src)?,
                };
                self.access(Access::Atomic(atomic), addr, *width)?;
                self.write(*dst, scalar_width(*width)?)
            }
            OpKind::Cas {
                dst: dst @ VReg::Virtual(_),
                success: success @ VReg::Virtual(_),
                addr,
                expected,
                new_val,
                width,
                ..
            } => self.compare_exchange(*dst, *success, addr, *expected, *new_val, *width),
            _ => Err(unsupported("atomic operation")),
        }
    }

    fn compare_exchange(
        &mut self,
        dst: VReg,
        success: VReg,
        address: &Address,
        expected: VReg,
        new: VReg,
        width: MemWidth,
    ) -> Result<(), LowerError> {
        let expected = self.locate(expected)?;
        let atomic = Atomic::CompareExchange {
            expected,
            new: self.locate(new)?,
        };
        let operand_width = scalar_width(width)?;
        self.access(Access::Atomic(atomic), address, width)?;

        let (rax, rcx) = (PhysReg::Rax, PhysReg::Rcx);
        if self.is_read(success) {
            // The exchange took place exactly if the previous value is the
            // expected one.
            self.store_slot(VALUE, rax);
            self.load(rcx, expected);
            let mut emitter = self.emit();
            emitter.emit_cmp_rr(rax, rcx, operand_width);
            emitter.emit_setcc(X86Cond::E, rax);
            emitter.emit_movzx(rax, rax, OpWidth::W8, OpWidth::W32);
            self.write(success, OpWidth::W64)?;
            self.load_slot(rax, VALUE);
        }
        self.write_truncated(dst, operand_width)
    }

    /// Access the host address in RAX. Changes RAX, RCX, RDX and the flags.
    pub(super) fn atomic_on_host(&mut self, atomic: Atomic, width: OpWidth) {
        let (rax, rcx, rdx) = (PhysReg::Rax, PhysReg::Rcx, PhysReg::Rdx);
        let near = DispSize::Auto;
        match atomic {
            Atomic::CompareExchange { expected, new } => {
                self.move_register(rcx, rax);
                self.load(rdx, new);
                self.load(rax, expected);
                let mut emitter = self.emit();
                emitter.emit_lock_prefix();
                emitter.emit_cmpxchg_mr_disp(rcx, 0, near, rdx, width);
            }
            Atomic::ReadModifyWrite { operation, operand } => match operation {
                X86AtomicRmwOp::Add | X86AtomicRmwOp::Sub => {
                    self.load(rdx, operand);
                    let mut emitter = self.emit();
                    if operation == X86AtomicRmwOp::Sub {
                        emitter.emit_neg(rdx, OpWidth::W64);
                    }
                    emitter.emit_lock_prefix();
                    emitter.emit_xadd_mr_disp(rax, 0, near, rdx, width);
                    self.move_register(rax, rdx);
                }
                X86AtomicRmwOp::Swap => {
                    self.load(rdx, operand);
                    self.emit().emit_xchg_mr_disp(rax, 0, near, rdx, width);
                    self.move_register(rax, rdx);
                }
                _ => self.exchange_until_unchanged(operation, operand, width),
            },
        }
    }

    /// Replace the element at the host address in RAX with the result of an
    /// operation that has no host instruction with the previous value.
    fn exchange_until_unchanged(
        &mut self,
        operation: X86AtomicRmwOp,
        operand: Location,
        width: OpWidth,
    ) {
        let (rax, rcx, rdx) = (PhysReg::Rax, PhysReg::Rcx, PhysReg::Rdx);
        self.move_register(rcx, rax);
        if operation != X86AtomicRmwOp::Neg {
            self.load(rdx, operand);
            self.store_slot(VALUE, rdx);
        }
        self.emit().emit_mov_rm(rax, rcx, 0, width);
        let retry = self.lowerer.code.position();
        self.move_register(rdx, rax);
        let mut emitter = self.emit();
        // The slot is a 64-bit value, and the exchange uses its low part.
        let mut combine = |opcode| {
            emitter.emit_alu_mem_disp(
                opcode,
                rdx,
                PhysReg::Rsp,
                VALUE,
                DispSize::Auto,
                OpWidth::W64,
                X86AluEncoding::RegRm,
            );
        };
        match operation {
            X86AtomicRmwOp::And => combine(0x20),
            X86AtomicRmwOp::Or => combine(0x08),
            X86AtomicRmwOp::Xor => combine(0x30),
            X86AtomicRmwOp::Nand => {
                combine(0x20);
                emitter.emit_not(rdx, OpWidth::W64);
            }
            _ => emitter.emit_neg(rdx, OpWidth::W64),
        }
        let mut emitter = self.emit();
        emitter.emit_lock_prefix();
        emitter.emit_cmpxchg_mr_disp(rcx, 0, DispSize::Auto, rdx, width);
        let distance = retry as i64 - (self.lowerer.code.position() as i64 + 2);
        self.bytes(&[0x75, distance as i8 as u8]); // jnz retry
    }
}

impl X86_64Lowerer {
    /// Perform an atomic access through its helper. RAX holds the linear
    /// address and the frame is open, before and after. A refused access leaves
    /// the region with the state of the block's entry.
    pub(super) fn emit_staged_atomic_call(
        &mut self,
        guest_pc: u64,
        frame_size: i32,
        atomic: Atomic,
        width: MemWidth,
    ) -> Result<(), LowerError> {
        let (rax, rcx, rdx) = (PhysReg::Rax, PhysReg::Rcx, PhysReg::Rdx);
        let (rsi, rdi) = (PhysReg::Rsi, PhysReg::Rdi);
        let size = width.bytes() as u8;
        // The operands can be in RSI and RDI, which the call uses.
        let helper = match atomic {
            Atomic::ReadModifyWrite { operation, operand } => {
                self.emit_staged_load(rdx, operand);
                AccessHelper::ReadModifyWrite { operation, size }
            }
            Atomic::CompareExchange { expected, new } => {
                self.emit_staged_load(rcx, expected);
                self.emit_staged_load(rdx, new);
                AccessHelper::CompareExchange { size }
            }
        };
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_push(rsi);
        emitter.emit_push(rdi);
        emitter.emit_mov_rr(rsi, rax, OpWidth::W64);
        match atomic {
            Atomic::ReadModifyWrite { .. } => emitter.emit_mov_rr(rax, rdx, OpWidth::W64),
            Atomic::CompareExchange { .. } => {
                emitter.emit_mov_rr(rax, rcx, OpWidth::W64);
                emitter.emit_mov_rr(rdi, rdx, OpWidth::W64);
            }
        }
        self.emit_shared_call(SharedCode::Access(helper));
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_pop(rdi);
        emitter.emit_pop(rsi);
        let performed = self.emit_jcc_placeholder(X86Cond::Ne);
        self.emit_staged_entry_state();
        X86Emitter::new(&mut self.code).emit_lea(PhysReg::Rsp, PhysReg::Rsp, frame_size);
        self.emit_native_exit(guest_pc);
        self.patch_rel32_to_current(performed)
    }
}
