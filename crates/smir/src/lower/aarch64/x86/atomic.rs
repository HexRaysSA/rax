//! LOCK-prefixed operations and XCHG with memory.
//!
//! Host atomics need FEAT_LSE and natural alignment. An operand without it goes
//! to the interpreter.

use crate::ir::flags::{FlagState, FlagUpdate};
use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{Address, AtomicOp, Condition, MemWidth, VReg};
use crate::lower::LowerError;

use super::alu::Operand;
use super::asm::{Logic, LseOp, ZR, cond, dp1};
use super::memory::{AddressMiss, access_size};
use super::{RegionEmitter, ResolvedTsoStrategy, S0, S1, S2, unsupported};

const RAX: u8 = 0;
const RCX: u8 = 1;
const RDX: u8 = 2;
const RBX: u8 = 3;

/// Registers for CMPXCHG8B and CMPXCHG16B. The host instruction takes pairs
/// that start at an even register.
const NEW_LOW: u8 = 20;
const NEW_HIGH: u8 = 21;

/// Whether two operations are the alignment check and the access of CMPccXADD.
/// The interpreter gets every operand that fails the check.
pub(super) fn is_checked_compare_add(first: &SmirOp, second: &SmirOp) -> bool {
    match (&first.kind, &second.kind) {
        (
            OpKind::X86CheckAlignmentAc {
                addr: checked,
                access_size,
                ..
            },
            OpKind::AtomicCmpXadd { addr, width, .. },
        ) => checked == addr && u32::from(*access_size) == width.bytes(),
        _ => false,
    }
}

impl RegionEmitter<'_> {
    /// Emit an atomic operation, or a pair that [`is_checked_compare_add`]
    /// accepted.
    pub(super) fn emit_atomic(&mut self, ops: &[SmirOp]) -> Result<bool, LowerError> {
        let op = match ops {
            [first, second] if is_checked_compare_add(first, second) => second,
            _ => &ops[0],
        };
        let atomic = matches!(
            op.kind,
            OpKind::AtomicRmw { .. }
                | OpKind::Cas { .. }
                | OpKind::X86Cmpxchg8b16b { .. }
                | OpKind::AtomicCmpXadd { .. }
        );
        if atomic && !self.asm.has_lse() {
            return Err(unsupported("atomic operation on a host without FEAT_LSE"));
        }
        match &op.kind {
            OpKind::AtomicRmw {
                dst,
                addr,
                src,
                op,
                width,
                ..
            } => self.emit_atomic_rmw(*dst, addr, *src, *op, *width)?,
            OpKind::Cas {
                dst,
                success,
                addr,
                expected,
                new_val,
                width,
                ..
            } => {
                if self.is_used_later(*success) {
                    return Err(unsupported("compare-and-swap status"));
                }
                self.emit_cas(*dst, addr, *expected, *new_val, *width)?;
            }
            OpKind::X86Cmpxchg8b16b { addr, wide, .. } => self.emit_cmpxchg_pair(addr, *wide)?,
            OpKind::AtomicCmpXadd {
                dst_old,
                addr,
                cmp,
                add,
                cond,
                width,
                ..
            } => self.emit_compare_add(*dst_old, addr, (*cmp, *add), *cond, *width)?,
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn is_used_later(&self, reg: VReg) -> bool {
        match reg {
            VReg::Virtual(_) => {
                let last_use = self.insn.last_use.get(&reg);
                last_use.is_some_and(|last| *last > self.insn.op_index)
            }
            _ => true,
        }
    }

    /// Translate an operand for an atomic access of `1 << size` bytes.
    fn emit_atomic_address(&mut self, addr: &Address, size: u32) -> Result<u8, LowerError> {
        let address = self.effective_address(addr)?;
        let host = self.alloc_temp()?;
        self.emit_writable_address(&address, size, AddressMiss::TranslateAligned, host)?;
        if size != 0 {
            let unaligned = self.cold_callout(None);
            let encoded = self
                .asm
                .try_logic_imm(true, Logic::And, S0, host, (1 << size) - 1);
            debug_assert!(encoded);
            self.asm.cbnz(true, S0, unaligned);
        }
        Ok(host)
    }

    /// A LOCK prefix also orders earlier stores before later loads.
    fn emit_locked_barrier(&mut self) {
        match self.options.tso {
            ResolvedTsoStrategy::Relaxed | ResolvedTsoStrategy::HardwareAppleTso => {}
            _ => self.asm.dmb_ish(),
        }
    }

    fn emit_atomic_rmw(
        &mut self,
        dst: VReg,
        addr: &Address,
        src: VReg,
        op: AtomicOp,
        width: MemWidth,
    ) -> Result<(), LowerError> {
        let size = access_size(width)?;
        let value = self.read(src, S1)?;
        if value == S1 {
            return Err(unsupported("atomic operation with an immediate"));
        }
        let host = self.emit_atomic_address(addr, size)?;
        let (op, operand) = match op {
            AtomicOp::Add => (LseOp::Add, value),
            AtomicOp::Sub => {
                self.asm.sub(true, S0, ZR, value);
                (LseOp::Add, S0)
            }
            AtomicOp::And => {
                self.asm.mvn(true, S0, value);
                (LseOp::Clear, S0)
            }
            AtomicOp::Or => (LseOp::Set, value),
            AtomicOp::Xor => (LseOp::Eor, value),
            AtomicOp::Swap => (LseOp::Swap, value),
            AtomicOp::Neg | AtomicOp::Nand => {
                self.emit_exchange_loop(op, value, size, host)?;
                self.emit_locked_barrier();
                self.free_temp(host);
                self.write_value(dst, S1, 8 << size)?;
                return Ok(());
            }
            op => return Err(unsupported(format!("atomic {op:?}"))),
        };
        self.asm.lse_rmw(size, op, operand, S1, host);
        self.emit_locked_barrier();
        self.free_temp(host);
        // The host has zero-extended the old value.
        self.write_value(dst, S1, 8 << size)?;
        Ok(())
    }

    /// Replace the operand at `host` by its negation or by the complement of
    /// its conjunction with `value`, for which the host has no instruction.
    /// Leaves the old value in `S1`, zero-extended.
    fn emit_exchange_loop(
        &mut self,
        op: AtomicOp,
        value: u8,
        size: u32,
        host: u8,
    ) -> Result<(), LowerError> {
        let old = self.alloc_temp()?;
        let retry = self.asm.label();
        self.asm.ldr(size, S1, host, 0);
        self.asm.bind(retry);
        self.asm.mov(true, old, S1);
        if op == AtomicOp::Neg {
            self.asm.sub(true, S0, ZR, old);
        } else {
            self.asm.and(true, S0, old, value);
            self.asm.mvn(true, S0, S0);
        }
        self.asm.casal(size, S1, S0, host);
        self.asm.eor(true, S2, S1, old);
        self.asm.cbnz(true, S2, retry);
        self.free_temp(old);
        Ok(())
    }

    fn emit_cas(
        &mut self,
        dst: VReg,
        addr: &Address,
        expected: VReg,
        new_value: VReg,
        width: MemWidth,
    ) -> Result<(), LowerError> {
        let size = access_size(width)?;
        let expected = self.read(expected, S0)?;
        let new_value = self.read(new_value, S1)?;
        if expected == S0 || new_value == S1 {
            return Err(unsupported("compare-and-swap with an immediate"));
        }
        let host = self.emit_atomic_address(addr, size)?;
        self.asm.mov(true, S1, expected);
        self.asm.casal(size, S1, new_value, host);
        self.emit_locked_barrier();
        self.free_temp(host);
        self.write_value(dst, S1, 8 << size)?;
        Ok(())
    }

    /// CMPccXADD: add to the operand if its comparison with `compared` meets
    /// `condition`. The flags are those of the comparison.
    fn emit_compare_add(
        &mut self,
        dst: VReg,
        addr: &Address,
        (compared, addend): (VReg, VReg),
        condition: Condition,
        width: MemWidth,
    ) -> Result<(), LowerError> {
        let size = access_size(width)?;
        let bits = 8 << size;
        let compared = self.read(compared, S0)?;
        let addend = self.read(addend, S1)?;
        if compared == S0 || addend == S1 {
            return Err(unsupported("compare-and-add with an immediate"));
        }
        let host = self.emit_atomic_address(addr, size)?;
        let old = self.alloc_temp()?;
        self.asm.ldr(size, old, host, 0);

        // Every pass defines all flags again, so the second one can start with
        // those of the first.
        let retry = self.asm.label();
        self.asm.bind(retry);
        let live_after = self.insn.live_after;
        self.insn.live_after |= FlagState::required_flags(condition).0;
        let update = FlagUpdate::All;
        self.emit_sum_of(true, None, old, Operand::Reg(compared), bits, &update)?;
        self.emit_condition_value(condition, S0);
        self.insn.live_after = live_after;

        // The host instruction also stores if the value stays the same.
        self.asm.sub(true, S0, ZR, S0);
        self.asm.and(true, S0, S0, addend);
        self.asm.add(true, S0, old, S0);
        self.asm.mov(true, S1, old);
        self.asm.casal(size, S1, S0, host);
        self.asm.eor(true, S2, S1, old);
        self.asm.mov(true, old, S1);
        self.asm.cbnz(true, S2, retry);
        self.emit_locked_barrier();
        self.write_value(dst, old, bits)?;
        self.free_temp(host);
        self.free_temp(old);
        Ok(())
    }

    /// CMPXCHG8B and CMPXCHG16B, with or without a LOCK prefix. Only ZF
    /// changes.
    fn emit_cmpxchg_pair(&mut self, addr: &Address, wide: bool) -> Result<(), LowerError> {
        self.reserve_temp(NEW_LOW)?;
        self.reserve_temp(NEW_HIGH)?;
        let host = self.emit_atomic_address(addr, if wide { 4 } else { 3 })?;
        self.asm.mov(wide, S0, RAX);
        self.asm.mov(wide, S1, RDX);
        self.asm.mov(wide, NEW_LOW, RBX);
        self.asm.mov(wide, NEW_HIGH, RCX);
        self.asm.caspal(wide, S0, NEW_LOW, host);
        self.emit_locked_barrier();
        self.asm.eor(wide, NEW_LOW, S0, RAX);
        self.asm.eor(wide, NEW_HIGH, S1, RDX);
        self.asm.orr(true, NEW_LOW, NEW_LOW, NEW_HIGH);
        self.asm.dp1(true, dp1::CLZ, NEW_LOW, NEW_LOW);
        self.set_zf(NEW_LOW, 6);
        // A successful exchange leaves all of RAX and RDX alone.
        self.touch(RAX);
        self.touch(RDX);
        self.asm.csel(true, RAX, RAX, S0, cond::EQ);
        self.asm.csel(true, RDX, RDX, S1, cond::EQ);
        for temp in [NEW_LOW, NEW_HIGH, host] {
            self.free_temp(temp);
        }
        Ok(())
    }
}
