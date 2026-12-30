//! A-extension and Zacas execution, including architectural fault classification.

use rax_model_riscv::{Insn, Op, Trap, cause};

use super::acc_fault;
use crate::cpu::RiscVCpu;
use crate::memory::{Access, AtomicOp as MemoryAtomicOp};

impl RiscVCpu {
    // ---------------------------------------------------------------
    // A-extension.
    // ---------------------------------------------------------------

    pub(super) fn exec_lrsc(&mut self, insn: &Insn) -> Result<(), Trap> {
        let addr = self.x(insn.rs1) & self.xmask();
        let is_d = matches!(insn.op, Op::LrD | Op::ScD);
        let size = if is_d { 8 } else { 4 };
        if addr % size as u64 != 0 {
            let c = if matches!(insn.op, Op::ScW | Op::ScD) {
                cause::STORE_MISALIGNED
            } else {
                cause::LOAD_MISALIGNED
            };
            return Err(Trap {
                cause: c,
                tval: addr,
            });
        }
        atomic_fence(insn, true);
        let access = if matches!(insn.op, Op::LrW | Op::LrD) {
            Access::Load
        } else {
            Access::Store
        };
        let physical = match self.data_address(addr, access) {
            Ok(address) => address,
            Err(trap) => {
                self.clear_reservation();
                return Err(trap);
            }
        };
        match insn.op {
            Op::LrW => {
                let mut bytes = [0; 4];
                self.mem
                    .load_reserved(physical, &mut bytes)
                    .map_err(|_| acc_fault(false, addr))?;
                let v = u32::from_le_bytes(bytes);
                self.log_value(false, addr, size, v.into());
                self.reservation = Some(physical);
                self.set_x(insn.rd, v as i32 as i64 as u64);
            }
            Op::LrD => {
                let mut bytes = [0; 8];
                self.mem
                    .load_reserved(physical, &mut bytes)
                    .map_err(|_| acc_fault(false, addr))?;
                let v = u64::from_le_bytes(bytes);
                self.log_value(false, addr, size, v.into());
                self.reservation = Some(physical);
                self.set_x(insn.rd, v);
            }
            Op::ScW | Op::ScD => {
                let eligible = self.reservation.take() == Some(physical);
                let value = self.x(insn.rs2);
                let ok = self
                    .mem
                    .store_conditional(physical, &value.to_le_bytes()[..size], eligible)
                    .map_err(|_| acc_fault(true, addr))?;
                if ok {
                    self.log_value(true, addr, size, value.into());
                }
                self.set_x(insn.rd, if ok { 0 } else { 1 });
            }
            _ => unreachable!(),
        }
        atomic_fence(insn, false);
        Ok(())
    }

    // RISC-V Privileged 1.13 Machine Cause: read-phase AMO failures are stores.
    pub(super) fn exec_amo(&mut self, insn: &Insn) -> Result<(), Trap> {
        let address = self.x(insn.rs1) & self.xmask();
        let size = match insn.op {
            Op::AmoswapD
            | Op::AmoaddD
            | Op::AmoxorD
            | Op::AmoandD
            | Op::AmoorD
            | Op::AmominD
            | Op::AmomaxD
            | Op::AmominuD
            | Op::AmomaxuD => 8,
            _ => 4,
        };
        if address & (u64::from(size) - 1) != 0 {
            return Err(Trap {
                cause: cause::STORE_MISALIGNED,
                tval: address,
            });
        }
        let operation = amo_operation(insn.op, self.x(insn.rs2));
        atomic_fence(insn, true);
        let old = self.exchange(address, size, operation)?;
        atomic_fence(insn, false);
        self.set_x(
            insn.rd,
            if size == 4 {
                old as u32 as i32 as i64 as u64
            } else {
                old as u64
            },
        );
        Ok(())
    }

    pub(super) fn exec_amocas(&mut self, insn: &Insn) -> Result<(), Trap> {
        let address = self.x(insn.rs1) & self.xmask();
        let size = match insn.op {
            Op::AmocasW => 4,
            Op::AmocasD => 8,
            Op::AmocasQ => 16,
            _ => unreachable!(),
        };
        if address & (u64::from(size) - 1) != 0 {
            return Err(Trap {
                cause: cause::STORE_MISALIGNED,
                tval: address,
            });
        }
        let pair = insn.op == Op::AmocasQ || (insn.op == Op::AmocasD && self.rv32());
        let expected = self.cas_operand(insn.rd, pair);
        let replacement = self.cas_operand(insn.rs2, pair);
        atomic_fence(insn, true);
        let operation = MemoryAtomicOp::CompareExchange {
            expected,
            replacement,
        };
        let old = self.exchange(address, size, operation)?;
        atomic_fence(insn, false);
        if pair {
            if insn.rd != 0 {
                self.set_x(insn.rd, old as u64);
                self.set_x(insn.rd + 1, (old >> self.cfg.xlen.bits()) as u64);
            }
        } else {
            self.set_x(
                insn.rd,
                if size == 4 {
                    old as u32 as i32 as i64 as u64
                } else {
                    old as u64
                },
            );
        }
        Ok(())
    }

    /// Apply `operation` to `size` bytes at the virtual `address`, and return what
    /// they were.
    fn exchange(
        &mut self,
        address: u64,
        size: u8,
        operation: MemoryAtomicOp,
    ) -> Result<u128, Trap> {
        let physical = self.data_address(address, Access::Store)?;
        let old = self
            .mem
            .atomic(physical, size, operation)
            .map_err(|_| acc_fault(true, address))?;
        self.log_value(false, address, size.into(), old);
        // A comparison that fails stores nothing.
        if let Some(new) = operation.replacement(old, size) {
            self.log_value(true, address, size.into(), new);
        }
        Ok(old)
    }

    fn cas_operand(&self, register: u8, pair: bool) -> u128 {
        if pair && register == 0 {
            return 0;
        }
        let low = u128::from(self.x(register));
        if pair {
            low | (u128::from(self.x(register + 1)) << self.cfg.xlen.bits())
        } else {
            low
        }
    }
}

fn amo_operation(op: Op, source: u64) -> MemoryAtomicOp {
    match op {
        Op::AmoswapW | Op::AmoswapD => MemoryAtomicOp::Exchange(source),
        Op::AmoaddW | Op::AmoaddD => MemoryAtomicOp::Add(source),
        Op::AmoxorW | Op::AmoxorD => MemoryAtomicOp::Xor(source),
        Op::AmoandW | Op::AmoandD => MemoryAtomicOp::And(source),
        Op::AmoorW | Op::AmoorD => MemoryAtomicOp::Or(source),
        Op::AmominW | Op::AmominD => MemoryAtomicOp::SignedMin(source),
        Op::AmomaxW | Op::AmomaxD => MemoryAtomicOp::SignedMax(source),
        Op::AmominuW | Op::AmominuD => MemoryAtomicOp::UnsignedMin(source),
        Op::AmomaxuW | Op::AmomaxuD => MemoryAtomicOp::UnsignedMax(source),
        _ => unreachable!(),
    }
}

// A stronger host ordering is permitted by RVWMO; both bits retain SC ordering.
fn atomic_fence(insn: &Insn, before: bool) {
    use std::sync::atomic::{Ordering, fence};
    let acquire = insn.raw & (1 << 26) != 0;
    let release = insn.raw & (1 << 25) != 0;
    if acquire && release {
        fence(Ordering::SeqCst);
    } else if before && release {
        fence(Ordering::Release);
    } else if !before && acquire {
        fence(Ordering::Acquire);
    }
}

#[cfg(test)]
mod tests;
