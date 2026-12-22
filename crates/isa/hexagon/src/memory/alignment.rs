//! V68 section 5.1.3 alignment, before execution or MMIO routing.

use crate::cpu::{BranchTarget, HexagonVcpu};
use crate::decode::{AddrMode, DecodedInsn, MULTIPLE_REGISTER_WRITES};
use crate::execute::destinations;
use crate::memory_access::{
    ScalarMemoryAccess, duplicate_write, scalar_memory_access, width_bytes,
};
use rax_contracts::VcpuExit;
use rax_core::error::{Error, MemoryAccessKind, Result};
use rax_memory::reservations::Reservation;

impl HexagonVcpu {
    pub(crate) fn execute_aligned_insn(
        &mut self,
        insn: DecodedInsn,
        packet_pc: u32,
        immext: Option<u32>,
        new_r: &mut [Option<u32>; 32],
        new_p: &mut [Option<u8>; 4],
        branch: &mut Option<BranchTarget>,
    ) -> Result<Option<VcpuExit>> {
        let mut operand = scalar_memory_access(&insn);
        // A successful store-conditional necessarily uses the reservation's
        // address. A failed reservation performs no memory access in this CPU.
        if let DecodedInsn::StoreCond {
            base,
            width,
            success_pred: Some(_),
            ..
        } = insn
        {
            if self.monitor.get()
                == Some(Reservation {
                    address: u64::from(self.regs.r[base as usize]),
                    size: width_bytes(width) as u8,
                })
            {
                operand = Some(ScalarMemoryAccess {
                    address: AddrMode::Offset { base, offset: 0 },
                    width,
                    access: MemoryAccessKind::Write,
                    predicate: None,
                });
            }
        }
        if let Some(operand) = operand {
            let cancelled = operand
                .predicate
                .is_some_and(|predicate| !self.eval_pred(predicate, new_p));
            if !cancelled {
                // V68 Table 8-15 gives a duplicate GPR (0x1d) priority
                // over alignment faults (0x20/0x21). Check load destinations
                // before issuing an MMIO read, including the deferred result.
                if duplicate_write(&insn).is_some() {
                    return Ok(Some(VcpuExit::Exception(MULTIPLE_REGISTER_WRITES)));
                }
                let (address, _) = self.resolve_addr(operand.address);
                let mut mask = destinations(&insn);
                while mask != 0 {
                    let index = mask.trailing_zeros() as usize;
                    if new_r[index].is_some()
                        || (index == 31 && branch.as_ref().is_some_and(|b| b.is_call))
                    {
                        return Ok(Some(VcpuExit::Exception(MULTIPLE_REGISTER_WRITES)));
                    }
                    mask &= mask - 1;
                }
                let alignment = width_bytes(operand.width);
                if address % alignment != 0 {
                    self.set_pc(packet_pc);
                    return Err(Error::AlignmentFault {
                        pc: packet_pc as u64,
                        address: address as u64,
                        alignment,
                        access: operand.access,
                    });
                }
            }
        }
        // Each slot records its own write enables. Equal results still
        // conflict, while a cancelled producer claims no register at all.
        // Explicit .new consumers read the earlier slots through prior_r.
        let mut slot = [None; 32];
        let exit = self.execute_insn(insn, packet_pc, immext, new_r, &mut slot, new_p, branch)?;
        if branch.as_ref().is_some_and(|b| b.is_call) && (new_r[31].is_some() || slot[31].is_some())
        {
            return Ok(Some(VcpuExit::Exception(MULTIPLE_REGISTER_WRITES)));
        }
        for (prior, result) in new_r.iter_mut().zip(slot) {
            if let Some(value) = result {
                if prior.is_some() {
                    return Ok(Some(VcpuExit::Exception(MULTIPLE_REGISTER_WRITES)));
                }
                *prior = Some(value);
            }
        }
        match exit {
            Some(exit @ VcpuExit::MmioWrite { .. }) => {
                self.effects.outputs.push_back(exit);
                Ok(None)
            }
            Some(read @ VcpuExit::MmioRead { .. }) => {
                // V65+ permits a slot 1 store followed by a slot 0 load.
                // Both addresses and write claims have now passed their
                // checks. Deliver the buffered device write first. The
                // outstanding input remains in pending_mmio, so the next
                // step requests it without executing either slot again.
                Ok(Some(self.effects.outputs.pop_front().unwrap_or(read)))
            }
            result => Ok(result),
        }
    }
}
