//! Instructions that access memory in another way than an ordinary load or
//! store: locked accesses, copies, physical loads and the DMA engine.
use super::*;
use crate::decode::physical_word_address;
use crate::memory_access::width_bytes;
use rax_core::error::MemoryAccessKind;

impl HexagonVcpu {
    pub(super) fn serve_load_locked(&mut self, dst: u8, base: u8, width: MemWidth) -> Outcome {
        let address = self.general(base);
        let alignment = width_bytes(width);
        if !address.is_multiple_of(alignment) {
            return Err(Error::AlignmentFault {
                pc: self.regs.pc().into(),
                address: address.into(),
                alignment,
                access: MemoryAccessKind::Read,
            });
        }
        let value = self.load_locked_value(address, width)?;
        let dst = usize::from(dst);
        if width == MemWidth::Double {
            self.regs.r[dst & !1] = value as u32;
            self.regs.r[dst | 1] = (value >> 32) as u32;
        } else {
            self.regs.r[dst] = value as u32;
        }
        self.retire_service()
    }

    /// An address without its alignment never matches a reservation, so that
    /// the store fails without an access.
    pub(super) fn serve_store_conditional(
        &mut self,
        src: u8,
        base: u8,
        width: MemWidth,
        predicate: u8,
    ) -> Outcome {
        let success = self.store_conditional(self.general(base), width, src)?;
        let value = if success { 0xff } else { 0 };
        self.regs.set_predicate(predicate.into(), value);
        self.retire_service()
    }

    pub(super) fn copy_memory(&mut self, destination: u8, source: u8, modifier: u8) -> Outcome {
        const NOT_VALID: u8 = 0x15;
        if self.hardware().is_none_or(|hw| hw.vtcm_range().is_none()) {
            return Ok(Some(VcpuExit::Exception(NOT_VALID)));
        }
        let length = self.regs.c[6 + usize::from(modifier)];
        self.memory_copy(self.general(destination), self.general(source), length)?;
        self.retire_service()
    }

    pub(super) fn load_physical(&mut self, dst: u8, address: [u8; 2]) -> Outcome {
        if self.privileged().is_none() {
            return Ok(Some(VcpuExit::Exception(decode::SUPERVISOR_PRIVILEGE)));
        }
        let [low, high] = address.map(|register| self.general(register));
        let value = self.read_physical_word(physical_word_address(low, high))?;
        self.regs.r[usize::from(dst)] = value;
        self.retire_service()
    }

    pub(super) fn command_dma(&mut self, operation: DmaOperation<u8>) -> Outcome {
        let command = operation.command;
        if command.monitor_only() && self.privileged().is_none() {
            return Ok(Some(VcpuExit::Exception(decode::SUPERVISOR_PRIVILEGE)));
        }
        if let Some(exit) = self.prepare_dma(command)? {
            return Ok(Some(exit));
        }
        if std::mem::take(&mut self.effects.dma_retry) {
            // The engine still works, and the packet runs again.
            return Ok(None);
        }
        let input = |register: Option<u8>| register.map_or(0, |register| self.general(register));
        let (first, second) = (input(operation.first), input(operation.second));
        let (result, next) = self.issue_dma(command, first, second)?;
        if let Some(next) = next {
            self.dma = next;
        }
        if let Some(dst) = operation.dst {
            self.regs.r[usize::from(dst)] = result;
        }
        if command.synchronizes() {
            fence(Ordering::SeqCst);
        }
        self.retire_service()
    }
}
