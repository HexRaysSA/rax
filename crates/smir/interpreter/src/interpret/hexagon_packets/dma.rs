//! DMA advances between packets. Its writes must survive rollback of the
//! issuing thread, whereas DMLINK participates in the packet store log.
use super::*;
use rax_core::error::MemoryAccessKind::{Read, Write};
use rax_model_hexagon::{
    decode::SystemOperation,
    dma::{Issue, Port},
};

impl PacketMemory<'_> {
    fn dma_address(&self, address: u32, len: usize, write: bool) -> Result<u64, MemoryError> {
        let (physical, remaining) =
            self.walk_as(address.into(), if write { Write } else { Read }, true)?;
        if len > remaining {
            return Err(MemoryError::OutOfBounds {
                addr: address.into(),
            });
        }
        Ok(physical)
    }

    pub(super) fn dma_link(&mut self, tail: u32, next: u32) -> Result<(), MemoryError> {
        let addr = self.dma_address(tail, 4, true)?;
        self.inner.probe_write(addr, 4)?;
        let bytes = if self.scalar_endian() == Endian::Big {
            next.to_be_bytes()
        } else {
            next.to_le_bytes()
        };
        self.writes.push(PacketWrite {
            addr,
            data: bytes.to_vec(),
        });
        Ok(())
    }

    pub(super) fn dma_tick(&mut self, context: &mut SmirContext) {
        if let ArchRegState::Hexagon(h) = &mut context.arch_regs
            && h.dma.running()
        {
            h.dma.tick(context.insn_count, &mut DmaPort(self));
            // A stalled background request is not an exception of the
            // unrelated instruction about to issue. Retry on DMWait/Poll.
            self.hardware.fault.set(None);
            self.walk_failure.set(None);
        }
    }

    pub(super) fn prepare_dma(
        &mut self,
        context: &mut SmirContext,
        body: &[SmirOp],
    ) -> Option<BlockResult> {
        let ArchRegState::Hexagon(h) = &mut context.arch_regs else {
            return None;
        };
        if h.dma.configuration(0) == 0 {
            return None;
        }
        let command = body
            .iter()
            .take_while(|op| op.kind.hexagon_clock_profile().is_none())
            .find_map(|op| match op.kind {
                OpKind::HexagonSystem(SystemOperation::Dma(operation)) => Some(operation.command),
                _ => None,
            })?;
        match h.dma.prepare(command, &mut DmaPort(self)) {
            Ok(Issue::Ready) => None,
            Ok(Issue::Exception) => Some(BlockResult::Exit(ExitReason::Interrupt { vector: 0x28 })),
            Ok(Issue::Retry) => Some(BlockResult::Continue(context.pc)),
            Err((error, write)) => {
                let reason = self.walk_exit(context.pc, error, write);
                Some(self.hardware.failure(context, reason))
            }
        }
    }
}

struct DmaPort<'a, 'b>(&'a mut PacketMemory<'b>);

impl Port for DmaPort<'_, '_> {
    type Error = (MemoryError, bool);

    fn big_endian(&self) -> bool {
        self.0.scalar_endian() == Endian::Big
    }
    fn read(&mut self, address: u32, bytes: &mut [u8]) -> Result<(), Self::Error> {
        self.0
            .dma_address(address, bytes.len(), false)
            .and_then(|at| self.0.inner.read(at, bytes))
            .map_err(|error| (error, false))
    }
    fn writable(&mut self, address: u32, len: usize) -> Result<(), Self::Error> {
        self.0
            .dma_address(address, len, true)
            .and_then(|at| self.0.inner.probe_write(at, len))
            .map_err(|error| (error, true))
    }
    fn write(&mut self, address: u32, bytes: &[u8]) -> Result<(), Self::Error> {
        self.0
            .dma_address(address, bytes.len(), true)
            .and_then(|at| {
                self.0.inner.probe_write(at, bytes.len())?;
                self.0.inner.write(at, bytes)
            })
            .map_err(|error| (error, true))
    }
}
