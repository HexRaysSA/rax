//! DMA bursts use the same physical reservation domain as CPU stores.
//! Only DMLINK itself goes through the issuing packet's store buffer.
use super::*;
use crate::{
    HexagonDma,
    decode::DmaCommand,
    dma::{Issue, Port},
    memory_access::Target,
};
use rax_core::error::MemoryAccessKind::{Read, Write};
use rax_memory::reservations;

struct Ram<'a>(&'a HexagonVcpu);

impl Ram<'_> {
    fn map(&self, address: u32, len: usize, write: bool) -> Result<u64> {
        let (physical, remaining) = self.0.translated_as(
            address,
            if write { Write } else { Read },
            Target::Ordinary,
            true,
        )?;
        if len > remaining {
            return Err(Error::Emulator("DMA burst crosses mapped extent".into()));
        }
        self.0.require_ram_span(physical, len)?;
        Ok(physical)
    }
}

impl Port for Ram<'_> {
    type Error = Error;

    fn big_endian(&self) -> bool {
        self.0.endian == Endianness::Big
    }
    fn read(&mut self, address: u32, bytes: &mut [u8]) -> Result<()> {
        let physical = self.map(address, bytes.len(), false)?;
        self.0
            .monitor
            .read_protected(&self.0.mem, physical, bytes)
            .map_err(Error::from)
    }
    fn writable(&mut self, address: u32, len: usize) -> Result<()> {
        let physical = self.map(address, len, true)?;
        reservations::preflight_write(&self.0.mem, physical, len).map_err(Error::from)
    }
    fn write(&mut self, address: u32, bytes: &[u8]) -> Result<()> {
        let physical = self.map(address, bytes.len(), true)?;
        self.0.note_store(physical, bytes.len());
        self.0
            .monitor
            .write(&self.0.mem, physical, bytes)
            .map_err(Error::from)
    }
}

impl HexagonVcpu {
    pub(super) fn dma_tick(&mut self) {
        if self.packets_until_dma() == 0 {
            let mut engine = self.dma;
            engine.tick(self.packets, &mut Ram(self));
            self.dma = engine;
        }
    }

    /// Packets that can retire before the DMA engine works again.
    pub(crate) fn packets_until_dma(&self) -> u64 {
        self.dma.packets_until_step(self.packets)
    }

    pub(super) fn prepare_dma(&mut self, command: DmaCommand) -> Result<Option<VcpuExit>> {
        let mut engine = self.dma;
        let result = engine.prepare(command, &mut Ram(self));
        // These transfers already took place, even if a later page failed.
        self.dma = engine;
        match result? {
            Issue::Ready => Ok(None),
            Issue::Retry => {
                self.effects.dma_retry = true;
                Ok(None)
            }
            Issue::Exception => Ok(Some(VcpuExit::Exception(0x28))),
        }
    }

    pub(crate) fn issue_dma(
        &self,
        command: DmaCommand,
        first: u32,
        second: u32,
    ) -> Result<(u32, Option<HexagonDma>)> {
        if self.dma.link(command, first) {
            let address = Ram(self).map(first, 4, true)?;
            let bytes = match self.endian {
                Endianness::Big => second.to_be_bytes(),
                Endianness::Little => second.to_le_bytes(),
            };
            self.write_packet_memory(address, &bytes)?;
        }
        Ok(self.dma.command(command, first, second))
    }
}
