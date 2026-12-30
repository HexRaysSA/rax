//! Architectural memory access helpers for the Sv39 integration.

use rax_memory::log::AccessLog;
use rax_model_riscv::csr::SATP;
use rax_model_riscv::decode::decode_with_parcel_fetch;
use rax_model_riscv::vector::VectorMemory;
use rax_model_riscv::{Insn, Priv, Trap, Xlen};

use super::sv39::{Access, PAGE_SIZE, SATP_MODE_SHIFT, SATP_MODE_SV39, Sv39};
use crate::cpu::RiscVCpu;

const MSTATUS_MPP_SHIFT: u32 = 11;
const MSTATUS_MPRV: u64 = 1 << 17;
const MSTATUS_SUM: u64 = 1 << 18;
const MSTATUS_MXR: u64 = 1 << 19;
const CACHE_BLOCK_SIZE: usize = 64;
const CACHE_BLOCK_MASK: u64 = !(CACHE_BLOCK_SIZE as u64 - 1);

/// Loads and stores share the effective privilege and address space.
/// Each access still requests its own permissions from the page walker.
pub(crate) struct DataMemory<'a> {
    pub(crate) memory: &'a mut dyn rax_model_riscv::Memory,
    pub(crate) translation: Option<Sv39>,
    pub(crate) log: &'a mut AccessLog,
}

impl DataMemory<'_> {
    fn load_pages(&mut self, address: u64, mut data: &mut [u8]) -> Result<(), Trap> {
        let Some(state) = self.translation else {
            return self
                .memory
                .read(address, data)
                .map_err(|_| Access::Load.access_fault(address));
        };
        let mut next = address;
        while !data.is_empty() {
            let size = page_extent(next, data.len());
            let (chunk, rest) = data.split_at_mut(size);
            let physical = state.translate(self.memory, self.log, next, Access::Load)?;
            self.memory
                .read(physical, chunk)
                .map_err(|_| Access::Load.access_fault(next))?;
            next = next.wrapping_add(size as u64);
            data = rest;
        }
        Ok(())
    }

    /// Adds to `done` how many bytes have been stored, also if the store fails.
    fn store_pages(&mut self, address: u64, data: &[u8], done: &mut usize) -> Result<(), Trap> {
        let Some(state) = self.translation else {
            self.memory
                .write(address, data)
                .map_err(|_| Access::Store.access_fault(address))?;
            *done += data.len();
            return Ok(());
        };
        let mut next = address;
        let mut data = data;
        while !data.is_empty() {
            let size = page_extent(next, data.len());
            let (chunk, rest) = data.split_at(size);
            let physical = state.translate(self.memory, self.log, next, Access::Store)?;
            self.memory
                .write(physical, chunk)
                .map_err(|_| Access::Store.access_fault(next))?;
            *done += size;
            next = next.wrapping_add(size as u64);
            data = rest;
        }
        Ok(())
    }
}

impl VectorMemory for DataMemory<'_> {
    fn load(&mut self, address: u64, data: &mut [u8]) -> Result<(), Trap> {
        self.load_pages(address, data)?;
        if self.log.is_on() {
            self.log.add(false, address, data);
        }
        Ok(())
    }

    fn store(&mut self, address: u64, data: &[u8]) -> Result<(), Trap> {
        let mut done = 0;
        let result = self.store_pages(address, data, &mut done);
        if self.log.is_on() {
            self.log.add(true, address, &data[..done]);
        }
        result
    }
}

impl RiscVCpu {
    pub(crate) fn supplies_sv39(&self) -> bool {
        self.cfg.xlen == Xlen::Rv64 && !self.cfg.isa.xsoteria && self.mem.supports_sv39()
    }

    pub(crate) fn satp(&self) -> u64 {
        if self.supplies_sv39() {
            return self.ext_csr.get(&SATP).copied().unwrap_or(0);
        }
        0
    }

    pub(crate) fn write_satp(&mut self, value: u64) {
        if !self.supplies_sv39() {
            return;
        }
        match value >> SATP_MODE_SHIFT {
            0 => {
                self.ext_csr.remove(&SATP);
            }
            SATP_MODE_SV39 => {
                self.ext_csr.insert(SATP, value);
            }
            _ => {}
        }
    }

    pub(crate) fn active_translation(&self, access: Access) -> Option<Sv39> {
        let satp = self.ext_csr.get(&SATP).copied()?;
        if satp >> SATP_MODE_SHIFT != SATP_MODE_SV39 || !self.supplies_sv39() {
            return None;
        }
        let privilege = match (self.priv_, self.mstatus & MSTATUS_MPRV != 0, access) {
            (Priv::Machine, true, Access::Load | Access::Store | Access::CacheManagement) => {
                match (self.mstatus >> MSTATUS_MPP_SHIFT) & 3 {
                    0 => Priv::User,
                    1 => Priv::Supervisor,
                    _ => Priv::Machine,
                }
            }
            _ => self.priv_,
        };
        (privilege != Priv::Machine).then_some(Sv39 {
            satp,
            privilege,
            sum: self.mstatus & MSTATUS_SUM != 0,
            mxr: self.mstatus & MSTATUS_MXR != 0,
        })
    }

    pub(crate) fn data_address(
        &mut self,
        virtual_address: u64,
        access: Access,
    ) -> Result<u64, Trap> {
        match self.active_translation(access) {
            Some(state) => state.translate(
                self.mem.as_mut(),
                &mut self.access_log,
                virtual_address,
                access,
            ),
            None => Ok(virtual_address),
        }
    }

    /// Log an access that did not go through [`DataMemory`]. `value` has the
    /// byte at the lowest address in its lowest bits.
    #[inline]
    pub(crate) fn log_value(&mut self, is_write: bool, address: u64, size: usize, value: u128) {
        if self.access_log.is_on() {
            let bytes = value.to_le_bytes();
            self.access_log.add(is_write, address, &bytes[..size]);
        }
    }

    pub(crate) fn load_bytes(&mut self, address: u64, data: &mut [u8]) -> Result<(), Trap> {
        let translation = self.active_translation(Access::Load);
        DataMemory {
            memory: self.mem.as_mut(),
            translation,
            log: &mut self.access_log,
        }
        .load(address, data)
    }

    pub(crate) fn load_value(&mut self, address: u64, size: usize) -> Result<u64, Trap> {
        let mut data = [0; 8];
        self.load_bytes(address, &mut data[..size])?;
        Ok(u64::from_le_bytes(data))
    }

    pub(crate) fn store_bytes(&mut self, address: u64, data: &[u8]) -> Result<(), Trap> {
        let translation = self.active_translation(Access::Store);
        DataMemory {
            memory: self.mem.as_mut(),
            translation,
            log: &mut self.access_log,
        }
        .store(address, data)
    }

    pub(crate) fn fetch_instruction_parcels(&mut self, pc: u64) -> Result<Insn, Trap> {
        let cfg = self.cfg;
        let access = Access::Fetch;
        let Some(state) = self.active_translation(access) else {
            return decode_with_parcel_fetch(pc, cfg.xlen, &cfg.isa, |address| {
                self.mem
                    .fetch_u16(address)
                    .map_err(|_| access.access_fault(address))
            });
        };

        let first_physical =
            state.translate(self.mem.as_mut(), &mut self.access_log, pc, access)?;
        decode_with_parcel_fetch(pc, cfg.xlen, &cfg.isa, |address| {
            let physical = if address / PAGE_SIZE == pc / PAGE_SIZE {
                // Both parcels in one page have the same mapping and permissions.
                // The translation belongs to this instruction only.
                (first_physical & !(PAGE_SIZE - 1)) | (address & (PAGE_SIZE - 1))
            } else {
                state.translate(self.mem.as_mut(), &mut self.access_log, address, access)?
            };
            self.read_translated_parcel(physical, address)
        })
    }

    pub(crate) fn manage_cache_block(&mut self, address: u64) -> Result<(), Trap> {
        let access = Access::CacheManagement;
        if let Some(state) = self.active_translation(access) {
            let physical =
                state.translate(self.mem.as_mut(), &mut self.access_log, address, access)?
                    & CACHE_BLOCK_MASK;
            self.mem
                .probe_cache_block(physical, CACHE_BLOCK_SIZE, false)
                .map_err(|_| access.access_fault(address))?;
        }
        Ok(())
    }

    pub(crate) fn zero_cache_block(&mut self, address: u64) -> Result<(), Trap> {
        if let Some(state) = self.active_translation(Access::Store) {
            let access = Access::Store;
            let physical =
                state.translate(self.mem.as_mut(), &mut self.access_log, address, access)?
                    & CACHE_BLOCK_MASK;
            self.mem
                .probe_cache_block(physical, CACHE_BLOCK_SIZE, true)
                .and_then(|()| self.mem.write(physical, &[0; CACHE_BLOCK_SIZE]))
                .map_err(|_| access.access_fault(address))?;
            if self.access_log.is_on() {
                let block = address & CACHE_BLOCK_MASK;
                self.access_log.add(true, block, &[0; CACHE_BLOCK_SIZE]);
            }
            Ok(())
        } else {
            self.store_bytes(address & CACHE_BLOCK_MASK, &[0; CACHE_BLOCK_SIZE])
        }
    }

    pub(crate) fn inspect_instruction(&self, address: u64) -> Result<Insn, Trap> {
        decode_with_parcel_fetch(address, self.cfg.xlen, &self.cfg.isa, |parcel| {
            self.inspect_parcel(parcel)
        })
    }

    fn inspect_parcel(&self, address: u64) -> Result<u16, Trap> {
        if let Some(state) = self.active_translation(Access::Fetch) {
            let physical = state.inspect_fetch(self.mem.as_ref(), address)?;
            return self.read_translated_parcel(physical, address);
        }
        self.mem
            .fetch_u16(address)
            .map_err(|_| Access::Fetch.access_fault(address))
    }

    fn read_translated_parcel(&self, physical: u64, virtual_address: u64) -> Result<u16, Trap> {
        let mut bytes = [0; 2];
        self.mem
            .read_translated_fetch(physical, &mut bytes)
            .map_err(|_| Access::Fetch.access_fault(virtual_address))?;
        Ok(u16::from_le_bytes(bytes))
    }

    pub(crate) fn fetch_table_entry(&mut self, address: u64, size: usize) -> Result<u64, Trap> {
        let mut bytes = [0; 8];
        let data = &mut bytes[..size];
        let result = if let Some(state) = self.active_translation(Access::Fetch) {
            let access = Access::Fetch;
            let physical =
                state.translate(self.mem.as_mut(), &mut self.access_log, address, access)?;
            self.mem.read_translated_fetch(physical, data)
        } else {
            self.mem.read(address, data)
        };
        result.map_err(|_| Access::Fetch.access_fault(address))?;
        Ok(u64::from_le_bytes(bytes))
    }
}

fn page_extent(address: u64, remaining: usize) -> usize {
    let offset = address & (PAGE_SIZE - 1);
    remaining.min((PAGE_SIZE - offset) as usize)
}
