//! V68 PRM §§3.3.4 and 5.12. A locked access occupies slot 0, after
//! all faulting work in its packet. The shared physical monitor covers
//! exactly four or eight bytes, independent of the guest's data byte order.

use crate::cpu::HexagonVcpu;
use crate::decode::MemWidth;
use crate::memory_access::width_bytes;
use rax_core::error::Result;
use rax_core::guest::Endianness;
use rax_memory::reservations;

impl HexagonVcpu {
    pub(crate) fn load_locked(
        &self,
        addr: u32,
        width: MemWidth,
        dst: u8,
        results: &mut [Option<u32>; 32],
    ) -> Result<()> {
        let value = self.load_locked_value(addr, width)?;
        if width == MemWidth::Double {
            let pair = usize::from(dst & !1);
            results[pair] = Some(value as u32);
            results[pair + 1] = Some((value >> 32) as u32);
        } else {
            results[usize::from(dst)] = Some(value as u32);
        }
        Ok(())
    }

    /// End the reservation of this processor, if it has one. Only its own
    /// packets make one, so without any in the process there is no need for
    /// the locks of the memory.
    pub(crate) fn end_reservation(&self) {
        if reservations::reservations_active() {
            self.monitor.clear();
        }
    }

    pub(crate) fn load_locked_value(&self, addr: u32, width: MemWidth) -> Result<u64> {
        let addr = self.exclusive_address(addr, rax_core::error::MemoryAccessKind::Read)?;
        let size = width_bytes(width) as usize;
        self.require_ram_span(addr, size)?;
        // A failed access must preserve the preceding LL. Validate the
        // complete immutable mapping before installing a new reservation.
        reservations::preflight_read(&self.mem, addr, size)?;
        let bytes = self.monitor.read_exclusive(&self.mem, addr, size)?;
        Ok(if width == MemWidth::Double {
            let pair = bytes.try_into().expect("doubleword LL");
            match self.endian {
                Endianness::Little => u64::from_le_bytes(pair),
                Endianness::Big => u64::from_be_bytes(pair),
            }
        } else {
            let word = bytes.try_into().expect("word LL");
            u64::from(match self.endian {
                Endianness::Little => u32::from_le_bytes(word),
                Endianness::Big => u32::from_be_bytes(word),
            })
        })
    }

    pub(crate) fn store_conditional(&self, addr: u32, width: MemWidth, src: u8) -> Result<bool> {
        let value = if width == MemWidth::Double {
            let pair = usize::from(src & !1);
            u64::from(self.regs.r[pair]) | (u64::from(self.regs.r[pair + 1]) << 32)
        } else {
            u64::from(self.regs.r[usize::from(src)])
        };
        self.store_conditional_value(addr, width, value)
    }

    pub(crate) fn store_conditional_value(
        &self,
        addr: u32,
        width: MemWidth,
        value: u64,
    ) -> Result<bool> {
        let size = width_bytes(width) as u8;
        // The low 12 bits are identical in every HVM page size. Without
        // a possible match there is no memory or page-table access.
        let Some(right) = self
            .monitor
            .get()
            .filter(|right| right.size == size && (right.address as u32 ^ addr) & 0xfff == 0)
        else {
            self.monitor.clear();
            return Ok(false);
        };
        let address = self.exclusive_address(addr, rax_core::error::MemoryAccessKind::Write)?;
        if right.address != address {
            // A mismatched SC consumes the right without probing the address.
            self.monitor.clear();
            return Ok(false);
        }
        self.require_ram_span(address, usize::from(size))?;
        reservations::preflight_write(&self.mem, address, usize::from(size))?;
        self.note_store(address, usize::from(size));
        // write_exclusive rechecks and consumes the reservation under the
        // same allocation locks as invalidation and publication. Comparing
        // loaded bytes would miss identical writes and ABA sequences.
        let result = if width == MemWidth::Double {
            let bytes = match self.endian {
                Endianness::Little => value.to_le_bytes(),
                Endianness::Big => value.to_be_bytes(),
            };
            self.monitor.write_exclusive(&self.mem, address, &bytes)?
        } else {
            let value = value as u32;
            let bytes = match self.endian {
                Endianness::Little => value.to_le_bytes(),
                Endianness::Big => value.to_be_bytes(),
            };
            self.monitor.write_exclusive(&self.mem, address, &bytes)?
        };
        Ok(result)
    }
}
