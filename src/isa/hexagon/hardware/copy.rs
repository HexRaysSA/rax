//! L6_memcpy uses normal page permissions, one translation per buffer,
//! and a 128-byte L2 line on both board profiles. V67 PRM "Memory Copy"
//! specifies two local buffers. V69 PRM p. 236 specifies an AXI source.
use super::Hardware;
use crate::error::MemoryAccessKind::{Read, Write};
use crate::isa::hexagon::memory_access::Target;

pub(crate) struct CopyPlan {
    pub source: u64,
    pub destination: u64,
    pub bytes: usize,
    pub multiple: bool,
}

impl Hardware {
    pub(crate) fn memory_copy_plan(
        &self,
        pc: u32,
        destination: u32,
        source: u32,
        modifier: u32,
    ) -> Result<CopyPlan, (u8, u32)> {
        let bank = self.vtcm_range().ok_or((0x15, pc))?;
        // Widen before adding one. Mu=0xffffffff denotes 4 GiB, not
        // zero bytes. Check the physical capacity before allocating.
        let bytes = u64::from(modifier) + 1;
        if bytes & 127 != 0 || bytes > bank.end - bank.start || source & 127 != 0 {
            return Err((0x26, source));
        }
        if destination & 127 != 0 {
            return Err((0x26, destination));
        }
        if !self.mmu_enabled() {
            return Err((0x26, source));
        }
        let bytes = bytes as usize;
        let buffer = |address, access, local| {
            let hit = self
                .translate(address, access, pc, Target::Vector)
                .map_err(|cause| (cause, address))?;
            if hit.remaining < bytes
                || bank.contains(&hit.physical) != local
                || self.config_word(hit.physical).is_some()
            {
                return Err((0x26, address));
            }
            Ok(hit)
        };
        // Apply the rule of the selected V66G or V68N profile. The public
        // V66 and V68 manuals do not independently settle the source type.
        let from = buffer(source, Read, self.read(29) & 0xff < 0x68)?;
        let to = buffer(destination, Write, true)?;
        Ok(CopyPlan {
            source: from.physical,
            destination: to.physical,
            bytes,
            multiple: from.multiple || to.multiple,
        })
    }
}
