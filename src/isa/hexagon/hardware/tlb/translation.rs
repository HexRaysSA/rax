//! JTLB lookups use the packet-entry SSR, even for an SSR write in another slot.
use super::super::{Hardware, Privilege, SSR};
use crate::error::MemoryAccessKind::{self, Fetch, Read, Write};
use crate::isa::hexagon::memory_access::Target;

pub(crate) struct Mapping {
    pub physical: u64,
    pub remaining: usize,
    pub multiple: bool,
    pub cache: u8,
    pub global: bool,
}

impl Hardware {
    /// V69 PRM Table 8-15. Check X/R/W before U. Monitor bypasses
    /// permissions, but still goes through the JTLB with MMUEN set.
    pub(crate) fn translate(
        &self,
        address: u32,
        access: MemoryAccessKind,
        packet_pc: u32,
        target: Target,
    ) -> Result<Mapping, u8> {
        self.translate_as(address, access, packet_pc, target, self.privilege())
    }

    pub(crate) fn translate_as(
        &self,
        address: u32,
        access: MemoryAccessKind,
        packet_pc: u32,
        target: Target,
        mode: Privilege,
    ) -> Result<Mapping, u8> {
        let asid = (self.get(SSR) >> 8) & 0x7f;
        let key = (asid << 20) | (address >> 12);
        let mut hits = self.system.tlb.entries().filter(|entry| entry.matches(key));
        let Some(entry) = hits.next() else {
            return Err(match access {
                Fetch => 0x60 + u8::from((packet_pc ^ address) >> 12 != 0),
                Read => 0x70,
                Write => 0x71,
            });
        };
        let pte = entry.0;
        if mode != Privilege::Monitor {
            let (bit, denied, supervisor) = match access {
                Fetch => (31, 0x11, 0x12),
                Read => (29, 0x22, 0x24),
                Write => (30, 0x23, 0x25),
            };
            if pte & (1 << bit) == 0 {
                return Err(denied);
            }
            if mode == Privilege::User && pte & (1 << 28) == 0 {
                return Err(supervisor);
            }
        }
        // PA[35] is PTE[61]. The page mask removes the descriptor's
        // size marker and all lower bits before adding the VA offset.
        let mask = (1u64 << entry.page_shift()) - 1;
        let base = ((pte & 0x00ff_ffff) << 11) | (((pte >> 61) & 1) << 35);
        let offset = u64::from(address) & mask;
        let physical = (base & !mask) | offset;
        let length = usize::try_from(mask - offset + 1).unwrap_or(usize::MAX);
        let cache = ((pte >> 24) & 15) as u8;
        let remaining = target
            .hardware_extent(physical, length, cache)
            .ok_or(0x26u8)?;
        let remaining = self.device_extent(physical, remaining, target, access)?;
        self.check_vtcm_page(physical, mask + 1, target)?;
        Ok(Mapping {
            physical,
            remaining,
            multiple: hits.next().is_some(),
            cache,
            global: entry.global(),
        })
    }
}
