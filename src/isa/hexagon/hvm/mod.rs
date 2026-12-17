//! Guest-mode services of the Hexagon Virtual Machine (80-NB419-3).
pub(crate) mod cluster;
pub(crate) mod events;
pub(crate) mod interrupts;
pub(crate) mod mmu;
#[cfg(test)]
mod mmu_tests;
pub(crate) mod time;

use mmu::AddressSpace;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Hvm {
    pub(crate) endian: crate::config::Endianness,
    pub(crate) map: AddressSpace,
    pub(crate) user: bool,
    pub(crate) events: events::EventState,
    pub(crate) interrupts: interrupts::Interrupts,
    pub(crate) time: time::Time,
    #[serde(skip)]
    pub(crate) vp_id: u32,
    #[serde(skip)]
    pub(crate) cluster: cluster::ClusterHandle,
}

impl Hvm {
    /// Start a Guest-mode virtual processor on its bootstrap mapping.
    pub fn new(endian: crate::config::Endianness) -> Self {
        Self {
            endian,
            ..Self::default()
        }
    }

    /// Attach this HVM instance to a multi-VP [`cluster::HvmCluster`].
    pub fn attach_cluster(&mut self, vp_id: u32, cluster: std::sync::Arc<cluster::HvmCluster>) {
        self.vp_id = vp_id;
        self.cluster = cluster::ClusterHandle(Some(cluster));
    }

    pub(crate) fn valid(&self, endian: crate::config::Endianness) -> bool {
        self.endian == endian
            && self.map.valid()
            && self.events.valid()
            && self.time.timer.valid()
            && !(self.interrupts.waiting && (self.user || self.events.stopped))
    }

    /// A.2.2 and A.2.6. A walk is made on every access. There are no
    /// translations to invalidate, even when vmclrmap spans the entire VA
    /// space. Only a successful vmnewmap replaces the active root.
    pub(crate) fn memory_call(&mut self, number: u8, r0: u32, r1: u32) -> Option<u32> {
        match number {
            10 => Some(0),
            11 => Some(self.map.new_map(r0, r1)),
            _ => None,
        }
    }
}

pub(crate) fn trap_word(reg: u8, imm: u8) -> u32 {
    0x5480_c000 | (u32::from(reg) << 16) | (u32::from(imm & 0xf8) << 5) | (u32::from(imm & 7) << 2)
}

pub(crate) fn trap_operands(word: u32) -> Option<(u8, u8)> {
    if word & 0xffe0_20e3 != 0x5480_0000 || word & 0xc000 == 0 {
        return None;
    }
    let reg = ((word >> 16) & 31) as u8;
    let imm = (((word >> 5) & 0xf8) | ((word >> 2) & 7)) as u8;
    Some((reg, imm))
}
