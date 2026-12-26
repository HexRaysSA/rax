//! Guest-mode services of the Hexagon Virtual Machine (80-NB419-3).
pub mod cluster;
pub mod events;
pub mod interrupts;
pub mod mmu;
#[cfg(test)]
mod mmu_tests;
pub mod time;

use mmu::AddressSpace;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Hvm {
    pub endian: rax_core::guest::Endianness,
    pub map: AddressSpace,
    pub user: bool,
    pub events: events::EventState,
    pub interrupts: interrupts::Interrupts,
    pub time: time::Time,
    #[serde(skip)]
    pub vp_id: u32,
    #[serde(skip)]
    pub cluster: cluster::ClusterHandle,
}

impl Hvm {
    /// Start a Guest-mode virtual processor on its bootstrap mapping.
    pub fn new(endian: rax_core::guest::Endianness) -> Self {
        Self {
            endian,
            ..Self::default()
        }
    }

    /// Make this processor the one with the number `vp_id` in a machine with
    /// several of them. It waits for `vmstart` unless it is online already.
    pub fn attach_cluster(&mut self, vp_id: u32, cluster: std::sync::Arc<cluster::HvmCluster>) {
        self.vp_id = vp_id;
        self.events.stopped |= !cluster.has_started(vp_id);
        self.cluster = cluster::ClusterHandle(Some(cluster));
    }

    /// What a stopped processor does next. In a cluster, `vmstart` of another
    /// processor gives it a new state. The registers keep nothing of what it
    /// did before (§4.3).
    pub fn resume_stopped(&mut self, r: &mut [u32; 32]) -> events::Resume {
        use events::Resume;
        let Some(cluster) = &self.cluster.0 else {
            return Resume::Stop;
        };
        if let Some(start) = cluster.take_start_request(self.vp_id) {
            self.events = events::EventState::default();
            self.interrupts.waiting = false;
            self.user = false;
            self.map = start.map;
            *r = [0; 32];
            r[events::SP] = start.sp;
            return Resume::Transfer(start.pc);
        }
        // A processor that failed without an event vector is still online. It
        // ends the machine, and so does the last one that stops.
        if cluster.is_online(self.vp_id) || !cluster.any_online() {
            Resume::Stop
        } else {
            Resume::Wait
        }
    }

    pub fn valid(&self, endian: rax_core::guest::Endianness) -> bool {
        self.endian == endian
            && self.map.valid()
            && self.events.valid()
            && self.time.timer.valid()
            && !(self.interrupts.waiting && (self.user || self.events.stopped))
    }

    /// A.2.2 and A.2.6. A walk is made on every access. There are no
    /// translations to invalidate, even when vmclrmap spans the entire VA
    /// space. Only a successful vmnewmap replaces the active root.
    pub fn memory_call(&mut self, number: u8, r0: u32, r1: u32) -> Option<u32> {
        match number {
            10 => Some(0),
            11 => Some(self.map.new_map(r0, r1)),
            _ => None,
        }
    }
}

pub fn trap_word(reg: u8, imm: u8) -> u32 {
    0x5480_c000 | (u32::from(reg) << 16) | (u32::from(imm & 0xf8) << 5) | (u32::from(imm & 7) << 2)
}

pub fn trap_operands(word: u32) -> Option<(u8, u8)> {
    if word & 0xffe0_20e3 != 0x5480_0000 || word & 0xc000 == 0 {
        return None;
    }
    let reg = ((word >> 16) & 31) as u8;
    let imm = (((word >> 5) & 0xf8) | ((word >> 2) & 7)) as u8;
    Some((reg, imm))
}
