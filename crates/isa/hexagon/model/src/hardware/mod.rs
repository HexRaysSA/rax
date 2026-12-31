//! Monitor system register file. The instruction carries a seven-bit
//! number. The selected processor defines which of those addresses exist.
//! V69 PRM pp.312,346–347 and Qualcomm's Hexagon sim DSP register map
//! (hexagon-sysemu-28-sept-2026, hex_regs.h, genptr.c, hexagon_globalreg.c).
use rax_core::guest::HexagonIsa;
use serde::{Deserialize, Serialize};
mod cluster;
mod copy;
pub use cluster::HexagonCore;
pub use cluster::{MAX_THREADS, ThreadFile};
mod events;
mod guest;
pub mod hvx;
pub mod icache;
pub use events::Event;
mod interrupts;
mod locks;
mod native;
mod subsystem;
pub use locks::LockPoll;
mod tags;
mod threads;
mod version;
mod vtcm;
pub use threads::ThreadState;
pub mod tlb;

pub const GUEST_PRIVILEGE: u8 = 0x1a;
const BADVA0: u8 = 4;
const SSR: u8 = 6;
const MODECTL: u8 = 17;
const SYSCFG: u8 = 18;
const L2GCA: u32 = 1 << 31;
const PCYCLE: u8 = 30;
const IPEND: u8 = 101;
const IAD: u8 = 102;
const UM: u32 = 1 << 16;
const EX: u32 = 1 << 17;
const GM: u32 = 1 << 19;
const BVS: u32 = 1 << 22;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Privilege {
    Monitor,
    Guest,
    User,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Hardware {
    /// Carried separately by the multi-thread checkpoint format.
    #[serde(skip)]
    pub threads: Option<Box<ThreadFile>>,
    /// Immutable snapshots shared across Monitor issue and checkpoint views.
    #[serde(skip)]
    pub hvx: hvx::Bank,
    #[serde(skip)]
    pub devices: Option<Box<rax_devices_hexagon::subsystem::Subsystem>>,
    pub system: SystemFile,
    pub guest: [u32; 4],
    pub icache: icache::Array,
    pub tags: tags::Tags,
}

// Preserve the exact register and TLB projection used by HS002/3.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SystemFile {
    // Split into banks to keep the checkpoint fixed size.
    banks: [[u32; 32]; 4],
    tlb: tlb::Tlb,
}

impl Hardware {
    pub fn revision(isa: HexagonIsa) -> u8 {
        use HexagonIsa::*;
        match isa {
            V4 => 0x04,
            V5 => 0x05,
            V55 => 0x55,
            V60 => 0x60,
            V62 => 0x62,
            V65 => 0x65,
            V66 => 0x66,
            V67 => 0x67,
            V68 => 0x68,
            V69 => 0x69,
        }
    }

    pub fn new(isa: HexagonIsa) -> Self {
        let revision = u32::from(Self::revision(isa));
        let mut hw = Self {
            threads: None,
            hvx: Default::default(),
            devices: None,
            system: SystemFile::default(),
            guest: [0; 4],
            icache: Default::default(),
            tags: Default::default(),
        };
        hw.set(SSR, EX);
        hw.set(12, 0x8fff_0000); // VWCTRL
        hw.set(MODECTL, 1); // Thread zero running
        hw.set(27, 0xde00); // CFGBASE in 64 KiB units
        hw.set(29, 0x8d00 | revision);
        hw
    }

    /// Monitor board configuration page. Addresses are physical bytes.
    /// The geometry follows the V68 sim, limited to the configured threads.
    /// Absent peripherals and unassigned words read as zero.
    pub fn config_word(&self, address: u64) -> Option<u32> {
        let offset = address.checked_sub(u64::from(self.get(27)) << 16)?;
        Some(match offset {
            0x08 if self.devices.is_some() => (rax_devices_hexagon::subsystem::BASE >> 16) as u32,
            0x28 if self.devices.is_some() => (rax_devices_hexagon::subsystem::FAST >> 16) as u32,
            0x2c => tlb::COUNT,          // JTLB entries
            0x30 if self.has_hvx() => 1, // coprocessor present
            0x34 if self.has_hvx() => hvx::CONTEXTS as u32,
            0x38 => self.vtcm().map_or(0, |v| v.base >> 16),
            0x3c => self.vtcm().map_or(0, |v| v.size >> 10),
            0xb0 => self.vtcm().map_or(0, |v| v.bank_width),
            0x40 | 0x44 => 0x400,
            0x48 => self.thread_mask(),
            0x50 => 128,                              // L2 line size in bytes
            0x68 if self.get(29) & 0xff >= 0x68 => 1, // User DMA
            0x6c if self.get(29) & 0xff >= 0x60 => 7,
            0x00..=0xff => 0,
            _ => return None,
        })
    }

    fn get(&self, index: u8) -> u32 {
        self.system.banks[usize::from(index >> 5)][usize::from(index & 31)]
    }

    fn set(&mut self, index: u8, value: u32) {
        self.system.banks[usize::from(index >> 5)][usize::from(index & 31)] = value;
        if index == SSR && self.threads.is_some() {
            self.set_interruptible(self.interruptible());
        }
    }

    /// The EX bit overrides the saved UM and GM during exception entry.
    pub fn privilege(&self) -> Privilege {
        let ssr = self.get(SSR);
        if ssr & EX != 0 || ssr & UM == 0 {
            Privilege::Monitor
        } else if ssr & GM != 0 {
            Privilege::Guest
        } else {
            Privilege::User
        }
    }

    pub fn monitor(&self) -> bool {
        self.privilege() == Privilege::Monitor
    }

    pub fn cycle_access(&self) -> bool {
        self.get(SSR) & (1 << 23) != 0
    }

    pub fn pcycle(&self) -> u64 {
        u64::from(self.get(PCYCLE)) | (u64::from(self.get(PCYCLE + 1)) << 32)
    }

    /// Cycles that a packet adds to PCYCLE under this SYSCFG.
    fn packet_cycles(config: u32) -> u32 {
        // Qualcomm sim translate.c PCYCLES_PER_PACKET.
        if config & (1 << 6) != 0 { 3 } else { 0 }
    }

    /// Cycles that the next packet adds to PCYCLE.
    pub fn pcycle_step(&self) -> u32 {
        Self::packet_cycles(self.get(SYSCFG))
    }

    pub fn seed_clocks(&mut self, c: &[u32; 32]) {
        if (self.get(56) != c[30] || self.get(57) != c[31])
            && let Some(devices) = self.devices.as_deref_mut()
        {
            devices.reseed();
        }
        for (reg, control) in [(PCYCLE, 14), (56, 30)] {
            self.set(reg, c[control]);
            self.set(reg + 1, c[control + 1]);
        }
    }

    pub fn matches_clocks(&self, c: &[u32; 32]) -> bool {
        self.get(PCYCLE) == c[14]
            && self.get(PCYCLE + 1) == c[15]
            && self.get(56) == c[30]
            && self.get(57) == c[31]
    }

    /// Numbers of the current contents of the translation buffer and of the
    /// instruction cache. A copy with other contents has another number, also
    /// if a peer thread made the change.
    pub fn table_versions(&self) -> [u64; 2] {
        [self.system.tlb.version, self.icache.version].map(version::Version::number)
    }

    pub fn exception_active(&self) -> bool {
        self.get(SSR) & EX != 0
    }

    pub fn mmu_enabled(&self) -> bool {
        self.get(SYSCFG) & 1 != 0
    }

    /// Inspect an S register without changing the execution privilege.
    /// Unimplemented addresses in this model read as zero.
    pub fn read(&self, index: u8) -> u32 {
        match index {
            9 => self.get(BADVA0 + u8::from(self.get(SSR) & BVS != 0)),
            20 => (self.get(IPEND) & 0xffff) | (self.get(IAD) << 16),
            0..=105 => self.get(index),
            _ => 0,
        }
    }

    /// Bits of an S register that a transfer writes. The others keep their
    /// value, except in ELR, where they become zero.
    pub fn writable(index: u8) -> u32 {
        match index {
            2 => 0x00ff_00ff, // STID
            // S-register transfers on pre-V81 cores preserve the high
            // half. SETIMASK and IASSIGNW have their own 32-bit path.
            10 => 0xffff,
            3 | 36 | 38 => !3, // ELR and breakpoint PCs
            SSR => !0x8000,
            7 => 0xef1f_00db, // CCR
            11 | 16 => !0xff, // GEVB and EVB
            SYSCFG => 0x7fff_e3ff,
            21 | 22 => 0x03ff_03ff, // VID and VID1
            23 => 0x1ff,
            25 => 0x11f,
            33 => 0x1fff_ffff,
            37 | 39 => 0x03ff_8fff,
            42 => 1,
            0 | 1 | 4 | 5 | 12 | 24 | 26 | 28 | 30 | 31 | 34 | 35 | 41 | 43..=55 | 58 | 77 | 80 => {
                u32::MAX
            }
            _ => 0,
        }
    }

    pub fn write(&mut self, index: u8, value: u32) {
        let mask = Self::writable(index);
        if index == 3 {
            // Software writes to ELR clear both low bits. Hardware entry
            // can still save the exact PC of a misaligned fetch.
            self.set(index, value & mask);
        } else if mask != 0 {
            let value = (self.get(index) & !mask) | (value & mask);
            self.set(index, value);
            if matches!(index, 2 | 10) {
                self.write_thread(index, self.get(8) as u8, value);
            }
        }
    }

    pub fn global_active(&self) -> bool {
        self.get(SYSCFG) & L2GCA != 0
    }

    pub fn retire(&mut self, entry_config: u32, launch_global: bool) {
        // The global operation publishes coherent rows at commit. Model
        // a one-packet drain, observable to the next SYSCFG reader.
        if launch_global || self.global_active() {
            let config = self.get(SYSCFG) & !L2GCA;
            self.set(SYSCFG, config | if launch_global { L2GCA } else { 0 });
        }
        self.advance_clocks(entry_config, 1);
    }

    fn advance_clocks(&mut self, config: u32, packets: u64) {
        self.advance_timer(packets.into());
        // PCYCLE is advanced after a write, independently of the QTimer.
        let cycles = packets.wrapping_mul(Self::packet_cycles(config).into());
        if cycles != 0 {
            let time = self.pcycle().wrapping_add(cycles);
            self.set(PCYCLE, time as u32);
            self.set(PCYCLE + 1, (time >> 32) as u32);
        }
    }

    /// Whether packets that access no system state only advance the clocks.
    /// This excludes an active global cache operation, which ends with the
    /// next packet, hardware stepping, a wait for a hardware lock, and a timer
    /// with bits that the next packet clears. Peer threads must not issue
    /// packets at the same time.
    pub fn only_counts_packets(&self) -> bool {
        !self.idle()
            && !self.acquiring()
            && !self.global_active()
            && !self.single_step()
            && !self.timer_overflows()
    }

    /// Account for packets under the conditions of `only_counts_packets`, at
    /// most `packets_until_timer` of them.
    pub fn retire_packets(&mut self, count: u64) {
        debug_assert!(self.only_counts_packets());
        self.advance_clocks(self.get(SYSCFG), count);
    }

    pub fn from_registers(banks: [[u32; 32]; 4]) -> Option<Self> {
        // HS001 could not acquire a lock and contained no TLB file.
        let hw = Self {
            threads: None,
            hvx: Default::default(),
            devices: None,
            system: SystemFile {
                banks,
                ..Default::default()
            },
            guest: [0; 4],
            icache: Default::default(),
            tags: Default::default(),
        };
        (hw.get(SYSCFG) & tlb::LOCK_MASK == 0 && hw.get(3) & 3 == 0).then_some(hw)
    }

    pub fn valid(&self, isa: HexagonIsa) -> bool {
        let reset = Self::new(isa);
        self.valid_mode()
            && self.threads.as_deref().is_none_or(|t| t.supported_by(isa))
            && self.icache.valid(reset.get(29) as u8)
            && self.tags.valid(reset.get(29) as u8)
            && self
                .devices
                .as_deref()
                .is_none_or(|d| Self::revision(isa) >= 0x66 && d.valid())
            && (0..128).all(|index| {
                let hardware_bits = if index == SYSCFG {
                    tlb::LOCK_MASK | L2GCA
                } else if index == 10 {
                    0xffff_0000
                } else {
                    0
                };
                // The hardware exception path records the complete PC in ELR.
                matches!(index, 3 | 8 | 56 | 57 | IPEND | IAD | MODECTL)
                    || (self.get(index) ^ reset.get(index))
                        & !(Self::writable(index) | hardware_bits)
                        == 0
            })
    }
}

use super::decode::{SupervisorOperation, SupervisorTransfer};

/// Both sides of the transfer at packet entry. Publication waits for
/// retirement even if a different slot has already completed device I/O.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Transfer {
    pub access: SupervisorTransfer,
    pub system: [u32; 2],
    pub gpr: [u32; 2],
    pub peers: [u32; MAX_THREADS],
    pub priority_target: Option<u8>,
}

impl Transfer {
    pub fn new(
        access: SupervisorTransfer,
        hardware: &Hardware,
        regs: &rax_state::hexagon::HexagonRegisters,
    ) -> Self {
        let mut transfer = Self {
            access,
            system: [0; 2],
            gpr: [0; 2],
            peers: if access.addresses_threads() {
                std::array::from_fn(|i| hardware.read_thread(access.system, i as u8))
            } else {
                [0; MAX_THREADS]
            },
            priority_target: None,
        };
        for half in 0..=u8::from(access.pair) {
            transfer.system[half as usize] = hardware.read(access.system + half);
            transfer.gpr[half as usize] = regs.r[(access.gpr + half) as usize];
        }
        // SETPRIO may share a packet with device I/O. Preserve both
        // operands but only replace the selected priority byte on commit.
        if let SupervisorOperation::SetPriority { predicate } = access.operation {
            transfer.priority_target = Some(regs.p[predicate as usize]);
            transfer.gpr[0] = (transfer.gpr[0] & 0xff) << 16;
        }
        transfer
    }

    pub fn publish(self, hardware: &mut Hardware) {
        if let Some(id) = self.priority_target {
            hardware.write_thread(2, id, self.gpr[0]);
        } else if self.access.addresses_threads() {
            if self.access.writes_system() {
                for (id, value) in self.peers.into_iter().enumerate() {
                    hardware.write_thread(10, id as u8, value);
                }
            }
        } else if matches!(self.access.operation, SupervisorOperation::Interrupt(_)) {
            if self.access.writes_system() {
                hardware.update_interrupt(self.access.system == IAD, self.gpr[0]);
            }
        } else if self.access.operation != SupervisorOperation::Read {
            for half in 0..=u8::from(self.access.pair) {
                hardware.write(self.access.system + half, self.gpr[half as usize]);
            }
        }
    }
}
