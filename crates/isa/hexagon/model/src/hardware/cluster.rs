//! Shared Monitor resources. A core serializes complete issue boundaries.
//! S0–S15 belong to the issuing thread. S16 and above, the JTLB and
//! the cache arrays follow the core (hex_regs.h, HEX_SREG_GLB_START).
use super::{Hardware, HexagonIsa, MODECTL};
use crate::decode::ThreadCommand;
use rax_core::error::{Error, Result};
use rax_core::guest::Endianness;
use serde::{Deserialize, Serialize};
use std::any::Any;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, TryLockError};
use vm_memory::GuestMemoryMmap;

pub const MAX_THREADS: usize = 6;
const HTID: u8 = 8;
const EVB: u8 = 16;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct Pending {
    start: Option<u32>,
    nmi: u8,
    waiting: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThreadFile {
    count: u8,
    requests: [Pending; MAX_THREADS],
    masks: [u32; MAX_THREADS],
    priorities: [u8; MAX_THREADS],
    /// Snapshot of each private SSR.IE && !SSR.EX at publication.
    interruptible: u8,
    pub(super) locks: super::locks::Locks,
}

impl ThreadFile {
    pub(super) fn supported_by(&self, isa: HexagonIsa) -> bool {
        self.count <= HexagonCore::maximum_threads(isa)
    }
}

/// A single Hexagon processor shared by multiple hardware threads.
/// Each thread has separate execution state, including its DMA engine.
/// Cloning the handle shares the same processor.
#[derive(Clone, Debug)]
pub struct HexagonCore {
    pub isa: HexagonIsa,
    count: u8,
    global: Arc<Mutex<Shared>>,
    turns: Arc<Turns>,
}

#[derive(Debug)]
pub struct Shared {
    hardware: Box<Hardware>,
    smir_active: bool,
    created: u32,
    memory: Option<super::vtcm::Binding>,
    /// What the execution engine keeps for all threads of the core.
    pub engine: Option<Box<dyn Any + Send>>,
}

/// Host threads that wait for the processor, and the number of times that
/// one of them got it.
#[derive(Debug, Default)]
struct Turns {
    waiting: AtomicU32,
    taken: AtomicU32,
}

/// Attempts to take the processor before a host thread sleeps. This covers a
/// peer that runs some thousand packets of native code.
const SPINS: u32 = 2000;

impl std::ops::Deref for Shared {
    type Target = Hardware;
    fn deref(&self) -> &Hardware {
        &self.hardware
    }
}
impl std::ops::DerefMut for Shared {
    fn deref_mut(&mut self) -> &mut Hardware {
        &mut self.hardware
    }
}

/// SMIR can invoke arbitrary memory implementations. Reserve the issue
/// boundary while letting callbacks acquire the mutex and see a busy core.
/// Dropping the reservation after an unwind retains the pre-issue image.
pub struct SmirIssue<'a> {
    core: &'a HexagonCore,
    published: bool,
}

impl SmirIssue<'_> {
    pub fn publish(mut self, local: &Hardware) {
        let mut shared = self.core.global.lock().unwrap_or_else(|e| e.into_inner());
        shared.import_global(local);
        shared.smir_active = false;
        self.published = true;
    }
}

impl Drop for SmirIssue<'_> {
    fn drop(&mut self) {
        if !self.published {
            self.core
                .global
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .smir_active = false;
        }
    }
}

impl HexagonCore {
    /// The V68N profile implements up to six threads. The smaller
    /// V66G profile and earlier cores use at most four.
    pub fn new(isa: HexagonIsa, count: u8) -> Result<Self> {
        if !(1..=Self::maximum_threads(isa)).contains(&count) {
            return Err(Error::InvalidConfig(format!(
                "invalid {isa:?} hardware thread count {count}"
            )));
        }
        let mut hw = Box::new(Hardware::new(isa));
        if Hardware::revision(isa) >= 0x66 {
            hw.devices = Some(Box::default());
        }
        if count > 1 {
            hw.threads = Some(Box::new(ThreadFile {
                count,
                requests: Default::default(),
                masks: [0; MAX_THREADS],
                priorities: [0; MAX_THREADS],
                interruptible: 0,
                locks: Default::default(),
            }));
        }
        Ok(Self {
            isa,
            count,
            global: Arc::new(Mutex::new(Shared {
                hardware: hw,
                smir_active: false,
                created: 0,
                memory: None,
                engine: None,
            })),
            turns: Arc::default(),
        })
    }

    pub fn maximum_threads(isa: HexagonIsa) -> u8 {
        if Hardware::revision(isa) >= 0x68 {
            6
        } else {
            4
        }
    }

    pub fn thread_count(&self) -> u8 {
        self.count
    }

    fn available(shared: MutexGuard<'_, Shared>) -> Result<MutexGuard<'_, Shared>> {
        if shared.smir_active {
            return Err(Error::Emulator(
                "Hexagon core is executing a SMIR block".into(),
            ));
        }
        Ok(shared)
    }

    pub fn lock(&self) -> Result<MutexGuard<'_, Shared>> {
        let guard = match self.global.try_lock() {
            Err(TryLockError::WouldBlock) => self.wait_for_turn(),
            result => result.ok(),
        };
        Self::available(guard.ok_or_else(|| Error::Emulator("Hexagon core lock poisoned".into()))?)
    }

    /// None if a thread panicked while it held the lock.
    fn wait_for_turn(&self) -> Option<MutexGuard<'_, Shared>> {
        self.turns.waiting.fetch_add(1, Ordering::Relaxed);
        let mut spins = 0..SPINS;
        let guard = loop {
            std::hint::spin_loop();
            match self.global.try_lock() {
                Err(TryLockError::WouldBlock) if spins.next().is_some() => {}
                Err(TryLockError::WouldBlock) => break self.global.lock().ok(),
                result => break result.ok(),
            }
        };
        self.turns.taken.fetch_add(1, Ordering::Relaxed);
        self.turns.waiting.fetch_sub(1, Ordering::Relaxed);
        guard
    }

    /// Let a host thread that waits for the processor have it. A mutex can
    /// serve the thread that has just released it again and again, while the
    /// guest program there waits for one of its peers.
    pub fn give_way(&self) {
        let taken = self.turns.taken.load(Ordering::Relaxed);
        for attempt in 0..SPINS {
            if self.turns.waiting.load(Ordering::Relaxed) == 0
                || self.turns.taken.load(Ordering::Relaxed) != taken
            {
                return;
            }
            if attempt < SPINS / 10 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
    }

    pub fn begin_smir(&self, local: &mut Hardware) -> Result<SmirIssue<'_>> {
        let mut shared = self.lock()?;
        if local.read(8) >= u32::from(self.count)
            || local.read(29) != shared.read(29)
            || local.thread_mask() != shared.thread_mask()
        {
            return Err(Error::InvalidConfig(
                "inconsistent SMIR hardware profile".into(),
            ));
        }
        local.import_global(&shared);
        shared.smir_active = true;
        Ok(SmirIssue {
            core: self,
            published: false,
        })
    }

    pub fn bind_vcpu(
        &self,
        id: u32,
        mem: &Arc<GuestMemoryMmap>,
        endian: Endianness,
    ) -> Result<Arc<GuestMemoryMmap>> {
        let mut shared = self.lock()?;
        if id >= u32::from(self.count) || shared.created & (1 << id) != 0 {
            return Err(Error::InvalidConfig(
                "duplicate or unimplemented Hexagon thread id".into(),
            ));
        }
        let bus = if let Some(binding) = &shared.memory {
            if !binding.matches(mem, endian) {
                return Err(Error::InvalidConfig(
                    "Hexagon hardware threads require the same memory and byte order".into(),
                ));
            }
            binding.bus.clone()
        } else {
            let binding = super::vtcm::Binding::new(&shared, mem, endian)?;
            let bus = binding.bus.clone();
            shared.memory = Some(binding);
            bus
        };
        shared.created |= 1 << id;
        Ok(bus)
    }

    /// Build the system register projection for a SMIR thread.
    pub fn hardware(&self, id: u32) -> Result<Box<Hardware>> {
        if id >= u32::from(self.count) {
            return Err(Error::InvalidConfig(
                "unimplemented Hexagon hardware thread".into(),
            ));
        }
        let mut hw = Box::new(Hardware::new(self.isa));
        hw.set(HTID, id);
        hw.import_global(&**self.lock()?);
        Ok(hw)
    }
}

impl Hardware {
    pub fn thread_bit(&self) -> u32 {
        1u32.checked_shl(self.get(HTID)).unwrap_or(0)
    }

    pub fn thread_mask(&self) -> u32 {
        self.threads.as_deref().map_or(1, |t| (1u32 << t.count) - 1)
    }

    pub fn import_global(&mut self, source: &Hardware) {
        self.system.banks[0][16..].copy_from_slice(&source.system.banks[0][16..]);
        self.system.banks[1..].copy_from_slice(&source.system.banks[1..]);
        if self.system.tlb.version.number() != source.system.tlb.version.number() {
            self.system.tlb.clone_from(&source.system.tlb);
        }
        if self.icache.version.number() != source.icache.version.number() {
            self.icache.clone_from(&source.icache);
        }
        if self.tags.version.number() != source.tags.version.number() {
            self.tags.clone_from(&source.tags);
        }
        self.threads.clone_from(&source.threads);
        for (own, other) in self.hvx.iter_mut().zip(&source.hvx) {
            if !super::hvx::same_context(own, other) {
                own.clone_from(other);
            }
        }
        self.devices.clone_from(&source.devices);
        if self.threads.is_some() {
            let id = self.get(HTID) as u8;
            self.set(10, self.read_thread(10, id));
            self.set(2, (self.get(2) & 0xff) | self.read_thread(2, id));
        }
    }

    /// Only STID.PRIO is accessible across threads. The software ID
    /// stays private even when the owner changes it during a peer's I/O.
    pub fn read_thread(&self, index: u8, id: u8) -> u32 {
        if let Some(t) = self.threads.as_deref() {
            if id >= t.count {
                return 0;
            }
            return match index {
                2 => u32::from(t.priorities[id as usize]) << 16,
                10 => t.masks[id as usize],
                _ => 0,
            };
        }
        match (index, id) {
            (2, 0) => self.get(2) & 0xff_0000,
            (10, 0) => self.get(10),
            _ => 0,
        }
    }

    pub fn write_thread(&mut self, index: u8, id: u8, value: u32) {
        if let Some(t) = self.threads.as_deref_mut() {
            if id >= t.count {
                return;
            }
            match index {
                2 => t.priorities[id as usize] = (value >> 16) as u8,
                10 => t.masks[id as usize] = value,
                _ => return,
            }
        }
        if self.get(HTID) == u32::from(id) {
            match index {
                2 => self.set(2, (self.get(2) & 0xff) | (value & 0xff_0000)),
                10 => self.set(10, value),
                _ => {}
            }
        }
    }

    pub(super) fn set_interruptible(&mut self, enabled: bool) {
        let bit = self.thread_bit() as u8;
        if let Some(t) = self.threads.as_deref_mut() {
            t.interruptible = (t.interruptible & !bit) | if enabled { bit } else { 0 };
        }
    }

    /// SCHEDCFG.EN prefers the largest numeric priority among eligible
    /// threads, independently for each interrupt. Equal priorities keep
    /// the first thread to reach an issue boundary.
    pub(super) fn steer_interrupts(&self, mut lines: u32) -> u32 {
        let Some(t) = self.threads.as_deref() else {
            return lines;
        };
        let priority = (self.get(2) >> 16) as u8;
        let mut candidates = t.interruptible & self.get(MODECTL) as u8 & !(self.thread_bit() as u8);
        while candidates != 0 && lines != 0 {
            let id = candidates.trailing_zeros() as usize;
            candidates &= candidates - 1;
            let pending = t.requests[id];
            if t.priorities[id] > priority
                && pending.start.is_none()
                && pending.nmi == 0
                && !t.locks.acquiring(id as u8)
            {
                lines &= t.masks[id];
            }
        }
        lines
    }

    /// Apply a complete mask to the other threads. The return value
    /// determines whether this packet also selects its own thread.
    pub fn select_threads(&mut self, command: ThreadCommand, mask: Option<u32>) -> bool {
        let Some(mask) = mask else {
            return true;
        };
        let own = self.thread_bit();
        let selected = mask & self.thread_mask();
        let mut peers = selected & !own;
        let mut mode = self.get(MODECTL);
        let evb = self.get(EVB);
        if let Some(threads) = self.threads.as_deref_mut() {
            while peers != 0 {
                let id = peers.trailing_zeros();
                let bit = 1 << id;
                peers &= !bit;
                let pending = &mut threads.requests[id as usize];
                match command {
                    ThreadCommand::Start => {
                        *pending = Pending {
                            start: Some(evb),
                            ..Default::default()
                        };
                        mode |= bit;
                    }
                    ThreadCommand::Resume => {}
                    ThreadCommand::Nmi if mode & bit != 0 => {
                        if pending.nmi == 0 {
                            pending.waiting = mode & (bit << 16) != 0;
                        }
                        // A second NMI already constitutes a double exception.
                        pending.nmi = (pending.nmi + 1).min(2);
                    }
                    _ => continue,
                }
                mode &= !(bit << 16);
            }
            self.set(MODECTL, mode);
        }
        selected & own != 0
    }

    /// A redirect becomes visible before the target issues its next
    /// packet. It never replaces a partially completed I/O instruction.
    pub fn pending_target(&mut self, pc: u32) -> Option<u32> {
        let id = self.get(HTID) as usize;
        let request = std::mem::take(&mut self.threads.as_deref_mut()?.requests[id]);
        let mut target = None;
        if let Some(address) = request.start {
            self.thread_command(ThreadCommand::Start, pc);
            target = Some(address);
        }
        if request.waiting {
            self.thread_command(ThreadCommand::Wait, pc);
        }
        for _ in 0..request.nmi {
            target = self.thread_command(ThreadCommand::Nmi, target.unwrap_or(pc));
        }
        target
    }

    pub fn valid_topology(&self) -> bool {
        let Some(file) = self.threads.as_deref() else {
            return self.get(HTID) == 0;
        };
        if !(2..=MAX_THREADS as u8).contains(&file.count) || self.get(HTID) >= u32::from(file.count)
        {
            return false;
        }
        let mode = self.get(MODECTL);
        let mask = self.thread_mask();
        if mode & !(mask | mask << 16) != 0 || (mode >> 16) & !mode != 0 {
            return false;
        }
        let own = self.get(HTID) as u8;
        u32::from(file.interruptible) & !mask == 0
            && (u32::from(file.interruptible) & self.thread_bit() != 0) == self.interruptible()
            && self.get(10) == self.read_thread(10, own)
            && self.get(2) & 0xff_0000 == self.read_thread(2, own)
            && file.masks[file.count as usize..].iter().all(|v| *v == 0)
            && file.priorities[file.count as usize..]
                .iter()
                .all(|v| *v == 0)
            && file.locks.valid(self)
            && file.requests.iter().enumerate().all(|(id, r)| {
                let bit = 1 << id;
                if mode & bit == 0 || mode & (bit << 16) != 0 {
                    return *r == Pending::default();
                }
                r.nmi <= 2
                    && (!r.waiting || r.nmi != 0 && r.start.is_none())
                    && r.start.is_none_or(|pc| pc & 255 == 0)
            })
    }
}

impl HexagonCore {
    // Snapshot code may already hold the memory publication lock. An
    // issuing CPU can own the core lock while reaching memory, so refuse
    // concurrent capture instead of inverting the lock order.
    pub fn try_lock(&self) -> Result<MutexGuard<'_, Shared>> {
        Self::available(
            self.global.try_lock().map_err(|_| {
                Error::Emulator("Hexagon core unavailable at snapshot boundary".into())
            })?,
        )
    }
    pub fn detached(&self, local: &Hardware) -> Result<Self> {
        let core = Self::new(self.isa, self.count)?;
        core.lock()?.import_global(local);
        Ok(core)
    }
    pub fn matches(&self, local: &Hardware) -> Result<bool> {
        let mut copy = Box::new(local.clone());
        copy.import_global(&**self.try_lock()?);
        Ok(*copy == *local)
    }
}

impl Hardware {
    pub fn project_clocks(&self, c: &mut [u32; 32]) {
        for (alias, reg) in [(14, 30), (15, 31), (30, 56), (31, 57)] {
            c[alias] = self.read(reg);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smir_excludes_reentry_without_holding_a_mutex_during_callbacks() {
        let core = HexagonCore::new(HexagonIsa::V68, 2).unwrap();
        let mut a = core.hardware(0).unwrap();
        let mut b = core.hardware(1).unwrap();
        let issue = core.begin_smir(&mut a).unwrap();
        a.write(EVB, 0x100);
        assert!(core.global.try_lock().is_ok());
        assert!(core.begin_smir(&mut b).is_err());
        assert!(core.hardware(1).is_err());
        drop(issue);
        assert_eq!(core.hardware(1).unwrap().read(EVB), 0);
        let issue = core.begin_smir(&mut a).unwrap();
        a.write(EVB, 0x200);
        issue.publish(&a);
        assert_eq!(core.hardware(1).unwrap().read(EVB), 0x200);
    }

    #[test]
    fn a_peer_sees_changed_tables_and_their_new_version() {
        use super::super::tlb::Change;
        let core = HexagonCore::new(HexagonIsa::V68, 2).unwrap();
        let mut a = core.hardware(0).unwrap();
        let mut b = core.hardware(1).unwrap();
        let versions = b.table_versions();
        assert_eq!(a.table_versions(), versions);
        let global = Change::Write {
            slot: 3,
            value: 0xc000_0000_f700_0020,
        };
        let private = Change::Write {
            slot: 4,
            value: 0x8050_0000_f700_0020,
        };
        let mut previous = versions[0];
        for change in [global, private, Change::Invalidate { asid: 5 }] {
            a.publish_tlb(change);
            core.lock().unwrap().import_global(&a);
            b.import_global(&core.lock().unwrap());
            assert_eq!(b.system.tlb, a.system.tlb);
            assert_eq!(b.table_versions(), a.table_versions());
            assert_ne!(b.table_versions()[0], previous);
            assert_eq!(b.table_versions()[1], versions[1]);
            previous = b.table_versions()[0];
        }
        // A thread that changes nothing leaves the version as it is.
        core.lock().unwrap().import_global(&b);
        assert_eq!(core.hardware(0).unwrap().table_versions()[0], previous);
    }

    #[test]
    fn a_waiting_host_thread_gets_the_processor() {
        let core = HexagonCore::new(HexagonIsa::V68, 2).unwrap();
        // Nobody waits.
        core.give_way();
        let guard = core.lock().unwrap();
        std::thread::scope(|scope| {
            scope.spawn(|| core.lock().unwrap().write(EVB, 0x300));
            while core.turns.waiting.load(Ordering::Relaxed) == 0 {
                std::thread::yield_now();
            }
            assert_eq!(guard.read(EVB), 0);
            drop(guard);
            while core.turns.taken.load(Ordering::Relaxed) == 0 {
                core.give_way();
            }
            assert_eq!(core.lock().unwrap().read(EVB), 0x300);
        });
        assert_eq!(core.turns.waiting.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn invalid_topologies_cannot_enable_unimplemented_threads_or_invent_requests() {
        let core = HexagonCore::new(HexagonIsa::V68, 2).unwrap();
        let initial = core.hardware(1).unwrap();
        assert!(initial.valid(HexagonIsa::V68));
        let mut too_many = HexagonCore::new(HexagonIsa::V66, 4)
            .unwrap()
            .hardware(0)
            .unwrap();
        too_many.threads.as_deref_mut().unwrap().count = 5;
        assert!(!too_many.valid(HexagonIsa::V66));
        for id in [2, 6, 32, u32::MAX] {
            let mut bad = initial.clone();
            bad.set(HTID, id);
            let _ = bad.idle();
            assert!(!bad.valid(HexagonIsa::V68));
        }
        for mode in [4, 0x2_0001, 0x8000_0000] {
            let mut bad = initial.clone();
            bad.set(MODECTL, mode);
            assert!(!bad.valid(HexagonIsa::V68));
        }
        for count in [0, 1, 7, 32, u8::MAX] {
            let mut bad = initial.clone();
            bad.threads.as_deref_mut().unwrap().count = count;
            assert!(!bad.valid(HexagonIsa::V68));
        }
        let mut bad = initial.clone();
        bad.threads.as_deref_mut().unwrap().requests[1].nmi = 1;
        assert!(!bad.valid(HexagonIsa::V68));
        for id in [1, 2, 5] {
            let mut bad = initial.clone();
            bad.threads.as_deref_mut().unwrap().priorities[id] = 9;
            assert!(!bad.valid(HexagonIsa::V68));
            let mut bad = initial.clone();
            bad.threads.as_deref_mut().unwrap().masks[id] = 0x8000_0000;
            assert!(!bad.valid(HexagonIsa::V68));
            let mut bad = initial.clone();
            bad.threads.as_deref_mut().unwrap().interruptible = 1 << id;
            assert!(!bad.valid(HexagonIsa::V68));
        }
        let mut bad = initial;
        bad.set(super::super::SYSCFG, 1 << 11);
        assert!(!bad.valid(HexagonIsa::V68));
    }
}
