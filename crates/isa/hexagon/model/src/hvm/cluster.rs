//! Virtual processors of one Hexagon virtual machine (HVM 80-NB419-3).
//!
//! §6.2: The machine has one interrupt controller. Its pending bits and
//! global enables are shared, and each processor has local enables. At most
//! one processor takes an interrupt, which clears the pending bit and the
//! global enable in one step.
//!
//! §10.4: `vmstart` hands an offline processor its first PC, stack pointer and
//! map. `vmstop` makes the calling processor available to the next `vmstart`.
//!
//! A change that another processor has to notice raises its [`VcpuKick`]. The
//! processor polls the controller at its next packet boundary, or in front of
//! its next native region.

use super::mmu::AddressSpace;
use rax_core::sync::kick::{VcpuKick, kick_bits};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::SeqCst};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

const FAILED: u32 = u32::MAX;

/// First state of a processor that `vmstart` creates. All other registers are
/// undefined there (§4.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VpStartRequest {
    pub vp_id: u32,
    pub pc: u32,
    pub sp: u32,
    /// The map of the processor that executed `vmstart`.
    pub map: AddressSpace,
}

#[derive(Clone, Copy, Default)]
struct Power {
    online: bool,
    /// The processor is online, but has not started yet.
    request: Option<VpStartRequest>,
}

struct Processor {
    /// Local enables of the interrupt lines.
    enables: AtomicU32,
    kick: Arc<VcpuKick>,
}

/// Shared state of the processors of one virtual machine.
pub struct HvmCluster {
    /// Pending lines in the low half, and globally enabled ones in the high
    /// half.
    lines: AtomicU64,
    processors: Box<[Processor]>,
    power: Mutex<Box<[Power]>>,
}

impl std::fmt::Debug for HvmCluster {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HvmCluster").finish_non_exhaustive()
    }
}

/// Lines that are enabled globally.
fn global(lines: u64) -> u32 {
    (lines >> 32) as u32
}

/// The highest-priority line for a processor with these local enables.
fn first(lines: u64, enables: u32) -> Option<u32> {
    let ready = lines as u32 & global(lines) & enables;
    (ready != 0).then(|| ready.trailing_zeros())
}

impl HvmCluster {
    /// Create a machine with `vp_count` processors, of which the first one is
    /// online. As in the machine with one processor, all lines are enabled
    /// globally and none is enabled locally.
    pub fn new(vp_count: usize) -> Arc<Self> {
        let processors: Box<[_]> = (0..vp_count.max(1))
            .map(|_| Processor {
                enables: AtomicU32::new(0),
                kick: Arc::new(VcpuKick::new()),
            })
            .collect();
        let mut power = vec![Power::default(); processors.len()];
        power[0].online = true;
        Arc::new(Self {
            lines: AtomicU64::new(u64::from(u32::MAX) << 32),
            processors,
            power: Mutex::new(power.into()),
        })
    }

    fn power(&self) -> MutexGuard<'_, Box<[Power]>> {
        self.power.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn vp_count(&self) -> usize {
        self.processors.len()
    }

    pub fn kick_for(&self, vp_id: u32) -> Option<Arc<VcpuKick>> {
        let processor = self.processors.get(vp_id as usize)?;
        Some(processor.kick.clone())
    }

    /// Start the first offline processor on the bootstrap map. Returns its
    /// number, or `u32::MAX` if all of them are online.
    pub fn start_vp(&self, pc: u32, sp: u32) -> u32 {
        self.start_vp_on(pc, sp, AddressSpace::default())
    }

    /// `vmstart(pc, sp)` of a processor that uses `map`.
    pub fn start_vp_on(&self, pc: u32, sp: u32, map: AddressSpace) -> u32 {
        let mut power = self.power();
        let Some(index) = power.iter().position(|state| !state.online) else {
            return FAILED;
        };
        let vp_id = index as u32;
        power[index] = Power {
            online: true,
            request: Some(VpStartRequest { vp_id, pc, sp, map }),
        };
        drop(power);
        self.processors[index]
            .kick
            .raise(kick_bits::IPI | kick_bits::WAKE);
        vp_id
    }

    /// Take the first state of the processor, if `vmstart` left one.
    pub fn take_start_request(&self, vp_id: u32) -> Option<VpStartRequest> {
        self.power().get_mut(vp_id as usize)?.request.take()
    }

    /// `vmstop` of the processor `vp_id`.
    pub fn stop_vp(&self, vp_id: u32) {
        if let Some(state) = self.power().get_mut(vp_id as usize) {
            *state = Power::default();
        }
    }

    pub fn is_online(&self, vp_id: u32) -> bool {
        let power = self.power();
        power.get(vp_id as usize).is_some_and(|state| state.online)
    }

    /// Whether the processor is online and has taken its first state.
    pub(super) fn has_started(&self, vp_id: u32) -> bool {
        let power = self.power();
        let state = power.get(vp_id as usize);
        state.is_some_and(|state| state.online && state.request.is_none())
    }

    pub(super) fn any_online(&self) -> bool {
        self.power().iter().any(|state| state.online)
    }

    fn enables(&self, vp_id: u32) -> u32 {
        self.processors
            .get(vp_id as usize)
            .map_or(0, |processor| processor.enables.load(SeqCst))
    }

    /// Lines that the processor could take if they were pending.
    pub fn eligible_lines(&self, vp_id: u32) -> u32 {
        global(self.lines.load(SeqCst)) & self.enables(vp_id)
    }

    /// The pending line that the processor would take next.
    pub fn next_interrupt(&self, vp_id: u32) -> Option<u32> {
        first(self.lines.load(SeqCst), self.enables(vp_id))
    }

    /// Take that line. No other processor gets it, and it stays disabled
    /// until a processor enables it globally again.
    pub fn take_interrupt(&self, vp_id: u32) -> Option<u32> {
        let enables = self.enables(vp_id);
        let mut taken = None;
        let _ = self.lines.fetch_update(SeqCst, SeqCst, |lines| {
            taken = first(lines, enables);
            taken.map(|line| lines & !(1 << line | 1 << (line + 32)))
        });
        taken
    }

    /// Wake the processors that can take one of these lines now.
    fn wake(&self, bit: u32) {
        let lines = self.lines.load(SeqCst);
        let ready = lines as u32 & global(lines) & bit;
        for processor in &self.processors {
            if ready & processor.enables.load(SeqCst) != 0 {
                processor.kick.raise(kick_bits::IRQ | kick_bits::WAKE);
            }
        }
    }

    /// `vmintop(op, line, target)` of the processor `caller_vp` (A.2.4).
    pub fn intop(&self, caller_vp: u32, op: u32, line: u32, target: u32) -> u32 {
        let Some(caller) = self.processors.get(caller_vp as usize) else {
            return FAILED;
        };
        match op {
            0 => return 0,
            6 => return self.take_interrupt(caller_vp).map_or(FAILED, |_| 0),
            7 => return self.next_interrupt(caller_vp).unwrap_or(FAILED),
            _ => {}
        }
        let Some(bit) = 1u32.checked_shl(line) else {
            return FAILED;
        };
        let (pending, enabled) = (u64::from(bit), u64::from(bit) << 32);
        match op {
            1 => self.lines.fetch_or(enabled, SeqCst),
            2 => self.lines.fetch_and(!enabled, SeqCst),
            3 => caller.enables.fetch_or(bit, SeqCst).into(),
            4 => caller.enables.fetch_and(!bit, SeqCst).into(),
            // §6.7: the other processors no longer take the line. A target
            // that does not exist leaves the enables alone.
            5 if (target as usize) < self.processors.len() => {
                for (index, processor) in self.processors.iter().enumerate() {
                    if index != target as usize {
                        processor.enables.fetch_and(!bit, SeqCst);
                    }
                }
                let target = &self.processors[target as usize];
                target.enables.fetch_or(bit, SeqCst).into()
            }
            8 => {
                let lines = self.lines.load(SeqCst);
                return u32::from(lines & pending != 0)
                    | u32::from(caller.enables.load(SeqCst) & bit != 0) << 1
                    | u32::from(lines & enabled != 0) << 2;
            }
            9 => self.lines.fetch_or(pending, SeqCst),
            10 => self.lines.fetch_and(!pending, SeqCst),
            _ => return FAILED,
        };
        if matches!(op, 1 | 3 | 5 | 9) {
            self.wake(bit);
        }
        0
    }
}

/// Handle to the machine of a processor, or none for the only processor of a
/// machine. It is not a part of the state that is saved and compared.
#[derive(Clone, Debug, Default)]
pub struct ClusterHandle(pub Option<Arc<HvmCluster>>);

impl PartialEq for ClusterHandle {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}
impl Eq for ClusterHandle {}

#[cfg(test)]
mod tests {
    use super::*;

    const GLOBEN: u32 = 1;
    const LOCEN: u32 = 3;
    const AFFINITY: u32 = 5;
    const GET: u32 = 6;
    const PEEK: u32 = 7;
    const STATUS: u32 = 8;
    const POST: u32 = 9;
    const CLEAR: u32 = 10;

    #[test]
    fn multi_vp_start_stop_and_affinity_interrupt_wakeup() {
        let cluster = HvmCluster::new(4);
        assert!(cluster.is_online(0));
        assert!(!cluster.is_online(1));

        let vp1 = cluster.start_vp(0x1000, 0x8000);
        assert_eq!(vp1, 1);
        assert!(cluster.is_online(1) && !cluster.has_started(1));
        let k1 = cluster.kick_for(1).unwrap();
        assert_ne!(k1.take_all() & kick_bits::IPI, 0);
        assert_eq!(
            cluster.take_start_request(1),
            Some(VpStartRequest {
                vp_id: 1,
                pc: 0x1000,
                sp: 0x8000,
                map: AddressSpace::default(),
            })
        );
        assert!(cluster.has_started(1));

        // Route line 5 to VP 1 and post from VP 0.
        assert_eq!(cluster.intop(0, AFFINITY, 5, 1), 0);
        assert_eq!(cluster.intop(0, POST, 5, 0), 0);
        assert_ne!(k1.take_all() & kick_bits::IRQ, 0);
        assert_eq!(cluster.intop(1, PEEK, 0, 0), 5);
        assert_eq!(cluster.intop(1, GET, 0, 0), 0);

        cluster.stop_vp(1);
        assert!(!cluster.is_online(1));
    }

    #[test]
    fn all_processors_share_one_pending_bit_per_line() {
        let cluster = HvmCluster::new(3);
        for vp in 0..2 {
            assert_eq!(cluster.intop(vp, LOCEN, 7, 0), 0);
        }
        assert_eq!(cluster.intop(2, POST, 7, 0), 0);
        assert_eq!(cluster.next_interrupt(0), Some(7));
        assert_eq!(cluster.next_interrupt(1), Some(7));
        // Without a local enable the line is only visible in its status.
        assert_eq!(cluster.next_interrupt(2), None);
        assert_eq!(cluster.intop(2, STATUS, 7, 0), 0b101);
        assert_eq!(cluster.take_interrupt(1), Some(7));
        assert_eq!(cluster.take_interrupt(0), None);
        // It stays disabled until GLOBEN.
        assert_eq!(cluster.intop(2, POST, 7, 0), 0);
        assert_eq!(cluster.next_interrupt(0), None);
        let kick = cluster.kick_for(0).unwrap();
        kick.take_all();
        assert_eq!(cluster.intop(1, GLOBEN, 7, 0), 0);
        assert_ne!(kick.take_all() & kick_bits::IRQ, 0);
        assert_eq!(cluster.next_interrupt(0), Some(7));
        assert_eq!(cluster.intop(2, CLEAR, 7, 0), 0);
        assert_eq!(cluster.next_interrupt(0), None);
    }

    #[test]
    fn affinity_moves_the_local_enable() {
        let cluster = HvmCluster::new(3);
        assert_eq!(cluster.intop(0, LOCEN, 4, 0), 0);
        assert_eq!(cluster.intop(0, AFFINITY, 4, 2), 0);
        let enabled = |vp| cluster.eligible_lines(vp) & 1 << 4 != 0;
        assert_eq!([0, 1, 2].map(enabled), [false, false, true]);
        assert_eq!(cluster.intop(0, AFFINITY, 4, 3), FAILED);
        assert_eq!([0, 1, 2].map(enabled), [false, false, true]);
        assert_eq!(cluster.intop(0, LOCEN, 32, 0), FAILED);
    }

    #[test]
    fn one_processor_takes_each_interrupt() {
        const POSTS: u32 = 4000;
        let cluster = HvmCluster::new(4);
        for vp in 0..4 {
            cluster.intop(vp, LOCEN, 9, 0);
        }
        let taken = AtomicU32::new(0);
        std::thread::scope(|scope| {
            for vp in 0..4 {
                let (cluster, taken) = (&cluster, &taken);
                scope.spawn(move || {
                    while taken.load(SeqCst) < POSTS {
                        if cluster.take_interrupt(vp).is_none() {
                            std::hint::spin_loop();
                            continue;
                        }
                        // The line is disabled now, so this is the only
                        // thread that counts and posts.
                        assert_eq!(cluster.next_interrupt(vp), None);
                        if taken.fetch_add(1, SeqCst) + 1 < POSTS {
                            cluster.intop(vp, POST, 9, 0);
                            cluster.intop(vp, GLOBEN, 9, 0);
                        }
                    }
                });
            }
            cluster.intop(0, POST, 9, 0);
        });
        assert_eq!(taken.load(SeqCst), POSTS);
    }
}
