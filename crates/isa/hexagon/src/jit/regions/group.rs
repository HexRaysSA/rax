//! Regions of the hardware threads of one core.
//!
//! A thread runs regions while it has the lock of the core. Its peers are
//! then at packet boundaries, so memory and the shared system registers only
//! change through this thread, and the lock orders all accesses between two
//! threads. When a thread gets the lock again, it takes over what its peers
//! did in the meantime:
//!
//! - The numbers of the translation buffer and of the instruction cache show
//!   new contents, and the page directory counts stores to code pages.
//! - Stores to a page that a peer marked as code, or in which it holds a
//!   reservation, have to reach the vCPU.
//! - Another thread can use the same vector context.
//!
//! CPUs outside of the core do not wait for this lock. While one can access
//! the memory, the regions keep the order of the packets and have no pointers
//! for stores.
use super::*;
use rax_memory::reservations::Monitor;
use rax_model_hexagon::hardware::{MAX_THREADS, hvx};

/// Packets of a thread before its peers get the core. In native code this is
/// some microseconds.
const PACKETS: u64 = 4096;
/// Packets among them that the vCPU executes, at more than a microsecond
/// each.
const CALLOUTS: u32 = 16;

/// What the threads know about each other.
#[derive(Default)]
struct Group {
    /// The exclusive monitors of all threads that ran.
    monitors: [Option<Monitor>; MAX_THREADS],
    /// Changes when a thread marks a page of code or page tables.
    marks: u64,
}

/// State of a thread for its next turn.
#[derive(Default)]
pub(super) struct Turn {
    /// Value of `Group::marks` when this thread last tested its pages.
    marks: u64,
    /// The vector context whose registers the frame holds. This reference
    /// keeps its address from being used again.
    context: hvx::Context,
}

impl Regions {
    fn begin_turn(&mut self, cpu: &HexagonVcpu, group: &Group) {
        let hw = cpu.hardware().expect("Monitor thread");
        let own = hw.read(8) as usize;
        let private = cpu.has_private_memory(group.monitors.iter().flatten());
        // A thread cannot give up pointers while it waits for the lock.
        self.share(
            cpu,
            !private,
            private && !reservations::write_watches_active(),
        );
        if self.turn.marks != group.marks {
            self.stop_stores();
        }
        for (index, peer) in group.monitors.iter().enumerate() {
            if index != own
                && let Some(peer) = peer
                && let Some((host, _)) = cpu.bytes_reserved_by(peer)
            {
                for space in self.spaces() {
                    space.frame.remove_writable_page(host);
                }
            }
        }
        if !hvx::same_context(&self.turn.context, hw.vector_context()) {
            self.forget_vectors();
        }
    }

    fn end_turn(&mut self, cpu: &HexagonVcpu, group: &mut Group) {
        if std::mem::take(&mut self.marked) {
            group.marks += 1;
        }
        self.turn = Turn {
            marks: group.marks,
            context: cpu
                .hardware()
                .expect("Monitor thread")
                .vector_context()
                .clone(),
        };
    }
}

impl HexagonVcpu {
    /// Execute up to `limit` packets as the only running thread of the core,
    /// with the results of `step_regions`.
    pub(super) fn step_turn(&mut self, limit: u64) -> Result<(u64, Option<VcpuExit>)> {
        self.hold_core(|cpu, group: &mut Group| {
            let own = cpu.hardware().expect("Monitor thread").read(8) as usize;
            // Threads that are off do this as well, so the others can store.
            group.monitors[own] = Some(cpu.monitor.clone());
            if !cpu.regions_allowed() {
                return cpu.step_alone();
            }
            let mut regions = cpu.take_regions();
            regions.begin_turn(cpu, group);
            let result = cpu.run_regions(&mut regions, limit.min(PACKETS), CALLOUTS);
            regions.end_turn(cpu, group);
            cpu.jit.regions = Some(regions);
            result
        })?
    }
}
