//! CPU and peak RSS accounting for closed Linux processes.

use super::{Peers, ProcState, Thread};
use crate::user::linux::children::ChildRusage;
use crate::user::linux::host::{self, HostClock};
use crate::user::mm::PAGE_SIZE;

pub(in crate::user::linux) const MICROS_PER_USER_TICK: u64 = 10_000;

#[derive(Clone, Copy, Debug, Default)]
pub(in crate::user::linux) struct CpuUsage {
    pub user_ns: u64,
    pub system_ns: u64,
}

impl CpuUsage {
    pub(in crate::user::linux) fn nanos(self, user_only: bool) -> u64 {
        if user_only {
            self.user_ns
        } else {
            self.user_ns.saturating_add(self.system_ns)
        }
    }

    pub(in crate::user::linux) fn micros(self) -> (u64, u64) {
        (self.user_ns / 1_000, self.system_ns / 1_000)
    }
}

pub(in crate::user::linux) fn thread_cpu_usage(
    current: &Thread,
    peers: &Peers<'_>,
    tid: i32,
) -> Option<CpuUsage> {
    std::iter::once(current)
        .chain(peers.lo.iter())
        .chain(peers.hi.iter())
        .find(|thread| thread.tid == tid)
        .map(|thread| thread.cpu_usage)
}

pub(in crate::user::linux) enum CpuMode {
    User,
    System,
}

fn thread_cpu_ns() -> u64 {
    let (seconds, nanos) = host::clock_gettime(HostClock::ThreadCpu);
    (seconds as u64)
        .saturating_mul(1_000_000_000)
        .saturating_add(nanos as u64)
}

pub(in crate::user::linux) fn combined(first: ChildRusage, second: ChildRusage) -> ChildRusage {
    (
        first.0.saturating_add(second.0),
        first.1.saturating_add(second.1),
        first.2.max(second.2),
    )
}

impl ProcState {
    pub(in crate::user::linux) fn guest_cpu_usage(&self) -> Option<CpuUsage> {
        (!self.config.host_services).then_some(self.cpu_usage)
    }

    pub(in crate::user::linux) fn cpu_stamp(&self) -> Option<u64> {
        (!self.config.host_services).then(thread_cpu_ns)
    }

    pub(in crate::user::linux) fn charge_cpu(
        &mut self,
        thread: &mut Thread,
        start: Option<u64>,
        mode: CpuMode,
    ) {
        let Some(start) = start else {
            return;
        };
        let elapsed = thread_cpu_ns().saturating_sub(start);
        let (process_time, thread_time) = match mode {
            CpuMode::User => (&mut self.cpu_usage.user_ns, &mut thread.cpu_usage.user_ns),
            CpuMode::System => (
                &mut self.cpu_usage.system_ns,
                &mut thread.cpu_usage.system_ns,
            ),
        };
        *process_time = process_time.saturating_add(elapsed);
        *thread_time = thread_time.saturating_add(elapsed);
    }

    pub(in crate::user::linux) fn peak_rss_kib(&self) -> u64 {
        let (resident, peak, _) = self.space.residency();
        resident
            .max(peak)
            .saturating_mul(PAGE_SIZE / 1024)
            .max(self.exec_peak_rss_kib)
    }

    pub(in crate::user::linux) fn rusage(&self, cpu: CpuUsage) -> ChildRusage {
        let (user, system) = cpu.micros();
        (user, system, self.peak_rss_kib())
    }

    pub(in crate::user::linux) fn usage_with_children(&self) -> ChildRusage {
        combined(self.rusage(self.cpu_usage), self.children.reaped)
    }
}
