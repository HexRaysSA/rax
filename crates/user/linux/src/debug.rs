//! Process control and thread selection for the user-mode GDB server.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use rax_core::guest::ArchKind;
use rax_user_core::mm::AddressSpace;
use rax_user_cpu::debug::arm::{pack_a32_user, pack_a64_user, unpack_a32_user, unpack_a64_user};
use rax_user_cpu::debug::riscv64::{pack_rv64_user, unpack_rv64_user};
use rax_user_cpu::debug::x86_64::{pack_x86_user, unpack_x86_user};
use rax_user_cpu::debug::{UserDebugRunResult, UserDebugTarget};

impl UserDebugTarget for super::LinuxProcess {
    fn arch(&self) -> ArchKind {
        use super::abi::LinuxAbi;
        match self.abi() {
            LinuxAbi::X86_64 | LinuxAbi::I386 => ArchKind::X86_64,
            LinuxAbi::Aarch64 => ArchKind::Aarch64,
            LinuxAbi::Riscv64 => ArchKind::Riscv64,
            LinuxAbi::Arm => ArchKind::Armv7a,
        }
    }

    fn thread_ids(&self) -> Vec<u64> {
        let mut ids: Vec<u64> = self.threads.iter().map(|t| t.tid as u64).collect();
        ids.sort_unstable();
        ids
    }

    fn thread_pc(&self, tid: u64) -> Option<u64> {
        self.threads
            .iter()
            .find(|t| t.tid as u64 == tid)
            .map(|t| t.cpu.pc())
    }

    fn read_registers(&self, tid: u64) -> Option<Vec<u8>> {
        use super::arch::CpuWithSpace;
        let thread = self.threads.iter().find(|t| t.tid as u64 == tid)?;
        Some(match &thread.cpu {
            CpuWithSpace::X86_64(c) => pack_x86_user(c),
            CpuWithSpace::Aarch64(c) => pack_a64_user(c),
            CpuWithSpace::Riscv64(c) => pack_rv64_user(c),
            CpuWithSpace::Arm(c) => pack_a32_user(c),
        })
    }

    fn write_registers(&mut self, tid: u64, data: &[u8]) -> bool {
        use super::arch::CpuWithSpace;
        let Some(thread) = self.threads.iter_mut().find(|t| t.tid as u64 == tid) else {
            return false;
        };
        match &mut thread.cpu {
            CpuWithSpace::X86_64(c) => unpack_x86_user(c, data),
            CpuWithSpace::Aarch64(c) => unpack_a64_user(c, data),
            CpuWithSpace::Riscv64(c) => unpack_rv64_user(c, data),
            CpuWithSpace::Arm(c) => unpack_a32_user(c, data),
        }
    }

    fn address_space(&self) -> &AddressSpace {
        self.space()
    }

    fn step_slice(
        &mut self,
        max_insns_per_turn: u64,
        cancelled: &AtomicBool,
    ) -> UserDebugRunResult {
        use super::scheduling::RunStatus;
        let prev_slice = self.state.config.slice_insns;
        self.state.config.slice_insns = max_insns_per_turn.max(1);
        let status = self.run_slice(1, cancelled);
        self.state.config.slice_insns = prev_slice;
        match status {
            RunStatus::Complete(exit) => UserDebugRunResult::Exited(exit.shell_code()),
            _ => {
                let tid = self
                    .threads
                    .first()
                    .map(|t| t.tid as u64)
                    .unwrap_or(self.state.pid as u64);
                UserDebugRunResult::Stopped { signal: 5, tid }
            }
        }
    }

    fn continue_until(
        &mut self,
        breakpoints: &HashSet<u64>,
        cancelled: &AtomicBool,
    ) -> UserDebugRunResult {
        use super::scheduling::RunStatus;
        let prev_slice = self.state.config.slice_insns;
        // When breakpoints are installed, step precisely so every breakpoint address is caught.
        let step_budget = if breakpoints.is_empty() {
            prev_slice.min(4096)
        } else {
            1
        };
        self.state.config.slice_insns = step_budget;
        let mut first = true;
        let outcome = loop {
            if cancelled.load(Ordering::Acquire) {
                let tid = self.threads.first().map(|t| t.tid as u64).unwrap_or(1);
                break UserDebugRunResult::Stopped { signal: 2, tid };
            }
            if !first && !breakpoints.is_empty() {
                if let Some(hit) = self
                    .threads
                    .iter()
                    .find(|t| breakpoints.contains(&t.cpu.pc()))
                {
                    break UserDebugRunResult::Stopped {
                        signal: 5,
                        tid: hit.tid as u64,
                    };
                }
            }
            first = false;
            match self.run_slice(1, cancelled) {
                RunStatus::Complete(exit) => break UserDebugRunResult::Exited(exit.shell_code()),
                RunStatus::Cancelled => {
                    let tid = self.threads.first().map(|t| t.tid as u64).unwrap_or(1);
                    break UserDebugRunResult::Stopped { signal: 2, tid };
                }
                RunStatus::Blocked => {
                    std::thread::sleep(Duration::from_millis(1));
                }
                RunStatus::BudgetExhausted => {}
            }
        };
        self.state.config.slice_insns = prev_slice;
        outcome
    }

    fn finish_detached(&mut self) -> i32 {
        self.run().shell_code()
    }
}
