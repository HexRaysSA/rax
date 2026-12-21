//! Process control and thread selection for the user-mode GDB server.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use rax_core::guest::ArchKind;
use rax_user_core::mm::AddressSpace;
use rax_user_cpu::debug::arm::{pack_a64_user, unpack_a64_user};
use rax_user_cpu::debug::x86_64::{pack_x86_user, unpack_x86_user};
use rax_user_cpu::debug::{UserDebugRunResult, UserDebugTarget};

impl UserDebugTarget for super::DarwinProcess {
    fn arch(&self) -> ArchKind {
        use super::abi::DarwinAbi;
        match self.proc.abi {
            DarwinAbi::X86_64 => ArchKind::X86_64,
            DarwinAbi::Arm64 => ArchKind::Aarch64,
        }
    }

    fn thread_ids(&self) -> Vec<u64> {
        self.proc.threads.keys().copied().collect()
    }

    fn thread_pc(&self, tid: u64) -> Option<u64> {
        self.proc.threads.get(&tid).map(|t| t.cpu.pc())
    }

    fn read_registers(&self, tid: u64) -> Option<Vec<u8>> {
        use super::arch::DarwinCpu;
        let thread = self.proc.threads.get(&tid)?;
        Some(match &thread.cpu {
            DarwinCpu::X86_64(c) => pack_x86_user(c),
            DarwinCpu::Arm64(c) => pack_a64_user(c),
        })
    }

    fn write_registers(&mut self, tid: u64, data: &[u8]) -> bool {
        use super::arch::DarwinCpu;
        let Some(thread) = self.proc.threads.get_mut(&tid) else {
            return false;
        };
        match &mut thread.cpu {
            DarwinCpu::X86_64(c) => unpack_x86_user(c, data),
            DarwinCpu::Arm64(c) => unpack_a64_user(c, data),
        }
    }

    fn address_space(&self) -> &AddressSpace {
        &self.proc.space
    }

    fn step_slice(
        &mut self,
        max_insns_per_turn: u64,
        cancelled: &AtomicBool,
    ) -> UserDebugRunResult {
        use super::RunStatus;
        let prev = self.proc.config.slice_insns;
        self.proc.config.slice_insns = max_insns_per_turn.max(1);
        let status = self.run_slice(1, cancelled);
        self.proc.config.slice_insns = prev;
        match status {
            RunStatus::Complete(exit) => UserDebugRunResult::Exited(exit.shell_code()),
            _ => {
                let tid = self.proc.threads.keys().next().copied().unwrap_or(1);
                UserDebugRunResult::Stopped { signal: 5, tid }
            }
        }
    }

    fn continue_until(
        &mut self,
        breakpoints: &HashSet<u64>,
        cancelled: &AtomicBool,
    ) -> UserDebugRunResult {
        use super::RunStatus;
        let prev = self.proc.config.slice_insns;
        self.proc.config.slice_insns = if breakpoints.is_empty() {
            prev.min(4096)
        } else {
            1
        };
        let mut first = true;
        let outcome = loop {
            if cancelled.load(Ordering::Acquire) {
                let tid = self.proc.threads.keys().next().copied().unwrap_or(1);
                break UserDebugRunResult::Stopped { signal: 2, tid };
            }
            if !first && !breakpoints.is_empty() {
                if let Some((&tid, _)) = self
                    .proc
                    .threads
                    .iter()
                    .find(|(_, t)| breakpoints.contains(&t.cpu.pc()))
                {
                    break UserDebugRunResult::Stopped { signal: 5, tid };
                }
            }
            first = false;
            match self.run_slice(1, cancelled) {
                RunStatus::Complete(exit) => break UserDebugRunResult::Exited(exit.shell_code()),
                RunStatus::Cancelled => {
                    let tid = self.proc.threads.keys().next().copied().unwrap_or(1);
                    break UserDebugRunResult::Stopped { signal: 2, tid };
                }
                RunStatus::Blocked => std::thread::sleep(Duration::from_millis(1)),
                RunStatus::BudgetExhausted => {}
            }
        };
        self.proc.config.slice_insns = prev;
        outcome
    }

    fn finish_detached(&mut self) -> i32 {
        self.run().shell_code()
    }
}
