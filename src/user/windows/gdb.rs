//! Process control and thread selection for the user-mode GDB server.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use rax_core::guest::ArchKind;
use rax_user_core::mm::AddressSpace;
use rax_user_cpu::debug::arm::{pack_a64_user, unpack_a64_user};
use rax_user_cpu::debug::x86_64::{pack_x86_user, unpack_x86_user};
use rax_user_cpu::debug::{UserDebugRunResult, UserDebugTarget};

impl UserDebugTarget for super::WindowsProcess {
    fn arch(&self) -> ArchKind {
        use super::WinArch;
        match self.arch() {
            WinArch::X86 | WinArch::X64 => ArchKind::X86_64,
            WinArch::Arm64 => ArchKind::Aarch64,
        }
    }

    fn thread_ids(&self) -> Vec<u64> {
        self.state()
            .threads
            .keys()
            .copied()
            .map(u64::from)
            .collect()
    }

    fn thread_pc(&self, tid: u64) -> Option<u64> {
        let tid32 = u32::try_from(tid).ok()?;
        self.state().threads.get(&tid32).map(|t| t.cpu.pc())
    }

    fn read_registers(&self, tid: u64) -> Option<Vec<u8>> {
        use super::arch::WinCpu;
        let tid32 = u32::try_from(tid).ok()?;
        let thread = self.state().threads.get(&tid32)?;
        match &thread.cpu {
            WinCpu::X86(c, _) => Some(pack_x86_user(c)),
            WinCpu::Arm64(c) => Some(pack_a64_user(c)),
            WinCpu::Arm64Ec(_) => None,
        }
    }

    fn write_registers(&mut self, tid: u64, data: &[u8]) -> bool {
        use super::arch::WinCpu;
        let Ok(tid32) = u32::try_from(tid) else {
            return false;
        };
        let Some(thread) = self.state_mut().threads.get_mut(&tid32) else {
            return false;
        };
        match &mut thread.cpu {
            WinCpu::X86(c, _) => unpack_x86_user(c, data),
            WinCpu::Arm64(c) => unpack_a64_user(c, data),
            WinCpu::Arm64Ec(_) => false,
        }
    }

    fn address_space(&self) -> &AddressSpace {
        &self.state().space
    }

    fn step_slice(
        &mut self,
        _max_insns_per_turn: u64,
        cancelled: &AtomicBool,
    ) -> UserDebugRunResult {
        use super::process::RunStatus;
        match self.run_slice(1, cancelled) {
            RunStatus::Complete(exit) => UserDebugRunResult::Exited(win_exit_i32(exit)),
            _ => {
                let tid = self
                    .state()
                    .threads
                    .keys()
                    .next()
                    .copied()
                    .map(u64::from)
                    .unwrap_or(1);
                UserDebugRunResult::Stopped { signal: 5, tid }
            }
        }
    }

    fn continue_until(
        &mut self,
        breakpoints: &HashSet<u64>,
        cancelled: &AtomicBool,
    ) -> UserDebugRunResult {
        use super::process::RunStatus;
        let mut first = true;
        loop {
            if cancelled.load(Ordering::Acquire) {
                let tid = self
                    .state()
                    .threads
                    .keys()
                    .next()
                    .copied()
                    .map(u64::from)
                    .unwrap_or(1);
                return UserDebugRunResult::Stopped { signal: 2, tid };
            }
            if !first && !breakpoints.is_empty() {
                if let Some((&tid, _)) = self
                    .state()
                    .threads
                    .iter()
                    .find(|(_, t)| breakpoints.contains(&t.cpu.pc()))
                {
                    return UserDebugRunResult::Stopped {
                        signal: 5,
                        tid: u64::from(tid),
                    };
                }
            }
            first = false;
            match self.run_slice(1, cancelled) {
                RunStatus::Complete(exit) => return UserDebugRunResult::Exited(win_exit_i32(exit)),
                RunStatus::Cancelled => {
                    let tid = self
                        .state()
                        .threads
                        .keys()
                        .next()
                        .copied()
                        .map(u64::from)
                        .unwrap_or(1);
                    return UserDebugRunResult::Stopped { signal: 2, tid };
                }
                RunStatus::Blocked => std::thread::sleep(Duration::from_millis(1)),
                RunStatus::BudgetExhausted => {}
            }
        }
    }

    fn finish_detached(&mut self) -> i32 {
        win_exit_i32(self.run())
    }
}

fn win_exit_i32(status: super::ExitStatus) -> i32 {
    match status {
        super::ExitStatus::Exited(code) => (code & 0xFF) as i32,
        super::ExitStatus::Internal(_) => 125,
    }
}
