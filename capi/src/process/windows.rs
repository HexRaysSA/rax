//! Windows process execution and CONTEXT records for the C API.

use super::runtime::{Boundary, GuestProcess, Termination};
use super::*;
use rax_engine::user::mm::AddressSpace;
use rax_engine::user::windows::context::RegContext;
use rax_engine::user::windows::process::{RunStatus, ThreadState};
use rax_engine::user::windows::{ExitStatus, SpawnError, WindowsConfig, WindowsProcess};
use serde_json::{Value, json};

pub(super) fn spawn(config: WindowsConfig, image: Vec<u8>) -> Result<WindowsProcess> {
    WindowsProcess::spawn_image(config, image).map_err(spawn_error)
}

fn spawn_error(error: SpawnError) -> Failure {
    let status = match &error {
        SpawnError::Io(e) if e.kind() == std::io::ErrorKind::Unsupported => RaxStatus::Unsupported,
        SpawnError::Io(_) => RaxStatus::Io,
        SpawnError::BadImage(_) | SpawnError::Load { .. } => RaxStatus::Format,
        SpawnError::Memory(_) => RaxStatus::NoMem,
    };
    Failure(status, error.to_string())
}

impl GuestProcess for WindowsProcess {
    fn run_slice(&mut self, cancelled: &AtomicBool) -> Boundary {
        match self.run_slice(1, cancelled) {
            RunStatus::BudgetExhausted => Boundary::BudgetExhausted,
            RunStatus::Blocked => Boundary::Blocked,
            RunStatus::Cancelled => Boundary::Cancelled,
            RunStatus::Complete(status) => Boundary::Complete(Termination {
                code: match &status {
                    ExitStatus::Exited(code) => Some(*code),
                    _ => None,
                },
                diagnostic: status.to_string(),
            }),
        }
    }

    fn space(&self) -> &AddressSpace {
        &self.state().space
    }

    fn invalidate_code(&mut self) {
        for thread in self.state_mut().threads.values_mut() {
            thread.cpu.discard_native_code();
        }
    }

    fn read_context(&self, tid: u32) -> Result<Vec<u8>> {
        let thread = self
            .state()
            .threads
            .get(&tid)
            .ok_or_else(|| bad("unknown process thread"))?;
        Ok(RegContext::capture(&thread.cpu).bytes().to_vec())
    }

    fn write_context(&mut self, tid: u32, bytes: Vec<u8>) -> Result<()> {
        let state = self.state_mut();
        if bytes.len() != RegContext::size(state.arch) {
            return Err(bad("incorrect Windows CONTEXT byte size"));
        }

        let thread = state
            .threads
            .get_mut(&tid)
            .ok_or_else(|| bad("unknown process thread"))?;
        RegContext::from_bytes(state.arch, bytes)
            .apply(&mut thread.cpu)
            .map_err(|status| bad(format!("invalid Windows CONTEXT: {status:#010x}")))?;
        thread.cpu.discard_native_code();
        Ok(())
    }

    fn info(&self, terminal: Option<&Termination>) -> Result<Value> {
        let state = self.state();
        let hex = |value: u64| format!("0x{value:x}");

        let threads: Vec<_> = state
            .threads
            .values()
            .map(|thread| {
                let cpu = &thread.cpu;
                let registers: Vec<_> = (0..cpu.gpr_count()).map(|i| hex(cpu.gpr(i))).collect();
                let status = match thread.state {
                    ThreadState::Ready => "ready",
                    ThreadState::Waiting(_) => "waiting",
                    ThreadState::Exited(_) => "exited",
                };
                json!({
                    "id": thread.tid,
                    "pc": hex(cpu.pc()),
                    "sp": hex(cpu.sp()),
                    "teb": hex(thread.teb),
                    "state": status,
                    "suspend_count": thread.suspend,
                    "registers": registers,
                    "flags": RegContext::capture(cpu).flags_register(),
                    "context_format": "windows_context",
                    "context_bytes": RegContext::size(state.arch),
                })
            })
            .collect();

        let modules: Vec<_> = state
            .modules
            .list
            .iter()
            .enumerate()
            .filter(|(index, _)| state.modules.is_live(*index))
            .map(|(_, module)| {
                json!({
                    "name": module.name,
                    "path": module.path,
                    "base": hex(module.base),
                    "size": module.size,
                    "entry": hex(module.entry),
                })
            })
            .collect();

        let mappings: Vec<_> = state
            .space
            .vma_snapshot()
            .into_iter()
            .map(|mapping| {
                json!({
                    "start": hex(mapping.start),
                    "end": hex(mapping.end),
                    "permissions": mapping.perms.bits(),
                    "name": mapping.name.as_deref(),
                })
            })
            .collect();

        Ok(json!({
            "schema_version": 1,
            "personality": "windows",
            "architecture": state.arch.name(),
            "exit_code": terminal.and_then(|status| status.code),
            "diagnostic": terminal.map(|status| &status.diagnostic),
            "threads": threads,
            "modules": modules,
            "mappings": mappings,
            "committed_bytes": state.vm.committed_bytes(),
            "memory_limit_bytes": state.vm.commit_limit(),
            "capabilities": {
                "host_filesystem": false,
                "captured_console": true,
                "context_format": "windows_context",
                "checkpoint": false,
            },
        }))
    }
}
