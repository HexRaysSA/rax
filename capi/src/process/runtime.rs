//! Dedicated owner-thread state. No personality state or Rc crosses a channel.
use super::*;
use rax_user_core::console::{CapturedConsole, Console, OutputStream};
use rax_user_core::mm::AddressSpace;
use serde_json::json;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

pub(super) enum Command {
    Run { turns: u64, timeout_us: u64 },
    Info,
    ReadMemory { address: u64, size: usize },
    WriteMemory { address: u64, bytes: Vec<u8> },
    ReadContext(u32),
    WriteContext { tid: u32, bytes: Vec<u8> },
    Feed(Vec<u8>),
    Drain { stream: OutputStream, size: usize },
    Shutdown,
}

pub(super) enum Response {
    Unit,
    Bytes(Vec<u8>),
    Run(RaxProcessResult),
}
pub(super) type Work = (Command, Option<mpsc::SyncSender<Result<Response>>>);

pub(super) struct Termination {
    pub(super) code: Option<u32>,
    pub(super) diagnostic: String,
}
pub(super) enum Boundary {
    BudgetExhausted,
    Blocked,
    Cancelled,
    Complete(Termination),
}

/// The worker owns this object for its entire lifetime. Guest state may contain
/// non-Send handles, so construction and destruction both happen on the worker.
pub(super) trait GuestProcess {
    fn run_slice(&mut self, cancelled: &AtomicBool) -> Boundary;
    fn space(&self) -> &AddressSpace;
    fn invalidate_code(&mut self);
    fn read_context(&self, tid: u32) -> Result<Vec<u8>>;
    fn write_context(&mut self, tid: u32, bytes: Vec<u8>) -> Result<()>;
    fn info(&self, terminal: Option<&Termination>) -> Result<serde_json::Value>;
}

struct State {
    process: Box<dyn GuestProcess>,
    console: CapturedConsole,
    cancelled: Arc<AtomicBool>,
    last: RaxProcessResult,
    terminal: Option<Termination>,
    native_runtime: bool,
}

fn spawn(backend: options::Backend, image: Vec<u8>) -> Result<Box<dyn GuestProcess>> {
    match backend {
        #[cfg(feature = "user-windows")]
        options::Backend::Windows(config) => Ok(Box::new(super::windows::spawn(config, image)?)),
        #[cfg(feature = "user-linux")]
        options::Backend::Linux(config) => Ok(Box::new(super::linux::Process::new(config, image)?)),
        #[cfg(feature = "user-darwin")]
        options::Backend::Darwin(config) => {
            Ok(Box::new(super::darwin::Process::new(config, image)?))
        }
    }
}

pub(super) fn worker(
    config: options::Config,
    image: Vec<u8>,
    cancelled: Arc<AtomicBool>,
    ready: mpsc::SyncSender<Result<()>>,
    commands: mpsc::Receiver<Work>,
) {
    let native_runtime = config.native_runtime;
    let console = config.console();
    let Console::Captured(console) = console else {
        let _ = ready.send(Err(bad("process requires a captured console")));
        return;
    };
    let process = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        spawn(config.backend, image)
    }));
    let process = match process {
        Ok(Ok(process)) => process,
        Ok(Err(error)) => {
            let _ = ready.send(Err(error));
            return;
        }
        Err(_) => {
            let _ = ready.send(Err(internal("process creation panicked")));
            return;
        }
    };
    let mut state = State {
        process,
        console,
        cancelled,
        last: Default::default(),
        terminal: None,
        native_runtime,
    };
    if ready.send(Ok(())).is_err() {
        return;
    }
    while let Ok((command, reply)) = commands.recv() {
        if matches!(command, Command::Shutdown) {
            break;
        }
        let result =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| state.execute(command)));
        let panicked = result.is_err();
        if let Some(reply) = reply {
            let _ = reply.send(result.unwrap_or_else(|_| {
                Err(internal(
                    "process worker panicked; handle is no longer executable",
                ))
            }));
        }
        if panicked {
            break;
        }
    }
    // All runtime state, including Rc-backed CRT continuations, dies here.
}

impl State {
    fn run(&mut self, turns: u64, timeout_us: u64) -> RaxProcessResult {
        let start = Instant::now();
        let mut result = RaxProcessResult::default();
        result.reason = RAX_PROCESS_BUDGET;
        if let Some(status) = &self.terminal {
            result.reason = if status.code.is_some() {
                RAX_PROCESS_EXITED
            } else {
                RAX_PROCESS_FAILED
            };
            if let Some(code) = status.code {
                result.exit_code = code;
            }
            return result;
        }
        for _ in 0..turns {
            if self.cancelled.load(Ordering::Acquire) {
                result.reason = RAX_PROCESS_CANCELLED;
                break;
            }
            if timeout_us != 0 && start.elapsed() >= Duration::from_micros(timeout_us) {
                result.reason = RAX_PROCESS_TIMEOUT;
                break;
            }
            result.turns_started += 1;
            match self.process.run_slice(&self.cancelled) {
                Boundary::BudgetExhausted => {}
                Boundary::Blocked => {
                    result.reason = RAX_PROCESS_BLOCKED;
                    break;
                }
                Boundary::Cancelled => {
                    result.reason = RAX_PROCESS_CANCELLED;
                    break;
                }
                Boundary::Complete(status) => {
                    if let Some(code) = status.code {
                        result.reason = RAX_PROCESS_EXITED;
                        result.exit_code = code;
                    } else {
                        result.reason = RAX_PROCESS_FAILED;
                    }
                    self.terminal = Some(status);
                    break;
                }
            }
        }
        result.elapsed_us = start.elapsed().as_micros().min(u64::MAX as u128) as u64;
        self.last = result;
        result
    }

    fn info(&self) -> Result<Vec<u8>> {
        let mut value = self.process.info(self.terminal.as_ref())?;
        let (input, stdout, stderr) = self
            .console
            .pending()
            .map_err(|e| internal(e.to_string()))?;
        value["status"] = json!(reason_name(self.last.reason));
        value["capabilities"]["native_runtime"] = json!(self.native_runtime);
        value["console"] =
            json!({"stdin_pending":input,"stdout_pending":stdout,"stderr_pending":stderr});
        let mut bytes = serde_json::to_vec(&value).map_err(|e| internal(e.to_string()))?;
        if bytes.len() >= options::MAX_INFO {
            return Err(Failure(
                RaxStatus::Bounds,
                "process inspection exceeds 4 MiB".into(),
            ));
        }
        bytes.push(0);
        Ok(bytes)
    }

    fn execute(&mut self, command: Command) -> Result<Response> {
        match command {
            Command::Run { turns, timeout_us } => Ok(Response::Run(self.run(turns, timeout_us))),
            Command::Info => Ok(Response::Bytes(self.info()?)),
            Command::ReadMemory { address, size } => {
                let mut bytes = vec![0; size];
                self.process
                    .space()
                    .read(address, &mut bytes)
                    .map_err(memory_error)?;
                Ok(Response::Bytes(bytes))
            }
            Command::WriteMemory { address, bytes } => {
                self.process
                    .space()
                    .write(address, &bytes)
                    .map_err(memory_error)?;
                // No native code is retained across caller-modified code pages.
                self.process.invalidate_code();
                Ok(Response::Unit)
            }
            Command::ReadContext(tid) => self.process.read_context(tid).map(Response::Bytes),
            Command::WriteContext { tid, bytes } => {
                self.process.write_context(tid, bytes)?;
                Ok(Response::Unit)
            }
            Command::Feed(bytes) => {
                self.console
                    .feed(&bytes)
                    .map_err(|e| Failure(RaxStatus::Bounds, e.to_string()))?;
                Ok(Response::Unit)
            }
            Command::Drain { stream, size } => {
                let mut bytes = vec![0; size];
                let count = self
                    .console
                    .drain(stream, &mut bytes)
                    .map_err(|e| internal(e.to_string()))?;
                bytes.truncate(count);
                Ok(Response::Bytes(bytes))
            }
            Command::Shutdown => unreachable!("shutdown is handled before dispatch"),
        }
    }
}

fn memory_error(error: rax_engine::error::GuestMemoryFault) -> Failure {
    use rax_engine::error::MemoryFaultKind;
    Failure(
        if error.kind == MemoryFaultKind::Permission {
            RaxStatus::Perm
        } else {
            RaxStatus::Map
        },
        format!("guest memory fault: {error}"),
    )
}

pub(super) fn reason_name(reason: u32) -> &'static str {
    match reason {
        RAX_PROCESS_READY => "ready",
        RAX_PROCESS_BUDGET => "budget",
        RAX_PROCESS_BLOCKED => "blocked",
        RAX_PROCESS_CANCELLED => "cancelled",
        RAX_PROCESS_EXITED => "exited",
        RAX_PROCESS_FAILED => "failed",
        RAX_PROCESS_TIMEOUT => "timeout",
        _ => "unknown",
    }
}
