//! Host-only handles. No host synchronization primitive is part of guest state.
use crate::error::{Error, Result};
use crate::isa::arm::aarch32::dcc::Dcc;
use crate::vm::Vmm;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

#[cfg(unix)]
mod ipc;
#[cfg(unix)]
pub use ipc::Server;

/// XRGB8888 words in little-endian byte order (B, G, R, X).
#[derive(Debug)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub sequence: u64,
    pub timestamp_ns: u64,
    pub pixels: Arc<[u8]>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Command {
    Key { code: u16, down: bool },
    Battery { mv: u16 },
    Accessory { name: String },
    Serial { bytes: Vec<u8> },
    Pause,
    Resume,
    Reset,
    Shutdown,
    Checkpoint,
    Restore,
}

#[derive(Default)]
struct State {
    sequence: u64,
    frame: Option<Arc<Frame>>,
    commands: VecDeque<Command>,
    console: VecDeque<u8>,
    paused: bool,
    stopped: bool,
}

#[derive(Default, Clone)]
pub struct Host(Arc<Mutex<State>>);
impl Host {
    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }
    pub fn publish(
        &self,
        width: u32,
        height: u32,
        stride: u32,
        timestamp_ns: u64,
        pixels: Arc<[u8]>,
    ) -> Result<()> {
        if width == 0
            || height == 0
            || stride % 4 != 0
            || width > stride / 4
            || u64::from(stride) * u64::from(height) != pixels.len() as u64
            || pixels.len() > 64 * 1024 * 1024
        {
            return Err(Error::InvalidConfig("invalid XRGB8888 frame extent".into()));
        }
        let mut state = self.lock();
        state.sequence = state.sequence.wrapping_add(1);
        state.frame = Some(Arc::new(Frame {
            width,
            height,
            stride,
            sequence: state.sequence,
            timestamp_ns,
            pixels,
        }));
        Ok(())
    }
    pub fn frame(&self) -> Option<Arc<Frame>> {
        self.lock().frame.clone()
    }
    pub fn submit(&self, command: Command) -> Result<()> {
        if matches!(&command,Command::Serial{bytes} if bytes.len()>4096)
            || matches!(&command,Command::Accessory{name} if name.is_empty() || name.len()>64)
        {
            return Err(Error::InvalidConfig("invalid board input size".into()));
        }
        let mut state = self.lock();
        if state.commands.len() >= 256 || state.stopped {
            return Err(Error::Emulator(
                "board stopped or command queue full".into(),
            ));
        }
        state.commands.push_back(command);
        Ok(())
    }
    pub fn console(&self) -> Vec<u8> {
        self.lock().console.drain(..).collect()
    }
    pub fn paused(&self) -> bool {
        self.lock().paused
    }
    pub fn stopped(&self) -> bool {
        self.lock().stopped
    }

    /// The caller checkpoints pending RX bytes as part of the platform.
    /// Apply output backpressure by leaving a full TX latch untouched.
    pub fn service_dcc(&self, dcc: &mut Dcc, rx: &mut VecDeque<u8>) {
        if let Some(&byte) = rx.front()
            && dcc.offer_rx(byte.into())
        {
            rx.pop_front();
        }
        if dcc.status() & 2 != 0 {
            let mut state = self.lock();
            if state.console.len() < 65536
                && let Some(word) = dcc.take_tx()
            {
                state.console.push_back(word as u8);
            }
        }
    }

    /// Process one bounded batch on the VM thread, even while paused. Forward
    /// media-aware reset/checkpoint/restore and device input to the owner.
    /// Return false after a shutdown request or terminal guest exit.
    pub fn turn(
        &self,
        vm: &mut Vmm,
        mut apply: impl FnMut(&mut Vmm, Command) -> Result<()>,
    ) -> Result<bool> {
        if self.stopped() {
            return Ok(false);
        }
        for _ in 0..256 {
            let command = self.lock().commands.pop_front();
            match command {
                None => break,
                Some(Command::Pause) => self.lock().paused = true,
                Some(Command::Resume) => self.lock().paused = false,
                Some(Command::Shutdown) => {
                    self.lock().stopped = true;
                    return Ok(false);
                }
                Some(
                    input @ (Command::Key { .. }
                    | Command::Accessory { .. }
                    | Command::Battery { .. }
                    | Command::Serial { .. }),
                ) => vm.arm926_input(input)?,
                Some(event) => {
                    let invalidate = matches!(event, Command::Reset | Command::Restore);
                    apply(vm, event)?;
                    if invalidate {
                        let mut state = self.lock();
                        state.frame = None;
                        state.console.clear();
                    }
                }
            }
        }
        if !self.paused() && vm.run_arm926_turn()? {
            self.lock().stopped = true;
            return Ok(false);
        }
        Ok(true)
    }
}
