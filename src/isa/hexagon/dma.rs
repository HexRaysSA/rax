//! Per-thread User DMA. Descriptor activity proceeds independently of
//! packet retirement. The command itself publishes its DM registers and
//! any link store only if the containing packet commits.
mod descriptor;

use super::decode::DmaCommand;

/// Each call is confined to one 4 KiB page. The port always uses User
/// permissions, including when a Monitor issued the command.
pub(crate) trait Port {
    type Error;
    fn read(&mut self, address: u32, bytes: &mut [u8]) -> Result<(), Self::Error>;
    fn writable(&mut self, address: u32, len: usize) -> Result<(), Self::Error>;
    fn write(&mut self, address: u32, bytes: &[u8]) -> Result<(), Self::Error>;
    fn big_endian(&self) -> bool;
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Issue {
    Ready,
    Retry,
    Exception,
}

/// DMA status and controls for one execution context.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Engine {
    state: u32,
    control: u32,
    syndrome: u32,
    // Payload bytes already published. Padding between rows is excluded.
    cursor: u32,
    // Version 1 raises a single DMA error exception per rejected command.
    exception_pending: bool,
}

impl Default for Engine {
    fn default() -> Self {
        Self {
            state: 0,
            control: 0x40,
            syndrome: 0,
            cursor: 0,
            exception_pending: false,
        }
    }
}

const RUN: u32 = 1;
const ERROR: u32 = 2;

impl Engine {
    const CONTROL_MASK: u32 = 0xffff_037b;

    /// Read a DMA configuration index without performing a guest instruction.
    pub fn configuration(&self, index: u32) -> u32 {
        match index {
            0 => self.state,
            2 => self.control,
            4 => self.syndrome,
            _ => 0,
        }
    }

    pub(crate) fn with_control(value: u32) -> Option<Self> {
        (value & !Self::CONTROL_MASK == 0).then_some(Self {
            control: value,
            ..Self::default()
        })
    }

    pub(crate) fn snapshot(self) -> [u32; 5] {
        [
            self.control,
            self.state,
            self.syndrome,
            self.cursor,
            u32::from(self.exception_pending),
        ]
    }

    pub(crate) fn restore([control, state, syndrome, cursor, pending]: [u32; 5]) -> Option<Self> {
        let mut engine = Self::with_control(control)?;
        if state != 0 && (!matches!(state & 15, RUN | ERROR) || state < 16 && state & 15 == RUN)
            || syndrome > 1
            || pending > 1
            || pending != 0 && state & 15 != ERROR
            || cursor != 0 && state & 15 != RUN
            || cursor > u32::from(u16::MAX).pow(2)
        {
            return None;
        }
        engine.state = state;
        engine.syndrome = syndrome;
        engine.cursor = cursor;
        engine.exception_pending = pending != 0;
        Some(engine)
    }

    pub(crate) fn running(self) -> bool {
        self.state & 3 == RUN
    }

    fn reject(&mut self, address: u32) {
        self.state = (address & !15) | ERROR;
        self.cursor = 0;
        self.syndrome = 1;
        self.exception_pending = true;
    }

    fn start(&mut self, address: u32) {
        self.cursor = 0;
        self.exception_pending = false;
        if address & 15 != 0 {
            self.reject(address);
        } else {
            self.state = if address == 0 { 0 } else { address | RUN };
        }
    }

    /// The idle issue path has no descriptor access. An unserviceable
    /// translation stalls DMA until a reporting instruction can take it.
    pub(crate) fn tick<P: Port>(&mut self, port: &mut P) {
        if self.running() {
            let _ = self.advance(port);
        }
    }

    pub(crate) fn prepare<P: Port>(
        &mut self,
        command: DmaCommand,
        port: &mut P,
    ) -> Result<Issue, P::Error> {
        use DmaCommand::*;
        // A paused context can be restored using DM0 alone. Complete the
        // descriptor already in flight but do not consume the next one.
        let drain = || matches!(command, Wait | Sync);
        let mut budget = 1024;
        while self.running() && (drain() || command == Pause && self.cursor != 0) {
            if budget == 0 {
                return Ok(Issue::Retry);
            }
            self.advance(port)?;
            budget -= 1;
        }
        if self.running() && command == Poll {
            self.advance(port)?;
        }
        if self.exception_pending && self.control & (1 << 9) != 0 && matches!(command, Wait | Poll)
        {
            self.exception_pending = false;
            return Ok(Issue::Exception);
        }
        Ok(Issue::Ready)
    }

    /// A link is a packet store. Keep it separate from independent DMA
    /// writes so a failed packet cannot extend the descriptor chain.
    pub(crate) fn link(self, command: DmaCommand, tail: u32) -> bool {
        command == DmaCommand::Link && self.state & 3 != ERROR && tail != 0 && tail & 15 == 0
    }

    pub(crate) fn command(
        self,
        command: DmaCommand,
        index: u32,
        value: u32,
    ) -> (u32, Option<Self>) {
        use DmaCommand::*;
        let mut next = self;
        let result = match command {
            ReadConfig => return (self.configuration(index), None),
            WriteConfig => {
                match index {
                    2 => next.control = value & Self::CONTROL_MASK,
                    4 if value == 0 => next.syndrome = 0,
                    _ => return (0, None),
                }
                0
            }
            Start | Link | Resume if self.state & 3 == ERROR => return (0, None),
            Start if self.state == 0 => {
                next.start(index);
                0
            }
            Link if index & 15 != 0 => {
                next.reject(index);
                0
            }
            Link if self.state == 0 => {
                next.start(value);
                0
            }
            Resume if self.state == 0 => {
                match index & 15 {
                    ERROR => {
                        next.state = index;
                        next.exception_pending = true;
                    }
                    RUN => next.start(index & !15),
                    _ => next.start(index),
                }
                0
            }
            Start | Resume | Link => return (0, None),
            Pause => {
                next.start(0);
                self.state
            }
            Wait | Poll | Sync | TlbSync => return (self.state, None),
        };
        (result, Some(next))
    }
}
