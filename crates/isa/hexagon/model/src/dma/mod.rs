//! Per-thread User DMA. Descriptor activity proceeds independently of
//! packet retirement. The command itself publishes its DM registers and
//! any link store only if the containing packet commits.
mod descriptor;
#[cfg(test)]
mod tests;

use super::decode::DmaCommand;

/// Each call is confined to one 4 KiB page. The port always uses User
/// permissions, including when a Monitor issued the command.
pub trait Port {
    type Error;
    fn read(&mut self, address: u32, bytes: &mut [u8]) -> Result<(), Self::Error>;
    fn writable(&mut self, address: u32, len: usize) -> Result<(), Self::Error>;
    fn write(&mut self, address: u32, bytes: &[u8]) -> Result<(), Self::Error>;
    fn big_endian(&self) -> bool;
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Issue {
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
    // The last attempt to start this descriptor found no translation.
    blocked: bool,
}

impl Default for Engine {
    fn default() -> Self {
        Self {
            state: 0,
            control: 0x40,
            syndrome: 0,
            cursor: 0,
            exception_pending: false,
            blocked: false,
        }
    }
}

const RUN: u32 = 1;
const ERROR: u32 = 2;
/// Last word of a snapshot whose engine is blocked. A pending exception is 1.
const BLOCKED: u32 = 2;

/// Packets between two steps within a descriptor, and the row fragments that
/// one step can copy. The architecture has no rate, so this one only has to
/// leave the thread room to work between the steps.
pub const STEP_PACKETS: u64 = 64;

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

    pub fn with_control(value: u32) -> Option<Self> {
        (value & !Self::CONTROL_MASK == 0).then_some(Self {
            control: value,
            ..Self::default()
        })
    }

    pub fn snapshot(self) -> [u32; 5] {
        [
            self.control,
            self.state,
            self.syndrome,
            self.cursor,
            if self.blocked {
                BLOCKED
            } else {
                u32::from(self.exception_pending)
            },
        ]
    }

    pub fn restore([control, state, syndrome, cursor, pending]: [u32; 5]) -> Option<Self> {
        let mut engine = Self::with_control(control)?;
        let blocked = pending == BLOCKED;
        if state != 0 && (!matches!(state & 15, RUN | ERROR) || state < 16 && state & 15 == RUN)
            || syndrome > 1
            || pending > 1 && !blocked
            || pending == 1 && state & 15 != ERROR
            || blocked && (state & 15 != RUN || cursor != 0)
            || cursor != 0 && state & 15 != RUN
            || cursor > u32::from(u16::MAX).pow(2)
        {
            return None;
        }
        engine.state = state;
        engine.syndrome = syndrome;
        engine.cursor = cursor;
        engine.exception_pending = pending == 1;
        engine.blocked = blocked;
        Some(engine)
    }

    pub fn running(self) -> bool {
        self.state & 3 == RUN
    }

    fn reject(&mut self, address: u32) {
        self.state = (address & !15) | ERROR;
        self.cursor = 0;
        self.syndrome = 1;
        self.exception_pending = true;
        self.blocked = false;
    }

    fn start(&mut self, address: u32) {
        self.cursor = 0;
        self.exception_pending = false;
        self.blocked = false;
        if address & 15 != 0 {
            self.reject(address);
        } else {
            self.state = if address == 0 { 0 } else { address | RUN };
        }
    }

    /// Whether the engine has not tried to start its descriptor yet.
    fn fresh(self) -> bool {
        self.cursor == 0 && !self.blocked
    }

    /// Packets that issue before the engine works again, where `packets`
    /// counts those that retired so far. The step depends on nothing else,
    /// so that every way to run packets has the same transfers behind each.
    /// A descriptor starts at once, unless one of its translations is missing.
    pub fn packets_until_step(self, packets: u64) -> u64 {
        if !self.running() {
            u64::MAX
        } else if self.fresh() {
            0
        } else {
            packets.wrapping_neg() % STEP_PACKETS
        }
    }

    /// Copy the next fragment.
    fn work<P: Port>(&mut self, port: &mut P) -> Result<(), P::Error> {
        let result = self.advance(port);
        self.blocked = result.is_err() && self.cursor == 0;
        result
    }

    /// Work in front of a packet, behind the `packets` that retired. The
    /// idle issue path has no descriptor access. An unserviceable
    /// translation stalls DMA until a reporting instruction can take it.
    pub fn tick<P: Port>(&mut self, packets: u64, port: &mut P) {
        if self.packets_until_step(packets) != 0 {
            return;
        }
        let fragments = if self.fresh() { 1 } else { STEP_PACKETS };
        for _ in 0..fragments {
            if self.work(port).is_err() || !self.running() {
                break;
            }
        }
    }

    pub fn prepare<P: Port>(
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
            self.work(port)?;
            budget -= 1;
        }
        if self.running() && command == Poll {
            self.work(port)?;
        }
        if self.exception_pending && self.control & (1 << 9) != 0 && matches!(command, Wait | Poll)
        {
            self.exception_pending = false;
            return Ok(Issue::Exception);
        }
        Ok(Issue::Ready)
    }

    /// Whether `prepare` returns `Issue::Ready` and changes nothing.
    pub fn is_ready(self, command: DmaCommand) -> bool {
        use DmaCommand::*;
        let works = matches!(command, Wait | Sync | Pause | Poll) && self.running();
        let reports = matches!(command, Wait | Poll) && self.exception_pending;
        !works && !reports
    }

    /// A link is a packet store. Keep it separate from independent DMA
    /// writes so a failed packet cannot extend the descriptor chain.
    pub fn link(self, command: DmaCommand, tail: u32) -> bool {
        command == DmaCommand::Link && self.state & 3 != ERROR && tail != 0 && tail & 15 == 0
    }

    pub fn command(self, command: DmaCommand, index: u32, value: u32) -> (u32, Option<Self>) {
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
