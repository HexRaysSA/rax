//! HVM 80-NB419-3 §§5,7 and Appendix A. The event registers form one
//! overwriteable record. The guest saves it before enabling nested events.

use super::Hvm;
use rax_core::error::MemoryAccessKind;
use serde::{Deserialize, Serialize};

const UM: u32 = 1 << 31;
const IE: u32 = 1 << 30;
const GOSP: usize = 2;
pub(super) const SP: usize = 29;

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EventState {
    base: Option<u32>,
    pub(super) ie: bool,
    pub record: [u32; 4],
    pub stopped: bool,
}

impl EventState {
    pub(super) fn valid(&self) -> bool {
        self.base.is_none_or(|address| address & 3 == 0)
    }

    /// Whether the guest has registered its handlers. The first event
    /// without them stops the processor.
    pub fn has_handlers(&self) -> bool {
        self.base.is_some()
    }

    /// Address of these handlers, a multiple of four.
    pub fn handlers(&self) -> Option<u32> {
        self.base
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Event {
    MachineCheck(u16),
    Exception { cause: u16, address: Option<u32> },
    Trap(u8),
    Interrupt(u16),
}

impl Event {
    pub fn exception(cause: u16) -> Self {
        Self::Exception {
            cause,
            address: None,
        }
    }

    pub fn alignment(access: MemoryAccessKind, address: u32) -> Self {
        let cause = match access {
            MemoryAccessKind::Fetch => 0x1c,
            MemoryAccessKind::Read => 0x20,
            MemoryAccessKind::Write => 0x21,
        };
        Self::Exception {
            cause,
            address: Some(address),
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Resume {
    Next,
    Transfer(u32),
    Wait,
    Stop,
}

#[derive(Debug)]
pub enum CallError {
    Translation(super::mmu::Fault),
    Privilege,
    Unsupported,
}

impl Hvm {
    /// Profile check shared by both execution engines before any slot
    /// touches memory. The Comet ABI defines only G0..G3 (Table 5-1).
    pub fn check_guest_register(&self, index: u8) -> Result<(), u8> {
        if self.user {
            Err(0x1b)
        } else if index as usize >= self.events.record.len() {
            Err(0x15)
        } else {
            Ok(())
        }
    }

    /// For precise faults 'link' is the packet-entry PC. For trap0 it
    /// is the next PC and for a post-commit trap it is the resolved PC.
    pub fn dispatch(&mut self, event: Event, link: u32, r: &mut [u32; 32]) -> Resume {
        let state = &mut self.events;
        let Some(base) = state.base else {
            // §5.2. No handler has been registered. Never fetch at zero
            // by guessing a default event table.
            state.stopped = true;
            return Resume::Stop;
        };
        let (index, cause) = match event {
            Event::MachineCheck(cause) => (1, cause),
            Event::Exception { cause, address } => {
                if let Some(address) = address {
                    state.record[3] = address;
                }
                (2, cause)
            }
            Event::Trap(imm) => (5, u16::from(imm)),
            Event::Interrupt(irq) => (7, irq),
        };
        state.record[0] = link;
        state.record[1] =
            u32::from(cause) | if self.user { UM } else { 0 } | if state.ie { IE } else { 0 };
        if self.user {
            std::mem::swap(&mut state.record[GOSP], &mut r[SP]);
        }
        self.user = false;
        state.ie = false;
        Resume::Transfer(base.wrapping_add(4 * index))
    }

    /// Solo virtual instructions have no intervening fault or device
    /// access. Their only GPR outputs are R0..R3 and the possible SP swap.
    pub fn service(
        &mut self,
        reg: u8,
        number: u8,
        r: &mut [u32; 32],
        descriptor: impl FnMut(u32, &mut [u8]) -> bool,
    ) -> Result<Resume, CallError> {
        if self.user {
            return Err(CallError::Privilege);
        }
        if reg != 0 {
            return Err(CallError::Unsupported);
        }
        let state = &mut self.events;
        match number {
            0 => r[0] = 0x700, // 80-NB419-3 Appendix B
            1 => {
                let [link, status, ..] = state.record;
                state.ie = status & IE != 0;
                self.user = status & UM != 0;
                if self.user {
                    std::mem::swap(&mut state.record[GOSP], &mut r[SP]);
                }
                return Ok(Resume::Transfer(link));
            }
            2 => {
                if r[0] & 3 == 0 {
                    state.base = Some(r[0]);
                    r[0] = 0;
                } else {
                    r[0] = u32::MAX;
                }
            }
            3 => r[0] = u32::from(std::mem::replace(&mut state.ie, r[0] & 1 != 0)),
            4 => r[0] = u32::from(state.ie),
            5 => r[0] = self.interrupt_operation(r[0], r[1], r[2]),
            13 => {
                // A.2.1: whole-cache commands ignore R1 and R2. The
                // uncached engines refetch after this solo packet.
                r[0] = match r[0] {
                    0..=2 => 0,
                    3..=5 => {
                        self.map
                            .check_cache_range(r[1], r[2], self.endian, descriptor)
                            .map_err(CallError::Translation)?;
                        0
                    }
                    _ => u32::MAX,
                };
            }
            14 => {
                r[0] = self.time.timestamp as u32;
                r[1] = (self.time.timestamp >> 32) as u32;
            }
            15 => self.time.timestamp = u64::from(r[0]) | (u64::from(r[1]) << 32),
            16 => return Ok(self.wait_for_interrupt(&mut r[0])),
            17 => {
                std::thread::yield_now();
            }
            18 => {
                r[0] = match &self.cluster.0 {
                    Some(cluster) => cluster.start_vp_on(r[0], r[1], self.map),
                    None => u32::MAX,
                };
            }
            19 => {
                state.stopped = true;
                let Some(cluster) = &self.cluster.0 else {
                    return Ok(Resume::Stop);
                };
                cluster.stop_vp(self.vp_id);
            }
            20 => r[0] = self.vp_id,
            21 => state.record.copy_from_slice(&r[..4]),
            22 => r[..4].copy_from_slice(&state.record),
            _ => {
                r[0] = self
                    .memory_call(number, r[0], r[1])
                    .ok_or(CallError::Unsupported)?
            }
        }
        Ok(Resume::Next)
    }
}
