//! Per-thread DMA control ports. A command samples both operands before
//! the packet writes any result. Only successful retirement publishes the
//! new register file. See Qualcomm hexagon-arch-tests test_dma.rs.
use super::decode::DmaCommand;

/// DMA status and controls for one execution context.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Engine {
    state: u32,
    control: u32,
    syndrome: u32,
}

impl Default for Engine {
    fn default() -> Self {
        Self {
            state: 0,
            control: 0x40,
            syndrome: 0,
        }
    }
}

impl Engine {
    // Outstanding read/write limits, error delivery, priority, and
    // transaction controls. No DLBC on this version of the engine.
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

    pub(crate) fn command(
        self,
        command: DmaCommand,
        index: u32,
        value: u32,
    ) -> (u32, Option<Self>) {
        use DmaCommand::*;
        match command {
            ReadConfig => (self.configuration(index), None),
            WriteConfig => {
                let mut next = self;
                match index {
                    2 => next.control = value & Self::CONTROL_MASK,
                    4 if value == 0 => next.syndrome = 0,
                    _ => return (0, None),
                }
                (0, Some(next))
            }
            Sync | TlbSync => (self.state, None),
        }
    }
}
