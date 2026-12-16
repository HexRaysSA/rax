//! Guest register projection. V69 PRM pp.128,309 and Qualcomm sim
//! cpu.c (hexagon_greg_read). The PRM assigns G16/17 to ISDB mailboxes.
use super::{Hardware, PCYCLE, Privilege, SSR};

const PE: u32 = 1 << 24;

impl Hardware {
    pub(crate) fn check_guest_register(&self, index: u8) -> Result<(), u8> {
        if self.privilege() == Privilege::User {
            Err(super::GUEST_PRIVILEGE)
        } else if index >= 32 {
            Err(0x15)
        } else {
            Ok(())
        }
    }

    /// The debugger can inspect this projection independently of the
    /// active mode. Instruction issue performs the privilege check.
    pub fn read_guest(&self, index: u8) -> u32 {
        match index {
            0..=3 => self.guest[usize::from(index)],
            16 | 17 => self.get(40 + index - 16),
            24 | 25 if self.cycle_access() => self.get(PCYCLE + index - 24),
            26..=29 if self.get(SSR) & PE != 0 => self.get(48 + index - 26),
            _ => 0,
        }
    }

    pub(crate) fn write_guest(&mut self, index: u8, value: u32) {
        match index {
            0..=3 => self.guest[usize::from(index)] = value,
            17 => self.write(41, value),
            _ => {}
        }
    }
}
