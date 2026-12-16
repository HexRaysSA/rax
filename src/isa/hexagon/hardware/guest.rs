//! Guest register projection. V69 PRM pp.128,309 and Qualcomm sim
//! cpu.c (hexagon_greg_read). The PRM assigns G16/17 to ISDB mailboxes.
use super::{Event, GM, Hardware, PCYCLE, Privilege, SSR};

const CCR: u8 = 7;
const GEVB: u8 = 11;
const GIE: u32 = 1 << 24;
const GTE: u32 = 1 << 25;
const GEE: u32 = 1 << 26;
const GRE: u32 = 1 << 27;
const SINGLE_STEP: u32 = 1 << 30;

const GSR_USER: u32 = 1 << 31;
const GSR_IE: u32 = 1 << 30;
const GSR_SS: u32 = 1 << 29;
const GSR_CFI: u32 = 1 << 28;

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

impl Hardware {
    /// Hardware stepping is latched at packet entry. Monitor handlers
    /// keep the interrupted SS bit without stepping their own packets.
    pub(crate) fn single_step(&self) -> bool {
        self.get(SSR) & SINGLE_STEP != 0 && !self.monitor()
    }

    pub(crate) fn virtual_service_enabled(&self, event: Event) -> bool {
        // Before V65 even the R0 encoding is an unconditional trap.
        // S29 is read-only and carries the selected revision in its low byte.
        matches!(
            event,
            Event::Trap {
                register: Some(_),
                number: 1 | 3 | 4 | 6
            }
        ) && self.get(29) & 0xff >= 0x65
            && self.privilege() == Privilege::Guest
            && self.get(CCR) & GRE != 0
    }

    /// V69 PRM p.366. Only these four solo TRAP1 services bypass the
    /// Monitor. The register is both input and output for SETIE and SPSWAP.
    pub(super) fn virtual_instruction(
        &mut self,
        event: Event,
        pc: u32,
        r: &mut [u32; 32],
    ) -> Option<u32> {
        let Event::Trap {
            register: Some(index),
            number,
        } = event
        else {
            return None;
        };
        let ccr = self.get(CCR);
        if !self.virtual_service_enabled(event) {
            return None;
        }
        let rx = r.get_mut(usize::from(index))?;
        let gsr = self.guest[1];
        match number {
            1 => {
                let mut ssr = self.get(SSR) & !(GM | SINGLE_STEP);
                if gsr & GSR_USER == 0 {
                    ssr |= GM;
                }
                if gsr & GSR_SS != 0 {
                    ssr |= SINGLE_STEP;
                }
                self.set(SSR, ssr);
                self.set(CCR, (ccr & !GIE) | if gsr & GSR_IE != 0 { GIE } else { 0 });
                // No active CFI state on V4–V69. The return consumes the
                // saved bit even when firmware supplied an arbitrary GSR.
                self.guest[1] &= !GSR_CFI;
                return Some(self.guest[0] & !3);
            }
            3 => {
                self.set(CCR, (ccr & !GIE) | ((*rx & 1) << 24));
                *rx = u32::from(ccr & GIE != 0);
            }
            4 => *rx = u32::from(ccr & GIE != 0),
            6 => {
                if gsr & GSR_USER != 0 {
                    std::mem::swap(rx, &mut self.guest[2]);
                }
            }
            _ => return None,
        }
        Some(pc.wrapping_add(4))
    }

    /// The saved SSR includes any updated BADVA status, without EX or
    /// CAUSE. Direct delivery leaves the Monitor's ELR untouched.
    pub(super) fn redirect_guest(
        &mut self,
        vector: u32,
        cause: u8,
        return_pc: u32,
        ssr: u32,
    ) -> Option<u32> {
        let enable = match vector {
            8 => GTE,
            2 if matches!(cause, 0x10..=0x2f | 0x72..=0x75 | 0x79) => GEE,
            11 | 12 => GEE,
            _ => return None,
        };
        let ccr = self.get(CCR);
        if self.monitor() || ccr & enable == 0 {
            return None;
        }
        if vector == 2 && cause >= 0x20 {
            self.guest[3] = self.get(super::BADVA0 + u8::from(ssr & super::BVS != 0));
        }
        Some(self.enter_guest(ssr, return_pc, cause, u16::from(cause), vector))
    }

    /// The three virtual interrupt groups use different VID halves
    /// but share Guest vector 16. The Monitor still sees the line number.
    pub(super) fn redirect_interrupt(&mut self, line: u32, pc: u32) -> Option<u32> {
        if !(3..=5).contains(&line) {
            return None;
        }
        let group = line - 2;
        let enable = GIE | (1 << (28 + group));
        if self.get(CCR) & enable != enable {
            return None;
        }
        let packed = self.get(21 + (group / 2) as u8);
        let vid = (packed >> (16 * (group & 1))) as u16;
        Some(self.enter_guest(self.get(SSR), pc, 0xc0 | line as u8, vid, 16))
    }

    fn enter_guest(
        &mut self,
        ssr: u32,
        return_pc: u32,
        monitor_cause: u8,
        guest_cause: u16,
        vector: u32,
    ) -> u32 {
        let ccr = self.get(CCR);
        let mut gsr = u32::from(guest_cause);
        if ssr & GM == 0 {
            gsr |= GSR_USER;
        }
        if ssr & SINGLE_STEP != 0 {
            gsr |= GSR_SS;
        }
        if ccr & GIE != 0 {
            gsr |= GSR_IE;
        }
        self.guest[0] = return_pc;
        self.guest[1] = gsr;
        self.set(
            SSR,
            (ssr & !(SINGLE_STEP | 0xff)) | GM | u32::from(monitor_cause),
        );
        self.set(CCR, ccr & !GIE);
        self.get(GEVB) + 4 * vector
    }
}
