//! V69 Tables 8-15, RTE (p.337) and TRAP (p.366). Trap immediates
//! have their own namespace and can coincide with any exception code.
use super::{BADVA0, EX, Hardware, SSR, SYSCFG, tlb};
use crate::error::MemoryAccessKind;
use crate::isa::hexagon::fp::FP_TRAP;

const ELR: u8 = 3;
const EVB: u8 = 16;
const DIAG: u8 = 28;
const VALID_ADDRESS: u32 = 1 << 20;
const ADDRESS_STATUS: u32 = 7 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Event {
    Trap { register: Option<u8>, number: u8 },
    Exception { cause: u8, address: Option<u32> },
}

pub(crate) struct Delivery {
    pub(crate) target: u32,
    pub(crate) entered_handler: bool,
}

impl Event {
    pub(crate) const SINGLE_STEP: u8 = 0x80;

    pub(crate) fn fault(cause: u8) -> Self {
        Self::Exception {
            cause,
            address: None,
        }
    }

    pub(crate) fn address(cause: u8, address: u32) -> Self {
        Self::Exception {
            cause,
            address: Some(address),
        }
    }

    pub(crate) fn alignment(access: MemoryAccessKind, address: u32) -> Self {
        let cause = match access {
            MemoryAccessKind::Fetch => 0x1e,
            MemoryAccessKind::Read => 0x20,
            MemoryAccessKind::Write => 0x21,
        };
        Self::address(cause, address)
    }

    pub(crate) fn trap(imm: u32) -> Option<Self> {
        if let Ok(number) = u8::try_from(imm) {
            Some(Self::Trap {
                register: None,
                number,
            })
        } else {
            crate::isa::hexagon::hvm::trap_operands(imm).map(|(reg, number)| Self::Trap {
                register: Some(reg),
                number,
            })
        }
    }

    fn fields(self) -> (u32, u8, Option<u32>) {
        match self {
            Self::Trap { register, number } => (8 + u32::from(register.is_some()), number, None),
            Self::Exception { cause, address } => {
                let vector = match cause {
                    0x43 | 0x44 => 1,
                    0x60..=0x62 => 4,
                    0x70 | 0x71 => 6,
                    FP_TRAP => 11,
                    Self::SINGLE_STEP => 12,
                    _ => 2,
                };
                (vector, cause, address)
            }
        }
    }
}

impl Hardware {
    /// A virtual service retires at the software trap boundary. VMRTE
    /// resumes the restored context without stepping the return itself.
    pub(crate) fn deliver(&mut self, event: Event, pc: u32, r: &mut [u32; 32]) -> Delivery {
        let target = if let Some(next) = self.virtual_instruction(event, pc, r) {
            if matches!(event, Event::Trap { number: 1, .. }) || !self.single_step() {
                return Delivery {
                    target: next,
                    entered_handler: false,
                };
            }
            self.enter_event(Event::fault(Event::SINGLE_STEP), next)
        } else {
            self.enter_event(event, pc)
        };
        Delivery {
            target,
            entered_handler: true,
        }
    }

    /// Precise events name the faulting packet. FP traps name the last
    /// encoded word. Debug and multiple matches name the next packet.
    pub(crate) fn enter_event(&mut self, event: Event, pc: u32) -> u32 {
        let ssr = self.get(SSR);
        let (vector, cause, address) = event.fields();
        let mut next = (ssr & !0xff) | EX;
        let (vector, cause, elr) = if ssr & EX != 0 {
            // The simulator retains the original fault in DIAG. A second
            // trap has no valid return address beyond its own packet.
            self.set(DIAG, u32::from(cause));
            (2, 3, pc)
        } else {
            if vector == 1 {
                // Global DIAG[7:4] identifies the imprecise event and
                // [3:0] the initiating thread (zero on this board).
                self.set(DIAG, u32::from(cause & 0xf) << 4);
            }
            if matches!(vector, 4 | 6) {
                self.set(SYSCFG, self.get(SYSCFG) | tlb::TLB_LOCK);
            }
            if let Some(address) = address {
                next = (next & !ADDRESS_STATUS) | VALID_ADDRESS;
                self.set(BADVA0, address);
                self.set(BADVA0 + 1, 0xbada_bada);
            }
            let elr = if matches!(event, Event::Trap { .. }) {
                pc.wrapping_add(4)
            } else {
                pc
            };
            if let Some(target) = self.redirect_guest(vector, cause, elr, next & !EX) {
                return target;
            }
            (vector, cause, elr)
        };
        self.set(SSR, next | u32::from(cause));
        self.set(ELR, elr);
        self.get(EVB) + vector * 4
    }

    /// RTE reads both SSR and ELR at packet entry. A co-issued S write
    /// can change the stored ELR, but cannot redirect this return.
    pub(crate) fn return_from_exception(&mut self, entry_ssr: u32) {
        self.set(SSR, entry_ssr & !EX);
        self.set(SYSCFG, self.get(SYSCFG) & !tlb::TLB_LOCK);
    }
}
