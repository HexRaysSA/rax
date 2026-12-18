//! Read pointer authentication keys from the architectural register bank.

use super::pauth::{PauthKey, PauthKeys};
use super::sysregs::SystemRegisters;

impl PauthKeys {
    pub fn from_system_registers(sysregs: &SystemRegisters) -> Self {
        PauthKeys {
            ia: PauthKey {
                lo: sysregs.apiakeylo_el1,
                hi: sysregs.apiakeyhi_el1,
            },
            ib: PauthKey {
                lo: sysregs.apibkeylo_el1,
                hi: sysregs.apibkeyhi_el1,
            },
            da: PauthKey {
                lo: sysregs.apdakeylo_el1,
                hi: sysregs.apdakeyhi_el1,
            },
            db: PauthKey {
                lo: sysregs.apdbkeylo_el1,
                hi: sysregs.apdbkeyhi_el1,
            },
            ga: PauthKey {
                lo: sysregs.apgakeylo_el1,
                hi: sysregs.apgakeyhi_el1,
            },
        }
    }
}
