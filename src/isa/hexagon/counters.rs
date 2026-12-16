//! Application packet counter (V69 §§2.2.3 and 2.2.12).
use super::{HexagonHardware, HexagonHvm, HexagonPrivilege, decode::isa_at_least, hardware::Event};
use crate::config::HexagonIsa;

pub(crate) fn supported(isa: HexagonIsa) -> bool {
    isa_at_least(isa, HexagonIsa::V62)
}

/// The flat CPU runs application code with a default grant. An HVM
/// guest can always access its own count and grants User access explicitly.
pub(crate) fn accessible(vm: Option<&HexagonHvm>, grant: Option<bool>) -> bool {
    Policy::new(vm, None, grant).accessible
}

/// A packet that changes privilege or transfers to a handler still
/// belongs to the mode in which it was issued.
pub(crate) struct Policy {
    pub(crate) accessible: bool,
    enable: u32,
}

impl Policy {
    pub(crate) fn new(
        vm: Option<&HexagonHvm>,
        hardware: Option<&HexagonHardware>,
        grant: Option<bool>,
    ) -> Self {
        use HexagonPrivilege::*;
        let mode = if let Some(hw) = hardware {
            hw.privilege()
        } else if vm.is_some_and(|vm| !vm.user) {
            Guest
        } else {
            User
        };
        Self {
            accessible: mode != User || grant.unwrap_or(vm.is_none() && hardware.is_none()),
            enable: match mode {
                User => 1 << 10,
                Guest => 1 << 11,
                Monitor => 1 << 12,
            },
        }
    }

    /// The increment precedes either half-write, including an explicit
    /// rewrite of the old low word. Visibility never gates counting.
    pub(crate) fn retire(
        &self,
        entry: u64,
        usr: u32,
        exception: bool,
        writes: [Option<u32>; 2],
    ) -> u64 {
        let mut count = entry.wrapping_add(u64::from(!exception && usr & self.enable != 0));
        if self.accessible {
            if let Some(lo) = writes[0] {
                count = (count & 0xffff_ffff_0000_0000) | u64::from(lo);
            }
            if let Some(hi) = writes[1] {
                count = (count & 0xffff_ffff) | (u64::from(hi) << 32);
            }
        }
        count
    }
}

/// Exceptions exclude a packet from PKTCOUNT. An accelerated service
/// completes as an ordinary instruction except when it also single-steps.
pub(crate) fn exception(
    hardware: Option<&HexagonHardware>,
    software_trap: bool,
    trap: Option<Event>,
    multiple: bool,
) -> bool {
    let Some(hw) = hardware else {
        return software_trap;
    };
    if multiple {
        return true;
    }
    match trap {
        Some(event) if !hw.virtual_service_enabled(event) => true,
        Some(Event::Trap { number: 1, .. }) => false,
        _ => hw.single_step(),
    }
}
