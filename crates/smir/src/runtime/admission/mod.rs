//! Native admission for Arm and x86-64 guest code on AArch64 and x86-64 hosts.

#[cfg(feature = "guest-arm")]
mod aarch32;
#[cfg(feature = "guest-arm")]
mod aarch32_to_aarch64;
#[cfg(feature = "guest-arm")]
mod aarch32_to_x86_64;
#[cfg(feature = "guest-arm")]
mod aarch64;
#[cfg(feature = "guest-arm")]
mod aarch64_to_x86_64;
#[cfg(feature = "guest-arm")]
mod register_pair;
#[cfg(feature = "guest-x86_64")]
pub mod x86_64;
#[cfg(feature = "guest-x86_64")]
mod x86_64_to_aarch64;

#[cfg(feature = "guest-arm")]
pub use aarch32_to_aarch64::*;
#[cfg(feature = "guest-arm")]
pub use aarch32_to_x86_64::*;
#[cfg(feature = "guest-arm")]
pub use aarch64::*;
#[cfg(feature = "guest-arm")]
pub use aarch64_to_x86_64::*;
#[cfg(feature = "guest-x86_64")]
pub use x86_64_to_aarch64::*;

#[cfg(all(test, feature = "guest-arm"))]
mod tests {
    use super::*;
    use crate::ir::types::FunctionId;
    use crate::ir::{FunctionBuilder, Terminator, TrapKind};
    use std::collections::HashMap;

    #[test]
    fn guest_breakpoints_cannot_execute_as_host_traps() {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
        builder.set_terminator(Terminator::Trap {
            kind: TrapKind::Breakpoint,
        });
        let function = builder.finish();
        let excluded = HashMap::new();

        for allow_memory in [false, true] {
            assert!(!is_aarch64_native_clobber_safe_excluding(
                &function,
                &excluded,
                allow_memory,
            ));
            assert!(!is_aarch64_x86_64_native_safe_excluding(
                &function,
                &excluded,
                allow_memory,
            ));
        }
    }
}
