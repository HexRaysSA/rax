//! Application packet counter (V69 §§2.2.3 and 2.2.12).
use super::{HexagonHvm, decode::isa_at_least};
use crate::config::HexagonIsa;

pub(crate) fn supported(isa: HexagonIsa) -> bool {
    isa_at_least(isa, HexagonIsa::V62)
}

/// The flat CPU runs application code with a default grant. An HVM
/// guest can always access its own count and grants User access explicitly.
pub(crate) fn accessible(vm: Option<&HexagonHvm>, grant: Option<bool>) -> bool {
    vm.is_some_and(|vm| !vm.user) || grant.unwrap_or(vm.is_none())
}

/// A read sees the pre-packet value. At retirement the increment precedes
/// either half-write, including an explicit rewrite of the old low word.
pub(crate) fn retire(
    entry: u64,
    usr: u32,
    vm: Option<&HexagonHvm>,
    grant: Option<bool>,
    exception: bool,
    writes: [Option<u32>; 2],
) -> u64 {
    let enable = if vm.is_some_and(|vm| !vm.user) {
        1 << 11
    } else {
        1 << 10
    };
    let mut count = entry.wrapping_add(u64::from(!exception && usr & enable != 0));
    if accessible(vm, grant) {
        if let Some(lo) = writes[0] {
            count = (count & 0xffff_ffff_0000_0000) | u64::from(lo);
        }
        if let Some(hi) = writes[1] {
            count = (count & 0xffff_ffff) | (u64::from(hi) << 32);
        }
    }
    count
}
