//! Address checks shared by controllers with architecturally precise faults.

/// The reason a controller rejects an access before changing any state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccessError {
    /// The width is unsupported or the access leaves the register window.
    Range,
    /// The address is not a multiple of the access width.
    Alignment,
}

/// Whether any byte of an access falls inside a register window.
pub(crate) fn overlaps(base: u64, len: u64, address: u64, size: usize) -> bool {
    size != 0
        && u128::from(address) < u128::from(base) + u128::from(len)
        && u128::from(address) + size as u128 > u128::from(base)
}
