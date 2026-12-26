//! Simplification of memory accesses.
//!
//! An ordinary access is observable by default. It can fault, reach a device or
//! run in another order on a second CPU. The passes here therefore keep every
//! access, its order, its width and its registers, and change only how its
//! address is written. Removal of loads needs the contract of
//! `redundant_loads`.

mod address;

pub(super) use address::fold_addresses;
