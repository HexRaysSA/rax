//! Guest RAM mappings, EPT exits on device pages and debugger page walks.

#[cfg(feature = "debug")]
mod debug;
mod layout;
mod mmio;
pub(super) mod registration;

use super::bindings;
