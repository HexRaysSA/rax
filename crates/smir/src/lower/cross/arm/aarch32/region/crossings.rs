//! Accesses that start in one page and end in the next one.
//!
//! An inline lookup looks for the page of the last byte and compares it with the first
//! one, so it misses an access to two pages even if the table has both. If both have the
//! same distance to the host, the access is in one piece there as well, and the code goes
//! on as after a hit.
//!
//! Otherwise the access goes through [`A32NativeState::crossing_bytes`]. A load goes on
//! with the bytes of both pages there. For a store, the code out of line has a second
//! copy of the instructions of the access, which write there, and the bytes go to both
//! pages from there. Both routines copy words if the address and the size are multiples
//! of four, and halfwords or bytes otherwise, so an aligned element stays in one piece.
//!
//! [`A32NativeState::crossing_bytes`]: crate::abi::aarch32::region::A32NativeState::crossing_bytes

use super::emit::Label;
use crate::abi::aarch32::region::A32_CROSSING_BYTES;

/// What becomes of an access whose pages are apart from each other in the host.
#[derive(Clone, Copy)]
pub(super) enum Apart {
    /// The runtime executes the instruction, which takes as long as hundreds of hits.
    Serve,
    Load,
    /// The code up to `end` stores the bytes and does the rest of the instruction.
    Store {
        end: Label,
    },
}

impl Apart {
    /// For an access of `size` bytes. `end` is behind the instruction.
    pub(super) fn of(size: u32, write: bool, end: Label) -> Self {
        match write {
            _ if size > A32_CROSSING_BYTES => Self::Serve,
            true => Self::Store { end },
            false => Self::Load,
        }
    }
}
