//! Chunks: runs of consecutive instructions of one lane.

mod capture;
mod catalog;
mod decode;
mod encode;
mod event;
mod fit;
mod recall;
mod rows;
mod state;
mod survey;
#[cfg(test)]
mod tests;
mod transfer;
mod trial;
mod write;

pub use capture::Capture;
pub use decode::{Chunk, Column, Replay, Step};
pub use encode::{Encoded, Encoder, PageUse, Summary};
pub use event::{CONTEXTS, Event, FIRST_OPTIONAL, Outcome, UNKNOWN_CONTEXT};
pub use state::Registers;

/// Every chunk has fewer instructions than this, so that a forged count cannot
/// make a reader allocate much memory.
pub const MAX_INSTRUCTIONS: usize = 1 << 24;

#[cfg(test)]
pub(crate) use write::{put_events, put_pages};

/// Streams of a chunk page.
pub(crate) mod stream {
    pub const META: u16 = 1;
    pub const STATE: u16 = 2;
    /// Forms that occur in the chunk, in ascending order.
    pub const FORMS: u16 = 3;
    /// The forms that follow each form.
    pub const EDGES: u16 = 4;
    /// Which follower was taken, for forms with more than one.
    pub const CHOICES: u16 = 5;
    pub const EVENT_POSITIONS: u16 = 6;
    pub const EVENT_CODES: u16 = 7;
    pub const EVENT_DATA: u16 = 8;
    /// The values that have a column.
    pub const COLUMNS: u16 = 9;
    /// The executions in which the rule of a value failed.
    pub const POSITIONS: u16 = 10;
    /// First of the streams that hold the columns; see [`super::value_class`].
    pub const VALUES: u16 = 11;
    /// Memory pages that the chunk used.
    pub const PAGES: u16 = 17;
}

/// Number of streams that hold columns.
const VALUE_CLASSES: usize = 6;

/// The stream of a value: addresses, values read, values written, scalar
/// registers, flags and vector registers compress best apart from each other.
fn value_class(
    slot: crate::form::Slot,
    accesses: &[crate::form::AccessShape],
    classes: &[crate::arch::Class],
) -> usize {
    use crate::form::Slot;
    match slot {
        Slot::Address { .. } => 0,
        Slot::Data { access, .. } => 1 + usize::from(accesses[usize::from(access)].write),
        Slot::Cell(cell) => 3 + classes[usize::from(cell)] as usize,
    }
}

/// Choices from this number on continue in a varint.
const LONG_CHOICE: u8 = u8::MAX;
