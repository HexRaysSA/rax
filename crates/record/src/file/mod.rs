//! Recordings as files.
//!
//! A file starts with a header and a configuration page. Each lane adds a
//! first page, then code pages, chunks and an index page for every
//! [`index::GROUP`] chunks, and a last page. Pages of different lanes may
//! alternate. A directory and a footer finish the file.

pub mod config;
pub mod directory;
pub mod index;
pub mod lane;
mod reader;
#[cfg(test)]
mod tests;
mod writer;

pub use config::{Capabilities, Config, Profile};
pub use directory::{Directory, FOOTER, PageRef};
pub use index::{ChunkEntry, Index, IndexBuilder, PageEntry, Posting};
pub use lane::{EndReason, LaneEnd, LaneStart, Origin};
pub use reader::{Lane, Recording};
pub use writer::{Closing, LaneWriter, Writer, preamble};
