//! Compact recordings of guest execution that can be queried in place.
//!
//! A recording stores which instructions ran, in order, and every register
//! and memory value that they produced. It does so without an instruction
//! decoder on the reading side:
//!
//! * A [`form::Form`] describes a static instruction and carries one
//!   [`rule::Rule`] for each value that it produces.
//! * A chunk stores the path through its forms and only those values that a
//!   rule does not reproduce.
//! * Pages hold the forms, chunks and indexes. Each page has a digest, and a
//!   chunk can be read with nothing but the forms that precede it.
//!
//! The format is specified in `docs/specifications/rxt/README.md`.
//!
//! [`session`] records the process that uses it.

pub mod arch;
pub mod audit;
pub mod chunk;
#[cfg(feature = "cli")]
pub mod cli;
pub mod column;
pub mod file;
pub mod flow;
pub mod form;
pub mod image;
pub mod learn;
pub mod page;
pub mod rule;
pub mod session;
pub mod shadow;
pub mod spans;
pub mod system;
#[cfg(test)]
mod testing;
pub mod transcript;
pub mod translation;
#[cfg(test)]
mod vectors;
pub mod wire;

pub use wire::{FormatError, Result};
