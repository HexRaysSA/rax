//! The portable lifetime harness retains the production backend hierarchy.
pub use rax_backend::{CheckpointBoundary, software_irq};

#[path = "lifetime.rs"]
mod lifetime;
