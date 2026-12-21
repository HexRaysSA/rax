//! The portable lifetime harness retains the production backend hierarchy.
pub use rax_contracts::CheckpointBoundary;

#[path = "../../../../src/backend/software_irq.rs"]
mod software_irq;

#[path = "lifetime.rs"]
mod lifetime;
