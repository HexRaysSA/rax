//! Checkpoint capture and restoration of CPUs, the shared GIC and VM state.

pub(super) mod api;
mod capture;
mod restore;
mod vm;
