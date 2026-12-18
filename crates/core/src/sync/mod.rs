//! Core synchronization, preemption, reclamation, and lock-hierarchy primitives
//! shared across RAX's VM runtime, backends, memory subsystem, SMIR JIT,
//! user-mode personalities, debugger, and C ABI.

pub mod ebr;
pub mod kick;
pub mod lock_order;
pub mod quiesce;

pub use ebr::{EpochDomain, EpochGuard, EpochParticipant};
pub use kick::{BackendKick, VcpuKick, kick_bits};
pub use lock_order::{LockRank, RankedMutex, RankedMutexGuard, RankedRwLock};
pub use quiesce::{QuiesceBarrier, QuiesceGuard, QuiesceParticipant};
