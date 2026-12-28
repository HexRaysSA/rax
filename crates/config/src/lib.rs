//! Machine configuration shared by the VM and backend contracts.

pub mod checkpoint;
pub mod kinds;
pub mod storage;

pub use checkpoint::{CheckpointConfig, PcFirmwareCheckpointConfig};
