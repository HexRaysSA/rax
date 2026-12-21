//! Host commands accepted by board-backed virtual CPUs.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Command {
    Key { code: u16, down: bool },
    Battery { mv: u16 },
    Accessory { name: String },
    Serial { bytes: Vec<u8> },
    Pause,
    Resume,
    Reset,
    Shutdown,
    Checkpoint,
    Restore,
}
