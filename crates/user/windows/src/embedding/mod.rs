//! Closed process configuration for embedders.

use std::path::PathBuf;

use crate::filesystem::DriveMap;
use crate::process::{SpawnError, WindowsConfig};

/// Default embedding arena: 128 MiB; independent of the CLI arena default.
pub const DEFAULT_EMBEDDED_ARENA_BYTES: u64 = 128 << 20;

impl WindowsConfig {
    /// Creates an embedding configuration with no host filesystem access,
    /// finite captured input, bounded output, and a deterministic seed of zero.
    /// Start it with `spawn_image`; DLL bytes may be added to `supplied_dlls`.
    /// The caller can retain a clone of `console` to feed/drain it between runs.
    pub fn embedded(
        guest_image_path: impl Into<String>,
        args: Vec<String>,
        input: Vec<u8>,
        console_capacity: usize,
    ) -> Result<Self, SpawnError> {
        let path = guest_image_path.into();
        let mut config = Self::new(PathBuf::new(), args);
        config.guest_image_path = Some(path);
        config.host_filesystem = false;
        config.arena_bytes = DEFAULT_EMBEDDED_ARENA_BYTES;
        config.console = rax_user_core::console::Console::Captured(
            rax_user_core::console::CapturedConsole::new(input, console_capacity)
                .map_err(SpawnError::Io)?,
        );
        config.drives = DriveMap::empty();
        config.cwd = Some("C:\\".into());
        config.seed = Some(0);
        config.threading_mode = rax_user_core::sched::UserThreadingMode::Deterministic;
        config.cpus = Some(1);
        Ok(config)
    }
}

#[cfg(test)]
mod tests;
