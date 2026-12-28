//! Machine settings persisted in a checkpoint.

use crate::kinds::{
    Aarch32Isa, Aarch64Isa, ArchKind, BackendKind, CortexMIsa, CortexRIsa, Endianness, HexagonIsa,
};
use crate::storage::StorageConfig;
use rax_core::error::{Error, Result};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Real-firmware PC (`--bios`) settings embedded in schema-4 checkpoints.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PcFirmwareCheckpointConfig {
    pub bios: PathBuf,
    pub vga_bios: Option<PathBuf>,
    pub boot_order: Option<String>,
    pub no_reboot: bool,
    pub debugcon_port: u16,
}

/// The machine-defining configuration embedded in a checkpoint so it can be
/// resumed self-contained (`rax --checkpoint file.rxc`). Uses primitive field
/// types (plain `u64` rather than `MemorySize`/`Address`) so it serializes
/// cleanly through bincode, which cannot handle the `deserialize_any`-based
/// human-friendly parsers those types use for TOML/CLI input.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CheckpointConfig {
    pub arch: ArchKind,
    pub backend: BackendKind,
    pub memory_bytes: u64,
    pub vcpus: u8,
    pub kernel: PathBuf,
    pub initrd: Option<PathBuf>,
    pub cmdline: String,
    pub hexagon_isa: HexagonIsa,
    pub hexagon_endian: Endianness,
    pub hexagon_entry: Option<u64>,
    pub hexagon_load_addr: Option<u64>,
    pub aarch64_isa: Aarch64Isa,
    pub aarch32_isa: Aarch32Isa,
    pub cortexm_isa: CortexMIsa,
    pub cortexr_isa: CortexRIsa,
    pub arm_entry: Option<u64>,
    pub arm_load_addr: Option<u64>,
    pub arm_dtb: Option<PathBuf>,
    /// Recreate the optional PCI device topology when resuming.
    #[serde(default)]
    pub pci_devices: bool,
    #[serde(default)]
    pub storage: StorageConfig,
    /// Real-firmware PC (`--bios`) configuration, present only when `--bios` is enabled.
    #[serde(default)]
    pub firmware: Option<PcFirmwareCheckpointConfig>,
}

impl CheckpointConfig {
    pub fn has_pc_firmware(&self) -> bool {
        self.firmware.is_some()
    }

    pub fn validate_aarch32_isa(&self, target: Aarch32Isa) -> Result<()> {
        if matches!(self.arch, ArchKind::Armv7a | ArchKind::Armv5tej) && self.aarch32_isa != target
        {
            return Err(Error::InvalidConfig(format!(
                "checkpoint AArch32 ISA {:?} differs from target {:?}",
                self.aarch32_isa, target
            )));
        }
        Ok(())
    }
}
