//! Tagged version-8 config schema1. Field order is frozen.
use crate::config::{
    Aarch32Isa, Aarch64Isa, ArchKind, BackendKind, CheckpointConfig, CortexMIsa, CortexRIsa,
    Endianness, HexagonIsa, StorageConfig,
};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
#[derive(Serialize, Deserialize)]
pub(super) struct TaggedConfigV1 {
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
}
impl From<TaggedConfigV1> for CheckpointConfig {
    fn from(value: TaggedConfigV1) -> Self {
        Self {
            arch: value.arch,
            backend: value.backend,
            memory_bytes: value.memory_bytes,
            vcpus: value.vcpus,
            kernel: value.kernel,
            initrd: value.initrd,
            cmdline: value.cmdline,
            hexagon_isa: value.hexagon_isa,
            hexagon_endian: value.hexagon_endian,
            hexagon_entry: value.hexagon_entry,
            hexagon_load_addr: value.hexagon_load_addr,
            aarch64_isa: value.aarch64_isa,
            aarch32_isa: value.aarch32_isa,
            cortexm_isa: value.cortexm_isa,
            cortexr_isa: value.cortexr_isa,
            arm_entry: value.arm_entry,
            arm_load_addr: value.arm_load_addr,
            arm_dtb: value.arm_dtb,
            pci_devices: value.pci_devices,
            storage: StorageConfig::default(),
            firmware: None,
        }
    }
}

/// Tagged version-8 config schemas 2 and 3 (prior to optional PC firmware).
/// Field order is frozen so non-firmware checkpoints remain byte-for-byte
/// compatible with existing fixtures.
#[derive(Serialize, Deserialize)]
pub(super) struct TaggedConfigV2 {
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
    #[serde(default)]
    pub pci_devices: bool,
    #[serde(default)]
    pub storage: StorageConfig,
}

impl From<&CheckpointConfig> for TaggedConfigV2 {
    fn from(value: &CheckpointConfig) -> Self {
        Self {
            arch: value.arch,
            backend: value.backend,
            memory_bytes: value.memory_bytes,
            vcpus: value.vcpus,
            kernel: value.kernel.clone(),
            initrd: value.initrd.clone(),
            cmdline: value.cmdline.clone(),
            hexagon_isa: value.hexagon_isa,
            hexagon_endian: value.hexagon_endian,
            hexagon_entry: value.hexagon_entry,
            hexagon_load_addr: value.hexagon_load_addr,
            aarch64_isa: value.aarch64_isa,
            aarch32_isa: value.aarch32_isa,
            cortexm_isa: value.cortexm_isa,
            cortexr_isa: value.cortexr_isa,
            arm_entry: value.arm_entry,
            arm_load_addr: value.arm_load_addr,
            arm_dtb: value.arm_dtb.clone(),
            pci_devices: value.pci_devices,
            storage: value.storage.clone(),
        }
    }
}

impl From<TaggedConfigV2> for CheckpointConfig {
    fn from(value: TaggedConfigV2) -> Self {
        Self {
            arch: value.arch,
            backend: value.backend,
            memory_bytes: value.memory_bytes,
            vcpus: value.vcpus,
            kernel: value.kernel,
            initrd: value.initrd,
            cmdline: value.cmdline,
            hexagon_isa: value.hexagon_isa,
            hexagon_endian: value.hexagon_endian,
            hexagon_entry: value.hexagon_entry,
            hexagon_load_addr: value.hexagon_load_addr,
            aarch64_isa: value.aarch64_isa,
            aarch32_isa: value.aarch32_isa,
            cortexm_isa: value.cortexm_isa,
            cortexr_isa: value.cortexr_isa,
            arm_entry: value.arm_entry,
            arm_load_addr: value.arm_load_addr,
            arm_dtb: value.arm_dtb,
            pci_devices: value.pci_devices,
            storage: value.storage,
            firmware: None,
        }
    }
}
