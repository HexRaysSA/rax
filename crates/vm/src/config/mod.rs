//! VM configuration types, input sources, and resolution.

pub mod file;
mod hexagon;
pub mod kinds;
pub mod runtime;
pub mod storage;
pub mod values;

pub use file::FileConfig;
pub use kinds::{
    Aarch32Isa, Aarch64Isa, ArchKind, Arm32BoardKind, ArmFeatures, BackendKind, CortexMIsa,
    CortexRIsa, Endianness, HexagonBoardKind, HexagonIsa, ThreadingMode, TsoPolicy,
};
pub use runtime::{CheckpointConfig, CliConfig, VmConfig};
pub use storage::{ImageAccess, ImageAttachment, ImageIdentity, StorageConfig};
pub use values::{Address, MemorySize};

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::str::FromStr;

    #[test]
    fn memory_size_parses_units() {
        assert_eq!(MemorySize::from_str("1024").unwrap().bytes(), 1024);
        assert_eq!(MemorySize::from_str("1K").unwrap().bytes(), 1024);
        assert_eq!(MemorySize::from_str("1KiB").unwrap().bytes(), 1024);
        assert_eq!(MemorySize::from_str("2M").unwrap().bytes(), 2 * 1024 * 1024);
        assert_eq!(
            MemorySize::from_str("3g").unwrap().bytes(),
            3 * 1024 * 1024 * 1024
        );
    }

    #[test]
    fn memory_size_rejects_bad_values() {
        assert!(MemorySize::from_str("").is_err());
        assert!(MemorySize::from_str("abc").is_err());
        assert!(MemorySize::from_str("1Z").is_err());
    }

    #[test]
    fn address_parses_hex_and_decimal() {
        assert_eq!(Address::from_str("0x10").unwrap().raw(), 16);
        assert_eq!(Address::from_str("32").unwrap().raw(), 32);
    }

    fn checkpoint_config(memory_bytes: u64) -> CheckpointConfig {
        CheckpointConfig {
            arch: ArchKind::X86_64,
            backend: BackendKind::Emulator,
            memory_bytes,
            vcpus: 1,
            kernel: PathBuf::from("/checkpoint/kernel"),
            initrd: None,
            cmdline: "console=ttyS0".to_string(),
            hexagon_isa: HexagonIsa::default(),
            hexagon_endian: Endianness::default(),
            hexagon_entry: None,
            hexagon_load_addr: None,
            aarch64_isa: Aarch64Isa::default(),
            aarch32_isa: Aarch32Isa::default(),
            cortexm_isa: CortexMIsa::default(),
            cortexr_isa: CortexRIsa::default(),
            arm_entry: None,
            arm_load_addr: None,
            arm_dtb: None,
            pci_devices: false,
            storage: StorageConfig::default(),
            firmware: None,
        }
    }

    #[test]
    fn from_checkpoint_rejects_config_memory_mismatch() {
        let cp = checkpoint_config(512 << 20);
        let err = VmConfig::from_checkpoint(cp, CliConfig::default(), 256 << 20).unwrap_err();
        assert!(
            err.to_string()
                .contains("does not match snapshot memory_size")
        );
    }

    #[cfg(feature = "guest-x86_64")]
    #[test]
    fn from_checkpoint_rejects_oversized_embedded_memory() {
        let memory_bytes = crate::memory::MAX_GUEST_MEMORY_BYTES + crate::memory::PAGE_SIZE;
        let cp = checkpoint_config(memory_bytes);
        let err = VmConfig::from_checkpoint(cp, CliConfig::default(), memory_bytes).unwrap_err();
        assert!(err.to_string().contains("guest memory must not exceed"));
    }

    #[cfg(feature = "guest-x86_64")]
    #[test]
    fn from_checkpoint_allows_cli_memory_override_after_metadata_match() {
        let cp = checkpoint_config(512 << 20);
        let mut cli = CliConfig::default();
        cli.memory = Some(MemorySize(1024 << 20));

        let config = VmConfig::from_checkpoint(cp, cli, 512 << 20).unwrap();

        assert_eq!(config.memory.bytes(), 1024 << 20);
    }

    #[test]
    fn bincode_discriminants_preserve_existing_checkpoint_wire_values() {
        for (idx, arch) in [
            (0u32, ArchKind::X86_64),
            (1, ArchKind::Hexagon),
            (2, ArchKind::Aarch64),
            (3, ArchKind::Armv7a),
            (4, ArchKind::Armv8a32),
            (5, ArchKind::CortexM),
            (6, ArchKind::CortexR),
            (7, ArchKind::Riscv64),
            (8, ArchKind::Armv5tej),
        ] {
            let bytes = rax_core::codec::serialize(&arch).unwrap();
            assert_eq!(bytes, idx.to_le_bytes(), "ArchKind::{arch:?}");
        }

        for (idx, isa) in [
            (0u32, Aarch32Isa::V6),
            (1, Aarch32Isa::V6T2),
            (2, Aarch32Isa::V6K),
            (3, Aarch32Isa::V7A),
            (4, Aarch32Isa::V7AVirt),
            (5, Aarch32Isa::V7ALpae),
            (6, Aarch32Isa::V8A32),
            (7, Aarch32Isa::V4),
            (8, Aarch32Isa::V4T),
            (9, Aarch32Isa::V5T),
            (10, Aarch32Isa::V5TE),
            (11, Aarch32Isa::V5TEJ),
            (12, Aarch32Isa::Xscale),
            (13, Aarch32Isa::Iwmmxt),
            (14, Aarch32Isa::Iwmmxt2),
        ] {
            let bytes = rax_core::codec::serialize(&isa).unwrap();
            assert_eq!(bytes, idx.to_le_bytes(), "Aarch32Isa::{isa:?}");
        }
    }

    #[test]
    fn missing_guests_are_rejected_during_resolution() {
        use rax_backend::emulator::includes_guest;

        for arch in [
            ArchKind::X86_64,
            ArchKind::Hexagon,
            ArchKind::Aarch64,
            ArchKind::Armv7a,
            ArchKind::Riscv64,
        ] {
            let mut checkpoint = checkpoint_config(128 << 20);
            checkpoint.arch = arch;
            let result = VmConfig::from_checkpoint(checkpoint, CliConfig::default(), 128 << 20);
            let excluded = result
                .err()
                .is_some_and(|error| error.to_string().contains("not included in this build"));
            assert_eq!(excluded, !includes_guest(arch), "{arch:?}");
        }
    }

    #[cfg(feature = "guest-arm")]
    #[test]
    fn armv5tej_defaults_and_board_validation() {
        let mut cp = checkpoint_config(128 << 20);
        cp.arch = ArchKind::Armv5tej;
        cp.aarch32_isa = Aarch32Isa::V5TEJ;

        let mut cli = CliConfig::default();
        cli.arm_board = Some(Arm32BoardKind::VersatilePb);
        let ok = VmConfig::from_checkpoint(cp.clone(), cli, 128 << 20).unwrap();
        assert_eq!(ok.arch, ArchKind::Armv5tej);
        assert_eq!(ok.aarch32_isa, Aarch32Isa::V5TEJ);
        assert_eq!(ok.arm_board, Some(Arm32BoardKind::VersatilePb));

        let mut bad_cli = CliConfig::default();
        bad_cli.arm_board = Some(Arm32BoardKind::S5l8900);
        assert!(VmConfig::from_checkpoint(cp, bad_cli, 128 << 20).is_err());
    }
}
