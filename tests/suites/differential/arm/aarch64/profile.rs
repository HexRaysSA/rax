//! Selected optional arithmetic capabilities for positive oracle cases.
use rax::isa::arm::{AArch64Config, ArmFeatures};

pub(super) fn config() -> AArch64Config {
    let mut config = AArch64Config::v8_2();
    config.features.insert(
        ArmFeatures::FP16
            | ArmFeatures::FHM
            | ArmFeatures::JSCVT
            | ArmFeatures::FCMA
            | ArmFeatures::FRINTTS
            | ArmFeatures::BF16
            | ArmFeatures::I8MM
            | ArmFeatures::DOTPROD
            // The cases with misaligned atomic and ordered accesses compare
            // with a CPU that permits these within 16 bytes.
            | ArmFeatures::LSE2,
    );
    config
}
