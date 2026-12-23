//! Guest selection and SMIR lifter dispatch.

use rax_smir::ir::types::SourceArch;
#[cfg(any(
    feature = "guest-arm",
    feature = "guest-ebpf",
    feature = "guest-riscv",
    feature = "guest-x86_64"
))]
use rax_smir::lift::SmirLifter;
use rax_smir::lift::{LiftContext, LiftError, LiftResult};

use super::OracleOptions;

/// Cargo feature needed to analyze `source`, if this build excludes it.
///
/// Sources without a lifter in any build return `None`.
pub(super) fn missing_guest_feature(source: SourceArch) -> Option<&'static str> {
    let (included, feature) = match source {
        SourceArch::X86_64 => (cfg!(feature = "guest-x86_64"), "guest-x86_64"),
        SourceArch::Aarch64 | SourceArch::Aarch32 | SourceArch::Thumb => {
            (cfg!(feature = "guest-arm"), "guest-arm")
        }
        SourceArch::Hexagon => (cfg!(feature = "guest-hexagon"), "guest-hexagon"),
        SourceArch::RiscV32 | SourceArch::RiscV64 => (cfg!(feature = "guest-riscv"), "guest-riscv"),
        SourceArch::Ebpf => (cfg!(feature = "guest-ebpf"), "guest-ebpf"),
        _ => return None,
    };
    (!included).then_some(feature)
}

/// Lift one instruction, or one packet for Hexagon.
///
/// Returns `None` when this build has no lifter for `source`.
#[cfg_attr(
    not(any(
        feature = "guest-arm",
        feature = "guest-ebpf",
        feature = "guest-hexagon",
        feature = "guest-riscv",
        feature = "guest-x86_64"
    )),
    allow(unused_variables)
)]
pub(super) fn lift_instruction(
    source: SourceArch,
    bytes: &[u8],
    opts: &OracleOptions,
    ctx: &mut LiftContext,
) -> Option<Result<LiftResult, LiftError>> {
    let result = match source {
        #[cfg(feature = "guest-x86_64")]
        SourceArch::X86_64 => {
            rax_smir::lift::x86_64::X86_64Lifter::new().lift_insn(opts.pc, bytes, ctx)
        }
        #[cfg(feature = "guest-arm")]
        SourceArch::Aarch64 => {
            rax_smir::lift::arm::aarch64::Aarch64Lifter::new().lift_insn(opts.pc, bytes, ctx)
        }
        #[cfg(feature = "guest-arm")]
        SourceArch::Aarch32 | SourceArch::Thumb => super::arm::lift_arm32(source, bytes, opts, ctx),
        #[cfg(feature = "guest-hexagon")]
        SourceArch::Hexagon => super::hexagon::lift_packet(bytes, opts, ctx),
        #[cfg(feature = "guest-riscv")]
        SourceArch::RiscV32 | SourceArch::RiscV64 => {
            super::riscv::lifter(source, opts.riscv_isa).lift_insn(opts.pc, bytes, ctx)
        }
        #[cfg(feature = "guest-ebpf")]
        SourceArch::Ebpf => rax_smir::lift::ebpf::EbpfLifter::new(
            opts.ebpf_dialect,
            super::ebpf_endian(opts.ebpf_endian),
        )
        .lift_insn(opts.pc, bytes, ctx),
        _ => return None,
    };
    Some(result)
}

#[cfg(test)]
mod tests {
    use crate::{OracleIsa, OracleOptions, decode_to_json, missing_guest_feature};
    use rax_smir::ir::types::SourceArch;

    /// Every guest either decodes or names the feature that would include it.
    #[test]
    fn guests_decode_only_when_included() {
        let cases: [(OracleIsa, &[u8], &str, bool); 5] = [
            (
                OracleIsa::X86_64,
                &[0x90], // NOP
                "guest-x86_64",
                cfg!(feature = "guest-x86_64"),
            ),
            (
                OracleIsa::Arm,
                &[0x1f, 0x20, 0x03, 0xd5], // NOP
                "guest-arm",
                cfg!(feature = "guest-arm"),
            ),
            (
                OracleIsa::Hexagon,
                &[0x00, 0xc0, 0x00, 0x7f], // { nop }
                "guest-hexagon",
                cfg!(feature = "guest-hexagon"),
            ),
            (
                OracleIsa::RiscV,
                &[0x13, 0x00, 0x00, 0x00], // ADDI x0, x0, 0
                "guest-riscv",
                cfg!(feature = "guest-riscv"),
            ),
            (
                OracleIsa::Ebpf,
                &[0x95, 0, 0, 0, 0, 0, 0, 0], // EXIT
                "guest-ebpf",
                cfg!(feature = "guest-ebpf"),
            ),
        ];

        for (isa, bytes, feature, included) in cases {
            let options = OracleOptions {
                isa,
                ..OracleOptions::default()
            };
            let result = decode_to_json(bytes, &options);
            if included {
                assert_eq!(missing_guest_feature(&options), None, "{isa:?}");
                let value = result.unwrap_or_else(|error| panic!("{isa:?}: {error}"));
                assert_eq!(value["smir"]["available"], true, "{isa:?}: {value}");
            } else {
                assert_eq!(missing_guest_feature(&options), Some(feature), "{isa:?}");
                let error = result.expect_err("an excluded guest must not decode");
                assert!(error.contains(feature), "{isa:?}: {error}");
            }
        }
    }

    #[test]
    fn smir_input_follows_its_source_architecture() {
        let options = OracleOptions {
            isa: OracleIsa::Smir,
            smir_source: SourceArch::RiscV64,
            ..OracleOptions::default()
        };
        let result = decode_to_json(&[0x13, 0x00, 0x00, 0x00], &options);
        assert_eq!(result.is_ok(), cfg!(feature = "guest-riscv"));
    }
}
