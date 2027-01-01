//! RISC-V region lowering for AArch64 hosts.

mod host;

use super::engine::{self, Inline};
use super::lowerer::{RegionCode, RegionHost, RegionOptions, RiscVLowerer};
use crate::ir::SmirFunction;
use crate::lower::LowerError;

use self::host::{Assembler, Features};

/// AArch64 code that uses the optional features of the running host.
pub struct Aarch64Host;

/// Lowers RISC-V SMIR to AArch64.
pub type RiscVAarch64Lowerer = RiscVLowerer<Aarch64Host>;

/// Registers kept for values inside a block.
const MAX_TEMPORARIES: usize = 6;

impl RegionHost for Aarch64Host {
    const NAME: &'static str = "aarch64";
    const REMEMBERS_CALLS: bool = true;

    fn compile(func: &SmirFunction, options: &RegionOptions) -> Result<RegionCode, LowerError> {
        let features = Features::detect();
        let inline = Inline {
            half: features.half,
            // A host without the instructions has replacements for them.
            half_lanes: true,
            fma: true,
            fma_lanes: true,
            integral: true,
        };
        engine::compile(
            Assembler::new(features),
            func,
            options,
            inline,
            MAX_TEMPORARIES,
        )
    }
}
