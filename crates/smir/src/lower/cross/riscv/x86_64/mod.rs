//! RISC-V region lowering for x86-64 hosts.

mod host;

use super::engine::{self, Inline};
use super::lowerer::{RegionCode, RegionHost, RegionOptions, RiscVLowerer};
use crate::ir::SmirFunction;
use crate::lower::LowerError;

use self::host::{Assembler, Features};

/// x86-64 code that uses the optional features of the running host.
pub struct X86_64Host;

/// Lowers RISC-V SMIR to x86-64.
pub type RiscVX86_64Lowerer = RiscVLowerer<X86_64Host>;

/// Registers kept for values inside a block.
const MAX_TEMPORARIES: usize = 3;

impl RegionHost for X86_64Host {
    const NAME: &'static str = "x86_64";
    const REMEMBERS_CALLS: bool = true;

    fn compile(func: &SmirFunction, options: &RegionOptions) -> Result<RegionCode, LowerError> {
        let features = Features::detect();
        let inline = Inline {
            half: features.f16c,
            half_lanes: features.half_lanes(),
            fma: features.modern,
            fma_lanes: features.vectors,
            integral: features.vectors,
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
