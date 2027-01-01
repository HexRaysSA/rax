//! Scalar floating point of regions, whose special numbers need a call.
use super::programs::FLOATS;
use super::runs::{Program, compare_with, share};
use super::*;

/// Word of `FLOATS` with the upper bits of R17, a factor of two products.
const FACTOR: usize = 2;

#[test]
pub(super) fn floating_point_stays_in_regions_with_every_number_and_mode() {
    // One half, and a subnormal that makes both products special. The call
    // for them has to keep all the other registers of the loop.
    for factor in [FLOATS[FACTOR], 0x0004_4000] {
        let mut code = FLOATS.to_vec();
        code[FACTOR] = factor;
        for isa in [HexagonIsa::V67, HexagonIsa::V69] {
            let program = Program::new(isa, &code);
            let (interpreter, regions) = compare_with(&program, 40, |slice, machine| {
                // Another rounding mode, without the flags so far.
                machine.cpu.regs.c[8] = (slice as u32 % 4) << 22;
            });
            assert_eq!(interpreter.events, [""; 0]);
            assert!(share(&regions) > 95, "{:?}", regions.cpu.jit_stats());
        }
    }
}
