//! Reciprocal estimates with alternate floating-point behavior (`FPCR.AH`).
use super::*;

/// The bits to compare in the upper half of a result. V4 and V6 have
/// single-precision lanes, the last of them the estimate for a normal number. A
/// host with FEAT_RPRES computes that one with more precision. The interpreter
/// does not have the feature.
fn comparable_bits(reg: usize) -> u64 {
    if matches!(reg, 4 | 6) && host_has_aarch64_feature("rpres") {
        0xffff_ffff
    } else {
        u64::MAX
    }
}

#[test]
fn raw_el0_advsimd_frecpe_frsqrte_ah_status_oracle_matches_interpreter() {
    if !host_has_aarch64_feature("afp")
        || !host_has_aarch64_feature("fphp")
        || !host_has_aarch64_feature("asimdhp")
    {
        eprintln!("[skip] host does not advertise AFP and AdvSIMD FP16");
        return;
    }

    const FPCR_AH: u64 = 1 << 1;
    let insns = [
        0x4ef9_d820, // frecpe  v0.8h, v1.8h
        0x6ef9_d862, // frsqrte v2.8h, v3.8h
        0x4ea1_d8a4, // frecpe  v4.4s, v5.4s
        0x6ea1_d8e6, // frsqrte v6.4s, v7.4s
        0x4ee1_d928, // frecpe  v8.2d, v9.2d
        0x6ee1_d96a, // frsqrte v10.2d, v11.2d
    ];
    let setup = |g: &mut Aarch64GuestRegs| {
        g.fpcr = FPCR_AH;
        for (reg, pattern) in [
            (1usize, 0x3c00_0001_7d01_7e00_3c00_0001_7d01_7e00u128),
            (3, 0x3c00_0001_7d01_7e00_3c00_0001_7d01_7e00u128),
            (5, 0x3f80_0000_0000_0001_7fa0_0001_7fc0_2000u128),
            (7, 0x3f80_0000_0000_0001_7fa0_0001_7fc0_2000u128),
            (9, 0x0000_0000_0000_0001_7ff8_0000_0000_2000u128),
            (11, 0x0000_0000_0000_0001_7ff8_0000_0000_2000u128),
        ] {
            g.v[2 * reg] = pattern as u64;
            g.v[2 * reg + 1] = (pattern >> 64) as u64;
        }
        g.fpsr = 0;
    };

    let hw = raw_native_run_fp(&insns, setup);
    let interp = raw_interp_run(&insns, setup);
    for reg in [0usize, 2, 4, 6, 8, 10] {
        let upper = comparable_bits(reg);
        assert_eq!(
            (hw.v[2 * reg], hw.v[2 * reg + 1] & upper),
            (interp.v[2 * reg], interp.v[2 * reg + 1] & upper),
            "raw EL0 AdvSIMD AH frecpe/frsqrte v{reg} mismatch"
        );
    }
    assert_eq!(
        hw.fpsr as u32, interp.fpsr as u32,
        "raw EL0 AdvSIMD AH frecpe/frsqrte FPSR mismatch"
    );
}
