//! Advanced SIMD data processing.

use super::*;

/// Runs an A32 instruction with the given D registers and returns the CPU.
#[track_caller]
fn run(raw: u32, registers: &[(usize, u64)]) -> Armv7Cpu {
    let mut cpu = make_cpu();
    cpu.vfp.fpexc = 0x4000_0000;
    for &(register, value) in registers {
        cpu.vfp.dregs[register] = value;
    }
    let mut mem = make_mem();
    completes(Executor::new(&mut cpu, &mut mem).execute(&a32(raw)));
    cpu
}

/// VHSUB computes the difference of the extended elements without loss and
/// keeps bits esize:1 (`aarch32_VHADD_A` in
/// `docs/architecture/arm/asl/arm_instrs.asl`), so a borrow of an unsigned
/// subtraction is the top bit of the result.
#[test]
fn halving_subtractions_keep_the_borrow() {
    // VHSUB.U32 d0, d16, d11
    let cpu = run(
        0xf320_028b,
        &[(16, 0x0000_0000_8000_0000), (11, 0x0000_0001_fff0_0000)],
    );
    assert_eq!(cpu.vfp.dregs[0], 0xffff_ffff_c008_0000);
    // VHSUB.U8 d0, d1, d2
    let cpu = run(
        0xf301_0202,
        &[(1, 0xff00_0000_0000_0001), (2, 0x00ff_0100_0000_0001)],
    );
    assert_eq!(cpu.vfp.dregs[0], 0x7f80_ff00_0000_0000);
    // VHSUB.U16 q0, q1, q2
    let cpu = run(
        0xf312_0244,
        &[
            (2, 0x0001_ffff_8000_0000),
            (3, 0x0000_0000_0000_0001),
            (4, 0xffff_0001_0000_8000),
            (5, 0x0000_0000_0000_0003),
        ],
    );
    assert_eq!(cpu.vfp.dregs[0], 0x8001_7fff_4000_c000);
    assert_eq!(cpu.vfp.dregs[1], 0x0000_0000_0000_ffff);
    // VHSUB.S8 d0, d1, d2
    let cpu = run(
        0xf201_0202,
        &[(1, 0x807f_0000_0000_0000), (2, 0x7f80_0100_0000_0000)],
    );
    assert_eq!(cpu.vfp.dregs[0], 0x807f_ff00_0000_0000);
}

/// VQDMLAL and VQDMLSL saturate the doubled product before the accumulation
/// (`aarch32_VQDMLAL_A` in `docs/architecture/arm/asl/arm_instrs.asl`).
#[test]
fn saturating_accumulations_saturate_the_product_first() {
    const LOWEST_WORDS: u64 = 0x8000_0000_8000_0000;
    // VQDMLSL.S32 q9, d14, d14[1]
    let cpu = run(
        0xf2ee_276e,
        &[(14, LOWEST_WORDS), (18, 0x0000_0001_8080_0000), (19, 0)],
    );
    assert_eq!(cpu.vfp.dregs[18], 0x8000_0001_8080_0001);
    assert_eq!(cpu.vfp.dregs[19], 0x8000_0000_0000_0001);
    assert!(cpu.vfp.fpscr.qc());
    // VQDMLAL.S32 q9, d14, d14[1]
    let cpu = run(0xf2ee_236e, &[(14, LOWEST_WORDS), (18, u64::MAX), (19, 1)]);
    assert_eq!(cpu.vfp.dregs[18], 0x7fff_ffff_ffff_fffe);
    assert_eq!(cpu.vfp.dregs[19], 0x7fff_ffff_ffff_ffff);
    assert!(cpu.vfp.fpscr.qc());
    // VQDMLAL.S16 q0, d2, d3
    let cpu = run(
        0xf292_0903,
        &[
            (0, 0x0000_0000_ffff_ffff),
            (2, 0x0000_0000_0002_8000),
            (3, 0x0000_0000_0003_8000),
        ],
    );
    assert_eq!(cpu.vfp.dregs[0], 0x0000_000c_7fff_fffe);
    assert!(cpu.vfp.fpscr.qc());
}
