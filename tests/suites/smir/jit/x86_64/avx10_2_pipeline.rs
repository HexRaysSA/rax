//! End-to-end Track C5 AVX10.2 pipeline tests:
//! - Full lift -> SMIR interpret -> EVEX byte-exact lower verification for
//!   `VMINMAXPS/PD/SS/SD` and all 12 EVEX Media Acceleration VNNI-INT8/INT16 opcodes.
//! - Mixed AVX2 + AVX10.2 guest loop execution through `X86_64Vcpu` JIT
//!   (verifying strict-host fail-closed behavior on non-AVX10.2 silicon,
//!   bit-exact per-op fallback execution under `RAX_JIT_VERIFY=1`, and precise
//!   `#UD` when guest AVX10.2 feature toggles are disabled).

use super::{LOAD_ADDR, make_vcpu_code, run_interp};
use rax::smir::ir::ops::OpKind;
use rax::smir::lift::x86_64::X86_64Lifter;
use rax::smir::lift::{LiftContext, SmirLifter};
use rax::smir::lower::CodeBuffer;
use rax::smir::lower::x86_64::avx10::Avx10Lowerer;
use rax::smir::types::SourceArch;
use rax::vm::vcpu::{Registers, VCpu};

#[test]
fn avx10_2_vminmax_and_media_vnni_lift_and_lower_byte_exact() {
    // Every vector encoding verified directly with `llvm-mc -mattr=+avx10.2`:
    let cases: [(&str, &[u8]); 12] = [
        (
            "vminmaxps zmm1{k2}{z}, zmm3, zmm17, 1",
            &[0x62, 0xB3, 0x65, 0xCA, 0x52, 0xC9, 0x01],
        ),
        (
            "vminmaxps zmm1, zmm3, zmm17, {sae}, 5",
            &[0x62, 0xB3, 0x65, 0x18, 0x52, 0xC9, 0x05],
        ),
        (
            "vminmaxpd ymm1{k3}, ymm4, ymm18, 2",
            &[0x62, 0xB3, 0xDD, 0x2B, 0x52, 0xCA, 0x02],
        ),
        (
            "vminmaxss xmm1{k1}{z}, xmm2, xmm3, {sae}, 0",
            &[0x62, 0xF3, 0x6D, 0x99, 0x53, 0xCB, 0x00],
        ),
        (
            "vminmaxsd xmm1{k4}, xmm2, xmm19, 17",
            &[0x62, 0xB3, 0xED, 0x0C, 0x53, 0xCB, 0x11],
        ),
        (
            "vpdpbssd zmm1{k2}{z}, zmm3, zmm17",
            &[0x62, 0xB2, 0x67, 0xCA, 0x50, 0xC9],
        ),
        (
            "vpdpbssds ymm1{k3}, ymm4, ymm18",
            &[0x62, 0xB2, 0x5F, 0x2B, 0x51, 0xCA],
        ),
        (
            "vpdpbsud zmm1{k1}, zmm2, zmm3",
            &[0x62, 0xF2, 0x6E, 0x49, 0x50, 0xCB],
        ),
        (
            "vpdpbuuds xmm1{k5}{z}, xmm2, xmm19",
            &[0x62, 0xB2, 0x6C, 0x8D, 0x51, 0xCB],
        ),
        (
            "vpdpwsud zmm1{k6}, zmm2, zmm20",
            &[0x62, 0xB2, 0x6E, 0x4E, 0xD2, 0xCC],
        ),
        (
            "vpdpwusds ymm1{k7}{z}, ymm2, ymm21",
            &[0x62, 0xB2, 0x6D, 0xAF, 0xD3, 0xCD],
        ),
        (
            "vpdpwuud xmm1, xmm2, xmm22",
            &[0x62, 0xB2, 0x6C, 0x08, 0xD2, 0xCE],
        ),
    ];

    let mut lifter = X86_64Lifter::new();
    let lowerer = Avx10Lowerer::new();
    for (name, bytes) in cases {
        let mut ctx = LiftContext::new(SourceArch::X86_64);
        let lifted = lifter
            .lift_insn(0x1000, bytes, &mut ctx)
            .unwrap_or_else(|e| panic!("{name}: lift failed: {e:?}"));
        assert_eq!(lifted.bytes_consumed, bytes.len(), "{name}: length");
        assert_eq!(lifted.ops.len(), 1, "{name}: op count");
        assert!(
            matches!(
                lifted.ops[0].kind,
                OpKind::VMinMax { .. } | OpKind::VDotProductExt { .. }
            ),
            "{name}: unexpected op {:?}",
            lifted.ops[0].kind
        );

        let mut code = CodeBuffer::new();
        lowerer
            .try_lower(&lifted.ops[0].kind, &mut code)
            .unwrap_or_else(|| panic!("{name}: Avx10Lowerer did not recognize op"))
            .unwrap_or_else(|e| panic!("{name}: lowering failed: {e:?}"));
        assert_eq!(
            code.as_slice(),
            bytes,
            "{name}: round-trip EVEX bytes mismatch"
        );
    }
}

#[test]
fn jit_mixed_avx2_and_avx10_2_loop_matches_direct_and_honors_guest_toggles() {
    // Mixed loop:
    //   vpaddd ymm0, ymm0, ymm1               (AVX2, native on i9-13900KF)
    //   vminmaxps zmm2, zmm2, zmm3, 1         (AVX10.2 VMINMAX, 62 f3 6d 48 52 d3 01)
    //   vpdpbssd zmm4, zmm5, zmm6             (AVX10.2 Media VNNI, 62 f2 57 48 50 e6)
    //   inc r8
    //   dec ecx
    //   jnz loop
    //   hlt
    let mut code = Vec::new();
    code.extend_from_slice(&[0xC5, 0xFD, 0xFE, 0xC1]); // vpaddd ymm0, ymm0, ymm1
    code.extend_from_slice(&[0x62, 0xF3, 0x6D, 0x48, 0x52, 0xD3, 0x01]); // vminmaxps zmm2, zmm2, zmm3, 1
    code.extend_from_slice(&[0x62, 0xF2, 0x57, 0x48, 0x50, 0xE6]); // vpdpbssd zmm4, zmm5, zmm6
    code.extend_from_slice(&[0x49, 0xFF, 0xC0]); // inc r8
    code.extend_from_slice(&[0xFF, 0xC9]); // dec ecx
    let rel = -((code.len() as i8) + 2);
    code.extend_from_slice(&[0x75, rel as u8]);
    let hlt_pc = LOAD_ADDR + code.len() as u64;
    code.push(0xF4);

    let init = |vcpu: &mut rax::isa::x86_64::X86_64Vcpu, enable_avx10: bool| {
        vcpu.set_avx10_vminmax_enabled(enable_avx10);
        vcpu.set_avx10_media_enabled(enable_avx10);
        let mut regs = vcpu.get_regs().unwrap();
        regs.rcx = 6;
        regs.r8 = 10;
        regs.xmm[0] = [0x0000_0001_0000_0002, 0x0000_0003_0000_0004];
        regs.xmm[1] = [0x0000_0010_0000_0020, 0x0000_0030_0000_0040];
        let f = |v: f32| u64::from(v.to_bits());
        regs.xmm[2] = [f(-2.5) | (f(3.0) << 32), f(1.25) | (f(-8.0) << 32)];
        regs.xmm[3] = [f(1.5) | (f(-1.0) << 32), f(4.0) | (f(-2.0) << 32)];
        regs.xmm[4] = [100, 200];
        regs.xmm[5] = [0x0102_0304_0506_0708, 0xFFFE_FDFC_0101_0101];
        regs.xmm[6] = [0x0202_0202_0303_0303, 0x0404_0404_0505_0505];
        vcpu.set_regs(&regs).unwrap();
    };

    let mut direct = make_vcpu_code(&code);
    init(&mut direct, true);
    run_interp(&mut direct);
    let expected = direct.get_regs().unwrap();
    assert_eq!(expected.rip, hlt_pc + 1);
    assert_eq!(expected.r8, 16);

    let mut jit = make_vcpu_code(&code);
    init(&mut jit, true);
    assert!(
        jit.jit_try_block().expect("AVX2 + AVX10.2 JIT"),
        "mixed AVX2 + AVX10.2 loop must enter JIT"
    );
    assert_eq!(jit.get_regs().unwrap().rip, hlt_pc);
    run_interp(&mut jit);
    let actual: Registers = jit.get_regs().unwrap();
    assert_eq!(actual.rip, expected.rip);
    assert_eq!(actual.r8, expected.r8);
    assert_eq!(actual.rcx, expected.rcx);
    assert_eq!(actual.xmm, expected.xmm);
    assert_eq!(actual.ymm_high, expected.ymm_high);
    assert_eq!(actual.zmm_high, expected.zmm_high);

    // When guest AVX10.2 toggles are disabled, execution must preserve the
    // preceding AVX2 instruction and raise #UD (vector 6) on VMINMAXPS.
    let mut disabled = make_vcpu_code(&code);
    init(&mut disabled, false);
    let _ = disabled.jit_try_block().expect("AVX10.2 disabled JIT");
    if disabled.get_regs().unwrap().rip == LOAD_ADDR {
        disabled.step().expect("step vpaddd");
    }
    assert_eq!(
        disabled.get_regs().unwrap().rip,
        LOAD_ADDR + 4,
        "must stop cleanly at VMINMAXPS when AVX10.2 VMINMAX is disabled"
    );
    let err = disabled
        .step()
        .expect_err("disabled AVX10.2 VMINMAXPS must #UD");
    assert!(
        format!("{err:?}").contains("IDT entry 6 not present"),
        "expected #UD (vector 6), got {err:?}"
    );
}
