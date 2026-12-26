//! End-to-end differential tests for Track C4 legacy SSE memory-source vector
//! fusion (`SHA-NI`, `PCLMULQDQ`, `PCMP*STR*`) under both `SseXmm16` and mixed
//! `AvxYmm16` bridges, with `set_jit_strict_host(true)` and full upper YMM/ZMM
//! preservation & alignment-fault precision verification.

use super::{LOAD_ADDR, make_vcpu_mem, run_interp};
use rax::vm::vcpu::{Registers, VCpu};
use vm_memory::{Bytes, GuestAddress};

const MEM_ADDR: u64 = 0x20_0000;

fn seed_vector_regs(regs: &mut Registers) {
    for i in 0..16 {
        let base = 0x0102_0304_0506_0708u64.wrapping_add((i as u64) * 0x1111_0001_0001_0001);
        regs.xmm[i] = [base, base ^ 0xFF00_AA55_55AA_00FF];
        regs.ymm_high[i] = [base.wrapping_add(0x200), base.wrapping_add(0x300)];
        regs.zmm_high[i] = [
            base.wrapping_add(0x400),
            base.wrapping_add(0x500),
            base.wrapping_add(0x600),
            base.wrapping_add(0x700),
        ];
    }
}

fn assert_state_equal(jit: &Registers, direct: &Registers, label: &str) {
    assert_eq!(jit.rip, direct.rip, "{label}: rip");
    assert_eq!(jit.rax, direct.rax, "{label}: rax");
    assert_eq!(jit.rcx, direct.rcx, "{label}: rcx");
    assert_eq!(jit.rdx, direct.rdx, "{label}: rdx");
    assert_eq!(jit.rsi, direct.rsi, "{label}: rsi");
    assert_eq!(jit.r8, direct.r8, "{label}: r8");
    assert_eq!(jit.rflags, direct.rflags, "{label}: rflags");
    assert_eq!(jit.xmm, direct.xmm, "{label}: xmm");
    assert_eq!(jit.ymm_high, direct.ymm_high, "{label}: ymm_high");
    assert_eq!(jit.zmm_high, direct.zmm_high, "{label}: zmm_high");
}

#[test]
fn jit_legacy_sha_memory_sources_match_direct_under_sse_and_avx_bridges() {
    if !std::is_x86_feature_detected!("sha") {
        return;
    }

    let cases: [(&str, &[u8]); 8] = [
        ("sha1nexte xmm1, [rsi]", &[0x0F, 0x38, 0xC8, 0x0E]),
        ("sha1msg1 xmm2, [rsi]", &[0x0F, 0x38, 0xC9, 0x16]),
        ("sha1msg2 xmm9, [rsi]", &[0x44, 0x0F, 0x38, 0xCA, 0x0E]),
        ("sha256rnds2 xmm0, [rsi], xmm0", &[0x0F, 0x38, 0xCB, 0x06]),
        ("sha256rnds2 xmm3, [rsi], xmm0", &[0x0F, 0x38, 0xCB, 0x1E]),
        ("sha256msg1 xmm4, [rsi]", &[0x0F, 0x38, 0xCC, 0x26]),
        ("sha256msg2 xmm11, [rsi]", &[0x44, 0x0F, 0x38, 0xCD, 0x1E]),
        ("sha1rnds4 xmm5, [rsi], 2", &[0x0F, 0x3A, 0xCC, 0x2E, 0x02]),
    ];

    for (bridge_name, vex_prefix) in [
        ("SseXmm16", &[][..]),
        // Mix in `vpaddd ymm15, ymm15, ymm14` to force AvxYmm16 bridge too!
        ("AvxYmm16", &[0xC4, 0x41, 0x05, 0xFE, 0xFE][..]),
    ] {
        for (name, insn) in cases {
            let label = format!("{bridge_name} / {name}");
            let mut code = vec![0x49, 0xFF, 0xC0]; // inc r8
            code.extend_from_slice(vex_prefix);
            code.extend_from_slice(insn);
            let hlt_pc = LOAD_ADDR + code.len() as u64;
            code.push(0xF4);

            let init = |vcpu: &mut rax::isa::x86_64::X86_64Vcpu,
                        mem: &vm_memory::GuestMemoryMmap| {
                mem.write_slice(
                    &[
                        0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE, 0xEF, 0xCD, 0xAB, 0x89,
                        0x67, 0x45, 0x23, 0x01,
                    ],
                    GuestAddress(MEM_ADDR),
                )
                .unwrap();
                let mut regs = vcpu.get_regs().unwrap();
                regs.rsi = MEM_ADDR;
                regs.r8 = 1;
                seed_vector_regs(&mut regs);
                vcpu.set_regs(&regs).unwrap();
            };

            let (mut direct, dmem) = make_vcpu_mem(&code);
            init(&mut direct, &dmem);
            run_interp(&mut direct);
            let expected = direct.get_regs().unwrap();

            let (mut jit, jmem) = make_vcpu_mem(&code);
            jit.set_jit_strict_host(true);
            init(&mut jit, &jmem);
            assert!(
                jit.jit_try_block().expect(&label),
                "{label}: must enter strict-host native JIT"
            );
            assert_eq!(jit.get_regs().unwrap().rip, hlt_pc, "{label}: HLT frontier");
            run_interp(&mut jit);
            assert_state_equal(&jit.get_regs().unwrap(), &expected, &label);
        }
    }

    // Misaligned memory source (`MEM_ADDR + 8`) must raise #GP(0) before read.
    let mut mis_code = vec![0x49, 0xFF, 0xC0]; // inc r8
    let sha_pc = LOAD_ADDR + mis_code.len() as u64;
    mis_code.extend_from_slice(&[0x0F, 0x38, 0xC8, 0x0E]); // sha1nexte xmm1, [rsi]
    mis_code.push(0xF4);
    let (mut jit_mis, _) = make_vcpu_mem(&mis_code);
    jit_mis.set_jit_strict_host(true);
    let mut regs = jit_mis.get_regs().unwrap();
    regs.rsi = MEM_ADDR + 8;
    seed_vector_regs(&mut regs);
    jit_mis.set_regs(&regs).unwrap();
    assert!(jit_mis.jit_try_block().expect("misaligned SHA-NI"));
    assert_eq!(jit_mis.get_regs().unwrap().rip, sha_pc);
    let err = jit_mis
        .step_with_faults()
        .expect_err("misaligned SHA-NI must #GP(0)");
    assert!(
        format!("{err:?}").contains("IDT entry 13 not present"),
        "expected #GP(0), got {err:?}"
    );
}

#[test]
fn jit_legacy_pclmulqdq_memory_sources_match_direct_and_enforce_alignment() {
    if !std::is_x86_feature_detected!("pclmulqdq") {
        return;
    }

    let cases: [(&str, &[u8]); 4] = [
        (
            "pclmulqdq xmm1, [rsi], 0x00",
            &[0x66, 0x0F, 0x3A, 0x44, 0x0E, 0x00],
        ),
        (
            "pclmulqdq xmm1, [rsi], 0x01",
            &[0x66, 0x0F, 0x3A, 0x44, 0x0E, 0x01],
        ),
        (
            "pclmulqdq xmm12, [rsi], 0x10",
            &[0x66, 0x44, 0x0F, 0x3A, 0x44, 0x26, 0x10],
        ),
        (
            "pclmulqdq xmm12, [rsi], 0x11",
            &[0x66, 0x44, 0x0F, 0x3A, 0x44, 0x26, 0x11],
        ),
    ];

    for (bridge_name, vex_prefix) in [
        ("SseXmm16", &[][..]),
        ("AvxYmm16", &[0xC4, 0x41, 0x05, 0xFE, 0xFE][..]),
    ] {
        for (name, insn) in cases {
            let label = format!("{bridge_name} / {name}");
            let mut code = vec![0x49, 0xFF, 0xC0];
            code.extend_from_slice(vex_prefix);
            code.extend_from_slice(insn);
            let hlt_pc = LOAD_ADDR + code.len() as u64;
            code.push(0xF4);

            let init = |vcpu: &mut rax::isa::x86_64::X86_64Vcpu,
                        mem: &vm_memory::GuestMemoryMmap| {
                mem.write_slice(
                    &[
                        0xD5, 0xAA, 0x55, 0x33, 0xCC, 0x0F, 0xF0, 0x81, 0x7E, 0x42, 0x99, 0x18,
                        0x63, 0xE7, 0x11, 0xA9,
                    ],
                    GuestAddress(MEM_ADDR),
                )
                .unwrap();
                let mut regs = vcpu.get_regs().unwrap();
                regs.rsi = MEM_ADDR;
                seed_vector_regs(&mut regs);
                vcpu.set_regs(&regs).unwrap();
            };

            let (mut direct, dmem) = make_vcpu_mem(&code);
            init(&mut direct, &dmem);
            run_interp(&mut direct);
            let expected = direct.get_regs().unwrap();

            let (mut jit, jmem) = make_vcpu_mem(&code);
            jit.set_jit_strict_host(true);
            init(&mut jit, &jmem);
            assert!(
                jit.jit_try_block().expect(&label),
                "{label}: must enter strict-host native JIT"
            );
            assert_eq!(jit.get_regs().unwrap().rip, hlt_pc, "{label}: HLT frontier");
            run_interp(&mut jit);
            assert_state_equal(&jit.get_regs().unwrap(), &expected, &label);
        }
    }

    // Misaligned memory source (`MEM_ADDR + 4`) must raise #GP(0).
    let mut mis_code = vec![0x49, 0xFF, 0xC0];
    let pc = LOAD_ADDR + mis_code.len() as u64;
    mis_code.extend_from_slice(&[0x66, 0x0F, 0x3A, 0x44, 0x0E, 0x00]);
    mis_code.push(0xF4);
    let (mut jit_mis, _) = make_vcpu_mem(&mis_code);
    jit_mis.set_jit_strict_host(true);
    let mut regs = jit_mis.get_regs().unwrap();
    regs.rsi = MEM_ADDR + 4;
    seed_vector_regs(&mut regs);
    jit_mis.set_regs(&regs).unwrap();
    assert!(jit_mis.jit_try_block().expect("misaligned PCLMULQDQ"));
    assert_eq!(jit_mis.get_regs().unwrap().rip, pc);
    let err = jit_mis
        .step_with_faults()
        .expect_err("misaligned PCLMULQDQ must #GP(0)");
    assert!(
        format!("{err:?}").contains("IDT entry 13 not present"),
        "expected #GP(0), got {err:?}"
    );
}

#[test]
fn jit_legacy_pcmpstr_memory_sources_match_direct_under_sse_and_avx_bridges() {
    if !std::is_x86_feature_detected!("sse4.2") {
        return;
    }

    let cases: [(&str, &[u8]); 5] = [
        (
            "pcmpestrm xmm2, [rsi], 0x08",
            &[0x66, 0x0F, 0x3A, 0x60, 0x16, 0x08],
        ),
        (
            "pcmpestrm REX.W xmm2, [rsi], 0x08",
            &[0x66, 0x48, 0x0F, 0x3A, 0x60, 0x16, 0x08],
        ),
        (
            "pcmpestri xmm3, [rsi], 0x08",
            &[0x66, 0x0F, 0x3A, 0x61, 0x1E, 0x08],
        ),
        (
            "pcmpistrm xmm4, [rsi], 0x08",
            &[0x66, 0x0F, 0x3A, 0x62, 0x26, 0x08],
        ),
        (
            "pcmpistri xmm10, [rsi], 0x08",
            &[0x66, 0x44, 0x0F, 0x3A, 0x63, 0x16, 0x08],
        ),
    ];

    for (bridge_name, vex_prefix) in [
        ("SseXmm16", &[][..]),
        ("AvxYmm16", &[0xC4, 0x41, 0x05, 0xFE, 0xFE][..]),
    ] {
        for (name, insn) in cases {
            let label = format!("{bridge_name} / {name}");
            let mut code = vec![0x49, 0xFF, 0xC0];
            code.extend_from_slice(vex_prefix);
            code.extend_from_slice(insn);
            let hlt_pc = LOAD_ADDR + code.len() as u64;
            code.push(0xF4);

            let init = |vcpu: &mut rax::isa::x86_64::X86_64Vcpu,
                        mem: &vm_memory::GuestMemoryMmap| {
                // Deliberately unaligned address (MEM_ADDR + 3) since SSE4.2 PCMP*STR*
                // allows unaligned m128 operands!
                mem.write_slice(b"hello_world_test", GuestAddress(MEM_ADDR + 3))
                    .unwrap();
                let mut regs = vcpu.get_regs().unwrap();
                regs.rax = 0x0000_0001_0000_0008; // tests 32-bit vs REX.W 64-bit length!
                regs.rdx = 0x0000_0000_0000_000C;
                regs.rcx = 0xAAAA_BBBB_CCCC_DDDD;
                regs.rsi = MEM_ADDR + 3;
                seed_vector_regs(&mut regs);
                // Put matching ASCII prefix in xmm2, xmm3, xmm4, xmm10
                let pat = u64::from_le_bytes(*b"hello_wo");
                let pat2 = u64::from_le_bytes(*b"rld\0\0\0\0\0");
                regs.xmm[2] = [pat, pat2];
                regs.xmm[3] = [pat, pat2];
                regs.xmm[4] = [pat, pat2];
                regs.xmm[10] = [pat, pat2];
                vcpu.set_regs(&regs).unwrap();
            };

            let (mut direct, dmem) = make_vcpu_mem(&code);
            init(&mut direct, &dmem);
            run_interp(&mut direct);
            let expected = direct.get_regs().unwrap();

            let (mut jit, jmem) = make_vcpu_mem(&code);
            jit.set_jit_strict_host(true);
            init(&mut jit, &jmem);
            assert!(
                jit.jit_try_block().expect(&label),
                "{label}: must enter strict-host native JIT"
            );
            assert_eq!(jit.get_regs().unwrap().rip, hlt_pc, "{label}: HLT frontier");
            run_interp(&mut jit);
            assert_state_equal(&jit.get_regs().unwrap(), &expected, &label);
        }
    }
}
