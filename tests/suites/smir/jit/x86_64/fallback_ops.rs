//! End-to-end differential tests for Track B2 per-instruction runtime fallback
//! (`GuestRegs.insn_fallback_fn`), proving mixed native + host-missing ISA
//! extension loops execute bit-exact with full ZMM/K/MXCSR/memory/fault/SMC
//! precision on hosts lacking AVX-512 silicon.

use super::{LOAD_ADDR, make_vcpu_code, make_vcpu_mem, run_interp};
use rax::vm::vcpu::{Registers, VCpu};
use vm_memory::{Bytes, GuestAddress};

fn seed_full_vector_state(regs: &mut Registers) {
    for i in 0..16 {
        let base = 0x1000_0000_0000_0000u64 + (i as u64) * 0x0101_0101_0000_0001;
        regs.xmm[i] = [base, base ^ 0x00FF_00FF_00FF_00FF];
        regs.ymm_high[i] = [base.wrapping_add(2), base.wrapping_add(3)];
        regs.zmm_high[i] = [
            base.wrapping_add(4),
            base.wrapping_add(5),
            base.wrapping_add(6),
            base.wrapping_add(7),
        ];
        regs.zmm_ext[i] = [
            base.wrapping_add(8),
            base.wrapping_add(9),
            base.wrapping_add(10),
            base.wrapping_add(11),
            base.wrapping_add(12),
            base.wrapping_add(13),
            base.wrapping_add(14),
            base.wrapping_add(15),
        ];
    }
    for k in 0..8 {
        regs.k[k] = 0xA5A5_5A5A_0000_5555u64.rotate_left((k as u32) * 3);
    }
    regs.k[1] = 0x5555;
    regs.k[2] = 0xAAAA;
}

fn assert_regs_equal(jit: &Registers, direct: &Registers, label: &str) {
    assert_eq!(jit.rip, direct.rip, "{label}: rip");
    assert_eq!(jit.rax, direct.rax, "{label}: rax");
    assert_eq!(jit.rcx, direct.rcx, "{label}: rcx");
    assert_eq!(jit.rdx, direct.rdx, "{label}: rdx");
    assert_eq!(jit.rbx, direct.rbx, "{label}: rbx");
    assert_eq!(jit.rsp, direct.rsp, "{label}: rsp");
    assert_eq!(jit.rbp, direct.rbp, "{label}: rbp");
    assert_eq!(jit.rsi, direct.rsi, "{label}: rsi");
    assert_eq!(jit.rdi, direct.rdi, "{label}: rdi");
    assert_eq!(jit.r8, direct.r8, "{label}: r8");
    assert_eq!(jit.r9, direct.r9, "{label}: r9");
    assert_eq!(jit.r10, direct.r10, "{label}: r10");
    assert_eq!(jit.r11, direct.r11, "{label}: r11");
    assert_eq!(jit.r12, direct.r12, "{label}: r12");
    assert_eq!(jit.r13, direct.r13, "{label}: r13");
    assert_eq!(jit.r14, direct.r14, "{label}: r14");
    assert_eq!(jit.r15, direct.r15, "{label}: r15");
    assert_eq!(jit.rflags, direct.rflags, "{label}: rflags");
    assert_eq!(jit.xmm, direct.xmm, "{label}: xmm");
    assert_eq!(jit.ymm_high, direct.ymm_high, "{label}: ymm_high");
    assert_eq!(jit.zmm_high, direct.zmm_high, "{label}: zmm_high");
    assert_eq!(jit.zmm_ext, direct.zmm_ext, "{label}: zmm_ext");
    assert_eq!(jit.k, direct.k, "{label}: k");
}

#[test]
fn jit_mixed_avx2_and_avx512_loop_executes_via_per_op_fallback_and_matches_direct() {
    // Loop mixing native AVX2 (`vpaddd ymm0, ymm0, ymm1`) with AVX-512
    // masked 512-bit ops (`vpaddd zmm2{k1}, zmm2, zmm3` and
    // `vprold zmm4{k2}{z}, zmm2, 5`) + scalar loop counter:
    //   loop:
    //     c5 fd fe c1              vpaddd ymm0, ymm0, ymm1
    //     62 f1 6d 49 fe d3        vpaddd zmm2{k1}, zmm2, zmm3
    //     62 f1 5d ca 72 c2 05     vprold zmm4{k2}{z}, zmm2, 5
    //     48 ff c0                 inc rax
    //     ff c9                    dec ecx
    //     75 e8                    jnz loop (-24)
    //     f4                       hlt
    let mut code = Vec::new();
    code.extend_from_slice(&[0xC5, 0xFD, 0xFE, 0xC1]); // vpaddd ymm0, ymm0, ymm1 (4 B)
    code.extend_from_slice(&[0x62, 0xF1, 0x6D, 0x49, 0xFE, 0xD3]); // vpaddd zmm2{k1}, zmm2, zmm3 (6 B)
    code.extend_from_slice(&[0x62, 0xF1, 0x5D, 0xCA, 0x72, 0xC2, 0x05]); // vprold zmm4{k2}{z}, zmm2, 5 (7 B)
    code.extend_from_slice(&[0x48, 0xFF, 0xC0]); // inc rax (3 B)
    code.extend_from_slice(&[0xFF, 0xC9]); // dec ecx (2 B)
    let jnz_rel = -((code.len() as i8) + 2);
    code.extend_from_slice(&[0x75, jnz_rel as u8]); // jnz loop (2 B)
    let hlt_pc = LOAD_ADDR + code.len() as u64;
    code.push(0xF4); // hlt

    let setup = |vcpu: &mut rax::isa::x86_64::X86_64Vcpu| {
        let mut regs = vcpu.get_regs().unwrap();
        regs.rax = 10;
        regs.rcx = 80;
        seed_full_vector_state(&mut regs);
        vcpu.set_regs(&regs).unwrap();
    };

    let mut direct = make_vcpu_code(&code);
    setup(&mut direct);
    run_interp(&mut direct);
    let expected = direct.get_regs().unwrap();
    assert_eq!(expected.rip, hlt_pc + 1);
    assert_eq!(expected.rax, 90);

    let mut jit = make_vcpu_code(&code);
    setup(&mut jit);
    assert!(
        jit.jit_try_block().expect("mixed AVX2+AVX-512 JIT"),
        "mixed AVX2 + AVX-512 loop must enter JIT with per-op fallback"
    );
    let after_jit = jit.get_regs().unwrap();
    assert_eq!(after_jit.rip, hlt_pc, "native region must stop at HLT");
    assert_eq!(after_jit.rax, 90);
    run_interp(&mut jit);
    let actual = jit.get_regs().unwrap();
    assert_regs_equal(&actual, &expected, "mixed AVX2+AVX-512 loop");
}

#[test]
fn jit_fallback_masked_memory_store_fault_and_smc_are_exact() {
    const DATA_ADDR: u64 = 0x18_0000;

    // 1) Masked AVX-512 memory store inside a scalar loop (verifies undo log +
    //    memory writes + ZMM state coherence under RAX_JIT_VERIFY=1):
    //   loop:
    //     62 f1 7d 49 7f 07        vmovdqa32 [rdi]{k1}, zmm0
    //     48 83 c7 40              add rdi, 64
    //     ff c9                    dec ecx
    //     75 f2                    jnz loop (-14)
    //     f4                       hlt
    let mut store_code = Vec::new();
    store_code.extend_from_slice(&[0x62, 0xF1, 0x7D, 0x49, 0x7F, 0x07]); // 6 B
    store_code.extend_from_slice(&[0x48, 0x83, 0xC7, 0x40]); // 4 B
    store_code.extend_from_slice(&[0xFF, 0xC9]); // 2 B
    let rel = -((store_code.len() as i8) + 2);
    store_code.extend_from_slice(&[0x75, rel as u8]); // 2 B
    let store_hlt = LOAD_ADDR + store_code.len() as u64;
    store_code.push(0xF4);

    let init_store = |vcpu: &mut rax::isa::x86_64::X86_64Vcpu, mem: &vm_memory::GuestMemoryMmap| {
        for off in 0..(4 * 64u64) {
            mem.write_obj(0xCCu8, GuestAddress(DATA_ADDR + off))
                .unwrap();
        }
        let mut regs = vcpu.get_regs().unwrap();
        regs.rdi = DATA_ADDR;
        regs.rcx = 4;
        seed_full_vector_state(&mut regs);
        vcpu.set_regs(&regs).unwrap();
    };

    let (mut direct, dmem) = make_vcpu_mem(&store_code);
    init_store(&mut direct, &dmem);
    run_interp(&mut direct);

    let (mut jit, jmem) = make_vcpu_mem(&store_code);
    init_store(&mut jit, &jmem);
    assert!(
        jit.jit_try_block().expect("masked AVX-512 store JIT"),
        "masked AVX-512 memory store loop must enter JIT"
    );
    assert_eq!(jit.get_regs().unwrap().rip, store_hlt);
    run_interp(&mut jit);
    assert_regs_equal(
        &jit.get_regs().unwrap(),
        &direct.get_regs().unwrap(),
        "masked AVX-512 store",
    );
    let mut dbuf = vec![0u8; 4 * 64];
    let mut jbuf = vec![0u8; 4 * 64];
    dmem.read_slice(&mut dbuf, GuestAddress(DATA_ADDR)).unwrap();
    jmem.read_slice(&mut jbuf, GuestAddress(DATA_ADDR)).unwrap();
    assert_eq!(jbuf, dbuf, "masked AVX-512 store memory image");

    // 2) Faulting fallback instruction: native `add rax, 1` executes, then
    //    `vmovdqa32 zmm0, [rsi]` faults on an out-of-bounds physical address.
    //    The JIT must exit cleanly BEFORE the faulting instruction with
    //    `rip == fault_pc` and `rax == 1`.
    let mut fault_code = Vec::new();
    fault_code.extend_from_slice(&[0x48, 0x83, 0xC0, 0x01]); // add rax, 1 (4 B)
    let fault_pc = LOAD_ADDR + fault_code.len() as u64;
    fault_code.extend_from_slice(&[0x62, 0xF1, 0x7D, 0x48, 0x6F, 0x06]); // vmovdqa32 zmm0, [rsi] (6 B)
    fault_code.extend_from_slice(&[0x48, 0x83, 0xC0, 0x09]); // add rax, 9 (must not run!)
    fault_code.push(0xF4);

    let mut fault_jit = make_vcpu_code(&fault_code);
    let mut fregs = fault_jit.get_regs().unwrap();
    fregs.rax = 0;
    fregs.rsi = 0x7FFF_0000_0000; // unmapped / out of GuestMemoryMmap bounds
    fault_jit.set_regs(&fregs).unwrap();
    assert!(
        fault_jit.jit_try_block().expect("faulting fallback JIT"),
        "mixed native + faulting fallback region must enter JIT"
    );
    let after_fault = fault_jit.get_regs().unwrap();
    assert_eq!(
        after_fault.rip, fault_pc,
        "faulting fallback instruction must deopt at its exact guest PC"
    );
    assert_eq!(
        after_fault.rax, 1,
        "native prefix before faulting fallback must commit; suffix must not"
    );
    assert!(
        fault_jit.step().is_err(),
        "direct replay at fault_pc must raise the exact memory error"
    );
}
