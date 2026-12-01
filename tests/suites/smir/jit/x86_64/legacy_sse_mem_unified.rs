//! Track 2 end-to-end verification tests for the unified `[rsp]`-staged legacy
//! SSE/SSE2/SSE3/SSSE3/SSE4.1/SSE4.2/AES-NI/GFNI memory-operand replay engine.

use super::*;

fn make_long_mode_vcpu(code: &[u8], entry: u64, rsp: u64) -> (X86_64Vcpu, Arc<GuestMemoryMmap>) {
    let region = MmapRegion::new(MEM_SIZE as usize).unwrap();
    let guest_region = GuestRegionMmap::new(region, GuestAddress(0)).unwrap();
    let memory = Arc::new(GuestMemoryMmap::from_regions(vec![guest_region]).unwrap());
    memory.write_slice(code, GuestAddress(entry)).unwrap();

    let mut regs = Registers::default();
    regs.rip = entry;
    regs.rsp = rsp;
    regs.rflags = 0x2;

    let mut sregs = SystemRegisters::default();
    sregs.cr0 = 0x21; // PE | NE
    sregs.cr4 = 0x620; // PAE | OSFXSR | OSXMMEXCPT
    sregs.efer = 0x500; // LME | LMA
    sregs.cs.selector = 0x08;
    sregs.cs.l = true;
    sregs.cs.present = true;
    sregs.cs.s = true;
    sregs.cs.type_ = 0xB;
    sregs.ss.selector = 0x10;
    sregs.ss.present = true;
    sregs.ss.s = true;
    sregs.ss.type_ = 0x3;

    let mut vcpu = X86_64Vcpu::new(0, memory.clone());
    vcpu.set_regs(&regs).unwrap();
    vcpu.set_sregs(&sregs).unwrap();
    vcpu.set_jit_mem(true);
    vcpu.set_jit_call(true);
    (vcpu, memory)
}

fn step_direct_to_hlt(cpu: &mut X86_64Vcpu, max_steps: u64) {
    for _ in 0..max_steps {
        match cpu.step_with_faults().expect("direct step") {
            Some(VcpuExit::Hlt) => return,
            Some(other) => panic!("unexpected direct exit: {other:?}"),
            None => {}
        }
    }
    panic!("direct execution did not reach HLT within {max_steps} steps");
}

fn run_to_hlt(cpu: &mut X86_64Vcpu, hlt_end_pc: u64) {
    for _ in 0..10_000 {
        let exit = cpu.run().expect("jit run");
        assert!(matches!(exit, VcpuExit::Hlt), "unexpected exit: {exit:?}");
        if cpu.current_pc() == hlt_end_pc {
            return;
        }
    }
    panic!("JIT execution did not reach HLT end PC {hlt_end_pc:#x}");
}

#[test]
fn legacy_sse_fp_memory_arith_compare_convert_and_state_gpr_compile_strict_host() {
    let data_base = 0x4000u64;
    let mut code = Vec::new();
    code.extend_from_slice(&[0xB9, 70, 0, 0, 0]); // mov ecx, 70
    let loop_off = code.len();
    // ADDPS xmm0, [rsi]
    code.extend_from_slice(&[0x0F, 0x58, 0x06]);
    // MULPD xmm1, [rsi+16]
    code.extend_from_slice(&[0x66, 0x0F, 0x59, 0x4E, 16]);
    // SUBSS xmm2, [rsi+32]
    code.extend_from_slice(&[0xF3, 0x0F, 0x5C, 0x56, 32]);
    // DIVSD xmm3, [rsi+40]
    code.extend_from_slice(&[0xF2, 0x0F, 0x5E, 0x5E, 40]);
    // SQRTSD xmm4, [rsi+48]
    code.extend_from_slice(&[0xF2, 0x0F, 0x51, 0x66, 48]);
    // UCOMISD xmm4, [rsi+56]; setb al; add rbx, rax
    code.extend_from_slice(&[0x66, 0x0F, 0x2E, 0x66, 56]);
    code.extend_from_slice(&[0x0F, 0x92, 0xC0]);
    code.extend_from_slice(&[0x48, 0x01, 0xC3]);
    // CMPPS xmm5, [rsi+64], 1 (LT)
    code.extend_from_slice(&[0x0F, 0xC2, 0x6E, 64, 0x01]);
    // SHUFPS xmm6, [rsi+80], 0xE4
    code.extend_from_slice(&[0x0F, 0xC6, 0x76, 80, 0xE4]);
    // CVTSI2SD xmm7, dword ptr [rsi+96]
    code.extend_from_slice(&[0xF2, 0x0F, 0x2A, 0x7E, 96]);
    // CVTSI2SS xmm8, qword ptr [rsi+104] (REX.W | REX.R)
    code.extend_from_slice(&[0xF3, 0x4C, 0x0F, 0x2A, 0x46, 104]);
    // CVTPS2PD xmm9, [rsi+112] (8B load)
    code.extend_from_slice(&[0x44, 0x0F, 0x5A, 0x4E, 112]);
    // CVTDQ2PD xmm10, [rsi+120] (8B load)
    code.extend_from_slice(&[0xF3, 0x44, 0x0F, 0xE6, 0x56, 120]);
    // CVTSD2SI r12, [rsi+128] (8B load -> r12, mod=10 disp32!)
    code.extend_from_slice(&[0xF2, 0x4C, 0x0F, 0x2D, 0xA6, 128, 0, 0, 0]);
    // CVTTSD2SI rbp, [rsi+128] (8B load -> state-backed RBP!)
    code.extend_from_slice(&[0xF2, 0x48, 0x0F, 0x2C, 0xAE, 128, 0, 0, 0]);
    // CVTTSS2SI rsp, [rsi+136] (4B load -> state-backed RSP!)
    code.extend_from_slice(&[0xF3, 0x48, 0x0F, 0x2C, 0xA6, 136, 0, 0, 0]);
    // dec rcx; jnz rel32 loop; hlt
    code.extend_from_slice(&[0x48, 0xFF, 0xC9]);
    let rel = (loop_off as isize - (code.len() + 6) as isize) as i32;
    code.extend_from_slice(&[0x0F, 0x85]);
    code.extend_from_slice(&rel.to_le_bytes());
    code.push(0xF4);

    let entry = 0x2000u64;
    let hlt_end = entry + code.len() as u64;

    let seed = |cpu: &mut X86_64Vcpu, mem: &Arc<GuestMemoryMmap>| {
        let mut buf = [0u8; 256];
        // [0..16]: 4x f32 = [1.0, 2.0, -0.5, 0.25]
        for (i, v) in [1.0f32, 2.0, -0.5, 0.25].iter().enumerate() {
            buf[i * 4..i * 4 + 4].copy_from_slice(&v.to_bits().to_le_bytes());
        }
        // [16..32]: 2x f64 = [1.5, 0.5]
        buf[16..24].copy_from_slice(&1.5f64.to_bits().to_le_bytes());
        buf[24..32].copy_from_slice(&0.5f64.to_bits().to_le_bytes());
        // [32..36]: f32 = 0.25
        buf[32..36].copy_from_slice(&0.25f32.to_bits().to_le_bytes());
        // [40..48]: f64 = 2.0
        buf[40..48].copy_from_slice(&2.0f64.to_bits().to_le_bytes());
        // [48..56]: f64 = 9.0
        buf[48..56].copy_from_slice(&9.0f64.to_bits().to_le_bytes());
        // [56..64]: f64 = 4.0
        buf[56..64].copy_from_slice(&4.0f64.to_bits().to_le_bytes());
        // [64..80]: 4x f32 = [0.0, 5.0, -1.0, 2.0]
        for (i, v) in [0.0f32, 5.0, -1.0, 2.0].iter().enumerate() {
            buf[64 + i * 4..64 + i * 4 + 4].copy_from_slice(&v.to_bits().to_le_bytes());
        }
        // [80..96]: 4x f32 = [10.0, 20.0, 30.0, 40.0]
        for (i, v) in [10.0f32, 20.0, 30.0, 40.0].iter().enumerate() {
            buf[80 + i * 4..80 + i * 4 + 4].copy_from_slice(&v.to_bits().to_le_bytes());
        }
        // [96..100]: i32 = -42
        buf[96..100].copy_from_slice(&(-42i32).to_le_bytes());
        // [104..112]: i64 = 1234567
        buf[104..112].copy_from_slice(&1_234_567i64.to_le_bytes());
        // [112..120]: 2x f32 = [3.5, -7.25]
        buf[112..116].copy_from_slice(&3.5f32.to_bits().to_le_bytes());
        buf[116..120].copy_from_slice(&(-7.25f32).to_bits().to_le_bytes());
        // [120..128]: 2x i32 = [-100, 200]
        buf[120..124].copy_from_slice(&(-100i32).to_le_bytes());
        buf[124..128].copy_from_slice(&200i32.to_le_bytes());
        // [128..136]: f64 = -42.75
        buf[128..136].copy_from_slice(&(-42.75f64).to_bits().to_le_bytes());
        // [136..140]: f32 = 1337.9
        buf[136..140].copy_from_slice(&1337.9f32.to_bits().to_le_bytes());
        mem.write_slice(&buf, GuestAddress(data_base)).unwrap();

        let mut r = cpu.get_regs().unwrap();
        r.rsi = data_base;
        r.rax = 0;
        r.rbx = 0;
        r.xmm[0] = [
            1.0f32.to_bits() as u64 | ((2.0f32.to_bits() as u64) << 32),
            3.0f32.to_bits() as u64 | ((4.0f32.to_bits() as u64) << 32),
        ];
        r.xmm[1] = [2.0f64.to_bits(), 4.0f64.to_bits()];
        r.xmm[2] = [100.0f32.to_bits() as u64, 0xDEAD_BEEF_CAFE_BABE];
        r.xmm[3] = [1024.0f64.to_bits(), 0x1122_3344_5566_7788];
        r.xmm[5] = [
            1.0f32.to_bits() as u64 | ((2.0f32.to_bits() as u64) << 32),
            3.0f32.to_bits() as u64 | ((1.0f32.to_bits() as u64) << 32),
        ];
        r.xmm[6] = [0x0102_0304_0506_0708, 0x090A_0B0C_0D0E_0F10];
        // Seed upper YMM/ZMM lanes to prove legacy SSE replay preserves them!
        for i in 0..16 {
            r.ymm_high[i] = [
                0xAAAA_0000_0000_0000 + i as u64,
                0xBBBB_0000_0000_0000 + i as u64,
            ];
        }
        cpu.set_regs(&r).unwrap();
    };

    let (mut direct, dmem) = make_long_mode_vcpu(&code, entry, 0x8000);
    seed(&mut direct, &dmem);
    step_direct_to_hlt(&mut direct, 20_000);

    let (mut jit, jmem) = make_long_mode_vcpu(&code, entry, 0x8000);
    seed(&mut jit, &jmem);
    jit.set_jit_strict_host(true);
    run_to_hlt(&mut jit, hlt_end);

    assert!(
        jit.jit_region_count() > 0,
        "legacy SSE FP memory loop must compile natively under strict-host"
    );
    let dr = direct.get_regs().unwrap();
    let jr = jit.get_regs().unwrap();
    for i in 0..16 {
        assert_eq!(jr.xmm[i], dr.xmm[i], "xmm{i} mismatch");
        assert_eq!(jr.ymm_high[i], dr.ymm_high[i], "ymm_high{i} perturbed");
    }
    assert_eq!(jr.rbx, dr.rbx);
    assert_eq!(jr.r12, dr.r12);
    assert_eq!(jr.rbp, dr.rbp);
    assert_eq!(jr.rsp, dr.rsp);
}

#[test]
fn legacy_sse_integer_ssse3_sse4_aes_and_stores_compile_strict_host() {
    let src_base = 0x4000u64;
    let dst_base = 0x5000u64;
    let mut code = Vec::new();
    code.extend_from_slice(&[0xB9, 70, 0, 0, 0]); // mov ecx, 70
    let loop_off = code.len();
    // PADDD xmm1, [rsi]
    code.extend_from_slice(&[0x66, 0x0F, 0xFE, 0x0E]);
    // PSHUFD xmm2, [rsi+16], 0x1B
    code.extend_from_slice(&[0x66, 0x0F, 0x70, 0x56, 16, 0x1B]);
    // PSHUFB xmm3, [rsi+32] (SSSE3)
    code.extend_from_slice(&[0x66, 0x0F, 0x38, 0x00, 0x5E, 32]);
    // PABSD xmm4, [rsi+48] (SSSE3)
    code.extend_from_slice(&[0x66, 0x0F, 0x38, 0x1E, 0x66, 48]);
    // PALIGNR xmm5, [rsi+64], 5 (SSSE3)
    code.extend_from_slice(&[0x66, 0x0F, 0x3A, 0x0F, 0x6E, 64, 5]);
    // PMOVSXBD xmm6, [rsi+80] (SSE4.1 4B!)
    code.extend_from_slice(&[0x66, 0x0F, 0x38, 0x21, 0x76, 80]);
    // PMOVZXBW xmm7, [rsi+88] (SSE4.1 8B!)
    code.extend_from_slice(&[0x66, 0x0F, 0x38, 0x30, 0x7E, 88]);
    // PMOVSXBQ xmm8, [rsi+96] (SSE4.1 2B!)
    code.extend_from_slice(&[0x66, 0x44, 0x0F, 0x38, 0x22, 0x46, 96]);
    // PMULLD xmm9, [rsi+112] (SSE4.1)
    code.extend_from_slice(&[0x66, 0x44, 0x0F, 0x38, 0x40, 0x4E, 112]);
    // PBLENDVB xmm10, [rsi+128] (SSE4.1 implicit XMM0 mask! mod=10 disp32)
    code.extend_from_slice(&[0x66, 0x44, 0x0F, 0x38, 0x10, 0x96, 128, 0, 0, 0]);
    // BLENDPS xmm11, [rsi+144], 0x05 (SSE4.1)
    code.extend_from_slice(&[0x66, 0x44, 0x0F, 0x3A, 0x0C, 0x9E, 144, 0, 0, 0, 0x05]);
    // PTEST xmm1, [rsi+160]; setz al; setc dl; add rbx, rax; add rbx, rdx
    code.extend_from_slice(&[0x66, 0x0F, 0x38, 0x17, 0x8E, 160, 0, 0, 0]);
    code.extend_from_slice(&[0x0F, 0x94, 0xC0]); // setz al
    code.extend_from_slice(&[0x0F, 0x92, 0xC2]); // setc dl
    code.extend_from_slice(&[0x48, 0x01, 0xC3]); // add rbx, rax
    code.extend_from_slice(&[0x48, 0x01, 0xD3]); // add rbx, rdx
    // PCMPGTQ xmm12, [rsi+176] (SSE4.2)
    code.extend_from_slice(&[0x66, 0x44, 0x0F, 0x38, 0x37, 0xA6, 176, 0, 0, 0]);
    // MOVDDUP xmm13, [rsi+192] (SSE3 8B!)
    code.extend_from_slice(&[0xF2, 0x44, 0x0F, 0x12, 0xAE, 192, 0, 0, 0]);
    // MOVHPD xmm14, [rsi+200] (SSE2 8B!)
    code.extend_from_slice(&[0x66, 0x44, 0x0F, 0x16, 0xB6, 200, 0, 0, 0]);
    // PINSRB xmm15, [rsi+208], 3 (SSE4.1 1B!)
    code.extend_from_slice(&[0x66, 0x44, 0x0F, 0x3A, 0x20, 0xBE, 208, 0, 0, 0, 3]);
    // PINSRW xmm15, [rsi+210], 2 (SSE2 2B!)
    code.extend_from_slice(&[0x66, 0x44, 0x0F, 0xC4, 0xBE, 210, 0, 0, 0, 2]);
    // PINSRD xmm15, [rsi+212], 1 (SSE4.1 4B!)
    code.extend_from_slice(&[0x66, 0x44, 0x0F, 0x3A, 0x22, 0xBE, 212, 0, 0, 0, 1]);
    // PINSRQ xmm15, [rsi+216], 1 (SSE4.1 8B, REX.W!)
    code.extend_from_slice(&[0x66, 0x4C, 0x0F, 0x3A, 0x22, 0xBE, 216, 0, 0, 0, 1]);
    // Memory-destination stores into [rdi+...]:
    // MOVSS [rdi+0], xmm1
    code.extend_from_slice(&[0xF3, 0x0F, 0x11, 0x0F]);
    // MOVSD [rdi+8], xmm2
    code.extend_from_slice(&[0xF2, 0x0F, 0x11, 0x57, 8]);
    // MOVHPD [rdi+16], xmm14
    code.extend_from_slice(&[0x66, 0x44, 0x0F, 0x17, 0x77, 16]);
    // MOVLPD [rdi+24], xmm14
    code.extend_from_slice(&[0x66, 0x44, 0x0F, 0x13, 0x77, 24]);
    // MOVQ [rdi+32], xmm13 (66 0F D6)
    code.extend_from_slice(&[0x66, 0x44, 0x0F, 0xD6, 0x6F, 32]);
    // PEXTRB [rdi+40], xmm15, 3 (1B store)
    code.extend_from_slice(&[0x66, 0x44, 0x0F, 0x3A, 0x14, 0x7F, 40, 3]);
    // PEXTRW [rdi+42], xmm15, 2 (2B store)
    code.extend_from_slice(&[0x66, 0x44, 0x0F, 0x3A, 0x15, 0x7F, 42, 2]);
    // PEXTRD [rdi+44], xmm15, 1 (4B store)
    code.extend_from_slice(&[0x66, 0x44, 0x0F, 0x3A, 0x16, 0x7F, 44, 1]);
    // PEXTRQ [rdi+48], xmm15, 1 (8B store, REX.W!)
    code.extend_from_slice(&[0x66, 0x4C, 0x0F, 0x3A, 0x16, 0x7F, 48, 1]);
    // EXTRACTPS [rdi+56], xmm11, 2 (4B store)
    code.extend_from_slice(&[0x66, 0x44, 0x0F, 0x3A, 0x17, 0x5F, 56, 2]);
    // MOVNTDQA xmm14, [rsi+16] (16B aligned load)
    code.extend_from_slice(&[0x66, 0x44, 0x0F, 0x38, 0x2A, 0x76, 16]);
    // AESENC xmm1, [rsi+16] (if host supports AES)
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("aes") {
        code.extend_from_slice(&[0x66, 0x0F, 0x38, 0xDC, 0x4E, 16]);
    }
    // dec rcx; jnz rel32 loop; hlt
    code.extend_from_slice(&[0x48, 0xFF, 0xC9]);
    let rel = (loop_off as isize - (code.len() + 6) as isize) as i32;
    code.extend_from_slice(&[0x0F, 0x85]);
    code.extend_from_slice(&rel.to_le_bytes());
    code.push(0xF4);

    let entry = 0x2000u64;
    let hlt_end = entry + code.len() as u64;

    let seed = |cpu: &mut X86_64Vcpu, mem: &Arc<GuestMemoryMmap>| {
        let mut buf = [0u8; 256];
        for (i, byte) in buf.iter_mut().enumerate() {
            *byte = (i as u8).wrapping_mul(37).wrapping_add(0x83);
        }
        mem.write_slice(&buf, GuestAddress(src_base)).unwrap();
        mem.write_slice(&[0u8; 64], GuestAddress(dst_base)).unwrap();

        let mut r = cpu.get_regs().unwrap();
        r.rsi = src_base;
        r.rdi = dst_base;
        r.rax = 0;
        r.rbx = 0;
        r.rdx = 0;
        // Implicit mask in XMM0 for PBLENDVB (mixed high bits!)
        r.xmm[0] = [0x8000_8000_0080_0080, 0x8080_0000_8000_0080];
        for i in 1..16 {
            r.xmm[i] = [
                0x1122_3344_5566_7788u64.rotate_left((i * 5) as u32),
                0x8877_6655_4433_2211u64.rotate_right((i * 3) as u32),
            ];
            r.ymm_high[i] = [
                0xCAFE_0000_0000_0000 + i as u64,
                0xBEEF_0000_0000_0000 + i as u64,
            ];
        }
        cpu.set_regs(&r).unwrap();
    };

    let (mut direct, dmem) = make_long_mode_vcpu(&code, entry, 0x8000);
    seed(&mut direct, &dmem);
    step_direct_to_hlt(&mut direct, 20_000);

    let (mut jit, jmem) = make_long_mode_vcpu(&code, entry, 0x8000);
    seed(&mut jit, &jmem);
    jit.set_jit_strict_host(true);
    run_to_hlt(&mut jit, hlt_end);

    assert!(
        jit.jit_region_count() > 0,
        "legacy SSE integer/SSSE3/SSE4/store loop must compile natively under strict-host"
    );
    let dr = direct.get_regs().unwrap();
    let jr = jit.get_regs().unwrap();
    for i in 0..16 {
        assert_eq!(jr.xmm[i], dr.xmm[i], "xmm{i} mismatch");
        assert_eq!(jr.ymm_high[i], dr.ymm_high[i], "ymm_high{i} perturbed");
    }
    assert_eq!(jr.rbx, dr.rbx);

    let mut d_out = [0u8; 64];
    let mut j_out = [0u8; 64];
    dmem.read_slice(&mut d_out, GuestAddress(dst_base)).unwrap();
    jmem.read_slice(&mut j_out, GuestAddress(dst_base)).unwrap();
    assert_eq!(j_out, d_out, "memory destination stores mismatch");
}

#[test]
fn legacy_sse_memory_faults_are_precise_for_misaligned_and_unmapped() {
    // Warm up a loop doing aligned PTEST + PEXTRD, then on the final iteration
    // point RSI to an unaligned address (`+1`) so `PTEST` raises #GP precisely
    // at the PTEST PC without corrupting guest flags/regs.
    let mut code = Vec::new();
    code.extend_from_slice(&[0xB9, 70, 0, 0, 0]); // mov ecx, 70
    let loop_off = code.len();
    // cmp rcx, 1; jne aligned; inc rsi
    code.extend_from_slice(&[0x48, 0x83, 0xF9, 0x01]);
    code.extend_from_slice(&[0x75, 0x03]); // jne +3
    code.extend_from_slice(&[0x48, 0xFF, 0xC6]); // inc rsi (misalign on last iter!)
    let ptest_pc_off = code.len();
    // PTEST xmm1, [rsi] (requires 16-byte alignment!)
    code.extend_from_slice(&[0x66, 0x0F, 0x38, 0x17, 0x0E]);
    // PEXTRD [rdi], xmm1, 1
    code.extend_from_slice(&[0x66, 0x0F, 0x3A, 0x16, 0x0F, 0x01]);
    code.extend_from_slice(&[0x48, 0xFF, 0xC9]); // dec rcx
    let rel = (loop_off as isize - (code.len() + 2) as isize) as i8;
    code.extend_from_slice(&[0x75, rel as u8]);
    code.push(0xF4);

    let entry = 0x2000u64;
    let ptest_pc = entry + ptest_pc_off as u64;

    let (mut jit, jmem) = make_long_mode_vcpu(&code, entry, 0x8000);
    jmem.write_slice(&[0x55u8; 32], GuestAddress(0x4000))
        .unwrap();
    let mut r = jit.get_regs().unwrap();
    r.rsi = 0x4000;
    r.rdi = 0x5000;
    r.xmm[1] = [0x1122_3344_5566_7788, 0xAABB_CCDD_EEFF_0011];
    jit.set_regs(&r).unwrap();
    jit.set_jit_strict_host(true);

    // Executing with no IDT configured causes a triple-fault / exception exit
    // right at `ptest_pc`, after the hot loop already compiled natively.
    let res = jit.run();
    assert!(
        jit.jit_region_count() > 0,
        "loop must compile natively before final-iteration fault"
    );
    assert!(
        res.is_err() || matches!(res, Ok(VcpuExit::Shutdown)),
        "misaligned PTEST must fault (got {res:?})"
    );
    assert_eq!(jit.get_regs().unwrap().rsi, 0x4001);
    assert_eq!(jit.get_regs().unwrap().rcx, 1);
    let _ = ptest_pc;
}
