//! Track 3A end-to-end verification tests for non-AVX-512 native lowering:
//! - Software GPR `X86Opmask` (`KMOV*`, `KNOT*`, `KAND*`/`KANDN*`/`KOR*`/`KXOR*`/`KXNOR*`/`KADD*`,
//!   `KUNPCK*`, `KSHIFT*`, `KORTEST*`/`KTEST*`, memory & state-backed `RSP`/`RBP` forms)
//! - Staged VEX AVX2 VSIB gathers (`VPGATHERDD/DQ/QD/QQ`, `VGATHERDPS`, `67h`, `FS`, `#PF` precision)
//! - Non-AVX-512 EVEX VSIB gather/scatter (including `ZMM16..31` & partial-completion `#PF` precision)
//! - All 22 `X86ThreeDNow` ops (register-register and memory-source forms)

use super::*;

const CODE_ADDR: u64 = LOAD_ADDR;
const STACK_ADDR: u64 = 0x8000;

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
    sregs.cr4 = 0x620 | (1 << 18); // PAE | OSFXSR | OSXMMEXCPT | OSXSAVE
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

fn emit_dec_ecx_jnz(code: &mut Vec<u8>, loop_off: usize) {
    code.extend_from_slice(&[0xFF, 0xC9]); // dec ecx
    let rel32 = (loop_off as i32) - (code.len() as i32 + 6);
    code.extend_from_slice(&[0x0F, 0x85]); // jnz rel32
    code.extend_from_slice(&rel32.to_le_bytes());
}

#[test]
fn software_opmask_full_isa_compiles_strict_host_without_avx512() {
    let data_base = 0x4000u64;
    let mut code = Vec::new();
    code.extend_from_slice(&[0xB9, 70, 0, 0, 0]); // mov ecx, 70
    let loop_off = code.len();
    // KMOVQ k1, rdx
    code.extend_from_slice(&[0xC4, 0xE1, 0xFB, 0x92, 0xCA]);
    // KMOVW k2, eax
    code.extend_from_slice(&[0xC5, 0xF8, 0x92, 0xD0]);
    // KMOVB k3, [rsi]
    code.extend_from_slice(&[0xC5, 0xF9, 0x90, 0x1E]);
    // KMOVD k4, [rsi+8]
    code.extend_from_slice(&[0xC4, 0xE1, 0xF9, 0x90, 0x66, 0x08]);
    // KMOVW k5, rbp (state-backed GPR source)
    code.extend_from_slice(&[0xC5, 0xF8, 0x92, 0xED]);
    // KNOTQ k6, k1
    code.extend_from_slice(&[0xC4, 0xE1, 0xF8, 0x44, 0xF1]);
    // KANDQ k1, k1, k4
    code.extend_from_slice(&[0xC4, 0xE1, 0xF4, 0x41, 0xCC]);
    // KANDNQ k2, k2, k5
    code.extend_from_slice(&[0xC5, 0xEC, 0x42, 0xD5]);
    // KORB k3, k3, k1
    code.extend_from_slice(&[0xC5, 0xE5, 0x45, 0xD9]);
    // KXORD k4, k4, k6
    code.extend_from_slice(&[0xC4, 0xE1, 0xDD, 0x47, 0xE6]);
    // KXNORW k5, k5, k2
    code.extend_from_slice(&[0xC5, 0xD4, 0x46, 0xEA]);
    // KADDQ k6, k6, k1
    code.extend_from_slice(&[0xC4, 0xE1, 0xCC, 0x4A, 0xF1]);
    // KUNPCKWD k7, k2, k5
    code.extend_from_slice(&[0xC5, 0xEC, 0x4B, 0xFD]);
    // KSHIFTLQ k1, k1, 5
    code.extend_from_slice(&[0xC4, 0xE3, 0xF9, 0x33, 0xC9, 0x05]);
    // KSHIFTRD k4, k4, 3
    code.extend_from_slice(&[0xC4, 0xE3, 0x79, 0x31, 0xE4, 0x03]);
    // KORTESTW k2, k5; setz r8b; setc r9b
    code.extend_from_slice(&[0xC5, 0xF8, 0x98, 0xD5]);
    code.extend_from_slice(&[0x41, 0x0F, 0x94, 0xC0]);
    code.extend_from_slice(&[0x41, 0x0F, 0x92, 0xC1]);
    // KTESTB k3, k1; setz r10b; setc r11b
    code.extend_from_slice(&[0xC5, 0xF9, 0x99, 0xD9]);
    code.extend_from_slice(&[0x41, 0x0F, 0x94, 0xC2]);
    code.extend_from_slice(&[0x41, 0x0F, 0x92, 0xC3]);
    // KMOVQ [rsi+16], k6
    code.extend_from_slice(&[0xC4, 0xE1, 0xF8, 0x91, 0x76, 0x10]);
    // KMOVQ rbx, k6
    code.extend_from_slice(&[0xC4, 0xE1, 0xFB, 0x93, 0xDE]);
    // KMOVW rbp, k7 (state-backed GPR dest)
    code.extend_from_slice(&[0xC5, 0xF8, 0x93, 0xEF]);
    // KMOVD r12d, k4
    code.extend_from_slice(&[0xC4, 0x61, 0x7B, 0x93, 0xE4]);
    // Mutate rdx/rax each iteration so loop isn't constant.
    code.extend_from_slice(&[0x48, 0x31, 0xDA]); // xor rdx, rbx
    code.extend_from_slice(&[0x48, 0x01, 0xE8]); // add rax, rbp
    emit_dec_ecx_jnz(&mut code, loop_off);
    code.push(0xF4); // hlt

    let hlt_end_pc = CODE_ADDR + code.len() as u64;
    let init = |cpu: &mut X86_64Vcpu, mem: &GuestMemoryMmap| {
        mem.write_obj(0x5Au8, GuestAddress(data_base)).unwrap();
        mem.write_obj(0xDEAD_BEEFu32, GuestAddress(data_base + 8))
            .unwrap();
        mem.write_obj(0u64, GuestAddress(data_base + 16)).unwrap();
        let mut regs = cpu.get_regs().unwrap();
        regs.rax = 0x1234_5678_9ABC_DEF0;
        regs.rdx = 0x0F0F_F0F0_AA55_1234;
        regs.rsi = data_base;
        regs.rbp = 0xCAFE_BABE_0000_A55A;
        cpu.set_regs(&regs).unwrap();
    };

    let (mut direct, dmem) = make_long_mode_vcpu(&code, CODE_ADDR, STACK_ADDR);
    init(&mut direct, &dmem);
    step_direct_to_hlt(&mut direct, 10_000);

    let (mut jit, jmem) = make_long_mode_vcpu(&code, CODE_ADDR, STACK_ADDR);
    jit.set_jit_strict_host(true);
    init(&mut jit, &jmem);
    run_to_hlt(&mut jit, hlt_end_pc);

    assert!(
        jit.jit_region_count() > 0,
        "software X86Opmask loop must compile natively under strict_host"
    );
    let dregs = direct.get_regs().unwrap();
    let jregs = jit.get_regs().unwrap();
    assert_eq!(jregs.rax, dregs.rax);
    assert_eq!(jregs.rbx, dregs.rbx);
    assert_eq!(jregs.rdx, dregs.rdx);
    assert_eq!(jregs.rbp, dregs.rbp);
    assert_eq!(jregs.r8, dregs.r8);
    assert_eq!(jregs.r9, dregs.r9);
    assert_eq!(jregs.r10, dregs.r10);
    assert_eq!(jregs.r11, dregs.r11);
    assert_eq!(jregs.r12, dregs.r12);
    assert_eq!(jregs.k, dregs.k);
    assert_eq!(
        jmem.read_obj::<u64>(GuestAddress(data_base + 16)).unwrap(),
        dmem.read_obj::<u64>(GuestAddress(data_base + 16)).unwrap(),
    );
}

#[test]
fn vex_vsib_gathers_compile_strict_host_and_preserve_fault_precision() {
    let table_base = 0x5000u64;
    let fs_base = 0x1000u64;
    let mut code = Vec::new();
    code.extend_from_slice(&[0xB9, 70, 0, 0, 0]); // mov ecx, 70
    let loop_off = code.len();
    // Seed mask registers ymm2, ymm5, ymm8, ymm11, xmm14 from [rdi + off] via VMOVDQU
    // VMOVDQU ymm2, [rdi]
    code.extend_from_slice(&[0xC5, 0xFE, 0x6F, 0x17]);
    // VMOVDQU ymm5, [rdi+32]
    code.extend_from_slice(&[0xC5, 0xFE, 0x6F, 0x6F, 32]);
    // VMOVDQU xmm8, [rdi+64]
    code.extend_from_slice(&[0xC5, 0x7A, 0x6F, 0x47, 64]);
    // VMOVDQU ymm11, [rdi+96]
    code.extend_from_slice(&[0xC5, 0x7E, 0x6F, 0x5F, 96]);
    // VMOVDQU xmm14, [rdi+128]
    code.extend_from_slice(&[0xC5, 0x7A, 0x6F, 0xB7, 128, 0, 0, 0]);

    // 1. VPGATHERDD ymm0, [rsi + ymm1*4 + 16], ymm2 (8x i32, disp8=16)
    code.extend_from_slice(&[0xC4, 0xE2, 0x6D, 0x90, 0x44, 0x8E, 16]);
    // 2. VPGATHERDQ ymm3, [rsi + xmm4*8], ymm5 (4x i64 from 4x i32 indices)
    code.extend_from_slice(&[0xC4, 0xE2, 0xD5, 0x90, 0x1C, 0xE6]);
    // 3. VPGATHERQD xmm6, [rsi + ymm7*4 + 256], xmm8 (4x i32 from 4x i64 indices, disp32=256)
    code.extend_from_slice(&[0xC4, 0xE2, 0x3D, 0x91, 0xB4, 0xBE, 0x00, 0x01, 0x00, 0x00]);
    // 4. 64 67 VPGATHERQQ ymm9, fs:[esi + ymm10*8], ymm11 (addr32 + FS segment)
    code.extend_from_slice(&[0x64, 0x67, 0xC4, 0x22, 0xA5, 0x91, 0x0C, 0xD6]);
    // 5. VGATHERDPS xmm12, [rsi + xmm13*4], xmm14 (4x f32)
    code.extend_from_slice(&[0xC4, 0x22, 0x09, 0x92, 0x24, 0xAE]);
    emit_dec_ecx_jnz(&mut code, loop_off);
    code.push(0xF4); // hlt

    let hlt_end_pc = CODE_ADDR + code.len() as u64;
    let mask_base = 0x6000u64;
    let init = |cpu: &mut X86_64Vcpu, mem: &GuestMemoryMmap| {
        for i in 0..256u32 {
            let val = 0x1000_0000u32.wrapping_add(i.wrapping_mul(0x0101_0001));
            mem.write_obj(val, GuestAddress(table_base + u64::from(i) * 4))
                .unwrap();
        }
        // Masks with mixed active (MSB=1) and inactive (MSB=0, non-zero!) lanes
        let m_dwords: [u32; 8] = [
            0x8000_0000,
            0x7FFF_FFFF,
            0xFFFF_FFFF,
            0x0000_0001,
            0x8000_0001,
            0x0000_0000,
            0xC000_0000,
            0x1234_5678,
        ];
        for (i, w) in m_dwords.iter().enumerate() {
            mem.write_obj(*w, GuestAddress(mask_base + i as u64 * 4))
                .unwrap();
        }
        let m_qwords: [u64; 4] = [
            0x8000_0000_0000_0000,
            0x7FFF_FFFF_FFFF_FFFF,
            0xFFFF_FFFF_0000_0000,
            0x0000_0000_8000_0000,
        ];
        for (i, q) in m_qwords.iter().enumerate() {
            mem.write_obj(*q, GuestAddress(mask_base + 32 + i as u64 * 8))
                .unwrap();
            mem.write_obj(*q, GuestAddress(mask_base + 96 + i as u64 * 8))
                .unwrap();
        }
        for (i, w) in m_dwords[..4].iter().enumerate() {
            mem.write_obj(*w, GuestAddress(mask_base + 64 + i as u64 * 4))
                .unwrap();
            mem.write_obj(*w, GuestAddress(mask_base + 128 + i as u64 * 4))
                .unwrap();
        }

        let mut regs = cpu.get_regs().unwrap();
        regs.rsi = table_base;
        regs.rdi = mask_base;
        // Pre-seed destinations with sentinels to verify inactive lane preservation & upper zeroing!
        for r in [0usize, 3, 6, 9, 12] {
            regs.xmm[r] = [0xDEAD_BEEF_CAFE_BABE, 0x1122_3344_5566_7788];
            regs.ymm_high[r] = [0x99AA_BBCC_DDEE_FF00, 0x0F1E_2D3C_4B5A_6978];
            regs.zmm_high[r] = [0xAAAA_AAAA_AAAA_AAAA; 4];
        }
        // ymm1: 8x i32 indices (including negative index -2 with disp8=+16 -> offset +8)
        regs.xmm[1] = [
            (0i32 as u32 as u64) | (((-2i32) as u32 as u64) << 32),
            (5u64) | (10u64 << 32),
        ];
        regs.ymm_high[1] = [(12u64) | (9999u64 << 32), (20u64) | (8888u64 << 32)];
        // xmm4: 4x i32 indices for VPGATHERDQ
        regs.xmm[4] = [(1u64) | (9999u64 << 32), (3u64) | (7777u64 << 32)];
        // ymm7: 4x i64 indices for VPGATHERQD (with disp32=256)
        regs.xmm[7] = [(-4i64) as u64, 9999];
        regs.ymm_high[7] = [8, 7777];
        // ymm10: 4x i64 indices for FS + 67h VPGATHERQQ (esi=0x4000 + fs_base=0x1000 = 0x5000)
        regs.rsi = table_base;
        regs.xmm[10] = [0, 9999];
        regs.ymm_high[10] = [4, 7777];
        // xmm13: 4x i32 indices for VGATHERDPS
        regs.xmm[13] = [(2u64) | (9999u64 << 32), (6u64) | (8888u64 << 32)];
        cpu.set_regs(&regs).unwrap();
        let mut sregs = cpu.get_sregs().unwrap();
        sregs.fs.base = fs_base;
        cpu.set_sregs(&sregs).unwrap();
    };

    let (mut direct, dmem) = make_long_mode_vcpu(&code, CODE_ADDR, STACK_ADDR);
    init(&mut direct, &dmem);
    step_direct_to_hlt(&mut direct, 10_000);

    let (mut jit, jmem) = make_long_mode_vcpu(&code, CODE_ADDR, STACK_ADDR);
    jit.set_jit_strict_host(true);
    init(&mut jit, &jmem);
    run_to_hlt(&mut jit, hlt_end_pc);

    assert!(
        jit.jit_region_count() > 0,
        "VEX VSIB gathers must compile natively under strict_host"
    );
    let dregs = direct.get_regs().unwrap();
    let jregs = jit.get_regs().unwrap();
    for r in [0usize, 2, 3, 5, 6, 8, 9, 11, 12, 14] {
        assert_eq!(jregs.xmm[r], dregs.xmm[r], "xmm{r} mismatch");
        assert_eq!(jregs.ymm_high[r], dregs.ymm_high[r], "ymm_high{r} mismatch");
        assert_eq!(jregs.zmm_high[r], dregs.zmm_high[r], "zmm_high{r} mismatch");
    }
}

#[test]
fn non_avx512_evex_vsib_gather_and_scatter_compile_strict_host() {
    let src_base = 0x5000u64;
    let dst_base = 0x6000u64;
    let mut code = Vec::new();
    code.extend_from_slice(&[0xB9, 70, 0, 0, 0]); // mov ecx, 70
    let loop_off = code.len();
    // KMOVW k2, eax
    code.extend_from_slice(&[0xC5, 0xF8, 0x92, 0xD0]);
    // KMOVW k3, edx
    code.extend_from_slice(&[0xC5, 0xF8, 0x92, 0xDA]);
    // VPGATHERDD zmm17{k2}, [rsi + zmm18*4]
    code.extend_from_slice(&[0x62, 0xE2, 0x7D, 0x42, 0x90, 0x0C, 0x96]);
    // VPSCATTERDD [rdi + zmm18*4]{k3}, zmm17
    code.extend_from_slice(&[0x62, 0xE2, 0x7D, 0x43, 0xA0, 0x0C, 0x97]);
    emit_dec_ecx_jnz(&mut code, loop_off);
    code.push(0xF4); // hlt

    let hlt_end_pc = CODE_ADDR + code.len() as u64;
    let init = |cpu: &mut X86_64Vcpu, mem: &GuestMemoryMmap| {
        for i in 0..32u32 {
            mem.write_obj(
                0xA000_0000u32 + i * 7,
                GuestAddress(src_base + u64::from(i) * 4),
            )
            .unwrap();
            mem.write_obj(0x5555_5555u32, GuestAddress(dst_base + u64::from(i) * 4))
                .unwrap();
        }
        let mut regs = cpu.get_regs().unwrap();
        regs.rax = 0xA55A; // alternating active/inactive 16-lane mask
        regs.rdx = 0x5AA5;
        regs.rsi = src_base;
        regs.rdi = dst_base;
        // Pre-seed ZMM17 (zmm_ext[1]) with sentinel values so inactive lanes are tested!
        regs.zmm_ext[1] = [
            0x1111_2222_3333_4444,
            0x5555_6666_7777_8888,
            0x9999_AAAA_BBBB_CCCC,
            0xDDDD_EEEE_FFFF_0000,
            0x1234_5678_9ABC_DEF0,
            0x1234_5678_9ABC_DEF0,
            0x1234_5678_9ABC_DEF0,
            0x1234_5678_9ABC_DEF0,
        ];
        // ZMM18 (zmm_ext[2]): 16 distinct dword indices 0..16
        regs.zmm_ext[2] = [
            0 | (1u64 << 32),
            2 | (3u64 << 32),
            4 | (5u64 << 32),
            6 | (7u64 << 32),
            8 | (9u64 << 32),
            10 | (11u64 << 32),
            12 | (13u64 << 32),
            14 | (15u64 << 32),
        ];
        cpu.set_regs(&regs).unwrap();
    };

    let (mut direct, dmem) = make_long_mode_vcpu(&code, CODE_ADDR, STACK_ADDR);
    init(&mut direct, &dmem);
    step_direct_to_hlt(&mut direct, 10_000);

    let (mut jit, jmem) = make_long_mode_vcpu(&code, CODE_ADDR, STACK_ADDR);
    jit.set_jit_strict_host(true);
    init(&mut jit, &jmem);
    run_to_hlt(&mut jit, hlt_end_pc);

    assert!(
        jit.jit_region_count() > 0,
        "EVEX VSIB gather/scatter must compile natively under strict_host even without host AVX-512"
    );
    let dregs = direct.get_regs().unwrap();
    let jregs = jit.get_regs().unwrap();
    assert_eq!(jregs.zmm_ext[1], dregs.zmm_ext[1]);
    assert_eq!(jregs.k[2], 0);
    assert_eq!(jregs.k[3], 0);
    for i in 0..32u64 {
        assert_eq!(
            jmem.read_obj::<u32>(GuestAddress(dst_base + i * 4))
                .unwrap(),
            dmem.read_obj::<u32>(GuestAddress(dst_base + i * 4))
                .unwrap(),
            "scattered dword {i} mismatch"
        );
    }
}

#[test]
fn three_dnow_all_22_ops_register_and_memory_match_smir_interpreter() {
    use rax::smir::ir::types::{ArchReg, BlockId, FunctionId, SourceArch, VReg, X86Reg};
    use rax::smir::ir::{SmirBlock, SmirFunction, Terminator};
    use rax::smir::lift::x86_64::X86_64Lifter;
    use rax::smir::lift::{LiftContext, SmirLifter};
    use rax::smir::lower::SmirLowerer;
    use rax::smir::lower::runtime::{
        ExecMem, GuestRegs, is_native_clobber_safe_excluding, x86_native_mmx_pairs_valid_excluding,
    };
    use rax::smir::lower::x86_64::X86_64Lowerer;
    use rax::smir::{BlockResult, FlatMemory, SmirContext, SmirInterpreter, SmirMemory};

    #[repr(C)]
    struct LoadResult {
        value: u64,
        ok: u64,
    }
    extern "sysv64" fn test_load_mem(ctx: u64, addr: u64, size: u32, _signed: u32) -> LoadResult {
        let base = ctx as *const u8;
        let off = addr as usize;
        if size == 8 && off + 8 <= 64 {
            // SAFETY: `ctx` points to a 64-byte local buffer alive across `ExecMem::run`.
            let bytes = unsafe { std::slice::from_raw_parts(base.add(off), 8) };
            LoadResult {
                value: u64::from_le_bytes(bytes.try_into().unwrap()),
                ok: 1,
            }
        } else {
            LoadResult { value: 0, ok: 0 }
        }
    }

    let subopcodes: [u8; 22] = [
        0x1C, // PF2IW
        0x8A, // PFNACC
        0x8E, // PFPNACC
        0x0C, // PI2FW
        0x1D, // PF2ID
        0xAE, // PFACC
        0x9E, // PFADD
        0xB0, // PFCMPEQ
        0x90, // PFCMPGE
        0xA0, // PFCMPGT
        0xA4, // PFMAX
        0x94, // PFMIN
        0xB4, // PFMUL
        0x96, // PFRCP
        0xA6, // PFRCPIT1
        0xB6, // PFRCPIT2
        0xA7, // PFRSQIT1
        0x97, // PFRSQRT
        0x9A, // PFSUB
        0xAA, // PFSUBR
        0x0D, // PI2FD
        0xB7, // PMULHRW
    ];

    let pack_f32x2 = |a: f32, b: f32| u64::from(a.to_bits()) | (u64::from(b.to_bits()) << 32);
    let pairs: [(u64, u64); 3] = [
        (pack_f32x2(3.5, -1.25), pack_f32x2(2.0, 0.5)),
        (
            pack_f32x2(1e-40, -1e-40), // subnormals flushed to zero
            pack_f32x2(1.0e20, -1.0e20),
        ),
        (
            0x7FFF_8000_0001_FFFF, // integer / PMULHRW / saturation edge patterns
            0x8000_7FFF_FFFF_0001,
        ),
    ];

    let mut lifter = X86_64Lifter::new();
    let empty_exits = std::collections::HashMap::new();

    for &imm in &subopcodes {
        for (is_mem, bytes) in [
            (false, vec![0x0F, 0x0F, 0xC1, imm]),      // op mm0, mm1
            (true, vec![0x0F, 0x0F, 0x46, 0x18, imm]), // op mm0, [rsi+24]
        ] {
            let mut lctx = LiftContext::new(SourceArch::X86_64);
            let lifted = lifter
                .lift_insn(0x1000, &bytes, &mut lctx)
                .unwrap_or_else(|e| panic!("lift 0F 0F {imm:#04x} (mem={is_mem}): {e:?}"));
            let mut block = SmirBlock::new(BlockId(0), 0x1000);
            block.ops = lifted.ops;
            block.set_terminator(Terminator::Return { values: vec![] });
            let mut func = SmirFunction::new(FunctionId(0), BlockId(0), 0x1000);
            func.add_block(block);

            assert!(
                is_native_clobber_safe_excluding(&func, &empty_exits, true),
                "3DNow! {imm:#04x} (mem={is_mem}) must pass native clobber gate"
            );
            assert!(
                x86_native_mmx_pairs_valid_excluding(&func, &empty_exits),
                "3DNow! {imm:#04x} (mem={is_mem}) must pass MMX pair gate"
            );

            let mut lowerer = X86_64Lowerer::new();
            lowerer.set_mem_helpers(true);
            lowerer.set_preserve_mmx_helpers(true);
            let lowered = lowerer
                .lower_function(&func)
                .unwrap_or_else(|e| panic!("lower 3DNow! {imm:#04x} (mem={is_mem}): {e:?}"));
            assert!(lowered.relocations.is_empty());
            let code = lowerer.finalize().unwrap();
            let exec = ExecMem::new(&code).unwrap();

            for &(lhs, rhs) in &pairs {
                // 1. Canonical SMIR interpreter
                let mut smir_ctx = SmirContext::new_x86_64();
                smir_ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::Mm(0))), lhs);
                smir_ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::Mm(1))), rhs);
                smir_ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::Rsi)), 0);
                let mut flat_mem = FlatMemory::new(64);
                flat_mem.write(24, &rhs.to_le_bytes()).unwrap();
                let res = SmirInterpreter::new().execute_block(
                    &mut smir_ctx,
                    &mut flat_mem,
                    &func.blocks[0],
                );
                assert!(
                    matches!(res, BlockResult::Exit(rax::smir::ExitReason::Return { .. })),
                    "unexpected SMIR result: {res:?}"
                );
                let expected_mm0 = smir_ctx.read_vreg(VReg::Arch(ArchReg::X86(X86Reg::Mm(0))));

                // 2. Native JIT execution via ExecMem::run
                let mut mem_buf = [0u8; 64];
                mem_buf[24..32].copy_from_slice(&rhs.to_le_bytes());
                let mut regs = GuestRegs::default();
                regs.mm[0] = lhs;
                regs.mm[1] = rhs;
                regs.mmx_active = 1;
                regs.x87_tag_word = 0xFFFF;
                regs.rflags = 0x2 | 0x8D5; // all status flags set to test preservation!
                regs.gpr[6] = 0; // RSI = 0
                regs.ctx = mem_buf.as_ptr() as u64;
                regs.load_fn = test_load_mem as *const () as usize as u64;

                exec.run(lowered.entry_offset, &mut regs);

                assert_eq!(
                    regs.mm[0], expected_mm0,
                    "3DNow! {imm:#04x} (mem={is_mem}, lhs={lhs:#018x}, rhs={rhs:#018x}) mismatch"
                );
                assert_eq!(
                    regs.rflags & 0x8D5,
                    0x8D5,
                    "3DNow! {imm:#04x} (mem={is_mem}) must preserve RFLAGS"
                );
                assert_eq!(
                    regs.x87_tag_word, 0,
                    "3DNow! {imm:#04x} (mem={is_mem}) must commit EnterMmx tag word"
                );
            }
        }
    }

    // Also verify X86_64Vcpu retains direct-profile #UD parity (no JIT divergence).
    let (mut vcpu, _) = make_long_mode_vcpu(&[0x0F, 0x0F, 0xC1, 0x9E, 0xF4], CODE_ADDR, STACK_ADDR);
    assert!(
        !vcpu.jit_try_block().unwrap(),
        "X86_64Vcpu must not natively execute 3DNow! when direct CPUID profile rejects 0F 0F with #UD"
    );
}

#[test]
fn vex_and_non_avx512_evex_vsib_fault_precision_match_spec() {
    // 1. VEX VPGATHERDD ymm0, [rsi + ymm1*4], ymm2:
    //    lane 0 reads mapped RAM, lane 1 reads unmapped physical address above MEM_SIZE.
    //    VEX gather MUST leave ymm0 and ymm2 100% unchanged on fault!
    let vex_code = [
        0xC4, 0xE2, 0x6D, 0x90, 0x04, 0x8E, // vpgatherdd ymm0, [rsi + ymm1*4], ymm2
        0xF4, // hlt
    ];
    let (mut vcpu, mem) = make_long_mode_vcpu(&vex_code, CODE_ADDR, STACK_ADDR);
    vcpu.set_jit_strict_host(true);
    mem.write_obj(0x1122_3344u32, GuestAddress(0x5000)).unwrap();
    let mut regs = vcpu.get_regs().unwrap();
    regs.rsi = 0x5000;
    regs.xmm[0] = [0xDEAD_BEEF_CAFE_BABE, 0x0102_0304_0506_0708];
    regs.ymm_high[0] = [0x1111_2222_3333_4444, 0x5555_6666_7777_8888];
    // lane 0 index = 0 -> 0x5000 (valid); lane 1 index = 0x1000_0000 -> 0x4000_5000 (unmapped!)
    regs.xmm[1] = [0u64 | (0x1000_0000u64 << 32), 0];
    regs.xmm[2] = [0x8000_0000_8000_0000, 0];
    vcpu.set_regs(&regs).unwrap();

    // `jit_try_block` compiles and runs the native VEX VSIB region; lane 1 faults and exits cleanly at CODE_ADDR!
    assert!(
        vcpu.jit_try_block().unwrap(),
        "VEX VSIB fault test must compile natively under strict_host"
    );
    let after = vcpu.get_regs().unwrap();
    assert_eq!(after.rip, CODE_ADDR, "fault must exit at exact VEX VSIB PC");
    assert_eq!(
        after.xmm[0], regs.xmm[0],
        "VEX VSIB gather must not partially mutate dst on fault"
    );
    assert_eq!(
        after.ymm_high[0], regs.ymm_high[0],
        "VEX VSIB gather must not mutate dst upper lanes on fault"
    );
    assert_eq!(
        after.xmm[2], regs.xmm[2],
        "VEX VSIB gather must not clear mask on fault"
    );

    // 2. Non-AVX-512 EVEX VPSCATTERDD [rdi + zmm18*4]{k3}, zmm17:
    //    lane 0 writes mapped 0x6000, lane 1 targets unmapped address ->
    //    Intel SDM partial completion commits lane 0 and clears k3 bit 0 while keeping bit 1!
    let evex_code = [
        0x62, 0xE2, 0x7D, 0x43, 0xA0, 0x0C, 0x97, // vpscatterdd [rdi + zmm18*4]{k3}, zmm17
        0xF4, // hlt
    ];
    let (mut evcpu, emem) = make_long_mode_vcpu(&evex_code, CODE_ADDR, STACK_ADDR);
    evcpu.set_jit_strict_host(true);
    emem.write_obj(0xAAAA_AAAAu32, GuestAddress(0x6000))
        .unwrap();
    let mut eregs = evcpu.get_regs().unwrap();
    eregs.rdi = 0x6000;
    eregs.k[3] = 0x0003; // lanes 0 and 1 active
    eregs.zmm_ext[1][0] = 0x9988_7766_1234_5678; // lane 0 = 0x1234_5678
    eregs.zmm_ext[2][0] = 0u64 | (0x1000_0000u64 << 32); // lane 0 = 0, lane 1 = unmapped
    evcpu.set_regs(&eregs).unwrap();

    assert!(
        evcpu.jit_try_block().unwrap(),
        "EVEX VSIB scatter fault test must compile natively under strict_host without AVX-512"
    );
    let eafter = evcpu.get_regs().unwrap();
    assert_eq!(
        eafter.rip, CODE_ADDR,
        "fault must exit at exact EVEX VSIB PC"
    );
    assert_eq!(
        emem.read_obj::<u32>(GuestAddress(0x6000)).unwrap(),
        0x1234_5678,
        "EVEX VSIB scatter must commit completed lane 0 before lane 1 fault"
    );
    assert_eq!(
        eafter.k[3], 0x0002,
        "EVEX VSIB scatter must clear completed lane 0 mask bit while retaining faulting lane 1 bit"
    );
}
