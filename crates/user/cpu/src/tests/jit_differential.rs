//! Cross-ISA differential JIT-vs-interpreter verification across all 6
//! userland guest execution modes (`x86_64`, `i386`, `AArch64`, `RV64GC`,
//! `AArch32`, and `Thumb-2`), covering prime slice budgets, multi-block
//! diamond control flow, signed/unsigned sub-word and page-crossing fast-TLB
//! accesses, and intra-slice `LDXR`/`LR.D` write fast-TLB reservation coherence.

use super::*;
use rax_user_core::mm::{Mapping, Perms};

/// Build an address space with executable `code` at `CODE` and two contiguous
/// 4 KiB read-write pages at `DATA..DATA + 0x2000` so unaligned accesses at
/// `DATA + 0xffe` cross a 4 KiB page boundary cleanly.
fn two_page_space(code: &[u8]) -> AddressSpace {
    let s = AddressSpace::new(SpaceConfig {
        va_limit: 1 << 47,
        arena_bytes: 64 * PAGE_SIZE,
        reserved_phys: RESERVED_PHYS.to_vec(),
    })
    .unwrap();
    let code_len = (code.len() as u64).max(4096);
    let code_aligned = (code_len + 4095) & !4095;
    s.map(
        CODE,
        code_aligned,
        Mapping::anonymous(Perms::READ | Perms::EXEC),
    )
    .unwrap();
    s.write_raw(CODE, code).unwrap();
    s.map(DATA, 0x2000, Mapping::anonymous(Perms::READ | Perms::WRITE))
        .unwrap();
    for i in 0..32u64 {
        let b = [((i * 37 + 0x85) & 0xff) as u8];
        s.write(DATA + i, &b).unwrap();
        s.write(DATA + 0xff0 + i, &b).unwrap();
    }
    s
}

fn x86_gpr_tuple(r: &rax_state::snapshot::Registers) -> [u64; 17] {
    [
        r.rax, r.rbx, r.rcx, r.rdx, r.rsi, r.rdi, r.rbp, r.rsp, r.r8, r.r9, r.r10, r.r11, r.r12,
        r.r13, r.r14, r.r15, r.rip,
    ]
}

#[test]
fn a64_intra_slice_ldxr_str_stxr_invalidates_write_fast_tlb() {
    // Warm up write fast-TLB on page `DATA` (`[x1 + 128]`), then in the SAME
    // slice execute `ldxr x5, [x1]`, plain `str x6, [x1]`, and `stxr w7, x8, [x1]`.
    // The plain `str` MUST miss the write fast-TLB, clear the reservation in
    // `MemoryDomain`, and cause `stxr` to fail (`w7 == 1`), matching the interpreter.
    let prog = [
        0xf900_4020u32, // str  x0, [x1, #128]
        0xf100_0484,    // subs x4, x4, #1
        0x54ff_ffc1,    // b.ne -8
        0xc85f_7c25,    // ldxr x5, [x1]
        0xf900_0026,    // str  x6, [x1]
        0xc807_7c28,    // stxr w7, x8, [x1]
        0xd400_0001,    // svc  #0
    ];
    let code = words(&prog);
    let mut jit = A64UserCpu::new(&two_page_space(&code));
    let mut interp = A64UserCpu::new(&two_page_space(&code));

    for cpu in [&mut jit, &mut interp] {
        cpu.space()
            .write(DATA, &0x1122_3344_5566_7788u64.to_le_bytes())
            .unwrap();
        let c = cpu.core_mut();
        c.set_pc(CODE);
        c.set_x(0, 0xdead_beef);
        c.set_x(1, DATA);
        c.set_x(4, 32);
        c.set_x(6, 0xaabb_ccdd_eeff_0011);
        c.set_x(7, 0x99);
        c.set_x(8, 0x9999_8888_7777_6666);
    }

    // Run interpreter 1 step at a time (`budget == 1` bypasses JIT).
    let ie = loop {
        match interp.run(1) {
            A64Exit::Yield => continue,
            e => break e,
        }
    };
    let je = jit.run(5000);
    assert_eq!(je, ie);
    assert_eq!(
        je,
        A64Exit::Svc {
            imm: 0,
            pc: CODE + 24
        }
    );
    assert_eq!(jit.core().get_x(5), interp.core().get_x(5));
    assert_eq!(
        jit.core().get_x(7),
        1,
        "plain STR in same slice must revoke LDXR"
    );
    assert_eq!(jit.core().get_x(7), interp.core().get_x(7));

    let mut j_mem = [0u8; 8];
    let mut i_mem = [0u8; 8];
    jit.space().read(DATA, &mut j_mem).unwrap();
    interp.space().read(DATA, &mut i_mem).unwrap();
    assert_eq!(j_mem, i_mem);
    assert_eq!(u64::from_le_bytes(j_mem), 0xaabb_ccdd_eeff_0011);
}

#[test]
fn a64_single_steps_see_mapping_changes_made_after_a_native_slice() {
    // A slice of one instruction never runs native code, so nothing flushes the
    // translations that the native slice before it cached.
    let prog = [
        0xf940_0022u32, // ldr  x2, [x1]
        0xf900_0422,    // str  x2, [x1, #8]
        0xf100_0484,    // subs x4, x4, #1
        0x54ff_ffa1,    // b.ne -12
        0xd400_0001,    // svc  #0
    ];
    let (load, store) = (CODE, CODE + 4);
    let fault = |addr, access, kind, pc| {
        A64Exit::Fault(AccessFault {
            addr,
            access,
            kind,
            pc,
        })
    };
    let run_natively = || {
        let mut cpu = A64UserCpu::new(&two_page_space(&words(&prog)));
        cpu.core_mut().set_pc(CODE);
        cpu.core_mut().set_x(1, DATA);
        cpu.core_mut().set_x(4, 1000);
        assert!(matches!(cpu.run(10_000), A64Exit::Svc { .. }));
        cpu
    };

    let mut cpu = run_natively();
    cpu.space().protect(DATA, 0x1000, Perms::READ).unwrap();
    cpu.core_mut().set_pc(store);
    let denied = AccessFaultKind::Permission;
    assert_eq!(
        cpu.run(1),
        fault(DATA + 8, MemoryAccessKind::Write, denied, store)
    );

    let mut cpu = run_natively();
    cpu.space().unmap(DATA, 0x1000).unwrap();
    cpu.core_mut().set_pc(load);
    let unmapped = AccessFaultKind::Unmapped;
    assert_eq!(
        cpu.run(1),
        fault(DATA, MemoryAccessKind::Read, unmapped, load)
    );

    let mut cpu = run_natively();
    cpu.space().unmap(CODE, 0x1000).unwrap();
    cpu.core_mut().set_pc(load);
    assert_eq!(
        cpu.run(1),
        fault(CODE, MemoryAccessKind::Fetch, unmapped, load)
    );
}

#[test]
fn rv64_intra_slice_lrd_sd_scd_invalidates_write_fast_tlb() {
    // Warm up write fast-TLB on page `DATA` (`sd a0, 128(a1)`), then in the SAME
    // slice execute `lr.d a2, (a1)`, plain `sd a3, 0(a1)`, and `sc.d a5, a6, (a1)`.
    let prog = [
        0x08a5_b023u32, // sd   a0, 128(a1)
        0xfff7_0713,    // addi a4, a4, -1
        0xfe07_1ce3,    // bne  a4, zero, -8
        0x1005_b62f,    // lr.d a2, (a1)
        0x00d5_b023,    // sd   a3, 0(a1)
        0x1905_b7af,    // sc.d a5, a6, (a1)
        0x0000_0073,    // ecall
    ];
    let code = words(&prog);
    let mut jit = RvUserCpu::new(&two_page_space(&code), RiscVConfig::rv64gc());
    let mut interp = RvUserCpu::new(&two_page_space(&code), RiscVConfig::rv64gc());
    interp.set_jit(false);

    for cpu in [&mut jit, &mut interp] {
        cpu.space()
            .write(DATA, &0x1122_3344_5566_7788u64.to_le_bytes())
            .unwrap();
        let c = cpu.core_mut();
        c.set_pc(CODE);
        c.set_x(10, 0xdead_beef);
        c.set_x(11, DATA);
        c.set_x(13, 0xaabb_ccdd_eeff_0011);
        c.set_x(14, 32);
        c.set_x(15, 0x99);
        c.set_x(16, 0x9999_8888_7777_6666);
    }

    let ie = interp.run(5000);
    let je = jit.run(5000);
    assert_eq!(je, ie);
    assert_eq!(je, RvExit::Ecall { pc: CODE + 24 });
    assert_eq!(jit.core().x(12), interp.core().x(12));
    assert_eq!(
        jit.core().x(15),
        1,
        "plain SD in same slice must revoke LR.D"
    );
    assert_eq!(jit.core().x(15), interp.core().x(15));

    let mut j_mem = [0u8; 8];
    let mut i_mem = [0u8; 8];
    jit.space().read(DATA, &mut j_mem).unwrap();
    interp.space().read(DATA, &mut i_mem).unwrap();
    assert_eq!(j_mem, i_mem);
}

#[test]
fn cross_isa_prime_slice_budgets_match_interpreter_all_six_modes() {
    // Verify x86-64, i386 compat, AArch64, RV64GC, AArch32, and Thumb-2 across
    // prime and small slice budgets (exercising page-crossing loads/stores at
    // `DATA + 0xffe`, signed sub-word loads, diamond branches, and hot loops).
    for budget in [1u64, 2, 7, 31, 128] {
        // 1. x86-64
        {
            #[rustfmt::skip]
            let code: &[u8] = &[
                // loop (0):
                0x48, 0x0f, 0xbe, 0x06,       // movsx rax, byte ptr [rsi]
                0x48, 0x01, 0xc3,             // add rbx, rax
                0x89, 0x1f,                   // mov dword ptr [rdi], ebx (DATA + 0xffe: crosses page!)
                0x8b, 0x17,                   // mov edx, dword ptr [rdi]
                0x48, 0x31, 0xd3,             // xor rbx, rdx
                0xf6, 0xc1, 0x01,             // test cl, 1
                0x74, 0x04,                   // jz even (+4)
                0x48, 0x83, 0xc3, 0x07,       // add rbx, 7
                // even:
                0x48, 0xff, 0xc9,             // dec rcx
                0x75, 0xe5,                   // jnz loop (-27)
                0x0f, 0x05,                   // syscall
            ];
            let mut jit = X86UserCpu::new(&two_page_space(code));
            let mut interp = X86UserCpu::new(&two_page_space(code));
            interp.vcpu_mut().set_jit_enabled(false);
            for cpu in [&mut jit, &mut interp] {
                let r = cpu.vcpu_mut().user_regs_mut();
                r.rip = CODE;
                r.rsp = DATA + 0x800;
                r.rsi = DATA;
                r.rdi = DATA + 0xffe;
                r.rcx = 90;
                r.rbx = 0x1234_5678;
            }
            let je = loop {
                match jit.run_budget(budget) {
                    X86Exit::Yield => continue,
                    e => break e,
                }
            };
            let ie = loop {
                match interp.run_budget(budget) {
                    X86Exit::Yield => continue,
                    e => break e,
                }
            };
            assert!(matches!(je, X86Exit::Syscall { .. }));
            assert!(matches!(ie, X86Exit::Syscall { .. }));
            assert_eq!(
                x86_gpr_tuple(jit.vcpu().user_regs()),
                x86_gpr_tuple(interp.vcpu().user_regs()),
                "x86-64 budget={budget}"
            );
            assert_eq!(jit.vcpu().user_rflags(), interp.vcpu().user_rflags());
        }

        // 2. i386 compatibility mode
        {
            #[rustfmt::skip]
            let code: &[u8] = &[
                0x0f, 0xbe, 0x06,       // movsx eax, byte ptr [esi]
                0x01, 0xc3,             // add ebx, eax
                0x89, 0x1f,             // mov [edi], ebx (DATA + 0xffe: crosses page!)
                0x8b, 0x17,             // mov edx, [edi]
                0x31, 0xd3,             // xor ebx, edx
                0x49,                   // dec ecx
                0x75, 0xf2,             // jnz -14
                0xcd, 0x80,             // int 0x80
            ];
            let mut jit = X86UserCpu::new(&two_page_space(code));
            let mut interp = X86UserCpu::new(&two_page_space(code));
            interp.vcpu_mut().set_jit_enabled(false);
            for cpu in [&mut jit, &mut interp] {
                cpu.set_compat(true);
                let r = cpu.vcpu_mut().user_regs_mut();
                r.rip = CODE;
                r.rsp = DATA + 0x800;
                r.rsi = DATA;
                r.rdi = DATA + 0xffe;
                r.rcx = 90;
                r.rbx = 0x1357_2468;
            }
            let je = loop {
                match jit.run_budget(budget) {
                    X86Exit::Yield => continue,
                    e => break e,
                }
            };
            let ie = loop {
                match interp.run_budget(budget) {
                    X86Exit::Yield => continue,
                    e => break e,
                }
            };
            match (je, ie) {
                (X86Exit::Event(j), X86Exit::Event(i)) => assert_eq!(j, i),
                (j, i) => panic!("i386 exit mismatch: jit={j:?} interp={i:?}"),
            }
            assert_eq!(
                x86_gpr_tuple(jit.vcpu().user_regs()),
                x86_gpr_tuple(interp.vcpu().user_regs()),
                "i386 budget={budget}"
            );
        }

        // 3. AArch64 (with signed sub-word load + page-crossing 32-bit load/store)
        {
            let prog = [
                0x3980_0022u32, // ldrsb x2, [x1]
                0x8b02_0063,    // add   x3, x3, x2
                0xb900_00a3,    // str   w3, [x5]     (DATA + 0xffe: crosses page!)
                0xb940_00a6,    // ldr   w6, [x5]
                0xca06_0063,    // eor   x3, x3, x6
                0xf100_0484,    // subs  x4, x4, #1
                0x54ff_ff41,    // b.ne  -24
                0xd400_0001,    // svc   #0
            ];
            let code = words(&prog);
            let mut jit = A64UserCpu::new(&two_page_space(&code));
            let mut interp = A64UserCpu::new(&two_page_space(&code));
            for cpu in [&mut jit, &mut interp] {
                let c = cpu.core_mut();
                c.set_pc(CODE);
                c.set_x(1, DATA);
                c.set_x(3, 0x4242);
                c.set_x(4, 90);
                c.set_x(5, DATA + 0xffe);
            }
            let je = loop {
                match jit.run(budget) {
                    A64Exit::Yield => continue,
                    e => break e,
                }
            };
            let ie = loop {
                match interp.run(1) {
                    A64Exit::Yield => continue,
                    e => break e,
                }
            };
            assert_eq!(je, ie, "aarch64 budget={budget}");
            for reg in 0..31 {
                assert_eq!(
                    jit.core().get_x(reg),
                    interp.core().get_x(reg),
                    "x{reg} budget={budget}"
                );
            }
            assert_eq!(jit.core().nzcv_bits(), interp.core().nzcv_bits());
        }

        // 4. RV64GC (signed byte load + page-crossing word store/load)
        {
            let prog = [
                0x0005_8603u32, // lb   a2, 0(a1)
                0x00c6_86b3,    // add  a3, a3, a2
                0x00d7_a023,    // sw   a3, 0(a5)     (DATA + 0xffe: crosses page!)
                0x0007_a803,    // lw   a6, 0(a5)
                0x0106_c6b3,    // xor  a3, a3, a6
                0xfff7_0713,    // addi a4, a4, -1
                0xfe07_14e3,    // bne  a4, zero, -24
                0x0000_0073,    // ecall
            ];
            let code = words(&prog);
            let mut jit = RvUserCpu::new(&two_page_space(&code), RiscVConfig::rv64gc());
            let mut interp = RvUserCpu::new(&two_page_space(&code), RiscVConfig::rv64gc());
            interp.set_jit(false);
            for cpu in [&mut jit, &mut interp] {
                let c = cpu.core_mut();
                c.set_pc(CODE);
                c.set_x(11, DATA);
                c.set_x(13, 0x4242);
                c.set_x(14, 90);
                c.set_x(15, DATA + 0xffe);
            }
            let je = loop {
                match jit.run(budget) {
                    RvExit::Yield => continue,
                    e => break e,
                }
            };
            let ie = loop {
                match interp.run(budget) {
                    RvExit::Yield => continue,
                    e => break e,
                }
            };
            assert_eq!(je, ie, "rv64 budget={budget}");
            for reg in 0..32 {
                assert_eq!(
                    jit.core().x(reg),
                    interp.core().x(reg),
                    "x{reg} budget={budget}"
                );
            }
        }

        // 5. AArch32 (A32 signed byte load `ldrsb` + page-crossing word store/load)
        {
            let prog = [
                0xe1d1_20d0u32, // ldrsb r2, [r1]
                0xe083_3002,    // add   r3, r3, r2
                0xe585_3000,    // str   r3, [r5]     (DATA + 0xffe: crosses page!)
                0xe595_6000,    // ldr   r6, [r5]
                0xe023_3006,    // eor   r3, r3, r6
                0xe254_4001,    // subs  r4, r4, #1
                0x1aff_fff8,    // bne   -32 (PC+8 = 32 -> 0)
                0xef00_0000,    // svc   #0
            ];
            let code = words(&prog);
            let mut jit = A32UserCpu::new(&two_page_space(&code));
            let mut interp = A32UserCpu::new(&two_page_space(&code));
            interp.set_jit(false);
            for cpu in [&mut jit, &mut interp] {
                cpu.set_pc(CODE);
                let c = cpu.core_mut();
                c.regs[1] = DATA as u32;
                c.regs[3] = 0x4242;
                c.regs[4] = 90;
                c.regs[5] = (DATA + 0xffe) as u32;
            }
            let je = loop {
                match jit.run(budget) {
                    A32Exit::Yield => continue,
                    e => break e,
                }
            };
            let ie = loop {
                match interp.run(budget) {
                    A32Exit::Yield => continue,
                    e => break e,
                }
            };
            assert_eq!(je, ie, "a32 budget={budget}");
            assert_eq!(
                jit.core().regs,
                interp.core().regs,
                "a32 regs budget={budget}"
            );
            assert_eq!(jit.core().cpsr.to_u32(), interp.core().cpsr.to_u32());
        }

        // 6. Thumb-2 (T16/T32 mixed signed byte load + page-crossing word store/load)
        {
            let code = halves(&[
                0x564a, // ldrsb r2, [r1, r1] -> wait: use `ldrb r2, [r1, #0]` (0x780a) + `sxtb r2, r2` (0xb252)!
                0xb252, // sxtb  r2, r2
                0x189b, // adds  r3, r3, r2
                0x602b, // str   r3, [r5, #0] (DATA + 0xffe: crosses page!)
                0x682e, // ldr   r6, [r5, #0]
                0x4073, // eors  r3, r6
                0x3c01, // subs  r4, #1
                0xd1f7, // bne   0 (offset 14: PC+4=18, 18 - 18 = 0 -> -9*2 => 0xf7)
                0xdf00, // svc   #0
            ]);
            // Patch first halfword to `ldrb r2, [r1, #0]` (0x780a).
            let mut code = code;
            code[0..2].copy_from_slice(&0x780au16.to_le_bytes());

            let mut jit = A32UserCpu::new(&two_page_space(&code));
            let mut interp = A32UserCpu::new(&two_page_space(&code));
            interp.set_jit(false);
            for cpu in [&mut jit, &mut interp] {
                cpu.core_mut().cpsr.t = true;
                cpu.set_pc(CODE);
                let c = cpu.core_mut();
                c.regs[1] = DATA as u32;
                c.regs[3] = 0x4242;
                c.regs[4] = 90;
                c.regs[5] = (DATA + 0xffe) as u32;
            }
            let je = loop {
                match jit.run(budget) {
                    A32Exit::Yield => continue,
                    e => break e,
                }
            };
            let ie = loop {
                match interp.run(budget) {
                    A32Exit::Yield => continue,
                    e => break e,
                }
            };
            assert_eq!(je, ie, "thumb2 budget={budget}");
            assert_eq!(
                jit.core().regs,
                interp.core().regs,
                "thumb2 regs budget={budget}"
            );
            assert_eq!(jit.core().cpsr.to_u32(), interp.core().cpsr.to_u32());
        }
    }
}

#[test]
fn prev6_a32_and_thumb1_user_jit_matches_interpreter_and_rejects_post_v5() {
    use rax_core::guest::Aarch32Isa;

    // 1. ARM926EJ-S (`Aarch32Isa::V5TEJ`) multi-block loop combining native-compiled
    //    `CLZ`, ALU, loads/stores, and `QADD` (`CPSR.Q` frontier exit) -> `SVC #0`:
    let a32_code: Vec<u8> = [
        0xE16F_2F13u32, // 0x00: clz  r2, r3
        0xE083_3102,    // 0x04: add  r3, r3, r2, lsl #2
        0xE581_3000,    // 0x08: str  r3, [r1]
        0xE591_6000,    // 0x0C: ldr  r6, [r1]
        0xE106_3052,    // 0x10: qadd r3, r2, r6 (sets CPSR.Q -> frontier fallback!)
        0xE254_4001,    // 0x14: subs r4, r4, #1
        0x1AFF_FFF8,    // 0x18: bne  0x00
        0xEF00_0000,    // 0x1C: svc  #0
    ]
    .iter()
    .flat_map(|w| w.to_le_bytes())
    .collect();

    let mut jit = A32UserCpu::with_isa(&two_page_space(&a32_code), Aarch32Isa::V5TEJ);
    let mut interp = A32UserCpu::with_isa(&two_page_space(&a32_code), Aarch32Isa::V5TEJ);
    interp.set_jit(false);
    for cpu in [&mut jit, &mut interp] {
        cpu.set_pc(CODE);
        let c = cpu.core_mut();
        c.regs[1] = DATA as u32;
        c.regs[3] = 0x1357_9BDF;
        c.regs[4] = 80;
    }
    let je = loop {
        match jit.run(64) {
            A32Exit::Yield => continue,
            e => break e,
        }
    };
    let ie = loop {
        match interp.run(64) {
            A32Exit::Yield => continue,
            e => break e,
        }
    };
    assert_eq!(je, ie);
    assert_eq!(jit.core().regs, interp.core().regs);
    assert_eq!(jit.core().cpsr.to_u32(), interp.core().cpsr.to_u32());

    // 2. Thumb-1 (`Aarch32Isa::V4T`) loop with split 2-byte `BL` (`T16_BL_PREFIX` + `T16_BL_SUFFIX`):
    //    0x00: bl +0x10 (prefix 0xF000, suffix 0xF806 -> PC+4=0x04, +0x0C = 0x10)
    //    0x04: subs r4, #1 (0x3C01)
    //    0x06: bne  0x00   (0xD1FB: PC+4=0x0A, -10 = 0x00 -> -5 = 0xFB)
    //    0x08: svc  #0     (0xDF00)
    //    0x0A: nop pad     (0x46C0 = mov r8, r8)
    //    0x0C: nop pad     (0x46C0)
    //    0x0E: nop pad     (0x46C0)
    //    0x10: adds r3, #7 (0x3307)
    //    0x12: bx   lr     (0x4770)
    let t1_code = halves(&[
        0xF000, 0xF806, 0x3C01, 0xD1FB, 0xDF00, 0x46C0, 0x46C0, 0x46C0, 0x3307, 0x4770,
    ]);
    let mut t_jit = A32UserCpu::with_isa(&two_page_space(&t1_code), Aarch32Isa::V4T);
    let mut t_int = A32UserCpu::with_isa(&two_page_space(&t1_code), Aarch32Isa::V4T);
    t_int.set_jit(false);
    for cpu in [&mut t_jit, &mut t_int] {
        cpu.core_mut().cpsr.t = true;
        cpu.set_pc(CODE);
        cpu.core_mut().regs[3] = 100;
        cpu.core_mut().regs[4] = 50;
    }
    let tje = loop {
        match t_jit.run(64) {
            A32Exit::Yield => continue,
            e => break e,
        }
    };
    let tie = loop {
        match t_int.run(64) {
            A32Exit::Yield => continue,
            e => break e,
        }
    };
    assert_eq!(tje, tie);
    assert_eq!(t_jit.core().regs, t_int.core().regs);
    assert_eq!(t_jit.core().regs[3], 100 + 50 * 7);

    // 3. Fail-closed rejection: ARMv6 `SXTH r0, r0` (`0xB200`) on `V4T` and Thumb state on `V4`
    //    must never execute natively and must return `A32Exit::Undefined` at `CODE`!
    let sxth_code = halves(&[0xB200, 0xDF00]);
    let mut v4t_bad = A32UserCpu::with_isa(&two_page_space(&sxth_code), Aarch32Isa::V4T);
    v4t_bad.core_mut().cpsr.t = true;
    v4t_bad.set_pc(CODE);
    assert!(matches!(
        v4t_bad.run(64),
        A32Exit::Undefined { pc, thumb: true, .. } if pc == CODE
    ));

    let mut v4_thumb = A32UserCpu::with_isa(&two_page_space(&t1_code), Aarch32Isa::V4);
    v4_thumb.core_mut().cpsr.t = true;
    v4_thumb.set_pc(CODE);
    assert!(matches!(
        v4_thumb.run(64),
        A32Exit::Undefined { pc, thumb: true, .. } if pc == CODE
    ));
}
