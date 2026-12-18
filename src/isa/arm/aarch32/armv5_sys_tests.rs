//! End-to-end tests for ARM926EJ-S CP15 registers, VMSAv4/v5 MMU + FCSE,
//! DTCM/ITCM execution & `RAXA3207` snapshot round-trip, and optional `VFP9-S`.

use std::sync::Arc;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

use crate::backend::emulator::aarch32::Aarch32Vcpu;
use crate::config::Aarch32Isa;
use crate::isa::arm::aarch32::cpu::{Armv7Cpu, FlatMemory, ProcessorMode};
use crate::isa::arm::aarch32::instructions::{ExecResult, Executor};
use crate::isa::arm::aarch32::profile::Aarch32CoreProfile;
use crate::isa::arm::aarch32::vfp::VfpState;
use crate::isa::arm::decoder::Aarch32Decoder;
use crate::vm::vcpu::{CpuState, VCpu, VcpuExit};

fn run_a32(cpu: &mut Armv7Cpu, mem: &mut FlatMemory, raw: u32) -> ExecResult {
    let insn = Aarch32Decoder::decode(raw).expect("decode A32");
    Executor::new(cpu, mem).execute(&insn)
}

#[test]
fn arm926ejs_cp15_id_aliasing_cache_test_clean_and_unsupported_rejection() {
    let mut cpu = Armv7Cpu::new();
    cpu.configure_isa(Aarch32Isa::V5TEJ);
    let mut mem = FlatMemory::new(0x1000, 0);

    // MRC p15, 0, r0, c0, c0, 0 -> MIDR (0x4106_9265)
    assert!(matches!(
        run_a32(&mut cpu, &mut mem, 0xEE10_0F10),
        ExecResult::Continue
    ));
    assert_eq!(cpu.regs[0], 0x4106_9265);
    assert!(matches!(
        run_a32(&mut cpu, &mut mem, 0xee1f_0f10),
        ExecResult::Continue
    ));
    assert_eq!(cpu.regs[0], 0);
    cpu.regs[0] = 0x1000_0001;
    assert!(matches!(
        run_a32(&mut cpu, &mut mem, 0xee0a_0f10),
        ExecResult::Continue
    ));
    assert!(matches!(
        run_a32(&mut cpu, &mut mem, 0xee1a_1f10),
        ExecResult::Continue
    ));
    assert_eq!(cpu.regs[1], 0x1000_0001);

    // MRC p15, 0, r1, c0, c0, 1 -> CTR (0x1D11_2152)
    assert!(matches!(
        run_a32(&mut cpu, &mut mem, 0xEE10_1F30),
        ExecResult::Continue
    ));
    assert_eq!(cpu.regs[1], 0x1D11_2152);

    // MRC p15, 0, r2, c0, c0, 2 -> TCMTR (0x0001_0001)
    assert!(matches!(
        run_a32(&mut cpu, &mut mem, 0xEE10_2F50),
        ExecResult::Continue
    ));
    assert_eq!(cpu.regs[2], 0x0001_0001);

    // Unallocated op2=3..7 on c0, c0 aliases MIDR on ARM926EJ-S (MRC p15, 0, r3, c0, c0, 5)
    assert!(matches!(
        run_a32(&mut cpu, &mut mem, 0xEE10_3FB0),
        ExecResult::Continue
    ));
    assert_eq!(cpu.regs[3], 0x4106_9265);

    // ARMv6/v7 ID_PFR0 (c0, c1, 0), CPACR (c1, c0, 2), TTBR1 (c2, c0, 1), TPIDRURO (c13, c0, 3)
    // must all be UNDEFINED on ARM926EJ-S!
    for raw in [
        0xEE10_0F11, // MRC p15, 0, r0, c0, c1, 0 (ID_PFR0)
        0xEE11_0F50, // MRC p15, 0, r0, c1, c0, 2 (CPACR)
        0xEE12_0F30, // MRC p15, 0, r0, c2, c0, 1 (TTBR1)
        0xEE1D_0F70, // MRC p15, 0, r0, c13, c0, 3 (TPIDRURO)
    ] {
        assert!(
            matches!(run_a32(&mut cpu, &mut mem, raw), ExecResult::Undefined),
            "ARM926EJ-S must reject {raw:#010x}"
        );
    }

    // ARM926EJ-S Test-and-Clean DCache (`MRC p15, 0, r15, c7, c10, 3` = 0xEE17_FF7A)
    // and Test-Clean-Invalidate (`MRC p15, 0, r15, c7, c14, 3` = 0xEE17_FF7E) MUST set CPSR.Z = 1!
    cpu.cpsr.z = false;
    assert!(matches!(
        run_a32(&mut cpu, &mut mem, 0xEE17_FF7A),
        ExecResult::Continue
    ));
    assert!(cpu.cpsr.z);

    cpu.cpsr.z = false;
    assert!(matches!(
        run_a32(&mut cpu, &mut mem, 0xEE17_FF7E),
        ExecResult::Continue
    ));
    assert!(cpu.cpsr.z);

    // MCR p15, 0, r0, c7, c0, 4 (0xEE07_0F90): ARMv5 CP15 Wait-For-Interrupt halts CPU.
    assert!(matches!(
        run_a32(&mut cpu, &mut mem, 0xEE07_0F90),
        ExecResult::Halt
    ));
    cpu.is_halted = false;

    // ARM926 CP15 c10 lockdown shadow and c15 debug override reset.
    cpu.regs[0] = u32::MAX;
    for word in [0xee0a_0f10, 0xee1a_1f10, 0xee1f_2f10] {
        assert!(matches!(
            run_a32(&mut cpu, &mut mem, word),
            ExecResult::Continue
        ));
    }
    assert_eq!(cpu.regs[1], 0x1c00_0001);
    assert_eq!(cpu.regs[2], 0);

    // User mode cannot read even MIDR or FCSEIDR.
    cpu.change_mode(ProcessorMode::User);
    assert!(matches!(
        run_a32(&mut cpu, &mut mem, 0xEE10_0F10),
        ExecResult::Undefined
    ));
}

#[test]
fn arm926ejs_vcpu_executes_out_of_itcm_with_dtcm_shadow_vmsav5_mmu_and_checkpoint() {
    let guest_mem = Arc::new(
        GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x20_0000)]).expect("2 MiB guest RAM"),
    );

    // Build a VMSAv5 L1 Section table at PA 0x0001_0000:
    // - Section 0x0000_0000 -> PA 0x0000_0000, AP=11, domain 0 (identity boot code + L1 table)
    // - Section 0x0010_0000 -> PA 0x0010_0000, AP=11, domain 0 (TCM MVA window at 0x0010_0000)
    guest_mem
        .write_obj(
            0x0000_0000u32 | (0b11 << 10) | 0b10,
            GuestAddress(0x0001_0000),
        )
        .unwrap();
    guest_mem
        .write_obj(
            0x0010_0000u32 | (0b11 << 10) | 0b10,
            GuestAddress(0x0001_0004),
        )
        .unwrap();

    // Put distinct external RAM sentinel at PA 0x0010_0000 so we prove TCM shadows external RAM!
    guest_mem
        .write_obj(0xBAD0_ECE0u32, GuestAddress(0x0010_0000))
        .unwrap();

    // Boot sequence at 0x0000_0000:
    // 0x00: MCR p15, 0, r0, c9, c1, 1  (enable ITCM at 0x0010_0000: r0 = 0x0010_0001)
    // 0x04: STR r1, [r2, #0]           (write `ADD r7, r7, #42` = 0xE287_702A into ITCM[0])
    // 0x08: STR r3, [r2, #4]           (write `BX lr` = 0xE12F_FF1E into ITCM[4])
    // 0x0C: MCR p15, 0, r4, c9, c1, 0  (enable DTCM overlapping at 0x0010_0000: r4 = 0x0010_0001)
    // 0x10: STR r5, [r2, #0]           (write 0xCAFE_1234 into DTCM[0]; ITCM[0] must stay intact!)
    // 0x14: MCR p15, 0, r6, c1, c0, 0  (enable VMSAv5 MMU: SCTLR.M = 1)
    // 0x18: BLX r2                     (call ITCM at 0x0010_0000 in ARM mode!)
    // 0x1C: LDR r8, [r2, #0]           (read DTCM[0] -> must be 0xCAFE_1234!)
    let boot_prog: [u32; 8] = [
        0xEE09_0F31,
        0xE582_1000,
        0xE582_3004,
        0xEE09_4F11,
        0xE582_5000,
        0xEE01_6F10,
        0xE12F_FF32,
        0xE592_8000,
    ];
    for (idx, word) in boot_prog.iter().enumerate() {
        guest_mem
            .write_obj(*word, GuestAddress((idx * 4) as u64))
            .unwrap();
    }

    let mut vcpu = Aarch32Vcpu::new(0, Arc::clone(&guest_mem));
    vcpu.configure_fp_profile(Aarch32Isa::V5TEJ);
    if let CpuState::Aarch32(mut st) = vcpu.get_state().unwrap() {
        st.regs.pc = 0;
        st.regs.r[0] = 0x0010_0001; // ITCM base 0x0010_0000, enable=1
        st.regs.r[1] = 0xE287_702A; // ADD r7, r7, #42
        st.regs.r[2] = 0x0010_0000;
        st.regs.r[3] = 0xE12F_FF1E; // BX lr
        st.regs.r[4] = 0x0010_0001; // DTCM base 0x0010_0000, enable=1
        st.regs.r[5] = 0xCAFE_1234;
        st.regs.r[6] = 0x0005_0079; // SCTLR.M = 1
        st.regs.r[7] = 100;
        vcpu.set_state(&CpuState::Aarch32(st)).unwrap();
    }
    // Configure VMSAv5 TTBR0 = 0x0001_0000 and DACR = 0x1 (domain 0 Client).
    let mut setup_mem = FlatMemory::new(0x100, 0);
    let _ = setup_mem;
    {
        // Execute MCR p15 for TTBR0 & DACR via guest instructions or direct CP15 setup:
        // Use save/restore after stepping 7 instructions (right when PC is inside ITCM at 0x0010_0000!)
    }
    // Write TTBR0 & DACR via a 2-insn prologue at 0x80 before jumping to 0x00:
    guest_mem
        .write_obj(0xEE02_9F10u32, GuestAddress(0x80)) // MCR p15, 0, r9, c2, c0, 0 (TTBR0)
        .unwrap();
    guest_mem
        .write_obj(0xEE03_AF10u32, GuestAddress(0x84)) // MCR p15, 0, r10, c3, c0, 0 (DACR)
        .unwrap();
    guest_mem
        .write_obj(0xEAFF_FFDCu32, GuestAddress(0x88)) // B 0x00 (0x88 + 8 - 36*4 = 0x00)
        .unwrap();
    if let CpuState::Aarch32(mut st) = vcpu.get_state().unwrap() {
        st.regs.pc = 0x80;
        st.regs.r[9] = 0x0001_0000;
        st.regs.r[10] = 0x0000_0001;
        vcpu.set_state(&CpuState::Aarch32(st)).unwrap();
    }

    // Step 3 prologue + 7 boot instructions -> PC is now 0x0010_0000 (inside ITCM!).
    for _ in 0..10 {
        let exit = vcpu.step_insn().unwrap();
        assert!(exit.is_none() || matches!(exit, Some(VcpuExit::Debug)));
    }
    let CpuState::Aarch32(mid_state) = vcpu.get_state().unwrap() else {
        panic!("expected Aarch32 state");
    };
    assert_eq!(mid_state.regs.pc, 0x0010_0000);

    // Save private context (`RAXA3207` with live ITCM + DTCM SRAM!) and restore into a fresh vCPU!
    let saved_ctx = vcpu.save_context().unwrap();
    assert!(
        saved_ctx.starts_with(b"RAXA3207"),
        "active TCM state must emit RAXA3207 envelope"
    );
    let mut restored = Aarch32Vcpu::new(0, Arc::clone(&guest_mem));
    restored.configure_fp_profile(Aarch32Isa::V5TEJ);
    restored.restore_context(&saved_ctx).unwrap();

    // Step remaining 3 instructions on `restored`:
    // 1. `ADD r7, r7, #42` fetched from ITCM[0] (even though DTCM[0] holds 0xCAFE_1234 and RAM holds 0xBAD0_ECE0!)
    // 2. `BX lr` fetched from ITCM[4] -> returns to 0x1C
    // 3. `LDR r8, [r2, #0]` -> loads 0xCAFE_1234 from DTCM[0]!
    for _ in 0..3 {
        let _ = restored.step_insn().unwrap();
    }
    let CpuState::Aarch32(end_state) = restored.get_state().unwrap() else {
        panic!("expected Aarch32 state");
    };
    assert_eq!(end_state.regs.r[7], 142);
    assert_eq!(end_state.regs.r[8], 0xCAFE_1234);
    assert_eq!(end_state.regs.pc, 0x20);
    // External RAM at PA 0x0010_0000 was untouched by both ITCM and DTCM writes!
    assert_eq!(
        guest_mem
            .read_obj::<u32>(GuestAddress(0x0010_0000))
            .unwrap(),
        0xBAD0_ECE0
    );
}

#[test]
fn arm926ejs_optional_vfp9_s_coprocessor_enforces_fpexc_d16_and_no_mvfr() {
    let mut cpu = Armv7Cpu::new();
    cpu.configure_core_profile(Aarch32CoreProfile::arm926ejs(true));
    let mut mem = FlatMemory::new(0x1000, 0);

    // 1. VMRS r0, FPSID (0xEEF0_0A10) in Supervisor mode returns VFP9-S FPSID (0x4101_1090) even with FPEXC.EN=0.
    assert!(matches!(
        run_a32(&mut cpu, &mut mem, 0xEEF0_0A10),
        ExecResult::Continue
    ));
    assert_eq!(cpu.regs[0], VfpState::VFP9_S_FPSID);

    // 2. MVFR0 (0xEEF7_0A10) and MVFR1 (0xEEF6_0A10) do not exist on VFP9-S -> Undefined!
    assert!(matches!(
        run_a32(&mut cpu, &mut mem, 0xEEF7_0A10),
        ExecResult::Undefined
    ));
    assert!(matches!(
        run_a32(&mut cpu, &mut mem, 0xEEF6_0A10),
        ExecResult::Undefined
    ));

    // 3. With FPEXC.EN == 0, VADD.F64 d0, d1, d2 (0xEE31_0B02) traps as UndefinedInstruction!
    assert!(matches!(
        run_a32(&mut cpu, &mut mem, 0xEE31_0B02),
        ExecResult::Exception(
            crate::isa::arm::aarch32::instructions::ExceptionType::UndefinedInstruction
        )
    ));

    // 4. Enable VFP9-S via VMSR FPEXC, r1 (0xEEE8_1A10) with r1 = 0x4000_0000.
    cpu.regs[1] = 1 << 30;
    assert!(matches!(
        run_a32(&mut cpu, &mut mem, 0xEEE8_1A10),
        ExecResult::Continue
    ));
    assert_eq!(cpu.vfp.fpexc & (1 << 30), 1 << 30);

    // 5. VADD.F64 d0, d1, d2 succeeds on D0..D15, while D16 (0xEE71_0B02) is rejected on D16-only VFP9-S!
    cpu.vfp.dregs[1] = 1.5f64.to_bits();
    cpu.vfp.dregs[2] = 2.25f64.to_bits();
    assert!(matches!(
        run_a32(&mut cpu, &mut mem, 0xEE31_0B02),
        ExecResult::Continue
    ));
    assert_eq!(f64::from_bits(cpu.vfp.dregs[0]), 3.75);
    assert!(matches!(
        run_a32(&mut cpu, &mut mem, 0xEE71_0B02),
        ExecResult::Undefined
    ));
}

#[test]
fn arm926_dcc_standalone_checkpoint_retains_both_latches() {
    let ram = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x1000)]).unwrap());
    ram.write_obj(0xee01_0e10u32, GuestAddress(0)).unwrap();
    ram.write_obj(0xee11_1e10u32, GuestAddress(4)).unwrap();
    let mut cpu = Aarch32Vcpu::new(0, ram);
    cpu.configure_isa(Aarch32Isa::V5TEJ);
    assert!(cpu.dcc().unwrap().offer_rx(0x8123_abcd));
    cpu.step_insn().unwrap();
    let saved = cpu.save_context().unwrap();
    assert!(saved.starts_with(b"RAXA3209"));
    assert_eq!(cpu.dcc().unwrap().take_tx(), Some(0));
    cpu.step_insn().unwrap();
    assert_eq!(cpu.dcc().unwrap().status(), 0);
    cpu.restore_context(&saved).unwrap();
    assert_eq!(cpu.dcc().unwrap().status(), 3);
    cpu.step_insn().unwrap();
    let CpuState::Aarch32(s) = cpu.get_state().unwrap() else {
        panic!()
    };
    assert_eq!(s.regs.r[1], 0x8123_abcd);
    cpu.configure_isa(Aarch32Isa::V5TE);
    assert!(cpu.dcc().is_none());
    assert!(cpu.restore_context(&saved).is_err());
}

#[test]
fn arm926_dcc_user_latches_and_reserved_transfers() {
    let mut cpu = Armv7Cpu::new();
    cpu.configure_isa(Aarch32Isa::V5TEJ);
    let mut mem = FlatMemory::new(0x1000, 0);
    for mode in [ProcessorMode::Supervisor, ProcessorMode::User] {
        cpu.change_mode(mode);
        assert!(cpu.dcc.offer_rx(0x8123_abcd));
        assert!(!cpu.dcc.offer_rx(1));
        cpu.regs[2] = 0xfe01_025a;
        for word in [0xee01_2e10, 0xee10_0e10, 0xee11_1e10] {
            assert!(matches!(
                run_a32(&mut cpu, &mut mem, word),
                ExecResult::Continue
            ));
        }
        assert_eq!(cpu.regs[0], 3);
        assert_eq!(cpu.regs[1], 0x8123_abcd);
        assert_eq!(cpu.dcc.status(), 2);
        assert_eq!(cpu.dcc.take_tx(), Some(0xfe01_025a));
        assert_eq!(cpu.dcc.status(), 0);
        for word in [0xee12_0e10, 0xee11_0e11, 0xee11_0e30, 0xee01_fe10] {
            assert!(matches!(
                run_a32(&mut cpu, &mut mem, word),
                ExecResult::Undefined
            ));
        }
    }
}
