//! Comprehensive architectural unit tests for pre-ARMv6 (`ARMv4`..`ARMv5TEJ` / `ARM926EJ-S`)
//! decode, fail-closed ISA admission, Thumb-1 split `BL`/`BLX`, interworking (`SCTLR.L4`),
//! `ALUWritePC`, PSR field masks, `[Rn, +/-Rm, RRX]`, `PC + 8`/`12` pipeline offsets, and
//! `SCTLR.A = 0/1` unaligned rotation & alignment faults (`ARM DDI 0100I`, `ARM DDI 0198E`).

use crate::config::Aarch32Isa;
use crate::isa::arm::ExecutionState;
use crate::isa::arm::aarch32::cpu::{ArmMemory, Armv7Cpu, FlatMemory, MemoryError, ProcessorMode};
use crate::isa::arm::aarch32::instructions::{ExceptionType, ExecResult, Executor};
use crate::isa::arm::aarch32::profile::Aarch32CoreProfile;
use crate::isa::arm::decoder::{Aarch32Decoder, Decoder, Mnemonic, ThumbDecoder};

fn make_cpu_for(isa: Aarch32Isa, pc: u32) -> Armv7Cpu {
    let mut cpu = Armv7Cpu::new();
    cpu.configure_isa(isa);
    cpu.regs[15] = pc;
    cpu
}

fn make_mem() -> FlatMemory {
    FlatMemory::new(0x10000, 0)
}

fn step_a32(cpu: &mut Armv7Cpu, mem: &mut FlatMemory, raw: u32) -> ExecResult {
    let insn = Aarch32Decoder::decode(raw).expect("decode A32");
    let res = Executor::new(cpu, mem).execute(&insn);
    match &res {
        ExecResult::Continue => cpu.regs[15] = cpu.regs[15].wrapping_add(4),
        ExecResult::Branch(target) => cpu.regs[15] = *target,
        _ => {}
    }
    res
}

fn step_t16(cpu: &mut Armv7Cpu, mem: &mut FlatMemory, hw: u16, isa: Aarch32Isa) -> ExecResult {
    cpu.cpsr.t = true;
    let insn = ThumbDecoder::decode_thumb1_16bit(hw, isa).expect("decode T16");
    let res = Executor::new(cpu, mem).execute(&insn);
    match &res {
        ExecResult::Continue => cpu.regs[15] = cpu.regs[15].wrapping_add(2),
        ExecResult::Branch(target) => cpu.regs[15] = *target,
        _ => {}
    }
    res
}

#[test]
fn pre_v6_fail_closed_admission_matrix_enforces_exact_isa_tiers() {
    let mut mem = make_mem();

    // BX r0 (0xE12F_FF10): Undefined on ARMv4, admitted on ARMv4T+.
    {
        let mut v4 = make_cpu_for(Aarch32Isa::V4, 0x1000);
        v4.regs[0] = 0x2000;
        assert!(matches!(
            step_a32(&mut v4, &mut mem, 0xE12F_FF10),
            ExecResult::Undefined
        ));

        let mut v4t = make_cpu_for(Aarch32Isa::V4T, 0x1000);
        v4t.regs[0] = 0x2001;
        assert!(matches!(
            step_a32(&mut v4t, &mut mem, 0xE12F_FF10),
            ExecResult::Branch(0x2000)
        ));
        assert!(v4t.cpsr.t);
    }

    // CLZ r0, r1 (0xE16F_0F11), BLX r2 (0xE12F_FF32), BKPT #0 (0xE120_0070), BLX #0 (0xFA00_0000):
    // Undefined on V4/V4T, admitted on V5T+.
    for isa in [Aarch32Isa::V4, Aarch32Isa::V4T] {
        for raw in [0xE16F_0F11, 0xE12F_FF32, 0xE120_0070, 0xFA00_0000] {
            let mut cpu = make_cpu_for(isa, 0x1000);
            cpu.regs[1] = 0x00F0_0000;
            cpu.regs[2] = 0x2001;
            assert!(
                matches!(step_a32(&mut cpu, &mut mem, raw), ExecResult::Undefined),
                "{isa:?} must reject {raw:#010x}"
            );
        }
    }
    {
        let mut v5t = make_cpu_for(Aarch32Isa::V5T, 0x1000);
        v5t.regs[1] = 0x0080_0000;
        assert!(matches!(
            step_a32(&mut v5t, &mut mem, 0xE16F_0F11),
            ExecResult::Continue
        ));
        assert_eq!(v5t.regs[0], 8);

        // Conditional BKPT (0x0120_0070, EQ) is UNDEFINED on pre-v6 even when EQ fails (Z=0).
        v5t.cpsr.z = false;
        assert!(matches!(
            step_a32(&mut v5t, &mut mem, 0x0120_0070),
            ExecResult::Undefined
        ));
        // Unconditional AL BKPT raises Breakpoint.
        assert!(matches!(
            step_a32(&mut v5t, &mut mem, 0xE120_0075),
            ExecResult::Exception(ExceptionType::Breakpoint(5))
        ));
    }

    // ARMv5TE additions: QADD r0, r1, r2 (0xE102_0051), SMLABB r0, r1, r2, r3 (0xE100_3281),
    // LDRD r0, r1, [r4] (0xE1C4_00D0), PLD [r4] (0xF554_F000).
    // Rejected on V5T, admitted on V5TE and V5TEJ.
    for raw in [0xE102_0051, 0xE100_3281, 0xE1C4_00D0, 0xF554_F000] {
        let mut v5t = make_cpu_for(Aarch32Isa::V5T, 0x1000);
        v5t.regs[4] = 0x2000;
        assert!(
            matches!(step_a32(&mut v5t, &mut mem, raw), ExecResult::Undefined),
            "V5T must reject {raw:#010x}"
        );
    }
    {
        let mut v5te = make_cpu_for(Aarch32Isa::V5TE, 0x1000);
        v5te.regs[1] = 0x7FFF_FFFF;
        v5te.regs[2] = 10;
        assert!(matches!(
            step_a32(&mut v5te, &mut mem, 0xE102_0051),
            ExecResult::Continue
        ));
        assert_eq!(v5te.regs[0], 0x7FFF_FFFF);
        assert!(v5te.cpsr.q);

        // PLD [r4] executes as NOP on V5TE, while PLI (0xF454_F000) and PLDW (0xF514_F000) fault!
        v5te.regs[4] = 0x2000;
        assert!(matches!(
            step_a32(&mut v5te, &mut mem, 0xF554_F000),
            ExecResult::Continue
        ));
        assert!(matches!(
            step_a32(&mut v5te, &mut mem, 0xF454_F000),
            ExecResult::Undefined
        ));
        assert!(matches!(
            step_a32(&mut v5te, &mut mem, 0xF514_F000),
            ExecResult::Undefined
        ));

        // Odd-Rt LDRD (Rt=1: 0xE1C4_10D0) is UNDEFINED per ARM DDI 0100I §A3.14.2.
        assert!(matches!(
            step_a32(&mut v5te, &mut mem, 0xE1C4_10D0),
            ExecResult::Undefined
        ));
    }

    // BXJ r3 (0xE12F_FF23): rejected on V4..=V5TE and XScale, admitted on V5TEJ (ARM926EJ-S).
    for isa in [
        Aarch32Isa::V4,
        Aarch32Isa::V4T,
        Aarch32Isa::V5T,
        Aarch32Isa::V5TE,
        Aarch32Isa::Xscale,
    ] {
        let mut cpu = make_cpu_for(isa, 0x1000);
        cpu.regs[3] = 0x3001;
        assert!(
            matches!(
                step_a32(&mut cpu, &mut mem, 0xE12F_FF23),
                ExecResult::Undefined
            ),
            "{isa:?} must reject BXJ"
        );
    }
    {
        let mut arm926 = make_cpu_for(Aarch32Isa::V5TEJ, 0x1000);
        arm926.regs[3] = 0x3001;
        assert!(matches!(
            step_a32(&mut arm926, &mut mem, 0xE12F_FF23),
            ExecResult::Branch(0x3000)
        ));
        assert!(arm926.cpsr.t);
    }

    // Post-ARMv5 instructions (REV, SXTH, UBFX, MOVW, LDREX, DMB, CPS, RFE, SDIV, VADD.F32)
    // must be rejected on ARM926EJ-S (soft-float), while conditional undefined with failing
    // condition (e.g. CLZNE on V4T when Z=1) executes as NOP per ARM DDI 0100I §A3.2.1.
    for raw in [
        0xE6BF_0F31, // REV r0, r1 (ARMv6)
        0xE6BF_0071, // SXTH r0, r1 (ARMv6)
        0xE7E7_0251, // UBFX r0, r1, #4, #8 (ARMv6T2)
        0xE301_0234, // MOVW r0, #0x1234 (ARMv6T2)
        0xE191_0F9F, // LDREX r0, [r1] (ARMv6)
        0xF57F_F05F, // DMB sy (ARMv7)
        0xF108_0080, // CPSIE i (ARMv6)
        0xF89D_0A00, // RFEIA sp (ARMv6)
        0xE710_F211, // SDIV r0, r1, r2 (ARMv7VE)
        0xEE30_0A01, // VADD.F32 s0, s0, s2 (VFP absent)
        0xEE10_0A10, // VMRS r0, FPSID (VFP absent in Supervisor mode!)
        0xEE10_0410, // MRC p4, 0, r0, c0, c0, 0 (unattached coproc in Supervisor mode!)
    ] {
        let mut arm926 = make_cpu_for(Aarch32Isa::V5TEJ, 0x1000);
        assert!(
            matches!(step_a32(&mut arm926, &mut mem, raw), ExecResult::Undefined),
            "ARM926EJ-S must reject {raw:#010x}"
        );
    }

    // Predicate-first rule: CLZNE r0, r1 (0x116F_0F11) on ARMv4 with Z=1 executes as NOP.
    {
        let mut v4 = make_cpu_for(Aarch32Isa::V4, 0x1000);
        v4.cpsr.z = true;
        assert!(matches!(
            step_a32(&mut v4, &mut mem, 0x116F_0F11),
            ExecResult::Continue
        ));
        assert_eq!(v4.regs[15], 0x1004);
    }

    // Pre-v6 A32 0xE320_F003 (WFI in ARMv6K+) is MSR CPSR_none, #3 -> Continue (does NOT halt);
    // Thumb-1 0xBF00 (NOP in ARMv6T2+) is UNDEFINED.
    {
        let mut arm926 = make_cpu_for(Aarch32Isa::V5TEJ, 0x1000);
        assert!(matches!(
            step_a32(&mut arm926, &mut mem, 0xE320_F003),
            ExecResult::Continue
        ));
        assert!(matches!(
            step_t16(&mut arm926, &mut mem, 0xBF00, Aarch32Isa::V5TEJ),
            ExecResult::Undefined
        ));
    }
}

#[test]
fn pre_v6_interworking_l4_and_alu_write_pc_obey_arm_ddi_0100i() {
    let mut mem = make_mem();
    mem.write_word(0x2000, 0x3003).unwrap(); // odd target with bit 1 also set

    // 1. LDR pc, [r0] (0xE590_F000):
    // - V4 & V4T: does NOT interwork; stays in ARM (T=0) and masks & !3 -> 0x3000.
    for isa in [Aarch32Isa::V4, Aarch32Isa::V4T] {
        let mut cpu = make_cpu_for(isa, 0x1000);
        cpu.regs[0] = 0x2000;
        let res = step_a32(&mut cpu, &mut mem, 0xE590_F000);
        assert!(matches!(res, ExecResult::Branch(0x3000)));
        assert!(!cpu.cpsr.t);
    }

    // - V5TEJ with SCTLR.L4 == 0: interworks to Thumb (T=1) and masks & !1 -> 0x3002.
    {
        let mut arm926 = make_cpu_for(Aarch32Isa::V5TEJ, 0x1000);
        arm926.regs[0] = 0x2000;
        let res = step_a32(&mut arm926, &mut mem, 0xE590_F000);
        assert!(matches!(res, ExecResult::Branch(0x3002)));
        assert!(arm926.cpsr.t);
    }

    // - V5TEJ with SCTLR.L4 == 1: disables load-PC interworking -> stays ARM (T=0), masks & !3 -> 0x3000!
    {
        let mut arm926 = make_cpu_for(Aarch32Isa::V5TEJ, 0x1000);
        arm926.cp15.sctlr.set_l4(true);
        arm926.regs[0] = 0x2000;
        let res = step_a32(&mut arm926, &mut mem, 0xE590_F000);
        assert!(matches!(res, ExecResult::Branch(0x3000)));
        assert!(!arm926.cpsr.t);
    }

    // 2. MOV pc, r0 (0xE1A0_F000) in ARM state:
    // Never interworks on ANY pre-v6 core (even ARM926EJ-S with L4=0), masks & !3 -> 0x3000.
    for isa in [
        Aarch32Isa::V4,
        Aarch32Isa::V4T,
        Aarch32Isa::V5T,
        Aarch32Isa::V5TE,
        Aarch32Isa::V5TEJ,
    ] {
        let mut cpu = make_cpu_for(isa, 0x1000);
        cpu.regs[0] = 0x3003;
        let res = step_a32(&mut cpu, &mut mem, 0xE1A0_F000);
        assert!(matches!(res, ExecResult::Branch(0x3000)));
        assert!(!cpu.cpsr.t);
    }

    // 3. ORRS pc, lr, #0 (0xE39E_F000) exception return restores SPSR masked by psr_implemented_mask:
    {
        let mut v4 = make_cpu_for(Aarch32Isa::V4, 0x1000);
        v4.spsr_svc = crate::isa::arm::aarch32::cpu::Psr::from_u32(
            0xF80F_0330, // NZCV + Q + GE + E + A + T + User
        );
        v4.regs[14] = 0x4003;
        let res = step_a32(&mut v4, &mut mem, 0xE39E_F000);
        assert!(matches!(res, ExecResult::Branch(0x4000)));
        assert_eq!(v4.cpsr.mode, ProcessorMode::User as u8);
        assert!(v4.cpsr.n && v4.cpsr.z && v4.cpsr.c && v4.cpsr.v);
        // V4 clamps unimplemented Q, GE, E, A, T to zero!
        assert!(!v4.cpsr.q);
        assert_eq!(v4.cpsr.ge, 0);
        assert!(!v4.cpsr.e && !v4.cpsr.a && !v4.cpsr.t);
    }
}

#[test]
fn thumb1_split_16bit_bl_and_blx_execute_independently_and_at_page_end() {
    let mut mem = make_mem();

    // 1. Two-step split BL at 0x1000 -> 0x1208:
    // PC_read at 0x1000 is 0x1004; offset = +0x204 -> prefix imm11 = 0, suffix imm11 = 0x102 (0xF902).
    {
        let mut cpu = make_cpu_for(Aarch32Isa::V4T, 0x1000);
        assert!(matches!(
            step_t16(&mut cpu, &mut mem, 0xF000, Aarch32Isa::V4T),
            ExecResult::Continue
        ));
        // Intermediate state after prefix: PC = 0x1002, LR = 0x1004 (interruptible!).
        assert_eq!(cpu.regs[15], 0x1002);
        assert_eq!(cpu.regs[14], 0x1004);

        assert!(matches!(
            step_t16(&mut cpu, &mut mem, 0xF902, Aarch32Isa::V4T),
            ExecResult::Branch(0x1208)
        ));
        assert_eq!(cpu.regs[15], 0x1208);
        assert_eq!(cpu.regs[14], 0x1005);
        assert!(cpu.cpsr.t);
    }

    // 2. Two-step split BLX(1) from halfword-misaligned address 0x1002 -> ARM target 0x1100:
    // Prefix at 0x1002 -> PC_read = 0x1006. Suffix 0xE87E (imm11 = 0x7E -> +0xFC):
    // (0x1006 + 0xFC) & !3 = 0x1102 & !3 = 0x1100, T = 0, LR = 0x1006 | 1 = 0x1007.
    {
        let mut arm926 = make_cpu_for(Aarch32Isa::V5TEJ, 0x1002);
        assert!(matches!(
            step_t16(&mut arm926, &mut mem, 0xF000, Aarch32Isa::V5TEJ),
            ExecResult::Continue
        ));
        assert_eq!(arm926.regs[14], 0x1006);
        assert!(matches!(
            step_t16(&mut arm926, &mut mem, 0xE87E, Aarch32Isa::V5TEJ),
            ExecResult::Branch(0x1100)
        ));
        assert!(!arm926.cpsr.t);
        assert_eq!(arm926.regs[14], 0x1007);
    }

    // 3. Odd BLX suffix 0xE801 is UNDEFINED on V5TEJ, and even 0xE800 is UNDEFINED on V4T.
    {
        let mut arm926 = make_cpu_for(Aarch32Isa::V5TEJ, 0x1000);
        assert!(matches!(
            step_t16(&mut arm926, &mut mem, 0xE801, Aarch32Isa::V5TEJ),
            ExecResult::Undefined
        ));
        let mut v4t = make_cpu_for(Aarch32Isa::V4T, 0x1000);
        assert!(matches!(
            step_t16(&mut v4t, &mut mem, 0xE800, Aarch32Isa::V4T),
            ExecResult::Undefined
        ));
    }

    // 4. Decoder::decode_for_isa consumes ONLY 2 bytes for 0xF000 at end of slice (page boundary).
    {
        let dec = Decoder::new(ExecutionState::Thumb);
        let insn = dec
            .decode_for_isa(&0xF000u16.to_le_bytes(), Aarch32Isa::V5TEJ)
            .expect("2-byte Thumb-1 prefix at page boundary must not demand 4 bytes");
        assert_eq!(insn.mnemonic, Mnemonic::T16_BL_PREFIX);
        assert_eq!(insn.size, 2);
    }
}

#[test]
fn pre_v6_unaligned_rotation_and_sctlr_a_faults_match_arm926_hardware() {
    let mut mem = make_mem();
    mem.write_word(0x2000, 0x1122_3344).unwrap();
    mem.write_word(0x2004, 0x5566_7788).unwrap();

    // 1. SCTLR.A == 0: LDR rotates right by (addr & 3) * 8.
    for (offset, expected) in [
        (0, 0x1122_3344),
        (1, 0x4411_2233),
        (2, 0x3344_1122),
        (3, 0x2233_4411),
    ] {
        let mut cpu = make_cpu_for(Aarch32Isa::V5TEJ, 0x1000);
        cpu.regs[1] = 0x2000 + offset;
        assert!(matches!(
            step_a32(&mut cpu, &mut mem, 0xE591_0000), // LDR r0, [r1]
            ExecResult::Continue
        ));
        assert_eq!(cpu.regs[0], expected, "LDR rotation at +{offset}");
    }

    // 2. SCTLR.A == 0: SWP rotates read word and writes aligned word.
    {
        let mut cpu = make_cpu_for(Aarch32Isa::V5TEJ, 0x1000);
        cpu.regs[1] = 0x2001;
        cpu.regs[2] = 0xDEAD_BEEF;
        assert!(matches!(
            step_a32(&mut cpu, &mut mem, 0xE101_0092), // SWP r0, r2, [r1]
            ExecResult::Continue
        ));
        assert_eq!(cpu.regs[0], 0x4411_2233);
        assert_eq!(mem.read_word(0x2000).unwrap(), 0xDEAD_BEEF);
        mem.write_word(0x2000, 0x1122_3344).unwrap();
    }

    // 3. SCTLR.A == 0: LDRH at +1 rotates 16-bit halfword by 8 bits; LDRSH at +1 sign-extends odd byte.
    {
        mem.write_halfword(0x2010, 0x89AB).unwrap();
        let mut cpu = make_cpu_for(Aarch32Isa::V5TEJ, 0x1000);
        cpu.regs[1] = 0x2011;
        assert!(matches!(
            step_a32(&mut cpu, &mut mem, 0xE1D1_00B0), // LDRH r0, [r1]
            ExecResult::Continue
        ));
        assert_eq!(cpu.regs[0], 0xAB00_0089);

        assert!(matches!(
            step_a32(&mut cpu, &mut mem, 0xE1D1_00F0), // LDRSH r0, [r1]
            ExecResult::Continue
        ));
        assert_eq!(cpu.regs[0], 0xFFFF_FF89);
    }

    // 4. SCTLR.A == 0: LDMIA r1!, {r2, r3} at 0x2002 aligns memory to 0x2000..0x2008 while r1 becomes 0x200A.
    {
        let mut cpu = make_cpu_for(Aarch32Isa::V5TEJ, 0x1000);
        cpu.regs[1] = 0x2002;
        assert!(matches!(
            step_a32(&mut cpu, &mut mem, 0xE8B1_000C), // LDMIA r1!, {r2, r3}
            ExecResult::Continue
        ));
        assert_eq!(cpu.regs[2], 0x1122_3344);
        assert_eq!(cpu.regs[3], 0x5566_7788);
        assert_eq!(cpu.regs[1], 0x200A);
    }

    // 5. SCTLR.A == 1: unaligned LDR/LDRH/LDRD fault with DFSR=0x01, DFAR=addr BEFORE base writeback!
    {
        let mut cpu = make_cpu_for(Aarch32Isa::V5TEJ, 0x1000);
        cpu.cp15.sctlr.set_a(true);
        cpu.regs[1] = 0x2001;
        // LDR r0, [r1, #4]! -> address = 0x2005; r1 must stay 0x2001!
        let res = step_a32(&mut cpu, &mut mem, 0xE5B1_0004);
        assert_eq!(
            format!("{res:?}"),
            format!(
                "{:?}",
                ExecResult::MemoryFault(MemoryError::Unaligned(0x2005))
            )
        );
        assert_eq!(cpu.regs[1], 0x2001);
        assert_eq!(cpu.cp15.dfsr, 0x01);
        assert_eq!(cpu.cp15.dfar, 0x2005);

        // LDRD r2, r3, [r4] at 0x2004 (% 8 == 4) faults when SCTLR.A == 1!
        cpu.regs[4] = 0x2004;
        let res_ldrd = step_a32(&mut cpu, &mut mem, 0xE1C4_20D0);
        assert!(matches!(
            res_ldrd,
            ExecResult::MemoryFault(MemoryError::Unaligned(0x2004))
        ));
        assert_eq!(cpu.cp15.dfar, 0x2004);
    }
}

#[test]
fn ldst_rrx_offset_and_pipeline_pc_offset_12_work_exactly() {
    let mut mem = make_mem();
    mem.write_word(0x2004, 0xCAFE_BABE).unwrap();

    // 1. LDR r0, [r1, r2, RRX] (0xE791_0062) uses CPSR.C as bit 31 of the shifted offset!
    // 0x8000_2000 + ((8 >> 1) | (1 << 31)) = 0x8000_2000 + 0x8000_0004 = 0x0000_2004 (mod 2^32).
    {
        let mut cpu = make_cpu_for(Aarch32Isa::V5TEJ, 0x1000);
        cpu.regs[1] = 0x8000_2000;
        cpu.regs[2] = 8;
        cpu.cpsr.c = true;
        assert!(matches!(
            step_a32(&mut cpu, &mut mem, 0xE791_0062),
            ExecResult::Continue
        ));
        assert_eq!(cpu.regs[0], 0xCAFE_BABE);
    }

    // 2. Strict 3-stage pipeline PC+12 profile option on STR pc and register-shifted R15:
    {
        let mut cpu = Armv7Cpu::new();
        cpu.configure_core_profile(Aarch32CoreProfile::armv4t_ti925t().with_pc_offset_12());
        cpu.regs[15] = 0x1000;
        cpu.regs[1] = 0x3000;
        // STR pc, [r1] (0xE581_F000) -> stores 0x100C
        assert!(matches!(
            step_a32(&mut cpu, &mut mem, 0xE581_F000),
            ExecResult::Continue
        ));
        assert_eq!(mem.read_word(0x3000).unwrap(), 0x100C);

        // ADD r0, pc, r2, LSL r3 (0xE08F_0312) at 0x1004 with r2=0, r3=0 -> 0x1004 + 12 = 0x1010
        cpu.regs[2] = 0;
        cpu.regs[3] = 0;
        assert!(matches!(
            step_a32(&mut cpu, &mut mem, 0xE08F_0312),
            ExecResult::Continue
        ));
        assert_eq!(cpu.regs[0], 0x1010);
    }
}

#[test]
fn reconfiguring_profiles_rebinds_id_and_coprocessor_state() {
    let mut cpu = make_cpu_for(Aarch32Isa::V5TEJ, 0x1000);
    cpu.regs[0] = 42;
    cpu.jazelle.jmcr = 1;
    assert!(matches!(
        step_a32(&mut cpu, &mut make_mem(), 0xec51_0f0e),
        ExecResult::Undefined
    ));
    for isa in [
        Aarch32Isa::V7A,
        Aarch32Isa::Iwmmxt2,
        Aarch32Isa::V6K,
        Aarch32Isa::V8A32,
    ] {
        cpu.configure_isa(isa);
        let fresh = make_cpu_for(isa, 0x1000);
        assert_eq!(cpu.regs[0], 42);
        assert_eq!(cpu.cp15.midr, fresh.cp15.midr);
        assert_eq!(cpu.cp15.ctr, fresh.cp15.ctr);
        assert_eq!(cpu.cp15.sctlr.bits(), fresh.cp15.sctlr.bits());
        assert_eq!(cpu.cp15.id_pfr0, fresh.cp15.id_pfr0);
        assert_eq!(cpu.cp15.id_pfr1, fresh.cp15.id_pfr1);
        assert_eq!(cpu.vfp.fpsid, fresh.vfp.fpsid);
        assert_eq!(cpu.vfp.mvfr1, fresh.vfp.mvfr1);
        assert_eq!(cpu.jazelle, fresh.jazelle);
        assert_eq!(cpu.xscale, fresh.xscale);
        assert_eq!(cpu.tcm, fresh.tcm);
    }
}
