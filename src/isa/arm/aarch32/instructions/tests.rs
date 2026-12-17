//! tests.rs

use super::*;
use crate::isa::arm::ExecutionState;
use crate::isa::arm::aarch32::cpu::{FlatMemory, MemoryError};

fn make_cpu() -> Armv7Cpu {
    Armv7Cpu::new()
}

fn make_mem() -> FlatMemory {
    FlatMemory::new(0x10000, 0)
}

fn make_insn(mnemonic: Mnemonic, raw: u32, sets_flags: bool) -> DecodedInsn {
    let mut insn = DecodedInsn::new(mnemonic, ExecutionState::Arm, raw, 4);
    if sets_flags {
        insn = insn.with_flags();
    }
    insn
}

fn a32_bitfield_raw(rd: u32, rn: u32, lsb: u32, top: u32) -> u32 {
    (rd << 12) | (lsb << 7) | (top << 16) | rn
}

fn cp15_transfer_raw(rt: u32, crn: u32, opc1: u32, crm: u32, opc2: u32) -> u32 {
    (opc1 << 21) | (crn << 16) | (rt << 12) | (15 << 8) | (opc2 << 5) | crm
}

fn rfe_raw(rn: u32, p: bool, u: bool, w: bool) -> u32 {
    ((p as u32) << 24) | ((u as u32) << 23) | ((w as u32) << 21) | (rn << 16)
}

fn srs_raw(mode: ProcessorMode, p: bool, u: bool, w: bool) -> u32 {
    ((p as u32) << 24) | ((u as u32) << 23) | ((w as u32) << 21) | mode as u32
}

fn legacy_fp_instruction(raw: u32, thumb: bool) -> DecodedInsn {
    use crate::isa::arm::decoder::{Aarch32Decoder, ThumbDecoder};

    if thumb {
        ThumbDecoder::decode_32bit(raw).unwrap()
    } else {
        Aarch32Decoder::decode(raw).unwrap()
    }
}

#[test]
fn armv7_d32dis_limits_scalar_operands_and_block_spans() {
    use crate::config::Aarch32Isa;

    const CPACR_WRITE: u32 = 0xee01_3f50; // MCR p15,0,R3,c1,c0,2.
    const ACCESS: u32 = 0xc0f0_0000; // ASEDIS, D32DIS, full CP10/11 access.
    let cases = [
        (0xee3f_fb0f, false), // VADD.F64 D15,D15,D15.
        (0xee70_0b00, true),  // VADD.F64 D16,D0,D0.
        (0xee30_0b80, true),  // VADD.F64 D0,D16,D0.
        (0xee30_0b20, true),  // VADD.F64 D0,D0,D16.
        (0xeeb7_fb08, false), // VMOV.F64 D15,#1.5.
        (0xec42_1b30, true),  // VMOV D16,R1,R2.
        (0xec52_1b30, true),  // VMOV R1,R2,D16.
        (0xee20_1b90, true),  // VMOV.32 D16[1],R1.
        (0xedc0_0b00, true),  // VSTR D16,[R0].
        (0xecb0_fb02, false), // VLDMIA R0!,{D15}.
        (0xecb0_fb04, true),  // VLDMIA R0!,{D15-D16}.
        (0xeca0_fb04, true),  // VSTMIA R0!,{D15-D16}.
    ];
    let mut mismatches = Vec::new();
    for isa in [
        Aarch32Isa::V7A,
        Aarch32Isa::V7ALpae,
        Aarch32Isa::V7AVirt,
        Aarch32Isa::V8A32,
    ] {
        for thumb in [false, true] {
            for (raw, high_register) in cases {
                let mut cpu = make_cpu();
                cpu.configure_fp_profile(isa);
                cpu.cpsr.t = thumb;
                cpu.regs[0] = 0x200;
                cpu.regs[3] = ACCESS;
                cpu.vfp.dregs.fill(0x3ff0_0000_0000_0000);
                let mut mem = make_mem();
                let mut exec = Executor::new(&mut cpu, &mut mem);
                assert!(matches!(
                    exec.execute(&legacy_fp_instruction(CPACR_WRITE, thumb)),
                    ExecResult::Continue
                ));
                let before = (exec.cpu.regs, exec.cpu.vfp.dregs, exec.cpu.vfp.fpscr.bits());
                let result = exec.execute(&legacy_fp_instruction(raw, thumb));
                let restricted = high_register && isa != Aarch32Isa::V8A32;
                if restricted {
                    if !matches!(
                        result,
                        ExecResult::Undefined
                            | ExecResult::Exception(ExceptionType::UndefinedInstruction)
                    ) {
                        mismatches.push(format!("{isa:?}, Thumb={thumb}, {raw:08x}: {result:?}"));
                        continue;
                    }
                    assert_eq!(
                        (exec.cpu.regs, exec.cpu.vfp.dregs, exec.cpu.vfp.fpscr.bits()),
                        before
                    );
                    assert_eq!(exec.mem.read_word(0x200).unwrap(), 0);
                    assert_eq!(exec.mem.read_word(0x204).unwrap(), 0);
                } else {
                    assert!(
                        matches!(result, ExecResult::Continue),
                        "{isa:?}, Thumb={thumb}, {raw:08x}: {result:?}"
                    );
                }
            }
        }
    }
    assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
}

#[test]
fn armv7_d32dis_security_clamp_preserves_backing_and_bypasses_hyp() {
    use crate::config::Aarch32Isa;

    const CPACR_WRITE: u32 = 0xee01_3f50;
    const CPACR_READ: u32 = 0xee11_4f50;
    const NSACR_WRITE: u32 = 0xee01_3f51;
    const NSACR_READ: u32 = 0xee11_4f51;
    const CP_PERMISSIONS: u32 = 0x00f0_0000;
    const NS_PERMISSIONS: u32 = (1 << 10) | (1 << 11);
    const D32DIS: u32 = 1 << 30;
    const NSD32DIS: u32 = 1 << 14;
    const NSASEDIS: u32 = 1 << 15;
    const VADD_D16: u32 = 0xee70_0b00;
    const VLDM_D15_D16: u32 = 0xecb0_fb04;

    for thumb in [false, true] {
        let mut cpu = make_cpu();
        cpu.configure_fp_profile(Aarch32Isa::V7AVirt);
        cpu.cpsr.t = thumb;
        let mut mem = make_mem();
        let mut exec = Executor::new(&mut cpu, &mut mem);
        let write = |exec: &mut Executor<'_, FlatMemory>, raw, value| {
            exec.cpu.regs[3] = value;
            assert!(matches!(
                exec.execute(&legacy_fp_instruction(raw, thumb)),
                ExecResult::Continue
            ));
        };
        let read = |exec: &mut Executor<'_, FlatMemory>, raw| {
            assert!(matches!(
                exec.execute(&legacy_fp_instruction(raw, thumb)),
                ExecResult::Continue
            ));
            exec.cpu.regs[4]
        };
        let high = legacy_fp_instruction(VADD_D16, thumb);
        assert_eq!(read(&mut exec, CPACR_READ) & D32DIS, 0);
        assert_eq!(read(&mut exec, NSACR_READ) & NSD32DIS, 0);
        write(&mut exec, NSACR_WRITE, NS_PERMISSIONS | NSASEDIS | NSD32DIS);
        assert_eq!(
            read(&mut exec, NSACR_READ),
            NS_PERMISSIONS | NSASEDIS | NSD32DIS
        );
        assert!(matches!(exec.execute(&high), ExecResult::Continue)); // Secure.
        exec.cpu.set_nonsecure(true);
        assert_ne!(read(&mut exec, CPACR_READ) & D32DIS, 0);
        write(&mut exec, CPACR_WRITE, CP_PERMISSIONS); // Both disable bits are RAO/WI.
        assert_ne!(read(&mut exec, CPACR_READ) & D32DIS, 0);
        assert!(matches!(
            exec.execute(&high),
            ExecResult::Undefined | ExecResult::Exception(ExceptionType::UndefinedInstruction)
        ));

        exec.cpu.cp15.hcptr = (1 << 10) | (1 << 11);
        assert!(matches!(
            exec.execute(&high),
            ExecResult::FpAccessTrap { target_el: 2, .. }
        ));
        assert!(matches!(
            exec.execute(&legacy_fp_instruction(VLDM_D15_D16, thumb)),
            ExecResult::Undefined
        ));
        exec.cpu.cp15.hcptr = 0;

        exec.cpu.change_mode(ProcessorMode::Hyp);
        assert!(matches!(exec.execute(&high), ExecResult::Continue));
        exec.cpu.change_mode(ProcessorMode::Supervisor);
        exec.cpu.set_nonsecure(false);
        assert_eq!(read(&mut exec, CPACR_READ), CP_PERMISSIONS);
        assert!(matches!(exec.execute(&high), ExecResult::Continue));
    }

    for thumb in [false, true] {
        for (isa, bank, expected) in [
            (Aarch32Isa::V7AVirt, 1, true),
            (Aarch32Isa::V8A32, 1, false),
            (Aarch32Isa::V8A32, 2, false),
        ] {
            let mut cpu = make_cpu();
            cpu.configure_fp_profile(isa);
            cpu.cpsr.t = thumb;
            cpu.vfp.mvfr0 = (cpu.vfp.mvfr0 & !15) | bank;
            let mut mem = make_mem();
            let mut exec = Executor::new(&mut cpu, &mut mem);
            for (write, read, bit) in [
                (CPACR_WRITE, CPACR_READ, D32DIS),
                (NSACR_WRITE, NSACR_READ, NSD32DIS),
            ] {
                for value in [u32::MAX, 0] {
                    exec.cpu.regs[3] = value;
                    assert!(matches!(
                        exec.execute(&legacy_fp_instruction(write, thumb)),
                        ExecResult::Continue
                    ));
                    assert!(matches!(
                        exec.execute(&legacy_fp_instruction(read, thumb)),
                        ExecResult::Continue
                    ));
                    assert_eq!(
                        exec.cpu.regs[4] & bit != 0,
                        expected,
                        "{isa:?}, bank={bank}, Thumb={thumb}"
                    );
                }
            }
        }
    }
}

#[test]
fn guest_hyp_hvc_checks_security_privilege_encoding_and_nested_vector() {
    use crate::config::Aarch32Isa;
    for thumb in [false, true] {
        let raw = if thumb { 0xf7ea_8529 } else { 0xe14a_5279 };
        let width = if thumb {
            ExecutionState::Thumb2
        } else {
            ExecutionState::Arm
        };
        let hvc = DecodedInsn::new(Mnemonic::HVC, width, raw, 4);
        for (mode, scr, nonsecure, isa) in [
            (ProcessorMode::Supervisor, 1, true, Aarch32Isa::V7AVirt),
            (ProcessorMode::Supervisor, 0x100, false, Aarch32Isa::V7AVirt),
            (ProcessorMode::User, 0x101, true, Aarch32Isa::V7AVirt),
            (ProcessorMode::Supervisor, 0x101, true, Aarch32Isa::V7A),
        ] {
            let mut cpu = make_cpu();
            cpu.configure_fp_profile(isa);
            cpu.change_mode(mode);
            cpu.cp15.scr = scr;
            cpu.set_nonsecure(nonsecure);
            cpu.cpsr.t = thumb;
            let mut mem = make_mem();
            assert!(
                matches!(
                    Executor::new(&mut cpu, &mut mem).execute(&hvc),
                    ExecResult::Exception(ExceptionType::UndefinedInstruction)
                ),
                "{mode:?} {scr:#x} {isa:?}"
            );
        }
        let mut cpu = make_cpu();
        cpu.configure_fp_profile(Aarch32Isa::V7AVirt);
        cpu.change_mode(ProcessorMode::Hyp);
        cpu.cp15.scr = 0x101;
        cpu.cp15.hvbar = 0x800;
        cpu.cpsr.t = thumb;
        cpu.regs[15] = 0x2000;
        let mut mem = make_mem();
        let mut exec = Executor::new(&mut cpu, &mut mem);
        let invalid = if thumb {
            exec.cpu.cpsr.set_it_state(0, 8); // EQ fails, but HVC is unallocated in IT.
            hvc.clone()
        } else {
            DecodedInsn::new(Mnemonic::HVC, width, raw & 0x0fff_ffff, 4).with_cond(Condition::EQ)
        };
        assert!(matches!(
            exec.execute(&invalid),
            ExecResult::Exception(ExceptionType::UndefinedInstruction)
        ));
        exec.cpu.cpsr.it_state = 0;
        exec.exclusive_monitor.address = Some(0x100);
        let ExecResult::Exception(exc @ ExceptionType::HypervisorCall(0xa529)) = exec.execute(&hvc)
        else {
            panic!("expected a completed HVC in Hyp");
        };
        let saved = exec.cpu.cpsr.to_u32();
        exec.take_exception(exc);
        assert_eq!(exec.cpu.regs[15], 0x808);
        assert_eq!(exec.cpu.cp15.hsr, 0x4a00_a529);
        assert_eq!(exec.cpu.cp15.elr_hyp, 0x2004);
        assert_eq!(exec.cpu.spsr_hyp.to_u32(), saved);
        assert_eq!(exec.exclusive_monitor.address, None);
    }
}

#[test]
fn guest_hyp_mode_cannot_be_entered_or_left_with_cps_or_msr() {
    let mut cpu = make_cpu();
    cpu.configure_fp_profile(crate::config::Aarch32Isa::V7AVirt);
    cpu.cp15.scr = 0x101;
    cpu.set_nonsecure(true);
    let mut mem = make_mem();
    let mut exec = Executor::new(&mut cpu, &mut mem);
    for (source, target) in [
        (ProcessorMode::Supervisor, ProcessorMode::Hyp),
        (ProcessorMode::Hyp, ProcessorMode::Supervisor),
    ] {
        exec.cpu.change_mode(source);
        exec.cpu.regs[3] = target as u32;
        for insn in [
            make_insn(Mnemonic::CPS, 0xf102_0000 | target as u32, false),
            make_insn(Mnemonic::MSR, 0xe121_f003, false),
            DecodedInsn::new(
                Mnemonic::CPS,
                ExecutionState::Thumb2,
                0xf3af_8100 | target as u32,
                4,
            ),
            DecodedInsn::new(Mnemonic::MSR, ExecutionState::Thumb2, 0xf383_8100, 4),
        ] {
            let before = exec.cpu.cpsr.to_u32();
            assert!(matches!(exec.execute(&insn), ExecResult::Undefined));
            assert_eq!(exec.cpu.cpsr.to_u32(), before);
        }
    }
}

#[test]
fn test_add_immediate() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    cpu.regs[1] = 100;

    let insn = make_insn(Mnemonic::ADD, 0xE2810032, false);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&insn);

    assert!(matches!(result, ExecResult::Continue));
    assert_eq!(cpu.regs[0], 150);
}

#[test]
fn t32_literal_load_uses_aligned_pc_plus_four_and_signed_u_offset() {
    for (raw, rt, address, value) in [
        (0xf8df_0123, 0, 0x1127, 0x1122_3344),
        (0xf85f_1123, 1, 0x0ee1, 0x5566_7788),
    ] {
        let mut cpu = make_cpu();
        cpu.regs[15] = 0x1002;
        cpu.cpsr.t = true;
        let mut mem = make_mem();
        mem.write_word(address, value).unwrap();
        let insn = crate::isa::arm::decoder::ThumbDecoder::decode_32bit(raw).unwrap();
        let result = Executor::new(&mut cpu, &mut mem).execute(&insn);
        assert!(matches!(result, ExecResult::Continue), "{raw:#010x}");
        assert_eq!(cpu.regs[rt], value, "{raw:#010x}");
    }
}

#[test]
fn most_significant_multiply_preserves_result_bits_after_signed_overflow() {
    for (arm, thumb, rn, rm, ra, expected) in [
        (
            0xe750_3211,
            0xfb51_3002,
            i32::MIN,
            i32::MIN,
            i32::MAX,
            0xbfff_ffff,
        ),
        (
            0xe750_32d1,
            0xfb61_3002,
            i32::MIN,
            i32::MIN,
            i32::MIN,
            0x4000_0000,
        ),
        (
            0xe750_3211,
            0xfb51_3002,
            65_536,
            32_768,
            i32::MAX,
            0x7fff_ffff,
        ),
        (
            0xe750_3231,
            0xfb51_3012,
            65_536,
            32_768,
            i32::MAX,
            0x8000_0000,
        ),
        (
            0xe750_32f1,
            0xfb61_3012,
            -65_536,
            32_768,
            i32::MAX,
            0x8000_0000,
        ),
        (0xe750_f231, 0xfb51_f012, 65_536, 32_768, i32::MAX, 1),
    ] {
        for insn in [a32(arm), t32(thumb)] {
            let mut cpu = make_cpu();
            cpu.cpsr.t = insn.state.is_thumb();
            cpu.cpsr.q = true;
            cpu.cpsr.v = true;
            let saved_flags = cpu.cpsr.to_u32();
            cpu.regs[1..4].copy_from_slice(&[rn as u32, rm as u32, ra as u32]);
            let result = Executor::new(&mut cpu, &mut make_mem()).execute(&insn);
            completes(result);
            assert_eq!(cpu.regs[0], expected, "{:#010x}", insn.raw);
            assert_eq!(cpu.cpsr.to_u32(), saved_flags, "{:#010x}", insn.raw);
        }
    }
}

#[test]
fn ssat_32_returns_the_shifted_operand_without_saturating() {
    for (arm, thumb, operand, expected) in [
        (0xe6bf_0011, 0xf301_001f, 0x8000_0000, 0x8000_0000),
        (0xe6bf_0011, 0xf301_001f, 0x7fff_ffff, 0x7fff_ffff),
        (0xe6bf_0191, 0xf301_00df, 0x1000_0000, 0x8000_0000),
        (0xe6bf_01d1, 0xf321_00df, 0x8000_0000, 0xf000_0000),
    ] {
        for insn in [a32(arm), t32(thumb)] {
            for q in [false, true] {
                let mut cpu = make_cpu();
                cpu.cpsr.t = insn.state.is_thumb();
                cpu.cpsr.q = q;
                cpu.regs[1] = operand;
                let result = Executor::new(&mut cpu, &mut make_mem()).execute(&insn);
                completes(result);
                assert_eq!(cpu.regs[0], expected, "{:#010x}", insn.raw);
                assert_eq!(cpu.cpsr.q, q, "{:#010x}", insn.raw);
            }
        }
    }
}

#[test]
fn extend_byte_and_halfword_use_the_rotation_of_each_encoding() {
    for (arm, thumb16, thumb32, expected) in [
        (
            0xe6af_0071,
            0xb268,
            0xfa4f_f081,
            [0xffff_ff8f, 0xffff_ffab, 0x34, 0xffff_ff97],
        ),
        (
            0xe6bf_0071,
            0xb228,
            0xfa0f_f081,
            [0xffff_ab8f, 0x34ab, 0xffff_9734, 0xffff_8f97],
        ),
        (0xe6ef_0071, 0xb2e8, 0xfa5f_f081, [0x8f, 0xab, 0x34, 0x97]),
        (
            0xe6ff_0071,
            0xb2a8,
            0xfa1f_f081,
            [0xab8f, 0x34ab, 0x9734, 0x8f97],
        ),
    ] {
        let check = |insn: DecodedInsn, source: usize, expected| {
            let mut cpu = make_cpu();
            cpu.cpsr.t = insn.state.is_thumb();
            cpu.regs[source] = 0x9734_ab8f;
            let flags = cpu.cpsr.to_u32();
            completes(Executor::new(&mut cpu, &mut make_mem()).execute(&insn));
            assert_eq!(cpu.regs[0], expected, "{:#010x}", insn.raw);
            assert_eq!(cpu.cpsr.to_u32(), flags, "{:#010x}", insn.raw);
        };
        for (rotate, result) in expected.into_iter().enumerate() {
            check(a32(arm | (rotate as u32) << 10), 1, result);
            check(t32(thumb32 | (rotate as u32) << 4), 1, result);
        }
        let insn = crate::isa::arm::decoder::ThumbDecoder::decode_16bit(thumb16).unwrap();
        check(insn, 5, expected[0]);
    }
}

#[test]
fn test_adds_sets_flags() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    cpu.regs[1] = 0xFFFFFFFF;

    let insn = make_insn(Mnemonic::ADDS, 0xE2910001, true);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&insn);

    assert!(matches!(result, ExecResult::Continue));
    assert_eq!(cpu.regs[0], 0);
    assert!(cpu.cpsr.z);
    assert!(cpu.cpsr.c);
}

#[test]
fn test_sub_immediate() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    cpu.regs[1] = 100;

    let insn = make_insn(Mnemonic::SUB, 0xE241001E, false);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&insn);

    assert!(matches!(result, ExecResult::Continue));
    assert_eq!(cpu.regs[0], 70);
}

#[test]
fn test_mov_immediate() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    let insn = make_insn(Mnemonic::MOV, 0xE3A000FF, false);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&insn);

    assert!(matches!(result, ExecResult::Continue));
    assert_eq!(cpu.regs[0], 0xFF);
}

#[test]
fn test_cmp_sets_flags() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    cpu.regs[0] = 50;

    let insn = make_insn(Mnemonic::CMP, 0xE3500032, true);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&insn);

    assert!(matches!(result, ExecResult::Continue));
    assert!(cpu.cpsr.z);
    assert!(cpu.cpsr.c);
}

#[test]
fn test_branch() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    cpu.regs[15] = 0x1000;

    let insn = make_insn(Mnemonic::B, 0xEA000040, false);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&insn);

    if let ExecResult::Branch(target) = result {
        assert_eq!(target, 0x1000 + 8 + 0x100);
    } else {
        panic!("Expected Branch result");
    }
}

#[test]
fn test_a32_blx_immediate_preserves_halfword_target() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    cpu.regs[15] = 0xc016_0864;

    let insn = DecodedInsn::new(Mnemonic::BLX, ExecutionState::Aarch32, 0xfbff_fa91, 4)
        .with_operand(crate::isa::arm::decoder::Operand::Label(-0x15ba));
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&insn);

    if let ExecResult::Branch(target) = result {
        assert_eq!(target, 0xc015_f2b2);
        assert_eq!(cpu.regs[14], 0xc016_0868);
        assert!(cpu.cpsr.t);
    } else {
        panic!("Expected Branch result");
    }
}

#[test]
fn test_thumb_undefined_exception_lr_points_after_halfword() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    cpu.regs[15] = 0x2000;
    cpu.cpsr.t = true;
    cpu.cpsr.mode = ProcessorMode::Supervisor as u8;
    let mut exec = Executor::new(&mut cpu, &mut mem);
    exec.take_exception(ExceptionType::UndefinedInstruction);

    assert_eq!(cpu.regs[14], 0x2002);
    assert_eq!(cpu.regs[15], 0x04);
    assert_eq!(cpu.cpsr.mode, ProcessorMode::Undefined as u8);
    assert!(!cpu.cpsr.t);
    assert_eq!(cpu.spsr_und.t, true);
}

#[test]
fn test_msr_cpsr_control_does_not_change_execution_state() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    cpu.cpsr.t = false;
    cpu.cpsr.mode = ProcessorMode::Irq as u8;
    cpu.regs_irq[0] = 0x2000;
    cpu.regs_svc[0] = 0x3000;
    cpu.regs[0] = (ProcessorMode::Supervisor as u32) | (1 << 7) | (1 << 6) | (1 << 5);

    let insn = DecodedInsn::new(Mnemonic::MSR, ExecutionState::Aarch32, 0xe121_07f0, 4);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&insn);

    assert!(matches!(result, ExecResult::Continue));
    assert_eq!(cpu.cpsr.mode, ProcessorMode::Supervisor as u8);
    assert!(cpu.cpsr.i);
    assert!(cpu.cpsr.f);
    assert!(!cpu.cpsr.t);
    assert_eq!(cpu.regs[13], 0x3000);
}

#[test]
fn test_user_mode_mcr_cp15_is_undefined_and_does_not_mutate_state() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    cpu.cpsr.mode = ProcessorMode::User as u8;
    cpu.regs[0] = 0xffff_ffff;
    let original_sctlr = cpu.cp15.sctlr.bits();

    let insn = make_insn(Mnemonic::MCR, cp15_transfer_raw(0, 1, 0, 0, 0), false);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&insn);

    assert!(matches!(result, ExecResult::Undefined));
    assert_eq!(cpu.cp15.sctlr.bits(), original_sctlr);
}

#[test]
fn test_user_mode_mrc_cp15_is_undefined_and_does_not_expose_state() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    cpu.cpsr.mode = ProcessorMode::User as u8;
    cpu.cp15.ttbr0 = 0x1234_5000;
    cpu.regs[1] = 0xdead_beef;

    let insn = make_insn(Mnemonic::MRC, cp15_transfer_raw(1, 2, 0, 0, 0), false);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&insn);

    assert!(matches!(result, ExecResult::Undefined));
    assert_eq!(cpu.regs[1], 0xdead_beef);
}

/// PL0's CP15 transfers: the thread ID registers (TPIDRURO read-only)
/// and, when SCTLR.CP15BEN is set, the barriers; never the MCR2/MRC2
/// forms, nor another coprocessor.
#[test]
fn pl0_cp15_reaches_only_the_thread_ids_and_enabled_barriers() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();
    cpu.cpsr.mode = ProcessorMode::User as u8;
    cpu.cp15.tpidruro = 0x1111_2222;
    cpu.regs[0] = 0x3333_4444;
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let mut run = |mnemonic, raw| exec.execute(&make_insn(mnemonic, raw, false));
    // MCR TPIDRURW, MRC it back; MRC TPIDRURO; MCR TPIDRURO is UNDEFINED.
    assert!(matches!(
        run(Mnemonic::MCR, cp15_transfer_raw(0, 13, 0, 0, 2)),
        ExecResult::Continue
    ));
    assert!(matches!(
        run(Mnemonic::MRC, cp15_transfer_raw(1, 13, 0, 0, 2)),
        ExecResult::Continue
    ));
    assert!(matches!(
        run(Mnemonic::MRC, cp15_transfer_raw(2, 13, 0, 0, 3)),
        ExecResult::Continue
    ));
    assert!(matches!(
        run(Mnemonic::MCR, cp15_transfer_raw(0, 13, 0, 0, 3)),
        ExecResult::Undefined
    ));
    // TPIDRPRW, another opc1, and MRC2 are UNDEFINED.
    for (mnemonic, raw) in [
        (Mnemonic::MRC, cp15_transfer_raw(3, 13, 0, 0, 4)),
        (Mnemonic::MRC, cp15_transfer_raw(3, 13, 1, 0, 3)),
        (
            Mnemonic::MRC,
            0xF000_0000 | cp15_transfer_raw(3, 13, 0, 0, 3),
        ),
    ] {
        assert!(
            matches!(run(mnemonic, raw), ExecResult::Undefined),
            "{raw:#010x}"
        );
    }
    // DMB, DSB, and ISB with SCTLR.CP15BEN clear.
    let barriers = [
        cp15_transfer_raw(0, 7, 0, 10, 5),
        cp15_transfer_raw(0, 7, 0, 10, 4),
        cp15_transfer_raw(0, 7, 0, 5, 4),
    ];
    for raw in barriers {
        assert!(
            matches!(run(Mnemonic::MCR, raw), ExecResult::Undefined),
            "{raw:#010x}"
        );
    }
    // Another coprocessor's transfer.
    let cp14 = (cp15_transfer_raw(3, 0, 0, 1, 0) & !(0xF << 8)) | (14 << 8);
    assert!(matches!(run(Mnemonic::MRC, cp14), ExecResult::Undefined));
    assert_eq!(cpu.cp15.tpidrurw, 0x3333_4444);
    assert_eq!(cpu.cp15.tpidruro, 0x1111_2222);
    assert_eq!(cpu.regs[1..4], [0x3333_4444, 0x1111_2222, 0]);

    // With SCTLR.CP15BEN set, the barriers execute.
    cpu.cp15.sctlr = crate::isa::arm::aarch32::cp15::Sctlr::from_bits(1 << 5);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    for raw in barriers {
        let result = exec.execute(&make_insn(Mnemonic::MCR, raw, false));
        assert!(matches!(result, ExecResult::Continue), "{raw:#010x}");
    }
}

/// MSR's byte mask selects GE[3:0] (bits 19:16) at any privilege
/// (`CPSRWriteByInstr`, `SPSRWriteByInstr`); at PL0 the mode and the
/// interrupt masks stay.
#[test]
fn msr_writes_ge_by_its_byte_mask() {
    // MSR CPSR_<mask>, r0; bit 22 selects the SPSR.
    let msr = |mask: u32| make_insn(Mnemonic::MSR, 0xE120_F000 | (mask << 16), false);
    let mut cpu = make_cpu();
    let mut mem = make_mem();
    cpu.cpsr.mode = ProcessorMode::User as u8;
    // N, Z, C, V, GE = 0b1010; System mode with I, F, and E clear.
    cpu.regs[0] = 0xF00A_001F;
    let mut exec = Executor::new(&mut cpu, &mut mem);
    assert!(matches!(exec.execute(&msr(0b0100)), ExecResult::Continue));
    assert_eq!((exec.cpu.cpsr.ge, exec.cpu.cpsr.n), (0xA, false));
    // At PL0 only NZCVQ (31:27), GE (19:16), and E (9) are written.
    let before = exec.cpu.cpsr.to_u32();
    assert!(matches!(exec.execute(&msr(0b1111)), ExecResult::Continue));
    let written = 0xF80F_0200;
    assert_eq!(
        cpu.cpsr.to_u32(),
        (before & !written) | (0xF00A_001F & written)
    );
    assert_eq!(cpu.cpsr.mode, ProcessorMode::User as u8);

    cpu.cpsr.mode = ProcessorMode::Supervisor as u8;
    let mut spsr_g = msr(0b0100);
    spsr_g.raw |= 1 << 22;
    let result = Executor::new(&mut cpu, &mut mem).execute(&spsr_g);
    assert!(matches!(result, ExecResult::Continue));
    assert_eq!(cpu.get_current_spsr().map(|s| s.ge), Some(0xA));
}

/// Runs T16 halfwords as the instruction cycle does: the IT state advances
/// after each instruction in an IT block.
fn run_t16(cpu: &mut Armv7Cpu, mem: &mut FlatMemory, code: &[u16]) -> Vec<ExecResult> {
    code.iter()
        .map(|&hw| {
            let insn = crate::isa::arm::decoder::ThumbDecoder::decode_16bit(hw).unwrap();
            let in_it = cpu.cpsr.in_it_block();
            let result = Executor::new(cpu, mem).execute(&insn);
            if in_it {
                cpu.cpsr.advance_it_state();
            }
            result
        })
        .collect()
}

/// Inside an IT block a 16-bit data-processing instruction leaves the flags
/// (`setflags = !InITBlock()`), so `itt eq; moveq; moveq` runs both; CMP
/// still sets them, and outside the block the same encodings do.
#[test]
fn t16_data_processing_in_an_it_block_leaves_the_flags() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();
    cpu.cpsr.t = true;
    cpu.cpsr.z = true;
    // itt eq; moveq r2, #1; moveq r3, #7
    let results = run_t16(&mut cpu, &mut mem, &[0xbf04, 0x2201, 0x2307]);
    assert!(results.iter().all(|r| matches!(r, ExecResult::Continue)));
    assert_eq!((cpu.regs[2], cpu.regs[3]), (1, 7));
    assert!(cpu.cpsr.z && !cpu.cpsr.in_it_block());
    // it eq; cmpeq r2, #2 (1 - 2: N, not Z or C); it ne; addne r4, r2, #1
    run_t16(&mut cpu, &mut mem, &[0xbf08, 0x2a02, 0xbf18, 0x1c54]);
    assert_eq!(cpu.regs[4], 2);
    assert_eq!((cpu.cpsr.n, cpu.cpsr.z, cpu.cpsr.c), (true, false, false));
    // movs r5, #0 outside a block.
    run_t16(&mut cpu, &mut mem, &[0x2500]);
    assert_eq!((cpu.cpsr.n, cpu.cpsr.z), (false, true));
}

/// SVC and BKPT immediates: A1's imm24 and imm12:imm4, T1's imm8
/// (`llvm-mc`: `svc #0x123456` = 0xef123456, `bkpt #0x1234` = 0xe1212374,
/// `svc #0x12` = 0xdf12, `bkpt #0x34` = 0xbe34).
#[test]
fn svc_and_bkpt_immediates_follow_the_instruction_set() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();
    let a32 = |raw| crate::isa::arm::decoder::Aarch32Decoder::decode(raw).unwrap();
    let t16 = |hw| crate::isa::arm::decoder::ThumbDecoder::decode_16bit(hw).unwrap();
    let mut exec = Executor::new(&mut cpu, &mut mem);
    assert!(matches!(
        exec.execute(&a32(0xef12_3456)),
        ExecResult::Exception(ExceptionType::SupervisorCall(0x12_3456))
    ));
    assert!(matches!(
        exec.execute(&a32(0xe121_2374)),
        ExecResult::Exception(ExceptionType::Breakpoint(0x1234))
    ));
    assert!(matches!(
        exec.execute(&t16(0xdf12)),
        ExecResult::Exception(ExceptionType::SupervisorCall(0x12))
    ));
    assert!(matches!(
        exec.execute(&t16(0xbe34)),
        ExecResult::Exception(ExceptionType::Breakpoint(0x34))
    ));
}

/// ARMv8's LDA/STL and LDAEX/STLEX (one thread sees plain loads, stores,
/// and exclusives), and the natural alignment every exclusive and ordered
/// access requires whatever SCTLR.A says.
#[test]
fn acquire_release_and_exclusive_accesses_are_aligned() {
    let dec = |raw| crate::isa::arm::decoder::Aarch32Decoder::decode(raw).unwrap();
    let mut cpu = make_cpu();
    let mut mem = make_mem();
    mem.write_word(0x100, 0x8765_4321).unwrap();
    cpu.regs[1] = 0x100;
    cpu.regs[3] = 0x101;
    cpu.regs[5] = 0x102;
    let mut exec = Executor::new(&mut cpu, &mut mem);
    // lda r0, [r1]; ldab r2, [r3]; ldah r4, [r5]
    for raw in [0xe191_0c9f, 0xe1d3_2c9f, 0xe1f5_4c9f] {
        assert!(matches!(exec.execute(&dec(raw)), ExecResult::Continue));
    }
    assert_eq!(
        (exec.cpu.regs[0], exec.cpu.regs[2], exec.cpu.regs[4]),
        (0x8765_4321, 0x43, 0x8765)
    );
    // stlh r4, [r5]: the halfword at 0x102.
    exec.cpu.regs[4] = 0xAAAA_1234;
    assert!(matches!(
        exec.execute(&dec(0xe1e5_fc94)),
        ExecResult::Continue
    ));
    // ldaex r0, [r1]; stlex r9, r0, [r1]: the pair succeeds.
    assert!(matches!(
        exec.execute(&dec(0xe191_0e9f)),
        ExecResult::Continue
    ));
    assert!(matches!(
        exec.execute(&dec(0xe181_9e90)),
        ExecResult::Continue
    ));
    assert_eq!(exec.cpu.regs[9], 0);
    // Unaligned: lda r0, [r3]; stl r0, [r3]; ldrex r0, [r3]; strex r2,
    // r0, [r3]; ldah r4, [r3].
    for raw in [
        0xe193_0c9f,
        0xe183_fc90,
        0xe193_0f9f,
        0xe183_2f90,
        0xe1f3_4c9f,
    ] {
        assert_eq!(
            match exec.execute(&dec(raw)) {
                ExecResult::MemoryFault(e) => Some(e),
                _ => None,
            },
            Some(MemoryError::Unaligned(0x101)),
            "{raw:#010x}"
        );
    }
    assert_eq!(mem.read_word(0x100).unwrap(), 0x1234_4321);
}

/// VMRS and VMSR reach only FPSCR at PL0; FPSID, MVFR0-2, and FPEXC need
/// PL1.
#[test]
fn pl0_vmrs_and_vmsr_reach_only_fpscr() {
    let vmrs = |reg: u32, rt: u32| 0x0EF0_0A10 | (reg << 16) | (rt << 12);
    let vmsr = |reg: u32, rt: u32| 0x0EE0_0A10 | (reg << 16) | (rt << 12);
    let mut cpu = make_cpu();
    let mut mem = make_mem();
    cpu.cpsr.mode = ProcessorMode::User as u8;
    cpu.vfp.fpexc = 0x4000_0000;
    cpu.regs[0] = 0x0300_0000;
    cpu.regs[5] = 0x5555_5555;
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let mut run = |mnemonic, raw| exec.execute(&make_insn(mnemonic, raw, false));
    assert!(matches!(
        run(Mnemonic::VMSR, vmsr(1, 0)),
        ExecResult::Continue
    ));
    assert!(matches!(
        run(Mnemonic::VMRS, vmrs(1, 1)),
        ExecResult::Continue
    ));
    for reg in [0, 5, 6, 7, 8] {
        assert!(
            matches!(run(Mnemonic::VMRS, vmrs(reg, 5)), ExecResult::Undefined),
            "{reg}"
        );
        assert!(
            matches!(run(Mnemonic::VMSR, vmsr(reg, 5)), ExecResult::Undefined),
            "{reg}"
        );
    }
    assert_eq!(cpu.regs[1], 0x0300_0000);
    assert_eq!((cpu.regs[5], cpu.vfp.fpexc), (0x5555_5555, 0x4000_0000));

    // PL1 still reads FPEXC and MVFR0.
    cpu.cpsr.mode = ProcessorMode::Supervisor as u8;
    let mut exec = Executor::new(&mut cpu, &mut mem);
    assert!(matches!(
        exec.execute(&make_insn(Mnemonic::VMRS, vmrs(8, 5), false)),
        ExecResult::Continue
    ));
    assert_eq!(cpu.regs[5], 0x4000_0700);
}

#[test]
fn a32_arm11_vfp_id_reads_depend_on_mode_and_enable() {
    use crate::isa::arm::decoder::{Aarch32Decoder, ThumbDecoder};

    for thumb in [false, true] {
        for user in [false, true] {
            for enabled in [false, true] {
                for cp_access in [0, 1, 3] {
                    for (reg, value) in [(0, 0x4141_20b5), (5, 0), (6, 0), (7, 0x1111_1111)] {
                        let mut cpu = make_cpu();
                        let mut mem = make_mem();
                        cpu.vfp.fpsid = 0x4101_20b5;
                        cpu.vfp.mvfr0 = 0x1111_1111;
                        cpu.vfp.mvfr1 = 0;
                        cpu.vfp.mvfr2 = 0;
                        cpu.vfp.fpexc = u32::from(enabled) << 30;
                        cpu.cp15.cpacr =
                            crate::isa::arm::cp15::Cpacr::from_bits(cp_access * 0x0050_0000);
                        cpu.cpsr.mode = if user {
                            ProcessorMode::User
                        } else {
                            ProcessorMode::Supervisor
                        } as u8;
                        cpu.cpsr.t = thumb;
                        cpu.regs[2] = 0xdead_beef;
                        let word = 0xeef0_2a10 | (reg << 16);
                        let instruction = if thumb {
                            ThumbDecoder::decode_32bit(word)
                        } else {
                            Aarch32Decoder::decode(word)
                        }
                        .unwrap();
                        let outcome = Executor::new(&mut cpu, &mut mem).execute(&instruction);
                        let allowed = !thumb
                            && reg != 5
                            && cp_access != 0
                            && (!user || enabled && cp_access == 3);
                        assert_eq!(
                            matches!(outcome, ExecResult::Continue),
                            allowed,
                            "{:?}",
                            (thumb, user, enabled, cp_access, reg, outcome)
                        );
                        assert_eq!(cpu.regs[2], if allowed { value } else { 0xdead_beef });
                    }
                }
            }
        }
    }
}

#[test]
fn a32_arm11_coprocessor_controls_use_armv6_register_layouts() {
    use crate::isa::arm::decoder::Aarch32Decoder;

    let mut cpu = make_cpu();
    let mut mem = make_mem();
    cpu.configure_arm11_vfp();
    cpu.regs[0] = u32::MAX;
    cpu.regs[3] = 0xffff_cc00;
    for raw in [
        0xee11_1f50, // MRC p15, 0, r1, c1, c0, 2 (reset CPACR)
        0xee01_0f50, // MCR p15, 0, r0, c1, c0, 2
        0xee11_2f50, // MRC p15, 0, r2, c1, c0, 2
        0xee01_3f51, // MCR p15, 0, r3, c1, c1, 2 (NSACR)
        0xee11_4f51, // MRC p15, 0, r4, c1, c1, 2
    ] {
        let instruction = Aarch32Decoder::decode(raw).unwrap();
        assert!(matches!(
            Executor::new(&mut cpu, &mut mem).execute(&instruction),
            ExecResult::Continue
        ));
    }
    assert_eq!(
        [cpu.regs[1], cpu.regs[2], cpu.regs[4]],
        [0, 0x00f0_0000, 0x0007_0c00]
    );
}

#[test]
fn test_privileged_mcr_mrc_cp15_still_access_state() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    cpu.cpsr.mode = ProcessorMode::Supervisor as u8;
    cpu.regs[0] = 0x1;

    let write_sctlr = make_insn(Mnemonic::MCR, cp15_transfer_raw(0, 1, 0, 0, 0), false);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&write_sctlr);
    assert!(matches!(result, ExecResult::Continue));

    let read_sctlr = make_insn(Mnemonic::MRC, cp15_transfer_raw(1, 1, 0, 0, 0), false);
    let result = exec.execute(&read_sctlr);

    assert!(matches!(result, ExecResult::Continue));
    assert_eq!(cpu.regs[1], 0x1);
}

#[test]
fn test_user_mode_rfe_is_undefined_and_does_not_change_mode() {
    for mode in [ProcessorMode::User] {
        let mut cpu = make_cpu();
        let mut mem = make_mem();

        cpu.cpsr.mode = mode as u8;
        cpu.regs[0] = 0x200;
        mem.write_word(0x200, 0x1234_5678).unwrap();
        mem.write_word(0x204, ProcessorMode::Supervisor as u32)
            .unwrap();

        let insn = make_insn(Mnemonic::RFE, rfe_raw(0, false, true, true), false);
        let mut exec = Executor::new(&mut cpu, &mut mem);
        let result = exec.execute(&insn);

        assert!(matches!(result, ExecResult::Undefined), "{mode:?}");
        assert_eq!(cpu.cpsr.mode, mode as u8, "{mode:?}");
        assert_eq!(cpu.regs[0], 0x200, "{mode:?}");
    }
}

#[test]
fn test_user_or_system_mode_srs_is_undefined_and_does_not_write_memory() {
    for mode in [ProcessorMode::User, ProcessorMode::System] {
        let mut cpu = make_cpu();
        let mut mem = make_mem();

        cpu.cpsr.mode = mode as u8;
        cpu.regs[14] = 0x1234_5678;
        cpu.regs_svc[0] = 0x200;
        mem.write_word(0x200, 0xfeed_face).unwrap();
        mem.write_word(0x204, 0xcafe_beef).unwrap();

        let insn = make_insn(
            Mnemonic::SRS,
            srs_raw(ProcessorMode::Supervisor, false, true, true),
            false,
        );
        let mut exec = Executor::new(&mut cpu, &mut mem);
        let result = exec.execute(&insn);

        assert!(matches!(result, ExecResult::Undefined), "{mode:?}");
        assert_eq!(cpu.cpsr.mode, mode as u8, "{mode:?}");
        assert_eq!(cpu.regs_svc[0], 0x200, "{mode:?}");
        assert_eq!(mem.read_word(0x200).unwrap(), 0xfeed_face, "{mode:?}");
        assert_eq!(mem.read_word(0x204).unwrap(), 0xcafe_beef, "{mode:?}");
    }
}

#[test]
fn test_privileged_rfe_still_restores_cpsr_and_branches() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    cpu.cpsr.mode = ProcessorMode::Irq as u8;
    cpu.regs[0] = 0x200;
    mem.write_word(0x200, 0x1234_5678).unwrap();
    mem.write_word(0x204, ProcessorMode::Supervisor as u32)
        .unwrap();

    let insn = make_insn(Mnemonic::RFE, rfe_raw(0, false, true, true), false);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&insn);

    assert!(matches!(result, ExecResult::Branch(0x1234_5678)));
    assert_eq!(cpu.cpsr.mode, ProcessorMode::Supervisor as u8);
    assert_eq!(cpu.regs[0], 0x208);
}

#[test]
fn test_fiq_stm_user_bank_stores_shared_high_registers() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    cpu.cpsr.mode = ProcessorMode::Fiq as u8;
    cpu.regs[8] = 0xf100_0008;
    cpu.regs[9] = 0xc006_163c;
    cpu.regs_usr_high[0] = 0x1111_2222;
    cpu.regs_usr_high[1] = 0x3333_4444;
    cpu.regs[13] = 0x200;

    // A32 STMDB sp!, {r8,r9}^, decoded as a PUSH alias.
    let insn = DecodedInsn::new(Mnemonic::PUSH, ExecutionState::Aarch32, 0xe96d_0300, 4);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&insn);

    assert!(matches!(result, ExecResult::Continue));
    assert_eq!(cpu.regs[13], 0x1f8);
    assert_eq!(mem.read_word(0x1f8).unwrap(), 0x1111_2222);
    assert_eq!(mem.read_word(0x1fc).unwrap(), 0x3333_4444);
    assert_eq!(cpu.regs[8], 0xf100_0008);
    assert_eq!(cpu.regs[9], 0xc006_163c);
}

#[test]
fn test_fiq_ldm_user_bank_restores_shared_high_registers() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    cpu.cpsr.mode = ProcessorMode::Fiq as u8;
    cpu.regs[8] = 0xf100_0008;
    cpu.regs[9] = 0xc006_163c;
    cpu.regs_usr_high[0] = 0xaaaa_bbbb;
    cpu.regs_usr_high[1] = 0xcccc_dddd;
    cpu.regs[13] = 0x200;
    mem.write_word(0x200, 0x1111_2222).unwrap();
    mem.write_word(0x204, 0x3333_4444).unwrap();

    // A32 LDMIA sp!, {r8,r9}^, decoded as a POP alias.
    let insn = DecodedInsn::new(Mnemonic::POP, ExecutionState::Aarch32, 0xe8fd_0300, 4);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&insn);

    assert!(matches!(result, ExecResult::Continue));
    assert_eq!(cpu.regs[13], 0x208);
    assert_eq!(cpu.regs_usr_high[0], 0x1111_2222);
    assert_eq!(cpu.regs_usr_high[1], 0x3333_4444);
    assert_eq!(cpu.regs[8], 0xf100_0008);
    assert_eq!(cpu.regs[9], 0xc006_163c);
}

#[test]
fn test_thumb_it_instruction_does_not_retire_its_own_state() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();
    let decoder = crate::isa::arm::decoder::Decoder::new_thumb();
    let insn = decoder.decode(&0xbf08u16.to_le_bytes()).unwrap(); // it eq

    cpu.cpsr.t = true;
    let advance_it = cpu.cpsr.t && cpu.cpsr.in_it_block();
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&insn);

    assert!(matches!(result, ExecResult::Continue));
    assert!(!advance_it);
    assert!(cpu.cpsr.in_it_block());
    assert_eq!(cpu.cpsr.it_condition(), Condition::EQ as u8);
}

#[test]
fn test_thumb_it_false_predicate_skips_following_instruction() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();
    let decoder = crate::isa::arm::decoder::Decoder::new_thumb();
    let insn = decoder.decode(&0x2001u16.to_le_bytes()).unwrap(); // movs r0, #1

    cpu.cpsr.t = true;
    cpu.cpsr.z = false;
    cpu.cpsr.set_it_state(Condition::EQ as u8, 0b1000);
    cpu.regs[0] = 0x55;

    let advance_it = cpu.cpsr.t && cpu.cpsr.in_it_block();
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&insn);

    assert!(matches!(result, ExecResult::Continue));
    assert_eq!(cpu.regs[0], 0x55);
    assert!(advance_it);
    cpu.cpsr.advance_it_state();
    assert!(!cpu.cpsr.in_it_block());
}

#[test]
fn test_ldr_str() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    mem.write_word(0x100, 0xDEADBEEF).unwrap();

    cpu.regs[1] = 0x100;

    let insn = make_insn(Mnemonic::LDR, 0xE5910000, false);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&insn);

    assert!(matches!(result, ExecResult::Continue));
    assert_eq!(cpu.regs[0], 0xDEADBEEF);
}

#[test]
fn test_mul() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    cpu.regs[1] = 7;
    cpu.regs[2] = 6;

    let insn = make_insn(Mnemonic::MUL, 0xE0000291, false);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&insn);

    assert!(matches!(result, ExecResult::Continue));
    assert_eq!(cpu.regs[0], 42);
}

#[test]
fn test_condition_ne() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    cpu.cpsr.z = true;
    cpu.regs[0] = 0;

    let mut insn = make_insn(Mnemonic::MOV, 0x13A00001, false);
    insn.cond = Some(Condition::NE);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&insn);

    assert!(matches!(result, ExecResult::Continue));
    assert_eq!(cpu.regs[0], 0);
}

#[test]
fn test_svc() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    let insn = make_insn(Mnemonic::SVC, 0xEF00007B, false);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&insn);

    if let ExecResult::Exception(ExceptionType::SupervisorCall(imm)) = result {
        assert_eq!(imm, 123);
    } else {
        panic!("Expected SupervisorCall exception");
    }
}

#[test]
fn test_a64_noop_hints_continue() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    for (mnemonic, raw) in [
        (Mnemonic::DGH, 0xd503_20df),
        (Mnemonic::BTI, 0xd503_241f),
        (Mnemonic::WFET, 0xd503_1000),
        (Mnemonic::WFIT, 0xd503_1021),
    ] {
        let insn = DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4);
        let result = Executor::new(&mut cpu, &mut mem).execute(&insn);
        assert!(matches!(result, ExecResult::Continue));
    }
}

#[test]
fn test_a64_barriers_continue() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    for (mnemonic, raw) in [
        (Mnemonic::DSB, 0xd503_3f9f),
        (Mnemonic::DMB, 0xd503_3fbf),
        (Mnemonic::ISB, 0xd503_3fdf),
        (Mnemonic::SB, 0xd503_30ff),
    ] {
        let insn = DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4);
        let result = Executor::new(&mut cpu, &mut mem).execute(&insn);
        assert!(matches!(result, ExecResult::Continue));
    }
}

#[test]
fn test_ldrex_strex() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    mem.write_word(0x100, 0x12345678).unwrap();
    cpu.regs[1] = 0x100;
    cpu.regs[3] = 0xDEADBEEF; // Set this before creating executor

    // LDREX R0, [R1] followed by STREX R2, R3, [R1]
    // Must use same executor to maintain exclusive monitor state
    let ldrex = make_insn(Mnemonic::LDXR, 0xE1910F9F, false);
    let strex = make_insn(Mnemonic::STXR, 0xE1812F93, false);

    let mut exec = Executor::new(&mut cpu, &mut mem);

    // Execute LDREX
    let result = exec.execute(&ldrex);
    assert!(matches!(result, ExecResult::Continue));

    // Execute STREX - should succeed because LDREX was just done
    let result = exec.execute(&strex);
    assert!(matches!(result, ExecResult::Continue));

    // Drop executor to check cpu/mem state
    drop(exec);

    assert_eq!(cpu.regs[0], 0x12345678); // LDREX loaded value
    assert_eq!(cpu.regs[2], 0); // STREX success
    assert_eq!(mem.read_word(0x100).unwrap(), 0xDEADBEEF); // Memory updated
}

#[test]
fn test_strex_fails_without_ldrex() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    mem.write_word(0x100, 0x12345678).unwrap();
    cpu.regs[1] = 0x100;
    cpu.regs[3] = 0xDEADBEEF;

    // STREX without LDREX should fail
    let strex = make_insn(Mnemonic::STXR, 0xE1812F93, false);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&strex);
    assert!(matches!(result, ExecResult::Continue));
    assert_eq!(cpu.regs[2], 1); // Failure

    // Memory should be unchanged
    assert_eq!(mem.read_word(0x100).unwrap(), 0x12345678);
}

#[test]
fn test_sdiv_udiv() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    cpu.regs[1] = 100;
    cpu.regs[2] = 7;

    // SDIV R0, R1, R2
    let sdiv = make_insn(Mnemonic::SDIV, 0xE710F211, false);
    {
        let mut exec = Executor::new(&mut cpu, &mut mem);
        let result = exec.execute(&sdiv);
        assert!(matches!(result, ExecResult::Continue));
    }
    assert_eq!(cpu.regs[0], 14);

    // Test division by zero
    cpu.regs[2] = 0;
    {
        let mut exec = Executor::new(&mut cpu, &mut mem);
        let result = exec.execute(&sdiv);
        assert!(matches!(result, ExecResult::Continue));
    }
    assert_eq!(cpu.regs[0], 0);
}

#[test]
fn test_exception_handling() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();
    cpu.regs[15] = 0x1000;

    let mut exec = Executor::new(&mut cpu, &mut mem);
    exec.take_exception(ExceptionType::SupervisorCall(0));

    // Should be in SVC mode
    assert_eq!(cpu.cpsr.mode, ProcessorMode::Supervisor as u8);
    // IRQ should be disabled
    assert!(cpu.cpsr.i);
    // Should be in ARM mode
    assert!(!cpu.cpsr.t);
    // PC should be at SVC vector
    assert_eq!(cpu.regs[15], 0x08);
}

#[test]
fn test_bfc_bfi() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    cpu.regs[0] = 0xFFFFFFFF;

    // BFC R0, #4, #8 - clear bits 4-11
    let bfc = make_insn(Mnemonic::BFC, 0xE7CB021F, false);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let result = exec.execute(&bfc);
    assert!(matches!(result, ExecResult::Continue));
    assert_eq!(cpu.regs[0], 0xFFFFF00F);
}

#[test]
fn test_bitfield_full_width_bounds() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    cpu.regs[0] = 0xFFFF_FFFF;
    let bfc = make_insn(Mnemonic::BFC, a32_bitfield_raw(0, 15, 0, 31), false);
    let result = Executor::new(&mut cpu, &mut mem).execute(&bfc);
    assert!(matches!(result, ExecResult::Continue));
    assert_eq!(cpu.regs[0], 0);

    cpu.regs[0] = 0;
    cpu.regs[1] = 0x89AB_CDEF;
    let bfi = make_insn(Mnemonic::BFI, a32_bitfield_raw(0, 1, 0, 31), false);
    let result = Executor::new(&mut cpu, &mut mem).execute(&bfi);
    assert!(matches!(result, ExecResult::Continue));
    assert_eq!(cpu.regs[0], 0x89AB_CDEF);

    cpu.regs[1] = 0x7654_3210;
    let ubfx = make_insn(Mnemonic::UBFX, a32_bitfield_raw(2, 1, 0, 31), false);
    let result = Executor::new(&mut cpu, &mut mem).execute(&ubfx);
    assert!(matches!(result, ExecResult::Continue));
    assert_eq!(cpu.regs[2], 0x7654_3210);

    cpu.regs[1] = 0x8000_0001;
    let sbfx = make_insn(Mnemonic::SBFX, a32_bitfield_raw(3, 1, 0, 31), false);
    let result = Executor::new(&mut cpu, &mut mem).execute(&sbfx);
    assert!(matches!(result, ExecResult::Continue));
    assert_eq!(cpu.regs[3], 0x8000_0001);
}

#[test]
fn test_bitfield_invalid_bounds_are_undefined() {
    let mut cpu = make_cpu();
    let mut mem = make_mem();

    cpu.regs[0] = 0xDEAD_BEEF;
    cpu.regs[1] = 0xFFFF_FFFF;
    let bfi = make_insn(Mnemonic::BFI, a32_bitfield_raw(0, 1, 8, 3), false);
    let result = Executor::new(&mut cpu, &mut mem).execute(&bfi);
    assert!(matches!(result, ExecResult::Undefined));
    assert_eq!(cpu.regs[0], 0xDEAD_BEEF);

    let ubfx = make_insn(Mnemonic::UBFX, a32_bitfield_raw(0, 1, 16, 31), false);
    let result = Executor::new(&mut cpu, &mut mem).execute(&ubfx);
    assert!(matches!(result, ExecResult::Undefined));
    assert_eq!(cpu.regs[0], 0xDEAD_BEEF);
}

/// The accesses the pseudocode makes with `MemA` (LDM/STM in every mode,
/// PUSH/POP of a list, LDRD/STRD, VLDR/VSTR, VLDM/VSTM) fault on an address
/// that is not word-aligned whatever SCTLR.A says, at the lowest address
/// accessed and before anything is written; a plain LDR is `MemU`, and
/// LDRD needs only word alignment.
#[test]
fn multi_word_accesses_need_word_alignment() {
    let a32 = |raw| crate::isa::arm::decoder::Aarch32Decoder::decode(raw).unwrap();
    let t16 = |hw| crate::isa::arm::decoder::ThumbDecoder::decode_16bit(hw).unwrap();
    let mut cpu = make_cpu();
    let mut mem = make_mem();
    for a in (0x100..0x140).step_by(4) {
        mem.write_word(a, 0x1111_1111 * (a / 4 % 16)).unwrap();
    }
    cpu.regs[2] = 0x2222;
    cpu.regs[3] = 0x3333;
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let fault = |r: ExecResult| match r {
        ExecResult::MemoryFault(MemoryError::Unaligned(a)) => Some(a),
        _ => None,
    };
    // (instruction, base in r1, the fault address)
    for (raw, base, at) in [
        (0xE891_000C, 0x102, 0x102), // ldm r1, {r2, r3}
        (0xE8B1_000C, 0x102, 0x102), // ldm r1!, {r2, r3}
        (0xE931_000C, 0x10A, 0x102), // ldmdb r1!, {r2, r3}
        (0xE981_0004, 0x101, 0x105), // stmib r1, {r2}
        (0xE881_000C, 0x103, 0x103), // stm r1, {r2, r3}
        (0xE1C1_20D0, 0x102, 0x102), // ldrd r2, r3, [r1]
        (0xE1E1_20D8, 0x0FA, 0x102), // ldrd r2, r3, [r1, #8]!
        (0xE1C1_20F0, 0x102, 0x102), // strd r2, r3, [r1]
        (0xED91_0B00, 0x102, 0x102), // vldr d0, [r1]
        (0xED81_0B00, 0x102, 0x102), // vstr d0, [r1]
        (0xED91_0A00, 0x101, 0x101), // vldr s0, [r1]
        (0xEC91_0B02, 0x106, 0x106), // vldmia r1, {d0}
        (0xECA1_0B02, 0x106, 0x106), // vstmia r1!, {d0}
    ] {
        exec.cpu.regs[1] = base;
        assert_eq!(fault(exec.execute(&a32(raw))), Some(at), "{raw:#010x}");
        assert_eq!(exec.cpu.regs[1], base, "{raw:#010x}: no writeback");
        assert_eq!((exec.cpu.regs[2], exec.cpu.regs[3]), (0x2222, 0x3333));
    }
    // T16 PUSH and POP take the list's words from SP (POP {r0} too).
    exec.cpu.regs[13] = 0x122;
    assert_eq!(fault(exec.execute(&t16(0xB50C))), Some(0x116)); // push {r2, r3, lr}
    assert_eq!(fault(exec.execute(&t16(0xBC04))), Some(0x122)); // pop {r2}
    assert_eq!(exec.cpu.regs[13], 0x122);
    // Word-aligned LDRD, and a plain LDR anywhere.
    exec.cpu.regs[1] = 0x104;
    assert!(matches!(
        exec.execute(&a32(0xE1C1_20D0)),
        ExecResult::Continue
    ));
    assert_eq!(
        (exec.cpu.regs[2], exec.cpu.regs[3]),
        (0x1111_1111, 0x2222_2222)
    );
    exec.cpu.regs[1] = 0x101;
    assert!(matches!(
        exec.execute(&a32(0xE591_4000)),
        ExecResult::Continue
    ));
    assert_eq!(exec.cpu.regs[4], 0x1100_0000);
    assert!(mem.read_word(0x100).unwrap() == 0 && mem.read_word(0x104).unwrap() == 0x1111_1111);
}

/// MRRC and MCRR (not LDC/STC): CNTPCT and CNTVCT (CNTPCT less CNTVOFF)
/// through MRRC, which PL0 reaches as CNTKCTL's PL0PCTEN and PL0VCTEN
/// allow, as it reaches CNTFRQ with either; CNTKCTL and MCRR need PL1; an
/// MRRC with Rt or Rt2 the PC, or both the same, is UNDEFINED.
#[test]
fn mrrc_reads_the_generic_counters_as_cntkctl_allows() {
    let dec = |raw| crate::isa::arm::decoder::Aarch32Decoder::decode(raw).unwrap();
    assert_eq!(dec(0xEC51_0F1E).mnemonic, Mnemonic::MRRC);
    assert_eq!(dec(0xEC41_0F1E).mnemonic, Mnemonic::MCRR);
    let mut cpu = make_cpu();
    let mut mem = make_mem();
    cpu.cpsr.mode = ProcessorMode::User as u8;
    cpu.cp15.cntpct = 0x1_2345_6789;
    cpu.cp15.cntvoff = 0x100;
    let mut exec = Executor::new(&mut cpu, &mut mem);
    let (vct, pct) = (0xEC51_0F1E, 0xEC51_0F0E); // mrrc p15, {1, 0}, r0, r1, c14
    let (frq, kctl) = (0xEE1E_2F10, 0xEE1E_2F11); // mrc p15, 0, r2, c14, {c0, c1}, 0
    let undef = |r: ExecResult| matches!(r, ExecResult::Undefined);
    for raw in [vct, pct, frq, kctl] {
        assert!(
            undef(exec.execute(&dec(raw))),
            "{raw:#010x} without CNTKCTL"
        );
    }
    exec.cpu.cp15.cntkctl = 1 << 1; // PL0VCTEN, as Linux sets it
    assert!(matches!(exec.execute(&dec(vct)), ExecResult::Continue));
    assert_eq!((exec.cpu.regs[0], exec.cpu.regs[1]), (0x2345_6689, 1));
    assert!(matches!(exec.execute(&dec(frq)), ExecResult::Continue));
    assert_eq!(exec.cpu.regs[2], exec.cpu.cp15.cntfrq);
    for raw in [pct, kctl, 0xEC41_0F1E, 0xEC50_0F1E, 0xEC5F_0F1E] {
        assert!(undef(exec.execute(&dec(raw))), "{raw:#010x}");
    }
    exec.cpu.cp15.cntkctl = 1 << 0; // PL0PCTEN
    assert!(matches!(exec.execute(&dec(pct)), ExecResult::Continue));
    assert_eq!((exec.cpu.regs[0], exec.cpu.regs[1]), (0x2345_6789, 1));
    // PL1 reaches all of them, and writes CNTKCTL.
    exec.cpu.cpsr.mode = ProcessorMode::Supervisor as u8;
    exec.cpu.cp15.cntkctl = 0;
    exec.cpu.regs[3] = 3;
    assert!(matches!(
        exec.execute(&dec(0xEE0E_3F11)), // mcr p15, 0, r3, c14, c1, 0
        ExecResult::Continue
    ));
    assert!(matches!(exec.execute(&dec(kctl)), ExecResult::Continue));
    assert_eq!(exec.cpu.regs[2], 3);
    assert!(matches!(exec.execute(&dec(vct)), ExecResult::Continue));
    assert_eq!(exec.cpu.regs[0], 0x2345_6689);
}

fn thumb_cpu(pc: u32) -> Armv7Cpu {
    let mut cpu = make_cpu();
    cpu.regs[15] = pc;
    cpu.cpsr.t = true;
    cpu
}

fn t32(raw: u32) -> DecodedInsn {
    crate::isa::arm::decoder::ThumbDecoder::decode_32bit(raw).unwrap()
}

fn a32(raw: u32) -> DecodedInsn {
    crate::isa::arm::decoder::Aarch32Decoder::decode(raw).unwrap()
}

#[track_caller]
fn completes(result: ExecResult) {
    assert!(matches!(result, ExecResult::Continue), "{result:?}");
}

#[test]
fn thumb_pc_reads_are_the_instruction_address_plus_four() {
    // ADD r0, pc and MOV r0, pc (T16) at 0x1002 read 0x1006.
    let t16 = |hw| crate::isa::arm::decoder::ThumbDecoder::decode_16bit(hw).unwrap();
    for hw in [0x4478, 0x4678] {
        let mut cpu = thumb_cpu(0x1002);
        let mut mem = make_mem();
        completes(Executor::new(&mut cpu, &mut mem).execute(&t16(hw)));
        assert_eq!(cpu.regs[0], 0x1006, "{hw:#06x}");
    }
    // A32's MOV r0, pc at 0x1000 reads 0x1008.
    let mut cpu = make_cpu();
    cpu.regs[15] = 0x1000;
    let mut mem = make_mem();
    completes(Executor::new(&mut cpu, &mut mem).execute(&a32(0xe1a0_000f)));
    assert_eq!(cpu.regs[0], 0x1008);
}

#[test]
fn t32_vldr_literal_reads_from_the_aligned_pc_plus_four() {
    // VLDR d0, [pc, #8] at 0x1002: Align(0x1006, 4) + 8 = 0x100c.
    let mut cpu = thumb_cpu(0x1002);
    cpu.vfp.fpexc = 0x4000_0000;
    let mut mem = make_mem();
    mem.write_word(0x100c, 0x5566_7788).unwrap();
    mem.write_word(0x1010, 0x1122_3344).unwrap();
    completes(Executor::new(&mut cpu, &mut mem).execute(&t32(0xed9f_0b02)));
    assert_eq!(cpu.vfp.dregs[0], 0x1122_3344_5566_7788);
}

#[test]
fn t32_coprocessor_moves_reach_the_system_registers() {
    // MRC p15, 0, r0, c13, c0, 3 (TPIDRURO) and VMRS r0, FPSCR at PL0.
    let mut cpu = thumb_cpu(0x1000);
    cpu.cpsr.mode = ProcessorMode::User as u8;
    cpu.vfp.fpexc = 0x4000_0000;
    cpu.cp15.tpidruro = 0x1234_5678;
    let mut mem = make_mem();
    let mut exec = Executor::new(&mut cpu, &mut mem);
    completes(exec.execute(&t32(0xee1d_0f70)));
    assert_eq!(exec.cpu.regs[0], 0x1234_5678);
    exec.cpu.vfp.fpscr = Fpscr::from_bits(0x0300_0000);
    completes(exec.execute(&t32(0xeef1_0a10)));
    assert_eq!(exec.cpu.regs[0], 0x0300_0000);
}

#[test]
fn t32_advanced_simd_reads_its_u_bit_from_bit_28() {
    // VMAX.S8 and VMAX.U8 d0, d1, d2 with lane 0 holding 0x80 and 0x01:
    // the signed maximum is 0x01, the unsigned one 0x80.
    for (raw, max) in [(0xef01_0602, 0x01), (0xff01_0602, 0x80)] {
        let mut cpu = thumb_cpu(0x1000);
        cpu.vfp.fpexc = 0x4000_0000;
        cpu.vfp.dregs[1] = 0x80;
        cpu.vfp.dregs[2] = 0x01;
        let mut mem = make_mem();
        completes(Executor::new(&mut cpu, &mut mem).execute(&t32(raw)));
        assert_eq!(cpu.vfp.dregs[0], max, "{raw:#010x}");
    }
}

#[test]
fn t32_exclusives_use_the_t32_register_layout() {
    let mut cpu = thumb_cpu(0x1000);
    cpu.regs[1] = 0x2000;
    let mut mem = make_mem();
    mem.write_word(0x2004, 0xaabb_ccdd).unwrap();
    let mut exec = Executor::new(&mut cpu, &mut mem);

    // LDREX r0, [r1, #4]; STREX r2, r0, [r1, #4] succeeds once.
    completes(exec.execute(&t32(0xe851_0f01)));
    assert_eq!(exec.cpu.regs[0], 0xaabb_ccdd);
    exec.cpu.regs[0] = 0x0102_0304;
    completes(exec.execute(&t32(0xe841_0201)));
    assert_eq!(exec.cpu.regs[2], 0);
    assert_eq!(exec.mem.read_word(0x2004).unwrap(), 0x0102_0304);
    exec.cpu.regs[0] = 0xdead_beef;
    completes(exec.execute(&t32(0xe841_0201)));
    assert_eq!(exec.cpu.regs[2], 1);
    assert_eq!(exec.mem.read_word(0x2004).unwrap(), 0x0102_0304);

    // LDREXB r0, [r1]; STREXB r3, r0, [r1]: Rt in 15:12, Rd in 3:0.
    exec.mem.write_word(0x2000, 0x0000_0077).unwrap();
    completes(exec.execute(&t32(0xe8d1_0f4f)));
    assert_eq!(exec.cpu.regs[0], 0x77);
    exec.cpu.regs[0] = 0x66;
    completes(exec.execute(&t32(0xe8c1_0f43)));
    assert_eq!(exec.cpu.regs[3], 0);
    assert_eq!(exec.mem.read_word(0x2000).unwrap(), 0x66);

    // LDREXD r2, r5, [r1]; STREXD r4, r2, r5, [r1]: any two registers.
    exec.mem.write_word(0x2000, 0x1111_1111).unwrap();
    exec.mem.write_word(0x2004, 0x2222_2222).unwrap();
    completes(exec.execute(&t32(0xe8d1_257f)));
    assert_eq!(
        (exec.cpu.regs[2], exec.cpu.regs[5]),
        (0x1111_1111, 0x2222_2222)
    );
    exec.cpu.regs[2] = 0x3333_3333;
    exec.cpu.regs[5] = 0x4444_4444;
    completes(exec.execute(&t32(0xe8c1_2574)));
    assert_eq!(exec.cpu.regs[4], 0);
    assert_eq!(exec.mem.read_word(0x2000).unwrap(), 0x3333_3333);
    assert_eq!(exec.mem.read_word(0x2004).unwrap(), 0x4444_4444);
    // LDREXD r2, r2, [r1]: Rt == Rt2 is UNPREDICTABLE, made UNDEFINED.
    assert!(matches!(
        exec.execute(&t32(0xe8d1_227f)),
        ExecResult::Undefined
    ));

    // STL r0, [r1] and LDA r0, [r1]: Rt in 15:12 for both.
    exec.cpu.regs[0] = 0x5555_5555;
    completes(exec.execute(&t32(0xe8c1_0faf)));
    assert_eq!(exec.mem.read_word(0x2000).unwrap(), 0x5555_5555);
    exec.cpu.regs[0] = 0;
    completes(exec.execute(&t32(0xe8d1_0faf)));
    assert_eq!(exec.cpu.regs[0], 0x5555_5555);

    // CLREX drops the reservation LDREX took.
    completes(exec.execute(&t32(0xe851_0f01)));
    completes(exec.execute(&t32(0xf3bf_8f2f)));
    completes(exec.execute(&t32(0xe841_0201)));
    assert_eq!(exec.cpu.regs[2], 1);
}

#[test]
fn t32_table_branches_index_from_the_pc_plus_four() {
    // TBB [pc, r0] at 0x1000: the table starts at 0x1004, and entry 1 (3)
    // branches to 0x1004 + 2 * 3.
    let mut cpu = thumb_cpu(0x1000);
    cpu.regs[0] = 1;
    let mut mem = make_mem();
    mem.write_byte(0x1005, 3).unwrap();
    let result = Executor::new(&mut cpu, &mut mem).execute(&t32(0xe8df_f000));
    assert!(matches!(result, ExecResult::Branch(0x100a)), "{result:?}");

    // TBH [r1, r2, lsl #1]: entry 2 (0x10) of the table at 0x2000.
    let mut cpu = thumb_cpu(0x1000);
    cpu.regs[1] = 0x2000;
    cpu.regs[2] = 2;
    mem.write_halfword(0x2004, 0x10).unwrap();
    let result = Executor::new(&mut cpu, &mut mem).execute(&t32(0xe8d1_f012));
    assert!(matches!(result, ExecResult::Branch(0x1024)), "{result:?}");
}

#[test]
fn t32_msr_and_mrs_move_the_apsr() {
    let mut cpu = thumb_cpu(0x1000);
    cpu.cpsr.mode = ProcessorMode::User as u8;
    cpu.regs[0] = 0xf800_0000;
    cpu.regs[1] = 0x000f_0000;
    let mut mem = make_mem();
    let mut exec = Executor::new(&mut cpu, &mut mem);
    // MSR APSR_nzcvq, r0; MSR APSR_g, r1; MRS r2, APSR.
    completes(exec.execute(&t32(0xf380_8800)));
    completes(exec.execute(&t32(0xf381_8400)));
    completes(exec.execute(&t32(0xf3ef_8200)));
    let psr = &exec.cpu.cpsr;
    assert!(psr.n && psr.z && psr.c && psr.v && psr.q);
    assert_eq!(psr.ge, 0xf);
    assert_eq!(exec.cpu.regs[2] & 0xf80f_0000, 0xf80f_0000);
    assert_eq!(exec.cpu.regs[2] & 0x1f, ProcessorMode::User as u32);
}

#[test]
fn hints_barriers_and_udf_execute_as_the_architecture_defines() {
    let mut cpu = thumb_cpu(0x1000);
    let mut mem = make_mem();
    let mut exec = Executor::new(&mut cpu, &mut mem);
    // NOP.W, SEVL.W, CSDB, DBG #5, DMB ISH, DSB SY, ISB SY, SB (T32), and
    // A32's CSDB: the hints without an effect here execute as NOP.
    for raw in [
        0xf3af_8000,
        0xf3af_8005,
        0xf3af_8014,
        0xf3af_80f5,
        0xf3bf_8f5b,
        0xf3bf_8f4f,
        0xf3bf_8f6f,
        0xf3bf_8f70,
    ] {
        completes(exec.execute(&t32(raw)));
    }
    exec.cpu.cpsr.t = false;
    completes(exec.execute(&a32(0xe320_f014)));
    exec.cpu.cpsr.t = true;
    // WFE.W waits.
    assert!(matches!(exec.execute(&t32(0xf3af_8002)), ExecResult::Halt));
    // UDF.W #0.
    assert!(matches!(
        exec.execute(&t32(0xf7f0_a000)),
        ExecResult::Exception(ExceptionType::UndefinedInstruction)
    ));
}

#[test]
fn standalone_wfe_consumes_an_event_before_hcr_admission() {
    for thumb in [false, true] {
        let mut cpu = make_cpu();
        cpu.configure_fp_profile(crate::config::Aarch32Isa::V7AVirt);
        cpu.set_nonsecure(true);
        cpu.cpsr.t = thumb;
        cpu.cp15.hcr = 1 << 14;
        let mut mem = make_mem();
        let mut exec = Executor::new(&mut cpu, &mut mem);
        let (sev, wfe, wfi) = if thumb {
            (t32(0xf3af_8004), t32(0xf3af_8002), t32(0xf3af_8003))
        } else {
            (a32(0xe320_f004), a32(0xe320_f002), a32(0xe320_f003))
        };

        completes(exec.execute(&sev));
        completes(exec.execute_with_interrupt_wakeup(&wfi, true, false));
        completes(exec.execute(&wfe));
        let expected = if thumb { 0x0600_0001 } else { 0x07e0_0001 };
        assert!(matches!(
            exec.execute(&wfe),
            ExecResult::Exception(ExceptionType::HypervisorTrap {
                syndrome,
                undefined: false,
            }) if syndrome == expected
        ));
    }
}

#[test]
fn standalone_sevl_and_exception_return_signal_only_the_executing_pe() {
    use crate::config::Aarch32Isa;
    use crate::isa::arm::aarch32::events::EventGroup;
    use std::sync::Arc;

    let group = Arc::new(EventGroup::default());
    let mut sender = make_cpu();
    let mut peer = make_cpu();
    for cpu in [&mut sender, &mut peer] {
        cpu.configure_fp_profile(Aarch32Isa::V8A32);
        cpu.join_event_group(&group);
    }
    let mut sender_mem = make_mem();
    let mut peer_mem = make_mem();
    let mut sender = Executor::new(&mut sender, &mut sender_mem);
    let mut peer = Executor::new(&mut peer, &mut peer_mem);
    let wfe = a32(0xe320_f002);

    completes(sender.execute(&a32(0xe320_f005))); // SEVL.
    assert!(matches!(peer.execute(&wfe), ExecResult::Halt));
    completes(sender.execute(&wfe));
    assert!(matches!(sender.execute(&wfe), ExecResult::Halt));

    sender.cpu.regs[14] = 0x200;
    sender.cpu.spsr_svc = sender.cpu.cpsr.clone();
    assert!(matches!(
        sender.execute(&a32(0xe1b0_f00e)), // MOVS PC, LR.
        ExecResult::Branch(0x200)
    ));
    assert!(matches!(peer.execute(&wfe), ExecResult::Halt));
    completes(sender.execute(&wfe));
}

#[test]
fn standalone_armv6t2_event_hints_are_nops() {
    for thumb in [false, true] {
        let mut cpu = make_cpu();
        cpu.configure_fp_profile(crate::config::Aarch32Isa::V6T2);
        cpu.cpsr.t = thumb;
        let mut mem = make_mem();
        let mut exec = Executor::new(&mut cpu, &mut mem);
        let (sev, wfe) = if thumb {
            (t32(0xf3af_8004), t32(0xf3af_8002))
        } else {
            (a32(0xe320_f004), a32(0xe320_f002))
        };
        completes(exec.execute(&wfe));
        completes(exec.execute(&sev));
        assert!(!exec.cpu.take_event());
    }
}

#[test]
fn t32_stmia_and_ldmdb_of_sp_move_it_their_own_way() {
    let mut cpu = thumb_cpu(0x1000);
    cpu.regs[13] = 0x3000;
    cpu.regs[4] = 0x4444;
    cpu.regs[5] = 0x5555;
    let mut mem = make_mem();
    let mut exec = Executor::new(&mut cpu, &mut mem);
    // STMIA sp!, {r4, r5} stores upward from SP.
    completes(exec.execute(&t32(0xe8ad_0030)));
    assert_eq!(exec.mem.read_word(0x3000).unwrap(), 0x4444);
    assert_eq!(exec.mem.read_word(0x3004).unwrap(), 0x5555);
    assert_eq!(exec.cpu.regs[13], 0x3008);
    // LDMDB sp!, {r4, r5} loads them back from below it.
    exec.cpu.regs[4] = 0;
    exec.cpu.regs[5] = 0;
    completes(exec.execute(&t32(0xe93d_0030)));
    assert_eq!((exec.cpu.regs[4], exec.cpu.regs[5]), (0x4444, 0x5555));
    assert_eq!(exec.cpu.regs[13], 0x3000);
}

#[test]
fn thumb_adr_is_the_word_aligned_pc_plus_or_minus_its_offset() {
    // Encodings from LLVM 23.1.1: ADR r1, #24 (T1), ADR.W r0, #291 (ADDW
    // r0, pc), ADR.W r0, #-16 (SUBW r0, pc). At 0x1002 the base is
    // Align(0x1006, 4) = 0x1004; the flags are unchanged.
    let t16 = |hw| crate::isa::arm::decoder::ThumbDecoder::decode_16bit(hw).unwrap();
    for (insn, rd, want) in [
        (t16(0xa106), 1, 0x1004 + 24),
        (t32(0xf20f_1023), 0, 0x1004 + 291),
        (t32(0xf2af_0010), 0, 0x1004 - 16),
    ] {
        let mut cpu = thumb_cpu(0x1002);
        cpu.regs[0] = 0x5555_0000;
        cpu.cpsr.n = true;
        cpu.cpsr.c = true;
        let mut mem = make_mem();
        completes(Executor::new(&mut cpu, &mut mem).execute(&insn));
        assert_eq!(cpu.regs[rd], want, "{:#010x}", insn.raw);
        let psr = &cpu.cpsr;
        assert!(psr.n && !psr.z && psr.c && !psr.v, "{:#010x}", insn.raw);
    }
}

#[test]
fn t32_ldrd_and_strd_use_the_encoded_second_register() {
    // Encodings from LLVM 23.1.1.
    let mut cpu = thumb_cpu(0x1000);
    cpu.regs[0] = 0x2000;
    cpu.regs[6] = 0x6666_6666;
    let mut mem = make_mem();
    mem.write_word(0x200c, 0x1111_1111).unwrap();
    mem.write_word(0x2010, 0x2222_2222).unwrap();
    let mut exec = Executor::new(&mut cpu, &mut mem);
    // LDRD r5, r1, [r0, #12]: not Rt+1 (r6).
    completes(exec.execute(&t32(0xe9d0_5103)));
    assert_eq!(
        (exec.cpu.regs[5], exec.cpu.regs[1]),
        (0x1111_1111, 0x2222_2222)
    );
    assert_eq!(exec.cpu.regs[6], 0x6666_6666);
    // STRD r2, r7, [r3, #-8]!
    exec.cpu.regs[2] = 0xaaaa_aaaa;
    exec.cpu.regs[7] = 0xbbbb_bbbb;
    exec.cpu.regs[3] = 0x3008;
    completes(exec.execute(&t32(0xe963_2702)));
    assert_eq!(exec.mem.read_word(0x3000).unwrap(), 0xaaaa_aaaa);
    assert_eq!(exec.mem.read_word(0x3004).unwrap(), 0xbbbb_bbbb);
    assert_eq!(exec.cpu.regs[3], 0x3000);
    // LDRD r0, r1, [pc, #8] at 0x1012: Align(0x1016, 4) + 8 = 0x101c.
    exec.cpu.regs[15] = 0x1012;
    exec.mem.write_word(0x101c, 0x3333_3333).unwrap();
    exec.mem.write_word(0x1020, 0x4444_4444).unwrap();
    completes(exec.execute(&t32(0xe9df_0102)));
    assert_eq!(
        (exec.cpu.regs[0], exec.cpu.regs[1]),
        (0x3333_3333, 0x4444_4444)
    );
    // LDRD r2, r3, [r4], #16
    exec.cpu.regs[4] = 0x3000;
    completes(exec.execute(&t32(0xe8f4_2304)));
    assert_eq!(
        (exec.cpu.regs[2], exec.cpu.regs[3]),
        (0xaaaa_aaaa, 0xbbbb_bbbb)
    );
    assert_eq!(exec.cpu.regs[4], 0x3010);
}

#[test]
fn thumb_cps_masks_only_above_user_mode_and_bxj_is_bx() {
    let t16 = |hw| crate::isa::arm::decoder::ThumbDecoder::decode_16bit(hw).unwrap();
    // CPSID if, then CPSIE i (T1): a NOP in User mode.
    let mut cpu = thumb_cpu(0x1000);
    cpu.cpsr.mode = ProcessorMode::User as u8;
    cpu.cpsr.i = false;
    cpu.cpsr.f = false;
    let mut mem = make_mem();
    completes(Executor::new(&mut cpu, &mut mem).execute(&t16(0xb673)));
    assert!(!cpu.cpsr.i && !cpu.cpsr.f);
    // In Supervisor mode CPSID if sets both masks and CPSIE i clears I.
    cpu.cpsr.mode = ProcessorMode::Supervisor as u8;
    completes(Executor::new(&mut cpu, &mut mem).execute(&t16(0xb673)));
    assert!(cpu.cpsr.i && cpu.cpsr.f && !cpu.cpsr.a);
    completes(Executor::new(&mut cpu, &mut mem).execute(&t16(0xb662)));
    assert!(!cpu.cpsr.i && cpu.cpsr.f);
    // BXJ r3 to an A32 address leaves Thumb state.
    cpu.regs[3] = 0x2000;
    let result = Executor::new(&mut cpu, &mut mem).execute(&t32(0xf3c3_8f00));
    assert!(matches!(result, ExecResult::Branch(0x2000)), "{result:?}");
    assert!(!cpu.cpsr.t);
}

#[test]
fn neon_alignment_qualifiers_fault_before_any_access() {
    // Encodings from LLVM 23.1.1 (llvm-mc -triple=armv7a); the alignment
    // each asks for is the ASL decode's (AArch32.CheckAlignment with
    // AccType_VEC: checked whatever SCTLR.A says).
    let run = |insn: &DecodedInsn, rn: usize, addr: u32| {
        let mut cpu = make_cpu();
        cpu.vfp.fpexc = 0x4000_0000;
        cpu.regs[rn] = addr;
        cpu.cpsr.t = insn.state.is_thumb();
        let mut mem = make_mem();
        let result = Executor::new(&mut cpu, &mut mem).execute(insn);
        (result, cpu.regs[rn], mem.read_word(addr & !3).unwrap())
    };
    for (raw, align, form) in [
        (0xf420_071f, 8, "vld1.8 {d0}, [r0:64]"),
        (0xf4a0_055f, 4, "vld2.16 {d0[1], d1[1]}, [r0:32]"),
        (0xf4a0_0fdf, 16, "vld4.32 {d0[]-d3[]}, [r0:128]"),
        (0xf420_041f, 8, "vld3.8 {d0-d2}, [r0:64]"),
        (0xf4a0_035f, 4, "vld4.8 {d0[2]-d3[2]}, [r0:32]"),
    ] {
        let insn = a32(raw);
        let bad = 0x2000 + align / 2;
        let (result, ..) = run(&insn, 0, bad);
        assert!(
            matches!(result, ExecResult::MemoryFault(MemoryError::Unaligned(a)) if a == bad),
            "{form}: {result:?}"
        );
        completes(run(&insn, 0, 0x2000 + align).0);
    }
    // No qualifier: an element at any address (MemU).
    completes(run(&a32(0xf420_070f), 0, 0x2004).0);
    completes(run(&a32(0xf420_078f), 0, 0x2002).0);
    // vst1.32 {d1}, [r2:64]!: neither the store nor the writeback happens.
    let (result, r2, word) = run(&a32(0xf402_179d), 2, 0x3004);
    assert!(matches!(
        result,
        ExecResult::MemoryFault(MemoryError::Unaligned(0x3004))
    ));
    assert_eq!((r2, word), (0x3004, 0));
    // The T32 encoding of vld1.8 {d0}, [r0:64].
    let (result, ..) = run(&t32(0xf920_071f), 0, 0x2004);
    assert!(matches!(
        result,
        ExecResult::MemoryFault(MemoryError::Unaligned(0x2004))
    ));
}

#[test]
fn test_legacy_exception_admission_in_hyp() {
    use crate::isa::arm::decoder::Decoder;

    // Arm DDI 0406C.d section B1.3 enumerates the Hyp exceptions to
    // the ordinary privileged return and User-register transfer rules.
    let mut violations = Vec::new();
    for (name, thumb, raw) in [
        ("MOVS pc,lr", false, 0xe1b0_f00eu32),
        ("SUBS pc,lr,#4", false, 0xe25e_f004),
        ("RFEIA r0!", false, 0xf8b0_0a00),
        ("SRSIA sp!,#svc", false, 0xf8ed_0513),
        ("LDMIA r0,{r2,pc}^", false, 0xe8d0_8004),
        ("LDMIA sp!,{r2,pc}^", false, 0xe8fd_8004),
        ("LDMIA r0,{r2}^", false, 0xe8d0_0004),
        ("STMIA r0,{r2}^", false, 0xe8c0_0004),
        ("T32 SUBS pc,lr,#4", true, 0xf3de_8f04),
        ("T32 RFEIA r0!", true, 0xe9b0_c000),
        ("T32 SRSIA sp!,#svc", true, 0xe9ad_c013),
    ] {
        let decoder = if thumb {
            Decoder::new_thumb()
        } else {
            Decoder::new_arm()
        };
        let bytes = if thumb {
            raw.rotate_left(16).to_le_bytes()
        } else {
            raw.to_le_bytes()
        };
        let insn = match decoder.decode(&bytes) {
            Ok(insn) => insn,
            Err(error) => {
                violations.push(format!("{name}: decode {error:?}"));
                continue;
            }
        };
        // An aligned address detects loads, stores and writeback. An
        // unaligned address proves that instruction admission has priority.
        for base in [0x200, 0x201] {
            let mut cpu = make_cpu();
            let mut mem = make_mem();
            cpu.set_nonsecure(true);
            cpu.change_mode(ProcessorMode::Hyp);
            cpu.cpsr.t = thumb;
            cpu.spsr_hyp = Psr::from_u32(ProcessorMode::Supervisor as u32);
            cpu.regs[0] = base;
            cpu.regs[2] = 0xabcd_beef;
            cpu.regs[13] = base;
            cpu.regs[14] = 0x404;
            cpu.regs_svc[0] = base;
            let regs = cpu.regs;
            let cpsr = cpu.cpsr.to_u32();
            mem.write_word(0x200, 0x1234_5678).unwrap();
            mem.write_word(0x204, ProcessorMode::Supervisor as u32)
                .unwrap();

            let result = Executor::new(&mut cpu, &mut mem).execute(&insn);
            let unchanged = cpu.regs == regs
                && cpu.cpsr.to_u32() == cpsr
                && cpu.regs_svc[0] == base
                && mem.read_word(0x200).unwrap() == 0x1234_5678
                && mem.read_word(0x204).unwrap() == ProcessorMode::Supervisor as u32;
            if !matches!(
                result,
                ExecResult::Exception(ExceptionType::UndefinedInstruction)
            ) || !unchanged
            {
                violations.push(format!(
                    "{name}, {base:#x}: {result:?}, unchanged={unchanged}"
                ));
            }
        }
    }
    assert!(violations.is_empty(), "{}", violations.join("\n"));
}

#[test]
fn test_system_mode_can_execute_rfe() {
    use crate::isa::arm::decoder::Decoder;

    for (decoder, bytes) in [
        (Decoder::new_arm(), [0x00, 0x0a, 0xb0, 0xf8]),
        (Decoder::new_thumb(), [0xb0, 0xe9, 0x00, 0xc0]),
    ] {
        let insn = decoder.decode(&bytes).unwrap();
        let mut cpu = make_cpu();
        let mut mem = make_mem();
        cpu.change_mode(ProcessorMode::System);
        cpu.cpsr.t = insn.state.is_thumb();
        cpu.regs[0] = 0x200;
        mem.write_word(0x200, 0x1234_5678).unwrap();
        mem.write_word(0x204, ProcessorMode::Supervisor as u32)
            .unwrap();
        let result = Executor::new(&mut cpu, &mut mem).execute(&insn);
        assert!(
            matches!(result, ExecResult::Branch(0x1234_5678)),
            "{result:?}"
        );
        assert_eq!(cpu.cpsr.mode, ProcessorMode::Supervisor as u8);
        assert!(!cpu.cpsr.t);
        assert_eq!(cpu.regs[0], 0x208);
    }
}

#[test]
fn armv8_exception_returns_restore_illegal_execution_status() {
    use crate::config::Aarch32Isa;
    use crate::isa::arm::Decoder;

    const SAVED_STATUS: u32 = 0xa805_01c0;
    const TARGET: u32 = 0x500;
    let mut mismatches = Vec::new();
    for (operation, raw, base, writeback) in [
        ("MOVS", 0xe1b0_f00eu32, 0, 0),
        ("LDMIA", 0xe8f2_8001, 2, 8),
        ("POP-form", 0xe8fd_8001, 13, 8),
        ("RFEIA", 0xf8b2_0a00, 2, 8),
        ("ERET", 0xe160_006e, 0, 0),
    ] {
        let decoded = Decoder::new_arm().decode(&raw.to_le_bytes()).unwrap();
        for (mode, legal) in [
            (0x13, true),
            (0x1f, true),
            (0x15, false),
            (0x16, false),
            (0x1a, false),
        ] {
            let mut cpu = make_cpu();
            cpu.configure_fp_profile(Aarch32Isa::V8A32);
            cpu.set_nonsecure(true);
            cpu.cp15.scr = 1;
            let saved = SAVED_STATUS | mode;
            cpu.spsr_svc = Psr::from_u32(saved);
            cpu.regs[base] = 0x200;
            cpu.regs[14] = TARGET;
            let mut memory = make_mem();
            if operation == "RFEIA" {
                memory.write_word(0x200, TARGET).unwrap();
                memory.write_word(0x204, saved).unwrap();
            } else {
                memory.write_word(0x200, 0x81).unwrap();
                memory.write_word(0x204, TARGET).unwrap();
            }
            let mut executor = Executor::new(&mut cpu, &mut memory);
            let outcome = executor.execute(&decoded);
            let expected = if legal {
                saved
            } else {
                SAVED_STATUS | (1 << 20) | 0x13
            };
            if !matches!(outcome, ExecResult::Branch(TARGET))
                || executor.cpu.cpsr.to_u32() != expected
                || executor.cpu.is_secure()
                || (writeback != 0
                    && executor.cpu.cpsr.mode == 0x13
                    && executor.cpu.regs[base] != 0x200 + writeback)
            {
                mismatches.push((
                    operation,
                    mode,
                    outcome,
                    executor.cpu.cpsr.to_u32(),
                    expected,
                ));
            }
            if !legal
                && ExceptionType::for_illegal_aarch32_state(executor.cpu)
                    != Some(ExceptionType::UndefinedInstruction)
            {
                mismatches.push((operation, mode, ExecResult::Undefined, 0, expected));
            }
        }
    }
    assert!(mismatches.is_empty(), "{mismatches:x?}");
}

#[test]
fn armv8_exception_returns_from_hyp_set_il_before_the_destination() {
    use crate::config::Aarch32Isa;
    use crate::isa::arm::Decoder;

    const FLAGS: u32 = 0xa805_01c0;
    const TARGET: u32 = 0x500;
    let eret = Decoder::new_arm()
        .decode(&0xe160_006eu32.to_le_bytes())
        .unwrap();
    let mov = Decoder::new_arm()
        .decode(&0xe3a0_0037u32.to_le_bytes())
        .unwrap();
    for (mode, tge, legal) in [
        (0x13, false, true),
        (0x1a, false, true),
        (0x15, false, false),
        (0x00, false, false),
        (0x16, false, false),
        (0x13, true, false),
    ] {
        let mut cpu = make_cpu();
        cpu.configure_fp_profile(Aarch32Isa::V8A32);
        cpu.cp15.scr = 1;
        cpu.set_nonsecure(true);
        cpu.change_mode(ProcessorMode::Hyp);
        cpu.cp15.hcr = u32::from(tge) << 27;
        cpu.cp15.elr_hyp = TARGET;
        cpu.spsr_hyp = Psr::from_u32(FLAGS | mode);
        let mut memory = make_mem();
        let mut executor = Executor::new(&mut cpu, &mut memory);
        executor.exclusive_monitor.address = Some(0x800);
        executor.exclusive_monitor.size = 4;
        assert!(matches!(
            executor.execute(&eret),
            ExecResult::Branch(TARGET)
        ));
        assert_eq!(executor.exclusive_monitor.address, None);
        let expected = if legal {
            FLAGS | mode
        } else {
            FLAGS | 0x0010_001a
        };
        assert_eq!(executor.cpu.cpsr.to_u32(), expected);
        assert!(!executor.cpu.is_secure());

        if legal {
            assert!(matches!(executor.execute(&mov), ExecResult::Continue));
            assert_eq!(executor.cpu.regs[0], 0x37);
        } else {
            assert!(matches!(
                executor.execute(&mov),
                ExecResult::Exception(ExceptionType::HypervisorTrap {
                    syndrome: 0x3a00_0000,
                    undefined: true,
                }),
            ));
            assert_eq!(executor.cpu.regs[0], 0);
        }
    }
}

#[test]
fn legacy_rfe_checks_destination_mode_before_writeback() {
    use crate::config::Aarch32Isa;
    use crate::isa::arm::Decoder;

    for thumb in [false, true] {
        let (decoder, bytes) = if thumb {
            (Decoder::new_thumb(), [0xb0, 0xe9, 0x00, 0xc0])
        } else {
            (Decoder::new_arm(), [0x00, 0x0a, 0xb0, 0xf8])
        };
        let instruction = decoder.decode(&bytes).unwrap();
        assert_eq!(instruction.mnemonic, Mnemonic::RFE);
        for (nonsecure, scr, nsacr, mode, permitted) in [
            (false, 0, 0, 0x12, true),
            (true, 1, 0, 0x11, true),
            (true, 1, 0, 0x13, true),
            (false, 0, 0, 0x15, false),
            (false, 0, 0, 0x1a, false),
            (true, 1, 0, 0x1a, false),
            (true, 1, 0, 0x16, false),
            (true, 1, 1 << 19, 0x11, false),
        ] {
            let mut cpu = make_cpu();
            cpu.configure_fp_profile(Aarch32Isa::V7AVirt);
            cpu.cpsr.t = thumb;
            cpu.set_nonsecure(nonsecure);
            cpu.cp15.scr = scr;
            cpu.cp15.nsacr = nsacr;
            cpu.regs[0] = 0x200;
            let before = cpu.cpsr.to_u32();
            let mut mem = make_mem();
            mem.write_word(0x200, 0x500).unwrap();
            mem.write_word(0x204, mode).unwrap();
            let result = Executor::new(&mut cpu, &mut mem).execute(&instruction);
            if permitted {
                assert!(matches!(result, ExecResult::Branch(0x500)), "{result:?}");
                assert_eq!(cpu.cpsr.mode, mode as u8);
                assert_eq!(cpu.regs[0], 0x208);
            } else {
                assert!(matches!(result, ExecResult::Undefined), "{result:?}");
                assert_eq!(cpu.cpsr.to_u32(), before);
                assert_eq!(cpu.regs[0], 0x200);
                assert_eq!(cpu.is_secure(), !nonsecure);
            }
        }
    }
}

#[test]
fn a32_banked_transfers_require_a_mode_with_an_spsr() {
    use crate::config::Aarch32Isa;
    use crate::isa::arm::Decoder;

    let decoder = Decoder::new_arm();
    let forbidden = [
        (0xe8f2_8001_u32, Mnemonic::LDMIA), // LDMIA r2!, {r0, pc}^
        (0xe8fd_8001, Mnemonic::POP),       // LDMIA sp!, {r0, pc}^
        (0xe8d2_0001, Mnemonic::LDMIA),     // LDMIA r2, {r0}^
        (0xe8c2_0001, Mnemonic::STMIA),     // STMIA r2, {r0}^
        (0xe96d_0001, Mnemonic::PUSH),      // STMDB sp!, {r0}^
        (0xe1b0_f00e, Mnemonic::MOVS),      // MOVS pc, lr
        (0xe25e_f004, Mnemonic::SUBS),      // SUBS pc, lr, #4
    ];
    for mode in [
        ProcessorMode::User,
        ProcessorMode::System,
        ProcessorMode::Hyp,
    ] {
        for (raw, expected_mnemonic) in forbidden {
            for (predicate, address) in [(14, 0x200), (14, 0x201), (0, 0x200)] {
                let raw = (raw & 0x0fff_ffff) | (predicate << 28);
                let insn = decoder.decode(&raw.to_le_bytes()).unwrap();
                assert_eq!(insn.mnemonic, expected_mnemonic);
                let mut cpu = make_cpu();
                cpu.configure_fp_profile(Aarch32Isa::V7AVirt);
                cpu.change_mode(mode);
                cpu.cpsr.z = false;
                cpu.regs[0] = 0x55;
                cpu.regs[2] = address;
                cpu.regs[13] = address;
                cpu.regs[14] = 0x500;
                let original = cpu.regs;
                let cpsr = cpu.cpsr.to_u32();
                let mut mem = make_mem();
                mem.write_word(0x1fc, 0x72).unwrap();
                mem.write_word(0x200, 0x73).unwrap();
                mem.write_word(0x204, 0x500).unwrap();
                let result = Executor::new(&mut cpu, &mut mem).execute(&insn);
                if predicate == 14 {
                    assert!(
                        matches!(
                            result,
                            ExecResult::Exception(ExceptionType::UndefinedInstruction)
                        ),
                        "{mode:?}, {raw:#010x}, address {address:#x} produced {result:?}",
                    );
                } else {
                    assert!(matches!(result, ExecResult::Continue), "{result:?}");
                }
                assert_eq!(cpu.regs, original);
                assert_eq!(cpu.cpsr.to_u32(), cpsr);
                assert_eq!(mem.read_word(0x1fc).unwrap(), 0x72);
                assert_eq!(mem.read_word(0x200).unwrap(), 0x73);
            }
        }
    }

    for (mode, raw) in [
        (ProcessorMode::Supervisor, 0xe8fd_8001_u32), // LDMIA sp!, {r0, pc}^
        (ProcessorMode::User, 0xe8bd_8001),           // POP {r0, pc}
        (ProcessorMode::System, 0xe8bd_8001),
        (ProcessorMode::Hyp, 0xe8bd_8001),
    ] {
        let insn = decoder.decode(&raw.to_le_bytes()).unwrap();
        let mut cpu = make_cpu();
        cpu.configure_fp_profile(Aarch32Isa::V7AVirt);
        cpu.change_mode(mode);
        cpu.spsr_svc.mode = ProcessorMode::Supervisor as u8;
        cpu.regs[13] = 0x200;
        let mut mem = make_mem();
        mem.write_word(0x200, 0x73).unwrap();
        mem.write_word(0x204, 0x500).unwrap();
        let result = Executor::new(&mut cpu, &mut mem).execute(&insn);
        assert!(matches!(result, ExecResult::Branch(0x500)), "{result:?}");
        assert_eq!(cpu.regs[0], 0x73);
        assert_eq!(cpu.regs[13], 0x208);
        assert_eq!(cpu.cpsr.mode, mode as u8);
    }
}

#[test]
fn armv8_thumb_returns_restore_only_admitted_it_state() {
    use crate::config::Aarch32Isa;
    use crate::isa::arm::Decoder;
    use crate::isa::arm::aarch32::cp15::Sctlr;

    const TARGET: u32 = 0x503;
    const FRAME: u32 = 0x200;
    let mut differences = Vec::new();
    for (hyp, code) in [
        (false, [0xb0, 0xe9, 0x00, 0xc0]), // RFEIA r0!
        (true, [0xde, 0xf3, 0x00, 0x8f]),  // ERET
    ] {
        let insn = Decoder::new_thumb().decode(&code).unwrap();
        assert_eq!(
            insn.mnemonic,
            if hyp { Mnemonic::ERET } else { Mnemonic::RFE }
        );
        let handler = if hyp {
            ProcessorMode::Hyp
        } else {
            ProcessorMode::Supervisor
        };
        for (itd, thumb, it, illegal, expected_it) in [
            (false, true, 0x0c, false, 0x0c),
            (true, true, 0x0c, false, 0),
            (true, true, 0x08, false, 0x08),
            (false, true, 0x10, false, 0),
            (false, false, 0x0c, false, 0),
            (false, true, 0x0c, true, 0),
        ] {
            let mut cpu = make_cpu();
            cpu.configure_fp_profile(Aarch32Isa::V8A32);
            cpu.set_nonsecure(true);
            cpu.cp15.scr = 1;
            cpu.change_mode(handler);
            cpu.cpsr.t = true;
            cpu.cp15.sctlr = Sctlr::from_bits(if itd != hyp { 1 << 7 } else { 0 });
            cpu.cp15.hsctlr = Sctlr::from_bits(if itd == hyp { 1 << 7 } else { 0 });
            let saved = Psr {
                mode: if illegal { 0x15 } else { handler as u8 },
                t: thumb,
                it_state: it,
                n: true,
                ..Psr::from_u32(0x13)
            };
            cpu.regs[0] = FRAME;
            cpu.cp15.elr_hyp = TARGET;
            cpu.spsr_hyp = saved.clone();
            let mut memory = make_mem();
            memory.write_word(FRAME, TARGET).unwrap();
            memory.write_word(FRAME + 4, saved.to_u32()).unwrap();
            let actual = Executor::new(&mut cpu, &mut memory).execute(&insn);
            let expected_thumb = thumb && !illegal;
            let expected_target = TARGET & if expected_thumb { !1 } else { !3 };
            if !matches!(actual, ExecResult::Branch(address) if address == expected_target)
                || cpu.cpsr.it_state != expected_it
                || cpu.cpsr.il != illegal
                || cpu.cpsr.t != expected_thumb
                || cpu.cpsr.mode != handler as u8
                || !cpu.cpsr.n
                || cpu.regs[0] != if hyp { FRAME } else { FRAME + 8 }
            {
                differences.push(format!(
                    "{:?} itd={itd} thumb={thumb} it={it:#x} illegal={illegal}: {actual:?}, saved={:#x}, cpsr={:#x}, r0={:#x}",
                    insn.mnemonic, saved.to_u32(), cpu.cpsr.to_u32(), cpu.regs[0]
                ));
            }
        }
    }
    assert!(differences.is_empty(), "{differences:#?}");
}
