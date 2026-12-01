//! VFP memory regressions, including n45ap's context save and graphics loads.
use super::*;

#[test]
fn springboard_scalar_load_preserves_frame_pointer() {
    // Captured sequence at 0x30bd2368: VLDR s15,[r7,#-0x54], then
    // VLDR s14,[r7,#-0x178]. The old pair-transfer classifier mistakes
    // the first load for VMOV r7,r7,{s10,s11}, corrupting the frame pointer.
    let mut cpu = Armv7Cpu::new();
    let mut mem = FlatMemory::new(0x1000, 0);
    cpu.regs[7] = 0x400;
    cpu.vfp.write_s_bits(10, 0x43a0_0000);
    cpu.vfp.write_s_bits(11, 0x43f0_0000);
    mem.write_word(0x400 - 0x54, 0x43f0_0000).unwrap();
    mem.write_word(0x400 - 0x178, 0x43a0_0000).unwrap();
    let regs = cpu.regs;
    assert!(matches!(
        exec_one(&mut cpu, &mut mem, 0xed57_7a15),
        ExecResult::Continue
    ));
    assert_eq!(cpu.regs, regs, "VLDR must not write any core register");
    assert_eq!(cpu.vfp.read_s_bits(15), 0x43f0_0000);
    assert!(matches!(
        exec_one(&mut cpu, &mut mem, 0xed17_7a5e),
        ExecResult::Continue
    ));
    assert_eq!(cpu.regs, regs);
    assert_eq!(cpu.vfp.read_s_bits(14), 0x43a0_0000);
    assert_eq!(cpu.vfp.read_s_bits(10), 0x43a0_0000);
    assert_eq!(cpu.vfp.read_s_bits(11), 0x43f0_0000);
}

#[test]
fn scalar_vfp_memory_encodings_do_not_alias_core_pair_transfers() {
    use rax::isa::arm::decoder::operand::{FpRegister, MemOperand, Operand, Register};
    // Exhaust the fields that formerly collided: D, Vd, U, L and imm8,
    // in both single- and double-precision memory forms (65,536 cases).
    let mut count = 0;
    for coproc in [10u32, 11] {
        for d in 0..2 {
            for vd in 0..16 {
                for up in 0..2 {
                    for load in 0..2 {
                        for imm8 in 0..256 {
                            let raw = 0xed07_0000
                                | (up << 23)
                                | (d << 22)
                                | (load << 20)
                                | (vd << 12)
                                | (coproc << 8)
                                | imm8;
                            let insn = Aarch32Decoder::decode(raw).unwrap();
                            assert_eq!(
                                insn.mnemonic,
                                if load == 1 {
                                    Mnemonic::VLDR
                                } else {
                                    Mnemonic::VSTR
                                },
                                "{raw:#010x}"
                            );
                            let fp = if coproc == 10 {
                                FpRegister::s(((vd << 1) | d) as u8)
                            } else {
                                FpRegister::d(((d << 4) | vd) as u8)
                            };
                            let offset = i64::from(imm8) * if up == 1 { 4 } else { -4 };
                            assert_eq!(insn.operands[0], Operand::FpReg(fp), "{raw:#010x}");
                            assert_eq!(
                                insn.operands[1],
                                Operand::Mem(MemOperand::imm_offset(
                                    Register::raw(7, false, false),
                                    offset
                                )),
                                "{raw:#010x}"
                            );
                            count += 1;
                        }
                    }
                }
            }
        }
    }
    assert_eq!(count, 65536);
}

#[test]
fn scalar_vfp_alias_fix_preserves_condition_and_native_rejection() {
    use rax::smir::ir::types::SourceArch;
    use rax::smir::lift::aarch32::Aarch32Lifter;
    use rax::smir::lift::{LiftContext, LiftError, SmirLifter};
    let mut cpu = Armv7Cpu::new();
    let mut mem = FlatMemory::new(0x1000, 0);
    cpu.regs[7] = 0xffff_ffff;
    cpu.cpsr.z = false;
    let regs = cpu.regs;
    // EQ false: neither the load nor an incorrectly selected core transfer
    // may run. The address is intentionally unmapped.
    assert!(matches!(
        exec_one(&mut cpu, &mut mem, 0x0d57_7a15),
        ExecResult::Continue
    ));
    assert_eq!(cpu.regs, regs);
    let mut lifter = Aarch32Lifter::new();
    let mut context = LiftContext::new(SourceArch::Aarch32);
    for raw in [0xed57_7a15u32, 0xed47_7a15, 0xed57_7b15, 0xed47_7b15] {
        assert!(matches!(
            lifter.lift_insn(0x1000, &raw.to_le_bytes(), &mut context),
            Err(LiftError::Unsupported { .. })
        ));
    }
}

#[test]
fn vldm_vstm_transfer_double_register_lists_and_writeback() {
    let mut cpu = Armv7Cpu::new();
    let mut mem = FlatMemory::new(0x1000, 0);

    assert_eq!(
        Aarch32Decoder::decode(0xEC81_0B06).unwrap().mnemonic,
        Mnemonic::VSTM
    );
    assert_eq!(
        Aarch32Decoder::decode(0xECB1_0B06).unwrap().mnemonic,
        Mnemonic::VLDM
    );

    cpu.regs[1] = 0x100;
    cpu.vfp.write_d_bits(0, 0x0123_4567_89ab_cdef);
    cpu.vfp.write_d_bits(1, 0xfedc_ba98_7654_3210);
    cpu.vfp.write_d_bits(2, 0x0bad_f00d_cafe_babe);

    assert!(matches!(
        exec_one(&mut cpu, &mut mem, 0xECA1_0B06),
        ExecResult::Continue
    ));
    assert_eq!(cpu.regs[1], 0x118);
    assert_eq!(mem.read_word(0x100).unwrap(), 0x89ab_cdef);
    assert_eq!(mem.read_word(0x104).unwrap(), 0x0123_4567);
    assert_eq!(mem.read_word(0x110).unwrap(), 0xcafe_babe);
    assert_eq!(mem.read_word(0x114).unwrap(), 0x0bad_f00d);

    cpu.vfp.write_d_bits(0, 0);
    cpu.vfp.write_d_bits(1, 0);
    cpu.vfp.write_d_bits(2, 0);
    cpu.regs[1] = 0x100;
    assert!(matches!(
        exec_one(&mut cpu, &mut mem, 0xECB1_0B06),
        ExecResult::Continue
    ));
    assert_eq!(cpu.regs[1], 0x118);
    assert_eq!(cpu.vfp.read_d_bits(0), 0x0123_4567_89ab_cdef);
    assert_eq!(cpu.vfp.read_d_bits(1), 0xfedc_ba98_7654_3210);
    assert_eq!(cpu.vfp.read_d_bits(2), 0x0bad_f00d_cafe_babe);
}

#[test]
fn vpush_vpop_transfer_stack_register_lists() {
    let mut cpu = Armv7Cpu::new();
    let mut mem = FlatMemory::new(0x1000, 0);

    assert_eq!(
        Aarch32Decoder::decode(0xED2D_8B04).unwrap().mnemonic,
        Mnemonic::VPUSH
    );
    assert_eq!(
        Aarch32Decoder::decode(0xECBD_8B04).unwrap().mnemonic,
        Mnemonic::VPOP
    );

    cpu.regs[13] = 0x200;
    cpu.vfp.write_d_bits(8, 0x1111_2222_3333_4444);
    cpu.vfp.write_d_bits(9, 0x5555_6666_7777_8888);

    assert!(matches!(
        exec_one(&mut cpu, &mut mem, 0xED2D_8B04),
        ExecResult::Continue
    ));
    assert_eq!(cpu.regs[13], 0x1f0);
    assert_eq!(mem.read_word(0x1f0).unwrap(), 0x3333_4444);
    assert_eq!(mem.read_word(0x1f4).unwrap(), 0x1111_2222);
    assert_eq!(mem.read_word(0x1f8).unwrap(), 0x7777_8888);
    assert_eq!(mem.read_word(0x1fc).unwrap(), 0x5555_6666);

    cpu.vfp.write_d_bits(8, 0);
    cpu.vfp.write_d_bits(9, 0);
    assert!(matches!(
        exec_one(&mut cpu, &mut mem, 0xECBD_8B04),
        ExecResult::Continue
    ));
    assert_eq!(cpu.regs[13], 0x200);
    assert_eq!(cpu.vfp.read_d_bits(8), 0x1111_2222_3333_4444);
    assert_eq!(cpu.vfp.read_d_bits(9), 0x5555_6666_7777_8888);
}

#[test]
fn vpush_vpop_transfer_single_register_lists() {
    let mut cpu = Armv7Cpu::new();
    let mut mem = FlatMemory::new(0x1000, 0);

    cpu.regs[13] = 0x200;
    cpu.vfp.write_s_bits(16, 0x3f80_0000);
    cpu.vfp.write_s_bits(17, 0x4000_0000);
    cpu.vfp.write_s_bits(18, 0x4040_0000);
    cpu.vfp.write_s_bits(19, 0x4080_0000);

    assert!(matches!(
        exec_one(&mut cpu, &mut mem, 0xED2D_8A04),
        ExecResult::Continue
    ));
    assert_eq!(cpu.regs[13], 0x1f0);
    assert_eq!(mem.read_word(0x1f0).unwrap(), 0x3f80_0000);
    assert_eq!(mem.read_word(0x1fc).unwrap(), 0x4080_0000);

    for reg in 16..20 {
        cpu.vfp.write_s_bits(reg, 0);
    }
    assert!(matches!(
        exec_one(&mut cpu, &mut mem, 0xECBD_8A04),
        ExecResult::Continue
    ));
    assert_eq!(cpu.regs[13], 0x200);
    assert_eq!(cpu.vfp.read_s_bits(16), 0x3f80_0000);
    assert_eq!(cpu.vfp.read_s_bits(17), 0x4000_0000);
    assert_eq!(cpu.vfp.read_s_bits(18), 0x4040_0000);
    assert_eq!(cpu.vfp.read_s_bits(19), 0x4080_0000);
}

#[test]
fn legacy_fstmdbx_stack_save_from_ipod_userspace() {
    // Captured guest opcode at 0x2fe08004. Format-1 stores eight D registers,
    // reserves 17 words (68 bytes), and leaves the extra word untouched.
    let raw = 0xed2d_8b11;
    assert_eq!(
        Aarch32Decoder::decode(raw).unwrap().mnemonic,
        Mnemonic::VPUSH
    );
    let mut cpu = Armv7Cpu::new();
    let mut mem = FlatMemory::new(0x1000, 0);
    cpu.regs[13] = 0x200;
    mem.write_word(0x1fc, 0xa5a5_5a5a).unwrap();
    for d in 8..16 {
        cpu.vfp
            .write_d_bits(d, 0x1122_3344_5566_7700 + u64::from(d));
    }
    assert!(matches!(
        exec_one(&mut cpu, &mut mem, raw),
        ExecResult::Continue
    ));
    assert_eq!(cpu.regs[13], 0x1bc);
    for d in 8..16 {
        let addr = 0x1bc + u32::from(d - 8) * 8;
        assert_eq!(mem.read_word(addr).unwrap(), 0x5566_7700 + u32::from(d));
        assert_eq!(mem.read_word(addr + 4).unwrap(), 0x1122_3344);
        cpu.vfp.write_d_bits(d, 0);
    }
    assert_eq!(mem.read_word(0x1fc).unwrap(), 0xa5a5_5a5a);
    assert!(matches!(
        exec_one(&mut cpu, &mut mem, 0xecbd_8b11),
        ExecResult::Continue
    ));
    assert_eq!(cpu.regs[13], 0x200);
    for d in 8..16 {
        assert_eq!(cpu.vfp.read_d_bits(d), 0x1122_3344_5566_7700 + u64::from(d));
    }
}

#[test]
fn legacy_format_word_is_not_accessed_even_when_unmapped() {
    // One double register occupies [0, 8); the reserved format word [8, 12)
    // is intentionally outside memory. Both directions must succeed.
    let mut cpu = Armv7Cpu::new();
    let mut mem = FlatMemory::new(8, 0);
    cpu.regs[1] = 0;
    cpu.vfp.write_d_bits(0, 0x1234_5678_9abc_def0);
    assert!(matches!(
        exec_one(&mut cpu, &mut mem, 0xeca1_0b03),
        ExecResult::Continue
    ));
    assert_eq!(cpu.regs[1], 12);
    cpu.regs[1] = 0;
    cpu.vfp.write_d_bits(0, 0);
    assert!(matches!(
        exec_one(&mut cpu, &mut mem, 0xecb1_0b03),
        ExecResult::Continue
    ));
    assert_eq!(cpu.regs[1], 12);
    assert_eq!(cpu.vfp.read_d_bits(0), 0x1234_5678_9abc_def0);
}

#[test]
fn legacy_fault_keeps_writeback_and_uncompleted_registers_unchanged() {
    let mut cpu = Armv7Cpu::new();
    let mut mem = FlatMemory::new(12, 0);
    mem.write_word(0, 0x7654_3210).unwrap();
    mem.write_word(4, 0xfedc_ba98).unwrap();
    mem.write_word(8, 0xcccc_cccc).unwrap();
    cpu.regs[1] = 0;
    cpu.vfp.write_d_bits(1, 0x1122_3344_5566_7788);
    assert!(matches!(
        exec_one(&mut cpu, &mut mem, 0xecb1_0b05),
        ExecResult::MemoryFault(_)
    ));
    assert_eq!(cpu.regs[1], 0);
    assert_eq!(cpu.vfp.read_d_bits(0), 0xfedc_ba98_7654_3210);
    assert_eq!(cpu.vfp.read_d_bits(1), 0x1122_3344_5566_7788);
}

#[test]
fn legacy_list_rejects_empty_oversized_and_register_overflow() {
    for raw in [0xeca1_0b01, 0xeca1_0b23, 0xece1_fb05] {
        let mut cpu = Armv7Cpu::new();
        let mut mem = FlatMemory::new(0x1000, 0);
        cpu.regs[1] = 0x200;
        assert!(!matches!(
            exec_one(&mut cpu, &mut mem, raw),
            ExecResult::Continue
        ));
        assert_eq!(cpu.regs[1], 0x200);
    }
}

#[test]
fn legacy_vfp_stays_outside_smir_native_admission() {
    use rax::smir::ir::types::SourceArch;
    use rax::smir::lift::aarch32::Aarch32Lifter;
    use rax::smir::lift::{LiftContext, LiftError, SmirLifter};
    let mut lifter = Aarch32Lifter::new();
    let mut context = LiftContext::new(SourceArch::Aarch32);
    assert!(matches!(
        lifter.lift_insn(0x1000, &0xed2d_8b11u32.to_le_bytes(), &mut context),
        Err(LiftError::Unsupported { .. })
    ));
}
