//! tests::riscv tests

use super::*;
use rax_smir::ir::memory::{FlatMemory, SmirMemory};
use rax_smir::ir::types::SourceArch;
use rax_smir::lift::riscv::{RiscVExtensions, RiscVLifter};
use rax_smir::lift::{LiftContext, SmirLifter};

#[test]
fn rvfp_invalid_rounding_mode_traps_without_writes() {
    let dst = VReg::Virtual(VirtualId(1));
    let fcsr_dst = VReg::Virtual(VirtualId(2));
    let src1 = VReg::Virtual(VirtualId(3));
    let src2 = VReg::Virtual(VirtualId(4));
    let src3 = VReg::Virtual(VirtualId(5));
    let fcsr_src = VReg::Virtual(VirtualId(6));
    let mut ctx = SmirContext::new_riscv();
    ctx.pc = 0x2000;
    ctx.write_vreg(dst, 0x1111);
    ctx.write_vreg(fcsr_dst, 0x2222);
    ctx.write_vreg(src1, 0xffff_ffff_3f80_0000); // boxed 1.0f
    ctx.write_vreg(src2, 0xffff_ffff_4000_0000); // boxed 2.0f
    ctx.write_vreg(src3, 0);
    ctx.write_vreg(fcsr_src, 0);

    let block = SmirBlock {
        id: BlockId(0),
        guest_pc: 0x2000,
        phis: vec![],
        ops: vec![SmirOp::new(
            OpId(0),
            0x2004,
            OpKind::RvFp {
                dst,
                fcsr_dst,
                src1,
                src2,
                src3,
                fcsr_src,
                op: rax_model_riscv::Op::FaddS,
                rm_field: 0b101,
                xlen: 64,
            },
        )],
        terminator: Terminator::Trap {
            kind: TrapKind::Halt,
        },
        extent: None,
        exec_count: 0,
    };
    let interp = SmirInterpreter::new();
    let mut memory = FlatMemory::new(0x1000);

    let exit = interp.execute_block(&mut ctx, &mut memory, &block);

    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::Undefined {
            addr: 0x2004,
            opcode: 0
        })
    ));
    assert_eq!(ctx.read_vreg(dst), 0x1111);
    assert_eq!(ctx.read_vreg(fcsr_dst), 0x2222);
    assert!(ctx.exit_reason.is_none());
}

/// A generic SMIR shift masks its count with six bits, so the lifter has to
/// reduce the counts of RV32 to five.
#[test]
fn rv32_register_shifts_use_five_bits_of_the_count() {
    let mut lifter = RiscVLifter::new_rv32(RiscVExtensions::rv64gc());
    let mut lift = LiftContext::new(SourceArch::RiscV32);
    // `op rd, x11, x12` with x11 = 0x81234567 and x12 = 56.
    for (word, expected) in [
        (0x00c5_96b3, 0x6700_0000), // sll
        (0x00c5_d733, 0x0000_0081), // srl
        (0x40c5_d7b3, 0xffff_ff81), // sra
        (0x28c5_9833, 0x8123_4567), // bset
        (0x48c5_98b3, 0x8023_4567), // bclr
        (0x68c5_9933, 0x8023_4567), // binv
        (0x48c5_d9b3, 0x0000_0001), // bext
        (0x60c5_9a33, 0x6781_2345), // rol
        (0x60c5_dab3, 0x2345_6781), // ror
    ] {
        let word: u32 = word;
        let expected: u32 = expected;
        let lifted = lifter
            .lift_insn(0x1000, &word.to_le_bytes(), &mut lift)
            .unwrap();
        let mut ctx = SmirContext::new_riscv();
        let register = |index| VReg::Arch(ArchReg::RiscV(RiscVReg::X(index)));
        ctx.write_vreg(register(11), 0x8123_4567);
        ctx.write_vreg(register(12), 56);
        let interpreter = SmirInterpreter::new();
        let mut memory = FlatMemory::new(0x1000);
        for op in &lifted.ops {
            interpreter.execute_op(&mut ctx, &mut memory, op).unwrap();
        }
        let result = ctx.read_vreg(register((word >> 7 & 31) as u8)) as u32;
        assert_eq!(result, expected, "{word:#010x}: {:?}", lifted.ops);
    }
}

/// Unprivileged ISA, "Division Operations", table 11: a division by zero has a
/// quotient with all bits set and the dividend as remainder, and the quotient of
/// the least number and -1 is the least number with the remainder 0.
#[test]
fn riscv_divisions_by_zero_and_overflowing_quotients_have_their_results() {
    let x = |index| VReg::Arch(ArchReg::RiscV(RiscVReg::X(index)));
    let (quot, rem, src1, src2) = (x(5), Some(x(6)), x(7), SrcOperand::Reg(x(8)));
    let flags = FlagUpdate::None;
    let interpreter = SmirInterpreter::new();
    let mut memory = FlatMemory::new(0x1000);
    let mut run = |kind: OpKind, dividend: u64, divisor: u64| {
        let mut ctx = SmirContext::new_riscv();
        ctx.write_vreg(x(7), dividend);
        ctx.write_vreg(x(8), divisor);
        interpreter
            .execute_op(&mut ctx, &mut memory, &SmirOp::new(OpId(0), 0x1000, kind))
            .unwrap();
        assert!(ctx.exit_reason.is_none(), "{:?}", ctx.exit_reason);
        (ctx.read_vreg(quot), ctx.read_vreg(x(6)))
    };
    for width in [OpWidth::W32, OpWidth::W64] {
        let mask = width.mask();
        let least = 1 << (width.bits() - 1);
        let unsigned = OpKind::DivU {
            quot,
            rem,
            src1,
            src2: src2.clone(),
            width,
            flags,
        };
        let signed = OpKind::DivS {
            quot,
            rem,
            src1,
            src2: src2.clone(),
            width,
            flags,
        };
        // The upper half of the divisor does not count for W32.
        let zero = u64::from(width == OpWidth::W32) << 40;
        for dividend in [0, 1, least, mask] {
            for kind in [&unsigned, &signed] {
                let results = run(kind.clone(), dividend, zero);
                assert_eq!(results, (mask, dividend), "{kind:?} of {dividend:#x}");
            }
        }
        assert_eq!(run(signed, least, mask), (least, 0), "{width:?}");
    }
}

#[test]
fn rvfp_rv32_integer_destination_is_zero_extended_to_xlen() {
    let dst = VReg::Virtual(VirtualId(1));
    let src1 = VReg::Virtual(VirtualId(2));
    let src2 = VReg::Virtual(VirtualId(3));
    let src3 = VReg::Virtual(VirtualId(4));
    let fcsr = VReg::Virtual(VirtualId(5));
    let mut ctx = SmirContext::new_riscv();
    ctx.write_vreg(src1, 0xffff_ffff_bfc0_0000); // boxed -1.5f
    ctx.write_vreg(src2, 0);
    ctx.write_vreg(src3, 0);
    ctx.write_vreg(fcsr, 0);

    let interp = SmirInterpreter::new();
    let mut memory = FlatMemory::new(0x1000);
    interp
        .execute_op(
            &mut ctx,
            &mut memory,
            &SmirOp::new(
                OpId(0),
                0x1000,
                OpKind::RvFp {
                    dst,
                    fcsr_dst: fcsr,
                    src1,
                    src2,
                    src3,
                    fcsr_src: fcsr,
                    op: rax_model_riscv::Op::FcvtWS,
                    rm_field: 1,
                    xlen: 32,
                },
            ),
        )
        .unwrap();

    assert_eq!(ctx.read_vreg(dst), 0xffff_ffff);
    assert_eq!(ctx.read_vreg(fcsr) & 1, 1);
}
#[test]
fn rv_vector_load_uses_current_scalar_vreg_address() {
    let current_x10 = VReg::Virtual(VirtualId(7));
    let mut ctx = SmirContext::new_riscv();
    let mut memory = FlatMemory::new(0x1000);
    let stale_addr = 0x100;
    let current_addr = 0x200;
    let stale_lane = 0x1111_2222u32.to_le_bytes();
    let current_lane = 0xAABB_CCDDu32.to_le_bytes();

    ctx.write_arch_reg(ArchReg::RiscV(RiscVReg::X(10)), stale_addr);
    ctx.write_vreg(current_x10, current_addr);
    ctx.write_arch_reg(ArchReg::RiscV(RiscVReg::Csr(0xc20)), 1); // vl
    ctx.write_arch_reg(ArchReg::RiscV(RiscVReg::Csr(0xc21)), 0x10); // e32,m1
    memory.write(stale_addr, &stale_lane).unwrap();
    memory.write(current_addr, &current_lane).unwrap();

    // vle32.v v1,(a0)
    let insn = (1 << 25) | (10 << 15) | (6 << 12) | (1 << 7) | 0x07;
    let state = rv_vector_test_state(current_x10);
    exec_rv_vector(&mut ctx, &mut memory, insn, 64, 0, &state);

    let ArchRegState::RiscV(rv) = &ctx.arch_regs else {
        panic!("expected RISC-V context");
    };
    assert_eq!(&rv.v[1][0..4], &current_lane);
    assert_ne!(&rv.v[1][0..4], &stale_lane);
}

#[test]
fn rv_vector_load_fault_commits_completed_elements_and_faulting_vstart() {
    let mut ctx = SmirContext::new_riscv();
    let mut memory = FlatMemory::new(0x10a);
    let x10 = VReg::Arch(ArchReg::RiscV(RiscVReg::X(10)));
    let vl = VReg::Arch(ArchReg::RiscV(RiscVReg::Csr(0xc20)));
    let vtype = VReg::Arch(ArchReg::RiscV(RiscVReg::Csr(0xc21)));
    let vstart = VReg::Arch(ArchReg::RiscV(RiscVReg::Csr(0x008)));
    ctx.write_vreg(x10, 0x100);
    ctx.write_vreg(vl, 4);
    ctx.write_vreg(vtype, 0x10); // e32,m1
    ctx.write_vreg(vstart, 0);
    memory.write(0x100, &[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();

    let ArchRegState::RiscV(rv) = &mut ctx.arch_regs else {
        panic!("expected RISC-V context");
    };
    rv.v[1] = [0xaa; 16];

    // The third vle32 element at 0x108 crosses the end of memory.
    let insn = (1 << 25) | (10 << 15) | (6 << 12) | (1 << 7) | 0x07;
    exec_rv_vector(
        &mut ctx,
        &mut memory,
        insn,
        64,
        0x1040,
        &rv_vector_test_state(x10),
    );

    assert!(matches!(
        ctx.exit_reason,
        Some(ExitReason::Undefined {
            addr: 0x1040,
            opcode
        }) if opcode == insn
    ));
    let ArchRegState::RiscV(rv) = &ctx.arch_regs else {
        panic!("expected RISC-V context");
    };
    assert_eq!(&rv.v[1][..8], &[1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(&rv.v[1][8..], &[0xaa; 8]);
    assert_eq!(rv.vstart, 2);
    assert_eq!(ctx.read_vreg(vstart), 2);
}

#[test]
fn rv_whole_register_load_ignores_vill_and_uses_encoded_eew_vstart() {
    let mut ctx = SmirContext::new_riscv();
    let mut memory = FlatMemory::new(0x200);
    let x10 = VReg::Arch(ArchReg::RiscV(RiscVReg::X(10)));
    let vl = VReg::Arch(ArchReg::RiscV(RiscVReg::Csr(0xc20)));
    let vtype = VReg::Arch(ArchReg::RiscV(RiscVReg::Csr(0xc21)));
    let vstart = VReg::Arch(ArchReg::RiscV(RiscVReg::Csr(0x008)));
    ctx.write_vreg(x10, 0x100);
    ctx.write_vreg(vl, 0);
    ctx.write_vreg(vtype, 1u64 << 63);
    ctx.write_vreg(vstart, 1); // one e32 element = four bytes
    let bytes: Vec<u8> = (0..16).collect();
    memory.write(0x100, &bytes).unwrap();

    let ArchRegState::RiscV(rv) = &mut ctx.arch_regs else {
        panic!("expected RISC-V context");
    };
    rv.v[2] = [0xaa; 16];

    // vl1re32.v v2,(a0)
    let insn = (1 << 25) | (0b01000 << 20) | (10 << 15) | (6 << 12) | (2 << 7) | 0x07;
    exec_rv_vector(
        &mut ctx,
        &mut memory,
        insn,
        64,
        0x1050,
        &rv_vector_test_state(x10),
    );

    assert!(ctx.exit_reason.is_none());
    let ArchRegState::RiscV(rv) = &ctx.arch_regs else {
        panic!("expected RISC-V context");
    };
    assert_eq!(&rv.v[2][..4], &[0xaa; 4]);
    assert_eq!(&rv.v[2][4..], &bytes[4..]);
    assert_eq!(rv.vstart, 0);
    assert_eq!(ctx.read_vreg(vstart), 0);
    assert_eq!(ctx.read_vreg(vtype), 1u64 << 63);
}

#[test]
fn rv_vector_vfncvt_fp16_to_integer8_commits_values_and_flags() {
    let mut ctx = SmirContext::new_riscv();
    let mut memory = FlatMemory::new(0x1000);
    let x10 = VReg::Arch(ArchReg::RiscV(RiscVReg::X(10)));
    let fcsr = VReg::Arch(ArchReg::RiscV(RiscVReg::Csr(0x003)));
    let vl = VReg::Arch(ArchReg::RiscV(RiscVReg::Csr(0xc20)));
    let vtype = VReg::Arch(ArchReg::RiscV(RiscVReg::Csr(0xc21)));
    ctx.write_vreg(fcsr, 0);
    ctx.write_vreg(vl, 4);
    ctx.write_vreg(vtype, 0); // e8,m1

    let ArchRegState::RiscV(rv) = &mut ctx.arch_regs else {
        panic!("expected RISC-V context");
    };
    rv.v[1] = [0xa5; 16];
    for (lane, bits) in [0x3e00u16, 0xbc00, 0x5c00, 0x7e00].into_iter().enumerate() {
        rv.v[2][lane * 2..lane * 2 + 2].copy_from_slice(&bits.to_le_bytes());
    }

    // vfncvt.xu.f.w v1,v2: {1.5, -1, 256, qNaN} -> {2, 0, 255, 255}.
    let insn = (0b010010 << 26)
        | (1 << 25)
        | (2 << 20)
        | (0b10000 << 15)
        | (0b001 << 12)
        | (1 << 7)
        | 0x57;
    exec_rv_vector(
        &mut ctx,
        &mut memory,
        insn,
        64,
        0x1080,
        &rv_vector_test_state(x10),
    );

    assert!(ctx.exit_reason.is_none());
    let ArchRegState::RiscV(rv) = &ctx.arch_regs else {
        panic!("expected RISC-V context");
    };
    assert_eq!(&rv.v[1][0..4], &[2, 0, u8::MAX, u8::MAX]);
    assert_eq!(
        ctx.read_vreg(fcsr),
        u64::from(rax_model_riscv::float::fflags::NX | rax_model_riscv::float::fflags::NV)
    );
    assert_eq!(ctx.read_vreg(vl), 4);
    assert_eq!(ctx.read_vreg(vtype), 0);
}

#[test]
fn rv_vector_reserved_encoding_exits_without_committing_state() {
    let mut ctx = SmirContext::new_riscv();
    let mut memory = FlatMemory::new(0x2000);
    let x10 = VReg::Arch(ArchReg::RiscV(RiscVReg::X(10)));
    let fcsr = VReg::Arch(ArchReg::RiscV(RiscVReg::Csr(0x003)));
    let vl = VReg::Arch(ArchReg::RiscV(RiscVReg::Csr(0xc20)));
    let vtype = VReg::Arch(ArchReg::RiscV(RiscVReg::Csr(0xc21)));
    ctx.write_vreg(fcsr, 7 << 5); // reserved frm=111
    ctx.write_vreg(vl, 0); // must not suppress frm validation
    ctx.write_vreg(vtype, 0x10); // e32,m1

    let before = [0xa5; 16];
    let ArchRegState::RiscV(rv) = &mut ctx.arch_regs else {
        panic!("expected RISC-V context");
    };
    rv.v[1] = before;

    // vfsgnj.vv v1,v2,v3 is exact, but every OPFVV/OPFVF instruction still
    // requires frm to hold an architecturally valid encoding.
    let insn =
        (0b001000 << 26) | (1 << 25) | (2 << 20) | (3 << 15) | (0b001 << 12) | (1 << 7) | 0x57;
    exec_rv_vector(
        &mut ctx,
        &mut memory,
        insn,
        64,
        0x1000,
        &rv_vector_test_state(x10),
    );

    assert!(matches!(
        ctx.exit_reason,
        Some(ExitReason::Undefined {
            addr: 0x1000,
            opcode
        }) if opcode == insn
    ));
    let ArchRegState::RiscV(rv) = &ctx.arch_regs else {
        panic!("expected RISC-V context");
    };
    assert_eq!(rv.v[1], before);
    assert_eq!(ctx.read_vreg(fcsr), 7 << 5);
    assert_eq!(ctx.read_vreg(vl), 0);
    assert_eq!(ctx.read_vreg(vtype), 0x10);
}

#[test]
fn rv_vector_vid_reserved_vs2_exits_without_committing_state() {
    let mut ctx = SmirContext::new_riscv();
    let mut memory = FlatMemory::new(0x2000);
    let x10 = VReg::Arch(ArchReg::RiscV(RiscVReg::X(10)));
    let vl = VReg::Arch(ArchReg::RiscV(RiscVReg::Csr(0xc20)));
    let vtype = VReg::Arch(ArchReg::RiscV(RiscVReg::Csr(0xc21)));
    ctx.write_vreg(vl, 4);
    ctx.write_vreg(vtype, 0); // e8,m1

    let before = [0xa5; 16];
    let ArchRegState::RiscV(rv) = &mut ctx.arch_regs else {
        panic!("expected RISC-V context");
    };
    rv.v[1] = before;

    // vid.v v1 with reserved vs2=v3 must trap before filling lane indices.
    let insn = (0b010100 << 26)
        | (1 << 25)
        | (3 << 20)
        | (0b10001 << 15)
        | (0b010 << 12)
        | (1 << 7)
        | 0x57;
    exec_rv_vector(
        &mut ctx,
        &mut memory,
        insn,
        64,
        0x1090,
        &rv_vector_test_state(x10),
    );

    assert!(matches!(
        ctx.exit_reason,
        Some(ExitReason::Undefined {
            addr: 0x1090,
            opcode
        }) if opcode == insn
    ));
    let ArchRegState::RiscV(rv) = &ctx.arch_regs else {
        panic!("expected RISC-V context");
    };
    assert_eq!(rv.v[1], before);
    assert_eq!(ctx.read_vreg(vl), 4);
    assert_eq!(ctx.read_vreg(vtype), 0);
}

#[test]
fn rv_vector_widening_overlap_exits_without_committing_state() {
    let mut ctx = SmirContext::new_riscv();
    let mut memory = FlatMemory::new(0x2000);
    let x10 = VReg::Arch(ArchReg::RiscV(RiscVReg::X(10)));
    let vl = VReg::Arch(ArchReg::RiscV(RiscVReg::Csr(0xc20)));
    let vtype = VReg::Arch(ArchReg::RiscV(RiscVReg::Csr(0xc21)));
    ctx.write_vreg(vl, 1);
    ctx.write_vreg(vtype, 0x10); // e32,m1

    let before_v0 = [0x5a; 16];
    let before_v1 = [0xa5; 16];
    let ArchRegState::RiscV(rv) = &mut ctx.arch_regs else {
        panic!("expected RISC-V context");
    };
    rv.v[0] = before_v0;
    rv.v[1] = before_v1;

    // vwadd.vv v0,v0,v2: wide vd={v0,v1}, while narrow vs2=v0 overlaps
    // its low part. The trap must occur before either destination register is
    // committed through the opaque RVV interpreter bridge.
    let insn = (0b110000 << 26) | (1 << 25) | (2 << 15) | (0b010 << 12) | 0x57;
    exec_rv_vector(
        &mut ctx,
        &mut memory,
        insn,
        64,
        0x1100,
        &rv_vector_test_state(x10),
    );

    assert!(matches!(
        ctx.exit_reason,
        Some(ExitReason::Undefined {
            addr: 0x1100,
            opcode
        }) if opcode == insn
    ));
    let ArchRegState::RiscV(rv) = &ctx.arch_regs else {
        panic!("expected RISC-V context");
    };
    assert_eq!(rv.v[0], before_v0);
    assert_eq!(rv.v[1], before_v1);
    assert_eq!(ctx.read_vreg(vl), 1);
    assert_eq!(ctx.read_vreg(vtype), 0x10);
}

#[test]
fn rv_vector_fp_sew8_exits_without_committing_state() {
    let mut ctx = SmirContext::new_riscv();
    let mut memory = FlatMemory::new(0x2000);
    let x10 = VReg::Arch(ArchReg::RiscV(RiscVReg::X(10)));
    let vl = VReg::Arch(ArchReg::RiscV(RiscVReg::Csr(0xc20)));
    let vtype = VReg::Arch(ArchReg::RiscV(RiscVReg::Csr(0xc21)));
    ctx.write_vreg(vl, 1);
    ctx.write_vreg(vtype, 0x00); // e8,m1

    let before_v1 = [0x5a; 16];
    let ArchRegState::RiscV(rv) = &mut ctx.arch_regs else {
        panic!("expected RISC-V context");
    };
    rv.v[1] = before_v1;

    // vfadd.vv v1,v2,v3 would consume unsupported FP8 operands. The opaque
    // RVV bridge must reject it at the instruction frontier before committing
    // any destination state.
    let insn = (1 << 25) | (2 << 20) | (3 << 15) | (0b001 << 12) | (1 << 7) | 0x57;
    exec_rv_vector(
        &mut ctx,
        &mut memory,
        insn,
        64,
        0x1200,
        &rv_vector_test_state(x10),
    );

    assert!(matches!(
        ctx.exit_reason,
        Some(ExitReason::Undefined {
            addr: 0x1200,
            opcode
        }) if opcode == insn
    ));
    let ArchRegState::RiscV(rv) = &ctx.arch_regs else {
        panic!("expected RISC-V context");
    };
    assert_eq!(rv.v[1], before_v1);
    assert_eq!(ctx.read_vreg(vl), 1);
    assert_eq!(ctx.read_vreg(vtype), 0x00);
}
