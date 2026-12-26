//! Register reads that a name alone does not show: status flags behind a
//! register name, and packet-entry values in Hexagon packets.

use super::*;
use crate::ir::X86InstructionBytes;
use crate::ir::ops::X86XSaveKind;

fn arm(register: ArmReg) -> VReg {
    VReg::Arch(ArchReg::Arm(register))
}

fn hexagon(index: u8) -> VReg {
    VReg::Arch(ArchReg::Hexagon(HexagonReg::R(index)))
}

fn function(ops: Vec<OpKind>) -> SmirFunction {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
    for (index, kind) in ops.into_iter().enumerate() {
        builder.push_op(0x1000 + 4 * index as u64, kind);
    }
    builder.set_terminator(Terminator::Return { values: Vec::new() });
    builder.finish()
}

fn compare(left: u8, right: u8) -> OpKind {
    OpKind::Cmp {
        src1: arm(ArmReg::X(left)),
        src2: SrcOperand::Reg(arm(ArmReg::X(right))),
        width: OpWidth::W64,
    }
}

/// A branch on NZCV reads the flags that the compare before it wrote.
#[test]
fn a_branch_on_nzcv_keeps_the_compare_before_it() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
    let targets = [builder.create_block(0x2000), builder.create_block(0x3000)];
    builder.push_op(0x1000, compare(1, 2));
    builder.set_terminator(Terminator::CondBranch {
        cond: arm(ArmReg::Nzcv),
        true_target: targets[0],
        false_target: targets[1],
    });
    for target in targets {
        // Both successors overwrite the flags before anything reads them.
        builder.switch_to_block(target);
        builder.push_op(0x2000, compare(3, 4));
        builder.set_terminator(Terminator::Return { values: Vec::new() });
    }
    let mut branch = builder.finish();
    optimize_function(&mut branch, OptLevel::O2);
    assert_eq!(branch.blocks[0].ops.len(), 1);
}

/// A shifted second factor is a read of its register.
#[test]
fn a_shifted_factor_keeps_its_definition() {
    let mut product = function(vec![
        OpKind::Mov {
            dst: arm(ArmReg::X(5)),
            src: SrcOperand::Reg(arm(ArmReg::X(1))),
            width: OpWidth::W64,
        },
        OpKind::MulU {
            dst_lo: arm(ArmReg::X(5)),
            dst_hi: None,
            src1: arm(ArmReg::X(3)),
            src2: SrcOperand::Shifted {
                reg: arm(ArmReg::X(5)),
                shift: ShiftOp::Lsl,
                amount: 1,
            },
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        },
    ]);
    optimize_function(&mut product, OptLevel::O2);
    assert_eq!(product.blocks[0].ops.len(), 2);
}

/// `cmp x1, x2; mrs x0, nzcv; cmp x3, x4`, as the AArch64 lifter emits it.
#[test]
fn a_masked_read_of_nzcv_keeps_the_compare_before_it() {
    for level in [OptLevel::O1, OptLevel::O2] {
        let mut read = function(vec![
            compare(1, 2),
            OpKind::And {
                dst: VReg::virt(0),
                src1: arm(ArmReg::Nzcv),
                src2: SrcOperand::Imm(0xf000_0000),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
            OpKind::Mov {
                dst: arm(ArmReg::X(0)),
                src: SrcOperand::Reg(VReg::virt(0)),
                width: OpWidth::W64,
            },
            compare(3, 4),
        ]);
        optimize_function(&mut read, level);
        let compares = read.blocks[0]
            .ops
            .iter()
            .filter(|op| matches!(op.kind, OpKind::Cmp { .. }))
            .count();
        assert_eq!(compares, 2, "{level:?}: {:?}", read.blocks[0].ops);
    }
}

/// A copy of NZCV holds the old flags after the next compare.
#[test]
fn a_copy_of_nzcv_is_not_replaced_after_the_flags_change() {
    for level in [OptLevel::O1, OptLevel::O2] {
        let mut copy = function(vec![
            OpKind::Mov {
                dst: arm(ArmReg::X(0)),
                src: SrcOperand::Reg(arm(ArmReg::Nzcv)),
                width: OpWidth::W64,
            },
            compare(3, 4),
            OpKind::Add {
                dst: arm(ArmReg::X(1)),
                src1: arm(ArmReg::X(5)),
                src2: SrcOperand::Reg(arm(ArmReg::X(0))),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        ]);
        optimize_function(&mut copy, level);
        assert!(
            copy.blocks[0].ops.iter().any(|op| matches!(
                op.kind,
                OpKind::Add {
                    src2: SrcOperand::Reg(VReg::Arch(ArchReg::Arm(ArmReg::X(0)))),
                    ..
                }
            )),
            "{level:?}: {:?}",
            copy.blocks[0].ops
        );
    }
}

/// The load of one lane of a masked EVEX memory operand, as it is lifted: the
/// mask bit from K3, a zero, and a load that replaces the zero.
///
/// The native replay looks for exactly this sequence with K3 in the place of
/// its copy. Without the instruction bytes there is no replay, and the zero is
/// dead.
#[test]
fn an_instruction_for_native_replay_keeps_both_definitions_of_a_temporary() {
    let [copy, scalar] = [VReg::virt(0), VReg::virt(1)];
    let opmask = VReg::Arch(ArchReg::X86(X86Reg::K(3)));
    let ops = vec![
        OpKind::Mov {
            dst: copy,
            src: SrcOperand::Reg(opmask),
            width: OpWidth::W64,
        },
        OpKind::Mov {
            dst: scalar,
            src: SrcOperand::Imm(0),
            width: OpWidth::W64,
        },
        OpKind::Load {
            dst: scalar,
            addr: Address::Direct(VReg::Arch(ArchReg::X86(X86Reg::Rbx))),
            width: MemWidth::B4,
            sign: SignExtend::Zero,
        },
        OpKind::And {
            dst: VReg::Arch(ArchReg::X86(X86Reg::Rax)),
            src1: copy,
            src2: SrcOperand::Reg(scalar),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        },
    ];
    for level in [OptLevel::O1, OptLevel::O2] {
        for (replayed, zeros) in [(true, 1), (false, 0)] {
            let mut lane = function(ops.clone());
            for op in &mut lane.blocks[0].ops {
                op.guest_pc = 0x1000;
            }
            if replayed {
                let bytes = X86InstructionBytes::new(&[0x62, 0xf2, 0x7d, 0x0b, 0x18, 0x03]);
                lane.x86_instruction_bytes
                    .insert((lane.entry, 0x1000), bytes.unwrap());
            }
            optimize_function(&mut lane, level);
            let ops = &lane.blocks[0].ops;
            let is_zero =
                |op: &&SmirOp| matches!(op.kind, OpKind::Mov { dst, .. } if dst == scalar);
            assert_eq!(
                ops.iter().filter(is_zero).count(),
                zeros,
                "{level:?}: {ops:?}"
            );
            assert!(
                matches!(ops.last().unwrap().kind, OpKind::And { src1, .. } if src1 == opmask),
                "{level:?}: {ops:?}"
            );
        }
    }
}

/// FXSAVE and XSAVE store registers that their operations do not name.
#[test]
fn a_state_save_reads_the_vector_registers() {
    let xmm = |index| VReg::Arch(ArchReg::X86(X86Reg::Xmm(index)));
    let select = |mask: u8| OpKind::VBitSelect {
        dst: xmm(1),
        mask: xmm(mask),
        src_true: xmm(3),
        src_false: xmm(4),
        width: VecWidth::V128,
    };
    let addr = Address::Direct(VReg::Arch(ArchReg::X86(X86Reg::Rsi)));
    let saves = [
        OpKind::X86FxSave {
            addr: addr.clone(),
            rex_w: true,
        },
        OpKind::X86XSave {
            addr,
            rex_w: true,
            kind: X86XSaveKind::XSave,
            src_low: VReg::Arch(ArchReg::X86(X86Reg::Rax)),
            src_high: VReg::Arch(ArchReg::X86(X86Reg::Rdx)),
        },
    ];
    for save in saves {
        for level in [OptLevel::O1, OptLevel::O2] {
            let mut save = function(vec![select(5), save.clone(), select(6)]);
            optimize_function(&mut save, level);
            assert_eq!(save.blocks[0].ops.len(), 3, "{level:?}");
        }
    }
    // Without the save, the second selection replaces the first one.
    let mut pair = function(vec![select(5), select(6)]);
    optimize_function(&mut pair, OptLevel::O2);
    assert_eq!(pair.blocks[0].ops.len(), 1);
}

/// Floating-point operations do not name the register with the rounding mode.
#[test]
fn a_control_register_write_is_never_replaced() {
    let write = |register: VReg, source: u8| OpKind::Mov {
        dst: register,
        src: SrcOperand::Reg(arm(ArmReg::X(source))),
        width: OpWidth::W64,
    };
    for (register, writes) in [(ArmReg::Fpcr, 2), (ArmReg::X(9), 1)] {
        for level in [OptLevel::O1, OptLevel::O2] {
            let mut pair = function(vec![write(arm(register), 0), write(arm(register), 1)]);
            optimize_function(&mut pair, level);
            assert_eq!(pair.blocks[0].ops.len(), writes, "{level:?} {register:?}");
        }
    }
}

/// `x4 = nzcv & x4` twice: the first operation sets the flags, so the second
/// one reads another value and is not a repetition.
#[test]
fn a_repeated_operation_on_changed_flags_stays() {
    let mask = |source: ArmReg, flags: FlagUpdate| OpKind::And {
        dst: arm(ArmReg::X(4)),
        src1: arm(source),
        src2: SrcOperand::Reg(arm(ArmReg::X(4))),
        width: OpWidth::W32,
        flags,
    };
    for (source, operations) in [(ArmReg::Nzcv, 2), (ArmReg::X(3), 1)] {
        for level in [OptLevel::O1, OptLevel::O2] {
            let mut repeated = function(vec![
                mask(source, FlagUpdate::All),
                mask(source, FlagUpdate::None),
            ]);
            optimize_function(&mut repeated, level);
            let masks = repeated.blocks[0]
                .ops
                .iter()
                .filter(|op| matches!(op.kind, OpKind::And { .. }))
                .count();
            // Only the levels with value numbering or scalar rewrites remove
            // the repetition.
            let expected = if level == OptLevel::O2 { operations } else { 2 };
            assert_eq!(masks, expected, "{level:?} {source:?}");
        }
    }
}

/// `{ r1 = #5; r2 = add(r3, r1) }`: the addition reads the packet-entry R1.
#[test]
fn a_packet_reads_registers_from_before_the_packet() {
    for level in [OptLevel::O1, OptLevel::O2] {
        let mut packet = function(vec![
            OpKind::HexagonPacketBegin,
            OpKind::Mov {
                dst: hexagon(1),
                src: SrcOperand::Imm(5),
                width: OpWidth::W32,
            },
            OpKind::Add {
                dst: hexagon(2),
                src1: hexagon(3),
                src2: SrcOperand::Reg(hexagon(1)),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
            OpKind::HexagonPacketCommit,
        ]);
        optimize_function(&mut packet, level);
        assert!(
            packet.blocks[0].ops.iter().any(|op| matches!(
                op.kind,
                OpKind::Add {
                    src2: SrcOperand::Reg(VReg::Arch(ArchReg::Hexagon(HexagonReg::R(1)))),
                    ..
                }
            )),
            "{level:?}: {:?}",
            packet.blocks[0].ops
        );
    }
}
