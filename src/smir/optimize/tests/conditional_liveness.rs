use super::*;
use crate::smir::interpret::SmirInterpreter;
use crate::smir::ir::context::{ExitReason, SmirContext};
use crate::smir::ir::memory::FlatMemory;

#[test]
fn conditional_and_bitscan_metadata_treat_dst_as_preserved_source() {
    for dst in [VReg::Arch(ArchReg::X86(X86Reg::R9)), VReg::virt(0)] {
        let src = VReg::Arch(ArchReg::X86(X86Reg::R11));
        for width in [OpWidth::W16, OpWidth::W32, OpWidth::W64] {
            let cmove = OpKind::CMove {
                dst,
                src,
                cond: Condition::Positive,
                width,
            };
            assert_eq!(op_out_width(&cmove), None, "{cmove:?}");
            assert!(!op_fully_defines(&cmove), "{cmove:?}");
            assert_eq!(cmove.source_vregs(), vec![dst, src], "{cmove:?}");

            let bsf = OpKind::Bsf {
                dst,
                src,
                width,
                flags: FlagUpdate::All,
            };
            assert_eq!(op_out_width(&bsf), None, "{bsf:?}");
            assert!(!op_fully_defines(&bsf), "{bsf:?}");
            assert_eq!(bsf.source_vregs(), vec![dst, src], "{bsf:?}");

            let bsr = OpKind::Bsr {
                dst,
                src,
                width,
                flags: FlagUpdate::All,
            };
            assert_eq!(op_out_width(&bsr), None, "{bsr:?}");
            assert!(!op_fully_defines(&bsr), "{bsr:?}");
            assert_eq!(bsr.source_vregs(), vec![dst, src], "{bsr:?}");
        }
    }
}

fn build_cross_block_cmove_function() -> SmirFunction {
    let r9 = VReg::Arch(ArchReg::X86(X86Reg::R9));
    let r10 = VReg::Arch(ArchReg::X86(X86Reg::R10));
    let r11 = VReg::Arch(ArchReg::X86(X86Reg::R11));

    let mut b = FunctionBuilder::new(FunctionId(7), 0x1000);
    let b1 = b.create_block(0x1003);
    let b2 = b.create_block(0x1007);

    // Block 0: test r9b, r9b
    b.push_op(
        0x1000,
        OpKind::Test {
            src1: r9,
            src2: SrcOperand::Reg(r9),
            width: OpWidth::W8,
        },
    );
    b.set_terminator(Terminator::Branch { target: b1 });

    // Block 1: movzx r9d, r10b (separate instruction block, mirroring x86 retirement CFG)
    b.switch_to_block(b1);
    b.push_op(
        0x1003,
        OpKind::ZeroExtend {
            dst: r9,
            src: r10,
            from_width: OpWidth::W8,
            to_width: OpWidth::W32,
        },
    );
    b.set_terminator(Terminator::Branch { target: b2 });

    // Block 2: cmovns r9d, r11d + zero-extend W32->W64
    b.switch_to_block(b2);
    b.push_op(
        0x1007,
        OpKind::CMove {
            dst: r9,
            src: r11,
            cond: Condition::Positive,
            width: OpWidth::W32,
        },
    );
    b.push_op(
        0x1007,
        OpKind::ZeroExtend {
            dst: r9,
            src: r9,
            from_width: OpWidth::W32,
            to_width: OpWidth::W64,
        },
    );
    b.set_terminator(Terminator::Return { values: vec![r9] });
    b.finish()
}

fn eval_cmove_func(func: &SmirFunction, init_r9: u64, init_r10: u64, init_r11: u64) -> u64 {
    let mut ctx = SmirContext::new_x86_64();
    ctx.pc = func.guest_range.0;
    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::R9)), init_r9);
    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::R10)), init_r10);
    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::R11)), init_r11);
    let mut mem = FlatMemory::new(0x1000);
    let mut interp = SmirInterpreter::new();
    interp.add_function(func.clone());
    let res = interp.run(&mut ctx, &mut mem);
    assert!(matches!(res, ExitReason::Return { .. }), "{res:?}");
    ctx.read_vreg(VReg::Arch(ArchReg::X86(X86Reg::R9)))
}

#[test]
fn cross_block_cmove_preserves_prior_definition_and_o0_o1_o2_parity() {
    let r9 = VReg::Arch(ArchReg::X86(X86Reg::R9));
    let r10 = VReg::Arch(ArchReg::X86(X86Reg::R10));

    let base = build_cross_block_cmove_function();
    for level in [OptLevel::O1, OptLevel::O2] {
        let mut opt = base.clone();
        optimize_function(&mut opt, level);
        assert!(
            opt.blocks.iter().any(|block| block.ops.iter().any(|op| {
                matches!(
                    op.kind,
                    OpKind::ZeroExtend {
                        dst,
                        src,
                        from_width: OpWidth::W8,
                        to_width: OpWidth::W32,
                    } if dst == r9 && src == r10
                )
            })),
            "optimizer at {level:?} deleted the pre-CMove write to r9: {opt:#?}"
        );

        // SF=1 (r9b=0x80): cmovns does NOT move -> must retain 0x1d from movzx r9d, r10b.
        let o0_false = eval_cmove_func(&base, 0x80, 0x11d, 0x00);
        let opt_false = eval_cmove_func(&opt, 0x80, 0x11d, 0x00);
        assert_eq!(o0_false, 0x1d);
        assert_eq!(opt_false, o0_false, "level={level:?} cond=false");

        // SF=0 (r9b=0x01): cmovns DOES move -> must take r11 (0x55).
        let o0_true = eval_cmove_func(&base, 0x01, 0x11d, 0x55);
        let opt_true = eval_cmove_func(&opt, 0x01, 0x11d, 0x55);
        assert_eq!(o0_true, 0x55);
        assert_eq!(opt_true, o0_true, "level={level:?} cond=true");
    }
}

#[test]
fn cross_block_bsf_and_bsr_preserve_prior_dst_definition() {
    let r9 = VReg::Arch(ArchReg::X86(X86Reg::R9));
    let r10 = VReg::Arch(ArchReg::X86(X86Reg::R10));

    for is_bsr in [false, true] {
        for width in [OpWidth::W32, OpWidth::W64] {
            let mut b = FunctionBuilder::new(FunctionId(8), 0x2000);
            let b1 = b.create_block(0x2005);
            b.push_op(
                0x2000,
                OpKind::Mov {
                    dst: r9,
                    src: SrcOperand::Imm(0x1234),
                    width: OpWidth::W64,
                },
            );
            b.set_terminator(Terminator::Branch { target: b1 });

            b.switch_to_block(b1);
            let scan = if is_bsr {
                OpKind::Bsr {
                    dst: r9,
                    src: r10,
                    width,
                    flags: FlagUpdate::All,
                }
            } else {
                OpKind::Bsf {
                    dst: r9,
                    src: r10,
                    width,
                    flags: FlagUpdate::All,
                }
            };
            b.push_op(0x2005, scan);
            b.set_terminator(Terminator::Return { values: vec![r9] });
            let base = b.finish();

            for level in [OptLevel::O1, OptLevel::O2] {
                let mut opt = base.clone();
                optimize_function(&mut opt, level);
                assert!(
                    opt.blocks.iter().any(|block| block.ops.iter().any(|op| {
                        matches!(
                            op.kind,
                            OpKind::Mov {
                                dst,
                                src: SrcOperand::Imm(0x1234),
                                width: OpWidth::W64,
                            } if dst == r9
                        )
                    })),
                    "optimizer at {level:?} deleted prior dst write before bit-scan (is_bsr={is_bsr}, width={width:?})"
                );
            }
        }
    }
}
