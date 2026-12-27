//! tests::strength tests

use super::*;

#[test]
fn x86_implicit_division_metadata_tracks_the_complete_dividend() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let rdx = VReg::Arch(ArchReg::X86(X86Reg::Rdx));
    let rcx = VReg::Arch(ArchReg::X86(X86Reg::Rcx));

    for signed in [false, true] {
        let divide = if signed {
            OpKind::DivS {
                quot: rax,
                rem: Some(rdx),
                src1: rax,
                src2: SrcOperand::Reg(rcx),
                width: OpWidth::W64,
                flags: FlagUpdate::All,
            }
        } else {
            OpKind::DivU {
                quot: rax,
                rem: Some(rdx),
                src1: rax,
                src2: SrcOperand::Reg(rcx),
                width: OpWidth::W64,
                flags: FlagUpdate::All,
            }
        };
        assert_eq!(divide.source_vregs(), vec![rax, rdx, rcx]);

        let mut block = SmirBlock::new(BlockId(0), 0x1000);
        block.push_op(make_op(
            0,
            OpKind::Mov {
                dst: rdx,
                src: SrcOperand::Imm(0),
                width: OpWidth::W64,
            },
        ));
        block.push_op(make_op(1, divide));
        block.set_terminator(Terminator::Return { values: vec![rax] });
        assert_eq!(
            dead_code_elimination(&mut block),
            0,
            "implicit RDX definition must remain live before {signed:?} division"
        );
    }

    let byte_divide = OpKind::DivU {
        quot: rax,
        rem: None,
        src1: rax,
        src2: SrcOperand::Reg(rcx),
        width: OpWidth::W8,
        flags: FlagUpdate::All,
    };
    assert_eq!(byte_divide.dests(), vec![rax]);
    assert_eq!(byte_divide.source_vregs(), vec![rax, rcx]);
}
/// The product of `x11` and `immediate` in `x10`.
fn riscv_product(immediate: i64, width: OpWidth) -> OpKind {
    OpKind::MulU {
        dst_lo: VReg::Arch(ArchReg::RiscV(RiscVReg::X(10))),
        dst_hi: None,
        src1: VReg::Arch(ArchReg::RiscV(RiscVReg::X(11))),
        src2: SrcOperand::Imm(immediate),
        width,
        flags: FlagUpdate::None,
    }
}

#[test]
fn a_product_with_a_power_of_two_is_a_shift() {
    let kinds = simplified(vec![riscv_product(8, OpWidth::W64)]);
    assert!(
        matches!(
            kinds[..],
            [OpKind::Shl {
                amount: SrcOperand::Imm(3),
                width: OpWidth::W64,
                ..
            }]
        ),
        "{kinds:?}"
    );
}

/// The operation only sees the operand-width part of an immediate.
#[test]
fn a_product_ignores_immediate_bits_above_the_operand_width() {
    let kinds = simplified(vec![riscv_product(1 << 44, OpWidth::W32)]);
    assert!(
        matches!(
            kinds[..],
            [OpKind::Mov {
                src: SrcOperand::Imm(0),
                ..
            }]
        ),
        "{kinds:?}"
    );
    let kinds = simplified(vec![riscv_product((1 << 44) | 8, OpWidth::W32)]);
    assert!(
        matches!(
            kinds[..],
            [OpKind::Shl {
                amount: SrcOperand::Imm(3),
                ..
            }]
        ),
        "{kinds:?}"
    );
}

/// An x86 byte multiply writes AX, not only AL.
#[test]
fn byte_multiplies_keep_their_word_product() {
    for immediate in [0, 1, 8] {
        let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
        let kinds = simplified(vec![OpKind::MulU {
            dst_lo: rax,
            dst_hi: None,
            src1: rax,
            src2: SrcOperand::Imm(immediate),
            width: OpWidth::W8,
            flags: FlagUpdate::None,
        }]);
        assert!(
            matches!(
                kinds[..],
                [OpKind::MulU {
                    width: OpWidth::W8,
                    ..
                }]
            ),
            "{kinds:?}"
        );
    }
}

#[test]
fn an_unsigned_quotient_by_a_power_of_two_is_a_shift() {
    let kinds = simplified(vec![OpKind::DivU {
        quot: VReg::Arch(ArchReg::RiscV(RiscVReg::X(10))),
        rem: None,
        src1: VReg::Arch(ArchReg::RiscV(RiscVReg::X(11))),
        src2: SrcOperand::Imm(16),
        width: OpWidth::W64,
        flags: FlagUpdate::None,
    }]);
    assert!(
        matches!(
            kinds[..],
            [OpKind::Shr {
                amount: SrcOperand::Imm(4),
                ..
            }]
        ),
        "{kinds:?}"
    );
}
