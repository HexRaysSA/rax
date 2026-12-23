//! Native admission of x86-64 guest code on AArch64 hosts.

use super::*;

#[test]
fn x86_aarch64_nzcv_bridge_is_exhaustive_and_preserves_unrepresented_rflags() {
    const CF: u64 = 1 << 0;
    const PF: u64 = 1 << 2;
    const AF: u64 = 1 << 4;
    const ZF: u64 = 1 << 6;
    const SF: u64 = 1 << 7;
    const IF: u64 = 1 << 9;
    const OF: u64 = 1 << 11;
    const STATUS4: u64 = CF | ZF | SF | OF;
    let preserved = PF | AF | IF | (1 << 1) | (1 << 21);

    for bits in 0_u64..16 {
        let rflags = preserved
            | ((bits & 0b0001 != 0) as u64 * CF)
            | ((bits & 0b0010 != 0) as u64 * ZF)
            | ((bits & 0b0100 != 0) as u64 * SF)
            | ((bits & 0b1000 != 0) as u64 * OF);
        let nzcv = x86_rflags_to_aarch64_nzcv(rflags);
        assert_eq!(
            (nzcv >> 28) & 0xf,
            (bits & 0b0100) << 1
                | (bits & 0b0010) << 1
                | (bits & 0b0001) << 1
                | (bits & 0b1000) >> 3
        );

        let prior = preserved | STATUS4;
        let merged = merge_aarch64_nzcv_into_x86_rflags(prior, nzcv | u64::MAX.wrapping_shl(32));
        assert_eq!(
            merged & STATUS4,
            rflags & STATUS4,
            "status pattern {bits:#06b}"
        );
        assert_eq!(
            merged & !STATUS4,
            prior & !STATUS4,
            "preserved pattern {bits:#06b}"
        );
    }
}

#[test]
fn x86_aarch64_gate_accepts_representable_bls_adx_bit_tests_and_nf_alu() {
    let bls_flags = FlagSet::CF
        .union(FlagSet::ZF)
        .union(FlagSet::SF)
        .union(FlagSet::OF);
    assert!(x86_aarch64_gate(vec![
        OpKind::X86Bls {
            dst: x86(X86Reg::Rax),
            src: x86(X86Reg::Rcx),
            width: OpWidth::W64,
            kind: X86BlsKind::Blsi,
            flags: FlagUpdate::Specific(bls_flags),
        },
        OpKind::X86Adx {
            dst: x86(X86Reg::Rdx),
            src1: x86(X86Reg::Rdx),
            src2: x86(X86Reg::Rbx),
            width: OpWidth::W64,
            kind: X86AdxKind::Adcx,
            flags: FlagUpdate::Specific(FlagSet::CF),
        },
        OpKind::Add {
            dst: x86(X86Reg::Rsp),
            src1: x86(X86Reg::Rsp),
            src2: SrcOperand::Imm(16),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        },
        OpKind::Add {
            dst: x86(X86Reg::Rax),
            src1: x86(X86Reg::Rax),
            src2: SrcOperand::Reg(x86(X86Reg::Rcx)),
            width: OpWidth::W16,
            flags: FlagUpdate::None,
        },
        OpKind::Sub {
            dst: x86(X86Reg::Rdx),
            src1: x86(X86Reg::Rdx),
            src2: SrcOperand::Reg(x86(X86Reg::Rbx)),
            width: OpWidth::W8,
            flags: FlagUpdate::None,
        },
        OpKind::Adc {
            dst: x86(X86Reg::R8),
            src1: x86(X86Reg::R8),
            src2: SrcOperand::Reg(x86(X86Reg::R9)),
            width: OpWidth::W16,
            flags: FlagUpdate::None,
        },
        OpKind::Sbb {
            dst: x86(X86Reg::R9),
            src1: x86(X86Reg::R9),
            src2: SrcOperand::Reg(x86(X86Reg::R10)),
            width: OpWidth::W8,
            flags: FlagUpdate::None,
        },
        OpKind::Neg {
            dst: x86(X86Reg::R10),
            src: x86(X86Reg::R10),
            width: OpWidth::W8,
            flags: FlagUpdate::None,
        },
        OpKind::Inc {
            dst: x86(X86Reg::R11),
            src: x86(X86Reg::R11),
            width: OpWidth::W16,
            flags: FlagUpdate::None,
        },
        OpKind::Dec {
            dst: x86(X86Reg::R12),
            src: x86(X86Reg::R12),
            width: OpWidth::W8,
            flags: FlagUpdate::None,
        },
        OpKind::And {
            dst: x86(X86Reg::R13),
            src1: x86(X86Reg::R13),
            src2: SrcOperand::Reg(x86(X86Reg::R14)),
            width: OpWidth::W16,
            flags: FlagUpdate::None,
        },
        OpKind::Or {
            dst: x86(X86Reg::R14),
            src1: x86(X86Reg::R14),
            src2: SrcOperand::Reg(x86(X86Reg::R15)),
            width: OpWidth::W8,
            flags: FlagUpdate::None,
        },
        OpKind::Xor {
            dst: x86(X86Reg::R15),
            src1: x86(X86Reg::R15),
            src2: SrcOperand::Reg(x86(X86Reg::Rax)),
            width: OpWidth::W16,
            flags: FlagUpdate::None,
        },
        OpKind::Mov {
            dst: x86(X86Reg::Rax),
            src: SrcOperand::Reg(x86(X86Reg::Rcx)),
            width: OpWidth::W16,
        },
        OpKind::SetCC {
            dst: x86(X86Reg::Rdx),
            cond: rax_smir::ir::types::Condition::Eq,
            width: OpWidth::W8,
        },
        OpKind::CMove {
            dst: x86(X86Reg::Rsi),
            src: x86(X86Reg::Rdi),
            cond: rax_smir::ir::types::Condition::Eq,
            width: OpWidth::W16,
        },
        OpKind::Not {
            dst: x86(X86Reg::Rbx),
            src: x86(X86Reg::Rbx),
            width: OpWidth::W8,
        },
        OpKind::Xchg {
            reg1: x86(X86Reg::Rsi),
            reg2: x86(X86Reg::Rdi),
            width: OpWidth::W8,
        },
        OpKind::Xchg {
            reg1: x86(X86Reg::Rsi),
            reg2: x86(X86Reg::Rdi),
            width: OpWidth::W16,
        },
        OpKind::Bt {
            src: x86(X86Reg::R8),
            index: SrcOperand::Reg(x86(X86Reg::R9)),
            width: OpWidth::W16,
        },
        OpKind::Bts {
            dst: x86(X86Reg::R10),
            src: x86(X86Reg::R10),
            index: SrcOperand::Imm(15),
            width: OpWidth::W16,
        },
        OpKind::Btc {
            dst: x86(X86Reg::R11),
            src: x86(X86Reg::R11),
            index: SrcOperand::Imm64(63),
            width: OpWidth::W64,
        },
        OpKind::SetCF { value: true },
        OpKind::CmcCF,
    ]));
}

#[test]
fn x86_aarch64_gate_accepts_every_identity_mapped_low_byte_xchg_pair() {
    let registers = [
        X86Reg::Rax,
        X86Reg::Rcx,
        X86Reg::Rdx,
        X86Reg::Rbx,
        X86Reg::Rsi,
        X86Reg::Rdi,
        X86Reg::R8,
        X86Reg::R9,
        X86Reg::R10,
        X86Reg::R11,
        X86Reg::R12,
        X86Reg::R13,
        X86Reg::R14,
        X86Reg::R15,
    ];
    let mut pairs = 0usize;
    for reg1 in registers {
        for reg2 in registers {
            assert!(x86_aarch64_gate(vec![OpKind::Xchg {
                reg1: x86(reg1),
                reg2: x86(reg2),
                width: OpWidth::W8,
            }]));
            pairs += 1;
        }
    }
    assert_eq!(pairs, 14 * 14);

    // Guest RSP/RBP and APX EGPRs have no AArch64 runtime identity mapping.
    for reg in [X86Reg::Rsp, X86Reg::Rbp, X86Reg::R16, X86Reg::R31] {
        assert!(!x86_aarch64_gate(vec![OpKind::Xchg {
            reg1: x86(X86Reg::Rax),
            reg2: x86(reg),
            width: OpWidth::W8,
        }]));
    }
}

#[test]
fn x86_aarch64_gate_accepts_no_flag_sbb_complete_width_matrix() {
    for width in [OpWidth::W8, OpWidth::W16, OpWidth::W32, OpWidth::W64] {
        for src2 in [SrcOperand::Reg(x86(X86Reg::Rcx)), SrcOperand::Imm64(-1)] {
            assert!(
                x86_aarch64_gate(vec![OpKind::Sbb {
                    dst: x86(X86Reg::Rax),
                    src1: x86(X86Reg::Rax),
                    src2,
                    width,
                    flags: FlagUpdate::None,
                }]),
                "no-flag SBB {width:?} must be eligible"
            );
        }
    }
}

#[test]
fn x86_aarch64_gate_accepts_subword_shift_rotate_matrix() {
    for width in [OpWidth::W8, OpWidth::W16] {
        for amount in [SrcOperand::Imm(3), SrcOperand::Reg(x86(X86Reg::Rcx))] {
            for op in [
                OpKind::Shl {
                    dst: x86(X86Reg::Rax),
                    src: x86(X86Reg::Rax),
                    amount: amount.clone(),
                    width,
                    flags: FlagUpdate::None,
                },
                OpKind::Shr {
                    dst: x86(X86Reg::Rax),
                    src: x86(X86Reg::Rax),
                    amount: amount.clone(),
                    width,
                    flags: FlagUpdate::None,
                },
                OpKind::Sar {
                    dst: x86(X86Reg::Rax),
                    src: x86(X86Reg::Rax),
                    amount: amount.clone(),
                    width,
                    flags: FlagUpdate::None,
                },
                OpKind::Rol {
                    dst: x86(X86Reg::Rax),
                    src: x86(X86Reg::Rax),
                    amount: amount.clone(),
                    width,
                    flags: FlagUpdate::None,
                },
                OpKind::Ror {
                    dst: x86(X86Reg::Rax),
                    src: x86(X86Reg::Rax),
                    amount: amount.clone(),
                    width,
                    flags: FlagUpdate::None,
                },
            ] {
                assert!(
                    x86_aarch64_gate(vec![op]),
                    "subword shift/rotate {width:?} amount {amount:?} must be eligible"
                );
            }
        }
    }

    let rotate_flags = FlagUpdate::Specific(FlagSet::CF.union(FlagSet::OF));
    for width in [OpWidth::W8, OpWidth::W16] {
        for op in [
            OpKind::Rol {
                dst: x86(X86Reg::Rax),
                src: x86(X86Reg::Rax),
                amount: SrcOperand::Imm(1),
                width,
                flags: rotate_flags,
            },
            OpKind::Ror {
                dst: x86(X86Reg::Rax),
                src: x86(X86Reg::Rax),
                amount: SrcOperand::Reg(x86(X86Reg::Rcx)),
                width,
                flags: rotate_flags,
            },
        ] {
            assert!(
                x86_aarch64_gate(vec![op]),
                "flag-setting subword rotate {width:?} must be eligible"
            );
        }
    }
}

#[test]
fn x86_aarch64_gate_accepts_subword_carry_rotate_partial_writes() {
    let flags = FlagUpdate::Specific(FlagSet::CF.union(FlagSet::OF));
    for width in [OpWidth::W8, OpWidth::W16] {
        for right in [false, true] {
            let op = if right {
                OpKind::Rcr {
                    dst: x86(X86Reg::Rax),
                    src: x86(X86Reg::Rax),
                    amount: SrcOperand::Imm(1),
                    width,
                    flags,
                }
            } else {
                OpKind::Rcl {
                    dst: x86(X86Reg::Rax),
                    src: x86(X86Reg::Rax),
                    amount: SrcOperand::Imm(1),
                    width,
                    flags,
                }
            };
            assert!(
                x86_aarch64_gate(vec![op]),
                "{} {width:?} must be eligible",
                if right { "RCR" } else { "RCL" }
            );
        }
    }
}

#[test]
fn x86_aarch64_gate_accepts_apx_ndd_double_shift_width_direction_and_count_matrix() {
    for width in [OpWidth::W16, OpWidth::W32, OpWidth::W64] {
        for left in [false, true] {
            for amount in [SrcOperand::Imm(4), SrcOperand::Reg(x86(X86Reg::Rcx))] {
                assert!(
                    x86_aarch64_gate(vec![OpKind::X86NddDoubleShift {
                        dst: x86(X86Reg::Rbx),
                        base: x86(X86Reg::Rax),
                        fill: x86(X86Reg::Rbx),
                        amount: amount.clone(),
                        width,
                        left,
                        flags: FlagUpdate::None,
                    }]),
                    "APX NF NDD double shift {width:?} left={left} amount={amount:?}"
                );
            }
        }
    }

    assert!(!x86_aarch64_scalar_shape_valid(
        &OpKind::X86NddDoubleShift {
            dst: x86(X86Reg::Rbx),
            base: x86(X86Reg::Rax),
            fill: x86(X86Reg::Rdx),
            amount: SrcOperand::Reg(x86(X86Reg::Rcx)),
            width: OpWidth::W16,
            left: true,
            flags: FlagUpdate::All,
        }
    ));
    for (amount, expected) in [(16, true), (17, false), (31, false), (32, true)] {
        assert_eq!(
            x86_aarch64_scalar_shape_valid(&OpKind::X86NddDoubleShift {
                dst: x86(X86Reg::Rbx),
                base: x86(X86Reg::Rax),
                fill: x86(X86Reg::Rdx),
                amount: SrcOperand::Imm(amount),
                width: OpWidth::W16,
                left: false,
                flags: FlagUpdate::All,
            }),
            expected,
            "W16 flag-setting APX NDD immediate count {amount}"
        );
    }
}

#[test]
fn x86_aarch64_gate_accepts_w16_destructive_double_shift_partial_writes() {
    for left in [false, true] {
        for amount in [SrcOperand::Imm(4), SrcOperand::Reg(x86(X86Reg::Rcx))] {
            let op = if left {
                OpKind::Shld {
                    dst: x86(X86Reg::Rax),
                    src: x86(X86Reg::Rbx),
                    amount,
                    width: OpWidth::W16,
                    flags: FlagUpdate::None,
                }
            } else {
                OpKind::Shrd {
                    dst: x86(X86Reg::Rax),
                    src: x86(X86Reg::Rbx),
                    amount,
                    width: OpWidth::W16,
                    flags: FlagUpdate::None,
                }
            };
            assert!(
                x86_aarch64_gate(vec![op]),
                "APX NF destructive W16 double shift left={left}"
            );
        }
    }

    for (amount, expected) in [(16, true), (17, false), (31, false), (32, true)] {
        assert_eq!(
            x86_aarch64_scalar_shape_valid(&OpKind::Shld {
                dst: x86(X86Reg::Rax),
                src: x86(X86Reg::Rbx),
                amount: SrcOperand::Imm(amount),
                width: OpWidth::W16,
                flags: FlagUpdate::All,
            }),
            expected,
            "W16 flag-setting SHLD immediate count {amount}"
        );
    }
    assert!(!x86_aarch64_scalar_shape_valid(&OpKind::Shrd {
        dst: x86(X86Reg::Rax),
        src: x86(X86Reg::Rbx),
        amount: SrcOperand::Reg(x86(X86Reg::Rcx)),
        width: OpWidth::W16,
        flags: FlagUpdate::All,
    }));
}

#[test]
fn x86_aarch64_gate_accepts_w16_scan_and_unary_count_partial_writes() {
    let rax = x86(X86Reg::Rax);
    let rbx = x86(X86Reg::Rbx);
    let zf_only = FlagUpdate::Specific(FlagSet::ZF);
    for op in [
        OpKind::Bsf {
            dst: rax,
            src: rbx,
            width: OpWidth::W16,
            flags: zf_only,
        },
        OpKind::Bsr {
            dst: rax,
            src: rax,
            width: OpWidth::W16,
            flags: zf_only,
        },
        OpKind::Clz {
            dst: rax,
            src: rbx,
            width: OpWidth::W16,
        },
        OpKind::Ctz {
            dst: rax,
            src: rax,
            width: OpWidth::W16,
        },
        OpKind::Popcnt {
            dst: rax,
            src: rbx,
            width: OpWidth::W16,
        },
    ] {
        assert!(x86_aarch64_gate(vec![op.clone()]), "supported {op:?}");
    }

    for op in [
        OpKind::Bsf {
            dst: rax,
            src: rbx,
            width: OpWidth::W16,
            flags: FlagUpdate::All,
        },
        OpKind::Bsr {
            dst: rax,
            src: rbx,
            width: OpWidth::W8,
            flags: zf_only,
        },
        OpKind::Popcnt {
            dst: rax,
            src: rbx,
            width: OpWidth::W8,
        },
    ] {
        assert!(!x86_aarch64_gate(vec![op.clone()]), "unsupported {op:?}");
    }
}

#[test]
fn x86_aarch64_gate_accepts_crc32c_widths_and_rejects_malformed_shapes() {
    let rax = x86(X86Reg::Rax);
    let rbx = x86(X86Reg::Rbx);
    for width in [OpWidth::W8, OpWidth::W16, OpWidth::W32, OpWidth::W64] {
        assert!(x86_aarch64_gate(vec![OpKind::Crc32C {
            dst: rax,
            crc: rax,
            data: rbx,
            data_width: width,
        }]));
        assert!(x86_aarch64_gate(vec![OpKind::Crc32C {
            dst: rax,
            crc: rax,
            data: rax,
            data_width: width,
        }]));
    }

    for op in [
        OpKind::Crc32C {
            dst: rax,
            crc: rbx,
            data: rbx,
            data_width: OpWidth::W32,
        },
        OpKind::Crc32C {
            dst: rax,
            crc: rax,
            data: VReg::virt(0),
            data_width: OpWidth::W8,
        },
        OpKind::Crc32C {
            dst: rax,
            crc: rax,
            data: rbx,
            data_width: OpWidth::W128,
        },
    ] {
        assert!(!x86_aarch64_gate(vec![op.clone()]), "malformed {op:?}");
    }
}

#[test]
fn x86_aarch64_gate_accepts_x86_count_full_and_w16_contracts() {
    let rax = x86(X86Reg::Rax);
    let rbx = x86(X86Reg::Rbx);
    for kind in [
        X86CountKind::Popcnt,
        X86CountKind::Tzcnt,
        X86CountKind::Lzcnt,
    ] {
        for width in [OpWidth::W16, OpWidth::W32, OpWidth::W64] {
            assert!(
                x86_aarch64_gate(vec![OpKind::X86Count {
                    dst: rax,
                    src: rbx,
                    width,
                    kind,
                    flags: FlagUpdate::None,
                }]),
                "APX NF {kind:?} {width:?}"
            );
        }
    }

    let count_flags = FlagUpdate::Specific(FlagSet::CF.union(FlagSet::ZF));
    for kind in [X86CountKind::Tzcnt, X86CountKind::Lzcnt] {
        assert!(x86_aarch64_gate(vec![OpKind::X86Count {
            dst: rax,
            src: rbx,
            width: OpWidth::W16,
            kind,
            flags: count_flags,
        }]));
    }

    let popcnt_all = OpKind::X86Count {
        dst: rax,
        src: rbx,
        width: OpWidth::W16,
        kind: X86CountKind::Popcnt,
        flags: FlagUpdate::All,
    };
    assert!(x86_aarch64_scalar_shape_valid(&popcnt_all));
    assert!(
        !x86_aarch64_gate(vec![popcnt_all]),
        "terminal POPCNT has live PF/AF outputs unavailable in NZCV"
    );

    for op in [
        OpKind::X86Count {
            dst: rax,
            src: rbx,
            width: OpWidth::W8,
            kind: X86CountKind::Popcnt,
            flags: FlagUpdate::None,
        },
        OpKind::X86Count {
            dst: rax,
            src: rbx,
            width: OpWidth::W64,
            kind: X86CountKind::Tzcnt,
            flags: FlagUpdate::All,
        },
    ] {
        assert!(!x86_aarch64_gate(vec![op.clone()]), "unsupported {op:?}");
    }
}

#[test]
fn x86_aarch64_gate_accepts_only_architectural_w16_extend_partial_writes() {
    let rax = x86(X86Reg::Rax);
    let rbx = x86(X86Reg::Rbx);
    for op in [
        OpKind::ZeroExtend {
            dst: rax,
            src: rbx,
            from_width: OpWidth::W8,
            to_width: OpWidth::W16,
        },
        OpKind::SignExtend {
            dst: rax,
            src: rax,
            from_width: OpWidth::W8,
            to_width: OpWidth::W16,
        },
    ] {
        assert!(
            x86_aarch64_gate(vec![op.clone()]),
            "architectural W16 extension must JIT: {op:?}"
        );
    }

    for op in [
        OpKind::ZeroExtend {
            dst: rax,
            src: rbx,
            from_width: OpWidth::W16,
            to_width: OpWidth::W16,
        },
        OpKind::SignExtend {
            dst: rax,
            src: rbx,
            from_width: OpWidth::W8,
            to_width: OpWidth::W8,
        },
        OpKind::ZeroExtend {
            dst: x86(X86Reg::R16),
            src: rbx,
            from_width: OpWidth::W8,
            to_width: OpWidth::W16,
        },
        OpKind::SignExtend {
            dst: rax,
            src: VReg::Virtual(VirtualId(9)),
            from_width: OpWidth::W8,
            to_width: OpWidth::W16,
        },
    ] {
        assert!(
            !x86_aarch64_gate(vec![op.clone()]),
            "non-architectural W16 extension must deopt: {op:?}"
        );
    }
}

#[test]
fn x86_aarch64_gate_rejects_unrepresentable_flags_registers_and_shapes() {
    let full_flag_add = OpKind::Add {
        dst: x86(X86Reg::Rax),
        src1: x86(X86Reg::Rax),
        src2: SrcOperand::Imm(1),
        width: OpWidth::W64,
        flags: FlagUpdate::All,
    };
    assert!(!x86_aarch64_gate(vec![full_flag_add]));

    // Flag-setting SBB defines PF/AF, which cannot cross the NZCV bridge.
    assert!(!x86_aarch64_gate(vec![OpKind::Sbb {
        dst: x86(X86Reg::Rax),
        src1: x86(X86Reg::Rax),
        src2: SrcOperand::Reg(x86(X86Reg::Rcx)),
        width: OpWidth::W64,
        flags: FlagUpdate::All,
    }]));

    assert!(!x86_aarch64_gate(vec![OpKind::SetCC {
        dst: x86(X86Reg::Rax),
        cond: rax_smir::ir::types::Condition::Parity,
        width: OpWidth::W8,
    }]));
    assert!(!x86_aarch64_gate(vec![OpKind::SetCC {
        dst: x86(X86Reg::Rax),
        cond: rax_smir::ir::types::Condition::Ult,
        width: OpWidth::W8,
    }]));

    assert!(!x86_aarch64_gate(vec![OpKind::Mov {
        dst: x86(X86Reg::R18),
        src: SrcOperand::Reg(x86(X86Reg::Rax)),
        width: OpWidth::W64,
    }]));
    assert!(!x86_aarch64_gate(vec![OpKind::Mov {
        dst: VReg::virt(0),
        src: SrcOperand::Reg(x86(X86Reg::Rax)),
        width: OpWidth::W64,
    }]));

    // Other unmerged subword destination families remain fail-closed.
    assert!(!x86_aarch64_gate(vec![OpKind::AndNot {
        dst: x86(X86Reg::Rax),
        src1: x86(X86Reg::Rax),
        src2: SrcOperand::Reg(x86(X86Reg::Rcx)),
        width: OpWidth::W16,
        flags: FlagUpdate::None,
    }]));
    assert!(!x86_aarch64_gate(vec![OpKind::SetCC {
        dst: x86(X86Reg::Rax),
        cond: rax_smir::ir::types::Condition::Eq,
        width: OpWidth::W16,
    }]));
    assert!(!x86_aarch64_gate(vec![OpKind::Bts {
        dst: x86(X86Reg::Rax),
        src: x86(X86Reg::Rax),
        index: SrcOperand::Imm(7),
        width: OpWidth::W8,
    }]));
    assert!(!x86_aarch64_gate(vec![OpKind::Btr {
        dst: x86(X86Reg::Rax),
        src: x86(X86Reg::Rcx),
        index: SrcOperand::Imm(0),
        width: OpWidth::W64,
    }]));
    assert!(!x86_aarch64_gate(vec![OpKind::Bt {
        src: x86(X86Reg::Rax),
        index: SrcOperand::Reg(VReg::virt(2)),
        width: OpWidth::W64,
    }]));
}

#[test]
fn x86_aarch64_gate_validates_terminator_register_operands() {
    let mut cond = FunctionBuilder::new(FunctionId(0), 0x1000);
    let cond_true = cond.create_block(0x1010);
    let cond_false = cond.create_block(0x1020);
    cond.set_terminator(Terminator::CondBranch {
        cond: x86(X86Reg::R18),
        true_target: cond_true,
        false_target: cond_false,
    });
    cond.switch_to_block(cond_true);
    cond.set_terminator(Terminator::Return { values: vec![] });
    cond.switch_to_block(cond_false);
    cond.set_terminator(Terminator::Return { values: vec![] });
    assert!(!is_x86_aarch64_native_clobber_safe_excluding(
        &cond.finish(),
        &std::collections::HashMap::new()
    ));

    let mut switch = FunctionBuilder::new(FunctionId(1), 0x2000);
    let case = switch.create_block(0x2010);
    let default = switch.create_block(0x2020);
    switch.set_terminator(Terminator::Switch {
        index: VReg::virt(7),
        targets: vec![case],
        default,
    });
    switch.switch_to_block(case);
    switch.set_terminator(Terminator::Return { values: vec![] });
    switch.switch_to_block(default);
    switch.set_terminator(Terminator::Return { values: vec![] });
    assert!(!is_x86_aarch64_native_clobber_safe_excluding(
        &switch.finish(),
        &std::collections::HashMap::new()
    ));

    let mut legacy = FunctionBuilder::new(FunctionId(2), 0x3000);
    let legacy_true = legacy.create_block(0x3010);
    let legacy_false = legacy.create_block(0x3020);
    legacy.set_terminator(Terminator::CondBranch {
        cond: x86(X86Reg::Rcx),
        true_target: legacy_true,
        false_target: legacy_false,
    });
    legacy.switch_to_block(legacy_true);
    legacy.set_terminator(Terminator::Return { values: vec![] });
    legacy.switch_to_block(legacy_false);
    legacy.set_terminator(Terminator::Return { values: vec![] });
    assert!(is_x86_aarch64_native_clobber_safe_excluding(
        &legacy.finish(),
        &std::collections::HashMap::new()
    ));
}

#[test]
fn x86_aarch64_gate_accepts_sub64_multiply_contracts_and_partial_writes() {
    let rax = x86(X86Reg::Rax);
    let rbx = x86(X86Reg::Rbx);
    let rdx = x86(X86Reg::Rdx);
    for src2 in [SrcOperand::Reg(rbx), SrcOperand::Imm(0x1234)] {
        assert!(
            x86_aarch64_gate(vec![OpKind::MulS {
                dst_lo: rbx,
                dst_hi: None,
                src1: rax,
                src2,
                width: OpWidth::W16,
                flags: FlagUpdate::None,
            }]),
            "APX NF W16 single-result signed multiply"
        );
    }

    let flag_setting = OpKind::MulS {
        dst_lo: rbx,
        dst_hi: None,
        src1: rax,
        src2: SrcOperand::Imm(2),
        width: OpWidth::W16,
        flags: FlagUpdate::All,
    };
    assert!(x86_aarch64_scalar_shape_valid(&flag_setting));
    assert!(x86_aarch64_block_flags_are_representable(
        &{
            let mut builder = FunctionBuilder::new(FunctionId(7), 0x7000);
            builder.push_op(0x7000, flag_setting.clone());
            builder.set_terminator(Terminator::Return { values: vec![] });
            builder.finish().blocks.remove(0)
        },
        FlagSet::EMPTY,
    ));
    assert!(
        !x86_aarch64_gate(vec![flag_setting]),
        "terminal flag-setting IMUL defines unavailable live PF/AF"
    );

    for op in [
        OpKind::MulU {
            dst_lo: rax,
            dst_hi: Some(rdx),
            src1: rax,
            src2: SrcOperand::Reg(rbx),
            width: OpWidth::W16,
            flags: FlagUpdate::None,
        },
        OpKind::MulS {
            dst_lo: rax,
            dst_hi: Some(rdx),
            src1: rax,
            src2: SrcOperand::Reg(rdx),
            width: OpWidth::W16,
            flags: FlagUpdate::None,
        },
        OpKind::MulU {
            dst_lo: rbx,
            dst_hi: Some(rbx),
            src1: rdx,
            src2: SrcOperand::Reg(rax),
            width: OpWidth::W32,
            flags: FlagUpdate::None,
        },
        OpKind::MulU {
            dst_lo: rbx,
            dst_hi: Some(rbx),
            src1: rdx,
            src2: SrcOperand::Reg(rax),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        },
    ] {
        assert!(x86_aarch64_gate(vec![op.clone()]), "supported {op:?}");
    }

    for op in [
        OpKind::MulS {
            dst_lo: rax,
            dst_hi: None,
            src1: rax,
            src2: SrcOperand::Reg(rbx),
            width: OpWidth::W8,
            flags: FlagUpdate::None,
        },
        OpKind::MulU {
            dst_lo: rax,
            dst_hi: None,
            src1: rax,
            src2: SrcOperand::Reg(rbx),
            width: OpWidth::W16,
            flags: FlagUpdate::None,
        },
    ] {
        assert!(!x86_aarch64_scalar_shape_valid(&op), "unsupported {op:?}");
    }

    for op in [
        OpKind::MulS {
            dst_lo: rbx,
            dst_hi: Some(rdx),
            src1: rax,
            src2: SrcOperand::Reg(rbx),
            width: OpWidth::W16,
            flags: FlagUpdate::None,
        },
        OpKind::MulU {
            dst_lo: rax,
            dst_hi: Some(rdx),
            src1: rax,
            src2: SrcOperand::Imm(3),
            width: OpWidth::W16,
            flags: FlagUpdate::None,
        },
        OpKind::MulU {
            dst_lo: rax,
            dst_hi: Some(rdx),
            src1: rax,
            src2: SrcOperand::Reg(rbx),
            width: OpWidth::W16,
            flags: FlagUpdate::All,
        },
    ] {
        assert!(
            x86_aarch64_scalar_shape_valid(&op),
            "lowerer-capable but non-architectural shape {op:?}"
        );
        assert!(!x86_aarch64_gate(vec![op.clone()]), "rejected {op:?}");
    }
}
