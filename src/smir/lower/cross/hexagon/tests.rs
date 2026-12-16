use super::*;
use crate::smir::ir::flags::FlagUpdate;
use crate::smir::ir::ops::HexagonVectorClaim;
use crate::smir::ir::types::{ArchReg, HexagonReg, OpId, SrcOperand, VReg, VirtualId};
use OpKind as K;
use OpWidth::{W32, W64, W128};

fn arch(reg: HexagonReg) -> VReg {
    VReg::Arch(ArchReg::Hexagon(reg))
}
fn r(index: u8) -> VReg {
    arch(HexagonReg::R(index))
}

fn packet(body: impl IntoIterator<Item = OpKind>) -> Vec<SmirOp> {
    std::iter::once(K::HexagonPacketBegin)
        .chain(body)
        .chain([K::HexagonPacketCommit])
        .enumerate()
        .map(|(i, kind)| SmirOp::new(OpId(i as u16), 0x1000, kind))
        .collect()
}

fn add() -> OpKind {
    K::Add {
        dst: r(0),
        src1: r(1),
        src2: SrcOperand::Reg(r(2)),
        width: W32,
        flags: FlagUpdate::None,
    }
}

fn lower_both(ops: &[SmirOp], profile: Profile) -> Option<usize> {
    let mut x = CodeBuffer::new();
    let mut a = CodeBuffer::new();
    let x = scalar::lower(
        &mut x86_64::Emitter::new(&mut x),
        ops,
        profile,
        VReg::imm(0x1004),
    );
    let a = scalar::lower(
        &mut aarch64::Emitter(&mut a),
        ops,
        profile,
        VReg::imm(0x1004),
    );
    let result = x.map(|layout| layout.cells);
    assert_eq!(result, a.map(|layout| layout.cells));
    result
}

#[test]
fn explicit_host_leaf_bytes_match_llvm_mc() {
    // LLVM 22.1.8: two 64-bit loads, 32-bit add and zero extension,
    // a 64-bit store, and a return. No stack frame, call or callee saves.
    let ops = packet([add()]);
    let mut x = CodeBuffer::new();
    let mut a = CodeBuffer::new();
    scalar::lower(
        &mut x86_64::Emitter::new(&mut x),
        &ops,
        Profile::CycleAndTimer,
        VReg::imm(0x1004),
    )
    .unwrap();
    scalar::lower(
        &mut aarch64::Emitter(&mut a),
        &ops,
        Profile::CycleAndTimer,
        VReg::imm(0x1004),
    )
    .unwrap();
    assert_eq!(
        x.as_slice(),
        &[
            0x48, 0x8b, 0x47, 0x08, 0x48, 0x8b, 0x4f, 0x10, 0x01, 0xc8, 0x89, 0xc0, 0x48, 0x89,
            0x07, 0xc3,
        ]
    );
    let words = [
        0xf940_0401u32,
        0xf940_0802,
        0x0b02_0021,
        0x2a01_03e1,
        0xf900_0001,
        0xd65f_03c0,
    ];
    assert_eq!(a.as_slice(), words.map(u32::to_le_bytes).concat());
}

#[test]
fn admission_rejects_bad_boundaries_and_unsupported_registers() {
    let ops = packet([add()]);
    assert!(!ops[0].is_jit_safe());
    assert!(!ops[0].kind.is_jit_safe());
    for bad in [&ops[..2], &ops[1..], &ops[..0]] {
        assert!(lower_both(bad, Profile::CycleAndTimer).is_none());
    }
    for profile in [Profile::Cycle, Profile::None] {
        assert!(lower_both(&ops, profile).is_none());
    }
    let missing = VReg::Virtual(VirtualId(0));
    for op in [
        K::HexagonPacketBegin,
        K::HexagonPacketCommit,
        K::HexagonBreak,
        K::HexagonSupervisor(crate::smir::ir::ops::HexagonSupervisorOp::Read {
            index: 128,
            dst: r(0),
        }),
        K::HexagonSupervisor(crate::smir::ir::ops::HexagonSupervisorOp::Write {
            index: 128,
            src: r(1),
        }),
        K::Mov {
            dst: r(0),
            src: SrcOperand::Reg(r(32)),
            width: W32,
        },
        K::Mov {
            dst: r(0),
            src: SrcOperand::Reg(missing),
            width: W32,
        },
        K::Mov {
            dst: r(0),
            src: SrcOperand::Reg(arch(HexagonReg::P(4))),
            width: W32,
        },
        K::Mov {
            dst: arch(HexagonReg::PktCountLo),
            src: SrcOperand::Imm(0),
            width: W32,
        },
        K::Mov {
            dst: arch(HexagonReg::UpCycleHi),
            src: SrcOperand::Imm(0),
            width: W32,
        },
        K::Mov {
            dst: arch(HexagonReg::UTimerLo),
            src: SrcOperand::Imm(1),
            width: W32,
        },
        K::SatN {
            dst: r(1),
            src: SrcOperand::Imm(-1),
            sat_bits: 0,
            signed: true,
            set_ovf: true,
            width: W64,
        },
        K::SatN {
            dst: r(1),
            src: SrcOperand::Imm(-1),
            sat_bits: 64,
            signed: false,
            set_ovf: false,
            width: W64,
        },
        K::BidirShift {
            dst: r(1),
            src: SrcOperand::Reg(r(2)),
            amount: SrcOperand::Imm(64),
            kind: 4,
            width: W32,
        },
        K::SatOrigShl {
            dst: r(1),
            src: SrcOperand::Reg(r(2)),
            amount: SrcOperand::Imm(63),
            right: false,
            width: W64,
        },
        K::Mov {
            dst: arch(HexagonReg::Pc),
            src: SrcOperand::Imm(0),
            width: W32,
        },
        K::Mov {
            dst: r(0),
            src: SrcOperand::Imm(0),
            width: W128,
        },
        K::Mov {
            dst: VReg::Imm(0),
            src: SrcOperand::Imm(1),
            width: W32,
        },
        K::Add {
            dst: r(0),
            src1: r(1),
            src2: SrcOperand::Reg(r(2)),
            width: W32,
            flags: FlagUpdate::All,
        },
        K::HexagonCheckVectorWrites(HexagonVectorClaim {
            mask: 1,
            guard: Some((4, true)),
        }),
        K::HexagonCheckVectorWrites(HexagonVectorClaim {
            mask: 0,
            guard: None,
        }),
        K::HexagonCheckGprWrites {
            mask: 1,
            cond: Some(missing),
            sense: true,
        },
        K::HexagonCheckGprWrites {
            mask: 0,
            cond: None,
            sense: false,
        },
        K::Cmp {
            src1: r(1),
            src2: SrcOperand::Reg(r(2)),
            width: W32,
        },
        K::SetCC {
            dst: r(3),
            cond: Condition::Eq,
            width: W32,
        },
        K::Bfi {
            dst: r(0),
            dst_in: r(1),
            src: r(2),
            lsb: 63,
            width_bits: 2,
            op_width: W64,
        },
    ] {
        let ops = packet([add(), op]);
        assert!(
            lower_both(&ops, Profile::CycleAndTimer).is_none(),
            "{:?}",
            ops[2].kind
        );
    }
}

#[test]
fn exit_targets_must_be_available_and_in_the_guest_address_space() {
    let ops = packet([add()]);
    for target in [
        VReg::Virtual(VirtualId(0)),
        VReg::imm(-1),
        VReg::imm(0x1_0000_0000),
        r(32),
    ] {
        let mut code = CodeBuffer::new();
        assert!(
            scalar::lower(
                &mut x86_64::Emitter::new(&mut code),
                &ops,
                Profile::CycleAndTimer,
                target
            )
            .is_none()
        );
        let mut code = CodeBuffer::new();
        assert!(
            scalar::lower(
                &mut aarch64::Emitter(&mut code),
                &ops,
                Profile::CycleAndTimer,
                target
            )
            .is_none()
        );
    }
}

#[test]
fn last_encodable_cell_and_sparse_temporaries() {
    let limit = (MAX_CELLS - FIRST_TEMP) as u32;
    for id in [limit - 1, limit, u32::MAX] {
        let dst = VReg::Virtual(VirtualId(id));
        let ops = packet([
            K::Mov {
                dst,
                src: SrcOperand::Imm(-1),
                width: W64,
            },
            K::Mov {
                dst: r(0),
                src: SrcOperand::Reg(dst),
                width: W32,
            },
        ]);
        assert_eq!(
            lower_both(&ops, Profile::CycleAndTimer),
            (id < limit).then_some(MAX_CELLS)
        );
    }
    let ops = packet([
        K::Mov {
            dst: VReg::Virtual(VirtualId(limit - 1)),
            src: SrcOperand::Imm(1),
            width: W32,
        },
        K::Mov {
            dst: r(0),
            src: SrcOperand::Reg(VReg::Virtual(VirtualId(0))),
            width: W32,
        },
    ]);
    assert!(lower_both(&ops, Profile::CycleAndTimer).is_none());
}

#[test]
fn raw_images_must_have_one_unbroken_packet_with_a_supported_exit() {
    for words in [
        [Some(0xf301_8200), Some(0xf301_c201), None, None], // endloop0
        [Some(0x59ff_fffe), None, None, None],              // direct jump
        [Some(0x50bf_c000), None, None, None],              // callr r31
    ] {
        for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
            assert!(
                NativePacket::compile(HexagonIsa::V69, 0x1000, &words, level).is_some(),
                "{words:x?}"
            );
        }
    }
    for words in [
        [None; 4],
        [Some(0xf301_4200), None, None, None],
        [Some(0xf301_4200), None, Some(0xf301_c201), None],
        [Some(0xf301_c200), Some(0xf301_c201), None, None],
        [Some(0x0000_c000), None, None, None],
        [Some(0x5400_c000), None, None, None],
    ] {
        for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
            assert!(
                lift(HexagonIsa::V69, 0x1000, &words, level).is_none(),
                "{words:x?}"
            );
        }
    }
}

fn lower_leaf(ops: &[SmirOp]) -> NativePacket {
    let mut code = CodeBuffer::new();
    #[cfg(target_arch = "x86_64")]
    let mut emitter = x86_64::Emitter::new(&mut code);
    #[cfg(target_arch = "aarch64")]
    let mut emitter = aarch64::Emitter(&mut code);
    let layout =
        scalar::lower(&mut emitter, ops, Profile::CycleAndTimer, VReg::imm(0x1004)).unwrap();
    NativePacket::map(code.as_slice(), layout).unwrap()
}

impl NativePacket {
    fn execute(
        &self,
        regs: &mut HexagonRegisters,
        frame: &mut Vec<u64>,
        state: &mut PacketState,
    ) -> bool {
        let outcome = self
            .compute(regs, frame, state, |_| panic!("unexpected memory request"))
            .unwrap()
            .unwrap();
        if outcome == Outcome::Ready {
            self.publish(regs, frame, state);
        }
        outcome == Outcome::Ready
    }
}

#[test]
fn write_guards_keep_v31_and_r31_distinct_and_suppress_publication() {
    let v31 = |p| {
        K::HexagonCheckVectorWrites(HexagonVectorClaim {
            mask: 1 << 31,
            guard: Some((p, true)),
        })
    };
    let ops = packet([
        add(),
        K::HexagonCheckGprWrites {
            mask: 1 << 31,
            cond: None,
            sense: true,
        },
        v31(0),
        v31(1),
    ]);
    let leaf = lower_leaf(&ops);
    let mut frame = vec![u64::MAX; MAX_CELLS];
    for p0 in [0x55, 0x80] {
        for p1 in [0xff, 0xfe] {
            let mut regs = HexagonRegisters::default();
            regs.p = [p0, p1, 0, 0];
            regs.r[0..3].copy_from_slice(&[42, 3, 5]);
            regs.set_pc(0x1000);
            let retire = p0 & p1 & 1 == 0;
            assert_eq!(
                leaf.execute(&mut regs, &mut frame, &mut PacketState::default()),
                retire
            );
            assert_eq!(regs.r[0], if retire { 8 } else { 42 });
            assert_eq!(regs.pc(), if retire { 0x1004 } else { 0x1000 });
        }
    }
}

#[test]
fn signed_input_clamps_can_suppress_overflow_and_read_the_old_status() {
    for set_ovf in [false, true] {
        let ops = packet([
            K::SatN {
                dst: r(0),
                src: SrcOperand::Reg(r(0)),
                sat_bits: 8,
                signed: false,
                set_ovf,
                width: W32,
            },
            K::Mov {
                dst: r(1),
                src: SrcOperand::Reg(arch(HexagonReg::Usr)),
                width: W32,
            },
        ]);
        let leaf = lower_leaf(&ops);
        let mut frame = vec![u64::MAX; MAX_CELLS];
        for value in [i32::MIN, -1, 0, 1, 255, 256, i32::MAX] {
            for old in [0x0040_003eu32, 0x0040_003f] {
                let mut regs = HexagonRegisters::default();
                regs.set_usr(old);
                regs.r[0] = value as u32;
                assert!(leaf.execute(&mut regs, &mut frame, &mut PacketState::default()));
                assert_eq!(regs.r[0], value.clamp(0, 255) as u32);
                assert_eq!(regs.r[1], old);
                assert_eq!(
                    regs.usr(),
                    old | u32::from(set_ovf && !(0..=255).contains(&value))
                );
            }
        }
    }
}

#[test]
fn word_shift_counts_are_six_bits_in_the_native_leaf() {
    let amount = SrcOperand::Reg(r(1));
    let ops = packet([
        K::Shl {
            dst: r(3),
            src: r(0),
            amount: amount.clone(),
            width: W32,
            flags: FlagUpdate::None,
        },
        K::Shr {
            dst: r(4),
            src: r(0),
            amount: amount.clone(),
            width: W32,
            flags: FlagUpdate::None,
        },
        K::Sar {
            dst: r(0),
            src: r(0),
            amount,
            width: W32,
            flags: FlagUpdate::None,
        },
    ]);
    let leaf = lower_leaf(&ops);
    let mut frame = vec![u64::MAX; MAX_CELLS];
    for value in [0, 1, 0x8000_0000, 0x1234_5678, 0xfabc_def0, u32::MAX] {
        for count in [0, 1, 31, 32, 33, 63, 64, 127, u32::MAX] {
            let mut regs = HexagonRegisters::default();
            regs.r[0] = value;
            regs.r[1] = count;
            assert!(leaf.execute(&mut regs, &mut frame, &mut PacketState::default()));
            let amount = count & 63;
            assert_eq!(regs.r[3], (u64::from(value) << amount) as u32);
            assert_eq!(regs.r[4], (u64::from(value) >> amount) as u32);
            assert_eq!(regs.r[0], (i64::from(value as i32) >> amount) as u32);
        }
    }
}

#[test]
fn cabac_table_address_is_bounded_before_indexing() {
    // LLVM 22.1.8: andl $63,%eax followed by movq disp(%rdi,%rax,8),%rax.
    let mut x = CodeBuffer::new();
    x86_64::Emitter::new(&mut x).cabac_row();
    let mut expected = vec![0x83, 0xe0, 0x3f, 0x48, 0x8b, 0x84, 0xc7];
    expected.extend_from_slice(&((FIRST_TEMP * 8) as i32).to_le_bytes());
    assert_eq!(x.as_slice(), expected);

    // ubfx x1,x1,#0,#6 / add x1,x1,#FIRST_TEMP / ldr x1,[x0,x1,lsl #3].
    let mut a = CodeBuffer::new();
    aarch64::Emitter(&mut a).cabac_row();
    let words = [
        0xd340_1421u32,
        0x9100_0021 | ((FIRST_TEMP as u32) << 10),
        0xf861_7801,
    ];
    assert_eq!(a.as_slice(), words.map(u32::to_le_bytes).concat());

    let limit = (MAX_CELLS - FIRST_TEMP - CABAC_ROWS) as u32;
    for id in [limit - 1, limit, u32::MAX] {
        let ops = packet([K::HexCabacDecBin {
            dst: VReg::Virtual(VirtualId(id)),
            pred: arch(HexagonReg::P(0)),
            src1: r(2),
            src2: r(3),
        }]);
        assert_eq!(
            lower_both(&ops, Profile::CycleAndTimer),
            (id < limit).then_some(MAX_CELLS)
        );
    }
}

#[test]
fn decline_malformed_integer_operations_before_native_entry() {
    let clmul = |dst_hi, elem_bits, lanes| K::ClMul {
        dst: r(0),
        dst_hi,
        src1: SrcOperand::Reg(r(2)),
        src2: SrcOperand::Reg(r(3)),
        elem_bits,
        lanes,
        acc: false,
    };
    for bad in [
        clmul(Some(r(1)), 64, 1),
        clmul(Some(r(1)), 16, 1),
        clmul(Some(r(0)), 32, 1),
        clmul(None, 32, 1),
        K::Bfx {
            dst: r(0),
            src: r(1),
            lsb: 63,
            width_bits: 2,
            sign_extend: false,
            op_width: W32,
        },
        K::CmpyW128Sat {
            dst: r(0),
            rss_lo: r(2),
            rss_hi: r(3),
            rtt_lo: r(4),
            rtt_hi: r(5),
            w0: 0,
            w1: 0,
            w2: 2,
            w3: 1,
            add: false,
            rnd: true,
        },
    ] {
        let ops = packet([add(), bad]);
        assert!(
            lower_both(&ops, Profile::CycleAndTimer).is_none(),
            "{:?}",
            ops[2].kind
        );
    }
}

#[test]
fn fp_expression_cells_are_bounded_and_reused_only_after_result_capture() {
    use crate::smir::ir::ops::HexFpOp;
    let operation = |src, dst| K::HexFp {
        dst,
        src1: src,
        src2: src,
        op: HexFpOp::ConvUd2Sf,
    };
    let size = lower_both(&packet([operation(r(0), r(1))]), Profile::CycleAndTimer).unwrap();
    assert!(size > FIRST_TEMP && size < MAX_CELLS);
    let last = (MAX_CELLS - size) as u32;
    for count in [last, last + 1] {
        let src = VReg::Virtual(VirtualId(count - 1));
        let ops = packet([
            K::Mov {
                dst: src,
                src: SrcOperand::Imm64(-1),
                width: W64,
            },
            operation(src, src),
        ]);
        assert_eq!(
            lower_both(&ops, Profile::CycleAndTimer),
            (count == last).then_some(MAX_CELLS)
        );
    }
    let missing = VReg::Virtual(VirtualId(0));
    assert!(lower_both(&packet([operation(missing, r(0))]), Profile::CycleAndTimer).is_none());
    let ops = packet([
        operation(r(0), missing),
        K::Mov {
            dst: r(1),
            src: SrcOperand::Reg(missing),
            width: W32,
        },
        K::Mov {
            dst: r(2),
            src: SrcOperand::Reg(arch(HexagonReg::Usr)),
            width: W32,
        },
        K::SatN {
            dst: r(3),
            src: SrcOperand::Reg(r(0)),
            sat_bits: 8,
            signed: false,
            set_ovf: true,
            width: W32,
        },
    ]);
    let leaf = lower_leaf(&ops);
    let mut frame = vec![u64::MAX; MAX_CELLS];
    for (input, expected, flags) in [
        (0xffff_ffff, 0x4f80_0000, 0x21),
        (0, 0, 0),
        (1, 0x3f80_0000, 0),
    ] {
        let mut regs = HexagonRegisters::default();
        regs.r[0] = input;
        regs.set_usr(4);
        assert!(leaf.execute(&mut regs, &mut frame, &mut PacketState::default()));
        assert_eq!(regs.r[1], expected);
        assert_eq!(regs.r[2], 4);
        assert_eq!(regs.usr(), 4 | flags);
    }
}

#[test]
fn reciprocal_seed_and_fixup_admission_requires_the_right_destinations() {
    use crate::smir::ir::ops::HexFpRecipKind::*;
    let pred = arch(HexagonReg::P(0));
    let op = |kind, pred| K::HexFpRecip {
        dst: r(0),
        pred,
        src1: r(0),
        src2: r(1),
        kind,
    };
    for kind in [SfRecipa, SfInvSqrtA, SfFixupN, SfFixupD, SfFixupR] {
        let seed = matches!(kind, SfRecipa | SfInvSqrtA);
        for p in [
            None,
            Some(pred),
            Some(r(0)),
            Some(r(1)),
            Some(arch(HexagonReg::P(4))),
        ] {
            let actual = lower_both(&packet([op(kind, p)]), Profile::CycleAndTimer).is_some();
            assert_eq!(actual, p == seed.then_some(pred), "{kind:?} {p:?}");
        }
    }
}

#[test]
fn private_vector_loop_uses_only_the_host_counter_and_checked_offsets() {
    // LLVM 22.1.8: load at byte offset 192, store at byte offset 320.
    // The branch reaches the first indexed access, never the counter reset.
    fn transfer(h: &mut impl Host) {
        let start = h.begin_chunks();
        h.load_chunk(A, 24);
        h.store_chunk(40, A);
        h.end_chunks(start, 16).unwrap();
    }
    let mut x = CodeBuffer::new();
    transfer(&mut x86_64::Emitter::new(&mut x));
    assert_eq!(
        x.as_slice(),
        &[
            0x45, 0x31, 0xc0, 0x4a, 0x8b, 0x84, 0xc7, 0xc0, 0x00, 0x00, 0x00, 0x4a, 0x89, 0x84,
            0xc7, 0x40, 0x01, 0x00, 0x00, 0x49, 0x83, 0xc0, 0x01, 0x49, 0x83, 0xf8, 0x10, 0x0f,
            0x82, 0xe2, 0xff, 0xff, 0xff,
        ]
    );
    let mut a = CodeBuffer::new();
    transfer(&mut aarch64::Emitter(&mut a));
    let words = [
        0xd280_0004u32,
        0x8b04_0c05,
        0xf940_60a1,
        0xf900_a0a1,
        0x9100_0484,
        0xf100_409f,
        0x54ff_ff63,
    ];
    assert_eq!(a.as_slice(), words.map(u32::to_le_bytes).concat());
}

#[test]
fn vector_shapes_and_both_frame_boundaries_are_checked_before_entry() {
    use crate::smir::ir::types::{VLaneOp, VecElementType::*};
    let v = |index| arch(HexagonReg::V(index));
    let q = |index| arch(HexagonReg::Q(index));
    let t = VReg::Virtual(VirtualId(0));
    let op = |dst, src1, src2, elem, lanes, op, set_ovf| K::VLane {
        dst,
        src1,
        src2,
        elem,
        lanes,
        op,
        signed: false,
        set_ovf,
    };
    let add = |dst, x, y| op(dst, x, y, I8, 128, VLaneOp::Add, false);
    let scalar = K::Mov {
        dst: t,
        src: SrcOperand::Imm(0),
        width: W32,
    };
    let admit = |ops| lower_both(&packet(ops), Profile::CycleAndTimer).is_some();
    assert!(admit(vec![add(t, v(0), v(31)), add(v(0), t, v(1))]));
    for bad in [
        add(v(32), v(1), v(2)),
        add(v(0), v(32), v(2)),
        add(v(1), r(2), r(3)),
        add(q(0), v(1), v(2)),
        add(v(0), q(0), v(1)),
        add(v(0), t, v(1)),
        op(v(0), v(1), v(2), I8, 127, VLaneOp::Add, false),
        op(v(0), v(1), v(2), I32, 33, VLaneOp::Add, false),
        op(v(0), v(1), v(2), F32, 32, VLaneOp::Add, false),
        op(v(0), v(1), v(2), I32, 32, VLaneOp::AddSat, true),
        op(q(0), q(1), q(2), I64, 2, VLaneOp::Add, false),
        op(q(4), q(1), q(2), I64, 2, VLaneOp::Xor, false),
    ] {
        assert!(!admit(vec![bad]));
    }
    assert!(!admit(vec![scalar.clone(), add(t, v(0), v(1))]));
    assert!(!admit(vec![add(t, v(0), v(1)), scalar]));
    // Scalar virtual and expression cells grow upwards. V spans grow
    // downwards. Neither may overlap the other, in either issue order.
    let sparse = K::Mov {
        dst: VReg::Virtual(VirtualId((MAX_CELLS - FIRST_TEMP - 1) as u32)),
        src: SrcOperand::Imm(1),
        width: W32,
    };
    assert!(!admit(vec![add(v(1), v(2), v(3)), sparse.clone()]));
    assert!(!admit(vec![sparse, add(v(1), v(2), v(3))]));
    assert!(!admit(vec![add(v(1), v(2), v(3)); MAX_CELLS / 16]));
}

#[test]
fn conditional_vector_capture_rejects_invalid_banks_and_duplicate_destinations() {
    let v = |index| arch(HexagonReg::V(index));
    let p = arch(HexagonReg::P(2));
    let operation = |dst_hi, src_hi, pred| K::VCondMove {
        dst_lo: v(0),
        dst_hi,
        src_lo: v(1),
        src_hi,
        pred,
        negate: true,
    };
    for (op, accepted) in [
        (operation(Some(v(1)), v(0), p), true),
        (operation(Some(v(0)), v(1), p), false),
        (operation(Some(v(1)), v(32), p), false),
        (operation(Some(v(1)), v(0), arch(HexagonReg::P(4))), false),
        (operation(Some(v(1)), v(0), r(2)), false),
        (
            operation(Some(v(1)), v(0), VReg::Virtual(VirtualId(0))),
            false,
        ),
        (operation(Some(v(1)), arch(HexagonReg::Q(2)), p), false),
        // src_hi is ignored on the single-register form.
        (operation(None, VReg::Virtual(VirtualId(0)), p), true),
    ] {
        assert_eq!(
            lower_both(&packet([op]), Profile::CycleAndTimer).is_some(),
            accepted
        );
    }
}

#[test]
fn hvx_arithmetic_tracks_accumulator_pairs_and_rejects_bad_shapes() {
    use crate::smir::ir::ops::{HvxArithmeticOp as Op, HvxBinary, HvxQInputs};
    let v = |index| arch(HexagonReg::V(index));
    let admit = |op| lower_both(&packet([op]), Profile::CycleAndTimer).is_some();
    let mac = |hi, src| {
        K::HvxArithmetic(Op::WidenAcc {
            dst: [v(31), hi],
            src: [v(2), src],
        })
    };
    let dot = |accumulate| {
        K::HvxArithmetic(Op::Dot {
            dst: v(7),
            src: [v(2), v(3)],
            accumulate,
        })
    };
    let qfloat = |hi, src| {
        K::HvxArithmetic(Op::QFloatWiden {
            dst: [v(31), hi],
            src: [v(2), src],
            inputs: HvxQInputs::Mixed,
        })
    };
    let widened = K::HvxArithmetic(Op::Widen {
        dst: [v(31), v(30)],
        src: [v(2), v(3)],
        kind: HvxBinary::Multiply,
    });
    for (op, reads, writes) in [
        (widened, vec![v(2), v(3)], vec![v(31), v(30)]),
        (qfloat(v(30), v(3)), vec![v(2), v(3)], vec![v(31), v(30)]),
        (
            mac(v(30), v(3)),
            vec![v(2), v(3), v(31), v(30)],
            vec![v(31), v(30)],
        ),
        (dot(false), vec![v(2), v(3)], vec![v(7)]),
        (dot(true), vec![v(2), v(3), v(7)], vec![v(7)]),
    ] {
        assert_eq!(op.source_vregs(), reads);
        assert_eq!(op.dests(), writes);
        assert!(!op.has_side_effects() && !op.reads_memory() && !op.writes_memory());
        assert!(!op.is_jit_safe());
        assert!(!SmirOp::new(OpId(0), 0x1000, op.clone()).is_jit_safe());
        assert!(admit(op));
    }
    assert!(admit(qfloat(v(30), v(31))));
    assert!(!admit(qfloat(v(31), v(2))));
    assert!(!admit(qfloat(v(30), r(2))));
    assert!(admit(mac(v(30), v(31))));
    assert!(!admit(mac(v(31), v(0))));
    assert!(!admit(mac(v(32), v(0))));
    assert!(!admit(mac(r(3), v(0))));
    assert!(!admit(mac(v(30), arch(HexagonReg::Q(1)))));
    assert!(!admit(mac(v(30), VReg::Virtual(VirtualId(0)))));
}

#[test]
fn hvx_conversion_shape_effects_and_native_admission() {
    use crate::smir::ir::ops::HvxConvertOp;
    let v = |index| arch(HexagonReg::V(index));
    let admit = |op| lower_both(&packet([op]), Profile::CycleAndTimer).is_some();
    let expand = |hi, src| {
        K::HvxConvert(HvxConvertOp::HalfToSingle {
            dst: [v(31), hi],
            src,
        })
    };
    let narrow = |second| {
        K::HvxConvert(HvxConvertOp::HalfToBytes {
            dst: v(3),
            src: [v(31), second],
            signed: true,
        })
    };
    for (op, reads, writes) in [
        (expand(v(30), v(31)), vec![v(31)], vec![v(31), v(30)]),
        (
            K::HvxConvert(HvxConvertOp::Qf32ToHalf {
                dst: v(30),
                src: [v(31), v(30)],
            }),
            vec![v(31), v(30)],
            vec![v(30)],
        ),
        (narrow(v(3)), vec![v(31), v(3)], vec![v(3)]),
    ] {
        assert_eq!(op.source_vregs(), reads);
        assert_eq!(op.dests(), writes);
        assert!(!op.has_side_effects() && !op.reads_memory() && !op.writes_memory());
        assert!(!op.is_jit_safe());
        assert!(!SmirOp::new(OpId(0), 0x1000, op.clone()).is_jit_safe());
        assert!(admit(op));
    }
    assert!(!admit(expand(v(31), v(0))));
    assert!(!admit(expand(v(32), v(0))));
    assert!(!admit(expand(v(30), r(3))));
    assert!(!admit(narrow(arch(HexagonReg::Q(1)))));
    assert!(!admit(K::HvxConvert(HvxConvertOp::Qf32ToHalf {
        dst: v(1),
        src: [v(0), v(32)]
    })));
    assert!(!admit(narrow(VReg::Virtual(VirtualId(0)))));
}

#[test]
fn vector_predicate_lowering_checks_banks_operations_and_carry_forms() {
    use crate::smir::ir::types::{VLaneOp, VecCmpCond, VecElementType};
    let admit = |op| lower_both(&packet([op]), Profile::CycleAndTimer).is_some();
    let v = |index| arch(HexagonReg::V(index));
    let q = |index| arch(HexagonReg::Q(index));
    let compare = |dst, cond, accumulate| K::VCmpToQ {
        dst,
        src1: v(30),
        src2: v(31),
        cond,
        elem: VecElementType::I16,
        lanes: 64,
        accumulate,
    };
    assert!(admit(compare(q(3), VecCmpCond::Gtu, Some(VLaneOp::Xor))));
    assert!(!admit(compare(q(0), VecCmpCond::Ne, None)));
    assert!(!admit(compare(v(0), VecCmpCond::Eq, None)));
    assert!(!admit(compare(q(0), VecCmpCond::Eq, Some(VLaneOp::Add))));
    let scan = |mask_q, lanes| K::VPrefixSumQ {
        dst: v(31),
        mask_q,
        elem: VecElementType::I32,
        lanes,
    };
    assert!(admit(scan(q(3), 32)));
    assert!(!admit(scan(v(1), 32)));
    assert!(!admit(scan(q(0), 16)));
    for stride in [0, 1, 2, 3, 4, 255] {
        assert_eq!(
            admit(K::VShuffEqQ {
                dst: q(2),
                src1: q(0),
                src2: q(1),
                stride
            }),
            matches!(stride, 1 | 2)
        );
    }
    // sub, has_cin, cin0, has_cout, sat in descending bit order.
    for flags in 0u8..32 {
        let bit = |mask: u8| flags & mask != 0;
        let carry = |q_inout| K::VCarry {
            dst: v(0),
            src1: v(0),
            src2: v(31),
            q_inout,
            sub: bit(16),
            has_cin: bit(8),
            cin0: bit(4),
            has_cout: bit(2),
            sat: bit(1),
        };
        assert_eq!(
            admit(carry(q(3))),
            matches!(flags, 0b00010 | 0b01010 | 0b01001 | 0b10110 | 0b11010)
        );
        assert!(!admit(carry(v(3))));
    }
}

#[test]
fn indexed_vector_reads_mask_before_adding_the_last_valid_span_base() {
    // LLVM 22.1.8: andl $15,%eax / movq 32640(%rdi,%rax,8),%rax
    let mut x = CodeBuffer::new();
    x86_64::Emitter::new(&mut x).indexed_chunk(MAX_CELLS - 16);
    assert_eq!(
        x.as_slice(),
        &[0x83, 0xe0, 0x0f, 0x48, 0x8b, 0x84, 0xc7, 0x80, 0x7f, 0, 0],
    );
    // ubfx x1,x1,#0,#4 / add x1,x1,#4080 / ldr x1,[x0,x1,lsl #3]
    let mut a = CodeBuffer::new();
    aarch64::Emitter(&mut a).indexed_chunk(MAX_CELLS - 16);
    let words = [0xd340_0c21u32, 0x913f_c021, 0xf861_7801];
    assert_eq!(a.as_slice(), words.map(u32::to_le_bytes).concat());
}

#[test]
fn widening_rejects_bad_banks_unsupported_widths_and_inexact_saturation() {
    use crate::smir::ir::types::VecElementType::*;
    let v = |i| arch(HexagonReg::V(i));
    let q = arch(HexagonReg::Q(0));
    let admit = |op| lower_both(&packet([op]), Profile::CycleAndTimer).is_some();
    let extend = |dst_hi, src, src_elem| K::VWidenExt {
        dst_lo: v(31),
        dst_hi,
        src,
        src_elem,
        signed: true,
        interleave: false,
    };
    assert!(admit(extend(v(30), v(31), I16)));
    assert!(!admit(extend(v(31), v(30), I8)));
    assert!(!admit(extend(q, v(30), I8)));
    assert!(!admit(extend(v(30), q, I8)));
    assert!(!admit(extend(v(30), v(31), I32)));
    assert!(!admit(extend(v(30), v(31), F32)));
    let product = |lanes, signed2, shift_left, sat_bits, out_shift| K::VMulShiftSat {
        dst: v(31),
        src1: v(31),
        src2: v(30),
        src_elem: I16,
        lanes,
        signed1: true,
        signed2,
        shift_left,
        round: true,
        sat_bits,
        out_shift,
    };
    assert!(admit(product(64, true, 1, 32, 16)));
    for op in [
        product(65, true, 1, 32, 16),
        product(64, false, 1, 32, 16),
        product(64, true, 2, 32, 16),
        product(64, true, 1, 16, 16),
        product(64, true, 1, 32, 0),
        K::VMpyHsatAcc {
            dst_lo: v(1),
            dst_hi: v(0),
            src: v(31),
            scalar: v(1),
        },
    ] {
        assert!(!admit(op));
    }
}

#[test]
fn shift_and_narrow_admission_requires_hvx_counts_and_shapes() {
    use crate::smir::ir::types::{ShiftOp, VecElementType::*};
    let v = |index| arch(HexagonReg::V(index));
    let admit = |op| lower_both(&packet([op]), Profile::CycleAndTimer).is_some();
    let shift = |shift, elem, lanes| K::VShift {
        dst: v(1),
        src: v(0),
        amount: SrcOperand::Reg(r(3)),
        shift,
        elem,
        lanes,
    };
    let narrow = |amount, sat, set_ovf| K::VNarrowShiftSat {
        dst: v(1),
        src_lo: v(2),
        src_hi: v(3),
        src_elem: I16,
        amount,
        arith: true,
        round: true,
        sat,
        set_ovf,
    };
    let pack = |src_lanes, block_lanes| K::VPackSat {
        dst: v(0),
        src1: v(1),
        src2: v(2),
        src_elem: I32,
        to_unsigned: true,
        src_lanes,
        block_lanes,
    };
    assert!(admit(shift(ShiftOp::Lsr, I8, 128)));
    assert!(admit(narrow(SrcOperand::Imm(8), 1, false)));
    assert!(admit(pack(32, 32)));
    for op in [
        shift(ShiftOp::Lsl, I8, 128),
        shift(ShiftOp::Ror, I16, 64),
        shift(ShiftOp::Asr, I32, 16),
        narrow(SrcOperand::Imm(64), 1, false),
        narrow(SrcOperand::Reg(r(5)), 3, false),
        narrow(SrcOperand::Reg(r(5)), 2, true),
        narrow(SrcOperand::Reg(v(1)), 1, false),
        pack(32, 16),
        pack(16, 16),
        pack(32, 0),
        K::VAsrInto {
            dst_lo: v(0),
            dst_hi: v(0),
            src: v(1),
            amount: v(2),
        },
        K::VNarrowShiftV {
            dst: v(0),
            src_lo: v(1),
            src_hi: v(2),
            amount: v(3),
            src_elem: I16,
            arith: true,
            round: true,
        },
    ] {
        assert!(!admit(op));
    }
}

#[test]
fn product_helpers_reject_invalid_widths_modes_and_unmodelled_side_effects() {
    use crate::smir::ir::types::VecElementType::*;
    let v = |index| arch(HexagonReg::V(index));
    let admit = |op| lower_both(&packet([op]), Profile::CycleAndTimer).is_some();
    let reduce = |src2_elem, taps, sat, set_ovf| K::VReduceMul {
        dst: v(30),
        src1: v(31),
        src2: v(30),
        src1_elem: I16,
        src2_elem,
        out_elem: I32,
        taps,
        signed1: true,
        signed2: true,
        acc: true,
        sat,
        set_ovf,
    };
    let word = |mode| K::VMulWord64Pair {
        dst_lo: v(31),
        dst_hi: v(30),
        src1: v(31),
        src2: v(30),
        mode,
    };
    let matrix = |phase, src2_hi| K::V6Mpy {
        dst_lo: v(31),
        dst_hi: v(30),
        src_lo: v(30),
        src_hi: v(31),
        src2_lo: v(28),
        src2_hi,
        horizontal: true,
        phase,
        acc: true,
    };
    assert!(admit(reduce(I16, 2, true, false)));
    assert!(admit(reduce(I8, 2, false, false)));
    assert!(admit(matrix(3, v(29))));
    assert!(admit(word(1)));
    for op in [
        reduce(I16, 2, true, true),
        reduce(I16, 4, true, false),
        reduce(I32, 2, true, false),
        reduce(F32, 0, false, false),
        matrix(4, v(29)),
        matrix(2, r(29)),
        word(2),
        K::VRotReduceMulPair {
            dst_lo: v(0),
            dst_hi: v(1),
            src_lo: v(2),
            src_hi: v(3),
            src2: v(4),
            src_elem: I8,
            rt_elem: I8,
            out_elem: I32,
            imm: 2,
            mode: 0,
            signed1: false,
            signed2: false,
            acc: false,
            abs_diff: false,
        },
        K::VSlideReduceMul {
            dst_lo: v(0),
            dst_hi: v(1),
            src_lo: v(2),
            src_hi: v(3),
            src2: v(4),
            src_elem: I8,
            rt_elem: I8,
            out_elem: I16,
            mode: 3,
            signed1: false,
            signed2: true,
            acc: false,
            sat: false,
            set_ovf: false,
        },
    ] {
        assert!(!admit(op));
    }
}

#[test]
fn vector_permutations_require_legal_shapes_selectors_and_distinct_outputs() {
    use crate::smir::ir::types::{ShiftOp, VecElementType::*};
    let v = |i| arch(HexagonReg::V(i));
    let q = |i| arch(HexagonReg::Q(i));
    let admit = |op| lower_both(&packet([op]), Profile::CycleAndTimer).is_some();
    let transpose = |elem| K::VShuffle2 {
        dst: v(1),
        src: v(2),
        elem,
        deal: true,
    };
    assert!(admit(transpose(I16)));
    assert!(!admit(transpose(I32)));
    assert!(!admit(transpose(F32)));
    let lut = |dst_hi, table, sel| K::VLut16 {
        dst_lo: v(31),
        dst_hi,
        src_idx: v(30),
        table,
        sel,
        nomatch: false,
        oracc: true,
    };
    assert!(admit(lut(v(30), v(31), SrcOperand::Reg(r(31)))));
    assert!(!admit(lut(v(31), v(31), SrcOperand::Imm(0))));
    assert!(!admit(lut(v(30), q(0), SrcOperand::Imm(0))));
    assert!(!admit(lut(
        v(30),
        v(31),
        SrcOperand::Shifted {
            reg: r(0),
            shift: ShiftOp::Lsl,
            amount: 1
        }
    )));
    assert!(!admit(K::VShuffleDeal {
        dst_y: v(1),
        dst_x: v(1),
        amount: SrcOperand::Reg(r(1)),
        deal: false
    }));
    assert!(!admit(K::VDelta {
        dst: v(0),
        src: v(1),
        control: v(32),
        ascending: true
    }));
    assert!(!admit(K::VSwap {
        dst_lo: v(1),
        dst_hi: v(2),
        mask_q: v(0),
        src1: v(1),
        src2: v(2)
    }));
    assert!(!admit(K::VExtractWord {
        dst: v(0),
        src: v(1),
        sel: r(2)
    }));
}

#[test]
fn histogram_admission_checks_family_selector_and_register_banks() {
    let v = arch(HexagonReg::V(31));
    let q = arch(HexagonReg::Q(3));
    let admit = |input, mask_q, kind, imm_match, sat| {
        let op = K::VHistReg {
            input,
            mask_q,
            kind,
            imm_match,
            sat,
        };
        lower_both(&packet([op]), Profile::CycleAndTimer).is_some()
    };
    for (kind, imm, sat) in [
        (0, None, false),
        (1, None, false),
        (1, Some(0), false),
        (1, Some(1), false),
        (2, None, false),
        (2, None, true),
    ] {
        assert!(admit(v, None, kind, imm, sat));
        assert!(admit(v, Some(q), kind, imm, sat));
    }
    for (kind, imm, sat) in [
        (3, None, false),
        (0, Some(0), false),
        (0, None, true),
        (1, Some(2), false),
        (1, None, true),
        (2, Some(1), true),
    ] {
        assert!(!admit(v, Some(q), kind, imm, sat));
    }
    assert!(!admit(r(0), Some(q), 0, None, false));
    assert!(!admit(v, Some(v), 0, None, false));
    assert!(!admit(v, Some(arch(HexagonReg::Q(4))), 0, None, false));
}

#[test]
fn histogram_load_and_store_confine_the_index_to_the_allocated_bank() {
    let mut allocator = vectors::Allocator::default();
    let bins = allocator.allocate_bins().unwrap();
    assert_eq!(bins.base(), 3584);
    assert_eq!(bins.register(31).unwrap().base(16), Some(4080));
    assert!(bins.register(32).is_none());
    for i in 1..8 {
        assert_eq!(allocator.allocate_bins().unwrap().base(), 3584 - i * 512);
    }
    assert!(allocator.allocate_bins().is_none());
    assert!(allocator.finish(1).is_none());

    // LLVM 22.1.8: mask the cell index to 0x1ff, address the last
    // bank at frame + 0x7000 and scale the cell offset by eight.
    let mut a = CodeBuffer::new();
    let mut ae = aarch64::Emitter(&mut a);
    ae.load_bin(bins);
    ae.store_bin(bins);
    let words = [
        0xd340_2021u32,
        0x9138_0021,
        0xf861_7801,
        0xd340_2042,
        0x9138_0042,
        0xf822_7801,
    ];
    assert_eq!(
        a.as_slice(),
        words
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>()
    );

    let mut x = CodeBuffer::new();
    let mut xe = x86_64::Emitter::new(&mut x);
    xe.load_bin(bins);
    xe.store_bin(bins);
    assert_eq!(
        x.as_slice(),
        &[
            0x81, 0xe0, 0xff, 0x01, 0x00, 0x00, 0x48, 0x8b, 0x84, 0xc7, 0x00, 0x70, 0x00, 0x00,
            0x81, 0xe1, 0xff, 0x01, 0x00, 0x00, 0x48, 0x89, 0x84, 0xcf, 0x00, 0x70, 0x00, 0x00,
        ]
    );
}

mod cache_tags;
mod threads;
mod transfers;

#[test]
fn monitor_native_admission_requires_solo_and_real_physical_load_gprs() {
    use crate::isa::hexagon::decode::{Cache, SystemOperation::*};
    let read = |dst, low, high| K::HexagonSystem(PhysicalLoad { dst, low, high });
    for op in [
        read(r(0), r(31), r(0)),
        K::HexagonSystem(InvalidateAddress { base: r(31) }),
        K::HexagonSystem(Invalidate(Cache::Instruction)),
        K::HexagonSystem(Invalidate(Cache::Data)),
        K::HexagonSystem(Invalidate(Cache::Unified)),
    ] {
        assert!(!op.is_jit_safe());
        assert!(op.has_side_effects());
        let ops = packet([op.clone()]);
        assert!(!ops[1].is_jit_safe());
        assert!(lower_both(&ops, Profile::CycleAndTimer).is_some());
        assert!(lower_both(&packet([add(), op.clone()]), Profile::CycleAndTimer).is_none());
        assert!(lower_both(&packet([op, add()]), Profile::CycleAndTimer).is_none());
    }
    for bad in [r(32), VReg::imm(0), arch(HexagonReg::P(0))] {
        for op in [
            K::HexagonSystem(InvalidateAddress { base: bad }),
            read(bad, r(1), r(2)),
            read(r(0), bad, r(2)),
            read(r(0), r(1), bad),
        ] {
            assert!(lower_both(&packet([op]), Profile::CycleAndTimer).is_none());
        }
    }
}

#[test]
fn tlb_admission_validates_pairs_and_rejects_malformed_commands() {
    use crate::isa::hexagon::decode::{SystemOperation, TlbCommand, TlbOperation};
    let read = TlbOperation {
        command: TlbCommand::Read,
        argument: Some(r(0)),
        entry: None,
        result: Some(r(30)),
        upper: Some(r(31)),
    };
    let write = TlbOperation {
        command: TlbCommand::ConditionalWrite,
        argument: Some(r(1)),
        entry: Some([r(2), r(3)]),
        result: Some(r(2)),
        upper: None,
    };
    let lower = |operation| {
        let ops = packet([K::HexagonSystem(SystemOperation::Tlb(operation))]);
        assert!(!ops[1].is_jit_safe());
        assert!(!ops[1].kind.is_jit_safe());
        lower_both(&ops, Profile::CycleAndTimer).is_some()
    };
    assert!(lower(read));
    assert!(lower(write));
    for operation in [
        TlbOperation {
            upper: None,
            ..read
        },
        TlbOperation {
            upper: Some(r(0)),
            ..read
        },
        TlbOperation {
            result: Some(r(1)),
            upper: Some(r(2)),
            ..read
        },
        TlbOperation {
            result: None,
            ..read
        },
        TlbOperation {
            entry: Some([r(3), r(4)]),
            ..write
        },
        TlbOperation {
            argument: None,
            ..write
        },
        TlbOperation {
            command: TlbCommand::AcquireTlb,
            ..write
        },
        TlbOperation {
            command: TlbCommand::Overlap,
            ..write
        },
        TlbOperation {
            command: TlbCommand::Write,
            ..write
        },
    ] {
        assert!(!lower(operation));
    }
}

#[test]
fn instruction_cache_commands_require_exact_inputs_and_outputs() {
    use crate::isa::hexagon::decode::{IcacheCommand::*, IcacheOperation, SystemOperation};
    for command in [ReadTag, ReadData, WriteTag, WriteData, InvalidateIndex] {
        for index in [r(31), r(32), VReg::imm(0)] {
            for dst in [None, Some(r(31)), Some(r(32))] {
                for value in [None, Some(r(31)), Some(arch(HexagonReg::P(0)))] {
                    let op = K::HexagonSystem(SystemOperation::InstructionCache(IcacheOperation {
                        command,
                        index,
                        dst,
                        value,
                    }));
                    let ok = index == r(31)
                        && dst == matches!(command, ReadTag | ReadData).then_some(r(31))
                        && value == matches!(command, WriteTag | WriteData).then_some(r(31));
                    assert!(!op.is_jit_safe());
                    assert!(op.has_side_effects());
                    let ops = packet([op.clone()]);
                    assert!(!ops[1].is_jit_safe());
                    assert_eq!(
                        lower_both(&ops, Profile::CycleAndTimer).is_some(),
                        ok,
                        "{op:?}"
                    );
                    assert!(lower_both(&packet([op, add()]), Profile::CycleAndTimer).is_none());
                }
            }
        }
    }
}
