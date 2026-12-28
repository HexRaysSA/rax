use super::*;

#[test]
fn test_vpack_even_byte() {
    // vpackeb: out.b[i] = V1(=Vv).b[2i] (low half), out.b[i+64] = V0(=Vu).b[2i] (high half).
    // V0 halfwords = 0xAA11 (byte0=0x11), V1 halfwords = 0xBB22 (byte0=0x22).
    // even byte of every half: V1 -> 0x22, V0 -> 0x11.
    let v0 = [0xAA11_AA11_AA11_AA11u64; 16];
    let v1 = [0xBB22_BB22_BB22_BB22u64; 16];
    let mkv = |n| VReg::Arch(ArchReg::Hexagon(HexagonReg::V(n)));
    let out = run_vec2(
        v0,
        v1,
        OpKind::VPack {
            dst: mkv(2),
            src1: mkv(0),
            src2: mkv(1),
            elem: VecElementType::I8,
            odd: false,
        },
    );
    // low 64 bytes (lanes 0..7 u64) = 0x22 everywhere; high 64 bytes = 0x11.
    assert_eq!(out[0], 0x2222_2222_2222_2222u64);
    assert_eq!(out[7], 0x2222_2222_2222_2222u64);
    assert_eq!(out[8], 0x1111_1111_1111_1111u64);
    assert_eq!(out[15], 0x1111_1111_1111_1111u64);
}
#[test]
fn test_vpacksat_hub() {
    // vpackhub_sat: saturate signed halfword -> unsigned byte [0,255].
    // V1 halfword = 0x0140 (320 -> clamps to 255=0xFF); V0 halfword = 0xFF00 (-256 -> 0).
    let v0 = [0xFF00_FF00_FF00_FF00u64; 16];
    let v1 = [0x0140_0140_0140_0140u64; 16];
    let mkv = |n| VReg::Arch(ArchReg::Hexagon(HexagonReg::V(n)));
    let out = run_vec2(
        v0,
        v1,
        OpKind::VPackSat {
            dst: mkv(2),
            src1: mkv(0),
            src2: mkv(1),
            src_elem: VecElementType::I16,
            to_unsigned: true,
            src_lanes: 64,
            block_lanes: 64,
        },
    );
    // low half = sat(V1 halfwords) = 0xFF; high half = sat(V0 halfwords) = 0x00.
    assert_eq!(out[0], 0xFFFF_FFFF_FFFF_FFFFu64);
    assert_eq!(out[7], 0xFFFF_FFFF_FFFF_FFFFu64);
    assert_eq!(out[8], 0x0000_0000_0000_0000u64);
    assert_eq!(out[15], 0x0000_0000_0000_0000u64);
}
#[test]
fn test_vcmptoq_byte_eq() {
    let mut ctx = SmirContext::new_hexagon();
    let mut memory = FlatMemory::new(0x1000);
    let interp = SmirInterpreter::new();
    // V0 byte0 = 0x01, rest 0; V1 all 0. veqb -> byte0 differs (Q bit0=0), all others equal (1).
    let mut v0 = [0u64; 16];
    v0[0] = 0x01;
    if let ArchRegState::Hexagon(hex) = &mut ctx.arch_regs {
        hex.set_v(0, v0);
        hex.set_v(1, [0u64; 16]);
    }
    let mkv = |n| VReg::Arch(ArchReg::Hexagon(HexagonReg::V(n)));
    let block = SmirBlock {
        id: BlockId(0),
        guest_pc: 0x1000,
        phis: vec![],
        ops: vec![SmirOp {
            id: OpId(0),
            guest_pc: 0x1000,
            kind: OpKind::VCmpToQ {
                dst: VReg::Arch(ArchReg::Hexagon(HexagonReg::Q(0))),
                src1: mkv(0),
                src2: mkv(1),
                cond: VecCmpCond::Eq,
                elem: VecElementType::I8,
                lanes: 128,
                accumulate: None,
            },
            x86_hint: None,
        }],
        terminator: Terminator::Trap {
            kind: TrapKind::Halt,
        },
        extent: None,
        exec_count: 0,
    };
    interp.execute_block(&mut ctx, &mut memory, &block);
    if let ArchRegState::Hexagon(hex) = &ctx.arch_regs {
        let q = hex.get_q(0);
        assert_eq!(q[0], 0xFFFF_FFFF_FFFF_FFFE); // bit0 (byte0) clear, rest set
        assert_eq!(q[1], 0xFFFF_FFFF_FFFF_FFFF); // bytes 64-127 all equal
    }
}
#[test]
fn test_vqfromvandr() {
    // vandvrt: Qd.bit[i] = (V0.byte[i] & V1.byte[i]) != 0.
    // V0 byte0 = 0x01, rest 0; V1 all 0xFF -> only bit0 set.
    let mut v0 = [0u64; 16];
    v0[0] = 0x01;
    let mkv = |n| VReg::Arch(ArchReg::Hexagon(HexagonReg::V(n)));
    let mut ctx = SmirContext::new_hexagon();
    let mut memory = FlatMemory::new(0x1000);
    let interp = SmirInterpreter::new();
    if let ArchRegState::Hexagon(hex) = &mut ctx.arch_regs {
        hex.set_v(0, v0);
        hex.set_v(1, [0xFFFF_FFFF_FFFF_FFFFu64; 16]);
    }
    let block = SmirBlock {
        id: BlockId(0),
        guest_pc: 0x1000,
        phis: vec![],
        ops: vec![SmirOp {
            id: OpId(0),
            guest_pc: 0x1000,
            kind: OpKind::VQFromVAndR {
                dst: VReg::Arch(ArchReg::Hexagon(HexagonReg::Q(0))),
                src1: mkv(0),
                src2: mkv(1),
                oracc: false,
            },
            x86_hint: None,
        }],
        terminator: Terminator::Trap {
            kind: TrapKind::Halt,
        },
        extent: None,
        exec_count: 0,
    };
    interp.execute_block(&mut ctx, &mut memory, &block);
    if let ArchRegState::Hexagon(hex) = &ctx.arch_regs {
        assert_eq!(hex.get_q(0)[0], 0x1); // only byte 0 -> bit 0
        assert_eq!(hex.get_q(0)[1], 0);
    }
}
#[test]
fn test_vshiftv_halfword() {
    let mkv = |n| VReg::Arch(ArchReg::Hexagon(HexagonReg::V(n)));
    let sv = |kind| OpKind::VShiftV {
        dst: mkv(2),
        src: mkv(0),
        amount: mkv(1),
        elem: VecElementType::I16,
        lanes: 64,
        kind,
    };
    // vasrhv, +2: 0x0100 >> 2 = 0x0040.
    let out = run_vec2(
        [0x0100_0100_0100_0100u64; 16],
        [0x0002_0002_0002_0002u64; 16],
        sv(VShiftVKind::AshiftR),
    );
    assert_eq!(out, [0x0040_0040_0040_0040u64; 16]);
    // vasrhv, amt=30 -> sxtn(30,5) = -2 -> arithmetic LEFT by 2: 0x0100 << 2 = 0x0400.
    let out2 = run_vec2(
        [0x0100_0100_0100_0100u64; 16],
        [0x001E_001E_001E_001Eu64; 16],
        sv(VShiftVKind::AshiftR),
    );
    assert_eq!(out2, [0x0400_0400_0400_0400u64; 16]);
    // vlsrhv, +2: logical right of 0x8000 = 0x2000 (no sign fill).
    let out3 = run_vec2(
        [0x8000_8000_8000_8000u64; 16],
        [0x0002_0002_0002_0002u64; 16],
        sv(VShiftVKind::LshiftR),
    );
    assert_eq!(out3, [0x2000_2000_2000_2000u64; 16]);
}
#[test]
fn test_vlut_byte() {
    // vlutvvb, sel=0 (matchval=0, oh=0): idx=1 (<32, matches group 0) -> out.b[i] = table.b[1*2+0]=table.b[2].
    // Vu all bytes = 1; Vv byte[2] = 0xAB -> out all bytes = 0xAB.
    let v0 = [0x0101_0101_0101_0101u64; 16]; // Vu: idx=1
    let mut v1 = [0u64; 16];
    v1[0] = 0x0000_0000_00AB_0000; // byte 2 = 0xAB
    let mkv = |n| VReg::Arch(ArchReg::Hexagon(HexagonReg::V(n)));
    let out = run_vec2(
        v0,
        v1,
        OpKind::VLut {
            dst: mkv(2),
            src_idx: mkv(0),
            table: mkv(1),
            sel: SrcOperand::Imm(0),
            nomatch: false,
            oracc: false,
        },
    );
    assert_eq!(out, [0xABAB_ABAB_ABAB_ABABu64; 16]);
    // out-of-group idx (>=32) with matchval 0 -> 0.
    let out2 = run_vec2(
        [0x4040_4040_4040_4040u64; 16],
        v1,
        OpKind::VLut {
            dst: mkv(2),
            src_idx: mkv(0),
            table: mkv(1),
            sel: SrcOperand::Imm(0),
            nomatch: false,
            oracc: false,
        },
    );
    assert_eq!(out2, [0u64; 16]); // idx=0x40 -> (0x40 & 0xe0)=0x40 != 0 -> no match -> 0
}
#[test]
fn test_vdealb4w() {
    // Vu words = 0x04030201 (byte0=1, byte2=3); Vv words = 0x08070605 (byte0=5, byte2=7).
    // out: bytes 0-31 = Vv.b0=5, 32-63 = Vv.b2=7, 64-95 = Vu.b0=1, 96-127 = Vu.b2=3.
    let v0 = [0x0403_0201_0403_0201u64; 16]; // Vu
    let v1 = [0x0807_0605_0807_0605u64; 16]; // Vv
    let mkv = |n| VReg::Arch(ArchReg::Hexagon(HexagonReg::V(n)));
    let out = run_vec2(
        v0,
        v1,
        OpKind::VDealB4W {
            dst: mkv(2),
            src1: mkv(0),
            src2: mkv(1),
        },
    );
    assert_eq!(out[0], 0x0505_0505_0505_0505u64); // bytes 0-7 = Vv.b0
    assert_eq!(out[4], 0x0707_0707_0707_0707u64); // bytes 32-39 = Vv.b2
    assert_eq!(out[8], 0x0101_0101_0101_0101u64); // bytes 64-71 = Vu.b0
    assert_eq!(out[12], 0x0303_0303_0303_0303u64); // bytes 96-103 = Vu.b2
}
#[test]
fn test_vcarry_addcarryo() {
    // carryo: V0.w,Q3 = vadd(V1.w,V2.w):carry (cin=0). Lane0: 0xFFFFFFFF +
    // 0x00000001 = 0 with carry-out -> all 4 Q bits of group 0 set.
    let mut v1 = [0u64; 16];
    v1[0] = 0x0000_0001_FFFF_FFFF; // word0=0xFFFFFFFF, word1=1
    let mut v2 = [0u64; 16];
    v2[0] = 0x0000_0000_0000_0001; // word0=1, word1=0
    let mut ctx = SmirContext::new_hexagon();
    let mut memory = FlatMemory::new(0x1000);
    let interp = SmirInterpreter::new();
    if let ArchRegState::Hexagon(hex) = &mut ctx.arch_regs {
        hex.set_v(1, v1);
        hex.set_v(2, v2);
    }
    let mkv = |n| VReg::Arch(ArchReg::Hexagon(HexagonReg::V(n)));
    let block = SmirBlock {
        id: BlockId(0),
        guest_pc: 0x1000,
        phis: vec![],
        ops: vec![SmirOp {
            id: OpId(0),
            guest_pc: 0x1000,
            kind: OpKind::VCarry {
                dst: mkv(0),
                src1: mkv(1),
                src2: mkv(2),
                q_inout: VReg::Arch(ArchReg::Hexagon(HexagonReg::Q(3))),
                sub: false,
                has_cin: false,
                cin0: false,
                has_cout: true,
                sat: false,
            },
            x86_hint: None,
        }],
        terminator: Terminator::Trap {
            kind: TrapKind::Halt,
        },
        extent: None,
        exec_count: 0,
    };
    interp.execute_block(&mut ctx, &mut memory, &block);
    if let ArchRegState::Hexagon(hex) = &ctx.arch_regs {
        let v = hex.get_v(0);
        assert_eq!(v[0], 0x0000_0001_0000_0000); // word0=0(carry), word1=1+0=1
        let q = hex.get_q(3);
        assert_eq!(q[0] & 0xff, 0x0f); // group0 all set (carry), group1 clear
    }
}
#[test]
fn test_vswap_pair() {
    // Vdd = vswap(Q0, V0, V1): byte0 Q-set -> lo=Vu(V0), hi=Vv(V1);
    // byte1 Q-clear -> lo=Vv(V1), hi=Vu(V0).
    let mut v0 = [0u64; 16];
    v0[0] = 0x0000_0000_0000_1110; // byte0=0x10, byte1=0x11 (Vu)
    let mut v1 = [0u64; 16];
    v1[0] = 0x0000_0000_0000_2120; // byte0=0x20, byte1=0x21 (Vv)
    let mut q = [0u64; 16];
    q[0] = 0b01; // byte0 Q-set
    let mut ctx = SmirContext::new_hexagon();
    let mut memory = FlatMemory::new(0x1000);
    let interp = SmirInterpreter::new();
    if let ArchRegState::Hexagon(hex) = &mut ctx.arch_regs {
        hex.set_v(0, v0);
        hex.set_v(1, v1);
        hex.set_q(0, q);
    }
    let mkv = |n| VReg::Arch(ArchReg::Hexagon(HexagonReg::V(n)));
    let block = SmirBlock {
        id: BlockId(0),
        guest_pc: 0x1000,
        phis: vec![],
        ops: vec![SmirOp {
            id: OpId(0),
            guest_pc: 0x1000,
            kind: OpKind::VSwap {
                dst_lo: mkv(2),
                dst_hi: mkv(3),
                mask_q: VReg::Arch(ArchReg::Hexagon(HexagonReg::Q(0))),
                src1: mkv(0),
                src2: mkv(1),
            },
            x86_hint: None,
        }],
        terminator: Terminator::Trap {
            kind: TrapKind::Halt,
        },
        extent: None,
        exec_count: 0,
    };
    interp.execute_block(&mut ctx, &mut memory, &block);
    if let ArchRegState::Hexagon(hex) = &ctx.arch_regs {
        // lo: byte0 = Vu(0x10), byte1 = Vv(0x21)
        assert_eq!(hex.get_v(2)[0] & 0xffff, 0x2110);
        // hi: byte0 = Vv(0x20), byte1 = Vu(0x11)
        assert_eq!(hex.get_v(3)[0] & 0xffff, 0x1120);
    }
}
#[test]
fn test_vcondmove_cancel() {
    // if (P0) V0=V1. P0=false -> V0 keeps its prior value (no write).
    let v_old = [0x1111_1111_1111_1111u64; 16];
    let v_new = [0x2222_2222_2222_2222u64; 16];
    let mkv = |n| VReg::Arch(ArchReg::Hexagon(HexagonReg::V(n)));
    let run = |pval: u64, negate: bool| -> [u64; 16] {
        let mut ctx = SmirContext::new_hexagon();
        let mut memory = FlatMemory::new(0x1000);
        let interp = SmirInterpreter::new();
        ctx.write_arch_reg(ArchReg::Hexagon(HexagonReg::P(0)), pval);
        if let ArchRegState::Hexagon(hex) = &mut ctx.arch_regs {
            hex.set_v(0, v_old);
            hex.set_v(1, v_new);
        }
        let block = SmirBlock {
            id: BlockId(0),
            guest_pc: 0x1000,
            phis: vec![],
            ops: vec![SmirOp {
                id: OpId(0),
                guest_pc: 0x1000,
                kind: OpKind::VCondMove {
                    dst_lo: mkv(0),
                    dst_hi: None,
                    src_lo: mkv(1),
                    src_hi: mkv(1),
                    pred: VReg::Arch(ArchReg::Hexagon(HexagonReg::P(0))),
                    negate,
                },
                x86_hint: None,
            }],
            terminator: Terminator::Trap {
                kind: TrapKind::Halt,
            },
            extent: None,
            exec_count: 0,
        };
        interp.execute_block(&mut ctx, &mut memory, &block);
        match &ctx.arch_regs {
            ArchRegState::Hexagon(hex) => hex.get_v(0),
            _ => panic!(),
        }
    };
    assert_eq!(run(1, false), v_new); // P0 true -> move
    assert_eq!(run(0, false), v_old); // P0 false -> cancel
    assert_eq!(run(0, true), v_new); // !P0 (P0 false) -> move
    assert_eq!(run(1, true), v_old); // !P0 (P0 true) -> cancel
}
#[test]
fn test_vprefixqb() {
    // V0.b = prefixsum(Q0): byte i = count of set Q bits in bytes 0..=i.
    // Q0 bits: byte0 set, byte2 set -> prefix b0=1,b1=1,b2=2,b3=2,...
    let mut q = [0u64; 16];
    q[0] = 0b0101; // bits 0 and 2 set
    let mut ctx = SmirContext::new_hexagon();
    let mut memory = FlatMemory::new(0x1000);
    let interp = SmirInterpreter::new();
    if let ArchRegState::Hexagon(hex) = &mut ctx.arch_regs {
        hex.set_q(0, q);
    }
    let mkv = |n| VReg::Arch(ArchReg::Hexagon(HexagonReg::V(n)));
    let block = SmirBlock {
        id: BlockId(0),
        guest_pc: 0x1000,
        phis: vec![],
        ops: vec![SmirOp {
            id: OpId(0),
            guest_pc: 0x1000,
            kind: OpKind::VPrefixSumQ {
                dst: mkv(0),
                mask_q: VReg::Arch(ArchReg::Hexagon(HexagonReg::Q(0))),
                elem: VecElementType::I8,
                lanes: 128,
            },
            x86_hint: None,
        }],
        terminator: Terminator::Trap {
            kind: TrapKind::Halt,
        },
        extent: None,
        exec_count: 0,
    };
    interp.execute_block(&mut ctx, &mut memory, &block);
    if let ArchRegState::Hexagon(hex) = &ctx.arch_regs {
        let v = hex.get_v(0);
        // bytes: b0=1, b1=1, b2=2, b3=2 -> word0 low = 0x02020101
        assert_eq!(v[0] & 0xffff_ffff, 0x0202_0101);
    }
}
#[test]
fn test_vrotr() {
    // Vd.uw[i] = rotate_right(Vu.uw[i], amt&0x1f). Vu word = 0x0000_0001,
    // amt = 4 -> rotate_right(1,4) = 0x1000_0000.
    let mkv = |n| VReg::Arch(ArchReg::Hexagon(HexagonReg::V(n)));
    let out = run_vec2(
        [0x0000_0001_0000_0001u64; 16],
        [0x0000_0004_0000_0004u64; 16],
        OpKind::VRotr {
            dst: mkv(2),
            src: mkv(0),
            amount: mkv(1),
        },
    );
    assert_eq!(out, [0x1000_0000_1000_0000u64; 16]);
}
#[test]
fn test_vaddsub_mixed_sat() {
    // vaddububb_sat: ub + b:sat. 0xFF + (+1) -> saturate to 0xFF.
    // 0x01 + (-2 = 0xFE) -> -1 -> saturate to 0. Use byte pattern u=0xFF01..,
    // v=0x01FE.. -> bytes alternate.
    let mkv = |n| VReg::Arch(ArchReg::Hexagon(HexagonReg::V(n)));
    let out = run_vec2(
        [0x0000_0000_0000_01FFu64; 16],
        [0x0000_0000_0000_FE01u64; 16],
        OpKind::VAddSubMixedSat {
            dst: mkv(2),
            src1: mkv(0),
            src2: mkv(1),
            sub: false,
        },
    );
    // byte0: 0xFF + 1 = 256 -> 255 (0xFF); byte1: 0x01 + (-2) = -1 -> 0.
    assert_eq!(out[0] & 0xffff, 0x00FF);
}
#[test]
fn test_vsetq() {
    // vsetq(5): low 5 bits set -> 0x1F.
    let mkv = |n| VReg::Arch(ArchReg::Hexagon(HexagonReg::V(n)));
    let mkq = |n| VReg::Arch(ArchReg::Hexagon(HexagonReg::Q(n)));
    let mut ctx = SmirContext::new_hexagon();
    let mut memory = FlatMemory::new(0x1000);
    let interp = SmirInterpreter::new();
    ctx.write_arch_reg(ArchReg::Hexagon(HexagonReg::R(5)), 5);
    let block = SmirBlock {
        id: BlockId(0),
        guest_pc: 0x1000,
        phis: vec![],
        ops: vec![SmirOp {
            id: OpId(0),
            guest_pc: 0x1000,
            kind: OpKind::VSetPredQ {
                dst: mkq(0),
                scalar: VReg::Arch(ArchReg::Hexagon(HexagonReg::R(5))),
                v2: false,
            },
            x86_hint: None,
        }],
        terminator: Terminator::Trap {
            kind: TrapKind::Halt,
        },
        extent: None,
        exec_count: 0,
    };
    interp.execute_block(&mut ctx, &mut memory, &block);
    let _ = mkv;
    if let ArchRegState::Hexagon(hex) = &ctx.arch_regs {
        assert_eq!(hex.get_q(0)[0], 0x1F);
    }
}
#[test]
fn test_vhist() {
    // vhist over the WHOLE V file: input = 128 bytes all = 10. For each of the
    // 8 lanes and each of its 16 bytes, value=10 -> regno=10>>3=1, element=
    // 10&7=2, idx=8*lane+2; V1.uh[idx] += 1. So V1.uh[8*lane+2] = 16 for each
    // lane (16 identical bytes per lane), all other uh = 0, and V0/V2.. stay 0.
    let interp = SmirInterpreter::new();
    let mut ctx = SmirContext::new_hexagon();
    // Seed the whole V file to zero so the bins start clean.
    if let ArchRegState::Hexagon(hex) = &mut ctx.arch_regs {
        for n in 0..32u8 {
            hex.set_v(n, [0u64; 16]);
        }
    }
    ctx.write_arch_reg(ArchReg::Hexagon(HexagonReg::R(0)), 0x200);
    let mut memory = FlatMemory::new(0x1000);
    memory.load(0x200, &[10u8; 128]);

    let block = SmirBlock {
        id: BlockId(0),
        guest_pc: 0x1000,
        phis: vec![],
        ops: vec![SmirOp {
            id: OpId(0),
            guest_pc: 0x1000,
            kind: OpKind::VHist {
                input: Address::BaseOffset {
                    base: VReg::Arch(ArchReg::Hexagon(HexagonReg::R(0))),
                    offset: 0,
                    disp_size: DispSize::Auto,
                },
                aligned: true,
                mask_q: VReg::Arch(ArchReg::Hexagon(HexagonReg::Q(0))),
                use_q: false,
                imm_match: None,
                sat: false,
                kind: 0, // vhist
            },
            x86_hint: None,
        }],
        terminator: Terminator::Trap {
            kind: TrapKind::Halt,
        },
        extent: None,
        exec_count: 0,
    };
    interp.execute_block(&mut ctx, &mut memory, &block);

    if let ArchRegState::Hexagon(hex) = &ctx.arch_regs {
        let v1 = hex.get_v(1);
        // Helper: read uh[i] from V1's 16 u64 lanes (little-endian, 2 bytes).
        let uh = |i: usize| -> u32 {
            let byte = i * 2;
            ((v1[byte / 8] >> ((byte % 8) * 8)) & 0xffff) as u32
        };
        // V1.uh[8*lane+2] = 16 for every lane; the +0 slots stay 0.
        for lane in 0..8usize {
            assert_eq!(uh(8 * lane + 2), 16, "V1.uh[{}]", 8 * lane + 2);
            assert_eq!(uh(8 * lane), 0, "V1.uh[{}]", 8 * lane);
        }
        // V0 and V2 are untouched bin registers -> all zero.
        assert_eq!(hex.get_v(0), [0u64; 16]);
        assert_eq!(hex.get_v(2), [0u64; 16]);
    }
}
#[test]
fn test_vwhist256_sat() {
    // vwhist256:sat over the whole V file. Input = 64 halfwords, each
    // bucket=0x08, weight=0xFF. bucket>>3 = 1 -> vindex=1; bucket&7=0 ->
    // elindex = (i & !7). Seed V1.uh[*] high so the unsigned weight add
    // saturates to 0xffff instead of wrapping.
    let interp = SmirInterpreter::new();
    let mut ctx = SmirContext::new_hexagon();
    if let ArchRegState::Hexagon(hex) = &mut ctx.arch_regs {
        for n in 0..32u8 {
            hex.set_v(n, [0u64; 16]);
        }
        // Set every halfword of V1 to 0xFF00 so +0xFF saturates at 0xFFFF.
        hex.set_v(1, [0xFF00_FF00_FF00_FF00u64; 16]);
    }
    ctx.write_arch_reg(ArchReg::Hexagon(HexagonReg::R(0)), 0x200);
    let mut memory = FlatMemory::new(0x1000);
    let mut input = [0u8; 128];
    for i in 0..64usize {
        input[2 * i] = 0x08; // bucket
        input[2 * i + 1] = 0xFF; // weight
    }
    memory.load(0x200, &input);

    let block = SmirBlock {
        id: BlockId(0),
        guest_pc: 0x1000,
        phis: vec![],
        ops: vec![SmirOp {
            id: OpId(0),
            guest_pc: 0x1000,
            kind: OpKind::VHist {
                input: Address::BaseOffset {
                    base: VReg::Arch(ArchReg::Hexagon(HexagonReg::R(0))),
                    offset: 0,
                    disp_size: DispSize::Auto,
                },
                aligned: true,
                mask_q: VReg::Arch(ArchReg::Hexagon(HexagonReg::Q(0))),
                use_q: false,
                imm_match: None,
                sat: true,
                kind: 2, // vwhist256
            },
            x86_hint: None,
        }],
        terminator: Terminator::Trap {
            kind: TrapKind::Halt,
        },
        extent: None,
        exec_count: 0,
    };
    interp.execute_block(&mut ctx, &mut memory, &block);

    if let ArchRegState::Hexagon(hex) = &ctx.arch_regs {
        let v1 = hex.get_v(1);
        let uh = |i: usize| -> u32 {
            let byte = i * 2;
            ((v1[byte / 8] >> ((byte % 8) * 8)) & 0xffff) as u32
        };
        // elindex = i & !7 for i in 0..64 -> the touched bins are
        // {0,8,16,...,56}; each is hit 8 times (i in [base, base+7]).
        // 0xFF00 + 0xFF would be 0xFFFF; further adds saturate at 0xFFFF.
        for base in (0..64).step_by(8) {
            assert_eq!(uh(base), 0xFFFF, "V1.uh[{base}] saturated");
        }
        // A bin that is never selected keeps its seed 0xFF00.
        assert_eq!(uh(1), 0xFF00);
    }
}
