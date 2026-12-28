use super::*;

#[test]
fn test_vsatdw_clamp() {
    // {V1.w[i] : V0.w[i]} 64-bit -> signed 32 clamp.
    // lane: hi=0x0000_0001, lo=0x0000_0000 => 0x1_0000_0000 -> clamp i32 -> MAX.
    // lane: hi=0xFFFF_FFFF, lo=0x0000_0000 => -0x1_0000_0000 -> clamp -> MIN.
    let mut ctx = SmirContext::new_hexagon();
    let mut memory = FlatMemory::new(0x1000);
    let interp = SmirInterpreter::new();
    // word 0 of each: lo=0, hi=1 (positive overflow); make all words identical.
    if let ArchRegState::Hexagon(hex) = &mut ctx.arch_regs {
        hex.set_v(0, [0u64; 16]); // src_lo low words = 0
        hex.set_v(1, [0x0000_0001_0000_0001u64; 16]); // src_hi = 1 per word
    }
    let mkv = |n| VReg::Arch(ArchReg::Hexagon(HexagonReg::V(n)));
    let block = SmirBlock {
        id: BlockId(0),
        guest_pc: 0x1000,
        phis: vec![],
        ops: vec![SmirOp {
            id: OpId(0),
            guest_pc: 0x1000,
            kind: OpKind::VSatDW {
                dst: mkv(2),
                src_lo: mkv(0),
                src_hi: mkv(1),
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
        // each word = i32::MAX = 0x7FFF_FFFF
        assert_eq!(hex.get_v(2), [0x7FFF_FFFF_7FFF_FFFFu64; 16]);
    } else {
        panic!("not hexagon");
    }
}
#[test]
fn test_vshiftacc() {
    // dst.h[i] += src.h[i] << 2, with dst seeded to 1 per halfword.
    let mut ctx = SmirContext::new_hexagon();
    let mut memory = FlatMemory::new(0x1000);
    let interp = SmirInterpreter::new();
    if let ArchRegState::Hexagon(hex) = &mut ctx.arch_regs {
        hex.set_v(0, [0x0003_0003_0003_0003u64; 16]); // src = 3
        hex.set_v(1, [0x0001_0001_0001_0001u64; 16]); // dst seed = 1
    }
    ctx.write_arch_reg(ArchReg::Hexagon(HexagonReg::R(0)), 2); // shift amount = 2
    let mkv = |n| VReg::Arch(ArchReg::Hexagon(HexagonReg::V(n)));
    let block = SmirBlock {
        id: BlockId(0),
        guest_pc: 0x1000,
        phis: vec![],
        ops: vec![SmirOp {
            id: OpId(0),
            guest_pc: 0x1000,
            kind: OpKind::VShiftAcc {
                dst: mkv(1),
                src: mkv(0),
                amount: SrcOperand::Reg(VReg::Arch(ArchReg::Hexagon(HexagonReg::R(0)))),
                shift: ShiftOp::Lsl,
                elem: VecElementType::I16,
                lanes: 64,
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
    // 1 + (3<<2) = 13 = 0x000D per halfword.
    match &ctx.arch_regs {
        ArchRegState::Hexagon(hex) => assert_eq!(hex.get_v(1), [0x000D_000D_000D_000Du64; 16]),
        _ => panic!("not hexagon"),
    }
}
#[test]
fn test_vpairpairreducemul() {
    // vmpabusv: lo.h[i] = uu0.ub[2i]*vv0.b[2i] + uu1.ub[2i]*vv1.b[2i].
    // uu0=2, uu1=3, vv0=4, vv1=1 -> 2*4 + 3*1 = 11 per halfword.
    let mut ctx = SmirContext::new_hexagon();
    let mut memory = FlatMemory::new(0x1000);
    let interp = SmirInterpreter::new();
    if let ArchRegState::Hexagon(hex) = &mut ctx.arch_regs {
        hex.set_v(0, [0x0202_0202_0202_0202u64; 16]);
        hex.set_v(1, [0x0303_0303_0303_0303u64; 16]);
        hex.set_v(2, [0x0404_0404_0404_0404u64; 16]);
        hex.set_v(3, [0x0101_0101_0101_0101u64; 16]);
    }
    let mkv = |n| VReg::Arch(ArchReg::Hexagon(HexagonReg::V(n)));
    let block = SmirBlock {
        id: BlockId(0),
        guest_pc: 0x1000,
        phis: vec![],
        ops: vec![SmirOp {
            id: OpId(0),
            guest_pc: 0x1000,
            kind: OpKind::VPairPairReduceMul {
                dst_lo: mkv(4),
                dst_hi: mkv(5),
                src_lo: mkv(0),
                src_hi: mkv(1),
                src2_lo: mkv(2),
                src2_hi: mkv(3),
                narrow_elem: VecElementType::I8,
                out_elem: VecElementType::I16,
                signed1: false,
                signed2: true,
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
        assert_eq!(hex.get_v(4), [0x000B_000B_000B_000Bu64; 16]); // 11
        assert_eq!(hex.get_v(5), [0x000B_000B_000B_000Bu64; 16]);
    }
}
#[test]
fn test_vpairreducemul() {
    // vmpabus: lo.h[i] = uu0.ub[2i]*Rt.sb[0] + uu1.ub[2i]*Rt.sb[1];
    //          hi.h[i] = uu0.ub[2i+1]*Rt.sb[2] + uu1.ub[2i+1]*Rt.sb[3].
    // uu0=2, uu1=3, Rt bytes all 1 -> lo=hi= 2*1+3*1 = 5 per halfword.
    let mut ctx = SmirContext::new_hexagon();
    let mut memory = FlatMemory::new(0x1000);
    let interp = SmirInterpreter::new();
    if let ArchRegState::Hexagon(hex) = &mut ctx.arch_regs {
        hex.set_v(0, [0x0202_0202_0202_0202u64; 16]); // uu0 = src_lo
        hex.set_v(1, [0x0303_0303_0303_0303u64; 16]); // uu1 = src_hi
        hex.set_v(2, [0x0101_0101_0101_0101u64; 16]); // Rt broadcast (bytes all 1)
    }
    let mkv = |n| VReg::Arch(ArchReg::Hexagon(HexagonReg::V(n)));
    let block = SmirBlock {
        id: BlockId(0),
        guest_pc: 0x1000,
        phis: vec![],
        ops: vec![SmirOp {
            id: OpId(0),
            guest_pc: 0x1000,
            kind: OpKind::VPairReduceMul {
                dst_lo: mkv(3),
                dst_hi: mkv(4),
                src_lo: mkv(0),
                src_hi: mkv(1),
                src2: mkv(2),
                pair_elem: VecElementType::I8,
                rt_elem: VecElementType::I8,
                out_elem: VecElementType::I16,
                signed1: false,
                signed2: true,
                acc: false,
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
        assert_eq!(hex.get_v(3), [0x0005_0005_0005_0005u64; 16]); // lo = 5
        assert_eq!(hex.get_v(4), [0x0005_0005_0005_0005u64; 16]); // hi = 5
    }
}
#[test]
fn test_vslidereducemul() {
    let mkv = |n| VReg::Arch(ArchReg::Hexagon(HexagonReg::V(n)));
    let run = |v0: [u64; 16], v1: [u64; 16], rt: [u64; 16], op: OpKind| -> ([u64; 16], [u64; 16]) {
        let mut ctx = SmirContext::new_hexagon();
        let mut memory = FlatMemory::new(0x1000);
        let interp = SmirInterpreter::new();
        if let ArchRegState::Hexagon(hex) = &mut ctx.arch_regs {
            hex.set_v(0, v0);
            hex.set_v(1, v1);
            hex.set_v(2, rt); // I32-broadcast of Rt
        }
        let block = SmirBlock {
            id: BlockId(0),
            guest_pc: 0x1000,
            phis: vec![],
            ops: vec![SmirOp {
                id: OpId(0),
                guest_pc: 0x1000,
                kind: op,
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
            (hex.get_v(3), hex.get_v(4))
        } else {
            unreachable!()
        }
    };
    // mode 0 (vdmpyhb_dv): v0.h=2, v1.h=4, Rt bytes=1 (so all taps=1).
    //   o0 = v0.h[2i]*1 + v0.h[2i+1]*1 = 2+2 = 4
    //   o1 = v0.h[2i+1]*1 + v1.h[2i]*1 = 2+4 = 6
    let v0 = [0x0002_0002_0002_0002u64; 16];
    let v1 = [0x0004_0004_0004_0004u64; 16];
    let rt = [0x0101_0101_0101_0101u64; 16];
    let (lo, hi) = run(
        v0,
        v1,
        rt,
        OpKind::VSlideReduceMul {
            dst_lo: mkv(3),
            dst_hi: mkv(4),
            src_lo: mkv(0),
            src_hi: mkv(1),
            src2: mkv(2),
            src_elem: VecElementType::I16,
            rt_elem: VecElementType::I8,
            out_elem: VecElementType::I32,
            mode: 0,
            signed1: true,
            signed2: true,
            sat: false,
            set_ovf: false,
            acc: false,
        },
    );
    assert_eq!(lo, [0x0000_0004_0000_0004u64; 16]);
    assert_eq!(hi, [0x0000_0006_0000_0006u64; 16]);

    // mode 1 (vtmpyhb): adds a free addend tap.
    //   o0 = v0.h[2i]*1 + v0.h[2i+1]*1 + v1.h[2i]   = 2+2+4 = 8
    //   o1 = v0.h[2i+1]*1 + v1.h[2i]*1 + v1.h[2i+1] = 2+4+4 = 10
    let (lo, hi) = run(
        v0,
        v1,
        rt,
        OpKind::VSlideReduceMul {
            dst_lo: mkv(3),
            dst_hi: mkv(4),
            src_lo: mkv(0),
            src_hi: mkv(1),
            src2: mkv(2),
            src_elem: VecElementType::I16,
            rt_elem: VecElementType::I8,
            out_elem: VecElementType::I32,
            mode: 1,
            signed1: true,
            signed2: true,
            sat: false,
            set_ovf: false,
            acc: false,
        },
    );
    assert_eq!(lo, [0x0000_0008_0000_0008u64; 16]);
    assert_eq!(hi, [0x0000_000A_0000_000Au64; 16]);

    // mode 2 (vdmpyhisat): pair -> single, o[i] = v0.h[2i+1]*Rt.h0 + v1.h[2i]*Rt.h1.
    // Rt.h0 = Rt.h1 = 1 (rt bytes all 1 -> halfword = 0x0101 = 257). Use Rt=1 per half.
    let rt2 = [0x0001_0001_0001_0001u64; 16];
    let (lo, _hi) = run(
        v0,
        v1,
        rt2,
        OpKind::VSlideReduceMul {
            dst_lo: mkv(3),
            dst_hi: mkv(3),
            src_lo: mkv(0),
            src_hi: mkv(1),
            src2: mkv(2),
            src_elem: VecElementType::I16,
            rt_elem: VecElementType::I16,
            out_elem: VecElementType::I32,
            mode: 2,
            signed1: true,
            signed2: true,
            sat: true,
            set_ovf: true,
            acc: false,
        },
    );
    // o = v0.h[2i+1]*1 + v1.h[2i]*1 = 2 + 4 = 6.
    assert_eq!(lo, [0x0000_0006_0000_0006u64; 16]);
}
#[test]
fn test_vrotreducemulpair() {
    let mkv = |n| VReg::Arch(ArchReg::Hexagon(HexagonReg::V(n)));
    let run = |v0: [u64; 16], v1: [u64; 16], rt: [u64; 16], op: OpKind| -> ([u64; 16], [u64; 16]) {
        let mut ctx = SmirContext::new_hexagon();
        let mut memory = FlatMemory::new(0x1000);
        let interp = SmirInterpreter::new();
        if let ArchRegState::Hexagon(hex) = &mut ctx.arch_regs {
            hex.set_v(0, v0); // src_lo
            hex.set_v(1, v1); // src_hi
            hex.set_v(2, rt); // I32-broadcast of Rt
        }
        let block = SmirBlock {
            id: BlockId(0),
            guest_pc: 0x1000,
            phis: vec![],
            ops: vec![SmirOp {
                id: OpId(0),
                guest_pc: 0x1000,
                kind: op,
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
            (hex.get_v(3), hex.get_v(4))
        } else {
            unreachable!()
        }
    };
    // ---- mode 0, imm=0, product (vrmpyubi): all Vuu bytes=2, Rt bytes=1.
    //   o0 = sel.b[0]*1 + v0.b[1]*1 + v0.b[2]*1 + v0.b[3]*1 = 4*2 = 8
    //   o1 = v1.b[0]*1 + v1.b[1]*1 + sel.b[2]*1 + v0.b[3]*1 = 4*2 = 8
    let v0 = [0x0202_0202_0202_0202u64; 16];
    let v1 = [0x0303_0303_0303_0303u64; 16];
    let rt = [0x0101_0101_0101_0101u64; 16];
    let (lo, hi) = run(
        v0,
        v1,
        rt,
        OpKind::VRotReduceMulPair {
            dst_lo: mkv(3),
            dst_hi: mkv(4),
            src_lo: mkv(0),
            src_hi: mkv(1),
            src2: mkv(2),
            src_elem: VecElementType::I8,
            rt_elem: VecElementType::I8,
            out_elem: VecElementType::I32,
            imm: 0,
            mode: 0,
            signed1: false,
            signed2: false,
            acc: false,
            abs_diff: false,
        },
    );
    // o0: all taps from v0 (sel=v0 since imm=0): 2*1*4 = 8.
    assert_eq!(lo, [0x0000_0008u64 | (0x0000_0008u64 << 32); 16]);
    // o1: v1 taps (3) at bytes 0,1; sel(v0)=2 at byte2; v0=2 at byte3:
    //   3+3+2+2 = 10.
    assert_eq!(hi, [0x0000_000Au64 | (0x0000_000Au64 << 32); 16]);

    // ---- mode 0, imm=1 (vrmpyubi #1): sel = v1; Rt rotate by -1.
    //   o0 = sel.b[0]*rb0 + v0.b[1]*rb1 + v0.b[2]*rb2 + v0.b[3]*rb3
    //   with rb(n)=Rt[(n-1)&3]; all Rt bytes are 1 so rb=1 everywhere.
    //   o0 = v1*1 + v0*1 + v0*1 + v0*1 = 3+2+2+2 = 9
    //   o1 = v1.b[0]*rb2 + v1.b[1]*rb3 + sel.b[2]*rb0 + v0.b[3]*rb1
    //      = 3 + 3 + 3 + 2 = 11
    let (lo, hi) = run(
        v0,
        v1,
        rt,
        OpKind::VRotReduceMulPair {
            dst_lo: mkv(3),
            dst_hi: mkv(4),
            src_lo: mkv(0),
            src_hi: mkv(1),
            src2: mkv(2),
            src_elem: VecElementType::I8,
            rt_elem: VecElementType::I8,
            out_elem: VecElementType::I32,
            imm: 1,
            mode: 0,
            signed1: false,
            signed2: false,
            acc: false,
            abs_diff: false,
        },
    );
    assert_eq!(lo, [0x0000_0009u64 | (0x0000_0009u64 << 32); 16]);
    assert_eq!(hi, [0x0000_000Bu64 | (0x0000_000Bu64 << 32); 16]);

    // ---- mode 0, imm=0, abs_diff (vrsadubi): |Vuu.ub - Rt.ub|.
    //   o0 = |sel-1| + |v0-1| + |v0-1| + |v0-1| = 4*|2-1| = 4
    //   o1 = |v1-1|*2 + |sel-1| + |v0-1| = 2*2 + 1 + 1 = 6
    let (lo, hi) = run(
        v0,
        v1,
        rt,
        OpKind::VRotReduceMulPair {
            dst_lo: mkv(3),
            dst_hi: mkv(4),
            src_lo: mkv(0),
            src_hi: mkv(1),
            src2: mkv(2),
            src_elem: VecElementType::I8,
            rt_elem: VecElementType::I8,
            out_elem: VecElementType::I32,
            imm: 0,
            mode: 0,
            signed1: false,
            signed2: false,
            acc: false,
            abs_diff: true,
        },
    );
    assert_eq!(lo, [0x0000_0004u64 | (0x0000_0004u64 << 32); 16]);
    assert_eq!(hi, [0x0000_0006u64 | (0x0000_0006u64 << 32); 16]);

    // ---- mode 1, abs_diff (vdsaduh): unsigned halfwords.
    //   r0 = r1 = 1 (Rt.uh). v0.uh = 4, v1.uh = 6.
    //   o0 = |v0.uh[2i]-1| + |v0.uh[2i+1]-1| = 3 + 3 = 6
    //   o1 = |v0.uh[2i+1]-1| + |v1.uh[2i]-1| = 3 + 5 = 8
    let v0h = [0x0004_0004_0004_0004u64; 16];
    let v1h = [0x0006_0006_0006_0006u64; 16];
    let rth = [0x0001_0001_0001_0001u64; 16];
    let (lo, hi) = run(
        v0h,
        v1h,
        rth,
        OpKind::VRotReduceMulPair {
            dst_lo: mkv(3),
            dst_hi: mkv(4),
            src_lo: mkv(0),
            src_hi: mkv(1),
            src2: mkv(2),
            src_elem: VecElementType::I16,
            rt_elem: VecElementType::I16,
            out_elem: VecElementType::I32,
            imm: 0,
            mode: 1,
            signed1: false,
            signed2: false,
            acc: false,
            abs_diff: true,
        },
    );
    assert_eq!(lo, [0x0000_0006u64 | (0x0000_0006u64 << 32); 16]);
    assert_eq!(hi, [0x0000_0008u64 | (0x0000_0008u64 << 32); 16]);
}
#[test]
fn test_vmulsublane() {
    // vmpyiewuh-like: Vu.w[i] * Vv.uh[2i] (even halfword), low 32. V0 word=3, V1 even-half=5.
    // V1 word = 0x0007_0005 (uh[2i]=5 even, uh[2i+1]=7 odd) -> even pick 5 -> 3*5=15.
    let v0 = [0x0000_0003_0000_0003u64; 16];
    let v1 = [0x0007_0005_0007_0005u64; 16];
    let mkv = |n| VReg::Arch(ArchReg::Hexagon(HexagonReg::V(n)));
    let even = run_vec2(
        v0,
        v1,
        OpKind::VMulSubLane {
            dst: mkv(2),
            src1: mkv(0),
            src2: mkv(1),
            out_elem: VecElementType::I32,
            sub_elem: VecElementType::I16,
            odd: false,
            signed1: true,
            signed2: false,
            acc: false,
        },
    );
    assert_eq!(even, [0x0000_000F_0000_000Fu64; 16]); // 3*5 = 15
    // odd pick: 3 * 7 = 21 = 0x15.
    let odd = run_vec2(
        v0,
        v1,
        OpKind::VMulSubLane {
            dst: mkv(2),
            src1: mkv(0),
            src2: mkv(1),
            out_elem: VecElementType::I32,
            sub_elem: VecElementType::I16,
            odd: true,
            signed1: true,
            signed2: false,
            acc: false,
        },
    );
    assert_eq!(odd, [0x0000_0015_0000_0015u64; 16]); // 3*7 = 21
}
#[test]
fn test_vmulsublanefrac() {
    // vmpyewuh: (Vu.w * Vv.uh[even]) >> 16. Vu.w=0x00100000, Vv.uh[even]=4 -> *4=0x400000 >>16 = 0x40.
    let v0 = [0x0010_0000_0010_0000u64; 16];
    let v1 = [0x0007_0004_0007_0004u64; 16]; // even hw = 0x0004, odd = 0x0007
    let mkv = |n| VReg::Arch(ArchReg::Hexagon(HexagonReg::V(n)));
    let out = run_vec2(
        v0,
        v1,
        OpKind::VMulSubLaneFrac {
            dst: mkv(2),
            src1: mkv(0),
            src2: mkv(1),
            out_elem: VecElementType::I32,
            sub_elem: VecElementType::I16,
            odd: false,
            signed1: true,
            signed2: false,
            shl1: false,
            rnd: false,
            shift: 16,
            sat: false,
            acc: false,
            rnd2: false,
        },
    );
    assert_eq!(out, [0x0000_0040_0000_0040u64; 16]);
}
#[test]
fn test_vmulsublanesh() {
    // vmpyieoh: Vd.w[i] = (Vu.h[even=2i] * Vv.h[odd=2i+1]) << 16, low 32 bits.
    // V0 word = 0x0007_0003 (h[2i]=3, h[2i+1]=7) -> even half of Vu = 3.
    // V1 word = 0x0005_0009 (h[2i]=9, h[2i+1]=5) -> odd  half of Vv = 5.
    // 3 * 5 = 15; 15 << 16 = 0x000F_0000.
    let v0 = [0x0007_0003_0007_0003u64; 16];
    let v1 = [0x0005_0009_0005_0009u64; 16];
    let mkv = |n| VReg::Arch(ArchReg::Hexagon(HexagonReg::V(n)));
    let out = run_vec2(
        v0,
        v1,
        OpKind::VMulSubLaneSh {
            dst: mkv(2),
            src1: mkv(0),
            src2: mkv(1),
            out_elem: VecElementType::I32,
            sub_elem: VecElementType::I16,
            odd1: false,
            odd2: true,
            signed1: true,
            signed2: true,
            shl: 16,
        },
    );
    assert_eq!(out, [0x000F_0000_000F_0000u64; 16]);

    // Signed: Vu even half = -1 (0xFFFF), Vv odd half = 2 -> -2 << 16 = 0xFFFE_0000.
    let v0n = [0x0000_FFFF_0000_FFFFu64; 16];
    let v1n = [0x0002_0000_0002_0000u64; 16];
    let out2 = run_vec2(
        v0n,
        v1n,
        OpKind::VMulSubLaneSh {
            dst: mkv(2),
            src1: mkv(0),
            src2: mkv(1),
            out_elem: VecElementType::I32,
            sub_elem: VecElementType::I16,
            odd1: false,
            odd2: true,
            signed1: true,
            signed2: true,
            shl: 16,
        },
    );
    assert_eq!(out2, [0xFFFE_0000_FFFE_0000u64; 16]);
}
#[test]
fn test_vmulword64pair() {
    let mkv = |n| VReg::Arch(ArchReg::Hexagon(HexagonReg::V(n)));
    // Helper: write src1=V0, src2=V1, dst pair seed = V3/V4; run; return (V3,V4).
    let run = |v0: [u64; 16],
               v1: [u64; 16],
               seed_lo: [u64; 16],
               seed_hi: [u64; 16],
               op: OpKind|
     -> ([u64; 16], [u64; 16]) {
        let mut ctx = SmirContext::new_hexagon();
        let mut memory = FlatMemory::new(0x1000);
        let interp = SmirInterpreter::new();
        if let ArchRegState::Hexagon(hex) = &mut ctx.arch_regs {
            hex.set_v(0, v0);
            hex.set_v(1, v1);
            hex.set_v(3, seed_lo);
            hex.set_v(4, seed_hi);
        }
        let block = SmirBlock {
            id: BlockId(0),
            guest_pc: 0x1000,
            phis: vec![],
            ops: vec![SmirOp {
                id: OpId(0),
                guest_pc: 0x1000,
                kind: op,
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
            ArchRegState::Hexagon(hex) => (hex.get_v(3), hex.get_v(4)),
            _ => panic!("not hexagon"),
        }
    };
    // mode 0 (vmpyewuh_64): Vu.w = 0x0001_0000 (65536), Vv.uh0 = 4.
    //   prod = 65536 * 4 = 262144 = 0x4_0000. hi = prod>>16 = 4; lo = (prod<<16) = 0x0000_0000 (truncated u32).
    let v0 = [0x0001_0000_0001_0000u64; 16];
    let v1 = [0x0000_0004_0000_0004u64; 16]; // uh0 (low half) = 4
    let z = [0u64; 16];
    let (lo, hi) = run(
        v0,
        v1,
        z,
        z,
        OpKind::VMulWord64Pair {
            dst_lo: mkv(3),
            dst_hi: mkv(4),
            src1: mkv(0),
            src2: mkv(1),
            mode: 0,
        },
    );
    assert_eq!(hi, [0x0000_0004_0000_0004u64; 16]);
    assert_eq!(lo, [0x0000_0000_0000_0000u64; 16]);

    // mode 1 (vmpyowh_64_acc): Vu.w = 2, Vv.h1 = 3 (high half), seed_hi.w = 5, seed_lo.w = 0xAAAA_BBBB.
    //   prod = 2*3 + 5 = 11 = 0xB. hi = 0xB>>16 = 0. lo = (0xB & 0xffff)<<16 | (0xAAAA_BBBB>>16 & 0xffff)
    //        = 0x000B_0000 | 0x0000_AAAA = 0x000B_AAAA.
    let v0b = [0x0000_0002_0000_0002u64; 16];
    let v1b = [0x0003_0000_0003_0000u64; 16]; // h1 (high half) = 3
    let slo = [0xAAAA_BBBB_AAAA_BBBBu64; 16];
    let shi = [0x0000_0005_0000_0005u64; 16];
    let (lo1, hi1) = run(
        v0b,
        v1b,
        slo,
        shi,
        OpKind::VMulWord64Pair {
            dst_lo: mkv(3),
            dst_hi: mkv(4),
            src1: mkv(0),
            src2: mkv(1),
            mode: 1,
        },
    );
    assert_eq!(hi1, [0x0000_0000_0000_0000u64; 16]);
    assert_eq!(lo1, [0x000B_AAAA_000B_AAAAu64; 16]);
}
#[test]
fn test_vmulevenwiden() {
    // vmpyuhe: out.uw[i] = Vu.uh[2i] * Vv.uh[2i]. V0 even halfwords = 3, V1 even = 5 -> 15.
    // V0 word = 0x0007_0003 (uh[2i]=3, uh[2i+1]=7); V1 word = 0x0009_0005 (uh[2i]=5).
    let v0 = [0x0007_0003_0007_0003u64; 16];
    let v1 = [0x0009_0005_0009_0005u64; 16];
    let mkv = |n| VReg::Arch(ArchReg::Hexagon(HexagonReg::V(n)));
    let out = run_vec2(
        v0,
        v1,
        OpKind::VMulEvenWiden {
            dst: mkv(2),
            src1: mkv(0),
            src2: mkv(1),
            src_elem: VecElementType::I16,
            signed1: false,
            signed2: false,
            acc: false,
        },
    );
    // each word = even_uh(3) * even_uh(5) = 15 = 0x0000000F.
    assert_eq!(out, [0x0000_000F_0000_000Fu64; 16]);
}
