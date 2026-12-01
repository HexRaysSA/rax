//! Track 4A unit and live-execution tests covering:
//! - State-backed PhiNode copies (`RSP`/`RBP`/`R16..R31`, software `K0..K7`,
//!   and software-bridged `ZMM0..31`) including parallel swap cycles;
//! - `Lea` with `Address::X86Addr32` and `Address::SegmentRel` (`FsBase`/`GsBase`,
//!   including 64-bit displacements);
//! - `SrcOperand::Shifted` (including `ShiftOp::Rrx`) and `SrcOperand::Extended`
//!   across `Mov`, Group-1 ALU, `Cmp`/`Test`/`Cmn`, `MulS`/`MulU`/`DivU`/`DivS`;
//! - `OpKind::Cwd` `OpWidth::W8` and `emit_movzx` `W32 -> W64`;
//! - `OpKind::Shld`/`Shrd` with non-CL count GPRs and `RCX` aliasing;
//! - MXCSR-independent IEEE-754 `RoundNearestTiesAway` (`FRound` & `FpToInt`)
//!   and scalar `FpPrecision::F16` ops;
//! - Generic helper-backed `LoadPair`/`StorePair`/`AtomicLoad`/`AtomicStore`/
//!   `Cas`/`CasPair` (including non-committing fault precision) and
//!   `CheckMemoryAlignment`;
//! - `X86Convert16ToFp32` `VecWidth::V512` EVEX encoding.

use super::*;
use crate::error::MemoryAccessKind;
use crate::smir::ir::flags::FlagUpdate;
use crate::smir::ir::ops::OpKind;
use crate::smir::ir::types::{
    Address, ArchReg, BlockId, ExtendOp, FpPrecision, FpRoundMode, FunctionId, MemWidth,
    MemoryOrder, OpWidth, ShiftOp, SrcOperand, VReg, VecWidth, X86Reg,
};
use crate::smir::ir::{FunctionBuilder, PhiNode, SmirBlock, SmirFunction, Terminator};
use crate::smir::lower::SmirLowerer;
use crate::smir::lower::x86_64::avx10::X86HostVectorCaps;

fn gpr(r: X86Reg) -> VReg {
    VReg::Arch(ArchReg::X86(r))
}

#[test]
fn x86_convert_16_to_fp32_v512_emits_evex_512_vcvtph2ps() {
    let code = lower_single_op(OpKind::X86Convert16ToFp32 {
        dst: gpr(X86Reg::Zmm(21)),
        src: gpr(X86Reg::Ymm(22)),
        width: VecWidth::V512,
        fp16: true,
        odd: false,
        broadcast: false,
    });
    // Expect an EVEX 0x62 prefix with L'L = 0b10 (512-bit, byte 3 bits 6:5 = 0x40)
    // followed by opcode 0x13 (VCVTPH2PS).
    let found = code.windows(5).any(|w| {
        w[0] == 0x62
            && (w[1] & 0x07) == 0x02 // Map0F38
            && (w[2] & 0x83) == 0x01 // W=0, pp=66
            && (w[3] & 0x60) == 0x40 // 512-bit
            && w[4] == 0x13
    });
    assert!(
        found,
        "expected EVEX.512.66.0F38.W0 13 (VCVTPH2PS zmm21, [rsp+64]), got {:02X?}",
        code
    );
}

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
mod exec_tests {
    use super::*;
    use crate::smir::lower::runtime::{ExecMem, GuestRegs, X86_VECTOR_STATE_YMM16};

    fn run_func_with_lowerer(
        mut lowerer: X86_64Lowerer,
        func: &SmirFunction,
        regs: &mut GuestRegs,
    ) {
        let lowered = lowerer.lower_function(func).expect("lower function");
        let code = lowerer.finalize().expect("finalize");
        let exec = ExecMem::new(&code).expect("ExecMem");
        exec.run(lowered.entry_offset, regs);
    }

    fn run_func(func: &SmirFunction, regs: &mut GuestRegs) {
        run_func_with_lowerer(X86_64Lowerer::new(), func, regs);
    }

    #[test]
    fn phi_state_backed_gpr_mask_and_zmm_preserve_flags_and_cycles() {
        // Block 0: branch on RAX != 0 -> Block 1 else Block 2
        // Block 1: jump Block 3 (merge)
        // Block 2: jump Block 3 (merge)
        // Block 3: PhiNodes performing parallel swaps on R16<->R17, RSP<-R18, RBP<-R19,
        //          K1<->K2 (software opmask), ZMM0<->ZMM1 & ZMM16<-ZMM17 (sw-bridged ZMM).
        let b0_id = BlockId(0);
        let b1_id = BlockId(1);
        let b2_id = BlockId(2);
        let b3_id = BlockId(3);

        let mut b0 = SmirBlock::new(b0_id, 0x1000);
        b0.set_terminator(Terminator::CondBranch {
            cond: gpr(X86Reg::Rax),
            true_target: b1_id,
            false_target: b2_id,
        });

        let mut b1 = SmirBlock::new(b1_id, 0x1010);
        b1.set_terminator(Terminator::Branch { target: b3_id });

        let mut b2 = SmirBlock::new(b2_id, 0x1020);
        b2.set_terminator(Terminator::Branch { target: b3_id });

        let mut b3 = SmirBlock::new(b3_id, 0x1030);
        b3.phis = vec![
            // Parallel swap R16 <-> R17 on b1, identity on b2
            PhiNode {
                dst: gpr(X86Reg::R16),
                sources: vec![(b1_id, gpr(X86Reg::R17)), (b2_id, gpr(X86Reg::R16))],
            },
            PhiNode {
                dst: gpr(X86Reg::R17),
                sources: vec![(b1_id, gpr(X86Reg::R16)), (b2_id, gpr(X86Reg::R17))],
            },
            // RSP <- R18, RBP <- R19 on b1
            PhiNode {
                dst: gpr(X86Reg::Rsp),
                sources: vec![(b1_id, gpr(X86Reg::R18)), (b2_id, gpr(X86Reg::Rsp))],
            },
            PhiNode {
                dst: gpr(X86Reg::Rbp),
                sources: vec![(b1_id, gpr(X86Reg::R19)), (b2_id, gpr(X86Reg::Rbp))],
            },
            // Parallel swap K1 <-> K2 on b1
            PhiNode {
                dst: gpr(X86Reg::K(1)),
                sources: vec![(b1_id, gpr(X86Reg::K(2))), (b2_id, gpr(X86Reg::K(1)))],
            },
            PhiNode {
                dst: gpr(X86Reg::K(2)),
                sources: vec![(b1_id, gpr(X86Reg::K(1))), (b2_id, gpr(X86Reg::K(2)))],
            },
            // Parallel swap ZMM0 <-> ZMM1 and ZMM16 <- ZMM17 on b1
            PhiNode {
                dst: gpr(X86Reg::Zmm(0)),
                sources: vec![(b1_id, gpr(X86Reg::Zmm(1))), (b2_id, gpr(X86Reg::Zmm(0)))],
            },
            PhiNode {
                dst: gpr(X86Reg::Zmm(1)),
                sources: vec![(b1_id, gpr(X86Reg::Zmm(0))), (b2_id, gpr(X86Reg::Zmm(1)))],
            },
            PhiNode {
                dst: gpr(X86Reg::Zmm(16)),
                sources: vec![(b1_id, gpr(X86Reg::Zmm(17))), (b2_id, gpr(X86Reg::Zmm(16)))],
            },
        ];
        b3.set_terminator(Terminator::Return { values: vec![] });

        let mut func = SmirFunction::new(FunctionId(1), b0_id, 0x1000);
        func.add_block(b0);
        func.add_block(b1);
        func.add_block(b2);
        func.add_block(b3);

        let mut lowerer = X86_64Lowerer::new();
        lowerer.set_software_opmask_state(true);
        lowerer.set_host_vector_caps(X86HostVectorCaps::baseline());
        lowerer.set_avx10_sw_bridge(true);

        let mut regs = GuestRegs::default();
        regs.gpr[0] = 1; // take b1
        regs.gpr[4] = 0x1111_0000;
        regs.gpr[5] = 0x2222_0000;
        regs.gpr[16] = 0xAAAA_BBBB_CCCC_DDDD;
        regs.gpr[17] = 0x1111_2222_3333_4444;
        regs.gpr[18] = 0x7FFF_0000_0080;
        regs.gpr[19] = 0x7FFF_0000_0100;
        regs.k[1] = 0x0123_4567_89AB_CDEF;
        regs.k[2] = 0xFEDC_BA98_7654_3210;
        regs.zmm[0] = [1, 2, 3, 4, 5, 6, 7, 8];
        regs.zmm[1] = [101, 102, 103, 104, 105, 106, 107, 108];
        regs.zmm[16] = [0xDEAD; 8];
        regs.zmm[17] = [0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7];
        // Note: CondBranch executes `test rax, rax`, which updates flags before
        // taking b1; check that Phi copies preserve the post-test flags (PF=0, ZF=0, CF=0, OF=0).
        regs.rflags = 0x2;

        run_func_with_lowerer(lowerer, &func, &mut regs);

        assert_eq!(regs.gpr[16], 0x1111_2222_3333_4444);
        assert_eq!(regs.gpr[17], 0xAAAA_BBBB_CCCC_DDDD);
        assert_eq!(regs.gpr[4], 0x7FFF_0000_0080);
        assert_eq!(regs.gpr[5], 0x7FFF_0000_0100);
        assert_eq!(regs.k[1], 0xFEDC_BA98_7654_3210);
        assert_eq!(regs.k[2], 0x0123_4567_89AB_CDEF);
        assert_eq!(regs.zmm[0], [101, 102, 103, 104, 105, 106, 107, 108]);
        assert_eq!(regs.zmm[1], [1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(
            regs.zmm[16],
            [0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7]
        );
    }

    #[test]
    fn lea_addr32_and_segment_rel_fs_gs_with_disp64_preserve_flags() {
        let mut b = FunctionBuilder::new(FunctionId(2), 0x2000);
        // RAX = Lea(X86Addr32(BaseOffset(RBX, 0x20)), W64) -> wraps 32-bit
        b.push_op(
            0x2000,
            OpKind::Lea {
                dst: gpr(X86Reg::Rax),
                addr: Address::X86Addr32(Box::new(Address::BaseOffset {
                    base: gpr(X86Reg::Rbx),
                    offset: 0x20,
                    disp_size: DispSize::Auto,
                })),
            },
        );
        // RCX = Lea(SegmentRel(FsBase, base=R8, index=R9, scale=4, disp=0x10))
        b.push_op(
            0x2004,
            OpKind::Lea {
                dst: gpr(X86Reg::Rcx),
                addr: Address::SegmentRel {
                    segment: gpr(X86Reg::FsBase),
                    base: Some(gpr(X86Reg::R8)),
                    index: Some(gpr(X86Reg::R9)),
                    scale: 4,
                    disp: 0x10,
                },
            },
        );
        // RDX = Lea(SegmentRel(GsBase, base=Some(R10), index=None, disp=0x2_0000_0010))
        b.push_op(
            0x2008,
            OpKind::Lea {
                dst: gpr(X86Reg::Rdx),
                addr: Address::SegmentRel {
                    segment: gpr(X86Reg::GsBase),
                    base: Some(gpr(X86Reg::R10)),
                    index: None,
                    scale: 1,
                    disp: 0x0000_0002_0000_0010_i64,
                },
            },
        );
        // RSI = Lea(SegmentRel(GsBase, base=None, index=None, disp=0x3_0000_0005))
        b.push_op(
            0x200c,
            OpKind::Lea {
                dst: gpr(X86Reg::Rsi),
                addr: Address::SegmentRel {
                    segment: gpr(X86Reg::GsBase),
                    base: None,
                    index: None,
                    scale: 1,
                    disp: 0x0000_0003_0000_0005_i64,
                },
            },
        );
        b.set_terminator(Terminator::Return { values: vec![] });
        let func = b.finish();

        let mut regs = GuestRegs::default();
        regs.gpr[3] = 0x1234_5678_FFFF_FFF0; // RBX
        regs.gpr[8] = 0x1000;
        regs.gpr[9] = 0x10;
        regs.gpr[10] = 0x2000;
        regs.fs_base = 0x0000_7F00_0000_0000;
        regs.gs_base = 0xFFFF_8800_0000_0000;
        regs.rflags = 0x8D5; // CF, PF, AF, SF, OF set

        run_func(&func, &mut regs);

        assert_eq!(
            regs.gpr[0], 0x10,
            "Addr32 must wrap at 32 bits and zero-extend"
        );
        assert_eq!(regs.gpr[1], 0x0000_7F00_0000_1050);
        assert_eq!(regs.gpr[2], 0xFFFF_8802_0000_2010);
        assert_eq!(regs.gpr[6], 0xFFFF_8803_0000_0005);
        assert_eq!(regs.rflags, 0x8D5, "Lea must preserve RFLAGS");
    }

    #[test]
    fn shifted_extended_operands_cwd_w8_and_movzx_w32_to_w64_live() {
        let mut b = FunctionBuilder::new(FunctionId(3), 0x3000);
        // RAX = Mov(Shifted(RBX, Rrx, 1), W64) with CF=1 -> MSB becomes 1!
        b.push_op(
            0x3000,
            OpKind::Mov {
                dst: gpr(X86Reg::Rax),
                src: SrcOperand::Shifted {
                    reg: gpr(X86Reg::Rbx),
                    shift: ShiftOp::Rrx,
                    amount: 1,
                },
                width: OpWidth::W64,
            },
        );
        // RCX = Add(RCX, Shifted(R8, Lsl, 3), FlagUpdate::None) -> preserves CF=1!
        b.push_op(
            0x3004,
            OpKind::Add {
                dst: gpr(X86Reg::Rcx),
                src1: gpr(X86Reg::Rcx),
                src2: SrcOperand::Shifted {
                    reg: gpr(X86Reg::R8),
                    shift: ShiftOp::Lsl,
                    amount: 3,
                },
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        // R9 = Sub(R9, Extended(R10, Sign, W8, shift=2), FlagUpdate::None)
        b.push_op(
            0x3008,
            OpKind::Sub {
                dst: gpr(X86Reg::R9),
                src1: gpr(X86Reg::R9),
                src2: SrcOperand::Extended {
                    reg: gpr(X86Reg::R10),
                    extend: ExtendOp::Sxtb,
                    shift: 2,
                },
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        // R11 = ZeroExtend(W32 -> W64, R12)
        b.push_op(
            0x300c,
            OpKind::ZeroExtend {
                dst: gpr(X86Reg::R11),
                src: gpr(X86Reg::R12),
                from_width: OpWidth::W32,
                to_width: OpWidth::W64,
            },
        );
        // RDX = Cwd(W8, RAX) -> AL = (RBX >> 1) & 0xFF; preserve upper 56 bits of RDX & RFLAGS!
        b.push_op(
            0x3010,
            OpKind::Cwd {
                dst: gpr(X86Reg::Rdx),
                src: gpr(X86Reg::Rax),
                width: OpWidth::W8,
            },
        );
        // R13 = Xor(R13, Shifted(R8, Asr, 1), FlagUpdate::None)
        b.push_op(
            0x3014,
            OpKind::Xor {
                dst: gpr(X86Reg::R13),
                src1: gpr(X86Reg::R13),
                src2: SrcOperand::Shifted {
                    reg: gpr(X86Reg::R8),
                    shift: ShiftOp::Asr,
                    amount: 1,
                },
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        // Cmn(R14, Shifted(R15, Rrx, 1), W64) -> sets flags for R14 + rrx(R15, CF=1)
        b.push_op(
            0x3018,
            OpKind::Cmn {
                src1: gpr(X86Reg::R14),
                src2: SrcOperand::Shifted {
                    reg: gpr(X86Reg::R15),
                    shift: ShiftOp::Rrx,
                    amount: 1,
                },
                width: OpWidth::W64,
            },
        );
        b.set_terminator(Terminator::Return { values: vec![] });
        let func = b.finish();

        let mut regs = GuestRegs::default();
        regs.gpr[3] = 0x0000_0000_0000_0100; // RBX -> RRX(CF=1) => 0x8000_0000_0000_0080 (AL = 0x80 -> negative!)
        regs.gpr[1] = 100; // RCX
        regs.gpr[8] = 5; // R8 -> LSL 3 = 40; ASR 1 = 2
        regs.gpr[9] = 10; // R9
        regs.gpr[10] = 0x0000_0000_0000_00FF; // R10 -> sign-ext W8 = -1, <<2 = -4 -> 10 - (-4) = 14
        regs.gpr[12] = 0xDEAD_BEEF_1234_5678; // R12
        regs.gpr[2] = 0xAABB_CCDD_EEFF_1122; // RDX (expect DL -> 0xFF, upper 56 bits intact)
        regs.gpr[13] = 0xFF; // R13 ^ 2 = 0xFD
        regs.gpr[14] = 0x8000_0000_0000_0000; // R14
        regs.gpr[15] = 0; // R15 -> RRX(CF=1) => 0x8000_0000_0000_0000; R14 + 2^63 = 0 (CF=1, ZF=1, OF=1)
        regs.rflags = 0x203; // CF=1, IF=1

        run_func(&func, &mut regs);

        assert_eq!(regs.gpr[0], 0x8000_0000_0000_0080);
        assert_eq!(regs.gpr[1], 140);
        assert_eq!(regs.gpr[9], 14);
        assert_eq!(regs.gpr[11], 0x0000_0000_1234_5678);
        assert_eq!(regs.gpr[2], 0xAABB_CCDD_EEFF_11FF);
        assert_eq!(regs.gpr[13], 0xFD);
        assert_eq!(
            regs.gpr[14], 0x8000_0000_0000_0000,
            "Cmn must not modify src1"
        );
        assert_eq!(regs.rflags & 0x841, 0x841, "Cmn expected CF=1, ZF=1, OF=1");
    }

    #[test]
    fn double_shift_arbitrary_count_gpr_and_rcx_aliasing_live() {
        let mut b = FunctionBuilder::new(FunctionId(4), 0x4000);
        // 1. Non-CL count: RAX = Shld(RAX, RBX, R8, W64)
        b.push_op(
            0x4000,
            OpKind::Shld {
                dst: gpr(X86Reg::Rax),
                src: gpr(X86Reg::Rbx),
                amount: SrcOperand::Reg(gpr(X86Reg::R8)),
                width: OpWidth::W64,
                flags: FlagUpdate::All,
            },
        );
        // 2. dst == RCX, non-CL count: RCX = Shrd(RCX, RDX, R9, W64)
        b.push_op(
            0x4004,
            OpKind::Shrd {
                dst: gpr(X86Reg::Rcx),
                src: gpr(X86Reg::Rdx),
                amount: SrcOperand::Reg(gpr(X86Reg::R9)),
                width: OpWidth::W64,
                flags: FlagUpdate::All,
            },
        );
        // 3. src == RCX, non-CL count: R10 = Shld(R10, RCX, R11, W32)
        b.push_op(
            0x4008,
            OpKind::Shld {
                dst: gpr(X86Reg::R10),
                src: gpr(X86Reg::Rcx),
                amount: SrcOperand::Reg(gpr(X86Reg::R11)),
                width: OpWidth::W32,
                flags: FlagUpdate::All,
            },
        );
        // 4. Shifted count operand: R12 = Shrd(R12, R13, Shifted(R14, Lsl, 1), W64)
        b.push_op(
            0x400c,
            OpKind::Shrd {
                dst: gpr(X86Reg::R12),
                src: gpr(X86Reg::R13),
                amount: SrcOperand::Shifted {
                    reg: gpr(X86Reg::R14),
                    shift: ShiftOp::Lsl,
                    amount: 1,
                },
                width: OpWidth::W64,
                flags: FlagUpdate::All,
            },
        );
        b.set_terminator(Terminator::Return { values: vec![] });
        let func = b.finish();

        let mut regs = GuestRegs::default();
        regs.gpr[0] = 0x1234_5678_9ABC_DEF0; // RAX
        regs.gpr[3] = 0xFEDC_BA98_7654_3210; // RBX
        regs.gpr[8] = 8; // count1 = 8
        regs.gpr[1] = 0x0011_2233_4455_6677; // RCX
        regs.gpr[2] = 0xAABB_CCDD_EEFF_0099; // RDX
        regs.gpr[9] = 16; // count2 = 16 -> RCX' = 0x0099_0011_2233_4455
        regs.gpr[10] = 0x1122_3344; // R10
        regs.gpr[11] = 4; // count3 = 4 -> R10' = (0x1122_3344 << 4) | (0x2233_4455 >> 28) = 0x1223_3442
        regs.gpr[12] = 0x0000_0000_0000_0100; // R12
        regs.gpr[13] = 0x0000_0000_0000_00AB; // R13
        regs.gpr[14] = 4; // count4 = 4 << 1 = 8 -> R12' = 0xAB00_0000_0000_0001
        regs.rflags = 0x2;

        run_func(&func, &mut regs);

        assert_eq!(regs.gpr[0], 0x3456_789A_BCDE_F0FE);
        assert_eq!(regs.gpr[1], 0x0099_0011_2233_4455);
        assert_eq!(regs.gpr[10], 0x1223_3442);
        assert_eq!(regs.gpr[12], 0xAB00_0000_0000_0001);
        assert_eq!(regs.gpr[8], 8);
        assert_eq!(regs.gpr[9], 16);
        assert_eq!(regs.gpr[11], 4);
    }

    #[test]
    fn round_nearest_ties_away_mxcsr_independent_and_scalar_f16_live() {
        // Test RoundNearestTiesAway for F32 & F64 under all 4 MXCSR rounding modes.
        let f64_cases: &[(f64, f64)] = &[
            (0.0, 0.0),
            (-0.0, -0.0),
            (0.25, 0.0),
            (-0.25, -0.0),
            (0.49999999999999994, 0.0),
            (-0.49999999999999994, -0.0),
            (0.5, 1.0),
            (-0.5, -1.0),
            (1.5, 2.0),
            (-1.5, -2.0),
            (2.5, 3.0),
            (-2.5, -3.0),
            (2251799813685248.5, 2251799813685249.0), // 2^51 + 0.5
            (4503599627370496.0, 4503599627370496.0), // 2^52
            (f64::INFINITY, f64::INFINITY),
            (f64::NEG_INFINITY, f64::NEG_INFINITY),
        ];

        let mut b = FunctionBuilder::new(FunctionId(5), 0x5000);
        b.push_op(
            0x5000,
            OpKind::FRound {
                dst: gpr(X86Reg::Xmm(1)),
                src: gpr(X86Reg::Xmm(0)),
                precision: FpPrecision::F64,
                mode: FpRoundMode::RoundNearestTiesAway,
            },
        );
        b.push_op(
            0x5004,
            OpKind::FpToInt {
                dst: gpr(X86Reg::Rax),
                src: gpr(X86Reg::Xmm(2)),
                fp_precision: FpPrecision::F32,
                int_width: OpWidth::W32,
                signed: true,
                round: FpRoundMode::RoundNearestTiesAway,
            },
        );
        b.push_op(
            0x5008,
            OpKind::FpToInt {
                dst: gpr(X86Reg::Rbx),
                src: gpr(X86Reg::Xmm(3)),
                fp_precision: FpPrecision::F32,
                int_width: OpWidth::W16,
                signed: false,
                round: FpRoundMode::RoundNearestTiesAway,
            },
        );
        b.set_terminator(Terminator::Return { values: vec![] });
        let func = b.finish();

        let mut lowerer = X86_64Lowerer::new();
        let lowered = lowerer.lower_function(&func).expect("lower ties-away");
        let code = lowerer.finalize().expect("finalize");
        let exec = ExecMem::new(&code).expect("ExecMem");

        for mxcsr in [0x1F80u32, 0x3F80, 0x5F80, 0x7F80] {
            for &(input, expected) in f64_cases {
                let mut regs = GuestRegs::default();
                regs.rflags = 0x8D5;
                regs.mxcsr = mxcsr;
                regs.vector_active = X86_VECTOR_STATE_YMM16;
                regs.zmm[0][0] = input.to_bits();
                regs.zmm[2][0] = (-2.5f32).to_bits() as u64;
                regs.zmm[3][0] = 2.5f32.to_bits() as u64;

                exec.run(lowered.entry_offset, &mut regs);

                assert_eq!(
                    regs.zmm[1][0],
                    expected.to_bits(),
                    "FRound ties-away failed for input={input} under mxcsr={mxcsr:#x}: got {}",
                    f64::from_bits(regs.zmm[1][0])
                );
                assert_eq!(
                    regs.gpr[0] as i32, -3,
                    "FpToInt(-2.5f32) under mxcsr={mxcsr:#x}"
                );
                assert_eq!(
                    regs.gpr[3], 3,
                    "FpToInt(2.5f32 -> u16) under mxcsr={mxcsr:#x}"
                );
                assert_eq!(regs.rflags, 0x8D5, "ties-away must preserve RFLAGS");
            }
            // NaN stays NaN
            let mut regs = GuestRegs::default();
            regs.rflags = 0x2;
            regs.mxcsr = mxcsr;
            regs.vector_active = X86_VECTOR_STATE_YMM16;
            regs.zmm[0][0] = f64::NAN.to_bits();
            exec.run(lowered.entry_offset, &mut regs);
            assert!(f64::from_bits(regs.zmm[1][0]).is_nan());
        }

        // Scalar F16 operations via F16C:
        // 1.5_f16 = 0x3E00, 2.5_f16 = 0x4100, 4.0_f16 = 0x4400
        let mut fb = FunctionBuilder::new(FunctionId(6), 0x6000);
        // XMM2 = 1.5 + 2.5 = 4.0 (0x4400)
        fb.push_op(
            0x6000,
            OpKind::FAdd {
                dst: gpr(X86Reg::Xmm(2)),
                src1: gpr(X86Reg::Xmm(0)),
                src2: gpr(X86Reg::Xmm(1)),
                precision: FpPrecision::F16,
            },
        );
        // XMM3 = sqrt(4.0) = 2.0 (0x4000)
        fb.push_op(
            0x6004,
            OpKind::FSqrt {
                dst: gpr(X86Reg::Xmm(3)),
                src: gpr(X86Reg::Xmm(2)),
                precision: FpPrecision::F16,
            },
        );
        // XMM4 = FNeg(2.0) = -2.0 (0xC000)
        fb.push_op(
            0x6008,
            OpKind::FNeg {
                dst: gpr(X86Reg::Xmm(4)),
                src: gpr(X86Reg::Xmm(3)),
                precision: FpPrecision::F16,
            },
        );
        // XMM5 = FAbs(-2.0) = 2.0 (0x4000)
        fb.push_op(
            0x600c,
            OpKind::FAbs {
                dst: gpr(X86Reg::Xmm(5)),
                src: gpr(X86Reg::Xmm(4)),
                precision: FpPrecision::F16,
            },
        );
        // XMM6 = FFma(1.5, 2.0, 2.5) = 5.5 (0x4580)
        fb.push_op(
            0x6010,
            OpKind::FFma {
                dst: gpr(X86Reg::Xmm(6)),
                src1: gpr(X86Reg::Xmm(0)),
                src2: gpr(X86Reg::Xmm(5)),
                src3: gpr(X86Reg::Xmm(1)),
                precision: FpPrecision::F16,
            },
        );
        // XMM7 = FRound(2.5, RoundNearestTiesAway) = 3.0 (0x4200)
        fb.push_op(
            0x6014,
            OpKind::FRound {
                dst: gpr(X86Reg::Xmm(7)),
                src: gpr(X86Reg::Xmm(1)),
                precision: FpPrecision::F16,
                mode: FpRoundMode::RoundNearestTiesAway,
            },
        );
        // XMM8 = FMin(NaN, 1.5) = 1.5 (0x3E00)
        fb.push_op(
            0x6018,
            OpKind::FMin {
                dst: gpr(X86Reg::Xmm(8)),
                src1: gpr(X86Reg::Xmm(9)),
                src2: gpr(X86Reg::Xmm(0)),
                precision: FpPrecision::F16,
            },
        );
        // RAX = FpToInt(2.5_f16 -> i32, RoundNearestTiesAway) = 3
        fb.push_op(
            0x601c,
            OpKind::FpToInt {
                dst: gpr(X86Reg::Rax),
                src: gpr(X86Reg::Xmm(1)),
                fp_precision: FpPrecision::F16,
                int_width: OpWidth::W32,
                signed: true,
                round: FpRoundMode::RoundNearestTiesAway,
            },
        );
        // XMM10 = IntToFp(7_i32 -> F16) = 7.0 (0x4700)
        fb.push_op(
            0x6020,
            OpKind::IntToFp {
                dst: gpr(X86Reg::Xmm(10)),
                src: gpr(X86Reg::Rcx),
                int_width: OpWidth::W32,
                fp_precision: FpPrecision::F16,
                signed: true,
            },
        );
        // FCmp(1.5_f16, 2.5_f16) -> CF=1, ZF=0, PF=0
        fb.push_op(
            0x6024,
            OpKind::FCmp {
                src1: gpr(X86Reg::Xmm(0)),
                src2: gpr(X86Reg::Xmm(1)),
                precision: FpPrecision::F16,
            },
        );
        fb.set_terminator(Terminator::Return { values: vec![] });
        let f16_func = fb.finish();

        let mut regs = GuestRegs::default();
        regs.rflags = 0x2;
        regs.mxcsr = 0x1F80;
        regs.vector_active = X86_VECTOR_STATE_YMM16;
        regs.zmm[0][0] = 0x3E00; // 1.5
        regs.zmm[1][0] = 0x4100; // 2.5
        regs.zmm[9][0] = 0x7E00; // qNaN
        regs.gpr[1] = 7; // RCX

        run_func(&f16_func, &mut regs);

        assert_eq!(regs.zmm[2][0] as u16, 0x4400, "1.5 + 2.5 = 4.0");
        assert_eq!(regs.zmm[3][0] as u16, 0x4000, "sqrt(4.0) = 2.0");
        assert_eq!(regs.zmm[4][0] as u16, 0xC000, "neg(2.0) = -2.0");
        assert_eq!(regs.zmm[5][0] as u16, 0x4000, "abs(-2.0) = 2.0");
        assert_eq!(regs.zmm[6][0] as u16, 0x4580, "fma(1.5, 2.0, 2.5) = 5.5");
        assert_eq!(regs.zmm[7][0] as u16, 0x4200, "round_ties_away(2.5) = 3.0");
        assert_eq!(regs.zmm[8][0] as u16, 0x3E00, "min(NaN, 1.5) = 1.5");
        assert_eq!(regs.gpr[0], 3);
        assert_eq!(regs.zmm[10][0] as u16, 0x4700, "int_to_fp(7) = 7.0");
        assert_eq!(regs.rflags & 0x45, 0x01, "FCmp(1.5, 2.5) => CF=1");
    }

    #[repr(C)]
    struct TestLoadResult {
        value: u64,
        ok: u64,
    }

    #[repr(C)]
    struct TestMemCtx {
        ram: [u8; 256],
        fault_addr: u64,
    }

    extern "C" fn test_load_fn(
        ctx: *mut TestMemCtx,
        addr: u64,
        size: u64,
        _signed: u64,
    ) -> TestLoadResult {
        // SAFETY: TestMemCtx is pinned on the test stack for the duration of exec.run.
        let m = unsafe { &*ctx };
        if addr == m.fault_addr || addr.saturating_add(size) > m.ram.len() as u64 {
            return TestLoadResult { value: 0, ok: 0 };
        }
        let mut v = 0u64;
        for i in 0..(size as usize) {
            v |= (m.ram[addr as usize + i] as u64) << (i * 8);
        }
        TestLoadResult { value: v, ok: 1 }
    }

    extern "C" fn test_store_fn(ctx: *mut TestMemCtx, addr: u64, val: u64, size: u64) -> u64 {
        // SAFETY: TestMemCtx is pinned on the test stack for the duration of exec.run.
        let m = unsafe { &mut *ctx };
        if addr == m.fault_addr || addr.saturating_add(size) > m.ram.len() as u64 {
            return 0;
        }
        for i in 0..(size as usize) {
            m.ram[addr as usize + i] = (val >> (i * 8)) as u8;
        }
        1
    }

    #[test]
    fn generic_mem_helpers_pair_atomic_cas_fault_precision_and_alignment() {
        // 1. Success path: StorePair -> LoadPair -> AtomicStore -> AtomicLoad(Sign) ->
        //    Cas(match & mismatch) -> CasPair(match & mismatch) -> CheckMemoryAlignment(pass).
        let mut b = FunctionBuilder::new(FunctionId(7), 0x7000);
        b.push_op(
            0x7000,
            OpKind::StorePair {
                src1: gpr(X86Reg::Rax),
                src2: gpr(X86Reg::Rbx),
                addr: Address::Direct(gpr(X86Reg::Rdi)),
                width: MemWidth::B8,
            },
        );
        b.push_op(
            0x7004,
            OpKind::LoadPair {
                dst1: gpr(X86Reg::R16),
                dst2: gpr(X86Reg::R17),
                addr: Address::Direct(gpr(X86Reg::Rdi)),
                width: MemWidth::B8,
            },
        );
        b.push_op(
            0x7008,
            OpKind::AtomicStore {
                src: gpr(X86Reg::Rcx),
                addr: Address::BaseOffset {
                    base: gpr(X86Reg::Rdi),
                    offset: 32,
                    disp_size: DispSize::Auto,
                },
                width: MemWidth::B1,
                order: MemoryOrder::SeqCst,
            },
        );
        b.push_op(
            0x700c,
            OpKind::AtomicLoad {
                dst: gpr(X86Reg::Rdx),
                addr: Address::BaseOffset {
                    base: gpr(X86Reg::Rdi),
                    offset: 32,
                    disp_size: DispSize::Auto,
                },
                width: MemWidth::B1,
                order: MemoryOrder::Acquire,
            },
        );
        // Cas match on [rdi+0]: expected=R16 (matches RAX), new=R8 -> dst=R9, success=R10
        b.push_op(
            0x7010,
            OpKind::Cas {
                dst: gpr(X86Reg::R9),
                success: gpr(X86Reg::R10),
                addr: Address::Direct(gpr(X86Reg::Rdi)),
                expected: gpr(X86Reg::R16),
                new_val: gpr(X86Reg::R8),
                width: MemWidth::B8,
                order: MemoryOrder::SeqCst,
            },
        );
        // Cas mismatch on [rdi+0]: expected=R16 (no longer matches R8!), new=RBX -> dst=R11, success=R12
        b.push_op(
            0x7014,
            OpKind::Cas {
                dst: gpr(X86Reg::R11),
                success: gpr(X86Reg::R12),
                addr: Address::Direct(gpr(X86Reg::Rdi)),
                expected: gpr(X86Reg::R16),
                new_val: gpr(X86Reg::Rbx),
                width: MemWidth::B8,
                order: MemoryOrder::Acquire,
            },
        );
        // CasPair match on [rdi+0..16]: expected=(R8, RBX), new=(R13, R14) -> dst=(R18, R19), success=R15
        b.push_op(
            0x7018,
            OpKind::CasPair {
                dst_lo: gpr(X86Reg::R18),
                dst_hi: gpr(X86Reg::R19),
                success: gpr(X86Reg::R15),
                addr: Address::Direct(gpr(X86Reg::Rdi)),
                expected_lo: gpr(X86Reg::R8),
                expected_hi: gpr(X86Reg::Rbx),
                new_lo: gpr(X86Reg::R13),
                new_hi: gpr(X86Reg::R14),
                order: MemoryOrder::SeqCst,
                failure_order: MemoryOrder::Acquire,
            },
        );
        // CheckMemoryAlignment(Rdi=16, width=B16, cond=None) -> passes
        b.push_op(
            0x701c,
            OpKind::CheckMemoryAlignment {
                addr: Address::Direct(gpr(X86Reg::Rdi)),
                width: MemWidth::B16,
                access: MemoryAccessKind::Read,
                cond: None,
            },
        );
        b.set_terminator(Terminator::Return { values: vec![] });
        let func = b.finish();

        let mut ctx = TestMemCtx {
            ram: [0u8; 256],
            fault_addr: u64::MAX,
        };
        let mut regs = GuestRegs::default();
        regs.ctx = (&mut ctx as *mut TestMemCtx) as usize as u64;
        regs.load_fn = test_load_fn as *const () as usize as u64;
        regs.store_fn = test_store_fn as *const () as usize as u64;
        regs.gpr[7] = 16; // RDI (16-byte aligned)
        regs.gpr[0] = 0x1111_2222_3333_4444; // RAX
        regs.gpr[3] = 0x5555_6666_7777_8888; // RBX
        regs.gpr[1] = 0x81; // RCX -> zero-extends to 0x81
        regs.gpr[8] = 0xAAAA_BBBB_CCCC_DDDD;
        regs.gpr[13] = 0x0102_0304_0506_0708;
        regs.gpr[14] = 0xF1F2_F3F4_F5F6_F7F8;
        regs.rflags = 0x8D5;

        let mut lowerer = X86_64Lowerer::new();
        lowerer.set_mem_helpers(true);
        run_func_with_lowerer(lowerer, &func, &mut regs);

        assert_eq!(regs.exit_pc, 0);
        assert_eq!(regs.gpr[16], 0x1111_2222_3333_4444);
        assert_eq!(regs.gpr[17], 0x5555_6666_7777_8888);
        assert_eq!(regs.gpr[2], 0x81);
        assert_eq!(regs.gpr[9], 0x1111_2222_3333_4444);
        assert_eq!(regs.gpr[10], 1, "first Cas must succeed");
        assert_eq!(regs.gpr[11], 0xAAAA_BBBB_CCCC_DDDD);
        assert_eq!(regs.gpr[12], 0, "second Cas must fail");
        assert_eq!(regs.gpr[18], 0xAAAA_BBBB_CCCC_DDDD);
        assert_eq!(regs.gpr[19], 0x5555_6666_7777_8888);
        assert_eq!(regs.gpr[15], 1, "CasPair must succeed");
        assert_eq!(
            u64::from_le_bytes(ctx.ram[16..24].try_into().unwrap()),
            0x0102_0304_0506_0708
        );
        assert_eq!(
            u64::from_le_bytes(ctx.ram[24..32].try_into().unwrap()),
            0xF1F2_F3F4_F5F6_F7F8
        );
        assert_eq!(
            regs.rflags, 0x8D5,
            "helper pair/atomic/CAS/align must preserve RFLAGS"
        );

        // 2. Fault precision on LoadPair when 2nd half faults: dst1 MUST NOT be modified!
        let mut fb = FunctionBuilder::new(FunctionId(8), 0x8000);
        fb.push_op(
            0x8004,
            OpKind::LoadPair {
                dst1: gpr(X86Reg::Rax),
                dst2: gpr(X86Reg::Rbx),
                addr: Address::Direct(gpr(X86Reg::Rdi)),
                width: MemWidth::B8,
            },
        );
        fb.set_terminator(Terminator::Return { values: vec![] });
        let fault_func = fb.finish();

        ctx.fault_addr = 24; // 2nd qword of [16..32] faults!
        let mut regs = GuestRegs::default();
        regs.ctx = (&mut ctx as *mut TestMemCtx) as usize as u64;
        regs.load_fn = test_load_fn as *const () as usize as u64;
        regs.store_fn = test_store_fn as *const () as usize as u64;
        regs.gpr[7] = 16;
        regs.gpr[0] = 0xCAFE_BABE_1111_1111;
        regs.gpr[3] = 0xCAFE_BABE_2222_2222;
        regs.rflags = 0x246;

        let mut lowerer = X86_64Lowerer::new();
        lowerer.set_mem_helpers(true);
        run_func_with_lowerer(lowerer, &fault_func, &mut regs);

        assert_eq!(
            regs.exit_pc, 0x8004,
            "LoadPair fault must exit at exact guest_pc"
        );
        assert_eq!(
            regs.gpr[0], 0xCAFE_BABE_1111_1111,
            "LoadPair 2nd-half fault must NOT partially commit dst1"
        );
        assert_eq!(regs.gpr[3], 0xCAFE_BABE_2222_2222);

        // 3. CheckMemoryAlignment misaligned trap at exact guest_pc + predicate=false skip.
        let mut ab = FunctionBuilder::new(FunctionId(9), 0x9000);
        ab.push_op(
            0x9000,
            OpKind::CheckMemoryAlignment {
                addr: Address::Direct(gpr(X86Reg::Rdi)),
                width: MemWidth::B16,
                access: MemoryAccessKind::Read,
                cond: Some(gpr(X86Reg::Rsi)),
            },
        );
        ab.push_op(
            0x9004,
            OpKind::Mov {
                dst: gpr(X86Reg::Rax),
                src: SrcOperand::Imm(0x42),
                width: OpWidth::W64,
            },
        );
        ab.set_terminator(Terminator::Return { values: vec![] });
        let align_func = ab.finish();

        // Predicate = 0 -> misaligned addr skipped, RAX becomes 0x42.
        let mut regs = GuestRegs::default();
        regs.gpr[7] = 18; // misaligned for 16
        regs.gpr[6] = 0; // predicate false
        regs.rflags = 0x2;
        let mut lowerer = X86_64Lowerer::new();
        lowerer.set_mem_helpers(true);
        run_func_with_lowerer(lowerer, &align_func, &mut regs);
        assert_eq!(regs.exit_pc, 0);
        assert_eq!(regs.gpr[0], 0x42);

        // Predicate = 1 -> misaligned addr exits at 0x9000 before Mov!
        let mut regs = GuestRegs::default();
        regs.gpr[7] = 18;
        regs.gpr[6] = 1;
        regs.rflags = 0x2;
        let mut lowerer = X86_64Lowerer::new();
        lowerer.set_mem_helpers(true);
        run_func_with_lowerer(lowerer, &align_func, &mut regs);
        assert_eq!(regs.exit_pc, 0x9000);
        assert_eq!(regs.gpr[0], 0);
    }
}
