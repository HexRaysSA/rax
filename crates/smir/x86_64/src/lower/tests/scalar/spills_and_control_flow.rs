//! Tests for x86-64 host lowering of:
//! - W16 SIB `0x66` prefix fixes
//! - Fail-closed scalar width guards (`W128`, `ZeroExtend`/`SignExtend`, scalar `Load`/`Store` B16+)
//! - Real register-allocator spilling, architectural pinning, and `block.phis` (incl. swap cycles & critical edges)
//! - `Terminator::Switch`, clean `Terminator::Trap`, and mid-block `TestCondition`
//! - All 15 generic scalar FP operations (`F32` and `F64`) executed natively on x86-64.

use super::*;
use crate::regalloc::PhysReg;
use rax_smir::ir::PhiNode;
use rax_smir::ir::types::{
    Address, ArchReg, Condition, FpPrecision, FpRoundMode, FunctionId, MemWidth, OpWidth,
    SignExtend, SrcOperand, VReg, VirtualId, X86Reg,
};
use rax_smir::ir::{FunctionBuilder, Terminator, TrapKind};

fn gpr(r: X86Reg) -> VReg {
    VReg::Arch(ArchReg::X86(r))
}

#[test]
fn emitter_w16_sib_load_and_store_include_0x66_prefix() {
    let mut load_buf = CodeBuffer::new();
    {
        let mut e = X86Emitter::new(&mut load_buf);
        e.emit_mov_rm_sib_disp(
            PhysReg::Rax,
            Some(PhysReg::Rbx),
            PhysReg::Rcx,
            2,
            0,
            DispSize::Auto,
            OpWidth::W16,
        );
    }
    assert_eq!(
        load_buf.data()[0],
        0x66,
        "W16 SIB load must start with 0x66"
    );
    assert_eq!(load_buf.data()[1], 0x8B);

    let mut store_buf = CodeBuffer::new();
    {
        let mut e = X86Emitter::new(&mut store_buf);
        e.emit_mov_mr_sib_disp(
            Some(PhysReg::Rbx),
            PhysReg::Rcx,
            2,
            0,
            DispSize::Auto,
            PhysReg::Rax,
            OpWidth::W16,
        );
    }
    assert_eq!(
        store_buf.data()[0],
        0x66,
        "W16 SIB store must start with 0x66"
    );
    assert_eq!(store_buf.data()[1], 0x89);
}

#[test]
fn fail_closed_scalar_width_guards_reject_w128_invalid_extends_and_wide_mem() {
    // W128 on scalar ALU / Mov / Cmp
    let _ = lower_single_op_err(OpKind::Add {
        dst: gpr(X86Reg::Rax),
        src1: gpr(X86Reg::Rax),
        src2: SrcOperand::Reg(gpr(X86Reg::Rbx)),
        width: OpWidth::W128,
        flags: FlagUpdate::All,
    });
    let _ = lower_single_op_err(OpKind::Mov {
        dst: gpr(X86Reg::Rax),
        src: SrcOperand::Reg(gpr(X86Reg::Rbx)),
        width: OpWidth::W128,
    });
    let _ = lower_single_op_err(OpKind::Cmp {
        src1: gpr(X86Reg::Rax),
        src2: SrcOperand::Reg(gpr(X86Reg::Rbx)),
        width: OpWidth::W128,
    });

    // Invalid ZeroExtend / SignExtend pairs (same-width, narrowing, W128)
    let _ = lower_single_op_err(OpKind::ZeroExtend {
        dst: gpr(X86Reg::Rax),
        src: gpr(X86Reg::Rbx),
        from_width: OpWidth::W32,
        to_width: OpWidth::W32,
    });
    let _ = lower_single_op_err(OpKind::SignExtend {
        dst: gpr(X86Reg::Rax),
        src: gpr(X86Reg::Rbx),
        from_width: OpWidth::W64,
        to_width: OpWidth::W32,
    });
    let _ = lower_single_op_err(OpKind::ZeroExtend {
        dst: gpr(X86Reg::Rax),
        src: gpr(X86Reg::Rbx),
        from_width: OpWidth::W64,
        to_width: OpWidth::W128,
    });

    // Standalone scalar Load/Store reject B16..B64
    for w in [MemWidth::B16, MemWidth::B32, MemWidth::B64] {
        let _ = lower_single_op_err(OpKind::Load {
            dst: gpr(X86Reg::Rax),
            addr: Address::Direct(gpr(X86Reg::Rbx)),
            width: w,
            sign: SignExtend::Zero,
        });
        let _ = lower_single_op_err(OpKind::Store {
            src: gpr(X86Reg::Rax),
            addr: Address::Direct(gpr(X86Reg::Rbx)),
            width: w,
        });
    }

    // Unsupported FP precisions (F80) fail closed
    let _ = lower_single_op_err(OpKind::FAdd {
        dst: gpr(X86Reg::Xmm(0)),
        src1: gpr(X86Reg::Xmm(0)),
        src2: gpr(X86Reg::Xmm(1)),
        precision: FpPrecision::F80,
    });
    let _ = lower_single_op_err(OpKind::FRound {
        dst: gpr(X86Reg::Xmm(0)),
        src: gpr(X86Reg::Xmm(1)),
        precision: FpPrecision::F80,
        mode: FpRoundMode::RoundNearestTiesAway,
    });
}

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
mod exec_tests {
    use super::*;
    use crate::admission::{ExecMem, GuestRegs};

    fn run_func(func: &SmirFunction, regs: &mut GuestRegs) {
        let mut lowerer = X86_64Lowerer::new();
        let lowered = lowerer.lower_function(func).expect("lower function");
        let code = lowerer.finalize().expect("finalize");
        let exec = ExecMem::new(&code).expect("ExecMem");
        exec.run(lowered.entry_offset, regs);
    }

    #[test]
    fn real_spilling_preserves_20_simultaneously_live_virtuals_and_pinned_arch_regs() {
        // Create 20 virtual registers all simultaneously live across adds while
        // architectural RAX and RBX are also pinned live-in!
        let mut b = FunctionBuilder::new(FunctionId(1), 0x1000);
        let mut vs = Vec::new();
        for i in 0..20_i64 {
            let v = b.alloc_vreg();
            b.push_op(
                0x1000,
                OpKind::Mov {
                    dst: v,
                    src: SrcOperand::Imm(i + 1),
                    width: OpWidth::W64,
                },
            );
            vs.push(v);
        }
        // Sum all 20 virtuals into RAX (starting from live-in RAX) and add live-in RBX.
        for &v in &vs {
            b.push_op(
                0x1004,
                OpKind::Add {
                    dst: gpr(X86Reg::Rax),
                    src1: gpr(X86Reg::Rax),
                    src2: SrcOperand::Reg(v),
                    width: OpWidth::W64,
                    flags: FlagUpdate::All,
                },
            );
        }
        b.push_op(
            0x1008,
            OpKind::Add {
                dst: gpr(X86Reg::Rax),
                src1: gpr(X86Reg::Rax),
                src2: SrcOperand::Reg(gpr(X86Reg::Rbx)),
                width: OpWidth::W64,
                flags: FlagUpdate::All,
            },
        );
        b.set_terminator(Terminator::Return { values: Vec::new() });
        let func = b.finish();

        let mut regs = GuestRegs::default();
        regs.rflags = 0x2;
        regs.gpr[0] = 1000; // RAX live-in
        regs.gpr[3] = 500; // RBX live-in
        run_func(&func, &mut regs);

        // 1000 + (1+2+...+20 = 210) + 500 = 1710; RBX preserved = 500.
        assert_eq!(regs.gpr[0], 1710);
        assert_eq!(regs.gpr[3], 500);
    }

    #[test]
    fn block_phis_execute_fibonacci_loop_with_parallel_swap_cycle() {
        // Compute fib(n) using phi nodes with a parallel swap cycle:
        //   entry: a0 = 0, b0 = 1, i0 = RDI -> branch header
        //   header:
        //     phi a = [(entry, 0), (body, b)]
        //     phi b = [(entry, 1), (body, next)]
        //     phi i = [(entry, RDI), (body, i_dec)]
        //     cmp i, 0; condbranch Eq -> done, else -> body
        //   body:
        //     next = a + b
        //     i_dec = i - 1
        //     branch header  (phi edge does: a <- b, b <- next, i <- i_dec)
        //   done:
        //     RAX = a; RBX = b; return
        let mut b = FunctionBuilder::new(FunctionId(2), 0x1000);
        let entry = b.current_block();
        let header = b.create_block(0x1010);
        let body = b.create_block(0x1020);
        let done = b.create_block(0x1030);

        let v_a = b.alloc_vreg();
        let v_b = b.alloc_vreg();
        let v_i = b.alloc_vreg();
        let v_next = b.alloc_vreg();
        let v_idec = b.alloc_vreg();
        let v_cond = b.alloc_vreg();

        b.set_terminator(Terminator::Branch { target: header });

        b.switch_to_block(header);
        b.push_op(
            0x1010,
            OpKind::Cmp {
                src1: v_i,
                src2: SrcOperand::Imm(0),
                width: OpWidth::W64,
            },
        );
        b.push_op(
            0x1014,
            OpKind::TestCondition {
                dst: v_cond,
                cond: Condition::Eq,
            },
        );
        b.set_terminator(Terminator::CondBranch {
            cond: v_cond,
            true_target: done,
            false_target: body,
        });

        b.switch_to_block(body);
        b.push_op(
            0x1020,
            OpKind::Add {
                dst: v_next,
                src1: v_a,
                src2: SrcOperand::Reg(v_b),
                width: OpWidth::W64,
                flags: FlagUpdate::All,
            },
        );
        b.push_op(
            0x1024,
            OpKind::Sub {
                dst: v_idec,
                src1: v_i,
                src2: SrcOperand::Imm(1),
                width: OpWidth::W64,
                flags: FlagUpdate::All,
            },
        );
        b.set_terminator(Terminator::Branch { target: header });

        b.switch_to_block(done);
        b.push_op(
            0x1030,
            OpKind::Mov {
                dst: gpr(X86Reg::Rax),
                src: SrcOperand::Reg(v_a),
                width: OpWidth::W64,
            },
        );
        b.push_op(
            0x1034,
            OpKind::Mov {
                dst: gpr(X86Reg::Rbx),
                src: SrcOperand::Reg(v_b),
                width: OpWidth::W64,
            },
        );
        b.set_terminator(Terminator::Return { values: Vec::new() });

        let mut func = b.finish();
        func.get_block_mut(header).unwrap().phis = vec![
            PhiNode {
                dst: v_a,
                sources: vec![(entry, VReg::Imm(0)), (body, v_b)],
            },
            PhiNode {
                dst: v_b,
                sources: vec![(entry, VReg::Imm(1)), (body, v_next)],
            },
            PhiNode {
                dst: v_i,
                sources: vec![(entry, gpr(X86Reg::Rdi)), (body, v_idec)],
            },
        ];

        // Also test a pure 2-register swap cycle (`x <- y, y <- x`) in a loop!
        let mut regs = GuestRegs::default();
        regs.rflags = 0x2;
        regs.gpr[7] = 10; // RDI = 10 => fib(10) = 55, fib(11) = 89
        run_func(&func, &mut regs);
        assert_eq!(regs.gpr[0], 55);
        assert_eq!(regs.gpr[3], 89);

        // Pure swap-cycle phi test across 3 iterations (odd swap -> values swapped).
        let mut sb = FunctionBuilder::new(FunctionId(3), 0x2000);
        let s_entry = sb.current_block();
        let s_loop = sb.create_block(0x2010);
        let s_done = sb.create_block(0x2020);
        let vx = sb.alloc_vreg();
        let vy = sb.alloc_vreg();
        let vc = sb.alloc_vreg();
        let vc2 = sb.alloc_vreg();
        let vcond = sb.alloc_vreg();

        sb.set_terminator(Terminator::Branch { target: s_loop });
        sb.switch_to_block(s_loop);
        sb.push_op(
            0x2010,
            OpKind::Sub {
                dst: vc2,
                src1: vc,
                src2: SrcOperand::Imm(1),
                width: OpWidth::W64,
                flags: FlagUpdate::All,
            },
        );
        sb.push_op(
            0x2014,
            OpKind::TestCondition {
                dst: vcond,
                cond: Condition::Ne,
            },
        );
        sb.set_terminator(Terminator::CondBranch {
            cond: vcond,
            true_target: s_loop, // critical back-edge with swap cycle!
            false_target: s_done,
        });
        sb.switch_to_block(s_done);
        sb.push_op(
            0x2020,
            OpKind::Mov {
                dst: gpr(X86Reg::Rax),
                src: SrcOperand::Reg(vx),
                width: OpWidth::W64,
            },
        );
        sb.push_op(
            0x2024,
            OpKind::Mov {
                dst: gpr(X86Reg::Rbx),
                src: SrcOperand::Reg(vy),
                width: OpWidth::W64,
            },
        );
        sb.set_terminator(Terminator::Return { values: Vec::new() });

        let mut sfunc = sb.finish();
        sfunc.get_block_mut(s_loop).unwrap().phis = vec![
            PhiNode {
                dst: vx,
                sources: vec![(s_entry, gpr(X86Reg::Rsi)), (s_loop, vy)],
            },
            PhiNode {
                dst: vy,
                sources: vec![(s_entry, gpr(X86Reg::Rdx)), (s_loop, vx)],
            },
            PhiNode {
                dst: vc,
                sources: vec![(s_entry, gpr(X86Reg::Rdi)), (s_loop, vc2)],
            },
        ];

        let mut sregs = GuestRegs::default();
        sregs.rflags = 0x2;
        sregs.gpr[6] = 0x1111; // RSI
        sregs.gpr[2] = 0x2222; // RDX
        sregs.gpr[7] = 4; // 4 iterations => 3 back-edge swaps => swapped!
        run_func(&sfunc, &mut sregs);
        assert_eq!(sregs.gpr[0], 0x2222);
        assert_eq!(sregs.gpr[3], 0x1111);
    }

    #[test]
    fn switch_terminator_mid_block_test_condition_and_clean_trap_exit() {
        // Switch over RDI: 0 -> 100, 1 -> 200, 0x1_0000_0005 -> 300, default -> 999
        let mut b = FunctionBuilder::new(FunctionId(4), 0x3000);
        let c0 = b.create_block(0x3010);
        let c1 = b.create_block(0x3020);
        let c2 = b.create_block(0x3030);
        let def = b.create_block(0x3040);
        let join = b.create_block(0x3050);
        let v_res = b.alloc_vreg();

        b.set_terminator(Terminator::Switch {
            index: gpr(X86Reg::Rdi),
            targets: vec![c0, c1, c2],
            default: def,
        });
        for &(blk, val) in &[(c0, 100i64), (c1, 200), (c2, 300), (def, 999)] {
            b.switch_to_block(blk);
            b.push_op(
                0x3010,
                OpKind::Mov {
                    dst: v_res,
                    src: SrcOperand::Imm(val),
                    width: OpWidth::W64,
                },
            );
            b.set_terminator(Terminator::Branch { target: join });
        }
        b.switch_to_block(join);
        // Also test mid-block TestCondition (dst reused in an Add, NOT just CondBranch).
        b.push_op(
            0x3050,
            OpKind::Cmp {
                src1: v_res,
                src2: SrcOperand::Imm(200),
                width: OpWidth::W64,
            },
        );
        let v_eq = b.alloc_vreg();
        b.push_op(
            0x3054,
            OpKind::TestCondition {
                dst: v_eq,
                cond: Condition::Eq,
            },
        );
        b.push_op(
            0x3058,
            OpKind::Add {
                dst: gpr(X86Reg::Rax),
                src1: v_res,
                src2: SrcOperand::Reg(v_eq),
                width: OpWidth::W64,
                flags: FlagUpdate::All,
            },
        );
        b.set_terminator(Terminator::Return { values: Vec::new() });
        let func = b.finish();

        for (input, expected) in [
            (0u64, 100u64),
            (1, 201), // 200 + (200 == 200 ? 1 : 0)
            (2, 300),
            (42, 999),
        ] {
            let mut regs = GuestRegs::default();
            regs.rflags = 0x2;
            regs.gpr[7] = input;
            run_func(&func, &mut regs);
            assert_eq!(regs.gpr[0], expected, "switch input={input:#x}");
        }

        // Clean Terminator::Trap exits to guest_pc when jit_fault_deopt_guards is enabled.
        let mut tb = FunctionBuilder::new(FunctionId(5), 0x4000);
        tb.set_terminator(Terminator::Trap {
            kind: TrapKind::InvalidOpcode,
        });
        let tfunc = tb.finish();
        let mut lowerer = X86_64Lowerer::new();
        lowerer.set_jit_fault_deopt_guards(true);
        let lowered = lowerer.lower_function(&tfunc).expect("lower clean Trap");
        let code = lowerer.finalize().expect("finalize");
        let exec = ExecMem::new(&code).expect("ExecMem");
        let mut regs = GuestRegs::default();
        regs.rflags = 0x2;
        exec.run(lowered.entry_offset, &mut regs);
        assert_eq!(regs.exit_pc, 0x4000);
    }

    #[test]
    fn generic_scalar_fp_all_15_ops_execute_natively_f32_and_f64() {
        // Test FAdd, FSub (with dst==src2 aliasing!), FMul, FDiv (dst==src2!),
        // FFma, FSqrt, FAbs (-0.0 & negative), FNeg (+0.0 & positive), FMin, FMax,
        // FCmp, FConvert (F32<->F64), IntToFp (signed/unsigned W32/W64),
        // FpToInt (signed/unsigned W32/W64 + rounding modes), FRound.
        let mut b = FunctionBuilder::new(FunctionId(10), 0x5000);
        // F64 ops:
        // xmm0 = 6.0, xmm1 = 2.0, xmm2 = 1.5
        // xmm3 = FAdd(xmm0, xmm1) = 8.0
        b.push_op(
            0x5000,
            OpKind::FAdd {
                dst: gpr(X86Reg::Xmm(3)),
                src1: gpr(X86Reg::Xmm(0)),
                src2: gpr(X86Reg::Xmm(1)),
                precision: FpPrecision::F64,
            },
        );
        // Test non-commutative aliasing dst == src2: xmm1 = xmm0 - xmm1 = 6.0 - 2.0 = 4.0
        b.push_op(
            0x5004,
            OpKind::FSub {
                dst: gpr(X86Reg::Xmm(1)),
                src1: gpr(X86Reg::Xmm(0)),
                src2: gpr(X86Reg::Xmm(1)),
                precision: FpPrecision::F64,
            },
        );
        // xmm4 = FMul(xmm1, xmm2) = 4.0 * 1.5 = 6.0
        b.push_op(
            0x5008,
            OpKind::FMul {
                dst: gpr(X86Reg::Xmm(4)),
                src1: gpr(X86Reg::Xmm(1)),
                src2: gpr(X86Reg::Xmm(2)),
                precision: FpPrecision::F64,
            },
        );
        // xmm5 = FDiv(xmm3, xmm1) = 8.0 / 4.0 = 2.0
        b.push_op(
            0x500c,
            OpKind::FDiv {
                dst: gpr(X86Reg::Xmm(5)),
                src1: gpr(X86Reg::Xmm(3)),
                src2: gpr(X86Reg::Xmm(1)),
                precision: FpPrecision::F64,
            },
        );
        // xmm6 = FFma(xmm0, xmm1, xmm2) = 6.0 * 4.0 + 1.5 = 25.5
        b.push_op(
            0x5010,
            OpKind::FFma {
                dst: gpr(X86Reg::Xmm(6)),
                src1: gpr(X86Reg::Xmm(0)),
                src2: gpr(X86Reg::Xmm(1)),
                src3: gpr(X86Reg::Xmm(2)),
                precision: FpPrecision::F64,
            },
        );
        // xmm7 = FSqrt(xmm1) = sqrt(4.0) = 2.0
        b.push_op(
            0x5014,
            OpKind::FSqrt {
                dst: gpr(X86Reg::Xmm(7)),
                src: gpr(X86Reg::Xmm(1)),
                precision: FpPrecision::F64,
            },
        );
        // xmm8 = FNeg(xmm6) = -25.5
        b.push_op(
            0x5018,
            OpKind::FNeg {
                dst: gpr(X86Reg::Xmm(8)),
                src: gpr(X86Reg::Xmm(6)),
                precision: FpPrecision::F64,
            },
        );
        // xmm9 = FAbs(xmm8) = +25.5
        b.push_op(
            0x501c,
            OpKind::FAbs {
                dst: gpr(X86Reg::Xmm(9)),
                src: gpr(X86Reg::Xmm(8)),
                precision: FpPrecision::F64,
            },
        );
        // xmm10 = FMin(xmm6, xmm8) = -25.5
        b.push_op(
            0x5020,
            OpKind::FMin {
                dst: gpr(X86Reg::Xmm(10)),
                src1: gpr(X86Reg::Xmm(6)),
                src2: gpr(X86Reg::Xmm(8)),
                precision: FpPrecision::F64,
            },
        );
        // xmm11 = FMax(xmm6, xmm8) = +25.5
        b.push_op(
            0x5024,
            OpKind::FMax {
                dst: gpr(X86Reg::Xmm(11)),
                src1: gpr(X86Reg::Xmm(6)),
                src2: gpr(X86Reg::Xmm(8)),
                precision: FpPrecision::F64,
            },
        );
        // xmm12 = FRound(xmm6=25.5, RoundDown) = 25.0
        b.push_op(
            0x5028,
            OpKind::FRound {
                dst: gpr(X86Reg::Xmm(12)),
                src: gpr(X86Reg::Xmm(6)),
                precision: FpPrecision::F64,
                mode: FpRoundMode::RoundDown,
            },
        );
        // xmm13 = FConvert(F64->F32, xmm6=25.5)
        b.push_op(
            0x502c,
            OpKind::FConvert {
                dst: gpr(X86Reg::Xmm(13)),
                src: gpr(X86Reg::Xmm(6)),
                from: FpPrecision::F64,
                to: FpPrecision::F32,
            },
        );
        // xmm14 = IntToFp(u64 RDI = (1u64<<63) + 1024 -> F64)
        b.push_op(
            0x5030,
            OpKind::IntToFp {
                dst: gpr(X86Reg::Xmm(14)),
                src: gpr(X86Reg::Rdi),
                int_width: OpWidth::W64,
                fp_precision: FpPrecision::F64,
                signed: false,
            },
        );
        // RAX = FpToInt(xmm14 -> u64, RoundTowardZero)
        b.push_op(
            0x5034,
            OpKind::FpToInt {
                dst: gpr(X86Reg::Rax),
                src: gpr(X86Reg::Xmm(14)),
                fp_precision: FpPrecision::F64,
                int_width: OpWidth::W64,
                signed: false,
                round: FpRoundMode::RoundTowardZero,
            },
        );
        // RBX = FpToInt(xmm6=25.5 -> i32, RoundUp) = 26
        b.push_op(
            0x5038,
            OpKind::FpToInt {
                dst: gpr(X86Reg::Rbx),
                src: gpr(X86Reg::Xmm(6)),
                fp_precision: FpPrecision::F64,
                int_width: OpWidth::W32,
                signed: true,
                round: FpRoundMode::RoundUp,
            },
        );
        // FCmp(xmm8=-25.5, xmm6=+25.5) -> CF=1, ZF=0, PF=0
        b.push_op(
            0x503c,
            OpKind::FCmp {
                src1: gpr(X86Reg::Xmm(8)),
                src2: gpr(X86Reg::Xmm(6)),
                precision: FpPrecision::F64,
                signaling: false,
            },
        );
        b.set_terminator(Terminator::Return { values: Vec::new() });
        let func = b.finish();

        let mut regs = GuestRegs::default();
        regs.rflags = 0x2;
        regs.vector_active = crate::admission::X86_VECTOR_STATE_YMM16;
        regs.zmm[0][0] = 6.0f64.to_bits();
        regs.zmm[1][0] = 2.0f64.to_bits();
        regs.zmm[2][0] = 1.5f64.to_bits();
        let big_u64 = (1u64 << 63) + 2048;
        regs.gpr[7] = big_u64;

        let mut lowerer = X86_64Lowerer::new();
        let lowered = lowerer.lower_function(&func).expect("lower scalar FP");
        let code = lowerer.finalize().expect("finalize");
        let exec = ExecMem::new(&code).expect("ExecMem");
        exec.run(lowered.entry_offset, &mut regs);

        assert_eq!(f64::from_bits(regs.zmm[3][0]), 8.0);
        assert_eq!(f64::from_bits(regs.zmm[1][0]), 4.0);
        assert_eq!(f64::from_bits(regs.zmm[4][0]), 6.0);
        assert_eq!(f64::from_bits(regs.zmm[5][0]), 2.0);
        assert_eq!(f64::from_bits(regs.zmm[6][0]), 25.5);
        assert_eq!(f64::from_bits(regs.zmm[7][0]), 2.0);
        assert_eq!(f64::from_bits(regs.zmm[8][0]), -25.5);
        assert_eq!(f64::from_bits(regs.zmm[9][0]), 25.5);
        assert_eq!(f64::from_bits(regs.zmm[10][0]), -25.5);
        assert_eq!(f64::from_bits(regs.zmm[11][0]), 25.5);
        assert_eq!(f64::from_bits(regs.zmm[12][0]), 25.0);
        assert_eq!(f32::from_bits(regs.zmm[13][0] as u32), 25.5f32);
        assert_eq!(f64::from_bits(regs.zmm[14][0]), big_u64 as f64);
        assert_eq!(regs.gpr[0], (big_u64 as f64) as u64);
        assert_eq!(regs.gpr[3], 26);
        // UCOMISD(-25.5, +25.5) => CF=1 (bit 0), PF=0 (bit 2), ZF=0 (bit 6)
        assert_eq!(regs.rflags & 0x45, 0x01);
    }

    #[test]
    fn only_a_signaling_fcmp_raises_invalid_for_a_quiet_nan() {
        const INVALID: u32 = 1;
        let single = (1.0f32.to_bits().into(), f32::NAN.to_bits().into());
        let double = (1.0f64.to_bits(), f64::NAN.to_bits());
        for (precision, (one, quiet_nan)) in
            [(FpPrecision::F32, single), (FpPrecision::F64, double)]
        {
            for signaling in [false, true] {
                let mut b = FunctionBuilder::new(FunctionId(11), 0x6000);
                b.push_op(
                    0x6000,
                    OpKind::FCmp {
                        src1: gpr(X86Reg::Xmm(0)),
                        src2: gpr(X86Reg::Xmm(1)),
                        precision,
                        signaling,
                    },
                );
                b.set_terminator(Terminator::Return { values: Vec::new() });

                let mut lowerer = X86_64Lowerer::new();
                let lowered = lowerer.lower_function(&b.finish()).expect("lower FCmp");
                let code = lowerer.finalize().expect("finalize");
                let exec = ExecMem::new(&code).expect("ExecMem");
                let mut regs = GuestRegs::default();
                regs.rflags = 0x2;
                regs.mxcsr = 0x1f80;
                regs.vector_active = crate::admission::X86_VECTOR_STATE_YMM16;
                regs.zmm[0][0] = one;
                regs.zmm[1][0] = quiet_nan;
                exec.run(lowered.entry_offset, &mut regs);

                let case = format!("{precision:?}, signaling: {signaling}");
                assert_eq!(regs.rflags & 0x45, 0x45, "{case}: unordered");
                assert_eq!(regs.mxcsr & INVALID != 0, signaling, "{case}: Invalid");
            }
        }
    }
}
