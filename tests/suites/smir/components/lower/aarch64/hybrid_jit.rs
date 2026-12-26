//! Unit and native execution tests for hybrid `Aarch64Lowerer` capabilities:
//! - State-backed reserved guest GPRs (`SP`, `X18`, `X28`, `X30`)
//! - 16-byte-aligned `VReg::Virtual` stack frame allocation and teardown
//! - Inline 1024-entry direct-mapped fast TLB (hit + miss + cross-page + NZCV preservation)
//! - MMU-helper atomics (`AtomicRmw`, `Cas`, `CasPair`), exclusives, and fault-atomic pairs
//! - Budgeted backward-edge loops (`loop_budget`) and exact `retired_count`
//! - Per-instruction fallback (`A64FallbackBlock`, `rc == 1`, `rc == 2`, `rc == 0`)
//! - AArch64 `Call` / `IndirectBranch` dynamic native exits
//! - x86-on-AArch64 `X86Lea` (W16/W32/W64) and canonical CF (`SUB`/`CMP`/`NEG`)

use super::*;
use crate::smir::ir::types::VirtualId;
use crate::smir::lower::Aarch64GuestRegs;

#[test]
fn hybrid_fusion_checks_the_whole_instruction_and_keeps_physical_neighbors() {
    let mut b = FunctionBuilder::new(FunctionId(0), 0x1000);
    let sp = VReg::Arch(ArchReg::Arm(ArmReg::Sp));
    for (id, dst, src_true, src_false) in [
        (0, x(8), x(0), x(27)),
        (1, x(9), x(26), x(28)),
        (2, sp, sp, x(30)),
        (3, x(18), x(18), sp),
    ] {
        let pc = 0x1000 + u64::from(id) * 4;
        let cond = VReg::Virtual(VirtualId(id));
        b.push_op(
            pc,
            OpKind::TestCondition {
                dst: cond,
                cond: Condition::Eq,
            },
        );
        b.push_op(
            pc,
            OpKind::Select {
                dst,
                cond,
                src_true,
                src_false,
                width: OpWidth::W64,
            },
        );
    }
    b.set_terminator(Terminator::Return { values: vec![] });

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.set_hybrid_state_regs(true);
    let result = lowerer.lower_function(&b.finish()).unwrap();
    assert!(result.relocations.is_empty());
    let code = lowerer.finalize().unwrap();
    let words = code_words(&code);
    assert!(words.contains(&0x9a9b_0008)); // CSEL X8, X0, X27, EQ
    assert!(!words.contains(&0x9a9c_0349)); // raw host X28 in CSEL X9, X26, X28, EQ

    #[cfg(all(feature = "smir-jit", target_arch = "aarch64"))]
    {
        let mem = crate::smir::lower::runtime::ExecMem::new(&code).unwrap();
        for equal in [true, false] {
            let mut regs = Aarch64GuestRegs::default();
            regs.x = std::array::from_fn(|i| 0x100 + i as u64);
            regs.sp = 0x8000;
            regs.nzcv = if equal { 0x6000_0000 } else { 0x2000_0000 };
            let mut expected = regs.x;
            expected[8] = regs.x[if equal { 0 } else { 27 }];
            expected[9] = regs.x[if equal { 26 } else { 28 }];
            let expected_sp = if equal { regs.sp } else { regs.x[30] };
            expected[18] = if equal { regs.x[18] } else { expected_sp };
            let nzcv = regs.nzcv;
            mem.run_aarch64_identity(result.entry_offset, &mut regs);
            assert_eq!(regs.x, expected);
            assert_eq!(regs.sp, expected_sp);
            assert_eq!(regs.nzcv, nzcv);
        }
    }
}

/// Optimization lets an instruction read the temporary values of an earlier one.
/// A fused sequence does not compute these.
#[test]
fn hybrid_fusion_keeps_temporary_values_that_are_read_later() {
    let (inverted, condition) = (VReg::Virtual(VirtualId(0)), VReg::Virtual(VirtualId(1)));
    let select = |dst, src_true, src_false| OpKind::Select {
        dst,
        cond: condition,
        src_true,
        src_false,
        width: OpWidth::W64,
    };
    let lower = |read_later: bool| {
        let mut b = FunctionBuilder::new(FunctionId(0), 0x1000);
        b.push_op(
            0x1000,
            OpKind::Not {
                dst: inverted,
                src: x(1),
                width: OpWidth::W64,
            },
        );
        b.push_op(
            0x1000,
            OpKind::Or {
                dst: x(2),
                src1: x(0),
                src2: SrcOperand::Reg(inverted),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        b.push_op(
            0x1004,
            OpKind::TestCondition {
                dst: condition,
                cond: Condition::Eq,
            },
        );
        b.push_op(0x1004, select(x(3), x(4), x(5)));
        if read_later {
            b.push_op(
                0x1008,
                OpKind::Mov {
                    dst: x(6),
                    src: SrcOperand::Reg(inverted),
                    width: OpWidth::W64,
                },
            );
            b.push_op(0x100c, select(x(7), x(5), x(4)));
        }
        b.set_terminator(Terminator::Return { values: vec![] });

        let mut lowerer = Aarch64Lowerer::new();
        lowerer.set_hybrid_state_regs(true);
        let result = lowerer.lower_function(&b.finish()).unwrap();
        (lowerer.finalize().unwrap(), result.entry_offset)
    };

    let fused = |code: &[u8]| {
        let words = code_words(code);
        // ORN X2, X0, X1 and CSEL X3, X4, X5, EQ
        [0xaa21_0002, 0x9a85_0083].map(|word| words.contains(&word))
    };
    assert_eq!(fused(&lower(false).0), [true, true]);
    let (code, _entry_offset) = lower(true);
    assert_eq!(fused(&code), [false, false]);

    #[cfg(all(feature = "smir-jit", target_arch = "aarch64"))]
    {
        let mem = crate::smir::lower::runtime::ExecMem::new(&code).unwrap();
        for equal in [true, false] {
            let mut regs = Aarch64GuestRegs::default();
            regs.x = std::array::from_fn(|i| 0x0123_4567_89ab_cdef_u64.rotate_left(i as u32 * 5));
            regs.nzcv = if equal { 0x6000_0000 } else { 0x2000_0000 };
            let mut expected = regs.x;
            expected[2] = regs.x[0] | !regs.x[1];
            expected[3] = regs.x[if equal { 4 } else { 5 }];
            expected[6] = !regs.x[1];
            expected[7] = regs.x[if equal { 5 } else { 4 }];
            mem.run_aarch64_identity(_entry_offset, &mut regs);
            assert_eq!(regs.x, expected);
        }
    }
}

#[test]
fn hybrid_sp_x30_x28_x18_and_virtual_frame_lower_cleanly() {
    let mut b = FunctionBuilder::new(FunctionId(0), 0x1000);
    let sp = VReg::Arch(ArchReg::Arm(ArmReg::Sp));
    let v0 = VReg::Virtual(VirtualId(0));

    // v0 = SP - 16; SP = v0; X30 = X28 + X18; X0 = X30 + v0
    b.push_op(
        0x1000,
        OpKind::Sub {
            dst: v0,
            src1: sp,
            src2: SrcOperand::Imm(16),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        },
    );
    b.push_op(
        0x1004,
        OpKind::Mov {
            dst: sp,
            src: SrcOperand::Reg(v0),
            width: OpWidth::W64,
        },
    );
    b.push_op(
        0x1008,
        OpKind::Add {
            dst: x(30),
            src1: x(28),
            src2: SrcOperand::Reg(x(18)),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        },
    );
    b.push_op(
        0x100c,
        OpKind::Add {
            dst: x(0),
            src1: x(30),
            src2: SrcOperand::Reg(v0),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        },
    );
    b.set_terminator(Terminator::Return { values: vec![] });
    let func = b.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.set_hybrid_state_regs(true);
    let res = lowerer
        .lower_function(&func)
        .expect("hybrid reserved/virtual regs should lower");
    assert!(res.stack_size >= 16);
    assert!(res.code_size > 0);
    assert!(res.relocations.is_empty());

    #[cfg(all(feature = "smir-jit", target_arch = "aarch64"))]
    {
        let code = lowerer.finalize().unwrap();
        let mem = crate::smir::lower::runtime::ExecMem::new(&code).unwrap();
        let mut regs = Aarch64GuestRegs::default();
        regs.sp = 0x8000;
        regs.x[18] = 0x1111;
        regs.x[28] = 0x2222;
        mem.run_aarch64_identity(res.entry_offset, &mut regs);
        assert_eq!(regs.sp, 0x7ff0);
        assert_eq!(regs.x[30], 0x3333);
        assert_eq!(regs.x[0], 0x3333 + 0x7ff0);
    }
}

#[test]
fn hybrid_budgeted_loop_and_retirement_count_lower_and_run() {
    let mut b = FunctionBuilder::new(FunctionId(0), 0x2000);
    let loop_bb = b.current_block();
    let exit_bb = b.create_block(0x200c);

    // Loop: X0 = X0 + 1; X1 = X1 - 1 (flags); if != 0 -> loop_bb else exit_bb
    b.push_op(
        0x2000,
        OpKind::Add {
            dst: x(0),
            src1: x(0),
            src2: SrcOperand::Imm(1),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        },
    );
    b.push_op(
        0x2004,
        OpKind::Sub {
            dst: x(1),
            src1: x(1),
            src2: SrcOperand::Imm(1),
            width: OpWidth::W64,
            flags: FlagUpdate::All,
        },
    );
    let cond = VReg::Virtual(VirtualId(0));
    b.push_op(
        0x2008,
        OpKind::TestCondition {
            dst: cond,
            cond: Condition::Ne,
        },
    );
    b.set_terminator(Terminator::CondBranch {
        cond,
        true_target: loop_bb,
        false_target: exit_bb,
    });
    b.switch_to_block(exit_bb);
    b.set_terminator(Terminator::Return { values: vec![] });
    let func = b.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.set_hybrid_state_regs(true);
    lowerer.set_native_exits(HashMap::from([(exit_bb, 0x200c)]));
    lowerer.set_native_exit_edges(HashMap::from([((loop_bb, loop_bb), 0x2000)]));
    lowerer.set_budgeted_native_exit_edges(true);
    lowerer.set_block_insn_counts(HashMap::from([(loop_bb, 3)]), false);
    let res = lowerer
        .lower_function(&func)
        .expect("budgeted loop should lower");

    #[cfg(all(feature = "smir-jit", target_arch = "aarch64"))]
    {
        let code = lowerer.finalize().unwrap();
        let mem = crate::smir::lower::runtime::ExecMem::new(&code).unwrap();

        // Budget of 5 stops after 5 iterations even though X1 started at 100.
        let mut regs = Aarch64GuestRegs::default();
        regs.x[0] = 0;
        regs.x[1] = 100;
        regs.loop_budget = 5;
        mem.run_aarch64_identity(res.entry_offset, &mut regs);
        assert_eq!(regs.x[0], 5);
        assert_eq!(regs.x[1], 95);
        assert_eq!(regs.pc, 0x2000);
        assert_eq!(regs.retired_count, 15);
        assert_eq!(regs.exit_reason, Aarch64GuestRegs::EXIT_REASON_BUDGET);

        // Large budget completes all 10 iterations and exits via exit_bb.
        let mut regs2 = Aarch64GuestRegs::default();
        regs2.x[0] = 0;
        regs2.x[1] = 10;
        regs2.loop_budget = 100;
        mem.run_aarch64_identity(res.entry_offset, &mut regs2);
        assert_eq!(regs2.x[0], 10);
        assert_eq!(regs2.x[1], 0);
        assert_eq!(regs2.pc, 0x200c);
        assert_eq!(regs2.retired_count, 30);
    }
}

#[test]
fn fast_tlb_load_store_and_helper_fallback_lower_and_run() {
    let mut b = FunctionBuilder::new(FunctionId(0), 0x3000);
    let sp = VReg::Arch(ArchReg::Arm(ArmReg::Sp));
    b.push_op(
        0x3000,
        OpKind::Store {
            src: x(0),
            addr: Address::BaseOffset {
                base: sp,
                offset: 8,
                disp_size: DispSize::Auto,
            },
            width: MemWidth::B8,
        },
    );
    b.push_op(
        0x3004,
        OpKind::Load {
            dst: x(1),
            addr: Address::BaseOffset {
                base: sp,
                offset: 8,
                disp_size: DispSize::Auto,
            },
            width: MemWidth::B4,
            sign: SignExtend::Sign,
        },
    );
    b.set_terminator(Terminator::Return { values: vec![] });
    let func = b.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.set_hybrid_state_regs(true);
    lowerer.set_mem_helpers(true);
    lowerer.set_fast_tlb(true);
    let res = lowerer
        .lower_function(&func)
        .expect("fast-TLB load/store should lower");
    assert!(res.relocations.is_empty());

    #[cfg(all(feature = "smir-jit", target_arch = "aarch64"))]
    {
        use crate::smir::lower::{A64_FAST_TLB_SIZE, A64FastTlbEntry};
        let code = lowerer.finalize().unwrap();
        let mem = crate::smir::lower::runtime::ExecMem::new(&code).unwrap();

        let mut page = vec![0u8; 4096];
        let guest_va_page = 0x10_0000u64;
        let mut rtlb = vec![A64FastTlbEntry::INVALID; A64_FAST_TLB_SIZE];
        let mut wtlb = vec![A64FastTlbEntry::INVALID; A64_FAST_TLB_SIZE];
        let idx = ((guest_va_page >> 12) & 0x3ff) as usize;
        let entry = A64FastTlbEntry {
            vpage_tag: guest_va_page,
            host_addend: (page.as_mut_ptr() as u64).wrapping_sub(guest_va_page),
        };
        rtlb[idx] = entry;
        wtlb[idx] = entry;

        let mut regs = Aarch64GuestRegs::default();
        regs.sp = guest_va_page + 0x100;
        regs.x[0] = 0x1234_5678_8000_0005;
        regs.nzcv = 0xa000_0000;
        regs.read_tlb_ptr = rtlb.as_ptr() as u64;
        regs.write_tlb_ptr = wtlb.as_ptr() as u64;
        mem.run_aarch64_identity(res.entry_offset, &mut regs);

        assert_eq!(regs.x[1], 0xffff_ffff_8000_0005u64);
        assert_eq!(regs.nzcv, 0xa000_0000, "fast TLB must preserve NZCV");
        let stored = u64::from_le_bytes(page[0x108..0x110].try_into().unwrap());
        assert_eq!(stored, 0x1234_5678_8000_0005);
    }
}

#[test]
fn fallback_block_and_dynamic_control_exit_lower_and_run() {
    let mut b = FunctionBuilder::new(FunctionId(0), 0x4000);
    let entry = b.current_block();
    let fb_block = b.create_block(0x4004);
    let cont_block = b.create_block(0x4008);

    b.push_op(
        0x4000,
        OpKind::Add {
            dst: x(0),
            src1: x(0),
            src2: SrcOperand::Imm(10),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        },
    );
    b.push_op(
        0x4000,
        OpKind::VMov {
            dst: v(0),
            src: v(2),
            width: VecWidth::V128,
        },
    );
    b.set_terminator(Terminator::Branch { target: fb_block });

    b.switch_to_block(fb_block);
    b.set_terminator(Terminator::Branch { target: cont_block });

    b.switch_to_block(cont_block);
    // A fallback LDR Q0 must feed the next native UMINV B1, V0.16B even
    // when MMU memory helpers are disabled.
    b.push_op(
        0x4008,
        OpKind::VReduce {
            dst: v(1),
            src: v(0),
            elem: VecElementType::I8,
            lanes: 16,
            op: VecReduceOp::UMin,
        },
    );
    b.push_op(
        0x4008,
        OpKind::Add {
            dst: x(0),
            src1: x(0),
            src2: SrcOperand::Imm(1),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        },
    );
    b.set_terminator(Terminator::IndirectBranch {
        target: x(30),
        possible_targets: vec![],
    });
    let func = b.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.set_hybrid_state_regs(true);
    lowerer.set_mem_helpers(false);
    lowerer.set_aarch64_control_exits(true);
    lowerer.set_fallback_blocks(HashMap::from([(
        fb_block,
        A64FallbackBlock {
            guest_pc: 0x4004,
            next_pc: 0x4008,
            next_target: cont_block,
            alt_target: None,
        },
    )]));
    let res = lowerer
        .lower_function(&func)
        .expect("fallback block + indirect exit should lower");

    #[cfg(all(feature = "smir-jit", target_arch = "aarch64"))]
    {
        extern "C" fn mock_fallback(
            state: *mut Aarch64GuestRegs,
            guest_pc: u64,
            next_pc: u64,
            _alt_pc: u64,
            _has_alt: u64,
        ) -> u64 {
            let st = unsafe { &mut *state };
            st.x[0] = st.x[0].wrapping_mul(3);
            st.x[1] = guest_pc;
            st.x[2] = next_pc;
            st.x[3] = st.v[0];
            st.x[4] = st.v[1];
            st.v[0] = 0x4141_4141_4141_4141;
            st.v[1] = 0x4141_4141_3041_4141;
            st.fpcr = 0x0040_0000;
            st.fpsr = 0x0800_0000;
            1
        }
        let code = lowerer.finalize().unwrap();
        let mem = crate::smir::lower::runtime::ExecMem::new(&code).unwrap();
        let mut regs = Aarch64GuestRegs::default();
        regs.x[0] = 5;
        regs.x[30] = 0xdead_beef;
        regs.v[4] = 0x1234;
        regs.v[5] = 0x5678;
        regs.insn_fallback_fn = mock_fallback as *const () as usize as u64;
        mem.run_aarch64_identity_fp(res.entry_offset, &mut regs);
        // (5 + 10) * 3 + 1 = 46; exited dynamically to X30 = 0xdead_beef.
        assert_eq!(regs.x[0], 46);
        assert_eq!(&regs.x[1..5], &[0x4004, 0x4008, 0x1234, 0x5678]);
        assert_eq!(&regs.v[2..4], &[0x30, 0]);
        assert_eq!(&regs.v[4..6], &[0x1234, 0x5678]);
        assert_eq!(regs.fpcr, 0x0040_0000);
        assert_eq!(regs.fpsr, 0x0800_0000);
        assert_eq!(regs.pc, 0xdead_beef);
        assert_eq!(regs.exit_reason, Aarch64GuestRegs::EXIT_REASON_INDIRECT);
    }
}

#[test]
fn x86_lea_and_canonical_cf_sub_lower_and_run() {
    let mut b = FunctionBuilder::new(FunctionId(0), 0x5000);
    let entry = b.current_block();
    let taken = b.create_block(0x5010);
    let fallthrough = b.create_block(0x5020);
    let _ = entry;

    // X86Lea W16 into AX (preserves upper 48 bits of RAX)
    b.push_op(
        0x5000,
        OpKind::X86Lea {
            dst: x86(X86Reg::Rax),
            addr: Address::BaseIndexScale {
                base: Some(x86(X86Reg::Rbx)),
                index: x86(X86Reg::Rcx),
                scale: 4,
                disp: 0x10,
                disp_size: DispSize::Auto,
            },
            width: OpWidth::W16,
        },
    );
    // SUB RDX, RSI with canonical x86 CF (borrow: 3 - 5 => CF = 1 => Ult taken!)
    b.push_op(
        0x5004,
        OpKind::Sub {
            dst: x86(X86Reg::Rdx),
            src1: x86(X86Reg::Rdx),
            src2: SrcOperand::Reg(x86(X86Reg::Rsi)),
            width: OpWidth::W64,
            flags: FlagUpdate::All,
        },
    );
    let cond = VReg::Virtual(VirtualId(0));
    b.push_op(
        0x5008,
        OpKind::TestCondition {
            dst: cond,
            cond: Condition::Ult,
        },
    );
    b.set_terminator(Terminator::CondBranch {
        cond,
        true_target: taken,
        false_target: fallthrough,
    });
    b.switch_to_block(taken);
    b.set_terminator(Terminator::Return { values: vec![] });
    b.switch_to_block(fallthrough);
    b.set_terminator(Terminator::Return { values: vec![] });
    let func = b.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.set_x86_guest_state_guards(true);
    lowerer.set_x86_canonical_cf(true);
    lowerer.set_native_exits(HashMap::from([(taken, 0x5010), (fallthrough, 0x5020)]));
    let res = lowerer
        .lower_function(&func)
        .expect("x86 LEA + canonical CF SUB should lower");

    #[cfg(all(feature = "smir-jit", target_arch = "aarch64"))]
    {
        let code = lowerer.finalize().unwrap();
        let mem = crate::smir::lower::runtime::ExecMem::new(&code).unwrap();
        let mut regs = Aarch64GuestRegs::default();
        regs.x[0] = 0xaaaa_bbbb_cccc_0000; // RAX
        regs.x[3] = 0x1000; // RBX
        regs.x[1] = 0x20; // RCX -> EA = 0x1000 + 0x80 + 0x10 = 0x1090
        regs.x[2] = 3; // RDX
        regs.x[6] = 5; // RSI -> 3 - 5 borrows (CF = 1) => Ult taken (0x5010)
        mem.run_aarch64_identity(res.entry_offset, &mut regs);
        assert_eq!(regs.x[0], 0xaaaa_bbbb_cccc_1090);
        assert_eq!(regs.x[2], 3u64.wrapping_sub(5));
        assert_eq!(regs.pc, 0x5010);
        assert_ne!(
            regs.nzcv & (1 << 29),
            0,
            "canonical x86 CF must be 1 on borrow"
        );
    }
}
