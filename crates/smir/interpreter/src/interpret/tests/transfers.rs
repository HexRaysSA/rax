//! Control transfer faults and target identity.

use super::*;
use rax_smir::lift::LiftContext;
use rax_smir::lift::x86_64::{X86_64Lifter, X86LiftMode};

const RSP: VReg = VReg::Arch(ArchReg::X86(X86Reg::Rsp));

#[test]
fn near_return_reads_only_the_old_stack_top() {
    for (mode, size) in [
        (X86LiftMode::Mode64, 8),
        (X86LiftMode::Mode32, 4),
        (X86LiftMode::Mode16, 2),
    ] {
        for (code, extra) in [(&[0xc3][..], 0), (&[0xc2, 0x20, 0][..], 32)] {
            let mut lifter = X86_64Lifter::strict();
            lifter.set_mode(mode);
            lifter.set_stack_width_16(size == 2);
            let mut lift = LiftContext::new(SourceArch::X86_64);
            let function = lifter
                .lift_function_from_slice(0x1000, code, &mut lift)
                .unwrap();
            let block = function.entry_block().unwrap();
            let mut ctx = SmirContext::new_x86_64();
            let mut memory = FlatMemory::new(0x10000);
            let interp = SmirInterpreter::new();
            for sp in [0x100, 0x10000 - size] {
                ctx.write_vreg(RSP, sp);
                memory
                    .write(sp, &0x1234_u64.to_le_bytes()[..size as usize])
                    .unwrap();
                let result = interp.execute_block(&mut ctx, &mut memory, block);
                assert!(
                    matches!(result, BlockResult::Exit(ExitReason::Return { to: 0x1234 })),
                    "{mode:?} {code:?} {result:?}"
                );
                let mask = if size == 2 { 0xffff } else { u64::MAX };
                assert_eq!(ctx.read_vreg(RSP), (sp + size + extra) & mask);
            }
            ctx.write_vreg(RSP, 0xffff);
            assert!(matches!(
                interp.execute_block(&mut ctx, &mut memory, block),
                BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
            ));
            assert_eq!(ctx.read_vreg(RSP), 0xffff);
            assert_eq!(ctx.pc, 0x1000);
        }
    }
}

#[test]
fn terminator_faults_are_not_zero_targets() {
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x1000);
    let interp = SmirInterpreter::new();
    let ArchRegState::X86_64(x86) = &mut ctx.arch_regs else {
        unreachable!()
    };
    x86.cs_l = true;
    let addr = Address::Absolute(0xffc);
    let mut terms = vec![
        Terminator::IndirectBranchMem {
            addr: addr.clone(),
            possible_targets: vec![],
        },
        Terminator::Return { values: vec![] },
    ];
    ctx.write_vreg(RSP, 0xffc);
    for target in [
        CallTarget::IndirectMem(addr),
        CallTarget::X86IndirectMemAddr32(Address::Absolute(0x1_0000_0ffc)),
    ] {
        terms.push(Terminator::Call {
            target: target.clone(),
            args: vec![],
            continuation: BlockId(1),
        });
        terms.push(Terminator::TailCall {
            target,
            args: vec![],
        });
    }
    for term in terms {
        let mut block = SmirBlock::new(BlockId(0), 0x1800);
        block.set_terminator(term);
        let result = interp.execute_block(&mut ctx, &mut memory, &block);
        assert!(
            matches!(
                result,
                BlockResult::Exit(ExitReason::MemoryFault {
                    addr: 0x1004,
                    write: false
                })
            ),
            "{result:?}"
        );
        assert_eq!(ctx.pc, 0x1800);
    }
    let term = Terminator::IndirectBranchMem {
        addr: Address::Absolute(0),
        possible_targets: vec![],
    };
    assert!(matches!(
        interp.execute_terminator(&mut ctx, &mut memory, &term),
        BlockResult::Continue(0)
    ));
}

#[test]
fn direct_calls_resolve_the_entry_by_function_id() {
    let mut interp = SmirInterpreter::new();
    let mut ctx = SmirContext::new_x86_64();
    let mut mem = FlatMemory::new(0);
    let entry = 0x1_0000_8000;
    let mut function = SmirFunction::new(FunctionId(7), BlockId(1), entry);
    function.add_block(SmirBlock::new(BlockId(0), 0x4000));
    function.add_block(SmirBlock::new(BlockId(1), entry));
    interp.add_function(function);
    for id in [7, 8] {
        let target = CallTarget::Direct(FunctionId(id));
        for term in [
            Terminator::Call {
                target: target.clone(),
                args: vec![],
                continuation: BlockId(2),
            },
            Terminator::TailCall {
                target,
                args: vec![],
            },
        ] {
            let result = interp.execute_terminator(&mut ctx, &mut mem, &term);
            if id == 7 {
                assert!(matches!(result,BlockResult::Continue(pc) if pc == entry));
            } else {
                assert!(matches!(
                    result,
                    BlockResult::Exit(ExitReason::Unsupported { .. })
                ));
            }
        }
    }
}

#[test]
fn function_ids_do_not_truncate_addresses_or_change_on_relift() {
    let mut lifter = X86_64Lifter::strict();
    let mut ctx = LiftContext::new(SourceArch::X86_64);
    let mut interp = SmirInterpreter::new();
    let mut lift = |pc| {
        lifter
            .lift_function_from_slice(pc, &[0x90, 0xc2, 8, 0], &mut ctx)
            .unwrap()
    };
    let low = lift(0x1000);
    let mut high = lift(0x1_0000_1000);
    assert_eq!(low.id, lift(0x1000).id);
    assert_ne!(low.id, high.id);
    assert_eq!(high.guest_range, (0x1_0000_1000, 0x1_0000_1004));
    assert_eq!(high.entry_block().unwrap().terminal_pc(), 0x1_0000_1001);
    assert!(interp.add_function(low.clone()));
    assert!(interp.add_function(high.clone()));
    high.id = low.id;
    assert!(!interp.add_function(high));
    assert!(interp.add_function(low));
}

#[test]
fn optimized_segmented_return_uses_ss_and_wraps_only_sp() {
    use rax_smir::optimize::{OptLevel, optimize_function};
    let mut lifter = X86_64Lifter::strict();
    lifter.set_mode(X86LiftMode::Mode32);
    lifter.set_stack_width_16(true);
    lifter.set_segmented_addressing(true);
    let mut lift = LiftContext::new(SourceArch::X86_64);
    let mut f = lifter
        .lift_function_from_slice(0x1000, &[0x90, 0x66, 0xc2, 4, 0], &mut lift)
        .unwrap();
    optimize_function(&mut f, OptLevel::O2);
    let mut ctx = SmirContext::new_x86_64();
    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::SsBase)), 0x1000);
    ctx.write_vreg(RSP, 0x1234_fffe);
    let mut memory = FlatMemory::new(0x11000);
    memory.write(0x10ffe, &[0xcd, 0xab]).unwrap();
    let result =
        SmirInterpreter::new().execute_block(&mut ctx, &mut memory, f.entry_block().unwrap());
    assert!(
        matches!(result, BlockResult::Exit(ExitReason::Return { to: 0xabcd })),
        "{result:?}"
    );
    assert_eq!(ctx.read_vreg(RSP), 0x1234_0004);
}

#[test]
fn target_fault_in_a_multi_instruction_block_reports_the_transfer_pc() {
    let mut lift = LiftContext::new(SourceArch::X86_64);
    for code in [&[0x90, 0xff, 0x20][..], &[0x90, 0xff, 0x10], &[0x90, 0xc3]] {
        let f = X86_64Lifter::strict()
            .lift_function_from_slice(0x1000, code, &mut lift)
            .unwrap();
        let mut ctx = SmirContext::new_x86_64();
        ctx.pc = 0x1000;
        let result = SmirInterpreter::new().execute_block(
            &mut ctx,
            &mut FlatMemory::new(0),
            f.entry_block().unwrap(),
        );
        assert!(matches!(
            result,
            BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
        ));
        assert_eq!(ctx.pc, 0x1001);
    }
}
