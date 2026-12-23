use super::*;
use crate::cpu::jit::admission::jit_default_enabled;
#[cfg(unix)]
use crate::cpu::jit::diagnostics::jit_crash_cleanup;
use crate::cpu::jit::verify::{JIT_VERIFY_MEM_LOG_LIMIT, JIT_VERIFY_MEM_TRACE_LIMIT};
use rax_smir_x86_64::admission::classify_rejection as jit_classify_bail;
use std::sync::Arc;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

fn test_vcpu() -> X86_64Vcpu {
    let mem = Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x10000)]).unwrap());
    X86_64Vcpu::new(0, mem)
}

#[test]
fn jit_verify_diagnostic_buffers_disable_at_caps() {
    let mut vcpu = test_vcpu();

    vcpu.jit_mem_trace = Some(Vec::new());
    for i in 0..JIT_VERIFY_MEM_TRACE_LIMIT {
        vcpu.push_jit_mem_trace((0, i as u64, 8, i as u64));
    }
    assert_eq!(
        vcpu.jit_mem_trace.as_ref().unwrap().len(),
        JIT_VERIFY_MEM_TRACE_LIMIT
    );
    vcpu.push_jit_mem_trace((0, 0xdead, 1, 0));
    assert!(vcpu.jit_mem_trace.is_none());

    vcpu.jit_mem_log = Some(Vec::new());
    for i in 0..JIT_VERIFY_MEM_LOG_LIMIT {
        vcpu.push_jit_mem_log((i as u64, 8, i as u64));
    }
    assert_eq!(
        vcpu.jit_mem_log.as_ref().unwrap().len(),
        JIT_VERIFY_MEM_LOG_LIMIT
    );
    vcpu.push_jit_mem_log((0xbeef, 1, 0));
    assert!(vcpu.jit_mem_log.is_none());
}

#[test]
fn jit_memory_and_call_capabilities_default_on_with_explicit_opt_out() {
    assert!(jit_default_enabled(false));
    assert!(!jit_default_enabled(true));
}

#[test]
fn jit_bail_classifier_skips_admitted_memory_operations() {
    use rax_smir::ir::FunctionBuilder;
    use rax_smir::ir::Terminator;
    use rax_smir::ir::ops::OpKind;
    use rax_smir::ir::types::{
        Address, ArchReg, Avx10FP16Op, FpRoundMode, FunctionId, MemWidth, SignExtend, VReg,
        VecElementType, VecWidth, X86Reg,
    };

    let arch = |reg| VReg::Arch(ArchReg::X86(reg));
    let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
    builder.push_op(
        0x1000,
        OpKind::Load {
            dst: arch(X86Reg::Rax),
            addr: Address::Direct(arch(X86Reg::Rbx)),
            width: MemWidth::B8,
            sign: SignExtend::Zero,
        },
    );
    builder.push_op(
        0x1001,
        OpKind::VConflict {
            dst: arch(X86Reg::Zmm(1)),
            src: arch(X86Reg::Zmm(2)),
            mask: None,
            elem: VecElementType::I32,
            width: VecWidth::V512,
            zeroing: false,
        },
    );
    builder.push_op(
        0x1002,
        OpKind::VLeadingZeros {
            dst: arch(X86Reg::Zmm(10)),
            src: arch(X86Reg::Zmm(11)),
            mask: None,
            elem: VecElementType::I64,
            width: VecWidth::V512,
            zeroing: false,
        },
    );
    builder.push_op(
        0x1003,
        OpKind::VCvtFP32ToBF16 {
            dst: arch(X86Reg::Ymm(3)),
            src1: arch(X86Reg::Zmm(4)),
            src2: None,
            mask: None,
            width: VecWidth::V512,
            zeroing: false,
        },
    );
    builder.push_op(
        0x1004,
        OpKind::VFP16Arith {
            dst: arch(X86Reg::Zmm(5)),
            src1: arch(X86Reg::Zmm(6)),
            src2: arch(X86Reg::Zmm(7)),
            mask: None,
            op: Avx10FP16Op::Add,
            round: FpRoundMode::Dynamic,
            width: VecWidth::V512,
            lanes: 32,
            zeroing: false,
        },
    );
    builder.push_op(
        0x1005,
        OpKind::X86PermuteBytesWords {
            dst: arch(X86Reg::Zmm(12)),
            table1: arch(X86Reg::Zmm(13)),
            table2: None,
            indices: arch(X86Reg::Zmm(14)),
            mask: None,
            elem: VecElementType::I8,
            width: VecWidth::V512,
            overwrite_table: false,
            zeroing: false,
        },
    );
    builder.push_op(
        0x1006,
        OpKind::VCompress {
            dst: arch(X86Reg::Zmm(15)),
            src: arch(X86Reg::Zmm(16)),
            mask: None,
            elem: VecElementType::I32,
            width: VecWidth::V512,
            zeroing: false,
        },
    );
    builder.push_op(
        0x1007,
        OpKind::VExpand {
            dst: arch(X86Reg::Zmm(17)),
            src: arch(X86Reg::Zmm(18)),
            mask: None,
            elem: VecElementType::F64,
            width: VecWidth::V512,
            zeroing: false,
        },
    );
    builder.push_op(
        0x1008,
        OpKind::X86NarrowInt {
            dst: arch(X86Reg::Ymm(19)),
            src: arch(X86Reg::Zmm(20)),
            mask: None,
            src_elem: VecElementType::I16,
            dst_elem: VecElementType::I8,
            width: VecWidth::V512,
            mode: rax_smir::ir::types::X86NarrowMode::Truncate,
            zeroing: false,
        },
    );
    builder.push_op(
        0x1009,
        OpKind::VCvtBF16ToFP32 {
            dst: arch(X86Reg::Zmm(8)),
            src: arch(X86Reg::Zmm(9)),
            width: VecWidth::V512,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let func = builder.finish();
    let exits = std::collections::HashMap::new();

    assert_eq!(jit_classify_bail(&func, &exits, false), "Load");
    assert_eq!(jit_classify_bail(&func, &exits, true), "VCvtBF16ToFP32");
}

#[cfg(feature = "debug")]
#[test]
fn debugger_active_disables_jit_sampling() {
    let mut vcpu = test_vcpu();
    vcpu.regs.rip = 0x80;
    vcpu.jit_hot.insert(0x80, 7);

    vcpu.set_debugger_active(true);
    assert!(
        vcpu.jit_hot.is_empty(),
        "entering debugger mode should drop pending JIT hotness state"
    );
    assert!(vcpu.jit_disabled_for_debugger());

    vcpu.jit_hot.insert(0x80, 7);
    vcpu.jit_sample_backedge(0x100);
    assert_eq!(
        vcpu.jit_hot.get(&0x80),
        Some(&7),
        "debugger mode must not sample or promote JIT regions"
    );
    assert!(
        !vcpu.jit_try_block().unwrap(),
        "explicit JIT execution must be disabled while a debugger is active"
    );
    assert!(
        vcpu.jit_compile_region().unwrap().is_none(),
        "explicit JIT compilation must be disabled while a debugger is active"
    );
}

#[test]
fn jit_backward_native_exit_edges_marks_only_internal_back_edges() {
    use rax_smir::ir::types::{BlockId, FunctionId, VReg};
    use rax_smir::ir::{SmirBlock, SmirFunction, Terminator, TrapKind};
    use std::collections::HashMap;

    let entry = BlockId(0);
    let body = BlockId(1);
    let self_loop = BlockId(2);
    let exit = BlockId(3);

    let mut func = SmirFunction::new(FunctionId(0), entry, 0x1000);

    let mut entry_block = SmirBlock::new(entry, 0x1000);
    entry_block.set_terminator(Terminator::Branch { target: body });
    func.add_block(entry_block);

    let mut body_block = SmirBlock::new(body, 0x1010);
    body_block.set_terminator(Terminator::CondBranch {
        cond: VReg::virt(0),
        true_target: entry,
        false_target: self_loop,
    });
    func.add_block(body_block);

    let mut self_loop_block = SmirBlock::new(self_loop, 0x1020);
    self_loop_block.set_terminator(Terminator::CondBranch {
        cond: VReg::virt(1),
        true_target: self_loop,
        false_target: exit,
    });
    func.add_block(self_loop_block);

    let mut exit_block = SmirBlock::new(exit, 0x1030);
    exit_block.set_terminator(Terminator::Trap {
        kind: TrapKind::Halt,
    });
    func.add_block(exit_block);

    let mut exits = HashMap::new();
    exits.insert(exit, 0x1030);

    let edges = X86_64Vcpu::jit_backward_native_exit_edges(&func, &exits);

    assert_eq!(edges.len(), 2);
    assert_eq!(edges.get(&(body, entry)), Some(&0x1000));
    assert_eq!(edges.get(&(self_loop, self_loop)), Some(&0x1020));
    assert!(!edges.contains_key(&(entry, body)));
    assert!(!edges.contains_key(&(body, self_loop)));
    assert!(!edges.contains_key(&(self_loop, exit)));
}

#[test]
fn jit_backward_edge_detection_uses_post_merge_terminator_pc() {
    use rax_smir::ir::types::{BlockId, FunctionId, VReg};
    use rax_smir::ir::{SmirBlock, SmirFunction, Terminator};
    use std::collections::HashMap;

    let merged = BlockId(0);
    let loop_target = BlockId(1);
    let exit = BlockId(2);
    let mut function = SmirFunction::new(FunctionId(0), merged, 0x1000);

    // Model O2's forward merge: the block retains entry PC 1000h, but its
    // appended loop-body terminator is at 1020h and branches to 1010h.
    let mut merged_block = SmirBlock::new(merged, 0x1000);
    merged_block.push_op(rax_smir::ir::ops::SmirOp::new(
        rax_smir::ir::types::OpId(0),
        0x1020,
        rax_smir::ir::ops::OpKind::Nop,
    ));
    merged_block.set_terminator(Terminator::CondBranch {
        cond: VReg::virt(0),
        true_target: loop_target,
        false_target: exit,
    });
    function.add_block(merged_block);

    let mut target_block = SmirBlock::new(loop_target, 0x1010);
    target_block.set_terminator(Terminator::Branch { target: merged });
    function.add_block(target_block);

    let mut exit_block = SmirBlock::new(exit, 0x1030);
    exit_block.set_terminator(Terminator::Return { values: Vec::new() });
    function.add_block(exit_block);

    let exits = HashMap::from([(exit, 0x1030)]);
    let edges = X86_64Vcpu::jit_backward_native_exit_edges(&function, &exits);

    assert_eq!(edges.get(&(merged, loop_target)), Some(&0x1010));
}

#[test]
fn jit_backward_edge_detection_keeps_equal_pc_fallthrough_internal() {
    use rax_smir::ir::types::{BlockId, FunctionId, OpId, VReg};
    use rax_smir::ir::{SmirBlock, SmirFunction, Terminator};
    use std::collections::HashMap;

    let entry = BlockId(0);
    let fallthrough = BlockId(1);
    let exit = BlockId(2);
    let mut function = SmirFunction::new(FunctionId(0), entry, 0x1000);

    let mut entry_block = SmirBlock::new(entry, 0x1000);
    entry_block.push_op(rax_smir::ir::ops::SmirOp::new(
        OpId(0),
        0x1010,
        rax_smir::ir::ops::OpKind::Nop,
    ));
    entry_block.set_terminator(Terminator::CondBranch {
        cond: VReg::virt(0),
        true_target: exit,
        false_target: fallthrough,
    });
    function.add_block(entry_block);

    let mut fallthrough_block = SmirBlock::new(fallthrough, 0x1010);
    fallthrough_block.set_terminator(Terminator::Return { values: Vec::new() });
    function.add_block(fallthrough_block);

    let mut exit_block = SmirBlock::new(exit, 0x1020);
    exit_block.set_terminator(Terminator::Return { values: Vec::new() });
    function.add_block(exit_block);

    let exits = HashMap::from([(exit, 0x1020)]);
    let edges = X86_64Vcpu::jit_backward_native_exit_edges(&function, &exits);

    assert!(!edges.contains_key(&(entry, fallthrough)));
}

#[cfg(unix)]
#[test]
fn jit_crash_cleanup_restores_terminal_raw_state() {
    rax_host::terminal::assert_terminal_restored(jit_crash_cleanup);
}
