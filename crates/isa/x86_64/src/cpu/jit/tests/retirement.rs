//! Dynamic retirement through the actual public native execution path.
use super::*;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

fn cpu(code: &[u8]) -> X86_64Vcpu {
    let memory =
        Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x10000)]).unwrap());
    memory.write_slice(code, GuestAddress(0x100)).unwrap();
    let mut cpu = X86_64Vcpu::new(0, memory);
    cpu.regs.rip = 0x100;
    cpu.regs.rsp = 0x7000;
    cpu.regs.rflags = 2;
    cpu.sregs.cr0 = 1;
    cpu.sregs.efer = 1 << 10;
    cpu.sregs.cs.base = 0;
    cpu.sregs.cs.l = true;
    #[cfg(target_arch = "x86_64")]
    {
        cpu.set_jit_call(false);
        cpu.set_jit_mem(false);
    }
    cpu
}

#[cfg(target_arch = "x86_64")]
#[test]
fn public_native_loop_counts_nops_and_every_dynamic_branch_once() {
    // NOP; NOP; MOV ECX,3; again: INC EBX; DEC ECX; JNZ again; HLT.
    for start in [0, 7, u64::MAX - 5] {
        let mut cpu = cpu(&[
            0x90, 0x90, 0xb9, 3, 0, 0, 0, 0xff, 0xc3, 0xff, 0xc9, 0x75, 0xfa, 0xf4,
        ]);
        cpu.insn_count = start;
        assert!(cpu.jit_try_block().unwrap());
        assert_eq!(cpu.regs.rip, 0x10d);
        assert_eq!(cpu.regs.rbx, 3);
        assert_eq!(cpu.insn_count, start.wrapping_add(12));
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn native_frame_retirement_matches_direct_execution_at_both_loop_exits() {
    // INC EBX; DEC ECX; JNZ back to INC; HLT.
    let code = [0xff, 0xc3, 0xff, 0xc9, 0x75, 0xfa, 0xf4];
    for (budget, iterations, expected_pc) in [(1, 1, 0x100), (3, 3, 0x100), (8, 5, 0x106)] {
        let mut native = cpu(&code);
        let mut direct = cpu(&code);
        for vcpu in [&mut native, &mut direct] {
            vcpu.regs.rbx = 0x7fff_fffe;
            vcpu.regs.rcx = 5;
            vcpu.regs.rflags |= flags::bits::CF;
            vcpu.insn_count = u64::MAX - 2;
        }
        let region = native
            .jit_compile_region_with_edge_exits(true)
            .unwrap()
            .expect("native scalar loop");
        native.jit_run_region_native_with_budget(&region, budget);
        for _ in 0..(iterations * 3) {
            assert!(direct.step().unwrap().is_none());
        }
        let native_regs = native.get_regs().unwrap();
        let direct_regs = direct.get_regs().unwrap();
        assert_eq!(native_regs.rip, expected_pc);
        assert_eq!(native_regs.rip, direct_regs.rip);
        assert_eq!(native_regs.rbx, direct_regs.rbx);
        assert_eq!(native_regs.rcx, direct_regs.rcx);
        assert_eq!(native_regs.rflags, direct_regs.rflags);
        assert_eq!(native.insn_count, direct.insn_count);
        assert_eq!(
            native.jit_guest_regs_pool.last().unwrap().loop_budget,
            budget - (iterations - 1)
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn faulting_native_load_counts_only_the_completed_prefix() {
    let mut cpu = cpu(&[0x90, 0x8b, 0x03, 0xf4]);
    cpu.regs.rbx = 0x20000;
    cpu.set_jit_mem(true);
    assert!(cpu.jit_try_block().unwrap());
    assert_eq!(cpu.regs.rip, 0x101);
    assert_eq!(cpu.insn_count, 1);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn native_call_and_interpreted_callee_contribute_once() {
    let mut cpu = cpu(&[
        0xff, 0xc3, 0xe8, 3, 0, 0, 0, 0xff, 0xc1, 0xf4, 0xff, 0xc2, 0xc3,
    ]);
    cpu.set_jit_call(true);
    cpu.set_jit_chained_calls(false);
    assert!(cpu.jit_try_block().unwrap());
    assert_eq!(cpu.regs.rip, 0x109);
    assert_eq!((cpu.regs.rbx, cpu.regs.rcx, cpu.regs.rdx), (1, 1, 1));
    assert_eq!(cpu.insn_count, 5);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn failed_call_push_does_not_retire_the_call() {
    let mut cpu = cpu(&[0x90, 0xe8, 2, 0, 0, 0, 0x90, 0xf4, 0xc3]);
    cpu.regs.rsp = 0;
    cpu.set_jit_call(true);
    cpu.set_jit_chained_calls(false);
    assert!(cpu.jit_try_block().unwrap());
    assert_eq!(cpu.regs.rip, 0x101);
    assert_eq!(cpu.regs.rsp, 0);
    assert_eq!(cpu.insn_count, 1);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn successful_control_exit_counts_the_native_prefix_and_instruction() {
    // CLI at CPL 3 with IOPL 3 leaves the region.
    let mut cpu = cpu(&[0x90, 0xfa, 0x90, 0xf4]);
    cpu.sregs.cs.selector = 3;
    cpu.regs.rflags |= flags::bits::IF | flags::bits::IOPL_MASK;
    assert!(cpu.jit_try_block().unwrap());
    assert_eq!(cpu.regs.rip, 0x102);
    assert_eq!(cpu.insn_count, 2);
    assert_eq!(cpu.regs.rflags & flags::bits::IF, 0);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn callee_exit_clears_active_host_region_and_keeps_one_deferred_exit() {
    let mut cpu = cpu(&[0xff, 0xc3, 0xe8, 3, 0, 0, 0, 0xff, 0xc1, 0xf4, 0xf4]);
    cpu.set_jit_call(true);
    cpu.set_jit_chained_calls(false);
    assert!(cpu.jit_try_block().unwrap());
    assert_eq!(cpu.regs.rip, 0x10b);
    assert_eq!(cpu.insn_count, 3);
    assert!(cpu.jit_active_source_range.is_none());
    assert!(!cpu.jit_active_region_stale);
    assert!(matches!(cpu.step_insn().unwrap(), Some(VcpuExit::Hlt)));
    assert_eq!(cpu.insn_count, 3);
    assert!(cpu.jit_callout_exit.is_none());
}

#[cfg(target_arch = "x86_64")]
#[test]
fn verifier_replay_preserves_the_single_native_retirement_total() {
    let mut cpu = cpu(&[0x90, 0x83, 0xc3, 1, 0xf4]);
    cpu.insn_count = 7;
    let region = cpu
        .jit_compile_region()
        .unwrap()
        .expect("native scalar admission");
    cpu.jit_run_region_verified(&region);
    assert_eq!(cpu.regs.rip, 0x104);
    assert_eq!(cpu.regs.rbx, 1);
    assert_eq!(cpu.insn_count, 9);
}

// AArch64-specific retirement fixtures.
#[cfg(target_arch = "aarch64")]
#[test]
fn aarch64_native_loop_counts_nops_and_every_dynamic_branch_once() {
    // NOP; NOP; MOV ECX,3; again: INC EBX; DEC ECX; JNZ again; HLT. The HLT
    // leaves the region through the interpreter and does not retire here.
    for start in [0, 7, u64::MAX - 5] {
        let mut cpu = cpu(&[
            0x90, 0x90, 0xb9, 3, 0, 0, 0, 0xff, 0xc3, 0xff, 0xc9, 0x75, 0xfa, 0xf4,
        ]);
        cpu.insn_count = start;
        let region = cpu.jit_compile_region().unwrap().expect("scalar loop");
        cpu.jit_run_region_with_budget(&region, 8);
        assert_eq!(cpu.regs.rip, 0x10d);
        assert_eq!(cpu.regs.rbx, 3);
        assert_eq!(cpu.insn_count, start.wrapping_add(12));
        // DEC leaves CF as it was and sets ZF and PF for the final zero.
        assert_eq!(cpu.regs.rflags, 2 | flags::bits::ZF | flags::bits::PF);
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn aarch64_loop_stops_at_a_backward_edge_after_its_budget() {
    // INC EBX; DEC ECX; JNZ back to INC; HLT.
    let code = [0xff, 0xc3, 0xff, 0xc9, 0x75, 0xfa, 0xf4];
    for (budget, iterations, expected_pc) in [(1, 1, 0x100), (3, 3, 0x100), (8, 5, 0x106)] {
        let mut native = cpu(&code);
        let mut direct = cpu(&code);
        for vcpu in [&mut native, &mut direct] {
            vcpu.regs.rbx = 0x7fff_fffe;
            vcpu.regs.rcx = 5;
            vcpu.regs.rflags |= flags::bits::CF;
            vcpu.insn_count = u64::MAX - 2;
        }
        let region = native
            .jit_compile_region_with_edge_exits(true)
            .unwrap()
            .expect("native scalar loop");
        native.jit_run_region_native_with_budget(&region, budget);
        for _ in 0..(iterations * 3) {
            assert!(direct.step().unwrap().is_none());
        }
        let native_regs = native.get_regs().unwrap();
        let direct_regs = direct.get_regs().unwrap();
        assert_eq!(native_regs.rip, expected_pc);
        assert_eq!(native_regs.rip, direct_regs.rip);
        assert_eq!(native_regs.rbx, direct_regs.rbx);
        assert_eq!(native_regs.rcx, direct_regs.rcx);
        assert_eq!(native_regs.rflags, direct_regs.rflags);
        assert_eq!(native.insn_count, direct.insn_count);
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn aarch64_native_loop_counts_nf_arithmetic_once() {
    // NOP; NOP; MOV ECX,3; loop: {nf} INC RBX; {nf} DEC RCX;
    // BLSI RDX,RCX; JNZ loop; HLT.
    let code = [
        0x90, 0x90, 0xb9, 3, 0, 0, 0, 0x62, 0xf4, 0xfc, 0x0c, 0xff, 0xc3, 0x62, 0xf4, 0xfc, 0x0c,
        0xff, 0xc9, 0xc4, 0xe2, 0xe8, 0xf3, 0xd9, 0x75, 0xed, 0xf4,
    ];
    for start in [0, 7, u64::MAX - 5] {
        let mut cpu = cpu(&code);
        cpu.set_apx_enabled(true);
        cpu.insn_count = start;
        let region = cpu.jit_compile_region().unwrap().expect("scalar loop");
        cpu.jit_run_region_with_budget(&region, 8);
        assert_eq!(cpu.regs.rip, 0x11a);
        assert_eq!(cpu.regs.rbx, 3);
        assert_eq!(cpu.regs.rcx, 0);
        assert_eq!(cpu.insn_count, start.wrapping_add(15));
    }
}
