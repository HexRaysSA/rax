//! Track F end-to-end JIT runtime tests:
//! - F1: Full-system `run_retirement_budget` exact bounded native JIT + `TimingContext`
//! - F3: JIT-aware `rax_jit_call` callee promotion, nested SMC invalidation, and `return_pc` guard
//! - F4: Bounded multi-iteration `loop_budget`, 4 KiB cross-page lift window,
//!       forward-target hotness promotion, system-mode `TF`/`DR7` bypass, and
//!       `VCpu::set_state()` JIT cache invalidation.

use super::*;
use rax::vm::timing::{ClockMode, TimingContext};
use rax::vm::vcpu::{CpuState, RetirementStop};

fn make_long_mode_vcpu(code: &[u8], entry: u64, rsp: u64) -> (X86_64Vcpu, Arc<GuestMemoryMmap>) {
    let region = MmapRegion::new(MEM_SIZE as usize).unwrap();
    let guest_region = GuestRegionMmap::new(region, GuestAddress(0)).unwrap();
    let memory = Arc::new(GuestMemoryMmap::from_regions(vec![guest_region]).unwrap());
    memory.write_slice(code, GuestAddress(entry)).unwrap();

    let mut regs = Registers::default();
    regs.rip = entry;
    regs.rsp = rsp;
    regs.rflags = 0x2;

    let mut sregs = SystemRegisters::default();
    sregs.cr0 = 0x21; // PE | NE
    sregs.cr4 = 0x620; // PAE | OSFXSR | OSXMMEXCPT
    sregs.efer = 0x500; // LME | LMA
    sregs.cs.selector = 0x08;
    sregs.cs.l = true;
    sregs.cs.present = true;
    sregs.cs.s = true;
    sregs.cs.type_ = 0xB;
    sregs.ss.selector = 0x10;
    sregs.ss.present = true;
    sregs.ss.s = true;
    sregs.ss.type_ = 0x3;

    let mut vcpu = X86_64Vcpu::new(0, memory.clone());
    vcpu.set_regs(&regs).unwrap();
    vcpu.set_sregs(&sregs).unwrap();
    vcpu.set_jit_mem(true);
    vcpu.set_jit_call(true);
    (vcpu, memory)
}

fn step_direct_to_hlt(cpu: &mut X86_64Vcpu, max_steps: u64) {
    for _ in 0..max_steps {
        match cpu.step_with_faults().expect("direct step") {
            Some(VcpuExit::Hlt) => return,
            Some(other) => panic!("unexpected direct exit: {other:?}"),
            None => {}
        }
    }
    panic!("direct execution did not reach HLT within {max_steps} steps");
}

fn run_to_hlt(cpu: &mut X86_64Vcpu, hlt_end_pc: u64) {
    for _ in 0..10_000 {
        let exit = cpu.run().expect("jit run");
        assert!(matches!(exit, VcpuExit::Hlt), "unexpected exit: {exit:?}");
        if cpu.current_pc() == hlt_end_pc {
            return;
        }
    }
    panic!(
        "JIT execution did not reach HLT end PC {hlt_end_pc:#x} (stuck at {:#x})",
        cpu.current_pc()
    );
}

#[test]
fn run_retirement_budget_promotes_natively_and_never_overshoots_exact_budget() {
    // 0x2000:
    //   xor eax, eax           (31 C0)       [2]
    //   mov ecx, 2000          (B9 D0 07 00 00) [5]
    // loop @ 0x2007:
    //   add eax, 3             (83 C0 03)    [3]
    //   dec rcx                (48 FF C9)    [3]
    //   jnz loop               (75 F8)       [2]
    //   hlt                    (F4)          [1]
    let code = [
        0x31, 0xC0, // xor eax, eax
        0xB9, 0xD0, 0x07, 0x00, 0x00, // mov ecx, 2000
        0x83, 0xC0, 0x03, // add eax, 3
        0x48, 0xFF, 0xC9, // dec rcx
        0x75, 0xF8, // jnz -8
        0xF4, // hlt
    ];

    let (mut direct, _) = make_long_mode_vcpu(&code, 0x2000, 0x8000);
    step_direct_to_hlt(&mut direct, 20_000);

    let (mut jit, _) = make_long_mode_vcpu(&code, 0x2000, 0x8000);
    let clock = Arc::new(TimingContext::with_mode(ClockMode::Retired));
    let _guard = clock.enter();

    let budgets = [1u64, 7, 13, 300, 1000, 5000, 1000, 1000];
    let mut total_retired = 0u64;
    let mut halted = false;
    for &budget in budgets.iter().cycle().take(32) {
        let run = jit.run_retirement_budget(budget).expect("budgeted run");
        assert!(
            run.retired <= budget,
            "run_retirement_budget overshot: retired={} > budget={budget}",
            run.retired
        );
        total_retired += run.retired;
        assert_eq!(clock.retirement_count(), Some(total_retired));
        match run.stop {
            RetirementStop::BudgetExhausted => {
                assert_eq!(
                    run.retired, budget,
                    "BudgetExhausted must retire exact budget"
                );
            }
            RetirementStop::Exit(VcpuExit::Hlt) => {
                halted = true;
                break;
            }
            other => panic!("unexpected stop: {other:?}"),
        }
    }

    assert!(halted, "budgeted execution must reach HLT");
    assert!(
        jit.jit_region_count() >= 1,
        "hot loop in run_retirement_budget must promote to native JIT"
    );
    let dregs = direct.get_regs().unwrap();
    let jregs = jit.get_regs().unwrap();
    assert_eq!(jregs.rax, 6000);
    assert_eq!(jregs.rax, dregs.rax);
    assert_eq!(jregs.rcx, dregs.rcx);
    assert_eq!(jregs.rflags, dregs.rflags);
    assert_eq!(jregs.rip, dregs.rip);
    assert_eq!(jit.instruction_count(), direct.instruction_count());
    assert_eq!(total_retired, direct.instruction_count());
}

#[test]
fn jit_aware_callout_promotes_hot_callee_and_enforces_nested_smc_and_return_pc() {
    // Part A: Hot caller loop calls a hot callee loop 200 times.
    // Caller @ 0x2000:
    //   xor eax, eax         (31 C0)
    //   mov ebx, 200         (BB C8 00 00 00)
    // caller_loop @ 0x2007:
    //   call 0x3000          (E8 F4 0F 00 00)  ; 0x3000 - 0x200C = 0x0FF4
    //   dec ebx              (FF CB)
    //   jnz caller_loop      (75 F7)           ; 0x2007 - 0x2010 = -9 = 0xF7
    //   hlt                  (F4)
    // Callee @ 0x3000:
    //   mov ecx, 80          (B9 50 00 00 00)
    // callee_loop @ 0x3005:
    //   add eax, 1           (83 C0 01)
    //   dec ecx              (FF C9)
    //   jnz callee_loop      (75 F9)           ; 0x3005 - 0x300C = -7 = 0xF9
    //   ret                  (C3)
    let caller = [
        0x31, 0xC0, // xor eax, eax
        0xBB, 0xC8, 0x00, 0x00, 0x00, // mov ebx, 200
        0xE8, 0xF4, 0x0F, 0x00, 0x00, // call 0x3000
        0xFF, 0xCB, // dec ebx
        0x75, 0xF7, // jnz 0x2007
        0xF4, // hlt
    ];
    let callee = [
        0xB9, 0x50, 0x00, 0x00, 0x00, // mov ecx, 80
        0x83, 0xC0, 0x01, // add eax, 1
        0xFF, 0xC9, // dec ecx
        0x75, 0xF9, // jnz 0x3005
        0xC3, // ret
    ];

    let (mut direct, dmem) = make_long_mode_vcpu(&caller, 0x2000, 0x8000);
    dmem.write_slice(&callee, GuestAddress(0x3000)).unwrap();
    step_direct_to_hlt(&mut direct, 200_000);

    let (mut jit, jmem) = make_long_mode_vcpu(&caller, 0x2000, 0x8000);
    jmem.write_slice(&callee, GuestAddress(0x3000)).unwrap();
    run_to_hlt(&mut jit, 0x2000 + caller.len() as u64);

    assert!(
        jit.jit_region_count() >= 2,
        "both caller and hot callee must compile to native JIT regions (got {})",
        jit.jit_region_count()
    );
    let dregs = direct.get_regs().unwrap();
    let jregs = jit.get_regs().unwrap();
    assert_eq!(jregs.rax, 16_000);
    assert_eq!(jregs.rax, dregs.rax);
    assert_eq!(jregs.rbx, dregs.rbx);
    assert_eq!(jregs.rcx, dregs.rcx);
    assert_eq!(jregs.rsp, dregs.rsp);
    assert_eq!(jregs.rflags, dregs.rflags);
    assert_eq!(jit.instruction_count(), direct.instruction_count());

    // Part B: Nested SMC — BOTH caller (page 0x2000) and callee (page 0x3000)
    // promote into `jit_cache`. On the final iteration (`ebx == 1`), the callee
    // patches caller's post-call immediate (`0x11` -> `0x77`) inside caller's
    // active native region before returning; outer caller MUST detect outer
    // frame staleness, deopt from `rax_jit_call`, and execute `mov eax, 0x77`.
    // Caller @ 0x2000:
    //   mov ebx, 80          (BB 50 00 00 00)         [5]
    // loop @ 0x2005:
    //   call 0x3000          (E8 F6 0F 00 00)         [5]  (0x3000 - 0x200A = 0x0FF6)
    //   mov eax, 0x11        (B8 11 00 00 00)         [5]  (0x200A; imm byte @ 0x200B)
    //   dec ebx              (FF CB)                  [2]  (0x200F)
    //   jnz loop             (75 F2)                  [2]  (0x2005 - 0x2013 = -14 = 0xF2)
    //   hlt                  (F4)                     [1]
    // Callee @ 0x3000:
    //   mov ecx, 80          (B9 50 00 00 00)         [5]
    // inner @ 0x3005:
    //   dec ecx              (FF C9)                  [2]
    //   jnz inner            (75 FC)                  [2]  (0x3005 - 0x3009 = -4 = 0xFC)
    //   cmp ebx, 1           (83 FB 01)               [3]  (0x3009)
    //   jne done             (75 07)                  [2]  (0x300C..0x300E -> skip 7 B to 0x3015)
    //   mov byte [0x200B], 0x77 (C6 05 F1 EF FF FF 77)[7]  (0x300E..0x3015; 0x200B - 0x3015 = -0x100A = 0xFFFF_EFF6 -> wait: verify offset!)
    // done @ 0x3015:
    //   ret                  (C3)                     [1]
    let patch_rel = (0x200Bi64 - 0x3015i64) as i32;
    let smc_caller = [
        0xBB, 0x50, 0x00, 0x00, 0x00, // mov ebx, 80
        0xE8, 0xF6, 0x0F, 0x00, 0x00, // call 0x3000
        0xB8, 0x11, 0x00, 0x00, 0x00, // mov eax, 0x11 (imm @ 0x200B)
        0xFF, 0xCB, // dec ebx
        0x75, 0xF2, // jnz 0x2005
        0xF4, // hlt
    ];
    let mut smc_callee = vec![
        0xB9, 0x50, 0x00, 0x00, 0x00, // mov ecx, 80
        0xFF, 0xC9, // dec ecx
        0x75, 0xFC, // jnz 0x3005
        0x83, 0xFB, 0x01, // cmp ebx, 1
        0x75, 0x07, // jne 0x3015
        0xC6, 0x05, // mov byte [rip + patch_rel], 0x77
    ];
    smc_callee.extend_from_slice(&patch_rel.to_le_bytes());
    smc_callee.push(0x77);
    smc_callee.push(0xC3); // ret
    let (mut smc_cpu, smc_mem) = make_long_mode_vcpu(&smc_caller, 0x2000, 0x8000);
    smc_mem
        .write_slice(&smc_callee, GuestAddress(0x3000))
        .unwrap();
    run_to_hlt(&mut smc_cpu, 0x2000 + smc_caller.len() as u64);
    assert_eq!(
        smc_cpu.get_regs().unwrap().rax,
        0x77,
        "outer caller must deopt on nested callee SMC and observe patched 0x77"
    );

    // Part C: Unconventional callee that jumps directly to caller's `return_pc`
    // without `RET` must not execute post-call instructions twice.
    // Caller @ 0x2000:
    //   mov ebx, 100         (BB 64 00 00 00)
    // loop @ 0x2005:
    //   call 0x2015          (E8 0B 00 00 00)  ; return_pc = 0x200A
    //   add eax, 1           (83 C0 01)        ; 0x200A
    //   dec ebx              (FF CB)           ; 0x200D
    //   jnz loop             (75 F4)           ; 0x2005 - 0x2011 = -12 = 0xF4
    //   hlt                  (F4)              ; 0x2011
    //   nop; nop; nop        (90 90 90)
    // Callee @ 0x2015:
    //   add rsp, 8           (48 83 C4 08)     ; discard return address
    //   add eax, 10          (83 C0 0A)
    //   jmp 0x200A           (EB EC)           ; 0x200A - 0x201E = -20 = 0xEC
    let direct_jmp_code = [
        0xBB, 0x64, 0x00, 0x00, 0x00, // mov ebx, 100
        0xE8, 0x0B, 0x00, 0x00, 0x00, // call 0x2015 (return_pc=0x200A)
        0x83, 0xC0, 0x01, // add eax, 1
        0xFF, 0xCB, // dec ebx
        0x75, 0xF4, // jnz 0x2005
        0xF4, // hlt
        0x90, 0x90, 0x90, // pad to 0x2015
        0x48, 0x83, 0xC4, 0x08, // add rsp, 8
        0x83, 0xC0, 0x0A, // add eax, 10
        0xEB, 0xEC, // jmp 0x200A
    ];
    let (mut direct_jmp, _) = make_long_mode_vcpu(&direct_jmp_code, 0x2000, 0x8000);
    step_direct_to_hlt(&mut direct_jmp, 20_000);
    let (mut jit_jmp, _) = make_long_mode_vcpu(&direct_jmp_code, 0x2000, 0x8000);
    run_to_hlt(&mut jit_jmp, 0x2012);
    assert_eq!(jit_jmp.get_regs().unwrap().rax, 1100);
    assert_eq!(
        jit_jmp.get_regs().unwrap().rax,
        direct_jmp.get_regs().unwrap().rax
    );
    assert_eq!(jit_jmp.instruction_count(), direct_jmp.instruction_count());
}

#[test]
fn bounded_multi_iteration_loop_budget_and_4kib_cross_page_window_match_direct() {
    // Part A: 10,000-iteration loop crossing multiple `JIT_DEFAULT_LOOP_BUDGET`
    // (4096) slices must match direct execution in registers, flags, memory,
    // and exact instruction count.
    //   xor eax, eax                 (31 C0)
    //   mov ecx, 10000               (B9 10 27 00 00)
    //   mov rdx, 0x4000              (BA 00 40 00 00)
    // loop @ 0x200C:
    //   add eax, ecx                 (01 C8)
    //   mov [rdx], eax               (89 02)
    //   dec ecx                      (FF C9)
    //   jnz loop                     (75 F8)
    //   hlt                          (F4)
    let loop_code = [
        0x31, 0xC0, // xor eax, eax
        0xB9, 0x10, 0x27, 0x00, 0x00, // mov ecx, 10000
        0xBA, 0x00, 0x40, 0x00, 0x00, // mov edx, 0x4000
        0x01, 0xC8, // add eax, ecx
        0x89, 0x02, // mov [rdx], eax
        0xFF, 0xC9, // dec ecx
        0x75, 0xF8, // jnz -8
        0xF4, // hlt
    ];
    let (mut direct, dmem) = make_long_mode_vcpu(&loop_code, 0x2000, 0x8000);
    step_direct_to_hlt(&mut direct, 100_000);

    let (mut jit, jmem) = make_long_mode_vcpu(&loop_code, 0x2000, 0x8000);
    run_to_hlt(&mut jit, 0x2000 + loop_code.len() as u64);
    assert!(jit.jit_region_count() >= 1);

    let dregs = direct.get_regs().unwrap();
    let jregs = jit.get_regs().unwrap();
    let expected_sum = (10_000u64 * 10_001) / 2;
    assert_eq!(jregs.rax, expected_sum);
    assert_eq!(jregs.rax, dregs.rax);
    assert_eq!(jregs.rcx, dregs.rcx);
    assert_eq!(jregs.rflags, dregs.rflags);
    assert_eq!(jit.instruction_count(), direct.instruction_count());
    assert_eq!(
        u32::from_le(jmem.read_obj::<u32>(GuestAddress(0x4000)).unwrap()),
        u32::from_le(dmem.read_obj::<u32>(GuestAddress(0x4000)).unwrap())
    );

    // Part B: 4 KiB cross-page lift window — 230 consecutive `add eax, 1`
    // instructions (690 bytes > old 512 B window) starting at 0x2F00 and
    // crossing into page 0x3000 must compile and execute as ONE native region.
    let mut wide_code = Vec::with_capacity(230 * 3 + 1);
    for _ in 0..230 {
        wide_code.extend_from_slice(&[0x83, 0xC0, 0x01]); // add eax, 1
    }
    wide_code.push(0xF4); // hlt

    let (mut wide_cpu, _) = make_long_mode_vcpu(&wide_code, 0x2F00, 0x8000);
    assert!(
        wide_cpu.jit_try_block().unwrap(),
        "690-byte cross-page region must compile inside the 4 KiB lift window"
    );
    let wregs = wide_cpu.get_regs().unwrap();
    assert_eq!(wregs.rax, 230);
    assert_eq!(wregs.rip, 0x2F00 + 230 * 3);
    assert_eq!(wide_cpu.instruction_count(), 230);
}

#[test]
fn forward_target_hotness_system_tf_dr7_bypass_and_set_state_invalidation() {
    // Part A: Straight-line forward target at 0x3000 (no backward edges inside)
    // called 150 times from 0x2000 promotes via forward-target hotness sampling.
    // Driver @ 0x2000:
    //   mov ebx, 150         (BB 96 00 00 00)
    // loop @ 0x2005:
    //   call 0x3000          (E8 F6 0F 00 00) ; 0x3000 - 0x200A = 0x0FF6
    //   dec ebx              (FF CB)
    //   jnz loop             (75 F7)
    //   hlt                  (F4)
    // Straight-line leaf @ 0x3000:
    //   add eax, 5           (83 C0 05)
    //   add eax, 7           (83 C0 07)
    //   ret                  (C3)
    let driver = [
        0xBB, 0x96, 0x00, 0x00, 0x00, // mov ebx, 150
        0xE8, 0xF6, 0x0F, 0x00, 0x00, // call 0x3000
        0xFF, 0xCB, // dec ebx
        0x75, 0xF7, // jnz 0x2005
        0xF4, // hlt
    ];
    let leaf = [
        0x83, 0xC0, 0x05, // add eax, 5
        0x83, 0xC0, 0x07, // add eax, 7
        0xC3, // ret
    ];
    let (mut fwd_cpu, fwd_mem) = make_long_mode_vcpu(&driver, 0x2000, 0x8000);
    fwd_mem.write_slice(&leaf, GuestAddress(0x3000)).unwrap();
    // Disable lift-through-calls on the caller so the forward CALL at 0x2005
    // executes through the main loop and feeds forward-target sampling at 0x3000.
    fwd_cpu.set_jit_call(false);
    run_to_hlt(&mut fwd_cpu, 0x2000 + driver.len() as u64);
    assert_eq!(fwd_cpu.get_regs().unwrap().rax, 150 * 12);
    assert!(
        fwd_cpu.jit_region_count() >= 1,
        "forward straight-line leaf target must promote to native JIT"
    );

    // Part B: System-mode RFLAGS.TF and DR7[7:0] must bypass JIT admission.
    let simple = [0x83, 0xC0, 0x01, 0xF4]; // add eax, 1; hlt
    let (mut dbg_cpu, _) = make_long_mode_vcpu(&simple, 0x2000, 0x8000);
    let mut regs = dbg_cpu.get_regs().unwrap();
    regs.rflags |= 1 << 8; // TF=1
    dbg_cpu.set_regs(&regs).unwrap();
    assert!(
        !dbg_cpu.jit_try_block().unwrap(),
        "system-mode RFLAGS.TF must disable native JIT"
    );
    regs.rflags &= !(1 << 8);
    dbg_cpu.set_regs(&regs).unwrap();

    let mut sregs = dbg_cpu.get_sregs().unwrap();
    sregs.dr7 = 0x401; // L0 enabled
    dbg_cpu.set_sregs(&sregs).unwrap();
    assert!(
        !dbg_cpu.jit_try_block().unwrap(),
        "system-mode DR7 hardware breakpoint enable must disable native JIT"
    );
    sregs.dr7 = 0x400; // cleared
    dbg_cpu.set_sregs(&sregs).unwrap();
    assert!(
        dbg_cpu.jit_try_block().unwrap(),
        "clearing TF and DR7 must re-enable native JIT"
    );
    assert_eq!(dbg_cpu.get_regs().unwrap().rax, 1);

    // Part C: `VCpu::set_state()` must invalidate cached native JIT regions so
    // externally rewritten guest RAM is never shadowed by a stale region.
    let v1 = [
        0xB9, 0x50, 0x00, 0x00, 0x00, // mov ecx, 80
        0xB8, 0x11, 0x00, 0x00, 0x00, // mov eax, 0x11
        0xFF, 0xC9, // dec ecx
        0x75, 0xF7, // jnz 0x2005
        0xF4, // hlt
    ];
    let (mut state_cpu, state_mem) = make_long_mode_vcpu(&v1, 0x2000, 0x8000);
    run_to_hlt(&mut state_cpu, 0x2000 + v1.len() as u64);
    assert_eq!(state_cpu.get_regs().unwrap().rax, 0x11);
    assert!(state_cpu.jit_region_count() >= 1);

    // Externally patch RAM without triggering MMU SMC journaling, then inject
    // CPU state via `VCpu::set_state()`.
    let v2 = [
        0xB9, 0x50, 0x00, 0x00, 0x00, // mov ecx, 80
        0xB8, 0x99, 0x00, 0x00, 0x00, // mov eax, 0x99
        0xFF, 0xC9, // dec ecx
        0x75, 0xF7, // jnz 0x2005
        0xF4, // hlt
    ];
    state_mem.write_slice(&v2, GuestAddress(0x2000)).unwrap();
    let mut saved = state_cpu.get_state().unwrap();
    if let CpuState::X86_64(ref mut s) = saved {
        s.regs.rip = 0x2000;
        s.regs.rax = 0;
    }
    state_cpu.set_state(&saved).unwrap();
    state_cpu.wake();
    assert_eq!(
        state_cpu.jit_region_count(),
        0,
        "set_state must clear cached JIT regions"
    );
    run_to_hlt(&mut state_cpu, 0x2000 + v2.len() as u64);
    assert_eq!(
        state_cpu.get_regs().unwrap().rax,
        0x99,
        "execution after set_state must observe externally modified code bytes"
    );
}

#[test]
fn o2_copy_prop_before_x86_div_and_callout_memory_mutations_match_direct() {
    // Part A: `mov rax, rsi; xor edx, edx; div rcx` inside a hot O2-compiled
    // loop after `rax` was clobbered by a prior shift (exact pattern from
    // `cpp_allocator_polymorph_zoo`), plus a second call-through callee that
    // mutates guest memory (exercising `RAX_JIT_VERIFY=1` undo logging).
    //
    // Caller @ 0x2000:
    //   mov r12, 0x4000              (49 C7 C4 00 40 00 00)  [7]
    //   mov dword [r12], 0x12345678  (41 C7 04 24 78 56 34 12)[8]
    //   mov rbx, 100                 (48 C7 C3 64 00 00 00)  [7]
    //   mov rsi, 0x0000_0123_4567_89AB (48 BE AB 89 67 45 23 01 00 00) [10]
    //   mov rcx, 0x1B                (48 C7 C1 1B 00 00 00)  [7]
    //   xor r13d, r13d               (45 31 ED)              [3]
    // loop @ 0x202A:
    //   mov rax, rsi                 (48 89 F0)              [3]
    //   or  rax, rcx                 (48 09 C8)              [3]
    //   shr rax, 32                  (48 C1 E8 20)           [4]
    //   mov rax, rsi                 (48 89 F0)              [3]
    //   xor edx, edx                 (31 D2)                 [2]
    //   div rcx                      (48 F7 F1)              [3]
    //   add r13, rdx                 (49 01 D5)              [3]
    //   add rsi, 0x10001             (48 81 C6 01 00 01 00)  [7]
    //   call 0x3000                  (E8 xx xx xx xx)        [5] (callee @ 0x3000)
    //   dec rbx                      (48 FF CB)              [3]
    //   jnz loop                     (75 DB)                 [2] (-37? compute exact rel!)
    //   hlt                          (F4)                    [1]
    // Callee @ 0x3000:
    //   xor dword [r12], 0x5A5A5A5A  (41 81 34 24 5A 5A 5A 5A) [8]
    //   add dword [r12], 7           (41 83 04 24 07)        [5]
    //   ret                          (C3)                    [1]
    let mut code = vec![
        0x49, 0xC7, 0xC4, 0x00, 0x40, 0x00, 0x00, // mov r12, 0x4000
        0x41, 0xC7, 0x04, 0x24, 0x78, 0x56, 0x34, 0x12, // mov dword [r12], 0x12345678
        0x48, 0xC7, 0xC3, 0x64, 0x00, 0x00, 0x00, // mov rbx, 100
        0x48, 0xBE, 0xAB, 0x89, 0x67, 0x45, 0x23, 0x01, 0x00, 0x00, // mov rsi, 0x123456789AB
        0x48, 0xC7, 0xC1, 0x1B, 0x00, 0x00, 0x00, // mov rcx, 27
        0x45, 0x31, 0xED, // xor r13d, r13d
    ];
    let loop_start = 0x2000u64 + code.len() as u64;
    code.extend_from_slice(&[
        0x48, 0x89, 0xF0, // mov rax, rsi
        0x48, 0x09, 0xC8, // or rax, rcx
        0x48, 0xC1, 0xE8, 0x20, // shr rax, 32
        0x48, 0x89, 0xF0, // mov rax, rsi
        0x31, 0xD2, // xor edx, edx
        0x48, 0xF7, 0xF1, // div rcx
        0x49, 0x01, 0xD5, // add r13, rdx
        0x48, 0x81, 0xC6, 0x01, 0x00, 0x01, 0x00, // add rsi, 0x10001
    ]);
    let call_next_pc = 0x2000u64 + code.len() as u64 + 5;
    let call_rel = (0x3000i64 - call_next_pc as i64) as i32;
    code.push(0xE8);
    code.extend_from_slice(&call_rel.to_le_bytes());
    code.extend_from_slice(&[0x48, 0xFF, 0xCB]); // dec rbx
    let jnz_next_pc = 0x2000u64 + code.len() as u64 + 2;
    let jnz_rel = (loop_start as i64 - jnz_next_pc as i64) as i8;
    code.push(0x75);
    code.push(jnz_rel as u8);
    code.push(0xF4); // hlt

    let callee = [
        0x41, 0x81, 0x34, 0x24, 0x5A, 0x5A, 0x5A, 0x5A, // xor dword [r12], 0x5A5A5A5A
        0x41, 0x83, 0x04, 0x24, 0x07, // add dword [r12], 7
        0xC3, // ret
    ];

    let (mut direct, dmem) = make_long_mode_vcpu(&code, 0x2000, 0x8000);
    dmem.write_slice(&callee, GuestAddress(0x3000)).unwrap();
    step_direct_to_hlt(&mut direct, 20_000);

    let (mut jit, jmem) = make_long_mode_vcpu(&code, 0x2000, 0x8000);
    jmem.write_slice(&callee, GuestAddress(0x3000)).unwrap();
    run_to_hlt(&mut jit, 0x2000 + code.len() as u64);

    assert!(jit.jit_region_count() >= 1);
    let dregs = direct.get_regs().unwrap();
    let jregs = jit.get_regs().unwrap();
    assert_eq!(jregs.rax, dregs.rax);
    assert_eq!(jregs.rdx, dregs.rdx);
    assert_eq!(jregs.rsi, dregs.rsi);
    assert_eq!(jregs.r13, dregs.r13);
    assert_eq!(jregs.rflags, dregs.rflags);
    assert_eq!(jit.instruction_count(), direct.instruction_count());
    assert_eq!(
        u32::from_le(jmem.read_obj::<u32>(GuestAddress(0x4000)).unwrap()),
        u32::from_le(dmem.read_obj::<u32>(GuestAddress(0x4000)).unwrap())
    );
}
