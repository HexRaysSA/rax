//! Track 6 end-to-end x86-64 JIT verification:
//! - Native near indirect `JMP r/m` (`FF /4` reg & mem) in Mode64 & Mode32,
//!   including state-backed `RBP`, non-canonical deopt, and faulting memory deopt.
//! - Native near `RET` (`C3`, `F3 C3`, `C2 imm16`) in Mode64 & Mode32 + fast
//!   cached-region chaining across `CALL`/`RET` and indirect-jump state machines.
//! - Expanded `plan_x86_fallback_blocks`: unmasked-MXCSR mixed scalar+FP regions
//!   and general two-way `CondBranch` fallbacks (`LOOP`/`LOOPE`/`LOOPNE`/`JRCXZ`).
//! - Chunked bulk `REP STOS*` / `REP MOVS*` (> `131_072` elements), forward
//!   overlap preservation, backward copy, and mid-transfer fault precision.

use super::*;
use rax::isa::x86_64::X86_64Vcpu;
use rax::vm::vcpu::{Registers, SystemRegisters, VCpu, VcpuExit};
use std::sync::Arc;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap, GuestRegionMmap, MmapRegion};

fn make_track6_long_mode_vcpu(
    mem_size: usize,
    code: &[u8],
    entry: u64,
    rsp: u64,
) -> (X86_64Vcpu, Arc<GuestMemoryMmap>) {
    let region = MmapRegion::new(mem_size).unwrap();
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

fn make_track6_mode32_vcpu(
    code: &[u8],
    entry: u64,
    esp: u64,
) -> (X86_64Vcpu, Arc<GuestMemoryMmap>) {
    let region = MmapRegion::new(MEM_SIZE as usize).unwrap();
    let guest_region = GuestRegionMmap::new(region, GuestAddress(0)).unwrap();
    let memory = Arc::new(GuestMemoryMmap::from_regions(vec![guest_region]).unwrap());
    memory.write_slice(code, GuestAddress(entry)).unwrap();

    let mut regs = Registers::default();
    regs.rip = entry;
    regs.rsp = esp;
    regs.rflags = 0x2;

    let mut sregs = SystemRegisters::default();
    sregs.cr0 = 0x21; // PE | NE
    sregs.cr4 = 0x620;
    sregs.efer = 0; // pure 32-bit protected mode
    sregs.cs.selector = 0x08;
    sregs.cs.base = 0;
    sregs.cs.limit = 0xFFFF_FFFF;
    sregs.cs.db = true;
    sregs.cs.l = false;
    sregs.cs.g = true;
    sregs.cs.present = true;
    sregs.cs.s = true;
    sregs.cs.type_ = 0xB;
    for seg in [
        &mut sregs.ds,
        &mut sregs.es,
        &mut sregs.ss,
        &mut sregs.fs,
        &mut sregs.gs,
    ] {
        seg.selector = 0x10;
        seg.base = 0;
        seg.limit = 0xFFFF_FFFF;
        seg.db = true;
        seg.g = true;
        seg.present = true;
        seg.s = true;
        seg.type_ = 0x3;
    }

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

fn run_jit_to_hlt(cpu: &mut X86_64Vcpu, hlt_end_pc: u64) {
    for _ in 0..20_000 {
        let exit = cpu.run().expect("jit run");
        assert!(matches!(exit, VcpuExit::Hlt), "unexpected exit: {exit:?}");
        if cpu.current_pc() == hlt_end_pc {
            return;
        }
    }
    panic!(
        "JIT run did not reach HLT end PC {hlt_end_pc:#x} (stuck at {:#x})",
        cpu.current_pc()
    );
}

#[test]
fn track6_native_indirect_jmp_reg_and_mem_mode64_and_mode32_match_direct() {
    // 1) Mode64 register-indirect `jmp rax` (`FF E0`), state-backed `jmp rbp`
    //    (`FF E5`), and memory-indirect `jmp qword [rbx]` (`FF 23`).
    let target_pc = 0x3450u64;
    for (name, code, setup_mem) in [
        (
            "mode64 jmp rax",
            &[0x48u8, 0x83, 0xC2, 0x05, 0xFF, 0xE0][..],
            false,
        ),
        (
            "mode64 jmp rbp",
            &[0x48u8, 0x83, 0xC2, 0x05, 0xFF, 0xE5][..],
            false,
        ),
        (
            "mode64 jmp [rbx]",
            &[0x48u8, 0x83, 0xC2, 0x05, 0xFF, 0x23][..],
            true,
        ),
    ] {
        let (mut direct, dmem) =
            make_track6_long_mode_vcpu(MEM_SIZE as usize, code, 0x2000, 0x8000);
        let (mut jit, jmem) = make_track6_long_mode_vcpu(MEM_SIZE as usize, code, 0x2000, 0x8000);
        if setup_mem {
            dmem.write_slice(&target_pc.to_le_bytes(), GuestAddress(0x5000))
                .unwrap();
            jmem.write_slice(&target_pc.to_le_bytes(), GuestAddress(0x5000))
                .unwrap();
        }
        for cpu in [&mut direct, &mut jit] {
            let mut r = cpu.get_regs().unwrap();
            r.rax = target_pc;
            r.rbp = target_pc;
            r.rbx = 0x5000;
            r.rdx = 10;
            r.rflags = 0x2 | 0x41; // CF | ZF preserved across JMP
            cpu.set_regs(&r).unwrap();
        }

        assert!(direct.step().unwrap().is_none());
        assert!(direct.step().unwrap().is_none());
        assert!(
            jit.jit_try_block().unwrap(),
            "{name} must compile and execute natively"
        );
        let dr = direct.get_regs().unwrap();
        let jr = jit.get_regs().unwrap();
        assert_eq!(jr.rip, target_pc, "{name}: target RIP");
        assert_eq!(jr.rip, dr.rip, "{name}: RIP parity");
        assert_eq!(jr.rdx, dr.rdx, "{name}: RDX parity");
        assert_eq!(jr.rflags, dr.rflags, "{name}: RFLAGS parity");
        assert_eq!(
            jit.instruction_count(),
            direct.instruction_count(),
            "{name}: exact retirement count"
        );
    }

    // 2) Mode64 non-canonical target on `jmp rax` and `jmp [rbx]` must deopt
    //    cleanly AT the JMP instruction PC without retiring JMP.
    let noncanon = 0x0001_0000_0000_2000u64;
    for (name, code, is_mem) in [
        (
            "non-canonical jmp rax",
            &[0x48u8, 0x83, 0xC2, 0x07, 0xFF, 0xE0][..],
            false,
        ),
        (
            "non-canonical jmp [rbx]",
            &[0x48u8, 0x83, 0xC2, 0x07, 0xFF, 0x23][..],
            true,
        ),
    ] {
        let (mut jit, jmem) = make_track6_long_mode_vcpu(MEM_SIZE as usize, code, 0x2000, 0x8000);
        if is_mem {
            jmem.write_slice(&noncanon.to_le_bytes(), GuestAddress(0x5000))
                .unwrap();
        }
        let mut r = jit.get_regs().unwrap();
        r.rax = noncanon;
        r.rbx = 0x5000;
        r.rdx = 1;
        jit.set_regs(&r).unwrap();
        assert!(jit.jit_try_block().unwrap(), "{name}: should enter native");
        let after = jit.get_regs().unwrap();
        assert_eq!(after.rdx, 8, "{name}: prefix add must commit");
        assert_eq!(after.rip, 0x2004, "{name}: must deopt at JMP PC");
        assert_eq!(
            jit.instruction_count(),
            1,
            "{name}: JMP must not retire on deopt"
        );
    }

    // 3) Mode64 unmapped memory target on `jmp [rbx]` deopts at JMP PC.
    let mem_code = [0x48u8, 0x83, 0xC2, 0x09, 0xFF, 0x23];
    let (mut fault_jit, _) =
        make_track6_long_mode_vcpu(MEM_SIZE as usize, &mem_code, 0x2000, 0x8000);
    let mut r = fault_jit.get_regs().unwrap();
    r.rbx = 0x0000_7FFF_0000_0000; // unmapped canonical address
    r.rdx = 2;
    fault_jit.set_regs(&r).unwrap();
    assert!(fault_jit.jit_try_block().unwrap());
    let after = fault_jit.get_regs().unwrap();
    assert_eq!(after.rdx, 11);
    assert_eq!(after.rip, 0x2004);
    assert_eq!(fault_jit.instruction_count(), 1);

    // 4) Mode32 `jmp eax` (masking upper 32 bits of RAX) and `jmp dword [ebx]`.
    let target32 = 0x0000_3450u32;
    for (name, code, is_mem) in [
        (
            "mode32 jmp eax",
            &[0x83u8, 0xC2, 0x05, 0xFF, 0xE0][..],
            false,
        ),
        (
            "mode32 jmp dword [ebx]",
            &[0x83u8, 0xC2, 0x05, 0xFF, 0x23][..],
            true,
        ),
    ] {
        let (mut direct, dmem) = make_track6_mode32_vcpu(code, 0x2000, 0x8000);
        let (mut jit, jmem) = make_track6_mode32_vcpu(code, 0x2000, 0x8000);
        if is_mem {
            // Put non-zero garbage in upper 32 bits at [0x5004] to prove B4 load.
            dmem.write_slice(&target32.to_le_bytes(), GuestAddress(0x5000))
                .unwrap();
            dmem.write_slice(&0xDEAD_BEEFu32.to_le_bytes(), GuestAddress(0x5004))
                .unwrap();
            jmem.write_slice(&target32.to_le_bytes(), GuestAddress(0x5000))
                .unwrap();
            jmem.write_slice(&0xDEAD_BEEFu32.to_le_bytes(), GuestAddress(0x5004))
                .unwrap();
        }
        for cpu in [&mut direct, &mut jit] {
            let mut r = cpu.get_regs().unwrap();
            r.rax = 0xDEAD_BEEF_0000_0000 | u64::from(target32);
            r.rbx = 0x5000;
            r.rdx = 3;
            cpu.set_regs(&r).unwrap();
        }
        assert!(direct.step().unwrap().is_none());
        assert!(direct.step().unwrap().is_none());
        assert!(jit.jit_try_block().unwrap(), "{name} must run natively");
        let dr = direct.get_regs().unwrap();
        let jr = jit.get_regs().unwrap();
        assert_eq!(jr.rip, u64::from(target32), "{name}: masked 32-bit target");
        assert_eq!(jr.rip, dr.rip, "{name}: RIP parity");
        assert_eq!(jr.rdx, dr.rdx, "{name}: EDX parity");
        assert_eq!(
            jit.instruction_count(),
            direct.instruction_count(),
            "{name}: exact retirement count"
        );
    }
}

#[test]
fn track6_native_near_ret_c3_c2_and_chaining_mode64_and_mode32_match_direct() {
    // Part A: Mode64 caller loop calls 3 callees (`C3` ret, `F3 C3` repz ret,
    // `C2 10 00` ret 16) 150 times with `set_jit_call(false)` so every callee
    // promotes independently and executes its `RET` natively + chains back!
    //
    // Caller @ 0x2000:
    //   xor eax, eax              (31 C0)                 [2]
    //   mov ebx, 150              (BB 96 00 00 00)        [5]
    // loop @ 0x2007:
    //   call 0x3000 (C3)          (E8 F4 0F 00 00)        [5]  -> next 0x200C
    //   call 0x3100 (F3 C3)       (E8 EF 10 00 00)        [5]  -> next 0x2011
    //   push 0x11                 (6A 11)                 [2]  -> 0x2013
    //   push 0x22                 (6A 22)                 [2]  -> 0x2015
    //   call 0x3200 (C2 10 00)    (E8 E6 11 00 00)        [5]  -> next 0x201A
    //   dec ebx                   (FF CB)                 [2]  -> 0x201C
    //   jnz loop                  (75 E9)                 [2]  -> 0x201E (0x2007 - 0x201E = -23 = 0xE9)
    //   hlt                       (F4)                    [1]  -> end 0x201F
    let caller64 = [
        0x31, 0xC0, // xor eax, eax
        0xBB, 0x96, 0x00, 0x00, 0x00, // mov ebx, 150
        0xE8, 0xF4, 0x0F, 0x00, 0x00, // call 0x3000
        0xE8, 0xEF, 0x10, 0x00, 0x00, // call 0x3100
        0x6A, 0x11, // push 0x11
        0x6A, 0x22, // push 0x22
        0xE8, 0xE6, 0x11, 0x00, 0x00, // call 0x3200
        0xFF, 0xCB, // dec ebx
        0x75, 0xE9, // jnz 0x2007
        0xF4, // hlt
    ];
    let callee_c3 = [0x83u8, 0xC0, 0x03, 0xC3]; // add eax, 3; ret
    let callee_f3c3 = [0x83u8, 0xC0, 0x05, 0xF3, 0xC3]; // add eax, 5; repz ret
    let callee_c2 = [
        0x03u8, 0x44, 0x24, 0x08, // add eax, [rsp+8]  (0x22)
        0x03, 0x44, 0x24, 0x10, // add eax, [rsp+16] (0x11)
        0xC2, 0x10, 0x00, // ret 16
    ];

    let (mut direct64, dmem64) =
        make_track6_long_mode_vcpu(MEM_SIZE as usize, &caller64, 0x2000, 0x8000);
    let (mut jit64, jmem64) =
        make_track6_long_mode_vcpu(MEM_SIZE as usize, &caller64, 0x2000, 0x8000);
    for mem in [&dmem64, &jmem64] {
        mem.write_slice(&callee_c3, GuestAddress(0x3000)).unwrap();
        mem.write_slice(&callee_f3c3, GuestAddress(0x3100)).unwrap();
        mem.write_slice(&callee_c2, GuestAddress(0x3200)).unwrap();
    }
    jit64.set_jit_call(false);

    step_direct_to_hlt(&mut direct64, 200_000);
    run_jit_to_hlt(&mut jit64, 0x2000 + caller64.len() as u64);

    assert!(
        jit64.jit_region_count() >= 3,
        "caller and all 3 RET callees must promote (got {})",
        jit64.jit_region_count()
    );
    let dr = direct64.get_regs().unwrap();
    let jr = jit64.get_regs().unwrap();
    assert_eq!(jr.rax, 150 * (3 + 5 + 0x22 + 0x11));
    assert_eq!(jr.rax, dr.rax);
    assert_eq!(jr.rsp, 0x8000);
    assert_eq!(jr.rsp, dr.rsp);
    assert_eq!(jr.rflags, dr.rflags);
    assert_eq!(jit64.instruction_count(), direct64.instruction_count());

    // Part B: Mode32 caller loop calling `C3` and `C2 08 00` (`ret 8`) callees
    // 150 times with `set_jit_call(false)`.
    // Caller @ 0x2000:
    //   xor eax, eax              (31 C0)              [2]
    //   mov ebx, 150              (BB 96 00 00 00)     [5]
    // loop @ 0x2007:
    //   call 0x3000               (E8 F4 0F 00 00)     [5]  -> 0x200C
    //   push 0x0A                 (6A 0A)              [2]  -> 0x200E
    //   push 0x14                 (6A 14)              [2]  -> 0x2010
    //   call 0x3100               (E8 EB 10 00 00)     [5]  -> 0x2015
    //   dec ebx                   (4B)                 [1]  -> 0x2016
    //   jnz loop                  (75 EF)              [2]  -> 0x2018 (0x2007 - 0x2018 = -17 = 0xEF)
    //   hlt                       (F4)                 [1]  -> end 0x2019
    let caller32 = [
        0x31, 0xC0, // xor eax, eax
        0xBB, 0x96, 0x00, 0x00, 0x00, // mov ebx, 150
        0xE8, 0xF4, 0x0F, 0x00, 0x00, // call 0x3000
        0x6A, 0x0A, // push 10
        0x6A, 0x14, // push 20
        0xE8, 0xEB, 0x10, 0x00, 0x00, // call 0x3100
        0x4B, // dec ebx
        0x75, 0xEF, // jnz 0x2007
        0xF4, // hlt
    ];
    let callee32_c3 = [0x83u8, 0xC0, 0x07, 0xC3]; // add eax, 7; ret
    let callee32_c2 = [
        0x03u8, 0x44, 0x24, 0x04, // add eax, [esp+4] (20)
        0x03, 0x44, 0x24, 0x08, // add eax, [esp+8] (10)
        0xC2, 0x08, 0x00, // ret 8
    ];

    let (mut direct32, dmem32) = make_track6_mode32_vcpu(&caller32, 0x2000, 0x8000);
    let (mut jit32, jmem32) = make_track6_mode32_vcpu(&caller32, 0x2000, 0x8000);
    for mem in [&dmem32, &jmem32] {
        mem.write_slice(&callee32_c3, GuestAddress(0x3000)).unwrap();
        mem.write_slice(&callee32_c2, GuestAddress(0x3100)).unwrap();
    }
    jit32.set_jit_call(false);

    step_direct_to_hlt(&mut direct32, 200_000);
    run_jit_to_hlt(&mut jit32, 0x2000 + caller32.len() as u64);

    assert!(
        jit32.jit_region_count() >= 2,
        "Mode32 RET callees must promote natively (got {})",
        jit32.jit_region_count()
    );
    let dr32 = direct32.get_regs().unwrap();
    let jr32 = jit32.get_regs().unwrap();
    assert_eq!(jr32.rax, 150 * (7 + 20 + 10));
    assert_eq!(jr32.rax, dr32.rax);
    assert_eq!(jr32.rsp, 0x8000);
    assert_eq!(jr32.rsp, dr32.rsp);
    assert_eq!(jr32.rflags, dr32.rflags);
    assert_eq!(jit32.instruction_count(), direct32.instruction_count());
}

#[test]
fn track6_indirect_jmp_state_machine_chains_cached_regions_with_exact_retirement() {
    // 3-state indirect-jump state machine:
    //   0x2000 (entry/state0):
    //     add eax, 1               (83 C0 01)
    //     mov r8, rcx              (49 89 C8)
    //     and r8d, 1               (41 83 E0 01)
    //     jmp qword [r9 + r8*8]    (43 FF 24 C1)   -> jumps to 0x3000 or 0x3100
    //   0x3000 (state1a):
    //     add eax, 10              (83 C0 0A)
    //     jmp rdx                  (FF E2)         -> jumps to 0x3200
    //   0x3100 (state1b):
    //     add eax, 20              (83 C0 14)
    //     jmp rdx                  (FF E2)         -> jumps to 0x3200
    //   0x3200 (state2):
    //     dec ecx                  (FF C9)
    //     jz done                  (74 02)         -> 0x3206
    //     jmp rsi                  (FF E6)         -> jumps back to 0x2000!
    //   done @ 0x3206:
    //     hlt                      (F4)
    let state0 = [
        0x83, 0xC0, 0x01, // add eax, 1
        0x49, 0x89, 0xC8, // mov r8, rcx
        0x41, 0x83, 0xE0, 0x01, // and r8d, 1
        0x43, 0xFF, 0x24, 0xC1, // jmp qword [r9 + r8*8]
    ];
    let state1a = [0x83u8, 0xC0, 0x0A, 0xFF, 0xE2]; // add eax, 10; jmp rdx
    let state1b = [0x83u8, 0xC0, 0x14, 0xFF, 0xE2]; // add eax, 20; jmp rdx
    let state2 = [
        0xFFu8, 0xC9, // dec ecx
        0x74, 0x02, // jz +2 (0x3206)
        0xFF, 0xE6, // jmp rsi (0x2000)
        0xF4, // hlt
    ];

    let (mut direct, dmem) = make_track6_long_mode_vcpu(MEM_SIZE as usize, &state0, 0x2000, 0x8000);
    let (mut jit, jmem) = make_track6_long_mode_vcpu(MEM_SIZE as usize, &state0, 0x2000, 0x8000);
    for mem in [&dmem, &jmem] {
        mem.write_slice(&state1a, GuestAddress(0x3000)).unwrap();
        mem.write_slice(&state1b, GuestAddress(0x3100)).unwrap();
        mem.write_slice(&state2, GuestAddress(0x3200)).unwrap();
        mem.write_slice(&0x3000u64.to_le_bytes(), GuestAddress(0x5000))
            .unwrap();
        mem.write_slice(&0x3100u64.to_le_bytes(), GuestAddress(0x5008))
            .unwrap();
    }
    for cpu in [&mut direct, &mut jit] {
        let mut r = cpu.get_regs().unwrap();
        r.rax = 0;
        r.rcx = 400;
        r.rdx = 0x3200;
        r.rsi = 0x2000;
        r.r9 = 0x5000;
        cpu.set_regs(&r).unwrap();
    }

    step_direct_to_hlt(&mut direct, 200_000);
    run_jit_to_hlt(&mut jit, 0x3207);

    assert!(
        jit.jit_region_count() >= 4,
        "all 4 indirect-JMP state machine regions must promote and chain (got {})",
        jit.jit_region_count()
    );
    let dr = direct.get_regs().unwrap();
    let jr = jit.get_regs().unwrap();
    // 200 even iterations (+1+10=11) + 200 odd iterations (+1+20=21) = 6400.
    assert_eq!(jr.rax, 6400);
    assert_eq!(jr.rax, dr.rax);
    assert_eq!(jr.rcx, 0);
    assert_eq!(jr.rflags, dr.rflags);
    assert_eq!(jit.instruction_count(), direct.instruction_count());

    // Self-jumping indirect JMP (`entry -> add eax, 1; dec ecx; jz done; jmp rdx`
    // where `rdx == entry`) verifies dynamic-terminal self-return under `RAX_JIT_VERIFY=1`.
    let self_jmp = [
        0x83, 0xC0, 0x01, // add eax, 1
        0xFF, 0xC9, // dec ecx
        0x74, 0x02, // jz +2
        0xFF, 0xE2, // jmp rdx (0x2000)
        0xF4, // hlt
    ];
    let (mut dself, _) = make_track6_long_mode_vcpu(MEM_SIZE as usize, &self_jmp, 0x2000, 0x8000);
    let (mut jself, _) = make_track6_long_mode_vcpu(MEM_SIZE as usize, &self_jmp, 0x2000, 0x8000);
    for cpu in [&mut dself, &mut jself] {
        let mut r = cpu.get_regs().unwrap();
        r.rcx = 120;
        r.rdx = 0x2000;
        cpu.set_regs(&r).unwrap();
    }
    step_direct_to_hlt(&mut dself, 10_000);
    run_jit_to_hlt(&mut jself, 0x2000 + self_jmp.len() as u64);
    assert!(jself.jit_region_count() >= 1);
    assert_eq!(jself.get_regs().unwrap().rax, 120);
    assert_eq!(jself.get_regs().unwrap().rax, dself.get_regs().unwrap().rax);
    assert_eq!(jself.instruction_count(), dself.instruction_count());
}

#[test]
fn track6_unmasked_mxcsr_fallback_keeps_scalar_blocks_native() {
    // Guest unmasks all MXCSR exceptions via `ldmxcsr [rbx]` (`0F AE 13`)
    // before entering the loop at `0x2003`:
    //   0x2000: ldmxcsr [rbx]       (0F AE 13)       [3]
    //   0x2003: add eax, 3          (83 C0 03)       [3]
    //   0x2006: addss xmm0, xmm1    (F3 0F 58 C1)    [4] <- mask-dependent FP op -> fallback block
    //   0x200A: xor edx, eax        (31 C2)          [2]
    //   0x200C: dec ecx             (FF C9)          [2]
    //   0x200E: jnz 0x2003          (75 F3)          [2]
    //   0x2010: hlt                 (F4)             [1]
    let code = [
        0x0F, 0xAE, 0x13, // ldmxcsr [rbx]
        0x83, 0xC0, 0x03, // add eax, 3
        0xF3, 0x0F, 0x58, 0xC1, // addss xmm0, xmm1
        0x31, 0xC2, // xor edx, eax
        0xFF, 0xC9, // dec ecx
        0x75, 0xF3, // jnz -13 (back to 0x2003)
        0xF4, // hlt
    ];

    let (mut direct, dmem) = make_track6_long_mode_vcpu(MEM_SIZE as usize, &code, 0x2000, 0x8000);
    let (mut jit, jmem) = make_track6_long_mode_vcpu(MEM_SIZE as usize, &code, 0x2000, 0x8000);
    for mem in [&dmem, &jmem] {
        // MXCSR = 0x0000: IM..PM all cleared (exceptions unmasked), exact ops produce no #XM.
        mem.write_slice(&0u32.to_le_bytes(), GuestAddress(0x5000))
            .unwrap();
    }
    let one_f32 = 1.5f32.to_bits() as u64;
    let inc_f32 = 0.25f32.to_bits() as u64;
    for cpu in [&mut direct, &mut jit] {
        let mut r = cpu.get_regs().unwrap();
        r.rax = 0;
        r.rbx = 0x5000;
        r.rcx = 120;
        r.rdx = 0x55AA_1234;
        r.xmm[0] = [one_f32, 0];
        r.xmm[1] = [inc_f32, 0];
        cpu.set_regs(&r).unwrap();
        // Step `ldmxcsr [rbx]` so MXCSR is genuinely unmasked before JIT compilation!
        assert!(cpu.step_with_faults().unwrap().is_none());
        assert_eq!(cpu.current_pc(), 0x2003);
    }

    // Must compile and execute natively even with MXCSR exceptions unmasked!
    assert!(
        jit.jit_try_block().unwrap(),
        "unmasked-MXCSR region with scalar ops + FP fallback must compile natively"
    );
    step_direct_to_hlt(&mut direct, 10_000);
    // Finish the remaining HLT instruction in jit.
    assert!(matches!(
        jit.step_with_faults().unwrap(),
        Some(VcpuExit::Hlt)
    ));

    let dr = direct.get_regs().unwrap();
    let jr = jit.get_regs().unwrap();
    assert_eq!(jr.rax, 360);
    assert_eq!(jr.rax, dr.rax);
    assert_eq!(jr.rdx, dr.rdx);
    assert_eq!(jr.rcx, 0);
    assert_eq!(jr.xmm[0], dr.xmm[0]);
    assert_eq!(
        f32::from_bits(jr.xmm[0][0] as u32),
        1.5 + 120.0 * 0.25,
        "exact binary32 sum across fallback ADDSS"
    );
    assert_eq!(jr.rflags, dr.rflags);
    assert_eq!(jit.instruction_count(), direct.instruction_count());
}

#[test]
fn track6_conditional_branch_fallback_block_routes_both_edges_natively() {
    // `LOOP` (`E2`), `LOOPE` (`E1`), `LOOPNE` (`E0`), and `JRCXZ` (`E3`) lift
    // with internal virtuals + `Terminator::CondBranch { true_target, false_target }`.
    // Track 6's general 2-way `CondBranch` fallback planner routes BOTH edges
    // natively so the entire surrounding loop compiles into a single JIT region!
    //
    //   0x2000: jrcxz skip          (E3 09)          [2]  -> skip @ 0x200B (taken=false here)
    //   0x2002: add eax, ecx        (01 C8)          [2]
    //   0x2004: xor edx, eax        (31 C2)          [2]
    //   0x2006: loop 0x2002         (E2 FA)          [2]  -> taken=0x2002, fallthrough=0x2008
    //   0x2008: jrcxz done          (E3 04)          [2]  -> taken=0x200E (taken=true here!)
    //   0x200A: inc ebx             (FF C3)          [2]  (skipped)
    //   0x200C: inc ebx             (FF C3)          [2]  (skipped)
    //   0x200E: add eax, 7          (83 C0 07)       [3]
    //   0x2011: hlt                 (F4)             [1]
    let code = [
        0xE3, 0x0C, // 0x2000: jrcxz 0x200E (not taken when rcx=100)
        0x01, 0xC8, // 0x2002: add eax, ecx
        0x31, 0xC2, // 0x2004: xor edx, eax
        0xE2, 0xFA, // 0x2006: loop 0x2002 (taken 99x, fallthrough 1x)
        0xE3, 0x04, // 0x2008: jrcxz 0x200E (taken when rcx=0)
        0xFF, 0xC3, // 0x200A: inc ebx (must not run)
        0xFF, 0xC3, // 0x200C: inc ebx (must not run)
        0x83, 0xC0, 0x07, // 0x200E: add eax, 7
        0xF4, // 0x2011: hlt
    ];

    let (mut direct, _) = make_track6_long_mode_vcpu(MEM_SIZE as usize, &code, 0x2000, 0x8000);
    let (mut jit, _) = make_track6_long_mode_vcpu(MEM_SIZE as usize, &code, 0x2000, 0x8000);
    for cpu in [&mut direct, &mut jit] {
        let mut r = cpu.get_regs().unwrap();
        r.rax = 0;
        r.rbx = 0;
        r.rcx = 100;
        r.rdx = 0x1357_2468;
        cpu.set_regs(&r).unwrap();
    }

    step_direct_to_hlt(&mut direct, 10_000);
    assert!(
        jit.jit_try_block().unwrap(),
        "region with JRCXZ + LOOP two-way CondBranch fallbacks must compile natively"
    );
    assert!(matches!(
        jit.step_with_faults().unwrap(),
        Some(VcpuExit::Hlt)
    ));

    let dr = direct.get_regs().unwrap();
    let jr = jit.get_regs().unwrap();
    assert_eq!(jr.rax, 5057); // sum(1..=100) + 7
    assert_eq!(jr.rbx, 0, "JRCXZ taken edge must skip both INC EBX ops");
    assert_eq!(jr.rax, dr.rax);
    assert_eq!(jr.rcx, dr.rcx);
    assert_eq!(jr.rdx, dr.rdx);
    assert_eq!(jr.rflags, dr.rflags);
    assert_eq!(jit.instruction_count(), direct.instruction_count());
}

#[test]
fn track6_large_rep_movsb_stosb_chunking_and_overlap_match_direct() {
    // 2 MiB guest RAM:
    // - code @ 0x2000
    // - bufA @ 0x20000 (256 KiB)
    // - bufB @ 0x70000 (256 KiB)
    // - overlap buf @ 0xC0000 (16 KiB)
    // - backward buf @ 0xD0000 (16 KiB)
    let mem_size = 0x20_0000usize;
    let count: u32 = 200_000; // > old 131_072 MAX_STRING_ITERS_PER_CALL cliff!

    // Program:
    //   1) `rep stosb` 200,000 bytes of 0x5A into 0x20000
    //   2) `rep movsb` 200,000 bytes from 0x20000 to 0x70000
    //   3) `rep movsb` 4,096 bytes with forward-propagating overlap (src=0xC0000, dst=0xC0003)
    //   4) `std; rep movsb; cld` 4,096 bytes backward (src=0xD0FFF, dst=0xD2FFF)
    //   5) `hlt`
    let mut code = Vec::new();
    // mov al, 0x5A; mov rdi, 0x20000; mov ecx, 200_000; cld; rep stosb
    code.extend_from_slice(&[0xB0, 0x5A]);
    code.extend_from_slice(&[0xBF, 0x00, 0x00, 0x02, 0x00]); // mov edi, 0x20000
    code.push(0xB9);
    code.extend_from_slice(&count.to_le_bytes());
    code.extend_from_slice(&[0xFC, 0xF3, 0xAA]); // cld; rep stosb

    // Patch first/middle/last sentinel bytes at bufA so MOVSB proves exact byte order.
    code.extend_from_slice(&[0xC6, 0x04, 0x25, 0x00, 0x00, 0x02, 0x00, 0x11]); // mov byte [0x20000], 0x11
    code.extend_from_slice(&[0xC6, 0x04, 0x25, 0x3F, 0x0D, 0x05, 0x00, 0x99]); // mov byte [0x20000 + 199_999 = 0x50D3F], 0x99

    // mov esi, 0x20000; mov edi, 0x70000; mov ecx, 200_000; rep movsb
    code.extend_from_slice(&[0xBE, 0x00, 0x00, 0x02, 0x00]);
    code.extend_from_slice(&[0xBF, 0x00, 0x00, 0x07, 0x00]);
    code.push(0xB9);
    code.extend_from_slice(&count.to_le_bytes());
    code.extend_from_slice(&[0xF3, 0xA4]); // rep movsb

    // Forward-propagating overlap: src=0xC0000, dst=0xC0003, ecx=4096
    code.extend_from_slice(&[0xBE, 0x00, 0x00, 0x0C, 0x00]);
    code.extend_from_slice(&[0xBF, 0x03, 0x00, 0x0C, 0x00]);
    code.extend_from_slice(&[0xB9, 0x00, 0x10, 0x00, 0x00]);
    code.extend_from_slice(&[0xF3, 0xA4]); // rep movsb

    // Backward copy: std; src=0xD0FFF, dst=0xD2FFF, ecx=4096; rep movsb; cld
    code.extend_from_slice(&[0xFD]); // std
    code.extend_from_slice(&[0xBE, 0xFF, 0x0F, 0x0D, 0x00]);
    code.extend_from_slice(&[0xBF, 0xFF, 0x2F, 0x0D, 0x00]);
    code.extend_from_slice(&[0xB9, 0x00, 0x10, 0x00, 0x00]);
    code.extend_from_slice(&[0xF3, 0xA4]); // rep movsb
    code.extend_from_slice(&[0xFC]); // cld
    let hlt_pc = 0x2000 + code.len() as u64;
    code.push(0xF4); // hlt

    let (mut direct, dmem) = make_track6_long_mode_vcpu(mem_size, &code, 0x2000, 0x8000);
    let (mut jit, jmem) = make_track6_long_mode_vcpu(mem_size, &code, 0x2000, 0x8000);
    let seed = [0xA1u8, 0xB2, 0xC3];
    let mut back_src = vec![0u8; 4096];
    for (i, b) in back_src.iter_mut().enumerate() {
        *b = ((i * 7 + 13) & 0xFF) as u8;
    }
    for mem in [&dmem, &jmem] {
        mem.write_slice(&seed, GuestAddress(0xC0000)).unwrap();
        mem.write_slice(&back_src, GuestAddress(0xD0000)).unwrap();
    }

    step_direct_to_hlt(&mut direct, 100);
    assert!(
        jit.jit_try_block().unwrap(),
        "200,000-byte REP STOSB/MOVSB region must compile and complete natively"
    );
    assert_eq!(
        jit.get_regs().unwrap().rip,
        hlt_pc,
        "chunked REP STOSB/MOVSB must finish without bailing early"
    );
    assert!(matches!(
        jit.step_with_faults().unwrap(),
        Some(VcpuExit::Hlt)
    ));

    let dr = direct.get_regs().unwrap();
    let jr = jit.get_regs().unwrap();
    assert_eq!(jr.rcx, 0);
    assert_eq!(jr.rsi, dr.rsi);
    assert_eq!(jr.rdi, dr.rdi);
    assert_eq!(jr.rflags, dr.rflags);
    assert_eq!(jit.instruction_count(), direct.instruction_count());

    // Compare full 200,000-byte destination, 4,096-byte overlap, and 4,096-byte backward copy!
    let mut d_buf = vec![0u8; count as usize];
    let mut j_buf = vec![0u8; count as usize];
    dmem.read_slice(&mut d_buf, GuestAddress(0x70000)).unwrap();
    jmem.read_slice(&mut j_buf, GuestAddress(0x70000)).unwrap();
    assert_eq!(j_buf[0], 0x11);
    assert_eq!(j_buf[1], 0x5A);
    assert_eq!(j_buf[count as usize - 1], 0x99);
    assert_eq!(j_buf, d_buf, "200,000-byte REP MOVSB output mismatch");

    let mut d_ov = vec![0u8; 4099];
    let mut j_ov = vec![0u8; 4099];
    dmem.read_slice(&mut d_ov, GuestAddress(0xC0000)).unwrap();
    jmem.read_slice(&mut j_ov, GuestAddress(0xC0000)).unwrap();
    assert_eq!(
        j_ov[0..9],
        [0xA1, 0xB2, 0xC3, 0xA1, 0xB2, 0xC3, 0xA1, 0xB2, 0xC3]
    );
    assert_eq!(j_ov, d_ov, "forward-propagating overlap mismatch");

    let mut d_back = vec![0u8; 4096];
    let mut j_back = vec![0u8; 4096];
    dmem.read_slice(&mut d_back, GuestAddress(0xD2000)).unwrap();
    jmem.read_slice(&mut j_back, GuestAddress(0xD2000)).unwrap();
    assert_eq!(j_back, d_back, "backward REP MOVSB mismatch");
}
