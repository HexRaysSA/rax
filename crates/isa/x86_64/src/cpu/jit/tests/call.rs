//! Native and helper-level tests for x86-64 lift-through-call JIT regions.

use super::*;
use crate::execute::system::x86_real_mode_segment;
use rax_core::time::{Duration, Instant};
use std::sync::Arc;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

fn test_vcpu_with_mem() -> (X86_64Vcpu, Arc<GuestMemoryMmap>) {
    let memory =
        Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x10000)]).unwrap());
    (X86_64Vcpu::new(0, memory.clone()), memory)
}

fn test_vcpu() -> X86_64Vcpu {
    test_vcpu_with_mem().0
}

/// Regions of this CPU run their callees through a helper. The tests in
/// `chain.rs` cover CALLs that end the region.
fn configure_long_mode_jit(vcpu: &mut X86_64Vcpu) {
    vcpu.sregs.efer = 1 << 10;
    vcpu.sregs.cs.l = true;
    vcpu.regs.rip = 0;
    vcpu.regs.rflags = 0x246;
    vcpu.set_jit_mem(true);
    vcpu.set_jit_call(true);
    vcpu.set_jit_chained_calls(false);
}

/// Translate the page of a CALL, as the run loop does before it enters the
/// region that contains it. The MMU then knows the paging mode.
fn translate_caller(vcpu: &mut X86_64Vcpu, call_pc: u64) {
    vcpu.mmu
        .translate(call_pc, crate::memory::AccessType::Execute, &vcpu.sregs)
        .unwrap();
}

#[test]
fn jit_callout_housekeeping_yields_on_run_loop_slice() {
    let mut vcpu = test_vcpu();
    let expired = Instant::now()
        .checked_sub(Duration::from_millis(2))
        .unwrap_or_else(Instant::now);

    assert!(!vcpu.jit_callout_should_yield(&expired, LAPIC_POLL_STRIDE - 1));
    assert!(vcpu.jit_callout_should_yield(&expired, LAPIC_POLL_STRIDE));
}

#[test]
fn jit_callout_synchronizes_callee_vector_opmask_and_mmx_state() {
    use rax_smir::abi::x86_64::GuestRegs;

    let mem = Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x10000)]).unwrap());
    // vprold $7,%zmm2,%zmm1{%k4}{z}; ldmxcsr 4(%rip);
    // paddb %mm1,%mm0; ret; .long 0x5f80
    let mut returning_callee = vec![
        0x62, 0xf1, 0x75, 0xcc, 0x72, 0xca, 0x07, 0x0f, 0xae, 0x15, 0x04, 0x00, 0x00, 0x00, 0x0f,
        0xfc, 0xc1, 0xc3,
    ];
    returning_callee.extend_from_slice(&0x5f80u32.to_le_bytes());
    mem.write_slice(&returning_callee, GuestAddress(0x100))
        .unwrap();
    let mut vcpu = X86_64Vcpu::new(0, mem.clone());
    vcpu.sregs.cr0 = 0x21;
    vcpu.sregs.cr4 = 0x20 | (1 << 9) | (1 << 18);
    vcpu.sregs.efer = 0x500;
    vcpu.sregs.cs.limit = u32::MAX;
    vcpu.sregs.cs.present = true;
    vcpu.sregs.cs.s = true;
    vcpu.sregs.cs.l = true;

    let source = [
        0x0123_4567_89ab_cdef,
        0x1111_2222_3333_4444,
        0x8000_0001_7fff_ffff,
        0xdead_beef_cafe_babe,
        0x0102_0304_0506_0708,
        0xf0e0_d0c0_b0a0_9080,
        0x1357_9bdf_2468_ace0,
        0xffff_ffff_0000_0001,
    ];
    let mask = 0x9669u64;
    let mut expected = [0u64; 8];
    for lane in 0..16 {
        let input = (source[lane / 2] >> ((lane % 2) * 32)) as u32;
        let output = if ((mask >> lane) & 1) != 0 {
            input.rotate_left(7)
        } else {
            0
        };
        expected[lane / 2] |= u64::from(output) << ((lane % 2) * 32);
    }

    let mut gr = GuestRegs::default();
    gr.ctx = (&mut vcpu as *mut X86_64Vcpu) as u64;
    gr.gpr[4] = 0x8000;
    gr.rflags = 0x2;
    gr.cr0 = vcpu.sregs.cr0;
    gr.cr4 = vcpu.sregs.cr4;
    gr.efer = vcpu.sregs.efer;
    gr.vector_active = 1;
    gr.set_zmm(1, [u64::MAX; 8]);
    gr.set_zmm(2, source);
    gr.set_zmm(31, [0x3131_3131_3131_3131; 8]);
    gr.k[4] = mask;
    gr.k[7] = 0x7777_7777_7777_7777;
    gr.mxcsr = 0x3f80;
    gr.mm[0] = 0x00ff_7f80_0102_0304;
    gr.mm[1] = 0x0102_0304_0506_0708;
    gr.mmx_active = 1;
    gr.x87_tag_word = 0x6996;

    translate_caller(&mut vcpu, 0x80);
    let ok = unsafe { rax_jit_call(&mut gr, 0x100, 0x200, 0x80) };
    assert_eq!(ok, 1);
    assert_eq!(
        gr.get_zmm(1),
        expected,
        "callee destination was not returned"
    );
    assert_eq!(gr.get_zmm(2), source, "caller source was not preserved");
    assert_eq!(
        gr.get_zmm(31),
        [0x3131_3131_3131_3131; 8],
        "high ZMM state was not preserved"
    );
    assert_eq!(gr.k[4], mask);
    assert_eq!(gr.k[7], 0x7777_7777_7777_7777);
    assert_eq!(gr.mxcsr, 0x5f80, "callee MXCSR was not returned");
    assert_eq!(gr.mm[0], 0x0101_8284_0608_0A0C);
    assert_eq!(gr.mm[1], 0x0102_0304_0506_0708);
    // PADDB marks all x87 registers as valid.
    assert_eq!(gr.x87_tag_word, 0, "callee tag word was not returned");

    // A successful callout can change XCR0 before native execution resumes.
    // Publish that control state into GuestRegs so a later lowered XGETBV
    // in the same region observes the callee's value rather than the entry
    // snapshot.
    let xsetbv_callee = [
        0xB9, 0, 0, 0, 0, // mov ecx,0
        0xB8, 0xE7, 0, 0, 0, // mov eax,0xE7 (x87|SSE|AVX|AVX-512)
        0x31, 0xD2, // xor edx,edx
        0x0F, 0x01, 0xD1, // xsetbv
        0xC3, // ret
    ];
    mem.write_slice(&xsetbv_callee, GuestAddress(0x500))
        .unwrap();
    let ok = unsafe { rax_jit_call(&mut gr, 0x500, 0x600, 0x480) };
    assert_eq!(ok, 1);
    assert_eq!(gr.xcr0, 0xE7, "callee XCR0 was not returned");
    assert_eq!(gr.cr4, vcpu.sregs.cr4, "callee CR4 was not returned");

    // A returning callee may unmask SIMD exceptions with LDMXCSR. The helper
    // must publish that state but deopt at the exact return PC instead of
    // re-entering a native vector continuation that could raise host SIGFPE.
    let mut unmasking_callee = vec![
        0x0F, 0xAE, 0x15, 0x01, 0x00, 0x00, 0x00, // ldmxcsr 1(%rip)
        0xC3, // ret
    ];
    unmasking_callee.extend_from_slice(&0x5F00u32.to_le_bytes());
    mem.write_slice(&unmasking_callee, GuestAddress(0x700))
        .unwrap();
    gr.gpr[4] = 0x8000;
    gr.mxcsr = 0x1F80;
    let ok = unsafe { rax_jit_call(&mut gr, 0x700, 0x800, 0x680) };
    assert_eq!(ok, 0);
    assert_eq!(
        gr.exit_pc, 0x800,
        "deopt must resume after the completed CALL"
    );
    assert_eq!(gr.mxcsr, 0x5F00, "callee MXCSR was not returned");
    assert!(vcpu.jit_callout_exit.is_none());

    // A callee that mutates vector state and then yields HLT must publish
    // that state before returning `ok=0`; the run loop consumes the stashed
    // exit while leaving the interpreter state exactly at the yield.
    let mut yielding_callee = vec![
        0x62, 0xf1, 0x75, 0xcc, 0x72, 0xca, 0x07, 0x0f, 0xae, 0x15, 0x01, 0x00, 0x00, 0x00, 0xf4,
    ];
    yielding_callee.extend_from_slice(&0x7f80u32.to_le_bytes());
    mem.write_slice(&yielding_callee, GuestAddress(0x300))
        .unwrap();
    gr.set_zmm(1, [u64::MAX; 8]);
    gr.gpr[4] = 0x8000;
    let ok = unsafe { rax_jit_call(&mut gr, 0x300, 0x400, 0x280) };
    assert_eq!(ok, 0);
    assert_eq!(gr.get_zmm(1), expected, "bailing callee lost vector state");
    assert_eq!(gr.mxcsr, 0x7f80, "bailing callee lost MXCSR state");
    assert!(matches!(vcpu.jit_callout_exit, Some(VcpuExit::Hlt)));
}

#[test]
fn jit_callout_synchronizes_state_backed_sse4a_without_vector_trampoline() {
    use rax_smir::abi::x86_64::GuestRegs;

    let mem = Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x10000)]).unwrap());
    // extrq xmm1,8,4; ret
    mem.write_slice(
        &[0x66, 0x0F, 0x78, 0xC1, 0x08, 0x04, 0xC3],
        GuestAddress(0x100),
    )
    .unwrap();
    let mut vcpu = X86_64Vcpu::new(0, mem);
    vcpu.sregs.cr0 = 0x21;
    vcpu.sregs.cr4 = 0x20 | (1 << 9);
    vcpu.sregs.efer = 0x500;
    vcpu.sregs.cs.limit = u32::MAX;
    vcpu.sregs.cs.present = true;
    vcpu.sregs.cs.s = true;
    vcpu.sregs.cs.l = true;
    vcpu.set_sse4a_enabled(true);

    let original = [
        0xFEDC_BA98_7654_3210,
        0x1112_1314_1516_1718,
        0x2122_2324_2526_2728,
        0x3132_3334_3536_3738,
        0x4142_4344_4546_4748,
        0x5152_5354_5556_5758,
        0x6162_6364_6566_6768,
        0x7172_7374_7576_7778,
    ];
    let mut gr = GuestRegs::default();
    gr.ctx = (&mut vcpu as *mut X86_64Vcpu) as u64;
    gr.gpr[4] = 0x8000;
    gr.rflags = 0x2 | 0x08D5 | flags::bits::DF;
    gr.interrupt_flags = gr.rflags & crate::execute::system::X86_INTERRUPT_CONTROL_RFLAGS_MASK;
    gr.cr0 = vcpu.sregs.cr0;
    gr.cr4 = vcpu.sregs.cr4;
    gr.efer = vcpu.sregs.efer;
    gr.xmm_state_active = 1;
    gr.vector_active = 0;
    gr.set_zmm(1, original);
    gr.k[3] = 0xA5A5;
    gr.mxcsr = 0x5F80;

    translate_caller(&mut vcpu, 0x80);
    let ok = unsafe { rax_jit_call(&mut gr, 0x100, 0x200, 0x80) };

    assert_eq!(ok, 1);
    let mut expected = original;
    expected[0] = 0x21;
    assert_eq!(gr.get_zmm(1), expected);
    assert_eq!(gr.gpr[4], 0x8000, "CALL/RET stack balance");
    assert_eq!(gr.rflags, 0x2 | 0x08D5 | flags::bits::DF);
    assert_eq!(gr.k[3], 0xA5A5, "opmask state must remain inactive");
    assert_eq!(gr.mxcsr, 0x5F80, "MXCSR state must remain inactive");
}

#[test]
fn jit_callout_return_push_fault_deopts_at_call_pc_without_executing_target() {
    use rax_smir::abi::x86_64::GuestRegs;

    let (mut vcpu, memory) = test_vcpu_with_mem();
    memory
        .write_slice(&[0x48, 0xFF, 0xC0, 0xC3], GuestAddress(0x100))
        .unwrap();
    configure_long_mode_jit(&mut vcpu);

    let mut gr = GuestRegs::default();
    gr.ctx = (&mut vcpu as *mut X86_64Vcpu) as u64;
    gr.gpr[0] = 41;
    gr.gpr[4] = 0x10008;
    gr.rflags = 0x246;
    gr.interrupt_flags = gr.rflags & crate::execute::system::X86_INTERRUPT_CONTROL_RFLAGS_MASK;
    let call_pc = 0x80;

    let ok = unsafe { rax_jit_call(&mut gr, 0x100, 0x200, call_pc) };

    assert_eq!(ok, 0);
    assert_eq!(gr.exit_pc, call_pc);
    assert_eq!(gr.gpr[4], 0x10008, "faulting push must not update RSP");
    assert_eq!(gr.gpr[0], 41, "faulting CALL must not execute its target");
    assert_eq!(gr.rflags, 0x246);
    assert_eq!(vcpu.regs.rip, call_pc);
    assert!(vcpu.jit_callout_exit.is_none());
}

/// RAX_JIT_VERIFY repeats a region after its stores are undone. The region can
/// have read a stack slot before a CALL overwrote it.
#[test]
fn a_verified_call_records_what_its_pushes_replace() {
    use rax_smir::abi::x86_64::GuestRegs;

    const STACK: GuestAddress = GuestAddress(0x7FC0);
    // PUSH 5 or PUSH CS; POP RCX; RET
    let callees: [(bool, &[u8]); 4] = [
        (true, &[0x6A, 0x05, 0x59, 0xC3]),
        (true, &[0x66, 0x6A, 0x05, 0x66, 0x59, 0xC3]),
        (false, &[0x6A, 0x05, 0x59, 0xC3]),
        (false, &[0x0E, 0x59, 0xC3]),
    ];
    for (is_64_bit, callee) in callees {
        let (mut vcpu, memory) = test_vcpu_with_mem();
        configure_long_mode_jit(&mut vcpu);
        vcpu.sregs.cs.l = is_64_bit;
        vcpu.sregs.cs.db = !is_64_bit;
        vcpu.sregs.ss.db = !is_64_bit;
        memory.write_slice(callee, GuestAddress(0x100)).unwrap();
        let before: [u8; 0x40] = std::array::from_fn(|index| 0xA0 | index as u8);
        memory.write_slice(&before, STACK).unwrap();

        let mut gr = GuestRegs::default();
        gr.ctx = (&mut vcpu as *mut X86_64Vcpu) as u64;
        gr.gpr[4] = 0x8000;
        gr.rflags = 0x246;
        gr.interrupt_flags = gr.rflags & crate::execute::system::X86_INTERRUPT_CONTROL_RFLAGS_MASK;
        gr.cr0 = vcpu.sregs.cr0;
        gr.cr4 = vcpu.sregs.cr4;
        gr.efer = vcpu.sregs.efer;
        vcpu.jit_mem_log = Some(Vec::new());

        translate_caller(&mut vcpu, 0x80);
        // SAFETY: `gr` names the live CPU, which nothing else uses.
        let ok = unsafe { rax_jit_call(&mut gr, 0x100, 0x200, 0x80) };

        assert_eq!(ok, 1, "{callee:02x?}");
        let log = vcpu.jit_mem_log.take().unwrap();
        assert_eq!(log.len(), 2, "{callee:02x?}: {log:x?}");
        for (address, size, old) in log.into_iter().rev() {
            vcpu.write_mem(address, old, size).unwrap();
        }
        let mut after = [0; 0x40];
        memory.read_slice(&mut after, STACK).unwrap();
        assert_eq!(after, before, "{callee:02x?}");
    }
}

#[test]
fn jit_callout_resynchronizes_virtual_8086_as_effective_cpl3() {
    use rax_smir::abi::x86_64::GuestRegs;

    let (mut vcpu, _) = test_vcpu_with_mem();
    // VM has no meaning without CR0.PE. Native code never changes it, so that the
    // register file has it, too.
    vcpu.sregs.cr0 |= 1;
    vcpu.regs.rflags |= flags::bits::VM;
    vcpu.sregs.cs.selector = 0;
    vcpu.sregs.ss.base = 0x20000;

    let mut gr = GuestRegs::default();
    gr.ctx = (&mut vcpu as *mut X86_64Vcpu) as u64;
    gr.cr0 = vcpu.sregs.cr0;
    gr.gpr[4] = 0x10008;
    gr.rflags = 0x2 | flags::bits::VM | flags::bits::AC;
    gr.ac_flag = 1;
    gr.interrupt_flags = gr.rflags & crate::execute::system::X86_INTERRUPT_CONTROL_RFLAGS_MASK;

    let ok = unsafe { rax_jit_call(&mut gr, 0x100, 0x200, 0x80) };

    assert_eq!(ok, 0, "unmapped return-address push must deoptimize");
    assert_ne!(gr.rflags & flags::bits::VM, 0);
    assert_ne!(gr.interrupt_flags & flags::bits::VM, 0);
    assert_eq!(gr.rflags & flags::bits::AC, 0, "host image excludes AC");
    assert_eq!(gr.ac_flag, 1, "guest AC remains in its shadow field");
    assert_eq!(gr.cpl, 3, "virtual-8086 mode has effective CPL3");
}

#[test]
fn jit_compiles_and_executes_rip_relative_memory_indirect_call() {
    let (mut vcpu, memory) = test_vcpu_with_mem();
    // call qword ptr [rip+0x0ffa]; mov rbx,rax; jmp next; hlt
    memory
        .write_slice(
            &[
                0xFF, 0x15, 0xFA, 0x0F, 0x00, 0x00, 0x48, 0x89, 0xC3, 0xEB, 0x00, 0xF4,
            ],
            GuestAddress(0),
        )
        .unwrap();
    memory
        .write_slice(&0x2000u64.to_le_bytes(), GuestAddress(0x1000))
        .unwrap();
    memory
        .write_slice(&[0x48, 0xFF, 0xC0, 0xC3], GuestAddress(0x2000))
        .unwrap();
    configure_long_mode_jit(&mut vcpu);
    vcpu.regs.rax = 41;
    vcpu.regs.rbx = 0xDEAD_BEEF;
    vcpu.regs.rsp = 0x8000;

    let region = vcpu
        .jit_compile_region()
        .expect("compile RIP-relative CALL region")
        .expect("state-backed memory-indirect CALL should remain native");
    vcpu.jit_run_region_native(&region);

    assert_eq!(vcpu.regs.rax, 42);
    assert_eq!(vcpu.regs.rbx, 42, "native continuation did not resume");
    assert_eq!(vcpu.regs.rsp, 0x8000);
    assert_eq!(vcpu.regs.rip, 11);
}

#[test]
fn jit_compiles_and_executes_eip_relative_addr32_memory_call() {
    let (mut vcpu, memory) = test_vcpu_with_mem();
    // 67 call qword ptr [eip+0xff9]; mov rbx,rdx; jmp next; hlt.
    // The seven-byte CALL ends at 7, so the pointer is read at 1000h.
    memory
        .write_slice(
            &[
                0x67, 0xFF, 0x15, 0xF9, 0x0F, 0x00, 0x00, 0x48, 0x89, 0xD3, 0xEB, 0x00, 0xF4,
            ],
            GuestAddress(0),
        )
        .unwrap();
    memory
        .write_slice(&0x2000u64.to_le_bytes(), GuestAddress(0x1000))
        .unwrap();
    memory
        .write_slice(&[0x48, 0xFF, 0xC2, 0xC3], GuestAddress(0x2000))
        .unwrap();
    configure_long_mode_jit(&mut vcpu);
    vcpu.regs.rdx = 41;
    vcpu.regs.rbx = 0xDEAD_BEEF;
    vcpu.regs.rsp = 0x8000;

    let region = vcpu
        .jit_compile_region()
        .expect("compile EIP-relative addr32 CALL region")
        .expect("EIP-relative addr32 CALL should remain native");
    vcpu.jit_run_region_native(&region);

    assert_eq!(vcpu.regs.rdx, 42);
    assert_eq!(vcpu.regs.rbx, 42, "native continuation did not resume");
    assert_eq!(vcpu.regs.rsp, 0x8000);
    assert_eq!(vcpu.regs.rip, 12);
}

#[test]
fn jit_addr32_memory_call_wraps_base_index_and_discards_high_halves() {
    let (mut vcpu, memory) = test_vcpu_with_mem();
    // 67 call qword ptr [eax+ecx*4+20h].
    memory
        .write_slice(
            &[
                0x67, 0xFF, 0x54, 0x88, 0x20, 0x48, 0x89, 0xD3, 0xEB, 0x00, 0xF4,
            ],
            GuestAddress(0),
        )
        .unwrap();
    memory
        .write_slice(&0x2000u64.to_le_bytes(), GuestAddress(0x20))
        .unwrap();
    memory
        .write_slice(&[0x48, 0xFF, 0xC2, 0xC3], GuestAddress(0x2000))
        .unwrap();
    configure_long_mode_jit(&mut vcpu);
    vcpu.regs.rax = 0xABCD_EF01_FFFF_FF00;
    vcpu.regs.rcx = 0x1234_5678_0000_0040;
    vcpu.regs.rdx = 41;
    vcpu.regs.rbx = 0xDEAD_BEEF;
    vcpu.regs.rsp = 0x8000;

    // FFFFFF00h + 40h*4 + 20h = 20h modulo 2^32.
    let region = vcpu
        .jit_compile_region()
        .expect("compile wrapped addr32 SIB CALL region")
        .expect("state-backed addr32 SIB CALL should remain native");
    vcpu.jit_run_region_native(&region);

    assert_eq!(vcpu.regs.rax, 0xABCD_EF01_FFFF_FF00);
    assert_eq!(vcpu.regs.rcx, 0x1234_5678_0000_0040);
    assert_eq!(vcpu.regs.rdx, 42);
    assert_eq!(vcpu.regs.rbx, 42);
    assert_eq!(vcpu.regs.rsp, 0x8000);
    assert_eq!(vcpu.regs.rip, 10);
}

#[test]
fn jit_addr32_memory_call_adds_fs_after_wrapped_offset() {
    let (mut vcpu, memory) = test_vcpu_with_mem();
    // FS:67 call qword ptr [eax+20h].
    memory
        .write_slice(
            &[
                0x64, 0x67, 0xFF, 0x50, 0x20, 0x48, 0x89, 0xD3, 0xEB, 0x00, 0xF4,
            ],
            GuestAddress(0),
        )
        .unwrap();
    memory
        .write_slice(&0x2000u64.to_le_bytes(), GuestAddress(0x110))
        .unwrap();
    memory
        .write_slice(&[0x48, 0xFF, 0xC2, 0xC3], GuestAddress(0x2000))
        .unwrap();
    configure_long_mode_jit(&mut vcpu);
    vcpu.sregs.fs.base = 0x100;
    vcpu.regs.rax = 0xABCD_EF01_FFFF_FFF0;
    vcpu.regs.rdx = 41;
    vcpu.regs.rbx = 0xDEAD_BEEF;
    vcpu.regs.rsp = 0x8000;

    // (FFFFFFF0h + 20h) mod 2^32 = 10h, then FS.base yields 110h.
    let region = vcpu
        .jit_compile_region()
        .expect("compile FS addr32 CALL region")
        .expect("FS addr32 CALL should remain native");
    vcpu.jit_run_region_native(&region);

    assert_eq!(vcpu.regs.rdx, 42);
    assert_eq!(vcpu.regs.rbx, 42);
    assert_eq!(vcpu.regs.rsp, 0x8000);
    assert_eq!(vcpu.regs.rip, 10);
}

#[test]
fn jit_memory_indirect_call_uses_pre_push_rsp_for_target_operand() {
    let (mut vcpu, memory) = test_vcpu_with_mem();
    // call qword ptr [rsp]; mov rbx,rax; jmp next; hlt
    memory
        .write_slice(
            &[0xFF, 0x14, 0x24, 0x48, 0x89, 0xC3, 0xEB, 0x00, 0xF4],
            GuestAddress(0),
        )
        .unwrap();
    memory
        .write_slice(&0x2000u64.to_le_bytes(), GuestAddress(0x8000))
        .unwrap();
    memory
        .write_slice(&[0x48, 0xFF, 0xC0, 0xC3], GuestAddress(0x2000))
        .unwrap();
    configure_long_mode_jit(&mut vcpu);
    vcpu.regs.rax = 41;
    vcpu.regs.rbx = 0xDEAD_BEEF;
    vcpu.regs.rsp = 0x8000;

    let region = vcpu
        .jit_compile_region()
        .expect("compile RSP-relative CALL region")
        .expect("CALL [RSP] should retain a state-backed target");
    vcpu.jit_run_region_native(&region);

    let mut target_bytes = [0u8; 8];
    memory
        .read_slice(&mut target_bytes, GuestAddress(0x8000))
        .unwrap();
    assert_eq!(u64::from_le_bytes(target_bytes), 0x2000);
    assert_eq!(vcpu.regs.rax, 42);
    assert_eq!(vcpu.regs.rbx, 42);
    assert_eq!(vcpu.regs.rsp, 0x8000);
    assert_eq!(vcpu.regs.rip, 8);
}

#[test]
fn jit_memory_indirect_call_target_fault_restarts_at_call_without_stack_effect() {
    let (mut vcpu, memory) = test_vcpu_with_mem();
    // The 8-byte target begins at 0xffff and crosses the mapped-memory end.
    // The continuation is otherwise native, proving the CALL itself was
    // admitted before the target load deoptimized.
    memory
        .write_slice(
            &[
                0xFF, 0x15, 0xF9, 0xFF, 0x00, 0x00, 0x48, 0xFF, 0xC0, 0xEB, 0x00, 0xF4,
            ],
            GuestAddress(0),
        )
        .unwrap();
    configure_long_mode_jit(&mut vcpu);
    vcpu.regs.rax = 41;
    vcpu.regs.rsp = 0x8000;
    let original_flags = vcpu.regs.rflags;

    let region = vcpu
        .jit_compile_region()
        .expect("compile faulting target-load region")
        .expect("state-backed memory-indirect CALL should be JIT eligible");
    vcpu.jit_run_region_native(&region);

    assert_eq!(vcpu.regs.rip, 0, "target fault must restart the CALL");
    assert_eq!(vcpu.regs.rsp, 0x8000, "target fault must precede the push");
    assert_eq!(vcpu.regs.rax, 41, "continuation must not execute");
    assert_eq!(vcpu.regs.rflags, original_flags);
}

#[test]
fn jit_addr32_memory_call_target_fault_restarts_without_stack_effect() {
    let (mut vcpu, memory) = test_vcpu_with_mem();
    // The addr32 EIP-relative pointer begins at FFFFh and crosses the mapped
    // memory end. The continuation would increment RDX if the fault leaked.
    memory
        .write_slice(
            &[
                0x67, 0xFF, 0x15, 0xF8, 0xFF, 0x00, 0x00, 0x48, 0xFF, 0xC2, 0xEB, 0x00, 0xF4,
            ],
            GuestAddress(0),
        )
        .unwrap();
    configure_long_mode_jit(&mut vcpu);
    vcpu.regs.rdx = 41;
    vcpu.regs.rsp = 0x8000;
    let original_flags = vcpu.regs.rflags;

    let region = vcpu
        .jit_compile_region()
        .expect("compile faulting addr32 target-load region")
        .expect("addr32 memory-indirect CALL should be JIT eligible");
    vcpu.jit_run_region_native(&region);

    assert_eq!(vcpu.regs.rip, 0, "target fault must restart the CALL");
    assert_eq!(vcpu.regs.rsp, 0x8000, "target fault must precede the push");
    assert_eq!(vcpu.regs.rdx, 41, "continuation must not execute");
    assert_eq!(vcpu.regs.rflags, original_flags);
}

#[test]
fn jit_memory_indirect_call_stack_fault_restarts_at_call_without_target_execution() {
    let (mut vcpu, memory) = test_vcpu_with_mem();
    memory
        .write_slice(
            &[
                0xFF, 0x15, 0xFA, 0x0F, 0x00, 0x00, 0x48, 0x89, 0xC3, 0xEB, 0x00, 0xF4,
            ],
            GuestAddress(0),
        )
        .unwrap();
    memory
        .write_slice(&0x2000u64.to_le_bytes(), GuestAddress(0x1000))
        .unwrap();
    memory
        .write_slice(&[0x48, 0xFF, 0xC0, 0xC3], GuestAddress(0x2000))
        .unwrap();
    configure_long_mode_jit(&mut vcpu);
    vcpu.regs.rax = 41;
    vcpu.regs.rbx = 0xDEAD_BEEF;
    vcpu.regs.rsp = 0x10008;

    let region = vcpu
        .jit_compile_region()
        .expect("compile stack-faulting CALL region")
        .expect("memory-indirect CALL should be JIT eligible");
    vcpu.jit_run_region_native(&region);

    assert_eq!(vcpu.regs.rip, 0, "stack fault must restart the CALL");
    assert_eq!(vcpu.regs.rsp, 0x10008, "faulting push must not update RSP");
    assert_eq!(
        vcpu.regs.rax, 41,
        "callee must not execute after push failure"
    );
    assert_eq!(vcpu.regs.rbx, 0xDEAD_BEEF, "continuation must not execute");
}

#[test]
fn jit_callouts_support_mode32_and_virtual_8086_mode() {
    // Virtual-8086 mode: call +1 (target 4); hlt; ret.
    let (mut vm86, vm86_mem) = test_vcpu_with_mem();
    vm86_mem
        .write_slice(&[0xE8, 0x01, 0x00, 0xF4, 0xC3], GuestAddress(0x1000))
        .unwrap();
    vm86.sregs.cr0 |= 1;
    vm86.sregs.cs = x86_real_mode_segment(0x100, true);
    vm86.sregs.ss = x86_real_mode_segment(0x200, true);
    vm86.regs.rip = 0;
    vm86.regs.rsp = 0x4000;
    vm86.regs.rflags = 0x2 | crate::flags::bits::VM;
    vm86.set_jit_call(true);
    let region = vm86
        .jit_compile_region()
        .expect("virtual-8086 region query")
        .expect("near CALL in virtual-8086 mode");
    vm86.jit_run_region_native(&region);
    assert_ne!(vm86.regs.rip, 0, "native code executes the call");
    let return_address: u16 = vm86_mem.read_obj(GuestAddress(0x5FFE)).unwrap();
    assert_eq!(return_address, 3);
    while vm86.regs.rip != 3 {
        assert!(vm86.step().expect("RET in virtual-8086 mode").is_none());
    }
    assert_eq!(vm86.regs.rsp, 0x4000);

    // 32-bit compatibility/protected mode (both flat SS.DB=1 and 16-bit stack
    // SS.DB=0) executes near CALL/RET natively and matches direct execution.
    // Code: call +1 (target 6); hlt; inc eax; ret.
    let code = [0xE8, 0x01, 0x00, 0x00, 0x00, 0xF4, 0x40, 0xC3];
    for ss_db in [true, false] {
        // When SS.DB=1, ESP is 32-bit and must point into mapped RAM; when
        // SS.DB=0, 16-bit SP addresses mapped RAM while preserving ESP[31:16].
        let initial_rsp = if ss_db { 0x8000 } else { 0xDEAD_8000 };
        let (mut direct, direct_mem) = test_vcpu_with_mem();
        direct_mem.write_slice(&code, GuestAddress(0)).unwrap();
        direct.sregs.cs.db = true;
        direct.sregs.cs.l = false;
        direct.sregs.ss.db = ss_db;
        direct.regs.rip = 0;
        direct.regs.rax = 41;
        direct.regs.rsp = initial_rsp;
        direct.regs.rflags = 0x2;
        while direct.regs.rip != 5 {
            assert!(direct.step().expect("direct Mode32 CALL/RET").is_none());
        }

        let (mut jit, jit_mem) = test_vcpu_with_mem();
        jit_mem.write_slice(&code, GuestAddress(0)).unwrap();
        jit.sregs.cs.db = true;
        jit.sregs.cs.l = false;
        jit.sregs.ss.db = ss_db;
        jit.regs.rip = 0;
        jit.regs.rax = 41;
        jit.regs.rsp = initial_rsp;
        jit.regs.rflags = 0x2;
        jit.set_jit_call(true);
        let region = jit
            .jit_compile_region()
            .expect("Mode32 near CALL/RET compile")
            .expect("Mode32 near CALL/RET must be JIT eligible");
        jit.jit_run_region_native(&region);
        while jit.regs.rip != 5 {
            assert!(jit.step().expect("post-region Mode32 step").is_none());
        }

        assert_eq!(jit.regs.rax, 42, "ss_db={ss_db}");
        assert_eq!(jit.regs.rax, direct.regs.rax, "ss_db={ss_db}");
        assert_eq!(jit.regs.rsp, direct.regs.rsp, "ss_db={ss_db}");
        assert_eq!(jit.regs.rflags, direct.regs.rflags, "ss_db={ss_db}");
    }
}

#[test]
fn jit_near_branches_ignore_operand_size_override_in_64_bit_code() {
    // 66 67 call qword ptr [eip+0xff8]; 66 jmp +1; hlt; hlt. The callee is
    // inc eax; 66 ret 8. A 64-bit code segment forces 64 bits for all of them.
    let caller = [
        0x66, 0x67, 0xFF, 0x15, 0xF8, 0x0F, 0x00, 0x00, // call qword ptr [1000h]
        0x66, 0xE9, 0x01, 0x00, 0x00, 0x00, // jmp 0fh
        0xF4, 0xF4,
    ];
    let callee = [0xFF, 0xC0, 0x66, 0xC2, 0x08, 0x00];
    let build = || {
        let (mut vcpu, memory) = test_vcpu_with_mem();
        memory.write_slice(&caller, GuestAddress(0)).unwrap();
        memory.write_slice(&callee, GuestAddress(0x2000)).unwrap();
        memory
            .write_slice(&0x2000u64.to_le_bytes(), GuestAddress(0x1000))
            .unwrap();
        configure_long_mode_jit(&mut vcpu);
        vcpu.regs.rsp = 0x8000;
        vcpu.regs.rax = 41;
        (vcpu, memory)
    };

    let (mut direct, direct_memory) = build();
    for _ in 0..4 {
        assert!(direct.step().expect("direct near branch").is_none());
    }
    assert_eq!(direct.regs.rip, 0xF);
    assert_eq!(direct.regs.rax, 42);
    assert_eq!(direct.regs.rsp, 0x8008);

    let (mut jit, jit_memory) = build();
    let region = jit
        .jit_compile_region()
        .expect("prefixed near branch JIT query")
        .expect("prefixed near branches must be JIT eligible");
    jit.jit_run_region_native(&region);
    assert_eq!(jit.regs.rip, direct.regs.rip);
    assert_eq!(jit.regs.rax, direct.regs.rax);
    assert_eq!(jit.regs.rsp, direct.regs.rsp);
    let return_slot = |memory: &GuestMemoryMmap| {
        let mut bytes = [0u8; 8];
        memory.read_slice(&mut bytes, GuestAddress(0x7FF8)).unwrap();
        u64::from_le_bytes(bytes)
    };
    assert_eq!(return_slot(&direct_memory), 8);
    assert_eq!(return_slot(&jit_memory), 8);
}

#[test]
fn jit_verifier_ignores_region_exit_pc_visited_inside_a_callout() {
    let (mut vcpu, memory) = test_vcpu_with_mem();
    // Caller: call 100h; inc eax; jmp 400h. Address 400h lies outside the
    // 4096-byte lift window and is therefore the region's native exit. The
    // callee deliberately visits 1400h on its way to RET, before the caller
    // later reaches the same PC as the real region handoff.
    memory
        .write_slice(
            &[
                0xE8, 0xFB, 0x00, 0x00, 0x00, // call 100h
                0xFF, 0xC0, // inc eax
                0xE9, 0xF4, 0x13, 0x00, 0x00, // jmp 1400h (rel = 0x1400 - 0x0c = 0x13f4)
            ],
            GuestAddress(0),
        )
        .unwrap();
    memory
        .write_slice(
            &[
                0xE9, 0xFB, 0x12, 0x00,
                0x00, // 100h: jmp 1400h (rel = 0x1400 - 0x105 = 0x12fb)
                0xC3, // 105h: ret
            ],
            GuestAddress(0x100),
        )
        .unwrap();
    memory
        .write_slice(
            &[0xE9, 0x00, 0xED, 0xFF, 0xFF], // 1400h: jmp 105h (rel = 0x105 - 0x1405 = -0x1300)
            GuestAddress(0x1400),
        )
        .unwrap();
    configure_long_mode_jit(&mut vcpu);
    vcpu.regs.rax = 41;
    vcpu.regs.rsp = 0x8000;

    let region = vcpu
        .jit_compile_region()
        .expect("compile callout collision region")
        .expect("callout collision region must be JIT eligible");
    assert_eq!(region.callout_boundaries, vec![(0, 5)]);
    vcpu.jit_run_region_verified(&region);

    assert_eq!(vcpu.regs.rax, 42);
    assert_eq!(vcpu.regs.rsp, 0x8000);
    assert_eq!(vcpu.regs.rip, 0x1400);
}
