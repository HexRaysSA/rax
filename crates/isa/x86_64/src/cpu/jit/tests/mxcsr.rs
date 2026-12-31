//! CPU-level native x86-64 JIT differentials for MXCSR memory operations.

use super::census::machine::{Machine, Mode};
use super::host::{HostLevel, REDUCED};
use super::random_operands::on_level;
use super::*;
use std::sync::Arc;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

const DEST: u64 = 0x4000;
const STACK: u64 = 0x8000;
const MXCSR: u32 = 0xFFE5;

fn memory_with_code(code: &[u8]) -> Arc<GuestMemoryMmap> {
    let memory =
        Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x10000)]).unwrap());
    memory.write_slice(code, GuestAddress(0)).unwrap();
    memory
}

fn test_vcpu(memory: Arc<GuestMemoryMmap>) -> X86_64Vcpu {
    let mut vcpu = X86_64Vcpu::new(0, memory);
    vcpu.sregs.efer = 1 << 10;
    vcpu.sregs.cs.l = true;
    vcpu.sregs.cs.selector = 0;
    vcpu.sregs.cr0 = 0x21;
    vcpu.regs.rip = 0;
    vcpu.regs.rsp = STACK;
    vcpu.regs.rbp = 0x7000;
    vcpu.regs.rbx = DEST;
    vcpu.regs.rax = 0xA5A5_5A5A_DEAD_BEEF;
    vcpu.regs.rflags = 0x2 | 0x08D5 | (1 << 10);
    vcpu.mxcsr = MXCSR;
    vcpu.set_jit_mem(true);
    vcpu.set_jit_call(false);
    vcpu
}

fn run_direct_to(vcpu: &mut X86_64Vcpu, target: u64) {
    for _ in 0..32 {
        if vcpu.regs.rip == target {
            return;
        }
        assert!(
            vcpu.step().expect("direct MXCSR sequence").is_none(),
            "unexpected direct exit at {:#x}",
            vcpu.regs.rip
        );
    }
    panic!("direct execution did not reach {target:#x}");
}

#[test]
fn jit_unmasked_mxcsr_executes_exception_free_replay_and_rejects_fp_arithmetic() {
    let safe = [0x66, 0x0F, 0x38, 0x17, 0xC1, 0xEB, 0x00, 0xF4]; // PTEST XMM0,XMM1
    let unsafe_fp = [
        &[0x0F, 0x58, 0xC1, 0xEB, 0x00, 0xF4][..], // ADDPS XMM0,XMM1
        &[0xC5, 0xFB, 0x2D, 0x03, 0xEB, 0x00, 0xF4], // VCVTSD2SI EAX,[RBX]
        &[0xC5, 0xFA, 0x2C, 0x03, 0xEB, 0x00, 0xF4], // VCVTTSS2SI EAX,[RBX]
    ];
    for mxcsr in [0x0041, 0x0000, 0x1F00] {
        let mut direct = test_vcpu(memory_with_code(&safe));
        let mut native = test_vcpu(memory_with_code(&safe));
        for cpu in [&mut direct, &mut native] {
            cpu.mxcsr = mxcsr;
            cpu.regs.xmm[0] = [0x7FF0_0000_0000_0001, u64::MAX];
            cpu.regs.xmm[1] = [u64::MAX, 0];
        }
        run_direct_to(&mut direct, 7);
        for code in unsafe_fp {
            let mut rejected = test_vcpu(memory_with_code(code));
            rejected.mxcsr = mxcsr;
            let region = rejected.jit_compile_region().unwrap();
            assert!(region.is_none(), "{code:02X?}");
        }
        if !rax_smir_x86_64::admission::x86_native_unmasked_mxcsr_supported() {
            assert!(native.jit_compile_region().unwrap().is_none());
            continue;
        }
        let region = native
            .jit_compile_region()
            .expect("compile safe replay")
            .expect("unmasked exception-free replay must be admitted");
        assert!(region.uses_vector);
        native.jit_run_region_native(&region);
        assert_eq!(native.regs.rip, direct.regs.rip);
        assert_eq!(native.regs.rflags, direct.regs.rflags);
        assert_eq!(native.regs.xmm, direct.regs.xmm);
        assert_eq!(native.mxcsr, direct.mxcsr);
    }
}

fn exception_without_idt(vcpu: &mut X86_64Vcpu) -> String {
    format!(
        "{:#}",
        vcpu.step()
            .expect_err("exception delivery must fail against the empty test IDT")
    )
}

fn read_u32(memory: &GuestMemoryMmap, addr: u64) -> u32 {
    let mut bytes = [0u8; 4];
    memory.read_slice(&mut bytes, GuestAddress(addr)).unwrap();
    u32::from_le_bytes(bytes)
}

#[test]
fn direct_mxcsr_load_reserved_bits_raise_precise_gp_without_commit() {
    for (name, instruction) in [
        ("legacy", &[0x0F, 0xAE, 0x13][..]),
        ("VEX.W0", &[0xC5, 0xF8, 0xAE, 0x13][..]),
        ("VEX.W1", &[0xC4, 0xE1, 0xF8, 0xAE, 0x13][..]),
    ] {
        let memory = memory_with_code(instruction);
        memory
            .write_slice(&0x0001_1F80u32.to_le_bytes(), GuestAddress(DEST))
            .unwrap();
        let mut vcpu = test_vcpu(memory);
        let before = (vcpu.mxcsr, vcpu.regs.clone());

        let error = exception_without_idt(&mut vcpu);
        assert!(
            error.contains("IDT entry 13 not present"),
            "{name}: wrong exception: {error}"
        );
        assert_eq!(vcpu.mxcsr, before.0, "{name}: MXCSR");
        assert_eq!(vcpu.regs.rip, 0, "{name}: fault RIP");
        assert_eq!(vcpu.regs.rax, before.1.rax, "{name}: RAX");
        assert_eq!(vcpu.regs.rbx, before.1.rbx, "{name}: RBX");
        assert_eq!(vcpu.regs.rflags, before.1.rflags, "{name}: RFLAGS");
    }
}

#[test]
fn jit_mxcsr_loads_match_direct_at_the_exact_completed_instruction_frontier() {
    const LOADED_MXCSR: u32 = 0x3F80;

    for (name, instruction) in [
        ("legacy", &[0x0F, 0xAE, 0x13][..]),
        ("VEX.W0", &[0xC5, 0xF8, 0xAE, 0x13][..]),
        ("VEX.W1", &[0xC4, 0xE1, 0xF8, 0xAE, 0x13][..]),
    ] {
        let mut code = instruction.to_vec();
        code.extend_from_slice(&[0xEB, 0x00, 0xF4]);
        let direct_memory = memory_with_code(&code);
        let native_memory = memory_with_code(&code);
        for memory in [&direct_memory, &native_memory] {
            memory
                .write_slice(&LOADED_MXCSR.to_le_bytes(), GuestAddress(DEST))
                .unwrap();
        }
        let mut direct = test_vcpu(direct_memory);
        let mut native = test_vcpu(native_memory.clone());

        // The JMP follows the load.
        let halt = instruction.len() as u64 + 2;
        run_direct_to(&mut direct, halt);
        let region = native
            .jit_compile_region()
            .unwrap_or_else(|error| panic!("{name}: compile error: {error:?}"))
            .unwrap_or_else(|| panic!("{name}: MXCSR load must be native eligible"));
        assert!(!region.uses_vector, "{name}");
        assert!(!region.uses_xmm_state, "{name}");
        assert!(region.uses_mxcsr_state, "{name}");
        native.jit_run_region_native(&region);

        assert_eq!(native.mxcsr, direct.mxcsr, "{name}: MXCSR");
        assert_eq!(native.mxcsr, LOADED_MXCSR, "{name}: loaded value");
        assert_eq!(native.regs.rax, direct.regs.rax, "{name}: RAX");
        assert_eq!(native.regs.rbx, direct.regs.rbx, "{name}: RBX");
        assert_eq!(native.regs.rflags, direct.regs.rflags, "{name}: RFLAGS");
        assert_eq!(native.regs.rip, halt, "{name}: end of the region");

        // A load of other exception masks is the last instruction.
        let mut native = test_vcpu(native_memory);
        native.mxcsr = 0x1F00;
        native.jit_run_region_native(&region);
        assert_eq!(native.mxcsr, LOADED_MXCSR, "{name}: loaded value");
        assert_eq!(native.regs.rflags, direct.regs.rflags, "{name}: RFLAGS");
        assert_eq!(
            native.regs.rip,
            instruction.len() as u64,
            "{name}: completed-instruction frontier"
        );
    }
}

#[test]
fn jit_mxcsr_load_address_forms_match_direct_with_exact_width_arithmetic() {
    const LOADED_MXCSR: u32 = 0x7F80;

    for (name, instruction, address_case) in [
        (
            "RIP-relative",
            &[0x0F, 0xAE, 0x15, 0xF9, 0x3F, 0x00, 0x00][..],
            0u8,
        ),
        (
            "absolute-SIB",
            &[0x0F, 0xAE, 0x14, 0x25, 0x00, 0x40, 0x00, 0x00],
            0,
        ),
        ("addr32-wrap-SIB", &[0x67, 0x0F, 0xAE, 0x14, 0x77], 1),
        ("FS-base", &[0x64, 0x0F, 0xAE, 0x13], 2),
        ("base-index-scale", &[0x0F, 0xAE, 0x14, 0x4B], 3),
        ("RSP-base", &[0x0F, 0xAE, 0x54, 0x24, 0x08], 4),
        ("RBP-base", &[0x0F, 0xAE, 0x55, 0x00], 5),
    ] {
        let mut code = instruction.to_vec();
        code.extend_from_slice(&[0xEB, 0x00, 0xF4]);
        let direct_memory = memory_with_code(&code);
        let native_memory = memory_with_code(&code);
        for memory in [&direct_memory, &native_memory] {
            memory
                .write_slice(&LOADED_MXCSR.to_le_bytes(), GuestAddress(DEST))
                .unwrap();
        }
        let mut direct = test_vcpu(direct_memory);
        let mut native = test_vcpu(native_memory);
        for vcpu in [&mut direct, &mut native] {
            match address_case {
                0 => {}
                1 => {
                    vcpu.regs.rdi = 0xFFFF_FFFF_0000_3FF0;
                    vcpu.regs.rsi = 0x8000_0000_0000_0008;
                }
                2 => {
                    vcpu.sregs.fs.base = 0x1000;
                    vcpu.regs.rbx = 0x3000;
                }
                3 => {
                    vcpu.regs.rbx = 0x3FE0;
                    vcpu.regs.rcx = 0x10;
                }
                4 => vcpu.regs.rsp = DEST - 8,
                5 => vcpu.regs.rbp = DEST,
                _ => unreachable!(),
            }
        }

        // The JMP follows the load.
        let halt = instruction.len() as u64 + 2;
        run_direct_to(&mut direct, halt);
        let region = native
            .jit_compile_region()
            .unwrap_or_else(|error| panic!("{name}: compile error: {error:?}"))
            .unwrap_or_else(|| panic!("{name}: addressed LDMXCSR must be native eligible"));
        native.jit_run_region_native(&region);

        assert_eq!(native.mxcsr, LOADED_MXCSR, "{name}: loaded value");
        assert_eq!(native.mxcsr, direct.mxcsr, "{name}: MXCSR");
        assert_eq!(native.regs.rip, halt, "{name}: PC");
        assert_eq!(native.regs.rsp, direct.regs.rsp, "{name}: RSP");
        assert_eq!(native.regs.rbp, direct.regs.rbp, "{name}: RBP");
        assert_eq!(native.regs.rflags, direct.regs.rflags, "{name}: RFLAGS");
    }
}

#[test]
fn jit_mxcsr_load_reserved_bits_deopt_precisely_without_commit() {
    for (name, instruction) in [
        ("legacy", &[0x0F, 0xAE, 0x13][..]),
        ("VEX.W0", &[0xC5, 0xF8, 0xAE, 0x13][..]),
        ("VEX.W1", &[0xC4, 0xE1, 0xF8, 0xAE, 0x13][..]),
    ] {
        let mut code = instruction.to_vec();
        code.extend_from_slice(&[0xEB, 0x00, 0xF4]);
        let memory = memory_with_code(&code);
        memory
            .write_slice(&0x0001_1F80u32.to_le_bytes(), GuestAddress(DEST))
            .unwrap();
        let mut native = test_vcpu(memory);
        let before = (
            native.mxcsr,
            native.regs.rax,
            native.regs.rbx,
            native.regs.rflags,
        );

        let region = native
            .jit_compile_region()
            .unwrap_or_else(|error| panic!("{name}: compile error: {error:?}"))
            .unwrap_or_else(|| panic!("{name}: dynamic reserved-bit guard must be native"));
        native.jit_run_region_native(&region);
        assert_eq!(native.regs.rip, 0, "{name}: fault restart PC");
        assert_eq!(
            (
                native.mxcsr,
                native.regs.rax,
                native.regs.rbx,
                native.regs.rflags,
            ),
            before,
            "{name}: reserved-bit path committed state"
        );
        let error = exception_without_idt(&mut native);
        assert!(
            error.contains("IDT entry 13 not present"),
            "{name}: wrong replay exception: {error}"
        );
    }
}

#[test]
fn jit_mxcsr_load_memory_fault_is_precise_and_noncommitting() {
    let code = [0x0F, 0xAE, 0x13, 0xEB, 0x00, 0xF4];
    let memory = memory_with_code(&code);
    let mut native = test_vcpu(memory);
    native.regs.rbx = 0x20_000;
    let before = (
        native.mxcsr,
        native.regs.rax,
        native.regs.rbx,
        native.regs.rflags,
    );

    let region = native
        .jit_compile_region()
        .expect("compile faulting MXCSR-load region")
        .expect("dynamic memory fault must not block admission");
    assert!(region.uses_mxcsr_state);
    native.jit_run_region_native(&region);

    assert_eq!(native.regs.rip, 0, "fault must restart LDMXCSR");
    assert_eq!(
        (
            native.mxcsr,
            native.regs.rax,
            native.regs.rbx,
            native.regs.rflags,
        ),
        before,
        "faulting LDMXCSR committed architectural state"
    );
    assert!(
        native.step().is_err(),
        "direct replay must deliver the guest memory fault"
    );
    assert_eq!(native.regs.rip, 0);
}

#[test]
fn jit_mxcsr_load_deopts_before_an_mmio_read() {
    const LAPIC_BASE: u64 = 0xFEE0_0000;
    let code = [0x0F, 0xAE, 0x13, 0xEB, 0x00, 0xF4];
    let memory = memory_with_code(&code);
    let mut native = test_vcpu(memory);
    native.regs.rbx = LAPIC_BASE;
    let before = (
        native.mxcsr,
        native.regs.rax,
        native.regs.rbx,
        native.regs.rflags,
    );

    let region = native
        .jit_compile_region()
        .expect("compile MMIO-source MXCSR-load region")
        .expect("dynamic RAM/MMIO classification must not block admission");
    native.jit_run_region_native(&region);
    assert_eq!(native.regs.rip, 0, "native helper speculatively read MMIO");
    assert_eq!(
        (
            native.mxcsr,
            native.regs.rax,
            native.regs.rbx,
            native.regs.rflags,
        ),
        before,
        "MMIO preflight committed architectural state"
    );

    assert!(
        native
            .step()
            .expect("single direct LAPIC-backed LDMXCSR")
            .is_none()
    );
    assert_eq!(native.regs.rip, 3);
}

#[test]
fn jit_rex2_mxcsr_load_admission_is_dynamic_and_apx_precedes_memory() {
    const LOADED_MXCSR: u32 = 0x5F80;
    // REX2.M=1 LDMXCSR [R31]; JMP HLT; HLT.
    let code = [0xD5, 0x91, 0xAE, 0x17, 0xEB, 0x00, 0xF4];
    let memory = memory_with_code(&code);
    memory
        .write_slice(&LOADED_MXCSR.to_le_bytes(), GuestAddress(DEST))
        .unwrap();

    let mut disabled = test_vcpu(memory.clone());
    disabled.regs.r31 = 0x20_000;
    disabled.set_apx_enabled(true);
    let region = disabled
        .jit_compile_region()
        .expect("compile REX2 MXCSR-load region")
        .expect("REX2 LDMXCSR must retain a dynamic APX guard");
    disabled.set_apx_enabled(false);
    disabled.sregs.cr0 |= 1 << 3;
    let before = (disabled.mxcsr, disabled.regs.r31, disabled.regs.rflags);
    assert!(disabled.jit_compile_region().unwrap().is_none());
    disabled.jit_run_region_native(&region);
    assert_eq!(disabled.regs.rip, 0);
    assert_eq!(
        (disabled.mxcsr, disabled.regs.r31, disabled.regs.rflags),
        before
    );
    assert!(exception_without_idt(&mut disabled).contains("IDT entry 6 not present"));

    let mut direct = test_vcpu(memory.clone());
    let mut native = test_vcpu(memory);
    for vcpu in [&mut direct, &mut native] {
        vcpu.regs.r31 = DEST;
        vcpu.set_apx_enabled(true);
    }
    run_direct_to(&mut direct, 6);
    let region = native
        .jit_compile_region()
        .expect("compile enabled REX2 MXCSR-load region")
        .expect("enabled REX2 LDMXCSR must be native eligible");
    native.jit_run_region_native(&region);
    assert_eq!(native.regs.rip, direct.regs.rip);
    assert_eq!(native.mxcsr, LOADED_MXCSR);
    assert_eq!(native.mxcsr, direct.mxcsr);
    assert_eq!(native.regs.r31, direct.regs.r31);
    assert_eq!(native.regs.rflags, direct.regs.rflags);
}

#[test]
fn jit_mxcsr_ts_guard_deopts_before_loads_and_stores_for_legacy_and_vex() {
    const LOAD_VALUE: u32 = 0x5F80;
    const STORE_SENTINEL: u32 = 0xDEAD_BEEF;

    for (name, instruction, is_store) in [
        ("legacy-load", &[0x0F, 0xAE, 0x13][..], false),
        ("VEX.W0-load", &[0xC5, 0xF8, 0xAE, 0x13][..], false),
        ("VEX.W1-load", &[0xC4, 0xE1, 0xF8, 0xAE, 0x13][..], false),
        ("legacy-store", &[0x0F, 0xAE, 0x1B][..], true),
        ("VEX.W0-store", &[0xC5, 0xF8, 0xAE, 0x1B][..], true),
        ("VEX.W1-store", &[0xC4, 0xE1, 0xF8, 0xAE, 0x1B][..], true),
    ] {
        let mut code = instruction.to_vec();
        code.extend_from_slice(&[0xEB, 0x00, 0xF4]);
        let memory = memory_with_code(&code);
        memory
            .write_slice(
                &(if is_store { STORE_SENTINEL } else { LOAD_VALUE }).to_le_bytes(),
                GuestAddress(DEST),
            )
            .unwrap();
        let mut native = test_vcpu(memory.clone());
        let before = (
            native.mxcsr,
            native.regs.rax,
            native.regs.rbx,
            native.regs.rflags,
        );

        let region = native
            .jit_compile_region()
            .unwrap_or_else(|error| panic!("{name}: compile error: {error:?}"))
            .unwrap_or_else(|| panic!("{name}: CR0.TS must remain a dynamic native guard"));
        native.sregs.cr0 |= 1 << 3;
        assert!(native.jit_compile_region().unwrap().is_none(), "{name}");
        native.jit_run_region_native(&region);

        assert_eq!(native.regs.rip, 0, "{name}: deoptimization PC");
        assert_eq!(
            (
                native.mxcsr,
                native.regs.rax,
                native.regs.rbx,
                native.regs.rflags,
            ),
            before,
            "{name}: native guard committed state"
        );
        assert_eq!(
            read_u32(&memory, DEST),
            if is_store { STORE_SENTINEL } else { LOAD_VALUE },
            "{name}: native guard touched memory"
        );

        let error = exception_without_idt(&mut native);
        assert!(
            error.contains("IDT entry 7 not present"),
            "{name}: direct replay did not deliver #NM: {error}"
        );
    }
}

/// The second access finds its page in the inline TLB. It has to notice there
/// that the task switch flag is set, or that the value has reserved bits.
#[test]
fn a_transfer_on_a_known_page_still_checks_cr0_and_its_value() {
    const VALUE: u32 = 0x5F80;
    // LDMXCSR or STMXCSR [RBX]; JMP HLT; HLT
    for (modrm, stores) in [(0x13, false), (0x1B, true)] {
        let memory = memory_with_code(&[0x0F, 0xAE, modrm, 0xEB, 0x00, 0xF4]);
        memory.write_obj(VALUE, GuestAddress(DEST)).unwrap();
        let mut native = test_vcpu(memory.clone());
        let region = native.jit_compile_region().unwrap().expect("a region");
        let mut run = |native: &mut X86_64Vcpu, mxcsr| {
            native.regs.rip = 0;
            native.mxcsr = mxcsr;
            let flags = native.regs.rflags;
            native.jit_run_region_native(&region);
            assert_eq!(native.regs.rax, 0xA5A5_5A5A_DEAD_BEEF);
            assert_eq!(native.regs.rflags, flags);
            native.regs.rip
        };
        for mxcsr in [0x1F80, 0x3FA0] {
            assert_eq!(run(&mut native, mxcsr), 5);
            assert_eq!(native.mxcsr, if stores { mxcsr } else { VALUE });
            let stored = if stores { mxcsr } else { VALUE };
            assert_eq!(read_u32(&memory, DEST), stored);
        }

        native.sregs.cr0 |= 1 << 3;
        assert_eq!(run(&mut native, 0x7F80), 0, "CR0.TS");
        assert_eq!(native.mxcsr, 0x7F80);
        assert_ne!(read_u32(&memory, DEST), 0x7F80);
        native.sregs.cr0 &= !(1 << 3);
        if !stores {
            memory
                .write_obj(0x8000_1F80u32, GuestAddress(DEST))
                .unwrap();
            assert_eq!(run(&mut native, 0x7F80), 0, "reserved bit");
            assert_eq!(native.mxcsr, 0x7F80);
        }
    }
}

/// Loops that move or classify vectors run with exceptions that MXCSR permits.
/// A host that reads the masks as ones must not change them.
#[test]
fn unmasked_exceptions_stay_unmasked_behind_vector_instructions() {
    const PASSES: u8 = 100;
    let instructions: [&[u8]; 8] = [
        &[0x90],                                  // NOP
        &[0xF3, 0x0F, 0x70, 0xD1, 0x01],          // PSHUFHW XMM2, XMM1, 1
        &[0xF2, 0x0F, 0x12, 0xD1],                // MOVDDUP XMM2, XMM1
        &[0xF2, 0x0F, 0x11, 0x0B],                // MOVSD [EBX], XMM1
        &[0x0F, 0x38, 0xCA, 0xE8],                // SHA1MSG2 XMM5, XMM0
        &[0xC5, 0xFD, 0x6F, 0xD1],                // VMOVDQA YMM2, YMM1
        &[0x62, 0xF3, 0x7C, 0x28, 0x66, 0xFD, 1], // VFPCLASSPH K7, YMM5, 1
        &[0x62, 0xF1, 0x7D, 0x48, 0x6F, 0xD1],    // VMOVDQA32 ZMM2, ZMM1
    ];
    for mode in [Mode::Long, Mode::Protected32] {
        for instruction in instructions {
            for mxcsr in [0x7F00, 0x3D80, 0x0000, 0x1F80] {
                let mut code = vec![0xB1, PASSES]; // MOV CL, PASSES
                code.extend_from_slice(instruction);
                let distance = -(instruction.len() as i8 + 4);
                code.extend([0xFE, 0xC9, 0x75, distance as u8, 0xF4]); // DEC CL; JNZ; HLT
                let mut machine = Machine::new(mode);
                machine.load(&code);
                machine.cpu.mxcsr = mxcsr;
                while !machine.cpu.halted {
                    machine.cpu.run().unwrap();
                }
                let case = (mode, instruction, mxcsr);
                assert_eq!(machine.cpu.mxcsr, mxcsr, "{case:x?}");
            }
        }
    }
}

#[test]
fn mxcsr_memory_operations_match_direct_in_compatibility_mode() {
    const SMALL_DATA: u64 = 0x5000;
    for instruction in [
        &[0x0F, 0xAE, 0x13, 0xEB, 0x00, 0xF4][..],
        &[0x0F, 0xAE, 0x1B, 0xEB, 0x00, 0xF4],
        &[0xC5, 0xF8, 0xAE, 0x13, 0xEB, 0x00, 0xF4],
        &[0xC5, 0xF8, 0xAE, 0x1B, 0xEB, 0x00, 0xF4],
    ] {
        let run = |native: bool| {
            let memory = memory_with_code(instruction);
            memory
                .write_obj(0x1F80u32 | 0x3F, GuestAddress(SMALL_DATA))
                .unwrap();
            let mut vcpu = test_vcpu(memory.clone());
            vcpu.sregs.cs.l = false;
            vcpu.sregs.cs.db = true;
            for segment in [&mut vcpu.sregs.ds, &mut vcpu.sregs.ss, &mut vcpu.sregs.es] {
                segment.limit = u32::MAX;
                segment.db = true;
            }
            vcpu.regs.rbx = SMALL_DATA;
            if native {
                let region = vcpu
                    .jit_compile_region()
                    .unwrap()
                    .unwrap_or_else(|| panic!("{instruction:02X?} runs natively"));
                vcpu.jit_run_region_native(&region);
            }
            assert!(!native || vcpu.regs.rip != 0, "{instruction:02X?}");
            run_direct_to(&mut vcpu, instruction.len() as u64 - 1);
            (vcpu.mxcsr, read_u32(&memory, SMALL_DATA))
        };
        assert_eq!(run(true), run(false), "{instruction:02X?}");
    }
}

#[test]
fn jit_mxcsr_stores_match_direct_for_legacy_and_both_vex_wig_encodings() {
    for (name, instruction) in [
        ("legacy", &[0x0F, 0xAE, 0x1B][..]),
        ("VEX.W0", &[0xC5, 0xF8, 0xAE, 0x1B][..]),
        ("VEX.W1", &[0xC4, 0xE1, 0xF8, 0xAE, 0x1B][..]),
    ] {
        let mut code = instruction.to_vec();
        code.extend_from_slice(&[0xEB, 0x00, 0xF4]);
        let frontier = code.len() as u64 - 1;
        let direct_memory = memory_with_code(&code);
        let native_memory = memory_with_code(&code);
        let mut direct = test_vcpu(direct_memory.clone());
        let mut native = test_vcpu(native_memory.clone());

        run_direct_to(&mut direct, frontier);
        let region = native
            .jit_compile_region()
            .unwrap_or_else(|error| panic!("{name}: compile error: {error:?}"))
            .unwrap_or_else(|| panic!("{name}: MXCSR store must be native eligible"));
        assert!(!region.uses_vector, "{name}");
        assert!(!region.uses_xmm_state, "{name}");
        assert!(region.uses_mxcsr_state, "{name}");
        native.jit_run_region_native(&region);

        assert_eq!(read_u32(&direct_memory, DEST), MXCSR, "{name}: direct");
        assert_eq!(
            read_u32(&native_memory, DEST),
            read_u32(&direct_memory, DEST),
            "{name}: native store"
        );
        assert_eq!(native.mxcsr, direct.mxcsr, "{name}: MXCSR");
        assert_eq!(native.regs.rax, direct.regs.rax, "{name}: RAX");
        assert_eq!(native.regs.rbx, direct.regs.rbx, "{name}: RBX");
        assert_eq!(native.regs.rflags, direct.regs.rflags, "{name}: RFLAGS");
        assert_eq!(native.regs.rip, frontier, "{name}: frontier");
    }
}

#[test]
fn jit_rex2_mxcsr_store_admission_is_dynamic_and_apx_precedes_ts_and_memory() {
    const STORE_SENTINEL: u32 = 0xDEAD_BEEF;
    // REX2.M=1 STMXCSR [R31]; JMP HLT; HLT.
    let code = [0xD5, 0x91, 0xAE, 0x1F, 0xEB, 0x00, 0xF4];

    let disabled_memory = memory_with_code(&code);
    disabled_memory
        .write_slice(&STORE_SENTINEL.to_le_bytes(), GuestAddress(DEST))
        .unwrap();
    let mut disabled = test_vcpu(disabled_memory.clone());
    disabled.regs.r31 = DEST;
    disabled.set_apx_enabled(true);
    let region = disabled
        .jit_compile_region()
        .expect("compile REX2 MXCSR-store region")
        .expect("REX2 STMXCSR must retain a dynamic APX guard");
    disabled.set_apx_enabled(false);
    disabled.sregs.cr0 |= 1 << 3;
    let before = (disabled.mxcsr, disabled.regs.r31, disabled.regs.rflags);
    assert!(disabled.jit_compile_region().unwrap().is_none());
    disabled.jit_run_region_native(&region);
    assert_eq!(disabled.regs.rip, 0);
    assert_eq!(
        (disabled.mxcsr, disabled.regs.r31, disabled.regs.rflags),
        before
    );
    assert_eq!(read_u32(&disabled_memory, DEST), STORE_SENTINEL);
    assert!(
        exception_without_idt(&mut disabled).contains("IDT entry 6 not present"),
        "APX-disabled REX2 must deliver #UD before CR0.TS can deliver #NM"
    );

    let direct_memory = memory_with_code(&code);
    let native_memory = memory_with_code(&code);
    for memory in [&direct_memory, &native_memory] {
        memory
            .write_slice(&STORE_SENTINEL.to_le_bytes(), GuestAddress(DEST))
            .unwrap();
    }
    let mut direct = test_vcpu(direct_memory.clone());
    let mut native = test_vcpu(native_memory.clone());
    for vcpu in [&mut direct, &mut native] {
        vcpu.regs.r31 = DEST;
        vcpu.set_apx_enabled(true);
    }

    run_direct_to(&mut direct, 6);
    let region = native
        .jit_compile_region()
        .expect("compile enabled REX2 MXCSR-store region")
        .expect("enabled REX2 STMXCSR must be native eligible");
    assert!(region.uses_mxcsr_state);
    native.jit_run_region_native(&region);

    assert_eq!(native.regs.rip, 6);
    assert_eq!(native.regs.rip, direct.regs.rip);
    assert_eq!(read_u32(&native_memory, DEST), MXCSR);
    assert_eq!(
        read_u32(&native_memory, DEST),
        read_u32(&direct_memory, DEST)
    );
    assert_eq!(native.mxcsr, direct.mxcsr);
    assert_eq!(native.regs.r31, direct.regs.r31);
    assert_eq!(native.regs.rflags, direct.regs.rflags);
}

#[test]
fn jit_mxcsr_store_fault_is_precise_and_noncommitting() {
    let code = [0x0F, 0xAE, 0x1B, 0xEB, 0x00, 0xF4];
    let memory = memory_with_code(&code);
    let mut native = test_vcpu(memory);
    native.regs.rbx = 0x20_000;
    let before = (
        native.mxcsr,
        native.regs.rax,
        native.regs.rbx,
        native.regs.rflags,
    );

    let region = native
        .jit_compile_region()
        .expect("compile faulting MXCSR-store region")
        .expect("dynamic memory fault must not block admission");
    assert!(region.uses_mxcsr_state);
    native.jit_run_region_native(&region);

    assert_eq!(native.regs.rip, 0, "fault must restart STMXCSR");
    assert_eq!(
        (
            native.mxcsr,
            native.regs.rax,
            native.regs.rbx,
            native.regs.rflags,
        ),
        before,
        "faulting STMXCSR committed architectural state"
    );
    assert!(
        native.step().is_err(),
        "direct replay must deliver the guest memory fault"
    );
    assert_eq!(native.regs.rip, 0);
}

#[test]
fn a_load_that_unmasks_exceptions_behind_a_vector_instruction_keeps_its_value() {
    let vectors = [
        &[0x66, 0x0F, 0xFE, 0xF7][..], // PADDD XMM6, XMM7
        &[0xC5, 0xCD, 0xFE, 0xF7],     // VPADDD YMM6, YMM6, YMM7
    ];
    let loads = [&[0x0F, 0xAE, 0x13][..], &[0xC5, 0xF8, 0xAE, 0x13]];
    for (vector, load) in vectors
        .into_iter()
        .flat_map(|vector| loads.map(|load| (vector, load)))
    {
        for value in [0, 0x1F00, 0x3F80] {
            for level in [None, Some(REDUCED)] {
                // Without native accesses, the interpreter executes the load.
                for has_native_accesses in [true, false] {
                    check_load_behind(vector, load, value, level, has_native_accesses);
                }
            }
        }
    }
}

fn check_load_behind(
    vector: &[u8],
    load: &[u8],
    value: u32,
    level: Option<HostLevel>,
    has_native_accesses: bool,
) {
    let code = [vector, load, &[0xEB, 0x00, 0xF4]].concat();
    let [mut direct, mut native] = std::array::from_fn(|_| {
        let memory = memory_with_code(&code);
        memory
            .write_slice(&value.to_le_bytes(), GuestAddress(DEST))
            .unwrap();
        let mut cpu = test_vcpu(memory);
        cpu.sregs.cr4 |= 1 << 18;
        cpu.xcr0 = 7;
        cpu.mxcsr = 0x1F80;
        cpu.set_jit_mem(has_native_accesses);
        cpu
    });
    let end = code.len() as u64 - 1;
    run_direct_to(&mut direct, end);
    let name = format!("{level:?} {code:02X?} {value:#X} native accesses {has_native_accesses}");
    on_level(level, || {
        let region = native.jit_compile_region().unwrap().expect(&name);
        assert!(region.uses_vector, "{name}");
        assert_eq!(region.uses_mxcsr_state, has_native_accesses, "{name}");
        native.jit_run_region_native(&region);
    });
    let left = native.regs.rip;
    assert_ne!(left, 0, "{name}");
    run_direct_to(&mut native, end);
    assert_eq!(native.mxcsr, direct.mxcsr, "{name}: left at {left:#X}");
    assert_eq!(native.regs.xmm, direct.regs.xmm, "{name}");
    assert_eq!(native.insn_count, direct.insn_count, "{name}");
}

#[test]
fn jit_mxcsr_state_is_coherent_across_interpreter_callouts() {
    // call 100h; stmxcsr [rbx]; jmp hlt; hlt
    let code = [
        0xE8, 0xFB, 0x00, 0x00, 0x00, 0x0F, 0xAE, 0x1B, 0xEB, 0x00, 0xF4,
    ];
    let direct_memory = memory_with_code(&code);
    let native_memory = memory_with_code(&code);
    // ldmxcsr [rbx+4]; ret
    for memory in [&direct_memory, &native_memory] {
        memory
            .write_slice(&[0x0F, 0xAE, 0x53, 0x04, 0xC3], GuestAddress(0x100))
            .unwrap();
        memory
            .write_slice(&MXCSR.to_le_bytes(), GuestAddress(DEST + 4))
            .unwrap();
    }

    let mut direct = test_vcpu(direct_memory.clone());
    let mut native = test_vcpu(native_memory.clone());
    direct.mxcsr = 0x1F80;
    native.mxcsr = 0x1F80;
    native.set_jit_call(true);
    native.set_jit_chained_calls(false);
    run_direct_to(&mut direct, 10);

    let region = native
        .jit_compile_region()
        .expect("compile MXCSR callout region")
        .expect("MXCSR callout region must be native eligible");
    assert!(region.uses_mxcsr_state);
    assert!(!region.uses_vector);
    native.jit_run_region_native(&region);

    assert_eq!(native.regs.rip, 10);
    assert_eq!(native.regs.rsp, STACK);
    assert_eq!(native.mxcsr, MXCSR, "callee MXCSR update was not imported");
    assert_eq!(read_u32(&native_memory, DEST), MXCSR);
    assert_eq!(
        read_u32(&native_memory, DEST),
        read_u32(&direct_memory, DEST)
    );
    assert_eq!(native.regs.rflags, direct.regs.rflags);
    assert_eq!(native.regs.rax, direct.regs.rax);
}
