//! Regions in which some instructions cannot run natively.

use super::super::profile::InsnClass;
use super::census::machine::{Machine, Mode};
use super::*;

fn compile(machine: &mut Machine, code: &[u8]) -> (u64, JitRegion) {
    let pc = machine.load(code);
    let region = machine
        .cpu
        .jit_compile_region_with_options(true, true, None)
        .unwrap()
        .expect("region with native instructions");
    (pc, region)
}

/// Run `region` once and step a second machine to the same RIP.
fn assert_matches_interpreter(native: &mut Machine, region: &JitRegion, code: &[u8], what: &str) {
    let mut direct = Machine::new(native.mode);
    let direct_pc = direct.load(code);
    let native_pc = native.cpu.regs.rip;
    native.cpu.jit_run_region(region);
    let distance = native.cpu.regs.rip.wrapping_sub(native_pc);
    let retired = native.cpu.insn_count;
    for _ in 0..retired {
        let _ = direct.cpu.step();
    }
    direct.cpu.materialize_flags();
    assert_eq!(
        direct.cpu.regs.rip.wrapping_sub(direct_pc),
        distance,
        "{what}: RIP"
    );
    direct.cpu.regs.rip = native.cpu.regs.rip;
    assert_eq!(
        format!("{:x?}", native.cpu.regs),
        format!("{:x?}", direct.cpu.regs),
        "{what}"
    );
    assert_eq!(
        format!("{:x?}", native.cpu.fpu),
        format!("{:x?}", direct.cpu.fpu),
        "{what}"
    );
    assert_eq!(native.data(0x1000), direct.data(0x1000), "{what}: memory");
}

#[test]
fn memory_switch_works_without_the_call_switch() {
    // Every instruction with a data or stack access ends a register-only
    // region, while the code in front of it stays native.
    let accesses: &[(&str, &[u8])] = &[
        ("mov load", &[0x48, 0x8B, 0x03]),
        ("mov store", &[0x48, 0x89, 0x03]),
        ("add to memory", &[0x01, 0x03]),
        ("lock cmpxchg", &[0xF0, 0x0F, 0xB1, 0x0B]),
        ("push", &[0x50]),
        ("pop", &[0x59]),
        ("movsb", &[0xA4]),
        ("rep stosq", &[0xF3, 0x48, 0xAB]),
        ("movups load", &[0x0F, 0x10, 0x03]),
        ("fld m64", &[0xDD, 0x03]),
        ("movq mm load", &[0x0F, 0x6F, 0x03]),
        ("call", &[0xE8, 0x00, 0x00, 0x00, 0x00]),
        ("ret", &[0xC3]),
        ("jmp m64", &[0xFF, 0x23]),
        ("fxsave", &[0x0F, 0xAE, 0x03]),
        ("vaddps zmm, m512", &[0x62, 0xF1, 0x74, 0x48, 0x58, 0x03]),
    ];
    let mut machine = Machine::new(Mode::Long);
    for (what, access) in accesses {
        // inc ecx; <access>; nop; jmp to the start.
        let mut code = vec![0xFF, 0xC1];
        code.extend_from_slice(access);
        code.push(0x90);
        code.extend_from_slice(&[0xEB, (-(code.len() as i8 + 2)) as u8]);
        let pc = machine.load(&code);
        // RAX_JIT_NO_MEM=1 leaves the call switch at its default.
        machine.cpu.set_jit_call(true);
        machine.cpu.set_jit_mem(false);
        let region = machine
            .cpu
            .jit_compile_region_with_options(true, true, None)
            .unwrap()
            .unwrap_or_else(|| panic!("{what}: region"));
        assert_eq!(region.profile.class_at(pc), Some(InsnClass::Native));
        assert_eq!(
            region.profile.class_at(pc + 2),
            Some(InsnClass::Exit),
            "{what}"
        );
        machine.cpu.jit_run_region(&region);
        assert_eq!(machine.cpu.regs.rip, pc + 2, "{what}");
        assert_eq!(machine.cpu.regs.rcx, 3, "{what}");
    }
}

#[test]
fn callout_keeps_state_that_native_code_does_not_use() {
    // add eax, ecx; <callout>; adc edx, eax; hlt. The native part owns no
    // vector, MMX or x87 state, and the callout finds and updates it in the
    // CPU.
    let callouts: &[(&str, &[u8])] = &[
        (
            "vpconflictd zmm2, zmm1",
            &[0x62, 0xF2, 0x7D, 0x48, 0xC4, 0xD1],
        ),
        ("kshiftld k2, k1, 1", &[0xC4, 0xE3, 0x79, 0x33, 0xD1, 0x01]),
        (
            "vpcompressd [rbx]{k1}, zmm2",
            &[0x62, 0xF2, 0x7D, 0x49, 0x8B, 0x13],
        ),
    ];
    for (what, callout) in callouts {
        let mut code = vec![0x01, 0xC8];
        code.extend_from_slice(callout);
        code.extend_from_slice(&[0x11, 0xC2, 0xF4]);
        let mut native = Machine::new(Mode::Long);
        let (_, region) = compile(&mut native, &code);
        assert_matches_interpreter(&mut native, &region, &code, what);
    }
}

#[test]
fn x87_checks_keep_mmx_and_x87_state() {
    let sequences: &[(&str, &[u8])] = &[
        (
            "movq mm1, mm2; fwait; paddb mm1, mm3; fnop",
            &[0x0F, 0x6F, 0xCA, 0x9B, 0x0F, 0xFC, 0xCB, 0xD9, 0xD0],
        ),
        (
            "movq mm1, mm2; fwait; emms; fwait; fld1; fldpi; fwait; faddp",
            &[
                0x0F, 0x6F, 0xCA, 0x9B, 0x0F, 0x77, 0x9B, 0xD9, 0xE8, 0xD9, 0xEB, 0x9B, 0xDE, 0xC1,
            ],
        ),
        (
            "fld1; finit; fldl2e; fstp [rbx]; fstcw [rbx + 8]",
            &[
                0xD9, 0xE8, 0x9B, 0xDB, 0xE3, 0xD9, 0xEA, 0xDD, 0x1B, 0x9B, 0xD9, 0x7B, 0x08,
            ],
        ),
    ];
    for (what, sequence) in sequences {
        let mut code = sequence.to_vec();
        code.push(0xF4);
        let mut native = Machine::new(Mode::Long);
        let (pc, region) = compile(&mut native, &code);
        let wait = sequence.iter().position(|&byte| byte == 0x9B).unwrap() as u64;
        assert_eq!(
            region.profile.class_at(pc + wait),
            Some(InsnClass::Native),
            "{what}"
        );
        assert_matches_interpreter(&mut native, &region, &code, what);
        assert_eq!(native.cpu.regs.rip, pc + sequence.len() as u64, "{what}");
    }
}

#[test]
fn refused_instruction_costs_only_itself() {
    // PFADD does not exist on this CPU and cannot be called out. The branch
    // skips it, so native code runs around it: test edi, edi; jne +4;
    // pfadd mm0, mm1; inc eax; hlt.
    let code = [
        0x85, 0xFF, 0x75, 0x04, 0x0F, 0x0F, 0xC1, 0x9E, 0xFF, 0xC0, 0xF4,
    ];
    let mut machine = Machine::new(Mode::Long);
    let (pc, region) = compile(&mut machine, &code);
    assert_eq!(region.profile.class_at(pc + 4), Some(InsnClass::Exit));
    machine.cpu.jit_run_region(&region);
    assert_eq!(machine.cpu.regs.rip, pc + 10);
    assert_eq!(machine.cpu.regs.rax, 0x113);

    machine.cpu.regs.rip = pc;
    machine.cpu.regs.rdi = 0;
    machine.cpu.jit_run_region(&region);
    assert_eq!(machine.cpu.regs.rip, pc + 4, "the region stops at PFADD");
    assert_eq!(machine.cpu.regs.rax, 0x113);
}
