//! Arm ASL CheckAdvSIMDOrFPEnabled / CheckFPAdvSIMDTrap control boundaries.
use rax::isa::arm::aarch32::cp15::Cpacr;
use rax::isa::arm::aarch32::cpu::ProcessorMode;
use rax::isa::arm::aarch64::{AArch64Config, AArch64Cpu};
use rax::isa::arm::common::cpu::{ArmCpu, ArmError, CpuExit};
use rax::isa::arm::common::memory::FlatMemory as Memory64;
use rax::isa::arm::common::sysreg::Aarch64SysRegEncoding;
use rax::isa::arm::decoder::Aarch32Decoder;
use rax::isa::arm::execution::FlatMemory as Memory32;
use rax::isa::arm::{Armv7Cpu, ExecResult, Executor};

const VADD: u32 = 0xee31_0a02; // VADD.F32 S0,S2,S4.
const NEON_ADD: u32 = 0xf202_0844; // VADD.I8 Q0,Q1,Q2.

#[path = "a32_fp_controls/bfloat.rs"]
mod bfloat;
#[path = "a32_fp_controls/complex.rs"]
mod complex;
#[path = "a32_fp_controls/dot_product.rs"]
mod dot_product;
#[path = "a32_fp_controls/i8mm.rs"]
mod i8mm;

fn hyp() -> Armv7Cpu {
    let mut cpu = Armv7Cpu::new();
    cpu.cpsr.mode = ProcessorMode::Hyp as u8;
    cpu.cp15.scr = 1;
    cpu.cp15.nsacr = 1 << 10;
    cpu.vfp.dregs.fill(0x3f80_0000_3f80_0000);
    cpu
}

fn execute(cpu: &mut Armv7Cpu, raw: u32) -> ExecResult {
    let mut memory = Memory32::new(4096, 0);
    Executor::new(cpu, &mut memory).execute(&Aarch32Decoder::decode(raw).unwrap())
}

#[test]
fn hyp_bypasses_cpacr_permissions_and_asedis() {
    for raw in [VADD, NEON_ADD] {
        let mut cpu = hyp();
        cpu.cp15.cpacr = Cpacr::from_bits(1 << 31);
        let before = cpu.vfp.dregs;
        let result = execute(&mut cpu, raw);
        assert!(
            matches!(result, ExecResult::Continue),
            "{raw:#x}: {result:?}"
        );
        assert_ne!(cpu.vfp.dregs, before);
    }
}

#[test]
fn hyp_nsacr_clamps_fp_and_advsimd_access() {
    for (raw, nsacr) in [(VADD, 0), (NEON_ADD, (1 << 10) | (1 << 15))] {
        let mut cpu = hyp();
        cpu.cp15.nsacr = nsacr;
        let before = cpu.vfp.dregs;
        let result = execute(&mut cpu, raw);
        assert!(
            matches!(
                result,
                ExecResult::FpAccessTrap {
                    target_el: 2,
                    undefined: true,
                    ..
                }
            ),
            "{raw:#x}: {result:?}"
        );
        assert_eq!(cpu.vfp.dregs, before);
    }
}

#[test]
fn hyp_hcptr_written_by_the_guest_controls_fp_admission() {
    let mut cpu = hyp();
    cpu.regs[0] = 1 << 10;
    // MCR p15,4,R0,c1,c1,2: HCPTR.TCP10.
    assert!(matches!(
        execute(&mut cpu, 0xee81_0f51),
        ExecResult::Continue
    ));
    let before = cpu.vfp.dregs;
    let result = execute(&mut cpu, VADD);
    assert!(
        matches!(
            result,
            ExecResult::FpAccessTrap {
                target_el: 2,
                undefined: true,
                ..
            }
        ),
        "{result:?}"
    );
    assert_eq!(cpu.vfp.dregs, before);
}

fn mixed(raw: u32, thumb: bool, target: u8, secure: bool, fpexc: bool) -> AArch64Cpu {
    mixed_with_config(raw, thumb, target, secure, fpexc, AArch64Config::default())
}

fn mixed_with_config(
    raw: u32,
    thumb: bool,
    target: u8,
    secure: bool,
    fpexc: bool,
    config: AArch64Config,
) -> AArch64Cpu {
    let mut cpu = AArch64Cpu::new(
        AArch64Config {
            initial_el: 3,
            gic_config: None,
            ..config
        },
        Box::new(Memory64::new(0, 0x4000)),
    );
    let mut state = cpu.export_sregs();
    let system = &mut state.execution.as_mut().unwrap().sysregs;
    system.scr_el3 = if secure { 0 } else { 1 | (1 << 10) }; // Secure EL1 A32 follows SCR.RW=0; NS EL2 uses A64.
    system.hcr_el2 = 0; // EL1 uses A32.
    system.el1.cpacr = 3 << 20;
    system.impl_defined.insert(
        Aarch64SysRegEncoding::new(3, 4, 5, 3, 0).encode(),
        if fpexc { 1 << 30 } else { 0 },
    );
    if matches!(target, 2 | 3) {
        system.impl_defined.insert(
            Aarch64SysRegEncoding::new(3, if target == 2 { 4 } else { 6 }, 1, 1, 2).encode(),
            1 << 10,
        );
    }
    cpu.import_sregs(&state).unwrap();
    cpu.set_pstate_bits(0x1d3 | u64::from(thumb) << 5).unwrap();
    cpu.set_pc(0x100);
    let bytes = if thumb {
        [
            ((raw >> 16) as u16).to_le_bytes(),
            (raw as u16).to_le_bytes(),
        ]
        .concat()
    } else {
        raw.to_le_bytes().to_vec()
    };
    cpu.write_memory(0x100, &bytes).unwrap();
    cpu.set_simd(0, (u128::from(0x3f80_0000u32) << 64) | 0x1234_5678);
    cpu.set_simd(1, 0x4000_0000);
    cpu
}

#[test]
fn mixed_a32_cptr_el2_traps_before_register_effects() {
    for thumb in [false, true] {
        let mut cpu = mixed(VADD, thumb, 2, false, true);
        let before = cpu.get_simd(0);
        let result = cpu.step();
        assert!(
            matches!(
                result,
                Err(ArmError::ArchitecturalException {
                    ec: 7,
                    target_el: Some(2),
                    ..
                })
            ),
            "Thumb={thumb}: {result:?}"
        );
        assert_eq!(cpu.get_pc(), 0x100);
        assert_eq!(cpu.get_simd(0), before);
        assert_eq!(cpu.instruction_count(), 0);
    }
}

#[test]
fn armv8_vmrs_mvfr2_survives_imported_vfpv2_precision_fields() {
    const READ_MVFR2: u32 = 0xeef5_2a10;
    const IMPORTED_MVFR0: u64 = 0x1011_0111;
    const IMPORTED_MVFR2: u64 = 0x31;
    for thumb in [false, true] {
        let mut cpu = mixed(READ_MVFR2, thumb, 0, false, false);
        let mut state = cpu.export_sregs();
        let registers = &mut state.execution.as_mut().unwrap().sysregs.impl_defined;
        for (selector, value) in [(0, IMPORTED_MVFR0), (2, IMPORTED_MVFR2)] {
            let key = Aarch64SysRegEncoding::new(3, 0, 0, 3, selector).encode();
            registers.insert(key, value);
        }
        cpu.import_sregs(&state).unwrap();

        assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
        assert_eq!(cpu.get_x(2), IMPORTED_MVFR2);
        assert_eq!((cpu.get_pc(), cpu.instruction_count()), (0x104, 1));
    }
}

#[test]
fn armv8_mvfr0_alias_masks_legacy_short_vectors() {
    const MVFR0: u32 = 0x1011_0222;
    let key = Aarch64SysRegEncoding::new(3, 0, 0, 3, 0).encode();
    for field in 0..16 {
        let mut cpu = mixed(0xeef7_2a10, false, 0, false, true); // VMRS R2,MVFR0.
        let mut state = cpu.export_sregs();
        let raw = u64::from(MVFR0 | (field << 24));
        state
            .execution
            .as_mut()
            .unwrap()
            .sysregs
            .impl_defined
            .insert(key, raw);
        cpu.import_sregs(&state).unwrap();

        cpu.set_pstate_bits(0x3cd).unwrap(); // EL3h, AArch64.
        cpu.set_pc(0x200);
        cpu.write_memory(0x200, &0xd538_0302u32.to_le_bytes()) // MRS X2,MVFR0_EL1.
            .unwrap();
        assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
        assert_eq!(cpu.get_x(2), u64::from(MVFR0), "A64 field {field}");

        cpu.set_pstate_bits(0x1d3).unwrap();
        cpu.set_pc(0x100);
        assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
        assert_eq!(cpu.get_x(2), u64::from(MVFR0), "A32 field {field}");
        assert_eq!(
            cpu.export_sregs().execution.unwrap().sysregs.impl_defined[&key],
            raw,
        );
    }
}

#[test]
fn armv8_arm_and_thumb_keep_fpscr_short_vector_fields_zero() {
    const DN: u64 = 1 << 25;
    const SHORT_VECTORS: u64 = 0x0037_0000;
    for thumb in [false, true] {
        let mut cpu = mixed(0xeee1_0a10, thumb, 0, false, true); // VMSR FPSCR,R0.
        let mut state = cpu.export_sregs();
        state
            .execution
            .as_mut()
            .unwrap()
            .sysregs
            .impl_defined
            .insert(
                Aarch64SysRegEncoding::new(3, 0, 0, 3, 0).encode(),
                0x1f11_0222,
            );
        cpu.import_sregs(&state).unwrap();
        cpu.set_x(0, DN | SHORT_VECTORS);
        cpu.write_memory(
            0x104,
            if thumb {
                &[0xf1, 0xee, 0x10, 0x1a] // VMRS R1,FPSCR.
            } else {
                &[0x10, 0x1a, 0xf1, 0xee]
            },
        )
        .unwrap();
        assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
        assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
        assert_eq!(cpu.get_x(1), DN, "Thumb={thumb}");
        cpu.write_memory(
            0x108,
            if thumb {
                &[0x31, 0xee, 0x02, 0x0a]
            } else {
                &[0x02, 0x0a, 0x31, 0xee]
            },
        )
        .unwrap();
        assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
        assert_eq!(cpu.get_simd(0) as u32, 3.0f32.to_bits());
        assert_eq!(cpu.instruction_count(), 3);
    }
}

#[test]
fn mixed_a32_cptr_el3_traps_from_both_security_states() {
    for secure in [false, true] {
        for thumb in [false, true] {
            let mut cpu = mixed(VADD, thumb, 3, secure, true);
            let before = cpu.get_simd(0);
            let result = cpu.step();
            assert!(
                matches!(
                    result,
                    Err(ArmError::ArchitecturalException {
                        ec: 7,
                        target_el: Some(3),
                        ..
                    })
                ),
                "secure={secure} Thumb={thumb}: {result:?}"
            );
            assert_eq!(cpu.get_pc(), 0x100);
            assert_eq!(cpu.get_simd(0), before);
            assert_eq!(cpu.instruction_count(), 0);
        }
    }
}

#[test]
fn mixed_a32_failed_predicates_suppress_higher_fp_traps() {
    for thumb in [false, true] {
        let mut cpu = mixed(
            if thumb { VADD } else { VADD & 0x0fff_ffff },
            thumb,
            2,
            false,
            true,
        );
        if thumb {
            cpu.set_pstate_bits(0x1f3 | (2 << 10)).unwrap();
        } // IT EQ, Z=0.
        let before = cpu.get_simd(0);
        assert!(matches!(cpu.step(), Ok(CpuExit::Continue)));
        assert_eq!(cpu.get_pc(), 0x104);
        assert_eq!(cpu.get_simd(0), before);
        assert_eq!(cpu.instruction_count(), 1);
    }
}

#[test]
fn mixed_a32_fpexc_disable_precedes_higher_fp_trap() {
    let mut cpu = mixed(VADD, false, 2, false, false);
    assert!(matches!(
        cpu.step(),
        Err(ArmError::UndefinedInstruction(VADD))
    ));
    assert_eq!(cpu.get_pc(), 0x100);
    assert_eq!(cpu.instruction_count(), 0);
}

#[test]
fn nonsecure_el2_without_el3_uses_hcr_for_lower_aarch32_fp_state() {
    for thumb in [false, true] {
        for mode in [ProcessorMode::Supervisor, ProcessorMode::User] {
            for fpexc in [false, true] {
                let mut cpu = AArch64Cpu::new(
                    AArch64Config {
                        initial_el: 2,
                        gic_config: None,
                        ..AArch64Config::default()
                    },
                    Box::new(Memory64::new(0, 0x4000)),
                );
                let mut state = cpu.export_sregs();
                let sys = &mut state.execution.as_mut().unwrap().sysregs;
                sys.id_aa64pfr0_el1 &= !(15 << 12); // EL3 is absent.
                sys.scr_el3 = 0; // A raw value in the absent EL3's saved slot.
                sys.hcr_el2 = 0; // EL1 and EL0 execute in AArch32.
                sys.el1.cpacr = 3 << 20;
                sys.el2.elr = 0x100;
                let pstate = 0x1c0 | u64::from(mode as u8) | (u64::from(thumb) << 5);
                sys.el2.spsr = pstate;
                sys.impl_defined.insert(
                    Aarch64SysRegEncoding::new(3, 4, 5, 3, 0).encode(),
                    u64::from(fpexc) << 30,
                );
                sys.impl_defined.insert(
                    Aarch64SysRegEncoding::new(3, 4, 1, 1, 2).encode(),
                    1 << 10, // CPTR_EL2.TFP.
                );
                cpu.import_sregs(&state).unwrap();
                cpu.write_memory(0, &0xd69f_03e0u32.to_le_bytes()).unwrap(); // ERET.
                let word = if thumb { VADD.rotate_left(16) } else { VADD };
                cpu.write_memory(0x100, &word.to_le_bytes()).unwrap();
                cpu.set_pc(0);
                assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
                assert_eq!(
                    (cpu.get_pc(), cpu.pstate_bits() & 0x3f),
                    (0x100, pstate & 0x3f),
                    "Thumb={thumb} mode={mode:?} fpexc={fpexc}"
                );
                let before = cpu.get_simd(0);
                let retirement = cpu.instruction_count();
                let result = cpu.step();
                if fpexc {
                    assert!(matches!(
                        result,
                        Err(ArmError::ArchitecturalException {
                            ec: 7,
                            target_el: Some(2),
                            ..
                        })
                    ));
                } else {
                    assert!(matches!(result, Err(ArmError::UndefinedInstruction(VADD))));
                }
                assert_eq!(cpu.get_pc(), 0x100);
                assert_eq!(cpu.get_simd(0), before);
                assert_eq!(cpu.instruction_count(), retirement);
            }
        }
    }
}

#[test]
fn mixed_a32_absent_simd_extensions_are_undefined_before_fp_access_traps() {
    for thumb in [false, true] {
        for raw in [
            0xeeb3_0960,
            0xfc02_0d44,
            0xfe32_081a,
            0xfe22_0d64,
            0xfc22_0c54,
            0xfe82_0d64,
            0xfc82_0844,
            0xfe12_0864,
        ] {
            for target in [2, 3] {
                let mut cpu = mixed(raw, thumb, target, false, true);
                let simd = cpu.get_simd(0);
                let fpsr = cpu.get_fpsr();
                let r0 = cpu.get_gpr(0);
                let result = cpu.step();
                assert!(
                    matches!(result, Err(ArmError::UndefinedInstruction(word)) if word == raw),
                    "{raw:08x} Thumb={thumb} EL{target}: {result:?}"
                );
                assert_eq!(cpu.get_pc(), 0x100);
                assert_eq!(cpu.get_simd(0), simd);
                assert_eq!(cpu.get_fpsr(), fpsr);
                assert_eq!(cpu.get_gpr(0), r0);
                assert_eq!(cpu.instruction_count(), 0);
            }
        }
    }
}

fn ns_el1() -> Armv7Cpu {
    let mut cpu = hyp();
    cpu.change_mode(ProcessorMode::Supervisor);
    cpu.set_nonsecure(true);
    cpu.cp15.nsacr = 0xc00;
    cpu
}

fn cp15(read: bool, rt: u32, opc1: u32, crn: u32, crm: u32, opc2: u32) -> u32 {
    0xee00_0f10 | u32::from(read) << 20 | opc1 << 21 | crn << 16 | rt << 12 | opc2 << 5 | crm
}

fn undefined(result: ExecResult) -> bool {
    matches!(
        result,
        ExecResult::Undefined
            | ExecResult::Exception(rax::isa::arm::ExceptionType::UndefinedInstruction)
    )
}

#[test]
fn ns_el1_cannot_reprogram_secure_or_hyp_controls() {
    for (opc1, crn, crm, opc2) in [
        (0, 1, 1, 0),
        (0, 1, 1, 1),
        (0, 1, 1, 2),
        (4, 1, 1, 2),
        (4, 1, 1, 0),
        (4, 12, 0, 0),
    ] {
        let mut cpu = ns_el1();
        cpu.regs[0] = u32::MAX;
        let before = (
            cpu.cp15.scr,
            cpu.cp15.sder,
            cpu.cp15.nsacr,
            cpu.cp15.hcptr,
            cpu.cp15.hcr,
            cpu.cp15.hvbar,
        );
        let result = execute(&mut cpu, cp15(false, 0, opc1, crn, crm, opc2));
        assert!(
            undefined(result.clone()),
            "{opc1},{crn},{crm},{opc2}: {result:?}"
        );
        assert_eq!(
            (
                cpu.cp15.scr,
                cpu.cp15.sder,
                cpu.cp15.nsacr,
                cpu.cp15.hcptr,
                cpu.cp15.hcr,
                cpu.cp15.hvbar
            ),
            before
        );
    }
}

#[test]
fn ns_cpacr_clamps_readback_and_preserves_inaccessible_bits_on_write() {
    let mut cpu = ns_el1();
    cpu.cp15.nsacr = (1 << 11) | (1 << 15);
    cpu.cp15.cpacr = Cpacr::from_bits(0xf0_0000);
    assert!(matches!(
        execute(&mut cpu, cp15(true, 0, 0, 1, 0, 2)),
        ExecResult::Continue
    ));
    assert_eq!(cpu.regs[0], 0x80c0_0000);
    cpu.regs[0] = 0;
    assert!(matches!(
        execute(&mut cpu, cp15(false, 0, 0, 1, 0, 2)),
        ExecResult::Continue
    ));
    assert_eq!(cpu.cp15.cpacr.bits(), 0x0030_0000);
}

#[test]
fn ns_hcptr_clamps_readback_and_preserves_inaccessible_bits_on_write() {
    let mut cpu = hyp();
    cpu.cp15.nsacr = 1 << 15;
    cpu.cp15.hcptr = 0x33ff;
    assert!(matches!(
        execute(&mut cpu, cp15(true, 0, 4, 1, 1, 2)),
        ExecResult::Continue
    ));
    assert_eq!(cpu.regs[0], 0xbfff);
    cpu.regs[0] = 0x8c00;
    assert!(matches!(
        execute(&mut cpu, cp15(false, 0, 4, 1, 1, 2)),
        ExecResult::Continue
    ));
    assert_eq!(cpu.cp15.hcptr, 0x33ff);
}

#[test]
fn hcptr_tcpac_traps_both_cpacr_directions_without_effects() {
    for read in [false, true] {
        let mut cpu = ns_el1();
        cpu.regs[3] = 0x12345678;
        cpu.cp15.hcptr = 0x8000_33ff;
        let before = cpu.cp15.cpacr.bits();
        let raw = cp15(read, 3, 0, 1, 0, 2);
        let expected = (3 << 26)
            | (1 << 25)
            | (1 << 24)
            | (14 << 20)
            | (2 << 17)
            | (1 << 10)
            | (3 << 5)
            | u32::from(read);
        let result = execute(&mut cpu, raw);
        assert!(
            matches!(result,ExecResult::FpAccessTrap{target_el:2,syndrome,undefined:false} if syndrome==expected),
            "{result:?}"
        );
        assert_eq!(cpu.regs[3], 0x12345678);
        assert_eq!(cpu.cp15.cpacr.bits(), before);
    }
}

#[test]
fn vmrs_id_traps_preserve_registers_and_encode_the_complete_iss() {
    for register in [0, 5, 6, 7] {
        let mut cpu = ns_el1();
        cpu.cp15.hcr = if register == 0 { 1 << 15 } else { 1 << 18 };
        cpu.regs[4] = 0x12345678;
        let raw = 0xeef0_0a10 | (register << 16) | (4 << 12);
        let expected = (8 << 26)
            | (1 << 25)
            | (1 << 24)
            | (14 << 20)
            | (7 << 14)
            | (register << 10)
            | (4 << 5)
            | 1;
        let result = execute(&mut cpu, raw);
        assert!(
            matches!(result,ExecResult::FpAccessTrap{target_el:2,syndrome,undefined:false} if syndrome==expected),
            "reg {register}: {result:?}"
        );
        assert_eq!(cpu.regs[4], 0x12345678);
    }
}

#[test]
fn fp_hyp_entry_preserves_the_fault_pc_syndrome_and_banked_frame() {
    for from_hyp in [false, true] {
        let mut cpu = if from_hyp { hyp() } else { ns_el1() };
        cpu.cp15.hcptr = 0x37ff;
        cpu.cp15.hvbar = 0x8000;
        cpu.cp15.scr = 1;
        cpu.regs[15] = 0x120;
        cpu.regs[14] = 0xabcdef00;
        cpu.regs_usr[1] = 0x01234567;
        cpu.cpsr.it_state = 0x18;
        let saved = cpu.cpsr.to_u32();
        let mut mem = Memory32::new(4096, 0);
        let mut exec = Executor::new(&mut cpu, &mut mem);
        let result = exec.execute(&Aarch32Decoder::decode(VADD).unwrap());
        let ExecResult::FpAccessTrap {
            target_el: 2,
            syndrome,
            undefined,
        } = result
        else {
            panic!("{result:?}")
        };
        assert_eq!(syndrome, 0x1fe0000a);
        exec.take_exception(rax::isa::arm::ExceptionType::HypervisorTrap {
            syndrome,
            undefined,
        });
        assert_eq!(exec.cpu.spsr_hyp.to_u32(), saved);
        assert_eq!(exec.cpu.cp15.elr_hyp, 0x120);
        assert_eq!(exec.cpu.cp15.hsr, 0x1fe0000a);
        assert_eq!(exec.cpu.regs[15], if from_hyp { 0x8004 } else { 0x8014 });
        assert_eq!(
            exec.cpu.regs[14],
            if from_hyp { 0xabcdef00 } else { 0x01234567 }
        );
        if !from_hyp {
            assert_eq!(exec.cpu.regs_svc[1], 0xabcdef00);
        }
        assert_eq!(exec.cpu.cpsr.it_state, 0);
        assert_eq!(exec.cpu.cpsr.mode, ProcessorMode::Hyp as u8);
    }
}

#[test]
fn mixed_cpacr_tcpac_routes_both_directions_before_register_effects() {
    for target in [2, 3] {
        for read in [false, true] {
            for thumb in [false, true] {
                let raw = cp15(read, 3, 0, 1, 0, 2);
                let mut cpu = mixed(raw, thumb, target, false, true);
                let mut s = cpu.export_sregs();
                s.execution.as_mut().unwrap().sysregs.impl_defined.insert(
                    Aarch64SysRegEncoding::new(3, if target == 2 { 4 } else { 6 }, 1, 1, 2)
                        .encode(),
                    1 << 31,
                );
                cpu.import_sregs(&s).unwrap();
                let before = cpu.get_x(3);
                let result = cpu.step();
                let iss =
                    (1 << 24) | (14 << 20) | (2 << 17) | (1 << 10) | (3 << 5) | u32::from(read);
                assert!(
                    matches!(result,Err(ArmError::ArchitecturalException{ec:3,iss:actual,target_el:Some(el)}) if el==target&&actual==iss),
                    "EL{target},read={read},Thumb={thumb}: {result:?}"
                );
                assert_eq!(cpu.get_x(3), before);
                assert_eq!(cpu.get_pc(), 0x100);
                assert_eq!(cpu.instruction_count(), 0);
            }
        }
    }
}

// Arm LookUpRIndex: a trap to AArch64 names the physical X register.
const BANKED_TRAP_REGISTERS: [(ProcessorMode, u32, u32); 18] = [
    (ProcessorMode::Fiq, 7, 7),
    (ProcessorMode::Fiq, 8, 24),
    (ProcessorMode::Fiq, 9, 25),
    (ProcessorMode::Fiq, 10, 26),
    (ProcessorMode::Fiq, 11, 27),
    (ProcessorMode::Fiq, 12, 28),
    (ProcessorMode::Fiq, 13, 29),
    (ProcessorMode::Fiq, 14, 30),
    (ProcessorMode::Irq, 13, 17),
    (ProcessorMode::Irq, 14, 16),
    (ProcessorMode::Supervisor, 13, 19),
    (ProcessorMode::Supervisor, 14, 18),
    (ProcessorMode::Abort, 13, 21),
    (ProcessorMode::Abort, 14, 20),
    (ProcessorMode::Undefined, 13, 23),
    (ProcessorMode::Undefined, 14, 22),
    (ProcessorMode::System, 13, 13),
    (ProcessorMode::System, 14, 14),
];

#[test]
fn mixed_cpacr_trap_reports_banked_x_register() {
    for target in [2, 3] {
        for thumb in [false, true] {
            for read in [false, true] {
                for (mode, rt, x) in BANKED_TRAP_REGISTERS {
                    let mut cpu = mixed(cp15(read, rt, 0, 1, 0, 2), thumb, target, false, true);
                    let mut state = cpu.export_sregs();
                    let reg =
                        Aarch64SysRegEncoding::new(3, if target == 2 { 4 } else { 6 }, 1, 1, 2);
                    state
                        .execution
                        .as_mut()
                        .unwrap()
                        .sysregs
                        .impl_defined
                        .insert(reg.encode(), 1 << 31);
                    cpu.import_sregs(&state).unwrap();
                    cpu.set_pstate_bits(0x1c0 | u64::from(mode as u8) | u64::from(thumb) << 5)
                        .unwrap();
                    let sentinel = 0xbeef_0123_abcd_4567;
                    cpu.set_x(x as u8, sentinel);
                    let result = cpu.step();
                    let iss = (0x1e << 20) | (2 << 17) | (1 << 10) | (x << 5) | u32::from(read);
                    assert!(
                        matches!(result, Err(ArmError::ArchitecturalException {
                            ec: 3, iss: actual, target_el: Some(el),
                        }) if actual == iss && el == target),
                        "EL{target} {mode:?} r{rt} Thumb={thumb} read={read}: {result:?}",
                    );
                    assert_eq!(cpu.get_x(x as u8), sentinel);
                    assert_eq!(cpu.get_pc(), 0x100);
                    assert_eq!(cpu.instruction_count(), 0);
                }
            }
        }
    }
}

#[test]
fn mixed_vmrs_id_trap_reports_banked_x_register() {
    for thumb in [false, true] {
        for register in [0, 5, 6, 7] {
            for (mode, rt, x) in BANKED_TRAP_REGISTERS {
                let raw = 0xeef0_0a10 | (register << 16) | (rt << 12);
                let mut cpu = mixed(raw, thumb, 2, false, true);
                let mut state = cpu.export_sregs();
                let regs = &mut state.execution.as_mut().unwrap().sysregs;
                regs.hcr_el2 = if register == 0 { 1 << 15 } else { 1 << 18 };
                regs.impl_defined
                    .insert(Aarch64SysRegEncoding::new(3, 4, 1, 1, 2).encode(), 0);
                cpu.import_sregs(&state).unwrap();
                cpu.set_pstate_bits(0x1c0 | u64::from(mode as u8) | u64::from(thumb) << 5)
                    .unwrap();
                let sentinel = 0xaaaa_9876_bbbb_5432;
                cpu.set_x(x as u8, sentinel);
                let result = cpu.step();
                let iss = (0x1e << 20) | (7 << 14) | (register << 10) | (x << 5) | 1;
                assert!(
                    matches!(result, Err(ArmError::ArchitecturalException {
                        ec: 8, iss: actual, target_el: Some(2),
                    }) if actual == iss),
                    "{mode:?} r{rt} register={register} Thumb={thumb}: {result:?}",
                );
                assert_eq!(cpu.get_x(x as u8), sentinel);
                assert_eq!(cpu.get_pc(), 0x100);
                assert_eq!(cpu.instruction_count(), 0);
            }
        }
    }
}

#[test]
fn mixed_hcptr_trap_reports_banked_hyp_sp() {
    for thumb in [false, true] {
        for read in [false, true] {
            let raw = cp15(read, 13, 4, 1, 1, 2);
            let mut cpu = mixed(raw, thumb, 3, false, true);
            let mut state = cpu.export_sregs();
            let sysregs = &mut state.execution.as_mut().unwrap().sysregs;
            sysregs.scr_el3 = 1; // Non-secure EL2 uses AArch32.
            sysregs
                .impl_defined
                .insert(Aarch64SysRegEncoding::new(3, 6, 1, 1, 2).encode(), 1 << 31);
            cpu.import_sregs(&state).unwrap();
            cpu.set_pstate_bits(0x1da | u64::from(thumb) << 5).unwrap();
            let sentinel = 0xbeef_aaaa_1234_0040;
            cpu.set_x(15, sentinel);
            let result = cpu.step();
            let iss = 0x01e5_05e2 | u32::from(read);
            assert!(
                matches!(result, Err(ArmError::ArchitecturalException {
                    ec: 3, iss: actual, target_el: Some(3),
                }) if actual == iss),
                "Thumb={thumb} read={read}: {result:?}",
            );
            assert_eq!(cpu.get_x(15), sentinel);
            assert_eq!(cpu.get_pc(), 0x100);
            assert_eq!(cpu.instruction_count(), 0);
        }
    }
}

#[test]
fn mixed_cpacr_flags_read_trap_reports_rt_all_ones() {
    for thumb in [false, true] {
        let raw = cp15(true, 15, 0, 1, 0, 2);
        let mut cpu = mixed(raw, thumb, 2, false, true);
        let mut state = cpu.export_sregs();
        state
            .execution
            .as_mut()
            .unwrap()
            .sysregs
            .impl_defined
            .insert(Aarch64SysRegEncoding::new(3, 4, 1, 1, 2).encode(), 1 << 31);
        cpu.import_sregs(&state).unwrap();
        let before = cpu.pstate_bits();
        let result = cpu.step();
        assert!(
            matches!(
                result,
                Err(ArmError::ArchitecturalException {
                    ec: 3,
                    iss: 0x01e4_07e1,
                    target_el: Some(2),
                })
            ),
            "Thumb={thumb}: {result:?}"
        );
        assert_eq!(cpu.pstate_bits(), before);
        assert_eq!(cpu.get_pc(), 0x100);
        assert_eq!(cpu.instruction_count(), 0);
    }
}

#[test]
fn a32_fp_trap_reports_raw_register_in_hsr() {
    for (mode, rt, _) in BANKED_TRAP_REGISTERS {
        let mut cpu = ns_el1();
        cpu.change_mode(mode);
        cpu.cp15.hcptr = 0x8000_33ff;
        cpu.cp15.hcr = 1 << 15;
        for raw in [cp15(true, rt, 0, 1, 0, 2), 0xeef0_0a10 | (rt << 12)] {
            let result = execute(&mut cpu, raw);
            assert!(
                matches!(result, ExecResult::FpAccessTrap {
                    target_el: 2, syndrome, undefined: false,
                } if syndrome >> 5 & 31 == rt),
                "{mode:?} r{rt} {raw:#010x}: {result:?}",
            );
        }
    }
}

#[test]
fn mixed_cpacr_guest_writes_reach_the_enclosing_pe() {
    let raw = cp15(false, 0, 0, 1, 0, 2);
    let mut cpu = mixed(raw, false, 2, false, true);
    let mut s = cpu.export_sregs();
    s.execution
        .as_mut()
        .unwrap()
        .sysregs
        .impl_defined
        .insert(Aarch64SysRegEncoding::new(3, 4, 1, 1, 2).encode(), 0);
    cpu.import_sregs(&s).unwrap();
    cpu.set_x(0, 0);
    let result = cpu.step();
    assert!(matches!(result, Ok(CpuExit::Continue)), "{result:?}");
    assert_eq!(
        cpu.export_sregs().execution.unwrap().sysregs.el1.cpacr & 0xf00000,
        0
    );
    cpu.write_memory(0x104, &VADD.to_le_bytes()).unwrap();
    assert!(matches!(cpu.step(), Err(ArmError::UndefinedInstruction(_))));
    assert_eq!(cpu.get_pc(), 0x104);
    assert_eq!(cpu.instruction_count(), 1);
}

#[test]
fn mixed_el0_effective_fpexc_enable_does_not_modify_stored_fpexc() {
    for raw in [VADD, NEON_ADD, 0xeef1_0a10] {
        let mut cpu = mixed(raw, false, 2, false, false);
        let mut s = cpu.export_sregs();
        let system = &mut s.execution.as_mut().unwrap().sysregs;
        system
            .impl_defined
            .insert(Aarch64SysRegEncoding::new(3, 4, 1, 1, 2).encode(), 0);
        system.hcr_el2 |= 1 << 27;
        cpu.import_sregs(&s).unwrap();
        cpu.set_pstate_bits(0x1d0).unwrap();
        let result = cpu.step();
        assert!(
            matches!(result, Ok(CpuExit::Continue)),
            "{raw:#x}: {result:?}"
        );
        let s = cpu.export_sregs();
        assert_eq!(
            s.execution.unwrap().sysregs.impl_defined
                [&Aarch64SysRegEncoding::new(3, 4, 5, 3, 0).encode()]
                & (1 << 30),
            0
        );
        assert_eq!(cpu.instruction_count(), 1);
    }
}

#[test]
fn unallocated_fp_coprocessor_transfers_do_not_become_nops() {
    for raw in [0xee10_0a30, 0xee00_0a30] {
        let mut cpu = Armv7Cpu::new();
        cpu.regs[0] = 0x12345678;
        let result = execute(&mut cpu, raw);
        assert!(undefined(result.clone()), "{raw:#x}: {result:?}");
        assert_eq!(cpu.regs[0], 0x12345678);
    }
}

#[test]
fn thumb32_fp_undefined_frame_uses_the_architectural_lr_offset() {
    let mut cpu = Armv7Cpu::new();
    cpu.cpsr.t = true;
    cpu.vfp.fpexc = 0;
    cpu.regs[15] = 0x100;
    let mut decoder = rax::isa::arm::Decoder::new(rax::isa::arm::ExecutionState::Thumb);
    let insn = decoder.decode(&[0x31, 0xee, 0x02, 0x0a]).unwrap();
    assert_eq!(insn.size, 4);
    let mut mem = Memory32::new(4096, 0);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    assert!(undefined(exec.execute(&insn)));
    exec.take_exception(rax::isa::arm::ExceptionType::UndefinedInstruction);
    assert_eq!(exec.cpu.regs[14], 0x102);
}

#[test]
fn el0_fp_undefined_is_routed_to_hyp_by_hcr_tge() {
    let mut cpu = ns_el1();
    cpu.change_mode(ProcessorMode::User);
    cpu.cp15.hcr = 1 << 27;
    cpu.cp15.cpacr = Cpacr::from_bits(0);
    cpu.cp15.hvbar = 0x8000;
    cpu.regs[15] = 0x100;
    let mut mem = Memory32::new(4096, 0);
    let mut exec = Executor::new(&mut cpu, &mut mem);
    assert!(undefined(
        exec.execute(&Aarch32Decoder::decode(VADD).unwrap())
    ));
    exec.take_exception(rax::isa::arm::ExceptionType::UndefinedInstruction);
    assert_eq!(exec.cpu.cpsr.mode, ProcessorMode::Hyp as u8);
    assert_eq!(exec.cpu.regs[15], 0x8014);
    assert_eq!(exec.cpu.cp15.elr_hyp, 0x100);
}

#[test]
fn thumb_fp_and_cp15_trap_syndromes_retain_the_passed_it_condition() {
    for raw in [VADD, cp15(true, 0, 0, 1, 0, 2)] {
        let mut cpu = ns_el1();
        cpu.cpsr.t = true;
        cpu.cpsr.z = false;
        cpu.cpsr.it_state = 0x18; // IT NE, passes with Z=0.
        cpu.cp15.hcptr = if raw == VADD { 0x37ff } else { 0x800033ff };
        let bytes = [
            ((raw >> 16) as u16).to_le_bytes(),
            (raw as u16).to_le_bytes(),
        ]
        .concat();
        let mut d = rax::isa::arm::Decoder::new(rax::isa::arm::ExecutionState::Thumb);
        let insn = d.decode(&bytes).unwrap();
        let mut mem = Memory32::new(4096, 0);
        let result = Executor::new(&mut cpu, &mut mem).execute(&insn);
        let ExecResult::FpAccessTrap { syndrome, .. } = result else {
            panic!("{result:?}")
        };
        assert_eq!(
            (syndrome >> 20) & 31,
            0x11,
            "raw {raw:#x},syndrome {syndrome:#x}"
        );
        assert_eq!(cpu.cpsr.it_state, 0x18);
    }
}

#[test]
fn unallocated_vmrs_opcode_and_register_forms_fault_before_effects() {
    for raw in [0xeed0_0a10, 0xeef2_0a10, 0xeee5_0a10, 0xeef0_fa10] {
        let mut cpu = Armv7Cpu::new();
        cpu.regs[0] = 0x12345678;
        let result = execute(&mut cpu, raw);
        assert!(undefined(result.clone()), "{raw:#x}: {result:?}");
        assert_eq!(cpu.regs[0], 0x12345678);
    }
}

#[test]
fn standalone_backend_guest_programs_hyp_controls_and_traps_without_retirement() {
    use rax::backend::emulator::aarch32::Aarch32Vcpu;
    use rax::vm::vcpu::{CpuState, VCpu};
    use std::sync::Arc;
    use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};
    for from_hyp in [false, true] {
        let memory =
            Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x10000)]).unwrap());
        let mut cpu = Aarch32Vcpu::new(0, memory.clone());
        let CpuState::Aarch32(mut s) = cpu.get_state().unwrap() else {
            panic!()
        };
        s.regs.pc = 0x100;
        s.regs.cpsr = 0x1d3;
        s.regs.r[0] = 0xc00;
        s.regs.r[1] = 0xf00000;
        s.regs.r[2] = 1;
        cpu.set_state(&CpuState::Aarch32(s)).unwrap();
        for (i, raw) in [
            cp15(false, 0, 0, 1, 1, 2),
            cp15(false, 1, 0, 1, 0, 2),
            cp15(false, 2, 0, 1, 1, 0),
        ]
        .into_iter()
        .enumerate()
        {
            memory
                .write_slice(&raw.to_le_bytes(), GuestAddress(0x100 + i as u64 * 4))
                .unwrap();
            assert!(cpu.step_insn().unwrap().is_none());
        }
        let CpuState::Aarch32(mut s) = cpu.get_state().unwrap() else {
            panic!()
        };
        s.regs.pc = 0x200;
        s.regs.cpsr = 0x1da;
        s.regs.r[0] = 0x8000;
        s.regs.r[1] = 0x400;
        cpu.set_state(&CpuState::Aarch32(s)).unwrap();
        for (i, raw) in [cp15(false, 0, 4, 12, 0, 0), cp15(false, 1, 4, 1, 1, 2)]
            .into_iter()
            .enumerate()
        {
            memory
                .write_slice(&raw.to_le_bytes(), GuestAddress(0x200 + i as u64 * 4))
                .unwrap();
            assert!(cpu.step_insn().unwrap().is_none());
        }
        let CpuState::Aarch32(mut s) = cpu.get_state().unwrap() else {
            panic!()
        };
        s.regs.pc = 0x300;
        s.regs.cpsr = if from_hyp { 0x1da } else { 0x1d3 };
        let saved = s.regs.cpsr;
        cpu.set_state(&CpuState::Aarch32(s)).unwrap();
        memory
            .write_slice(&VADD.to_le_bytes(), GuestAddress(0x300))
            .unwrap();
        let before = cpu.instruction_count();
        assert!(cpu.step_insn().unwrap().is_none());
        assert_eq!(cpu.instruction_count(), before);
        let CpuState::Aarch32(s) = cpu.get_state().unwrap() else {
            panic!()
        };
        assert_eq!(s.regs.cpsr & 31, 0x1a);
        assert_eq!(s.regs.spsr, saved);
        assert_eq!(s.regs.pc, if from_hyp { 0x8004 } else { 0x8014 });
        memory
            .write_slice(
                &cp15(true, 4, 4, 5, 2, 0).to_le_bytes(),
                GuestAddress(u64::from(s.regs.pc)),
            )
            .unwrap();
        assert!(cpu.step_insn().unwrap().is_none());
        let CpuState::Aarch32(s) = cpu.get_state().unwrap() else {
            panic!()
        };
        assert_eq!(s.regs.r[4], 0x1fe0000a);
        assert_eq!(cpu.instruction_count(), before + 1);
    }
}

#[test]
fn invalid_fp_system_registers_preserve_the_existing_diagnostic_exit() {
    for raw in [0xeee5_0a10, 0xeef2_2a10] {
        let mut cpu = Armv7Cpu::new();
        assert!(matches!(execute(&mut cpu, raw), ExecResult::Undefined));
    }
    let mut cpu = Armv7Cpu::new();
    cpu.change_mode(ProcessorMode::User);
    assert!(matches!(
        execute(&mut cpu, 0xeef7_0a10),
        ExecResult::Undefined
    ));
    let mut cpu = Armv7Cpu::new();
    cpu.vfp.fpexc = 0;
    assert!(matches!(
        execute(&mut cpu, VADD),
        ExecResult::Exception(rax::isa::arm::ExceptionType::UndefinedInstruction)
    ));
}

#[path = "a32_fp_controls/register_banks.rs"]
mod register_banks;

#[path = "a32_fp_controls/base_precision.rs"]
mod base_precision;

#[path = "a32_fp_controls/simd_base.rs"]
mod simd_base;

#[path = "a32_fp_controls/simd_single.rs"]
mod simd_single;

#[path = "a32_fp_controls/id_views.rs"]
mod id_views;

#[path = "a32_fp_controls/crypto.rs"]
mod crypto;

#[path = "a32_fp_controls/restricted_modes.rs"]
mod restricted_modes;

#[path = "a32_fp_controls/structure_memory.rs"]
mod structure_memory;

#[path = "a32_fp_controls/block_memory.rs"]
mod block_memory;

#[path = "a32_fp_controls/misc_registers.rs"]
mod misc_registers;

#[path = "a32_fp_controls/rdm.rs"]
mod rdm;

#[path = "a32_fp_controls/scalar_selector.rs"]
mod scalar_selector;

#[path = "a32_fp_controls/multiply_long_selector.rs"]
mod multiply_long_selector;

#[path = "a32_fp_controls/shift_immediate.rs"]
mod shift_immediate;

#[path = "a32_fp_controls/widen_narrow.rs"]
mod widen_narrow;

#[path = "a32_fp_controls/modified_immediate.rs"]
mod modified_immediate;

#[path = "a32_fp_controls/scalar_prefix.rs"]
mod scalar_prefix;

#[path = "a32_fp_controls/coprocessor_prefix.rs"]
mod coprocessor_prefix;

#[path = "a32_fp_controls/scalar_memory_base.rs"]
mod scalar_memory_base;

#[path = "a32_fp_controls/scalar_half_predicate.rs"]
mod scalar_half_predicate;

#[path = "a32_fp_controls/thumb_fp_predicate.rs"]
mod thumb_fp_predicate;

#[path = "a32_fp_controls/javascript_convert.rs"]
mod javascript_convert;

#[test]
fn nonsecure_aarch64_only_el2_makes_scr_rw_effectively_one() {
    for thumb in [false, true] {
        for mode in [ProcessorMode::Supervisor, ProcessorMode::User] {
            for secure in [false, true] {
                for hcr_rw in [false, true] {
                    let mut cpu = AArch64Cpu::new(
                        AArch64Config {
                            initial_el: 3,
                            gic_config: None,
                            ..AArch64Config::default()
                        },
                        Box::new(Memory64::new(0, 0x4000)),
                    );
                    let mut state = cpu.export_sregs();
                    let sys = &mut state.execution.as_mut().unwrap().sysregs;
                    sys.id_aa64pfr0_el1 = (sys.id_aa64pfr0_el1 & !(15 << 8)) | (1 << 8);
                    sys.scr_el3 = u64::from(!secure); // Raw SCR_EL3.RW=0.
                    sys.hcr_el2 = u64::from(hcr_rw) << 31;
                    sys.el1.cpacr = 3 << 20;
                    sys.el3.elr = 0x100;
                    let pstate = 0x1c0 | u64::from(mode as u8) | (u64::from(thumb) << 5);
                    sys.el3.spsr = pstate;
                    sys.impl_defined.insert(
                        Aarch64SysRegEncoding::new(3, 4, 5, 3, 0).encode(),
                        0, // FPEXC.EN=0 is effective only below AArch32 EL1.
                    );
                    cpu.import_sregs(&state).unwrap();
                    cpu.write_memory(0, &0xd69f_03e0u32.to_le_bytes()).unwrap(); // ERET.
                    let word = if thumb { VADD.rotate_left(16) } else { VADD };
                    cpu.write_memory(0x100, &word.to_le_bytes()).unwrap();
                    cpu.set_simd(0, (0x3f80_0000u128 << 64) | 0x1234_5678);
                    cpu.set_simd(1, 0x4000_0000);
                    cpu.set_pc(0);

                    let a64_parent = !secure && hcr_rw;
                    let illegal = a64_parent && mode == ProcessorMode::Supervisor;
                    let case =
                        format!("Thumb={thumb} mode={mode:?} secure={secure} hcr_rw={hcr_rw}");
                    assert_eq!(cpu.step().unwrap(), CpuExit::Continue, "{case}");
                    assert_eq!(cpu.get_pc(), 0x100, "{case}");
                    let actual = cpu.pstate_bits();
                    if illegal {
                        assert_eq!(actual & ((1 << 20) | 0x3f), (1 << 20) | 0xd, "{case}");
                        continue;
                    }
                    assert_eq!(actual & 0x3f, pstate & 0x3f, "{case}");
                    let before = cpu.get_simd(0);
                    let retirement = cpu.instruction_count();
                    let result = cpu.step();
                    if a64_parent {
                        assert_eq!(result.unwrap(), CpuExit::Continue, "{case}");
                        assert_eq!(cpu.get_pc(), 0x104, "{case}");
                        assert_eq!(cpu.get_simd(0) as u32, 0x4040_0000, "{case}");
                        assert_eq!(cpu.instruction_count(), retirement + 1, "{case}");
                    } else {
                        assert!(
                            matches!(result, Err(ArmError::UndefinedInstruction(VADD))),
                            "{case}: {result:?}"
                        );
                        assert_eq!(cpu.get_pc(), 0x100, "{case}");
                        assert_eq!(cpu.get_simd(0), before, "{case}");
                        assert_eq!(cpu.instruction_count(), retirement, "{case}");
                    }
                }
            }
        }
    }
}

#[test]
fn local_fp_trap_reports_fpexc_in_the_guest_handler_across_checkpoint() {
    use rax::backend::emulator::aarch64::Aarch64Vcpu;
    use rax::vm::vcpu::{CpuState, RetirementStop, VCpu};
    use std::sync::Arc;
    use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

    const ENTRY: u64 = 0x100;
    const VBAR: u64 = 0x1000;
    const VECTOR: u64 = VBAR + 4;
    const VDIV: u32 = 0xee81_0a02; // VDIV.F32 S0,S2,S4.
    const FPSCR_CONTROLS: u32 = (1 << 24) | (1 << 9); // FZ and DZE.
    const FPEXC_EN: u64 = 1 << 30;
    const FPEXC_TRAPPED: u64 = FPEXC_EN | (1 << 29) | (1 << 26) | 0x702;
    const DESTINATION: u64 = 0x1234_5678;

    let mvfr0 = Aarch64SysRegEncoding::new(3, 0, 0, 3, 0).encode();
    let fpexc = Aarch64SysRegEncoding::new(3, 4, 5, 3, 0).encode();
    for mode in [ProcessorMode::User, ProcessorMode::Supervisor] {
        for thumb in [false, true] {
            for delivered in [false, true] {
                let memory =
                    Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x4000)]).unwrap());
                for (address, word) in [
                    (0, 0xd69f_03e0u32), // ERET from AArch64 EL2.
                    (ENTRY, if thumb { VDIV.rotate_left(16) } else { VDIV }),
                    (VECTOR, 0xeef8_0a10),     // VMRS R0,FPEXC.
                    (VECTOR + 4, 0xeef1_1a10), // VMRS R1,FPSCR.
                ] {
                    memory
                        .write_slice(&word.to_le_bytes(), GuestAddress(address))
                        .unwrap();
                }
                let mut source = Aarch64Vcpu::new(0, memory.clone());
                let CpuState::Aarch64(mut state) = source.get_state().unwrap() else {
                    panic!()
                };
                state.regs.pc = 0;
                state.regs.pstate = 0x3c9;
                state.regs.fpcr = FPSCR_CONTROLS;
                state.regs.fpsr = 1; // Existing IOC.
                state.regs.v[0] = [DESTINATION, 0x3f80_0000]; // S0 and S2.
                state.regs.v[1][0] = 1; // S4 is a subnormal and raises an unenabled IDC.
                state.sregs.vbar_el1 = VBAR;
                let sys = &mut state.sregs.execution.as_mut().unwrap().sysregs;
                sys.scr_el3 = 0x501;
                sys.hcr_el2 = 0; // EL1 is AArch32.
                sys.el1.cpacr = 3 << 20;
                sys.el1.vbar = VBAR;
                sys.el2.elr = ENTRY;
                sys.el2.spsr = 0x1c0 | u64::from(mode as u8) | (u64::from(thumb) << 5);
                sys.impl_defined.insert(mvfr0, 0x1011_1222); // FPTrap=1.
                sys.impl_defined.insert(fpexc, FPEXC_EN);
                source.set_state(&CpuState::Aarch64(state)).unwrap();
                assert_eq!(source.run_retirement_budget(1).unwrap().retired, 1);
                assert_eq!(source.current_pc(), ENTRY);
                if delivered {
                    let result = source.run_retirement_budget(1).unwrap();
                    assert!(matches!(result.stop, RetirementStop::StateChange));
                    assert_eq!((result.retired, source.current_pc()), (0, VECTOR));
                }

                let public = source.get_state().unwrap();
                let private = source.capture_backend_context().unwrap().unwrap();
                drop(source);
                let mut target = Aarch64Vcpu::new(0, memory);
                target
                    .restore_checkpoint_context(&public, &Default::default(), Some(&private))
                    .unwrap();
                if !delivered {
                    let result = target.run_retirement_budget(1).unwrap();
                    assert!(matches!(result.stop, RetirementStop::StateChange));
                    assert_eq!(result.retired, 0);
                }
                assert_eq!(
                    (target.current_pc(), target.instruction_count()),
                    (VECTOR, 1)
                );
                assert_eq!(target.run_retirement_budget(2).unwrap().retired, 2);
                let CpuState::Aarch64(state) = target.get_state().unwrap() else {
                    panic!()
                };
                assert_eq!(state.regs.v[0], [DESTINATION, 0x3f80_0000]);
                assert_eq!(
                    state.regs.x[0], FPEXC_TRAPPED,
                    "{mode:?}, thumb={thumb}, delivered={delivered}"
                );
                assert_eq!(state.regs.x[1], u64::from(FPSCR_CONTROLS | 0x81));
            }
        }
    }
}

#[test]
fn public_fpcr_and_guest_transfers_share_the_selected_trap_enable_mask() {
    const FZ: u32 = 1 << 24;
    const TRAP_ENABLES: u32 = 0x9f00;
    const WRITTEN: u32 = FZ | TRAP_ENABLES | (1 << 31); // Bit 31 is RES0.
    let mvfr0 = Aarch64SysRegEncoding::new(3, 0, 0, 3, 0).encode();
    for optional_traps in [false, true] {
        let mut cpu = AArch64Cpu::new(
            AArch64Config {
                initial_el: 1,
                gic_config: None,
                ..AArch64Config::v8_0()
            },
            Box::new(Memory64::new(0, 0x1000)),
        );
        let mut state = cpu.export_sregs();
        let sys = &mut state.execution.as_mut().unwrap().sysregs;
        sys.el1.cpacr = 3 << 20;
        if optional_traps {
            sys.impl_defined.insert(mvfr0, 0x1011_1222);
        }
        cpu.import_sregs(&state).unwrap();
        cpu.write_memory(0, &0xd51b_4400u32.to_le_bytes()).unwrap(); // MSR FPCR,X0.
        cpu.write_memory(4, &0xd53b_4401u32.to_le_bytes()).unwrap(); // MRS X1,FPCR.
        let expected = FZ | if optional_traps { TRAP_ENABLES } else { 0 };

        cpu.set_pc(0);
        cpu.set_x(0, u64::from(WRITTEN));
        assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
        assert_eq!(ArmCpu::get_fpcr(&cpu), Some(expected));

        ArmCpu::set_fpcr(&mut cpu, 0).unwrap();
        assert_eq!(cpu.fpcr_value(), 0);
        ArmCpu::set_fpcr(&mut cpu, WRITTEN).unwrap();
        assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
        assert_eq!(cpu.get_x(1), u64::from(expected));
    }
}
