//! PSTATE, SPSR and the vector of an exception, as AArch64_TakeException() in
//! `docs/architecture/arm/asl/` sets them.

use super::*;
use rax_model_arm::aarch64::control::{hcr, scr, sctlr, spsr};

/// `ID_AA64MMFR1_EL1` of a CPU with FEAT_PAN.
const PAN_FIELD: u64 = 1 << 20;
/// `ID_AA64MMFR2_EL1` of a CPU with FEAT_UAO.
const UAO_FIELD: u64 = 1 << 4;
const VBAR: u64 = 0x4_0000;
/// Handlers of synchronous exceptions from a lower exception level.
const FROM_AARCH64: u64 = 0x400;
const FROM_AARCH32: u64 = 0x600;

/// A CPU at `el` whose EL2 is enabled and whose levels are in AArch64 state.
fn cpu_at(el: u8) -> AArch64Cpu {
    let mut cpu = create_test_cpu();
    cpu.current_el = el;
    cpu.sp_sel = el != 0;
    cpu.sysregs.scr_el3 = scr::NS | scr::RW | scr::HCE;
    cpu.sysregs.hcr_el2 = hcr::RW;
    for level in 1..=3 {
        cpu.sysregs.bank_mut(level).vbar = VBAR;
    }
    cpu
}

fn enter(cpu: &mut AArch64Cpu, target: u8) {
    cpu.take_exception(target, ExceptionType::Synchronous, SyndromeRegister::new())
        .unwrap();
}

#[test]
fn an_exception_sets_the_fields_of_pstate_that_its_level_controls() {
    const NOTHING: u64 = 0;

    // Whether each field is set after the exception, which starts from the same value
    // of all.
    for start in [false, true] {
        for (target, host, controls, pan) in [
            (1, false, NOTHING, true),
            (1, false, sctlr::SPAN, start),
            (1, false, sctlr::DSSBS, true),
            (2, false, NOTHING, start),
            (2, true, NOTHING, true),
            (2, true, sctlr::SPAN | sctlr::DSSBS, start),
            (3, false, NOTHING, start),
            (3, true, sctlr::DSSBS, start),
        ] {
            for has_fields in [false, true] {
                let context = format!(
                    "{start} to EL{target}, host {host}, SCTLR {controls:#x}, {has_fields}"
                );
                let mut cpu = cpu_at(0);
                cpu.config.features |= ArmFeatures::VHE;
                if has_fields {
                    cpu.config.features |= ArmFeatures::SSBS | ArmFeatures::MTE;
                    cpu.sysregs.id_aa64mmfr1_el1 |= PAN_FIELD;
                }
                if host {
                    cpu.sysregs.hcr_el2 |= hcr::E2H | hcr::TGE;
                }
                cpu.sysregs.bank_mut(target).sctlr = controls;
                (cpu.pan, cpu.ssbs, cpu.tco) = (start, start, start);
                (cpu.uao, cpu.dit) = (start, start);
                let saved = cpu.pstate_bits();
                enter(&mut cpu, target);

                let expected = if has_fields {
                    (pan, controls & sctlr::DSSBS != 0, true)
                } else {
                    (start, start, start)
                };
                assert_eq!((cpu.pan, cpu.ssbs, cpu.tco), expected, "{context}");
                assert_eq!((cpu.uao, cpu.dit), (false, start), "{context}");
                assert_eq!(cpu.sysregs.bank(target).spsr, saved, "{context}");
            }
        }
    }
}

#[test]
fn a_return_only_sets_the_fields_of_pstate_that_the_cpu_has() {
    const FIELDS: u64 = spsr::PAN | spsr::UAO | spsr::BTYPE_MASK;
    const ALWAYS: u64 = spsr::SSBS | spsr::DIT | spsr::TCO;
    const ERET: u32 = 0xd69f_03e0;

    for (pan, uao, features, restored) in [
        (false, false, ArmFeatures::empty(), 0),
        (true, false, ArmFeatures::empty(), spsr::PAN),
        (false, true, ArmFeatures::empty(), spsr::UAO),
        (false, false, ArmFeatures::BTI, spsr::BTYPE_MASK),
        (true, true, ArmFeatures::BTI, FIELDS),
    ] {
        for mode in [spsr::EL0T, spsr::EL1T, spsr::EL1H] {
            let mut cpu = cpu_at(1);
            cpu.config.features.remove(ArmFeatures::BTI);
            cpu.config.features |= features;
            cpu.sysregs.id_aa64mmfr1_el1 = if pan { PAN_FIELD } else { 0 };
            cpu.sysregs.id_aa64mmfr2_el1 = if uao { UAO_FIELD } else { 0 };
            cpu.sysregs.el1.spsr = FIELDS | ALWAYS | mode;
            cpu.exec_br_reg(ERET).unwrap();
            let context = format!("PAN {pan}, UAO {uao}, {features:?}, to {mode:#x}");
            assert_eq!(cpu.pstate_bits(), restored | ALWAYS | mode, "{context}");
        }
    }
}

#[test]
fn the_level_below_the_target_selects_the_vectors() {
    const USER_MODE: u64 = 0x10;
    const SUPERVISOR_MODE: u64 = 0x13;

    let ordinary = scr::NS | scr::RW;
    for (saved, target, controls, hypervisor, offset) in [
        (spsr::EL0T, 1, ordinary, hcr::RW, FROM_AARCH64),
        (USER_MODE, 1, ordinary, hcr::RW, FROM_AARCH32),
        // EL1 is in AArch64 state, although the program is not.
        (USER_MODE, 2, ordinary, hcr::RW, FROM_AARCH64),
        (USER_MODE, 2, ordinary, 0, FROM_AARCH32),
        (SUPERVISOR_MODE, 2, ordinary, 0, FROM_AARCH32),
        // EL2 is the host of the program.
        (
            USER_MODE,
            2,
            ordinary,
            hcr::RW | hcr::E2H | hcr::TGE,
            FROM_AARCH32,
        ),
        (
            spsr::EL0T,
            2,
            ordinary,
            hcr::RW | hcr::E2H | hcr::TGE,
            FROM_AARCH64,
        ),
        // EL2 is below EL3, unless it is not enabled.
        (USER_MODE, 3, ordinary, 0, FROM_AARCH64),
        (SUPERVISOR_MODE, 3, ordinary, 0, FROM_AARCH64),
        (USER_MODE, 3, scr::NS, 0, FROM_AARCH32),
        (USER_MODE, 3, scr::RW, hcr::RW, FROM_AARCH64),
        (USER_MODE, 3, 0, hcr::RW, FROM_AARCH32),
        (spsr::EL2H, 3, ordinary, 0, FROM_AARCH64),
    ] {
        let context = format!("{saved:#x} to EL{target}, SCR {controls:#x}, HCR {hypervisor:#x}");
        let mut cpu = cpu_at(0);
        cpu.config.features |= ArmFeatures::VHE;
        cpu.apply_pstate_bits(saved).unwrap();
        cpu.sysregs.scr_el3 = controls;
        cpu.sysregs.hcr_el2 = hypervisor;
        enter(&mut cpu, target);
        assert_eq!(cpu.current_el, target, "{context}");
        assert_eq!(cpu.pc, VBAR + offset, "{context}");
    }
}

#[test]
fn the_low_bits_of_vbar_are_not_part_of_the_vector() {
    let mut cpu = cpu_at(1);
    cpu.sysregs.el1.vbar = VBAR | 0x7ff;
    enter(&mut cpu, 1);
    assert_eq!(cpu.pc, VBAR + 0x200);
}

#[test]
fn a_nested_hypervisor_sees_exceptions_from_el2() {
    const TO_EL2: u64 = spsr::EL2H;

    let both = ArmFeatures::NV | ArmFeatures::NV2;
    let all = hcr::NV | hcr::NV1 | hcr::NV2;
    for (features, controls, saved) in [
        (ArmFeatures::NV, hcr::NV, TO_EL2),
        (ArmFeatures::NV, hcr::NV | hcr::NV1, spsr::EL1H),
        // Without FEAT_NV2, the control is RES0.
        (ArmFeatures::NV, all, spsr::EL1H),
        (both, all, TO_EL2),
        (both, hcr::NV | hcr::NV2, TO_EL2),
        (both, hcr::NV2, spsr::EL1H),
        (ArmFeatures::empty(), hcr::NV, spsr::EL1H),
    ] {
        for (from, target) in [(1, 1), (0, 1), (1, 2)] {
            let mut cpu = cpu_at(from);
            cpu.config.features |= features;
            cpu.sysregs.hcr_el2 |= controls;
            enter(&mut cpu, target);
            let expected = match (from, target) {
                (1, 1) => saved,
                (1, _) => spsr::EL1H,
                _ => spsr::EL0T,
            };
            let context = format!("EL{from} to EL{target}, {features:?}, HCR {controls:#x}");
            let mode = cpu.sysregs.bank(target).spsr & spsr::M_MASK;
            assert_eq!(mode, expected, "{context}");
        }
    }
}
