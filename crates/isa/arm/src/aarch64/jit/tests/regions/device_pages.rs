//! Repeated accesses to pages with a Device memory type, whose translations the callbacks
//! and the interpreter remember. The random changes of `address_spaces` have such pages as
//! well.

use super::encodings::permit_vectors;
use super::exceptions::{DEVICE, DEVICE_MEMORY, FROM_LOWER, FROM_SAME, SKIP};
use super::exceptions::{compare_calls, write_handler};
use super::*;
use crate::aarch64::jit::interpreted::CalloutCause;

const LOAD_X9: u32 = 0xf940_0029; // ldr x9, [x1]
const STORE_X9: u32 = 0xf900_0429; // str x9, [x1, #8]
const TLBI_VMALLE1: u32 = 0xd508_871f;

/// Maps `DEVICE` to the frame of the page `target` with a Device memory type.
fn map_device(cpu: &mut AArch64Cpu, target: u64, permissions: u64) {
    let descriptor = (PHYSICAL + target) | PAGE | permissions | DEVICE_MEMORY;
    map_page(cpu.memory.as_mut(), DEVICE, descriptor);
    // MAIR_EL1.Attr1 is zero, which is Device-nGnRnE.
    cpu.sysregs.el1.mair = 0x00ff;
    cpu.update_mmu_config();
}

fn callouts(cpu: &AArch64Cpu, cause: CalloutCause) -> u64 {
    cpu.jit.stats.as_ref().unwrap().callouts(cause)
}

/// Without a `TLBI`, the architecture lets a CPU use a translation that has changed in
/// memory, which shows here where the address comes from.
#[test]
fn the_translation_of_a_device_page_is_used_until_a_tlbi() {
    for el in [0, 1] {
        let mut cpu = Setup::at(el).cpu(&[LOAD_X9, STORE_X9], true);
        map_device(&mut cpu, USER_DATA, READ_WRITE);
        cpu.set_x(1, DEVICE);
        for (step, target, ends) in [
            ("first", USER_DATA, false),
            ("remembered", USER_DATA, false),
            ("changed", USER_DATA, false),
            ("ended", OTHER_DATA, true),
        ] {
            let context = format!("{step} at EL{el}");
            if step == "changed" {
                let descriptor = (PHYSICAL + OTHER_DATA) | PAGE | READ_WRITE | DEVICE_MEMORY;
                map_page(cpu.memory.as_mut(), DEVICE, descriptor);
            }
            if ends {
                cpu.current_el = 1;
                cpu.exec_exception_system(TLBI_VMALLE1).unwrap();
                cpu.current_el = el;
            }
            let frame = PHYSICAL + target;
            let expected = cpu.memory.read_u64(frame).unwrap();
            cpu.memory.write_u64(frame + 8, 0).unwrap();
            cpu.set_pc(CODE);
            run_until(&mut cpu, CODE + 8, &context);
            assert_eq!(cpu.get_x(9), expected, "{context}: load");
            let stored = cpu.memory.read_u64(frame + 8).unwrap();
            assert_eq!(stored, expected, "{context}: store");
        }
        assert_eq!(callouts(&cpu, CalloutCause::Device), 8, "EL{el}");
    }
}

#[test]
fn a_known_device_page_keeps_its_permissions_and_its_alignment() {
    const STTR: u32 = 0xf800_0849; // sttr x9, [x2]
    const DATA_ABORT: u64 = 0x25;
    const ALIGNMENT: u64 = 0x21;
    const PERMISSION: u64 = 0x0f;
    // The second access uses X2 and faults.
    for (name, word, permissions, offset, status) in [
        ("ldr x9, [x2]", 0xf940_0049, READ_WRITE, 0x104, ALIGNMENT),
        ("str x9, [x2]", 0xf900_0049, READ_WRITE, 0x104, ALIGNMENT),
        ("ldrh w9, [x2]", 0x7940_0049, READ_WRITE, 0x101, ALIGNMENT),
        ("ldp x9, x3", 0xa940_0c49, READ_WRITE, 0x104, ALIGNMENT),
        ("str q3, [x2]", 0x3d80_0043, READ_WRITE, 0x108, ALIGNMENT),
        ("ldr x9, [x2]", 0xf940_0049, READ_WRITE, 0xffc, ALIGNMENT),
        ("str x9, [x2]", 0xf900_0049, READ_ONLY, 0x108, PERMISSION),
        ("sttr x9, [x2]", STTR, KERNEL_READ_WRITE, 0x108, PERMISSION),
    ] {
        let context = format!("{name} at {offset:#x}");
        let stores = if permissions == READ_ONLY {
            LOAD_X9
        } else {
            STORE_X9
        };
        let program = [LOAD_X9, stores, LOAD_X9, stores, word, ADD_X0_1];
        let cpu = compare(&context, Setup::at(1), &program, |cpu| {
            map_device(cpu, USER_DATA, permissions);
            cpu.sysregs.el1.cpacr = 3 << 20;
            cpu.set_x(1, DEVICE);
            cpu.set_x(2, DEVICE + offset);
        });
        assert_eq!(cpu.sysregs.el1.elr, CODE + 16, "{context}: ELR");
        assert_eq!(exception_class(&cpu), DATA_ABORT, "{context}: class");
        assert_eq!(cpu.sysregs.el1.esr & 0x3f, status, "{context}: status");
        assert_eq!(callouts(&cpu, CalloutCause::Device), 4, "{context}");
    }
}

/// The RAM of a program can have a Device memory type in another mapping.
#[test]
fn a_store_through_a_known_device_page_discards_the_code_there() {
    const STORE_X8: u32 = 0xf904_0109; // str x9, [x8, #0x800]
    const STORE_W10: u32 = 0xb900_002a; // str w10, [x1]
    let program = [STORE_X8, STORE_X8, BLR_X6, STORE_W10, BLR_X6];
    let cpu = compare("patched code", Setup::at(1), &program, |cpu| {
        map_device(cpu, TARGET, READ_WRITE);
        cpu.set_x(1, DEVICE);
        cpu.set_x(6, TARGET);
        cpu.set_x(8, DEVICE);
        cpu.set_x(10, ADD_X0_16.into());
    });
    // One call adds 1 and the other adds 16.
    assert_eq!(cpu.get_x(0), 17);
}

/// The interpreter remembers the tag of the last address that it has translated for an
/// instruction. A gather load has other addresses with other tags.
#[test]
fn an_abort_of_a_known_device_reports_an_address_without_a_tag() {
    const TCR_TBI0: u64 = 1 << 37;
    const TAG: u64 = 0x5a << 56;
    const LOAD_DEVICE: u32 = 0xf940_02a9; // ldr x9, [x21]
    const GATHER: u32 = 0xc5a0_c062; // ld1d {z2.d}, p0/z, [z3.d]
    let program = [LOAD_DEVICE, GATHER, NOP];
    let stop = CODE + 12;
    for el in [0, 1] {
        for budgets in [&[1][..], &[3, 1], &[400]] {
            let context = format!("EL{el} with {budgets:?}");
            let setup = Setup {
                features: ArmFeatures::armv9_2_base(),
                ..Setup::at(el)
            };
            let cpu = compare_calls(&context, setup, &program, stop, budgets, |cpu| {
                map_device(cpu, 0x10_0000, READ_WRITE);
                permit_vectors(cpu);
                cpu.sysregs.el1.tcr |= TCR_TBI0;
                cpu.update_mmu_config();
                write_handler(cpu, FROM_LOWER, &SKIP);
                write_handler(cpu, FROM_SAME, &SKIP);
                cpu.set_x(21, DEVICE + 0x18);
                cpu.sve_p[0] = u32::MAX;
                let elements = [TAG | OTHER_DATA, DEVICE + 0x18].map(u128::from);
                cpu.set_simd(3, elements[1] << 64 | elements[0]);
            });
            // SKIP counts the faults in X1.
            assert_eq!(cpu.get_x(1), 2, "{context}: faults");
            assert_eq!(cpu.sysregs.el1.far, DEVICE + 0x18, "{context}: FAR");
        }
    }
}
