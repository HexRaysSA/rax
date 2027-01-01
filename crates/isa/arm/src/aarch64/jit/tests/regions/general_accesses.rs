//! Loads and stores of general-purpose registers that native code executes with
//! the ordinary transfers of the host: pairs with the permissions of EL0, stores
//! of their own base register, and loads from an authenticated address.

use super::*;
use rax_state::arm::aarch64::pauth::PauthProfile;

const EC_PAC_FAIL: u64 = 0x1c;
/// `ldr x9, [sp]`.
const LOAD_X9_SP: u32 = 0xf940_03e9;

/// Native code makes each access itself. The first one to a page only calls the CPU for
/// the translation.
const ALL_NATIVE: (u64, u64) = (0, 0);

/// How many instructions the CPU executed for native code, in a helper and in
/// the interpreter.
fn count(cpu: &AArch64Cpu) -> (u64, u64) {
    let stats = cpu.jit.stats.as_ref().unwrap();
    (stats.helped_instructions, stats.fallback_instructions)
}

#[test]
fn unprivileged_pairs_have_the_permissions_of_el0() {
    for (word, stores, name) in [
        (0xe97f_0861, false, "ldtp x1, x2, [x3, #-16]"),
        (0xe881_0861, true, "sttp x1, x2, [x3], #16"),
        (0xe9c1_0863, false, "ldtp x3, x2, [x3, #16]!"),
        (0xe8fe_0c61, false, "ldtp x1, x3, [x3], #-32"),
        (0xe982_0463, true, "sttp x3, x1, [x3, #32]!"),
        (0xe844_0861, false, "ldtnp x1, x2, [x3, #64]"),
        (0xe800_7c61, true, "sttnp x1, xzr, [x3]"),
    ] {
        for el in [0, 1] {
            for (page, reads, writes) in [
                (USER_DATA, true, true),
                (USER_READ_ONLY, true, false),
                (KERNEL_DATA, false, false),
            ] {
                let context = format!("{name}, EL{el}, page {page:#x}");
                let mut setup = Setup::at(el);
                setup.features |= ArmFeatures::RCPC3;
                let program = [ADD_X0_1, word, word, LOAD_X9_SP];
                let cpu = compare(&context, setup, &program, |cpu| cpu.set_x(3, page + 0x100));
                // A base register that was loaded is no address.
                let replaces_base = matches!(word, 0xe9c1_0863 | 0xe8fe_0c61);
                let permitted = if stores { writes } else { reads };
                assert_eq!(
                    took_exception(&cpu),
                    !permitted || replaces_base,
                    "{context}"
                );
                if permitted && !replaces_base {
                    assert_eq!(count(&cpu), ALL_NATIVE, "{context}: native");
                } else if !permitted {
                    let class = [EC_DATA_ABORT_LOWER, EC_DATA_ABORT_SAME][usize::from(el)];
                    assert_eq!(exception_class(&cpu), class, "{context}");
                    assert_eq!(cpu.sysregs.el1.elr, CODE + 4, "{context}: ELR");
                    assert_eq!(cpu.get_x(3), page + 0x100, "{context}: base");
                }
            }
        }
    }
}

#[test]
fn a_store_of_its_base_register_stores_the_old_address() {
    for (word, offset, bytes, name) in [
        (0xf800_8c63_u32, 8_i64, 8, "str x3, [x3, #8]!"),
        (0xb81f_cc63, -4, 4, "str w3, [x3, #-4]!"),
        (0x7800_2c63, 2, 2, "strh w3, [x3, #2]!"),
        (0x381f_fc63, -1, 1, "strb w3, [x3, #-1]!"),
        (0xa981_1063, 16, 8, "stp x3, x4, [x3, #16]!"),
        (0x29bf_1063, -8, 4, "stp w3, w4, [x3, #-8]!"),
    ] {
        for page in [USER_DATA, USER_READ_ONLY] {
            let context = format!("{name}, page {page:#x}");
            let base = page + 0x124;
            let program = [ADD_X0_1, word, word, LOAD_X9_SP];
            let cpu = compare(&context, Setup::at(1), &program, |cpu| cpu.set_x(3, base));
            if page == USER_READ_ONLY {
                assert_eq!(exception_class(&cpu), EC_DATA_ABORT_SAME, "{context}");
                assert_eq!(cpu.get_x(3), base, "{context}: base");
                continue;
            }
            // The second store.
            let base = base.wrapping_add_signed(offset);
            let address = base.wrapping_add_signed(offset);
            let mut stored = [0; 8];
            let memory = &cpu.memory;
            memory
                .read(PHYSICAL + address, &mut stored[..bytes])
                .unwrap();
            assert_eq!(stored[..bytes], base.to_le_bytes()[..bytes], "{context}");
            assert_eq!(cpu.get_x(3), address, "{context}: base");
            assert_eq!(count(&cpu), ALL_NATIVE, "{context}: native");
        }
    }
}

/// Signs X3 with DA or DB, loads from it in a loop, and compares with the
/// interpreter. `damage` changes the signature. Returns the CPU at the end.
fn authenticated_loads(
    context: &str,
    word: u32,
    setup: Setup,
    page: u64,
    damage: u64,
    profile: PauthProfile,
) -> AArch64Cpu {
    let program = [
        0xaa03_03ea_u32,                      // mov x10, x3
        0xaa0a_03e3,                          // loop: mov x3, x10
        0xdac1_2be3 | (word >> 23 & 1) << 10, // pacdza x3 or pacdzb x3
        0xca0b_0063,                          // eor x3, x3, x11
        word,
        0xca41_1d8c, // eor x12, x12, x1, lsr #7
        0xf100_0484, // subs x4, x4, #1
        0x54ff_ff41, // b.ne loop
    ];
    compare(context, setup, &program, |cpu| {
        super::pauth::configure(cpu, profile);
        cpu.set_x(3, page + 0x100);
        cpu.set_x(4, 20);
        cpu.set_x(11, damage);
    })
}

#[test]
fn a_load_authenticates_its_address_once() {
    const LOADS: [(u32, i64, &str); 6] = [
        (0xf820_0461, 0, "ldraa x1, [x3]"),
        (0xf820_1461, 8, "ldraa x1, [x3, #8]"),
        (0xf8ff_ec61, -16, "ldrab x1, [x3, #-16]!"),
        (0xf8a0_2c7f, 16, "ldrab xzr, [x3, #16]!"),
        (0xf820_0463, 0, "ldraa x3, [x3]"),
        (0xf83f_fc61, 4088, "ldraa x1, [x3, #4088]!"),
    ];
    for setup in super::pauth::setups() {
        for (word, offset, name) in LOADS {
            let context = format!("{name}, EL{}", setup.el);
            let profile = PauthProfile::Base;
            let cpu = authenticated_loads(&context, word, setup, USER_DATA, 0, profile);
            // The page after USER_DATA belongs to the kernel.
            let faults = offset == 4088 && setup.el == 0;
            assert_eq!(took_exception(&cpu), faults, "{context}");
            if faults {
                assert_eq!(exception_class(&cpu), EC_DATA_ABORT_LOWER, "{context}");
                assert_eq!(cpu.sysregs.el1.elr, CODE + 16, "{context}: ELR");
                continue;
            }
            // The CPU computes one signature and checks it once.
            assert_eq!(count(&cpu), (2, 0), "{context}: executed by the CPU");
            let writes_back = word & 1 << 11 != 0;
            if writes_back {
                let address = (USER_DATA + 0x100).wrapping_add_signed(offset);
                assert_eq!(cpu.get_x(3), address, "{context}: base");
            }
        }
    }
}

#[test]
fn a_load_with_a_wrong_signature_faults_as_the_profile_says() {
    let setup = super::pauth::setups().pop().unwrap();
    for (profile, class) in [
        (PauthProfile::Base, EC_DATA_ABORT_SAME),
        (PauthProfile::Fpac, EC_DATA_ABORT_SAME),
        (PauthProfile::FpacCombine, EC_PAC_FAIL),
    ] {
        for word in [0xf820_1461, 0xf8ff_ec61] {
            let context = format!("{word:#010x}, {profile:?}");
            let cpu = authenticated_loads(&context, word, setup, USER_DATA, 1 << 54, profile);
            assert!(took_exception(&cpu), "{context}");
            assert_eq!(exception_class(&cpu), class, "{context}");
            assert_eq!(cpu.sysregs.el1.elr, CODE + 16, "{context}: ELR");
        }
    }
}

#[test]
fn a_load_through_sp_checks_its_alignment_after_the_signature() {
    // add x9, sp, #0; pacdza x9; mov sp, x9; ldraa x1, [sp, #16]; add x0, x0, #1
    let program = [0x9100_03e9, 0xdac1_2be9, 0x9100_013f, 0xf820_27e1, ADD_X0_1];
    for misalignment in [0, 8] {
        let context = format!("SP + {misalignment}");
        let setup = super::pauth::setups().pop().unwrap();
        let cpu = compare(&context, setup, &program, |cpu| {
            super::pauth::configure(cpu, PauthProfile::Base);
            cpu.set_current_sp(STACK + 0x800 + misalignment);
        });
        assert_eq!(took_exception(&cpu), misalignment != 0, "{context}");
        if misalignment != 0 {
            assert_eq!(exception_class(&cpu), EC_SP_ALIGNMENT, "{context}");
            assert_eq!(cpu.sysregs.el1.elr, CODE + 12, "{context}: ELR");
        }
    }
}

#[test]
fn a_load_follows_the_byte_order_of_the_exception_level() {
    const SCTLR_EE: u64 = 1 << 25;
    // sctlr_el1 = x5 between two loads from the same address
    let program = [
        0xdac1_2be3, // pacdza x3
        0xf820_1461, // ldraa x1, [x3, #8]
        0xd518_1005, // msr sctlr_el1, x5
        0xf820_1462, // ldraa x2, [x3, #8]
        ADD_X0_1,
    ];
    let mut setup = Setup::at(1);
    setup.features |= ArmFeatures::PACA;
    setup.sctlr |= 1 << 27 | 1 << 13;
    let cpu = compare("byte order", setup, &program, |cpu| {
        super::pauth::configure(cpu, PauthProfile::Base);
        cpu.set_x(3, USER_DATA + 0x100);
        cpu.set_x(5, setup.sctlr | SCTLR_EE);
    });
    assert!(!took_exception(&cpu));
    assert_eq!(cpu.get_x(1), cpu.get_x(2).swap_bytes());
}
