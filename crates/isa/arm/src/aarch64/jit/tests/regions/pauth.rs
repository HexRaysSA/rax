//! Signed pointers in loops, where native code finds the results of earlier
//! rounds.
//!
//! Every program also runs in the interpreter and has to end in the same state.

use super::*;
use rax_state::arm::aarch64::pauth::{PauthAlgorithm, PauthConfig, PauthKey, PauthProfile};

/// Rounds of a loop, counted down in `x3`.
const ROUNDS: u64 = 60;
/// The round in which a program damages a signature.
const DAMAGE: u32 = 20;

const MSR_APIBKEYLO_X10: u32 = 0xd518_214a;
const AND_X10_X3_1: u32 = 0x9240_006a;
const SUBS_X3_1: u32 = 0xf100_0463;
const EOR_X0_X9: u32 = 0xcac0_1d20; // eor x0, x9, x0, ror #7
/// `cmp x3, #DAMAGE`
const CMP_X3_DAMAGE: u32 = 0xf100_007f | DAMAGE << 10;
const CSET_X10_EQ: u32 = 0x9a9f_17ea;
const ADD_X9_X10_LSL_54: u32 = 0x8b0a_d929;
const PACIB_X9_X8: u32 = 0xdac1_0509;
const AUTIB_X9_X8: u32 = 0xdac1_1509;
const EC_PAC_FAIL: u64 = 0x1c;

/// Exception levels, with and without BTI and guarded pages.
pub(super) fn setups() -> Vec<Setup> {
    let mut setups = Vec::new();
    for el in [0, 1] {
        for (features, guarded) in [
            (ArmFeatures::empty(), false),
            (ArmFeatures::BTI, false),
            (ArmFeatures::BTI, true),
        ] {
            let mut setup = Setup::at(el);
            setup.features |= ArmFeatures::PACA | ArmFeatures::PACG | features;
            setup.guarded = guarded;
            // The enable bits of the keys IA, IB, DA and DB.
            setup.sctlr |= SCTLR_ENIA | 1 << 30 | 1 << 27 | 1 << 13;
            setups.push(setup);
        }
    }
    setups
}

/// The keys, and no traps to EL2 and EL3.
pub(super) fn configure(cpu: &mut AArch64Cpu, profile: PauthProfile) {
    cpu.configure_pauth(PauthConfig {
        algorithm: PauthAlgorithm::Qarma5,
        profile,
    });
    cpu.sysregs.hcr_el2 |= 3 << 40;
    cpu.sysregs.scr_el3 |= 3 << 16;
    let mut keys = cpu.pauth_keys();
    for (number, key) in [&mut keys.ia, &mut keys.ib, &mut keys.da, &mut keys.db]
        .into_iter()
        .enumerate()
    {
        *key = PauthKey {
            lo: 0x0123_4567_89ab_cdef_u64.rotate_left(number as u32),
            hi: 0xfedc_ba98_7654_3210,
        };
    }
    cpu.set_pauth_keys(keys);
    cpu.set_x(3, ROUNDS);
}

fn helped(cpu: &AArch64Cpu) -> u64 {
    cpu.jit.stats.as_ref().unwrap().helped_instructions
}

#[test]
fn signatures_of_a_loop_are_computed_once_until_the_key_changes() {
    for setup in setups() {
        for change_key in [false, true] {
            // Only EL1 can write the key.
            if change_key && setup.el == 0 {
                continue;
            }
            let program = [
                0x1000_01e9, // adr x9, function
                PACIB_X9_X8,
                0xd73f_0d28, // blrab x9, x8
                0xdac1_2be9, // pacdza x9
                EOR_X0_X9,
                0xdac1_3be9, // autdza x9
                0x9ac8_312b, // pacga x11, x9, x8
                0xcac0_1d60, // eor x0, x11, x0, ror #7
                AND_X10_X3_1,
                if change_key { MSR_APIBKEYLO_X10 } else { NOP },
                0xdac1_47e9, // xpacd x9
                SUBS_X3_1,
                0x54ff_fe81, // b.ne 0
                0x1400_0007, // b end
                NOP,
                0xd503_237f, // function: pacibsp
                0xa9bf_7bfd, // stp x29, x30, [sp, #-16]!
                ADD_X0_1,
                0xa8c1_7bfd, // ldp x29, x30, [sp], #16
                0xd65f_0fff, // retab
            ];
            let context = format!(
                "EL{}, guarded {}, change key {change_key}",
                setup.el, setup.guarded
            );
            let cpu = compare(&context, setup, &program, |cpu| {
                configure(cpu, PauthProfile::Base);
            });
            assert!(!took_exception(&cpu), "{context}: exception");
            assert_eq!(cpu.get_x(3), 0, "{context}: rounds");
            // Eight instructions use a key or remove a signature. Results for the
            // same operands and different keys replace each other.
            let computed = if change_key { ROUNDS * (8 + 1) } else { 8 };
            assert_eq!(helped(&cpu), computed, "{context}: executed by the CPU");
        }
    }
}

#[test]
fn damaged_signatures_fail_after_valid_ones_were_found() {
    const BLRAB: u32 = 0xd73f_0d28;
    for setup in setups() {
        for profile in [
            PauthProfile::Base,
            PauthProfile::Pauth2,
            PauthProfile::Fpac,
            PauthProfile::FpacCombine,
        ] {
            for authenticate in [AUTIB_X9_X8, BLRAB] {
                let program = [
                    0x1000_0169, // adr x9, function
                    PACIB_X9_X8,
                    CMP_X3_DAMAGE,
                    CSET_X10_EQ,
                    ADD_X9_X10_LSL_54,
                    authenticate,
                    EOR_X0_X9,
                    SUBS_X3_1,
                    0x54ff_ff01, // b.ne 0
                    0x1400_0004, // b end
                    NOP,
                    0xd503_245f, // function: bti c
                    RET,
                ];
                let context = format!(
                    "EL{}, guarded {}, {profile:?}, {authenticate:#x}",
                    setup.el, setup.guarded
                );
                let cpu = compare(&context, setup, &program, |cpu| configure(cpu, profile));
                let branches = authenticate == BLRAB;
                let checked = match profile {
                    PauthProfile::Base | PauthProfile::Pauth2 => false,
                    PauthProfile::Fpac => !branches,
                    PauthProfile::FpacCombine => true,
                };
                // Without a check, the pointer becomes invalid, which only
                // matters to a branch.
                assert_eq!(took_exception(&cpu), checked || branches, "{context}");
                if checked {
                    assert_eq!(exception_class(&cpu), EC_PAC_FAIL, "{context}");
                    assert_eq!(cpu.sysregs.el1.elr, CODE + 5 * 4, "{context}: ELR");
                }
                let rounds = if took_exception(&cpu) {
                    u64::from(DAMAGE)
                } else {
                    0
                };
                assert_eq!(cpu.get_x(3), rounds, "{context}: rounds");
                assert!(helped(&cpu) <= 4, "{context}: {} helped", helped(&cpu));
            }
        }
    }
}
