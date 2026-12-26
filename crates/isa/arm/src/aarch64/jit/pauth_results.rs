//! Results of pointer authentication that native code finds without the CPU.
//!
//! A result depends on the operands, the keys and some controls. The controls,
//! the keys and the exception level form an environment with a number, which is
//! part of every recorded result. A kernel that changes a key at each entry and
//! exit thus finds the results of both keys again.

use super::*;
use rax_model_arm::aarch64::pauth_execution::{PauthEffect, PauthEnvironment, PauthInputs};
use rax_model_arm::aarch64::pauth_instruction::{PauthInstruction, PauthModifier};
use rax_smir::abi::aarch64::Aarch64GuestRegs;
use rax_smir::abi::aarch64::pauth_results::{A64PauthDestination, A64PauthLookup, A64PauthResults};

/// Number of environments that keep their results.
const ENVIRONMENTS: usize = 8;
/// Distance between the numbers of two environments, whose low byte is zero.
const NUMBER_STEP: u64 = 0x100;

/// The recorded results of a CPU.
#[derive(Default)]
pub(crate) struct PauthResults {
    table: A64PauthResults,
    /// Environments and their numbers, the current one first.
    environments: Vec<(PauthEnvironment, u64)>,
    last_number: u64,
}

impl PauthResults {
    /// Make `environment` the current one and return its number.
    fn select(&mut self, environment: PauthEnvironment) -> u64 {
        let known = self
            .environments
            .iter()
            .position(|(known, _)| *known == environment);
        if let Some(index) = known {
            self.environments[..=index].rotate_right(1);
        } else {
            // A number is never used again, so results of the environment that
            // is forgotten here do not apply to another one.
            self.environments.truncate(ENVIRONMENTS - 1);
            self.last_number += NUMBER_STEP;
            self.environments.insert(0, (environment, self.last_number));
        }
        self.environments[0].1
    }

    /// The result of the instruction `word` at `pc` in the current environment
    /// for the general-purpose registers and SP in `registers`. It is recorded
    /// afterwards. Returns `None` for an exception.
    fn value(
        &mut self,
        lookup: A64PauthLookup,
        word: u32,
        registers: (&[u64; 31], u64),
        pc: u64,
    ) -> Option<u64> {
        let (x, sp) = registers;
        let (environment, number) = self.environments.first()?;
        let register = |number: u8| x.get(usize::from(number)).copied().unwrap_or(0);
        let modifier = match lookup.modifier {
            PauthModifier::Zero => 0,
            PauthModifier::Register(number) => register(number),
            PauthModifier::Sp => sp,
        };
        let operands = (register(lookup.pointer), modifier);
        if let Some(value) = self.table.find(lookup, *number, operands) {
            return Some(value);
        }
        let inputs = PauthInputs {
            x,
            sp,
            pc,
            // Used by exception returns and for the type of a branch.
            elr: 0,
            guarded: false,
        };
        let instruction = PauthInstruction::decode(word)?;
        let value = match environment.plan(instruction, inputs).ok()? {
            PauthEffect::Register { value, .. } => value,
            PauthEffect::Branch { target, .. } => target,
            _ => return None,
        };
        self.table.record(lookup, *number, operands, value);
        Some(value)
    }
}

/// Whether `word` is an `MSR` that can change the environment.
pub(super) fn may_change_pauth_environment(word: u32) -> bool {
    word & 0xfff0_0000 == 0xd510_0000
}

impl AArch64Cpu {
    /// Let native code use the results for the current environment.
    pub(super) fn jit_select_pauth_results(&mut self, registers: &mut Aarch64GuestRegs) {
        if !self.config.features.contains(ArmFeatures::PACA) {
            registers.pauth_results_ptr = 0;
            return;
        }
        let environment = self.pauth_environment();
        let results = self.jit.pauth_results.get_or_insert_default();
        registers.pauth_environment = results.select(environment);
        registers.pauth_results_ptr = results.table.address();
    }

    /// Execute the instruction `word` at `guest_pc` with the registers of native
    /// code, if its result can be recorded. Returns `false` with nothing changed
    /// for other instructions and for an exception.
    ///
    /// Nothing else in the CPU changes, so it does not need the registers. That
    /// matters to programs that sign many different pointers. Native code records
    /// the type of a branch itself.
    pub(super) fn execute_recorded_pauth(
        &mut self,
        registers: &mut Aarch64GuestRegs,
        word: u32,
        guest_pc: u64,
    ) -> bool {
        let Some(lookup) = A64PauthLookup::of(word) else {
            return false;
        };
        debug_assert!(self.selected_pauth_environment_is_current());
        let Some(value) = self.jit.pauth_results.as_mut().and_then(|results| {
            results.value(lookup, word, (&registers.x, registers.sp), guest_pc)
        }) else {
            return false;
        };
        match lookup.destination {
            A64PauthDestination::Register(number) => registers.x[usize::from(number)] = value,
            A64PauthDestination::Branch { link } => {
                if link {
                    registers.x[30] = guest_pc.wrapping_add(4);
                }
                registers.pc = value;
            }
        }
        self.jit_count(|stats| stats.count_helped(word));
        true
    }

    fn selected_pauth_environment_is_current(&self) -> bool {
        let results = self.jit.pauth_results.as_ref();
        let selected = results.and_then(|results| results.environments.first());
        selected.is_none_or(|(environment, _)| *environment == self.pauth_environment())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn environments_keep_their_numbers_until_too_many_others_are_used() {
        let cpu = AArch64Cpu::new(
            crate::aarch64::AArch64Config::v8_2(),
            Box::new(rax_model_arm::common::memory::FlatMemory::new(0, 0x1000)),
        );
        let environment = |key: u64| {
            let mut environment = cpu.pauth_environment();
            environment.keys.ia.lo = key;
            environment
        };
        let mut results = PauthResults::default();
        let first = results.select(environment(1));
        let second = results.select(environment(2));
        assert_eq!((first, second), (0x100, 0x200));
        assert_eq!(results.select(environment(1)), first);
        assert_eq!(results.select(environment(2)), second);
        for key in 3..3 + ENVIRONMENTS as u64 - 1 {
            results.select(environment(key));
        }
        assert_eq!(results.environments.len(), ENVIRONMENTS);
        assert_eq!(results.select(environment(2)), second);
        // Its results may still be in the table.
        assert!(results.select(environment(1)) > second);
    }

    #[test]
    fn only_register_writes_change_the_environment() {
        assert!(may_change_pauth_environment(0xd518_2100)); // msr apiakeylo_el1, x0
        assert!(may_change_pauth_environment(0xd518_1000)); // msr sctlr_el1, x0
        assert!(!may_change_pauth_environment(0xd538_2100)); // mrs x0, apiakeylo_el1
        assert!(!may_change_pauth_environment(0xd508_871f)); // tlbi vmalle1
    }
}
