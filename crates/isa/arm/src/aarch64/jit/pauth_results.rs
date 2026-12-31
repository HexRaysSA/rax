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
use rax_smir::ir::flags::FlagUpdate;
use rax_smir::ir::ops::{ArmRuntimeOp, OpKind};
use rax_smir::ir::types::{
    Address, ArchReg, ArmReg, DispSize, MemWidth, OpWidth, SignExtend, SrcOperand, VReg,
};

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

    /// The environment with `number`. Native code changes between those of two
    /// exception levels, so it need not be the first one.
    fn environment(&self, number: u64) -> Option<&PauthEnvironment> {
        let mut known = self.environments.iter();
        let (environment, _) = known.find(|(_, known)| *known == number)?;
        Some(environment)
    }

    /// The result of the instruction `word` at `pc` in the environment with `number`
    /// for the general-purpose registers and SP in `registers`. It is recorded
    /// afterwards. Returns `None` for an exception.
    fn value(
        &mut self,
        lookup: A64PauthLookup,
        word: u32,
        registers: (&[u64; 31], u64),
        pc: u64,
        number: u64,
    ) -> Option<u64> {
        let (x, sp) = registers;
        let operand = |operand| match operand {
            PauthModifier::Zero => 0,
            PauthModifier::Register(number) => x.get(usize::from(number)).copied().unwrap_or(0),
            PauthModifier::Sp => sp,
        };
        let operands = (operand(lookup.pointer), operand(lookup.modifier));
        if let Some(value) = self.table.find(lookup, number, operands) {
            return Some(value);
        }
        let environment = self.environment(number)?;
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
            // Loads with other offsets find the same address.
            PauthEffect::Load { address, .. } => match instruction {
                PauthInstruction::Load { offset, .. } => {
                    address.wrapping_sub(i64::from(offset) as u64)
                }
                _ => return None,
            },
            _ => return None,
        };
        self.table.record(lookup, number, operands, value);
        Some(value)
    }
}

/// The operations of the instruction `raw` if it is `LDRAA` or `LDRAB`: it
/// authenticates the address, loads from there and writes the base register.
/// `temporary` names a new virtual register.
pub(super) fn authenticated_load(
    raw: u32,
    mut temporary: impl FnMut() -> VReg,
) -> Option<Vec<OpKind>> {
    let Some(PauthInstruction::Load {
        dst,
        base,
        offset,
        writeback,
        ..
    }) = PauthInstruction::decode(raw)
    else {
        return None;
    };
    let arch = |register| VReg::Arch(ArchReg::Arm(register));
    let address = temporary();
    let destination = match dst {
        31 => temporary(),
        number => arch(ArmReg::X(number)),
    };
    let offset = i64::from(offset);
    let mut kinds = vec![
        OpKind::ArmRuntime(ArmRuntimeOp::Execute {
            raw,
            target: Some(address),
        }),
        OpKind::Load {
            dst: destination,
            addr: Address::BaseOffset {
                base: address,
                offset,
                disp_size: DispSize::Auto,
            },
            width: MemWidth::B8,
            sign: SignExtend::Zero,
        },
    ];
    if writeback {
        kinds.push(OpKind::Add {
            dst: match base {
                31 => arch(ArmReg::Sp),
                number => arch(ArmReg::X(number)),
            },
            src1: address,
            src2: SrcOperand::Imm(offset),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        });
    }
    Some(kinds)
}

/// Whether native code only wants the address of the load `word` from the CPU.
pub(super) fn is_authenticated_load(word: u32) -> bool {
    A64PauthLookup::of(word)
        .is_some_and(|lookup| lookup.destination == A64PauthDestination::Address)
}

/// Whether `word` is an `MSR` that writes a register. Only these can change the
/// environment of an exception level, or which address space it uses.
pub(super) fn writes_system_register(word: u32) -> bool {
    word & 0xfff0_0000 == 0xd510_0000
}

impl AArch64Cpu {
    /// Let native code use the results for the current environment.
    pub(super) fn jit_select_pauth_results(&mut self, registers: &mut Aarch64GuestRegs) {
        let Some(number) = self.jit_pauth_environment() else {
            registers.pauth_results_ptr = 0;
            return;
        };
        let results = self.jit.pauth_results.get_or_insert_default();
        registers.pauth_environment = number;
        registers.pauth_results_ptr = results.table.address();
    }

    /// The number of the current environment, or `None` if the CPU has no
    /// authentication codes.
    pub(super) fn jit_pauth_environment(&mut self) -> Option<u64> {
        if !self.config.features.contains(ArmFeatures::PACA) {
            return None;
        }
        let environment = self.pauth_environment();
        let results = self.jit.pauth_results.get_or_insert_default();
        Some(results.select(environment))
    }

    /// Execute the instruction `word` at `guest_pc` with the registers of native
    /// code, if its result can be recorded. Returns `false` with nothing changed
    /// for other instructions and for an exception. For a load, native code takes
    /// the address from the PC in `registers` and does the rest.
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
        // Unlike other loads, these follow the byte order of SCTLR.
        if lookup.destination == A64PauthDestination::Address && self.pauth_load_swaps_bytes() {
            return false;
        }
        let number = registers.pauth_environment;
        debug_assert!(self.pauth_environment_is_current(number));
        let Some(value) = self.jit.pauth_results.as_mut().and_then(|results| {
            let operands = (&registers.x, registers.sp);
            results.value(lookup, word, operands, guest_pc, number)
        }) else {
            return false;
        };
        match lookup.destination {
            A64PauthDestination::Register(31) => {}
            A64PauthDestination::Register(number) => registers.x[usize::from(number)] = value,
            A64PauthDestination::Branch { link } => {
                if link {
                    registers.x[30] = guest_pc.wrapping_add(4);
                }
                registers.pc = value;
            }
            A64PauthDestination::Address => registers.pc = value,
        }
        self.jit_count(|stats| stats.count_helped(word));
        true
    }

    /// Whether the CPU is in the environment with `number`, if that is known.
    fn pauth_environment_is_current(&self, number: u64) -> bool {
        let results = self.jit.pauth_results.as_ref();
        let selected = results.and_then(|results| results.environment(number));
        selected.is_none_or(|environment| *environment == self.pauth_environment())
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
        assert!(writes_system_register(0xd518_2100)); // msr apiakeylo_el1, x0
        assert!(writes_system_register(0xd518_1000)); // msr sctlr_el1, x0
        assert!(!writes_system_register(0xd538_2100)); // mrs x0, apiakeylo_el1
        assert!(!writes_system_register(0xd508_871f)); // tlbi vmalle1
    }
}
