//! The table in which native code looks up results of pointer authentication.
//!
//! A program computes most signatures many times: a function signs its return
//! address when it starts and authenticates it when it returns, with the same
//! stack pointer in every iteration of a loop. The CPU computes the first result
//! and records it.

use rax_model_arm::aarch64::pauth::PauthKeyKind;
use rax_model_arm::aarch64::pauth_instruction::{PauthInstruction, PauthModifier};

/// Number of index bits of the table.
pub const A64_PAUTH_RESULT_BITS: u32 = 10;
const SIZE: usize = 1 << A64_PAUTH_RESULT_BITS;

/// One result, which applies if the first three fields are equal to those of the
/// lookup.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct A64PauthResult {
    /// The value to sign, to authenticate or to strip.
    pub pointer: u64,
    pub modifier: u64,
    /// [`A64PauthLookup::operation`] in the low byte. The bits above it number
    /// the keys, controls and features, see `Aarch64GuestRegs::pauth_environment`.
    /// No operation has the number 0, so an empty entry never applies.
    pub operation: u64,
    pub value: u64,
}

impl A64PauthResult {
    pub const MODIFIER_OFFSET: i32 = 8;
    pub const OPERATION_OFFSET: i32 = 16;
    pub const VALUE_OFFSET: i32 = 24;
}

/// Where an instruction puts its result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum A64PauthDestination {
    /// A general-purpose register, where 31 is XZR, which discards the result.
    Register(u8),
    /// The PC. With `link`, X30 receives the address of the next instruction.
    Branch { link: bool },
    /// The address of a load, before its offset is added.
    Address,
}

/// How to find the result of an instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct A64PauthLookup {
    /// A number for the computation and its key, from 1 to 255.
    pub operation: u8,
    /// Where the pointer comes from. A register 31 is XZR.
    pub pointer: PauthModifier,
    /// Where the modifier comes from. A register 31 is XZR.
    pub modifier: PauthModifier,
    pub destination: A64PauthDestination,
}

impl A64PauthLookup {
    /// The lookup for the instruction `raw`. There is none for instructions that
    /// change the exception level. The lookup for a load only finds its address.
    pub fn of(raw: u32) -> Option<Self> {
        const SIGN: u8 = 1;
        const AUTHENTICATE: u8 = 5;
        const BRANCH: u8 = 9;
        const STRIP: u8 = 11;
        const GENERIC: u8 = 13;
        // Loads and branches can fault where other instructions return a pointer
        // that is not valid, so they have results of their own.
        const LOAD: u8 = 14;

        let key_number = |key| match key {
            PauthKeyKind::Ia => Some(0),
            PauthKeyKind::Ib => Some(1),
            PauthKeyKind::Da => Some(2),
            PauthKeyKind::Db => Some(3),
            PauthKeyKind::Ga => None,
        };
        let (operation, pointer, modifier, destination) = match PauthInstruction::decode(raw)? {
            PauthInstruction::Sign {
                dst, modifier, key, ..
            } => (SIGN + key_number(key)?, dst, modifier, dst),
            PauthInstruction::Authenticate {
                dst, modifier, key, ..
            } => (AUTHENTICATE + key_number(key)?, dst, modifier, dst),
            PauthInstruction::Strip { dst, data, .. } => {
                (STRIP + u8::from(data), dst, PauthModifier::Zero, dst)
            }
            PauthInstruction::Generic {
                dst,
                data,
                modifier,
            } => (GENERIC, data, modifier, dst),
            PauthInstruction::Branch {
                target,
                modifier,
                key_b,
                link,
            } => {
                return Some(Self {
                    operation: BRANCH + u8::from(key_b),
                    pointer: PauthModifier::Register(target),
                    modifier,
                    destination: A64PauthDestination::Branch { link },
                });
            }
            PauthInstruction::Return { key_b } => {
                return Some(Self {
                    operation: BRANCH + u8::from(key_b),
                    pointer: PauthModifier::Register(30),
                    modifier: PauthModifier::Sp,
                    destination: A64PauthDestination::Branch { link: false },
                });
            }
            PauthInstruction::Load { base, key_b, .. } => {
                return Some(Self {
                    operation: LOAD + u8::from(key_b),
                    pointer: match base {
                        31 => PauthModifier::Sp,
                        number => PauthModifier::Register(number),
                    },
                    modifier: PauthModifier::Zero,
                    destination: A64PauthDestination::Address,
                });
            }
            PauthInstruction::ExceptionReturn { .. } => return None,
        };
        Some(Self {
            operation,
            pointer: PauthModifier::Register(pointer),
            modifier,
            destination: A64PauthDestination::Register(destination),
        })
    }

    /// The number that the operation contributes to [`A64PauthResults::slot`].
    pub fn slot_bits(self) -> u32 {
        u32::from(self.operation).wrapping_mul(0x35) & (SIZE as u32 - 1)
    }
}

/// A direct-mapped table of results.
pub struct A64PauthResults(Box<[A64PauthResult]>);

impl Default for A64PauthResults {
    fn default() -> Self {
        Self(vec![A64PauthResult::default(); SIZE].into_boxed_slice())
    }
}

impl A64PauthResults {
    /// `Aarch64GuestRegs::pauth_results_ptr` for this table.
    pub fn address(&self) -> u64 {
        self.0.as_ptr() as u64
    }

    /// The entry for a pointer and a modifier. Instructions and stack pointers
    /// are aligned, so their lowest bits do not select an entry.
    pub fn slot(lookup: A64PauthLookup, pointer: u64, modifier: u64) -> usize {
        let mixed = (pointer as u32 >> 2) ^ (modifier as u32 >> 3) ^ lookup.slot_bits();
        mixed as usize & (SIZE - 1)
    }

    /// The result recorded with the same arguments.
    pub fn find(
        &self,
        lookup: A64PauthLookup,
        environment: u64,
        (pointer, modifier): (u64, u64),
    ) -> Option<u64> {
        let entry = &self.0[Self::slot(lookup, pointer, modifier)];
        let operation = environment | u64::from(lookup.operation);
        ((entry.pointer, entry.modifier, entry.operation) == (pointer, modifier, operation))
            .then_some(entry.value)
    }

    /// Keep `value` as the result for the environment number `environment`,
    /// which has zeros in the low byte.
    pub fn record(
        &mut self,
        lookup: A64PauthLookup,
        environment: u64,
        (pointer, modifier): (u64, u64),
        value: u64,
    ) {
        debug_assert_eq!(environment & 0xff, 0);
        self.0[Self::slot(lookup, pointer, modifier)] = A64PauthResult {
            pointer,
            modifier,
            operation: environment | u64::from(lookup.operation),
            value,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fields_have_the_offsets_that_native_code_uses() {
        use std::mem::offset_of;
        for (offset, expected) in [
            (offset_of!(A64PauthResult, pointer), 0),
            (
                offset_of!(A64PauthResult, modifier),
                A64PauthResult::MODIFIER_OFFSET,
            ),
            (
                offset_of!(A64PauthResult, operation),
                A64PauthResult::OPERATION_OFFSET,
            ),
            (
                offset_of!(A64PauthResult, value),
                A64PauthResult::VALUE_OFFSET,
            ),
            (size_of::<A64PauthResult>(), 32),
        ] {
            assert_eq!(offset, expected as usize);
        }
    }

    #[test]
    fn a_result_is_found_with_the_arguments_that_it_was_recorded_with() {
        let mut results = A64PauthResults::default();
        let sign = A64PauthLookup::of(0xdac1_0020).unwrap(); // pacia x0, x1
        let authenticate = A64PauthLookup::of(0xdac1_1020).unwrap(); // autia x0, x1
        assert_eq!(results.find(sign, 0, (0, 0)), None);
        results.record(sign, 0x100, (0x1000, 0x20), 7);
        assert_eq!(results.find(sign, 0x100, (0x1000, 0x20)), Some(7));
        for (lookup, environment, operands) in [
            (authenticate, 0x100, (0x1000, 0x20)),
            (sign, 0x200, (0x1000, 0x20)),
            (sign, 0x100, (0x1000 | 1 << 40, 0x20)),
            (sign, 0x100, (0x1000, 0x21)),
        ] {
            assert_eq!(results.find(lookup, environment, operands), None);
        }
    }

    #[test]
    fn computations_have_different_numbers() {
        const ZERO: PauthModifier = PauthModifier::Zero;
        const SP: PauthModifier = PauthModifier::Sp;
        let x = PauthModifier::Register;
        let register = A64PauthDestination::Register;
        let branch = |link| A64PauthDestination::Branch { link };
        let expected = [
            (0xdac1_0020, 1, 0, x(1), register(0)),     // pacia x0, x1
            (0xdac1_27e0, 2, 0, ZERO, register(0)),     // pacizb x0
            (0xdac1_0be0, 3, 0, SP, register(0)),       // pacda x0, sp
            (0xdac1_0c62, 4, 2, x(3), register(2)),     // pacdb x2, x3
            (0xdac1_1020, 5, 0, x(1), register(0)),     // autia x0, x1
            (0xdac1_1420, 6, 0, x(1), register(0)),     // autib x0, x1
            (0xdac1_1820, 7, 0, x(1), register(0)),     // autda x0, x1
            (0xdac1_3fe5, 8, 5, ZERO, register(5)),     // autdzb x5
            (0xd71f_0a11, 9, 16, x(17), branch(false)), // braa x16, x17
            (0xd65f_0fff, 10, 30, SP, branch(false)),   // retab
            (0xd63f_0a7f, 9, 19, ZERO, branch(true)),   // blraaz x19
            (0xdac1_43e7, 11, 7, ZERO, register(7)),    // xpaci x7
            (0xdac1_47f1, 12, 17, ZERO, register(17)),  // xpacd x17
            (0x9ac3_3041, 13, 2, x(3), register(1)),    // pacga x1, x2, x3
            (0xd503_237f, 2, 30, SP, register(30)),     // pacibsp
            (0xd503_23ff, 6, 30, SP, register(30)),     // autibsp
            (0xd503_211f, 1, 17, x(16), register(17)),  // pacia1716
            (0xdac1_003f, 1, 31, x(1), register(31)),   // pacia xzr, x1
            (0x9ac3_305f, 13, 2, x(3), register(31)),   // pacga xzr, x2, x3
        ];
        for (raw, operation, pointer, modifier, destination) in expected {
            let lookup = A64PauthLookup {
                operation,
                pointer: x(pointer),
                modifier,
                destination,
            };
            assert_eq!(A64PauthLookup::of(raw), Some(lookup), "{raw:#010x}");
        }
        for (raw, operation, pointer) in [
            (0xf820_0420, 14, x(1)), // ldraa x0, [x1]
            (0xf8bf_8fe2, 15, SP),   // ldrab x2, [sp, #-64]!
        ] {
            let lookup = A64PauthLookup {
                operation,
                pointer,
                modifier: ZERO,
                destination: A64PauthDestination::Address,
            };
            assert_eq!(A64PauthLookup::of(raw), Some(lookup), "{raw:#010x}");
        }
        for raw in [
            0xd69f_0bff, // eretaa
            0xd65f_03c0, // ret
            0xd503_201f, // nop
        ] {
            assert_eq!(A64PauthLookup::of(raw), None, "{raw:#010x}");
        }
    }
}
