//! Condition flags that the code computes where it needs them.
//!
//! A host that keeps the condition flags of the guest in memory takes an instruction to
//! store each of them. Most of them have no reader but the exits from the region: the
//! next instruction that sets flags replaces them. So the code can leave a store out and
//! remember the [`Origin`] of the flag instead, which tells how to compute it again from
//! registers that have not changed since. Only an exit then does so, out of line, or a
//! conditional instruction for which the host has other flags.
//!
//! The [`FlagPlan`](super::flag_plan::FlagPlan) has the [`FlagSources`] at each point of
//! the code.

use super::effects::Registers;
use super::op::{AluKind, Dest, Op, Operand2, ShiftKind, Value, flags};

/// How to compute condition flags again after the instruction that has set them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Origin {
    /// The flag is known.
    Constant(bool),
    /// All flags of `first - second`.
    Difference { first: u8, second: Value },
    /// N and Z of `first & second`.
    Test { first: u8, second: Value },
    /// C and V of a subtraction of `amount`, which is not zero, that has left its
    /// result in the register that it has changed.
    Subtracted { result: u8, amount: u32 },
    /// C is a bit of a register.
    Bit { register: u8, bit: u8 },
}

impl Origin {
    /// How to compute `flag` again, which `op` always writes.
    pub fn of(op: &Op, flag: u8) -> Option<Self> {
        let is_sign_or_zero = flag & (flags::N | flags::Z) != 0;
        match *op {
            Op::Alu {
                kind,
                dest,
                rn,
                operand2,
                flags: true,
            } => {
                let result = match dest {
                    Dest::Reg(rd) => Some(rd),
                    Dest::None => None,
                    Dest::Pc(_) => return None,
                };
                let special = if kind.is_logical() {
                    Self::of_logical(kind, result, rn, operand2, flag)
                } else {
                    Self::of_sum(kind, result, rn, operand2, flag)
                };
                let of_result = result.filter(|_| is_sign_or_zero).map(Self::of_result);
                special.or(of_result)
            }
            Op::Multiply { rd, .. } if is_sign_or_zero => Some(Self::of_result(rd)),
            _ => None,
        }
    }

    /// N and Z of the value of a register.
    fn of_result(register: u8) -> Self {
        Origin::Difference {
            first: register,
            second: Value::Const(0),
        }
    }

    fn of_logical(
        kind: AluKind,
        result: Option<u8>,
        rn: Value,
        operand2: Operand2,
        flag: u8,
    ) -> Option<Self> {
        if flag == flags::C {
            return match operand2 {
                Operand2::Const { carry, .. } => carry.map(Origin::Constant),
                Operand2::Shift { rm, kind, amount } if result != Some(rm) => {
                    let bit = match kind {
                        ShiftKind::Lsl => 32 - amount,
                        ShiftKind::Lsr | ShiftKind::Asr | ShiftKind::Ror => amount - 1,
                    };
                    Some(Origin::Bit { register: rm, bit })
                }
                _ => None,
            };
        }
        if flag == flags::V {
            return None;
        }
        let of_constant = |value: u32| {
            Origin::Constant(if flag == flags::N {
                value >> 31 != 0
            } else {
                value == 0
            })
        };
        match (kind, result, rn, operand2) {
            (AluKind::Mov, _, _, Operand2::Const { value, .. }) => Some(of_constant(value)),
            (AluKind::Mvn, _, _, Operand2::Const { value, .. }) => Some(of_constant(!value)),
            (AluKind::And, None, Value::Reg(first), _) => {
                let second = plain_value(operand2)?;
                Some(Origin::Test { first, second })
            }
            _ => None,
        }
    }

    fn of_sum(
        kind: AluKind,
        result: Option<u8>,
        rn: Value,
        operand2: Operand2,
        flag: u8,
    ) -> Option<Self> {
        const LOWEST: u32 = 1 << 31;
        let Value::Reg(first) = rn else {
            return None;
        };
        let second = match (kind, plain_value(operand2)?) {
            (AluKind::Sub, second) => second,
            // A sum has the carry and the overflow of the difference to the negative
            // value, except for these two.
            (AluKind::Add, Value::Const(value)) if value != 0 && value != LOWEST => {
                Value::Const(value.wrapping_neg())
            }
            _ => return None,
        };
        let has_changed = result.is_some_and(|rd| rd == first || second == Value::Reg(rd));
        match (flag, second) {
            (flags::C, Value::Const(0)) => Some(Origin::Constant(true)),
            (flags::V, Value::Const(0)) => Some(Origin::Constant(false)),
            _ if !has_changed => Some(Origin::Difference { first, second }),
            (flags::C | flags::V, Value::Const(amount)) => Some(Origin::Subtracted {
                result: first,
                amount,
            }),
            _ => None,
        }
    }

    /// Whether the comparison of this origin gives a flag that has the origin `other`.
    fn gives(&self, flag: u8, other: &Origin) -> bool {
        let is_against_zero = matches!(
            self,
            Origin::Difference {
                second: Value::Const(0),
                ..
            }
        );
        // Nothing is borrowed, and nothing overflows.
        let known = match flag {
            flags::C => Some(Origin::Constant(true)),
            flags::V => Some(Origin::Constant(false)),
            _ => None,
        };
        self == other || is_against_zero && known.as_ref() == Some(other)
    }

    /// The registers from which the flags follow.
    pub fn registers(&self) -> Registers {
        let of_value = |value: Value| match value {
            Value::Reg(register) => 1 << register,
            Value::Const(_) => 0,
        };
        match *self {
            Origin::Constant(_) => 0,
            Origin::Difference { first, second } | Origin::Test { first, second } => {
                1 << first | of_value(second)
            }
            Origin::Subtracted { result, .. } => 1 << result,
            Origin::Bit { register, .. } => 1 << register,
        }
    }
}

/// The value of an operand without a shift.
pub(super) fn plain_value(operand2: Operand2) -> Option<Value> {
    match operand2 {
        Operand2::Const { value, .. } => Some(Value::Const(value)),
        Operand2::Reg(register) => Some(Value::Reg(register)),
        _ => None,
    }
}

/// Each of `flags` alone.
pub(super) fn single_flags(flags: u8) -> impl Iterator<Item = u8> {
    [flags::N, flags::Z, flags::C, flags::V]
        .into_iter()
        .filter(move |flag| flags & flag != 0)
}

/// Where the code finds the condition flags: the origins of those that are missing in
/// memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct FlagSources([Option<Origin>; 4]);

impl FlagSources {
    fn place(flag: u8) -> usize {
        debug_assert!(flag.is_power_of_two() && flag & flags::ALL != 0);
        flag.trailing_zeros() as usize
    }

    pub fn get(&self, flag: u8) -> Option<Origin> {
        self.0[Self::place(flag)]
    }

    /// Gives a flag its source, which is the memory for `None`.
    pub fn set(&mut self, flag: u8, origin: Option<Origin>) {
        self.0[Self::place(flag)] = origin;
    }

    pub fn is_empty(&self) -> bool {
        self.missing() == 0
    }

    /// The flags that are missing in memory.
    pub fn missing(&self) -> u8 {
        single_flags(flags::ALL)
            .filter(|&flag| self.get(flag).is_some())
            .fold(0, |set, flag| set | flag)
    }

    /// The sources of `flags`. The others are in memory.
    pub fn only(mut self, flags: u8) -> Self {
        for flag in single_flags(flags::ALL & !flags) {
            self.set(flag, None);
        }
        self
    }

    /// The one comparison that gives all of `flags`, if there is one.
    pub fn comparison(&self, flags: u8) -> Option<Origin> {
        let compares =
            |origin: &Origin| matches!(origin, Origin::Difference { .. } | Origin::Test { .. });
        let origin = single_flags(flags).find_map(|flag| self.get(flag).filter(compares))?;
        let gives = |flag| {
            self.get(flag)
                .is_some_and(|other| origin.gives(flag, &other))
        };
        single_flags(flags).all(gives).then_some(origin)
    }

    /// The sources that both have.
    pub fn common(&self, other: &Self) -> Self {
        self.only(flags::ALL & !self.missing_in(other))
    }

    /// The flags that are missing in memory, but that `other` has elsewhere.
    pub fn missing_in(&self, other: &Self) -> u8 {
        single_flags(self.missing())
            .filter(|&flag| self.get(flag) != other.get(flag))
            .fold(0, |set, flag| set | flag)
    }

    /// The origins of `flags`, each with all flags that have it.
    pub fn groups(&self, flags: u8) -> Vec<(u8, Origin)> {
        let mut groups: Vec<(u8, Origin)> = Vec::new();
        for flag in single_flags(flags) {
            let Some(origin) = self.get(flag) else {
                continue;
            };
            match groups.iter_mut().find(|(_, known)| *known == origin) {
                Some((flags, _)) => *flags |= flag,
                None => groups.push((flag, origin)),
            }
        }
        groups
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::cross::arm::aarch32::region::decode;
    use crate::lower::cross::arm::aarch32::region::op::ItState;
    use crate::lower::cross::arm::aarch32::region::tests::{a32_block, config};
    use rax_model_arm::aarch32::profile::Aarch32CoreProfile;
    use rax_model_arm::decoder::Decoder;

    fn a32(word: u32) -> Op {
        let config = config(Aarch32CoreProfile::cortex_a32_v8a32());
        a32_block(&config, 0x8000, &[word]).insns[0].op.clone()
    }

    fn origins(op: &Op) -> [Option<Origin>; 4] {
        [flags::N, flags::Z, flags::C, flags::V].map(|flag| Origin::of(op, flag))
    }

    /// The flags N, Z, C and V that the code of the emitter gets from an origin.
    fn value(origin: Origin, flag: u8, registers: &[u32; 3]) -> bool {
        let of = |value: Value| match value {
            Value::Reg(register) => registers[usize::from(register)],
            Value::Const(value) => value,
        };
        let sign_or_zero = |value: u32| match flag {
            flags::N => value >> 31 != 0,
            flags::Z => value == 0,
            _ => panic!("{origin:?} has no flag {flag}"),
        };
        match origin {
            Origin::Constant(value) => value,
            Origin::Difference { first, second } => {
                let (a, b) = (registers[usize::from(first)], of(second));
                match flag {
                    flags::C => a >= b,
                    flags::V => (a as i32).checked_sub(b as i32).is_none(),
                    _ => sign_or_zero(a.wrapping_sub(b)),
                }
            }
            Origin::Test { first, second } => {
                sign_or_zero(registers[usize::from(first)] & of(second))
            }
            Origin::Subtracted { result, amount } => {
                let before = registers[usize::from(result)].wrapping_add(amount);
                match flag {
                    flags::C => before >= amount,
                    flags::V => (before as i32).checked_sub(amount as i32).is_none(),
                    _ => panic!("{origin:?} has no flag {flag}"),
                }
            }
            Origin::Bit { register, bit } => {
                assert_eq!(flag, flags::C);
                registers[usize::from(register)] >> bit & 1 != 0
            }
        }
    }

    #[test]
    fn comparisons_can_be_repeated() {
        let difference = |first, second| Some(Origin::Difference { first, second });
        let zero = Value::Const(0);
        let known = |value| Some(Origin::Constant(value));
        // cmp r1, r2
        assert_eq!(
            origins(&a32(0xe151_0002)),
            [difference(1, Value::Reg(2)); 4]
        );
        // cmp r1, #0
        let of_zero = [
            difference(1, zero),
            difference(1, zero),
            known(true),
            known(false),
        ];
        assert_eq!(origins(&a32(0xe351_0000)), of_zero);
        // cmn r1, #1
        let sum = difference(1, Value::Const(u32::MAX));
        assert_eq!(origins(&a32(0xe371_0001)), [sum; 4]);
        // cmn r1, #0 and cmn r1, #0x80000000 have other flags than a difference.
        assert_eq!(origins(&a32(0xe371_0000)), [None; 4]);
        assert_eq!(origins(&a32(0xe371_0102)), [None; 4]);
        // cmp r1, r2, lsl #2; teq r1, r2
        assert_eq!(origins(&a32(0xe151_0102)), [None; 4]);
        assert_eq!(origins(&a32(0xe131_0002)), [None; 4]);
        // tst r1, #4
        let test = Some(Origin::Test {
            first: 1,
            second: Value::Const(4),
        });
        assert_eq!(origins(&a32(0xe311_0004)), [test, test, None, None]);
    }

    #[test]
    fn results_replace_operands() {
        let of_result = Some(Origin::of_result(0));
        // subs r0, r1, r2
        let difference = Some(Origin::Difference {
            first: 1,
            second: Value::Reg(2),
        });
        assert_eq!(origins(&a32(0xe051_0002)), [difference; 4]);
        // subs r0, r0, r2; subs r0, r1, r0; adds r0, r1, r2
        for word in [0xe050_0002, 0xe051_0000, 0xe091_0002] {
            assert_eq!(
                origins(&a32(word)),
                [of_result, of_result, None, None],
                "{word:#x}"
            );
        }
        // subs r0, r0, #1; adds r0, r0, #1
        for (word, amount) in [(0xe250_0001, 1), (0xe290_0001, u32::MAX)] {
            let rest = Some(Origin::Subtracted { result: 0, amount });
            assert_eq!(
                origins(&a32(word)),
                [of_result, of_result, rest, rest],
                "{word:#x}"
            );
        }
        // movs r0, r1, lsl #4; movs r0, r0, lsl #4
        let carry = Some(Origin::Bit {
            register: 1,
            bit: 28,
        });
        assert_eq!(
            origins(&a32(0xe1b0_0201)),
            [of_result, of_result, carry, None]
        );
        assert_eq!(
            origins(&a32(0xe1b0_0200)),
            [of_result, of_result, None, None]
        );
        // movs r0, #0 in T32, which keeps C
        let config = config(Aarch32CoreProfile::cortex_a32_v8a32());
        let decoded = Decoder::new_thumb().decode(&[0x00, 0x20]).unwrap();
        let op = decode::decode(&decoded, 0x8000, ItState::default(), &config).op;
        let (no, yes) = (Some(Origin::Constant(false)), Some(Origin::Constant(true)));
        assert_eq!(origins(&op), [no, yes, None, None]);
    }

    /// Every origin gives the flag that the instruction has set, after the result of the
    /// instruction is in its register.
    #[test]
    fn origins_give_the_flags_of_their_instruction() {
        const VALUES: [u32; 9] = [
            0,
            1,
            2,
            0x7fff_fffe,
            0x7fff_ffff,
            0x8000_0000,
            0x8000_0001,
            0xffff_fffe,
            u32::MAX,
        ];
        // The field of a modified constant, and its value.
        const CONSTANTS: [(u32, u32); 6] = [
            (0x000, 0),
            (0x001, 1),
            (0x002, 2),
            (0x47f, 0x7f00_0000),
            (0x102, 0x8000_0000),
            (0x4ff, 0xff00_0000),
        ];
        let mut count = 0;
        // CMP, CMN, SUBS and ADDS of R1 to R0 or R1
        for (word, is_sum, result) in [
            (0xe351_0000, false, None),
            (0xe371_0000, true, None),
            (0xe251_0000, false, Some(0)),
            (0xe251_1000, false, Some(1)),
            (0xe291_0000, true, Some(0)),
            (0xe291_1000, true, Some(1)),
        ] {
            for (field, constant) in CONSTANTS {
                let op = a32(word | field);
                for before in VALUES {
                    let subtrahend = if is_sum { !constant } else { constant };
                    let wide = u64::from(before) + u64::from(!subtrahend) + u64::from(!is_sum);
                    let sum = wide as u32;
                    let overflow = if is_sum {
                        (before as i32).checked_add(constant as i32).is_none()
                    } else {
                        (before as i32).checked_sub(constant as i32).is_none()
                    };
                    let mut registers = [0x1234, before, 0x5678];
                    if let Some(result) = result {
                        registers[result] = sum;
                    }
                    let expected = [
                        (flags::N, sum >> 31 != 0),
                        (flags::Z, sum == 0),
                        (flags::C, wide >> 32 != 0),
                        (flags::V, overflow),
                    ];
                    for (flag, expected) in expected {
                        let Some(origin) = Origin::of(&op, flag) else {
                            continue;
                        };
                        count += 1;
                        assert_eq!(
                            value(origin, flag, &registers),
                            expected,
                            "{op:?} of {before:#x}, flag {flag}, {origin:?}"
                        );
                    }
                }
            }
        }
        assert!(count > 1000, "{count}");
    }

    #[test]
    fn sources_join() {
        let one = Origin::of_result(1);
        let two = Origin::of_result(2);
        let mut a = FlagSources::default();
        a.set(flags::N, Some(one));
        a.set(flags::Z, Some(one));
        a.set(flags::C, Some(Origin::Constant(true)));
        let mut b = a;
        b.set(flags::Z, Some(two));
        b.set(flags::V, Some(two));
        assert_eq!(a.missing_in(&b), flags::Z);
        assert_eq!(b.missing_in(&a), flags::Z | flags::V);
        let both = a.common(&b);
        assert_eq!(both, b.common(&a));
        assert_eq!(both.missing(), flags::N | flags::C);
        assert_eq!(
            a.groups(flags::ALL),
            [
                (flags::N | flags::Z, one),
                (flags::C, Origin::Constant(true))
            ]
        );
        assert!(a.only(flags::V).is_empty());
    }

    #[test]
    fn one_comparison_gives_the_flags_of_a_condition() {
        let sources = |word| {
            let op = a32(word);
            let mut sources = FlagSources::default();
            for flag in single_flags(flags::ALL) {
                sources.set(flag, Origin::of(&op, flag));
            }
            sources
        };
        let difference = |first, second| Some(Origin::Difference { first, second });
        let (n, z, c, v) = (flags::N, flags::Z, flags::C, flags::V);
        // cmp r1, r2
        let of_registers = sources(0xe151_0002);
        for flags in [z, c, c | z, n | v, n | z | v] {
            let found = of_registers.comparison(flags);
            assert_eq!(found, difference(1, Value::Reg(2)));
        }
        // cmp r1, #0
        let of_zero = sources(0xe351_0000);
        for flags in [z, n, c | z, n | v, n | z | v] {
            let found = of_zero.comparison(flags);
            assert_eq!(found, difference(1, Value::Const(0)));
        }
        assert_eq!(of_zero.comparison(c), None);
        // subs r1, r1, #1
        let of_result = sources(0xe251_1001);
        assert_eq!(of_result.comparison(z), difference(1, Value::Const(0)));
        for flags in [c, c | z, n | v] {
            assert_eq!(of_result.comparison(flags), None);
        }
        // tst r1, #4, which leaves C and V in memory
        let of_test = sources(0xe311_0004);
        assert!(of_test.comparison(n).is_some());
        assert_eq!(of_test.comparison(c | z), None);
    }
}
