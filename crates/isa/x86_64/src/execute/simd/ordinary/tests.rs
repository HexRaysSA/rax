//! Comparison of the arithmetic of the host with the exact evaluation, which
//! rounds and collects exceptions in integer arithmetic.

use std::collections::BTreeSet;

use rax_model_x86_64::simd::ordinary::Arithmetic;
use vm_memory::{Bytes, GuestAddress};

use super::Encoding;
use super::operation::{self, Integers, Kind, Operation, Precision};
use crate::cpu::X86_64Vcpu;
use crate::execute::simd::lifted::tests::{DATA, cpu};
use crate::execute::simd::lifted::{
    evex_uses_mxcsr, legacy_uses_mxcsr, vex_uses_mxcsr, with_operations,
};

const ALL_MASKED: u32 = 0x1F80;
const PRECISION_FLAG: u32 = 1 << 5;
const PRECISION_MASK: u32 = 1 << 12;
/// End of the memory of the test CPU.
const END: u64 = 0x1_0000;
/// Bytes of operand data at [`DATA`] and in front of [`END`].
const OPERAND: usize = 0x200;
/// Register and MXCSR states for every encoding.
const STATES: u64 = 24;

struct Random(u64);

impl Random {
    /// SplitMix64.
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        value ^ (value >> 31)
    }

    fn below(&mut self, end: u64) -> u64 {
        self.next() % end
    }

    fn one_of(&mut self, end: u64) -> bool {
        self.below(end) == 0
    }

    /// A number with `exponent_bits` and `fraction_bits`. One of `signs` numbers
    /// is negative.
    fn number(&mut self, exponent_bits: u32, fraction_bits: u32, signs: u64) -> u64 {
        let sign = u64::from(self.one_of(signs)) << (exponent_bits + fraction_bits);
        let bias = (1 << (exponent_bits - 1)) - 1;
        // Most exponents are near zero. Binary16 has only 30 of them.
        let spread = if exponent_bits == 5 { 10 } else { 24 };
        let exponent = match self.below(16) {
            // Zeros, subnormal numbers, infinities and NaNs.
            0 => 0,
            1 if self.one_of(4) => (1 << exponent_bits) - 1,
            2 | 3 => self.below(1 << exponent_bits),
            _ => bias - spread / 4 + self.below(spread),
        };
        let fraction = match self.below(4) {
            0 => 0,
            // Few bits, so that products and sums are exact.
            1 | 2 => self.below(16) << (fraction_bits - 4),
            _ => self.below(1 << fraction_bits),
        };
        sign | exponent << fraction_bits | fraction
    }

    fn element(&mut self, format: Format) -> u64 {
        match format {
            Format::Real { precision, signs } => match precision {
                Precision::Half => self.number(5, 10, signs),
                Precision::Single => self.number(8, 23, signs),
                Precision::Double => self.number(11, 52, signs),
            },
            Format::Integer { .. } => match self.below(4) {
                0 => self.next(),
                1 => 1 << self.below(64),
                2 => self.next() >> 40,
                _ => self.below(1000).wrapping_sub(500),
            },
        }
    }

    fn word(&mut self, format: Format) -> u64 {
        let bits = format.bits();
        (0..64).step_by(bits as usize).fold(0, |word, position| {
            let element = self.element(format) & u64::MAX >> (64 - bits);
            word | element << position
        })
    }
}

/// Contents of the operands.
#[derive(Clone, Copy)]
enum Format {
    /// Numbers, one of `signs` being negative.
    Real {
        precision: Precision,
        signs: u64,
    },
    Integer {
        bytes: usize,
    },
}

impl Format {
    fn of(operation: Operation) -> Self {
        match operation.kind {
            Kind::FromIntegers(Integers { bytes, .. }) => Self::Integer { bytes },
            // The root of a negative number is invalid.
            Kind::Arithmetic(Arithmetic::SquareRoot) => Self::Real {
                precision: operation.precision,
                signs: 64,
            },
            _ => Self::Real {
                precision: operation.precision,
                signs: 2,
            },
        }
    }

    /// Bits of an element.
    fn bits(self) -> u32 {
        match self {
            Self::Real { precision, .. } => precision.bytes() as u32 * 8,
            Self::Integer { bytes } => bytes as u32 * 8,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Case {
    encoding: Encoding,
    map: u8,
    prefix: u8,
    opcode: u8,
    wide: bool,
    /// VEX.L or EVEX.L'L.
    length: u8,
    is_memory: bool,
    broadcast: bool,
    masked: bool,
    zeroing: bool,
}

impl Case {
    fn operation(&self) -> Option<Operation> {
        operation::decode(self.encoding, self.map, self.prefix, self.opcode, self.wide)
    }

    /// The instruction with random registers. A memory operand is at
    /// `rbx + 1`, or at `rbx` and one scaled displacement.
    fn bytes(&self, random: &mut Random) -> Vec<u8> {
        let registers = match self.encoding {
            Encoding::Legacy | Encoding::Vex => 16,
            Encoding::Evex => 32,
        };
        let writes_mask = self.encoding == Encoding::Evex
            && self
                .operation()
                .is_some_and(|operation| operation.kind == Kind::Compare);
        // A mask register above k7 is reserved.
        let destinations = if writes_mask && !random.one_of(8) {
            8
        } else {
            registers
        };
        let register = random.below(destinations) as u8;
        let first = random.below(registers) as u8;
        let rm = if self.is_memory {
            3
        } else {
            random.below(registers) as u8
        };
        let modrm = (register & 7) << 3 | rm & 7 | if self.is_memory { 0x40 } else { 0xC0 };
        let high = |value: u8, bit: u8| value >> bit & 1;
        let mut bytes = Vec::new();
        match self.encoding {
            Encoding::Legacy => {
                bytes.extend([None, Some(0x66), Some(0xF3), Some(0xF2)][usize::from(self.prefix)]);
                let rex = high(register, 3) << 2 | high(rm, 3) | u8::from(self.wide) << 3;
                bytes.extend([0x40 | rex, 0x0F]);
                bytes.extend([None, None, Some(0x38), Some(0x3A)][usize::from(self.map)]);
            }
            Encoding::Vex => {
                let inverted = !(high(register, 3) << 7 | high(rm, 3) << 5);
                bytes.extend([
                    0xC4,
                    inverted & 0xE0 | self.map,
                    u8::from(self.wide) << 7
                        | (self.vvvv(first) ^ 0xF) << 3
                        | self.length << 2
                        | self.prefix,
                ]);
            }
            Encoding::Evex => {
                let vvvv = self.vvvv(first);
                let inverted = !(high(register, 3) << 7
                    | high(rm, 4) << 6
                    | high(rm, 3) << 5
                    | high(register, 4) << 4);
                bytes.extend([
                    0x62,
                    inverted & 0xF0 | self.map,
                    u8::from(self.wide) << 7 | (vvvv & 0xF ^ 0xF) << 3 | 4 | self.prefix,
                    u8::from(self.zeroing) << 7
                        | self.length << 5
                        | u8::from(self.broadcast) << 4
                        | (high(vvvv, 4) ^ 1) << 3
                        | u8::from(self.masked),
                ]);
            }
        }
        bytes.extend([self.opcode, modrm]);
        if self.is_memory {
            bytes.push(1);
        }
        if self.operation().is_some_and(Operation::has_immediate) {
            bytes.push(random.next() as u8 & if random.one_of(4) { 0xFF } else { 0x0F });
        }
        bytes
    }

    /// `first`, or 0 for an instruction that has to leave the field unused.
    fn vvvv(&self, first: u8) -> u8 {
        let Some(operation) = self.operation() else {
            return 0;
        };
        let is_used = match operation.kind {
            Kind::CompareFlags => false,
            Kind::Round | Kind::Convert { .. } => operation.scalar,
            Kind::Arithmetic(Arithmetic::SquareRoot) => operation.scalar,
            Kind::FromIntegers(integers) => integers.general,
            Kind::ToIntegers { .. } => false,
            _ => true,
        };
        if is_used { first } else { 0 }
    }
}

/// Every encoding that the decoder accepts, with reserved ones among them.
fn cases() -> Vec<Case> {
    let mut cases = Vec::new();
    for encoding in [Encoding::Legacy, Encoding::Vex, Encoding::Evex] {
        let lengths = match encoding {
            Encoding::Legacy => 1,
            Encoding::Vex => 2,
            Encoding::Evex => 4,
        };
        for index in 0..6 * 4 * 256 * 2 {
            let case = Case {
                encoding,
                map: (index >> 11) as u8 + 1,
                prefix: (index >> 9 & 3) as u8,
                opcode: (index >> 1) as u8,
                wide: index & 1 != 0,
                length: 0,
                is_memory: false,
                broadcast: false,
                masked: false,
                zeroing: false,
            };
            if case.operation().is_none() {
                continue;
            }
            for length in 0..lengths {
                for is_memory in [false, true] {
                    let case = Case {
                        length,
                        is_memory,
                        ..case
                    };
                    cases.push(case);
                    if encoding != Encoding::Evex {
                        continue;
                    }
                    for form in 1..8 {
                        cases.push(Case {
                            broadcast: form & 1 != 0,
                            masked: form & 2 != 0,
                            zeroing: form & 4 != 0,
                            ..case
                        });
                    }
                }
            }
        }
    }
    cases
}

/// Fill the registers with operands of `format`.
fn fill(cpu: &mut X86_64Vcpu, random: &mut Random, format: Format) {
    for register in 0..16 {
        cpu.regs.xmm[register] = std::array::from_fn(|_| random.word(format));
        cpu.regs.ymm_high[register] = std::array::from_fn(|_| random.word(format));
        cpu.regs.zmm_high[register] = std::array::from_fn(|_| random.word(format));
        cpu.regs.zmm_ext[register] = std::array::from_fn(|_| random.word(format));
        if ![3, 4].contains(&register) {
            let value = random.element(Format::Integer { bytes: 8 });
            cpu.set_reg(register as u8, value, 8);
        }
    }
    for mask in &mut cpu.regs.k {
        *mask = random.next();
    }
}

fn state(cpu: &mut X86_64Vcpu, result: Result<(), String>) -> String {
    cpu.materialize_flags();
    format!("{result:?} mxcsr={:#x} {:x?}", cpu.mxcsr, cpu.regs)
}

/// Words of two states that differ, with their positions.
fn differences(actual: &str, expected: &str) -> String {
    actual
        .split(' ')
        .zip(expected.split(' '))
        .enumerate()
        .filter(|(_, (actual, expected))| actual != expected)
        .take(8)
        .map(|(position, (actual, expected))| format!("[{position}] {actual} != {expected} "))
        .collect()
}

/// `RAX_OPERAND_SEED` replaces the seed of the random operands.
#[test]
fn ordinary_operands_give_the_exact_result_and_status() {
    let seed = std::env::var("RAX_OPERAND_SEED")
        .ok()
        .and_then(|seed| seed.parse().ok())
        .unwrap_or(0x0D1A_2026);
    let mut random = Random(seed);
    let mut failures = Vec::new();
    // Operations that a case has completed, and operations that exist.
    let mut completed = BTreeSet::new();
    let mut existing = BTreeSet::new();
    for case in cases() {
        let Some(operation) = case.operation() else {
            continue;
        };
        let format = Format::of(operation);
        let insn = case.bytes(&mut random);
        let (mut cpu, memory) = cpu(&insn);
        for area in [DATA, END - OPERAND as u64] {
            for offset in (0..OPERAND as u64).step_by(8) {
                let address = GuestAddress(area + offset);
                memory.write_obj(random.word(format), address).unwrap();
            }
        }
        let start = cpu.regs.rip;
        for _ in 0..STATES {
            fill(&mut cpu, &mut random, format);
            // The operand lies in the first area, on a boundary between two
            // elements or not, or crosses the end of memory.
            cpu.regs.rbx = match random.below(16) {
                0 => END - random.below(80),
                1 => DATA + random.below(64),
                _ => DATA - 1,
            };
            if case.encoding == Encoding::Evex {
                cpu.regs.rbx = (cpu.regs.rbx + 1) & !7;
            }
            cpu.regs.rflags = 2 | random.next() & 0x8D5;
            cpu.mxcsr = match random.below(8) {
                0 => random.next() as u32 & 0xFFFF,
                1 | 2 => ALL_MASKED,
                3 => ALL_MASKED & !PRECISION_MASK,
                _ => ALL_MASKED | PRECISION_FLAG,
            };
            let before = (cpu.regs.clone(), cpu.mxcsr);
            let mut run = |cpu: &mut X86_64Vcpu| {
                cpu.regs = before.0.clone();
                cpu.regs.rip = start;
                cpu.mxcsr = before.1;
                let result = cpu.step().map(|_| ()).map_err(|error| error.to_string());
                state(cpu, result)
            };
            let expected = with_operations(|| run(&mut cpu));
            let count = cpu.ordinary_executions;
            let actual = run(&mut cpu);
            let name = (
                case.encoding as u8,
                case.map,
                case.prefix,
                case.opcode,
                case.wide,
            );
            if expected.starts_with("Ok") {
                existing.insert(name);
            }
            if cpu.ordinary_executions != count {
                completed.insert(name);
            }
            if actual != expected && failures.len() < 8 {
                failures.push(format!(
                    "{case:?} {operation:?} {insn:02x?} mxcsr={:#x}: {}",
                    before.1,
                    differences(&actual, &expected)
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert!(existing.len() > 200, "{}", existing.len());
    let missing: Vec<_> = existing.difference(&completed).collect();
    assert!(missing.is_empty(), "never completed: {missing:x?}");
}

#[test]
fn every_operation_replaces_an_exact_evaluation() {
    for case in cases() {
        let Case {
            map,
            prefix,
            opcode,
            ..
        } = case;
        let is_known = match case.encoding {
            // The legacy arithmetic has an exact handler of its own.
            Encoding::Legacy => {
                legacy_uses_mxcsr(map, opcode)
                    || matches!((map, opcode), (1, 0x51 | 0x58 | 0x59 | 0x5C..=0x5F))
            }
            Encoding::Vex => vex_uses_mxcsr(map, prefix, opcode),
            Encoding::Evex => evex_uses_mxcsr(map, prefix, opcode),
        };
        assert!(is_known, "{case:?}");
    }
}
