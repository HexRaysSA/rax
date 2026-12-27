//! Gathers and scatters: every form, with elements in several pages, elements
//! that fault, results that replace the addresses, and SP as the base register.

use std::collections::BTreeSet;
use std::ops::Range;

use super::encodings::permit_vectors;
use super::*;
use crate::aarch64::jit::tests::walker::Random;

const SETFFR: u32 = 0x252c_9000;

/// Two pages that every exception level can access.
const PAGES: Range<u64> = STACK..OTHER_DATA + 0x1000;
/// What X3 adds to the elements of Z2.
const DISTANCE: u64 = 0x1_0040;
/// What the immediate adds to them, in elements.
const IMMEDIATE: u32 = 23;

/// How an instruction addresses its elements. Zt is Z1, Pg is P1, Xn or Zn has
/// the number 2, and Zm or Xm has the number 3.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Base {
    /// X2 and offsets in Z3, of which only the low words count if `half`.
    General {
        half: bool,
        signed: bool,
        scaled: bool,
    },
    /// Z2 and an immediate.
    Immediate,
    /// Z2 and X3.
    Register,
}

#[derive(Clone, Copy, Debug)]
struct Form {
    word: u32,
    /// Bytes of an element in the vector and in memory.
    element: u64,
    memory: u64,
    base: Base,
    first_fault: bool,
}

impl Form {
    fn count(self) -> usize {
        16 / self.element as usize
    }

    fn stores(self) -> bool {
        self.word >> 29 == 0b111
    }

    fn is_active(self, predicate: u32, index: usize) -> bool {
        predicate >> (index as u64 * self.element) & 1 != 0
    }
}

/// All forms. Arm DDI 0602 has their encodings.
fn forms() -> Vec<Form> {
    const REGISTERS: u32 = 3 << 16 | 1 << 10 | 2 << 5 | 1;
    let mut forms = Vec::new();
    let mut add = |opcode: u32, element: u64, size: u32, base: Base, first_fault: bool| {
        let registers = match base {
            Base::Immediate => REGISTERS & !(31 << 16) | IMMEDIATE << 16,
            _ => REGISTERS,
        };
        forms.push(Form {
            word: opcode | size << 23 | registers,
            element,
            memory: 1 << size,
            base,
            first_fault,
        });
    };
    let general = |half, signed, scaled| Base::General {
        half,
        signed,
        scaled,
    };
    for size in 0..4_u32 {
        let scales: &[bool] = if size == 0 { &[false] } else { &[false, true] };
        for &scaled in scales {
            let scale = u32::from(scaled) << 21;
            for signed in [false, true] {
                let base = general(true, signed, scaled);
                let xs = u32::from(signed) << 14;
                add(0xe400_8000 | xs | scale, 8, size, base, false);
                if size < 3 {
                    add(0xe440_8000 | xs | scale, 4, size, base, false);
                }
            }
            let base = general(false, false, scaled);
            add(0xe400_a000 | scale, 8, size, base, false);
        }
        add(0xe440_a000, 8, size, Base::Immediate, false);
        add(0xe400_2000, 8, size, Base::Register, false);
        if size < 3 {
            add(0xe460_a000, 4, size, Base::Immediate, false);
            add(0xe440_2000, 4, size, Base::Register, false);
        }

        for (opcode, element, largest) in [(0x8400_0000, 4, 2), (0xc400_0000, 8, 3)] {
            for unsigned in [0, 1] {
                if size > largest || size == largest && unsigned == 0 {
                    continue;
                }
                for first_fault in [false, true] {
                    let kind = opcode | unsigned << 14 | u32::from(first_fault) << 13;
                    for &scaled in scales {
                        let scale = u32::from(scaled) << 21;
                        for signed in [false, true] {
                            let base = general(true, signed, scaled);
                            let xs = u32::from(signed) << 22;
                            add(kind | xs | scale, element, size, base, first_fault);
                        }
                        if element == 8 {
                            let base = general(false, false, scaled);
                            add(kind | 0x40_8000 | scale, 8, size, base, first_fault);
                        }
                    }
                    let base = Base::Immediate;
                    add(kind | 0x20_8000, element, size, base, first_fault);
                }
                // LDNT1.
                let sign = unsigned << if element == 4 { 13 } else { 14 };
                let word = opcode | 0x8000 | sign;
                add(word, element, size, Base::Register, false);
            }
        }
    }
    forms
}

/// The registers that give the elements their addresses.
struct Operands {
    x: [u64; 2],
    vectors: [u128; 2],
}

impl Operands {
    /// `addresses` are at most 0x800 bytes below `middle`. Bits that do not count
    /// are random.
    fn new(form: Form, middle: u64, addresses: &[u64], random: &mut Random) -> Self {
        let bits = 8 * form.element;
        let pack = |element: &dyn Fn(u64) -> u64| {
            addresses.iter().rev().fold(0, |vector: u128, &address| {
                let value = element(address) & u64::MAX >> (64 - bits);
                vector << bits | u128::from(value)
            })
        };
        let noise = random.next();
        let from_vector = |distance: u64| Self {
            x: [noise, distance],
            vectors: [
                pack(&|address| address.wrapping_sub(distance)),
                noise.into(),
            ],
        };
        match form.base {
            Base::Immediate => from_vector(u64::from(IMMEDIATE) * form.memory),
            Base::Register => Self {
                x: [noise, DISTANCE.wrapping_neg()],
                ..from_vector(DISTANCE.wrapping_neg())
            },
            Base::General {
                half,
                signed,
                scaled,
            } => {
                let is_positive = half && !signed;
                let base = middle - if is_positive { 0x800 } else { 0 };
                let unit = if scaled { form.memory as i64 } else { 1 };
                let offset = |address: u64| {
                    let offset = address.wrapping_sub(base) as i64 / unit;
                    if half {
                        noise << 32 | u64::from(offset as u32)
                    } else {
                        offset as u64
                    }
                };
                Self {
                    x: [base, noise],
                    vectors: [noise.into(), pack(&offset)],
                }
            }
        }
    }

    fn configure(&self, cpu: &mut AArch64Cpu, predicate: u32) {
        permit_vectors(cpu);
        cpu.set_x(2, self.x[0]);
        cpu.set_x(3, self.x[1]);
        cpu.set_x(26, 4);
        cpu.v[1] = 0x1f1e_1d1c_1b1a_1918_1716_1514_1312_1110;
        cpu.v[2] = self.vectors[0];
        cpu.v[3] = self.vectors[1];
        cpu.sve_p[1] = predicate;
    }
}

fn setup(el: u8) -> Setup {
    Setup {
        features: ArmFeatures::armv9_2_base(),
        ..Setup::at(el)
    }
}

/// `word` four times, in a loop.
fn program(word: u32) -> [u32; 4] {
    const SUBS_X26_1: u32 = 0xf100_075a;
    const B_NE_BACK_2: u32 = 0x54ff_ffc1;
    [SETFFR, word, SUBS_X26_1, B_NE_BACK_2]
}

/// Whether the runtime has executed no more than the instruction whose lookup
/// failed first, which lets the next ones succeed.
#[track_caller]
fn assert_native(cpu: &AArch64Cpu, context: &str) {
    // Without SSE4.1, x86-64 has no code for accesses to one lane.
    let baseline = std::env::var_os("RAX_JIT_HOST_BASELINE");
    if baseline.is_none_or(|level| level == "sse4.2") {
        let stats = cpu.jit.stats.as_ref().unwrap();
        let slow = stats.fallback_instructions + stats.helped_instructions;
        assert!(slow <= 1, "{context}: {slow} slow instructions");
    }
}

#[test]
fn there_is_a_form_for_every_type_and_address() {
    let forms = forms();
    let words: BTreeSet<u32> = forms.iter().map(|form| form.word).collect();
    assert_eq!(words.len(), forms.len());
    let count = |stores: bool, element: u64| {
        let is_counted = |form: &&Form| form.stores() == stores && form.element == element;
        forms.iter().filter(is_counted).count()
    };
    // Bytes have 3 or 4 addresses, the other types also have the scaled ones.
    // Loads have them with and without first faults. Then LDNT1 and STNT1.
    assert_eq!(count(false, 4), 2 * (2 * 3 + 3 * 5) + 5);
    assert_eq!(count(false, 8), 2 * (2 * 4 + 5 * 7) + 7);
    assert_eq!(count(true, 4), 3 + 2 * 5 + 3);
    assert_eq!(count(true, 8), 4 + 3 * 7 + 4);
}

#[test]
fn all_forms_agree_with_the_interpreter_and_stay_in_native_code() {
    let random = &mut Random(0x5eed_0e1e);
    for form in forms() {
        for round in 0..6 {
            // In one page, or in both.
            let middle = [STACK + 0x800, OTHER_DATA][round % 2];
            // Some elements have the same address if there are few places.
            let places = [0xf00 / form.memory, 3][round / 2 % 2];
            let addresses: Vec<u64> = (0..form.count())
                .map(|_| middle - 0x780 + random.below(places) * form.memory)
                .collect();
            assert!(addresses.iter().all(|address| PAGES.contains(address)));
            let predicate = match round {
                0 | 1 => 0xffff,
                _ => random.next() as u32 & 0xffff,
            };
            let operands = Operands::new(form, middle, &addresses, random);
            let context = format!("{form:x?} at {addresses:x?}, predicate {predicate:#x}");
            let el = u8::from(round % 3 == 0);
            let cpu = compare(&context, setup(el), &program(form.word), |cpu| {
                operands.configure(cpu, predicate);
            });
            assert!(!took_exception(&cpu), "{context}: exception");
            assert_eq!(cpu.sve_ffr, 0xffff, "{context}");
            assert_native(&cpu, &context);
            if predicate == 0xffff {
                // The last of the elements at one address is the one in memory.
                let last = form.count() - 1;
                let mut bytes = [0; 8];
                let bytes = &mut bytes[..form.memory as usize];
                cpu.memory.read(PHYSICAL + addresses[last], bytes).unwrap();
                let vector = cpu.v[1].to_le_bytes();
                let lane = &vector[last * form.element as usize..][..bytes.len()];
                assert_eq!(bytes, lane, "{context}");
            }
        }
    }
}

#[test]
fn a_gather_can_replace_its_addresses() {
    let random = &mut Random(0xa11a5);
    for form in forms().into_iter().filter(|form| !form.stores()) {
        let source = match form.base {
            Base::General { .. } => 3,
            Base::Immediate | Base::Register => 2,
        };
        let addresses: Vec<u64> = (0..form.count())
            .map(|_| STACK + random.below(0x80) * form.memory)
            .collect();
        let operands = Operands::new(form, STACK + 0x400, &addresses, random);
        let context = format!("{form:x?} at {addresses:x?}");
        let program = [SETFFR, form.word, form.word & !31 | source];
        let cpu = compare(&context, setup(1), &program, |cpu| {
            operands.configure(cpu, 0xffff);
        });
        assert!(!took_exception(&cpu), "{context}: exception");
        assert_eq!(cpu.v[source as usize], cpu.v[1], "{context}");
        assert_native(&cpu, &context);
    }
}

#[test]
fn faults_of_elements_are_precise() {
    let random = &mut Random(0xfa11);
    for form in forms() {
        for faulting in 0..form.count() {
            // An address without a page, or one that cannot be written.
            let (bad, middle) = if form.stores() && random.below(2) == 0 {
                (USER_READ_ONLY + 0xff8, STACK + 0x100)
            } else {
                (UNMAPPED, OTHER_DATA + 0xff8)
            };
            let mut addresses: Vec<u64> = (1..=form.count() as u64)
                .map(|index| middle - 8 * index)
                .collect();
            addresses[faulting] = bad;
            for predicate in [0xffff, 0xfff0, 0xff00, random.next() as u32 & 0xffff] {
                let operands = Operands::new(form, middle, &addresses, random);
                let context = format!("{form:x?} at {addresses:x?}, predicate {predicate:#x}");
                let cpu = compare(&context, setup(1), &program(form.word), |cpu| {
                    operands.configure(cpu, predicate);
                });
                let faults = form.is_active(predicate, faulting);
                let is_first = !(0..faulting).any(|index| form.is_active(predicate, index));
                let is_fatal = faults && (is_first || !form.first_fault);
                assert_eq!(took_exception(&cpu), is_fatal, "{context}");
                let valid = if faults && !is_fatal {
                    (1 << (faulting as u64 * form.element)) - 1
                } else {
                    0xffff
                };
                assert_eq!(cpu.sve_ffr, valid, "{context}");
            }
        }
    }
}

#[test]
fn a_misaligned_stack_pointer_faults_before_the_elements() {
    let is_general = |form: &Form| matches!(form.base, Base::General { .. });
    for form in forms().into_iter().filter(is_general) {
        let word = form.word | 31 << 5;
        for (offset, is_fatal) in [(0, false), (16, false), (8, true)] {
            for (el, predicate) in [(0, 0xffff), (1, 0xffff), (1, 0)] {
                let context = format!("{word:#010x} at EL{el}, SP + {offset}, {predicate:#x}");
                let cpu = compare(&context, setup(el), &program(word), |cpu| {
                    permit_vectors(cpu);
                    cpu.set_current_sp(STACK + 0x400 + offset);
                    cpu.set_x(26, 4);
                    cpu.v[3] = 0x20 << 64;
                    cpu.sve_p[1] = predicate;
                });
                assert_eq!(took_exception(&cpu), is_fatal, "{context}");
                if is_fatal {
                    assert_eq!(exception_class(&cpu), EC_SP_ALIGNMENT, "{context}");
                }
            }
        }
    }
}
