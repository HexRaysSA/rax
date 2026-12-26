//! Random variations of the sequences that the rules match.
//!
//! The rules for rotates, byte swaps, bit fields and products need several
//! operations that fit together, which random code contains hardly ever. The
//! programs here start from such a sequence and change some of it: registers
//! that must differ become equal, a constant or a width is a little off, an
//! operation is missing, or another one stands in between. A rule either
//! recognizes the difference or is still correct.
//!
//! `RAX_OPT_PROGRAMS` sets the number of variations per guest and
//! `RAX_OPT_SEED` the first seed.

use std::collections::BTreeMap;

use rax_smir::ir::SmirFunction;
use rax_smir::ir::ops::OpKind;
use rax_smir::ir::types::{OpWidth, SrcOperand, VReg};
use rax_smir::optimize::{OptLevel, optimize_function, simplify_scalars_with};

use super::dense::Random;
use super::idioms::multiply;
use super::mixed::{assert_equivalent, environment};
use super::{ALL_WIDTHS, BOUNDARIES, Case, Guest, I, Ops, R, WORD_WIDTHS, algebra, fields, idioms};

const PROGRAMS: u64 = 8000;
const REGISTERS: u8 = 8;

/// Sequences that have tests of their own, or that only the Arm lifters emit
/// over temporaries.
const SEQUENCES: &[Case] = &[
    ("byte-swap", idioms::swap32),
    ("byte-swap", idioms::swap64_with_masks),
    ("reassembled-bytes", idioms::swap_twice),
    ("full-width-extension", |o| {
        let o = o.at(OpWidth::W64);
        vec![
            o.sign_extend(3, 1, OpWidth::W64),
            o.shl(4, 3, I(3)),
            o.add(5, 0, R(4)),
        ]
    }),
    ("extended-operand", |o| {
        let o = o.at(OpWidth::W64);
        vec![
            o.zero_extend(3, 1, OpWidth::W32),
            o.shl(4, 3, I(3)),
            o.add(5, 0, R(4)),
        ]
    }),
    ("extended-operand", |o| {
        let o = o.at(OpWidth::W64);
        vec![
            o.sign_extend(3, 1, OpWidth::W32),
            o.shl(4, 3, I(2)),
            o.add(5, 0, R(4)),
        ]
    }),
    ("multiply-accumulate", |o| {
        let o = o.at(OpWidth::W64);
        vec![
            o.sign_extend(3, 0, OpWidth::W32),
            o.sign_extend(4, 1, OpWidth::W32),
            multiply(o, 5, 3, 4, true),
            o.add(6, 2, R(5)),
        ]
    }),
    ("multiply-accumulate", |o| {
        let o = o.at(OpWidth::W64);
        vec![
            o.zero_extend(3, 0, OpWidth::W32),
            o.zero_extend(4, 1, OpWidth::W32),
            multiply(o, 5, 3, 4, false),
            o.sub(6, 2, R(5)),
        ]
    }),
    ("constant", |o| {
        vec![
            o.mov(3, I(0x5678)),
            o.and(4, 3, I(!0xffff_0000)),
            o.or(3, 4, I(0x1234_0000)),
        ]
    }),
    ("multiply-shift-add", |o| {
        vec![o.mov(3, I(9)), multiply(o, 4, 0, 3, false)]
    }),
    ("multiply-shift-sub", |o| {
        vec![o.mov(3, I(7)), multiply(o, 4, 0, 3, true)]
    }),
    ("widened-operation", |o| {
        let word = o.at(OpWidth::W32);
        vec![
            word.and(3, 0, I(0xffff)),
            word.add(4, 3, I(16)),
            o.at(OpWidth::W64).sign_extend(5, 4, OpWidth::W32),
        ]
    }),
    ("add-chain", |o| {
        vec![o.add(0, 0, I(8)), o.add(0, 0, I(8)), o.sub(0, 0, I(3))]
    }),
];

/// Parts of an operation that a variation changes.
struct Parts<'a> {
    registers: Vec<&'a mut VReg>,
    operand: Option<&'a mut SrcOperand>,
    width: Option<&'a mut OpWidth>,
}

/// The parts of `kind`, or `None` for an operation that no sequence contains.
fn parts(kind: &mut OpKind) -> Option<Parts<'_>> {
    let (registers, operand, width) = match kind {
        OpKind::Add {
            dst,
            src1,
            src2,
            width,
            ..
        }
        | OpKind::Sub {
            dst,
            src1,
            src2,
            width,
            ..
        }
        | OpKind::And {
            dst,
            src1,
            src2,
            width,
            ..
        }
        | OpKind::Or {
            dst,
            src1,
            src2,
            width,
            ..
        }
        | OpKind::Xor {
            dst,
            src1,
            src2,
            width,
            ..
        }
        | OpKind::AndNot {
            dst,
            src1,
            src2,
            width,
            ..
        }
        | OpKind::MulU {
            dst_lo: dst,
            src1,
            src2,
            width,
            ..
        }
        | OpKind::MulS {
            dst_lo: dst,
            src1,
            src2,
            width,
            ..
        } => (vec![dst, src1], Some(src2), Some(width)),
        OpKind::Shl {
            dst,
            src,
            amount,
            width,
            ..
        }
        | OpKind::Shr {
            dst,
            src,
            amount,
            width,
            ..
        }
        | OpKind::Sar {
            dst,
            src,
            amount,
            width,
            ..
        }
        | OpKind::Rol {
            dst,
            src,
            amount,
            width,
            ..
        }
        | OpKind::Ror {
            dst,
            src,
            amount,
            width,
            ..
        } => (vec![dst, src], Some(amount), Some(width)),
        OpKind::Mov { dst, src, width } => (vec![dst], Some(src), Some(width)),
        OpKind::Not { dst, src, width }
        | OpKind::Neg {
            dst, src, width, ..
        } => (vec![dst, src], None, Some(width)),
        // These exist for words only, and an extension has two widths.
        OpKind::Bswap { dst, src, .. }
        | OpKind::Rbit { dst, src, .. }
        | OpKind::Clz { dst, src, .. }
        | OpKind::ZeroExtend { dst, src, .. }
        | OpKind::SignExtend { dst, src, .. }
        | OpKind::Bfx { dst, src, .. }
        | OpKind::CMove { dst, src, .. } => (vec![dst, src], None, None),
        OpKind::Select {
            dst,
            cond,
            src_true,
            src_false,
            ..
        } => (vec![dst, cond, src_true, src_false], None, None),
        _ => return None,
    };
    Some(Parts {
        registers,
        operand,
        width,
    })
}

/// Every register that `kind` names.
fn registers_mut(kind: &mut OpKind) -> Vec<&mut VReg> {
    let parts = parts(kind).expect("a variation knows the operations of the sequences");
    let mut registers = parts.registers;
    if let Some(SrcOperand::Reg(register)) = parts.operand {
        registers.push(register);
    }
    registers
}

struct Variation {
    random: Random,
    guest: Guest,
}

impl Variation {
    fn pick(&mut self, kinds: &[OpKind]) -> usize {
        self.random.below(kinds.len() as u64) as usize
    }

    fn register(&mut self) -> VReg {
        let index = self.random.below(u64::from(REGISTERS)) as u8;
        self.guest.register(index)
    }

    /// Give one register the name of another one everywhere.
    fn join_registers(&mut self, kinds: &mut [OpKind]) {
        let (from, to) = (self.register(), self.register());
        for register in kinds.iter_mut().flat_map(registers_mut) {
            if *register == from {
                *register = to;
            }
        }
    }

    fn change_one_register(&mut self, kinds: &mut [OpKind]) {
        let (index, to) = (self.pick(kinds), self.register());
        let mut registers = registers_mut(&mut kinds[index]);
        let position = self.random.below(registers.len() as u64) as usize;
        *registers[position] = to;
    }

    fn change_a_constant(&mut self, kinds: &mut [OpKind]) {
        let index = self.pick(kinds);
        let choice = self.random.below(6);
        let (count, mask) = (self.random.count(), self.random.mask());
        if let Some(Parts {
            operand: Some(SrcOperand::Imm(value)),
            ..
        }) = parts(&mut kinds[index])
        {
            *value = match choice {
                0 => value.wrapping_add(1),
                1 => value.wrapping_sub(1),
                2 => *value ^ (1 << count),
                3 => !*value,
                4 => count,
                _ => mask,
            };
        }
    }

    fn change_a_width(&mut self, kinds: &mut [OpKind]) {
        let (index, to) = (self.pick(kinds), self.random.width());
        if let Some(width) = parts(&mut kinds[index]).and_then(|parts| parts.width) {
            *width = to;
        }
    }

    /// Pass the values between the operations in virtual registers, as the
    /// lifters do for the steps of one instruction. The last result stays.
    fn use_temporaries(&mut self, kinds: &mut Vec<OpKind>) {
        const FIRST_TEMPORARY: u8 = 3;
        let last = kinds.last().map(OpKind::dests).unwrap_or_default();
        let mut entry = Vec::new();
        for index in FIRST_TEMPORARY..REGISTERS {
            let register = self.guest.register(index);
            if last.contains(&register) || self.random.below(3) == 0 {
                continue;
            }
            let temporary = VReg::virt(u32::from(index));
            for name in kinds.iter_mut().flat_map(registers_mut) {
                if *name == register {
                    *name = temporary;
                }
            }
            // The variation may read it before the sequence defines it.
            entry.push(OpKind::Mov {
                dst: temporary,
                src: SrcOperand::Reg(register),
                width: OpWidth::W64,
            });
        }
        kinds.splice(0..0, entry);
    }

    fn apply(&mut self, kinds: &mut Vec<OpKind>) {
        for _ in 0..self.random.below(4) {
            match self.random.below(8) {
                0 | 1 => self.join_registers(kinds),
                2 => self.change_one_register(kinds),
                3 | 4 => self.change_a_constant(kinds),
                5 => self.change_a_width(kinds),
                6 if kinds.len() > 1 => {
                    let index = self.pick(kinds);
                    kinds.remove(index);
                }
                _ => {
                    let index = self.pick(kinds);
                    let mut kind = kinds[self.pick(kinds)].clone();
                    for register in registers_mut(&mut kind) {
                        *register = self.register();
                    }
                    kinds.insert(index, kind);
                }
            }
        }
        if self.random.below(3) == 0 {
            self.use_temporaries(kinds);
        }
    }
}

fn compare_variations(guest: Guest) {
    let tables: [(&[Case], &[OpWidth]); 10] = [
        (algebra::EVERY_WIDTH, &ALL_WIDTHS),
        (algebra::WORDS, &WORD_WIDTHS),
        (fields::EVERY_WIDTH, &ALL_WIDTHS),
        (fields::WORDS, &WORD_WIDTHS),
        (fields::ARM_FIELDS, &WORD_WIDTHS),
        (fields::ARM_BITFIELDS, &WORD_WIDTHS),
        (idioms::ROTATES, &WORD_WIDTHS),
        (idioms::VARIABLE_ROTATES, &WORD_WIDTHS),
        (idioms::SELECTIONS, &WORD_WIDTHS),
        (SEQUENCES, &WORD_WIDTHS),
    ];
    let first = environment("RAX_OPT_SEED", 0);
    let mut fired = BTreeMap::<&'static str, usize>::new();
    for seed in first..first + environment("RAX_OPT_PROGRAMS", PROGRAMS) {
        let mut variation = Variation {
            random: Random::new(seed),
            guest,
        };
        let random = &mut variation.random;
        let (cases, widths) = tables[random.below(tables.len() as u64) as usize];
        let (rule, build) = cases[random.below(cases.len() as u64) as usize];
        let width = widths[random.below(widths.len() as u64) as usize];
        let mut kinds = build(Ops { guest, width });
        variation.apply(&mut kinds);

        let random = &mut variation.random;
        let inputs: Vec<[u64; 3]> = (0..12)
            .map(|_| {
                std::array::from_fn(|_| match random.below(3) {
                    0 => random.next(),
                    _ => BOUNDARIES[random.below(BOUNDARIES.len() as u64) as usize],
                })
            })
            .collect();
        let compare = |name: &str, transform: &dyn Fn(&mut SmirFunction)| {
            let name = format!("{name} seed {seed} from {rule}");
            assert_equivalent(guest, &kinds, &inputs, &name, transform);
        };
        compare("scalar rules", &|function| {
            simplify_scalars_with(function, &mut |_| {});
        });
        compare("O2", &|function| {
            optimize_function(function, OptLevel::O2);
        });
        simplify_scalars_with(&mut super::function(&kinds), &mut |rule| {
            *fired.entry(rule).or_default() += 1;
        });
    }
    println!("{guest:?} {} rules {fired:#?}", fired.len());
    // The x86 lowerers accept two-address operations only.
    let expected = if guest == Guest::X86 { 15 } else { 40 };
    assert!(fired.len() > expected, "{} rules fired", fired.len());
}

#[test]
fn variations_of_x86_sequences_match_interpretation() {
    compare_variations(Guest::X86);
}

#[test]
fn variations_of_arm_sequences_match_interpretation() {
    compare_variations(Guest::Arm);
}

#[test]
fn variations_of_riscv_sequences_match_interpretation() {
    compare_variations(Guest::RiscV);
}

#[test]
fn variations_of_ebpf_sequences_match_interpretation() {
    compare_variations(Guest::Ebpf);
}
