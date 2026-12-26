//! Random straight-line scalar code over four registers.
//!
//! The few registers and the boundary immediates make most operations read a
//! value that a rule can look through, which programs with more registers
//! rarely do.

use std::collections::BTreeMap;

use rax_smir::ir::flags::FlagUpdate;
use rax_smir::ir::ops::OpKind;
use rax_smir::ir::types::{OpWidth, ShiftOp, SrcOperand};
use rax_smir::optimize::simplify_scalars_with;

use super::{BOUNDARIES, Guest, I, Operand, Ops, R, execute, function};

const PROGRAMS: u64 = 6000;
const OPERATIONS: usize = 14;
const SEED: u64 = 0x6f70_746c_6f63_616c;

/// SplitMix64.
pub(super) struct Random(u64);

impl Random {
    pub(super) fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub(super) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let value = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    pub(super) fn below(&mut self, bound: u64) -> u64 {
        (self.next() >> 32) % bound
    }

    fn register(&mut self) -> u8 {
        self.below(4) as u8
    }

    pub(super) fn mask(&mut self) -> i64 {
        const MASKS: [i64; 14] = [
            0,
            1,
            0x3f,
            0xff,
            0xff00,
            0xffff,
            0x00ff_00ff,
            0x7fff_ffff,
            0xffff_ffff,
            !0xff,
            !0xffff,
            -1,
            0x00ff_00ff_00ff_00ff,
            0x0fff_0000,
        ];
        MASKS[self.below(MASKS.len() as u64) as usize]
    }

    pub(super) fn count(&mut self) -> i64 {
        const COUNTS: [i64; 12] = [0, 1, 4, 7, 8, 16, 24, 31, 32, 48, 56, 63];
        COUNTS[self.below(COUNTS.len() as u64) as usize]
    }

    pub(super) fn width(&mut self) -> OpWidth {
        match self.below(10) {
            0 => OpWidth::W8,
            1 => OpWidth::W16,
            2..=5 => OpWidth::W32,
            _ => OpWidth::W64,
        }
    }

    fn operand(&mut self) -> Operand {
        match self.below(5) {
            0 => I(self.below(5) as i64 - 2),
            1 => I(self.mask()),
            _ => R(self.register()),
        }
    }

    fn operation(&mut self, guest: Guest) -> OpKind {
        let width = self.width();
        let o = Ops { guest, width };
        let (d, a, b) = (self.register(), self.register(), self.register());
        let word = width.bits() >= 32;
        match self.below(26) {
            0 | 1 => o.add(d, a, self.operand()),
            2 | 3 => o.sub(d, a, self.operand()),
            4 => o.and(d, a, R(b)),
            5 | 6 => o.and(d, a, I(self.mask())),
            7 => o.or(d, a, self.operand()),
            8 => o.or(d, a, R(b)),
            9 => o.xor(d, a, self.operand()),
            10 => o.and_not(d, a, self.operand()),
            11 => o.not(d, a),
            12 => o.neg(d, a),
            13 | 14 => o.shl(d, a, I(self.count())),
            15 => o.shr(d, a, I(self.count())),
            16 => o.sar(d, a, I(self.count())),
            17 => o.shr(d, a, R(b)),
            18 => o.ror(d, a, I(self.count())),
            19 => o.mov(d, self.operand()),
            20 if word => o.zero_extend(d, a, narrower(width, self.below(3))),
            21 if word => o.sign_extend(d, a, narrower(width, self.below(3))),
            22 if word => o.select(d, a, b, self.register()),
            23 if word && guest == Guest::Arm => {
                let width_bits = 1 + self.below(u64::from(width.bits()) - 1) as u8;
                let lsb = self.below(u64::from(width.bits()) - u64::from(width_bits)) as u8;
                OpKind::Bfx {
                    dst: o.r(d),
                    src: o.r(a),
                    lsb,
                    width_bits,
                    sign_extend: self.below(2) == 1,
                    op_width: width,
                }
            }
            24 if word && guest == Guest::Arm => OpKind::Add {
                dst: o.r(d),
                src1: o.r(a),
                src2: SrcOperand::Shifted {
                    reg: o.r(b),
                    shift: [ShiftOp::Lsl, ShiftOp::Lsr, ShiftOp::Asr, ShiftOp::Ror]
                        [self.below(4) as usize],
                    amount: self.below(u64::from(width.bits())) as u8,
                },
                width,
                flags: FlagUpdate::None,
            },
            _ if word => o.bswap(d, a),
            _ => o.mov(d, R(a)),
        }
    }
}

fn narrower(width: OpWidth, choice: u64) -> OpWidth {
    match choice {
        0 => OpWidth::W8,
        1 => OpWidth::W16,
        _ if width == OpWidth::W64 => OpWidth::W32,
        _ => OpWidth::W16,
    }
}

#[test]
fn dense_scalar_code_matches_interpretation() {
    let mut fired = BTreeMap::<&'static str, usize>::new();
    for guest in Guest::ALL {
        for program in 0..PROGRAMS {
            let mut random = Random(SEED ^ program);
            let kinds: Vec<OpKind> = (0..OPERATIONS).map(|_| random.operation(guest)).collect();
            let original = function(&kinds);
            let mut optimized = original.clone();
            let mut rules = Vec::new();
            // Later runs rewrite what the first one left.
            for _ in 0..3 {
                simplify_scalars_with(&mut optimized, &mut |rule| rules.push(rule));
            }
            for rule in &rules {
                *fired.entry(rule).or_default() += 1;
            }
            for _ in 0..4 {
                let inputs = std::array::from_fn(|_| match random.below(3) {
                    0 => random.next(),
                    _ => BOUNDARIES[random.below(BOUNDARIES.len() as u64) as usize],
                });
                let expected = execute(guest, &original, inputs);
                let actual = execute(guest, &optimized, inputs);
                assert_eq!(
                    actual,
                    expected,
                    "{guest:?} seed {SEED:#x} program {program} inputs {inputs:x?} {rules:?}\n\
                     {kinds:#?}\nbecame\n{:#?}",
                    optimized.blocks[0]
                        .ops
                        .iter()
                        .map(|op| &op.kind)
                        .collect::<Vec<_>>()
                );
            }
        }
    }
    println!("{fired:#?}");
    assert!(fired.len() > 40, "{} rules fired", fired.len());
}
