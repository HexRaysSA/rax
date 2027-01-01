//! Tests of the condition flags next to instructions that seldom have to do with them.
//!
//! The programs of [`flags`](super::flags) have comparisons, sums and accesses. Between
//! those, the programs here have instructions of all other kinds: saturating, parallel and
//! long arithmetic, bit fields, divisions, `SEL`, writes of the status register, exclusive
//! and multiple accesses, barriers, and moves and arithmetic of the extension registers. On
//! an x86-64 host, the code of most of them changes the flags of the host. Some write only
//! Q or GE, and others replace a part of the flags or all of them.

use super::differential::Random;
use super::flags::{
    BASE, Item, a32, access, comparison, coprocessor, operation, reader, register, run_programs,
    t16, t32,
};
use super::page_loops::Set;

/// Two different registers.
fn pair(random: &mut Random) -> (u32, u32) {
    const REGISTERS: [u32; 5] = [0, 1, 2, 8, 9];
    let first = random.below(5);
    let second = (first + 1 + random.below(4)) % 5;
    (REGISTERS[first as usize], REGISTERS[second as usize])
}

/// A VFP instruction on S0 to S3, or a move between them and a core register.
fn float_instruction(random: &mut Random, set: Set) -> Vec<u8> {
    let rt = register(random);
    let word = random.pick(&[
        // vadd.f32, vmul.f32 and vdiv.f32 s0, s1, s2
        0x0e30_0a81,
        0x0e20_0a81,
        0x0e80_0a81,
        // vcvt.s32.f32 s2, s1 and vsqrt.f32 s1, s2
        0x0ebd_1ae0,
        0x0ef1_0ac1,
        // vmov s1, rt and vmov rt, s2
        0x0e00_0a90 | rt << 12,
        0x0e11_0a10 | rt << 12,
        // vmrs rt, fpscr
        0x0ef1_0a10 | rt << 12,
        // mrc p15, 0, rt, c13, c0, 2
        0x0e1d_0f50 | rt << 12,
    ]);
    coprocessor(set, word)
}

/// An instruction with core registers that is not in the programs of the other module.
fn neighbor(random: &mut Random, set: Set) -> Vec<u8> {
    let (rd, other) = pair(random);
    let (rn, rm) = (register(random), register(random));
    let (low_bit, width) = (random.below(24), random.below(8));
    match set {
        Set::A32 => a32(match random.below(17) {
            // qadd, qsub, qdadd and qdsub
            0 => 0xe100_0050 | random.below(4) << 21 | rn << 16 | rd << 12 | rm,
            // ssat and usat with a shift
            1 => {
                let signed = random.below(2) << 22;
                0xe6a0_0010 | signed | low_bit << 16 | rd << 12 | width << 7 | rm
            }
            // smlabb
            2 => 0xe100_0080 | rd << 16 | other << 12 | rm << 8 | rn,
            // sadd8, uadd8, usub16 and sasx, which set GE
            3 | 4 => {
                let kind = random.pick(&[0x0010_0090, 0x0050_0090, 0x0050_0070, 0x0010_0030]);
                0xe600_0f00 | kind | rn << 16 | rd << 12 | rm
            }
            5 => 0xe680_0fb0 | rn << 16 | rd << 12 | rm, // sel
            6 => 0xe16f_0f10 | rd << 12 | rm,            // clz
            // msr cpsr_f, cpsr_s and cpsr_fs
            7 => random.pick(&[0xe128_f000, 0xe124_f000, 0xe12c_f000]) | rm,
            // msr cpsr_f, #constant, rotated right by 4
            8 => 0xe328_f200 | random.below(16),
            // umull, umlal, smull and smlal, some with flags
            9 | 10 => {
                let kind = random.below(4) << 21 | random.below(2) << 20;
                0xe080_0090 | kind | rd << 16 | other << 12 | rm << 8 | rn
            }
            11 => 0xe030_0090 | rd << 16 | other << 12 | rm << 8 | rn, // mlas
            12 => 0xe040_0090 | rd << 16 | other << 12 | rm << 8 | rn, // umaal
            13 => {
                let last = low_bit + width;
                0xe7c0_0010 | last << 16 | rd << 12 | low_bit << 7 | rn // bfi
            }
            14 => 0xe7e0_0050 | width << 16 | rd << 12 | low_bit << 7 | rn, // ubfx
            // ldm and stm of R0, R1 and R8
            15 => 0xe880_0103 | random.below(2) << 20 | BASE << 16,
            _ => random.pick(&[
                // dmb
                0xf57f_f05f,
                // ldrex rd, [base] and strex rd, other, [base]
                0xe190_0f9f | BASE << 16 | rd << 12,
                0xe180_0f90 | BASE << 16 | rd << 12 | other,
                // udiv
                0xe730_f010 | rd << 16 | rm << 8 | rn,
            ]),
        }),
        Set::T32 => {
            let low_field = (low_bit & 0x1c) << 10 | (low_bit & 3) << 6;
            match random.below(16) {
                0 => t32(0xfa80 | rn, 0xf080 | random.below(4) << 4 | rd << 8 | rm),
                1 => t32(
                    0xf300 | random.below(2) << 7 | rn,
                    low_field | rd << 8 | low_bit,
                ),
                2 => t32(0xfb10 | rn, other << 12 | rd << 8 | rm),
                3 | 4 => {
                    let (first, second) =
                        random.pick(&[(0xfa80, 0xf000), (0xfa80, 0xf040), (0xfad0, 0xf040)]);
                    t32(first | rn, second | rd << 8 | rm)
                }
                5 => t32(0xfaa0 | rn, 0xf080 | rd << 8 | rm),
                6 => t32(0xfab0 | rm, 0xf080 | rd << 8 | rm),
                // msr apsr_nzcvq, apsr_g and apsr_nzcvqg
                7 | 8 => t32(0xf380 | rm, random.pick(&[0x8800, 0x8400, 0x8c00])),
                // smull, umull, smlal and umlal
                9 => {
                    let kind = random.pick(&[0xfb80, 0xfba0, 0xfbc0, 0xfbe0]);
                    t32(kind | rn, rd << 12 | other << 8 | rm)
                }
                10 => t32(0xfb00 | rn, other << 12 | rd << 8 | rm),
                11 => t32(0xf360 | rn, low_field | rd << 8 | (low_bit + width)),
                12 => t32(0xf3c0 | rn, low_field | rd << 8 | width),
                // ldm and stm
                13 => t32(0xe880 | random.below(2) << 4 | BASE, 0x0103),
                14 => t32(0xe850 | BASE, rd << 12 | 0x0f00),
                _ => match random.below(3) {
                    0 => t32(0xf3bf, 0x8f5f),
                    1 => t32(0xe840 | BASE, other << 12 | rd << 8),
                    // rev rd, rm with low registers
                    _ => t16(0xba00 | random.below(8) << 3 | random.below(3)),
                },
            }
        }
    }
}

fn program(random: &mut Random, set: Set) -> Vec<Item> {
    let length = 4 + random.below(16) as usize;
    let items = (0..length).map(|index| match random.below(14) {
        0..=2 => Item::Code(comparison(random, set)),
        3 => Item::Code(operation(random, set, true)),
        4 | 5 => Item::Code(reader(random, set)),
        6..=8 => Item::Code(neighbor(random, set)),
        9 if random.one_in(2) => Item::Code(access(random, set)),
        9 | 10 => Item::Code(float_instruction(random, set)),
        _ => Item::Branch {
            condition: random.below(14),
            target: if random.one_in(2) {
                random.below(index as u32 + 1) as usize
            } else {
                index + 1 + random.below((length - index) as u32) as usize
            },
        },
    });
    let mut items: Vec<Item> = items.collect();
    items.push(Item::Branch {
        condition: 14,
        target: 0,
    });
    items
}

#[test]
fn a32_flags_stay_right_next_to_other_instructions() {
    let native = run_programs((Set::A32, 0xa32_f1a7, 6_000), program, |_, _| {});
    assert!(native > 200_000, "{native}");
}

#[test]
fn t32_flags_stay_right_next_to_other_instructions() {
    let native = run_programs((Set::T32, 0x732_f1a7, 6_000), program, |_, _| {});
    assert!(native > 200_000, "{native}");
}
