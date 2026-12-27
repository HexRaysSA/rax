//! Tests of accesses that share one translation.
//!
//! The blocks here consist mostly of accesses at small distances from a few
//! base registers, which the compiler groups into windows. The bases lie next
//! to page boundaries, read-only and unmapped pages and the code, so that a
//! window is missing in some rounds of a loop and its accesses have to behave
//! as if each had its own check.

use super::differential::{Random, check, grow_block, profiles, randomize, start};
use super::env::{CODE, RAM_BASE, RAM_SIZE, READ_ONLY, TestEnv};
use rax_core::guest::Aarch32Isa;
use rax_model_arm::aarch32::profile::Aarch32CoreProfile;

const SELF: u32 = 0xeaff_fffe; // b .

/// The registers that hold addresses.
pub(super) const BASES: [u32; 4] = [8, 9, 10, 13];

/// A base address next to something that ends a window.
pub(super) fn base_address(random: &mut Random) -> u32 {
    let near = match random.below(8) {
        0 => READ_ONLY,
        1 => RAM_BASE + RAM_SIZE,
        2 => RAM_BASE,
        // Data after the code, in its page.
        3 => CODE + 0x800,
        _ => RAM_BASE + (2 + random.below(5)) * 0x1000,
    };
    let distance = if random.one_in(3) {
        random.below(64)
    } else {
        random.below(2048)
    };
    let address = if random.one_in(2) {
        near.wrapping_sub(distance)
    } else {
        near.wrapping_add(distance)
    };
    if random.one_in(6) {
        address
    } else {
        address & !7
    }
}

/// The offset of an access, mostly a multiple of `size` below 256.
fn offset(random: &mut Random, size: u32) -> u32 {
    let limit = if random.one_in(6) { 1024 } else { 128 };
    let offset = random.below(limit);
    if random.one_in(8) {
        offset
    } else {
        offset & !(size - 1)
    }
}

/// A load or a store with a base from [`BASES`].
fn access(random: &mut Random) -> u32 {
    let rn = random.pick(&BASES) << 16;
    let load = random.below(2) << 20;
    let up = u32::from(!random.one_in(4)) << 23;
    // Offset, pre-indexed or post-indexed.
    let index = random.pick(&[1 << 24, 1 << 24, 1 << 24, 1 << 24 | 1 << 21, 0]);
    let rt = random.below(8) << 12;
    match random.below(12) {
        0..=3 => {
            let byte = random.below(4) == 0;
            let offset = offset(random, if byte { 1 } else { 4 });
            0x0400_0000 | index | up | u32::from(byte) << 22 | load | rn | rt | offset
        }
        4 => {
            // Halfwords, signed bytes, and doublewords with an even register.
            let kind = random.pick(&[0xb0, 0xb0, 0xd0, 0xf0]);
            let is_dual = load == 0 && kind != 0xb0;
            let rt = if is_dual { rt & !(1 << 12) } else { rt };
            let offset = offset(random, if is_dual { 8 } else { 2 }) & 0xff;
            let fields = (offset & 0xf0) << 4 | offset & 15;
            1 << 22 | index | up | load | rn | rt | kind | fields
        }
        5 | 6 => {
            // LDM and STM in all four modes.
            let mode = random.below(4) << 23;
            let writeback = random.below(2) << 21;
            0x0800_0000 | mode | writeback | load | rn | 1 + random.below(255)
        }
        7 | 8 => {
            // VLDR and VSTR.
            let double = random.below(2);
            let offset = offset(random, 4) >> 2 & 0xff;
            0x0d00_0a00
                | up
                | random.below(2) << 22
                | load
                | rn
                | random.below(16) << 12
                | double << 8
                | offset
        }
        9 => {
            // VLDM and VSTM of up to eight doublewords, with writeback.
            let count = 1 + random.below(8);
            0x0ca0_0b00 | load | rn | random.below(8) << 12 | count << 1
        }
        10 => {
            // VLD1-VLD4 and VST1-VST4 of whole registers.
            let layout = random.pick(&[0b0111, 0b1010, 0b0110, 0b0010, 0b1000, 0b0100, 0b0000]);
            let size = random.below(3);
            let writeback = random.pick(&[15, 13]);
            0xf400_0000
                | load << 1
                | rn
                | random.below(8) << 13
                | layout << 8
                | size << 6
                | writeback
        }
        _ => {
            // One word to one lane, or a word to all lanes.
            let writeback = random.pick(&[15, 13]);
            let fields = if load != 0 && random.one_in(2) {
                0x0c80
            } else {
                0x0800 | random.below(2) << 7
            };
            0xf480_0000 | load << 1 | rn | random.below(16) << 12 | fields | writeback
        }
    }
}

/// An instruction that changes a base, the flags or the way the block goes
/// on.
fn other(random: &mut Random) -> u32 {
    let base = random.pick(&BASES);
    let data = random.below(8);
    match random.below(16) {
        // add and sub base, base, #imm; mov base, base
        0 | 1 => 0x0280_0000 | base << 16 | base << 12 | random.below(256),
        2 => 0x0240_0000 | base << 16 | base << 12 | random.below(256),
        3 => 0x01a0_0000 | base << 12 | random.pick(&BASES),
        // The base becomes a constant.
        4 => {
            let address = RAM_BASE + 0x2000 + random.below(0x1100);
            0x0300_0000 | (address >> 12 & 15) << 16 | base << 12 | address & 0xfff
        }
        5 => 0x0340_0000 | base << 12 | RAM_BASE >> 16,
        // ldr rt, [pc, #imm]
        6 => 0x059f_0000 | data << 12 | random.below(64) << 2,
        // subs, adcs and cmp
        7 => 0x0250_0000 | data << 16 | data << 12 | random.below(4),
        8 => 0x00b0_0000 | data << 16 | data << 12 | random.below(8),
        9 => 0x0350_0000 | data << 16 | random.below(4),
        // vadd.f32 s, vadd.f64 d and vadd.f32 q
        10 => 0x0e30_0a00 | random.below(8) << 12 | random.below(8) << 16 | random.below(8),
        11 => 0x0e30_0b00 | random.below(8) << 12 | random.below(8) << 16 | random.below(8),
        12 => {
            let [d, n, m] = [(); 3].map(|()| random.below(4) * 2);
            0xf200_0d40 | n << 16 | d << 12 | m
        }
        // A write to TPIDRURW runs in the interpreter.
        13 => 0x0e0d_0f50 | data << 12,
        // ldrex, strex and clrex
        14 => match random.below(3) {
            0 => 0x0190_0f9f | base << 16 | data << 12,
            1 => 0x0180_0f90 | base << 16 | data << 12 | (data + 1) % 8,
            _ => 0xf57f_f01f,
        },
        // The base changes to a value from memory or to one that is unknown.
        _ => 0x0080_0000 | base << 16 | base << 12 | data,
    }
}

pub(super) fn instruction(random: &mut Random) -> u32 {
    let word = if random.one_in(3) {
        other(random)
    } else {
        access(random)
    };
    if word >> 28 != 0 {
        return word;
    }
    let condition = if random.one_in(5) {
        random.below(14)
    } else {
        14
    };
    condition << 28 | word
}

#[test]
fn accesses_with_common_bases_match_the_interpreter() {
    const SEED: u64 = 0xa32_71d0;
    println!("seed {SEED:#x}");
    let mut random = Random::new(SEED);
    let (mut native, mut callouts) = (0, 0);
    for case in 0..12_000 {
        let profile = random.pick(&profiles());
        let mut env = start(profile, &mut random);
        for base in BASES {
            env.cpu.regs[base as usize] = base_address(&mut random);
        }
        env.cpu.regs[13] &= !3;
        for data in 0..8 {
            // Small values, because some are added to a base.
            env.cpu.regs[data] = random.below(64);
        }
        env.cpu.regs[12] = 1 + random.below(6);
        let count = 4 + random.below(20) as usize;
        let mut candidate = || instruction(&mut random).to_le_bytes().to_vec();
        // Some blocks fault in their first round, the others at most later.
        let mut code = if case % 4 == 0 {
            (0..count).flat_map(|_| candidate()).collect()
        } else {
            grow_block(&env, count, candidate)
        };
        // subs r12, r12, #1; bne start.
        let back = 0x00ff_ffff & (-(count as i32) - 3) as u32;
        for word in [0xe25c_c001, 0x1a00_0000 | back, SELF] {
            code.extend(word.to_le_bytes());
        }
        env.load(CODE, &code);
        let budget = 1 + random.below(6 * count as u32);
        let stats = check(&env, budget, &|| {
            let words: Vec<u32> = code
                .chunks_exact(4)
                .map(|bytes| u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
                .collect();
            format!(
                "case {case}: {:?} budget {budget} {words:#010x?}",
                profile.isa
            )
        });
        native += stats.native_instructions;
        callouts += stats.callouts;
    }
    println!("{native} instructions ran natively, {callouts} in callouts");
    assert!(native > 200_000);
}

/// A loop over records in several pages: the window is missing where a record
/// crosses into the next page and where a page has no translation yet.
#[test]
fn a_walk_over_pages_misses_only_at_their_ends() {
    walk_over_pages(RAM_BASE);
}

/// Address zero follows the last address, and is in another page.
#[test]
fn a_walk_goes_on_at_address_zero() {
    walk_over_pages(0xffff_d000);
}

fn walk_over_pages(ram: u32) {
    let mut env = TestEnv::with_profile(Aarch32CoreProfile::for_isa(Aarch32Isa::V7A));
    randomize(&mut env, &mut Random::new(0xa32_71d1));
    env.move_ram(ram);
    env.load_words(
        ram,
        &[
            0xe898_000e, // loop: ldm r8, {r1, r2, r3}
            0xe588_1014, // str r1, [r8, #20]
            0xe5d8_4007, // ldrb r4, [r8, #7]
            0xe1c8_20f8, // strd r2, r3, [r8, #8]
            0xed98_0b02, // vldr d0, [r8, #8]
            0xe288_801c, // add r8, r8, #28
            0xed08_0b07, // vstr d0, [r8, #-28]
            0xe080_0004, // add r0, r0, r4
            0xe25c_c001, // subs r12, r12, #1
            0x1aff_fff5, // bne loop
            SELF,
        ],
    );
    env.cpu.regs[8] = ram + 0x1000;
    env.cpu.regs[12] = 700;
    let stats = check(&env, 7005, &|| {
        format!("a walk over five pages from {ram:#x}")
    });
    assert!(stats.native_instructions > 6900, "{stats:?}");
    // One round for each boundary runs its accesses with single checks. Two
    // of them cross the boundary.
    assert!(stats.system <= 8, "{stats:?}");
    assert_eq!(stats.callouts, 0, "{stats:?}");
    // Reads and writes of the pages.
    assert!(stats.fills <= 12, "{stats:?}");
}
