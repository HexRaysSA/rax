//! Tests of the copies of extension registers in host registers.
//!
//! The programs work on a few extension registers through all of their S, D
//! and Q views, so that almost every write ends the copy of another view.
//! They have a loop in a loop, a path around a block, conditional
//! instructions, accesses that call the runtime or fault, and callouts. The
//! budget ends at any instruction.

use super::differential::{Random, check, grow_block, interpret, profiles, start};
use super::env::{CODE, RAM_BASE, RAM_SIZE, READ_ONLY};

const SELF: u32 = 0xeaff_fffe; // b .

/// The layouts of VLD4, VLD3 and VLD2, and of the stores. All but the VLD2 of
/// Q registers come with D registers next to each other and with every second
/// one.
const STRUCTURES: [u32; 7] = [0b0000, 0b0001, 0b0100, 0b0101, 0b1000, 0b1001, 0b0011];

/// The fields `Vd:D` for bits 12-15 and 22, of one of eight registers: the
/// D0-D3 and D16-D19 of a vector instruction, or S0-S7.
fn destination(random: &mut Random, is_single: bool, is_quad: bool) -> u32 {
    let (register, bit) = register(random, is_single, is_quad);
    register << 12 | bit << 22
}

fn first_operand(random: &mut Random, is_single: bool, is_quad: bool) -> u32 {
    let (register, bit) = register(random, is_single, is_quad);
    register << 16 | bit << 7
}

fn second_operand(random: &mut Random, is_single: bool, is_quad: bool) -> u32 {
    let (register, bit) = register(random, is_single, is_quad);
    register | bit << 5
}

/// The four-bit field and the extra bit of a register number.
fn register(random: &mut Random, is_single: bool, is_quad: bool) -> (u32, u32) {
    let low = random.below(4) & if is_quad { 2 } else { 3 };
    // The upper half of the file has no S registers.
    let is_upper = is_single || random.one_in(4);
    (low, u32::from(is_upper && random.one_in(2)))
}

/// A scalar operation, or a transfer between register files.
fn scalar(random: &mut Random) -> u32 {
    let is_single = random.one_in(2);
    let size = if is_single { 0x0a00 } else { 0x0b00 };
    let d = destination(random, is_single, false);
    let n = first_operand(random, is_single, false);
    let m = second_operand(random, is_single, false);
    let core = random.below(8) << 12;
    match random.below(16) {
        // VMLA, VMLS, VNMLA, VNMLS, VMUL, VNMUL, VADD, VSUB, VDIV
        0..=5 => {
            let op = random.pick(&[
                0x0e00_0000,
                0x0e00_0040,
                0x0e10_0000,
                0x0e10_0040,
                0x0e20_0000,
                0x0e20_0040,
                0x0e30_0000,
                0x0e30_0040,
                0x0e80_0000,
            ]);
            op | size | d | n | m
        }
        // VFMA, VFMS, VFNMA, VFNMS
        6 => {
            let op = random.pick(&[0x0ea0_0000, 0x0ea0_0040, 0x0e90_0000, 0x0e90_0040]);
            op | size | d | n | m
        }
        // VMOV, VABS, VNEG, VSQRT
        7 => 0x0eb0_0040 | random.pick(&[0, 0x80, 0x1_0000, 0x1_0080]) | size | d | m,
        // VMOV of a constant
        8 => 0x0eb0_0000 | size | d | random.below(16) << 16 | random.below(16),
        // VCVT between the precisions
        9 => {
            0x0eb7_00c0
                | size
                | destination(random, !is_single, false)
                | second_operand(random, is_single, false)
        }
        // VCVT to and from an integer
        10 => {
            let kind = random.pick(&[0x0ebd_00c0, 0x0ebc_00c0, 0x0ebd_0040]);
            kind | size | destination(random, true, false) | m
        }
        11 => 0x0eb8_0040 | size | d | second_operand(random, true, false) | random.below(2) << 7,
        // VCMP, and VMRS of the flags
        12 if random.one_in(2) => 0x0ef1_fa10,
        12 => 0x0eb4_0040 | size | d | m,
        // VMOV between one word and a core register
        13 => 0x0e00_0a10 | random.below(2) << 20 | first_operand(random, true, false) | core,
        // VMOV between a doubleword and two core registers
        14 => {
            let second = (random.below(7) + 1) << 16;
            0x0c40_0b10 | random.below(2) << 20 | second | core | m
        }
        // VMOV of a word, a halfword or a byte in a doubleword
        _ => {
            let load = random.below(2) << 20;
            let word = 0x0e00_0b10 | load | first_operand(random, false, false) | core;
            match random.below(3) {
                0 => word | random.below(2) << 21,
                1 => word | 0x20 | random.below(2) << 6 | random.below(2) << 21,
                _ => word | 0x0040_0000 | random.below(4) << 5 | random.below(2) << 21,
            }
        }
    }
}

/// An operation of a later extension. Some of them use host registers for
/// intermediate results that otherwise have copies.
fn extension(random: &mut Random) -> u32 {
    if random.one_in(4) {
        // VRINTA, VCVTA
        let is_single = random.one_in(2);
        let size = if is_single { 0x0a00 } else { 0x0b00 };
        let m = second_operand(random, is_single, false);
        return if random.one_in(2) {
            0xfeb8_0040 | size | destination(random, is_single, false) | m
        } else {
            0xfebc_0040 | size | destination(random, true, false) | m | random.below(2) << 7
        };
    }
    // VDOT, VMMLA, VSDOT, VSMMLA, VUMMLA, VUSMMLA, VCMLA
    let sum = random.pick(&[
        0xfc00_0d00,
        0xfc00_0c40,
        0xfc20_0d00,
        0xfc20_0c40,
        0xfc20_0c50,
        0xfca0_0c40,
        0xfcb0_0800,
    ]);
    // VRINTA, VCVTA
    let rounding = random.pick(&[0xf3ba_0500, 0xf3bb_0000]);
    let is_quad = sum & 0x40 != 0 || random.one_in(2);
    let fields = u32::from(is_quad) << 6
        | destination(random, false, is_quad)
        | second_operand(random, false, is_quad);
    if random.one_in(4) {
        rounding | fields
    } else {
        sum | fields | first_operand(random, false, is_quad)
    }
}

/// An Advanced SIMD data-processing operation of any class.
fn vector(random: &mut Random) -> u32 {
    if random.one_in(5) {
        return extension(random);
    }
    let is_quad = random.one_in(2);
    // Without the register fields and Q.
    let other = random.word() & 0x01b0_0f10;
    0xf200_0000
        | other
        | u32::from(is_quad) << 6
        | destination(random, false, is_quad)
        | first_operand(random, false, is_quad)
        | second_operand(random, false, is_quad)
}

/// A transfer between extension registers and memory at R8 or R9, which some of
/// them move.
fn transfer(random: &mut Random) -> u32 {
    let load = random.below(2);
    let rn = random.pick(&[8, 9]) << 16;
    let moves = random.one_in(3);
    match random.below(4) {
        0 | 1 => {
            let is_single = random.one_in(2);
            let size = if is_single { 0x0a00 } else { 0x0b00 };
            let (kind, words) = if random.one_in(2) {
                // VLDR and VSTR
                (0xed80_0000, random.below(32))
            } else {
                // VLDM and VSTM of lists that also start with an odd word
                let words = 1 + random.below(9);
                let words = if is_single { words } else { words * 2 };
                (0xec80_0000 | u32::from(moves) << 21, words)
            };
            kind | size | load << 20 | rn | destination(random, is_single, false) | words
        }
        // VLD1-VLD4 and VST1-VST4 of registers
        2 => {
            let layout = if random.one_in(3) {
                random.pick(&[0b0111, 0b1010, 0b0110, 0b0010])
            } else {
                random.pick(&STRUCTURES)
            };
            0xf400_0000
                | load << 21
                | rn
                | destination(random, false, false)
                | layout << 8
                | random.below(3) << 6
                | if moves { 13 } else { 15 }
        }
        // of one lane or all lanes
        _ => {
            let fields = match random.below(4) {
                0 => 0x0c80 | random.below(2) << 5,
                1 => 0x0800 | random.below(2) << 7,
                2 => 0x0400 | random.below(4) << 6,
                _ => random.below(8) << 5,
            };
            let load = load | u32::from(fields & 0x0c00 == 0x0c00);
            0xf480_0000 | load << 21 | rn | destination(random, false, false) | fields | 15
        }
    }
}

fn instruction(random: &mut Random) -> u32 {
    let word = match random.below(16) {
        0..=6 => scalar(random),
        7..=11 => vector(random),
        12..=14 => transfer(random),
        // A write to TPIDRURW runs in the interpreter.
        _ if random.one_in(3) => 0x0e0d_0f50 | random.below(8) << 12,
        // subs rt, rt, #1
        _ => {
            let data = random.below(8);
            0x0250_0001 | data << 16 | data << 12
        }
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

/// Puts `body` into a loop with another loop and two branches around a part.
fn with_loops(body: &[u32], random: &mut Random) -> Vec<u32> {
    let mut cuts = [(); 4].map(|()| random.below(body.len() as u32 + 1) as usize);
    cuts.sort_unstable();
    // BNE
    let branch = |from: usize, to: usize| {
        let offset = to as i32 - from as i32 - 2;
        0x1a00_0000 | offset as u32 & 0x00ff_ffff
    };
    let mut code = body[..cuts[0]].to_vec();
    code.push(0xe3a0_b001 + random.below(3)); // mov r11, #count
    let inner = code.len();
    code.extend(&body[cuts[0]..cuts[1]]);
    code.push(0xe25b_b001); // subs r11, r11, #1
    code.push(branch(code.len(), inner));
    let after = code.len() + 4 + (cuts[3] - cuts[1]);
    code.push(0xe31c_0001); // tst r12, #1
    code.push(branch(code.len(), after));
    code.extend(&body[cuts[1]..cuts[2]]);
    code.push(0xe31c_0002); // tst r12, #2
    code.push(branch(code.len(), after));
    code.extend(&body[cuts[2]..]);
    code.push(0xe25c_c001); // subs r12, r12, #1
    code.push(branch(code.len(), 0));
    code.push(SELF);
    code
}

#[test]
fn structures_of_every_layout_match_the_interpreter() {
    const SEED: u64 = 0xa32_57c7;
    println!("seed {SEED:#x}");
    let mut random = Random::new(SEED);
    let profile = profiles()[0];
    for layout in STRUCTURES {
        for size in 0..3 {
            for (load, case) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let mut env = start(profile, &mut random);
                env.enable_extensions();
                // The addresses are not aligned.
                env.cpu.cp15.sctlr.set_a(false);
                env.cpu.regs[8] = RAM_BASE + 0x2000 + random.below(64);
                env.cpu.regs[9] = RAM_BASE + 0x3000;
                let first = case << 22 | random.below(8) << 12;
                let code = [
                    // vld or vst {..}, [r8]!
                    0xf400_000d | load << 21 | 8 << 16 | first | layout << 8 | size << 6,
                    // vst1.8 {d0-d3}, [r9]!, and the same for the others
                    0xf409_020d,
                    0xf409_420d,
                    0xf409_820d,
                    0xf409_c20d,
                    0xf449_020d,
                    0xf449_420d,
                    0xf449_820d,
                    0xf449_c20d,
                    SELF,
                ];
                env.load_words(CODE, &code);
                let stats = check(&env, code.len() as u32, &|| format!("{:#010x}", code[0]));
                assert_eq!(stats.native_instructions, code.len() as u64);
                assert_eq!(stats.callouts + stats.helpers, 0, "{:#010x}", code[0]);
            }
        }
    }
}

/// With SCTLR.A, an element has to be aligned to its size, also where the
/// encoding asks for no alignment.
#[test]
fn elements_with_alignment_checks_match_the_interpreter() {
    const SEED: u64 = 0xa32_a119;
    println!("seed {SEED:#x}");
    let mut random = Random::new(SEED);
    // vld or vst {..}, [r8]!, of D8 and the registers behind it
    let mut words = Vec::new();
    for load in 0..2 {
        let layouts = STRUCTURES.iter().chain(&[0b0111, 0b1010, 0b0110, 0b0010]);
        for (&layout, fields) in layouts.flat_map(|layout| (0..16).map(move |f| (layout, f))) {
            words.push(0xf408_800d | load << 21 | layout << 8 | fields << 4);
        }
        for (streams, fields) in (0..12).flat_map(|s| (0..16).map(move |f| (s, f))) {
            words.push(0xf488_800d | load << 21 | streams << 8 | fields << 4);
        }
    }
    for (streams, fields) in (0..4).flat_map(|s| (0..16).map(move |f| (s, f))) {
        words.push(0xf4a8_8c0d | streams << 8 | fields << 4);
    }
    let (mut native, mut faults) = (0, 0);
    for word in words {
        for offset in [0, 1, 2, 4, 8] {
            let mut env = start(profiles()[random.below(2) as usize], &mut random);
            env.cpu.cp15.sctlr.set_a(true);
            env.cpu.regs[8] = RAM_BASE + 0x2000 + offset;
            env.load_words(CODE, &[word, SELF]);
            let stats = check(&env, 2, &|| format!("{word:#010x} at {offset}"));
            native += stats.native_instructions;
            interpret(&mut env, 1);
            let event = env.event.as_deref().unwrap_or_default();
            faults += u32::from(event.contains("Unaligned"));
        }
    }
    println!("{native} instructions ran natively, {faults} accesses faulted");
    assert!(native > 2_000 && faults > 800, "{native} {faults}");
}

#[test]
fn overlapping_registers_in_loops_match_the_interpreter() {
    const SEED: u64 = 0xa32_c0b1;
    println!("seed {SEED:#x}");
    let mut random = Random::new(SEED);
    let (mut native, mut callouts) = (0, 0);
    for case in 0..12_000 {
        let profile = random.pick(&profiles()[..4]);
        let mut env = start(profile, &mut random);
        env.enable_extensions();
        for base in [8, 9] {
            let page = RAM_BASE + (2 + random.below(5)) * 0x1000;
            env.cpu.regs[base] = page - random.below(48) * 4;
        }
        env.cpu.regs[12] = 1 + random.below(6);
        let count = 6 + random.below(24) as usize;
        let body = grow_block(&env, count, || {
            instruction(&mut random).to_le_bytes().to_vec()
        });
        let body: Vec<u32> = body
            .chunks_exact(4)
            .map(|bytes| u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
            .collect();
        let code = with_loops(&body, &mut random);
        env.load_words(CODE, &code);
        if random.one_in(4) {
            // The base gets to a page that has no memory or is read-only.
            let page = random.pick(&[READ_ONLY, RAM_BASE + RAM_SIZE]);
            env.cpu.regs[random.pick(&[8, 9])] = page - random.below(192) * 4;
        }
        let budget = 1 + random.below(8 * count as u32);
        let stats = check(&env, budget, &|| {
            format!(
                "case {case}: {:?} budget {budget} {code:#010x?}",
                profile.isa
            )
        });
        native += stats.native_instructions;
        callouts += stats.callouts;
    }
    println!("{native} instructions ran natively, {callouts} in callouts");
    assert!(native > 400_000);
}
