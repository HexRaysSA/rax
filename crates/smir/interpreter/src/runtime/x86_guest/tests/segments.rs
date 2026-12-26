//! Memory operands outside 64-bit mode: segment bases and offsets of 16 and 32
//! bits.

use rax_smir::ir::types::SourceArch;
use rax_smir::lift::x86_64::{X86_64Lifter, X86LiftMode};
use rax_smir::lift::{LiftContext, SmirLifter};

use super::encodings::{Lifted, PC, Rng};
use super::machine::{Config, GuestState, MEMORY_BASE, Outcome, compile, interpret};

/// Bytes up to the ModR/M byte and the value of ModRM.reg.
const LEGACY: [(&[u8], u8); 18] = [
    (&[0x0f, 0x28], 1),             // movaps xmm1, m128
    (&[0x0f, 0x29], 1),             // movaps m128, xmm1
    (&[0x0f, 0x10], 3),             // movups xmm3, m128
    (&[0x0f, 0x13], 3),             // movlps m64, xmm3
    (&[0x66, 0x0f, 0xfe], 2),       // paddd xmm2, m128
    (&[0xf3, 0x0f, 0x58], 4),       // addss xmm4, m32
    (&[0xf2, 0x0f, 0x2a], 4),       // cvtsi2sd xmm4, m32
    (&[0x66, 0x0f, 0x3a, 0x63], 1), // pcmpistri xmm1, m128, imm8
    (&[0x0f, 0x6f], 5),             // movq mm5, m64
    (&[0x0f, 0x7f], 5),             // movq m64, mm5
    (&[0x0f, 0xae], 3),             // stmxcsr m32
    (&[0xd9], 0),                   // fld m32
    (&[0xdd], 3),                   // fstp m64
    (&[0xdb], 5),                   // fld m80
    (&[0xd8], 1),                   // fmul m32
    (&[0xd9], 6),                   // fnstenv
    (&[0xdd], 4),                   // frstor
    (&[0xdd], 6),                   // fnsave
];

/// The same for instructions that need protected mode.
const PROTECTED: [(&[u8], u8); 5] = [
    (&[0xc5, 0xfc, 0x28], 1),             // vmovaps ymm1, m256
    (&[0xc5, 0xf4, 0x58], 1),             // vaddps ymm1, ymm1, m256
    (&[0x62, 0xf1, 0x7c, 0x48, 0x10], 1), // vmovups zmm1, m512
    (&[0x62, 0xf1, 0x7c, 0x48, 0x11], 1), // vmovups m512, zmm1
    (&[0x8f, 0xe9, 0x70, 0x90], 2),       // vprotb xmm2, m128, xmm1
];

/// Instructions with an operand at (E)DI.
const IMPLICIT: [&[u8]; 2] = [
    &[0x66, 0x0f, 0xf7, 0xca], // maskmovdqu xmm1, xmm2
    &[0x0f, 0xf7, 0xca],       // maskmovq mm1, mm2
];

/// Instructions of protected mode with their complete operands.
const COMPLETE: [&[u8]; 5] = [
    // vmaskmovdqu xmm1, xmm2
    &[0xc5, 0xf9, 0xf7, 0xca],
    // vpgatherdd ymm1, [ebx + 2 * ymm6 + 0x20], ymm2
    &[0xc4, 0xe2, 0x6d, 0x90, 0x4c, 0x73, 0x20],
    // vpscatterdd [ebx + 2 * zmm6 + 0x20]{k1}, zmm1
    &[0x62, 0xf2, 0x7d, 0x49, 0xa0, 0x4c, 0x73, 0x08],
    // vpcompressd [ebx + 0x20]{k1}, zmm1
    &[0x62, 0xf2, 0x7d, 0x49, 0x8b, 0x4b, 0x08],
    // vpexpandd zmm1{k1}, [ebx + 0x20]
    &[0x62, 0xf2, 0x7d, 0x49, 0x89, 0x4b, 0x08],
];

/// No override, then those of ES, CS, SS, DS, FS and GS.
const OVERRIDES: [&[u8]; 7] = [&[], &[0x26], &[0x2e], &[0x36], &[0x3e], &[0x64], &[0x65]];

const DISPLACEMENT: u8 = 0x20;

fn lift(bytes: &[u8], mode: X86LiftMode, segmented: bool) -> Lifted {
    let mut lifter = X86_64Lifter::strict();
    lifter.set_interpreter_frontiers(true);
    lifter.set_mode(mode);
    lifter.set_segmented_addressing(segmented);
    let mut context = LiftContext::new(SourceArch::X86_64);
    let result = lifter
        .lift_insn(PC, bytes, &mut context)
        .unwrap_or_else(|error| panic!("{bytes:02x?}: {error:?}"));
    Lifted {
        bytes: bytes[..result.bytes_consumed].to_vec(),
        ops: result.ops,
    }
}

/// Every instruction with every segment and several addressing forms.
fn instructions(mode: X86LiftMode) -> Vec<Lifted> {
    let is_mode32 = mode == X86LiftMode::Mode32;
    let complete = if is_mode32 { &COMPLETE[..] } else { &[] };
    let mut result = Vec::new();
    for insn in IMPLICIT.iter().chain(complete) {
        for prefix in OVERRIDES {
            let bytes = [prefix, insn].concat();
            result.push(lift(&bytes, mode, true));
        }
    }
    // R/M fields with an 8-bit displacement. In 32-bit addresses 4 is a SIB
    // byte.
    let forms = 0..8u8;
    let protected = if is_mode32 { &PROTECTED[..] } else { &[] };
    for &(opcode, reg) in LEGACY.iter().chain(protected) {
        for prefix in OVERRIDES {
            for rm in forms.clone() {
                let mut bytes = [prefix, opcode, &[0x40 | (reg << 3) | rm]].concat();
                if is_mode32 && rm == 4 {
                    bytes.push(0x73); // ebx + 2 * esi
                }
                bytes.extend([DISPLACEMENT, 0x0c]);
                result.push(lift(&bytes, mode, true));
            }
        }
    }
    result
}

/// A state whose segments and address registers lead into the test memory.
fn state(mode: X86LiftMode, rng: &mut Rng) -> GuestState {
    let mut state = GuestState::random(rng);
    state.segment_bases = std::array::from_fn(|_| MEMORY_BASE + 16 * rng.below(0x40));
    let offset_bits = if mode == X86LiftMode::Mode32 { 32 } else { 16 };
    for register in &mut state.gpr[..8] {
        let misalignment = if rng.one_in(8) { rng.below(16) } else { 0 };
        let offset = 16 * rng.below(0x40) + misalignment;
        // Bits above the address size have no influence.
        *register = (rng.next() << offset_bits) | offset;
    }
    // Indexes of the gather and the scatter.
    state.zmm[6] = std::array::from_fn(|_| rng.next() & 0x0000_01ff_0000_01ff);
    state
}

fn assert_equal(lifted: &Lifted, initial: &GuestState, expected: &Outcome, actual: &Outcome) {
    let equal = match (expected, actual) {
        (Outcome::Exited(expected), Outcome::Exited(actual)) => {
            // A store that restarts may have written a part of its operand.
            let mut actual = actual.clone();
            actual.memory.clone_from(&expected.memory);
            *expected == actual
        }
        (expected, actual) => expected == actual,
    };
    let text = match (expected, actual) {
        (Outcome::Completed(expected), Outcome::Completed(actual)) => expected.difference(actual),
        _ => format!("{expected:x?}\n{actual:x?}"),
    };
    assert!(
        equal,
        "{:02x?} bases {:x?} gpr {:x?}\n{text}",
        lifted.bytes,
        initial.segment_bases,
        &initial.gpr[..8]
    );
}

#[test]
fn segment_bases_and_narrow_offsets_apply_to_every_access() {
    let mut rng = Rng(0x7365_676d);
    let (mut completed, mut exited) = (0, 0);
    for mode in [X86LiftMode::Mode16, X86LiftMode::Mode32] {
        for lifted in instructions(mode) {
            for helper_only in [false, true] {
                let config = Config {
                    helper_only,
                    mode32: true,
                    ..Config::default()
                };
                let compiled = compile(&lifted.ops, config).expect("vector code");
                assert_eq!(
                    compiled.stats.helper != 0,
                    helper_only,
                    "{:02x?}",
                    lifted.bytes
                );
                for tlb in [false, true] {
                    let initial = state(mode, &mut rng);
                    let expected = interpret(&lifted.ops, &initial);
                    match expected {
                        Outcome::Completed(_) => completed += 1,
                        Outcome::Exited(_) => exited += 1,
                    }
                    let actual = compiled.run(&initial, tlb);
                    assert_equal(&lifted, &initial, &expected, &actual);
                }
            }
        }
    }
    println!("{completed} completed, {exited} exited");
    assert!(completed > 4 * exited && completed > 5_000);
}

/// Each byte of a MASKMOVDQU operand has an offset of its own that wraps at the
/// address size, also without segment bases.
#[test]
fn offsets_of_masked_bytes_wrap() {
    let mut rng = Rng(0x7365_676d);
    let (mut completed, mut exited) = (0, 0);
    // Segment prefix and whether the lifter adds the bases of all segments.
    let flat: &[u8] = &[];
    for (mode, segment, segmented) in [
        (X86LiftMode::Mode16, flat, true),
        (X86LiftMode::Mode32, flat, true),
        (X86LiftMode::Mode32, flat, false),
        (X86LiftMode::Mode64, flat, false),
        (X86LiftMode::Mode64, &[0x64], false),
    ] {
        // The address-size prefix selects the other one of the two sizes.
        for (address_size, prefix) in [(false, &[][..]), (true, &[0x67])] {
            let offset_bits = match (mode, address_size) {
                (X86LiftMode::Mode16, false) | (X86LiftMode::Mode32, true) => 16,
                (X86LiftMode::Mode64, false) => 64,
                _ => 32,
            };
            let has_base = segmented || !segment.is_empty();
            // Linear addresses outside 64-bit mode wrap at 32 bits as well, so
            // there the wrap of a 32-bit offset has no effect.
            let can_wrap = has_base
                && (offset_bits == 16 || (offset_bits == 32 && mode == X86LiftMode::Mode64));
            for insn in IMPLICIT {
                let lifted = lift(&[segment, prefix, insn].concat(), mode, segmented);
                let config = Config {
                    mode32: mode != X86LiftMode::Mode64,
                    ..Config::default()
                };
                let compiled = compile(&lifted.ops, config).expect("vector code");
                assert_eq!(compiled.stats.helper, 0, "{:02x?}", lifted.bytes);
                for round in 0..200 {
                    let mut initial = state(mode, &mut rng);
                    let offset = if can_wrap && round % 2 == 0 {
                        // The operand starts inside the test memory.
                        let offset = (1u64 << offset_bits) - rng.below(24);
                        let base = (MEMORY_BASE + 0x100).wrapping_sub(offset);
                        initial.segment_bases = [base; 6];
                        offset
                    } else if has_base {
                        rng.below(0x800)
                    } else {
                        initial.segment_bases = [0; 6];
                        MEMORY_BASE + rng.below(0x800)
                    };
                    let garbage = if offset_bits < 64 {
                        rng.next() << offset_bits
                    } else {
                        0
                    };
                    let mask = u64::MAX >> (64 - offset_bits);
                    initial.gpr[7] = (offset & mask) | garbage;
                    let expected = interpret(&lifted.ops, &initial);
                    match expected {
                        Outcome::Completed(_) => completed += 1,
                        Outcome::Exited(_) => exited += 1,
                    }
                    let actual = compiled.run(&initial, rng.one_in(2));
                    assert_equal(&lifted, &initial, &expected, &actual);
                }
            }
        }
    }
    println!("{completed} completed, {exited} exited");
    assert!(completed > 1_500 && exited > 300);
}

/// Bit 32 of the sum of base and offset is not a part of the address.
#[test]
fn linear_addresses_have_32_bits() {
    let mut rng = Rng(0x7365_676d);
    for mode in [X86LiftMode::Mode16, X86LiftMode::Mode32] {
        for lifted in instructions(mode) {
            let config = Config {
                mode32: true,
                ..Config::default()
            };
            let compiled = compile(&lifted.ops, config).expect("vector code");
            let initial = state(mode, &mut rng);
            let expected = interpret(&lifted.ops, &initial);
            let mut wrapping = initial.clone();
            for base in &mut wrapping.segment_bases {
                *base += 1 << 32;
            }
            let mut actual = compiled.run(&wrapping, true);
            let (Outcome::Completed(state) | Outcome::Exited(state)) = &mut actual;
            state.segment_bases = initial.segment_bases;
            assert_equal(&lifted, &initial, &expected, &actual);
        }
    }
}
