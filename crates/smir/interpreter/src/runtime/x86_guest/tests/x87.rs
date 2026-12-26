//! x87 instructions: which of them run without the operation helper, and which
//! leave the region because they raise #NM or #MF.

use rax_smir::ir::ops::{OpKind, X86X87ControlKind, X86X87DataKind};

use super::elements;
use super::encodings::{Lifted, Prefix, Rng, Template, templates};
use super::machine::{
    CR0_EM, CR0_MP, CR0_TS, Config, FSW_ES, GuestState, MEMORY_BASE, MEMORY_SIZE, Outcome, compile,
    interpret, take_helper_calls,
};

fn x87_templates() -> impl Iterator<Item = Template> {
    templates()
        .into_iter()
        .filter(|template| matches!(template.prefix, Prefix::X87(_)))
}

fn lift(template: &Template, rng: &mut Rng) -> Lifted {
    template
        .lift(rng)
        .unwrap_or_else(|| panic!("the lifter rejects {template:?}"))
}

/// Whether the instruction needs a register that is empty before it.
fn is_push(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::X86X87Data {
            kind: X86X87DataKind::LoadRegister
                | X86X87DataKind::LoadExtended
                | X86X87DataKind::LoadSingle
                | X86X87DataKind::LoadDouble
                | X86X87DataKind::LoadInt16
                | X86X87DataKind::LoadInt32
                | X86X87DataKind::LoadInt64
                | X86X87DataKind::LoadBcd
                | X86X87DataKind::LoadConstant(_)
                | X86X87DataKind::Extract,
            ..
        }
    )
}

fn has_kind(lifted: &Lifted, expected: X86X87DataKind) -> bool {
    lifted
        .ops
        .iter()
        .any(|op| matches!(op.kind, OpKind::X86X87Data { kind, .. } if kind == expected))
}

/// Set ST(`logical`) and its tag.
fn set_register(state: &mut GuestState, logical: u16, significand: u64, exponent: u16) {
    let x87 = &mut state.x87;
    let physical = usize::from((x87.status_word >> 11).wrapping_add(logical) & 7);
    x87.regs[physical][..8].copy_from_slice(&significand.to_le_bytes());
    x87.regs[physical][8..].copy_from_slice(&exponent.to_le_bytes());
    let tag = u16::from(significand == 0);
    x87.tag_word = x87.tag_word & !(3 << (2 * physical)) | tag << (2 * physical);
}

/// A state in which all registers, except that before the top for a push, and
/// the memory operand are normal numbers of a moderate size.
fn ordinary_state(lifted: &Lifted, rng: &mut Rng) -> GuestState {
    const EMPTY: u16 = 3;
    // Negative numbers as binary32 and binary64 and, at an offset that is a
    // multiple of eight, as an 80-bit number.
    const NUMBER: u64 = 0xbff1_2345_3f9e_4021;
    let mut state = GuestState::random(rng);
    state.cr0 &= !(CR0_EM | CR0_TS);
    let x87 = &mut state.x87;
    x87.control_word = if rng.one_in(2) { 0x037f } else { 0x027f };
    x87.status_word &= !FSW_ES;
    x87.tag_word = 0;
    for register in &mut x87.regs {
        let significand = rng.next() | (1 << 63);
        let exponent = (0x3ffc + rng.below(8) as u16) | (rng.next() as u16 & 0x8000);
        register[..8].copy_from_slice(&significand.to_le_bytes());
        register[8..].copy_from_slice(&exponent.to_le_bytes());
    }
    if lifted.ops.iter().any(|op| is_push(&op.kind)) {
        let new_top = (x87.status_word >> 11).wrapping_sub(1) & 7;
        x87.tag_word = EMPTY << (2 * new_top);
    }
    if has_kind(lifted, X86X87DataKind::SquareRoot) {
        set_register(&mut state, 0, rng.next() | (1 << 63), 0x4000);
    }
    for word in state.memory.chunks_exact_mut(8) {
        word.copy_from_slice(&NUMBER.to_le_bytes());
    }
    // Memory forms are [rbx + disp8].
    let displacement = lifted.bytes.get(2).copied().unwrap_or(0);
    state.gpr[3] = MEMORY_BASE + 0x800 - u64::from(displacement);
    state
}

/// The routines take ordinary operands without a helper call. Without this
/// test, a routine that always fails would go unnoticed, because the helper
/// gives the same results.
#[test]
fn routines_complete_ordinary_instructions() {
    let mut rng = Rng(0x7837);
    let mut instructions = 0;
    for template in x87_templates() {
        for _ in 0..50 {
            let lifted = lift(&template, &mut rng);
            let compiled = compile(&lifted.ops, Config::default()).expect("x87 code");
            if compiled.stats.helper != 0 {
                break;
            }
            // `FLD ST(7)` reads the register that the push needs empty.
            if lifted.bytes[..] == [0xd9, 0xc7] {
                break;
            }
            let initial = ordinary_state(&lifted, &mut rng);
            take_helper_calls();
            let actual = compiled.run(&initial, true);
            assert_eq!(take_helper_calls(), 0, "{:02x?} {initial:x?}", lifted.bytes);
            let expected = interpret(&lifted.ops, &initial);
            assert!(matches!(expected, Outcome::Completed(_)));
            assert!(expected == actual, "{:02x?} {initial:x?}", lifted.bytes);
            instructions += 1;
        }
    }
    println!("{instructions} x87 instructions without a helper call");
    assert!(instructions > 15_000);
}

/// A REX2 prefix adds a check for APX. It does not send the instruction to the
/// helper.
#[test]
fn a_rex2_prefix_needs_no_additional_helper_call() {
    let mut rng = Rng(0x7265_7832);
    for template in x87_templates() {
        for _ in 0..8 {
            let plain = lift(&template, &mut rng);
            let prefixed = elements::lift(&[&[0xd5, 0x00], &plain.bytes[..]].concat());
            assert!(
                matches!(prefixed.ops[0].kind, OpKind::X86RequireApx),
                "{:02x?}",
                prefixed.bytes
            );
            let initial = ordinary_state(&plain, &mut rng);
            let mut run = |lifted: &Lifted| {
                let compiled = compile(&lifted.ops, Config::default()).expect("x87 code");
                take_helper_calls();
                (compiled.run(&initial, true), take_helper_calls())
            };
            let expected = run(&plain);
            let actual = run(&prefixed);
            assert!(expected == actual, "{:02x?} {initial:x?}", prefixed.bytes);
            assert!(
                actual.0 == interpret(&prefixed.ops, &initial),
                "{:02x?} {initial:x?}",
                prefixed.bytes
            );
        }
    }
}

/// Functions of ST(0) and ST(1) with exponents around those at which their
/// results change, and with significands that give exact and halfway results.
#[test]
fn functions_match_the_interpreter_at_their_boundaries() {
    // FRNDINT, FSQRT, FSCALE, FPREM, FPREM1, FXTRACT, FXAM and FBSTP [rbx].
    const FUNCTIONS: [[u8; 2]; 8] = [
        [0xd9, 0xfc],
        [0xd9, 0xfa],
        [0xd9, 0xfd],
        [0xd9, 0xf8],
        [0xd9, 0xf5],
        [0xd9, 0xf4],
        [0xd9, 0xe5],
        [0xdf, 0x33],
    ];
    let mut rng = Rng(0x6675_6e63);
    for bytes in FUNCTIONS {
        let lifted = elements::lift(&bytes);
        let compiled = compile(&lifted.ops, Config::default()).expect("x87 code");
        let mut helper_calls = 0;
        const STATES: usize = 15_000;
        for _ in 0..STATES {
            let mut state = GuestState::random(&mut rng);
            state.cr0 &= !(CR0_EM | CR0_TS);
            state.gpr[3] = MEMORY_BASE + 0x800;
            state.x87.status_word &= !FSW_ES;
            state.x87.tag_word = 0xffff;
            // Rounding to nearest is the most frequent mode.
            let rounding = [0, 0, 0, 0, 0, 1, 2, 3][rng.below(8) as usize];
            let precision = [2, 3][rng.below(2) as usize];
            state.x87.control_word = 0x3f | precision << 8 | rounding << 10;
            let mut significand = || {
                let bits = match rng.below(4) {
                    0 => 0,
                    1 => u64::MAX << rng.below(64),
                    2 => 1 << rng.below(64) | rng.below(4),
                    _ => rng.next(),
                };
                bits | 1 << 63
            };
            let (first, second) = (significand(), significand());
            // Distances of FPREM and binary points of the conversions.
            let base = 0x3ffc + rng.below(8) as u16;
            let distance = rng.below(72) as u16;
            let mut sign = || (rng.next() as u16) & 0x8000;
            let (mut first_sign, second_sign) = (sign(), sign());
            if bytes == [0xd9, 0xfa] {
                first_sign = 0;
            }
            let second_exponent = base | second_sign;
            set_register(&mut state, 0, first, (base + distance - 3) | first_sign);
            set_register(&mut state, 1, second, second_exponent);
            let expected = interpret(&lifted.ops, &state);
            take_helper_calls();
            let actual = compiled.run(&state, true);
            helper_calls += take_helper_calls();
            let (Outcome::Completed(expected), Outcome::Completed(actual)) = (&expected, &actual)
            else {
                panic!("{bytes:02x?} left the region");
            };
            assert!(
                expected == actual,
                "{bytes:02x?} {:x?}\n{}",
                state.x87,
                expected.difference(actual)
            );
        }
        println!("{bytes:02x?}: {helper_calls} of {STATES} states need the helper");
        assert!(helper_calls < STATES / 2, "{bytes:02x?}");
    }
}

/// Both formats of the environment and of the complete state, for every value of
/// TOP in the state and in memory.
#[test]
fn state_images_match_the_interpreter() {
    // FLDENV, FNSTENV, FRSTOR and FNSAVE [rbx] with 32-bit and 16-bit operands.
    const INSTRUCTIONS: [&[u8]; 8] = [
        &[0xd9, 0x23],
        &[0x66, 0xd9, 0x23],
        &[0xd9, 0x33],
        &[0x66, 0xd9, 0x33],
        &[0xdd, 0x23],
        &[0x66, 0xdd, 0x23],
        &[0xdd, 0x33],
        &[0x66, 0xdd, 0x33],
    ];
    let mut rng = Rng(0x696d_6167);
    for bytes in INSTRUCTIONS {
        let lifted = elements::lift(bytes);
        let compiled = compile(&lifted.ops, Config::default()).expect("x87 code");
        assert_eq!(compiled.stats.helper, 0, "{bytes:02x?}");
        for state in 0..2_000 {
            let mut initial = GuestState::random(&mut rng);
            initial.cr0 &= !(CR0_EM | CR0_TS);
            initial.gpr[3] = MEMORY_BASE + 0x800 + rng.below(16);
            initial.x87.status_word &= !(FSW_ES | 7 << 11);
            initial.x87.status_word |= (state % 8) << 11;
            for register in &mut initial.x87.regs {
                *register = std::array::from_fn(|_| rng.next() as u8);
            }
            for word in initial.memory.chunks_exact_mut(8) {
                word.copy_from_slice(&rng.next().to_le_bytes());
            }
            let expected = interpret(&lifted.ops, &initial);
            take_helper_calls();
            let actual = compiled.run(&initial, true);
            assert_eq!(take_helper_calls(), 0, "{bytes:02x?}");
            let (Outcome::Completed(expected), Outcome::Completed(actual)) = (&expected, &actual)
            else {
                panic!("{bytes:02x?} left the region");
            };
            assert!(
                expected == actual,
                "{bytes:02x?} {:x?}\n{}",
                initial.x87,
                expected.difference(actual)
            );
        }
    }
}

/// An operand of which only the first part is accessible. The instruction leaves
/// the region and has written nothing.
#[test]
fn a_store_that_faults_late_writes_nothing() {
    // FSTP m80, FBSTP, and FNSTENV and FNSAVE with 32-bit and 16-bit operands,
    // each to [rbx], with the size of the operand.
    const INSTRUCTIONS: [(&[u8], u64); 6] = [
        (&[0xdb, 0x3b], 10),
        (&[0xdf, 0x33], 10),
        (&[0xd9, 0x33], 28),
        (&[0x66, 0xd9, 0x33], 14),
        (&[0xdd, 0x33], 108),
        (&[0x66, 0xdd, 0x33], 94),
    ];
    let mut rng = Rng(0x6c61_7465);
    for (bytes, length) in INSTRUCTIONS {
        let lifted = elements::lift(bytes);
        for helper_only in [false, true] {
            let config = Config {
                helper_only,
                ..Config::default()
            };
            let compiled = compile(&lifted.ops, config).expect("x87 code");
            for accessible in 0..=length {
                let mut initial = ordinary_state(&lifted, &mut rng);
                initial.gpr[3] = MEMORY_BASE + MEMORY_SIZE as u64 - accessible;
                let expected = interpret(&lifted.ops, &initial);
                assert_eq!(
                    matches!(expected, Outcome::Completed(_)),
                    accessible == length
                );
                let actual = compiled.run(&initial, rng.one_in(2));
                assert!(
                    expected == actual,
                    "{bytes:02x?} with {accessible} accessible bytes, helper {helper_only}"
                );
            }
        }
    }
}

/// Whether an x87 instruction raises #NM or #MF before it executes (Intel SDM
/// volume 1, section 8.3.12, and volume 3, section 2.5).
fn raises_before_execution(kind: &OpKind, cr0: u64, status: u16) -> bool {
    let pending = status & FSW_ES != 0;
    let waits = match kind {
        OpKind::X86X87Control { kind, .. } => match kind {
            // CR0.EM does not apply to FWAIT, and CR0.TS only with CR0.MP.
            X86X87ControlKind::Wait => {
                return pending || cr0 & (CR0_MP | CR0_TS) == CR0_MP | CR0_TS;
            }
            X86X87ControlKind::NoOperation { waits } => *waits,
            X86X87ControlKind::Init
            | X86X87ControlKind::ClearExceptions
            | X86X87ControlKind::StoreStatusAx
            | X86X87ControlKind::StoreStatusWord
            | X86X87ControlKind::StoreControlWord
            | X86X87ControlKind::StoreEnvironment(_)
            | X86X87ControlKind::SaveState(_) => false,
            _ => true,
        },
        _ => true,
    };
    cr0 & (CR0_EM | CR0_TS) != 0 || (waits && pending)
}

/// CR0.EM and CR0.TS raise #NM for every x87 instruction except FWAIT. A
/// pending exception raises #MF for the instructions that wait for it.
#[test]
fn unavailable_instructions_leave_the_region() {
    let mut rng = Rng(0x7837);
    let cases = [
        (CR0_MP | CR0_TS, 0),
        (CR0_TS, 0),
        (CR0_MP | CR0_EM, 0),
        (CR0_MP, FSW_ES),
        (0, FSW_ES),
        (0, 0),
    ];
    for template in x87_templates() {
        let lifted = lift(&template, &mut rng);
        for (cr0, status) in cases {
            let mut initial = ordinary_state(&lifted, &mut rng);
            initial.cr0 = initial.cr0 & !(CR0_MP | CR0_EM | CR0_TS) | cr0;
            initial.x87.status_word |= status;
            let completes = !lifted
                .ops
                .iter()
                .any(|op| raises_before_execution(&op.kind, cr0, status));
            for helper_only in [false, true] {
                let config = Config {
                    helper_only,
                    ..Config::default()
                };
                let compiled = compile(&lifted.ops, config).expect("x87 code");
                let actual = compiled.run(&initial, true);
                if completes {
                    assert!(
                        matches!(actual, Outcome::Completed(_)),
                        "{:02x?} cr0 {cr0:#x} status {status:#x}",
                        lifted.bytes
                    );
                    continue;
                }
                assert!(
                    actual == Outcome::Exited(Box::new(initial.clone())),
                    "{:02x?} cr0 {cr0:#x} status {status:#x}",
                    lifted.bytes
                );
            }
        }
    }
}
