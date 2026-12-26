//! 3DNow! instructions. The byte that selects the operation follows the operands,
//! so the templates only contain a few of them.

use super::elements::lift;
use super::encodings::Rng;
use super::machine::{
    CR0_EM, CR0_TS, Config, GuestState, MEMORY_BASE, Outcome, compile, interpret, take_helper_calls,
};

/// The operations and their names.
const OPERATIONS: [(u8, &str); 22] = [
    (0x0c, "pi2fw"),
    (0x0d, "pi2fd"),
    (0x1c, "pf2iw"),
    (0x1d, "pf2id"),
    (0x8a, "pfnacc"),
    (0x8e, "pfpnacc"),
    (0x90, "pfcmpge"),
    (0x94, "pfmin"),
    (0x96, "pfrcp"),
    (0x97, "pfrsqrt"),
    (0x9a, "pfsub"),
    (0x9e, "pfadd"),
    (0xa0, "pfcmpgt"),
    (0xa4, "pfmax"),
    (0xa6, "pfrcpit1"),
    (0xa7, "pfrsqit1"),
    (0xaa, "pfsubr"),
    (0xae, "pfacc"),
    (0xb0, "pfcmpeq"),
    (0xb4, "pfmul"),
    (0xb6, "pfrcpit2"),
    (0xb7, "pmulhrw"),
];

/// Numbers whose products, quotients and sums are normal.
fn ordinary_number(rng: &mut Rng) -> u32 {
    let exponent = 96 + rng.below(64) as u32;
    rng.next() as u32 & 0x807f_ffff | exponent << 23
}

fn special_number(rng: &mut Rng) -> u32 {
    const NUMBERS: [u32; 12] = [
        0,
        0x0000_0001,
        0x007f_ffff,
        0x0080_0000,
        0x0080_0001,
        0x3f80_0000,
        0x46ff_fe00,
        0x4700_0000,
        0x4f00_0000,
        0x7f7f_ffff,
        0x7f80_0000,
        0x7fc0_0000,
    ];
    let sign = rng.next() as u32 & 0x8000_0000;
    if rng.one_in(3) {
        rng.next() as u32
    } else {
        NUMBERS[rng.below(12) as usize] | sign
    }
}

fn check(states: usize, needs_no_helper: bool, mut number: impl FnMut(&mut Rng) -> u32) {
    let mut rng = Rng(0x3344_4e6f_7721);
    for (operation, name) in OPERATIONS {
        // The destination is MM1 and the source MM2, MM1 or [RBX + 0x20].
        for operands in [&[0xca][..], &[0xc9], &[0x4b, 0x20]] {
            let bytes = [&[0x0f, 0x0f], operands, &[operation]].concat();
            let lifted = lift(&bytes);
            let compiled = compile(&lifted.ops, Config::default()).expect("vector code");
            assert_eq!(compiled.stats.helper, 0, "{name} {bytes:02x?}");
            for _ in 0..states {
                let mut initial = GuestState::random(&mut rng);
                initial.cr0 &= !(CR0_EM | CR0_TS);
                initial.x87.status_word = 0;
                initial.gpr[3] = MEMORY_BASE + 0x800;
                let mut pair = || u64::from(number(&mut rng)) << 32 | u64::from(number(&mut rng));
                initial.mm[1] = pair();
                initial.mm[2] = pair();
                initial.memory[0x820..0x828].copy_from_slice(&pair().to_le_bytes());
                let expected = interpret(&lifted.ops, &initial);
                take_helper_calls();
                let actual = compiled.run(&initial, true);
                let calls = take_helper_calls();
                let (Outcome::Completed(wanted), Outcome::Completed(found)) = (&expected, &actual)
                else {
                    panic!("{name} {bytes:02x?} left the region");
                };
                assert!(
                    wanted == found,
                    "{name} {bytes:02x?} mm1 {:#x} mm2 {:#x}\n{}",
                    initial.mm[1],
                    initial.mm[2],
                    wanted.difference(found),
                );
                if needs_no_helper {
                    assert_eq!(calls, 0, "{name} {:#x} {:#x}", initial.mm[1], initial.mm[2]);
                }
            }
        }
    }
}

#[test]
fn ordinary_operands_need_no_helper_call() {
    check(300, true, ordinary_number);
}

#[test]
fn special_operands_match_the_interpreter() {
    check(600, false, special_number);
}
