//! Instructions whose immediate selects the lanes of the result.
//!
//! The lowering chooses a different sequence for many of the immediates, and for
//! operands in the same register. Random templates reach few of these choices, so
//! this test runs all immediates.

use std::collections::HashSet;

use super::encodings::{Lifted, Prefix, Rng, Template, templates};
use super::machine::{CR0_EM, CR0_TS, Config, FSW_ES, GuestState, Outcome, compile, interpret};

/// ModRM.reg, ModRM.rm and `vvvv`.
const REGISTERS: [[u8; 3]; 5] = [[1, 2, 3], [1, 1, 3], [1, 2, 1], [1, 2, 2], [1, 1, 1]];

/// Whether the immediate of the opcode selects or moves lanes, or, for
/// `VPTERNLOG`, the bits of three operands.
fn selects_lanes(template: &Template) -> bool {
    match (template.map, template.opcode) {
        // PSHUF*, SHUFP* and PSLLDQ or PSRLDQ.
        (1, 0x70 | 0xc6) => true,
        (1, 0x73) => matches!(template.group, Some(3 | 7)),
        // VPERM*, VPBLENDD, VALIGN*, VPERMILP*, VPERM2F128, BLENDP*, PBLENDW,
        // PALIGNR, INSERTPS, VSHUFF*, VPTERNLOG, MPSADBW, VSHUFI* and VPERM2I128.
        (3, 0x00..=0x06 | 0x0c..=0x0f | 0x21 | 0x23 | 0x25 | 0x42 | 0x43 | 0x46) => true,
        _ => false,
    }
}

/// One form for each selection of lanes: without a mask, a memory operand, REX.W
/// or 256 bits in an EVEX instruction.
fn is_representative(template: &Template) -> bool {
    let is_representative = match template.prefix {
        Prefix::Legacy(_) => !template.w,
        Prefix::Vex { .. } => true,
        Prefix::Evex {
            length,
            broadcast,
            masked,
            ..
        } => length != 1 && !broadcast && !masked,
        Prefix::Xop { .. } | Prefix::X87(_) => false,
    };
    is_representative && !template.memory
}

#[test]
fn every_immediate_selects_the_lanes_of_the_interpreter() {
    let mut rng = Rng(0x696d_6d38);
    let selected: Vec<Template> = templates()
        .into_iter()
        .filter(|template| is_representative(template) && selects_lanes(template))
        .collect();
    let mut tested = HashSet::new();
    let mut failures = Vec::new();
    for template in &selected {
        for registers in REGISTERS {
            let Some(form) = Lifted::new(template.encode_registers(&mut rng, registers)) else {
                continue;
            };
            for immediate in 0..=255u8 {
                let mut bytes = form.bytes.clone();
                *bytes.last_mut().expect("an instruction") = immediate;
                // Forms without `vvvv` do not depend on the third register.
                if !tested.insert(bytes.clone()) {
                    continue;
                }
                let Some(lifted) = Lifted::new(bytes) else {
                    continue;
                };
                let compiled = compile(&lifted.ops, Config::default()).expect("vector code");
                let mut initial = GuestState::random(&mut rng);
                initial.cr0 &= !(CR0_EM | CR0_TS);
                initial.x87.status_word &= !FSW_ES;
                // Every byte differs from the others of its register.
                for (register, vector) in initial.zmm.iter_mut().enumerate().skip(1).take(3) {
                    let first = 64 * register as u8 + rng.below(64) as u8;
                    let byte = |index: usize| first.wrapping_add(index as u8);
                    *vector = std::array::from_fn(|lane| {
                        u64::from_le_bytes(std::array::from_fn(|index| byte(8 * lane + index)))
                    });
                }
                let expected = interpret(&lifted.ops, &initial);
                let actual = compiled.run(&initial, true);
                assert!(matches!(expected, Outcome::Completed(_)), "{lifted:02x?}");
                if expected != actual {
                    let (Outcome::Completed(wanted), Outcome::Completed(found)) =
                        (&expected, &actual)
                    else {
                        panic!("{lifted:02x?} left the region");
                    };
                    failures.push(format!("{lifted:02x?}\n{}", wanted.difference(found)));
                }
            }
        }
    }
    println!(
        "{} templates, {} instructions",
        selected.len(),
        tested.len()
    );
    assert!(
        failures.is_empty(),
        "{} of {} instructions differ, first {}",
        failures.len(),
        tested.len(),
        failures[..failures.len().min(4)].join("\n")
    );
    assert!(tested.len() > 40_000);
}
