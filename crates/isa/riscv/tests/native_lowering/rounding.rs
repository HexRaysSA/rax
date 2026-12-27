//! Instructions between two changes of the rounding mode, as compilers emit
//! them for `floor` and `ceil`, compared with direct execution.

use super::*;

/// Receives the mode that the first change replaces.
const OLD_MODE: u32 = 12;
const SCALAR: u32 = 11;
const DYNAMIC: u32 = 7;

/// An instruction, the vector type it runs under and the format of the scalar
/// registers.
#[derive(Clone, Copy)]
struct Case {
    instruction: u32,
    vtype: u32,
    format: u32,
}

/// `csrrwi rd, frm, mode`
fn set_mode(rd: u32, mode: u32) -> u32 {
    i_type(0x73, 5, rd, mode, Csr::Frm as i32)
}

/// `csrrw rd, frm, rs1`
fn restore_mode(rd: u32, rs1: u32) -> u32 {
    i_type(0x73, 1, rd, rs1, Csr::Frm as i32)
}

/// Run the instruction in `mode` and then an addition in the mode before it.
fn check(harts: &mut Harts, random: &mut Random, mode: u32, case: Case) {
    const READ_STATUS: u32 = 0x0030_26f3; // csrrs x13, fcsr, x0
    const ADD_DOUBLES: u32 = 0b00001 << 2 | 1;
    let Case {
        instruction,
        vtype,
        format,
    } = case;
    let length = 1 + random.below(20) as u32;
    let code = [
        vsetivli(length, vtype),
        set_mode(OLD_MODE, mode),
        instruction,
        restore_mode(random.pick(&[0, OLD_MODE]), OLD_MODE),
        r_type(0x53, DYNAMIC, ADD_DOUBLES, 4, 5, 6),
        READ_STATUS,
    ];
    harts.set_code(&code);
    for _ in 0..scaled(6) {
        let mut state = State::new();
        random_vectors(random, &mut state, 8 << (vtype >> 3 & 7));
        state.x[SCALAR as usize] = vector_element(random, 64);
        for value in &mut state.f {
            *value = float_operand(random, format);
        }
        state.f[5] = random.pick(&DOUBLES);
        state.f[6] = random.pick(&DOUBLES);
        state.fcsr = random.pick(&[0, 1, 2, 3, 4, 7]) << 5 | random.pick(&[0, 1, 31]);
        let fcsr = state.fcsr;
        harts.compare(&state, code.len() as u64, &|| {
            let insn = decode(instruction, Xlen::Rv64, &full_isa());
            format!(
                "{:?} {code:#010x?} mode {mode} vtype {vtype:#x} length {length} fcsr {fcsr:#x}",
                insn.op
            )
        });
    }
}

#[test]
fn vector_instructions_in_another_rounding_mode_match_direct_execution() {
    let mut harts = Harts::new(Xlen::Rv64);
    let mut random = Random::seeded(0x0f10_0001);
    let mut instructions = 0;
    for word in vector_words() {
        let source = match word >> 12 & 7 {
            1 | 5 if has_selector(word) => word >> 15 & 31,
            5 => SCALAR,
            1 => 24,
            _ => continue,
        };
        instructions += 1;
        let second = if has_no_second_source(word) { 0 } else { 16 };
        let word = word & !(31 << 20 | 31 << 15 | 31 << 7) | second << 20 | source << 15 | 8 << 7;
        for vtype in [0x08, 0x10, 0x11, 0x17, 0x18, 0x19] {
            for mode in 0..8 {
                let case = Case {
                    instruction: word & !((random.below(2) as u32) << 25),
                    vtype,
                    format: [2, 2, 0, 1][vtype as usize >> 3],
                };
                check(&mut harts, &mut random, mode, case);
            }
        }
    }
    assert!(instructions > 80, "{instructions}");
}

/// Numbers that no integer holds next to zeros and small numbers. A host without
/// ties away from zero computes the fractions of the small ones, and the
/// difference of equal numbers is -0 while it still rounds down.
#[test]
fn numbers_out_of_range_convert_in_another_rounding_mode() {
    const AWAY: u32 = 4;
    let mut harts = Harts::new(Xlen::Rv64);
    let mut random = Random::seeded(0x0f10_0003);
    for (sew, numbers) in [
        (1, HALVES.map(u64::from).to_vec()),
        (2, SINGLES.map(u64::from).to_vec()),
        (3, DOUBLES.to_vec()),
    ] {
        // vfcvt.xu.f.v and vfcvt.x.f.v
        for form in 0..2 {
            let vtype = sew << 3;
            let instruction =
                0b010010 << 26 | 1 << 25 | 16 << 20 | form << 15 | 1 << 12 | 8 << 7 | 0x57;
            let code = [vsetivli(31, vtype), set_mode(0, AWAY), instruction];
            harts.set_code(&code);
            for old_mode in (0..4).cycle().take(4 * scaled(100)) {
                let mut state = State::new();
                for lane in state.v[16].chunks_exact_mut(1 << sew) {
                    let number = random.pick(&numbers) * random.below(2);
                    lane.copy_from_slice(&number.to_le_bytes()[..lane.len()]);
                }
                state.fcsr = old_mode << 5;
                let source = state.v[16];
                harts.compare(&state, code.len() as u64, &|| {
                    format!("{instruction:#010x} mode {old_mode} source {source:02x?}")
                });
            }
        }
    }
}

#[test]
fn scalar_instructions_in_another_rounding_mode_match_direct_execution() {
    let mut harts = Harts::new(Xlen::Rv64);
    let mut random = Random::seeded(0x0f10_0002);
    let mut instructions = 0;
    for word in scalar_float_words(Xlen::Rv64) {
        if word >> 12 & 7 != DYNAMIC {
            continue;
        }
        instructions += 1;
        let format = match word >> 25 {
            // Conversions name their source format in rs2.
            0b010_0000..=0b010_0011 => word >> 20 & 3,
            funct7 => funct7 & 3,
        };
        for mode in 0..8 {
            let case = Case {
                instruction: word,
                vtype: 0x10,
                format,
            };
            for _ in 0..3 {
                check(&mut harts, &mut random, mode, case);
            }
        }
    }
    assert!(instructions > 60, "{instructions}");
}
