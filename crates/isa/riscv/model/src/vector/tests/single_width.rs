//! Single-width instructions checked against formulas from the vector chapter
//! of the unprivileged specification.

use super::super::{VLENB, VectorMemory, VectorUnit};
use crate::{Isa, Trap, Xlen, cause, decode};

const REGISTER: usize = VLENB as usize;
const VV: u32 = 0b010;
const VX: u32 = 0b110;
const VF: u32 = 0b101;

struct NoMemory;

impl VectorMemory for NoMemory {
    fn load(&mut self, _: u64, _: &mut [u8]) -> Result<(), Trap> {
        panic!("a register operation must not read memory");
    }

    fn store(&mut self, _: u64, _: &[u8]) -> Result<(), Trap> {
        panic!("a register operation must not write memory");
    }
}

#[derive(Clone)]
struct State {
    x: [u64; 32],
    f: [u64; 32],
    v: [u8; 32 * REGISTER],
    vl: u64,
    vtype: u64,
    vstart: u64,
    fcsr: u32,
}

impl State {
    /// Registers filled with a pattern that has no equal elements.
    fn new(vl: u64, vtype: u64) -> Self {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut v = [0; 32 * REGISTER];
        v.fill_with(|| next() as u8);
        Self {
            x: std::array::from_fn(|_| next()),
            f: std::array::from_fn(|_| next()),
            v,
            vl,
            vtype,
            vstart: 0,
            fcsr: 0,
        }
    }

    fn execute(&mut self, word: u32) -> Result<(), Trap> {
        self.execute_for(word, &Isa::rv64gc())
    }

    fn execute_for(&mut self, word: u32, isa: &Isa) -> Result<(), Trap> {
        let mut unit = VectorUnit {
            xlen: Xlen::Rv64,
            x: &mut self.x,
            f: &mut self.f,
            v: &mut self.v,
            fcsr: self.fcsr,
            vl: self.vl,
            vtype: self.vtype,
            vstart: self.vstart,
            vxrm: 0,
            vxsat: 0,
            memory: &mut NoMemory,
        };
        unit.execute(&decode(word, Xlen::Rv64, isa))?;
        self.vstart = unit.vstart;
        self.fcsr = unit.fcsr;
        Ok(())
    }

    fn element(&self, register: usize, index: usize, bytes: usize) -> u64 {
        let start = register * REGISTER + index * bytes;
        let mut value = [0; 8];
        value[..bytes].copy_from_slice(&self.v[start..start + bytes]);
        u64::from_le_bytes(value)
    }

    fn mask(&self, index: usize) -> bool {
        self.v[index / 8] >> (index % 8) & 1 != 0
    }
}

fn vector_word(funct6: u32, funct3: u32, unmasked: bool, vd: u32, vs2: u32, rs1: u32) -> u32 {
    funct6 << 26 | u32::from(unmasked) << 25 | vs2 << 20 | rs1 << 15 | funct3 << 12 | vd << 7 | 0x57
}

/// Volume I, section 30.11.13: vmacc and vnmsac overwrite the addend, vmadd
/// and vnmsub overwrite the multiplicand.
#[test]
fn integer_multiply_add_forms_match_their_definition() {
    type Formula = fn(u64, u64, u64) -> u64;
    // Formulas over (vd, vs1 or x[rs1], vs2).
    let forms: [(u32, Formula); 4] = [
        (0b101101, |d, a, b| a.wrapping_mul(b).wrapping_add(d)),
        (0b101111, |d, a, b| d.wrapping_sub(a.wrapping_mul(b))),
        (0b101001, |d, a, b| a.wrapping_mul(d).wrapping_add(b)),
        (0b101011, |d, a, b| b.wrapping_sub(a.wrapping_mul(d))),
    ];
    for (funct6, formula) in forms {
        for sew in 0..4u64 {
            let bytes = 1usize << sew;
            // LMUL = 2
            let elements = 2 * REGISTER / bytes;
            for (vl, vstart) in [(elements, 0), (elements - 1, 0), (elements, 1), (0, 0)] {
                // Distinct groups, and every pair of operands in one group.
                for (vd, vs2, rs1) in [(2, 4, 6), (2, 2, 6), (2, 4, 2), (2, 4, 4)] {
                    for (funct3, unmasked) in [(VV, true), (VV, false), (VX, true), (VX, false)] {
                        let mut state = State::new(vl as u64, sew << 3 | 1);
                        state.vstart = vstart as u64;
                        let before = state.clone();
                        let word = vector_word(funct6, funct3, unmasked, vd, vs2, rs1);
                        state.execute(word).unwrap();
                        for index in 0..elements {
                            let active =
                                (vstart..vl).contains(&index) && (unmasked || before.mask(index));
                            let old = before.element(vd as usize, index, bytes);
                            let multiplier = if funct3 == VV {
                                before.element(rs1 as usize, index, bytes)
                            } else {
                                before.x[rs1 as usize]
                            };
                            let other = before.element(vs2 as usize, index, bytes);
                            let expected = if active {
                                formula(old, multiplier, other) << (64 - 8 * bytes)
                                    >> (64 - 8 * bytes)
                            } else {
                                old
                            };
                            assert_eq!(
                                state.element(vd as usize, index, bytes),
                                expected,
                                "{word:#010x} sew={sew} vl={vl} vstart={vstart} element {index}"
                            );
                        }
                        assert_eq!(state.vstart, 0);
                        assert_eq!(state.x, before.x);
                    }
                }
            }
        }
    }
}

/// Volume I, sections 30.13.15 and 30.13.16.
#[test]
fn floating_point_merge_and_splat_write_the_unboxed_scalar() {
    for (sew, boxed, scalar, default_nan) in [
        (1u64, 0xffff_ffff_ffff_3c01u64, 0x3c01u64, 0x7e00u64),
        (2, 0xffff_ffff_3f80_0001, 0x3f80_0001, 0x7fc0_0000),
        (3, 0x7ff0_0000_0000_0001, 0x7ff0_0000_0000_0001, 0),
    ] {
        let bytes = 1usize << sew;
        let elements = REGISTER / bytes;
        for value in [boxed, 0x0123_4567_89ab_cdef] {
            let expected = match (value == boxed, bytes) {
                (true, _) => scalar,
                (false, 8) => value,
                (false, _) => default_nan,
            };
            for unmasked in [false, true] {
                let mut state = State::new(elements as u64, sew << 3);
                state.f[10] = value;
                let before = state.clone();
                let vs2 = if unmasked { 0 } else { 4 };
                let word = vector_word(0b010111, VF, unmasked, 3, vs2, 10);
                state.execute(word).unwrap();
                for index in 0..elements {
                    let element = if unmasked || before.mask(index) {
                        expected
                    } else {
                        before.element(4, index, bytes)
                    };
                    assert_eq!(state.element(3, index, bytes), element, "{word:#010x}");
                }
                assert_eq!(state.fcsr, 0);
            }
        }
    }
}

/// Volume I, section 30.16.5.
#[test]
fn compress_packs_the_selected_elements_of_aligned_groups() {
    const SEW32_M2: u64 = (2 << 3) | 1;
    let compress = |unmasked, vd, vs2, vs1| vector_word(0b010111, 0b010, unmasked, vd, vs2, vs1);
    let mut state = State::new(7, SEW32_M2);
    let before = state.clone();
    state.execute(compress(true, 4, 8, 3)).unwrap();
    let selected = (0..7).filter(|&index| before.v[3 * REGISTER] >> index & 1 != 0);
    let mut expected: Vec<u64> = selected.map(|index| before.element(8, index, 4)).collect();
    let packed = expected.len();
    assert!((1..7).contains(&packed));
    expected.extend((packed..8).map(|index| before.element(4, index, 4)));
    let result: Vec<u64> = (0..8).map(|index| state.element(4, index, 4)).collect();
    assert_eq!(result, expected);

    for (word, vstart) in [
        (compress(true, 5, 8, 3), 0), // misaligned destination
        (compress(true, 4, 9, 3), 0), // misaligned source
        (compress(true, 4, 4, 3), 0), // destination is the source
        (compress(true, 4, 8, 5), 0), // destination contains the mask
        (compress(false, 4, 8, 3), 0),
        (compress(true, 4, 8, 3), 1),
    ] {
        let mut state = before.clone();
        state.vstart = vstart;
        let result = state.execute(word).map_err(|trap| trap.cause);
        assert_eq!(result, Err(cause::ILLEGAL_INSTR), "{word:#010x} {vstart}");
        assert_eq!(state.v, before.v);
    }
}

/// The operands of the XTheadVdot product sums are groups of the destination's
/// size.
#[test]
fn byte_product_sums_reject_groups_that_are_not_aligned() {
    const SEW32_M2: u64 = (2 << 3) | 1;
    let isa = Isa {
        xthead: true,
        ..Isa::rv64gc()
    };
    // th.vmaqa, th.vmaqau, th.vmaqasu and th.vmaqaus. The last one has a scalar
    // form only.
    for (funct6, scalar) in [
        (0b100000, false),
        (0b100001, true),
        (0b100010, false),
        (0b100011, true),
        (0b100100, false),
        (0b100101, true),
        (0b100111, true),
    ] {
        let word = |vd: u32, vs2: u32, rs1: u32| {
            (funct6 << 26) | (1 << 25) | (vs2 << 20) | (rs1 << 15) | (6 << 12) | (vd << 7) | 0x0b
        };
        let run = |word| {
            let mut state = State::new(8, SEW32_M2);
            state
                .execute_for(word, &isa)
                .map_err(|trap| trap.cause)
                .err()
        };
        let illegal = Some(cause::ILLEGAL_INSTR);
        assert_eq!(run(word(4, 8, 30)), None, "{funct6:#b}");
        assert_eq!(run(word(5, 8, 30)), illegal, "{funct6:#b}");
        assert_eq!(run(word(4, 31, 30)), illegal, "{funct6:#b}");
        let odd_first_operand = if scalar { None } else { illegal };
        assert_eq!(run(word(4, 8, 31)), odd_first_operand, "{funct6:#b}");
    }
}

#[test]
fn reserved_floating_point_merges_are_illegal() {
    const SEW32_M1: u64 = 2 << 3;
    let illegal = |word: u32, vtype: u64, fcsr: u32| {
        let mut state = State::new(1, vtype);
        state.fcsr = fcsr;
        state.execute(word).map_err(|trap| trap.cause) == Err(cause::ILLEGAL_INSTR)
    };
    let merge = |unmasked, vd, vs2| vector_word(0b010111, VF, unmasked, vd, vs2, 10);
    assert!(!illegal(merge(false, 3, 4), SEW32_M1, 0));
    // vfmv.v.f requires vs2 = v0, and vfmerge.vfm cannot overwrite the mask.
    assert!(illegal(merge(true, 3, 4), SEW32_M1, 0));
    assert!(illegal(merge(false, 0, 4), SEW32_M1, 0));
    // SEW=8 has no floating-point format, and frm = 5 is reserved.
    assert!(illegal(merge(true, 3, 0), 0, 0));
    assert!(illegal(merge(true, 3, 0), SEW32_M1, 5 << 5));
    // LMUL = 2 needs even registers.
    assert!(illegal(merge(true, 3, 0), SEW32_M1 | 1, 0));
    // The OPFVV form of this encoding is reserved.
    assert!(illegal(
        vector_word(0b010111, 0b001, true, 3, 0, 10),
        SEW32_M1,
        0
    ));
}
