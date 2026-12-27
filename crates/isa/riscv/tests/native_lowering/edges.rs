//! Vector instructions under an illegal vector type and accesses that wrap at
//! the end of the address space.

use super::*;

/// The base register of the memory instructions.
const BASE: u32 = 12;
/// The stride or the scalar operand.
const SECOND: u32 = 13;
const NOP: u32 = 0x0000_0013;

fn illegal_type(xlen: Xlen) -> u64 {
    match xlen {
        Xlen::Rv32 => 1 << 31,
        Xlen::Rv64 => 1 << 63,
    }
}

fn address(xlen: Xlen, value: u64) -> u64 {
    match xlen {
        Xlen::Rv32 => value & 0xffff_ffff,
        Xlen::Rv64 => value,
    }
}

/// Only whole-register loads, stores and moves and the configuration
/// instructions can execute while `vill` is set.
#[test]
fn vector_instructions_under_an_illegal_type_match_direct_execution() {
    // SEW 1024 bits is reserved, so this configuration sets vill.
    const RESERVED_TYPE: u32 = 0b111 << 3;
    let mut random = Random::seeded(0x0111_0001);
    for xlen in [Xlen::Rv32, Xlen::Rv64] {
        let mut harts = Harts::new(xlen);
        harts.set_data(&mut random);
        let mut completed = 0;
        for word in vector_words().into_iter().chain(vector_memory_words()) {
            let is_memory = word & 0x7f != 0x57;
            let mut instruction = word | 8 << 7;
            if is_memory {
                instruction |= BASE << 15;
                if word >> 26 & 3 != 0 {
                    instruction |= 16 << 20;
                }
            } else {
                if !has_no_second_source(word) {
                    instruction |= 16 << 20;
                }
                if !has_selector(word) {
                    instruction |= 24 << 15;
                }
            }
            for code in [
                [instruction, NOP],
                [vsetivli(4, RESERVED_TYPE), instruction],
            ] {
                harts.set_code(&code);
                for start in [0, 1, 3] {
                    let mut state = State::new();
                    random_vectors(&mut random, &mut state, 64);
                    state.x[BASE as usize] = DATA + 0x800;
                    state.x[16] = 8;
                    state.vtype = illegal_type(xlen);
                    state.vstart = start;
                    let what = || format!("{xlen:?} {code:#010x?} vstart {start}");
                    let after = harts.compare(&state, 2, &what);
                    harts.compare_data(&what);
                    completed += u32::from(after.pc == CODE + 8);
                }
            }
        }
        assert!(completed > 0, "{xlen:?}");
    }
}

/// Element addresses are sums modulo 2^XLEN. The elements before `vstart` lie
/// below the end of the address space, where no memory exists.
#[test]
fn vector_accesses_wrap_at_the_end_of_the_address_space() {
    const LOW: usize = 0x1000;
    const STRIDE: u64 = 24;
    let mut random = Random::seeded(0x0111_0002);
    for xlen in [Xlen::Rv32, Xlen::Rv64] {
        let mut harts = Harts::new(xlen);
        for cpu in [&mut harts.native, &mut harts.direct] {
            cpu.write_memory(0, &[0x5a; LOW]).unwrap();
        }
        let mut completed = 0;
        for word in vector_memory_words() {
            let fields = u64::from(word >> 29) + 1;
            let mode = word >> 26 & 3;
            let encoded = [1u64, 0, 0, 0, 0, 2, 4, 8][(word >> 12 & 7) as usize];
            for (vtype, most) in vector_types() {
                let bytes = if mode & 1 == 1 {
                    1 << (vtype >> 3)
                } else {
                    encoded
                };
                let mut state = State::new();
                random_vectors(&mut random, &mut state, 64);
                state.vtype = u64::from(vtype);
                state.vl = u64::from(most);
                let mut instruction = word | 8 << 7 | BASE << 15;
                let mut base = 0u64;
                let mut start = 0;
                match mode {
                    0 => {
                        let whole = word >> 20 & 31 == 8;
                        start = random.below(u64::from(most));
                        base = start * bytes * if whole { 1 } else { fields };
                    }
                    2 => {
                        instruction |= SECOND << 20;
                        start = random.below(u64::from(most));
                        // The last element stays below the code.
                        base = start * STRIDE;
                        state.x[SECOND as usize] = STRIDE;
                    }
                    _ => {
                        // Every index is at least as large as the distance to
                        // the end of the address space.
                        instruction |= 24 << 20;
                        base += 8 * (1 + random.below(8));
                        for register in &mut state.v[24..] {
                            register.fill(0);
                            for lane in register.chunks_exact_mut(encoded as usize) {
                                lane[0] = 64 + 8 * random.below(8) as u8;
                            }
                        }
                    }
                }
                state.vstart = start;
                state.x[BASE as usize] = address(xlen, base.wrapping_neg());
                harts.set_code(&[instruction, NOP]);
                let what = || {
                    format!(
                        "{xlen:?} {instruction:#010x} vtype {vtype:#x} vstart {start} \
                         base -{base:#x}"
                    )
                };
                // The first access fills the translation the second one uses.
                harts.compare(&state, 2, &what);
                let after = harts.compare(&state, 2, &what);
                if base != 0 {
                    completed += u32::from(after.pc == CODE + 8);
                }
                let mut low = [vec![0; LOW], vec![0; LOW]];
                harts.native.read_memory(0, &mut low[0]).unwrap();
                harts.direct.read_memory(0, &mut low[1]).unwrap();
                assert!(low[0] == low[1], "{}", what());
            }
        }
        assert!(completed > 1_000, "{xlen:?} {completed}");
    }
}

/// Scalar addresses wrap as well, in the address computation of the access and
/// in the sum of an earlier instruction.
#[test]
fn scalar_accesses_wrap_at_the_end_of_the_address_space() {
    const LOAD: u32 = 0x03;
    const LOAD_FP: u32 = 0x07;
    const STORE: u32 = 0x23;
    const STORE_FP: u32 = 0x27;
    let mut random = Random::seeded(0x0111_0003);
    for xlen in [Xlen::Rv32, Xlen::Rv64] {
        let mut harts = Harts::new(xlen);
        // The other floating-point widths belong to vector accesses.
        for (opcode, widths) in [
            (LOAD, 0..8),
            (LOAD_FP, 1..5),
            (STORE, 0..8),
            (STORE_FP, 1..5),
        ] {
            for funct3 in widths {
                for distance in [8u32, 1, 4, 0x7e0] {
                    let is_store = matches!(opcode, STORE | STORE_FP);
                    let offset = distance as i32 + 16;
                    let word = if is_store {
                        s_type(opcode, funct3, BASE, 11, offset as u32)
                    } else {
                        i_type(opcode, funct3, 11, BASE, offset)
                    };
                    if decode(word, xlen, &full_isa()).is_illegal() {
                        continue;
                    }
                    // A second access uses the sum of an addition.
                    let sum = i_type(0x13, 0, BASE, BASE, offset);
                    let again = if is_store {
                        s_type(opcode, funct3, BASE, 11, 0)
                    } else {
                        i_type(opcode, funct3, 11, BASE, 0)
                    };
                    let code = [word, sum, again, NOP];
                    harts.set_code(&code);
                    let mut state = State::new();
                    state.x[BASE as usize] = address(xlen, u64::from(distance).wrapping_neg());
                    state.x[11] = address(xlen, random.next());
                    state.f[11] = random.next();
                    let what = || format!("{xlen:?} {code:#010x?} distance {distance:#x}");
                    for _ in 0..2 {
                        let after = harts.compare(&state, 4, &what);
                        assert_eq!(after.pc, CODE + 16, "{}", what());
                    }
                    let mut low = [[0; 64], [0; 64]];
                    harts.native.read_memory(0, &mut low[0]).unwrap();
                    harts.direct.read_memory(0, &mut low[1]).unwrap();
                    assert_eq!(low[0], low[1], "{}", what());
                }
            }
        }
    }
}
