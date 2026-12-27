//! Single instructions and short vector sequences in native regions compared
//! with direct execution.
//!
//! Operands come from tables of boundary values and from a seeded generator.
//! Every case runs natively and directly from the same state and compares all
//! registers, the data memory, the PC, the exit and the retired count.
//!
//! `RAX_RISCV_NATIVE_CASES=n` runs `n` times as many cases per instruction and
//! `RAX_RISCV_NATIVE_SEED=n` chooses other random operands and sequences.
#![cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]

use rax_isa_riscv::{
    Csr, FlatMemory, Insn, Isa, Op, RiscVConfig, RiscVCpu, RiscVExit, Xlen, decode,
};
use rax_smir::optimize::OptLevel;

#[cfg(target_arch = "x86_64")]
mod baseline;
mod edges;
mod flags;
mod near_ties;
mod pages;
mod rounding;
mod sequences;
mod special_lanes;

const CODE: u64 = 0x1000;
const DATA: u64 = 0x4000;
const DATA_LEN: usize = 0x3000;
const MEMORY_LEN: usize = 0x8000;
const VLENB: usize = 16;

/// SplitMix64 generator.
struct Random(u64);

impl Random {
    /// The generator for `seed`, or another one with `RAX_RISCV_NATIVE_SEED`.
    fn seeded(seed: u64) -> Self {
        let offset: u64 = std::env::var("RAX_RISCV_NATIVE_SEED")
            .ok()
            .and_then(|offset| offset.parse().ok())
            .unwrap_or(0);
        Self(seed.wrapping_add(offset << 32))
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    fn below(&mut self, limit: u64) -> u64 {
        self.next() % limit
    }

    fn pick<T: Copy>(&mut self, values: &[T]) -> T {
        values[self.below(values.len() as u64) as usize]
    }
}

/// Cases per instruction after applying `RAX_RISCV_NATIVE_CASES`.
fn scaled(cases: usize) -> usize {
    let factor = std::env::var("RAX_RISCV_NATIVE_CASES")
        .ok()
        .and_then(|factor| factor.parse().ok())
        .unwrap_or(1);
    cases * factor
}

fn full_isa() -> Isa {
    Isa {
        zfa: true,
        zfh: true,
        zbc: true,
        zbkb: true,
        zbkx: true,
        zknh: true,
        zksh: true,
        zksed: true,
        zkne: true,
        zknd: true,
        zicond: true,
        zacas: true,
        zcb: true,
        v: true,
        xthead: true,
        ..Isa::rv64gc()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct State {
    x: [u64; 32],
    f: [u64; 32],
    v: [[u8; VLENB]; 32],
    fcsr: u32,
    vl: u64,
    vtype: u64,
    vstart: u64,
    vcsr: u64,
    pc: u64,
}

impl State {
    fn new() -> Self {
        Self {
            x: [0; 32],
            f: [0; 32],
            v: [[0; VLENB]; 32],
            fcsr: 0,
            vl: 0,
            vtype: 1 << 63,
            vstart: 0,
            vcsr: 0,
            pc: CODE,
        }
    }

    fn read(cpu: &RiscVCpu) -> Self {
        Self {
            x: std::array::from_fn(|n| cpu.x(n as u8)),
            f: std::array::from_fn(|n| cpu.f(n as u8)),
            v: std::array::from_fn(|n| cpu.vreg(n as u8)),
            fcsr: cpu.fcsr(),
            vl: cpu.vl(),
            vtype: cpu.vtype(),
            vstart: cpu.vstart(),
            vcsr: cpu.vcsr(),
            pc: cpu.pc(),
        }
    }

    fn install(&self, cpu: &mut RiscVCpu) {
        for n in 0..32 {
            cpu.set_x(n as u8, self.x[n]);
            cpu.set_f(n as u8, self.f[n]);
            cpu.set_vreg(n as u8, &self.v[n]);
        }
        cpu.set_fcsr(self.fcsr);
        cpu.set_vl_vtype(self.vl, self.vtype);
        cpu.set_vstart(self.vstart);
        cpu.set_vcsr(self.vcsr);
        cpu.set_pc(self.pc);
    }

    /// The first difference, for a readable failure message.
    fn difference(&self, other: &Self) -> String {
        for n in 0..32 {
            if self.x[n] != other.x[n] {
                return format!("x{n}: {:#x} != {:#x}", self.x[n], other.x[n]);
            }
            if self.f[n] != other.f[n] {
                return format!("f{n}: {:#x} != {:#x}", self.f[n], other.f[n]);
            }
            if self.v[n] != other.v[n] {
                return format!("v{n}: {:02x?} != {:02x?}", self.v[n], other.v[n]);
            }
        }
        format!(
            "fcsr {:#x}/{:#x} vl {}/{} vtype {:#x}/{:#x} vstart {}/{} vcsr {}/{} pc {:#x}/{:#x}",
            self.fcsr,
            other.fcsr,
            self.vl,
            other.vl,
            self.vtype,
            other.vtype,
            self.vstart,
            other.vstart,
            self.vcsr,
            other.vcsr,
            self.pc,
            other.pc,
        )
    }
}

/// A hart that runs natively and one that runs directly.
struct Harts {
    native: RiscVCpu,
    direct: RiscVCpu,
    level: OptLevel,
    data: Vec<u8>,
}

impl Harts {
    fn new(xlen: Xlen) -> Self {
        let config = RiscVConfig {
            xlen,
            isa: full_isa(),
        };
        let hart = || RiscVCpu::new(config, Box::new(FlatMemory::new(0, MEMORY_LEN)));
        Self {
            native: hart(),
            direct: hart(),
            level: OptLevel::O2,
            data: vec![0; DATA_LEN],
        }
    }

    fn set_code(&mut self, words: &[u32]) {
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        for cpu in [&mut self.native, &mut self.direct] {
            cpu.write_memory(CODE, &bytes).unwrap();
            // Code pages are compared by content, so stale regions are dropped.
            cpu.clear_jit_cache();
        }
    }

    fn set_data(&mut self, random: &mut Random) {
        for lane in self.data.chunks_exact_mut(8) {
            lane.copy_from_slice(&random.next().to_le_bytes());
        }
        for cpu in [&mut self.native, &mut self.direct] {
            cpu.write_memory(DATA, &self.data).unwrap();
        }
    }

    /// Run `count` instructions both ways and return the direct result.
    fn compare(&mut self, initial: &State, count: u64, what: &dyn Fn() -> String) -> State {
        initial.install(&mut self.native);
        initial.install(&mut self.direct);
        let retired = (self.native.instret(), self.direct.instret());
        let native_exit = self.native.run_jit(count, self.level);
        let mut direct_exit = RiscVExit::Continue;
        for _ in 0..count {
            direct_exit = self.direct.step();
            if direct_exit != RiscVExit::Continue {
                break;
            }
        }
        let (native, direct) = (State::read(&self.native), State::read(&self.direct));
        assert!(
            native == direct,
            "{}: native != direct: {}",
            what(),
            native.difference(&direct)
        );
        assert_eq!(native_exit, direct_exit, "{}", what());
        assert_eq!(
            self.native.instret() - retired.0,
            self.direct.instret() - retired.1,
            "{}",
            what()
        );
        direct
    }

    fn compare_data(&mut self, what: &dyn Fn() -> String) {
        let mut data = [vec![0; DATA_LEN], vec![0; DATA_LEN]];
        self.native.read_memory(DATA, &mut data[0]).unwrap();
        self.direct.read_memory(DATA, &mut data[1]).unwrap();
        if let Some(at) = (0..DATA_LEN).find(|&at| data[0][at] != data[1][at]) {
            panic!(
                "{}: memory at {:#x}: {:#x} != {:#x}",
                what(),
                DATA + at as u64,
                data[0][at],
                data[1][at]
            );
        }
    }
}

const DOUBLES: [u64; 32] = [
    0,
    1 << 63,
    0x3ff0_0000_0000_0000,
    0xbff8_0000_0000_0000,
    0x3ff0_0000_0000_0001,
    0x0000_0000_0000_0001,
    0x800f_ffff_ffff_ffff,
    0x0010_0000_0000_0000,
    0x0010_0000_0000_0001,
    0x8020_0000_0000_0000,
    0x7fef_ffff_ffff_ffff,
    0x7ff0_0000_0000_0000,
    0xfff0_0000_0000_0000,
    0x7ff8_0000_0000_0000,
    0x7ff0_0000_0000_0001,
    0xfff8_1234_5678_9abc,
    0x3fe0_0000_0000_0000,
    0xbfe0_0000_0000_0000,
    0x3fdf_ffff_ffff_ffff,
    0x41df_ffff_ffe0_0000,
    0x41df_ffff_ffc0_0000,
    0xc1e0_0000_0010_0000,
    0xc1e0_0000_0000_0000,
    0x41ef_ffff_fff0_0000,
    0x41ef_ffff_ffe0_0000,
    0x43df_ffff_ffff_ffff,
    0xc3e0_0000_0000_0000,
    0x43ef_ffff_ffff_ffff,
    0x4330_0000_0000_0001,
    0x4009_21fb_5444_2d18,
    // The largest value with a fraction, which is one half.
    0x432f_ffff_ffff_ffff,
    0xc32f_ffff_ffff_ffff,
];

const SINGLES: [u32; 32] = [
    0,
    0x8000_0000,
    0x3f80_0000,
    0xbfc0_0000,
    0x3f80_0001,
    0x0000_0001,
    0x807f_ffff,
    0x0080_0000,
    0x0080_0001,
    0x8100_0000,
    0x7f7f_ffff,
    0x7f80_0000,
    0xff80_0000,
    0x7fc0_0000,
    0x7f80_0001,
    0xffc1_2345,
    0x3f00_0000,
    0xbf00_0000,
    0x3eff_ffff,
    0x4eff_ffff,
    0x4f00_0000,
    0xcf00_0000,
    0xcf00_0001,
    0x4f7f_ffff,
    0x4f80_0000,
    0x5eff_ffff,
    0xdf00_0000,
    0x5f7f_ffff,
    0x4b00_0001,
    0x4049_0fdb,
    0x4aff_ffff,
    0xcaff_ffff,
];

const HALVES: [u16; 24] = [
    0, 0x8000, 0x3c00, 0xbe00, 0x3c01, 0x0001, 0x83ff, 0x0400, 0x0401, 0x8800, 0x7bff, 0x7c00,
    0xfc00, 0x7e00, 0x7c01, 0xfe12, 0x3800, 0xb800, 0x37ff, 0x7800, 0xf801, 0x5bff, 0x6801, 0x4248,
];

const INTEGERS: [u64; 22] = [
    0,
    1,
    u64::MAX,
    0x7fff_ffff,
    0x8000_0000,
    0xffff_ffff,
    0xffff_ffff_8000_0000,
    i64::MIN as u64,
    i64::MAX as u64,
    0x0020_0000_0000_0001,
    0xffdf_ffff_ffff_ffff,
    0x8000_0000_0000_0401,
    0xffff_ffff_ffff_fbff,
    0x0100_0001,
    0x5555_5555_5555_5555,
    0x1234_5678_9abc_def0,
    // Around the largest exact integer of every format.
    0x0020_0000_0000_0000,
    0xffdf_ffff_ffff_fffe,
    0x0100_0000,
    0xffff_ffff_feff_ffff,
    0x0801,
    0xffff_ffff_ffff_f800,
];

/// Register contents for an operand of the given format field.
fn float_operand(random: &mut Random, format: u32) -> u64 {
    let raw = random.next();
    let edge = raw % 4 != 0;
    match (format, raw >> 8 & 63) {
        // A value of another format is not NaN-boxed.
        (0 | 2, 0) => random.pick(&DOUBLES),
        (0, _) => {
            let bits = if edge {
                random.pick(&SINGLES)
            } else {
                random.next() as u32
            };
            0xffff_ffff_0000_0000 | u64::from(bits)
        }
        (2, _) => {
            let bits = if edge {
                random.pick(&HALVES)
            } else {
                random.next() as u16
            };
            0xffff_ffff_ffff_0000 | u64::from(bits)
        }
        _ if edge => random.pick(&DOUBLES),
        _ => random.next(),
    }
}

/// Every scalar floating-point encoding with fixed registers.
fn scalar_float_words(xlen: Xlen) -> Vec<u32> {
    const RD: u32 = 10 << 7;
    const RS1: u32 = 11 << 15;
    let isa = full_isa();
    let mut words = Vec::new();
    let mut offer = |word: u32| {
        if decode(word, xlen, &isa).op != Op::Illegal {
            words.push(word);
        }
    };
    for rm in [0, 1, 2, 3, 4, 5, 7] {
        for funct7 in 0..128u32 {
            // Format 3 is quad precision, which direct execution does not have.
            if funct7 & 3 == 3 {
                continue;
            }
            for rs2 in [0, 1, 2, 3, 4, 5, 6, 8, 12, 23, 31] {
                offer((funct7 << 25) | (rs2 << 20) | RS1 | (rm << 12) | RD | 0x53);
            }
        }
        for opcode in [0x43, 0x47, 0x4b, 0x4f] {
            for format in 0..3 {
                let sources = (13 << 27) | (format << 25) | (12 << 20);
                offer(sources | RS1 | (rm << 12) | RD | opcode);
            }
        }
    }
    words
}

fn check_scalar_floats(xlen: Xlen, seed: u64, cases: usize) {
    let mut harts = Harts::new(xlen);
    let mut random = Random::seeded(seed);
    let words = scalar_float_words(xlen);
    assert!(words.len() > 700, "{}", words.len());
    for word in words {
        // Sources that name the destination, and one register for all of them.
        let same = word & !((31 << 15) | (31 << 7)) | (10 << 15) | (10 << 7);
        for word in [word, same] {
            harts.set_code(&[word]);
            let insn = decode(word, xlen, &full_isa());
            // Conversions name their source format in rs2.
            let format = match word >> 25 {
                0b010_0000..=0b010_0011 => insn.rs2 as u32 & 3,
                funct7 => funct7 & 3,
            };
            for _ in 0..scaled(cases) {
                let mut state = State::new();
                for n in 10..14 {
                    state.f[n] = float_operand(&mut random, format);
                }
                for n in 10..12 {
                    let value = if random.below(2) == 0 {
                        random.next()
                    } else {
                        random.pick(&INTEGERS)
                    };
                    state.x[n] = match xlen {
                        Xlen::Rv32 => value & 0xffff_ffff,
                        Xlen::Rv64 => value,
                    };
                }
                let mode = random.pick(&[0, 0, 0, 1, 2, 3, 4, 5, 7]);
                state.fcsr = (mode << 5) | random.pick(&[0, 0, 1, 1, 31]);
                let initial = state.clone();
                harts.compare(&state, 1, &|| {
                    format!(
                        "{:?} {word:#010x} fcsr {:#x} f {:#x?} x {:#x?}",
                        insn.op,
                        initial.fcsr,
                        &initial.f[10..14],
                        &initial.x[10..12]
                    )
                });
            }
        }
    }
}

#[test]
fn scalar_floating_point_matches_direct_execution_on_rv64() {
    check_scalar_floats(Xlen::Rv64, 0x5ca1_ab1e, 60);
}

#[test]
fn scalar_floating_point_matches_direct_execution_on_rv32() {
    check_scalar_floats(Xlen::Rv32, 0xf10a_7000, 20);
}

/// Every integer encoding of the register and immediate forms.
fn integer_words(xlen: Xlen) -> Vec<u32> {
    let isa = full_isa();
    let mut words = Vec::new();
    for opcode in [0x33u32, 0x3b, 0x13, 0x1b] {
        for funct3 in 0..8u32 {
            for funct7 in 0..128u32 {
                let selectors: &[u32] = if opcode & 0x20 == 0 {
                    &[0, 1, 2, 3, 4, 5, 7, 8, 10, 15, 24, 31]
                } else {
                    &[0, 11]
                };
                for &rs2 in selectors {
                    let word = (funct7 << 25)
                        | (rs2 << 20)
                        | (10 << 15)
                        | (funct3 << 12)
                        | (12 << 7)
                        | opcode;
                    if decode(word, xlen, &isa).op != Op::Illegal {
                        words.push(word);
                    }
                }
            }
        }
    }
    words
}

fn check_integers(xlen: Xlen, seed: u64, cases: usize) {
    let mut harts = Harts::new(xlen);
    let mut random = Random::seeded(seed);
    let words = integer_words(xlen);
    assert!(words.len() > 1000, "{}", words.len());
    for word in words {
        let insn = decode(word, xlen, &full_isa());
        // Distinct registers, and a destination that is a source.
        let same_first = word & !(31 << 7) | (10 << 7);
        let same_second = word & !(31 << 7) | (11 << 7);
        for word in [word, same_first, same_second] {
            harts.set_code(&[word]);
            for _ in 0..scaled(cases) {
                let mut state = State::new();
                for n in 10..13 {
                    let value = match random.below(4) {
                        0 => random.next(),
                        1 => random.below(70),
                        2 => random.next() >> random.below(64),
                        _ => random.pick(&INTEGERS),
                    };
                    state.x[n] = match xlen {
                        Xlen::Rv32 => value & 0xffff_ffff,
                        Xlen::Rv64 => value,
                    };
                }
                let initial = state.clone();
                harts.compare(&state, 1, &|| {
                    format!("{:?} {word:#010x} {:#x?}", insn.op, &initial.x[10..13])
                });
            }
        }
    }
}

#[test]
fn integer_instructions_match_direct_execution_on_rv64() {
    check_integers(Xlen::Rv64, 0x1234_5678, 12);
}

#[test]
fn integer_instructions_match_direct_execution_on_rv32() {
    check_integers(Xlen::Rv32, 0x8765_4321, 12);
}

/// Native code looks one selected byte up in a table.
#[test]
fn sm4_rounds_match_direct_execution_for_every_byte() {
    const ENCRYPT: u32 = 0b11000;
    const KEY_SCHEDULE: u32 = 0b11010;
    let mut random = Random::seeded(0x0054_0004);
    for (xlen, mask) in [(Xlen::Rv32, 0xffff_ffff), (Xlen::Rv64, u64::MAX)] {
        let mut harts = Harts::new(xlen);
        for operation in [ENCRYPT, KEY_SCHEDULE] {
            for selector in 0..4 {
                let word = r_type(0x33, 0, selector << 5 | operation, 12, 10, 11);
                let op = decode(word, xlen, &full_isa()).op;
                assert!(matches!(op, Op::Sm4ed | Op::Sm4ks), "{op:?}");
                harts.set_code(&[word]);
                for byte in 0..=255u64 {
                    let position = 8 * selector;
                    let mut state = State::new();
                    state.x[10] = random.next() & mask;
                    state.x[11] = (random.next() & !(0xff << position) | byte << position) & mask;
                    let sources = [state.x[10], state.x[11]];
                    harts.compare(&state, 1, &|| format!("{op:?} {word:#010x} {sources:#x?}"));
                }
            }
        }
    }
}

fn atomic(funct5: u32, order: u32, funct3: u32, rd: u32, rs1: u32, rs2: u32) -> u32 {
    (funct5 << 27) | (order << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | 0x2f
}

/// Every AMO, with the page of its operand absent from and present in the fast
/// TLB, and with a reservation of the same page.
fn check_atomics(xlen: Xlen, seed: u64, cases: usize) {
    const COMPARE_AND_SWAP: u32 = 0b00101;
    const LOAD_RESERVED: u32 = 0b00010;
    const STORE_CONDITIONAL: u32 = 0b00011;
    let mut harts = Harts::new(xlen);
    let mut random = Random::seeded(seed);
    let mut checked = 0;
    for funct5 in 0..32 {
        for funct3 in [2, 3] {
            let word = atomic(funct5, 0, funct3, 14, 12, 16);
            let op = decode(word, xlen, &full_isa()).op;
            if op == Op::Illegal || [LOAD_RESERVED, STORE_CONDITIONAL].contains(&funct5) {
                continue;
            }
            checked += 1;
            for case in 0..scaled(cases) {
                // The destination is another register, x0 or a source.
                let rd = random.pick(&[14, 14, 0, 16, 12]);
                let rs2 = random.pick(&[16, 16, 16, 0]);
                let order = random.below(4) as u32;
                let word = atomic(funct5, order, funct3, rd, 12, rs2);
                let reserved = atomic(LOAD_RESERVED, 0, 2, 18, 12, 0);
                let conditional = atomic(STORE_CONDITIONAL, 0, 2, 19, 12, 16);
                let code = match case % 3 {
                    0 => vec![word],
                    1 => vec![word, atomic(funct5, order, funct3, 14, 13, 16), word],
                    _ => vec![reserved, word, conditional],
                };
                harts.set_code(&code);
                harts.set_data(&mut random);
                let mut state = State::new();
                let mask = match xlen {
                    Xlen::Rv32 => 0xffff_ffff,
                    Xlen::Rv64 => u64::MAX,
                };
                state.x[12] = match random.below(8) {
                    0 => MEMORY_LEN as u64 - 4,
                    1 => MEMORY_LEN as u64,
                    2 => DATA + random.below(0x2000),
                    3 => 0x5000 - 4,
                    _ => (DATA + random.below(0x2000)) & !7,
                };
                state.x[13] = (DATA + random.below(0x2000)) & !7;
                let memory = random.pick(&INTEGERS);
                for cpu in [&mut harts.native, &mut harts.direct] {
                    // Addresses at the end of memory keep their contents.
                    let _ = cpu.write_memory(state.x[12], &memory.to_le_bytes());
                }
                for n in 14..18 {
                    state.x[n] = random.pick(&INTEGERS) & mask;
                }
                if funct5 == COMPARE_AND_SWAP && random.below(2) == 0 {
                    // The upper bits of a 32-bit comparison are ignored.
                    state.x[14] = match (xlen, funct3) {
                        (Xlen::Rv64, 2) => memory ^ (random.next() << 32),
                        _ => memory & mask,
                    };
                    state.x[15] = memory >> 32;
                }
                let initial = state.clone();
                let what = || {
                    format!(
                        "{op:?} {code:#010x?} memory {memory:#x} {:#x?}",
                        &initial.x[12..18]
                    )
                };
                for _ in 0..2 {
                    harts.compare(&state, code.len() as u64, &what);
                    harts.compare_data(&what);
                }
            }
        }
    }
    // Ten operations on 32 and 64 bits. RV32 has only AMOCAS for 64 bits.
    assert_eq!(checked, if xlen == Xlen::Rv32 { 11 } else { 20 });
}

#[test]
fn atomic_operations_match_direct_execution_on_rv64() {
    check_atomics(Xlen::Rv64, 0xa70_0001, 150);
}

#[test]
fn atomic_operations_match_direct_execution_on_rv32() {
    check_atomics(Xlen::Rv32, 0xa70_0002, 150);
}

/// Encoding of `vsetvli x0, rs1, vtype`.
fn vsetvli(rs1: u32, vtype: u32) -> u32 {
    (vtype << 20) | (rs1 << 15) | (0b111 << 12) | 0x57
}

fn vsetivli(length: u32, vtype: u32) -> u32 {
    0xc000_0000 | (vtype << 20) | (length << 15) | (0b111 << 12) | 0x57
}

/// Code that runs `instruction` for `length` elements. The length is a constant
/// of the region, a register or part of the initial state, which may then
/// start at a later element.
fn configured(
    random: &mut Random,
    state: &mut State,
    vtype: u32,
    length: u64,
    most: u32,
    instruction: u32,
) -> [u32; 2] {
    const NOP: u32 = 0x0000_0013;
    state.x[10] = length;
    match random.below(5) {
        0 => {
            state.vtype = u64::from(vtype);
            state.vl = length.min(u64::from(most));
            if random.below(2) == 0 {
                state.vstart = random.below(state.vl + 2);
            }
            [instruction, NOP]
        }
        1 | 2 if length < 32 => [vsetivli(length as u32, vtype), instruction],
        _ => [vsetvli(10, vtype), instruction],
    }
}

/// Vector arithmetic encodings without register fields.
fn vector_words() -> Vec<u32> {
    let isa = full_isa();
    let mut found: Vec<(Op, u32, u32)> = Vec::new();
    for funct3 in 0..7u32 {
        for funct6 in 0..64u32 {
            for selector in 0..32u32 {
                // Unary instructions select the operation in the vs1 field.
                let word = (funct6 << 26) | (1 << 25) | (selector << 15) | (funct3 << 12) | 0x57;
                for vs2 in [0, 16 << 20] {
                    let insn = decode(word | vs2, Xlen::Rv64, &isa);
                    let known = found
                        .iter()
                        .any(|&(op, kind, _)| op == insn.op && kind == funct3);
                    if insn.op != Op::Illegal && !known {
                        found.push((insn.op, funct3, word | vs2));
                    }
                }
            }
        }
    }
    found.into_iter().map(|(_, _, word)| word).collect()
}

/// Whether the vs1 field selects the operation.
fn has_selector(word: u32) -> bool {
    let funct3 = word >> 12 & 7;
    let isa = full_isa();
    let op = |field: u32| decode(word & !(31 << 15) | (field << 15), Xlen::Rv64, &isa).op;
    funct3 != 3 && (op(word >> 15 & 31) != op(24) || op(24) != op(8))
}

/// Whether the vs2 field must be zero.
fn has_no_second_source(word: u32) -> bool {
    let changed = word & !(31 << 20) | (16 << 20);
    decode(changed, Xlen::Rv64, &full_isa()).op != decode(word, Xlen::Rv64, &full_isa()).op
}

fn vector_element(random: &mut Random, bits: u32) -> u64 {
    match (bits, random.below(4)) {
        (_, 0) => random.next(),
        (_, 1) => random.below(80),
        (16, 2) => u64::from(random.pick(&HALVES)),
        (32, _) => u64::from(random.pick(&SINGLES)),
        (64, 2) => random.pick(&DOUBLES),
        (64, _) => random.pick(&INTEGERS),
        (_, _) => random.pick(&[0, 0x7f, 0x80, 0xff, 0x7fff, 0x8000, 0xffff, 1]),
    }
}

fn random_vectors(random: &mut Random, state: &mut State, bits: u32) {
    for register in &mut state.v {
        for lane in register.chunks_exact_mut(bits as usize / 8) {
            let value = vector_element(random, bits).to_le_bytes();
            lane.copy_from_slice(&value[..lane.len()]);
        }
    }
}

/// `(vtype without policy, elements)` of every legal vector type.
fn vector_types() -> Vec<(u32, u32)> {
    let mut types = Vec::new();
    for sew in 0..4u32 {
        for lmul in [0u32, 1, 2, 3, 5, 6, 7] {
            let group = if lmul < 4 {
                (VLENB as u32) << lmul
            } else {
                VLENB as u32 >> (8 - lmul)
            };
            let elements = group >> sew;
            if elements != 0 {
                types.push(((sew << 3) | lmul, elements));
            }
        }
    }
    types
}

fn check_vector_arithmetic(xlen: Xlen, seed: u64, cases: usize) {
    let mut harts = Harts::new(xlen);
    let mut random = Random::seeded(seed);
    let words = vector_words();
    assert!(words.len() > 250, "{}", words.len());
    for word in words {
        let selects = has_selector(word);
        for (vtype, most) in vector_types() {
            let bits = 8 << (vtype >> 3);
            for case in 0..scaled(cases) {
                let vtype = vtype | (random.below(4) as u32) << 6;
                let length = match random.below(5) {
                    0 | 1 => u64::from(most),
                    2 => random.below(u64::from(most) + 1),
                    3 => u64::from(most) + random.below(3),
                    _ => 1,
                };
                // Groups that are aligned for every multiplier or arbitrary.
                let field = |random: &mut Random| {
                    let register = random.below(32) as u32;
                    if case % 3 == 2 {
                        register
                    } else {
                        register & 0x18
                    }
                };
                let mut instruction = word & !(31 << 7) | (field(&mut random) << 7);
                if !has_no_second_source(word) {
                    instruction = instruction & !(31 << 20) | (field(&mut random) << 20);
                }
                if !selects {
                    let rs1 = match word >> 12 & 7 {
                        3 => random.below(32) as u32,
                        4..=6 => 11,
                        _ => field(&mut random),
                    };
                    instruction = instruction & !(31 << 15) | (rs1 << 15);
                }
                if random.below(3) == 0 {
                    instruction &= !(1 << 25);
                }
                let mut state = State::new();
                let code = configured(&mut random, &mut state, vtype, length, most, instruction);
                random_vectors(&mut random, &mut state, bits);
                let scalar = vector_element(&mut random, 64);
                state.x[11] = match xlen {
                    Xlen::Rv32 => scalar & 0xffff_ffff,
                    Xlen::Rv64 => scalar,
                };
                state.f[11] = float_operand(&mut random, if bits == 64 { 1 } else { 0 });
                let mode = random.pick(&[0, 0, 0, 1, 2, 3, 4, 5]);
                state.fcsr = (mode << 5) | random.pick(&[0, 1, 1, 31]);
                state.vcsr = random.below(8);
                harts.set_code(&code);
                let insn = decode(instruction, xlen, &full_isa());
                let initial = state.clone();
                harts.compare(&state, 2, &|| {
                    let source = |n: u8| initial.v[usize::from(n & 31)];
                    format!(
                        "{:?} {code:#010x?} vtype {vtype:#x} length {length} fcsr {:#x} \
                         x11 {:#x} f11 {:#x} v{} {:02x?} v{} {:02x?} v{} {:02x?} v0 {:02x?}",
                        insn.op,
                        initial.fcsr,
                        initial.x[11],
                        initial.f[11],
                        insn.rd,
                        source(insn.rd),
                        insn.rs1,
                        source(insn.rs1),
                        insn.rs2,
                        source(insn.rs2),
                        initial.v[0],
                    )
                });
            }
        }
    }
}

#[test]
fn vector_arithmetic_matches_direct_execution_on_rv64() {
    check_vector_arithmetic(Xlen::Rv64, 0x7ec7_0001, 9);
}

#[test]
fn vector_arithmetic_matches_direct_execution_on_rv32() {
    check_vector_arithmetic(Xlen::Rv32, 0x7ec7_0002, 3);
}

/// Every vector load and store encoding without register fields.
fn vector_memory_words() -> Vec<u32> {
    let isa = full_isa();
    let mut words = Vec::new();
    for opcode in [0x07u32, 0x27] {
        for width in [0u32, 5, 6, 7] {
            for fields in 0..8u32 {
                for mode in 0..4u32 {
                    let selectors: &[u32] = if mode == 0 { &[0, 8, 11, 16] } else { &[0] };
                    for &selector in selectors {
                        let word = (fields << 29)
                            | (mode << 26)
                            | (1 << 25)
                            | (selector << 20)
                            | (width << 12)
                            | opcode;
                        if decode(word, Xlen::Rv64, &isa).op != Op::Illegal {
                            words.push(word);
                        }
                    }
                }
            }
        }
    }
    words
}

fn check_vector_memory(xlen: Xlen, seed: u64, cases: usize) {
    let mut harts = Harts::new(xlen);
    let mut random = Random::seeded(seed);
    let words = vector_memory_words();
    assert!(words.len() > 200, "{}", words.len());
    for word in words {
        for (vtype, most) in vector_types() {
            let bits = 8 << (vtype >> 3);
            harts.set_data(&mut random);
            for case in 0..scaled(cases) {
                let length = match random.below(4) {
                    0 | 1 => u64::from(most),
                    2 => random.below(u64::from(most) + 1),
                    _ => 1,
                };
                let group = |random: &mut Random| {
                    let register = random.below(32) as u32;
                    if case % 3 == 2 {
                        register
                    } else {
                        register & 0x18
                    }
                };
                let mut instruction = word | (group(&mut random) << 7) | (12 << 15);
                let mut state = State::new();
                match word >> 26 & 3 {
                    0 => {}
                    2 => {
                        // Strided: x0 or a register.
                        let register = random.pick(&[0u32, 13, 13, 13]);
                        instruction |= register << 20;
                    }
                    _ => instruction |= (random.below(4) as u32 * 8) << 20,
                }
                if random.below(3) == 0 {
                    instruction &= !(1 << 25);
                }
                let code = configured(&mut random, &mut state, vtype, length, most, instruction);
                random_vectors(&mut random, &mut state, bits);
                if word >> 26 & 1 == 1 {
                    // Index registers with small offsets.
                    for register in &mut state.v[8..] {
                        for lane in register.chunks_exact_mut(8) {
                            let value = random.next() & 0x007f_007f_007f_007f;
                            lane.copy_from_slice(&value.to_le_bytes());
                        }
                    }
                }
                state.x[10] = length;
                state.x[12] = match random.below(8) {
                    // Across the end of memory and across pages.
                    0 => MEMORY_LEN as u64 - random.below(140),
                    1 => 0x5000 - random.below(140),
                    2 => (DATA + random.below(0x2000)) & !7,
                    _ => DATA + 0x400 + random.below(0x1800),
                };
                let stride = match random.below(4) {
                    0 => random.below(0x3000).wrapping_sub(0x1800),
                    1 => 0,
                    _ => random.below(80).wrapping_sub(40),
                };
                state.x[13] = match xlen {
                    Xlen::Rv32 => stride & 0xffff_ffff,
                    Xlen::Rv64 => stride,
                };
                harts.set_code(&code);
                let insn = decode(instruction, xlen, &full_isa());
                let initial = state.clone();
                let what = || {
                    format!(
                        "{:?} {code:#010x?} vtype {vtype:#x} length {length} base {:#x} \
                         stride {:#x}",
                        insn.op, initial.x[12], initial.x[13],
                    )
                };
                harts.compare(&state, 2, &what);
                // The first access fills the translation the second one uses.
                harts.compare(&state, 2, &what);
                harts.compare_data(&what);
            }
        }
    }
}

#[test]
fn vector_memory_accesses_match_direct_execution_on_rv64() {
    check_vector_memory(Xlen::Rv64, 0x3e30_0001, 6);
}

#[test]
fn vector_memory_accesses_match_direct_execution_on_rv32() {
    check_vector_memory(Xlen::Rv32, 0x3e30_0002, 3);
}

/// A constant length of 0 needs no access, and the region stays native.
#[test]
fn vector_accesses_of_constant_length_have_native_code() {
    const ECALL: u32 = 0x0000_0073;
    let mut harts = Harts::new(Xlen::Rv64);
    for word in vector_memory_words() {
        for (vtype, most) in vector_types() {
            // The base is x12, the stride or the index register is number 8.
            let second = u32::from(word >> 26 & 3 != 0) * 8;
            let access = word | second << 20 | 12 << 15 | 16 << 7;
            for length in [0, most.min(31)] {
                let code = [vsetivli(length, vtype), access, ECALL];
                harts.set_code(&code);
                let mut state = State::new();
                state.x[12] = DATA + 0x800;
                let interpreted = harts.native.jit_stats().interpreter_fallbacks;
                let what = || format!("{code:#010x?}");
                let after = harts.compare(&state, 3, &what);
                harts.compare_data(&what);
                // The environment call leaves native code. Reserved encodings
                // trap before it.
                if after.pc == CODE + 8 {
                    let interpreted = harts.native.jit_stats().interpreter_fallbacks - interpreted;
                    assert_eq!(interpreted, 1, "{code:#010x?}");
                }
            }
        }
    }
}

/// A binary64 operand reads the NaN box of a binary32 value that was computed
/// before, whether or not the instruction runs in the runtime.
#[test]
fn vector_operands_keep_the_nan_box_of_a_register() {
    const F0_TO_X20: u32 = 0xe200_0a53;
    const FLW_F0: u32 = 12 << 15 | 2 << 12 | 0x07;
    // A region that writes frm checks the rounding mode at every use.
    const WRITE_FRM: u32 = 0x0020_5073;
    let mut harts = Harts::new(Xlen::Rv64);
    for word in vector_words()
        .into_iter()
        .filter(|word| word >> 12 & 7 == 5)
    {
        let instruction = word | 8 << 20 | 8 << 7;
        for vtype in [0xd8, 0xd0] {
            for mode in 0..5 {
                let code = [
                    FLW_F0,
                    vsetivli(1, vtype),
                    instruction,
                    F0_TO_X20,
                    WRITE_FRM,
                ];
                harts.set_code(&code);
                let mut state = State::new();
                state.x[12] = DATA;
                state.v[8] = [0x3f; VLENB];
                state.fcsr = mode << 5;
                harts.compare(&state, 5, &|| format!("{code:#010x?} mode {mode}"));
            }
        }
    }
}

/// CSR accesses that a region compiles.
#[test]
fn unprivileged_csr_accesses_match_direct_execution() {
    let mut random = Random::seeded(0xc5a0);
    for xlen in [Xlen::Rv32, Xlen::Rv64] {
        let mut harts = Harts::new(xlen);
        for csr in [
            Csr::Fflags,
            Csr::Frm,
            Csr::Fcsr,
            Csr::Vstart,
            Csr::Vxsat,
            Csr::Vxrm,
            Csr::Vcsr,
            Csr::Vl,
            Csr::Vtype,
            Csr::Vlenb,
        ] {
            let csr = csr as u16;
            for funct3 in [1u32, 2, 3, 5, 6, 7] {
                for rs1 in [0u32, 1, 10, 31] {
                    for rd in [0u32, 10, 12] {
                        let access = (u32::from(csr) << 20)
                            | (rs1 << 15)
                            | (funct3 << 12)
                            | (rd << 7)
                            | 0x73;
                        harts.set_code(&[access, 0x0000_0013]);
                        for _ in 0..4 {
                            let mut state = State::new();
                            state.x[10] = random.next() & 0xffff_ffff;
                            state.x[1] = random.below(256);
                            state.x[31] = random.below(8);
                            state.fcsr = random.below(256) as u32;
                            state.vcsr = random.below(8);
                            state.vstart = random.below(16);
                            state.vtype = 0xc0;
                            state.vl = random.below(17);
                            harts.compare(&state, 2, &|| {
                                format!("{xlen:?} {access:#010x} csr {csr:#x}")
                            });
                        }
                    }
                }
            }
        }
    }
}

/// Instructions of a loop, its registers and the count register.
struct Kernel {
    name: &'static str,
    words: Vec<u32>,
    state: State,
    iterations: u64,
}

fn r_type(opcode: u32, funct3: u32, funct7: u32, rd: u32, rs1: u32, rs2: u32) -> u32 {
    (funct7 << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode
}

fn i_type(opcode: u32, funct3: u32, rd: u32, rs1: u32, imm: i32) -> u32 {
    ((imm as u32) << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode
}

fn s_type(opcode: u32, funct3: u32, rs1: u32, rs2: u32, imm: u32) -> u32 {
    ((imm >> 5) << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | ((imm & 31) << 7) | opcode
}

/// `bne rs1, x0, -4 * back`
fn loop_while(rs1: u32, back: usize) -> u32 {
    let offset = (back as i32 * -4) as u32;
    (offset >> 12 & 1) << 31
        | (offset >> 5 & 0x3f) << 25
        | rs1 << 15
        | 1 << 12
        | (offset >> 1 & 0xf) << 8
        | (offset >> 11 & 1) << 7
        | 0x63
}

fn kernels() -> Vec<Kernel> {
    let addi = |rd, rs1, imm| i_type(0x13, 0, rd, rs1, imm);
    let mut scalar = vec![
        i_type(0x03, 3, 5, 11, 0),      // ld x5, 0(x11)
        i_type(0x03, 2, 6, 11, 8),      // lw x6, 8(x11)
        r_type(0x33, 0, 0, 7, 7, 5),    // add x7, x7, x5
        i_type(0x13, 1, 28, 5, 13),     // slli x28, x5, 13
        i_type(0x13, 5, 29, 5, 7),      // srli x29, x5, 7
        r_type(0x33, 4, 0, 28, 28, 29), // xor x28, x28, x29
        r_type(0x33, 0, 1, 30, 28, 6),  // mul x30, x28, x6
        r_type(0x3b, 0, 0, 31, 30, 7),  // addw x31, x30, x7
        s_type(0x23, 3, 12, 31, 0),     // sd x31, 0(x12)
        i_type(0x13, 7, 13, 10, 0x3f8), // andi x13, x10, 0x3f8
        r_type(0x33, 0, 0, 11, 14, 13), // add x11, x14, x13
        r_type(0x33, 0, 0, 12, 15, 13), // add x12, x15, x13
        addi(10, 10, -1),
    ];
    scalar.push(loop_while(10, scalar.len()));

    let fld = |rd, imm| i_type(0x07, 3, rd, 11, imm);
    let fused = |rd: u32, rs1: u32, rs2: u32, rs3: u32| {
        (rs3 << 27) | (1 << 25) | (rs2 << 20) | (rs1 << 15) | (7 << 12) | (rd << 7) | 0x43
    };
    let mut float = vec![
        fld(1, 0),
        fld(2, 8),
        r_type(0x53, 7, 0b0001001, 3, 1, 2), // fmul.d f3, f1, f2
        r_type(0x53, 7, 0b0000001, 4, 4, 3), // fadd.d f4, f4, f3
        fused(5, 1, 6, 2),                   // fmadd.d f5, f1, f6, f2
        r_type(0x53, 7, 0b0000101, 7, 5, 3), // fsub.d f7, f5, f3
        r_type(0x53, 0, 0b0010101, 8, 7, 1), // fmin.d f8, f7, f1
        r_type(0x53, 1, 0b1010001, 5, 8, 2), // flt.d x5, f8, f2
        r_type(0x33, 0, 0, 7, 7, 5),         // add x7, x7, x5
        s_type(0x27, 3, 12, 7, 0),           // fsd f7, 0(x12)
        i_type(0x13, 7, 13, 10, 0x3f0),
        r_type(0x33, 0, 0, 11, 14, 13),
        r_type(0x33, 0, 0, 12, 15, 13),
        addi(10, 10, -1),
    ];
    float.push(loop_while(10, float.len()));

    let vv = |funct3: u32, funct6: u32, vd: u32, vs2: u32, vs1: u32| {
        (funct6 << 26) | (1 << 25) | (vs2 << 20) | (vs1 << 15) | (funct3 << 12) | (vd << 7) | 0x57
    };
    let access =
        |opcode: u32, vd: u32, rs1: u32| (1 << 25) | (rs1 << 15) | (6 << 12) | (vd << 7) | opcode;
    // e32, m2: 8 elements for every pass.
    let mut vector = vec![
        vsetvli(16, 0xd1),
        access(0x07, 8, 11),             // vle32.v v8, (x11)
        access(0x07, 10, 12),            // vle32.v v10, (x12)
        vv(0b010, 0b100101, 12, 8, 10),  // vmul.vv v12, v8, v10
        vv(0b000, 0b000000, 14, 12, 8),  // vadd.vv v14, v12, v8
        vv(0b011, 0b101000, 16, 14, 3),  // vsrl.vi v16, v14, 3
        vv(0b000, 0b001011, 18, 16, 10), // vxor.vv v18, v16, v10
        vv(0b001, 0b000000, 20, 20, 24), // vfadd.vv v20, v20, v24
        access(0x27, 18, 12),            // vse32.v v18, (x12)
        i_type(0x13, 7, 13, 10, 0x3f0),
        r_type(0x33, 0, 0, 11, 14, 13),
        r_type(0x33, 0, 0, 12, 15, 13),
        addi(10, 10, -1),
    ];
    // The first instruction configures the unit once.
    vector.push(loop_while(10, vector.len()));

    let mut base = State::new();
    base.x[11] = DATA;
    base.x[12] = DATA + 0x1000;
    base.x[14] = DATA;
    base.x[15] = DATA + 0x1000;
    base.x[16] = 8;
    base.f[4] = 0;
    base.f[6] = 1.25f64.to_bits();
    for register in &mut base.v[16..] {
        for lane in register.chunks_exact_mut(4) {
            lane.copy_from_slice(&1.5f32.to_le_bytes());
        }
    }
    [("scalar", scalar), ("float", float), ("vector", vector)]
        .into_iter()
        .map(|(name, words)| Kernel {
            name,
            words,
            state: base.clone(),
            iterations: 0,
        })
        .collect()
}

fn kernel_harts() -> Harts {
    let mut harts = Harts::new(Xlen::Rv64);
    // Values that are ordinary numbers of both formats.
    for (i, lane) in harts.data.chunks_exact_mut(8).enumerate() {
        let value = 1.0 + (i % 97) as f64 * 0.5;
        lane.copy_from_slice(&value.to_le_bytes());
    }
    let data = harts.data.clone();
    harts.native.write_memory(DATA, &data).unwrap();
    harts.direct.write_memory(DATA, &data).unwrap();
    harts
}

#[test]
fn kernels_match_direct_execution() {
    for mut kernel in kernels() {
        let mut harts = kernel_harts();
        harts.set_code(&kernel.words);
        for iterations in [1, 7, 1000] {
            kernel.iterations = iterations;
            kernel.state.x[10] = iterations;
            let count = kernel.words.len() as u64 * iterations;
            for budget in [count, count / 2, count / 3 + 1] {
                let what = || format!("{} kernel, {budget} instructions", kernel.name);
                harts.compare(&kernel.state, budget, &what);
                harts.compare_data(&what);
            }
        }
    }
}

/// Time per guest instruction of three loops. Run alone with optimization:
/// `cargo test -p rax-isa-riscv --features smir-jit --test native_lowering --
/// --ignored --nocapture --test-threads=1 measure_kernels`.
#[test]
#[ignore = "measurement"]
fn measure_kernels() {
    const ITERATIONS: u64 = 4_000_000;
    const REPETITIONS: usize = 9;
    for mut kernel in kernels() {
        let mut harts = kernel_harts();
        harts.set_code(&kernel.words);
        kernel.state.x[10] = ITERATIONS;
        let count = kernel.words.len() as u64 * ITERATIONS;
        let mut samples = Vec::new();
        for _ in 0..REPETITIONS {
            kernel.state.install(&mut harts.native);
            let start = std::time::Instant::now();
            let exit = harts.native.run_jit(count, OptLevel::O2);
            samples.push(start.elapsed().as_nanos() as f64 / count as f64);
            assert_eq!(exit, RiscVExit::Continue);
            assert_eq!(harts.native.x(10), 0);
        }
        samples.sort_by(f64::total_cmp);
        println!(
            "[timing] host={} kernel={} instructions={count} ns/instruction min={:.4} \
             median={:.4} max={:.4}",
            std::env::consts::ARCH,
            kernel.name,
            samples[0],
            samples[REPETITIONS / 2],
            samples[REPETITIONS - 1],
        );
    }
}

/// Time that single instructions add to a loop. Run like `measure_kernels`.
/// `RAX_RISCV_WORDS` replaces the instructions by its own: sequences separated by
/// spaces of hexadecimal words separated by commas.
#[test]
#[ignore = "measurement"]
fn measure_instructions() {
    const ITERATIONS: u64 = 200_000;
    const REPETITIONS: usize = 9;
    let instructions: [(&str, u32); 32] = [
        ("addi x7, x7, 1", 0x0013_8393),
        ("csrr x5, sscratch", 0x1400_22f3),
        ("csrw sscratch, x5", 0x1402_9073),
        ("csrr x5, sepc", 0x1410_22f3),
        ("csrr x5, sstatus", 0x1000_22f3),
        ("csrsi sstatus, 2", 0x1001_6073),
        ("rdcycle x5", 0xc000_22f3),
        ("rdtime x5", 0xc010_22f3),
        ("vadd.vv v8, v16, v20", 0x030a_0457),
        ("vlse32.v v8, (x11), x16", 0x0b05_e407),
        ("vsse32.v v8, (x11), x16", 0x0b05_e427),
        ("vlse32.v v8, (x11), x16, v0.t", 0x0905_e407),
        ("vse8.v v8, (x11), v0.t", 0x0005_8427),
        ("vluxei8.v v8, (x11), v16", 0x0705_8407),
        // The end of a page lies 8 bytes behind x12.
        ("vle32.v v8, (x12)", 0x0206_6407),
        ("vse32.v v8, (x12)", 0x0206_6427),
        ("vle8.v v8, (x12)", 0x0206_0407),
        ("vle32.v v8, (x12), v0.t", 0x0006_6407),
        ("vlseg2e8.v v8, (x12)", 0x2206_0407),
        ("vdiv.vv v8, v16, v20", 0x870a_2457),
        ("vremu.vv v8, v16, v20", 0x8b0a_2457),
        ("vcompress.vm v8, v16, v0", 0x5f00_2457),
        ("vfclass.v v8, v16", 0x4f08_1457),
        ("vmsbf.m v8, v16", 0x5300_a457),
        ("viota.m v8, v16", 0x5308_2457),
        ("fadd.s f1, f2, f3, rtz", 0x0031_10d3),
        ("fround.d f1, f2", 0x4241_70d3),
        ("fcvtmod.w.d x5, f2, rtz", 0xc281_12d3),
        ("vsetvl x5, x17, x18", 0x8128_f2d7),
        ("lr.w x5, (x11)", 0x1005_a2af),
        ("sc.w x6, x5, (x11)", 0x1855_a32f),
        ("cbo.flush (x11)", 0x0025_a00f),
    ];
    let mut instructions: Vec<(&str, Vec<u32>)> = instructions
        .into_iter()
        .map(|(name, word)| (name, vec![word]))
        .collect();
    let sequences = std::env::var("RAX_RISCV_WORDS").unwrap_or_default();
    if !sequences.is_empty() {
        instructions.truncate(1);
        for sequence in sequences.split_whitespace() {
            let words = sequence
                .split(',')
                .map(|word| u32::from_str_radix(word, 16));
            instructions.push((sequence, words.collect::<Result<_, _>>().unwrap()));
        }
    }
    // (vl, vtype): e32 m1 full and short, e8 m2 full.
    for (vl, vtype) in [(4, 0xd0), (3, 0xd0), (32, 0xc1)] {
        let mut base = 0.0;
        for (name, words) in &instructions {
            let is_vector = name.starts_with('v') && !name.starts_with("vset");
            if (vl, vtype) != (4, 0xd0) && !is_vector && base != 0.0 {
                continue;
            }
            // There is no floating-point format of 8 bits.
            if vtype == 0xc1 && name.starts_with("vf") {
                continue;
            }
            let mut harts = kernel_harts();
            let mut code = words.clone();
            code.extend([i_type(0x13, 0, 10, 10, -1), loop_while(10, words.len() + 1)]);
            harts.set_code(&code);
            let mut state = State::new();
            state.x[10] = ITERATIONS;
            state.x[11] = DATA;
            state.x[12] = 0x5000 - 8;
            state.x[16] = 8;
            state.x[17] = 4;
            state.x[18] = 0xd0;
            state.f[2] = 1.5f64.to_bits();
            state.f[3] = u64::from(1.5f32.to_bits()) | 0xffff_ffff_0000_0000;
            (state.vl, state.vtype) = (vl, vtype);
            state.v[0] = [0x5a; VLENB];
            for (n, register) in state.v.iter_mut().enumerate().skip(16) {
                *register = std::array::from_fn(|i| (n * 5 + i * 8) as u8);
            }
            let mut best = f64::MAX;
            for _ in 0..REPETITIONS {
                state.install(&mut harts.native);
                let start = std::time::Instant::now();
                harts
                    .native
                    .run_jit(code.len() as u64 * ITERATIONS, OptLevel::O2);
                best = best.min(start.elapsed().as_nanos() as f64 / ITERATIONS as f64);
                assert_eq!(harts.native.x(10), 0, "{name}");
            }
            if base == 0.0 {
                base = best;
            }
            println!(
                "[timing] host={} vl={vl} vtype={vtype:#x} {name}: {:.1} ns",
                std::env::consts::ARCH,
                best - base,
            );
        }
    }
}

/// The decoder used by the tables above agrees with the hart's.
#[test]
fn tables_name_instructions_of_the_hart() {
    let insn: Insn = decode(vsetvli(10, 0xd1), Xlen::Rv64, &full_isa());
    assert_eq!(insn.op, Op::Vsetvli);
    assert_eq!(insn.imm, 0xd1);
    let insn = decode(vsetivli(5, 0xc0), Xlen::Rv64, &full_isa());
    assert_eq!((insn.op, insn.rs1), (Op::Vsetivli, 5));
}
