//! Samples of every instruction that the decoder knows, and random hart states
//! to execute them in.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use rax_model_riscv::decode::{decode, decode_compressed};
use rax_model_riscv::vector::VLENB;
use rax_model_riscv::{Csr, FlatMemory, Insn, Isa, Op, RiscVConfig, Xlen, csr};

use super::config;
use crate::cpu::RiscVCpu;

/// Start of guest RAM. Small register values do not point into it.
pub const RAM: u64 = 0x8000_0000;
pub const RAM_LEN: usize = 0x40_0000;
/// Address of the instruction under test.
pub const CODE: u64 = RAM + 0x1000;
/// Center of the addresses that generated pointers hold.
pub const DATA: u64 = RAM + 0x20_0000;
/// Pointers differ from [`DATA`] by at most this number of bytes.
const POINTER_SPREAD: u64 = 0x1000;
/// Instructions after the one under test. `fence.i` starts a block of its own.
const FENCE_I: u32 = 0x0000_100f;
/// Encodings kept for an instruction, chosen with [`WALK_SEED`].
const SAMPLES: usize = 8;
const WALK_SEED: u64 = 0x3a1_7e5;

/// The number in the environment variable `name`, or `default`.
pub fn setting(name: &str, default: u64) -> u64 {
    std::env::var(name).map_or(default, |value| value.parse().unwrap())
}

/// `RAX_RISCV_JIT_SEED` selects other random numbers than the default ones.
pub fn seed_or(default: u64) -> u64 {
    setting("RAX_RISCV_JIT_SEED", default)
}

/// Xorshift generator, so that a failure can be repeated from its seed.
#[derive(Clone)]
pub struct Random(u64);

impl Random {
    pub fn new(seed: u64) -> Self {
        assert_ne!(seed, 0);
        Self(seed)
    }

    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    pub fn below(&mut self, bound: u64) -> u64 {
        self.next() % bound
    }

    pub fn one_in(&mut self, chance: u64) -> bool {
        self.below(chance) == 0
    }
}

/// One encoding and the hart configuration that decodes it.
#[derive(Clone, Copy)]
pub struct Sample {
    pub config: RiscVConfig,
    pub insn: Insn,
}

/// Up to `limit` sampled encodings.
#[derive(Default)]
struct Samples {
    seen: u64,
    kept: Vec<Sample>,
}

impl Samples {
    fn offer(&mut self, sample: Sample, limit: usize, random: &mut Random) {
        self.seen += 1;
        if self.kept.len() < limit {
            self.kept.push(sample);
        } else {
            let index = random.below(self.seen) as usize;
            if let Some(slot) = self.kept.get_mut(index) {
                *slot = sample;
            }
        }
    }
}

/// What one entry stands for: an operation, or the register of a CSR access.
type Identity = (u32, Option<u16>);

/// The entry of an instruction. `None` for encodings without an implementation.
fn identity(insn: &Insn, config: &RiscVConfig) -> Option<Identity> {
    match insn.op {
        Op::Illegal => None,
        Op::Csrrw | Op::Csrrs | Op::Csrrc | Op::Csrrwi | Op::Csrrsi | Op::Csrrci => {
            let implemented = match Csr::from_addr(insn.csr) {
                Some(Csr::Jvt) => config.isa.zcmt,
                Some(Csr::CycleH | Csr::TimeH | Csr::InstretH) => config.xlen == Xlen::Rv32,
                Some(_) => true,
                None => matches!(insn.csr, csr::SATP | csr::MTINST | csr::MTVAL2),
            };
            implemented.then_some((Op::Csrrw as u32, Some(insn.csr)))
        }
        op => Some((op as u32, None)),
    }
}

fn entry_name(insn: &Insn) -> String {
    match insn.op {
        Op::Csrrw | Op::Csrrs | Op::Csrrc | Op::Csrrwi | Op::Csrrsi | Op::Csrrci => {
            format!("Csr {}", csr::csr_name(insn.csr))
        }
        op => format!("{op:?}"),
    }
}

/// Number of encodings to keep. Most encodings of some instructions trap,
/// because a register field must be aligned, a vector type is not supported or
/// a CSR is read-only. Scalar floating-point instructions have six rounding
/// modes.
fn sample_limit(insn: &Insn) -> usize {
    const FLOATING_POINT: [u32; 5] = [0x43, 0x47, 0x4b, 0x4f, 0x53];
    const SYSTEM: u32 = 0x73;
    /// Scalar and vector accesses share two major opcodes.
    const VECTOR: [u32; 3] = [0x07, 0x27, 0x57];
    let major = insn.raw & 0x7f;
    if FLOATING_POINT.contains(&major) || VECTOR.contains(&major) || major == SYSTEM {
        4 * SAMPLES
    } else {
        SAMPLES
    }
}

/// Hart configurations that together enable every extension, with the major
/// opcodes that the added extensions use. An encoding can have different
/// meanings in them, so an instruction is sampled only in the first
/// configuration that has it.
fn configurations(xlen: Xlen) -> Vec<(RiscVConfig, Vec<u32>)> {
    const SYSTEM: u32 = 0x73;
    let standard = Isa::rv64gc();
    let isas = [
        (standard, (0..32).map(|major| (major << 2) | 0b11).collect()),
        (
            Isa {
                zcmp: true,
                zcmt: true,
                ..standard
            },
            vec![SYSTEM],
        ),
        (
            Isa {
                q: true,
                ..standard
            },
            vec![0x07, 0x27, 0x43, 0x47, 0x4b, 0x4f, 0x53],
        ),
        (
            Isa {
                zilsd: true,
                zclsd: true,
                ..standard
            },
            vec![0x03, 0x23],
        ),
        (
            Isa {
                xandes: true,
                ..standard
            },
            vec![0x0b, 0x2b, 0x5b],
        ),
        (
            Isa {
                xthead: true,
                ..standard
            },
            vec![0x0b],
        ),
        (
            Isa {
                xhazard3: true,
                ..standard
            },
            vec![0x0b, 0x33],
        ),
        (
            Isa {
                xida_sltw: true,
                ..standard
            },
            vec![0x3b],
        ),
        (Isa::ti50(), vec![0x0b, 0x2b]),
    ];
    isas.into_iter()
        .map(|(isa, opcodes)| (config(xlen, isa), opcodes))
        .collect()
}

/// Offer every encoding class of the 32-bit instructions with `opcodes` to
/// `visit`. The fields that select an instruction are exhaustive, register
/// fields are sampled.
fn words(opcodes: &[u32], random: &mut Random, mut visit: impl FnMut(u32, &mut Random)) {
    for &opcode in opcodes {
        for funct3 in 0..8u32 {
            for upper in 0..1u32 << 12 {
                let class = (upper << 20) | (funct3 << 12) | opcode;
                // Hints and system instructions fix both registers at x0.
                visit(class, random);
                visit(class | (10 << 15), random);
                let registers = random.next() as u32;
                let rd = registers & 0x1f;
                let rs1 = (registers >> 5) & 0x1f;
                visit(class | (rs1 << 15) | (rd << 7), random);
                // Register pairs and groups.
                visit(class | ((rs1 & 0x18) << 15) | ((rd & 0x18) << 7), random);
            }
            if opcode == 0x57 {
                // The rs1 field selects the unary vector instructions. `vid.v`
                // has no source.
                for selector in 0..1u32 << 13 {
                    let vs2 = if selector >> 12 == 0 { 16 } else { 0 };
                    let word = (((selector >> 5) & 0x7f) << 25)
                        | (vs2 << 20)
                        | ((selector & 0x1f) << 15)
                        | (funct3 << 12)
                        | (8 << 7)
                        | opcode;
                    visit(word, random);
                }
            }
        }
    }
}

/// Sampled encodings of every instruction by name.
pub type Instructions = BTreeMap<String, Vec<Sample>>;

/// Every instruction of a register width with about [`SAMPLES`] encodings.
pub fn instructions(xlen: Xlen) -> &'static Instructions {
    static RV32: OnceLock<Instructions> = OnceLock::new();
    static RV64: OnceLock<Instructions> = OnceLock::new();
    let instructions = match xlen {
        Xlen::Rv32 => &RV32,
        Xlen::Rv64 => &RV64,
    };
    instructions.get_or_init(|| walk(xlen))
}

fn walk(xlen: Xlen) -> Instructions {
    let mut random = Random::new(seed_or(WALK_SEED));
    let mut found: BTreeMap<Identity, Samples> = BTreeMap::new();
    for (config, opcodes) in configurations(xlen) {
        let mut added: BTreeMap<Identity, Samples> = BTreeMap::new();
        let mut offer = |insn: Insn, random: &mut Random| {
            let Some(identity) = identity(&insn, &config) else {
                return;
            };
            if !found.contains_key(&identity) {
                added.entry(identity).or_default().offer(
                    Sample { config, insn },
                    sample_limit(&insn),
                    random,
                );
            }
        };
        for half in 1..=u16::MAX {
            if half & 0b11 != 0b11 {
                offer(decode_compressed(half, xlen, &config.isa), &mut random);
            }
        }
        words(&opcodes, &mut random, |word, random| {
            offer(decode(word, xlen, &config.isa), random);
        });
        found.extend(added);
    }
    found
        .into_values()
        .map(|samples| (entry_name(&samples.kept[0].insn), samples.kept))
        .collect()
}

/// Register values and vector state of one execution.
#[derive(Clone, Debug)]
pub struct State {
    pub x: [u64; 32],
    pub f: [u64; 32],
    pub v: Vec<[u8; VLENB as usize]>,
    pub fcsr: u32,
    pub vl: u64,
    pub vtype: u64,
    pub vstart: u64,
    pub vcsr: u64,
}

impl State {
    /// A state in which most accesses succeed. With `wild`, registers also hold
    /// boundary values and bad pointers.
    pub fn random(random: &mut Random, wild: bool) -> Self {
        // m1, m2, m4, m8, mf8, mf4 and mf2.
        let lmul = [0, 0, 0, 1, 2, 3, 5, 6, 7][random.below(9) as usize];
        // A fraction of a register holds an element of every supported width.
        let widths = if lmul < 4 { 4 } else { lmul - 4 };
        let sew = random.below(widths);
        let elements = match lmul {
            0..=3 => (VLENB >> sew) << lmul,
            _ => (VLENB >> sew) >> (8 - lmul),
        };
        let vl = if wild && random.one_in(4) {
            random.below(elements + 1)
        } else {
            elements
        };
        let policy = random.below(4) << 6;
        let rounding = random.below(5) as u32;
        let mut state = Self {
            x: [0; 32],
            f: [0; 32],
            v: vec![[0; VLENB as usize]; 32],
            fcsr: (rounding << 5) | (random.below(32) as u32),
            vl,
            vtype: policy | (sew << 3) | lmul,
            vstart: if wild && random.one_in(8) {
                random.below(elements + 1)
            } else {
                0
            },
            vcsr: random.below(8),
        };
        for value in &mut state.x[1..] {
            *value = integer(random, wild);
        }
        for value in &mut state.f {
            *value = float(random);
        }
        for register in &mut state.v {
            fill_vector(random, register, wild);
        }
        state
    }

    /// A state like in compiled programs: the default rounding modes and
    /// floating-point values of one format with a magnitude around one.
    pub fn typical(random: &mut Random) -> Self {
        let mut state = Self::random(random, false);
        state.fcsr = 1;
        state.vcsr = 0;
        if random.one_in(2) {
            state.vl = 1 + random.below(state.vl);
        }
        let format = if random.one_in(2) {
            (state.vtype >> 3) & 0b11
        } else {
            1 + random.below(3)
        };
        for register in &mut state.f {
            let sign = random.below(2);
            // From one up to four.
            *register = match format {
                0 | 1 => 0xffff_ffff_ffff_0000 | (sign << 15) | (0x3c00 + random.below(0x0800)),
                2 => {
                    0xffff_ffff_0000_0000 | (sign << 31) | (0x3f80_0000 + random.below(0x0100_0000))
                }
                _ => (sign << 63) | (0x3ff0_0000_0000_0000 + random.below(1 << 53)),
            };
        }
        for lane in state.v.iter_mut().flat_map(|v| v.chunks_exact_mut(8)) {
            let bytes = random.next().to_le_bytes();
            // Small values in every element width.
            lane.copy_from_slice(&bytes.map(|byte| 0x3e | (byte & 0x81)));
        }
        state
    }

    /// Give the base register of a memory access a valid pointer.
    pub fn with_base(mut self, random: &mut Random, insn: &Insn) -> Self {
        if insn.rs1 != 0 {
            self.x[usize::from(insn.rs1)] = pointer(random);
        }
        if insn.len == 2 {
            // Stack accesses of compressed instructions.
            self.x[2] = pointer(random) & !0xf;
        }
        self
    }

    pub fn install(&self, cpu: &mut RiscVCpu) {
        for index in 0..32u8 {
            cpu.set_x(index, self.x[usize::from(index)]);
            cpu.set_f(index, self.f[usize::from(index)]);
            cpu.set_vreg(index, &self.v[usize::from(index)]);
        }
        cpu.set_fcsr(self.fcsr);
        cpu.set_vl_vtype(self.vl, self.vtype);
        cpu.set_vstart(self.vstart);
        cpu.set_vcsr(self.vcsr);
    }
}

fn pointer(random: &mut Random) -> u64 {
    let spread = random.below(2 * POINTER_SPREAD);
    let alignment = [1, 2, 4, 8, 16, 64][random.below(6) as usize];
    (DATA - POINTER_SPREAD + spread) & !(alignment - 1)
}

fn integer(random: &mut Random, wild: bool) -> u64 {
    match random.below(if wild { 8 } else { 3 }) {
        0 | 1 => pointer(random),
        2 | 3 => random.below(64),
        4 => random.next(),
        5 => random.next() as i32 as u64,
        6 => {
            let edges = [
                0,
                1,
                u64::MAX,
                i64::MIN as u64,
                i64::MAX as u64,
                i64::from(i32::MIN) as u64,
                i32::MAX as u64,
                0xaaaa_aaaa_aaaa_aaaa,
            ];
            edges[random.below(edges.len() as u64) as usize]
        }
        _ => 1 << random.below(64),
    }
}

fn float(random: &mut Random) -> u64 {
    const NAN_BOX_S: u64 = 0xffff_ffff_0000_0000;
    const NAN_BOX_H: u64 = 0xffff_ffff_ffff_0000;
    let half = |bits: u16| NAN_BOX_H | u64::from(bits);
    let pick = random.next();
    let index = (pick >> 32) as usize % 12;
    match pick % 7 {
        0 => {
            let values = [
                0.0,
                -0.0,
                1.0,
                -1.5,
                3.25,
                1e30,
                -1e-30,
                2147483647.0,
                -2147483649.0,
                0.5,
                1e-45,
                7.0,
            ];
            NAN_BOX_S | u64::from((values[index] as f32).to_bits())
        }
        1 => {
            let values = [
                0.0,
                -0.0,
                1.0,
                -1.5,
                3.25,
                1e300,
                -1e-300,
                2147483647.5,
                -9.3e18,
                0.5,
                5e-324,
                7.0,
            ];
            f64::to_bits(values[index])
        }
        2 => {
            let special = [
                0x7f80_0000,
                0xff80_0000,
                0x7fc0_0000,
                0x7f80_0001,
                0xffc1_2345,
                0x0000_0001,
                0x807f_ffff,
                0x0080_0000,
                0x7f7f_ffff,
                0x4f00_0000,
                0xcf00_0000,
                0x5f00_0000u32,
            ];
            NAN_BOX_S | u64::from(special[index])
        }
        3 => {
            let special = [
                0x7ff0_0000_0000_0000,
                0xfff0_0000_0000_0000,
                0x7ff8_0000_0000_0000,
                0x7ff0_0000_0000_0001,
                0xfff8_1234_5678_9abc,
                0x0000_0000_0000_0001,
                0x800f_ffff_ffff_ffff,
                0x0010_0000_0000_0000,
                0x7fef_ffff_ffff_ffff,
                0x41e0_0000_0000_0000,
                0xc3e0_0000_0000_0000,
                0x36a0_0000_0000_0000u64,
            ];
            special[index]
        }
        4 => {
            let values = [
                0x0000, 0x8000, 0x3c00, 0xbe00, 0x7c00, 0xfc00, 0x7e00, 0x7c01, 0x0001, 0x7bff,
                0x4200, 0x0400,
            ];
            half(values[index])
        }
        5 => NAN_BOX_S | (random.next() >> 32),
        _ => random.next(),
    }
}

/// Elements that are small as indexes of every width, or arbitrary bytes.
fn fill_vector(random: &mut Random, register: &mut [u8; VLENB as usize], wild: bool) {
    let small = !wild || random.one_in(2);
    for lane in register.chunks_exact_mut(8) {
        let value = if small {
            random.below(16) << 3
        } else if random.one_in(2) {
            float(random)
        } else {
            random.next()
        };
        lane.copy_from_slice(&value.to_le_bytes());
    }
}

/// A hart with RAM at [`RAM`] whose data window holds random bytes.
pub fn hart(config: RiscVConfig, seed: u64) -> RiscVCpu {
    let mut cpu = RiscVCpu::new(config, Box::new(FlatMemory::new(RAM, RAM_LEN)));
    let mut random = Random::new(seed);
    let bytes: Vec<u8> = (0..WINDOW_LEN / 8)
        .flat_map(|_| random.next().to_le_bytes())
        .collect();
    cpu.write_memory(WINDOW, &bytes).unwrap();
    cpu
}

/// The memory that pointers with small offsets reach.
pub const WINDOW: u64 = DATA - 0x4000;
pub const WINDOW_LEN: usize = 0x8000;

/// Place `insn` at [`CODE`] so that its block ends after it.
pub fn place(cpu: &mut RiscVCpu, insn: &Insn) {
    let mut code = insn.raw.to_le_bytes()[..usize::from(insn.len)].to_vec();
    code.extend(FENCE_I.to_le_bytes());
    cpu.write_memory(CODE, &code).unwrap();
    cpu.invalidate_jit_fast_tlb();
}

#[test]
fn samples_cover_every_extension_and_keep_their_configuration() {
    let rv64 = instructions(Xlen::Rv64);
    let rv32 = instructions(Xlen::Rv32);
    for name in [
        "Addi",
        "AmocasQ",
        "FaddQ",
        "Vadd",
        "VzextVf8",
        "CmPush",
        "CmJalt",
        "NdsBfoz",
        "ThLdd",
        "ThVmaqa",
        "H3Bextm",
        "Sltw",
        "CboZero",
        "Mret",
        "SinvalVma",
        "Csr satp",
        "Csr fcsr",
        "HlvD",
        "Pause",
        "NtlAll",
        "Aes64ks1i",
    ] {
        assert!(rv64.contains_key(name), "RV64 {name}");
    }
    for name in [
        "LdPair",
        "SdPair",
        "Zip",
        "Aes32esmi",
        "Sha512Sum0r",
        "FmvpDX",
        "Grevi",
        "Pcnt",
        "Csr cycleh",
    ] {
        assert!(rv32.contains_key(name), "RV32 {name}");
    }
    for (name, samples) in rv64.iter().chain(rv32) {
        assert!(!samples.is_empty(), "{name}");
        for sample in samples {
            let insn = &sample.insn;
            let decoded = if insn.len == 2 {
                decode_compressed(insn.raw as u16, sample.config.xlen, &sample.config.isa)
            } else {
                decode(insn.raw, sample.config.xlen, &sample.config.isa)
            };
            assert_eq!(decoded.op, insn.op, "{name}");
        }
    }
}
