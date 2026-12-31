//! FMA and F16C with operands for which the order and the precision of the steps
//! decide about the result: sums that cancel or tie, results next to the limits of
//! a format, and exponents next to those that a sequence of SSE instructions
//! accepts.
//!
//! The interpreter calculates with integers. An x86-64 host has the instructions,
//! or runs the sequences, which use the arithmetic of its FP32 and FP64.

use super::super::profile::InsnClass;
use super::census::differential::{Random, unreliable_exceptions};
use super::census::machine::{Machine, Mode};
use super::host::{HostLevel, REDUCED};
use super::random_operands::{host_name, on_level, setting};

/// `RAX_SPLIT_SEED` replaces it.
const SEED: u64 = 0xF05E_D0A1;
/// Operands of each instruction.
const STATES: usize = 200;
const MXCSR: u32 = 0x1F80;
/// DAZ and FTZ.
const FLUSH: [u32; 4] = [0, 0x0040, 0x8000, 0x8040];

/// XMM1 to XMM3 with their upper halves, and MXCSR.
type Operands = ([[u64; 4]; 3], u32);

/// The instructions run on this host, and on one that lacks some of them.
fn on_every_level(body: impl Fn(Option<HostLevel>)) {
    for level in [None, Some(REDUCED)] {
        on_level(level, || body(level));
    }
}

/// Whether the host itself runs the VEX instructions.
#[cfg(target_arch = "x86_64")]
fn uses_vex_instructions() -> bool {
    rax_smir_x86_64::lower::X86_64Lowerer::split_blocks_use_ymm()
}

#[cfg(target_arch = "aarch64")]
fn uses_vex_instructions() -> bool {
    false
}

/// Compare `insn`, which reads and writes the registers 1 to 3, for all
/// `operands`. Returns the number of different results.
fn compare(
    insn: &[u8],
    level: Option<HostLevel>,
    operands: impl Iterator<Item = Operands>,
) -> usize {
    let mut code = insn.to_vec();
    code.push(0xF4);
    let mut native = Machine::new(Mode::Long);
    let mut direct = Machine::new(Mode::Long);
    let pc = native.load(&code);
    assert_eq!(direct.load(&code), pc);
    let region = native.cpu.jit_compile_region().unwrap().unwrap();
    let class = region.profile.class_at(pc);
    assert_eq!(class, Some(InsnClass::Native), "{insn:02x?}");
    // Rosetta records other exceptions for some instructions.
    let unreliable = if uses_vex_instructions() {
        unreliable_exceptions(insn)
    } else {
        0
    };

    let mut results = std::collections::BTreeSet::new();
    for (registers, mxcsr) in operands {
        let mut outcomes = [&mut native, &mut direct].map(|machine| {
            machine.reset_cpu();
            let cpu = &mut machine.cpu;
            cpu.regs.rip = pc;
            cpu.mxcsr = mxcsr;
            for (index, [a, b, c, d]) in registers.into_iter().enumerate() {
                cpu.regs.xmm[index + 1] = [a, b];
                cpu.regs.ymm_high[index + 1] = [c, d];
            }
            machine
        });
        outcomes[0].cpu.jit_run_region(&region);
        outcomes[1].cpu.step().unwrap();
        let [native, direct] = outcomes.map(|machine| {
            let cpu = &machine.cpu;
            assert_eq!(cpu.regs.rip, pc + insn.len() as u64, "{insn:02x?}");
            let registers: [_; 3] = std::array::from_fn(|index| {
                [cpu.regs.xmm[index + 1], cpu.regs.ymm_high[index + 1]]
            });
            (registers, cpu.mxcsr & !unreliable)
        });
        assert_eq!(
            native,
            direct,
            "{insn:02x?} host={} mxcsr={mxcsr:#x}\noperands: {registers:#018x?}\nnative: {native:#018x?}\ninterpreter: {direct:#018x?}",
            host_name(level)
        );
        results.insert(native.0);
    }
    results.len()
}

/// Binary floating-point format.
struct Format {
    fraction: u32,
    bias: i32,
    multiply: fn(u64, u64) -> u64,
}

const SINGLE: Format = Format {
    fraction: 23,
    bias: 127,
    multiply: |first, second| {
        let product = f32::from_bits(first as u32) * f32::from_bits(second as u32);
        product.to_bits().into()
    },
};
const DOUBLE: Format = Format {
    fraction: 52,
    bias: 1023,
    multiply: |first, second| (f64::from_bits(first) * f64::from_bits(second)).to_bits(),
};

fn below(random: &mut Random, limit: i32) -> i32 {
    (random.next() % limit as u64) as i32
}

impl Format {
    fn sign(&self) -> u64 {
        (self.bias as u64 + 1) * 2 << self.fraction
    }

    fn ones(&self) -> u64 {
        (1 << self.fraction) - 1
    }

    fn exponent(&self, number: u64) -> i32 {
        (number >> self.fraction) as i32 & (2 * self.bias + 1)
    }

    /// Number with this exponent and few, many or random digits. Exponents outside
    /// of the format give a denormal or the largest exponent of a number.
    fn number(&self, random: &mut Random, exponent: i32) -> u64 {
        let position = random.next() % u64::from(self.fraction);
        let digits = match below(random, 5) {
            0 => self.ones(),
            1 => self.ones() << position & self.ones(),
            2 => 1 << position,
            3 => 0,
            _ => random.next() & self.ones(),
        };
        let field = (exponent + self.bias).clamp(0, 2 * self.bias) as u64;
        self.any_sign(random) | field << self.fraction | digits
    }

    fn any_sign(&self, random: &mut Random) -> u64 {
        self.sign() * (random.next() & 1)
    }

    fn edge(&self, random: &mut Random) -> u64 {
        let infinity = (2 * self.bias as u64 + 1) << self.fraction;
        let quiet = 1 << (self.fraction - 1);
        let edges = [
            0,
            1,
            self.ones(),
            1 << self.fraction,
            infinity - 1,
            infinity,
            infinity | quiet | 5,
            infinity | 3,
        ];
        edges[below(random, 8) as usize] | self.any_sign(random)
    }

    /// Two factors and an addend.
    fn fused(&self, random: &mut Random) -> [u64; 3] {
        let class = below(random, 8);
        let factors = [(); 2].map(|()| {
            let exponent = match class {
                // The limits of the factors in the sequence for FP64.
                0 => [450, 451, -450, -451][below(random, 4) as usize],
                1 => below(random, 2 * self.bias) - self.bias,
                // The product is tiny, or it is next to the largest number.
                2 => -(self.bias + self.fraction as i32) / 2 + below(random, 24) - 12,
                3 => self.bias / 2 + below(random, 3) - 1,
                _ => below(random, 60) - 30,
            };
            if class == 4 && below(random, 4) == 0 {
                self.edge(random)
            } else {
                self.number(random, exponent)
            }
        });
        let product = (self.multiply)(factors[0], factors[1]);
        let exponent = self.exponent(product) - self.bias;
        let distance = self.fraction as i32 + 1;
        let near = below(random, 5) - 2;
        let any = below(random, 2 * self.bias) - self.bias;
        let addend = match below(random, 10) {
            0 => product ^ self.sign(),
            1 | 2 => (product ^ self.sign()).wrapping_add_signed(near.into()),
            // One of both is about half of the last digit of the other one.
            3 | 4 => self.number(random, exponent + distance + near),
            5 | 6 => self.number(random, exponent - distance + near),
            // The limit of the addend in the sequence for FP64.
            7 => self.number(random, -960 + near),
            8 => self.edge(random),
            _ => self.number(random, any),
        };
        let mask = self.sign() | (self.sign() - 1);
        [factors[0], factors[1], addend & mask]
    }
}

fn control(random: &mut Random) -> u32 {
    let flush = if below(random, 4) == 0 {
        FLUSH[below(random, 4) as usize]
    } else {
        0
    };
    MXCSR | flush | (below(random, 4) as u32) << 13
}

/// Every instruction of FMA with three registers. The factors and the addend of
/// all elements have a role that depends on the form.
#[test]
fn fused_sums_that_cancel_or_tie_match_the_interpreter() {
    let seed = setting("RAX_SPLIT_SEED", SEED);
    on_every_level(|level| {
        let (mut instructions, mut results) = (0, 0);
        for base in [0x90, 0xA0, 0xB0u8] {
            // Registers with the factors and the addend: 132, 213, 231.
            let roles = match base {
                0x90 => [0, 2, 1],
                0xA0 => [1, 0, 2],
                _ => [1, 2, 0],
            };
            for (kind, is_double, is_long) in (6..=0xF)
                .flat_map(|kind| [(kind, false), (kind, true)])
                .flat_map(|(kind, is_double)| [(kind, is_double, false), (kind, is_double, true)])
            {
                let is_scalar = kind >= 9 && kind & 1 == 1;
                if is_scalar && is_long {
                    continue;
                }
                let payload = 0x69 | u8::from(is_double) << 7 | u8::from(is_long) << 2;
                let insn = [0xC4, 0xE2, payload, base | kind, 0xCB];
                let format = if is_double { DOUBLE } else { SINGLE };
                let form = u16::from_le_bytes([payload, base | kind]);
                let mut random = Random(seed ^ u64::from(form));
                let states = (0..STATES).map(|_| {
                    let mut registers = [[0; 4]; 3];
                    for lane in 0..if is_double { 4 } else { 8 } {
                        let values = format.fused(&mut random);
                        for (value, role) in values.into_iter().zip(roles) {
                            if is_double {
                                registers[role][lane] = value;
                            } else {
                                registers[role][lane / 2] |= value << (lane % 2 * 32);
                            }
                        }
                    }
                    (registers, control(&mut random))
                });
                results += compare(&insn, level, states);
                instructions += 1;
            }
        }
        println!(
            "[fused] host={}: {instructions} instructions, {results} results",
            host_name(level)
        );
        assert!(results > instructions * STATES / 2);
    });
}

/// VCVTPS2PH for numbers at and next to the points where the result changes, with
/// every rounding mode of the immediate and of MXCSR.
#[test]
fn rounding_points_of_half_precision_match_the_interpreter() {
    let seed = setting("RAX_SPLIT_SEED", SEED);
    // FP32 number of an FP16 number without its sign. The exponent 31 continues
    // the others, so that it stands for numbers behind the largest one.
    let extend = |half: u32| -> f32 {
        let (exponent, digits) = (half >> 10, half & 0x3FF);
        let unit = 2f32.powi(exponent.max(1) as i32 - 25);
        let hidden = if exponent == 0 { 0 } else { 0x400 };
        (hidden + digits) as f32 * unit
    };
    on_every_level(|level| {
        for (immediate, is_long) in (0..5).flat_map(|mode| [(mode, false), (mode, true)]) {
            let payload = 0x79 | u8::from(is_long) << 2;
            // The source is XMM2, and the target XMM1.
            let insn = [0xC4, 0xE3, payload, 0x1D, 0xD1, immediate];
            let mut random = Random(seed ^ u64::from(immediate));
            let states = (0..4000).map(|_| {
                let mut source = [0; 4];
                for lane in 0..8 {
                    let half = match below(&mut random, 4) {
                        0 => below(&mut random, 0x20),
                        1 => 0x3E0 + below(&mut random, 0x40),
                        2 => 0x7BF8 + below(&mut random, 0x10),
                        _ => below(&mut random, 0x7C00),
                    };
                    let (low, high) = (extend(half as u32), extend(half as u32 + 1));
                    let quarter = below(&mut random, 5) as f32 / 4.0;
                    let point = (low + (high - low) * quarter).to_bits();
                    let bits = match below(&mut random, 16) {
                        // A denormal of FP32, a large number, a NaN.
                        0 => random.next() as u32 & 0x007F_FFFF,
                        1 => 0x4780_0000 + (random.next() as u32 & 0x37FF_FFFF),
                        2 => 0x7F80_0000 | random.next() as u32 & 0x007F_FFFF,
                        _ => point.saturating_add_signed(below(&mut random, 5) - 2),
                    };
                    let sign = (random.next() as u32 & 1) << 31;
                    source[lane / 2] |= u64::from(bits | sign) << (lane % 2 * 32);
                }
                let filler = [random.next(); 4];
                ([filler, source, filler], control(&mut random))
            });
            let results = compare(&insn, level, states);
            assert!(results > 3000, "{insn:02x?}: {results} results");
        }
    });
}

/// VCVTPH2PS for every FP16 number.
#[test]
fn every_half_precision_number_converts_as_in_the_interpreter() {
    on_every_level(|level| {
        for flush in FLUSH {
            // The source is XMM3, and the target XMM1.
            let insn = [0xC4, 0xE2, 0x7D, 0x13, 0xCB];
            let states = (0..=u16::MAX).step_by(8).map(|first| {
                let words = |start: u16| {
                    (0..4u16).fold(0, |lanes, index| {
                        lanes | u64::from(start + index) << (index * 16)
                    })
                };
                let source = [words(first), words(first + 4), 1, 2];
                ([[3; 4], [4; 4], source], MXCSR | flush)
            });
            let results = compare(&insn, level, states);
            assert_eq!(results, 0x1_0000 / 8);
        }
    });
}
