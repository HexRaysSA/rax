//! The replacements against the instructions of a host that has the extensions.

use rax_core::extensions::aarch64::{Extensions, host, needed_by, without};

use super::{REPLACED, Replacements, replaced_instruction};
use crate::abi::aarch64::Aarch64GuestRegs;
use crate::ir::ops::{ArmHostOp, OpKind, SmirOp};
use crate::ir::types::{BlockId, FunctionId, OpId};
use crate::ir::{SmirBlock, SmirFunction, Terminator};
use crate::lower::SmirLowerer;
use crate::lower::aarch64::Aarch64Lowerer;
use crate::runtime::ExecMem;

/// Bits of FPCR: the rounding mode, FZ and DN.
const MODES: [u64; 8] = [
    0,
    1 << 22,
    2 << 22,
    3 << 22,
    1 << 24,
    1 << 25,
    1 << 24 | 1 << 22,
    3 << 24 | 2 << 22,
];

struct Random(u64);

impl Random {
    /// The generator for `seed`. `RAX_REPLACEMENT_SEED=n` chooses other numbers.
    fn new(seed: u64) -> Self {
        let offset = std::env::var("RAX_REPLACEMENT_SEED")
            .map_or(0, |offset| offset.parse::<u64>().expect("a decimal number"));
        Self(seed ^ offset << 32)
    }

    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn below(&mut self, count: u64) -> u64 {
        self.next() % count
    }

    fn element(&mut self, values: &[u64]) -> u64 {
        values[self.below(values.len() as u64) as usize]
    }

    /// 128 bits with elements that matter for an instruction.
    fn vector(&mut self) -> [u64; 2] {
        const HALVES: [u64; 24] = [
            0, 0x8000, 0x3c00, 0xbc00, 0x4000, 0x7bff, 0xfbff, 0x0001, 0x8001, 0x03ff, 0x0400,
            0x7c00, 0xfc00, 0x7e00, 0xfe01, 0x7c01, 0xfdff, 0x7dff, 0x7fff, 0x3800, 0x77ff, 0x7800,
            0xf800, 0x5bff,
        ];
        const SINGLES: [u64; 16] = [
            0,
            0x8000_0000,
            0x3f80_0000,
            0x7f7f_ffff,
            0x0000_0001,
            0x8040_0000,
            0x7f80_0000,
            0xff80_0000,
            0x7fc0_0001,
            0x7f80_0001,
            0xffbf_ffff,
            0x4eff_ffff,
            0x4f00_0000,
            0xcf00_0000,
            0x5f00_0000,
            0xcf00_0001,
        ];
        const DOUBLES: [u64; 18] = [
            0,
            1 << 63,
            0x3ff0_0000_0000_0000,
            1,
            0x8000_0000_0000_0001,
            0x7ff0_0000_0000_0000,
            0xfff0_0000_0000_0000,
            0x7ff8_0000_0000_0001,
            0x7ff0_0000_0000_0001,
            0x41df_ffff_ffc0_0000,
            0x41df_ffff_ffe0_0000,
            0x41e0_0000_0000_0000,
            0xc1e0_0000_0000_0000,
            0xc1e0_0000_0008_0000,
            0xc1e0_0000_0020_0000,
            0x43e0_0000_0000_0000,
            0xc3e0_0000_0000_0000,
            0xc3e0_0000_0000_0001,
        ];
        const BYTES: [u64; 4] = [0, 0xff, 0x80, 0x7f];
        let kind = self.below(8);
        [(); 2].map(|()| match kind {
            0 | 1 => (0..4).fold(0, |all, _| {
                let half = if self.below(3) == 0 {
                    self.next() & 0xffff
                } else {
                    self.element(&HALVES)
                };
                all << 16 | half
            }),
            // Ordinary halves of a similar size.
            2 => (0..4).fold(0, |all, _| {
                all << 16 | self.next() & 0x83ff | (13 + self.below(5)) << 10
            }),
            3 => (0..2).fold(0, |all, _| {
                let single = if self.below(3) == 0 {
                    self.next() & 0x80ff_ffff | (0x7f + self.below(40)) << 23
                } else {
                    self.element(&SINGLES)
                };
                all << 32 | single
            }),
            4 => self.element(&DOUBLES),
            5 => self.next() & 0x800f_ffff_ffff_ffff | (1023 + self.below(90)) << 52,
            6 => (0..8).fold(0, |all, _| all << 8 | self.element(&BYTES)),
            _ => self.next(),
        })
    }

    fn general(&mut self) -> u64 {
        match self.below(4) {
            0 => self.next(),
            1 => self.next() >> self.below(64),
            2 => ((self.next() as i64) >> self.below(64)) as u64,
            _ => 1 << self.below(64),
        }
    }
}

/// All words with one of `fields` in place of zeros in one of `bases`.
fn combined(bases: &[u32], fields: &[u32]) -> Vec<u32> {
    bases
        .iter()
        .flat_map(|base| fields.iter().map(move |field| base | field))
        .collect()
}

/// One word of each instruction and form, with zeros for the registers.
fn encodings() -> Vec<u32> {
    const Q: u32 = 1 << 30;
    let vector = [0, Q];
    let mut words = Vec::new();
    // Three registers of halves, with U, the bit for the other operation and opcode.
    let three = |u: u32, a: u32, opcode: u32| u << 29 | a << 23 | opcode << 11;
    let vectors = [
        three(0, 0, 0),
        three(0, 0, 1),
        three(0, 0, 2),
        three(0, 0, 3),
        three(0, 0, 4),
        three(0, 0, 6),
        three(0, 0, 7),
        three(0, 1, 0),
        three(0, 1, 1),
        three(0, 1, 2),
        three(0, 1, 6),
        three(0, 1, 7),
        three(1, 0, 0),
        three(1, 0, 2),
        three(1, 0, 3),
        three(1, 0, 4),
        three(1, 0, 5),
        three(1, 0, 6),
        three(1, 0, 7),
        three(1, 1, 0),
        three(1, 1, 2),
        three(1, 1, 4),
        three(1, 1, 5),
        three(1, 1, 6),
    ];
    words.extend(combined(&[0x0e40_0400, 0x4e40_0400], &vectors));
    let scalars = [
        three(0, 0, 3),
        three(0, 0, 4),
        three(0, 0, 7),
        three(0, 1, 7),
        three(1, 0, 4),
        three(1, 0, 5),
        three(1, 1, 2),
        three(1, 1, 4),
        three(1, 1, 5),
    ];
    words.extend(combined(&[0x5e40_0400], &scalars));
    // Two registers of halves.
    let two = |u: u32, a: u32, opcode: u32| u << 29 | a << 23 | opcode << 12;
    let conversions = [
        two(0, 0, 0b11010),
        two(1, 0, 0b11010),
        two(0, 1, 0b11010),
        two(1, 1, 0b11010),
        two(0, 0, 0b11011),
        two(1, 0, 0b11011),
        two(0, 1, 0b11011),
        two(1, 1, 0b11011),
        two(0, 0, 0b11100),
        two(1, 0, 0b11100),
        two(0, 0, 0b11101),
        two(1, 0, 0b11101),
        two(0, 1, 0b11101),
        two(1, 1, 0b11101),
        two(0, 1, 0b01100),
        two(1, 1, 0b01100),
        two(0, 1, 0b01101),
        two(1, 1, 0b01101),
        two(0, 1, 0b01110),
    ];
    words.extend(combined(
        &[0x0e78_0800, 0x4e78_0800, 0x5e78_0800],
        &conversions,
    ));
    let unary = [
        two(0, 0, 0b11000),
        two(1, 0, 0b11000),
        two(0, 1, 0b11000),
        two(0, 0, 0b11001),
        two(1, 0, 0b11001),
        two(0, 1, 0b11001),
        two(1, 1, 0b11001),
        two(0, 1, 0b01111),
        two(1, 1, 0b01111),
        two(1, 1, 0b11111),
    ];
    words.extend(combined(&[0x0e78_0800, 0x4e78_0800], &unary));
    words.push(0x5ef9_f800); // frecpx
    // Pairs and reductions: FMAXNM, FMINNM, FMAX, FMIN, then FADDP.
    let reductions = [0xc800, 0x80_c800, 0xf800, 0x80_f800];
    words.extend(combined(
        &[0x5e30_0000, 0x0e30_0000, 0x4e30_0000],
        &reductions,
    ));
    words.push(0x5e30_d800);
    // By element: FMLA, FMLS, FMUL and FMULX.
    let elements = [0x1000, 0x5000, 0x9000, 0x2000_9000];
    words.extend(combined(
        &[0x0f00_0000, 0x4f00_0000, 0x5f00_0000],
        &elements,
    ));
    // FMOV of an immediate, SCVTF, UCVTF, FCVTZS and FCVTZU of fixed-point numbers.
    words.extend(combined(&[0x0f00_fc00], &vector));
    let fixed = [0xe400, 0x2000_e400, 0xfc00, 0x2000_fc00];
    words.extend(combined(&[0x0f10_0000, 0x4f10_0000, 0x5f10_0000], &fixed));

    // Scalars with one, two or three operands, comparisons, FCSEL and FMOV.
    let unary = [0, 1, 2, 3, 8, 9, 10, 11, 12, 14, 15].map(|opcode| opcode << 15);
    words.extend(combined(&[0x1ee0_4000], &unary));
    let binary = [0, 1, 2, 3, 4, 5, 6, 7, 8].map(|opcode| opcode << 12);
    words.extend(combined(&[0x1ee0_0800], &binary));
    words.extend([0x1ee0_2000, 0x1ee0_2008, 0x1ee0_2010, 0x1ee0_2018]);
    words.extend([0x1ee0_0400, 0x1ee0_0410, 0x1ee0_0c00, 0x1ee0_1000]);
    let fused = [0, 1 << 15, 1 << 21, 1 << 21 | 1 << 15];
    words.extend(combined(&[0x1fc0_0000], &fused));
    let general = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 24, 25].map(|opcode| opcode << 16);
    words.extend(combined(&[0x1ee0_0000, 0x9ee0_0000], &general));
    let general = [2, 3, 24, 25].map(|opcode| opcode << 16);
    words.extend(combined(&[0x1ec0_8000, 0x9ec0_0000], &general));

    // FCMLA and FCADD, then FCMLA by element.
    let sizes = [1 << 22, 2 << 22, Q | 1 << 22, Q | 2 << 22, Q | 3 << 22];
    let rotations = [0xc400, 0xcc00, 0xd400, 0xdc00, 0xe400, 0xf400];
    for size in sizes {
        words.extend(combined(&[0x2e00_0000 | size], &rotations));
    }
    let rotations = [0x1000, 0x3000, 0x5000, 0x7000];
    words.extend(combined(
        &[0x2f40_0000, 0x6f40_0000, 0x6f80_0000],
        &rotations,
    ));
    // SQRDMLAH and SQRDMLSH.
    for size in [1 << 22, 2 << 22] {
        let vectors = [0x2e00_8400, 0x6e00_8400, 0x7e00_8400].map(|word| word | size);
        words.extend(combined(&vectors, &[0, 1 << 11]));
        let elements = [0x2f00_d000, 0x6f00_d000, 0x7f00_d000].map(|word| word | size);
        words.extend(combined(&elements, &[0, 1 << 13]));
    }
    // Dot products and products of matrices.
    let dot = [
        0x0e80_9400,
        0x2e80_9400,
        0x0e80_9c00,
        0x0f80_e000,
        0x2f80_e000,
        0x0f80_f000,
        0x0f00_f000,
    ];
    words.extend(combined(&dot, &vector));
    words.extend([0x4e80_a400, 0x6e80_a400, 0x4e80_ac00]);
    // FMLAL, FMLSL and those of the upper halves, then BFMLAL.
    let long = [
        0x0e20_ec00,
        0x0ea0_ec00,
        0x2e20_cc00,
        0x2ea0_cc00,
        0x0f80_0000,
        0x0f80_4000,
        0x2f80_8000,
        0x2f80_c000,
        0x2ec0_fc00,
        0x0fc0_f000,
    ];
    words.extend(combined(&long, &vector));

    // FRINT32 and FRINT64, scalar and vector, then FJCVTZS.
    let kinds = [0, 1, 2, 3].map(|kind| kind << 15);
    words.extend(combined(&[0x1e28_4000, 0x1e68_4000], &kinds));
    let kinds = [0xe800, 0x2000_e800, 0xf800, 0x2000_f800];
    words.extend(combined(&[0x0e21_0000, 0x4e21_0000, 0x4e61_0000], &kinds));
    words.push(0x1e7e_0000);
    // RMIF, SETF8 and SETF16.
    words.extend([0xba00_0400, 0x3a00_080d, 0x3a00_480d]);

    // AES, PMULL, SHA-1 and SHA-256.
    words.extend([0x4e28_4800, 0x4e28_5800, 0x4e28_6800, 0x4e28_7800]);
    words.extend([0x0ee0_e000, 0x4ee0_e000]);
    words.extend([0x5e28_0800, 0x5e28_1800, 0x5e28_2800]);
    words.extend([0, 1, 2, 3, 4, 5, 6].map(|opcode| 0x5e00_0000 | opcode << 12));
    // SHA-512 and SHA-3.
    words.extend([0xce60_8000, 0xce60_8400, 0xce60_8800, 0xcec0_8000]);
    words.extend([0xce00_0000, 0xce20_0000, 0xce60_8c00, 0xce80_0000]);
    words
}

/// The bits of `word` that are fields of registers and immediates.
fn free_bits(word: u32) -> u32 {
    let in_class = |mask: u32, value: u32| word & mask == value;
    let registers = 31 | 31 << 5;
    if in_class(0xffe0_fc07, 0x1ee0_2000) {
        // Comparisons with zero have no second register.
        return 31 << 5 | if word & 8 == 0 { 31 << 16 } else { 0 };
    }
    if in_class(0xffe0_0c00, 0x1ee0_0400) {
        return 0x001f_f3ef;
    }
    if in_class(0xffe0_0c00, 0x1ee0_0c00) {
        return registers | 0x001f_f000;
    }
    if in_class(0xffe0_1fe0, 0x1ee0_1000) {
        return 31 | 0xff << 13;
    }
    if in_class(0xbff8_fc00, 0x0f00_fc00) {
        return 31 | 31 << 5 | 7 << 16;
    }
    if in_class(0x7fe0_0000, 0x1ec0_0000) {
        // The scale of W registers starts at 32.
        return registers | if word >> 31 != 0 { 63 << 10 } else { 31 << 10 };
    }
    if in_class(0xffc0_0000, 0x1fc0_0000) || in_class(0xffc0_8000, 0xce00_0000) {
        return registers | 31 << 10 | 31 << 16;
    }
    if in_class(0xffe0_0000, 0xce80_0000) {
        return registers | 63 << 10 | 31 << 16;
    }
    if in_class(0xffe0_7c10, 0xba00_0400) {
        return 15 | 31 << 5 | 63 << 15;
    }
    if in_class(0xffff_bc1f, 0x3a00_080d) {
        return 31 << 5;
    }
    let by_shift = in_class(0x8ff0_fc00, 0x0f10_e400) || in_class(0x8ff0_fc00, 0x0f10_fc00);
    if by_shift {
        return registers | 15 << 16;
    }
    if word >> 24 & 15 == 15 {
        // By element. The size decides about the bits of the index and of the register.
        let is_complex = in_class(0xbf00_9400, 0x2f00_1000);
        let is_doubleword = is_complex && word >> 22 & 3 == 2;
        let is_low_half = in_class(0xbf40_9400, 0x2f40_1000) && word & 1 << 30 == 0;
        let index = match () {
            () if is_doubleword => 1 << 11,
            // The number of an element in the upper half is reserved.
            () if is_low_half => 1 << 21,
            () => 1 << 11 | 1 << 21,
        };
        return registers | 31 << 16 | index;
    }
    let has_two = in_class(0x9f7e_0c00, 0x0e78_0800)
        || in_class(0xdf7e_0c00, 0x5e78_0800)
        || in_class(0x9f3e_0c00, 0x0e30_0800)
        || in_class(0xdf3e_0c00, 0x5e30_0800)
        || in_class(0xffff_cc00, 0x4e28_4800)
        || in_class(0xffff_cc00, 0x5e28_0800)
        || in_class(0xffff_fc00, 0xcec0_8000)
        || in_class(0x9fbf_ec00, 0x0e21_e800)
        || in_class(0x7f20_7c00, 0x1e20_4000)
        || in_class(0x7f20_fc00, 0x1e20_0000);
    if has_two {
        registers
    } else {
        registers | 31 << 16
    }
}

fn compile(word: u32) -> ExecMem {
    let pc = 0x1000;
    let operation = ArmHostOp::decode(word).unwrap_or_else(|| panic!("{word:#010x}"));
    let mut block = SmirBlock::new(BlockId(0), pc);
    block.ops = vec![SmirOp::new(OpId(0), pc, OpKind::ArmHost(operation))];
    block.terminator = Terminator::Return { values: Vec::new() };
    let mut function = SmirFunction::new(FunctionId(0), BlockId(0), pc);
    function.add_block(block);
    let mut lowerer = Aarch64Lowerer::new();
    lowerer
        .lower_function(&function)
        .unwrap_or_else(|error| panic!("{word:#010x}: {error:?}"));
    ExecMem::new(&lowerer.finalize().unwrap()).unwrap()
}

/// The code for other lowerers in place of `word`.
fn embed(word: u32) -> ExecMem {
    const RET: u32 = 0xd65f_03c0;
    let code = Replacements::default().code(word);
    let mut code = code.unwrap_or_else(|| panic!("{word:#010x} has no replacement"));
    let length = code.len();
    assert!(length <= Replacements::LONGEST, "{word:#010x}: {length}");
    code.push(RET);
    let bytes: Vec<u8> = code.iter().flat_map(|word| word.to_le_bytes()).collect();
    ExecMem::new(&bytes).unwrap()
}

/// Whether native code of the trampoline can use the general-purpose register of
/// `word`.
fn has_usable_register(word: u32) -> bool {
    let operation = ArmHostOp::decode(word).unwrap();
    let number = if operation.writes_general() {
        word & 31
    } else {
        word >> 5 & 31
    };
    operation.with_general(0).is_none() || !matches!(number, 18 | 28 | 30)
}

/// (all registers, NZCV, FPSR) after `code`.
fn execute(code: &ExecMem, state: &Aarch64GuestRegs) -> ([u64; 31], [u64; 64], u64, u64) {
    let mut state = state.clone();
    code.run_aarch64_identity_fp(0, &mut state);
    (state.x, state.v, state.nzcv, state.fpsr)
}

#[test]
fn replacements_match_the_instructions() {
    let available = host();
    let extensions = REPLACED
        .iter()
        .fold(Extensions::NONE, |all, &extension| all | extension);
    let mut random = Random::new(0x9e37_79b9_7f4a_7c15);
    let mut compared = 0;
    for base in encodings() {
        if !available.contains(needed_by(base)) {
            continue;
        }
        assert!(
            !needed_by(base).common(extensions).is_empty(),
            "{base:#010x} needs no extension"
        );
        let free = free_bits(base);
        for _ in 0..12 {
            let word = base | random.next() as u32 & free;
            if !has_usable_register(word) {
                continue;
            }
            assert_eq!(needed_by(word), needed_by(base), "{word:#010x}");
            let original = compile(word);
            let (replacement, embedded) = without(extensions, || {
                let operation = ArmHostOp::decode(word).unwrap();
                assert!(replaced_instruction(operation).is_some(), "{word:#010x}");
                (compile(word), embed(word))
            });
            for round in 0..40 {
                let mut state = Aarch64GuestRegs::default();
                for number in 0..32 {
                    let vector = random.vector();
                    state.v[2 * number..2 * number + 2].copy_from_slice(&vector);
                }
                for register in &mut state.x {
                    *register = random.general();
                }
                state.fpcr = MODES[round % MODES.len()];
                state.fpsr = random.next() & 0x0800_009f;
                state.nzcv = random.next() & 0xf000_0000;
                let expected = execute(&original, &state);
                for code in [&replacement, &embedded] {
                    let actual = execute(code, &state);
                    if expected != actual {
                        report(word, &state, &expected, &actual);
                    }
                    compared += 1;
                }
            }
        }
    }
    println!("compared {compared} executions");
    assert!(compared > 0 || available.common(extensions).is_empty());
}

type Outcome = ([u64; 31], [u64; 64], u64, u64);

fn report(word: u32, state: &Aarch64GuestRegs, expected: &Outcome, actual: &Outcome) -> ! {
    use std::fmt::Write;

    let mut text = format!("{word:#010x} with FPCR {:#x}\n", state.fpcr);
    let fields = [word, word >> 5, word >> 10, word >> 16].map(|field| (field & 31) as usize);
    for number in fields {
        let register = &state.v[2 * number..2 * number + 2];
        let _ = writeln!(
            text,
            "v{number} = {:016x}_{:016x}",
            register[1], register[0]
        );
    }
    let general = (word >> 5 & 31) as usize;
    if general < 31 {
        let _ = writeln!(text, "x{general} = {:016x}", state.x[general]);
    }
    for (number, (left, right)) in expected.1.iter().zip(&actual.1).enumerate() {
        if left != right {
            let _ = writeln!(
                text,
                "v{}.d[{}]: {left:016x} expected, {right:016x} found",
                number / 2,
                number % 2
            );
        }
    }
    for (number, (left, right)) in expected.0.iter().zip(&actual.0).enumerate() {
        if left != right {
            let _ = writeln!(text, "x{number}: {left:016x} expected, {right:016x} found");
        }
    }
    let _ = writeln!(text, "NZCV {:x} and {:x}", expected.2, actual.2);
    let _ = writeln!(
        text,
        "FPSR {:x} and {:x}, {:x} before",
        expected.3, actual.3, state.fpsr
    );
    panic!("{text}");
}
