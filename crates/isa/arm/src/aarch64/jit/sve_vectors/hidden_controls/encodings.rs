//! What the instructions that depend on FIZ, AH or NEP do with each operand.
//!
//! [`uses_alternate_controls`] is true for all words here, which are allocated.
//!
//! [`uses_alternate_controls`]: rax_model_arm::aarch64::alternate_controls::uses_alternate_controls

use super::conditions::{Format, Role};

/// The part of a vector register that an instruction computes with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Lanes {
    /// The lowest element of `1 << size` bytes.
    Scalar(u32),
    /// The lower 64 bits.
    Low,
    Full,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Operand {
    pub(super) register: u32,
    /// The only element that the instruction reads.
    pub(super) element: Option<u32>,
    pub(super) format: Format,
    pub(super) role: Role,
}

/// The active elements of the governing predicate in bits [12:10].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Predicate {
    pub(super) size: u32,
    /// Whether the result is a NaN if no element is active.
    pub(super) gives_nan: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Instruction {
    pub(super) lanes: Lanes,
    pub(super) operands: Vec<Operand>,
    /// The elements that the instruction reads, unless it reads others as well.
    pub(super) predicate: Option<Predicate>,
}

impl Instruction {
    fn new(lanes: Lanes, operands: Vec<Operand>) -> Self {
        Self {
            lanes,
            operands,
            predicate: None,
        }
    }

    /// Whether it rounds to nearest and raises no exceptions with AH: `FRECPS`,
    /// `FRSQRTS`, `BFCVT` and `BFMLAL`.
    pub(super) fn is_silent(&self) -> bool {
        let mut operands = self.operands.iter();
        operands.any(|operand| {
            matches!(
                operand.role,
                Role::StepFactor | Role::Narrowed(Format::Brain) | Role::FlushedTerm
            )
        })
    }
}

/// The fields of an instruction word.
#[derive(Clone, Copy)]
struct Word(u32);

impl Word {
    fn field(self, low: u32, bits: u32) -> u32 {
        self.0 >> low & ((1 << bits) - 1)
    }

    fn bit(self, position: u32) -> bool {
        self.0 >> position & 1 != 0
    }

    fn matches(self, mask: u32, value: u32) -> bool {
        self.0 & mask == value
    }

    fn rd(self) -> u32 {
        self.field(0, 5)
    }

    fn rn(self) -> u32 {
        self.field(5, 5)
    }

    fn rm(self) -> u32 {
        self.field(16, 5)
    }

    /// Bit 30 of an Advanced SIMD instruction, or its scalar form.
    fn lanes(self, format: Format) -> Lanes {
        match (self.bit(28), self.bit(30)) {
            (true, _) => Lanes::Scalar(format.size()),
            (false, false) => Lanes::Low,
            (false, true) => Lanes::Full,
        }
    }

    /// The type in bit 22 of most vector instructions.
    fn single_or_double(self) -> Format {
        if self.bit(22) {
            Format::Double
        } else {
            Format::Single
        }
    }

    /// The type in bits 23 and 22 of the others.
    fn sized(self) -> Option<Format> {
        match self.field(22, 2) {
            0 => None,
            size => Some(Format::of(size)),
        }
    }

    /// The second operand of an Advanced SIMD instruction by element.
    fn element(self, format: Format, role: Role) -> Operand {
        let [h, l, m] = [11, 21, 20].map(|position| self.field(position, 1));
        let (register, element) = match format.size() {
            1 => (self.field(16, 4), h << 2 | l << 1 | m),
            2 => (self.rm(), h << 1 | l),
            _ => (self.rm(), h),
        };
        Operand {
            element: Some(element),
            ..operand(register, format, role)
        }
    }
}

fn operand(register: u32, format: Format, role: Role) -> Operand {
    Operand {
        register,
        element: None,
        format,
        role,
    }
}

/// How the instruction `word` uses its operands, or `None` if it is unknown.
pub(super) fn decode(word: u32) -> Option<Instruction> {
    let word = Word(word);
    match word.field(24, 8) {
        0x04 | 0x64 | 0x65 => scalable(word),
        0x1e | 0x1f | 0x9e => scalar(word),
        _ if word.bit(24) && word.bit(10) => fixed_point(word),
        _ if word.bit(24) => by_element(word),
        _ => complex(word)
            .or_else(|| three_registers(word))
            .or_else(|| two_registers(word))
            .or_else(|| reduction(word)),
    }
}

/// Scalar instructions with the type in bits 23 and 22.
fn scalar(word: Word) -> Option<Instruction> {
    let format = match word.field(22, 2) {
        0 => Format::Single,
        1 => Format::Double,
        3 => Format::Half,
        _ => return None,
    };
    let [n, m, a] = [5, 16, 10].map(|low| word.field(low, 5));
    let instruction = |format: Format, operands: &[(u32, Role)]| {
        let operands = operands.iter();
        let operands = operands.map(|&(register, role)| operand(register, format, role));
        let lanes = Lanes::Scalar(format.size());
        Some(Instruction::new(lanes, operands.collect()))
    };
    let same = |role| instruction(format, &[(n, role), (m, role)]);
    let one = |role| instruction(format, &[(n, role)]);

    if word.field(24, 8) == 0x1f {
        // FMADD, FMSUB, FNMADD and FNMSUB.
        let factor = Role::FusedFactor;
        return instruction(format, &[(n, factor), (m, factor), (a, Role::Term)]);
    }
    if word.matches(0xff20_0c00, 0x1e20_0800) {
        return match word.field(12, 4) {
            0b0000 | 0b1000 => same(Role::Factor),
            0b0001 => instruction(format, &[(n, Role::Dividend), (m, Role::Divisor)]),
            0b0010 | 0b0011 => same(Role::Term),
            0b0100 | 0b0101 => same(Role::Maximum),
            0b0110 | 0b0111 => same(Role::Selected),
            _ => None,
        };
    }
    if word.matches(0xff20_7c00, 0x1e20_4000) {
        return match word.field(15, 6) {
            1 | 2 => one(Role::Signed),
            3 => one(Role::Radicand),
            6 => instruction(Format::Single, &[(n, Role::Narrowed(Format::Brain))]),
            opcode @ (4 | 5 | 7) => {
                let result = match opcode {
                    4 => Format::Single,
                    5 => Format::Double,
                    _ => Format::Half,
                };
                if result.size() > format.size() {
                    one(Role::Rounded)
                } else {
                    one(Role::Narrowed(result))
                }
            }
            8..=15 => one(Role::Rounded),
            16..=19 => one(Role::Compared),
            _ => None,
        };
    }
    // FCMP and FCCMP.
    if word.matches(0xff20_fc07, 0x1e20_2000) && word.bit(3) {
        return one(Role::Compared);
    }
    if word.matches(0xff20_fc07, 0x1e20_2000) || word.matches(0xff20_0c00, 0x1e20_0400) {
        return same(Role::Compared);
    }
    // Conversions from and to general-purpose registers.
    if word.matches(0x7f20_fc00, 0x1e20_0000) || word.matches(0x7f20_0000, 0x1e00_0000) {
        return match word.field(16, 3) {
            0b010 | 0b011 => instruction(format, &[]),
            _ => one(Role::Compared),
        };
    }
    None
}

/// Instructions whose operands have the same type, or a longer addend.
fn three_registers(word: Word) -> Option<Instruction> {
    let is_half = !word.bit(21);
    let is_known = if is_half {
        word.matches(0x0060_c400, 0x0040_0400)
    } else {
        word.matches(0x0020_c400, 0x0020_c400)
    };
    if !is_known {
        return None;
    }
    let format = if is_half {
        Format::Half
    } else {
        word.single_or_double()
    };
    let (d, n, m) = (word.rd(), word.rn(), word.rm());
    let opcode = word.field(11, 3);
    let role = match (word.bit(29), opcode) {
        (false, 0b001) => Role::FusedFactor,
        (false, 0b101) | (true, 0b001) => {
            let factors = [n, m].map(|register| operand(register, Format::Half, Role::LongFactor));
            let addend = operand(d, Format::Single, Role::Term);
            let operands = factors.into_iter().chain([addend]).collect();
            return Some(Instruction::new(word.lanes(Format::Single), operands));
        }
        (true, 0b111) => Role::Dividend,
        (false, 0b111) => Role::StepFactor,
        (_, 0b000) => Role::Selected,
        (_, 0b010) => Role::Term,
        (_, 0b011) => Role::Factor,
        (_, 0b100 | 0b101) => Role::Compared,
        _ => Role::Maximum,
    };
    let second = if role == Role::Dividend {
        Role::Divisor
    } else {
        role
    };
    let mut operands = vec![operand(n, format, role), operand(m, format, second)];
    if role == Role::FusedFactor {
        operands.push(operand(d, format, Role::Term));
    }
    Some(Instruction::new(word.lanes(format), operands))
}

/// `FCMLA`, `FCADD`, `BFMLAL`, `BFDOT` and `BFMMLA` by vector.
fn complex(word: Word) -> Option<Instruction> {
    let (d, n, m) = (word.rd(), word.rn(), word.rm());
    let operands = if word.matches(0xbfe0_fc00, 0x2ec0_fc00) {
        bfloat_product(d, n, operand(m, Format::Brain, Role::FusedFactor))
    } else if word.matches(0xbfe0_fc00, 0x2e40_fc00) || word.matches(0xffe0_fc00, 0x6e40_ec00) {
        paired_products(d, n, m)
    } else if word.matches(0xbf20_e400, 0x2e00_c400) {
        let format = word.sized()?;
        fused(format, d, n, m)
    } else if word.matches(0xbf20_ec00, 0x2e00_e400) {
        let format = word.sized()?;
        [n, m]
            .map(|register| operand(register, format, Role::Term))
            .to_vec()
    } else {
        return None;
    };
    let is_product = word.matches(0xbfe0_fc00, 0x2ec0_fc00);
    // Bit 30 selects a half of each word of BFMLAL.
    let lanes = if is_product || word.bit(30) {
        Lanes::Full
    } else {
        Lanes::Low
    };
    Some(Instruction::new(lanes, operands))
}

fn fused(format: Format, addend: u32, n: u32, m: u32) -> Vec<Operand> {
    vec![
        operand(n, format, Role::FusedFactor),
        operand(m, format, Role::FusedFactor),
        operand(addend, format, Role::Term),
    ]
}

fn bfloat_product(addend: u32, n: u32, second: Operand) -> Vec<Operand> {
    vec![
        operand(n, Format::Brain, Role::FusedFactor),
        second,
        operand(addend, Format::Single, Role::FlushedTerm),
    ]
}

/// `BFDOT` and `BFMMLA`. An instruction by element only reads two elements of `m`,
/// but the others have the same condition.
fn paired_products(addend: u32, n: u32, m: u32) -> Vec<Operand> {
    vec![
        operand(n, Format::Brain, Role::PairedFactor),
        operand(m, Format::Brain, Role::PairedFactor),
        operand(addend, Format::Single, Role::ProductSum),
    ]
}

/// Advanced SIMD instructions with one source.
fn two_registers(word: Word) -> Option<Instruction> {
    let format = match word.field(17, 5) {
        0b10000 => word.single_or_double(),
        0b11100 => Format::Half,
        _ => return None,
    };
    let (unsigned, high) = (word.bit(29), word.bit(23));
    let mut lanes = word.lanes(format);
    let (format, role) = match (word.field(12, 5), high) {
        (0b01100..=0b01110, true) => (format, Role::Compared),
        (0b01111, true) => (format, Role::Signed),
        // FCVTN, FCVTXN and BFCVTN, where bit 30 selects a half of the result.
        (0b10110, _) => {
            if !word.bit(28) {
                lanes = Lanes::Full;
            }
            match (high, word.bit(22)) {
                (true, _) => (Format::Single, Role::Narrowed(Format::Brain)),
                (false, true) => (Format::Double, Role::Narrowed(Format::Single)),
                (false, false) => (Format::Single, Role::Narrowed(Format::Half)),
            }
        }
        // FCVTL
        (0b10111, false) => {
            let source = if word.bit(22) {
                Format::Single
            } else {
                Format::Half
            };
            (source, Role::Rounded)
        }
        (0b11000 | 0b11001, _) => (format, Role::Rounded),
        (0b11010 | 0b11011, _) | (0b11100, false) => (format, Role::Compared),
        // SCVTF and UCVTF.
        (0b11101, false) => return Some(Instruction::new(lanes, Vec::new())),
        (0b11101, true) if unsigned => (format, Role::ReciprocalRoot),
        (0b11101, true) => (format, Role::Reciprocal),
        // FRINT32Z and so on.
        (0b11110 | 0b11111, false) => (format, Role::Compared),
        (0b11111, true) if unsigned => (format, Role::Radicand),
        // FRECPX
        (0b11111, true) => (format, Role::Selected),
        _ => return None,
    };
    let source = operand(word.rn(), format, role);
    Some(Instruction::new(lanes, vec![source]))
}

/// Scalar results from all elements, or from a pair.
fn reduction(word: Word) -> Option<Instruction> {
    if word.field(17, 5) != 0b11000 {
        return None;
    }
    let role = match word.field(12, 5) {
        0b01100 => Role::Selected,
        0b01101 => Role::Term,
        0b01111 => Role::Maximum,
        _ => return None,
    };
    let format = if word.bit(29) {
        word.single_or_double()
    } else {
        Format::Half
    };
    let lanes = match word.bit(28) {
        // The pair.
        true if format == Format::Double => Lanes::Full,
        true => Lanes::Low,
        false => word.lanes(format),
    };
    let source = operand(word.rn(), format, role);
    Some(Instruction::new(lanes, vec![source]))
}

/// Advanced SIMD instructions whose second operand is an element.
fn by_element(word: Word) -> Option<Instruction> {
    let (d, n, size) = (word.rd(), word.rn(), word.field(22, 2));
    let format = match size {
        0 => Format::Half,
        2 => Format::Single,
        _ => Format::Double,
    };
    let mut lanes = word.lanes(format);
    let operands = match (word.bit(29), word.field(12, 4)) {
        (false, 0b0001 | 0b0101) => vec![
            operand(n, format, Role::FusedFactor),
            word.element(format, Role::FusedFactor),
            operand(d, format, Role::Term),
        ],
        (_, 0b1001) => vec![
            operand(n, format, Role::Factor),
            word.element(format, Role::Factor),
        ],
        // FMLAL and FMLSL.
        (false, 0b0000 | 0b0100) | (true, 0b1000 | 0b1100) => vec![
            operand(n, Format::Half, Role::LongFactor),
            word.element(Format::Half, Role::LongFactor),
            operand(d, Format::Single, Role::Term),
        ],
        // BFMLAL
        (false, 0b1111) if size == 3 => {
            lanes = Lanes::Full;
            bfloat_product(d, n, word.element(Format::Brain, Role::FusedFactor))
        }
        // BFDOT, whose element can be in the upper half of the register.
        (false, 0b1111) if size == 1 => {
            lanes = Lanes::Full;
            paired_products(d, n, word.rm())
        }
        // FCMLA
        (true, 0b0001 | 0b0011 | 0b0101 | 0b0111) => {
            let format = Format::of(size);
            fused(format, d, n, word.rm())
        }
        _ => return None,
    };
    Some(Instruction::new(lanes, operands))
}

/// Conversions of vector elements from and to fixed-point numbers.
fn fixed_point(word: Word) -> Option<Instruction> {
    let format = match word.field(19, 4) {
        0b1000.. => Format::Double,
        0b0100.. => Format::Single,
        _ => Format::Half,
    };
    let operands = match word.field(11, 5) {
        0b11100 => Vec::new(),
        0b11111 => vec![operand(word.rn(), format, Role::Compared)],
        _ => return None,
    };
    Some(Instruction::new(word.lanes(format), operands))
}

/// SVE and SVE2.
fn scalable(word: Word) -> Option<Instruction> {
    let operands = match word.field(24, 8) {
        0x04 => vec![operand(word.rn(), word.sized()?, Role::Signed)],
        0x64 => second_scalable_group(word)?,
        _ if word.bit(21) => {
            // Zda and Zn, Zm, or Zdn, Zm and Za, where the other fields change places.
            let [low, high] = [word.rn(), word.rm()];
            let format = word.sized().unwrap_or(Format::Brain);
            if word.bit(15) {
                fused(format, high, word.rd(), low)
            } else {
                fused(format, word.rd(), low, high)
            }
        }
        _ => first_scalable_group(word)?,
    };
    Some(Instruction {
        predicate: predicate(word),
        ..Instruction::new(Lanes::Full, operands)
    })
}

/// The predicate of an SVE instruction whose active elements are all that it reads.
fn predicate(word: Word) -> Option<Predicate> {
    let size = word.field(22, 2);
    let (class, opcode) = (word.field(19, 2), word.field(16, 3));
    let is_selected = match (word.field(24, 8), word.field(13, 3)) {
        (0x04, _) => !word.bit(21), // no FTSSEL
        (0x65, _) if word.bit(21) => true,
        (0x65, 0b000) => false,
        (0x65, 0b001) => class != 0b01, // no estimates
        (0x65, 0b100) => class != 0b10, // no FTMAD
        (0x65, _) => true,
        // Complex numbers and pairs, where an active element has two sources.
        _ => false,
    };
    let is_conversion = word.field(24, 8) == 0x65 && word.field(13, 3) == 0b101 && !word.bit(21);
    let size = match (is_conversion, class, size) {
        // FCVTX
        (true, 0b01, 0) => 3,
        // FLOGB has its type there, and FCVTZS of halves its result.
        (true, 0b11, 0 | 1) => opcode >> 1,
        // Arithmetic of BF16 numbers.
        (_, _, 0) => 1,
        _ => size,
    };
    // FMAXNMV and FMINNMV.
    let gives_nan = word.matches(0xff3e_e000, 0x6504_2000);
    is_selected.then_some(Predicate { size, gives_nan })
}

/// The instructions 0x65 with bit 21 clear.
fn first_scalable_group(word: Word) -> Option<Vec<Operand>> {
    let (d, n, m) = (word.rd(), word.rn(), word.rm());
    // Sums, products, minima and maxima have a form for BF16.
    let has_brain_form = matches!(
        (word.field(13, 3), word.field(19, 2)),
        (0b000, _) | (0b100, 0)
    );
    let brain = has_brain_form.then_some(Format::Brain);
    let format = word.sized().or(brain);
    let one = |register, role| Some(vec![operand(register, format?, role)]);
    let two = |[first, second]: [u32; 2], roles: [Role; 2]| {
        Some(vec![
            operand(first, format?, roles[0]),
            operand(second, format?, roles[1]),
        ])
    };
    match word.field(13, 3) {
        0b000 => match word.field(10, 3) {
            0b000 | 0b001 => two([n, m], [Role::Term; 2]),
            0b010 => two([n, m], [Role::Factor; 2]),
            0b011 => one(n, Role::Factor), // FTSMUL
            0b110 | 0b111 => two([n, m], [Role::StepFactor; 2]),
            _ => None,
        },
        0b001 => match (word.field(19, 2), word.field(16, 3)) {
            // FADDV and the reductions to a maximum or minimum.
            (0b00, 0b000) => one(n, Role::RepeatedTerm),
            (0b00, 0b100 | 0b101) => one(n, Role::Selected),
            (0b00, 0b110 | 0b111) => one(n, Role::Maximum),
            (0b01, 0b110) => one(n, Role::Reciprocal),
            (0b01, 0b111) => one(n, Role::ReciprocalRoot),
            (0b10, _) => one(n, Role::Compared),
            // FADDA
            (0b11, 0b000) => {
                let start = Operand {
                    element: Some(0),
                    ..operand(d, format?, Role::RepeatedTerm)
                };
                Some(vec![operand(n, format?, Role::RepeatedTerm), start])
            }
            _ => None,
        },
        0b100 => match (word.field(19, 2), word.field(16, 3)) {
            // FTMAD
            (0b10, _) => two([d, n], [Role::FusedFactor; 2]),
            // An immediate, which is 0, 0.5, 1 or 2.
            (0b11, 0b000 | 0b001 | 0b011) => one(d, Role::Term),
            (0b11, 0b010) => one(d, Role::Factor),
            (0b11, 0b100 | 0b101) => one(d, Role::Selected),
            (0b11, _) => one(d, Role::Maximum),
            (0b00, 0b000 | 0b001 | 0b011) | (0b01, 0b000) => two([d, n], [Role::Term; 2]),
            (0b00, 0b010) | (0b01, 0b010) => two([d, n], [Role::Factor; 2]),
            (0b00, 0b100 | 0b101) => two([d, n], [Role::Selected; 2]),
            (0b00, _) => two([d, n], [Role::Maximum; 2]),
            (0b01, 0b001) => two([d, n], [Role::Scaled, Role::Distance]),
            (0b01, 0b100) => two([n, d], [Role::Dividend, Role::Divisor]), // FDIVR
            (0b01, 0b101) => two([d, n], [Role::Dividend, Role::Divisor]),
            _ => None,
        },
        0b101 => one_scalable_source(word),
        // Comparisons.
        _ => two([n, m], [Role::Compared; 2]),
    }
}

/// Predicated instructions with one source.
fn one_scalable_source(word: Word) -> Option<Vec<Operand>> {
    let source = |format, role| Some(vec![operand(word.rn(), format, role)]);
    let size = word.field(22, 2);
    match (word.field(19, 2), word.field(16, 3)) {
        (0b00, _) => source(word.sized()?, Role::Rounded), // FRINTN and so on
        (0b01, opcode) => conversion(size, opcode).map_or_else(
            || match opcode {
                0b100 => source(word.sized()?, Role::Selected), // FRECPX
                0b101 => source(word.sized()?, Role::Radicand),
                _ => None,
            },
            |(format, role)| source(format, role),
        ),
        // SCVTF and UCVTF.
        (0b10, _) => Some(Vec::new()),
        // FLOGB has the type in other bits.
        (_, opcode) if size == 0 => source(Format::of(opcode >> 1), Role::Compared),
        // FCVTZS and FCVTZU of halves, and of others.
        (_, opcode) => {
            let format = match (size, opcode >> 1) {
                (1, _) => Format::Half,
                (2, _) | (3, 0b10) => Format::Single,
                _ => Format::Double,
            };
            source(format, Role::Compared)
        }
    }
}

/// `FCVT`, `FCVTX` and `BFCVT` with their size and opcode, and the source.
fn conversion(size: u32, opcode: u32) -> Option<(Format, Role)> {
    use Format::{Brain, Double, Half, Single};
    Some(match (size, opcode) {
        (2, 0b000) => (Single, Role::Narrowed(Half)),
        (2, 0b001) | (3, 0b001) => (Half, Role::Rounded),
        (3, 0b000) => (Double, Role::Narrowed(Half)),
        (3, 0b010) | (0, 0b010) => (Double, Role::Narrowed(Single)),
        (3, 0b011) => (Single, Role::Rounded),
        (2, 0b010) => (Single, Role::Narrowed(Brain)),
        _ => return None,
    })
}

/// The instructions 0x64.
fn second_scalable_group(word: Word) -> Option<Vec<Operand>> {
    let (d, n, m) = (word.rd(), word.rn(), word.rm());
    if !word.bit(21) {
        let format = word.sized();
        if !word.bit(15) {
            return Some(fused(format?, d, n, m)); // FCMLA
        }
        let role = match (word.field(13, 2), word.field(16, 5)) {
            (0b00, 0b00000 | 0b00001 | 0b10000) => Role::Term, // FCADD and FADDP
            (0b00, 0b10100 | 0b10101) => Role::Selected,
            (0b00, 0b10110 | 0b10111) => Role::Maximum,
            // The conversions that skip every other element.
            (0b01, opcode) => {
                let (format, role) = conversion(word.field(22, 2), opcode & 7)?;
                return Some(vec![operand(n, format, role)]);
            }
            _ => return None,
        };
        return Some(vec![operand(d, format?, role), operand(n, format?, role)]);
    }
    let long = |second: u32| {
        let factors = [n, second].map(|register| operand(register, Format::Half, Role::LongFactor));
        let addend = operand(d, Format::Single, Role::Term);
        factors.into_iter().chain([addend]).collect()
    };
    let brain =
        |second: u32| bfloat_product(d, n, operand(second, Format::Brain, Role::FusedFactor));
    let size = word.field(22, 2);
    // The number of the element shares the field with the register.
    let short = word.field(16, if size == 3 { 4 } else { 3 });
    let indexed = Format::of(size.max(1));
    Some(match word.field(10, 6) {
        0b000000 | 0b000001 => fused(indexed, d, n, short),
        0b001000 => [n, short]
            .map(|register| operand(register, indexed, Role::Factor))
            .to_vec(),
        // BFMLA, BFMLS and BFMUL by element, and BFCLAMP.
        0b000010 | 0b000011 if size < 2 => fused(Format::Brain, d, n, short),
        0b001010 if size < 2 => [n, short]
            .map(|register| operand(register, Format::Brain, Role::Factor))
            .to_vec(),
        0b001001 if size == 0 => [n, m, d]
            .map(|register| operand(register, Format::Brain, Role::Selected))
            .to_vec(),
        // FCMLA, whose size is one bit.
        0b000100..=0b000111 if size == 2 => fused(Format::Half, d, n, word.field(16, 3)),
        0b000100..=0b000111 => fused(Format::Single, d, n, word.field(16, 4)),
        // BFDOT by element and by vector, and BFMMLA.
        0b010000 if size == 1 => paired_products(d, n, short),
        0b100000 | 0b111001 if size == 1 => paired_products(d, n, m),
        0b010000..=0b010011 | 0b011000..=0b011011 => match size {
            2 => long(word.field(16, 3)),
            3 => brain(word.field(16, 3)),
            _ => return None,
        },
        0b100000 | 0b100001 | 0b101000 | 0b101001 => match size {
            2 => long(m),
            3 => brain(m),
            _ => return None,
        },
        // FMMLA
        0b111001 if size == 2 => vec![
            operand(n, Format::Single, Role::MatrixFactor),
            operand(m, Format::Single, Role::MatrixFactor),
            operand(d, Format::Single, Role::Term),
        ],
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The element, the format and the role of every operand.
    fn operands(word: u32) -> Vec<(u32, Option<u32>, Format, Role)> {
        let instruction = decode(word).unwrap_or_else(|| panic!("{word:#010x}"));
        let operands = instruction.operands.iter();
        operands
            .map(|operand| {
                (
                    operand.register,
                    operand.element,
                    operand.format,
                    operand.role,
                )
            })
            .collect()
    }

    #[test]
    fn operands_have_the_type_and_the_part_of_the_instruction() {
        use Format::{Brain, Double, Half, Single};
        use Role::*;

        for (word, expected, name) in [
            (
                0x1f43_1041,
                vec![
                    (2, None, Double, FusedFactor),
                    (3, None, Double, FusedFactor),
                    (4, None, Double, Term),
                ],
                "fmadd d1, d2, d3, d4",
            ),
            (
                0x1e63_c041,
                vec![(2, None, Double, Narrowed(Half))],
                "fcvt h1, d2",
            ),
            (0x1ee2_c041, vec![(2, None, Half, Rounded)], "fcvt d1, h2"),
            (
                0x1e63_4041,
                vec![(2, None, Single, Narrowed(Brain))],
                "bfcvt h1, s2",
            ),
            (
                0x0e61_7841,
                vec![(2, None, Single, Rounded)],
                "fcvtl v1.2d, v2.2s",
            ),
            (
                0x0e21_6841,
                vec![(2, None, Single, Narrowed(Half))],
                "fcvtn v1.4h, v2.4s",
            ),
            (
                0x4f93_1841,
                vec![
                    (2, None, Single, FusedFactor),
                    (19, Some(2), Single, FusedFactor),
                    (1, None, Single, Term),
                ],
                "fmla v1.4s, v2.4s, v19.s[2]",
            ),
            (
                0x5f33_9841,
                vec![(2, None, Half, Factor), (3, Some(7), Half, Factor)],
                "fmul h1, h2, v3.h[7]",
            ),
            (
                0x0e23_ec41,
                vec![
                    (2, None, Half, LongFactor),
                    (3, None, Half, LongFactor),
                    (1, None, Single, Term),
                ],
                "fmlal v1.2s, v2.2h, v3.2h",
            ),
            (
                0x65cc_8041,
                vec![(2, None, Double, Dividend), (1, None, Double, Divisor)],
                "fdivr z1.d, p0/m, z1.d, z2.d",
            ),
            (
                0x65a3_8041,
                vec![
                    (1, None, Single, FusedFactor),
                    (2, None, Single, FusedFactor),
                    (3, None, Single, Term),
                ],
                "fmad z1.s, p0/m, z2.s, z3.s",
            ),
            (
                0x6598_2041,
                vec![
                    (2, None, Single, RepeatedTerm),
                    (1, Some(0), Single, RepeatedTerm),
                ],
                "fadda s1, p0, s1, z2.s",
            ),
            (
                0x651c_a041,
                vec![(2, None, Single, Compared)],
                "flogb z1.s, p0/m, z2.s",
            ),
            (
                0x64ca_a041,
                vec![(2, None, Double, Narrowed(Single))],
                "fcvtnt z1.s, p0/m, z2.d",
            ),
            (0x9e63_0041, vec![], "ucvtf d1, x2"),
            (
                0x6502_8441,
                vec![(1, None, Brain, Factor), (2, None, Brain, Factor)],
                "bfmul z1.h, p1/m, z1.h, z2.h",
            ),
            (
                0x6473_0c41,
                vec![
                    (2, None, Brain, FusedFactor),
                    (3, None, Brain, FusedFactor),
                    (1, None, Brain, Term),
                ],
                "bfmls z1.h, z2.h, z3.h[6]",
            ),
        ] {
            assert_eq!(operands(word), expected, "{name}");
        }
    }

    #[test]
    fn paired_products_of_bf16_have_the_type_of_the_sum_for_the_addend() {
        for (word, [d, n, m], lanes, name) in [
            (
                0x0f56_f9e4,
                [4, 15, 22],
                Lanes::Full,
                "bfdot v4.2s, v15.4h, v22.2h[2]",
            ),
            (
                0x4f46_f9e4,
                [4, 15, 6],
                Lanes::Full,
                "bfdot v4.4s, v15.8h, v6.2h[2]",
            ),
            (
                0x2e42_fc20,
                [0, 1, 2],
                Lanes::Low,
                "bfdot v0.2s, v1.4h, v2.4h",
            ),
            (
                0x6e42_ec20,
                [0, 1, 2],
                Lanes::Full,
                "bfmmla v0.4s, v1.8h, v2.8h",
            ),
            (
                0x6462_8020,
                [0, 1, 2],
                Lanes::Full,
                "bfdot z0.s, z1.h, z2.h",
            ),
            (
                0x647a_4020,
                [0, 1, 2],
                Lanes::Full,
                "bfdot z0.s, z1.h, z2.h[3]",
            ),
            (
                0x6462_e420,
                [0, 1, 2],
                Lanes::Full,
                "bfmmla z0.s, z1.h, z2.h",
            ),
        ] {
            let expected = vec![
                (n, None, Format::Brain, Role::PairedFactor),
                (m, None, Format::Brain, Role::PairedFactor),
                (d, None, Format::Single, Role::ProductSum),
            ];
            assert_eq!(operands(word), expected, "{name}");
            let instruction = decode(word).unwrap();
            assert_eq!(instruction.lanes, lanes, "{name}");
            assert_eq!(instruction.predicate, None, "{name}");
        }
    }

    #[test]
    fn pairs_and_narrowed_vectors_use_more_than_their_result() {
        for (word, lanes, name) in [
            (0x7e70_d841, Lanes::Full, "faddp d1, v2.2d"),
            (0x7e30_d841, Lanes::Low, "faddp s1, v2.2s"),
            (0x0e61_6841, Lanes::Full, "fcvtn v1.2s, v2.2d"),
            (0x7e61_6841, Lanes::Scalar(3), "fcvtxn s1, d2"),
            (0x1ee3_2841, Lanes::Scalar(1), "fadd h1, h2, h3"),
            (0x0e23_d441, Lanes::Low, "fadd v1.2s, v2.2s, v3.2s"),
            (0x2ec3_fc41, Lanes::Full, "bfmlalb v1.4s, v2.8h, v3.8h"),
            (0x6583_0041, Lanes::Full, "fadd z1.s, z2.s, z3.s"),
        ] {
            assert_eq!(decode(word).unwrap().lanes, lanes, "{name}");
        }
    }
}
