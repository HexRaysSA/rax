//! Replacements for the lowerers that have an assembler of their own.
//!
//! An [`ArmSequence`] leaves the choice of its temporaries to the lowerer. The code here
//! takes them itself and saves each one on the stack, so it can be in the place of the
//! instruction wherever that is: it changes no register and no flag that the instruction
//! does not change.

use super::*;

/// `STP` and `STR` of vector registers before SP, and the loads that take them back.
const PUSH_VECTORS: u32 = 0xadbf_03e0;
const POP_VECTORS: u32 = 0xacc1_03e0;
const PUSH_VECTOR: u32 = 0x3c9f_0fe0;
const POP_VECTOR: u32 = 0x3cc1_07e0;
/// The same for a pair of general-purpose registers.
const PUSH_PAIR: u32 = 0xa9bf_03e0;
const POP_PAIR: u32 = 0xa8c1_03e0;
/// `MOV Xd, Xm`.
const MOVE: u32 = 0xaa00_03e0;
/// `LDR (literal)` of a quadword and `B`, without their distances.
const LDR_LITERAL_Q: u32 = 0x9c00_0000;
const BRANCH: u32 = 0x1400_0000;
/// The field of the second register of a pair.
const RT2: u32 = 10;
const ZERO: u32 = 31;

/// The instructions that the host lacks and that have a replacement.
#[derive(Clone, Copy, Debug)]
pub(in crate::lower) struct Replacements {
    missing: Extensions,
}

impl Default for Replacements {
    fn default() -> Self {
        Self::without(host())
    }
}

impl Replacements {
    /// No code is longer, in instructions.
    pub(in crate::lower) const LONGEST: usize = 112;

    /// For a host with no other extensions than `available`.
    pub(in crate::lower) fn without(available: Extensions) -> Self {
        let replaced = REPLACED
            .into_iter()
            .fold(Extensions::NONE, |all, extension| all | extension);
        Self {
            missing: replaced.without(available),
        }
    }

    /// Whether the host has every instruction.
    pub(in crate::lower) fn are_empty(self) -> bool {
        self.missing.is_empty()
    }

    /// Code in place of `word`. `None` if the host has the instruction, or if there is
    /// no replacement.
    pub(in crate::lower) fn code(self, word: u32) -> Option<Vec<u32>> {
        if self.missing.is_empty() || needed_by(word).common(self.missing).is_empty() {
            return None;
        }
        embedded(word)
    }
}

/// The registers of the code for the general-purpose temporaries of a sequence.
struct GeneralRegisters {
    numbers: [u32; GENERAL as usize],
    /// Those that the code has to save.
    saved: Vec<u32>,
}

impl GeneralRegisters {
    /// For `steps`, which leave the result in `destination` if there is one. `source` is
    /// not among the others.
    fn new(steps: &[ArmStep], source: Option<u32>, destination: Option<u32>) -> Self {
        let mut free = (0..).filter(|&number| Some(number) != source.or(destination));
        let mut result = Self {
            numbers: [ZERO; GENERAL as usize],
            saved: Vec::new(),
        };
        let used = steps.iter().fold(0, |used, step| match *step {
            ArmStep::Instruction { word, general } => used | named_temporaries(word, general),
            _ => used,
        });
        for index in (0..GENERAL).filter(|index| used >> index & 1 != 0) {
            let number = destination
                .filter(|_| index == OPERAND)
                .or_else(|| {
                    result.saved.extend(free.next());
                    result.saved.last().copied()
                })
                .unwrap_or(ZERO);
            result.numbers[index as usize] = number;
        }
        result
    }

    /// `word` with these registers in its fields at the bits in `general`.
    fn renamed(&self, word: u32, general: u32) -> u32 {
        ARM_SEQUENCE_FIELDS
            .into_iter()
            .filter(|shift| general >> shift & 1 != 0)
            .fold(word, |word, shift| {
                let number = self.numbers[(word >> shift & 31) as usize];
                word & !(31 << shift) | number << shift
            })
    }
}

fn embedded(word: u32) -> Option<Vec<u32>> {
    let operation = ArmHostOp::decode(word)?;
    let (steps, vectors) = {
        let expansion = expanded(operation)?;
        (expansion.steps, expansion.temporaries)
    };
    let names_general = operation.with_general(OPERAND as u8).is_some();
    let writes_general = operation.writes_general();
    let source = (names_general && !writes_general).then_some(word >> RN & 31);
    let destination = Some(word & 31).filter(|&number| writes_general && number != ZERO);
    let general = GeneralRegisters::new(&steps, source, destination);

    let vectors: Vec<u32> = (0..32)
        .filter(|number| vectors >> number & 1 != 0)
        .collect();
    let mut code = Vec::with_capacity(steps.len() + 16);
    for pair in vectors.chunks(2) {
        code.push(match *pair {
            [first, second] => PUSH_VECTORS | second << RT2 | first,
            _ => PUSH_VECTOR | pair[0],
        });
    }
    let second = |pair: &[u32]| pair.get(1).copied().unwrap_or(ZERO) << RT2;
    for pair in general.saved.chunks(2) {
        code.push(PUSH_PAIR | second(pair) | pair[0]);
    }
    // The steps may change their operand.
    if let Some(source) = source {
        code.push(MOVE | source << RM | general.numbers[OPERAND as usize]);
    }

    let mut constants = Vec::new();
    for step in steps {
        match step {
            ArmStep::Instruction {
                word,
                general: fields,
            } => code.push(general.renamed(word, fields)),
            ArmStep::Constant { vector, value } => {
                constants.push((code.len(), value));
                code.push(LDR_LITERAL_Q | u32::from(vector));
            }
            _ => return None,
        }
    }
    for pair in general.saved.chunks(2).rev() {
        code.push(POP_PAIR | second(pair) | pair[0]);
    }
    for pair in vectors.chunks(2).rev() {
        code.push(match *pair {
            [first, second] => POP_VECTORS | second << RT2 | first,
            _ => POP_VECTOR | pair[0],
        });
    }

    if !constants.is_empty() {
        code.push(BRANCH | (1 + 4 * constants.len()) as u32);
        for (load, value) in constants {
            let distance = (code.len() - load) as u32;
            code[load] |= distance << 5;
            code.extend((0..4).map(|word| (value >> (32 * word)) as u32));
        }
    }
    Some(code)
}
