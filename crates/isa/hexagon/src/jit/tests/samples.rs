//! One packet for each encoding of the opcode tables, with varied operands.
use super::Random;
use crate::opcode::{
    self, ENCODINGS_BY_ICLASS, ENCODINGS_MISC, EncClass, Encoding, FieldDesc, Opcode,
};
use rax_core::guest::HexagonIsa;
use rax_smir::lift::hexagon::audit;

pub(super) struct Sample {
    pub(super) opcode: Opcode,
    /// The last word has the encoding under test.
    pub(super) words: Vec<u32>,
}

impl Sample {
    pub(super) fn name(&self) -> &'static str {
        opcode::opcode_name(self.opcode)
    }

    /// First revision with this encoding. Older revisions decode the hinted
    /// jumps without their hint.
    pub(super) fn since(&self) -> u16 {
        use Opcode::{J2_jumpfpt, J2_jumprfpt, J2_jumprtpt, J2_jumptpt};
        match self.opcode {
            J2_jumpfpt | J2_jumptpt | J2_jumprfpt | J2_jumprtpt => 4,
            opcode => opcode::opcode_min_version(opcode),
        }
    }
}

pub(super) fn gather(word: u32, bits: &[u8]) -> u32 {
    bits.iter()
        .fold(0, |value, bit| value << 1 | (word >> bit) & 1)
}

pub(super) fn scatter(word: u32, bits: &[u8], value: u32) -> u32 {
    bits.iter().rev().enumerate().fold(word, |word, (n, bit)| {
        word & !(1 << bit) | ((value >> n) & 1) << bit
    })
}

fn duplex(class: u32, enc: &Encoding) -> Vec<u32> {
    // V68 Table 10-5. Slot 1 is R5=#5, slot 0 is the encoding under test.
    let word = (class >> 1) << 29 | (class & 1) << 13 | 0x0855 << 16 | enc.value;
    use Opcode::*;
    match enc.opcode {
        SA1_clrfnew | SA1_clrtnew | SL2_jumpr31_fnew | SL2_jumpr31_tnew | SL2_return_fnew
        | SL2_return_tnew => vec![0xf201_4200, word], // P0=cmp.eq(R1,R2)
        _ => vec![word],
    }
}

/// Supply the forwarded operands of an HVX instruction.
fn vector(enc: &Encoding) -> Vec<u32> {
    let name = opcode::opcode_name(enc.opcode);
    let word = enc.value | 0xc000;
    let fields = opcode::decode_word(word).expect("HVX encoding").fields;
    let place = |letter: u8, value: u32, word: u32| {
        fields
            .iter()
            .filter(|field| field.letter == letter)
            .fold(word, |word, field| scatter(word, field.bits, value))
    };
    if name.starts_with("V6_vL32") || name.starts_with("V6_vS32") {
        if name.contains("_new") {
            // V4.w = vadd(V1.w,V2.w), stored at distance one.
            return vec![0x1c42_4104, place(b's', 2, word)];
        }
        if name.contains("_tmp") || name.contains("_cur") {
            // V24.w = vadd(V6.w,V1.w) consumes the forwarded line.
            return vec![0x1c41_4618, place(b'd', 6, word)];
        }
        return vec![word];
    }
    if name.starts_with("V6_vgather") {
        // vmem(R15+#0) = Vtmp.new
        return vec![word & !0x8000, 0x282f_c022];
    }
    if name.starts_with("V6_vhist") || name.starts_with("V6_vwhist") {
        return vec![word & !0x8000, 0x2804_c046]; // V6.tmp=vmem(R4+#0)
    }
    if matches!(name, "V6_vassign_tmp" | "V6_vcombine_tmp") {
        // V4.w = vadd(V0.w,V1.w) consumes both halves.
        return vec![word & !0x8000, 0x1c41_c004];
    }
    if matches!(name, "V6_vdeal" | "V6_vshuff") {
        // Two different results.
        return vec![word | 1 << 8];
    }
    vec![word]
}

/// Use another address register than R0. A load that writes the same register
/// twice is not a valid packet.
fn separate_address(words: &mut [u32]) {
    let word = words.last_mut().expect("packet has a word");
    let fields = opcode::decode_word(*word).map_or(&[][..], |op| op.fields);
    let field = |letters: [u8; 2]| {
        fields
            .iter()
            .find(|field| letters.contains(&field.letter) && field.bits.len() == 5)
    };
    if let (Some(_), Some(address)) = (field([b'd', b'y']), field([b'x', b'e'])) {
        *word = scatter(*word, address.bits, 2);
    }
}

/// All scalar and duplex encodings.
pub(super) fn scalar() -> Vec<Sample> {
    let words = audit::encodings().map(|enc| {
        let mut words = audit::packet(enc, HexagonIsa::V69).expect("packet for the encoding");
        if opcode::opcode_name(enc.opcode).contains("_load") {
            separate_address(&mut words);
        }
        Sample {
            opcode: enc.opcode,
            words,
        }
    });
    let duplexes = [
        (3, opcode::SUBINSN_A),
        (4, opcode::SUBINSN_L1),
        (5, opcode::SUBINSN_L2),
        (6, opcode::SUBINSN_S1),
        (7, opcode::SUBINSN_S2),
    ];
    let duplexes = duplexes.into_iter().flat_map(|(class, group)| {
        group.iter().map(move |enc| Sample {
            opcode: enc.opcode,
            words: duplex(class, enc),
        })
    });
    words.chain(duplexes).collect()
}

pub(super) fn hvx() -> Vec<Sample> {
    ENCODINGS_BY_ICLASS
        .into_iter()
        .flatten()
        .chain(ENCODINGS_MISC)
        .filter(|enc| enc.class == EncClass::ExtMmvec)
        .map(|enc| Sample {
            opcode: enc.opcode,
            words: vector(enc),
        })
        .collect()
}

fn sub_class(opcode: Opcode) -> EncClass {
    match &opcode::opcode_name(opcode)[..3] {
        "SA1" => EncClass::SubinsnA,
        "SL1" => EncClass::SubinsnL1,
        "SL2" => EncClass::SubinsnL2,
        "SS1" => EncClass::SubinsnS1,
        _ => EncClass::SubinsnS2,
    }
}

/// Decode the word with the encoding under test, or its half of a duplex.
fn decode(sample: &Sample, word: u32) -> Option<opcode::DecodedOp> {
    if word & 0xc000 == 0 {
        opcode::decode_sub(word as u16 & 0x1fff, sub_class(sample.opcode))
    } else {
        opcode::decode_word(word)
    }
}

/// Operand fields of the encoding under test.
pub(super) fn fields(sample: &Sample, word: u32) -> &'static [FieldDesc] {
    decode(sample, word).expect("sample decodes").fields
}

/// Replace the register and immediate operands of the encoding under test.
/// The operands that name a forwarded value keep their producer.
pub(super) fn vary(sample: &Sample, random: &mut Random) -> Vec<u32> {
    let mut words = sample.words.clone();
    let vector = sample.name().starts_with("V6_");
    let forwards = words.len() > 1;
    let last = words.last_mut().expect("packet has a word");
    let before = *last;
    for field in fields(sample, before) {
        let count = field.bits.len();
        let random_field = match field.letter {
            b'i' | b'I' => true,
            // Predicate operands have two bits and can name the producer.
            _ if count == 2 => vector || !forwards,
            _ if count == 3 => !forwards,
            _ if vector && forwards => matches!(field.letter, b't' | b'v') && count == 5,
            _ => true,
        };
        if random_field {
            *last = scatter(*last, field.bits, random.next() as u32);
            debug_assert_eq!(gather(*last, field.bits) >> count, 0);
        }
    }
    if decode(sample, *last).is_none_or(|same| same.opcode != sample.opcode) {
        // A more specific encoding owns these operands.
        *last = before;
    }
    words
}
