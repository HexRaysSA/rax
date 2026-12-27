//! Generated instruction words for every A64 encoding.
//!
//! The bit patterns come from the `__opcode` lines of Arm's ASL, which has no
//! SVE2, and from opcodesDB. Nothing here depends on the host, so tests for both
//! hosts walk the same words.

const ASL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../docs/architecture/arm/asl/arm_instrs.asl"
);
const DATABASE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../docs/architecture/arm/opcodesDB/db/aarch64"
);

/// SplitMix64, so that a seed gives the same words everywhere.
pub(super) struct Random(pub(super) u64);

impl Random {
    pub(super) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    pub(super) fn below(&mut self, limit: u64) -> u64 {
        self.next() % limit
    }

    pub(super) fn pick<T: Copy>(&mut self, values: &[T]) -> T {
        values[self.below(values.len() as u64) as usize]
    }
}

/// The fixed bits of one A64 encoding.
pub(super) struct Encoding {
    pub(super) name: String,
    mask: u32,
    value: u32,
}

impl Encoding {
    /// A word of this encoding. Register fields often hold 31 or repeat another
    /// one.
    pub(super) fn word(&self, random: &mut Random) -> u32 {
        let mut word = random.next() as u32;
        for shift in [0, 5, 16] {
            match random.below(8) {
                0 => word |= 31 << shift,
                1 | 2 => {
                    let other = word >> random.pick(&[0, 5, 10, 16]) & 31;
                    word = word & !(31 << shift) | other << shift;
                }
                _ => {}
            }
        }
        word & !self.mask | self.value
    }

    /// Words of this encoding in which a field that can name a register holds 31
    /// or repeats another one, each with other random bits. Such operands often
    /// have rules of their own, for example a store that writes back to its
    /// source.
    pub(super) fn special_words(&self, random: &mut Random) -> Vec<u32> {
        const RT: u32 = 0;
        const RN: u32 = 5;
        const RT2: u32 = 10;
        const RM: u32 = 16;
        /// Pairs of the field that repeats another one, and that one.
        const REPEATED: [(u32, u32); 6] = [
            (RT, RN),
            (RT2, RN),
            (RM, RN),
            (RT2, RT),
            (RM, RT),
            (RM, RT2),
        ];
        let mut words = Vec::new();
        let mut add = |word: u32| words.push(word & !self.mask | self.value);
        for subset in 1..16 {
            let mut word = random.next() as u32;
            for (index, field) in [RT, RN, RT2, RM].into_iter().enumerate() {
                if subset >> index & 1 != 0 {
                    word |= 31 << field;
                }
            }
            add(word);
        }
        for (field, other) in REPEATED {
            let word = random.next() as u32;
            // A field with fixed bits decides what the other one can be.
            let word = word & !self.mask | self.value;
            add(word & !(31 << field) | (word >> other & 31) << field);
            add(word & !(31 << other) | (word >> field & 31) << other);
        }
        words
    }

    /// Whether `word` is one of this encoding.
    pub(super) fn matches(&self, word: u32) -> bool {
        word & self.mask == self.value & self.mask
    }

    /// The encoding with `bits` from bit 31 down, where `x` is a variable bit.
    fn parse(name: &str, bits: impl Iterator<Item = u8>) -> Self {
        let (mut mask, mut value, mut length) = (0, 0, 0);
        for bit in bits {
            mask = mask << 1 | u32::from(bit != b'x');
            value = value << 1 | u32::from(matches!(bit, b'1' | b'S'));
            length += 1;
        }
        assert_eq!(length, u32::BITS, "{name}");
        Self {
            name: name.to_string(),
            mask,
            value,
        }
    }

    /// Whether every word of `other` is one of this encoding.
    fn contains(&self, other: &Self) -> bool {
        self.mask & !other.mask == 0 && (self.value ^ other.value) & self.mask == 0
    }

    /// An encoding without variable fields.
    pub(super) fn exact(name: &str, word: u32) -> Self {
        Self {
            name: name.to_string(),
            mask: u32::MAX,
            value: word,
        }
    }
}

/// Encodings of `FEAT_LRCPC3` and `FEAT_SME`, which neither the ASL nor
/// opcodesDB has. An encoding of the ASL that contains one of these words means
/// an unallocated form of it.
const NEWER_ENCODINGS: &[(&str, &str)] = &[
    ("ldapr_32_writeback", "1001100111000000000010xxxxxxxxxx"),
    ("ldapr_64_writeback", "1101100111000000000010xxxxxxxxxx"),
    ("stlr_32_writeback", "1001100110000000000010xxxxxxxxxx"),
    ("stlr_64_writeback", "1101100110000000000010xxxxxxxxxx"),
    ("ldiapp_32_ldiappstilp", "10011001010xxxxx000x10xxxxxxxxxx"),
    ("ldiapp_64_ldiappstilp", "11011001010xxxxx000x10xxxxxxxxxx"),
    ("stilp_32_ldiappstilp", "10011001000xxxxx000x10xxxxxxxxxx"),
    ("stilp_64_ldiappstilp", "11011001000xxxxx000x10xxxxxxxxxx"),
    ("ldapur_b_ldapstl_simd", "00011101010xxxxxxxxx10xxxxxxxxxx"),
    ("ldapur_h_ldapstl_simd", "01011101010xxxxxxxxx10xxxxxxxxxx"),
    ("ldapur_s_ldapstl_simd", "10011101010xxxxxxxxx10xxxxxxxxxx"),
    ("ldapur_d_ldapstl_simd", "11011101010xxxxxxxxx10xxxxxxxxxx"),
    ("ldapur_q_ldapstl_simd", "00011101110xxxxxxxxx10xxxxxxxxxx"),
    ("stlur_b_ldapstl_simd", "00011101000xxxxxxxxx10xxxxxxxxxx"),
    ("stlur_h_ldapstl_simd", "01011101000xxxxxxxxx10xxxxxxxxxx"),
    ("stlur_s_ldapstl_simd", "10011101000xxxxxxxxx10xxxxxxxxxx"),
    ("stlur_d_ldapstl_simd", "11011101000xxxxxxxxx10xxxxxxxxxx"),
    ("stlur_q_ldapstl_simd", "00011101100xxxxxxxxx10xxxxxxxxxx"),
    ("ldap1_asisdlso_d1", "0x00110101000001100001xxxxxxxxxx"),
    ("stl1_asisdlso_d1", "0x00110100000001100001xxxxxxxxxx"),
    ("msr_svcr_smstart", "110101010000001101000xx101111111"),
    ("msr_svcr_smstop", "110101010000001101000xx001111111"),
    ("msr_svcr", "110101010001101101000010010xxxxx"),
    ("mrs_svcr", "110101010011101101000010010xxxxx"),
    ("addsvl_r_ri", "00000100001xxxxx01011xxxxxxxxxxx"),
    ("addspl_r_ri", "00000100011xxxxx01011xxxxxxxxxxx"),
    ("rdsvl_r_i", "000001001011111101011xxxxxxxxxxx"),
    ("zero_za_i", "110000000000100000000000xxxxxxxx"),
    ("smopa_za_pp_zz_32", "10100000100xxxxxxxxxxxxxxxx000xx"),
    ("smops_za_pp_zz_32", "10100000100xxxxxxxxxxxxxxxx100xx"),
    ("sumopa_za_pp_zz_32", "10100000101xxxxxxxxxxxxxxxx000xx"),
    ("sumops_za_pp_zz_32", "10100000101xxxxxxxxxxxxxxxx100xx"),
    ("usmopa_za_pp_zz_32", "10100001100xxxxxxxxxxxxxxxx000xx"),
    ("usmops_za_pp_zz_32", "10100001100xxxxxxxxxxxxxxxx100xx"),
    ("umopa_za_pp_zz_32", "10100001101xxxxxxxxxxxxxxxx000xx"),
    ("umops_za_pp_zz_32", "10100001101xxxxxxxxxxxxxxxx100xx"),
];

/// Every A64 encoding in the ASL, in its order there, then those that only the
/// encoding database has, SVE2, TME and some forms of BF16 and I8MM, and then
/// [`NEWER_ENCODINGS`].
pub(super) fn a64_encodings() -> Vec<Encoding> {
    let mut encodings = asl_encodings();
    assert_eq!(encodings.len(), 1652);
    let additional: Vec<_> = database_encodings()
        .into_iter()
        .filter(|encoding| !encodings.iter().any(|other| other.contains(encoding)))
        .collect();
    assert_eq!(additional.len(), 336);
    encodings.extend(additional);
    encodings.extend(
        NEWER_ENCODINGS
            .iter()
            .map(|(name, bits)| Encoding::parse(name, bits.bytes())),
    );
    encodings
}

fn asl_encodings() -> Vec<Encoding> {
    let source = std::fs::read_to_string(ASL).unwrap();
    let mut encodings = Vec::new();
    let mut name = "";
    let mut a64 = false;
    for line in source.lines().map(str::trim) {
        if let Some(value) = line.strip_prefix("__encoding ") {
            name = value;
        } else if let Some(value) = line.strip_prefix("__instruction_set ") {
            a64 = value == "A64";
        } else if let Some(pattern) = line.strip_prefix("__opcode ")
            && a64
        {
            let bits = pattern.bytes().filter(|bit| b"01x".contains(bit));
            encodings.push(Encoding::parse(name, bits));
        }
    }
    encodings
}

/// Every A64 encoding in opcodesDB. Its `diagram` lines list the fields from
/// bit 31 down as `name=0bBITS`, with `S` and `Z` for bits that should be 1
/// and 0.
fn database_encodings() -> Vec<Encoding> {
    let mut encodings = Vec::new();
    for class in ["basic", "fpsimd", "sve"] {
        let source = std::fs::read_to_string(format!("{DATABASE}/{class}/encodings.pl")).unwrap();
        let mut name = "";
        for line in source.lines().map(str::trim) {
            if let Some(value) = line.strip_prefix("ENCODING ") {
                name = value.trim_end_matches(" => {");
            } else if let Some(fields) = line.strip_prefix("diagram    => '") {
                let bits = fields
                    .split(' ')
                    .flat_map(|field| field.split("=0b").nth(1).unwrap().bytes())
                    .filter(u8::is_ascii_alphanumeric);
                encodings.push(Encoding::parse(name, bits));
            }
        }
    }
    encodings
}
