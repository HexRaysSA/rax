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

/// Every A64 encoding in the ASL, in its order there, and then those that only
/// the encoding database has: SVE2, TME and some forms of BF16 and I8MM.
pub(super) fn a64_encodings() -> Vec<Encoding> {
    let mut encodings = asl_encodings();
    assert_eq!(encodings.len(), 1652);
    let additional: Vec<_> = database_encodings()
        .into_iter()
        .filter(|encoding| !encodings.iter().any(|other| other.contains(encoding)))
        .collect();
    assert_eq!(additional.len(), 336);
    encodings.extend(additional);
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
