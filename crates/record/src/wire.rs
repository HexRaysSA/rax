//! Integers of the recording format and bounded reads from untrusted bytes.

use std::fmt;

/// Why bytes are not a recording that this version can read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FormatError {
    /// The bytes end inside a field.
    Truncated,
    /// A field has a value that the format does not allow.
    Invalid(&'static str),
    /// A page does not match its digest.
    Digest {
        /// File offset of the page, where known.
        offset: u64,
    },
    /// The recording needs a feature that this reader does not have.
    Unsupported(String),
    /// The operating system could not read or write the file.
    Io(String),
}

impl FormatError {
    /// Adds the file offset of the page to a digest error.
    pub fn at(self, offset: u64) -> Self {
        match self {
            Self::Digest { .. } => Self::Digest { offset },
            other => other,
        }
    }
}

impl fmt::Display for FormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => f.write_str("the recording ends inside a field"),
            Self::Invalid(what) => write!(f, "invalid recording: {what}"),
            Self::Digest { offset } => {
                write!(
                    f,
                    "the page at offset {offset:#x} does not match its digest"
                )
            }
            Self::Unsupported(what) => write!(f, "unsupported recording: {what}"),
            Self::Io(error) => f.write_str(error),
        }
    }
}

impl std::error::Error for FormatError {}

impl From<std::io::Error> for FormatError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error.to_string())
    }
}

pub type Result<T> = std::result::Result<T, FormatError>;

/// Appends `value` in groups of seven bits, least significant group first.
pub fn put_varint(out: &mut Vec<u8>, mut value: u64) {
    while value > 0x7f {
        out.push(value as u8 | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

/// Appends a signed value so that small magnitudes stay short.
pub fn put_signed(out: &mut Vec<u8>, value: i64) {
    put_varint(out, zigzag(value));
}

pub fn zigzag(value: i64) -> u64 {
    ((value << 1) ^ (value >> 63)) as u64
}

pub fn unzigzag(value: u64) -> i64 {
    (value >> 1) as i64 ^ -((value & 1) as i64)
}

/// Bytes that hold the significant bits of `value`; at least one.
pub fn byte_width(value: u64) -> usize {
    (64 - value.leading_zeros()).div_ceil(8).max(1) as usize
}

/// A position in untrusted bytes. Every read is checked.
#[derive(Clone, Debug)]
pub struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    pub fn is_empty(&self) -> bool {
        self.at == self.bytes.len()
    }

    pub fn remaining(&self) -> usize {
        self.bytes.len() - self.at
    }

    pub fn take(&mut self, length: usize) -> Result<&'a [u8]> {
        if length > self.remaining() {
            return Err(FormatError::Truncated);
        }
        let bytes = &self.bytes[self.at..self.at + length];
        self.at += length;
        Ok(bytes)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut array = [0; N];
        array.copy_from_slice(self.take(N)?);
        Ok(array)
    }

    pub fn u8(&mut self) -> Result<u8> {
        Ok(self.array::<1>()?[0])
    }

    pub fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.array()?))
    }

    pub fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    pub fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    /// Reads a little-endian value of `width` bytes, at most eight.
    pub fn sized(&mut self, width: usize) -> Result<u64> {
        let mut array = [0; 8];
        array[..width].copy_from_slice(self.take(width)?);
        Ok(u64::from_le_bytes(array))
    }

    pub fn varint(&mut self) -> Result<u64> {
        let mut value = 0u64;
        for shift in (0..64).step_by(7) {
            let byte = self.u8()?;
            if shift == 63 && byte > 1 {
                return Err(FormatError::Invalid("integer does not fit in 64 bits"));
            }
            value |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return Ok(value);
            }
        }
        Err(FormatError::Invalid("integer does not fit in 64 bits"))
    }

    pub fn signed(&mut self) -> Result<i64> {
        Ok(unzigzag(self.varint()?))
    }

    /// Reads a count whose elements take at least `element` bytes each, so a
    /// forged count cannot make the reader allocate more than the input holds.
    pub fn count(&mut self, element: usize) -> Result<usize> {
        let count = usize::try_from(self.varint()?).map_err(|_| FormatError::Truncated)?;
        match count.checked_mul(element) {
            Some(length) if length <= self.remaining() => Ok(count),
            _ => Err(FormatError::Truncated),
        }
    }

    /// Reads a varint that must be below `limit`.
    pub fn below(&mut self, limit: usize, what: &'static str) -> Result<usize> {
        match usize::try_from(self.varint()?) {
            Ok(value) if value < limit => Ok(value),
            _ => Err(FormatError::Invalid(what)),
        }
    }

    /// Reads a varint that must fit in 32 bits.
    pub fn number32(&mut self, what: &'static str) -> Result<u32> {
        u32::try_from(self.varint()?).map_err(|_| FormatError::Invalid(what))
    }

    /// Fails when bytes are left over.
    pub fn finish(self) -> Result<()> {
        if self.is_empty() {
            Ok(())
        } else {
            Err(FormatError::Invalid("trailing bytes in a stream"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integers_round_trip_at_every_width() {
        let mut values = vec![0, 1, 0x7f, 0x80, u64::MAX];
        values.extend((0..64).flat_map(|bit| [1u64 << bit, (1u64 << bit) - 1]));
        let mut bytes = Vec::new();
        for &value in &values {
            put_varint(&mut bytes, value);
            put_signed(&mut bytes, value as i64);
        }
        let mut cursor = Cursor::new(&bytes);
        for &value in &values {
            assert_eq!(cursor.varint(), Ok(value));
            assert_eq!(cursor.signed(), Ok(value as i64));
        }
        cursor.finish().unwrap();
    }

    #[test]
    fn oversized_and_truncated_integers_fail() {
        assert_eq!(Cursor::new(&[0x80]).varint(), Err(FormatError::Truncated));
        let long = [0xff; 9];
        let mut bytes = long.to_vec();
        bytes.push(2);
        assert!(matches!(
            Cursor::new(&bytes).varint(),
            Err(FormatError::Invalid(_))
        ));
        bytes[9] = 1;
        assert_eq!(Cursor::new(&bytes).varint(), Ok(u64::MAX));
    }

    #[test]
    fn a_forged_count_is_rejected_before_allocation() {
        let mut bytes = Vec::new();
        put_varint(&mut bytes, u64::MAX / 2);
        assert_eq!(Cursor::new(&bytes).count(8), Err(FormatError::Truncated));
    }

    #[test]
    fn byte_widths_cover_the_significant_bits() {
        assert_eq!(byte_width(0), 1);
        assert_eq!(byte_width(0xff), 1);
        assert_eq!(byte_width(0x100), 2);
        assert_eq!(byte_width(u64::MAX), 8);
    }
}
