//! Register and flag effects shared by direct execution and HVF MMIO.
use crate::isa::x86_64::flags::bits;

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub(crate) enum Operation {
    ZeroHigh,
    Deposit,
    Extract,
    ShiftLeft,
    ShiftRight,
    ShiftArithmeticRight,
    RotateRight,
}

impl Operation {
    pub(crate) fn apply(self, width: u32, memory: u64, other: u64, flags: u64) -> (u64, u64) {
        let mask = u64::MAX >> (64 - width);
        let memory = memory & mask;
        let count = (other as u32) & (width - 1);
        match self {
            Self::ZeroHigh => zero_high(width, memory, other as u8, flags),
            Self::Deposit => (deposit(other, memory), flags),
            Self::Extract => (extract(other, memory), flags),
            Self::ShiftLeft => ((memory << count) & mask, flags),
            Self::ShiftRight => (memory >> count, flags),
            Self::ShiftArithmeticRight => {
                let high_bits = 64 - width;
                let signed = ((memory << high_bits) as i64) >> high_bits;
                (((signed >> count) as u64) & mask, flags)
            }
            Self::RotateRight => {
                let value = if width == 64 {
                    memory.rotate_right(count)
                } else {
                    u64::from((memory as u32).rotate_right(count))
                };
                (value, flags)
            }
        }
    }

    pub(crate) fn updates_flags(self) -> bool {
        matches!(self, Self::ZeroHigh)
    }
}

/// Return the low and high halves of the unsigned BMI2 product.
pub(crate) fn multiply_halves(width: u32, left: u64, right: u64) -> (u64, u64) {
    let mask = u64::MAX >> (64 - width);
    let product = u128::from(left & mask) * u128::from(right & mask);
    ((product as u64) & mask, (product >> width) as u64)
}

fn zero_high(width: u32, source: u64, index: u8, flags: u64) -> (u64, u64) {
    let index = u32::from(index);
    let carry = index >= width;
    let value = if carry {
        source
    } else {
        source & ((1u64 << index) - 1)
    };
    // Preserve undefined PF and AF, as in the direct backend.
    let mut flags = flags & !(bits::SF | bits::ZF | bits::OF | bits::CF);
    if value & (1 << (width - 1)) != 0 {
        flags |= bits::SF;
    }
    if value == 0 {
        flags |= bits::ZF;
    }
    if carry {
        flags |= bits::CF;
    }
    (value, flags)
}

fn deposit(source: u64, mut selector: u64) -> u64 {
    let mut result = 0;
    let mut packed = source;
    while selector != 0 {
        result |= (packed & 1) << selector.trailing_zeros();
        packed >>= 1;
        selector &= selector - 1;
    }
    result
}

fn extract(source: u64, mut selector: u64) -> u64 {
    let mut result = 0;
    let mut bit = 0;
    while selector != 0 {
        result |= ((source >> selector.trailing_zeros()) & 1) << bit;
        bit += 1;
        selector &= selector - 1;
    }
    result
}
