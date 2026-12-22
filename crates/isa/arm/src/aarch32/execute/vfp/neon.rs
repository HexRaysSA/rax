//! Integer Advanced SIMD operations on the VFP register bank.

/// NEON vector element size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NeonSize {
    /// 8-bit elements.
    B8,
    /// 16-bit elements.
    H16,
    /// 32-bit elements.
    S32,
    /// 64-bit elements.
    D64,
}

impl NeonSize {
    /// Number of elements in a 64-bit register.
    pub fn elements_per_d(&self) -> usize {
        match self {
            NeonSize::B8 => 8,
            NeonSize::H16 => 4,
            NeonSize::S32 => 2,
            NeonSize::D64 => 1,
        }
    }

    /// Size in bits.
    pub fn bits(&self) -> u32 {
        match self {
            NeonSize::B8 => 8,
            NeonSize::H16 => 16,
            NeonSize::S32 => 32,
            NeonSize::D64 => 64,
        }
    }
}

/// NEON integer add (element-wise).
pub fn vadd_i(a: u64, b: u64, size: NeonSize) -> u64 {
    match size {
        NeonSize::B8 => {
            let mut result = 0u64;
            for i in 0..8 {
                let va = ((a >> (i * 8)) & 0xFF) as u8;
                let vb = ((b >> (i * 8)) & 0xFF) as u8;
                result |= (va.wrapping_add(vb) as u64) << (i * 8);
            }
            result
        }
        NeonSize::H16 => {
            let mut result = 0u64;
            for i in 0..4 {
                let va = ((a >> (i * 16)) & 0xFFFF) as u16;
                let vb = ((b >> (i * 16)) & 0xFFFF) as u16;
                result |= (va.wrapping_add(vb) as u64) << (i * 16);
            }
            result
        }
        NeonSize::S32 => {
            let mut result = 0u64;
            for i in 0..2 {
                let va = ((a >> (i * 32)) & 0xFFFF_FFFF) as u32;
                let vb = ((b >> (i * 32)) & 0xFFFF_FFFF) as u32;
                result |= (va.wrapping_add(vb) as u64) << (i * 32);
            }
            result
        }
        NeonSize::D64 => a.wrapping_add(b),
    }
}

/// NEON integer subtract (element-wise).
pub fn vsub_i(a: u64, b: u64, size: NeonSize) -> u64 {
    match size {
        NeonSize::B8 => {
            let mut result = 0u64;
            for i in 0..8 {
                let va = ((a >> (i * 8)) & 0xFF) as u8;
                let vb = ((b >> (i * 8)) & 0xFF) as u8;
                result |= (va.wrapping_sub(vb) as u64) << (i * 8);
            }
            result
        }
        NeonSize::H16 => {
            let mut result = 0u64;
            for i in 0..4 {
                let va = ((a >> (i * 16)) & 0xFFFF) as u16;
                let vb = ((b >> (i * 16)) & 0xFFFF) as u16;
                result |= (va.wrapping_sub(vb) as u64) << (i * 16);
            }
            result
        }
        NeonSize::S32 => {
            let mut result = 0u64;
            for i in 0..2 {
                let va = ((a >> (i * 32)) & 0xFFFF_FFFF) as u32;
                let vb = ((b >> (i * 32)) & 0xFFFF_FFFF) as u32;
                result |= (va.wrapping_sub(vb) as u64) << (i * 32);
            }
            result
        }
        NeonSize::D64 => a.wrapping_sub(b),
    }
}

/// NEON bitwise AND.
pub fn vand(a: u64, b: u64) -> u64 {
    a & b
}

/// NEON bitwise OR.
pub fn vorr(a: u64, b: u64) -> u64 {
    a | b
}

/// NEON bitwise XOR.
pub fn veor(a: u64, b: u64) -> u64 {
    a ^ b
}

/// NEON bitwise AND NOT (BIC).
pub fn vbic(a: u64, b: u64) -> u64 {
    a & !b
}

/// NEON bitwise OR NOT (ORN).
pub fn vorn(a: u64, b: u64) -> u64 {
    a | !b
}

/// NEON bitwise NOT (MVN).
pub fn vmvn(a: u64) -> u64 {
    !a
}

fn count_leading_sign_bits(value: u64, bits: u32) -> u64 {
    let sign_bit = 1u64 << (bits - 1);
    let mask = if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    let value = value & mask;
    let inverted = if (value & sign_bit) == 0 {
        value
    } else {
        (!value) & mask
    };
    if inverted == 0 {
        return (bits - 1) as u64;
    }
    let leading = if bits == 64 {
        inverted.leading_zeros()
    } else {
        (inverted << (64 - bits)).leading_zeros()
    };
    leading.saturating_sub(1) as u64
}

/// NEON count leading sign bits (element-wise).
pub fn vcls_i(a: u64, size: NeonSize) -> u64 {
    match size {
        NeonSize::B8 => {
            let mut result = 0u64;
            for i in 0..8 {
                let value = (a >> (i * 8)) & 0xFF;
                result |= count_leading_sign_bits(value, 8) << (i * 8);
            }
            result
        }
        NeonSize::H16 => {
            let mut result = 0u64;
            for i in 0..4 {
                let value = (a >> (i * 16)) & 0xFFFF;
                result |= count_leading_sign_bits(value, 16) << (i * 16);
            }
            result
        }
        NeonSize::S32 => {
            let mut result = 0u64;
            for i in 0..2 {
                let value = (a >> (i * 32)) & 0xFFFF_FFFF;
                result |= count_leading_sign_bits(value, 32) << (i * 32);
            }
            result
        }
        NeonSize::D64 => count_leading_sign_bits(a, 64),
    }
}

/// NEON count leading zeros (element-wise).
pub fn vclz_i(a: u64, size: NeonSize) -> u64 {
    match size {
        NeonSize::B8 => {
            let mut result = 0u64;
            for i in 0..8 {
                let value = ((a >> (i * 8)) & 0xFF) as u8;
                result |= (value.leading_zeros() as u64) << (i * 8);
            }
            result
        }
        NeonSize::H16 => {
            let mut result = 0u64;
            for i in 0..4 {
                let value = ((a >> (i * 16)) & 0xFFFF) as u16;
                result |= (value.leading_zeros() as u64) << (i * 16);
            }
            result
        }
        NeonSize::S32 => {
            let mut result = 0u64;
            for i in 0..2 {
                let value = ((a >> (i * 32)) & 0xFFFF_FFFF) as u32;
                result |= (value.leading_zeros() as u64) << (i * 32);
            }
            result
        }
        NeonSize::D64 => a.leading_zeros() as u64,
    }
}

/// NEON population count (8-bit element-wise).
pub fn vcnt_i8(a: u64) -> u64 {
    let mut result = 0u64;
    for i in 0..8 {
        let value = ((a >> (i * 8)) & 0xFF) as u8;
        result |= (value.count_ones() as u64) << (i * 8);
    }
    result
}

/// NEON reverse elements within 16/32/64-bit containers.
pub fn vrev(a: u64, size: NeonSize, container_bits: u32) -> u64 {
    let esize = size.bits();
    debug_assert!(container_bits == 16 || container_bits == 32 || container_bits == 64);
    debug_assert!(container_bits % esize == 0);

    let elements_per_container = container_bits / esize;
    let containers = 64 / container_bits;
    let element_mask = if esize == 64 {
        u64::MAX
    } else {
        (1u64 << esize) - 1
    };
    let mut result = 0u64;

    for container in 0..containers {
        let base = container * elements_per_container;
        for element in 0..elements_per_container {
            let src_index = base + element;
            let dst_index = base + (elements_per_container - 1 - element);
            let value = (a >> (src_index * esize)) & element_mask;
            result |= value << (dst_index * esize);
        }
    }

    result
}

/// NEON duplicate scalar to all elements.
pub fn vdup(scalar: u64, size: NeonSize) -> u64 {
    match size {
        NeonSize::B8 => {
            let val = scalar as u8;
            u64::from_ne_bytes([val; 8])
        }
        NeonSize::H16 => {
            let val = scalar as u16;
            let bytes = val.to_ne_bytes();
            let mut result = [0u8; 8];
            for i in 0..4 {
                result[i * 2] = bytes[0];
                result[i * 2 + 1] = bytes[1];
            }
            u64::from_ne_bytes(result)
        }
        NeonSize::S32 => {
            let val = scalar as u32;
            ((val as u64) << 32) | (val as u64)
        }
        NeonSize::D64 => scalar,
    }
}
