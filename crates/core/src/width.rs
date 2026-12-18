//! Scalar operation and memory access widths shared by guest execution and SMIR.

/// Operation width (for integer ops)
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum OpWidth {
    W8,
    W16,
    W32,
    #[default]
    W64,
    W128,
}

impl OpWidth {
    /// Width in bits
    pub const fn bits(&self) -> u32 {
        match self {
            OpWidth::W8 => 8,
            OpWidth::W16 => 16,
            OpWidth::W32 => 32,
            OpWidth::W64 => 64,
            OpWidth::W128 => 128,
        }
    }

    /// Width in bytes
    pub const fn bytes(&self) -> u32 {
        self.bits() / 8
    }

    /// Mask for this width
    pub const fn mask(&self) -> u64 {
        match self {
            OpWidth::W8 => 0xFF,
            OpWidth::W16 => 0xFFFF,
            OpWidth::W32 => 0xFFFF_FFFF,
            OpWidth::W64 | OpWidth::W128 => u64::MAX,
        }
    }

    /// Sign bit position
    pub const fn sign_bit(&self) -> u64 {
        1u64 << (self.bits() - 1)
    }

    /// Convert to MemWidth
    pub const fn to_mem_width(&self) -> MemWidth {
        match self {
            OpWidth::W8 => MemWidth::B1,
            OpWidth::W16 => MemWidth::B2,
            OpWidth::W32 => MemWidth::B4,
            OpWidth::W64 => MemWidth::B8,
            OpWidth::W128 => MemWidth::B16,
        }
    }
}

/// Memory access width
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum MemWidth {
    B1, // 1 byte
    B2, // 2 bytes
    B4, // 4 bytes
    #[default]
    B8, // 8 bytes
    B16, // 16 bytes (XMM)
    B32, // 32 bytes (YMM)
    B64, // 64 bytes (ZMM)
}

impl MemWidth {
    /// Width in bytes
    pub const fn bytes(&self) -> u32 {
        match self {
            MemWidth::B1 => 1,
            MemWidth::B2 => 2,
            MemWidth::B4 => 4,
            MemWidth::B8 => 8,
            MemWidth::B16 => 16,
            MemWidth::B32 => 32,
            MemWidth::B64 => 64,
        }
    }

    /// Convert to OpWidth (for scalar loads)
    pub const fn to_op_width(&self) -> Option<OpWidth> {
        match self {
            MemWidth::B1 => Some(OpWidth::W8),
            MemWidth::B2 => Some(OpWidth::W16),
            MemWidth::B4 => Some(OpWidth::W32),
            MemWidth::B8 => Some(OpWidth::W64),
            MemWidth::B16 => Some(OpWidth::W128),
            MemWidth::B32 | MemWidth::B64 => None,
        }
    }
}
