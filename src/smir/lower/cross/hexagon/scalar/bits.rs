//! Register-only bit operations. Use baseline integer instructions so
//! neither optional POPCNT nor a vector register file is required.
use super::*;

impl<H: Host> Compiler<'_, H> {
    pub(super) fn bit_operation(&mut self, op: &OpKind, width: OpWidth) -> Option<()> {
        match op {
            OpKind::Bswap { .. } => self.host.byte_reverse(width),
            OpKind::Clz { .. } => self.host.count_zeros(true, width),
            OpKind::Ctz { .. } => self.host.count_zeros(false, width),
            OpKind::Rbit { .. } => {
                if !self.host.bit_reverse(width) {
                    // Reverse each byte in three stages, then reverse bytes.
                    for (bits, mask) in [
                        (1, 0x5555_5555_5555_5555),
                        (2, 0x3333_3333_3333_3333),
                        (4, 0x0f0f_0f0f_0f0f_0f0f),
                    ] {
                        self.host.store(SCRATCH, A);
                        self.constant(And, mask);
                        self.constant(Shl, bits);
                        self.host.copy(C, A, W64);
                        self.host.load(A, SCRATCH);
                        self.constant(Shr, bits);
                        self.constant(And, mask);
                        self.host.copy(B, C, W64);
                        self.host.binary(Or, W64);
                    }
                    self.host.byte_reverse(width);
                }
            }
            OpKind::Popcnt { .. } => self.population(width),
            _ => return None,
        }
        Some(())
    }

    fn population(&mut self, width: OpWidth) {
        if width == W32 {
            self.host.copy(A, A, W32);
        }
        // Two-bit counts, four-bit counts, then one count per byte.
        self.host.copy(C, A, W64);
        self.constant(Shr, 1);
        self.constant(And, 0x5555_5555_5555_5555);
        self.host.copy(B, A, W64);
        self.host.copy(A, C, W64);
        self.host.binary(Sub, W64);

        self.host.store(SCRATCH, A);
        self.constant(And, 0x3333_3333_3333_3333);
        self.host.copy(C, A, W64);
        self.host.load(A, SCRATCH);
        self.constant(Shr, 2);
        self.constant(And, 0x3333_3333_3333_3333);
        self.host.copy(B, C, W64);
        self.host.binary(Add, W64);

        self.host.copy(C, A, W64);
        self.constant(Shr, 4);
        self.host.copy(B, C, W64);
        self.host.binary(Add, W64);
        self.constant(And, 0x0f0f_0f0f_0f0f_0f0f);
        // No byte sum exceeds 64, so the top product byte is the sum
        // of all eight counts without an intervening carry.
        self.constant(Mul, 0x0101_0101_0101_0101);
        self.constant(Shr, 56);
    }

    /// V69 p. 587. A4_tlbmatch compares an encoded TLB entry in a pair
    /// with a supplied value. It never consults the live address space.
    pub(super) fn tlb_match(&mut self, dst: VReg, entry: VReg, probe: VReg) -> Option<()> {
        self.read(A, entry)?;
        // ctz(lo | 0x40) = min(6, ctz(lo)), including a zero low word.
        self.constant(Or, 0x40);
        self.host.count_zeros(false, W32);
        self.constant(Shl, 1);
        self.host.copy(B, A, W64);
        self.host.immediate(A, u32::MAX as u64);
        self.host.binary(Shl, W32);
        self.constant(And, 0x07ff_ffff);
        self.host.store(SCRATCH, A);

        self.read(A, entry)?;
        self.constant(Shr, 32);
        self.host.copy(C, A, W64);
        self.read(B, probe)?;
        self.host.binary(Xor, W32);
        self.host.load(B, SCRATCH);
        self.host.binary(And, W32);
        self.host.immediate(B, 0);
        self.host.compare(Condition::Eq, W32)?;
        self.host.copy(B, A, W64);
        self.host.copy(A, C, W64);
        self.host.copy(C, B, W64);
        self.constant(Shr, 31);
        self.host.copy(B, C, W64);
        self.host.binary(And, W32);
        self.constant(Mul, 0xff);
        self.write(dst, W8)
    }
}
