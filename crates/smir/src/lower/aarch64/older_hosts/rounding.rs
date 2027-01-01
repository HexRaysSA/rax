//! Rounding to the integers of a register (FEAT_FRINTTS) and the conversion of
//! JavaScript (FEAT_JSCVT).

use super::{AND, BIC, BSL, CMEQ, CMHI, Expansion, NOT, ORR, Q, RD, RN, USHR, splat};

/// Selects double precision in vector instructions.
const DOUBLES: u32 = 1 << 22;

impl Expansion {
    /// `FRINT32Z`, `FRINT32X`, `FRINT64Z` and `FRINT64X`.
    pub(super) fn round_to_integer_size(&mut self) -> Option<()> {
        const FRINTZ: u32 = 0x4ea1_9800;
        const FRINTI: u32 = 0x6ea1_9800;
        const FRINTX: u32 = 0x6e21_9800;
        const FABS: u32 = 0x4ea0_f800;
        const FCVTZS: u32 = 0x4ea1_b800;
        let [rd, rn] = [RD, RN].map(|low| self.register(low));
        let is_scalar = self.word >> 24 == 0x1e;
        // 0b00 is FRINT32Z, 0b01 FRINT32X, 0b10 FRINT64Z and 0b11 FRINT64X.
        let (kind, is_double) = if is_scalar {
            (self.field(15, 2), self.field(22, 1) != 0)
        } else {
            (
                self.field(12, 1) << 1 | self.field(29, 1),
                self.field(22, 1) != 0,
            )
        };
        let (follows_mode, is_long) = (kind & 1 != 0, kind & 2 != 0);
        let bits = if is_double { 64 } else { 32 };
        // Two singles, or four and two doubles.
        let is_whole = is_double || !is_scalar && self.word & Q != 0;
        let form = if is_double { DOUBLES } else { 0 };
        let q = if is_whole { Q } else { 0 };
        let float = |opcode: u32| opcode & !Q | q | form;
        let size = (bits / 32 + 1) << 22;

        // 2 to the power of 31 or 63, which is the first number that is too large.
        let limit: u64 = match (is_double, is_long) {
            (false, false) => 0x4f00_0000,
            (false, true) => 0x5f00_0000,
            (true, false) => 0x41e0_0000_0000_0000,
            (true, true) => 0x43e0_0000_0000_0000,
        };
        let sign = 1 << (bits - 1);
        let infinity: u64 = if is_double {
            0x7ff0 << 48
        } else {
            0x7f80 << 16
        };

        let source = if is_scalar {
            self.isolate(bits, rn, 0)?
        } else {
            rn
        };
        let rounding = if follows_mode { FRINTI } else { FRINTZ };
        // Neither of the two sets FPSR.IXC.
        let rounded = self.unary(float(rounding), source)?;
        let magnitude = self.unary(float(FABS), rounded)?;
        let limits = self.constant(splat(bits, limit))?;
        let smallest = self.constant(splat(bits, limit | sign))?;
        // A comparison of integers does not set a flag. It finds NaNs as well.
        self.binary_in(CMHI | size, magnitude, limits, magnitude);
        self.binary_in(CMEQ | size, limits, rounded, smallest);
        self.binary_in(ORR, magnitude, magnitude, limits);
        let fits = magnitude;
        // FPSR.IXC for the numbers that fit, and FPSR.IOC for the others.
        let inexact = self.binary(AND, source, fits)?;
        self.unary_in(float(FRINTX), inexact, inexact);
        self.constant_in(limits, splat(bits, infinity));
        self.binary_in(BIC, limits, limits, fits);
        self.unary_in(float(FCVTZS), limits, limits);
        self.binary_in(BSL, fits, rounded, smallest);
        if is_scalar {
            self.isolate_in(bits, rd, fits, 0);
        } else {
            self.binary_in(ORR & !Q | q, rd, fits, fits);
        }
        Some(())
    }

    /// `FJCVTZS`: the low 32 bits of the integer, and Z if it is exact.
    pub(super) fn modular_conversion(&mut self) -> Option<()> {
        const FMUL: u32 = 0x1e60_0800;
        const FRINTZ: u32 = 0x1e65_c000;
        const FMSUB: u32 = 0x1f40_8000;
        const FCVTZS_LONG: u32 = 0x9e78_0000;
        const FCVTZS_WORD: u32 = 0x1e78_0000;
        const SCVTF_WORD: u32 = 0x1e62_0000;
        const FMOV_WORD: u32 = 0x1e26_0000;
        const ANDS: u32 = 0x6a00_0000;
        const ZERO: u32 = 31;
        /// 2 to the powers of 32 and -32.
        const UNIT: u64 = 0x41f0_0000_0000_0000;
        const RECIPROCAL: u64 = 0x3df0_0000_0000_0000;
        let [rd, rn] = [RD, RN].map(|low| self.register(low));
        let mut free = self.free_general.iter().copied();
        let scratch = free.next()?;
        // The flags depend on the result, even if XZR receives it.
        let rd = if rd == 31 { free.next()? } else { rd };
        let rounded = self.unary(FRINTZ, rn)?;
        // Subtract the multiples of the unit. Every step is exact, and the difference
        // of two infinities is a NaN, which becomes zero.
        let unit = self.constant(u128::from(RECIPROCAL))?;
        let multiple = self.binary(FMUL, rounded, unit)?;
        self.unary_in(FRINTZ, multiple, multiple);
        self.constant_in(unit, u128::from(UNIT));
        self.emit(FMSUB | unit << 16 | rounded << 10 | multiple << RN | rounded);
        self.emit_general(FCVTZS_LONG | rounded << RN | rd, 1 << RD);
        // This one sets FPSR.
        self.emit_general(FCVTZS_WORD | rn << RN | scratch, 1 << RD);
        // Exact numbers come back. Negative zero and denormal numbers do not.
        self.emit_general(SCVTF_WORD | rd << RN | multiple, 1 << RN);
        let size = 3 << 22;
        self.binary_in(CMEQ | size, multiple, multiple, rn);
        self.unary_in(NOT, multiple, multiple);
        self.shift_right_in(USHR, 64, multiple, multiple, 63);
        self.emit_general(FMOV_WORD | multiple << RN | scratch, 1 << RD);
        let tested = scratch << 16 | scratch << RN | ZERO;
        self.emit_general(ANDS | tested, 1 << 16 | 1 << RN);
        self.writes_flags = true;
        // The register has 32 bits.
        const MOV_WORD: u32 = 0x2a00_03e0;
        self.emit_general(MOV_WORD | rd << 16 | rd, 1 << 16 | 1 << RD);
        Some(())
    }
}
