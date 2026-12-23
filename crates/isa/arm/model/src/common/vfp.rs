//! Floating-point registers shared by AArch32 and Cortex-M, and
//! profile-specific FPSCR behavior.

use std::fmt;

/// FPSCR LEN and STRIDE fields for short-vector execution.
pub const SHORT_VECTOR_CONTROL_MASK: u32 = 0x0037_0000;

/// VFP/NEON state for ARM processor.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct VfpState {
    /// 64-bit floating-point registers (D0-D31).
    /// S registers are accessed as low/high 32 bits of D registers.
    pub dregs: [u64; 32],

    /// Floating-Point Status and Control Register.
    pub fpscr: Fpscr,

    /// Floating-Point Exception Register (VFPv3+).
    pub fpexc: u32,

    /// Base Floating-Point System ID Register storage.
    /// Guest reads apply the selected support-code subarchitecture view.
    pub fpsid: u32,

    /// Media and VFP Feature Registers.
    pub mvfr0: u32,
    pub mvfr1: u32,
    pub mvfr2: u32,
}

impl Default for VfpState {
    fn default() -> Self {
        Self {
            dregs: [0; 32],
            fpscr: Fpscr::default(),
            fpexc: 0x4000_0700, // EN defaults on; fixed profile bits10:8 read one.
            fpsid: 0x4103_3070, // Implementation ID for a VFPv3-style unit.
            // Implemented non-trapping scalar/AdvSIMD FP profile.
            mvfr0: Self::PROFILE_IDS[0],
            mvfr1: Self::PROFILE_IDS[1],
            mvfr2: Self::PROFILE_IDS[2],
        }
    }
}

impl VfpState {
    /// Implemented full-precision, non-trapping, D32 profile. The enclosing
    /// A64 PE derives both MVFR aliases from these same base capabilities.
    pub const PROFILE_IDS: [u32; 3] = rax_state::arm::identification::PROFILE_IDS;

    const ARM11_FPSID: u32 = 0x4101_20b5;
    const ARM11_MVFR0: u32 = 0x1111_1111;
    /// ARM926EJ-S optional VFP9-S VFPv2 D16 coprocessor (`ARM DDI 0274H` §3.2).
    pub const VFP9_S_FPSID: u32 = 0x4101_1090;

    /// ARM DDI 0301H Tables 20-3 and 20-5. The stored IDs describe the
    /// instruction capabilities; guest FPSID identifies RAX's synchronous
    /// support-code interface through `read_fpsid`.
    pub fn arm11() -> Self {
        Self {
            fpexc: 0,
            fpsid: Self::ARM11_FPSID,
            mvfr0: Self::ARM11_MVFR0,
            mvfr1: 0,
            mvfr2: 0,
            ..Self::default()
        }
    }

    /// ARM926EJ-S VFP9-S coprocessor (`VFPv2` D16 single/double precision, no `MVFR*`).
    pub fn vfp9_s() -> Self {
        Self {
            fpexc: 0,
            fpsid: Self::VFP9_S_FPSID,
            mvfr0: Self::ARM11_MVFR0,
            mvfr1: 0,
            mvfr2: 0,
            ..Self::default()
        }
    }

    pub fn is_arm11(&self) -> bool {
        self.fpsid & !0xf == Self::ARM11_FPSID & !0xf
            && self.mvfr0 == Self::ARM11_MVFR0
            && self.mvfr1 == 0
            && self.mvfr2 == 0
    }

    pub fn is_vfp9_s(&self) -> bool {
        self.fpsid & !0xf == Self::VFP9_S_FPSID & !0xf
            && self.mvfr0 == Self::ARM11_MVFR0
            && self.mvfr1 == 0
            && self.mvfr2 == 0
    }

    /// Guest identity for the selected scalar support-code subarchitecture.
    /// DDI0406C.d B4.1.59 reserves FPSID[22:16]=3 for a complete
    /// hardware implementation. Restricted scalar modes instead use RAX's
    /// private non-Arm subarchitecture 0x40; synchronous trapping uses 0x41.
    /// Both set bit22 as specified for support-code implementations.
    /// Keep the raw base identity and its serialized representation unchanged.
    pub fn read_fpsid(&self) -> u32 {
        if self.is_vfp9_s() {
            return self.fpsid;
        }
        let restricted =
            self.mvfr0 >> 28 == 0 || (self.mvfr1 >> 4) & 15 == 0 || self.mvfr1 & 15 == 0;
        if self.trapping_profile() {
            (self.fpsid & !0x007f_0000) | 0x0041_0000
        } else if restricted {
            (self.fpsid & !0x007f_0000) | 0x0040_0000
        } else {
            self.fpsid
        }
    }

    /// Architectural FPSCR view for the selected scalar and Advanced SIMD profile.
    pub fn read_fpscr(&self) -> u32 {
        self.fpscr.bits() & self.fpscr_mask()
    }

    /// Apply the guest-visible FPSCR write mask. Raw Fpscr helpers remain unmasked.
    pub fn write_fpscr(&mut self, value: u32) {
        self.fpscr = Fpscr::from_bits(value & self.fpscr_mask());
    }

    pub fn trapping_profile(&self) -> bool {
        (self.mvfr0 >> 12) & 15 == 1
    }

    fn has_scalar_single(&self) -> bool {
        matches!((self.mvfr0 >> 4) & 15, 1 | 2)
    }

    fn has_scalar_double(&self) -> bool {
        matches!((self.mvfr0 >> 8) & 15, 1 | 2)
    }

    pub fn has_scalar_fp(&self) -> bool {
        matches!(self.mvfr0 & 15, 1 | 2)
            && (self.has_scalar_single()
                || self.has_scalar_double()
                || (self.mvfr1 >> 24) & 15 == 3)
    }

    pub fn has_advsimd(&self) -> bool {
        self.mvfr0 & 15 == 2 && ((self.mvfr1 >> 8) & 15 == 1 || (self.mvfr1 >> 12) & 15 == 1)
    }

    pub fn fpscr_mask(&self) -> u32 {
        let scalar = self.has_scalar_fp();
        let advsimd = self.has_advsimd();
        let simd_int = advsimd && (self.mvfr1 >> 12) & 15 == 1;
        let simd_single = simd_int && (self.mvfr1 >> 16) & 15 == 1;
        let scalar_single = scalar && self.has_scalar_single();
        let scalar_double = scalar && self.has_scalar_double();
        let scalar_half = if scalar { (self.mvfr1 >> 24) & 15 } else { 0 };
        let simd_half = if simd_int { (self.mvfr1 >> 20) & 15 } else { 0 };

        // Arm DDI0406C.d B4.1.58 and DDI0487B.a G6.2.50. Select zero
        // for the unavailable fields in the standalone integer-only view.
        let mut mask = 0;
        if scalar {
            mask |= 0xf2c0_009f; // NZCV, DN, RMode and cumulative exceptions.
            if scalar_single || scalar_double {
                mask |= 1 << 24; // FZ applies to FP32 and FP64.
            }
            if (self.mvfr0 >> 24) & 15 == 1 {
                mask |= SHORT_VECTOR_CONTROL_MASK;
            }
            if self.trapping_profile() {
                mask |= 0x9f00;
            }
        }
        if advsimd {
            mask |= 1 << 27; // QC
        }
        // Pure half data processing can set exception flags independently of
        // FP32 SIMD. AHP requires a conversion with an available base precision.
        if simd_single || simd_half == 2 {
            mask |= 0x9f; // Cumulative exceptions.
        }
        if (scalar_single && matches!(scalar_half, 1..=3))
            || (scalar_double && matches!(scalar_half, 2 | 3))
            || (simd_single && matches!(simd_half, 1 | 2))
        {
            mask |= 1 << 26; // AHP
        }
        if scalar_half == 3 || simd_half == 2 {
            mask |= 1 << 19; // FZ16
        }
        mask
    }

    /// FPEXC.EN/DEX/exception flags are writable in the selected profile.
    /// TFV is status/WI, and RAO/WI when short-vector controls are RAZ.
    /// VECITR is RES1; asynchronous and remaining reserved fields are RES0.
    pub fn read_fpexc(&self) -> u32 {
        let (mask, fixed) = if self.trapping_profile() {
            (
                0x6400_009f,
                if (self.mvfr0 >> 24) & 15 == 1 {
                    0
                } else {
                    1 << 26
                },
            )
        } else {
            (0x4000_0000, 0)
        };
        (self.fpexc & mask) | fixed | 0x700
    }

    pub fn write_fpexc(&mut self, value: u32) {
        self.fpexc = if self.trapping_profile() {
            (value & 0x6000_009f) | (self.read_fpexc() & (1 << 26)) | 0x700
        } else {
            (value & 0x4000_0000) | 0x700
        };
    }

    /// Create a new VFP state.
    pub fn new() -> Self {
        Self::default()
    }

    /// Check if VFP is enabled.
    pub fn is_enabled(&self) -> bool {
        (self.fpexc & 0x4000_0000) != 0
    }

    /// Read a single-precision register (S0-S31).
    pub fn read_s(&self, reg: u8) -> f32 {
        let dreg = (reg / 2) as usize;
        let is_high = (reg & 1) != 0;
        let bits = if is_high {
            (self.dregs[dreg] >> 32) as u32
        } else {
            self.dregs[dreg] as u32
        };
        f32::from_bits(bits)
    }

    /// Write a single-precision register (S0-S31).
    pub fn write_s(&mut self, reg: u8, value: f32) {
        let dreg = (reg / 2) as usize;
        let is_high = (reg & 1) != 0;
        let bits = value.to_bits() as u64;
        if is_high {
            self.dregs[dreg] = (self.dregs[dreg] & 0xFFFF_FFFF) | (bits << 32);
        } else {
            self.dregs[dreg] = (self.dregs[dreg] & 0xFFFF_FFFF_0000_0000) | bits;
        }
    }

    /// Read a single-precision register as raw bits.
    pub fn read_s_bits(&self, reg: u8) -> u32 {
        let dreg = (reg / 2) as usize;
        let is_high = (reg & 1) != 0;
        if is_high {
            (self.dregs[dreg] >> 32) as u32
        } else {
            self.dregs[dreg] as u32
        }
    }

    /// Write a single-precision register as raw bits.
    pub fn write_s_bits(&mut self, reg: u8, bits: u32) {
        let dreg = (reg / 2) as usize;
        let is_high = (reg & 1) != 0;
        if is_high {
            self.dregs[dreg] = (self.dregs[dreg] & 0xFFFF_FFFF) | ((bits as u64) << 32);
        } else {
            self.dregs[dreg] = (self.dregs[dreg] & 0xFFFF_FFFF_0000_0000) | (bits as u64);
        }
    }

    /// Read a scalar half-precision value from the low half of an S register.
    pub fn read_h_bits(&self, reg: u8) -> u16 {
        (self.read_s_bits(reg) & 0xFFFF) as u16
    }

    /// Write a scalar half-precision value to the low half of an S register.
    pub fn write_h_bits(&mut self, reg: u8, bits: u16) {
        let old = self.read_s_bits(reg);
        self.write_s_bits(reg, (old & 0xFFFF_0000) | bits as u32);
    }

    /// Read a double-precision register (D0-D31).
    pub fn read_d(&self, reg: u8) -> f64 {
        f64::from_bits(self.dregs[reg as usize])
    }

    /// Write a double-precision register (D0-D31).
    pub fn write_d(&mut self, reg: u8, value: f64) {
        self.dregs[reg as usize] = value.to_bits();
    }

    /// Read a double-precision register as raw bits.
    pub fn read_d_bits(&self, reg: u8) -> u64 {
        self.dregs[reg as usize]
    }

    /// Write a double-precision register as raw bits.
    pub fn write_d_bits(&mut self, reg: u8, bits: u64) {
        self.dregs[reg as usize] = bits;
    }

    /// Read a quadword register (Q0-Q15) as two 64-bit values.
    pub fn read_q(&self, reg: u8) -> (u64, u64) {
        let dreg = (reg * 2) as usize;
        (self.dregs[dreg], self.dregs[dreg + 1])
    }

    /// Write a quadword register (Q0-Q15) from two 64-bit values.
    pub fn write_q(&mut self, reg: u8, low: u64, high: u64) {
        let dreg = (reg * 2) as usize;
        self.dregs[dreg] = low;
        self.dregs[dreg + 1] = high;
    }
}

impl fmt::Debug for VfpState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "VfpState {{")?;
        writeln!(f, "  FPSCR: {:08x}", self.fpscr.bits())?;
        writeln!(f, "  FPEXC: {:08x}", self.fpexc)?;
        writeln!(f, "  FPSID: {:08x}", self.read_fpsid())?;
        for i in 0..32 {
            if self.dregs[i] != 0 {
                writeln!(f, "  D{}: {:016x}", i, self.dregs[i])?;
            }
        }
        write!(f, "}}")
    }
}

/// Floating-Point Status and Control Register.
#[derive(Clone, Copy, Default, serde::Serialize, serde::Deserialize)]
pub struct Fpscr {
    /// Raw 32-bit value.
    bits: u32,
    /// Derived from the active standalone CPU at the instruction boundary.
    #[serde(skip)]
    arm11: bool,
}

impl Fpscr {
    /// Create FPSCR from raw bits.
    pub fn from_bits(bits: u32) -> Self {
        Self { bits, arm11: false }
    }

    /// Get raw bits.
    pub fn bits(&self) -> u32 {
        self.bits
    }

    pub fn is_arm11(&self) -> bool {
        self.arm11
    }

    pub fn set_arm11(&mut self, enabled: bool) {
        self.arm11 = enabled;
    }

    // DDI0301H §§20.3 and 22.5 use positive zero when an input is
    // flushed. With IDE set, the same input raises a synchronous exception
    // in the selected software profile even when gradual underflow is enabled.
    // The instruction transaction consumes IDC as the exception cause and
    // retains its prior architectural value on that exception.
    fn flush_vfp11_input(&mut self, subnormal: bool) -> bool {
        if !self.arm11 || !subnormal {
            return false;
        }
        let flush = self.fz();
        if flush || self.bits & (1 << 15) != 0 {
            self.set_idc(true);
        }
        flush
    }

    pub fn arithmetic_input_f32(&mut self, value: f32) -> u32 {
        if self.flush_vfp11_input(value.is_subnormal()) {
            0
        } else {
            value.to_bits()
        }
    }

    pub fn arithmetic_input_f64(&mut self, value: f64) -> u64 {
        if self.flush_vfp11_input(value.is_subnormal()) {
            0
        } else {
            value.to_bits()
        }
    }

    pub fn arithmetic_result(&mut self, bits: u64, mut status: u32, double: bool) -> u64 {
        const UNDERFLOW: u32 = 1 << 3;
        if self.arm11 && !self.fz() && status & UNDERFLOW != 0 {
            // DDI0301H §22.9 confirms underflow after rounding when FZ is
            // clear. The shared Arm rounder can flag a value already rounded
            // up to the minimum normal.
            let rounded_to_normal = if double {
                f64::from_bits(bits).is_normal()
            } else {
                f32::from_bits(bits as u32).is_normal()
            };
            if rounded_to_normal {
                status &= !UNDERFLOW;
            }
        }
        self.bits |= status;
        // The evaluator sets UFC without IXC when FZ flushes a tiny result
        // before rounding. Use this operation's flags, since UFC is sticky.
        if self.arm11 && self.fz() && status & UNDERFLOW != 0 {
            0
        } else {
            bits
        }
    }

    /// Negative flag.
    pub fn n(&self) -> bool {
        (self.bits & (1 << 31)) != 0
    }

    /// Zero flag.
    pub fn z(&self) -> bool {
        (self.bits & (1 << 30)) != 0
    }

    /// Carry flag.
    pub fn c(&self) -> bool {
        (self.bits & (1 << 29)) != 0
    }

    /// Overflow flag.
    pub fn v(&self) -> bool {
        (self.bits & (1 << 28)) != 0
    }

    /// Set condition flags.
    pub fn set_nzcv(&mut self, n: bool, z: bool, c: bool, v: bool) {
        self.bits = (self.bits & 0x0FFF_FFFF)
            | ((n as u32) << 31)
            | ((z as u32) << 30)
            | ((c as u32) << 29)
            | ((v as u32) << 28);
    }

    /// Cumulative saturation flag.
    pub fn qc(&self) -> bool {
        (self.bits & (1 << 27)) != 0
    }

    /// Set cumulative saturation flag.
    pub fn set_qc(&mut self, qc: bool) {
        if qc {
            self.bits |= 1 << 27;
        } else {
            self.bits &= !(1 << 27);
        }
    }

    /// Flush-to-zero mode.
    pub fn fz(&self) -> bool {
        (self.bits & (1 << 24)) != 0
    }

    /// Set flush-to-zero mode.
    pub fn set_fz(&mut self, fz: bool) {
        if fz {
            self.bits |= 1 << 24;
        } else {
            self.bits &= !(1 << 24);
        }
    }

    /// Default NaN mode.
    pub fn dn(&self) -> bool {
        (self.bits & (1 << 25)) != 0
    }

    /// Set default NaN mode.
    pub fn set_dn(&mut self, dn: bool) {
        if dn {
            self.bits |= 1 << 25;
        } else {
            self.bits &= !(1 << 25);
        }
    }

    /// Rounding mode (0=RN, 1=RP, 2=RM, 3=RZ).
    pub fn rmode(&self) -> RoundingMode {
        match (self.bits >> 22) & 3 {
            0 => RoundingMode::RoundNearest,
            1 => RoundingMode::RoundPlusInf,
            2 => RoundingMode::RoundMinusInf,
            3 => RoundingMode::RoundZero,
            _ => unreachable!(),
        }
    }

    /// Set rounding mode.
    pub fn set_rmode(&mut self, mode: RoundingMode) {
        self.bits = (self.bits & !(3 << 22)) | ((mode as u32) << 22);
    }

    /// Invalid operation cumulative flag (IOC).
    pub fn ioc(&self) -> bool {
        (self.bits & 1) != 0
    }

    /// Set invalid operation cumulative flag.
    pub fn set_ioc(&mut self, ioc: bool) {
        if ioc {
            self.bits |= 1;
        } else {
            self.bits &= !1;
        }
    }

    /// Division by zero cumulative flag (DZC).
    pub fn dzc(&self) -> bool {
        (self.bits & (1 << 1)) != 0
    }

    /// Set division by zero cumulative flag.
    pub fn set_dzc(&mut self, dzc: bool) {
        if dzc {
            self.bits |= 1 << 1;
        } else {
            self.bits &= !(1 << 1);
        }
    }

    /// Overflow cumulative flag (OFC).
    pub fn ofc(&self) -> bool {
        (self.bits & (1 << 2)) != 0
    }

    /// Set overflow cumulative flag.
    pub fn set_ofc(&mut self, ofc: bool) {
        if ofc {
            self.bits |= 1 << 2;
        } else {
            self.bits &= !(1 << 2);
        }
    }

    /// Underflow cumulative flag (UFC).
    pub fn ufc(&self) -> bool {
        (self.bits & (1 << 3)) != 0
    }

    /// Set underflow cumulative flag.
    pub fn set_ufc(&mut self, ufc: bool) {
        if ufc {
            self.bits |= 1 << 3;
        } else {
            self.bits &= !(1 << 3);
        }
    }

    /// Inexact cumulative flag (IXC).
    pub fn ixc(&self) -> bool {
        (self.bits & (1 << 4)) != 0
    }

    /// Set inexact cumulative flag.
    pub fn set_ixc(&mut self, ixc: bool) {
        if ixc {
            self.bits |= 1 << 4;
        } else {
            self.bits &= !(1 << 4);
        }
    }

    /// Input denormal cumulative flag (IDC).
    pub fn idc(&self) -> bool {
        (self.bits & (1 << 7)) != 0
    }

    /// Set input denormal cumulative flag.
    pub fn set_idc(&mut self, idc: bool) {
        if idc {
            self.bits |= 1 << 7;
        } else {
            self.bits &= !(1 << 7);
        }
    }
}

impl fmt::Debug for Fpscr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "FPSCR {{ N:{} Z:{} C:{} V:{} FZ:{} DN:{} RM:{:?} IOC:{} DZC:{} OFC:{} UFC:{} IXC:{} IDC:{} }}",
            self.n() as u8,
            self.z() as u8,
            self.c() as u8,
            self.v() as u8,
            self.fz() as u8,
            self.dn() as u8,
            self.rmode(),
            self.ioc() as u8,
            self.dzc() as u8,
            self.ofc() as u8,
            self.ufc() as u8,
            self.ixc() as u8,
            self.idc() as u8
        )
    }
}

/// IEEE 754 rounding modes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum RoundingMode {
    /// Round to nearest, ties to even.
    RoundNearest = 0,
    /// Round toward positive infinity.
    RoundPlusInf = 1,
    /// Round toward negative infinity.
    RoundMinusInf = 2,
    /// Round toward zero (truncate).
    RoundZero = 3,
    /// Round to nearest, ties away from zero.
    RoundTiesAway = 4,
}
