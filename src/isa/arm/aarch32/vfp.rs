//! ARM VFP (Vector Floating Point) and NEON SIMD support.
//!
//! This module provides floating-point execution support for ARM processors,
//! including:
//! - VFPv2/VFPv3/VFPv4 scalar floating-point operations
//! - Basic NEON SIMD operations
//! - Floating-point state management (FPSCR, registers)
//!
//! # Register Organization
//!
//! VFP/NEON registers are aliased:
//! - S0-S31: 32-bit single-precision registers
//! - D0-D31: 64-bit double-precision registers (D0 = {S1, S0}, D1 = {S3, S2}, etc.)
//! - Q0-Q15: 128-bit quadword registers (Q0 = {D1, D0}, Q1 = {D3, D2}, etc.)
//!
//! # FPSCR (Floating-Point Status and Control Register)
//!
//! - Bits 31-28: N, Z, C, V condition flags
//! - Bit 27: QC (cumulative saturation)
//! - Bit 26: AHP (alternative half-precision format for conversions)
//! - Bit 25: DN (default NaN)
//! - Bit 24: FZ (flush-to-zero mode)
//! - Bits 23-22: Rounding mode
//! - Bits 21-20: Stride; bits 18-16: Len (deprecated short-vector controls)
//! - Bit 19: FZ16 (half-precision flushing, where implemented)
//! - Bit 15: IDE; bits 12-8: IXE, UFE, OFE, DZE, IOE (exception enables)
//! - Bit 7: IDC; bits 4-0: IXC, UFC, OFC, DZC, IOC (cumulative status)

use std::fmt;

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
    pub(crate) const PROFILE_IDS: [u32; 3] = rax_state::arm::identification::PROFILE_IDS;

    const ARM11_FPSID: u32 = 0x4101_20b5;
    const ARM11_MVFR0: u32 = 0x1111_1111;
    /// ARM926EJ-S optional VFP9-S VFPv2 D16 coprocessor (`ARM DDI 0274H` §3.2).
    pub const VFP9_S_FPSID: u32 = 0x4101_1090;

    /// ARM DDI 0301H Tables 20-3 and 20-5. The stored IDs describe the
    /// instruction capabilities; guest FPSID identifies RAX's synchronous
    /// support-code interface through `read_fpsid`.
    pub(super) fn arm11() -> Self {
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

    pub(super) fn is_arm11(&self) -> bool {
        self.fpsid & !0xf == Self::ARM11_FPSID & !0xf
            && self.mvfr0 == Self::ARM11_MVFR0
            && self.mvfr1 == 0
            && self.mvfr2 == 0
    }

    pub(crate) fn is_vfp9_s(&self) -> bool {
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
    pub(crate) fn read_fpsid(&self) -> u32 {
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
    pub(crate) fn read_fpscr(&self) -> u32 {
        self.fpscr.bits() & self.fpscr_mask()
    }

    /// Apply the guest-visible FPSCR write mask. Raw Fpscr helpers remain unmasked.
    pub(crate) fn write_fpscr(&mut self, value: u32) {
        self.fpscr = Fpscr::from_bits(value & self.fpscr_mask());
    }

    pub(crate) fn trapping_profile(&self) -> bool {
        (self.mvfr0 >> 12) & 15 == 1
    }

    fn has_scalar_single(&self) -> bool {
        matches!((self.mvfr0 >> 4) & 15, 1 | 2)
    }

    fn has_scalar_double(&self) -> bool {
        matches!((self.mvfr0 >> 8) & 15, 1 | 2)
    }

    pub(super) fn has_scalar_fp(&self) -> bool {
        matches!(self.mvfr0 & 15, 1 | 2)
            && (self.has_scalar_single()
                || self.has_scalar_double()
                || (self.mvfr1 >> 24) & 15 == 3)
    }

    pub(super) fn has_advsimd(&self) -> bool {
        self.mvfr0 & 15 == 2 && ((self.mvfr1 >> 8) & 15 == 1 || (self.mvfr1 >> 12) & 15 == 1)
    }

    pub(in crate::isa::arm) fn fpscr_mask(&self) -> u32 {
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
                mask |= super::short_vectors::CONTROL_MASK;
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
    pub(crate) fn read_fpexc(&self) -> u32 {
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

    pub(crate) fn write_fpexc(&mut self, value: u32) {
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

    pub(super) fn set_arm11(&mut self, enabled: bool) {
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

    fn arithmetic_input_f32(&mut self, value: f32) -> u32 {
        if self.flush_vfp11_input(value.is_subnormal()) {
            0
        } else {
            value.to_bits()
        }
    }

    fn arithmetic_input_f64(&mut self, value: f64) -> u64 {
        if self.flush_vfp11_input(value.is_subnormal()) {
            0
        } else {
            value.to_bits()
        }
    }

    fn arithmetic_result(&mut self, bits: u64, mut status: u32, double: bool) -> u64 {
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

/// VFP data type for operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VfpDataType {
    /// 32-bit single precision.
    F32,
    /// 64-bit double precision.
    F64,
}

// =============================================================================
// VFP Execution Helpers
// =============================================================================

mod arithmetic;
mod half;
mod half_conversion;
mod half_integer;
pub use arithmetic::*;
pub use half_conversion::*;
pub use half_integer::*;
mod fused;
mod fused_long;
pub use fused::*;
pub use fused_long::*;
mod selection;
pub use selection::*;
mod reciprocal;
pub use reciprocal::*;
mod rounding;
pub use rounding::{vrint_f32, vrint_f64};
mod integer;
pub use integer::*;
mod precision;
pub use precision::{vcvt_f32_f64, vcvt_f64_f32, vcvt_f64_f32_with_fpscr};

mod nonfused;
pub use nonfused::*;

/// Compare half-precision values, updating FPSCR flags.
pub fn vcmp_f16_bits(a: u16, b: u16, fpscr: &mut Fpscr) {
    vcmp_f16_bits_with_exception(a, b, false, fpscr);
}

/// Compare half-precision values, optionally signaling invalid operation for any NaN.
pub fn vcmp_f16_bits_with_exception(a: u16, b: u16, signal_all_nans: bool, fpscr: &mut Fpscr) {
    half::compare(a, b, signal_all_nans, fpscr);
}

/// Compare single-precision value with zero.
pub fn vcmpz_f32(a: f32, fpscr: &mut Fpscr) {
    vcmp_f32(a, 0.0, fpscr);
}

/// Compare double-precision value with zero.
pub fn vcmpz_f64(a: f64, fpscr: &mut Fpscr) {
    vcmp_f64(a, 0.0, fpscr);
}

fn is_snan_f32(value: f32) -> bool {
    let bits = value.to_bits();
    (bits & 0x7F80_0000) == 0x7F80_0000 && (bits & 0x007F_FFFF) != 0 && (bits & 0x0040_0000) == 0
}

fn is_snan_f64(value: f64) -> bool {
    let bits = value.to_bits();
    (bits & 0x7FF0_0000_0000_0000) == 0x7FF0_0000_0000_0000
        && (bits & 0x000F_FFFF_FFFF_FFFF) != 0
        && (bits & 0x0008_0000_0000_0000) == 0
}

/// Round half-precision bits to an integral half-precision floating-point value.
pub fn vrint_f16_bits(bits: u16, mode: RoundingMode, exact: bool, fpscr: &mut Fpscr) -> u16 {
    half::round_integral(bits, mode, exact, fpscr)
}

/// Expand an 8-bit VFP immediate to a single-precision bit pattern.
pub fn vfp_expand_imm_f32(imm8: u8) -> u32 {
    let imm8 = imm8 as u32;
    let sign = (imm8 >> 7) & 1;
    let b6 = (imm8 >> 6) & 1;
    let exp = ((!b6 & 1) << 7) | ((if b6 != 0 { 0b11111 } else { 0 }) << 2) | ((imm8 >> 4) & 0x3);
    let mant = (imm8 & 0xF) << 19;
    (sign << 31) | (exp << 23) | mant
}

/// Expand an 8-bit VFP immediate to a half-precision bit pattern.
pub fn vfp_expand_imm_f16(imm8: u8) -> u16 {
    let imm8 = imm8 as u16;
    let sign = (imm8 >> 7) & 1;
    let b6 = (imm8 >> 6) & 1;
    let exp = ((!b6 & 1) << 4) | ((if b6 != 0 { 0b11 } else { 0 }) << 2) | ((imm8 >> 4) & 0x3);
    let mant = (imm8 & 0xF) << 6;
    (sign << 15) | (exp << 10) | mant
}

/// Expand an 8-bit VFP immediate to a double-precision bit pattern.
pub fn vfp_expand_imm_f64(imm8: u8) -> u64 {
    let imm8 = imm8 as u64;
    let sign = (imm8 >> 7) & 1;
    let b6 = (imm8 >> 6) & 1;
    let exp = ((!b6 & 1) << 10) | ((if b6 != 0 { 0xFF } else { 0 }) << 2) | ((imm8 >> 4) & 0x3);
    let mant = (imm8 & 0xF) << 48;
    (sign << 63) | (exp << 52) | mant
}

/// Update FPSCR exception flags after a single-precision operation.
fn update_fpscr_after_op(result: f32, fpscr: &mut Fpscr) {
    if result.is_nan() {
        fpscr.set_ioc(true);
    }
    if result.is_infinite() {
        fpscr.set_ofc(true);
    }
    // Note: Proper underflow/inexact detection requires more sophisticated
    // tracking than Rust's f32/f64 types provide. This is a simplified version.
}

/// Update FPSCR exception flags after a double-precision operation.
fn update_fpscr_after_op_f64(result: f64, fpscr: &mut Fpscr) {
    if result.is_nan() {
        fpscr.set_ioc(true);
    }
    if result.is_infinite() {
        fpscr.set_ofc(true);
    }
}

// =============================================================================
// NEON SIMD Operations
// =============================================================================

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

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vfp_state_s_registers() {
        let mut vfp = VfpState::new();

        // Write to S0 (low half of D0)
        vfp.write_s(0, 1.5);
        assert_eq!(vfp.read_s(0), 1.5);

        // Write to S1 (high half of D0)
        vfp.write_s(1, 2.5);
        assert_eq!(vfp.read_s(1), 2.5);

        // S0 should be unchanged
        assert_eq!(vfp.read_s(0), 1.5);
    }

    #[test]
    fn test_vfp_state_d_registers() {
        let mut vfp = VfpState::new();

        vfp.write_d(0, std::f64::consts::PI);
        assert_eq!(vfp.read_d(0), std::f64::consts::PI);

        vfp.write_d(15, -std::f64::consts::E);
        assert_eq!(vfp.read_d(15), -std::f64::consts::E);
    }

    #[test]
    fn test_vfp_state_q_registers() {
        let mut vfp = VfpState::new();

        vfp.write_q(0, 0x1234_5678_9ABC_DEF0, 0xFEDC_BA98_7654_3210);
        let (low, high) = vfp.read_q(0);
        assert_eq!(low, 0x1234_5678_9ABC_DEF0);
        assert_eq!(high, 0xFEDC_BA98_7654_3210);
    }

    #[test]
    fn test_fpscr_flags() {
        let mut fpscr = Fpscr::default();

        fpscr.set_nzcv(true, false, true, false);
        assert!(fpscr.n());
        assert!(!fpscr.z());
        assert!(fpscr.c());
        assert!(!fpscr.v());

        fpscr.set_nzcv(false, true, false, true);
        assert!(!fpscr.n());
        assert!(fpscr.z());
        assert!(!fpscr.c());
        assert!(fpscr.v());
    }

    #[test]
    fn test_fpscr_rounding_mode() {
        let mut fpscr = Fpscr::default();

        fpscr.set_rmode(RoundingMode::RoundZero);
        assert_eq!(fpscr.rmode(), RoundingMode::RoundZero);

        fpscr.set_rmode(RoundingMode::RoundPlusInf);
        assert_eq!(fpscr.rmode(), RoundingMode::RoundPlusInf);
    }

    #[test]
    fn test_vadd_f32() {
        let mut fpscr = Fpscr::default();
        assert_eq!(vadd_f32(1.0, 2.0, &mut fpscr), 3.0);
        assert_eq!(vadd_f32(-1.5, 2.5, &mut fpscr), 1.0);
    }

    #[test]
    fn test_vsub_f32() {
        let mut fpscr = Fpscr::default();
        assert_eq!(vsub_f32(5.0, 3.0, &mut fpscr), 2.0);
        assert_eq!(vsub_f32(1.0, 2.0, &mut fpscr), -1.0);
    }

    #[test]
    fn test_vmul_f32() {
        let mut fpscr = Fpscr::default();
        assert_eq!(vmul_f32(3.0, 4.0, &mut fpscr), 12.0);
        assert_eq!(vmul_f32(-2.0, 3.0, &mut fpscr), -6.0);
    }

    #[test]
    fn test_vdiv_f32() {
        let mut fpscr = Fpscr::default();
        assert_eq!(vdiv_f32(10.0, 2.0, &mut fpscr), 5.0);
        assert!(!fpscr.dzc());

        // Division by zero
        let _ = vdiv_f32(1.0, 0.0, &mut fpscr);
        assert!(fpscr.dzc());
    }

    #[test]
    fn test_vcmp_f32() {
        let mut fpscr = Fpscr::default();

        // Equal
        vcmp_f32(1.0, 1.0, &mut fpscr);
        assert!(fpscr.z());
        assert!(fpscr.c());
        assert!(!fpscr.n());
        assert!(!fpscr.v());

        // Less than
        vcmp_f32(1.0, 2.0, &mut fpscr);
        assert!(!fpscr.z());
        assert!(!fpscr.c());
        assert!(fpscr.n());
        assert!(!fpscr.v());

        // Greater than
        vcmp_f32(3.0, 2.0, &mut fpscr);
        assert!(!fpscr.z());
        assert!(fpscr.c());
        assert!(!fpscr.n());
        assert!(!fpscr.v());

        // NaN
        vcmp_f32(f32::NAN, 1.0, &mut fpscr);
        assert!(!fpscr.z());
        assert!(fpscr.c());
        assert!(!fpscr.n());
        assert!(fpscr.v());
    }

    #[test]
    fn test_vcvt_f32_s32() {
        assert_eq!(vcvt_f32_s32(42), 42.0);
        assert_eq!(vcvt_f32_s32(-100), -100.0);
    }

    #[test]
    fn test_vcvt_s32_f32() {
        let mut fpscr = Fpscr::default();
        assert_eq!(vcvt_s32_f32(42.7, &mut fpscr), 42);
        assert_eq!(vcvt_s32_f32(-3.9, &mut fpscr), -3);
    }

    #[test]
    fn test_neon_vadd_i() {
        // 8-bit elements
        let a = 0x0102030405060708u64;
        let b = 0x0101010101010101u64;
        let result = vadd_i(a, b, NeonSize::B8);
        assert_eq!(result, 0x0203040506070809u64);

        // 32-bit elements
        let a = 0x0000000100000002u64;
        let b = 0x0000000300000004u64;
        let result = vadd_i(a, b, NeonSize::S32);
        assert_eq!(result, 0x0000000400000006u64);
    }

    #[test]
    fn test_neon_bitwise() {
        let a = 0xFFFF_0000_FFFF_0000u64;
        let b = 0xFF00_FF00_FF00_FF00u64;

        assert_eq!(vand(a, b), 0xFF00_0000_FF00_0000u64);
        assert_eq!(vorr(a, b), 0xFFFF_FF00_FFFF_FF00u64);
        assert_eq!(veor(a, b), 0x00FF_FF00_00FF_FF00u64);
        assert_eq!(vbic(a, b), 0x00FF_0000_00FF_0000u64);
    }

    #[test]
    fn test_vdup() {
        // Duplicate byte
        let result = vdup(0x42, NeonSize::B8);
        assert_eq!(result, 0x4242_4242_4242_4242u64);

        // Duplicate halfword
        let result = vdup(0x1234, NeonSize::H16);
        assert_eq!(result, 0x1234_1234_1234_1234u64);

        // Duplicate word
        let result = vdup(0xDEAD_BEEF, NeonSize::S32);
        assert_eq!(result, 0xDEAD_BEEF_DEAD_BEEFu64);
    }
}
