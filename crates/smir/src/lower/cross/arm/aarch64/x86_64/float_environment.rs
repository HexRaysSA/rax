//! FPCR, and the MXCSR with which native code computes.
//!
//! Inline code is for one value of FPCR. With [`Aarch64X86_64Lowerer::set_fpcr`]
//! that is the value the function runs with, and an instruction that changes it
//! has to end the function. Otherwise it is the reset value, and the code tests
//! FPCR before it computes.
//!
//! MXCSR has the same rounding modes. FPCR.FZ needs more than MXCSR.FTZ:
//!
//! - A subnormal operand counts as zero and is reported in FPSR.IDC. Native code
//!   computes with the number itself and records a denormal operand.
//! - A result that is subnormal before rounding becomes zero, which is reported
//!   as an underflow only. MXCSR.FTZ also records an inexact result.
//! - A division of a subnormal number by zero is a division of two zeros. The
//!   host records only a division by zero.
//!
//! So no operation leaves one of these three exceptions in MXCSR. The code reads
//! MXCSR before and after an operation. If one of them is new, it restores the
//! old MXCSR and lets the callback compute.

use crate::ir::types::{DispSize, OpWidth};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;
use crate::lower::x86_64::X86Cond;

use super::asm::{CMP, CMP_UNORDERED, UCOMIS, X3};
use super::float::{Extent, FloatShape};
use super::float_convert::{DOWN, NEAREST, TRUNCATE, UP};
use super::{A64_FPCR_OFFSET, Aarch64X86_64Lowerer, STATE};

/// MXCSR for the reset value of FPCR: every exception masked and none recorded,
/// results rounded to nearest, subnormal numbers kept. Callbacks run with it.
const DEFAULT_MXCSR: u32 = 0x1F80;
/// The rounding mode in MXCSR has the values of the immediate of ROUNDPS.
const MXCSR_ROUNDING_SHIFT: u32 = 13;
const MXCSR_FLUSH_TO_ZERO: u32 = 1 << 15;
/// A denormal operand, a division by zero or an underflow in MXCSR.
const MXCSR_SUBNORMAL: i64 = 0x16;

/// MXCSR for rounding as the immediate `mode` of ROUNDPS says, with every
/// exception masked.
pub(super) fn rounding_mxcsr(mode: u8) -> u32 {
    DEFAULT_MXCSR | u32::from(mode) << MXCSR_ROUNDING_SHIFT
}

const FPCR_ROUNDING_SHIFT: u32 = 22;
const FPCR_FLUSH_TO_ZERO: u32 = 1 << 24;
const FPCR_DEFAULT_NAN: u32 = 1 << 25;
/// FZ16 and AHP, which change the arithmetic and the format of halves.
const FPCR_HALF: u32 = 1 << 19 | 1 << 26;
/// The fields that inline code supports: AHP, DN, FZ, RMode and FZ16. FIZ, AH and
/// NEP in bits 0 to 2 and the trap enables in bits 8 to 15 are not among them.
const FPCR_SUPPORTED: u32 = 0x07C8_0000;

/// The value of FPCR that inline code is for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct FloatControls {
    fpcr: u32,
    /// Whether FPCR has that value without a test.
    known: bool,
}

impl FloatControls {
    /// The controls of a function that runs with `fpcr`.
    pub(super) fn known(fpcr: u32) -> Self {
        if fpcr & !FPCR_SUPPORTED == 0 {
            Self { fpcr, known: true }
        } else {
            Self::default()
        }
    }

    /// The value to compile with if the function itself changes FPCR.
    pub(super) fn forget(&mut self) {
        *self = Self::default();
    }

    /// The rounding mode in the immediate operand of ROUNDPS.
    pub(super) fn rounding(self) -> u8 {
        match self.fpcr >> FPCR_ROUNDING_SHIFT & 3 {
            0 => NEAREST,
            1 => UP,
            2 => DOWN,
            _ => TRUNCATE,
        }
    }

    /// Whether subnormal words and doublewords count as zeros.
    pub(super) fn flushes(self) -> bool {
        self.fpcr & FPCR_FLUSH_TO_ZERO != 0
    }

    /// Whether every result that is a NaN is the default NaN.
    fn has_default_nans(self) -> bool {
        self.fpcr & FPCR_DEFAULT_NAN != 0
    }

    /// Whether halves have the IEEE format and keep subnormal numbers, as they do
    /// for instructions of the host.
    pub(super) fn has_ieee_halves(self) -> bool {
        self.fpcr & FPCR_HALF == 0
    }

    /// Whether FPCR has its reset value, apart from DN.
    pub(super) fn is_default(self) -> bool {
        self.mxcsr() == DEFAULT_MXCSR && self.has_ieee_halves()
    }

    fn mxcsr(self) -> u32 {
        let flush = if self.flushes() {
            MXCSR_FLUSH_TO_ZERO
        } else {
            0
        };
        rounding_mxcsr(self.rounding()) | flush
    }
}

impl Aarch64X86_64Lowerer {
    /// The function runs with this value of FPCR, whatever it contains, and ends
    /// before the first instruction with another one.
    pub fn set_fpcr(&mut self, fpcr: u32) {
        self.controls = FloatControls::known(fpcr);
    }

    /// `ldmxcsr` of the value for inline code, without exceptions.
    pub(super) fn emit_load_controls(&mut self) {
        self.load_mxcsr_constant(self.controls.mxcsr());
    }

    /// Give code of the runtime the MXCSR it expects. The exceptions have been
    /// published.
    pub(super) fn emit_reset_controls(&mut self) {
        if self.uses_host_fp && self.controls.mxcsr() != DEFAULT_MXCSR {
            self.load_mxcsr_constant(DEFAULT_MXCSR);
        }
    }

    /// Start inline code that computes with the host. Returns the jumps for
    /// another value of FPCR.
    pub(super) fn begin_float(&mut self) -> Vec<usize> {
        if self.controls.flushes() {
            self.emit_store_mxcsr(self.old_mxcsr_slot());
        }
        self.emit_controls_guard()
    }

    /// [`Self::begin_float`] for a computation without subnormal numbers, which
    /// needs no [`Self::end_float`].
    pub(super) fn emit_controls_guard(&mut self) -> Vec<usize> {
        if self.controls.known {
            return Vec::new();
        }
        self.asm().emit_alu_mi_disp(
            7, // CMP
            STATE,
            A64_FPCR_OFFSET,
            DispSize::Auto,
            0,
            OpWidth::W32,
        );
        vec![self.emit_jcc_placeholder(X86Cond::Ne)]
    }

    /// Complete the computation that [`Self::begin_float`] started, before it
    /// writes a guest register. Adds a jump to `slow` that is taken if an operand
    /// or a result has to be flushed to zero. Changes RFLAGS.
    pub(super) fn end_float(&mut self, slow: &mut Vec<usize>) {
        if !self.controls.flushes() {
            return;
        }
        let slot = self.mxcsr_slot;
        self.emit_store_mxcsr(slot);
        self.asm().emit_test_mi_disp(
            PhysReg::Rbp,
            slot,
            DispSize::Auto,
            MXCSR_SUBNORMAL,
            OpWidth::W8,
        );
        slow.push(self.emit_jcc_placeholder(X86Cond::Ne));
    }

    /// Jump if an element of `operand` is a NaN whose payload the result must not
    /// have, after an instruction of the host that copies it. Other operations
    /// let the callback compute every NaN. Uses `X3` and `ACC`.
    pub(super) fn emit_payload_check(
        &mut self,
        shape: FloatShape,
        operand: PhysReg,
        slow: &mut Vec<usize>,
    ) {
        if self.controls.has_default_nans() {
            slow.extend(self.emit_unordered_check(shape, operand, operand));
        }
    }

    /// [`Self::emit_payload_check`] for the operand of an instruction that rounds to
    /// integral values. The SSE2 sequence for it returns every NaN as it is and
    /// does not report signaling ones, so without the instruction all of them jump.
    pub(super) fn emit_rounded_nan_check(
        &mut self,
        shape: FloatShape,
        operand: PhysReg,
        slow: &mut Vec<usize>,
    ) {
        if self.host.sse42 {
            self.emit_payload_check(shape, operand, slow);
        } else {
            slow.extend(self.emit_unordered_check(shape, operand, operand));
        }
    }

    /// Jump if an operand of a comparison is a NaN that could hide a subnormal
    /// number from [`Self::end_float`]. The host reports only the NaN then. Uses
    /// `X3` and `ACC`.
    pub(super) fn emit_hidden_subnormal_check(
        &mut self,
        shape: FloatShape,
        first: PhysReg,
        second: PhysReg,
        slow: &mut Vec<usize>,
    ) {
        if self.controls.flushes() {
            slow.extend(self.emit_unordered_check(shape, first, second));
        }
    }

    /// Let [`Self::end_float`] find a subnormal `source` of an instruction that
    /// rounds to integers, because those do not report it. Uses `X3`.
    pub(super) fn emit_report_subnormal(&mut self, shape: FloatShape, source: PhysReg) {
        if !self.controls.flushes() {
            return;
        }
        if shape.extent == Extent::Scalar {
            self.sse(UCOMIS.with_prefix(shape.type_prefix()), source, source);
        } else {
            let compare = CMP.with_prefix(shape.type_prefix());
            self.vector_op_imm(compare, X3, source, source, CMP_UNORDERED);
        }
    }

    /// Place the code for the jumps `slow` of a computation behind the function.
    /// It starts with the MXCSR from before the computation if that may have
    /// recorded exceptions that the operation does not have.
    pub(super) fn emit_float_cold_path(
        &mut self,
        slow: Vec<usize>,
        emit: impl FnOnce(&mut Self) -> Result<(), LowerError> + Send + 'static,
    ) {
        if !self.controls.flushes() {
            return self.emit_cold_path(slow, emit);
        }
        let old = self.old_mxcsr_slot();
        self.emit_cold_path(slow, move |s| {
            s.emit_load_mxcsr(old);
            emit(s)
        });
    }

    /// `LDMXCSR [RBP + slot]`.
    pub(super) fn emit_load_mxcsr(&mut self, slot: i32) {
        self.code.emit_bytes(&[0x0F, 0xAE]);
        self.asm().emit_modrm_mem(PhysReg::Rdx, PhysReg::Rbp, slot); // digit 2
    }

    /// The upper half of the slot for reading MXCSR.
    fn old_mxcsr_slot(&self) -> i32 {
        self.mxcsr_slot + 4
    }

    /// `STMXCSR [RBP + slot]`.
    pub(super) fn emit_store_mxcsr(&mut self, slot: i32) {
        self.code.emit_bytes(&[0x0F, 0xAE]);
        self.asm().emit_modrm_mem(PhysReg::Rbx, PhysReg::Rbp, slot); // digit 3
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounding_modes_and_flushing_go_to_mxcsr() {
        for (fpcr, rounding, mxcsr) in [
            (0, NEAREST, 0x1F80),
            (1 << 22, UP, 0x5F80),
            (2 << 22, DOWN, 0x3F80),
            (3 << 22, TRUNCATE, 0x7F80),
            (1 << 24, NEAREST, 0x9F80),
            // DN and FZ16 have no counterpart.
            (1 << 25 | 1 << 19, NEAREST, 0x1F80),
        ] {
            let controls = FloatControls::known(fpcr);
            assert!(controls.known, "{fpcr:#x}");
            assert_eq!(controls.rounding(), rounding, "{fpcr:#x}");
            assert_eq!(controls.mxcsr(), mxcsr, "{fpcr:#x}");
        }
    }

    #[test]
    fn other_fields_make_the_code_test_fpcr() {
        // FIZ, AH, NEP and the trap enable of invalid operations.
        for fpcr in [1, 2, 4, 1 << 8] {
            assert_eq!(FloatControls::known(fpcr), FloatControls::default());
        }
    }
}
