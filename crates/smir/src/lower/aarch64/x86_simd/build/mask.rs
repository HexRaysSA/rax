//! Opmask registers, MXCSR and feature checks.

use crate::abi::aarch64::x86_guest::X86A64ExtState;
use crate::ir::ops::{
    OpKind, SmirOp, X86OpmaskBinaryKind, X86OpmaskMoveDestination, X86OpmaskMoveSource,
    X86OpmaskOp, X86OpmaskShiftKind, X86OpmaskTestKind,
};
use crate::ir::types::{OpWidth, VReg};

use super::super::emit::{Failure, Home};
use super::super::graph::{
    Bit, Bits, File, Inline, Op, X_AND, X_BIC, X_EOR, X_ORR, ZERO_BITS, constant_bits,
};
use super::{Builder, Flags, X_ADD};

/// MXCSR status flags and the FPSR flags that collect them.
const STATUS: [(usize, usize); 6] = [(0, 0), (1, 7), (2, 1), (3, 2), (4, 3), (5, 4)];
/// The exception masks of MXCSR.
const MXCSR_MASKS: u64 = 0x1f80;
/// CR0.TS.
const CR0_TS: u64 = 1 << 3;

impl Builder {
    pub(super) fn mask_op(&mut self, op: &SmirOp) -> Inline<bool> {
        match &op.kind {
            OpKind::X86Opmask(mask) => self.opmask(mask)?,
            OpKind::X86LoadMxcsr {
                addr, requires_apx, ..
            } => {
                self.require_mxcsr_access(*requires_apx)?;
                let value = self.load_scalar(addr, 4)?;
                self.load_mxcsr(&value)?;
            }
            OpKind::X86StoreMxcsr { addr, requires_apx } => {
                self.require_mxcsr_access(*requires_apx)?;
                let control = self.ext_word(X86A64ExtState::MXCSR_OFFSET, 4);
                let fpsr = self.graph().add(Op::Fpsr, &[], File::X, 8);
                let mut status = ZERO_BITS;
                for (flag, host_flag) in STATUS {
                    status[flag] = Bit::Of(fpsr, host_flag as u8);
                }
                let value = self.combine(&control, &status, 32, X_ORR)?;
                self.store_scalar(&value, addr, 4)?;
            }
            OpKind::X86RequireApx => {
                self.require_set(X86A64ExtState::FEATURES_OFFSET, X86A64ExtState::FEATURE_APX)?;
            }
            OpKind::X86RequireSse4a => {
                const CR0_EM: u64 = 1 << 2;
                const CR4_OSFXSR: u64 = 1 << 9;
                self.require_set(
                    X86A64ExtState::FEATURES_OFFSET,
                    X86A64ExtState::FEATURE_SSE4A,
                )?;
                self.require_clear(X86A64ExtState::CR0_OFFSET, CR0_EM | CR0_TS)?;
                self.require_set(X86A64ExtState::CR4_OFFSET, CR4_OSFXSR)?;
            }
            OpKind::X86RequireXop => {
                const CR0_PE: u64 = 1;
                const CR4_OSXSAVE: u64 = 1 << 18;
                const RFLAGS_VM: u64 = 1 << 17;
                self.require_set(X86A64ExtState::FEATURES_OFFSET, X86A64ExtState::FEATURE_XOP)?;
                self.require_set(X86A64ExtState::CR0_OFFSET, CR0_PE)?;
                self.require_clear(X86A64ExtState::CR0_OFFSET, CR0_TS)?;
                self.require_set(X86A64ExtState::CR4_OFFSET, CR4_OSXSAVE)?;
                self.require_set(X86A64ExtState::XCR0_OFFSET, 0b110)?;
                self.require_clear(X86A64ExtState::RFLAGS_OFFSET, RFLAGS_VM)?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// A field of the extension state with its initial value.
    pub(super) fn ext_word(&mut self, offset: i32, bytes: u8) -> Bits {
        let op = Op::ExtWord {
            offset: offset as u16,
            bytes,
        };
        let id = self.graph().add(op, &[], File::X, bytes);
        self.graph().bits(id)
    }

    /// Leave the instruction unless all `bits` of the field are set.
    fn require_set(&mut self, offset: i32, bits: u64) -> Inline<()> {
        let value = self.ext_word(offset, 8);
        let wanted = constant_bits(bits);
        let present = self.combine(&value, &wanted, 64, X_AND)?;
        let missing = self.combine(&present, &wanted, 64, X_EOR)?;
        let missing = self.graph().scalar(&missing)?;
        self.p.guards.push((missing, Failure::Exit));
        Ok(())
    }

    /// Leave the instruction if any of `bits` of CR0 is set, unless the code
    /// runs only while CR0.EM and CR0.TS are clear.
    pub(super) fn require_x87_enabled(&mut self, bits: u64) -> Inline<()> {
        if self.x87_enabled {
            return Ok(());
        }
        self.require_clear(X86A64ExtState::CR0_OFFSET, bits)
    }

    /// Leave the instruction if any of `bits` of the field is set.
    fn require_clear(&mut self, offset: i32, bits: u64) -> Inline<()> {
        let value = self.ext_word(offset, 8);
        let present = self.combine(&value, &constant_bits(bits), 64, X_AND)?;
        let present = self.graph().scalar(&present)?;
        self.p.guards.push((present, Failure::Exit));
        Ok(())
    }

    // ---------------------------------------------------------------------
    // MXCSR
    // ---------------------------------------------------------------------

    fn require_mxcsr_access(&mut self, requires_apx: bool) -> Inline<()> {
        if requires_apx {
            self.require_set(X86A64ExtState::FEATURES_OFFSET, X86A64ExtState::FEATURE_APX)?;
        }
        self.require_x87_enabled(CR0_TS)
    }

    /// Set MXCSR and the host registers that depend on it.
    fn load_mxcsr(&mut self, value: &Bits) -> Inline<()> {
        let mxcsr = self.graph().scalar(value)?;
        let value = &self.graph().bits(mxcsr);
        // Reserved bits raise #GP. Code that relies on masked exceptions cannot
        // continue after one has been unmasked.
        let mut reserved = *value;
        reserved[..16].fill(Bit::Const(false));
        let reserved = self.graph().scalar(&reserved)?;
        self.p.checks.push((reserved, Failure::Exit));
        if !self.exact_fp {
            let masks = constant_bits(MXCSR_MASKS);
            let unmasked = self.combine(&masks, value, 64, X_BIC)?;
            let unmasked = self.graph().scalar(&unmasked)?;
            self.p.checks.push((unmasked, Failure::Exit));
        }

        // See `mxcsr_to_fpcr`.
        let mut fpcr = ZERO_BITS;
        fpcr[22] = value[14];
        fpcr[23] = value[13];
        if self.features.afp {
            fpcr[0] = value[6];
            fpcr[1] = Bit::Const(true);
            fpcr[2] = Bit::Const(true);
            fpcr[24] = value[15];
        }
        let fpcr = self.graph().scalar(&fpcr)?;
        let fpsr = self.graph().imm(0);
        let home = Home::ExtWord {
            offset: X86A64ExtState::MXCSR_OFFSET as u16,
            bytes: 4,
        };
        self.p
            .outputs
            .extend([(home, mxcsr), (Home::Fpcr, fpcr), (Home::Fpsr, fpsr)]);
        Ok(())
    }

    // ---------------------------------------------------------------------
    // Opmask registers
    // ---------------------------------------------------------------------

    fn opmask(&mut self, mask: &X86OpmaskOp) -> Inline<()> {
        let width = mask.width();
        let count = width.bits() as usize;
        match mask {
            X86OpmaskOp::MoveToMask { dst, src, .. } => {
                let value = match src {
                    X86OpmaskMoveSource::Mask(src) | X86OpmaskMoveSource::Gpr(src) => {
                        self.read_scalar(*src)?
                    }
                    X86OpmaskMoveSource::Memory(addr) => {
                        self.load_scalar(addr, width.bits() / 8)?
                    }
                };
                self.write_mask(*dst, &value, count)?;
            }
            X86OpmaskOp::MoveFromMask { dst, src, .. } => {
                let value = self.read_scalar(*src)?;
                match dst {
                    X86OpmaskMoveDestination::Gpr(dst) => self.write_mask(*dst, &value, count)?,
                    X86OpmaskMoveDestination::Memory(addr) => {
                        self.store_scalar(&value, addr, width.bits() / 8)?;
                    }
                }
            }
            X86OpmaskOp::Not { dst, src, .. } => {
                let value = self.read_scalar(*src)?;
                let value = self.combine(&value, &constant_bits(u64::MAX), count, X_EOR)?;
                self.write_mask(*dst, &value, count)?;
            }
            X86OpmaskOp::Binary {
                kind,
                dst,
                src1,
                src2,
                ..
            } => {
                let left = self.read_scalar(*src1)?;
                let right = self.read_scalar(*src2)?;
                let value = match kind {
                    X86OpmaskBinaryKind::And => self.combine(&left, &right, count, X_AND)?,
                    X86OpmaskBinaryKind::AndNot => self.combine(&right, &left, count, X_BIC)?,
                    X86OpmaskBinaryKind::Or => self.combine(&left, &right, count, X_ORR)?,
                    X86OpmaskBinaryKind::Xor => self.combine(&left, &right, count, X_EOR)?,
                    X86OpmaskBinaryKind::Xnor => {
                        let different = self.combine(&left, &right, count, X_EOR)?;
                        self.combine(&different, &constant_bits(u64::MAX), count, X_EOR)?
                    }
                    X86OpmaskBinaryKind::Add => {
                        let left = self.graph().scalar(&left)?;
                        let right = self.graph().scalar(&right)?;
                        let sum = self.graph().x3(X_ADD, left, right);
                        self.graph().bits(sum)
                    }
                };
                self.write_mask(*dst, &value, count)?;
            }
            X86OpmaskOp::Unpack {
                dst, src1, src2, ..
            } => {
                let high = self.read_scalar(*src1)?;
                let mut value = self.read_scalar(*src2)?;
                value[count / 2..count].copy_from_slice(&high[..count / 2]);
                self.write_mask(*dst, &value, count)?;
            }
            X86OpmaskOp::Shift {
                kind,
                dst,
                src,
                count: amount,
                ..
            } => {
                let source = self.read_scalar(*src)?;
                let amount = usize::from(*amount);
                let mut value = ZERO_BITS;
                for (bit, value) in value[..count].iter_mut().enumerate() {
                    match kind {
                        X86OpmaskShiftKind::Left if bit >= amount => *value = source[bit - amount],
                        X86OpmaskShiftKind::Right if bit + amount < count => {
                            *value = source[bit + amount];
                        }
                        _ => {}
                    }
                }
                self.write_mask(*dst, &value, count)?;
            }
            X86OpmaskOp::Test {
                kind, src1, src2, ..
            } => {
                let left = self.read_scalar(*src1)?;
                let right = self.read_scalar(*src2)?;
                let (zero, carry) = match kind {
                    X86OpmaskTestKind::And => (
                        self.combine(&left, &right, count, X_AND)?,
                        self.combine(&right, &left, count, X_BIC)?,
                    ),
                    X86OpmaskTestKind::Or => {
                        let value = self.combine(&left, &right, count, X_ORR)?;
                        let clear = self.combine(&value, &constant_bits(u64::MAX), count, X_EOR)?;
                        (value, clear)
                    }
                };
                let none = Bit::Const(false);
                let (zero, carry) = (self.all_clear(&zero)?, self.all_clear(&carry)?);
                self.flags = Flags::Known([carry, none, none, zero, none, none]);
            }
        }
        Ok(())
    }

    /// The bit that is set if no bit of `value` is set.
    pub(super) fn all_clear(&mut self, value: &Bits) -> Inline<Bit> {
        if *value == ZERO_BITS {
            return Ok(Bit::Const(true));
        }
        if value.contains(&Bit::Const(true)) {
            return Ok(Bit::Const(false));
        }
        let id = self.graph().scalar(value)?;
        Ok(self.graph().is_zero(id))
    }

    /// Write the low `count` bits and clear the others.
    pub(super) fn write_mask(&mut self, dst: VReg, value: &Bits, count: usize) -> Inline<()> {
        let mut value = *value;
        value[count..].fill(Bit::Const(false));
        self.write_scalar(dst, &value, OpWidth::W64)
    }
}
