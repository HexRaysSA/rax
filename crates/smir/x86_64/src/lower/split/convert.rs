//! Conversions between elements of different sizes.

use super::emit::{
    HALF, Operand, Split, VMOVDQU_LOAD, VPAND, VPBLENDVB, VPOR, VPSHUFB, Vex, broadcast,
    compare_equal, constant, memory_operand, slot, vex,
};
use super::encoding::Evex;
use crate::{LowerError, X86_GUEST_K_OFFSET};

/// How `VPMOV` reduces an integer that the narrow element cannot hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reduction {
    Truncate,
    SignedSaturation,
    UnsignedSaturation,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// The source elements are smaller. The writemask has destination size.
    Widen { insn: Vex, exceptions: bool },
    /// 256-bit to 128-bit conversion of floating-point elements.
    Narrow { insn: Vex },
    /// `VCVTPS2PH`, whose destination is `r/m`.
    HalfPrecision,
    /// Integer narrowing, whose destination is `r/m`.
    Reduce(Reduction),
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Conversion {
    kind: Kind,
    /// Bytes per source element.
    from: u32,
    /// Bytes per destination element.
    to: u32,
}

/// Conversion that `insn` performs.
pub(super) fn conversion(insn: &Evex) -> Option<Conversion> {
    let widen = |insn, exceptions, from, to| Conversion {
        kind: Kind::Widen { insn, exceptions },
        from,
        to,
    };
    let narrow = |insn| Conversion {
        kind: Kind::Narrow { insn },
        from: 8,
        to: 4,
    };
    Some(match (insn.map, insn.pp, insn.opcode) {
        // VPMOVSX and VPMOVZX.
        (2, 1, 0x20..=0x25 | 0x30..=0x35) => {
            let (from, to) = element_sizes(insn.opcode);
            widen(vex(2, 1, insn.opcode), false, from, to)
        }
        // VPMOVUS, VPMOVS and VPMOV.
        (2, 2, 0x10..=0x15 | 0x20..=0x25 | 0x30..=0x35) => {
            let (to, from) = element_sizes(insn.opcode);
            let reduction = match insn.opcode >> 4 {
                1 => Reduction::UnsignedSaturation,
                2 => Reduction::SignedSaturation,
                _ => Reduction::Truncate,
            };
            Conversion {
                kind: Kind::Reduce(reduction),
                from,
                to,
            }
        }
        // VCVTPS2PD, VCVTDQ2PD, VCVTPH2PS.
        (1, 0, 0x5A) => widen(vex(1, 0, 0x5A), true, 4, 8),
        (1, 2, 0xE6) if !insn.w => widen(vex(1, 2, 0xE6), false, 4, 8),
        (2, 1, 0x13) => widen(vex(2, 1, 0x13), true, 2, 4),
        // VCVTPD2PS, VCVTTPD2DQ, VCVTPD2DQ.
        (1, 1, 0x5A) => narrow(vex(1, 1, 0x5A)),
        (1, 1, 0xE6) => narrow(vex(1, 1, 0xE6)),
        (1, 3, 0xE6) => narrow(vex(1, 3, 0xE6)),
        (3, 1, 0x1D) => Conversion {
            kind: Kind::HalfPrecision,
            from: 4,
            to: 2,
        },
        _ => return None,
    })
}

/// Narrow and wide element of a `VPMOV` opcode.
fn element_sizes(opcode: u8) -> (u32, u32) {
    match opcode & 15 {
        0 => (1, 2),
        1 => (1, 4),
        2 => (1, 8),
        3 => (2, 4),
        4 => (2, 8),
        _ => (4, 8),
    }
}

impl Conversion {
    /// Whether the result goes to `r/m`.
    pub(super) fn writes_operand(&self) -> bool {
        matches!(self.kind, Kind::HalfPrecision | Kind::Reduce(_))
    }

    /// Whether the conversion can raise a floating-point exception.
    pub(super) fn raises_exceptions(&self) -> bool {
        match self.kind {
            Kind::Widen { exceptions, .. } => exceptions,
            Kind::Narrow { .. } | Kind::HalfPrecision => true,
            Kind::Reduce(_) => false,
        }
    }

    /// Bytes of the memory operand.
    pub(super) fn memory_bytes(&self, insn: &Evex) -> u32 {
        match self.kind {
            _ if insn.b => self.from,
            Kind::Widen { .. } => insn.vector_bytes() * self.from / self.to,
            Kind::Narrow { .. } => insn.vector_bytes(),
            Kind::HalfPrecision | Kind::Reduce(_) => self.result_bytes(insn),
        }
    }

    /// Bytes per destination element.
    pub(super) fn element(&self) -> u32 {
        self.to
    }

    /// Bytes of a result that is smaller than the vector length.
    fn result_bytes(&self, insn: &Evex) -> u32 {
        insn.vector_bytes() * self.to / self.from
    }
}

impl Split<'_> {
    pub(super) fn convert(&mut self, conversion: Conversion) -> Result<(), LowerError> {
        match conversion.kind {
            Kind::Widen { insn, exceptions } => self.widen(conversion, insn, exceptions),
            Kind::Narrow { insn } => {
                let result = self.narrow(insn)?;
                let bytes = conversion.result_bytes(&self.insn);
                let destination = self.insn.reg;
                self.commit_narrow(destination, result, bytes, conversion.to)
            }
            Kind::HalfPrecision | Kind::Reduce(_) => {
                let bytes = conversion.result_bytes(&self.insn);
                let result = match conversion.kind {
                    Kind::Reduce(reduction) => self.reduce(conversion, reduction)?,
                    _ => self.half_precision()?,
                };
                if self.insn.memory {
                    self.stage_memory(result, bytes);
                    return Ok(());
                }
                let destination = self.insn.rm;
                self.commit_narrow(destination, result, bytes, conversion.to)
            }
        }
    }

    fn widen(
        &mut self,
        conversion: Conversion,
        insn: Vex,
        exceptions: bool,
    ) -> Result<(), LowerError> {
        let Conversion { from, to, .. } = conversion;
        let overrides = self.insn.overrides_mxcsr();
        if overrides {
            self.override_mxcsr(None)?;
        }
        let part = HALF * from as i32 / to as i32;
        let repeated = if self.insn.memory && self.insn.b {
            Some(self.second(from)?[0])
        } else {
            None
        };
        let long = self.long();
        self.all_halves(to, |split, half| {
            let value = split.temporary()?;
            split.scoped(|split| {
                let offset = half as i32 * part;
                let mut source = match repeated {
                    Some(repeated) => repeated,
                    None if split.insn.memory => memory_operand(offset),
                    None if split.insn.rm >= 16 => Operand::State(slot(split.insn.rm) + offset),
                    None => split.upper_part(split.insn.rm, offset)?,
                };
                if exceptions && split.insn.mask != 0 {
                    // The bits of the unselected elements must not raise
                    // exceptions. The loaded bytes can exceed the operand, but
                    // stay within the slot of the register or the transfer.
                    let first = half as u32 * HALF as u32 / to;
                    let selected = split.expand_bits(split.insn.mask, first, from)?;
                    let kept = split.temporary()?;
                    if let Operand::State(offset) = source {
                        let loaded = split.temporary()?;
                        split.op(VMOVDQU_LOAD, false, loaded, 0, Operand::State(offset), None);
                        source = Operand::Register(loaded);
                    }
                    split.op(VPAND, false, kept, selected, source, None);
                    source = Operand::Register(kept);
                }
                split.op(insn, long, value, 0, source, None);
                Ok(())
            })?;
            Ok(value)
        })?;
        if overrides {
            self.restore_mxcsr();
        }
        Ok(())
    }

    /// Register whose low bits are those of `register` from byte `offset` on.
    fn upper_part(&mut self, register: u8, offset: i32) -> Result<Operand, LowerError> {
        let source = Operand::Register(register);
        if offset == 0 {
            return Ok(source);
        }
        let moved = self.temporary()?;
        let target = Operand::Register(moved);
        if offset == 16 {
            self.op(vex(3, 1, 0x39), true, register, 0, target, Some(1)); // vextracti128
        } else {
            // vpsrldq moved, register, offset
            self.op(vex(1, 1, 0x73), false, 3, moved, source, Some(offset as u8));
        }
        Ok(target)
    }

    /// Expand the mask bits from `first` on to the elements of a 128-bit
    /// vector. The bits must be in one byte.
    pub(super) fn expand_bits(
        &mut self,
        mask: u8,
        first: u32,
        element: u32,
    ) -> Result<u8, LowerError> {
        let source = X86_GUEST_K_OFFSET + i32::from(mask) * 8 + (first / 8) as i32;
        let expanded = self.temporary()?;
        let source = Operand::State(source);
        self.op(broadcast(1), true, expanded, 0, source, None);
        let bits = constant(element, |lane| 1 << ((lane + first % 8) % 8));
        self.op(VPAND, true, expanded, expanded, bits, None);
        self.op(compare_equal(element), true, expanded, expanded, bits, None);
        Ok(expanded)
    }

    /// `VCVTPD2PS`, `VCVTPD2DQ` and `VCVTTPD2DQ`: the converted elements of
    /// all halves in one register.
    fn narrow(&mut self, insn: Vex) -> Result<u8, LowerError> {
        let overrides = self.insn.overrides_mxcsr();
        if overrides {
            // VCVTTPD2DQ ignores the rounding mode.
            let rounding = (insn != vex(1, 1, 0xE6)).then_some(self.insn.length);
            self.override_mxcsr(rounding)?;
        }
        let source = self.second(8)?;
        let result = self.temporary()?;
        let long = self.long();
        for half in 0..self.halves() {
            self.scoped(|split| {
                let mut source = source[half];
                if let Some(mask) = split.writemask(half, 8)? {
                    source = split.keep_selected(mask, source)?;
                }
                if half == 0 {
                    split.op(insn, long, result, 0, source, None);
                } else {
                    let upper = split.temporary()?;
                    split.op(insn, long, upper, 0, source, None);
                    split.join(result, upper);
                }
                Ok(())
            })?;
        }
        if overrides {
            self.restore_mxcsr();
        }
        Ok(result)
    }

    /// Put the low half of `upper` above the low half of `result`.
    fn join(&mut self, result: u8, upper: u8) {
        let upper = Operand::Register(upper);
        self.op(vex(3, 1, 0x38), true, result, result, upper, Some(1)); // vinserti128
    }

    /// `VCVTPS2PH`.
    fn half_precision(&mut self) -> Result<u8, LowerError> {
        let overrides = self.insn.overrides_mxcsr();
        if overrides {
            self.override_mxcsr(None)?;
        }
        let result = self.temporary()?;
        let long = self.long();
        let rounding = Some(self.insn.immediate);
        for half in 0..self.halves() {
            self.scoped(|split| {
                let mut source = split.half(split.insn.reg, half);
                if let Some(mask) = split.writemask(half, 4)? {
                    source = split.keep_selected(mask, source)?;
                }
                let source = split.load(source)?;
                // The destination is in ModRM.rm.
                let convert = vex(3, 1, 0x1D);
                if half == 0 {
                    let target = Operand::Register(result);
                    split.op(convert, long, source, 0, target, rounding);
                } else {
                    let upper = split.temporary()?;
                    let target = Operand::Register(upper);
                    split.op(convert, long, source, 0, target, rounding);
                    split.join(result, upper);
                }
                Ok(())
            })?;
        }
        if overrides {
            self.restore_mxcsr();
        }
        Ok(result)
    }

    /// `VPMOV`, `VPMOVS` and `VPMOVUS`: the narrow elements in the low bytes of
    /// a register, with zeros above them.
    fn reduce(&mut self, conversion: Conversion, reduction: Reduction) -> Result<u8, LowerError> {
        let Conversion { from, to, .. } = conversion;
        let ratio = from / to;
        let mut parts = Vec::with_capacity(2);
        for half in 0..self.halves() {
            let part = self.temporary()?;
            self.scoped(|split| {
                let source = split.half(split.insn.reg, half);
                let source = split.load(source)?;
                let source = split.saturate(source, from, to, reduction)?;
                // Every 128-bit lane moves its narrow elements to their final
                // position in the lane, or to the low bytes of it for a result
                // of two lanes.
                let lane_bytes = 16 / ratio;
                let first_lane = 2 * half as u32;
                let order = constant(1, |byte| {
                    let lane = first_lane + byte / 16;
                    let start = lane * lane_bytes % 16;
                    match (byte % 16).checked_sub(start) {
                        Some(offset) if offset < lane_bytes => {
                            u64::from(offset / to * from + offset % to)
                        }
                        _ => 0x80,
                    }
                });
                split.half_op(VPSHUFB, part, source, order);
                Ok(())
            })?;
            parts.push(part);
        }
        let result = parts[0];
        let low = Operand::Register(result);
        if let &[_, upper] = &parts[..] {
            let upper = Operand::Register(upper);
            if ratio == 2 {
                // The first two lanes form the low lane, the others the high one.
                let both = vex(3, 1, 0x46); // vperm2i128
                let odd = self.temporary()?;
                self.op(both, true, odd, result, upper, Some(0x31));
                self.op(both, true, result, result, upper, Some(0x20));
                self.op(VPOR, true, result, result, Operand::Register(odd), None);
                return Ok(result);
            }
            self.op(VPOR, true, result, result, upper, None);
        }
        if self.long() {
            let odd = self.temporary()?;
            let target = Operand::Register(odd);
            self.op(vex(3, 1, 0x39), true, result, 0, target, Some(1)); // vextracti128
            self.op(VPOR, false, result, odd, low, None);
        }
        Ok(result)
    }

    /// Clamp the elements of `source` to the range of a narrower element.
    fn saturate(
        &mut self,
        source: u8,
        from: u32,
        to: u32,
        reduction: Reduction,
    ) -> Result<u8, LowerError> {
        let bits = 8 * to;
        let (minimum, maximum) = match reduction {
            Reduction::Truncate => return Ok(source),
            Reduction::SignedSaturation => {
                let maximum = (1u64 << (bits - 1)) - 1;
                (Some(!maximum), maximum)
            }
            Reduction::UnsignedSaturation => (None, (1u64 << bits) - 1),
        };
        let unsigned = minimum.is_none();
        let value = self.temporary()?;
        let bound = constant(from, |_| maximum);
        let smaller = match (from, unsigned) {
            (2, false) => Some(vex(1, 1, 0xEA)),
            (2, true) => Some(vex(2, 1, 0x3A)),
            (4, false) => Some(vex(2, 1, 0x39)),
            (4, true) => Some(vex(2, 1, 0x3B)),
            _ => None,
        };
        if let Some(smaller) = smaller {
            self.half_op(smaller, value, source, bound);
            if let Some(minimum) = minimum {
                let larger = if from == 2 {
                    vex(1, 1, 0xEE)
                } else {
                    vex(2, 1, 0x3D)
                };
                self.half_op(larger, value, value, constant(from, |_| minimum));
            }
            return Ok(value);
        }
        let limit = self.temporary()?;
        self.half_op(VMOVDQU_LOAD, limit, 0, bound);
        let above = self.greater(from, unsigned, source, limit)?;
        let bound = Operand::Register(limit);
        self.half_op_imm(VPBLENDVB, value, source, bound, Self::field(above));
        if let Some(minimum) = minimum {
            self.half_op(VMOVDQU_LOAD, limit, 0, constant(from, |_| minimum));
            let below = self.greater(from, unsigned, limit, value)?;
            let bound = Operand::Register(limit);
            self.half_op_imm(VPBLENDVB, value, value, bound, Self::field(below));
        }
        Ok(value)
    }
}
