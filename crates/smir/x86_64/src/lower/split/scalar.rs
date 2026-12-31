//! Scalar instructions, and moves between vector and general registers.

use super::emit::{
    Operand, Split, VMOVDQU_LOAD, VPAND, VPXOR, Vex, compare_equal, constant, memory_operand, vex,
    vex_w1,
};
use super::encoding::Evex;
use crate::{LowerError, X86_GUEST_K_OFFSET};

const VPBLENDW: Vex = vex(3, 1, 0x0E);
const VPINSRW: Vex = vex(1, 1, 0xC4);
const VPEXTRW: Vex = vex(3, 1, 0x15);

const RCX: u8 = 1;

/// Offset in the transfer slot that a changed MXCSR does not use.
const INTEGER: i32 = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Form {
    /// The low element is a function of the sources. The first source gives
    /// the elements above it.
    Arithmetic {
        /// Bytes of the second source element.
        from: u32,
        divide: bool,
        immediate: bool,
    },
    /// The destination is a third source and gives the elements above.
    Fused,
    /// `VMOVSS`, `VMOVSD`.
    Move,
    MoveStore,
    /// Comparison with an opmask destination.
    Compare,
    /// `VUCOMIS`, `VCOMIS`: comparison with the status flags as destination.
    Flags,
    /// Conversion to a general register.
    ToGeneral,
    /// Conversion from a general register.
    FromGeneral {
        unsigned: bool,
    },
    /// The destination is a function of the operand alone.
    Load,
    /// Insert a general register or memory operand into the first source.
    Insert,
    /// Combine halves of the first source and of `r/m`.
    Halves,
    /// Copy part of a vector register to a general register or memory.
    Extract,
    /// `VPEXTRW` with the general register in `ModRM.reg`.
    ExtractWord,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Scalar {
    insn: Vex,
    form: Form,
    /// Bytes per element of the writemask.
    element: u32,
    /// Bytes of a memory operand.
    memory: u32,
}

impl Scalar {
    pub(super) fn memory_bytes(&self) -> u32 {
        self.memory
    }

    pub(super) fn element(&self) -> u32 {
        self.element
    }

    /// Whether the result goes to `r/m`.
    pub(super) fn writes_operand(&self) -> bool {
        matches!(self.form, Form::MoveStore | Form::Extract)
    }

    /// Whether this is a store of the low element.
    pub(super) fn is_store(&self) -> bool {
        self.form == Form::MoveStore
    }

    pub(super) fn raises_exceptions(&self) -> bool {
        matches!(
            self.form,
            Form::Arithmetic { .. }
                | Form::Fused
                | Form::Compare
                | Form::Flags
                | Form::ToGeneral
                | Form::FromGeneral { .. }
        )
    }
}

/// Scalar form of `insn`.
pub(super) fn scalar(insn: &Evex) -> Option<Scalar> {
    let wide = insn.wide_element();
    let coded = |map, pp, opcode| {
        if insn.w {
            vex_w1(map, pp, opcode)
        } else {
            vex(map, pp, opcode)
        }
    };
    let arithmetic = |from, element, divide, immediate| Scalar {
        insn: vex(insn.map, insn.pp, insn.opcode),
        form: Form::Arithmetic {
            from,
            divide,
            immediate,
        },
        element,
        memory: from,
    };
    let plain = |insn, form, memory| Scalar {
        insn,
        form,
        element: 8,
        memory,
    };
    let same = vex(insn.map, insn.pp, insn.opcode);
    // F3 selects single and F2 double precision.
    let precision = if insn.pp == 2 { 4 } else { 8 };
    Some(match (insn.map, insn.pp, insn.opcode) {
        (1, 2 | 3, 0x51 | 0x58 | 0x59 | 0x5C | 0x5D | 0x5F) => {
            arithmetic(precision, precision, false, false)
        }
        (1, 2 | 3, 0x5E) => arithmetic(precision, precision, true, false),
        // VCVTSS2SD, VCVTSD2SS.
        (1, 2 | 3, 0x5A) => arithmetic(precision, 12 - precision, false, false),
        // VRNDSCALESS, VRNDSCALESD without a scale are VROUNDSS, VROUNDSD.
        (3, 1, 0x0A | 0x0B) if insn.immediate >> 4 == 0 => arithmetic(wide, wide, false, true),
        (
            2,
            1,
            0x99 | 0x9B | 0x9D | 0x9F | 0xA9 | 0xAB | 0xAD | 0xAF | 0xB9 | 0xBB | 0xBD | 0xBF,
        ) => Scalar {
            insn: coded(2, 1, insn.opcode),
            form: Form::Fused,
            element: wide,
            memory: wide,
        },
        (1, 2 | 3, 0x10) => Scalar {
            insn: same,
            form: Form::Move,
            element: precision,
            memory: precision,
        },
        (1, 2 | 3, 0x11) => Scalar {
            insn: same,
            form: Form::MoveStore,
            element: precision,
            memory: precision,
        },
        // VMOVSH with memory. The transfer slot is zero above the word.
        (5, 2, 0x10 | 0x11) if insn.memory => Scalar {
            insn: VMOVDQU_LOAD,
            form: if insn.opcode == 0x10 {
                Form::Move
            } else {
                Form::MoveStore
            },
            element: 2,
            memory: 2,
        },
        // VMOVSH between registers.
        (5, 2, 0x10) => Scalar {
            insn: VPBLENDW,
            form: Form::Move,
            element: 2,
            memory: 0,
        },
        // VMOVW between a vector and a general register.
        (5, 1, 0x6E) if !insn.memory => plain(VPINSRW, Form::Load, 0),
        (5, 1, 0x7E) if !insn.memory => plain(VPEXTRW, Form::Extract, 0),
        (1, 2 | 3, 0xC2) => Scalar {
            insn: same,
            form: Form::Compare,
            element: precision,
            memory: precision,
        },
        (1, 0 | 1, 0x2E | 0x2F) => plain(same, Form::Flags, wide),
        (1, 2 | 3, 0x2C | 0x2D) => {
            plain(coded(1, insn.pp, insn.opcode), Form::ToGeneral, precision)
        }
        (1, 2 | 3, 0x2A) => plain(
            coded(1, insn.pp, 0x2A),
            Form::FromGeneral { unsigned: false },
            wide,
        ),
        (1, 2 | 3, 0x7B) => plain(
            vex_w1(1, insn.pp, 0x2A),
            Form::FromGeneral { unsigned: true },
            wide,
        ),
        // VMOVD and VMOVQ.
        (1, 1, 0x6E) => plain(coded(1, 1, 0x6E), Form::Load, wide),
        (1, 1, 0x7E) => plain(coded(1, 1, 0x7E), Form::Extract, wide),
        (1, 2, 0x7E) => plain(vex(1, 2, 0x7E), Form::Halves, 8),
        (1, 1, 0xD6) => plain(vex(1, 1, 0xD6), Form::Extract, 8),
        // VMOVLPS, VMOVLPD, VMOVHPS, VMOVHPD, VMOVHLPS, VMOVLHPS.
        (1, 0 | 1, 0x12 | 0x16) => plain(same, Form::Halves, 8),
        (1, 0 | 1, 0x13 | 0x17) => plain(same, Form::Extract, 8),
        // VPINSRW, VPINSRB, VPINSRD, VPINSRQ, VINSERTPS.
        (1, 1, 0xC4) => plain(same, Form::Insert, 2),
        (3, 1, 0x20) => plain(same, Form::Insert, 1),
        (3, 1, 0x22) => plain(coded(3, 1, 0x22), Form::Insert, wide),
        (3, 1, 0x21) => plain(same, Form::Halves, 4),
        // VPEXTRW, VPEXTRB, VPEXTRD, VPEXTRQ, VEXTRACTPS.
        (1, 1, 0xC5) => plain(same, Form::ExtractWord, 0),
        (3, 1, 0x14) => plain(same, Form::Extract, 1),
        (3, 1, 0x15) => plain(same, Form::Extract, 2),
        (3, 1, 0x16) => plain(coded(3, 1, 0x16), Form::Extract, wide),
        (3, 1, 0x17) => plain(same, Form::Extract, 4),
        _ => return None,
    })
}

impl Split<'_> {
    pub(super) fn scalar_operation(&mut self, scalar: Scalar) -> Result<(), LowerError> {
        // The vector length is ignored, or holds the rounding mode.
        let overrides = self.insn.overrides_mxcsr();
        let rounding = self.insn.length;
        self.insn.b = false;
        self.insn.length = 0;
        if overrides {
            let suppresses_only = match scalar.form {
                Form::Compare | Form::Flags => true,
                Form::ToGeneral => scalar.insn.opcode == 0x2C,
                Form::Arithmetic {
                    from, immediate, ..
                } => {
                    immediate
                        || matches!(scalar.insn.opcode, 0x5D | 0x5F)
                        || scalar.insn.opcode == 0x5A && from == 4
                }
                _ => false,
            };
            self.override_mxcsr((!suppresses_only).then_some(rounding))?;
        }
        self.scoped(|split| split.scalar_body(scalar))?;
        if overrides {
            self.restore_mxcsr();
        }
        Ok(())
    }

    /// Low 128 bits of the register or memory operand.
    pub(super) fn scalar_source(&self) -> Operand {
        if self.insn.memory {
            memory_operand(0)
        } else {
            self.half(self.insn.rm, 0)
        }
    }

    fn scalar_body(&mut self, scalar: Scalar) -> Result<(), LowerError> {
        let Scalar { insn, element, .. } = scalar;
        let immediate = self.insn.immediate;
        let source = self.scalar_source();
        match scalar.form {
            Form::Arithmetic {
                from,
                divide,
                immediate: has_immediate,
            } => {
                let first = self.load(self.first(0))?;
                let mask = self.low_mask(element)?;
                let (mut first, mut source) = (first, source);
                if let Some(mask) = mask {
                    // An unselected operation must not raise exceptions.
                    source = self.load_scalar(source, from)?;
                    let selected = if from == element {
                        let kept = self.temporary()?;
                        self.op(VPAND, false, kept, mask, Operand::Register(first), None);
                        first = kept;
                        mask
                    } else {
                        self.low_mask(from)?.unwrap_or(mask)
                    };
                    source = if divide {
                        self.select_or_one(selected, source, from)?
                    } else {
                        self.keep_selected(selected, source)?
                    };
                }
                let value = self.result(0)?;
                let immediate = has_immediate.then_some(immediate);
                self.op(insn, false, value, first, source, immediate);
                self.commit_scalar(value, mask)
            }
            Form::Fused => {
                let mut first = self.load(self.first(0))?;
                let old = self.half(self.insn.reg, 0);
                let mask = self.low_mask(element)?;
                let mut source = source;
                let value = self.temporary()?;
                match mask {
                    Some(mask) => {
                        // An unselected operation must not raise exceptions.
                        let loaded = self.load_scalar(source, element)?;
                        source = self.keep_selected(mask, loaded)?;
                        let kept = self.temporary()?;
                        self.op(VPAND, false, kept, mask, Operand::Register(first), None);
                        first = kept;
                        self.op(VPAND, false, value, mask, old, None);
                    }
                    None => self.op(VMOVDQU_LOAD, false, value, 0, old, None),
                }
                self.op(insn, false, value, first, source, None);
                self.commit_scalar(value, mask)
            }
            Form::Move => {
                let mask = self.low_mask(element)?;
                let value = self.result(0)?;
                if self.insn.memory {
                    self.op(insn, false, value, 0, source, None);
                } else {
                    let first = self.load(self.first(0))?;
                    let second = Operand::Register(self.load(source)?);
                    // VPBLENDW takes the lowest word.
                    let immediate = (insn == VPBLENDW).then_some(1);
                    self.op(insn, false, value, first, second, immediate);
                }
                self.commit_scalar(value, mask)
            }
            Form::MoveStore => {
                let source = self.half(self.insn.reg, 0);
                let value = self.load(source)?;
                self.stage_memory(value, 16);
                Ok(())
            }
            Form::Compare => {
                let mut first = self.first(0);
                let mut source = source;
                let mask = self.low_mask(element)?;
                if let Some(mask) = mask {
                    let loaded = self.load_scalar(source, element)?;
                    source = self.keep_selected(mask, loaded)?;
                    first = self.keep_selected(mask, first)?;
                }
                let first = self.load(first)?;
                let value = self.temporary()?;
                self.op(insn, false, value, first, source, Some(immediate & 0x1F));
                if let Some(mask) = mask {
                    self.op(VPAND, false, value, value, Operand::Register(mask), None);
                }
                let low = constant(element, |lane| if lane == 0 { u64::MAX } else { 0 });
                self.op(VPAND, false, value, value, low, None);
                self.collect(element, &[value])
            }
            Form::Flags => {
                let first = self.half(self.insn.reg, 0);
                let first = self.load(first)?;
                self.op(insn, false, first, 0, source, None);
                Ok(())
            }
            Form::ToGeneral => {
                let destination = self.insn.reg;
                self.write_general(destination, |split, target| {
                    split.op(insn, false, target, 0, source, None);
                });
                Ok(())
            }
            Form::FromGeneral { unsigned } => {
                let first = self.load(self.first(0))?;
                let value = self.result(0)?;
                if unsigned {
                    self.from_unsigned(insn, value, first)?;
                } else {
                    let source = self.general_source();
                    self.op(insn, false, value, first, source, None);
                }
                self.commit_scalar(value, None)
            }
            Form::Load => {
                let value = self.result(0)?;
                let source = self.general_source();
                if insn == VPINSRW {
                    self.op(VPXOR, false, value, value, Operand::Register(value), None);
                    self.op(insn, false, value, value, source, Some(0));
                } else {
                    self.op(insn, false, value, 0, source, None);
                }
                self.commit_scalar(value, None)
            }
            Form::Insert => {
                let first = self.load(self.first(0))?;
                let value = self.result(0)?;
                let source = self.general_source();
                self.op(insn, false, value, first, source, Some(immediate));
                self.commit_scalar(value, None)
            }
            Form::Halves => {
                // VMOVQ has no first source.
                let first = if insn.pp == 2 {
                    0
                } else {
                    self.load(self.first(0))?
                };
                let source = if self.insn.memory {
                    source
                } else {
                    Operand::Register(self.load(source)?)
                };
                let value = self.result(0)?;
                let immediate = (insn.map == 3).then_some(immediate);
                self.op(insn, false, value, first, source, immediate);
                self.commit_scalar(value, None)
            }
            Form::Extract => {
                let source = self.half(self.insn.reg, 0);
                let source = self.load(source)?;
                // VMOVW has no immediate.
                let position = if self.insn.map == 3 { immediate } else { 0 };
                let immediate = (insn.map == 3).then_some(position);
                if self.insn.memory {
                    self.op(insn, false, source, 0, memory_operand(0), immediate);
                } else if insn.opcode == 0xD6 {
                    // The register form copies the quadword and clears the rest.
                    self.insn.reg = self.insn.rm;
                    let value = self.result(0)?;
                    let source = Operand::Register(source);
                    self.op(vex(1, 2, 0x7E), false, value, 0, source, None);
                    self.commit_scalar(value, None)?;
                } else {
                    let destination = self.insn.rm_general;
                    self.write_general(destination, |split, target| {
                        // The general register is in ModRM.rm.
                        let target = Operand::Register(target);
                        split.op(insn, false, source, 0, target, immediate);
                    });
                }
                Ok(())
            }
            Form::ExtractWord => {
                let source = self.load(source)?;
                let destination = self.insn.reg;
                self.write_general(destination, |split, target| {
                    let source = Operand::Register(source);
                    split.op(insn, false, target, 0, source, Some(immediate));
                });
                Ok(())
            }
        }
    }

    /// Writemask for the low element, with all other elements selected.
    pub(super) fn low_mask(&mut self, element: u32) -> Result<Option<u8>, LowerError> {
        if self.insn.mask == 0 {
            return Ok(None);
        }
        let source = Operand::State(X86_GUEST_K_OFFSET + i32::from(self.insn.mask) * 8);
        let mask = self.temporary()?;
        let bit = constant(element, |lane| u64::from(lane == 0));
        self.op(vex(1, 2, 0x7E), false, mask, 0, source, None); // vmovq
        self.op(VPAND, false, mask, mask, bit, None);
        self.op(compare_equal(element), false, mask, mask, bit, None);
        Ok(Some(mask))
    }

    /// Low element of an operand, with zeros above it in the register.
    fn load_scalar(&mut self, operand: Operand, bytes: u32) -> Result<Operand, LowerError> {
        if let Operand::Register(_) = operand {
            return Ok(operand);
        }
        let register = self.temporary()?;
        let load = if bytes == 4 {
            vex(1, 1, 0x6E)
        } else {
            vex(1, 2, 0x7E)
        };
        self.op(load, false, register, 0, operand, None);
        Ok(Operand::Register(register))
    }

    /// Write the low 128 bits of the destination register and clear the rest.
    pub(super) fn commit_scalar(&mut self, value: u8, mask: Option<u8>) -> Result<(), LowerError> {
        let destination = self.insn.reg;
        let target = self.half(destination, 0);
        self.merge(target, value, target, mask)?;
        self.clear_above(destination)
    }

    /// General register or memory operand in `r/m`.
    pub(super) fn general_source(&self) -> Operand {
        if self.insn.memory {
            memory_operand(0)
        } else {
            self.general_operand()
        }
    }

    /// Write a guest general register through `body`, which emits an
    /// instruction with the given host register as its destination.
    pub(super) fn write_general(&mut self, register: u8, body: impl FnOnce(&mut Self, u8)) {
        if !matches!(register, 0 | 4 | 5 | 16..) {
            return body(self, register);
        }
        self.lowerer.code.emit_u8(0x51); // push rcx
        body(self, RCX);
        let code = &mut self.lowerer.code;
        if register == 0 {
            // The saved RAX is above the saved RCX.
            code.emit_bytes(&[0x48, 0x89, 0x4C, 0x24, 0x08]); // mov [rsp+8], rcx
        } else {
            code.emit_bytes(&[0x48, 0x89, 0x88]); // mov [rax+disp32], rcx
            code.emit_i32(i32::from(register) * 8);
        }
        if register == 5 {
            code.emit_bytes(&[0x48, 0x89, 0x4D, 0x00]); // mov [rbp+0], rcx
        }
        code.emit_u8(0x59); // pop rcx
    }

    /// `VCVTUSI2SS`, `VCVTUSI2SD`: convert through the signed 64-bit form.
    fn from_unsigned(&mut self, insn: Vex, value: u8, first: u8) -> Result<(), LowerError> {
        let mut staged = memory_operand(0);
        if !self.insn.memory {
            // A 32-bit operand is extended with zeros.
            staged = memory_operand(INTEGER);
            let source = self.general_operand();
            self.scoped(|split| {
                let integer = split.temporary()?;
                let load = Vex {
                    w: split.insn.w,
                    ..vex(1, 1, 0x6E)
                };
                split.op(load, false, integer, 0, source, None);
                split.op(vex(1, 1, 0xD6), false, integer, 0, staged, None); // vmovq
                Ok(())
            })?;
        }
        if !self.insn.w {
            self.op(insn, false, value, first, staged, None);
            return Ok(());
        }

        // A value with bit 63 set is halved with a sticky bit, converted and
        // doubled, which rounds once.
        let Operand::State(offset) = staged else {
            unreachable!("the integer is in the state");
        };
        self.prepare_branch();
        let code = &mut self.lowerer.code;
        code.emit_bytes(&[0x51, 0x9C]); // push rcx; pushfq
        code.emit_bytes(&[0x48, 0x8B, 0x88]); // mov rcx, [rax+disp32]
        code.emit_i32(offset);
        code.emit_bytes(&[0x48, 0x85, 0xC9]); // test rcx, rcx
        code.emit_bytes(&[0x0F, 0x88]); // js large
        let large = code.position();
        code.emit_i32(0);
        self.op(insn, false, value, first, Operand::Register(RCX), None);
        self.lowerer.code.emit_u8(0xE9); // jmp done
        let done = self.lowerer.code.position();
        self.lowerer.code.emit_i32(0);

        self.lowerer.patch_rel32_to_current(large)?;
        let code = &mut self.lowerer.code;
        code.emit_u8(0x52); // push rdx
        code.emit_bytes(&[0x89, 0xCA, 0x83, 0xE2, 0x01]); // mov edx, ecx; and edx, 1
        code.emit_bytes(&[0x48, 0xD1, 0xE9]); // shr rcx, 1
        code.emit_bytes(&[0x48, 0x09, 0xD1]); // or rcx, rdx
        code.emit_u8(0x5A); // pop rdx
        self.op(insn, false, value, first, Operand::Register(RCX), None);
        let double = vex(1, insn.pp, 0x58);
        self.op(double, false, value, value, Operand::Register(value), None);

        self.lowerer.patch_rel32_to_current(done)?;
        self.lowerer.code.emit_bytes(&[0x9D, 0x59]); // popfq; pop rcx
        Ok(())
    }
}
