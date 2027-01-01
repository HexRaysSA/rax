//! VEX and EVEX instructions with vector registers, and the legacy instructions
//! for a host without AVX2. The registers have numbers below 16, so their high
//! halves need a VZEROUPPER like those of AVX2.
use crate::lower::CodeBuffer;
use crate::lower::x86_64::older_hosts::steps::Insn;
use crate::lower::x86_64::older_hosts::{Source, VexInstruction, emit_opcode, replace};

/// Opcode map, mandatory prefix and opcode of an instruction.
#[derive(Clone, Copy)]
pub(super) struct Form {
    map: u8,
    prefix: u8,
    opcode: u8,
    /// W in both encodings.
    w: bool,
    /// W in the EVEX encoding, for lanes of 64 bits. VEX ignores it.
    long_w: bool,
}

impl Form {
    const fn new(map: u8, prefix: u8, opcode: u8) -> Self {
        Self {
            map,
            prefix,
            opcode,
            w: false,
            long_w: false,
        }
    }

    pub(super) const fn with_w(self) -> Self {
        Self { w: true, ..self }
    }

    pub(super) const fn long_w(self, long_w: bool) -> Self {
        Self { long_w, ..self }
    }
}

/// 0F
pub(super) const fn plain(opcode: u8) -> Form {
    Form::new(1, 0, opcode)
}

/// 66 0F
pub(super) const fn first(opcode: u8) -> Form {
    Form::new(1, 1, opcode)
}

/// 66 0F 38
pub(super) const fn second(opcode: u8) -> Form {
    Form::new(2, 1, opcode)
}

/// F3 0F 38
pub(super) const fn repeated(opcode: u8) -> Form {
    Form::new(2, 2, opcode)
}

/// 66 0F 3A
pub(super) const fn third(opcode: u8) -> Form {
    Form::new(3, 1, opcode)
}

/// PSHUFLW, which orders the low halfwords.
pub(super) const REPEAT_WORD: Form = Form::new(1, 3, 0x70);

/// VMOVDQU, or VMOVDQU32 for a block of 512 bits.
pub(super) const LOAD: Form = Form::new(1, 2, 0x6f);
pub(super) const STORE: Form = Form::new(1, 2, 0x7f);

/// Second operand of an instruction.
#[derive(Clone, Copy)]
pub(super) enum Rm {
    Register(u8),
    /// A base register and a displacement.
    Memory(u8, i32),
    /// The frame plus RAX plus a displacement.
    Indexed(i32),
}

/// The register with the frame, RDI.
pub(super) const FRAME: u8 = 7;
/// Escape for a SIB byte in place of a base register.
const SIB: u8 = 4;

impl Rm {
    fn low(self) -> u8 {
        match self {
            Self::Register(register) | Self::Memory(register, _) => register,
            Self::Indexed(_) => FRAME,
        }
    }

    /// The bytes behind the opcode. A short displacement counts units of
    /// `scale` bytes.
    fn emit(self, code: &mut CodeBuffer, reg: u8, scale: i32) {
        let register = (reg & 7) << 3;
        match self {
            Self::Register(low) => code.emit_u8(0xc0 | register | low & 7),
            Self::Indexed(displacement) => {
                code.emit_bytes(&[0x80 | register | SIB, FRAME]);
                code.emit_u32(displacement as u32);
            }
            Self::Memory(base, displacement) => {
                let short = (displacement % scale == 0)
                    .then_some(displacement / scale)
                    .and_then(|units| i8::try_from(units).ok());
                let mode = if short.is_some() { 0x40 } else { 0x80 };
                code.emit_u8(mode | register | base & 7);
                if base & 7 == SIB {
                    code.emit_u8(0x24); // the base without an index
                }
                match short {
                    Some(short) => code.emit_u8(short as u8),
                    None => code.emit_u32(displacement as u32),
                }
            }
        }
    }
}

/// A VEX instruction with registers of 128 or 256 bits.
pub(super) fn vex(code: &mut CodeBuffer, form: Form, wide: bool, reg: u8, v: u8, rm: Rm) {
    let low = rm.low();
    let last = (!v & 15) << 3 | u8::from(wide) << 2 | form.prefix;
    if form.map == 1 && !form.w && low < 8 {
        code.emit_bytes(&[0xc5, u8::from(reg < 8) << 7 | last]);
    } else {
        let extensions = u8::from(reg < 8) << 7 | 1 << 6 | u8::from(low < 8) << 5;
        code.emit_bytes(&[0xc4, extensions | form.map, u8::from(form.w) << 7 | last]);
    }
    code.emit_u8(form.opcode);
    rm.emit(code, reg, 1);
}

/// Instructions up to SSE4.2 with the result of [`vex`] for 128 bits and an immediate
/// operand. `None` if there are none.
#[must_use]
pub(super) fn legacy(
    code: &mut CodeBuffer,
    form: Form,
    reg: u8,
    v: u8,
    rm: Rm,
    immediate: Option<u8>,
) -> Option<()> {
    let source = match rm {
        Rm::Register(register) => Source::Register(register),
        Rm::Memory(..) | Rm::Indexed(_) => Source::Memory { is_aligned: false },
    };
    let replacement = replace(VexInstruction {
        insn: form.into(),
        register: reg,
        first: v,
        source,
        immediate,
    })?;
    code.emit_bytes(&replacement.before);
    if let Some(step) = replacement.memory {
        // The operand is not relative to the stack pointer, which can be lower here.
        let mut opcode = Vec::new();
        emit_opcode(&mut opcode, step.insn, step.register, rm.low());
        code.emit_bytes(&opcode);
        rm.emit(code, step.register, 1);
        if let Some(immediate) = step.immediate {
            code.emit_u8(immediate);
        }
    }
    code.emit_bytes(&replacement.after);
    Some(())
}

impl From<Form> for Insn {
    fn from(form: Form) -> Self {
        Self {
            map: form.map,
            prefix: form.prefix,
            opcode: form.opcode,
            wide: form.w,
        }
    }
}

/// An EVEX instruction with registers of 512 bits. A memory operand has
/// `bytes` bytes, and `mask` is the number of a mask register or zero.
pub(super) fn evex(
    code: &mut CodeBuffer,
    form: Form,
    mask: u8,
    reg: u8,
    v: u8,
    rm: Rm,
    bytes: i32,
) {
    // The high bits of register numbers are inverted, and so is X.
    const HIGH_REGISTER: u8 = 1 << 4;
    const HIGH_V: u8 = 1 << 3;
    let extensions = u8::from(reg < 8) << 7 | 1 << 6 | u8::from(rm.low() < 8) << 5;
    let w = u8::from(form.w || form.long_w) << 7;
    code.emit_bytes(&[
        0x62,
        extensions | HIGH_REGISTER | form.map,
        w | (!v & 15) << 3 | 1 << 2 | form.prefix,
        0b10 << 5 | HIGH_V | mask,
        form.opcode,
    ]);
    rm.emit(code, reg, bytes);
}
