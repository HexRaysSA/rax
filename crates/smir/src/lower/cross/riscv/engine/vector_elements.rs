//! Vector arithmetic while `frm` rounds ties away from zero, which is no mode of
//! a host. The module `directed` derives such a result from scalar operations of
//! the host.
//!
//! The instruction runs as a loop over its elements. The loop works on the state
//! copy of the vector registers and handles every vector length, mask and
//! register group. The runtime continues at an element that these operations do
//! not compute.

use super::directed::{AWAY, Rounded};
use super::masm::{Farith, Fsz, Label, Masm, Simd};
use super::values::{csr, vector_offset};
use super::vector::effects;
use super::vector_loop::vectors;
use super::vector_plan::{Kind, WideFloat, Work, conversion_widths, float_size};
use super::{Engine, frame};
use crate::lower::LowerError;

/// Frame slots of the element number, the scalar operand and the sum so far.
/// Only accesses to memory use them otherwise.
const ELEMENT: i32 = frame::HOST_ADDRESS;
const SCALAR: i32 = frame::NEXT_PAGE;
const SUM: i32 = frame::BYTES;

/// Operand of the operation on one element and its size.
#[derive(Clone, Copy, Debug)]
enum Operand {
    /// Element of the group that begins with this register.
    Element(u8, Fsz),
    Scalar(Fsz),
    /// The sum of the elements so far.
    Sum(Fsz),
}

/// Operation on one element. Its operands are converted to one format first.
#[derive(Clone, Debug)]
struct Arithmetic {
    form: Rounded,
    operands: Vec<Operand>,
    to: Fsz,
    from: Fsz,
}

impl Arithmetic {
    fn new(work: &Work<'_>) -> Option<Self> {
        let insn = &work.insn;
        let size = float_size(work.bits());
        let wide = float_size(2 * work.bits());
        let vs2 = |size| Operand::Element(insn.rs2, size);
        let vd = |size| Operand::Element(insn.rd, size);
        let second = if work.has_scalar() {
            Operand::Scalar(size)
        } else {
            Operand::Element(insn.rs1, size)
        };
        let (form, operands, [to, from]) = match work.plan.kind {
            Kind::FloatBinary(op, reversed) => {
                let mut operands = vec![vs2(size), second];
                if reversed {
                    operands.swap(0, 1);
                }
                (binary_form(op)?, operands, [size; 2])
            }
            Kind::FloatMulAdd(product, addend, product_has_vd) => {
                let (factor, term) = if product_has_vd {
                    (vd(size), vs2(size))
                } else {
                    (vs2(size), vd(size))
                };
                let form = Rounded::Fused(product, addend);
                (form, vec![factor, second, term], [size; 2])
            }
            Kind::FloatRoot => (Rounded::SquareRoot, vec![vs2(size)], [size; 2]),
            Kind::FloatNarrow(false) => (Rounded::Convert, vec![vs2(wide)], [size, wide]),
            Kind::FloatWiden(WideFloat::Binary(op, is_wide)) => {
                let first = vs2(if is_wide { wide } else { size });
                (binary_form(op)?, vec![first, second], [wide; 2])
            }
            Kind::FloatWiden(WideFloat::MulAdd(product, addend)) => {
                let form = Rounded::Fused(product, addend);
                (form, vec![vs2(size), second, vd(wide)], [wide; 2])
            }
            Kind::FloatSum => {
                let operands = vec![Operand::Sum(size), vs2(size)];
                (Rounded::Sum, operands, [size; 2])
            }
            Kind::FloatWidenSum => {
                let operands = vec![Operand::Sum(wide), vs2(size)];
                (Rounded::Sum, operands, [wide; 2])
            }
            _ => return None,
        };
        Some(Self {
            form,
            operands,
            to,
            from,
        })
    }
}

fn binary_form(op: Farith) -> Option<Rounded> {
    match op {
        Farith::Add => Some(Rounded::Sum),
        Farith::Sub => Some(Rounded::Difference),
        Farith::Mul => Some(Rounded::Product),
        Farith::Div => Some(Rounded::Quotient),
        Farith::Min | Farith::Max => None,
    }
}

/// Whether every result is exact or the host names the rounding mode.
fn rounds_in_host(work: &Work<'_>) -> bool {
    match work.plan.kind {
        Kind::FloatToInteger(..)
        | Kind::FloatEstimate(_)
        | Kind::FloatWiden(WideFloat::Convert) => true,
        Kind::IntegerToFloat(_) => {
            let (source_bits, bits) = conversion_widths(&work.insn, work.bits());
            source_bits < bits
        }
        _ => false,
    }
}

impl<'a, M: Masm> Engine<'a, M> {
    /// Compute an instruction whose rounding mode is `rmm`. The host rounds to
    /// nearest, ties to even.
    pub(super) fn lower_ties_away(&mut self, work: Work<'a>) -> Result<(), LowerError> {
        self.state.rounding.known = Some(AWAY);
        if rounds_in_host(&work) {
            return self.lower_registers(work);
        }
        let Work {
            insn, xlen, state, ..
        } = work;
        let conversion = match work.plan.kind {
            Kind::IntegerToFloat(signed) => Some(signed),
            _ => None,
        };
        let has_fma = self.m.has_fma();
        let arithmetic = Arithmetic::new(&work).filter(|arithmetic| {
            let sizes = [arithmetic.to, arithmetic.from];
            arithmetic.form.is_supported(sizes, AWAY, has_fma)
        });
        if arithmetic.is_none() && conversion.is_none() {
            return self.call_vector(&insn, xlen, state);
        }

        if work.has_scalar() {
            self.prepare_float_scalar(&work);
            self.m.fstore(M::V1, M::FRAME, SCALAR, 8);
        }
        let effects = effects(insn.raw, xlen, self.state.facts);
        // From here on the state copy is current, also after a part of the
        // elements has been written to it.
        let registers = vectors(effects.uses).union(vectors(effects.defs));
        self.publish(registers);
        self.state.dirty = self.state.dirty.minus(registers);
        let sum = match work.plan.kind {
            Kind::FloatSum => Some(work.bits() / 8),
            Kind::FloatWidenSum => Some(work.bits() / 4),
            _ => None,
        };
        if let Some(bytes) = sum {
            self.skip_without_elements(&work)?;
            let seed = vector_offset(usize::from(insn.rs1));
            self.m.load(M::T0, M::STATE, seed, bytes, false);
            self.m.store(M::T0, M::FRAME, SUM, 8);
        }

        let done = self.m.new_label();
        let resume = self.cold(move |e| {
            // Nothing of a sum has been written, and adding the same elements
            // again raises the same flags.
            if sum.is_none() {
                e.m.load(M::T0, M::FRAME, ELEMENT, 8, false);
                e.define(csr(0x008), M::T0)?;
            }
            e.call_vector(&insn, xlen, state)?;
            e.m.jump(done);
            Ok(())
        });
        self.each_element(work.plan.masked, None, |e| {
            e.m.store(M::T0, M::FRAME, ELEMENT, 8);
            match (conversion, &arithmetic) {
                (Some(signed), _) => e.convert_element(&work, signed, resume)?,
                (None, Some(arithmetic)) => e.compute_element(arithmetic, resume)?,
                (None, None) => {}
            }
            if let Some(bytes) = sum {
                e.m.store(M::T0, M::FRAME, SUM, bytes);
                e.m.load(M::T0, M::FRAME, ELEMENT, 8, false);
                return Ok(());
            }
            let bytes = work.result_bits() / 8;
            let offset = vector_offset(usize::from(insn.rd));
            e.m.mov(M::T2, M::T0);
            e.m.load(M::T0, M::FRAME, ELEMENT, 8, false);
            e.element_base(M::T1, M::T0, bytes);
            e.m.store(M::T2, M::T1, offset, bytes);
            Ok(())
        })?;
        if let Some(bytes) = sum {
            let offset = vector_offset(usize::from(insn.rd));
            self.m.load(M::T0, M::FRAME, SUM, bytes, false);
            self.m.store(M::T0, M::STATE, offset, bytes);
        }
        self.reload(vectors(effects.defs));
        self.m.bind(done);
        self.note_vector_flags();
        self.finish_vector()
    }

    /// Compute the element whose number is in `T0`. Leaves the result there.
    fn compute_element(
        &mut self,
        arithmetic: &Arithmetic,
        resume: Label,
    ) -> Result<(), LowerError> {
        let Arithmetic { form, to, from, .. } = *arithmetic;
        let registers: [Simd; 3] = [M::V0, M::V1, M::V2];
        for (&operand, register) in arithmetic.operands.iter().zip(registers) {
            let (base, offset, size) = match operand {
                Operand::Element(first, size) => {
                    self.element_base(M::T1, M::T0, size.bits() / 8);
                    (M::T1, vector_offset(usize::from(first)), size)
                }
                Operand::Scalar(size) => (M::FRAME, SCALAR, size),
                Operand::Sum(size) => (M::FRAME, SUM, size),
            };
            self.m.fload(register, base, offset, size.bits() / 8);
            if size != from {
                self.m.fconvert(from, register, size, register);
            }
        }
        self.round_in_mode(form, [to, from], AWAY, M::V3, registers, resume)
    }

    /// Convert the integer whose number is in `T0`. Leaves the result there.
    fn convert_element(
        &mut self,
        work: &Work<'a>,
        signed: bool,
        resume: Label,
    ) -> Result<(), LowerError> {
        let (source_bits, bits) = conversion_widths(&work.insn, work.bits());
        let offset = vector_offset(usize::from(work.insn.rs2));
        self.element_base(M::T1, M::T0, source_bits / 8);
        self.m.load(M::T0, M::T1, offset, source_bits / 8, signed);
        // Smaller unsigned integers are positive numbers of 64 bits.
        let is_signed = signed || source_bits < 64;
        self.round_integer(is_signed, float_size(bits), AWAY, M::V3, resume)
    }
}
