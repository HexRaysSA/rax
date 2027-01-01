//! MOVS, STOS, LODS, SCAS and CMPS with and without a repeat prefix.
//!
//! A repeated instruction commits the index registers and the count after each
//! element, as the architecture requires. If an element faults or needs the
//! interpreter, the interpreter continues with the registers of that element.
//! The status flags keep their values until the last comparison. Moves and stores
//! handle all elements within a page at once, see
//! [`string_blocks`](super::string_blocks). The others skip elements that only
//! advance the registers, see [`string_skips`](super::string_skips).

use crate::ir::flags::FlagUpdate;
use crate::ir::ops::{OpKind, SmirOp, X86RepMode, X86StringKind};
use crate::ir::types::{OpWidth, VReg};
use crate::lower::LowerError;

use super::alu::Operand;
use super::asm::Label;
use super::memory::{EffectiveAddress, SegmentBase, Source, access_size};
use super::state::{ALL, MAPPED_GPRS, guest_gpr};
use super::string_blocks::BlockLabels;
use super::string_skips::SHORTEST_BITS;
use super::system::{FLAGS_SHADOW, rflags};
use super::{
    RegionEmitter, S0, S1, STATE, X86_CALLOUT_ADDRESS_SHIFT, X86_CALLOUT_MOVS,
    X86_CALLOUT_SEGMENT_SHIFT, X86_CALLOUT_SIZE_SHIFT, X86_CALLOUT_STOS, scalar_bits, unsupported,
};

/// log2 of the number of elements that the runtime moves and stores faster than
/// native code if they are not in a block.
const RUNTIME_COUNT_BITS: u32 = 6;

/// Operands of one element in host registers.
pub(super) struct StringOperands {
    pub kind: X86StringKind,
    /// log2 of the element size.
    pub size: u32,
    pub address_bits: u32,
    pub accumulator: VReg,
    pub source: u8,
    pub destination: u8,
    pub count: u8,
    pub source_segment: Option<SegmentBase>,
    pub destination_segment: Option<SegmentBase>,
    /// Distance to the next element, negative if DF is set.
    pub step: u8,
    /// Element at the source index.
    pub first: u8,
    /// Element at the destination index.
    pub second: u8,
}

impl StringOperands {
    fn bits(&self) -> u32 {
        8 << self.size
    }

    pub(super) fn reads_source(&self) -> bool {
        !matches!(self.kind, X86StringKind::Stos | X86StringKind::Scas)
    }

    pub(super) fn uses_destination(&self) -> bool {
        self.kind != X86StringKind::Lods
    }

    pub(super) fn writes_memory(&self) -> bool {
        matches!(self.kind, X86StringKind::Movs | X86StringKind::Stos)
    }

    pub(super) fn compares(&self) -> bool {
        matches!(self.kind, X86StringKind::Scas | X86StringKind::Cmps)
    }

    /// Address of the next element of the source.
    pub(super) fn source_address(&self, mode32: bool) -> EffectiveAddress {
        let segment = self.source_segment;
        EffectiveAddress::segmented(self.source, self.address_bits, segment, mode32)
    }

    /// Address of the next element of the destination.
    pub(super) fn destination_address(&self, mode32: bool) -> EffectiveAddress {
        let segment = self.destination_segment;
        EffectiveAddress::segmented(self.destination, self.address_bits, segment, mode32)
    }

    /// Sizes and source segment for [`X86_CALLOUT_MOVS`].
    fn callout_info(&self) -> u64 {
        let size = u64::from(self.size) << X86_CALLOUT_SIZE_SHIFT;
        let addresses = u64::from(self.address_bits / 32) << X86_CALLOUT_ADDRESS_SHIFT;
        let segment = self.source_segment.map_or(0, SegmentBase::callout_number);
        size | addresses | segment << X86_CALLOUT_SEGMENT_SHIFT
    }
}

/// Host register of an index register, count or accumulator, none of which
/// an encoding can replace by an APX register.
fn implicit_register(reg: VReg) -> Result<u8, LowerError> {
    guest_gpr(reg)
        .filter(|guest| *guest < MAPPED_GPRS)
        .ok_or_else(|| unsupported(format!("string operand {reg:?}")))
}

impl RegionEmitter<'_> {
    pub(super) fn emit_string(&mut self, op: &SmirOp) -> Result<bool, LowerError> {
        let OpKind::X86String {
            kind,
            rep,
            accumulator,
            src_index,
            dst_index,
            count,
            src_segment,
            width,
            address_width,
        } = &op.kind
        else {
            return Ok(false);
        };
        let segmented = self.function.attrs.x86_segmented;
        let source_segment = match src_segment {
            Some(segment) => Some(SegmentBase::of(*segment)?),
            None => segmented.then_some(SegmentBase::DS),
        };
        let operands = StringOperands {
            kind: *kind,
            size: access_size(*width)?,
            address_bits: scalar_bits(*address_width)?,
            accumulator: *accumulator,
            source: implicit_register(*src_index)?,
            destination: implicit_register(*dst_index)?,
            count: implicit_register(*count)?,
            source_segment,
            destination_segment: segmented.then_some(SegmentBase::ES),
            step: self.alloc_temp()?,
            first: self.alloc_temp()?,
            second: self.alloc_temp()?,
        };
        // Every path reaches the end of a repeated instruction with the flags
        // in their homes.
        if *rep != X86RepMode::None {
            self.settle_flags(ALL);
        }
        self.emit_string_step(&operands);
        match rep {
            X86RepMode::None => {
                self.emit_string_accesses(&operands)?;
                if operands.compares() {
                    self.emit_string_flags(&operands)?;
                }
                self.emit_string_advance(&operands);
            }
            rep => self.emit_repeated_string(&operands, *rep, *address_width)?,
        }
        for temp in [operands.step, operands.first, operands.second] {
            self.free_temp(temp);
        }
        Ok(true)
    }

    fn emit_string_step(&mut self, operands: &StringOperands) {
        self.asm.ldr(3, S0, STATE, FLAGS_SHADOW);
        self.asm.ubfx(true, S0, S0, rflags::DF, 1);
        self.asm.movi(S1, 1 << operands.size);
        self.asm
            .addsub(true, true, false, operands.step, S1, S0, operands.size + 1);
    }

    /// Transfer one element. Guest registers other than the accumulator of
    /// LODS keep their values.
    fn emit_string_accesses(&mut self, operands: &StringOperands) -> Result<(), LowerError> {
        let source = operands.source_address(self.options.mode32);
        let destination = operands.destination_address(self.options.mode32);
        let size = operands.size;
        if operands.reads_source() {
            self.emit_load(&source, size, false, operands.first)?;
        }
        match operands.kind {
            X86StringKind::Movs => self.emit_store(&destination, size, Source::Reg(operands.first)),
            X86StringKind::Stos => {
                let value = self.read(operands.accumulator, S0)?;
                self.emit_store(&destination, size, Source::Reg(value))
            }
            X86StringKind::Lods => self
                .write_value(operands.accumulator, operands.first, operands.bits())
                .map(|_| ()),
            X86StringKind::Scas | X86StringKind::Cmps => {
                self.emit_load(&destination, size, false, operands.second)
            }
        }
    }

    /// Minuend of the comparison. Its bits above the element are unspecified.
    fn string_minuend(&mut self, operands: &StringOperands) -> Result<u8, LowerError> {
        match operands.kind {
            X86StringKind::Scas => self.read(operands.accumulator, S0),
            _ => Ok(operands.first),
        }
    }

    fn emit_string_flags(&mut self, operands: &StringOperands) -> Result<(), LowerError> {
        let minuend = self.string_minuend(operands)?;
        let subtrahend = Operand::Reg(operands.second);
        let flags = FlagUpdate::All;
        self.emit_sum_of(true, None, minuend, subtrahend, operands.bits(), &flags)
    }

    fn emit_string_advance(&mut self, operands: &StringOperands) {
        if operands.reads_source() {
            self.emit_index_advance(operands.source, operands);
        }
        if operands.uses_destination() {
            self.emit_index_advance(operands.destination, operands);
        }
    }

    fn emit_index_advance(&mut self, index: u8, operands: &StringOperands) {
        self.touch(index);
        if operands.address_bits == 16 {
            self.asm.add(false, S0, index, operands.step);
            self.asm.bfxil(true, index, S0, 0, 16);
        } else {
            let x = operands.address_bits == 64;
            self.asm.add(x, index, index, operands.step);
        }
    }

    /// Host register that is zero if the count is, for a test of its low 32 or
    /// all 64 bits.
    pub(super) fn string_count(&mut self, operands: &StringOperands) -> u8 {
        if operands.address_bits != 16 {
            return operands.count;
        }
        self.asm.ubfx(false, S0, operands.count, 0, 16);
        S0
    }

    fn emit_repeated_string(
        &mut self,
        operands: &StringOperands,
        rep: X86RepMode,
        address_width: OpWidth,
    ) -> Result<(), LowerError> {
        let x = address_width == OpWidth::W64;
        let head = self.asm.label();
        let last = self.asm.label();
        let done = self.asm.label();
        let block_name = match operands.kind {
            X86StringKind::Movs => Some(X86_CALLOUT_MOVS),
            X86StringKind::Stos => Some(X86_CALLOUT_STOS),
            _ => None,
        };

        let count = self.string_count(operands);
        if address_width == OpWidth::W32 {
            let has_elements = self.asm.label();
            self.asm.cbnz(false, count, has_elements);
            self.emit_empty_string(operands);
            self.asm.b(done);
            self.asm.bind(has_elements);
        } else {
            self.asm.cbz(x, count, done);
        }
        // Where to go with the elements that are left.
        let mut next = head;
        if let Some(name) = block_name {
            next = self.asm.label();
            self.records[self.insn.record].callout_info |= name | operands.callout_info();
            let labels = BlockLabels {
                again: next,
                element: head,
                runtime: self.cold_callout(None),
                done,
            };
            self.emit_string_blocks(operands, &labels, RUNTIME_COUNT_BITS)?;
        } else if self.skips_elements(operands) {
            // Short strings have their own loop, without the decision about a block.
            let count = self.string_count(operands);
            self.asm.lsr_imm(x, S0, count, SHORTEST_BITS);
            self.asm.cbz(true, S0, head);
            let again = self.asm.label();
            let element = self.asm.label();
            if operands.kind == X86StringKind::Cmps {
                // Many comparisons end with their first element.
                self.asm.b(element);
            }
            self.asm.bind(again);
            self.emit_skipped_elements(operands, rep, element)?;
            self.asm.bind(element);
            self.emit_string_element(operands, rep, again, last)?;
            self.asm.b(last);
        }

        self.asm.bind(head);
        self.emit_string_element(operands, rep, next, last)?;
        self.asm.bind(last);
        if operands.compares() {
            self.emit_string_flags(operands)?;
            self.settle_flags(ALL);
        }
        self.asm.bind(done);
        Ok(())
    }

    /// Handle one element of a repeated string and branch to `next` if the string goes on.
    /// Otherwise, continue behind this code or at `last`.
    fn emit_string_element(
        &mut self,
        operands: &StringOperands,
        rep: X86RepMode,
        next: Label,
        last: Label,
    ) -> Result<(), LowerError> {
        self.emit_string_accesses(operands)?;
        self.emit_string_advance(operands);
        self.emit_count_decrement(operands);
        let count = self.string_count(operands);
        let x = operands.address_bits == 64;
        if operands.compares() {
            self.asm.cbz(x, count, last);
            self.emit_string_repetition(operands, rep, next)
        } else {
            self.asm.cbnz(x, count, next);
            Ok(())
        }
    }

    /// An empty 32-bit string clears the upper halves of the registers that
    /// the direct interpreter normalizes.
    fn emit_empty_string(&mut self, operands: &StringOperands) {
        let indices: &[u8] = match operands.kind {
            X86StringKind::Movs => &[operands.source, operands.destination],
            X86StringKind::Stos => &[operands.destination],
            _ => &[],
        };
        for register in indices.iter().copied().chain([operands.count]) {
            self.asm.mov(false, register, register);
        }
    }

    fn emit_count_decrement(&mut self, operands: &StringOperands) {
        let count = operands.count;
        let x = operands.address_bits == 64;
        let out = if operands.address_bits == 16 {
            S0
        } else {
            count
        };
        let encoded = self.asm.try_addsub_imm(x, true, false, out, count, 1);
        debug_assert!(encoded);
        if operands.address_bits == 16 {
            self.asm.bfxil(true, count, S0, 0, 16);
        }
    }

    /// Branch to `next` if the comparison asks for the next element.
    fn emit_string_repetition(
        &mut self,
        operands: &StringOperands,
        rep: X86RepMode,
        next: Label,
    ) -> Result<(), LowerError> {
        let minuend = self.string_minuend(operands)?;
        let bits = operands.bits();
        self.asm.eor(true, S1, minuend, operands.second);
        if bits < 32 {
            self.asm.ubfx(false, S1, S1, 0, bits);
        }
        let x = bits == 64;
        match rep {
            X86RepMode::Repe => self.asm.cbz(x, S1, next),
            X86RepMode::Repne => self.asm.cbnz(x, S1, next),
            X86RepMode::None | X86RepMode::Rep => {
                return Err(unsupported("comparison without a repeat condition"));
            }
        }
        Ok(())
    }
}
