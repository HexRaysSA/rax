//! Addresses, loads and stores.
//!
//! The lifter splits an access with a mask into one conditional access for each
//! element. If the elements are adjacent, one load of the whole operand replaces
//! the conditional loads, and lane selection applies the mask. The operand must
//! then be accessible completely. Otherwise the helper runs the instruction,
//! because a masked-off element must not fault.

use std::collections::HashMap;

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::abi::aarch64::x86_guest::X86A64ExtState;
use crate::ir::ops::{OpKind, SmirOp, X86OpHint};
use crate::ir::types::{Address, ArchReg, OpWidth, SignExtend, SrcOperand, VReg, X86Reg};

use super::super::emit::{Failure, LoadAccess, StoreAccess};
use super::super::graph::{
    ANY_PIECE, Bit, Bits, Byte, File, Id, Inline, NoInline, Op, Vector, X_ADD, X_EOR, ZERO_BITS,
};
use super::super::memory::Miss;
use super::{Builder, lane_bits, pieces};

/// `ADD Xd, Xn, #imm` and `SUB Xd, Xn, #imm`.
const ADD_IMMEDIATE: u32 = 0x9100_0000;
const SUB_IMMEDIATE: u32 = 0xd100_0000;

/// A guard that leaves the instruction if an operand is not aligned.
pub(super) struct AlignmentCheck {
    address: Id,
    alignment: u32,
    /// The bits of the address that have to be zero.
    low: Id,
}

/// The terms of an address.
struct AddressSum {
    base: Option<VReg>,
    index: Option<VReg>,
    /// Shift of the index.
    shift: u32,
    displacement: i64,
    segment: Option<VReg>,
}

impl AddressSum {
    fn of(address: &Address) -> Inline<Self> {
        let (base, index, scale, displacement, segment) = match address {
            Address::Direct(base) => (Some(*base), None, 1, 0, None),
            Address::BaseOffset { base, offset, .. } => (Some(*base), None, 1, *offset, None),
            Address::BaseIndexScale {
                base,
                index,
                scale,
                disp,
                ..
            } => (*base, Some(*index), *scale, i64::from(*disp), None),
            Address::SegmentRel {
                segment,
                base,
                index,
                scale,
                disp,
            } => (*base, *index, *scale, *disp, Some(*segment)),
            Address::Absolute(address) => (None, None, 1, *address as i64, None),
            Address::PcRel {
                offset,
                base: Some(base),
                ..
            } => {
                let target = base.wrapping_add_signed(*offset);
                (None, None, 1, target as i64, None)
            }
            _ => return Err(NoInline),
        };
        if !matches!(scale, 1 | 2 | 4 | 8) {
            return Err(NoInline);
        }
        Ok(Self {
            base,
            index,
            shift: u32::from(scale).trailing_zeros(),
            displacement,
            segment,
        })
    }
}

/// Operands that an instruction loads with one access for each element.
#[derive(Default)]
pub(super) struct ElementLoads {
    /// Lowest offset and size of the operand at each base register.
    operands: HashMap<VReg, (i64, u32)>,
    /// Registers of the operands that have been loaded.
    loaded: HashMap<VReg, Vec<Id>>,
}

impl ElementLoads {
    /// Find elements that together are one operand of the size of an access.
    pub(super) fn collect(&mut self, ops: &[SmirOp]) {
        let mut elements: HashMap<VReg, Vec<(i64, u32)>> = HashMap::new();
        for op in ops {
            if op.kind.writes_memory() {
                return;
            }
            // Offsets from an old value of a register do not count.
            for written in op.kind.dests() {
                elements.remove(&written);
            }
            if let OpKind::Load {
                addr: Address::BaseOffset { base, offset, .. },
                width,
                ..
            } = &op.kind
            {
                elements
                    .entry(*base)
                    .or_default()
                    .push((*offset, width.bytes()));
            }
        }
        for (base, mut parts) in elements {
            parts.sort_unstable();
            let is_contiguous = parts
                .windows(2)
                .all(|pair| pair[0].0 + i64::from(pair[0].1) == pair[1].0);
            let bytes = parts.iter().map(|(_, bytes)| bytes).sum();
            if parts.len() > 1 && is_contiguous && matches!(bytes, 2 | 4 | 8 | 16 | 32 | 64) {
                self.operands.insert(base, (parts[0].0, bytes));
            }
        }
    }
}

/// Conditional accesses of one instruction.
#[derive(Default)]
pub(super) struct MaskedLoads {
    /// First byte and end of the elements at each base register.
    ranges: HashMap<VReg, (i64, i64)>,
    /// Loaded operands.
    loaded: HashMap<VReg, Vec<Id>>,
    /// Elements of conditional stores: offset, size, condition and data.
    stores: Vec<(i64, u32, Bit, Bits)>,
    /// Register with the base address of the conditional stores.
    store_base: Option<Id>,
    /// Offset of the conditional stores without the constant part and its number
    /// of bits, if the offsets wrap at 16 or 32 bits.
    wrapping_offset: Option<(Id, u32)>,
    /// Base address, offset and size of the operand that must be writable even
    /// where no element is stored.
    checked_store: Option<(Id, i64, u32)>,
    /// Conditions of loads of complete vectors.
    pub(super) all_required: Vec<Bit>,
    /// Elements with a clear condition have no influence on the result, so their
    /// value does not have to be zero.
    ignores_conditions: bool,
}

impl MaskedLoads {
    /// Find the extent of all conditional loads.
    pub(super) fn collect(&mut self, ops: &[SmirOp]) {
        // VFIXUPIMM only uses the elements of the results that its mask selects.
        self.ignores_conditions = ops
            .iter()
            .any(|op| matches!(op.kind, OpKind::X86FixupImm { mask: Some(_), .. }));
        for op in ops {
            if let OpKind::PredLoad {
                addr: Address::BaseOffset { base, offset, .. },
                width,
                ..
            } = &op.kind
            {
                let end = offset + i64::from(width.bytes());
                self.ranges
                    .entry(*base)
                    .and_modify(|range| *range = (range.0.min(*offset), range.1.max(end)))
                    .or_insert((*offset, end));
            }
        }
    }
}

impl Builder {
    pub(super) fn memory_op(&mut self, op: &SmirOp) -> Inline<bool> {
        match &op.kind {
            OpKind::Lea { dst, addr } => {
                let id = self.linear_address(addr)?;
                let value = self.graph().bits(id);
                self.write_scalar(*dst, &value, OpWidth::W64)?;
            }
            // The code that looked the pin up has done this too.
            OpKind::X86CheckAlignment { .. } if self.pin.is_some() => {}
            OpKind::X86CheckAlignment { addr, alignment } => {
                self.check_alignment(addr, u32::from(*alignment), Failure::Exit)?;
            }
            OpKind::X86CheckAlignmentAc {
                addr, alignment, ..
            } => {
                // Whether an unaligned access faults depends on RFLAGS.AC.
                self.check_alignment(addr, u32::from(*alignment), Failure::Helper)?;
            }
            OpKind::X86CheckStore { addr, bytes } => {
                let (base, offset) = self.store_location(addr)?;
                self.masked.checked_store = Some((base, offset, u32::from(*bytes)));
            }
            OpKind::Load {
                dst,
                addr,
                width,
                sign,
            } => {
                let bytes = width.bytes();
                if bytes > 8 || !matches!(dst, VReg::Virtual(_)) {
                    return Err(NoInline);
                }
                let (ids, start) = match self.element_operand(addr)? {
                    Some(operand) => operand,
                    None => {
                        let address = self.address(addr)?;
                        (self.load(address, bytes, Miss::Bytes)?, 0)
                    }
                };
                let value = self.loaded_scalar(&ids, start, bytes, *sign);
                self.write_scalar(*dst, &value, OpWidth::W64)?;
            }
            OpKind::VLoad { dst, addr, width } => {
                let bytes = width.bytes();
                let address = self.address(addr)?;
                let miss = self.miss_with_alignment(address, bytes);
                let ids = self.load(address, bytes, miss)?;
                let keeps_upper = matches!(op.x86_hint, Some(X86OpHint::SseMov { .. }));
                let is_mmx = matches!(dst, VReg::Arch(ArchReg::X86(X86Reg::Mm(_))));
                if keeps_upper && bytes < 16 && !is_mmx {
                    return Err(NoInline);
                }
                self.write_ids(*dst, &ids, bytes, keeps_upper)?;
            }
            OpKind::Store { src, addr, width } => {
                let bytes = width.bytes();
                if bytes > 8 {
                    return Err(NoInline);
                }
                let value = self.read_scalar(*src)?;
                self.store_scalar(&value, addr, bytes)?;
            }
            OpKind::VStore { src, addr, width } => {
                let bytes = width.bytes();
                let data = if bytes < 16 {
                    let mut piece = self.read_vector(*src)?[0];
                    piece[bytes as usize..].fill(Byte::Any);
                    vec![self.graph().register(&piece)?]
                } else {
                    self.vector_ids(*src, bytes)?
                };
                let address = self.address(addr)?;
                let miss = self.miss_with_alignment(address, bytes);
                self.p.stores.push(StoreAccess {
                    address,
                    bytes,
                    miss,
                    data,
                    mask: None,
                });
            }
            OpKind::PredLoad {
                dst,
                cond,
                addr,
                width,
                signed,
            } => self.masked_load(*dst, *cond, addr, width.bytes(), *signed)?,
            OpKind::PredStore {
                src,
                cond,
                addr,
                width,
            } => self.masked_store(src, *cond, addr, width.bytes())?,
            OpKind::PredVLoad {
                dst,
                cond,
                addr,
                width,
            } => {
                let condition = self.read_scalar(*cond)?[0];
                if condition == Bit::Const(false) {
                    return Ok(true);
                }
                let bytes = width.bytes();
                let address = self.address(addr)?;
                let ids = self.load(address, bytes, Miss::Helper)?;
                if condition == Bit::Const(true) {
                    self.write_ids(*dst, &ids, bytes, false)?;
                } else {
                    // A run with a clear condition is rare, so the helper does it.
                    self.masked.all_required.push(condition);
                    self.write_ids(*dst, &ids, bytes, false)?;
                }
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    // ---------------------------------------------------------------------
    // Addresses
    // ---------------------------------------------------------------------

    /// The register with the address of an operand that the instruction accesses. It
    /// is the linear address, or the part that the pin does not contain.
    pub(super) fn address(&mut self, address: &Address) -> Inline<Id> {
        let Some(pin) = self.pin else {
            return self.linear_address(address);
        };
        let mut sum = AddressSum::of(address)?;
        if pin.has_base && sum.base.take().is_none() || sum.segment.is_some() || self.mode32 {
            return Err(NoInline);
        }
        sum.displacement = sum.displacement.wrapping_sub(pin.displacement);
        self.offset(&sum)
    }

    /// The register with the linear address of an operand.
    fn linear_address(&mut self, address: &Address) -> Inline<Id> {
        let (offset, segment) = match address {
            Address::X86Addr32(inner) => self.narrow_offset(inner, 32)?,
            Address::X86Addr16(inner) => self.narrow_offset(inner, 16)?,
            address => {
                let sum = AddressSum::of(address)?;
                (self.offset(&sum)?, sum.segment)
            }
        };
        let Some(segment) = segment else {
            return Ok(if self.mode32 {
                self.graph().ubfx(offset, 0, 32)
            } else {
                offset
            });
        };
        let base = self.segment_base(segment)?;
        let sum = self.graph().x3(X_ADD, offset, base);
        // Linear addresses outside 64-bit mode have 32 bits.
        Ok(if self.mode32 {
            self.graph().ubfx(sum, 0, 32)
        } else {
            sum
        })
    }

    /// The base of a segment. 64-bit mode has only the bases of FS and GS.
    fn segment_base(&mut self, segment: VReg) -> Inline<Id> {
        let state = |offset: i32| Op::StateWord {
            offset: offset as u16,
        };
        let extension = |index: i32| Op::ExtWord {
            offset: (X86A64ExtState::SEGMENT_BASES_OFFSET + 8 * index) as u16,
            bytes: 8,
        };
        let VReg::Arch(ArchReg::X86(segment)) = segment else {
            return Err(NoInline);
        };
        let op = match segment {
            X86Reg::FsBase => state(Aarch64GuestRegs::X86_FS_BASE_OFFSET),
            X86Reg::GsBase => state(Aarch64GuestRegs::X86_GS_BASE_OFFSET),
            X86Reg::EsBase => extension(0),
            X86Reg::CsBase => extension(1),
            X86Reg::SsBase => extension(2),
            X86Reg::DsBase => extension(3),
            _ => return Err(NoInline),
        };
        Ok(self.graph().add(op, &[], File::X, 8))
    }

    fn narrow_offset(&mut self, address: &Address, bits: u32) -> Inline<(Id, Option<VReg>)> {
        let sum = AddressSum::of(address)?;
        let offset = self.offset(&sum)?;
        Ok((self.graph().ubfx(offset, 0, bits), sum.segment))
    }

    /// The offset of an operand in its segment.
    fn offset(&mut self, sum: &AddressSum) -> Inline<Id> {
        let shift = sum.shift;
        let base = sum.base.map(|base| self.scalar_id(base)).transpose()?;
        let index = sum.index.map(|index| self.scalar_id(index)).transpose()?;
        let register = match (base, index) {
            (Some(base), Some(index)) => Some(self.graph().x3(X_ADD | (shift << 10), base, index)),
            (None, Some(index)) if shift == 0 => Some(index),
            (None, Some(index)) => Some(self.graph().ubfiz(index, shift, 64 - shift)),
            (base, None) => base,
        };
        Ok(match register {
            Some(register) => self.add_constant(register, sum.displacement),
            None => self.graph().imm(sum.displacement as u64),
        })
    }

    pub(super) fn add_constant(&mut self, id: Id, value: i64) -> Id {
        if value == 0 {
            return id;
        }
        let (word, magnitude) = if value < 0 {
            (SUB_IMMEDIATE, value.unsigned_abs())
        } else {
            (ADD_IMMEDIATE, value as u64)
        };
        if magnitude < 1 << 12 {
            let word = word | ((magnitude as u32) << 10);
            return self.graph().scalar_insn(word, &[id], 8);
        }
        if magnitude < 1 << 24 && magnitude & 0xfff == 0 {
            let word = word | (1 << 22) | ((magnitude as u32 >> 12) << 10);
            return self.graph().scalar_insn(word, &[id], 8);
        }
        let value = self.graph().imm(value as u64);
        self.graph().x3(X_ADD, id, value)
    }

    fn check_alignment(
        &mut self,
        address: &Address,
        alignment: u32,
        failure: Failure,
    ) -> Inline<()> {
        if !alignment.is_power_of_two() {
            return Err(NoInline);
        }
        if alignment > 1 {
            let address = self.linear_address(address)?;
            let low = self.graph().ubfx(address, 0, alignment.trailing_zeros());
            self.p.guards.push((low, failure));
            if failure == Failure::Exit {
                self.alignment = Some(AlignmentCheck {
                    address,
                    alignment,
                    low,
                });
            }
        }
        Ok(())
    }

    /// How the first access of the instruction continues after a failed probe.
    /// If its operand has just been checked for the alignment to its size, the
    /// probe replaces this check.
    fn miss_with_alignment(&mut self, address: Id, bytes: u32) -> Miss {
        let is_first = self.p.loads.is_empty() && self.p.stores.is_empty();
        let check = self
            .alignment
            .take()
            .filter(|check| is_first && check.address == address && check.alignment == bytes);
        let Some(check) = check else {
            return Miss::Bytes;
        };
        self.p
            .guards
            .retain(|guard| *guard != (check.low, Failure::Exit));
        Miss::Aligned
    }

    // ---------------------------------------------------------------------
    // Accesses
    // ---------------------------------------------------------------------

    /// Load `bytes` bytes into as many registers as they need.
    pub(super) fn load(&mut self, address: Id, bytes: u32, miss: Miss) -> Inline<Vec<Id>> {
        if !matches!(bytes, 1 | 2 | 4 | 8 | 16 | 32 | 64) {
            return Err(NoInline);
        }
        let index = u8::try_from(self.p.loads.len()).map_err(|_| NoInline)?;
        self.p.loads.push(LoadAccess {
            address,
            bytes,
            miss,
            condition: None,
        });
        Ok((0..pieces(bytes) as u8)
            .map(|piece| {
                let op = Op::Load { index, piece };
                self.graph().add(op, &[], File::V, bytes.min(16) as u8)
            })
            .collect())
    }

    /// The registers with the operand that contains the element at `address` and
    /// the position of the element.
    fn element_operand(&mut self, address: &Address) -> Inline<Option<(Vec<Id>, u32)>> {
        let Address::BaseOffset {
            base,
            offset,
            disp_size,
        } = address
        else {
            return Ok(None);
        };
        let Some(&(start, bytes)) = self.elements.operands.get(base) else {
            return Ok(None);
        };
        let ids = match self.elements.loaded.get(base) {
            Some(ids) => ids.clone(),
            None => {
                let first = Address::BaseOffset {
                    base: *base,
                    offset: start,
                    disp_size: *disp_size,
                };
                let first = self.address(&first)?;
                let ids = self.load(first, bytes, Miss::Bytes)?;
                self.elements.loaded.insert(*base, ids.clone());
                ids
            }
        };
        Ok(Some((ids, (offset - start) as u32)))
    }

    /// Load `bytes` bytes and extend them with zeros.
    pub(super) fn load_scalar(&mut self, address: &Address, bytes: u32) -> Inline<Bits> {
        let address = self.address(address)?;
        let ids = self.load(address, bytes, Miss::Bytes)?;
        Ok(self.loaded_scalar(&ids, 0, bytes, SignExtend::Zero))
    }

    /// Store the low `bytes` bytes of a scalar.
    pub(super) fn store_scalar(
        &mut self,
        value: &Bits,
        address: &Address,
        bytes: u32,
    ) -> Inline<()> {
        let data = self.store_data(value, bytes)?;
        let address = self.address(address)?;
        self.p.stores.push(StoreAccess {
            address,
            bytes,
            miss: Miss::Bytes,
            data: vec![data],
            mask: None,
        });
        Ok(())
    }

    pub(super) fn loaded_scalar(
        &mut self,
        ids: &[Id],
        start: u32,
        bytes: u32,
        sign: SignExtend,
    ) -> Bits {
        let piece = self.graph().piece(ids[start as usize / 16]);
        let mut value = lane_bits(&piece, start as usize % 16, bytes as usize);
        if sign == SignExtend::Sign {
            let count = 8 * bytes as usize;
            let top = value[count - 1];
            value[count..].fill(top);
        }
        value
    }

    /// The register to store the low `bytes` bytes of a scalar from.
    fn store_data(&mut self, value: &Bits, bytes: u32) -> Inline<Id> {
        let count = 8 * bytes as usize;
        let mut piece = ANY_PIECE;
        let mut is_vector = true;
        for (index, bits) in value[..count].chunks_exact(8).enumerate() {
            match self.graph().byte_of_bits(bits) {
                Some(byte) => {
                    if let Byte::Of(id, _) = byte {
                        is_vector &= self.graph().is_vector(id);
                    }
                    piece[index] = byte;
                }
                None => is_vector = false,
            }
        }
        if is_vector {
            return self.graph().register(&piece);
        }
        // Bits above the stored part have no influence, so prefer a register
        // that already has the value.
        if let Bit::Of(id, 0) = value[0] {
            let is_low_part = value[..count]
                .iter()
                .enumerate()
                .all(|(index, bit)| *bit == Bit::Of(id, index as u8));
            if is_low_part && !self.graph().is_vector(id) && self.graph().as_mux(id).is_none() {
                return Ok(id);
            }
        }
        let mut low = *value;
        low[count..].fill(Bit::Const(false));
        self.graph().scalar(&low)
    }

    fn masked_load(
        &mut self,
        dst: VReg,
        condition: VReg,
        address: &Address,
        bytes: u32,
        sign: SignExtend,
    ) -> Inline<()> {
        let mut condition = self.read_scalar(condition)?[0];
        if condition == Bit::Const(false) {
            return Ok(());
        }
        if self.masked.ignores_conditions {
            condition = Bit::Const(true);
        }
        let is_adjacent = match address {
            Address::BaseOffset { base, .. } => self
                .masked
                .ranges
                .get(base)
                .is_some_and(|(start, end)| matches!(end - start, 1 | 2 | 4 | 8 | 16 | 32 | 64)),
            _ => false,
        };
        let value = match address {
            Address::BaseOffset { base, offset, .. } if is_adjacent => {
                let (start, end) = self.masked.ranges[base];
                if !self.masked.loaded.contains_key(base) {
                    let base_id = self.scalar_id(*base)?;
                    let address = self.add_constant(base_id, start);
                    let ids = self.load(address, (end - start) as u32, Miss::Helper)?;
                    self.masked.loaded.insert(*base, ids);
                }
                let ids = self.masked.loaded[base].clone();
                let position = (offset - start) as u32;
                if position % bytes != 0 {
                    return Err(NoInline);
                }
                self.loaded_scalar(&ids, position, bytes, sign)
            }
            address => return self.gather_element(dst, condition, address, bytes, sign),
        };
        if !matches!(dst, VReg::Virtual(_)) {
            return Err(NoInline);
        }
        let old = self.read_scalar(dst)?;
        let value = self.graph().mux(condition, &value, &old);
        self.write_scalar(dst, &value, OpWidth::W64)
    }

    fn masked_store(
        &mut self,
        src: &SrcOperand,
        condition: VReg,
        address: &Address,
        bytes: u32,
    ) -> Inline<()> {
        let condition = self.read_scalar(condition)?[0];
        if self.separate.is_scatter {
            return self.scatter_element(src, condition, address, bytes);
        }
        let data = self.read_operand(src)?;
        let (base, offset) = self.store_location(address)?;
        if *self.masked.store_base.get_or_insert(base) != base {
            return Err(NoInline);
        }
        self.masked.stores.push((offset, bytes, condition, data));
        Ok(())
    }

    /// The address of a conditional store as a register and a constant.
    fn store_location(&mut self, address: &Address) -> Inline<(Id, i64)> {
        if self.pin.is_some() {
            return Err(NoInline);
        }
        let (address, mut offset_bits) = match address {
            Address::X86Addr16(inner) => (&**inner, 16),
            Address::X86Addr32(inner) => (&**inner, 32),
            address => (address, 64),
        };
        let (base, segment, mut constant) = match address {
            Address::Direct(base) => (*base, None, 0),
            Address::BaseOffset { base, offset, .. } => (*base, None, *offset),
            Address::SegmentRel {
                segment,
                base: Some(base),
                index: None,
                disp,
                ..
            } => (*base, Some(*segment), *disp),
            _ => return Err(NoInline),
        };
        let mut offset = match self.sum_of_32_bits(base)? {
            Some((register, addend)) if offset_bits == 64 => {
                offset_bits = 32;
                constant += addend;
                register
            }
            _ => self.scalar_id(base)?,
        };
        if offset_bits < 64 {
            offset = self.graph().ubfx(offset, 0, offset_bits);
            self.masked.wrapping_offset = Some((offset, offset_bits));
        }
        let base = match segment {
            Some(segment) => {
                let base = self.segment_base(segment)?;
                self.graph().x3(X_ADD, offset, base)
            }
            None => offset,
        };
        Ok((base, constant))
    }

    /// The operands of `value` if it is the low half of the sum of a register
    /// and a constant.
    fn sum_of_32_bits(&mut self, value: VReg) -> Inline<Option<(Id, i64)>> {
        let bits = self.read_scalar(value)?;
        let Bit::Of(sum, 0) = bits[0] else {
            return Ok(None);
        };
        let is_low_half = bits.iter().enumerate().all(|(index, bit)| {
            *bit == if index < 32 {
                Bit::Of(sum, index as u8)
            } else {
                Bit::Const(false)
            }
        });
        let node = self.graph().node(sum);
        let is_sum = node.op
            == Op::Insn {
                word: X_ADD,
                tied: false,
            };
        let &[register, addend] = &node.args[..] else {
            return Ok(None);
        };
        let Op::Imm(addend) = self.graph().node(addend).op else {
            return Ok(None);
        };
        Ok((is_low_half && is_sum && addend < 1 << 12).then_some((register, addend as i64)))
    }

    /// Combine the conditional stores into one access with a mask.
    pub(super) fn finish_masked_stores(&mut self) -> Inline<()> {
        if !self.masked.all_required.is_empty() {
            let conditions = std::mem::take(&mut self.masked.all_required);
            self.require_all(&conditions)?;
        }
        let checked = self.masked.checked_store.take();
        let Some(base) = self.masked.store_base.take() else {
            return if checked.is_none() {
                Ok(())
            } else {
                Err(NoInline)
            };
        };
        let stores = std::mem::take(&mut self.masked.stores);
        let start = stores.iter().map(|store| store.0).min().ok_or(NoInline)?;
        let end = stores
            .iter()
            .map(|store| store.0 + i64::from(store.1))
            .max()
            .ok_or(NoInline)?;
        let lane = stores[0].1;
        let bytes = u32::try_from(end - start).map_err(|_| NoInline)?;
        if !matches!(bytes, 1 | 2 | 4 | 8 | 16 | 32 | 64) || !self.p.stores.is_empty() {
            return Err(NoInline);
        }
        // The fast TLB must cover all elements, so it also does this check.
        if checked.is_some_and(|operand| operand != (base, start, bytes)) {
            return Err(NoInline);
        }
        let mut data: Vector = [ANY_PIECE; 4];
        let mut mask = ZERO_BITS;
        for (offset, size, condition, value) in &stores {
            let position = (offset - start) as usize;
            if *size != lane || position % lane as usize != 0 {
                return Err(NoInline);
            }
            let value = self.lane_bytes(value, lane)?;
            let (piece, byte) = (position / 16, position % 16);
            data[piece][byte..byte + value.len()].copy_from_slice(&value);
            mask[position / lane as usize] = *condition;
        }
        let ids: Vec<Id> = data[..pieces(bytes)]
            .iter()
            .map(|piece| self.graph().register(piece))
            .collect::<Inline<_>>()?;
        let mask = self.graph().scalar(&mask)?;
        if let Some((offset, bits)) = self.masked.wrapping_offset.take() {
            // The offset of each element wraps. The access is contiguous only
            // if that of the last byte does not.
            if start < 0 {
                return Err(NoInline);
            }
            let last = self.add_constant(offset, end - 1);
            let carry = self.graph().ubfx(last, bits, 1);
            self.p.guards.push((carry, Failure::Helper));
        }
        let mut address = self.add_constant(base, start);
        if self.mode32 {
            address = self.graph().ubfx(address, 0, 32);
        }
        self.p.stores.push(StoreAccess {
            address,
            bytes,
            miss: Miss::Bytes,
            data: ids,
            mask: Some((mask, lane)),
        });
        Ok(())
    }

    /// Use the helper unless all of `conditions` are set.
    fn require_all(&mut self, conditions: &[Bit]) -> Inline<()> {
        let variable: Vec<Bit> = conditions
            .iter()
            .copied()
            .filter(|bit| *bit != Bit::Const(true))
            .collect();
        if variable.is_empty() {
            return Ok(());
        }
        if variable.len() > 63 || variable.contains(&Bit::Const(false)) {
            return Err(NoInline);
        }
        let mut bits = ZERO_BITS;
        bits[..variable.len()].copy_from_slice(&variable);
        let actual = self.graph().scalar(&bits)?;
        let wanted = self.graph().imm((1 << variable.len()) - 1);
        let missing = self.graph().x3(X_EOR, actual, wanted);
        self.p.guards.push((missing, Failure::Helper));
        Ok(())
    }
}
