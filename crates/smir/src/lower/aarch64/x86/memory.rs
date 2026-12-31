//! Effective addresses, plain loads and stores.
//!
//! An access first looks up its page in the fast TLB of the MMU, whose entries
//! only describe plain RAM that the current privilege level may read or write.
//! A miss calls the runtime, which completes the access and fills the entry. If
//! the runtime declines, for a fault, MMIO or a page with translated code, the
//! interpreter runs the instruction.

use crate::abi::aarch64::x86_guest::{
    X86_HOST_ADDRESS_ALIGNED, X86_HOST_ADDRESS_WRITE, X86A64ExtState,
};
use crate::abi::aarch64::{A64_FAST_TLB_BITS, A64FastTlbEntry, Aarch64GuestRegs};
use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{
    Address, ArchReg, FenceKind, MemWidth, OpWidth, SignExtend, SrcOperand, VReg, X86Reg,
};
use crate::lower::LowerError;

use super::super::x86_simd::Pin;
use super::alu::Operand;
use super::asm::{Asm, Label, Logic, SP, ZR};
use super::state::{EXT_POINTER, guest_gpr};
use super::windows::{Lookup, WindowLookup};
use super::{
    ColdKind, MissedAccess, READ_TLB, RegionEmitter, ResolvedTsoStrategy, S0, S1, S2, STATE,
    WRITE_TLB, X86_CALLOUT_SEGMENT_FS, X86_CALLOUT_SEGMENT_GS, frame, unsupported,
};

const PAGE_BITS: u32 = 12;
const PAGE_MASK: u64 = !0xfff;

/// Where the state holds the base of a segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SegmentBase {
    /// Offset in [`Aarch64GuestRegs`].
    State(usize),
    /// Offset in [`X86A64ExtState`].
    Extension(usize),
}

impl SegmentBase {
    pub(super) const ES: Self = Self::extension(0);
    pub(super) const CS: Self = Self::extension(1);
    pub(super) const SS: Self = Self::extension(2);
    pub(super) const DS: Self = Self::extension(3);

    const fn extension(index: usize) -> Self {
        Self::Extension(X86A64ExtState::SEGMENT_BASES_OFFSET as usize + 8 * index)
    }

    pub(super) fn of(register: VReg) -> Result<Self, LowerError> {
        match register {
            VReg::Arch(ArchReg::X86(X86Reg::FsBase)) => {
                Ok(Self::State(Aarch64GuestRegs::X86_FS_BASE_OFFSET as usize))
            }
            VReg::Arch(ArchReg::X86(X86Reg::GsBase)) => {
                Ok(Self::State(Aarch64GuestRegs::X86_GS_BASE_OFFSET as usize))
            }
            VReg::Arch(ArchReg::X86(X86Reg::EsBase)) => Ok(Self::ES),
            VReg::Arch(ArchReg::X86(X86Reg::CsBase)) => Ok(Self::CS),
            VReg::Arch(ArchReg::X86(X86Reg::SsBase)) => Ok(Self::SS),
            VReg::Arch(ArchReg::X86(X86Reg::DsBase)) => Ok(Self::DS),
            register => Err(unsupported(format!("segment base {register:?}"))),
        }
    }

    /// Number of the segment for [`X86_CALLOUT_SEGMENT_SHIFT`].
    ///
    /// [`X86_CALLOUT_SEGMENT_SHIFT`]: super::X86_CALLOUT_SEGMENT_SHIFT
    pub(super) fn callout_number(self) -> u64 {
        const FS: usize = Aarch64GuestRegs::X86_FS_BASE_OFFSET as usize;
        match self {
            Self::State(FS) => X86_CALLOUT_SEGMENT_FS,
            Self::State(_) => X86_CALLOUT_SEGMENT_GS,
            Self::Extension(offset) => {
                let first = X86A64ExtState::SEGMENT_BASES_OFFSET as usize;
                1 + (offset - first) as u64 / 8
            }
        }
    }
}

/// A guest address in terms of the host registers that hold its parts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct EffectiveAddress {
    base: Option<u8>,
    /// Index register and log2 of its scale.
    index: Option<(u8, u32)>,
    displacement: i64,
    segment: Option<SegmentBase>,
    /// The offset within the segment wraps at 16, 32 or 64 bits.
    offset_bits: u32,
    /// Linear addresses have 32 bits.
    linear32: bool,
}

impl EffectiveAddress {
    /// The linear address in a host register.
    pub(super) fn register(base: u8) -> Self {
        Self {
            base: Some(base),
            index: None,
            displacement: 0,
            segment: None,
            offset_bits: 64,
            linear32: false,
        }
    }

    /// The register that selects the object of most accesses with this address.
    pub(super) fn object_register(&self) -> Option<u8> {
        self.base.or(self.index.map(|(index, _)| index))
    }

    /// The linear address `displacement` bytes behind the one in a host register.
    pub(super) fn displaced(base: u8, displacement: i64) -> Self {
        Self {
            displacement,
            ..Self::register(base)
        }
    }

    /// The offset `register`, modulo `2^bits`, in a segment. Linear addresses
    /// have 32 bits outside 64-bit mode.
    pub(super) fn segmented(
        register: u8,
        bits: u32,
        segment: Option<SegmentBase>,
        mode32: bool,
    ) -> Self {
        Self {
            segment,
            offset_bits: bits,
            linear32: mode32,
            ..Self::register(register)
        }
    }

    /// Compute the offset within the segment modulo `2^bits`.
    pub(super) fn wrap_offset(&mut self, bits: u32) {
        self.offset_bits = self.offset_bits.min(bits);
    }

    /// Whether the linear address is a 64-bit register plus the displacement.
    pub(super) fn is_displaced_base(&self) -> bool {
        self.base.is_some()
            && self.index.is_none()
            && self.segment.is_none()
            && self.offset_bits == 64
            && !self.linear32
    }
}

/// Loads that complete in cold code.
#[derive(Clone, Copy, Debug)]
pub(super) struct ColdLoad {
    address: EffectiveAddress,
    /// log2 of the access size.
    size: u32,
    signed: bool,
    target: u8,
    pub resume: Label,
}

/// Stores that complete in cold code.
#[derive(Clone, Copy, Debug)]
pub(super) struct ColdStore {
    address: EffectiveAddress,
    size: u32,
    source: Source,
    pub resume: Label,
}

/// Checked addresses that cold code completes.
#[derive(Clone, Copy, Debug)]
pub(super) struct ColdAddress {
    address: EffectiveAddress,
    size: u32,
    write: bool,
    miss: AddressMiss,
    out: u8,
    pub resume: Label,
}

/// What happens with an operand whose page misses the fast TLB, for code that
/// uses its host address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AddressMiss {
    /// The runtime translates the address, which can make the page dirty. That
    /// is right if the instruction writes the operand in any case and nothing
    /// else in it can fault.
    Translate,
    /// The same for an operand that has to be aligned.
    TranslateAligned,
    /// The interpreter runs the instruction.
    Interpret,
}

/// Value of a store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Source {
    Reg(u8),
    Imm(u64),
}

/// A load and a later store of the same operand, which a condition may cancel.
/// The load checks the address for both, so that nothing can fault between them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ReadModifyWrite {
    pub load: usize,
    pub store: usize,
    pub is_conditional: bool,
}

/// Host address of a guest operand that passed the fast TLB check: the sum of
/// its parts, of which one besides the base can be present.
#[derive(Clone, Copy, Debug)]
pub(super) struct HostAddress {
    base: u8,
    index: Option<u8>,
    /// Distance by which the index is shifted left: 0 or log2 of the access size.
    shift: u32,
    displacement: i64,
}

impl HostAddress {
    /// The address in a host register.
    pub(super) fn register(base: u8) -> Self {
        Self {
            base,
            index: None,
            shift: 0,
            displacement: 0,
        }
    }

    /// The address `displacement` bytes behind the one in a host register.
    pub(super) fn displaced(base: u8, displacement: i64) -> Self {
        Self {
            displacement,
            ..Self::register(base)
        }
    }

    fn sum(base: u8, index: u8) -> Self {
        Self {
            index: Some(index),
            ..Self::register(base)
        }
    }
}

/// log2 of a general-purpose access size.
pub(super) fn access_size(width: MemWidth) -> Result<u32, LowerError> {
    match width {
        MemWidth::B1 => Ok(0),
        MemWidth::B2 => Ok(1),
        MemWidth::B4 => Ok(2),
        MemWidth::B8 => Ok(3),
        width => Err(unsupported(format!("scalar access of {width:?}"))),
    }
}

/// Find the only memory operand of an instruction that loads and stores it.
pub(super) fn find_read_modify_write(
    ops: &[SmirOp],
    may_exit: fn(&OpKind) -> bool,
) -> Option<ReadModifyWrite> {
    let mut accesses = ops
        .iter()
        .enumerate()
        .filter(|(_, op)| op.kind.reads_memory() || op.kind.writes_memory());
    let (load, first) = accesses.next()?;
    let (store, second) = accesses.next()?;
    if accesses.next().is_some() {
        return None;
    }
    let OpKind::Load {
        addr: load_address,
        width: load_width,
        sign: SignExtend::Zero,
        ..
    } = &first.kind
    else {
        return None;
    };
    let (OpKind::Store {
        addr: store_address,
        width: store_width,
        ..
    }
    | OpKind::PredStore {
        addr: store_address,
        width: store_width,
        ..
    }) = &second.kind
    else {
        return None;
    };
    if load_address != store_address || load_width != store_width {
        return None;
    }
    let address_registers = first.kind.source_vregs();
    let unchanged = ops[load..store].iter().all(|op| {
        op.kind
            .dests()
            .iter()
            .all(|dst| !address_registers.contains(dst))
    });
    let completes = ops[load + 1..]
        .iter()
        .enumerate()
        .all(|(index, op)| load + 1 + index == store || !may_exit(&op.kind));
    (unchanged && completes).then_some(ReadModifyWrite {
        load,
        store,
        is_conditional: matches!(second.kind, OpKind::PredStore { .. }),
    })
}

/// Whether `second` only extends what `first` loads.
pub(super) fn is_extending_load(first: &SmirOp, second: &SmirOp) -> bool {
    let OpKind::Load {
        dst: loaded @ VReg::Virtual(_),
        width,
        sign,
        ..
    } = &first.kind
    else {
        return false;
    };
    let (src, from_width, to_width, wanted) = match &second.kind {
        OpKind::ZeroExtend {
            src,
            from_width,
            to_width,
            ..
        } => (src, from_width, to_width, SignExtend::Zero),
        OpKind::SignExtend {
            src,
            from_width,
            to_width,
            ..
        } => (src, from_width, to_width, SignExtend::Sign),
        _ => return false,
    };
    src == loaded
        && *sign == wanted
        && from_width.bits() == width.bytes() * 8
        && matches!(to_width, OpWidth::W32 | OpWidth::W64)
        && second.x86_hint.is_none()
}

impl RegionEmitter<'_> {
    // ---------------------------------------------------------------------
    // Addresses
    // ---------------------------------------------------------------------

    fn address_register(&mut self, reg: VReg) -> Result<u8, LowerError> {
        match reg {
            VReg::Imm(_) => Err(unsupported("address with an immediate register")),
            reg => self.read(reg, S0),
        }
    }

    pub(super) fn effective_address(
        &mut self,
        address: &Address,
    ) -> Result<EffectiveAddress, LowerError> {
        let mut result = EffectiveAddress {
            base: None,
            index: None,
            displacement: 0,
            segment: None,
            offset_bits: 64,
            linear32: self.options.mode32,
        };
        let address = match address {
            Address::X86Addr32(inner) => {
                result.offset_bits = 32;
                &**inner
            }
            Address::X86Addr16(inner) => {
                result.offset_bits = 16;
                &**inner
            }
            address => address,
        };
        let shift = |scale: &u8| match scale {
            1 | 2 | 4 | 8 => Ok(scale.trailing_zeros()),
            scale => Err(unsupported(format!("address scale {scale}"))),
        };
        match address {
            Address::Direct(base) => result.base = Some(self.address_register(*base)?),
            Address::BaseOffset { base, offset, .. } => {
                result.base = Some(self.address_register(*base)?);
                result.displacement = *offset;
            }
            Address::BaseIndexScale {
                base,
                index,
                scale,
                disp,
                ..
            } => {
                if let Some(base) = base {
                    result.base = Some(self.address_register(*base)?);
                }
                result.index = Some((self.address_register(*index)?, shift(scale)?));
                result.displacement = i64::from(*disp);
            }
            Address::PcRel {
                offset,
                base: Some(base),
                ..
            } => result.displacement = base.wrapping_add(*offset as u64) as i64,
            Address::Absolute(address) => result.displacement = *address as i64,
            Address::SegmentRel {
                segment,
                base,
                index,
                scale,
                disp,
            } => {
                result.segment = Some(SegmentBase::of(*segment)?);
                if let Some(base) = base {
                    result.base = Some(self.address_register(*base)?);
                }
                if let Some(index) = index {
                    result.index = Some((self.address_register(*index)?, shift(scale)?));
                }
                result.displacement = *disp;
            }
            address => return Err(unsupported(format!("address {address:?}"))),
        }
        Ok(result)
    }

    /// Compute the linear address. Returns the register that holds it, which
    /// is `out` or an unchanged base register. Writes `S2`, which `out` must
    /// not be.
    pub(super) fn emit_address(&mut self, address: &EffectiveAddress, out: u8) -> u8 {
        let x = address.offset_bits == 64;
        let displacement = address.displacement;
        if let (None, None, Some(segment)) = (address.base, address.index, address.segment)
            && x
            && !address.linear32
        {
            self.emit_segment_base(segment, out);
            self.asm.add_imm(true, out, out, displacement, S2);
            return out;
        }
        let asm = &mut self.asm;
        let mut reg = out;
        match (address.base, address.index) {
            (Some(base), None) if displacement == 0 => {
                if x {
                    reg = base;
                } else {
                    asm.mov(false, out, base);
                }
            }
            (Some(base), None) => asm.add_imm(x, out, base, displacement, S2),
            (Some(base), Some((index, shift))) => {
                asm.addsub(x, false, false, out, base, index, shift);
                if displacement != 0 {
                    asm.add_imm(x, out, out, displacement, S2);
                }
            }
            (None, Some((index, shift))) => {
                asm.lsl_imm(x, out, index, shift);
                if displacement != 0 {
                    asm.add_imm(x, out, out, displacement, S2);
                }
            }
            (None, None) => {
                let value = displacement as u64;
                asm.movi(out, if x { value } else { u64::from(value as u32) });
            }
        }
        if address.offset_bits == 16 {
            asm.ubfx(false, out, reg, 0, 16);
            reg = out;
        }
        if let Some(segment) = address.segment {
            self.emit_segment_base(segment, S2);
            self.asm.add(true, out, reg, S2);
            reg = out;
        }
        // 32-bit operations have already truncated an address without a base.
        if address.linear32 && (x || address.segment.is_some()) {
            self.asm.mov(false, out, reg);
            reg = out;
        }
        reg
    }

    fn emit_segment_base(&mut self, segment: SegmentBase, out: u8) {
        let asm = &mut self.asm;
        match segment {
            SegmentBase::State(offset) => asm.ldr(3, out, STATE, offset),
            SegmentBase::Extension(offset) => {
                asm.ldr(3, out, STATE, EXT_POINTER);
                asm.ldr(3, out, out, offset);
            }
        }
    }

    // ---------------------------------------------------------------------
    // Fast TLB
    // ---------------------------------------------------------------------

    /// Translate an operand of `1 << size` bytes, or branch to `miss`. The
    /// result uses `S2` and one of `S0` and the guest register that holds the
    /// address. `S1` is free afterwards.
    fn emit_translation(
        &mut self,
        address: &EffectiveAddress,
        size: u32,
        write: bool,
        miss: Label,
    ) -> HostAddress {
        self.emit_translation_with(address, size, write, miss, false)
    }

    /// Like [`Self::emit_translation`], which has to follow at `other` for an
    /// operand without natural alignment.
    fn emit_aligned_translation(
        &mut self,
        address: &EffectiveAddress,
        size: u32,
        write: bool,
        other: Label,
    ) -> HostAddress {
        self.emit_translation_with(address, size, write, other, true)
    }

    fn emit_translation_with(
        &mut self,
        address: &EffectiveAddress,
        size: u32,
        write: bool,
        miss: Label,
        only_aligned: bool,
    ) -> HostAddress {
        let linear = self.emit_address(address, S0);
        self.emit_entry(linear, write, S2);
        if size == 0 || only_aligned {
            // The operand does not cross into the next page. A tag has no bits
            // below the page number, so what is left of the address there tells
            // whether the operand is aligned. This keeps `S0`.
            let mask = PAGE_MASK | ((1 << size) - 1);
            self.asm.eor(true, S1, S1, linear);
            let encoded = self.asm.try_logic_imm(true, Logic::And, S1, S1, mask);
            debug_assert!(encoded);
            self.asm.cbnz(true, S1, miss);
            if let Some(slot) = self.expected_distance(address).filter(|_| !write) {
                self.emit_expected_distance(slot);
            }
            return HostAddress::sum(S2, linear);
        }
        let host = if linear == S0 {
            self.asm.add(true, S2, S2, S0);
            HostAddress::register(S2)
        } else {
            HostAddress::sum(S2, linear)
        };
        self.emit_page_test(linear, 1 << size, miss);
        host
    }

    /// Whether most operands of `1 << size` bytes get a shorter test than the
    /// complete one. With software TSO, the access tests the alignment itself.
    fn tests_alignment_first(&self, size: u32) -> bool {
        let is_plain = matches!(
            self.options.tso,
            ResolvedTsoStrategy::Relaxed | ResolvedTsoStrategy::HardwareAppleTso
        );
        is_plain && size != 0
    }

    /// Load the entry for the page of a linear address, its tag to `S1`.
    pub(super) fn emit_entry(&mut self, linear: u8, write: bool, distance: u8) {
        let asm = &mut self.asm;
        let tlb = if write { WRITE_TLB } else { READ_TLB };
        let entry_shift = A64FastTlbEntry::SIZE.trailing_zeros();
        asm.ubfx(true, S1, linear, PAGE_BITS, A64_FAST_TLB_BITS);
        asm.addsub(true, false, false, S1, tlb, S1, entry_shift);
        asm.ldp(S1, distance, S1, 0);
    }

    /// Branch to `miss` unless `bytes` bytes from `linear` are in the page whose
    /// tag is in `S1`. `linear` can be `S0`, which this writes.
    pub(super) fn emit_page_test(&mut self, linear: u8, bytes: u32, miss: Label) {
        let asm = &mut self.asm;
        // The entry describes the page of the first byte. Comparing it with the
        // page of the last byte also rejects operands that cross into the next
        // page, because that page has a different index.
        let mut last = linear;
        if bytes != 1 {
            let encoded = asm.try_addsub_imm(true, false, false, S0, linear, u64::from(bytes) - 1);
            debug_assert!(encoded);
            last = S0;
        }
        let encoded = asm.try_logic_imm(true, Logic::And, S0, last, PAGE_MASK);
        debug_assert!(encoded);
        asm.eor(true, S1, S1, S0);
        asm.cbnz(true, S1, miss);
    }

    /// Translate an operand with a window, or branch to `separate`. The result
    /// uses the register of the window. The scratch registers are free
    /// afterwards.
    fn emit_window_translation(
        &mut self,
        address: &EffectiveAddress,
        lookup: WindowLookup,
        separate: Label,
    ) -> HostAddress {
        let pointer = lookup.window.pointer;
        match lookup.opens {
            Some(range) => {
                let lowest = EffectiveAddress {
                    displacement: address.displacement.wrapping_sub(range.offset),
                    ..*address
                };
                let linear = self.emit_address(&lowest, S0);
                if let Some(slot) = self.expected_distance(address) {
                    self.emit_entry(linear, range.writes, S2);
                    self.asm.ldr(3, pointer, STATE, slot);
                    self.asm.eor(true, S2, S2, pointer);
                    self.asm.add(true, pointer, pointer, linear);
                    self.emit_page_test(linear, range.bytes, separate);
                    self.emit_distance_test(slot, pointer);
                } else {
                    self.emit_entry(linear, range.writes, pointer);
                    self.asm.add(true, pointer, pointer, linear);
                    self.emit_page_test(linear, range.bytes, separate);
                }
            }
            None => self.asm.cbz(true, pointer, separate),
        }
        HostAddress::displaced(pointer, lookup.displacement)
    }

    /// The host address of an operand of `1 << size` bytes, with the translation
    /// from the guard of its loop. It uses `S2`. The other scratch registers are
    /// free afterwards.
    fn emit_pinned_operand(
        &mut self,
        address: &EffectiveAddress,
        size: u32,
        pin: Pin,
    ) -> HostAddress {
        debug_assert!(
            address.segment.is_none() && address.offset_bits == 64 && !address.linear32,
            "an address that is no sum of registers has no pin"
        );
        let asm = &mut self.asm;
        asm.ldr(3, S2, STATE, pin.slot);
        let displacement = address.displacement.wrapping_sub(pin.displacement);
        let base = address.base.filter(|_| !pin.has_base);
        let base = base.map(|base| (base, 0));
        let mut terms = base.into_iter().chain(address.index).peekable();
        while let Some((register, shift)) = terms.next() {
            let is_last = terms.peek().is_none();
            if is_last && displacement == 0 && (shift == 0 || shift == size) {
                return HostAddress {
                    shift,
                    ..HostAddress::sum(S2, register)
                };
            }
            asm.addsub(true, false, false, S2, S2, register, shift);
        }
        HostAddress::displaced(S2, displacement)
    }

    /// Compute a host address. Returns the register that holds it, which is
    /// `out` or an unchanged part of the address. Writes `S1` only if `out` is
    /// not.
    fn emit_host_address(&mut self, host: HostAddress, out: u8) -> u8 {
        match host.index {
            Some(index) => self
                .asm
                .addsub(true, false, false, out, host.base, index, host.shift),
            None if host.displacement == 0 => return host.base,
            None => self
                .asm
                .add_imm(true, out, host.base, host.displacement, S1),
        }
        out
    }

    /// Give later accesses of a run a lookup of their own.
    pub(super) fn close_window(&mut self, pointer: Option<u8>) {
        if let Some(pointer) = pointer {
            self.asm.movi(pointer, 0);
        }
    }

    /// Translate an operand for reading and writing into one register. The
    /// interpreter runs the instruction if native code must not access the
    /// operand, so this has to precede every effect of the instruction.
    pub(super) fn emit_writable_address(
        &mut self,
        address: &EffectiveAddress,
        size: u32,
        miss: AddressMiss,
        out: u8,
    ) -> Result<(), LowerError> {
        self.emit_writable_address_with(address, size, miss, out, Lookup::Separate)
    }

    fn emit_writable_address_with(
        &mut self,
        address: &EffectiveAddress,
        size: u32,
        miss: AddressMiss,
        out: u8,
        lookup: Lookup,
    ) -> Result<(), LowerError> {
        if self.options.no_memory {
            return Err(unsupported("inline memory access"));
        }
        let record = self.insn.record;
        self.records[record].resumed = true;
        let access = ColdAddress {
            address: *address,
            size,
            write: true,
            miss,
            out,
            resume: self.asm.label(),
        };
        match lookup {
            Lookup::Window(lookup) => {
                let separate = self.cold_stub(ColdKind::SeparateAddress {
                    record,
                    access,
                    opened: lookup.opened(),
                });
                let host = self.emit_window_translation(address, lookup, separate);
                self.emit_address_result(host, out);
            }
            Lookup::Page(pin) => {
                let host = self.emit_pinned_operand(address, size, pin);
                self.emit_address_result(host, out);
            }
            _ if self.tests_alignment_first(size) => {
                let other = self.cold_stub(ColdKind::SeparateAddress {
                    record,
                    access,
                    opened: None,
                });
                let host = self.emit_aligned_translation(address, size, true, other);
                self.emit_address_result(host, out);
            }
            _ => self.emit_separate_address(record, access),
        }
        self.asm.bind(access.resume);
        Ok(())
    }

    pub(super) fn emit_separate_address(&mut self, record: usize, access: ColdAddress) {
        let miss = match access.miss {
            AddressMiss::Interpret => self.cold_address_callout(record, &access),
            _ => self.cold_stub(ColdKind::Address { record, access }),
        };
        let host = self.emit_translation(&access.address, access.size, access.write, miss);
        self.emit_address_result(host, access.out);
    }

    /// Queue a stub that lets the interpreter run an instruction whose operand
    /// native code cannot access.
    fn cold_address_callout(&mut self, record: usize, access: &ColdAddress) -> Label {
        let missed = MissedAccess {
            address: access.address,
            write: access.write,
        };
        self.cold_callout_of(record, Some(missed))
    }

    /// Let the runtime translate an address that missed the fast TLB. The
    /// interpreter runs the instruction if native code must not access the
    /// operand, or cannot do it at once.
    pub(super) fn emit_cold_address(
        &mut self,
        record: usize,
        access: ColdAddress,
    ) -> Result<(), LowerError> {
        self.emit_linear_address(&access.address);
        let mut kind = 0;
        if access.write {
            kind |= X86_HOST_ADDRESS_WRITE;
        }
        if access.miss == AddressMiss::TranslateAligned {
            kind |= X86_HOST_ADDRESS_ALIGNED;
        }
        self.asm.movi(S1, (1 << access.size) | kind << 8);
        let thunk = self.thunks.host_address(&mut self.asm);
        self.asm.bl(thunk);
        let declined = self.cold_address_callout(record, &access);
        self.asm.cbz(true, S0, declined);
        if access.out != S0 {
            self.asm.mov(true, access.out, S0);
        }
        self.asm.b(access.resume);
        Ok(())
    }

    fn emit_address_result(&mut self, host: HostAddress, out: u8) {
        let reg = self.emit_host_address(host, out);
        if reg != out {
            self.asm.mov(true, out, reg);
        }
    }

    /// Translate `1 << size` bytes, which hold several operands, into one
    /// register. The interpreter runs the instruction if they are not all in one
    /// page of RAM, so this has to precede every effect of the instruction.
    pub(super) fn emit_range_address(
        &mut self,
        address: &EffectiveAddress,
        size: u32,
        write: bool,
        out: u8,
    ) -> Result<(), LowerError> {
        if self.options.no_memory {
            return Err(unsupported("inline memory access"));
        }
        let record = self.insn.record;
        self.records[record].resumed = true;
        let access = ColdAddress {
            address: *address,
            size,
            write,
            miss: AddressMiss::Translate,
            out,
            resume: self.asm.label(),
        };
        self.emit_separate_address(record, access);
        self.asm.bind(access.resume);
        Ok(())
    }

    /// Load `1 << size` bytes from a range that [`Self::emit_range_address`] has
    /// translated.
    pub(super) fn emit_range_load(&mut self, host: HostAddress, size: u32, target: u8) {
        let access = ColdLoad {
            address: EffectiveAddress::register(host.base),
            size,
            signed: false,
            target,
            resume: self.asm.label(),
        };
        self.emit_host_load(host, access);
        self.asm.bind(access.resume);
    }

    // ---------------------------------------------------------------------
    // Loads and stores
    // ---------------------------------------------------------------------

    /// Load `1 << size` bytes into `target`, which may be a scratch register.
    /// Sign extension reaches bit 63.
    pub(super) fn emit_load(
        &mut self,
        address: &EffectiveAddress,
        size: u32,
        signed: bool,
        target: u8,
    ) -> Result<(), LowerError> {
        self.emit_load_with(address, size, signed, target, Lookup::Separate)
    }

    fn emit_load_with(
        &mut self,
        address: &EffectiveAddress,
        size: u32,
        signed: bool,
        target: u8,
        lookup: Lookup,
    ) -> Result<(), LowerError> {
        if self.options.no_memory {
            return Err(unsupported("inline memory access"));
        }
        let record = self.insn.record;
        self.records[record].resumed = true;
        let access = ColdLoad {
            address: *address,
            size,
            signed,
            target,
            resume: self.asm.label(),
        };
        match lookup {
            Lookup::Window(lookup) => {
                let separate = self.cold_stub(ColdKind::SeparateLoad {
                    record,
                    access,
                    opened: lookup.opened(),
                });
                let host = self.emit_window_translation(address, lookup, separate);
                self.emit_host_load(host, access);
            }
            Lookup::Page(pin) => {
                let host = self.emit_pinned_operand(address, size, pin);
                self.emit_host_load(host, access);
            }
            _ if self.tests_alignment_first(size) => {
                let other = self.cold_stub(ColdKind::SeparateLoad {
                    record,
                    access,
                    opened: None,
                });
                let host = self.emit_aligned_translation(address, size, false, other);
                self.emit_host_load(host, access);
            }
            _ => self.emit_separate_load(record, access),
        }
        self.asm.bind(access.resume);
        Ok(())
    }

    /// Load with a lookup for the operand alone.
    pub(super) fn emit_separate_load(&mut self, record: usize, access: ColdLoad) {
        let miss = self.cold_stub(ColdKind::Load { record, access });
        let host = self.emit_translation(&access.address, access.size, false, miss);
        self.emit_host_load(host, access);
    }

    /// Load from a translated address in program order.
    fn emit_host_load(&mut self, host: HostAddress, access: ColdLoad) {
        let ColdLoad {
            size,
            signed,
            target,
            ..
        } = access;
        match self.options.tso {
            ResolvedTsoStrategy::Relaxed | ResolvedTsoStrategy::HardwareAppleTso => {
                match host.index {
                    Some(index) => {
                        let index = (index, host.shift);
                        self.asm.ldr_index(size, signed, target, host.base, index);
                    }
                    None => {
                        let (base, displacement) = self.emit_displacement(host, size);
                        self.asm
                            .ldr_displaced(size, signed, target, base, displacement);
                    }
                }
                return;
            }
            ResolvedTsoStrategy::SoftwareLrcpc => {
                self.emit_host_operand(host);
                if size != 0 {
                    let unaligned = self.cold_stub(ColdKind::UnalignedLoad(access));
                    self.emit_alignment_test(size);
                    self.asm.cbnz(true, S0, unaligned);
                }
                self.asm.ldapr(size, target, S2);
            }
            _ => {
                self.emit_host_operand(host);
                self.asm.ldr(size, target, S2, 0);
                self.asm.dmb_ishld();
            }
        }
        self.emit_sign_extension(access);
    }

    /// Base register and displacement of an access of `1 << size` bytes to an
    /// address without an index. Can write `S1` and `S2`.
    fn emit_displacement(&mut self, host: HostAddress, size: u32) -> (u8, i64) {
        if Asm::has_displacement(size, host.displacement) {
            (host.base, host.displacement)
        } else {
            (self.emit_host_address(host, S2), 0)
        }
    }

    /// Put a host address into `S2`.
    fn emit_host_operand(&mut self, host: HostAddress) {
        let reg = self.emit_host_address(host, S2);
        if reg != S2 {
            self.asm.mov(true, S2, reg);
        }
    }

    fn emit_sign_extension(&mut self, access: ColdLoad) {
        if access.signed && access.size < 3 {
            self.asm
                .sext(access.target, access.target, 8 << access.size);
        }
    }

    pub(super) fn emit_store(
        &mut self,
        address: &EffectiveAddress,
        size: u32,
        source: Source,
    ) -> Result<(), LowerError> {
        self.emit_store_with(address, size, source, Lookup::Separate)
    }

    fn emit_store_with(
        &mut self,
        address: &EffectiveAddress,
        size: u32,
        source: Source,
        lookup: Lookup,
    ) -> Result<(), LowerError> {
        if self.options.no_memory {
            return Err(unsupported("inline memory access"));
        }
        let record = self.insn.record;
        self.records[record].resumed = true;
        let access = ColdStore {
            address: *address,
            size,
            source,
            resume: self.asm.label(),
        };
        match lookup {
            Lookup::Window(lookup) => {
                let separate = self.cold_stub(ColdKind::SeparateStore {
                    record,
                    access,
                    opened: lookup.opened(),
                });
                let host = self.emit_window_translation(address, lookup, separate);
                self.emit_host_store(host, size, source, Some(access));
            }
            Lookup::Page(pin) => {
                let host = self.emit_pinned_operand(address, size, pin);
                self.emit_host_store(host, size, source, Some(access));
            }
            _ if self.tests_alignment_first(size) => {
                let other = self.cold_stub(ColdKind::SeparateStore {
                    record,
                    access,
                    opened: None,
                });
                let host = self.emit_aligned_translation(address, size, true, other);
                self.emit_host_store(host, size, source, Some(access));
            }
            _ => self.emit_separate_store(record, access),
        }
        self.asm.bind(access.resume);
        Ok(())
    }

    /// Store with a lookup for the operand alone.
    pub(super) fn emit_separate_store(&mut self, record: usize, access: ColdStore) {
        let miss = self.cold_stub(ColdKind::Store { record, access });
        let host = self.emit_translation(&access.address, access.size, true, miss);
        self.emit_host_store(host, access.size, access.source, Some(access));
    }

    /// Store to a translated address in program order.
    pub(super) fn emit_host_store(
        &mut self,
        host: HostAddress,
        size: u32,
        source: Source,
        unaligned: Option<ColdStore>,
    ) {
        match self.options.tso {
            ResolvedTsoStrategy::Relaxed | ResolvedTsoStrategy::HardwareAppleTso => {
                let scratch = if host.index == Some(S0) { S1 } else { S0 };
                let value = self.emit_source(source, scratch);
                match host.index {
                    Some(index) => {
                        self.asm
                            .str_index(size, value, host.base, (index, host.shift));
                    }
                    None => {
                        let (base, displacement) = self.emit_displacement(host, size);
                        self.asm.str_displaced(size, value, base, displacement);
                    }
                }
            }
            strategy => {
                // Cold code expects the address of the operand in S2.
                let base = if unaligned.is_some() {
                    self.emit_host_operand(host);
                    S2
                } else {
                    self.emit_host_address(host, S2)
                };
                if strategy == ResolvedTsoStrategy::SoftwareLrcpc
                    && let Some(access) = unaligned
                {
                    if size != 0 {
                        let stub = self.cold_stub(ColdKind::UnalignedStore(access));
                        self.emit_alignment_test(size);
                        self.asm.cbnz(true, S0, stub);
                    }
                    let value = self.emit_source(source, S0);
                    self.asm.stlr(size, value, base);
                } else {
                    let value = self.emit_source(source, S0);
                    self.asm.dmb_ishst();
                    self.asm.str(size, value, base, 0);
                }
            }
        }
    }

    /// `S0` becomes nonzero if the address in `S2` is not naturally aligned.
    fn emit_alignment_test(&mut self, size: u32) {
        let mask = (1 << size) - 1;
        let encoded = self.asm.try_logic_imm(true, Logic::And, S0, S2, mask);
        debug_assert!(encoded);
    }

    fn emit_source(&mut self, source: Source, scratch: u8) -> u8 {
        match source {
            Source::Reg(reg) => reg,
            Source::Imm(0) => ZR,
            Source::Imm(value) => {
                self.asm.movi(scratch, value);
                scratch
            }
        }
    }

    pub(super) fn emit_unaligned_load(&mut self, access: ColdLoad) -> Result<(), LowerError> {
        self.asm.ldr(access.size, access.target, S2, 0);
        self.asm.dmb_ishld();
        self.emit_sign_extension(access);
        self.asm.b(access.resume);
        Ok(())
    }

    pub(super) fn emit_unaligned_store(&mut self, access: ColdStore) -> Result<(), LowerError> {
        let value = self.emit_source(access.source, S0);
        self.asm.dmb_ishst();
        self.asm.str(access.size, value, S2, 0);
        self.asm.b(access.resume);
        Ok(())
    }

    /// Complete a load that missed the fast TLB through the runtime.
    pub(super) fn emit_cold_load(
        &mut self,
        record: usize,
        access: ColdLoad,
    ) -> Result<(), LowerError> {
        self.emit_linear_address(&access.address);
        let size = 1u64 << access.size;
        self.asm.movi(S1, size | (u64::from(access.signed) << 8));
        let thunk = self.thunks.load(&mut self.asm);
        self.asm.bl(thunk);
        let declined = self.cold_stub(ColdKind::Callout {
            record,
            access: None,
        });
        self.asm.cbz(true, S1, declined);
        if access.target != S0 {
            self.asm.mov(true, access.target, S0);
        }
        self.asm.b(access.resume);
        Ok(())
    }

    /// Complete a store that missed the fast TLB through the runtime.
    pub(super) fn emit_cold_store(
        &mut self,
        record: usize,
        access: ColdStore,
    ) -> Result<(), LowerError> {
        self.emit_linear_address(&access.address);
        self.asm.movi(S2, 1 << access.size);
        self.asm.str(3, S2, SP, frame::ARG0);
        let value = self.emit_source(access.source, S1);
        if value != S1 {
            self.asm.mov(true, S1, value);
        }
        let thunk = self.thunks.store(&mut self.asm);
        self.asm.bl(thunk);
        let declined = self.cold_stub(ColdKind::Callout {
            record,
            access: None,
        });
        self.asm.cbz(true, S0, declined);
        self.asm.b(access.resume);
        Ok(())
    }

    /// Put the linear address of an operand into `S0`.
    fn emit_linear_address(&mut self, address: &EffectiveAddress) {
        let reg = self.emit_address(address, S0);
        if reg != S0 {
            self.asm.mov(true, S0, reg);
        }
    }

    // ---------------------------------------------------------------------
    // Operations
    // ---------------------------------------------------------------------

    /// Emit a load, store, address computation or fence.
    pub(super) fn emit_memory(&mut self, ops: &[SmirOp]) -> Result<bool, LowerError> {
        match &ops[0].kind {
            OpKind::Load {
                dst,
                addr,
                width,
                sign,
            } => {
                let merged = self
                    .insn
                    .read_modify_write
                    .is_some_and(|access| access.load == self.insn.op_index);
                if merged {
                    self.emit_merged_load(*dst, addr, *width)?;
                } else {
                    let signed = *sign == SignExtend::Sign;
                    self.emit_load_op(*dst, addr, *width, signed, ops.get(1))?;
                }
            }
            OpKind::Store { src, addr, width } => {
                self.emit_store_op(&SrcOperand::Reg(*src), addr, *width)?;
            }
            OpKind::PredLoad {
                dst: dst @ VReg::Virtual(_),
                cond,
                addr,
                width,
                signed,
            } => {
                let size = access_size(*width)?;
                let address = self.effective_address(addr)?;
                let cond = self.read(*cond, S0)?;
                let target = self.write(*dst)?;
                let skip = self.emit_cancellation(cond);
                self.emit_load(&address, size, *signed == SignExtend::Sign, target)?;
                self.asm.bind(skip);
            }
            OpKind::PredStore {
                src,
                cond,
                addr,
                width,
            } => {
                let cond = self.read(*cond, S0)?;
                let skip = self.emit_cancellation(cond);
                self.emit_store_op(src, addr, *width)?;
                self.asm.bind(skip);
            }
            OpKind::X86CheckAlignment { addr, alignment } if alignment.is_power_of_two() => {
                let address = self.effective_address(addr)?;
                let reg = self.emit_address(&address, S0);
                let mask = u64::from(*alignment) - 1;
                if mask != 0 {
                    // The interpreter raises the exception.
                    let misaligned = self.cold_callout(None);
                    let encoded = self.asm.try_logic_imm(true, Logic::And, S0, reg, mask);
                    debug_assert!(encoded);
                    self.asm.cbnz(true, S0, misaligned);
                }
            }
            OpKind::Lea { dst, addr } => self.emit_lea(*dst, addr, 64)?,
            OpKind::X86Lea { dst, addr, width } => self.emit_lea(*dst, addr, width.bits())?,
            OpKind::Fence { kind } => match kind {
                FenceKind::LoadLoad => self.asm.dmb_ishld(),
                FenceKind::StoreStore => self.asm.dmb_ishst(),
                // The runtime has to compare the code of regions afterwards.
                FenceKind::InstructionSerialize => return Ok(false),
                _ => self.asm.dmb_ish(),
            },
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Branch to the returned label if bit 0 of `cond` is clear.
    fn emit_cancellation(&mut self, cond: u8) -> Label {
        let skip = self.asm.label();
        self.asm.tbz_near(cond, 0, skip);
        skip
    }

    fn emit_store_op(
        &mut self,
        src: &SrcOperand,
        addr: &Address,
        width: MemWidth,
    ) -> Result<(), LowerError> {
        let size = access_size(width)?;
        let source = match self.operand(src, 64, S0)? {
            Operand::Imm(value) => Source::Imm(value),
            Operand::Reg(reg) => Source::Reg(reg),
        };
        let merged = self
            .insn
            .read_modify_write
            .is_some_and(|access| access.store == self.insn.op_index);
        if !merged {
            let address = self.effective_address(addr)?;
            let lookup = self.choose_lookup(self.insn.op_index, &address)?;
            self.emit_store_with(&address, size, source, lookup)?;
            self.finish_lookup(lookup);
            return Ok(());
        }
        let base = self
            .insn
            .host_operand
            .take()
            .ok_or_else(|| LowerError::Internal("x86 store without its checked load".into()))?;
        let host = HostAddress::register(base);
        self.emit_host_store(host, size, source, None);
        self.free_temp(base);
        Ok(())
    }

    fn emit_load_op(
        &mut self,
        dst: VReg,
        addr: &Address,
        width: MemWidth,
        signed: bool,
        extension: Option<&SmirOp>,
    ) -> Result<(), LowerError> {
        let size = access_size(width)?;
        let address = self.effective_address(addr)?;
        if let Some(extension) = extension {
            let (OpKind::ZeroExtend { dst, to_width, .. }
            | OpKind::SignExtend { dst, to_width, .. }) = &extension.kind
            else {
                return Err(LowerError::Internal("fused x86 load".into()));
            };
            let reg = self.write(*dst)?;
            // The extension is the current operation.
            self.emit_run_load(self.insn.op_index - 1, &address, size, signed, reg)?;
            if signed && *to_width == OpWidth::W32 {
                self.asm.mov(false, reg, reg);
            }
            return Ok(());
        }
        let index = self.insn.op_index;
        // Narrow loads into a guest register keep its other bits.
        if size < 2 && !signed && guest_gpr(dst).is_some() {
            self.emit_run_load(index, &address, size, false, S0)?;
            self.write_narrow(dst, S0, 0, 8 << size)?;
            return Ok(());
        }
        let reg = self.write(dst)?;
        self.emit_run_load(index, &address, size, signed, reg)
    }

    /// Emit the load at operation `index`, with the window of its run if there
    /// is one.
    fn emit_run_load(
        &mut self,
        index: usize,
        address: &EffectiveAddress,
        size: u32,
        signed: bool,
        target: u8,
    ) -> Result<(), LowerError> {
        let lookup = self.choose_lookup(index, address)?;
        self.emit_load_with(address, size, signed, target, lookup)?;
        self.finish_lookup(lookup);
        Ok(())
    }

    /// Load an operand that the instruction writes back.
    fn emit_merged_load(
        &mut self,
        dst: VReg,
        addr: &Address,
        width: MemWidth,
    ) -> Result<(), LowerError> {
        let size = access_size(width)?;
        let address = self.effective_address(addr)?;
        let host = self.alloc_temp()?;
        let lookup = self.choose_lookup(self.insn.op_index, &address)?;
        // A store that a condition cancels does not make the page dirty.
        let is_conditional = self
            .insn
            .read_modify_write
            .is_some_and(|access| access.is_conditional);
        let miss = if is_conditional {
            AddressMiss::Interpret
        } else {
            AddressMiss::Translate
        };
        self.emit_writable_address_with(&address, size, miss, host, lookup)?;
        self.finish_lookup(lookup);
        self.insn.host_operand = Some(host);
        let reg = if guest_gpr(dst).is_some() && size < 2 {
            S0
        } else {
            self.write(dst)?
        };
        self.asm.ldr(size, reg, host, 0);
        match self.options.tso {
            ResolvedTsoStrategy::Relaxed | ResolvedTsoStrategy::HardwareAppleTso => {}
            _ => self.asm.dmb_ishld(),
        }
        if reg == S0 {
            self.write_narrow(dst, S0, 0, 8 << size)?;
        }
        Ok(())
    }

    fn emit_lea(&mut self, dst: VReg, addr: &Address, bits: u32) -> Result<(), LowerError> {
        let mut address = self.effective_address(addr)?;
        if address.segment.is_some() && bits != 64 {
            // The LEA instruction ignores segments. Only the address of a bit
            // string, which is an intermediate result, includes the base.
            return Err(unsupported("narrow address with a segment base"));
        }
        address.linear32 = false;
        if bits < 32 {
            let reg = self.emit_address(&address, S0);
            self.write_narrow(dst, reg, 0, bits)?;
            return Ok(());
        }
        if bits == 32 && address.offset_bits == 64 {
            address.offset_bits = 32;
        }
        let out = self.write(dst)?;
        let reg = self.emit_address(&address, out);
        if reg != out {
            self.asm.mov(true, out, reg);
        }
        Ok(())
    }
}
