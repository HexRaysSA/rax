//! String instructions behind the inline TLB probe.
//!
//! If the elements of an operand lie in one page of the TLB, the host runs the
//! same instruction with host addresses in RSI and RDI. DF of the host is the
//! one of the guest. A string with DF = 1 has code of its own behind the hot
//! code, because its first element is the last one in memory. The helper runs
//! all others, and long strings with DF = 1, whose elements the host moves one
//! by one.
//!
//! A repeated `LODS` replaces the accumulator with each element, so the host only
//! loads the last one. A repeated comparison with DF = 1 needs its complete count
//! in the page, although it can end early. With DF = 0, it searches for its last
//! element, see `string_skips.rs`.
//!
//! Indices and counts with fewer bits than the registers of the host are masked
//! in front of the instruction. An operand with 16-bit indices reaches neither
//! the last nor, downwards, the first offset of its segment, so that the index
//! behind it does not wrap.

use super::super::{X86_64Lowerer, X86Cond, X86Emitter};
use super::fast_tlb::{FastTlbAddr, NarrowOffset, host_supports_lahf_lm};
use super::string_skips::SLOT_BYTES;
use crate::regalloc::PhysReg;
use crate::{LowerError, X86_GUEST_READ_TLB_OFFSET, X86_GUEST_WRITE_TLB_OFFSET};
use rax_smir::ir::ops::{OpKind, SmirOp, X86RepMode, X86StringKind};
use rax_smir::ir::types::{Address, ArchReg, MemWidth, OpWidth, VReg, X86Reg};

// Slots of the frame of the probe.
pub(super) const SAVED_RDI: i32 = 8;
pub(super) const SAVED_RSI: i32 = 16;
pub(super) const SAVED_RAX: i32 = 24;
/// Host address of the destination, only with two operands or a comparison in
/// blocks.
pub(super) const DESTINATION: i32 = 32;
/// Bits 63:16 of RCX while the host counts with 16 bits. The slot holds no
/// address then.
const COUNT_BITS_ABOVE: i32 = DESTINATION;

const PAGE_BYTES: u32 = 0x1000;
/// Most elements that the host moves downwards. The helper copies more of them
/// as a block.
const LONGEST_DOWNWARDS: u32 = 64;

/// Most elements that the host moves or stores upwards faster than the helper.
/// Rosetta executes them one by one.
fn longest_upwards() -> u32 {
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64", target_os = "macos"))]
    if rax_smir::runtime::executable_memory::running_under_rosetta() {
        return 640;
    }
    PAGE_BYTES
}

pub(super) const RSI: u8 = 6;
pub(super) const RDI: u8 = 7;

/// A string instruction that can run with host addresses.
#[derive(Clone, Copy)]
pub(super) struct HostString {
    pub(super) kind: X86StringKind,
    pub(super) rep: X86RepMode,
    pub(super) width: MemWidth,
    /// Address size of RSI and RDI if it is below 64 bits.
    pub(super) index: Option<NarrowOffset>,
    /// Bits of RCX that count, if there can be others above them.
    pub(super) count: Option<NarrowOffset>,
    pub(super) source: Option<FastTlbAddr>,
    pub(super) destination: Option<FastTlbAddr>,
}

/// Direction of the elements in memory.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Direction {
    Upwards,
    Downwards,
    /// A single element, for which DF decides about the next index only.
    Either,
}

impl HostString {
    pub(super) fn is_repeated(self) -> bool {
        self.rep != X86RepMode::None
    }

    fn has_two_operands(self) -> bool {
        self.source.is_some() && self.destination.is_some()
    }

    fn writes_memory(self) -> bool {
        matches!(self.kind, X86StringKind::Movs | X86StringKind::Stos)
    }

    pub(super) fn sets_flags(self) -> bool {
        matches!(self.kind, X86StringKind::Scas | X86StringKind::Cmps)
    }

    fn counts_16_bits(self) -> bool {
        self.count == Some(NarrowOffset::Bits16)
    }

    /// Bytes of the frame from the slot [`DESTINATION`] on.
    fn slot_bytes(self) -> u8 {
        if self.compares_blocks() {
            SLOT_BYTES
        } else if self.has_two_operands() || self.counts_16_bits() {
            8
        } else {
            0
        }
    }

    pub(super) fn size_shift(self) -> u8 {
        self.width.bytes().trailing_zeros() as u8
    }
}

/// Code of a string instruction that the probe has refused, emitted behind the
/// hot code of the function.
pub(in super::super) struct DeferredString {
    /// Jumps to the helper.
    jumps: Vec<usize>,
    /// Jump with DF = 1, only with a repeated instruction.
    downwards: Option<usize>,
    resume: usize,
    /// Completed instructions in front of the instruction that no code has
    /// counted.
    retired: i32,
    string: HostString,
    op: SmirOp,
}

impl X86_64Lowerer {
    /// Lower `OpKind::X86String` with an inline form for operands in plain RAM.
    pub(in super::super) fn emit_x86_string(&mut self, op: &SmirOp) -> Result<(), LowerError> {
        match self.host_string(op) {
            Some(string) => self.emit_inline_string(op, string),
            None => self.emit_x86_string_helper(op),
        }
    }

    /// The inline form of `op`.
    fn host_string(&self, op: &SmirOp) -> Option<HostString> {
        if self.shared_code.is_none() || !super::super::x86_string_helper_shape_valid(op) {
            return None;
        }
        let OpKind::X86String {
            kind,
            rep,
            src_index,
            dst_index,
            src_segment,
            width,
            address_width,
            ..
        } = op.kind
        else {
            return None;
        };
        let is_repeated = rep != X86RepMode::None;
        let is_segmented = self.x86_mode32 || self.x86_mode16;
        // In 64-bit mode, an index that wraps at 32 bits does not continue at the
        // next linear address behind a segment base.
        let (index, count) = match address_width {
            OpWidth::W64 => (None, None),
            OpWidth::W32 if is_segmented => (Some(NarrowOffset::Bits32), None),
            OpWidth::W32 if src_segment.is_none() => {
                (Some(NarrowOffset::Bits32), Some(NarrowOffset::Bits32))
            }
            OpWidth::W16 if is_segmented => {
                (Some(NarrowOffset::Bits16), Some(NarrowOffset::Bits16))
            }
            _ => return None,
        };

        let base = |register| VReg::Arch(ArchReg::X86(register));
        let (source_segment, destination_segment) = if is_segmented {
            let source = src_segment.unwrap_or(base(X86Reg::DsBase));
            (Some(source), Some(base(X86Reg::EsBase)))
        } else {
            (src_segment, None)
        };
        let mut source = None;
        if matches!(
            kind,
            X86StringKind::Movs | X86StringKind::Lods | X86StringKind::Cmps
        ) {
            source = Some(self.string_address(index, src_index, source_segment)?);
        }
        let mut destination = None;
        if kind != X86StringKind::Lods {
            destination = Some(self.string_address(index, dst_index, destination_segment)?);
        }
        Some(HostString {
            kind,
            rep,
            width,
            index,
            count: count.filter(|_| is_repeated),
            source,
            destination,
        })
    }

    fn string_address(
        &self,
        bits: Option<NarrowOffset>,
        index: VReg,
        segment: Option<VReg>,
    ) -> Option<FastTlbAddr> {
        let address = match segment {
            None => Address::Direct(index),
            Some(segment) => Address::SegmentRel {
                segment,
                base: Some(index),
                index: None,
                scale: 1,
                disp: 0,
            },
        };
        let address = match bits {
            None => address,
            Some(NarrowOffset::Bits32) => Address::X86Addr32(Box::new(address)),
            Some(NarrowOffset::Bits16) => Address::X86Addr16(Box::new(address)),
        };
        self.classify_fast_tlb_addr(&address)
    }

    fn emit_inline_string(&mut self, op: &SmirOp, string: HostString) -> Result<(), LowerError> {
        let mut jumps = Vec::new();
        let mut downwards = None;
        self.emit_stack_move(-i32::from(string.slot_bytes()));
        self.emit_fast_tlb_frame(host_supports_lahf_lm());
        let mut direction = Direction::Either;
        if string.is_repeated() {
            direction = Direction::Upwards;
            self.code.emit_bytes(&[0x9C, 0x58]); // pushfq; pop rax
            self.code.emit_bytes(&[0xF6, 0xC4, 0x04]); // test ah, DF >> 8
            downwards = Some(self.emit_jcc_placeholder(X86Cond::Ne));
        }
        self.emit_string_in_direction(string, direction, &mut jumps)?;
        self.deferred_strings.push(DeferredString {
            jumps,
            downwards,
            resume: self.code.position(),
            retired: self.unpublished_retirement,
            string,
            op: op.clone(),
        });
        Ok(())
    }

    /// Move the stack pointer without changing the flags.
    fn emit_stack_move(&mut self, bytes: i32) {
        if bytes != 0 {
            let rsp = PhysReg::Rsp;
            X86Emitter::new(&mut self.code).emit_lea(rsp, rsp, bytes);
        }
    }

    /// Run the instruction inside the frame of the probe, and release the frame.
    /// The jumps leave with the frame and with all registers of the guest.
    fn emit_string_in_direction(
        &mut self,
        string: HostString,
        direction: Direction,
        jumps: &mut Vec<usize>,
    ) -> Result<(), LowerError> {
        if string.compares_blocks() && direction == Direction::Upwards {
            return self.emit_block_comparison(string, jumps);
        }
        if string.is_repeated() {
            self.emit_string_count(string, 0);
            self.code.emit_bytes(&[0x48, 0xFF, 0xC8]); // dec rax
            jumps.push(self.emit_string_count_limit(string, direction));
        }
        self.emit_complete_string(string, direction, jumps)
    }

    /// Run an instruction whose count is not zero and at most the one of
    /// [`Self::emit_string_count_limit`], like [`Self::emit_string_in_direction`].
    pub(super) fn emit_complete_string(
        &mut self,
        string: HostString,
        direction: Direction,
        jumps: &mut Vec<usize>,
    ) -> Result<(), LowerError> {
        let (rsi, rdi, rsp) = (PhysReg::Rsi, PhysReg::Rdi, PhysReg::Rsp);
        if let Some(address) = string.destination {
            let table = if string.writes_memory() {
                X86_GUEST_WRITE_TLB_OFFSET
            } else {
                X86_GUEST_READ_TLB_OFFSET
            };
            self.emit_string_lookup(string, direction, (RDI, address), table, jumps);
            let mut emitter = X86Emitter::new(&mut self.code);
            if string.has_two_operands() {
                emitter.emit_mov_mr(rsp, DESTINATION, rsi, OpWidth::W64);
            } else {
                emitter.emit_mov_rr(rdi, rsi, OpWidth::W64);
            }
        }
        if let Some(address) = string.source {
            let table = X86_GUEST_READ_TLB_OFFSET;
            self.emit_string_lookup(string, direction, (RSI, address), table, jumps);
            if string.has_two_operands() {
                X86Emitter::new(&mut self.code).emit_mov_rm(rdi, rsp, DESTINATION, OpWidth::W64);
            }
        }
        self.emit_host_string(string, direction)
    }

    /// Copy the count to RAX or RDI.
    pub(super) fn emit_string_count(&mut self, string: HostString, register: u8) {
        debug_assert!(matches!(register, 0 | RDI));
        match string.count {
            None => self.code.emit_bytes(&[0x48, 0x89, 0xC8 | register]), // mov r64, rcx
            Some(NarrowOffset::Bits32) => {
                self.code.emit_bytes(&[0x89, 0xC8 | register]); // mov r32, ecx
            }
            Some(NarrowOffset::Bits16) => {
                self.code.emit_bytes(&[0x0F, 0xB7, 0xC1 | (register << 3)]); // movzx r32, cx
            }
        }
    }

    /// Leave without an element and with too many of them. RAX is the count minus
    /// one.
    pub(super) fn emit_string_count_limit(
        &mut self,
        string: HostString,
        direction: Direction,
    ) -> usize {
        let mut most = PAGE_BYTES / string.width.bytes();
        // The host loads one element of a LODS with any count.
        if direction == Direction::Downwards && string.kind != X86StringKind::Lods {
            most = most.min(LONGEST_DOWNWARDS);
        } else if string.writes_memory() {
            most = most.min(longest_upwards());
        }
        self.code.emit_bytes(&[0x48, 0x3D]); // cmp rax, imm32
        self.code.emit_u32(most - 1);
        self.emit_jcc_placeholder(X86Cond::A)
    }

    /// Set RSI to the host address of the first element of the operand that the
    /// register `index` addresses.
    fn emit_string_lookup(
        &mut self,
        string: HostString,
        direction: Direction,
        (index, address): (u8, FastTlbAddr),
        table: i32,
        jumps: &mut Vec<usize>,
    ) {
        let size = string.width.bytes() as i32;
        let shift = string.size_shift();
        self.emit_load_state_ptr_rax();
        if string.index == Some(NarrowOffset::Bits16) {
            self.emit_index_wrap_check(string, direction, index, jumps);
        }
        self.emit_fast_tlb_address(address, 0);
        if direction == Direction::Either {
            jumps.push(self.emit_tlb_lookup(table, size, 1));
            return;
        }
        let is_downwards = direction == Direction::Downwards;
        if is_downwards {
            // The lowest element is `(count - 1) * size` bytes below the first.
            self.emit_string_count(string, RDI);
            // lea rdi, [rdi * size - size]
            self.code.emit_bytes(&[0x48, 0x8D, 0x3C, shift << 6 | 0x3D]);
            self.code.emit_i32(-size);
            self.code.emit_bytes(&[0x48, 0x29, 0xFE]); // sub rsi, rdi
        }
        self.emit_tlb_entry(table);
        self.emit_string_count(string, 0);
        // lea rax, [rsi + rax * size - 1]
        self.code
            .emit_bytes(&[0x48, 0x8D, 0x44, shift << 6 | 0x06, 0xFF]);
        jumps.push(self.emit_tlb_tag_check(1));
        if is_downwards {
            self.emit_string_count(string, 0);
            // lea rsi, [rsi + rax * size - size]
            self.code
                .emit_bytes(&[0x48, 0x8D, 0x74, shift << 6 | 0x06, -size as u8]);
        }
    }

    /// Leave if the 16-bit index could wrap behind the last element. RAX holds
    /// the state pointer. Changes RSI, RDI and the flags.
    fn emit_index_wrap_check(
        &mut self,
        string: HostString,
        direction: Direction,
        index: u8,
        jumps: &mut Vec<usize>,
    ) {
        const LAST: u32 = 0xFFFF;
        let size = string.width.bytes();
        let shift = string.size_shift();
        self.emit_fast_tlb_read_guest_gpr(PhysReg::Rsi, index, PhysReg::Rax);
        self.code.emit_bytes(&[0x0F, 0xB7, 0xF6]); // movzx esi, si
        if direction != Direction::Either {
            self.emit_string_count(string, RDI);
        }
        match direction {
            Direction::Upwards => {
                // lea edi, [rsi + rdi * size]
                self.code.emit_bytes(&[0x8D, 0x3C, shift << 6 | 0x3E]);
                self.code.emit_bytes(&[0x81, 0xFF]); // cmp edi, imm32
                self.code.emit_u32(LAST);
            }
            Direction::Downwards => {
                self.code.emit_bytes(&[0xC1, 0xE7, shift]); // shl edi, shift
                self.code.emit_bytes(&[0x39, 0xFE]); // cmp esi, edi
                jumps.push(self.emit_jcc_placeholder(X86Cond::B));
                self.code.emit_bytes(&[0x81, 0xFE]); // cmp esi, imm32
                self.code.emit_u32(LAST - size);
            }
            Direction::Either => {
                // From `size` to `LAST - size`.
                self.code
                    .emit_bytes(&[0x8D, 0x7E, size.wrapping_neg() as u8]); // lea edi, [rsi - size]
                self.code.emit_bytes(&[0x81, 0xFF]); // cmp edi, imm32
                self.code.emit_u32(LAST - 2 * size);
            }
        }
        jumps.push(self.emit_jcc_placeholder(X86Cond::A));
    }

    /// Turn the slots of the index registers into the distances from the host
    /// addresses in RSI and RDI to them, which the instruction does not change.
    pub(super) fn emit_operand_distances(&mut self, string: HostString) {
        if string.destination.is_some() {
            self.code.emit_bytes(&[0x48, 0x29, 0x7C, 0x24]); // sub [rsp + disp8], rdi
            self.code.emit_u8(SAVED_RDI as u8);
        }
        if string.source.is_some() {
            self.code.emit_bytes(&[0x48, 0x29, 0x74, 0x24]); // sub [rsp + disp8], rsi
            self.code.emit_u8(SAVED_RSI as u8);
        }
    }

    /// Move RSI to the last element of a repeated LODS and end its count. RDI is
    /// free.
    fn emit_last_load(&mut self, string: HostString, direction: Direction) {
        self.emit_string_count(string, RDI);
        self.code.emit_bytes(&[0x48, 0xFF, 0xCF]); // dec rdi
        self.code
            .emit_bytes(&[0x48, 0xC1, 0xE7, string.size_shift()]); // shl rdi, shift
        let opcode = if direction == Direction::Downwards {
            0x29 // sub
        } else {
            0x01 // add
        };
        self.code.emit_bytes(&[0x48, opcode, 0xFE]); // add or sub rsi, rdi
        if string.counts_16_bits() {
            self.code.emit_u8(0x66); // operand size
        }
        self.code.emit_bytes(&[0x31, 0xC9]); // xor ecx, ecx
    }

    /// Run the instruction with the host addresses in RSI and RDI, and release
    /// the frame.
    pub(super) fn emit_host_string(
        &mut self,
        mut string: HostString,
        direction: Direction,
    ) -> Result<(), LowerError> {
        let (rax, rsp) = (PhysReg::Rax, PhysReg::Rsp);

        self.emit_operand_distances(string);
        let slot_bytes = string.slot_bytes();
        if string.kind == X86StringKind::Lods && string.is_repeated() {
            self.emit_last_load(string, direction);
            string.rep = X86RepMode::None;
            string.count = None;
        }
        match string.count {
            None => {}
            Some(NarrowOffset::Bits32) => self.code.emit_bytes(&[0x89, 0xC9]), // mov ecx, ecx
            Some(NarrowOffset::Bits16) => {
                self.emit_string_count(string, 0);
                self.code.emit_bytes(&[0x48, 0x29, 0xC1]); // sub rcx, rax
                let mut emitter = X86Emitter::new(&mut self.code);
                emitter.emit_mov_mr(rsp, COUNT_BITS_ABOVE, PhysReg::Rcx, OpWidth::W64);
                self.code.emit_bytes(&[0x89, 0xC1]); // mov ecx, eax
            }
        }
        let mut emitter = X86Emitter::new(&mut self.code);
        if !string.has_two_operands() {
            emitter.emit_mov_rm(rax, rsp, SAVED_RAX, OpWidth::W64);
        }
        emitter.emit_x86_string(string.kind, string.rep, string.width, OpWidth::W64)?;
        if string.kind == X86StringKind::Lods {
            emitter.emit_mov_mr(rsp, SAVED_RAX, rax, OpWidth::W64);
        }

        // Nothing changes the flags behind this.
        if string.sets_flags() {
            emitter.emit_lea(rsp, rsp, SAVED_RDI);
        } else {
            self.emit_restore_status_flags(host_supports_lahf_lm());
        }
        self.emit_released_string(string, slot_bytes);
        Ok(())
    }

    /// Set the registers of the guest behind the instruction and release the frame,
    /// which begins with the slot of RDI. Keeps the flags. With a count of 16 bits,
    /// CX has the number of elements left, and a slot the other bits of RCX.
    pub(super) fn emit_released_string(&mut self, string: HostString, slot_bytes: u8) {
        let (rax, rsi, rdi, rsp) = (PhysReg::Rax, PhysReg::Rsi, PhysReg::Rdi, PhysReg::Rsp);
        for (register, operand) in [(rdi, string.destination), (rsi, string.source)] {
            if operand.is_some() {
                self.code.emit_u8(0x58); // pop rax
                if string.index != Some(NarrowOffset::Bits32) {
                    self.code.emit_u8(0x48); // REX.W
                }
                let register = register.encoding();
                // lea register, [register + rax]
                self.code
                    .emit_bytes(&[0x8D, register << 3 | 0x04, register]);
            } else {
                X86Emitter::new(&mut self.code).emit_pop(register);
            }
        }
        if string.counts_16_bits() {
            // The slots below this one are released.
            let slot = COUNT_BITS_ABOVE - SAVED_RAX;
            X86Emitter::new(&mut self.code).emit_mov_rm(rax, rsp, slot, OpWidth::W64);
            self.code.emit_bytes(&[0x48, 0x8D, 0x0C, 0x01]); // lea rcx, [rcx + rax]
        }
        self.code.emit_u8(0x58); // pop rax
        self.emit_stack_move(slot_bytes.into());
    }

    /// Emit the code of all string instructions at the tail of the function:
    /// that for DF = 1, and the helper calls.
    pub(in super::super) fn emit_deferred_strings(&mut self) -> Result<(), LowerError> {
        for deferred in std::mem::take(&mut self.deferred_strings) {
            let DeferredString {
                mut jumps,
                downwards,
                resume,
                retired,
                string,
                op,
            } = deferred;
            if let Some(jump) = downwards {
                self.patch_rel32_to_current(jump)?;
                self.emit_string_in_direction(string, Direction::Downwards, &mut jumps)?;
                self.emit_jump_back(&[0xE9], resume)?; // jmp
            }
            for jump in jumps {
                self.patch_rel32_to_current(jump)?;
            }
            self.unpublished_retirement = retired;
            self.emit_fast_tlb_slow_restore(host_supports_lahf_lm());
            self.emit_stack_move(string.slot_bytes().into());
            if string.is_repeated() && string.count.is_none() {
                // Without an element, the instruction changes nothing.
                let no_element = self.emit_short_jump(0xE3); // jrcxz
                let call = self.emit_short_jump(0xEB); // jmp
                self.patch_short_jump(no_element);
                self.emit_jump_back(&[0xE9], resume)?; // jmp
                self.patch_short_jump(call);
            }
            self.emit_x86_string_helper(&op)?;
            self.emit_jump_back(&[0xE9], resume)?; // jmp
        }
        self.unpublished_retirement = 0;
        Ok(())
    }
}
