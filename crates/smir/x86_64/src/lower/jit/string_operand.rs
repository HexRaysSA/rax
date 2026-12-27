//! String instructions behind the inline TLB probe.
//!
//! If the elements of an operand lie in one page of the TLB, the host runs the
//! same instruction with host addresses in RSI and RDI. DF of the host is the
//! one of the guest. This holds for single elements of every instruction, and
//! for the repeated ones except `LODS` with DF = 0. The helper runs all others.
//! A comparison needs its complete count in the page, although it can end early.

use super::super::{X86_64Lowerer, X86Cond, X86Emitter};
use super::fast_tlb::{FastTlbAddr, host_supports_lahf_lm};
use crate::regalloc::PhysReg;
use crate::{LowerError, X86_GUEST_READ_TLB_OFFSET, X86_GUEST_WRITE_TLB_OFFSET};
use rax_smir::ir::ops::{OpKind, SmirOp, X86RepMode, X86StringKind};
use rax_smir::ir::types::{Address, ArchReg, MemWidth, OpWidth, VReg, X86Reg};

// Slots of the frame of the probe.
const SAVED_RDI: i32 = 8;
const SAVED_RSI: i32 = 16;
const SAVED_RAX: i32 = 24;
/// Host address of the destination, only with two operands.
const DESTINATION: i32 = 32;

/// A string instruction that can run with host addresses.
#[derive(Clone, Copy)]
struct HostString {
    kind: X86StringKind,
    rep: X86RepMode,
    width: MemWidth,
    /// RSI and RDI wrap at 32 bits.
    narrow: bool,
}

impl HostString {
    fn is_repeated(self) -> bool {
        self.rep != X86RepMode::None
    }

    /// Whether RSI addresses an operand.
    fn has_source(self) -> bool {
        matches!(
            self.kind,
            X86StringKind::Movs | X86StringKind::Lods | X86StringKind::Cmps
        )
    }

    /// Whether RDI addresses an operand.
    fn has_destination(self) -> bool {
        self.kind != X86StringKind::Lods
    }

    fn has_two_operands(self) -> bool {
        self.has_source() && self.has_destination()
    }

    fn writes_memory(self) -> bool {
        matches!(self.kind, X86StringKind::Movs | X86StringKind::Stos)
    }

    fn sets_flags(self) -> bool {
        matches!(self.kind, X86StringKind::Scas | X86StringKind::Cmps)
    }
}

/// Code of a string instruction that the probe has refused, emitted behind the
/// hot code of the function.
pub(in super::super) struct DeferredString {
    jumps: Vec<usize>,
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
            Some((string, source, destination)) => {
                self.emit_inline_string(op, string, source, destination)
            }
            None => self.emit_x86_string_helper(op),
        }
    }

    /// The inline form of `op` with the addresses in RSI and RDI.
    fn host_string(
        &self,
        op: &SmirOp,
    ) -> Option<(HostString, Option<FastTlbAddr>, Option<FastTlbAddr>)> {
        if self.shared_code.is_none()
            || self.x86_mode16
            || !super::super::x86_string_helper_shape_valid(op)
        {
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
        let string = HostString {
            kind,
            rep,
            width,
            narrow: address_width == OpWidth::W32,
        };
        if string.is_repeated() && kind == X86StringKind::Lods {
            return None;
        }
        // In 64-bit mode, RCX can have bits above a 32-bit count, and an index
        // that wraps does not continue at the next linear address.
        let has_simple_index = self.x86_mode32 || !string.is_repeated() && src_segment.is_none();
        match address_width {
            OpWidth::W64 => {}
            OpWidth::W32 if has_simple_index => {}
            _ => return None,
        }

        let base = |register| VReg::Arch(ArchReg::X86(register));
        let (source_segment, destination_segment) = if self.x86_mode32 {
            let source = src_segment.unwrap_or(base(X86Reg::DsBase));
            (Some(source), Some(base(X86Reg::EsBase)))
        } else {
            (src_segment, None)
        };
        let source = if string.has_source() {
            Some(self.string_address(string, src_index, source_segment)?)
        } else {
            None
        };
        let destination = if string.has_destination() {
            Some(self.string_address(string, dst_index, destination_segment)?)
        } else {
            None
        };
        Some((string, source, destination))
    }

    fn string_address(
        &self,
        string: HostString,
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
        let address = if string.narrow {
            Address::X86Addr32(Box::new(address))
        } else {
            address
        };
        self.classify_fast_tlb_addr(&address)
    }

    fn emit_inline_string(
        &mut self,
        op: &SmirOp,
        string: HostString,
        source: Option<FastTlbAddr>,
        destination: Option<FastTlbAddr>,
    ) -> Result<(), LowerError> {
        let (rsi, rdi, rsp) = (PhysReg::Rsi, PhysReg::Rdi, PhysReg::Rsp);
        let use_lahf = host_supports_lahf_lm();
        let mut jumps = Vec::new();

        if string.has_two_operands() {
            self.code.emit_u8(0x50); // push rax, for the slot DESTINATION
        }
        self.emit_fast_tlb_frame(use_lahf);
        if string.is_repeated() {
            jumps.extend(self.emit_string_count_check(string.width));
        }
        if let Some(address) = destination {
            let table = if string.writes_memory() {
                X86_GUEST_WRITE_TLB_OFFSET
            } else {
                X86_GUEST_READ_TLB_OFFSET
            };
            jumps.push(self.emit_string_lookup(string, address, table));
            let mut emitter = X86Emitter::new(&mut self.code);
            if string.has_two_operands() {
                emitter.emit_mov_mr(rsp, DESTINATION, rsi, OpWidth::W64);
            } else {
                emitter.emit_mov_rr(rdi, rsi, OpWidth::W64);
            }
        }
        if let Some(address) = source {
            jumps.push(self.emit_string_lookup(string, address, X86_GUEST_READ_TLB_OFFSET));
            if string.has_two_operands() {
                X86Emitter::new(&mut self.code).emit_mov_rm(rdi, rsp, DESTINATION, OpWidth::W64);
            }
        }
        self.emit_host_string(string, use_lahf)?;

        self.deferred_strings.push(DeferredString {
            jumps,
            resume: self.code.position(),
            retired: self.unpublished_retirement,
            string,
            op: op.clone(),
        });
        Ok(())
    }

    /// Leave for the helper with DF = 1, without an element and with more
    /// elements than a page has. Changes RAX and the flags.
    fn emit_string_count_check(&mut self, width: MemWidth) -> [usize; 2] {
        self.code.emit_bytes(&[0x9C, 0x58]); // pushfq; pop rax
        self.code.emit_bytes(&[0xF6, 0xC4, 0x04]); // test ah, DF >> 8
        let downwards = self.emit_jcc_placeholder(X86Cond::Ne);
        self.code.emit_bytes(&[0x48, 0x8D, 0x41, 0xFF]); // lea rax, [rcx - 1]
        self.code.emit_bytes(&[0x48, 0x3D]); // cmp rax, imm32
        self.code.emit_u32(0x1000 / width.bytes() - 1);
        [downwards, self.emit_jcc_placeholder(X86Cond::A)]
    }

    /// Set RSI to the host address of an operand. Returns the jump of a miss.
    fn emit_string_lookup(
        &mut self,
        string: HostString,
        address: FastTlbAddr,
        table: i32,
    ) -> usize {
        let size = string.width.bytes();
        self.emit_load_state_ptr_rax();
        self.emit_fast_tlb_address(address, 0);
        if string.is_repeated() {
            self.emit_tlb_lookup_elements(table, size.trailing_zeros() as u8)
        } else {
            self.emit_tlb_lookup(table, size as i32, 1)
        }
    }

    /// Run the instruction with the host addresses in RSI and RDI, and release
    /// the frame.
    fn emit_host_string(&mut self, string: HostString, use_lahf: bool) -> Result<(), LowerError> {
        let (rax, rsi, rdi, rsp) = (PhysReg::Rax, PhysReg::Rsi, PhysReg::Rdi, PhysReg::Rsp);

        // The slots keep the distance from the host address to the guest
        // register, which the instruction does not change.
        if string.has_destination() {
            self.code.emit_bytes(&[0x48, 0x29, 0x7C, 0x24]); // sub [rsp + disp8], rdi
            self.code.emit_u8(SAVED_RDI as u8);
        }
        if string.has_source() {
            self.code.emit_bytes(&[0x48, 0x29, 0x74, 0x24]); // sub [rsp + disp8], rsi
            self.code.emit_u8(SAVED_RSI as u8);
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
            self.emit_restore_status_flags(use_lahf);
        }
        for (register, is_operand) in [(rdi, string.has_destination()), (rsi, string.has_source())]
        {
            if is_operand {
                self.code.emit_u8(0x58); // pop rax
                if !string.narrow {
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
        self.code.emit_u8(0x58); // pop rax
        if string.has_two_operands() {
            self.emit_flag_preserving_stack_pop8();
        }
        Ok(())
    }

    /// Emit the helper calls of all string instructions at the tail of the
    /// function.
    pub(in super::super) fn emit_deferred_strings(&mut self) -> Result<(), LowerError> {
        for deferred in std::mem::take(&mut self.deferred_strings) {
            for jump in deferred.jumps {
                self.patch_rel32_to_current(jump)?;
            }
            self.unpublished_retirement = deferred.retired;
            self.emit_fast_tlb_slow_restore(host_supports_lahf_lm());
            if deferred.string.has_two_operands() {
                self.emit_flag_preserving_stack_pop8();
            }
            if deferred.string.is_repeated() {
                // Without an element, the instruction changes nothing.
                let no_element = self.emit_short_jump(0xE3); // jrcxz
                let call = self.emit_short_jump(0xEB); // jmp
                self.patch_short_jump(no_element);
                self.emit_jump_back(&[0xE9], deferred.resume)?; // jmp
                self.patch_short_jump(call);
            }
            self.emit_x86_string_helper(&deferred.op)?;
            self.emit_jump_back(&[0xE9], deferred.resume)?; // jmp
        }
        self.unpublished_retirement = 0;
        Ok(())
    }
}
