//! Flag images, the direction flag, stack frames and hints.

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::abi::aarch64::x86_guest::X86A64ExtState;
use crate::ir::flags::FlagUpdate;
use crate::ir::ops::{OpKind, SmirOp, X86CacheControlKind, X86EnterOp, X86StackFlagsKind};
use crate::ir::types::{Address, ArchReg, Condition, MemWidth, OpWidth, SrcOperand, VReg, X86Reg};
use crate::lower::LowerError;

use super::asm::{Logic, Shift, ZR, cond, nzcv_bit};
use super::entry::extension;
use super::memory::{AddressMiss, EffectiveAddress, HostAddress, SegmentBase, Source};
use super::state::CF;
use super::{AF_HOME, PF_HOME, RegionEmitter, S0, S1, S2, STATE, scalar_bits, unsupported};

pub(super) const RSP: u8 = 4;
const RBP: u8 = 5;
const STACK_POINTER: VReg = VReg::Arch(ArchReg::X86(X86Reg::Rsp));

/// An operand that an instruction stores in front of the stack.
#[derive(Clone, Copy)]
pub(super) struct PushedOperand {
    pub address: EffectiveAddress,
    bytes: i64,
    /// Temporary with the new stack offset, if the address needs one.
    offset: Option<u8>,
}

/// The registers that PUSH2 of APX stores, the one for the lower address first.
///
/// The instruction has two stores in the IR. Neither may happen if the other one
/// faults, so the emitter needs both of them at once.
pub(super) fn pushed_pair(ops: &[SmirOp]) -> Option<[VReg; 2]> {
    let [alignment, low, high, decrement, low_store, high_store] = ops else {
        return None;
    };
    let is_pushed = |op: &SmirOp, value: VReg, distance: i64| match &op.kind {
        OpKind::Store {
            src,
            addr,
            width: MemWidth::B8,
        } => {
            let offset = match addr {
                Address::Direct(base) if *base == STACK_POINTER => 0,
                Address::BaseOffset { base, offset, .. } if *base == STACK_POINTER => *offset,
                _ => return false,
            };
            *src == value && offset == distance
        }
        _ => false,
    };
    let (
        OpKind::X86CheckAlignment {
            addr: Address::Direct(STACK_POINTER),
            alignment: 16,
        },
        &OpKind::Mov {
            dst: low_value,
            src: SrcOperand::Reg(low),
            width: OpWidth::W64,
        },
        &OpKind::Mov {
            dst: high_value,
            src: SrcOperand::Reg(high),
            width: OpWidth::W64,
        },
        OpKind::Sub {
            dst: STACK_POINTER,
            src1: STACK_POINTER,
            src2: SrcOperand::Imm(16),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        },
    ) = (&alignment.kind, &low.kind, &high.kind, &decrement.kind)
    else {
        return None;
    };
    let is_pair = is_pushed(low_store, low_value, 0) && is_pushed(high_store, high_value, 8);
    is_pair.then_some([low, high])
}

/// RFLAGS image whose arithmetic flags are stale while a region runs.
pub(super) const FLAGS_SHADOW: usize = Aarch64GuestRegs::X86_FLAGS_SHADOW_OFFSET as usize;

/// Bit positions in RFLAGS.
pub(super) mod rflags {
    pub const CF: u32 = 0;
    pub const PF: u32 = 2;
    pub const AF: u32 = 4;
    pub const ZF: u32 = 6;
    pub const SF: u32 = 7;
    pub const TF: u64 = 1 << 8;
    pub const IF: u64 = 1 << 9;
    pub const DF: u32 = 10;
    pub const OF: u32 = 11;
    pub const IOPL: u64 = 3 << 12;
    pub const NT: u64 = 1 << 14;
    pub const RF: u64 = 1 << 16;
    pub const RF_AND_VM: u64 = RF | (1 << 17);
    pub const AC: u64 = 1 << 18;
    pub const VIF: u64 = 1 << 19;
    pub const VIP: u64 = 1 << 20;
    const ID: u64 = 1 << 21;

    /// Reserved bit that is 1 in every image.
    pub const ALWAYS_SET: u64 = 1 << 1;
    const ARITHMETIC: u64 = (1 << CF) | (1 << PF) | (1 << AF) | (1 << ZF) | (1 << SF) | (1 << OF);
    pub const LOW_SYSTEM: u64 = TF | IF | IOPL | NT;
    pub const HIGH_SYSTEM: u64 = AC | ID;
    /// Flags that IRETQ of supervisor code takes from the stack.
    pub const WRITTEN_BY_IRET: u64 =
        ARITHMETIC | (1 << DF) | LOW_SYSTEM | RF | HIGH_SYSTEM | VIF | VIP;
}

impl RegionEmitter<'_> {
    pub(super) fn emit_system(&mut self, op: &SmirOp) -> Result<bool, LowerError> {
        match &op.kind {
            OpKind::SpinHint => self.asm.yield_hint(),
            // A hint that accesses no memory.
            OpKind::X86CacheControl {
                kind: X86CacheControlKind::Cldemote,
                ..
            } => {}
            // No transaction is active.
            OpKind::X86XTest => {
                self.asm.movi(S0, 1 << rflags::ZF);
                self.emit_flags_from_image(S0);
            }
            OpKind::SetCF { value } => {
                if self.wants(CF) {
                    let source = if *value {
                        self.asm.movi(S0, 1);
                        S0
                    } else {
                        ZR
                    };
                    self.set_cf(source, 0);
                }
            }
            OpKind::CmcCF => {
                let inverted = self.state.carry_inverted;
                self.define_carry(!inverted);
            }
            OpKind::SetDF { value } => {
                let bit = 1u64 << rflags::DF;
                let (op, imm) = if *value {
                    (Logic::Orr, bit)
                } else {
                    (Logic::And, !bit)
                };
                self.asm.ldr(3, S0, STATE, FLAGS_SHADOW);
                let encoded = self.asm.try_logic_imm(true, op, S0, S0, imm);
                debug_assert!(encoded);
                self.asm.str(3, S0, STATE, FLAGS_SHADOW);
            }
            OpKind::ReadFlags { dst } => {
                let image = self.alloc_temp()?;
                self.emit_flags_image(image);
                let out = self.write(*dst)?;
                self.asm.mov(true, out, image);
                self.free_temp(image);
            }
            OpKind::WriteFlags { src } => {
                let image = self.read(*src, S0)?;
                self.emit_flags_from_image(image);
            }
            OpKind::X86RequireApx => self.require_apx(true)?,
            OpKind::X86RequireTbm if self.options.tbm => {}
            OpKind::X86Leave(leave) => {
                self.require_apx(leave.requires_apx)?;
                self.emit_leave_frame(u32::from(leave.width.bytes()))?;
            }
            OpKind::X86Enter(enter) => {
                self.require_apx(enter.requires_apx)?;
                self.emit_enter_frame(enter)?;
            }
            OpKind::X86StackFlags(flags) => {
                self.require_apx(flags.requires_apx)?;
                let bytes = scalar_bits(flags.width)? / 8;
                if self.function.attrs.x86_mode16 {
                    self.require_right(X86A64ExtState::RIGHT_STACK_FLAGS);
                }
                match flags.kind {
                    X86StackFlagsKind::Push => self.emit_push_flags(bytes)?,
                    X86StackFlagsKind::Pop => self.emit_pop_flags(bytes)?,
                }
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// The interpreter raises #UD for an APX encoding without APX.
    pub(super) fn require_apx(&self, needed: bool) -> Result<(), LowerError> {
        if needed && !self.options.apx {
            return Err(unsupported("instruction without APX"));
        }
        Ok(())
    }

    // ---------------------------------------------------------------------
    // Implicit stack operands
    // ---------------------------------------------------------------------

    /// The stack offset `displacement` bytes from the one in `base`, in a new
    /// temporary. It wraps at the size of the stack.
    pub(super) fn stack_offset(&mut self, base: u8, displacement: i64) -> Result<u8, LowerError> {
        let offset = self.alloc_temp()?;
        self.emit_stack_offset(offset, base, displacement);
        Ok(offset)
    }

    /// Like [`Self::stack_offset`], in the register `out`.
    pub(super) fn emit_stack_offset(&mut self, out: u8, base: u8, displacement: i64) {
        self.asm
            .add_imm(!self.options.mode32, out, base, displacement, S2);
        if self.function.attrs.x86_stack16 {
            self.asm.ubfx(false, out, out, 0, 16);
        }
    }

    /// Address of the operand at a stack offset.
    pub(super) fn stack_address(&self, offset: u8) -> EffectiveAddress {
        if self.function.attrs.x86_segmented {
            EffectiveAddress::segmented(offset, 32, Some(SegmentBase::SS), true)
        } else {
            EffectiveAddress::register(offset)
        }
    }

    /// Address of a new operand of `bytes` bytes on the stack.
    pub(super) fn pushed_operand(&mut self, bytes: i64) -> Result<PushedOperand, LowerError> {
        // The other modes have segments, or addresses that wrap.
        if !self.options.mode32 {
            return Ok(PushedOperand {
                address: EffectiveAddress::displaced(RSP, -bytes),
                bytes,
                offset: None,
            });
        }
        let offset = self.stack_offset(RSP, -bytes)?;
        Ok(PushedOperand {
            address: self.stack_address(offset),
            bytes,
            offset: Some(offset),
        })
    }

    /// Let RSP address an operand after its store.
    pub(super) fn commit_push(&mut self, operand: PushedOperand) {
        match operand.offset {
            Some(offset) => {
                self.set_stack_pointer(offset);
                self.free_temp(offset);
            }
            None => {
                self.touch(RSP);
                self.asm.add_imm(true, RSP, RSP, -operand.bytes, S2);
            }
        }
    }

    /// Replace the part of RSP that addresses the stack.
    pub(super) fn set_stack_pointer(&mut self, offset: u8) {
        self.touch(RSP);
        if self.function.attrs.x86_stack16 {
            self.asm.bfxil(true, RSP, offset, 0, 16);
        } else {
            self.asm.mov(true, RSP, offset);
        }
    }

    /// PUSH2 of the registers in `pair`, as [`pushed_pair`] returns them. The
    /// stack pointer is a multiple of 16.
    pub(super) fn emit_push_pair(&mut self, pair: [VReg; 2]) -> Result<(), LowerError> {
        const BYTES: i64 = 16;
        const PAIR_SIZE: u32 = BYTES.trailing_zeros();
        const REGISTER_SIZE: u32 = 3;
        self.load_extended(pair)?;
        let stack = self.pushed_operand(BYTES)?;
        let target = self.alloc_temp()?;
        self.emit_range_address(&stack.address, PAIR_SIZE, true, target)?;
        for (register, displacement) in pair.into_iter().zip([0, 8]) {
            let value = self.read(register, S0)?;
            let host = HostAddress::displaced(target, displacement);
            self.emit_host_store(host, REGISTER_SIZE, Source::Reg(value), None);
        }
        self.free_temp(target);
        self.commit_push(stack);
        self.commit_extended();
        self.release_windows();
        Ok(())
    }

    /// LEAVE with a frame pointer of `bytes` bytes.
    fn emit_leave_frame(&mut self, bytes: u32) -> Result<(), LowerError> {
        let offset = self.stack_offset(RBP, 0)?;
        let frame = self.alloc_temp()?;
        let address = self.stack_address(offset);
        self.emit_load(&address, bytes.trailing_zeros(), false, frame)?;
        self.emit_stack_offset(offset, offset, i64::from(bytes));
        self.set_stack_pointer(offset);
        self.set_frame_pointer(frame, bytes);
        self.free_temp(frame);
        self.free_temp(offset);
        Ok(())
    }

    /// ENTER without nested frames. The byte at the new stack pointer has to be
    /// writable (Intel SDM Vol. 2A), so that check precedes the push of RBP.
    fn emit_enter_frame(&mut self, enter: &X86EnterOp) -> Result<(), LowerError> {
        if enter.nesting_level != 0 {
            return Err(unsupported("ENTER with nested frames"));
        }
        let bytes = scalar_bits(enter.width)? / 8;
        let size = bytes.trailing_zeros();
        let frame = self.stack_offset(RSP, -i64::from(bytes))?;
        let base = self.alloc_temp()?;
        // Neither page may become dirty if the other one faults.
        let miss = AddressMiss::Interpret;
        self.emit_writable_address(&self.stack_address(frame), size, miss, base)?;
        let bottom = self.stack_offset(frame, -i64::from(enter.allocation_size))?;
        let probe = self.alloc_temp()?;
        self.emit_writable_address(&self.stack_address(bottom), 0, miss, probe)?;
        self.free_temp(probe);

        let host = HostAddress::register(base);
        self.emit_host_store(host, size, Source::Reg(RBP), None);
        if bytes == 4 && self.function.attrs.x86_stack16 {
            // EBP receives all of ESP. The push has left its upper half alone.
            self.touch(RBP);
            self.asm.mov(false, RBP, RSP);
            self.asm.bfxil(true, RBP, frame, 0, 16);
        } else {
            self.set_frame_pointer(frame, bytes);
        }
        self.set_stack_pointer(bottom);
        for temp in [bottom, base, frame] {
            self.free_temp(temp);
        }
        Ok(())
    }

    /// Write a frame pointer of `bytes` bytes. Bits above a short one stay.
    fn set_frame_pointer(&mut self, value: u8, bytes: u32) {
        self.touch(RBP);
        if bytes == 2 {
            self.asm.bfxil(true, RBP, value, 0, 16);
        } else {
            self.asm.mov(true, RBP, value);
        }
    }

    /// Compose RFLAGS in `rd`, a host temporary.
    pub(super) fn emit_flags_image(&mut self, rd: u8) {
        self.settle_auxiliary();
        self.asm.ldr(3, rd, STATE, FLAGS_SHADOW);
        self.emit_carry_value(S1);
        self.asm.bfi(true, rd, S1, rflags::CF, 1);
        for (condition, bit) in [
            (cond::EQ, rflags::ZF),
            (cond::MI, rflags::SF),
            (cond::VS, rflags::OF),
        ] {
            self.asm.cset(S1, condition);
            self.asm.bfi(true, rd, S1, bit, 1);
        }
        self.asm.ubfx(true, S1, AF_HOME, rflags::AF, 1);
        self.asm.bfi(true, rd, S1, rflags::AF, 1);
        // Bit 0 of S2 reports odd parity.
        self.host_condition(Condition::NoParity);
        let encoded = self.asm.try_logic_imm(true, Logic::Eor, S2, S2, 1);
        debug_assert!(encoded);
        self.asm.bfi(true, rd, S2, rflags::PF, 1);
    }

    /// Set the arithmetic flags from an RFLAGS image, which has the same
    /// direction and system flags as before.
    pub(super) fn emit_flags_from_image(&mut self, image: u8) {
        self.set_cf(image, rflags::CF);
        for (flag, bit) in [
            (nzcv_bit::Z, rflags::ZF),
            (nzcv_bit::N, rflags::SF),
            (nzcv_bit::V, rflags::OF),
        ] {
            self.asm.set_flag(flag, image, bit, S2);
        }
        self.asm.mov(false, AF_HOME, image);
        // An even byte for a set flag, an odd one for a clear flag.
        self.asm.ubfx(false, PF_HOME, image, rflags::PF, 1);
        let encoded = self
            .asm
            .try_logic_imm(false, Logic::Eor, PF_HOME, PF_HOME, 1);
        debug_assert!(encoded);
        self.state.parity = super::state::Parity::Home;
        self.state.auxiliary = super::state::Auxiliary::Home;
        self.insn.parity_defined = true;
        self.insn.auxiliary_defined = true;
    }

    /// PUSHF with an image of `bytes` bytes.
    fn emit_push_flags(&mut self, bytes: u32) -> Result<(), LowerError> {
        let image = self.alloc_temp()?;
        self.emit_flags_image(image);
        // PUSHF reports a resumed or virtual-8086 context as clear.
        let mask = !rflags::RF_AND_VM;
        let encoded = self.asm.try_logic_imm(true, Logic::And, image, image, mask);
        debug_assert!(encoded);
        let stack = self.stack_offset(RSP, -i64::from(bytes))?;
        let address = self.stack_address(stack);
        self.emit_store(&address, bytes.trailing_zeros(), Source::Reg(image))?;
        self.set_stack_pointer(stack);
        self.free_temp(stack);
        self.free_temp(image);
        Ok(())
    }

    /// POPF with an image of `bytes` bytes. The interpreter runs it if it could
    /// change a system flag other than IF, or IF without the right to do so.
    fn emit_pop_flags(&mut self, bytes: u32) -> Result<(), LowerError> {
        let stack = self.stack_offset(RSP, 0)?;
        let image = self.alloc_temp()?;
        let address = self.stack_address(stack);
        self.emit_load(&address, bytes.trailing_zeros(), false, image)?;

        // POPF clears RF, so a set RF counts as a change.
        let encoded = self
            .asm
            .try_logic_imm(true, Logic::And, image, image, !rflags::RF);
        debug_assert!(encoded);
        let mut system = rflags::RF | rflags::LOW_SYSTEM;
        if bytes != 2 {
            system |= rflags::HIGH_SYSTEM;
        }
        self.asm.ldr(3, S0, STATE, FLAGS_SHADOW);
        self.asm.eor(true, S0, S0, image);
        self.asm.movi(S1, system);
        self.asm.and(true, S0, S0, S1);
        self.emit_permitted_flags(S1);
        self.asm
            .logic(true, Logic::And, true, S0, S0, S1, Shift::Lsl, 0);
        let changed = self.cold_callout(None);
        self.asm.cbnz(true, S0, changed);

        // DF is the bit above IF.
        const { assert!(1 << rflags::DF == rflags::IF << 1) };
        let position = rflags::IF.trailing_zeros();
        self.asm.ldr(3, S0, STATE, FLAGS_SHADOW);
        self.asm.ubfx(true, S1, image, position, 2);
        self.asm.bfi(true, S0, S1, position, 2);
        self.asm.str(3, S0, STATE, FLAGS_SHADOW);
        self.emit_flags_from_image(image);
        self.emit_stack_offset(stack, stack, i64::from(bytes));
        self.set_stack_pointer(stack);
        self.free_temp(image);
        self.free_temp(stack);
        Ok(())
    }

    /// Write the system flags that the guest can change without an exception or
    /// another effect to `rd`: IF or nothing.
    fn emit_permitted_flags(&mut self, rd: u8) {
        const { assert!(X86A64ExtState::RIGHT_INTERRUPT_FLAG == 1) };
        self.asm
            .ldr(3, rd, STATE, extension(X86A64ExtState::RIGHTS_OFFSET));
        self.asm.ubfx(true, rd, rd, 0, 1);
        self.asm.lsl_imm(true, rd, rd, rflags::IF.trailing_zeros());
    }
}
