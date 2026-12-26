//! System state that the guest reads or changes within a region.
//!
//! The runtime determines which of these instructions complete without an
//! exception, because that depends on state that only the runtime changes: the
//! mode, the privilege level, IOPL and CR4. The interpreter runs the others and
//! raises the exception.

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::abi::aarch64::x86_guest::X86A64ExtState;
use crate::ir::ops::{
    OpKind, SmirOp, X86ControlReg, X86SystemSelector, X86SystemSelectorStoreOp,
    X86SystemSelectorTarget,
};
use crate::ir::types::{ArchReg, MemWidth, OpWidth, VReg, X86Reg};
use crate::lower::LowerError;

use super::asm::{Logic, SP, ZR};
use super::entry::extension;
use super::memory::{Source, access_size};
use super::system::{FLAGS_SHADOW, RSP, rflags};
use super::{RETIRED, RegionEmitter, S0, S1, STATE, frame, scalar_bits, unsupported};

/// log2 of the size of a selector in memory.
const SELECTOR_SIZE: u32 = 1;
/// Bits of a canonical address that are not copies of the highest one.
const CANONICAL_BITS: u32 = 48;

fn base_offset(base: VReg) -> Result<usize, LowerError> {
    match base {
        VReg::Arch(ArchReg::X86(X86Reg::FsBase)) => {
            Ok(Aarch64GuestRegs::X86_FS_BASE_OFFSET as usize)
        }
        VReg::Arch(ArchReg::X86(X86Reg::GsBase)) => {
            Ok(Aarch64GuestRegs::X86_GS_BASE_OFFSET as usize)
        }
        base => Err(unsupported(format!("segment base {base:?}"))),
    }
}

/// Offset of a selector that every privilege level can read.
fn selector_offset(selector: X86SystemSelector) -> Result<usize, LowerError> {
    let index = match selector {
        X86SystemSelector::Es => 0,
        X86SystemSelector::Cs => 1,
        X86SystemSelector::Ss => 2,
        X86SystemSelector::Ds => 3,
        X86SystemSelector::Fs => 4,
        X86SystemSelector::Gs => 5,
        X86SystemSelector::Ldtr | X86SystemSelector::Tr => {
            return Err(unsupported("system segment selector"));
        }
    };
    Ok(extension(X86A64ExtState::SELECTORS_OFFSET) + 2 * index)
}

impl RegionEmitter<'_> {
    pub(super) fn emit_privileged(&mut self, op: &SmirOp) -> Result<bool, LowerError> {
        match &op.kind {
            OpKind::X86Cli { requires_apx, .. } => {
                self.require_apx(*requires_apx)?;
                self.emit_cli();
            }
            OpKind::X86Sti { requires_apx, .. } => {
                self.require_apx(*requires_apx)?;
                self.emit_sti();
            }
            OpKind::X86FsGsBase {
                operand,
                base,
                write,
                width,
                requires_apx,
            } => {
                self.require_apx(*requires_apx)?;
                if *write {
                    self.emit_write_base(*operand, *base, *width)?;
                } else {
                    self.emit_read_base(*operand, *base, *width)?;
                }
            }
            OpKind::SetAC { value } => self.emit_set_alignment_check(*value),
            OpKind::X86SwapGs { .. } => self.emit_swapgs(),
            OpKind::X86ReadControl { dst, control } => self.emit_read_control(*dst, *control)?,
            OpKind::X86SystemSelectorStore(store) => self.emit_selector_store(store)?,
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Let the interpreter raise the exception if the guest lacks `right`, one
    /// of the `RIGHT_*` bits of [`X86A64ExtState`].
    fn require_right(&mut self, right: u64) {
        self.asm
            .ldr(3, S0, STATE, extension(X86A64ExtState::RIGHTS_OFFSET));
        let encoded = self.asm.try_logic_imm(true, Logic::And, S0, S0, right);
        debug_assert!(encoded, "a single bit fits a logical immediate");
        let refused = self.cold_callout(None);
        self.asm.cbz(true, S0, refused);
    }

    fn emit_cli(&mut self) {
        self.require_right(X86A64ExtState::RIGHT_INTERRUPT_FLAG);
        self.asm.ldr(3, S0, STATE, FLAGS_SHADOW);
        let encoded = self
            .asm
            .try_logic_imm(true, Logic::And, S0, S0, !rflags::IF);
        debug_assert!(encoded);
        self.asm.str(3, S0, STATE, FLAGS_SHADOW);
    }

    /// STI inhibits interrupts up to the end of the next instruction if it
    /// changes IF (Intel SDM Vol. 2B). The runtime takes the inhibition from the
    /// count of retired instructions, wherever the region ends.
    fn emit_sti(&mut self) {
        self.require_right(X86A64ExtState::RIGHT_INTERRUPT_FLAG);
        self.asm.ldr(3, S0, STATE, FLAGS_SHADOW);
        let encoded = self.asm.try_logic_imm(true, Logic::Orr, S1, S0, rflags::IF);
        debug_assert!(encoded);
        self.asm.str(3, S1, STATE, FLAGS_SHADOW);
        self.asm.ubfx(true, S0, S0, rflags::IF.trailing_zeros(), 1);
        let count = u64::from(self.state.retired) + 1;
        let encoded = self
            .asm
            .try_addsub_imm(true, false, false, S1, RETIRED, count);
        debug_assert!(encoded, "region size fits an immediate");
        // If IF was set, a count that has passed.
        self.asm.addsub(true, true, false, S1, S1, S0, 1);
        let shadow = extension(X86A64ExtState::INTERRUPT_SHADOW_OFFSET);
        self.asm.str(3, S1, STATE, shadow);
    }

    /// CLAC and STAC. Interrupt handlers clear AC without need, and only a
    /// change concerns the runtime.
    fn emit_set_alignment_check(&mut self, value: bool) {
        self.require_right(X86A64ExtState::RIGHT_ALIGNMENT_CHECK);
        let unchanged = self.asm.label();
        self.asm.ldr(3, S0, STATE, FLAGS_SHADOW);
        self.asm.ubfx(true, S0, S0, rflags::AC.trailing_zeros(), 1);
        if value {
            self.asm.cbnz(true, S0, unchanged);
        } else {
            self.asm.cbz(true, S0, unchanged);
        }
        self.insn.uses_helper = true;
        let function = extension(X86A64ExtState::SET_ALIGNMENT_CHECK_FN_OFFSET);
        self.asm.ldr(3, S0, STATE, function);
        self.asm.str(3, S0, SP, frame::ARG1);
        self.asm.str(3, ZR, SP, frame::ARG0);
        self.asm.mov(true, S0, STATE);
        self.asm.movi(S1, u64::from(value));
        let thunk = self.thunks.pure(&mut self.asm);
        self.asm.bl(thunk);
        self.emit_load_tables();
        self.asm.bind(unchanged);
    }

    fn emit_read_base(&mut self, dst: VReg, base: VReg, width: OpWidth) -> Result<(), LowerError> {
        let offset = base_offset(base)?;
        self.require_right(X86A64ExtState::RIGHT_FSGSBASE);
        self.asm.ldr(3, S0, STATE, offset);
        self.write_value(dst, S0, scalar_bits(width)?)?;
        Ok(())
    }

    fn emit_write_base(&mut self, src: VReg, base: VReg, width: OpWidth) -> Result<(), LowerError> {
        let offset = base_offset(base)?;
        let source = self.read(src, S1)?;
        self.require_right(X86A64ExtState::RIGHT_FSGSBASE);
        if width == OpWidth::W64 {
            self.asm.sbfx(true, S0, source, 0, CANONICAL_BITS);
            self.asm.eor(true, S0, S0, source);
            let refused = self.cold_callout(None);
            self.asm.cbnz(true, S0, refused);
        }
        self.asm.zext(S0, source, scalar_bits(width)?);
        self.asm.str(3, S0, STATE, offset);
        Ok(())
    }

    fn emit_swapgs(&mut self) {
        self.require_right(X86A64ExtState::RIGHT_SWAPGS);
        let active = Aarch64GuestRegs::X86_GS_BASE_OFFSET as usize;
        let inactive = extension(X86A64ExtState::KERNEL_GS_BASE_OFFSET);
        self.asm.ldr(3, S0, STATE, active);
        self.asm.ldr(3, S1, STATE, inactive);
        self.asm.str(3, S1, STATE, active);
        self.asm.str(3, S0, STATE, inactive);
    }

    fn emit_read_control(&mut self, dst: VReg, control: X86ControlReg) -> Result<(), LowerError> {
        let offset = match control {
            X86ControlReg::Cr0 => X86A64ExtState::CR0_OFFSET,
            X86ControlReg::Cr2 => X86A64ExtState::CR2_OFFSET,
            X86ControlReg::Cr3 => X86A64ExtState::CR3_OFFSET,
            X86ControlReg::Cr4 => X86A64ExtState::CR4_OFFSET,
            // The local APIC has the task priority.
            X86ControlReg::Cr8 => return Err(unsupported("read of CR8")),
        };
        self.require_right(X86A64ExtState::RIGHT_READ_CONTROL);
        self.asm.ldr(3, S0, STATE, extension(offset));
        let bits = if self.options.mode32 { 32 } else { 64 };
        self.write_value(dst, S0, bits)?;
        Ok(())
    }

    /// MOV r/m, Sreg and PUSH Sreg.
    fn emit_selector_store(&mut self, store: &X86SystemSelectorStoreOp) -> Result<(), LowerError> {
        self.require_apx(store.requires_apx)?;
        let offset = selector_offset(store.selector)?;
        match &store.target {
            X86SystemSelectorTarget::Register { dst, width } => {
                self.asm.ldr(SELECTOR_SIZE, S0, STATE, offset);
                self.write_value(*dst, S0, scalar_bits(*width)?)?;
            }
            X86SystemSelectorTarget::Memory { addr } => {
                let address = self.effective_address(addr)?;
                let selector = self.alloc_temp()?;
                self.asm.ldr(SELECTOR_SIZE, selector, STATE, offset);
                self.emit_store(&address, SELECTOR_SIZE, Source::Reg(selector))?;
                self.free_temp(selector);
            }
            X86SystemSelectorTarget::Stack { width, .. } => {
                let slot = i64::from(width.bytes());
                // A push of 32 bits writes only the selector.
                let written = match width {
                    MemWidth::B4 => SELECTOR_SIZE,
                    width => access_size(*width)?,
                };
                let stack = self.stack_offset(RSP, -slot)?;
                let selector = self.alloc_temp()?;
                self.asm.ldr(SELECTOR_SIZE, selector, STATE, offset);
                let address = self.stack_address(stack);
                self.emit_store(&address, written, Source::Reg(selector))?;
                self.set_stack_pointer(stack);
                self.free_temp(selector);
                self.free_temp(stack);
            }
        }
        Ok(())
    }
}
