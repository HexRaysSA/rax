//! System state that the guest reads or changes within a region.
//!
//! The runtime determines which of these instructions complete without an
//! exception, because that depends on state that only the runtime changes: the
//! mode, the privilege level, IOPL and CR4. The interpreter runs the others and
//! raises the exception.

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::abi::aarch64::x86_guest::X86A64ExtState;
use crate::ir::ops::{
    OpKind, SmirOp, X86ControlReg, X86DebugReg, X86DescriptorTable, X86DescriptorTableStoreOp,
    X86MonitorMwaitOp, X86SmswOp, X86SmswTarget, X86SystemSelector, X86SystemSelectorStoreOp,
    X86SystemSelectorTarget, X86WaitPkgOp,
};
use crate::ir::types::{ArchReg, MemWidth, OpWidth, VReg, X86Reg};
use crate::lower::LowerError;

use super::asm::{Logic, ZR};
use super::entry::extension;
use super::memory::{HostAddress, Source, access_size};
use super::system::{FLAGS_SHADOW, rflags};
use super::{READ_TLB, RegionEmitter, S0, S1, STATE, WRITE_TLB, scalar_bits, unsupported};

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

/// Offset of a selector, and the right to read it if not every privilege level
/// has it.
fn selector_offset(selector: X86SystemSelector) -> (usize, Option<u64>) {
    let system = extension(X86A64ExtState::SYSTEM_SELECTORS_OFFSET);
    let index = match selector {
        X86SystemSelector::Es => 0,
        X86SystemSelector::Cs => 1,
        X86SystemSelector::Ss => 2,
        X86SystemSelector::Ds => 3,
        X86SystemSelector::Fs => 4,
        X86SystemSelector::Gs => 5,
        X86SystemSelector::Ldtr => {
            return (system, Some(X86A64ExtState::RIGHT_STORE_SELECTOR));
        }
        X86SystemSelector::Tr => {
            return (system + 2, Some(X86A64ExtState::RIGHT_STORE_SELECTOR));
        }
    };
    let offset = extension(X86A64ExtState::SELECTORS_OFFSET) + 2 * index;
    (offset, None)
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
            OpKind::X86ReadDebug { dst, debug } => self.emit_read_debug(*dst, *debug)?,
            OpKind::X86Clts => self.emit_clear_task_switched(),
            OpKind::X86ReadPid { dst } => {
                self.asm
                    .ldr(3, S0, STATE, extension(X86A64ExtState::TSC_AUX_OFFSET));
                self.write_value(*dst, S0, 64)?;
            }
            OpKind::X86SystemSelectorStore(store) => self.emit_selector_store(store)?,
            OpKind::X86Smsw(store) => self.emit_status_word_store(store)?,
            OpKind::X86DescriptorTableStore(store) => self.emit_table_store(store)?,
            OpKind::X86MonitorMwait(monitor) => self.emit_monitor_mwait(monitor)?,
            OpKind::X86WaitPkg(wait) => self.emit_user_wait(wait)?,
            OpKind::X86XGetBv {
                dst_low,
                dst_high,
                selector,
            } => self.emit_read_extended_control(*dst_low, *dst_high, *selector)?,
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Let the interpreter raise the exception if the guest lacks `right`, one
    /// of the `RIGHT_*` bits of [`X86A64ExtState`].
    pub(super) fn require_right(&mut self, right: u64) {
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
        self.emit_retired_count(S1, self.state.retired + 1);
        // If IF was set, a count that has passed.
        self.asm.addsub(true, true, false, S1, S1, S0, 1);
        let shadow = extension(X86A64ExtState::INTERRUPT_SHADOW_OFFSET);
        self.asm.str(3, S1, STATE, shadow);
    }

    /// CLAC and STAC. The runtime has prepared the translation tables for both
    /// values of AC. It takes the value over when native code calls it.
    fn emit_set_alignment_check(&mut self, value: bool) {
        self.require_right(X86A64ExtState::RIGHT_ALIGNMENT_CHECK);
        self.asm.ldr(3, S0, STATE, FLAGS_SHADOW);
        let (operation, bits) = if value {
            (Logic::Orr, rflags::AC)
        } else {
            (Logic::And, !rflags::AC)
        };
        let encoded = self.asm.try_logic_imm(true, operation, S0, S0, bits);
        debug_assert!(encoded, "one bit or all others fit a logical immediate");
        self.asm.str(3, S0, STATE, FLAGS_SHADOW);
        let read = extension(X86A64ExtState::TLBS_BY_AC_OFFSET) + 16 * usize::from(value);
        self.asm.ldr(3, READ_TLB, STATE, read);
        self.asm.ldr(3, WRITE_TLB, STATE, read + 8);
        self.emit_store_tables();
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

    fn emit_read_debug(&mut self, dst: VReg, debug: X86DebugReg) -> Result<(), LowerError> {
        let index = match debug {
            X86DebugReg::Dr0 => 0,
            X86DebugReg::Dr1 => 1,
            X86DebugReg::Dr2 => 2,
            X86DebugReg::Dr3 => 3,
            // CR4.DE decides whether they are DR6 and DR7 or undefined.
            X86DebugReg::Dr4 | X86DebugReg::Dr5 => return Err(unsupported("alias of DR6 or DR7")),
            X86DebugReg::Dr6 => 6,
            X86DebugReg::Dr7 => 7,
        };
        self.require_right(X86A64ExtState::RIGHT_READ_DEBUG);
        let registers = extension(X86A64ExtState::DEBUG_REGISTERS_OFFSET);
        self.asm.ldr(3, S0, STATE, registers + 8 * index);
        let bits = if self.options.mode32 { 32 } else { 64 };
        self.write_value(dst, S0, bits)?;
        Ok(())
    }

    /// CLTS. Native code depends on CR0.TS, so the runtime clears it. Without it
    /// the instruction does nothing.
    fn emit_clear_task_switched(&mut self) {
        const TASK_SWITCHED: u64 = 1 << 3;
        self.require_right(X86A64ExtState::RIGHT_READ_CONTROL);
        self.asm
            .ldr(3, S0, STATE, extension(X86A64ExtState::CR0_OFFSET));
        let encoded = self
            .asm
            .try_logic_imm(true, Logic::And, S0, S0, TASK_SWITCHED);
        debug_assert!(encoded, "a single bit fits a logical immediate");
        let is_set = self.cold_callout(None);
        self.asm.cbnz(true, S0, is_set);
    }

    /// SMSW, which stores the low 16 bits of CR0 in memory and as many as fit in
    /// a register.
    fn emit_status_word_store(&mut self, store: &X86SmswOp) -> Result<(), LowerError> {
        const WORD: u32 = 1;
        self.require_apx(store.requires_apx)?;
        self.require_right(X86A64ExtState::RIGHT_STORE_SYSTEM);
        let offset = extension(X86A64ExtState::CR0_OFFSET);
        match &store.target {
            X86SmswTarget::Register { dst, width } => {
                self.asm.ldr(3, S0, STATE, offset);
                self.write_value(*dst, S0, scalar_bits(*width)?)?;
            }
            X86SmswTarget::Memory { addr } => {
                let address = self.effective_address(addr)?;
                let value = self.alloc_temp()?;
                self.asm.ldr(3, value, STATE, offset);
                self.emit_store(&address, WORD, Source::Reg(value))?;
                self.free_temp(value);
            }
        }
        Ok(())
    }

    /// SGDT and SIDT, which store the limit in 2 bytes and the base behind it. The
    /// runtime stores an operand near the end of a page.
    fn emit_table_store(&mut self, store: &X86DescriptorTableStoreOp) -> Result<(), LowerError> {
        const LIMIT_SIZE: u32 = 1;
        self.require_apx(store.requires_apx)?;
        self.require_right(X86A64ExtState::RIGHT_STORE_SYSTEM);
        let index = match store.table {
            X86DescriptorTable::Gdt => 0,
            X86DescriptorTable::Idt => 1,
        };
        let limit = extension(X86A64ExtState::DESCRIPTOR_TABLES_OFFSET) + 16 * index;
        // The smallest power of two that contains the operand.
        let (base_size, range) = if self.options.mode32 { (2, 3) } else { (3, 4) };
        let address = self.effective_address(&store.addr)?;
        let target = self.alloc_temp()?;
        self.emit_range_address(&address, range, true, target)?;
        let value = self.alloc_temp()?;
        self.asm.ldr(3, value, STATE, limit);
        let host = HostAddress::register(target);
        self.emit_host_store(host, LIMIT_SIZE, Source::Reg(value), None);
        self.asm.ldr(3, value, STATE, limit + 8);
        let host = HostAddress::displaced(target, 1 << LIMIT_SIZE);
        self.emit_host_store(host, base_size, Source::Reg(value), None);
        self.free_temp(value);
        self.free_temp(target);
        Ok(())
    }

    /// MONITOR and MWAIT, neither of which has extensions in RCX. MONITOR has the
    /// order and the faults of a load of one byte (Intel SDM Vol. 2B). MWAIT can
    /// end its wait at any time, and does so at once.
    fn emit_monitor_mwait(&mut self, monitor: &X86MonitorMwaitOp) -> Result<(), LowerError> {
        self.require_right(X86A64ExtState::RIGHT_MONITOR);
        let extensions = self.read(monitor.rcx, S0)?;
        let refused = self.cold_callout(None);
        self.asm.cbnz(!self.options.mode32, extensions, refused);
        if let Some(address) = &monitor.addr {
            let address = self.effective_address(address)?;
            self.emit_load(&address, 0, false, S0)?;
        }
        Ok(())
    }

    /// UMONITOR, UMWAIT and TPAUSE. The waits return at once and clear the status
    /// flags, because an event that depends on the implementation can end them.
    fn emit_user_wait(&mut self, wait: &X86WaitPkgOp) -> Result<(), LowerError> {
        const RESERVED: u64 = 0xFFFF_FFFE;
        let control = match wait {
            X86WaitPkgOp::Umonitor { addr, .. } => {
                let address = self.effective_address(addr)?;
                return self.emit_load(&address, 0, false, S0);
            }
            X86WaitPkgOp::Umwait { control, .. } | X86WaitPkgOp::Tpause { control, .. } => *control,
        };
        self.require_right(X86A64ExtState::RIGHT_WAIT);
        let control = self.read(control, S0)?;
        let encoded = self
            .asm
            .try_logic_imm(false, Logic::And, S0, control, RESERVED);
        debug_assert!(encoded, "a run of ones fits a logical immediate");
        let refused = self.cold_callout(None);
        self.asm.cbnz(false, S0, refused);
        self.emit_flags_from_image(ZR);
        Ok(())
    }

    /// XGETBV of XCR0. The runtime determines which components are in use.
    fn emit_read_extended_control(
        &mut self,
        low: VReg,
        high: VReg,
        selector: VReg,
    ) -> Result<(), LowerError> {
        self.require_right(X86A64ExtState::RIGHT_READ_EXTENDED_CONTROL);
        let selector = self.read(selector, S0)?;
        let other = self.cold_callout(None);
        self.asm.cbnz(false, selector, other);
        let offset = extension(X86A64ExtState::XCR0_OFFSET);
        self.asm.ldr(2, S0, STATE, offset);
        self.write_value(low, S0, 32)?;
        self.asm.ldr(2, S0, STATE, offset + 4);
        self.write_value(high, S0, 32)?;
        Ok(())
    }

    /// MOV r/m, Sreg, PUSH Sreg, SLDT and STR.
    fn emit_selector_store(&mut self, store: &X86SystemSelectorStoreOp) -> Result<(), LowerError> {
        self.require_apx(store.requires_apx)?;
        let (offset, right) = selector_offset(store.selector);
        if let Some(right) = right {
            self.require_right(right);
        }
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
                let stack = self.pushed_operand(slot)?;
                let selector = self.alloc_temp()?;
                self.asm.ldr(SELECTOR_SIZE, selector, STATE, offset);
                self.emit_store(&stack.address, written, Source::Reg(selector))?;
                self.commit_push(stack);
                self.free_temp(selector);
            }
        }
        Ok(())
    }
}
