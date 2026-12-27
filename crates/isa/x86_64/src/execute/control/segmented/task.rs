//! Hardware task switches (Intel SDM 086 Vol. 3A, 9.3 and 9.4).

use crate::cpu::X86_64Vcpu;
use crate::execute::control::decode_x86_far_return_code;
use crate::execute::system::{
    X86SegmentLoadTarget, X86SystemDescriptorFault, decode_x86_ldt_descriptor,
    decode_x86_segment_load_descriptor, x86_real_mode_segment,
};
use crate::flags;
use crate::privilege;
use rax_core::width::OpWidth;
use rax_model_x86_64::control::far::selector_error_code;
use rax_model_x86_64::control::gate::{X86TaskDescriptor, decode_x86_task_descriptor};
use rax_state::snapshot::Segment;

use super::{ACCESSED, DescriptorMark, Frame, Stack, TransferFault};

/// Busy bit in the type of a TSS descriptor.
const DESCRIPTOR_BUSY: u64 = 1 << 41;
const TYPE_BUSY: u8 = 0x2;
const TYPE_ACCESSED_CODE: u8 = 0xB;

const CR0_TS: u64 = 1 << 3;
const CR0_PG: u64 = 1 << 31;
const DR6_BT: u64 = 1 << 15;
/// L0 to L3 and LE of DR7, which every task switch clears.
const DR7_LOCAL_ENABLES: u64 = 0x155;
const DEFINED_FLAGS: u64 = 0x3F_7FD5;
/// Bits 31:16 of the general registers after a load from a 16-bit TSS. The SDM
/// does not define them.
const NARROW_REGISTER_HIGH: u64 = 0xFFFF_0000;

/// Cause of a task switch, which decides about the busy flags and the link.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TaskSwitch {
    Jump,
    Call,
    /// IRET with NT set.
    Return,
    /// An event through a task gate in the IDT.
    Event {
        /// EXT bit of the error codes.
        external: u32,
        error_code: Option<u32>,
    },
}

impl TaskSwitch {
    fn external(self) -> u32 {
        match self {
            Self::Event { external, .. } => external,
            _ => 0,
        }
    }

    /// Whether the new task returns to the old one.
    fn is_nested(self) -> bool {
        matches!(self, Self::Call | Self::Event { .. })
    }
}

/// Offsets in a TSS (Intel SDM 086 Vol. 3A, figures 9-2 and 9-10).
struct Layout {
    /// Size of EIP, EFLAGS and each general register.
    register_size: u8,
    /// Smallest limit.
    limit: u32,
    instruction_pointer: usize,
    flags: usize,
    registers: usize,
    selectors: usize,
    selector_count: usize,
    ldt: usize,
}

const WIDE_LAYOUT: Layout = Layout {
    register_size: 4,
    limit: 0x67,
    instruction_pointer: 0x20,
    flags: 0x24,
    registers: 0x28,
    selectors: 0x48,
    selector_count: 6,
    ldt: 0x60,
};
const NARROW_LAYOUT: Layout = Layout {
    register_size: 2,
    limit: 0x2B,
    instruction_pointer: 0x0E,
    flags: 0x10,
    registers: 0x12,
    selectors: 0x22,
    selector_count: 4,
    ldt: 0x2A,
};
const WIDE_CR3: usize = 0x1C;
const WIDE_DEBUG_TRAP: usize = 0x64;

impl Layout {
    fn of(is_wide: bool) -> &'static Self {
        if is_wide {
            &WIDE_LAYOUT
        } else {
            &NARROW_LAYOUT
        }
    }

    fn register(&self, index: usize) -> usize {
        self.registers + index * usize::from(self.register_size)
    }

    /// ES, CS, SS, DS, FS and GS.
    fn selector(&self, index: usize) -> usize {
        self.selectors + index * usize::from(self.register_size)
    }
}

/// The bytes of a TSS that a task switch reads.
struct TaskImage {
    bytes: [u8; 0x68],
    layout: &'static Layout,
}

impl TaskImage {
    fn word(&self, offset: usize) -> u16 {
        u16::from_le_bytes([self.bytes[offset], self.bytes[offset + 1]])
    }

    fn register(&self, offset: usize) -> u32 {
        let low = u32::from(self.word(offset));
        if self.layout.register_size == 4 {
            low | u32::from(self.word(offset + 2)) << 16
        } else {
            low
        }
    }

    fn selector(&self, index: usize) -> u16 {
        if index < self.layout.selector_count {
            self.word(self.layout.selector(index))
        } else {
            0
        }
    }
}

const ES: usize = 0;
const CS: usize = 1;
const SS: usize = 2;
const DS: usize = 3;
const FS: usize = 4;
const GS: usize = 5;

impl X86_64Vcpu {
    /// Whether the current TSS has the 32-bit format, or `None` without a TSS.
    pub(crate) fn current_tss_format(&self) -> Option<bool> {
        let tr = &self.sregs.tr;
        if tr.selector & 0xFFFC == 0 || tr.unusable || !tr.present || tr.s {
            return None;
        }
        match tr.type_ & 0xF & !TYPE_BUSY {
            0x1 => Some(false),
            0x9 => Some(true),
            _ => None,
        }
    }

    /// Switch to the task whose TSS `selector` in a task gate names.
    pub(crate) fn switch_task_through_gate(
        &mut self,
        selector: u16,
        cause: TaskSwitch,
        return_rip: u64,
    ) -> Result<(), TransferFault> {
        let error_code = selector_error_code(selector) | cause.external();
        let fault = || TransferFault::general_protection(error_code);
        if selector & 0x4 != 0 {
            return Err(fault());
        }
        let address = self
            .far_jump_descriptor_address(selector, 8)
            .map_err(|_| fault())?;
        let raw = self.mmu.read_u64_supervisor(address, &self.sregs)?;
        let task = decode_x86_task_descriptor(raw, false).ok_or_else(fault)?;
        if raw >> 47 & 1 == 0 {
            return Err(TransferFault::not_present(error_code));
        }
        self.switch_task(selector, task, cause, return_rip)
    }

    /// IRET with NT set: continue the task that the link of the current TSS
    /// names.
    pub(super) fn return_from_nested_task(&mut self, next_rip: u64) -> Result<(), TransferFault> {
        let current = selector_error_code(self.sregs.tr.selector);
        if self.current_tss_format().is_none() {
            return Err(TransferFault::invalid_tss(current));
        }
        let mut link = [0_u8; 2];
        self.mmu
            .read_supervisor(self.sregs.tr.base, &mut link, &self.sregs)?;
        let selector = u16::from_le_bytes(link);
        let error_code = selector_error_code(selector);
        let fault = || TransferFault::invalid_tss(error_code);
        if selector & 0x4 != 0 {
            return Err(fault());
        }
        let address = self
            .far_jump_descriptor_address(selector, 8)
            .map_err(|_| fault())?;
        let raw = self.mmu.read_u64_supervisor(address, &self.sregs)?;
        let task = decode_x86_task_descriptor(raw, true).ok_or_else(fault)?;
        if raw >> 47 & 1 == 0 {
            return Err(TransferFault::not_present(error_code));
        }
        self.switch_task(selector, task, TaskSwitch::Return, next_rip)
    }

    /// Save the current task, which continues at `return_rip`, and continue the
    /// task of the TSS `task`, whose descriptor `selector` names.
    pub(crate) fn switch_task(
        &mut self,
        selector: u16,
        task: X86TaskDescriptor,
        cause: TaskSwitch,
        return_rip: u64,
    ) -> Result<(), TransferFault> {
        let external = cause.external();
        let layout = Layout::of(task.wide);
        if task.limit < layout.limit {
            let error_code = selector_error_code(selector) | external;
            return Err(TransferFault::invalid_tss(error_code));
        }
        let old_selector = self.sregs.tr.selector;
        let old_fault = || TransferFault::invalid_tss(selector_error_code(old_selector) | external);
        let old_layout = Layout::of(self.current_tss_format().ok_or_else(old_fault)?);
        if self.sregs.tr.limit < old_layout.limit {
            return Err(old_fault());
        }

        // Every access that can fault comes before the first write.
        let supervisor = privilege::supervisor(&self.sregs);
        let mut image = TaskImage {
            bytes: [0; 0x68],
            layout,
        };
        self.mmu.read_supervisor(
            task.base,
            &mut image.bytes[..=layout.limit as usize],
            &self.sregs,
        )?;
        let new_descriptor = self.far_jump_descriptor_address(selector, 8)?;
        let old_descriptor = self
            .far_jump_descriptor_address(old_selector, 8)
            .map_err(|_| old_fault())?;
        self.mmu
            .preflight_write_range(new_descriptor, 8, &supervisor)?;
        self.mmu
            .preflight_write_range(old_descriptor, 8, &supervisor)?;
        self.mmu.preflight_write_range(
            self.sregs.tr.base + old_layout.instruction_pointer as u64,
            old_layout.ldt - old_layout.instruction_pointer,
            &supervisor,
        )?;
        if cause.is_nested() {
            self.mmu.preflight_write_range(task.base, 2, &supervisor)?;
        }

        self.save_task(old_layout, cause, return_rip)?;
        if !cause.is_nested() {
            let raw = self.mmu.read_u64_supervisor(old_descriptor, &self.sregs)?;
            self.mmu
                .write_u64_supervisor(old_descriptor, raw & !DESCRIPTOR_BUSY, &self.sregs)?;
        }
        if cause != TaskSwitch::Return {
            let raw = self.mmu.read_u64_supervisor(new_descriptor, &self.sregs)?;
            self.mmu
                .write_u64_supervisor(new_descriptor, raw | DESCRIPTOR_BUSY, &self.sregs)?;
        }
        if cause.is_nested() {
            self.mmu
                .write_supervisor(task.base, &old_selector.to_le_bytes(), &self.sregs)?;
        }

        self.sregs.tr = Segment {
            base: task.base,
            limit: task.limit,
            selector,
            type_: if task.wide { 0x9 } else { 0x1 } | TYPE_BUSY,
            present: true,
            ..Segment::default()
        };
        self.load_task_registers(&image, cause);
        self.load_task_segments(&image, external)?;
        self.enter_task(&image, cause)
    }

    fn save_task(
        &mut self,
        layout: &Layout,
        cause: TaskSwitch,
        return_rip: u64,
    ) -> Result<(), TransferFault> {
        self.materialize_flags();
        let mut rflags = self.regs.rflags;
        if cause == TaskSwitch::Return {
            rflags &= !flags::bits::NT;
        }
        let base = self.sregs.tr.base;
        let size = usize::from(layout.register_size);
        let mut save = |cpu: &mut Self, offset: usize, value: u64, size: usize| {
            cpu.mmu.write_supervisor(
                base + offset as u64,
                &value.to_le_bytes()[..size],
                &cpu.sregs,
            )
        };
        save(self, layout.instruction_pointer, return_rip, size)?;
        save(self, layout.flags, rflags, size)?;
        for index in 0..8 {
            let value = self.get_reg(index as u8, 4);
            save(self, layout.register(index), value, size)?;
        }
        for index in 0..layout.selector_count {
            let value = u64::from(self.get_sreg(index as u8));
            save(self, layout.selector(index), value, 2)?;
        }
        Ok(())
    }

    fn load_task_registers(&mut self, image: &TaskImage, cause: TaskSwitch) {
        let layout = image.layout;
        let is_wide = layout.register_size == 4;
        self.sregs.cr0 |= CR0_TS;
        if is_wide && self.sregs.cr0 & CR0_PG != 0 {
            self.sregs.cr3 = u64::from(image.register(WIDE_CR3));
            self.mmu.flush_tlb_after_control_write(3, self.sregs.cr3);
        }
        self.sregs.dr7 &= !DR7_LOCAL_ENABLES;

        self.regs.rip = u64::from(image.register(layout.instruction_pointer));
        self.regs.rflags = (u64::from(image.register(layout.flags)) & DEFINED_FLAGS) | 2;
        if cause.is_nested() {
            self.regs.rflags |= flags::bits::NT;
        }
        self.clear_lazy_flags();
        let high = if is_wide { 0 } else { NARROW_REGISTER_HIGH };
        for index in 0..8 {
            let value = u64::from(image.register(layout.register(index))) | high;
            self.set_reg(index as u8, value, 4);
        }
        self.interrupt_inhibit = false;
    }

    /// Load LDTR and the segment registers. A fault occurs in the new task,
    /// which has all of its selectors then.
    fn load_task_segments(
        &mut self,
        image: &TaskImage,
        external: u32,
    ) -> Result<(), TransferFault> {
        let is_virtual_8086 = self.regs.rflags & flags::bits::VM != 0;
        let level = if is_virtual_8086 {
            3
        } else {
            (image.selector(CS) & 3) as u8
        };
        for index in [ES, CS, SS, DS, FS, GS] {
            let selector = image.selector(index);
            let segment = if is_virtual_8086 {
                x86_real_mode_segment(selector, true)
            } else {
                Segment {
                    selector,
                    dpl: level,
                    type_: if index == CS { TYPE_ACCESSED_CODE } else { 0 },
                    unusable: true,
                    ..Segment::default()
                }
            };
            self.set_task_segment(index, segment);
        }
        self.load_task_ldt(image.word(image.layout.ldt), external)?;
        if is_virtual_8086 {
            return Ok(());
        }

        let invalid = |fault, selector| match fault {
            X86SystemDescriptorFault::GeneralProtection { .. } => {
                TransferFault::invalid_tss(selector_error_code(selector) | external)
            }
            X86SystemDescriptorFault::SegmentNotPresent { error_code } => {
                TransferFault::not_present(error_code | external)
            }
        };
        let selector = image.selector(CS);
        let (raw, address) = self.read_task_descriptor(selector, external)?;
        // RPL is the new privilege level, and any level can switch to it.
        let code = decode_x86_far_return_code(
            selector,
            self.code_descriptor_image(raw),
            self.regs.rip,
            OpWidth::W32,
            0,
            false,
        )
        .map_err(|fault| invalid(fault, selector))?;
        self.set_descriptor_mark(DescriptorMark::new(address, raw))?;
        self.sregs.cs = code.segment;

        let (stack, mark) = self.load_stack_segment(image.selector(SS), level, external)?;
        self.set_descriptor_mark(mark)?;
        self.sregs.ss = stack;

        for (index, target) in [
            (DS, X86SegmentLoadTarget::Ds),
            (ES, X86SegmentLoadTarget::Es),
            (FS, X86SegmentLoadTarget::Fs),
            (GS, X86SegmentLoadTarget::Gs),
        ] {
            let selector = image.selector(index);
            if selector & 0xFFFC == 0 {
                continue;
            }
            let (raw, address) = self.read_task_descriptor(selector, external)?;
            let descriptor = decode_x86_segment_load_descriptor(target, selector, raw, level)
                .map_err(|fault| invalid(fault, selector))?;
            debug_assert_eq!(descriptor.accessed_low, raw | ACCESSED);
            self.set_descriptor_mark(DescriptorMark::new(address, raw))?;
            self.set_task_segment(index, descriptor.segment);
        }
        Ok(())
    }

    fn set_task_segment(&mut self, index: usize, segment: Segment) {
        let register = match index {
            ES => &mut self.sregs.es,
            CS => &mut self.sregs.cs,
            SS => &mut self.sregs.ss,
            DS => &mut self.sregs.ds,
            FS => &mut self.sregs.fs,
            _ => &mut self.sregs.gs,
        };
        *register = segment;
    }

    fn load_task_ldt(&mut self, selector: u16, external: u32) -> Result<(), TransferFault> {
        self.sregs.ldt = Segment {
            selector,
            unusable: true,
            ..Segment::default()
        };
        if selector & 0xFFFC == 0 {
            return Ok(());
        }
        let fault = || TransferFault::invalid_tss(selector_error_code(selector) | external);
        if selector & 0x4 != 0 {
            return Err(fault());
        }
        let (raw, _) = self.read_task_descriptor(selector, external)?;
        self.sregs.ldt =
            decode_x86_ldt_descriptor(selector, raw, None, false).map_err(|_| fault())?;
        Ok(())
    }

    /// The descriptor of a segment of the new task.
    fn read_task_descriptor(
        &mut self,
        selector: u16,
        external: u32,
    ) -> Result<(u64, u64), TransferFault> {
        let address = self
            .far_jump_descriptor_address(selector, 8)
            .map_err(|_| TransferFault::invalid_tss(selector_error_code(selector) | external))?;
        let raw = self.mmu.read_u64_supervisor(address, &self.sregs)?;
        Ok((raw, address))
    }

    /// What remains before the first instruction of the new task: the error code
    /// of an exception, the check of EIP and the debug trap of the TSS.
    fn enter_task(&mut self, image: &TaskImage, cause: TaskSwitch) -> Result<(), TransferFault> {
        let external = cause.external();
        let is_wide = image.layout.register_size == 4;
        if let TaskSwitch::Event {
            error_code: Some(error_code),
            ..
        } = cause
        {
            let mut frame = Frame::new(Stack::current(self), if is_wide { 4 } else { 2 });
            if !frame.push(&[u64::from(error_code)]) {
                return Err(TransferFault::stack(external));
            }
            let level = self.cpl();
            self.preflight_frame(&frame, level)?;
            self.write_frame(&frame, level)?;
            self.regs.rsp = frame.stack.rsp();
        }
        if self.regs.rip > u64::from(self.sregs.cs.limit) {
            return Err(TransferFault::general_protection(external));
        }
        if is_wide && image.word(WIDE_DEBUG_TRAP) & 1 != 0 {
            self.sregs.dr6 |= DR6_BT;
            self.inject_debug_trap()?;
        }
        Ok(())
    }
}
