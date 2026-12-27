//! JMP, CALL, RET and IRET to another segment (Intel SDM 086 Vol. 2A and 2B).

use crate::cpu::X86_64Vcpu;
use crate::flags;
use rax_core::width::OpWidth;
use rax_model_x86_64::control::far::{
    X86FarJumpDescriptor, X86FarJumpTarget, decode_x86_far_call_descriptor,
    decode_x86_far_jump_descriptor, decode_x86_far_return_code, decode_x86_legacy_call_gate_target,
    validate_x86_far_call_target_offset,
};
use rax_model_x86_64::control::gate::{
    X86LegacyCallGate, X86SystemTarget, decode_x86_system_target,
};

use super::{
    ACCESSED, CODE_OR_DATA, DescriptorMark, Frame, LoadedCode, LoadedStack, Stack, TaskSwitch,
    TransferFault,
};
use crate::execute::control::far_return::outer_stack_pointer;
use crate::execute::control::int::apply_iret_flags;

type Transfer = Result<(), TransferFault>;

/// EFLAGS that IRETD loads in real mode, and the ones that it keeps.
const REAL_MODE_IRET_LOADED: u64 = 0x25_7FD5;
const REAL_MODE_IRET_KEPT: u64 = 0x1A_0000;

fn offset_of_width(offset: u64, width: OpWidth) -> u64 {
    if width == OpWidth::W16 {
        offset & 0xFFFF
    } else {
        offset & 0xFFFF_FFFF
    }
}

fn loaded_code(target: X86FarJumpTarget, address: u64, raw: u64) -> LoadedCode {
    LoadedCode {
        segment: target.segment,
        offset: target.offset,
        mark: DescriptorMark::new(address, raw),
    }
}

impl X86_64Vcpu {
    /// Far JMP. `next_rip` is the return address of a task switch.
    pub(in crate::execute::control) fn jump_far_segmented(
        &mut self,
        selector: u16,
        offset: u64,
        width: OpWidth,
        next_rip: u64,
    ) -> Transfer {
        if self.has_real_mode_segments() {
            return self.enter_real_mode_code(selector, offset_of_width(offset, width));
        }
        if self.is_ia32e_mode() {
            return Ok(self.jump_far_ia32e(selector, offset, width, false)?);
        }

        let cpl = self.cpl();
        let (raw, address) = self.read_selected_descriptor(selector)?;
        if raw & CODE_OR_DATA != 0 {
            let image = self.code_descriptor_image(raw);
            let descriptor =
                decode_x86_far_jump_descriptor(selector, image, None, offset, width, cpl, false)?;
            let X86FarJumpDescriptor::Code(target) = descriptor else {
                unreachable!("a segment descriptor is no gate");
            };
            return self.commit_far_jump(loaded_code(target, address, raw));
        }
        match decode_x86_system_target(selector, raw, cpl)? {
            X86SystemTarget::CallGate(gate) => {
                let code = self.load_gate_code(gate, false)?;
                self.commit_far_jump(code)
            }
            X86SystemTarget::TaskGate(task) => {
                self.switch_task_through_gate(task, TaskSwitch::Jump, next_rip)
            }
            X86SystemTarget::Task(task) => {
                self.switch_task(selector, task, TaskSwitch::Jump, next_rip)
            }
        }
    }

    /// Far CALL. `return_rip` is the offset behind the instruction.
    pub(in crate::execute::control) fn call_far_segmented(
        &mut self,
        selector: u16,
        offset: u64,
        width: OpWidth,
        return_rip: u64,
    ) -> Transfer {
        let return_address = [u64::from(self.sregs.cs.selector), return_rip];
        let mut frame = Frame::new(Stack::current(self), width.bytes() as u8);
        let cpl = self.cpl();
        if self.has_real_mode_segments() {
            if !frame.push(&return_address) {
                return Err(TransferFault::stack(0));
            }
            let offset = offset_of_width(offset, width);
            if offset > 0xFFFF {
                return Err(TransferFault::general_protection(0));
            }
            self.check_call_frame_alignment(&frame, cpl)?;
            self.preflight_frame(&frame, cpl)?;
            self.write_frame(&frame, cpl)?;
            self.regs.rsp = frame.stack.rsp();
            return self.enter_real_mode_code(selector, offset);
        }

        let is_ia32e = self.is_ia32e_mode();
        let (raw, address) = self.read_selected_descriptor(selector)?;
        if raw & CODE_OR_DATA != 0 {
            let image = self.code_descriptor_image(raw);
            let descriptor = decode_x86_far_call_descriptor(
                selector, image, None, offset, width, cpl, is_ia32e,
            )?;
            let X86FarJumpDescriptor::Code(target) = descriptor else {
                unreachable!("a segment descriptor is no gate");
            };
            if !frame.push(&return_address) {
                return Err(TransferFault::stack(0));
            }
            validate_x86_far_call_target_offset(&target)?;
            return self.commit_far_call_frame(loaded_code(target, address, raw), frame, None);
        }
        if is_ia32e {
            return Ok(self.call_far_ia32e(selector, offset, width, return_rip, false)?);
        }
        match decode_x86_system_target(selector, raw, cpl)? {
            X86SystemTarget::CallGate(gate) => self.call_through_gate(gate, return_address),
            X86SystemTarget::TaskGate(task) => {
                self.switch_task_through_gate(task, TaskSwitch::Call, return_rip)
            }
            X86SystemTarget::Task(task) => {
                self.switch_task(selector, task, TaskSwitch::Call, return_rip)
            }
        }
    }

    fn load_gate_code(
        &mut self,
        gate: X86LegacyCallGate,
        is_call: bool,
    ) -> Result<LoadedCode, TransferFault> {
        let (raw, address) = self.read_selected_descriptor(gate.selector)?;
        let target = decode_x86_legacy_call_gate_target(
            gate.selector,
            self.code_descriptor_image(raw),
            gate.offset,
            self.cpl(),
            is_call,
        )?;
        Ok(loaded_code(target, address, raw))
    }

    fn call_through_gate(&mut self, gate: X86LegacyCallGate, return_address: [u64; 2]) -> Transfer {
        let code = self.load_gate_code(gate, true)?;
        let width = gate.width.bytes() as u8;
        let level = (code.segment.selector & 3) as u8;
        if level == self.cpl() {
            let mut frame = Frame::new(Stack::current(self), width);
            if !frame.push(&return_address) {
                return Err(TransferFault::stack(0));
            }
            check_offset(&code)?;
            return self.commit_far_call_frame(code, frame, None);
        }

        let LoadedStack { stack, mark } = self.load_inner_stack(level, 0)?;
        let no_room = TransferFault::stack(u32::from(stack.segment.selector & 0xFFFC));
        let mut frame = Frame::new(stack, width);
        let old_stack = [
            u64::from(self.sregs.ss.selector),
            self.regs.rsp & u64::from(u32::MAX),
        ];
        let mut parameters = Vec::with_capacity(usize::from(gate.parameters));
        let mut caller_stack = Stack::current(self);
        for _ in 0..gate.parameters {
            parameters.push(self.pop_element(&mut caller_stack, width)?);
        }
        parameters.reverse();
        if !(frame.push(&old_stack) && frame.push(&parameters) && frame.push(&return_address)) {
            return Err(no_room);
        }
        check_offset(&code)?;
        self.commit_far_call_frame(code, frame, Some(mark))
    }

    fn commit_far_jump(&mut self, code: LoadedCode) -> Transfer {
        self.preflight_descriptor_mark(code.mark)?;
        self.set_descriptor_mark(code.mark)?;
        self.sregs.cs = code.segment;
        self.regs.rip = code.offset;
        Ok(())
    }

    /// Write the return frame and continue at `code`. A new stack has a mark for
    /// its descriptor.
    fn commit_far_call_frame(
        &mut self,
        code: LoadedCode,
        frame: Frame,
        stack_mark: Option<DescriptorMark>,
    ) -> Transfer {
        let level = (code.segment.selector & 3) as u8;
        self.preflight_descriptor_mark(code.mark)?;
        if let Some(mark) = stack_mark {
            self.preflight_descriptor_mark(mark)?;
        }
        self.check_call_frame_alignment(&frame, level)?;
        self.preflight_frame(&frame, level)?;

        self.set_descriptor_mark(code.mark)?;
        if let Some(mark) = stack_mark {
            self.set_descriptor_mark(mark)?;
        }
        self.write_frame(&frame, level)?;

        self.regs.rsp = frame.stack.rsp();
        if stack_mark.is_some() {
            self.sregs.ss = frame.stack.segment;
        }
        self.sregs.cs = code.segment;
        self.regs.rip = code.offset;
        Ok(())
    }

    /// Far RET that releases `pop_bytes` behind the return address.
    pub(in crate::execute::control) fn return_far_segmented(
        &mut self,
        width: OpWidth,
        pop_bytes: u16,
    ) -> Transfer {
        let size = width.bytes() as u8;
        let mut stack = Stack::current(self);
        let offset = self.pop_element(&mut stack, size)?;
        let selector = self.pop_element(&mut stack, size)? as u16;
        stack.skip(pop_bytes);
        if self.has_real_mode_segments() {
            self.enter_real_mode_code(selector, offset)?;
            self.regs.rsp = stack.rsp();
            return Ok(());
        }
        self.return_to_segment(selector, offset, width, stack, pop_bytes)
    }

    /// Continue at `selector`:`offset` from a return frame. `stack` is behind
    /// the frame and its parameters, where an outer level has its own stack
    /// pointer.
    fn return_to_segment(
        &mut self,
        selector: u16,
        offset: u64,
        width: OpWidth,
        mut stack: Stack,
        pop_bytes: u16,
    ) -> Transfer {
        let size = width.bytes() as u8;
        let cpl = self.cpl();
        let (raw, address) = self.read_selected_descriptor(selector)?;
        let image = self.code_descriptor_image(raw);
        let mut target = decode_x86_far_return_code(selector, image, offset, width, cpl, false)?;
        // Keep the bits that the current mode ignores.
        target.accessed_low = raw | ACCESSED;
        let level = (selector & 3) as u8;
        if level == cpl {
            validate_x86_far_call_target_offset(&target)?;
            return Ok(self.commit_far_return(address, raw, target, None, stack.rsp(), false)?);
        }

        let rsp = self.pop_element(&mut stack, size)?;
        let stack_selector = self.pop_element(&mut stack, size)? as u16;
        let outer = self.load_return_stack(stack_selector, level, target.segment.l, false)?;
        validate_x86_far_call_target_offset(&target)?;
        let rsp = outer_stack_pointer(rsp, &target, &outer.1, pop_bytes);
        Ok(self.commit_far_return(address, raw, target, Some(outer), rsp, false)?)
    }

    /// IRET outside 64-bit mode. `next_rip` is the offset behind it.
    pub(in crate::execute::control) fn return_interrupt_segmented(
        &mut self,
        width: OpWidth,
        next_rip: u64,
    ) -> Transfer {
        if self.in_virtual_8086_mode() {
            return self.return_interrupt_virtual_8086(width);
        }
        let is_protected = self.sregs.cr0 & 1 != 0;
        let is_ia32e = self.is_ia32e_mode();
        if is_protected && !is_ia32e && self.regs.rflags & flags::bits::NT != 0 {
            return self.return_from_nested_task(next_rip);
        }

        let size = width.bytes() as u8;
        let mut stack = Stack::current(self);
        let offset = self.pop_element(&mut stack, size)?;
        let selector = self.pop_element(&mut stack, size)? as u16;
        let image = self.pop_element(&mut stack, size)?;
        if !is_protected {
            self.enter_real_mode_code(selector, offset)?;
            self.regs.rsp = stack.rsp();
            self.regs.rflags = if width == OpWidth::W16 {
                (self.regs.rflags & !0xFFFF) | image | 2
            } else {
                (image & REAL_MODE_IRET_LOADED) | (self.regs.rflags & REAL_MODE_IRET_KEPT) | 2
            };
            self.clear_lazy_flags();
            return Ok(());
        }

        let cpl = self.cpl();
        if !is_ia32e && cpl == 0 && image & flags::bits::VM != 0 {
            return self.return_to_virtual_8086(stack, selector, offset, image);
        }
        self.return_to_segment(selector, offset, width, stack, 0)?;
        apply_iret_flags(self, size, image, cpl);
        Ok(())
    }
}

fn check_offset(code: &LoadedCode) -> Transfer {
    if code.offset > u64::from(code.segment.limit) {
        return Err(TransferFault::general_protection(0));
    }
    Ok(())
}
