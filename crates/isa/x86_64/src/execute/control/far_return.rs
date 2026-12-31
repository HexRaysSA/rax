//! Fault-precise IA-32e execution for far RET (`CA`/`CB`) and IRET (`CF`).

use crate::cpu::X86_64Vcpu;
use crate::execute::system::X86SystemDescriptorFault;
use crate::linear::is_canonical_range;
use crate::privilege;
use rax_core::error::Error;
use rax_core::width::OpWidth;
use rax_state::snapshot::Segment;
#[cfg(all(feature = "smir-jit", target_arch = "aarch64"))]
use rax_state::snapshot::SystemRegisters;

use super::{
    X86FarJumpTarget, X86FarReturnStack, decode_x86_far_return_code, decode_x86_far_return_stack,
    validate_x86_far_call_target_offset,
};

// A null SS has no backing descriptor to mark accessed.
type ReturnStack = (Option<(u64, u64)>, X86FarReturnStack);

/// Failure before the architectural CS:RIP:RSP[:SS] and data-segment commit.
/// Native-only preflight failures return to direct replay without exposing a
/// speculative descriptor write or privilege transition.
pub(crate) enum X86FarReturnLoadFault {
    Architectural(X86SystemDescriptorFault),
    StackSegment { error_code: u32 },
    Memory(Error),
    NativeDeopt,
}

#[inline]
fn stack_range_is_canonical(address: u64, size: u64) -> bool {
    size != 0 && is_canonical_range(address, size)
}

#[inline]
fn width_bytes(width: OpWidth) -> Option<u8> {
    match width {
        OpWidth::W16 => Some(2),
        OpWidth::W32 => Some(4),
        OpWidth::W64 => Some(8),
        OpWidth::W8 | OpWidth::W128 => None,
    }
}

#[inline]
pub(super) fn outer_stack_pointer(
    loaded: u64,
    target: &X86FarJumpTarget,
    stack: &X86FarReturnStack,
    pop_bytes: u16,
) -> u64 {
    if target.segment.l {
        loaded.wrapping_add(u64::from(pop_bytes))
    } else if stack.segment.db {
        u64::from((loaded as u32).wrapping_add(u32::from(pop_bytes)))
    } else {
        (loaded & !0xFFFF) | u64::from((loaded as u16).wrapping_add(pop_bytes))
    }
}

/// Whether the code at `new_cpl` must not find the contents of a data-segment
/// register.
#[inline]
fn is_invalid_at_outer_level(segment: &Segment, new_cpl: u8) -> bool {
    if segment.selector & 0xFFFC == 0 {
        return true;
    }
    let data = segment.type_ & 0x8 == 0;
    let nonconforming_code = segment.type_ & 0x8 != 0 && segment.type_ & 0x4 == 0;
    segment.s && (data || nonconforming_code) && segment.dpl < new_cpl
}

#[inline]
fn invalidate_outer_data_segment(segment: &mut Segment, new_cpl: u8) {
    if is_invalid_at_outer_level(segment, new_cpl) {
        segment.selector = 0;
        segment.unusable = true;
    }
}

/// Whether a return to the outer level `new_cpl` leaves the data-segment registers
/// as they are.
#[cfg(all(feature = "smir-jit", target_arch = "aarch64"))]
pub(crate) fn outer_return_keeps_data_segments(sregs: &SystemRegisters, new_cpl: u8) -> bool {
    [&sregs.es, &sregs.ds, &sregs.fs, &sregs.gs]
        .into_iter()
        .all(|segment| {
            !is_invalid_at_outer_level(segment, new_cpl)
                || (segment.selector == 0 && segment.unusable)
        })
}

impl X86_64Vcpu {
    fn read_far_return_stack_slot(
        &mut self,
        address: u64,
        width: u8,
        native_preflight: bool,
    ) -> Result<u64, X86FarReturnLoadFault> {
        if !stack_range_is_canonical(address, u64::from(width)) {
            return Err(X86FarReturnLoadFault::StackSegment { error_code: 0 });
        }
        if native_preflight && !self.far_jump_plain_read(address, usize::from(width), false) {
            return Err(X86FarReturnLoadFault::NativeDeopt);
        }
        self.read_mem(address, width)
            .map_err(X86FarReturnLoadFault::Memory)
    }

    fn read_far_return_descriptor(
        &mut self,
        selector: u16,
        native_preflight: bool,
    ) -> Result<(u64, u64), X86FarReturnLoadFault> {
        let address = self
            .far_jump_descriptor_address(selector, 8)
            .map_err(X86FarReturnLoadFault::Architectural)?;
        if native_preflight && !self.far_jump_plain_read(address, 8, true) {
            return Err(X86FarReturnLoadFault::NativeDeopt);
        }
        let raw = self
            .read_far_jump_descriptor_qword(address)
            .map_err(X86FarReturnLoadFault::Memory)?;
        Ok((raw, address))
    }

    pub(super) fn load_return_stack(
        &mut self,
        return_ss: u16,
        target_cpl: u8,
        target_cs_l: bool,
        native_preflight: bool,
    ) -> Result<ReturnStack, X86FarReturnLoadFault> {
        let descriptor = if return_ss & 0xFFFC == 0 {
            None
        } else {
            let (raw, address) = self.read_far_return_descriptor(return_ss, native_preflight)?;
            Some((address, raw))
        };
        let stack = decode_x86_far_return_stack(
            return_ss,
            descriptor.map(|(_, raw)| raw),
            target_cpl,
            target_cs_l,
        )
        .map_err(|fault| match fault {
            X86SystemDescriptorFault::SegmentNotPresent { error_code } => {
                X86FarReturnLoadFault::StackSegment { error_code }
            }
            other => X86FarReturnLoadFault::Architectural(other),
        })?;
        Ok((descriptor, stack))
    }

    fn preflight_far_return_descriptor_write(
        &mut self,
        address: u64,
        native_preflight: bool,
    ) -> Result<(), X86FarReturnLoadFault> {
        let supervisor = privilege::supervisor(&self.sregs);
        self.mmu
            .preflight_write_range(address, 8, &supervisor)
            .map_err(X86FarReturnLoadFault::Memory)?;
        if native_preflight && !self.far_transfer_may_store(address, 8, 0) {
            return Err(X86FarReturnLoadFault::NativeDeopt);
        }
        Ok(())
    }

    pub(super) fn commit_far_return(
        &mut self,
        code_address: u64,
        code_raw: u64,
        target: X86FarJumpTarget,
        new_stack: Option<ReturnStack>,
        final_rsp: u64,
        native_preflight: bool,
    ) -> Result<(), X86FarReturnLoadFault> {
        let code_write = code_raw != target.accessed_low;
        let stack_write = new_stack
            .as_ref()
            .and_then(|(descriptor, stack)| {
                descriptor
                    .as_ref()
                    .map(|(address, raw)| (*address, *raw, stack))
            })
            .and_then(|(address, raw, stack)| {
                stack
                    .accessed_low
                    .filter(|accessed| raw != *accessed)
                    .map(|accessed| (address, raw, accessed))
            });

        if code_write {
            self.preflight_far_return_descriptor_write(code_address, native_preflight)?;
        }
        if let Some((address, _, _)) = stack_write {
            self.preflight_far_return_descriptor_write(address, native_preflight)?;
        }

        #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
        if native_preflight && self.jit_mem_log_active() && (code_write || stack_write.is_some()) {
            // Verification undoes stores before restoring the caller's CPL.
            // Descriptor-table writes are supervisor accesses and therefore
            // are reversible only when execution remains at CPL0.
            let new_cpl = target.segment.selector & 3;
            if self.sregs.cs.selector & 3 != 0 || new_cpl != 0 {
                return Err(X86FarReturnLoadFault::NativeDeopt);
            }
        }

        if code_write {
            #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
            self.push_jit_mem_log((code_address, 8, code_raw));
            self.write_far_jump_descriptor_qword(code_address, target.accessed_low)
                .map_err(X86FarReturnLoadFault::Memory)?;
        }
        if let Some((address, raw, accessed)) = stack_write {
            #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
            self.push_jit_mem_log((address, 8, raw));
            self.write_far_jump_descriptor_qword(address, accessed)
                .map_err(X86FarReturnLoadFault::Memory)?;
        }

        let new_cpl = (target.segment.selector & 3) as u8;
        let outer = new_cpl > self.cpl();
        if let Some((_, stack)) = new_stack {
            self.sregs.ss = stack.segment;
        }
        self.regs.rsp = final_rsp;
        self.sregs.cs = target.segment;
        self.regs.rip = target.offset;
        if outer {
            invalidate_outer_data_segment(&mut self.sregs.es, new_cpl);
            invalidate_outer_data_segment(&mut self.sregs.ds, new_cpl);
            invalidate_outer_data_segment(&mut self.sregs.fs, new_cpl);
            invalidate_outer_data_segment(&mut self.sregs.gs, new_cpl);
        }
        Ok(())
    }

    /// An IA-32e handler always has five return slots, even at the same
    /// privilege level. Read them without advancing RSP. In particular, the
    /// saved CS descriptor selects the caller's L/D bits after IRETQ.
    pub(super) fn return_interrupt_long_mode(
        &mut self,
        offset_width: OpWidth,
    ) -> Result<u64, X86FarReturnLoadFault> {
        let width = width_bytes(offset_width).ok_or(X86FarReturnLoadFault::NativeDeopt)?;
        let base = self.regs.rsp;
        if !stack_range_is_canonical(base, 5 * u64::from(width)) {
            return Err(X86FarReturnLoadFault::StackSegment { error_code: 0 });
        }
        // The stack can continue at address 0 behind the end of the address space.
        let mut slot = |i: u64| {
            let address = base.wrapping_add(i * u64::from(width));
            self.read_far_return_stack_slot(address, width, false)
        };
        let ip = slot(0)?;
        let cs = slot(1)? as u16;
        let flags = slot(2)?;
        let rsp = slot(3)?;
        let ss = slot(4)? as u16;

        let (raw, address) = self.read_far_return_descriptor(cs, false)?;
        let target = decode_x86_far_return_code(
            cs,
            raw,
            ip,
            offset_width,
            (self.sregs.cs.selector & 3) as u8,
            false,
        )
        .map_err(X86FarReturnLoadFault::Architectural)?;
        let stack = self.load_return_stack(ss, (cs & 3) as u8, target.segment.l, false)?;
        validate_x86_far_call_target_offset(&target)
            .map_err(X86FarReturnLoadFault::Architectural)?;
        self.commit_far_return(address, raw, target, Some(stack), rsp, false)?;
        Ok(flags)
    }

    /// Execute one protected IA-32e far RET issued from a 64-bit code segment.
    /// Every stack/descriptor read, outer-stack validation, accessed-bit write
    /// preflight, and target check precedes the single architectural commit.
    pub(crate) fn return_far_long_mode(
        &mut self,
        offset_width: OpWidth,
        pop_bytes: u16,
        native_preflight: bool,
    ) -> Result<(), X86FarReturnLoadFault> {
        if !self.sregs.cs.l
            || self.sregs.efer & (1 << 10) == 0
            || self.sregs.cr0 & 1 == 0
            || self.regs.rflags & crate::flags::bits::VM != 0
        {
            return Err(X86FarReturnLoadFault::NativeDeopt);
        }
        let width = width_bytes(offset_width).ok_or(X86FarReturnLoadFault::NativeDeopt)?;
        let initial_rsp = self.regs.rsp;
        let return_offset =
            self.read_far_return_stack_slot(initial_rsp, width, native_preflight)?;
        let selector_address = initial_rsp.wrapping_add(u64::from(width));
        let return_selector =
            self.read_far_return_stack_slot(selector_address, width, native_preflight)? as u16;

        let (code_raw, code_address) =
            self.read_far_return_descriptor(return_selector, native_preflight)?;
        let cpl = (self.sregs.cs.selector & 3) as u8;
        let target = decode_x86_far_return_code(
            return_selector,
            code_raw,
            return_offset,
            offset_width,
            cpl,
            false,
        )
        .map_err(X86FarReturnLoadFault::Architectural)?;
        let target_cpl = (target.segment.selector & 3) as u8;

        if target_cpl == cpl {
            validate_x86_far_call_target_offset(&target)
                .map_err(X86FarReturnLoadFault::Architectural)?;
            let final_rsp = initial_rsp
                .wrapping_add(u64::from(width) * 2)
                .wrapping_add(u64::from(pop_bytes));
            return self.commit_far_return(
                code_address,
                code_raw,
                target,
                None,
                final_rsp,
                native_preflight,
            );
        }

        let frame_size = u64::from(width) * 4 + u64::from(pop_bytes);
        if !stack_range_is_canonical(initial_rsp, frame_size) {
            return Err(X86FarReturnLoadFault::StackSegment { error_code: 0 });
        }
        let outer_rsp_address = initial_rsp
            .wrapping_add(u64::from(width) * 2)
            .wrapping_add(u64::from(pop_bytes));
        let loaded_rsp =
            self.read_far_return_stack_slot(outer_rsp_address, width, native_preflight)?;
        let outer_ss_address = outer_rsp_address.wrapping_add(u64::from(width));
        let return_ss =
            self.read_far_return_stack_slot(outer_ss_address, width, native_preflight)? as u16;

        let new_stack =
            self.load_return_stack(return_ss, target_cpl, target.segment.l, native_preflight)?;
        validate_x86_far_call_target_offset(&target)
            .map_err(X86FarReturnLoadFault::Architectural)?;
        let final_rsp = outer_stack_pointer(loaded_rsp, &target, &new_stack.1, pop_bytes);
        self.commit_far_return(
            code_address,
            code_raw,
            target,
            Some(new_stack),
            final_rsp,
            native_preflight,
        )
    }
}
