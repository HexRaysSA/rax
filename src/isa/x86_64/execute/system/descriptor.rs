//! Descriptor table instructions: LAR, LSL, Group 6.

use crate::error::{Error, Result};
use crate::vm::vcpu::{Segment, VcpuExit};

use super::control_regs::{current_cpl, is_cpl0, raise_gp0, umip_blocks_user_instruction};
use super::msr::is_canonical_48;
use crate::isa::x86_64::cpu::{InsnContext, X86_64Vcpu};
use crate::isa::x86_64::flags;
use rax_model_x86_64::system::descriptor::selector_error_code;

pub(crate) use rax_model_x86_64::system::descriptor::{
    X86SegmentLoadDescriptor, X86SegmentLoadTarget, X86SelectorQueryAccess,
    X86SelectorVerifyAccess, X86SystemDescriptorFault, X86TssDescriptor, decode_x86_ldt_descriptor,
    decode_x86_segment_load_descriptor, decode_x86_tss_descriptor, x86_real_mode_segment,
    x86_selector_query, x86_selector_query_needs_high, x86_selector_verifies,
};

/// LLDT/LTR failure before any visible or hidden selector state commits.
/// Native lowering treats every variant as a precise deoptimization; direct
/// execution delivers the encoded architectural exception or propagates the
/// original memory fault.
#[derive(Debug)]
pub(in crate::isa::x86_64) enum X86SystemSelectorLoadFault {
    Architectural(X86SystemDescriptorFault),
    Memory(Error),
}

/// Direct/JIT failures before an ordinary segment-selector commit. Native-only
/// preflight failures are replayed by the direct engine so MMIO, translation,
/// and architectural faults are observed exactly once at the guest frontier.
#[derive(Debug)]
pub(in crate::isa::x86_64) enum X86SegmentSelectorLoadFault {
    Architectural(X86SystemDescriptorFault),
    StackSegment { error_code: u32 },
    Memory(Error),
    NativeDeopt,
}

/// Direct/JIT failures while LAR/LSL read a selector descriptor. Null,
/// out-of-bounds, invalid-type, and invisible selectors are represented by a
/// successful `None`, because the architecture reports those cases with ZF=0.
#[derive(Debug)]
pub(in crate::isa::x86_64) enum X86SelectorQueryFault {
    Memory(Error),
    NativeDeopt,
}

impl X86_64Vcpu {
    /// Commit the non-faulting portion of LTR after descriptor validation and
    /// any native-helper MMIO/permission preflight. The GDT update precedes TR
    /// exposure and supplies verifier undo data when native differential mode
    /// is active.
    pub(in crate::isa::x86_64) fn commit_tr_descriptor(
        &mut self,
        address: u64,
        old_low: u64,
        descriptor: X86TssDescriptor,
    ) -> Result<()> {
        #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
        self.push_jit_mem_log((address, 8, old_low));
        self.write_mem(address, descriptor.busy_low, 8)?;
        self.sregs.tr = descriptor.segment;
        Ok(())
    }

    /// Validate and load the complete visible/hidden LDTR state. All descriptor
    /// bytes are read before commit. A null selector loads an unusable LDTR
    /// without consulting descriptor memory.
    pub(in crate::isa::x86_64) fn load_ldtr_selector(
        &mut self,
        selector: u16,
    ) -> std::result::Result<(), X86SystemSelectorLoadFault> {
        if selector & 0xFFFC == 0 {
            self.sregs.ldt = Segment {
                selector,
                unusable: true,
                ..Segment::default()
            };
            return Ok(());
        }

        let error_code = selector_error_code(selector);
        if selector & 0x4 != 0 {
            return Err(X86SystemSelectorLoadFault::Architectural(
                X86SystemDescriptorFault::GeneralProtection { error_code },
            ));
        }

        let offset = u64::from(selector >> 3) * 8;
        let descriptor_size = if self.sregs.cs.l { 16_u64 } else { 8 };
        if offset + descriptor_size - 1 > u64::from(self.sregs.gdt.limit) {
            return Err(X86SystemSelectorLoadFault::Architectural(
                X86SystemDescriptorFault::GeneralProtection { error_code },
            ));
        }

        let address = self.sregs.gdt.base.wrapping_add(offset);
        let low = self
            .read_mem(address, 8)
            .map_err(X86SystemSelectorLoadFault::Memory)?;
        let high = if self.sregs.cs.l {
            Some(
                self.read_mem(address.wrapping_add(8), 8)
                    .map_err(X86SystemSelectorLoadFault::Memory)?,
            )
        } else {
            None
        };
        let segment = decode_x86_ldt_descriptor(selector, low, high, self.sregs.cs.l)
            .map_err(X86SystemSelectorLoadFault::Architectural)?;
        self.sregs.ldt = segment;
        Ok(())
    }

    /// Validate an available TSS descriptor, mark it busy in the GDT, then
    /// load the complete visible/hidden task-register state. Descriptor reads
    /// and the busy write all precede TR commit, so any fault is noncommitting.
    pub(in crate::isa::x86_64) fn load_tr_selector(
        &mut self,
        selector: u16,
    ) -> std::result::Result<(), X86SystemSelectorLoadFault> {
        let error_code = selector_error_code(selector);
        if selector & 0xFFFC == 0 {
            return Err(X86SystemSelectorLoadFault::Architectural(
                X86SystemDescriptorFault::GeneralProtection { error_code: 0 },
            ));
        }
        if selector & 0x4 != 0 {
            return Err(X86SystemSelectorLoadFault::Architectural(
                X86SystemDescriptorFault::GeneralProtection { error_code },
            ));
        }

        let offset = u64::from(selector >> 3) * 8;
        let long_mode = self.sregs.cs.l;
        let descriptor_size = if long_mode { 16_u64 } else { 8 };
        if offset + descriptor_size - 1 > u64::from(self.sregs.gdt.limit) {
            return Err(X86SystemSelectorLoadFault::Architectural(
                X86SystemDescriptorFault::GeneralProtection { error_code },
            ));
        }

        let address = self.sregs.gdt.base.wrapping_add(offset);
        let low = self
            .read_mem(address, 8)
            .map_err(X86SystemSelectorLoadFault::Memory)?;
        let high = if long_mode {
            Some(
                self.read_mem(address.wrapping_add(8), 8)
                    .map_err(X86SystemSelectorLoadFault::Memory)?,
            )
        } else {
            None
        };
        let descriptor = decode_x86_tss_descriptor(
            selector,
            low,
            high,
            long_mode,
            self.sregs.efer & (1 << 10) != 0,
        )
        .map_err(X86SystemSelectorLoadFault::Architectural)?;

        self.commit_tr_descriptor(address, low, descriptor)
            .map_err(X86SystemSelectorLoadFault::Memory)?;
        Ok(())
    }

    fn commit_segment_selector(&mut self, target: X86SegmentLoadTarget, segment: Segment) {
        match target {
            X86SegmentLoadTarget::Es => self.sregs.es = segment,
            X86SegmentLoadTarget::Ss => {
                self.sregs.ss = segment;
                // MOV SS and POP SS inhibit maskable interrupts and selected
                // debug traps through the boundary following the next
                // instruction.
                self.interrupt_inhibit = true;
            }
            X86SegmentLoadTarget::Ds => self.sregs.ds = segment,
            X86SegmentLoadTarget::Fs => self.sregs.fs = segment,
            X86SegmentLoadTarget::Gs => self.sregs.gs = segment,
        }
    }

    /// Validate and load ES/SS/DS/FS/GS for `MOV Sreg,r/m`, `POP Sreg`, or a
    /// far-pointer segment load (`LES/LDS/LSS/LFS/LGS`).
    /// Descriptor reads and the implicit accessed-bit store precede
    /// selector/cache exposure. `native_preflight` excludes accesses that
    /// cannot be speculated exactly once before direct replay.
    pub(in crate::isa::x86_64) fn load_segment_selector(
        &mut self,
        target: X86SegmentLoadTarget,
        selector: u16,
        native_preflight: bool,
    ) -> std::result::Result<(), X86SegmentSelectorLoadFault> {
        let virtual_8086 = self.regs.rflags & flags::bits::VM != 0;
        if self.sregs.cr0 & 1 == 0 || virtual_8086 {
            self.commit_segment_selector(target, x86_real_mode_segment(selector, virtual_8086));
            return Ok(());
        }

        let cpl = current_cpl(self);
        if selector & 0xFFFC == 0 {
            if target == X86SegmentLoadTarget::Ss
                && (!self.sregs.cs.l || cpl == 3 || (selector & 3) as u8 != cpl)
            {
                return Err(X86SegmentSelectorLoadFault::Architectural(
                    X86SystemDescriptorFault::GeneralProtection { error_code: 0 },
                ));
            }
            self.commit_segment_selector(
                target,
                Segment {
                    selector,
                    dpl: cpl,
                    unusable: true,
                    ..Segment::default()
                },
            );
            return Ok(());
        }

        let descriptor_address = self
            .far_jump_descriptor_address(selector, 8)
            .map_err(X86SegmentSelectorLoadFault::Architectural)?;
        if native_preflight && !self.far_jump_plain_read(descriptor_address, 8, true) {
            return Err(X86SegmentSelectorLoadFault::NativeDeopt);
        }
        let low = self
            .read_far_jump_descriptor_qword(descriptor_address)
            .map_err(X86SegmentSelectorLoadFault::Memory)?;
        let descriptor = match decode_x86_segment_load_descriptor(target, selector, low, cpl) {
            Ok(descriptor) => descriptor,
            Err(X86SystemDescriptorFault::SegmentNotPresent { error_code })
                if target == X86SegmentLoadTarget::Ss =>
            {
                return Err(X86SegmentSelectorLoadFault::StackSegment { error_code });
            }
            Err(fault) => return Err(X86SegmentSelectorLoadFault::Architectural(fault)),
        };

        if low != descriptor.accessed_low {
            if native_preflight {
                let Some(last) = descriptor_address.checked_add(7) else {
                    return Err(X86SegmentSelectorLoadFault::NativeDeopt);
                };
                if self.mmu.is_code_page(descriptor_address)
                    || self.mmu.is_code_page(last)
                    || !self.far_jump_plain_write(descriptor_address, 8, true)
                {
                    return Err(X86SegmentSelectorLoadFault::NativeDeopt);
                }
            }
            // Verification restores logged stores through the guest access
            // path. A user-mode supervisor descriptor cannot be undone there;
            // replay directly and perform the transition exactly once.
            #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
            if native_preflight && self.jit_mem_log_active() && cpl != 0 {
                return Err(X86SegmentSelectorLoadFault::NativeDeopt);
            }
            #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
            self.push_jit_mem_log((descriptor_address, 8, low));
            self.write_far_jump_descriptor_qword(descriptor_address, descriptor.accessed_low)
                .map_err(X86SegmentSelectorLoadFault::Memory)?;
        }

        self.commit_segment_selector(target, descriptor.segment);
        Ok(())
    }
}

impl X86_64Vcpu {
    /// Read and evaluate one LAR/LSL descriptor without turning selector-
    /// derived failures into exceptions. Native preflight admits only plain
    /// RAM reads so direct replay can reproduce MMIO and translation effects
    /// exactly once at the original guest frontier.
    pub(in crate::isa::x86_64) fn query_selector_descriptor(
        &mut self,
        selector: u16,
        access: X86SelectorQueryAccess,
        native_preflight: bool,
    ) -> std::result::Result<Option<u64>, X86SelectorQueryFault> {
        if selector & 0xFFFC == 0 {
            return Ok(None);
        }

        let ti = selector & 0x4 != 0;
        if ti && (self.sregs.ldt.selector & 0xFFFC == 0 || self.sregs.ldt.unusable) {
            return Ok(None);
        }
        let (table_base, table_limit) = if ti {
            (self.sregs.ldt.base, u64::from(self.sregs.ldt.limit))
        } else {
            (self.sregs.gdt.base, u64::from(self.sregs.gdt.limit))
        };
        let offset = u64::from(selector >> 3) * 8;
        if offset.checked_add(7).is_none_or(|last| last > table_limit) {
            return Ok(None);
        }
        let Some(address) = table_base.checked_add(offset) else {
            return Ok(None);
        };
        let Some(last) = address.checked_add(7) else {
            return Ok(None);
        };
        let ia32e_active = self.sregs.efer & (1 << 10) != 0;
        if ia32e_active && (!is_canonical_48(address) || !is_canonical_48(last)) {
            return Ok(None);
        }
        if native_preflight && !self.far_jump_plain_read(address, 8, true) {
            return Err(X86SelectorQueryFault::NativeDeopt);
        }
        let raw = self
            .read_far_jump_descriptor_qword(address)
            .map_err(X86SelectorQueryFault::Memory)?;

        let high = if x86_selector_query_needs_high(raw, ia32e_active, access) {
            if offset
                .checked_add(15)
                .is_none_or(|last_offset| last_offset > table_limit)
            {
                return Ok(None);
            }
            let Some(high_address) = address.checked_add(8) else {
                return Ok(None);
            };
            let Some(high_last) = high_address.checked_add(7) else {
                return Ok(None);
            };
            if !is_canonical_48(high_address) || !is_canonical_48(high_last) {
                return Ok(None);
            }
            if native_preflight && !self.far_jump_plain_read(high_address, 8, true) {
                return Err(X86SelectorQueryFault::NativeDeopt);
            }
            Some(
                self.read_far_jump_descriptor_qword(high_address)
                    .map_err(X86SelectorQueryFault::Memory)?,
            )
        } else {
            None
        };

        Ok(x86_selector_query(
            selector,
            raw,
            high,
            current_cpl(self),
            ia32e_active,
            access,
        ))
    }
}

fn descriptor_for_verification(vcpu: &mut X86_64Vcpu, selector: u16) -> Result<Option<u64>> {
    if selector & 0xFFFC == 0 {
        return Ok(None);
    }

    let ti = selector & 0x4 != 0;
    if ti && (vcpu.sregs.ldt.selector & 0xFFFC == 0 || vcpu.sregs.ldt.unusable) {
        return Ok(None);
    }
    let (table_base, table_limit) = if ti {
        (vcpu.sregs.ldt.base, u64::from(vcpu.sregs.ldt.limit))
    } else {
        (vcpu.sregs.gdt.base, u64::from(vcpu.sregs.gdt.limit))
    };
    let offset = u64::from(selector >> 3) * 8;
    if offset.checked_add(7).is_none_or(|last| last > table_limit) {
        return Ok(None);
    }
    let Some(address) = table_base.checked_add(offset) else {
        return Ok(None);
    };
    let raw = vcpu.mmu.read_u64_supervisor(address, &vcpu.sregs)?;
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    vcpu.push_jit_mem_trace((0, address, 8, raw));
    Ok(Some(raw))
}

fn set_zf(vcpu: &mut X86_64Vcpu, set: bool) {
    vcpu.materialize_flags();
    if set {
        vcpu.regs.rflags |= flags::bits::ZF;
    } else {
        vcpu.regs.rflags &= !flags::bits::ZF;
    }
}

fn read_fixed_selector_source(
    vcpu: &mut X86_64Vcpu,
    ctx: &mut InsnContext,
    modrm_start: usize,
    modrm: u8,
    rm: u8,
) -> Result<Option<u16>> {
    if modrm >> 6 == 3 {
        return Ok(Some(vcpu.get_reg(rm, 2) as u16));
    }
    let (addr, extra, stack_segment) =
        vcpu.decode_modrm_addr_with_stack_segment(ctx, modrm_start)?;
    ctx.cursor = modrm_start + 1 + extra;
    let canonical = addr.checked_add(1).is_some_and(|last| {
        vcpu.sregs.efer & (1 << 10) == 0 || is_canonical_48(addr) && is_canonical_48(last)
    });
    if !canonical {
        vcpu.inject_exception(if stack_segment { 12 } else { 13 }, Some(0))?;
        return Ok(None);
    }
    Ok(Some(vcpu.read_mem(addr, 2)? as u16))
}

/// Group 6 - SLDT, STR, LLDT, LTR, VERR, VERW (0x0F 0x00)
pub fn group6(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    // Every Group-6 instruction is recognized only in protected mode and is
    // invalid in virtual-8086 mode. Reject before decoding or touching an
    // operand so #UD has priority over UMIP, privilege, and memory faults.
    if vcpu.sregs.cr0 & 1 == 0 || vcpu.regs.rflags & flags::bits::VM != 0 {
        return vcpu.inject_undefined_instruction();
    }

    let modrm_start = ctx.cursor;
    let modrm = ctx.consume_u8()?;
    let reg_op = (modrm >> 3) & 0x07;
    let rm = (modrm & 0x07) | ctx.any_rex_b();
    let is_memory = modrm >> 6 != 3;

    match reg_op {
        // SLDT - Store Local Descriptor Table (0x0F 0x00 /0)
        0 => {
            if umip_blocks_user_instruction(vcpu) {
                return raise_gp0(vcpu);
            }
            let selector = vcpu.sregs.ldt.selector;
            if is_memory {
                let (addr, extra) = vcpu.decode_modrm_addr(ctx, modrm_start)?;
                ctx.cursor = modrm_start + 1 + extra;
                vcpu.mmu.write_u16(addr, selector, &vcpu.sregs)?;
            } else {
                // Writing to register - zero-extends for 32/64-bit registers
                vcpu.set_reg(rm, selector as u64, ctx.op_size);
            }
        }
        // STR - Store Task Register (0x0F 0x00 /1)
        1 => {
            if umip_blocks_user_instruction(vcpu) {
                return raise_gp0(vcpu);
            }
            let selector = vcpu.sregs.tr.selector;
            if is_memory {
                let (addr, extra) = vcpu.decode_modrm_addr(ctx, modrm_start)?;
                ctx.cursor = modrm_start + 1 + extra;
                vcpu.mmu.write_u16(addr, selector, &vcpu.sregs)?;
            } else {
                vcpu.set_reg(rm, selector as u64, ctx.op_size);
            }
        }
        // LLDT - Load Local Descriptor Table (0x0F 0x00 /2)
        2 => {
            // Privileged: loading the LDTR requires CPL 0.
            if !is_cpl0(vcpu) {
                return raise_gp0(vcpu);
            }
            let Some(selector) = read_fixed_selector_source(vcpu, ctx, modrm_start, modrm, rm)?
            else {
                return Ok(None);
            };
            match vcpu.load_ldtr_selector(selector) {
                Ok(()) => {}
                Err(X86SystemSelectorLoadFault::Architectural(
                    X86SystemDescriptorFault::GeneralProtection { error_code },
                )) => {
                    vcpu.inject_exception(13, Some(u64::from(error_code)))?;
                    return Ok(None);
                }
                Err(X86SystemSelectorLoadFault::Architectural(
                    X86SystemDescriptorFault::SegmentNotPresent { error_code },
                )) => {
                    vcpu.inject_exception(11, Some(u64::from(error_code)))?;
                    return Ok(None);
                }
                Err(X86SystemSelectorLoadFault::Memory(error)) => return Err(error),
            }
        }
        // LTR - Load Task Register (0x0F 0x00 /3)
        3 => {
            // Privileged: loading the task register requires CPL 0.
            if !is_cpl0(vcpu) {
                return raise_gp0(vcpu);
            }
            let Some(selector) = read_fixed_selector_source(vcpu, ctx, modrm_start, modrm, rm)?
            else {
                return Ok(None);
            };
            match vcpu.load_tr_selector(selector) {
                Ok(()) => {}
                Err(X86SystemSelectorLoadFault::Architectural(
                    X86SystemDescriptorFault::GeneralProtection { error_code },
                )) => {
                    vcpu.inject_exception(13, Some(u64::from(error_code)))?;
                    return Ok(None);
                }
                Err(X86SystemSelectorLoadFault::Architectural(
                    X86SystemDescriptorFault::SegmentNotPresent { error_code },
                )) => {
                    vcpu.inject_exception(11, Some(u64::from(error_code)))?;
                    return Ok(None);
                }
                Err(X86SystemSelectorLoadFault::Memory(error)) => return Err(error),
            }
        }
        // VERR - Verify Read (0x0F 0x00 /4)
        4 => {
            let Some(selector) = read_fixed_selector_source(vcpu, ctx, modrm_start, modrm, rm)?
            else {
                return Ok(None);
            };
            let cpl = current_cpl(vcpu);
            let readable = descriptor_for_verification(vcpu, selector)?
                .map(|desc| {
                    x86_selector_verifies(selector, desc, cpl, X86SelectorVerifyAccess::Read)
                })
                .unwrap_or(false);
            set_zf(vcpu, readable);
        }
        // VERW - Verify Write (0x0F 0x00 /5)
        5 => {
            let Some(selector) = read_fixed_selector_source(vcpu, ctx, modrm_start, modrm, rm)?
            else {
                return Ok(None);
            };
            let cpl = current_cpl(vcpu);
            let writable = descriptor_for_verification(vcpu, selector)?
                .map(|desc| {
                    x86_selector_verifies(selector, desc, cpl, X86SelectorVerifyAccess::Write)
                })
                .unwrap_or(false);
            set_zf(vcpu, writable);
        }
        _ => {
            return vcpu.inject_undefined_instruction();
        }
    }
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}

fn lar_lsl(
    vcpu: &mut X86_64Vcpu,
    ctx: &mut InsnContext,
    access: X86SelectorQueryAccess,
) -> Result<Option<VcpuExit>> {
    // Both instructions are recognized only in protected mode and are invalid
    // in virtual-8086 mode. Reject before decoding or touching the source.
    if vcpu.sregs.cr0 & 1 == 0 || vcpu.regs.rflags & flags::bits::VM != 0 {
        return vcpu.inject_undefined_instruction();
    }

    let modrm_start = ctx.cursor;
    let modrm = ctx.consume_u8()?;
    let reg = ((modrm >> 3) & 0x07) | ctx.any_rex_r();
    let rm = (modrm & 0x07) | ctx.any_rex_b();
    let Some(selector) = read_fixed_selector_source(vcpu, ctx, modrm_start, modrm, rm)? else {
        return Ok(None);
    };

    let value = match vcpu.query_selector_descriptor(selector, access, false) {
        Ok(value) => value,
        Err(X86SelectorQueryFault::Memory(error)) => return Err(error),
        Err(X86SelectorQueryFault::NativeDeopt) => {
            unreachable!("direct LAR/LSL descriptor query cannot request native replay")
        }
    };
    if let Some(value) = value {
        vcpu.set_reg(reg, value, ctx.op_size);
    }
    set_zf(vcpu, value.is_some());

    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}

/// LAR - Load Access Rights (0x0F 0x02)
pub fn lar(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    lar_lsl(vcpu, ctx, X86SelectorQueryAccess::AccessRights)
}

/// LSL - Load Segment Limit (0x0F 0x03)
pub fn lsl(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    lar_lsl(vcpu, ctx, X86SelectorQueryAccess::Limit)
}
