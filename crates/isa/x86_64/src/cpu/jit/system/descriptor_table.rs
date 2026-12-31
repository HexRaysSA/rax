//! Native helpers for descriptor-table registers and segment selectors.

use crate::cpu::X86_64Vcpu;
use crate::execute::system::{
    X86SegmentLoadTarget, X86SelectorQueryAccess, X86SelectorVerifyAccess,
    decode_x86_ldt_descriptor, decode_x86_tss_descriptor, is_canonical_48, x86_selector_verifies,
};
use rax_smir::abi::x86_64::{
    X86_SELECTOR_QUERY_HELPER_APX, X86_SELECTOR_QUERY_HELPER_DST_MASK,
    X86_SELECTOR_QUERY_HELPER_DST_SHIFT, X86_SELECTOR_QUERY_HELPER_LIMIT,
    X86_SELECTOR_QUERY_HELPER_MEMORY, X86_SELECTOR_QUERY_HELPER_OPTION_MASK,
    X86_SELECTOR_QUERY_HELPER_TAG, X86_SELECTOR_QUERY_HELPER_WIDTH_MASK,
    X86_SELECTOR_QUERY_HELPER_WIDTH_SHIFT, X86_SELECTOR_VERIFY_HELPER_APX,
    X86_SELECTOR_VERIFY_HELPER_MEMORY, X86_SELECTOR_VERIFY_HELPER_OPTION_MASK,
    X86_SELECTOR_VERIFY_HELPER_TAG, X86_SELECTOR_VERIFY_HELPER_WRITE,
};
use rax_state::snapshot::Segment;

/// JIT SGDT/SIDT helper. The complete payload, 10 bytes in 64-bit mode and 6
/// bytes otherwise, is submitted to the MMU in one transaction. Verify-mode
/// undo records retain the existing scalar log ABI as an adjacent 2-byte limit
/// and 8-byte or 4-byte base pair.
pub(in crate::cpu::jit) unsafe extern "C" fn rax_jit_descriptor_table_store(
    state: *mut rax_smir::abi::x86_64::GuestRegs,
    addr: u64,
    table: u32,
) -> u64 {
    let Some(state) = (unsafe { state.as_mut() }) else {
        return 0;
    };
    let Some(vcpu) = (unsafe { (state.ctx as *mut X86_64Vcpu).as_mut() }) else {
        return 0;
    };
    vcpu.sync_paging_controls_from_values(state.ac_flag != 0, state.pkru);
    let base_size = if vcpu.sregs.cs.l { 8 } else { 4 };
    let Some(last) = addr.checked_add(1 + base_size) else {
        return 0;
    };
    if vcpu.mmu.store_hits_own_code(addr, last, &vcpu.sregs)
        || vcpu.mmu.is_watched(addr, 2 + base_size)
    {
        return 0;
    }
    let (limit, base) = match table {
        0 => (vcpu.sregs.gdt.limit, vcpu.sregs.gdt.base),
        1 => (vcpu.sregs.idt.limit, vcpu.sregs.idt.base),
        _ => return 0,
    };

    if vcpu.jit_mem_log.is_some() {
        match vcpu.read_bytes(addr, 2 + base_size as usize) {
            Ok(old) => {
                let mut old_base = [0; 8];
                old_base[..base_size as usize].copy_from_slice(&old[2..]);
                vcpu.push_jit_mem_log((
                    addr,
                    2,
                    u64::from(u16::from_le_bytes(old[..2].try_into().unwrap())),
                ));
                if vcpu.jit_mem_log.is_some() {
                    vcpu.push_jit_mem_log((
                        addr.wrapping_add(2),
                        base_size as u8,
                        u64::from_le_bytes(old_base),
                    ));
                }
            }
            Err(_) => vcpu.jit_mem_log = None,
        }
    }

    u64::from(vcpu.write_descriptor_table_mem(addr, limit, base).is_ok())
}

/// JIT LGDT/LIDT helper. The complete 10-byte long-mode pseudo-descriptor is
/// read before either GDTR/IDTR field is committed. Faults and malformed table
/// selectors leave both descriptor-table registers unchanged.
pub(in crate::cpu::jit) unsafe extern "C" fn rax_jit_descriptor_table_load(
    state: *mut rax_smir::abi::x86_64::GuestRegs,
    addr: u64,
    table: u32,
) -> u64 {
    let Some(state) = (unsafe { state.as_mut() }) else {
        return 0;
    };
    let Some(vcpu) = (unsafe { (state.ctx as *mut X86_64Vcpu).as_mut() }) else {
        return 0;
    };
    vcpu.sync_paging_controls_from_values(state.ac_flag != 0, state.pkru);
    if !vcpu.sregs.cs.l || addr.checked_add(9).is_none() || table > 1 {
        return 0;
    }
    let Ok((limit, base)) = vcpu.read_descriptor_table_mem(addr, 8) else {
        return 0;
    };
    match table {
        0 => {
            vcpu.sregs.gdt.limit = limit;
            vcpu.sregs.gdt.base = base;
        }
        1 => {
            vcpu.sregs.idt.limit = limit;
            vcpu.sregs.idt.base = base;
        }
        _ => unreachable!("descriptor-table selector validated above"),
    }
    1
}

/// Return one authoritative guest selector for native SLDT/STR, MOV r/m,Sreg,
/// or PUSH FS/GS lowering. Reading through the owning vCPU keeps a native
/// region coherent with prior interpreter callouts that changed selector state.
pub(in crate::cpu::jit) unsafe extern "C" fn rax_jit_system_selector(
    state: *mut rax_smir::abi::x86_64::GuestRegs,
    selector: u32,
) -> u64 {
    let Some(state) = (unsafe { state.as_mut() }) else {
        return 0;
    };
    let Some(vcpu) = (unsafe { (state.ctx as *mut X86_64Vcpu).as_ref() }) else {
        return 0;
    };
    match selector {
        0 => u64::from(vcpu.sregs.ldt.selector),
        1 => u64::from(vcpu.sregs.tr.selector),
        2 => u64::from(vcpu.sregs.es.selector),
        3 => u64::from(vcpu.sregs.cs.selector),
        4 => u64::from(vcpu.sregs.ss.selector),
        5 => u64::from(vcpu.sregs.ds.selector),
        6 => u64::from(vcpu.sregs.fs.selector),
        7 => u64::from(vcpu.sregs.gs.selector),
        _ => 0,
    }
}

/// JIT LLDT/LTR, `MOV Sreg,r/m`, `POP FS/GS`, `LSS/LFS/LGS`, VERR/VERW, and
/// LAR/LSL helper. Every guard and memory effect precedes architectural commit.
/// Selector loads return one on success. Verification/query operations return
/// one for ZF=0 or two for ZF=1. Zero requests precise direct replay. Selector
/// loads need `CS.L=1`; the other operations run in every protected-mode code
/// segment.
pub(in crate::cpu::jit) unsafe extern "C" fn rax_jit_system_selector_load(
    state: *mut rax_smir::abi::x86_64::GuestRegs,
    operand: u64,
    encoding: u32,
) -> u64 {
    let Some(state) = (unsafe { state.as_mut() }) else {
        return 0;
    };
    let Some(vcpu) = (unsafe { (state.ctx as *mut X86_64Vcpu).as_mut() }) else {
        return 0;
    };
    vcpu.sync_paging_controls_from_values(state.ac_flag != 0, state.pkru);
    let query = encoding & !X86_SELECTOR_QUERY_HELPER_OPTION_MASK == X86_SELECTOR_QUERY_HELPER_TAG;
    if query {
        let memory_source = encoding & X86_SELECTOR_QUERY_HELPER_MEMORY != 0;
        let requires_apx = encoding & X86_SELECTOR_QUERY_HELPER_APX != 0;
        let access = if encoding & X86_SELECTOR_QUERY_HELPER_LIMIT != 0 {
            X86SelectorQueryAccess::Limit
        } else {
            X86SelectorQueryAccess::AccessRights
        };
        let dst = ((encoding & X86_SELECTOR_QUERY_HELPER_DST_MASK)
            >> X86_SELECTOR_QUERY_HELPER_DST_SHIFT) as usize;
        let width_code = (encoding & X86_SELECTOR_QUERY_HELPER_WIDTH_MASK)
            >> X86_SELECTOR_QUERY_HELPER_WIDTH_SHIFT;
        // REX2 and 64-bit destinations exist only in 64-bit mode.
        if (requires_apx || width_code == 2) && !vcpu.sregs.cs.l
            || vcpu.sregs.cr0 & 1 == 0
            || vcpu.regs.rflags & crate::flags::bits::VM != 0
            || requires_apx && !vcpu.apx_enabled()
            || dst >= 16 && !requires_apx
            || !matches!(width_code, 0..=2)
        {
            return 0;
        }

        let saved_trace = vcpu.jit_mem_trace.clone();
        let saved_log = vcpu.jit_mem_log.clone();
        let mem_record_checkpoint = vcpu.mmu.mem_record_checkpoint();
        let queried = (|| -> Option<Option<u64>> {
            let selector = if memory_source {
                let last = operand.checked_add(1)?;
                if !is_canonical_48(operand)
                    || !is_canonical_48(last)
                    || !vcpu.mmu.read_range_is_plain_ram(operand, 2, &vcpu.sregs)
                {
                    return None;
                }
                vcpu.read_mem(operand, 2).ok()? as u16
            } else {
                operand as u16
            };
            vcpu.query_selector_descriptor(selector, access, true).ok()
        })();
        return match queried {
            Some(value) => {
                if let Some(value) = value {
                    state.gpr[dst] = match width_code {
                        0 => {
                            (state.gpr[dst] & !u64::from(u16::MAX)) | (value & u64::from(u16::MAX))
                        }
                        1 | 2 => value & u64::from(u32::MAX),
                        _ => unreachable!("validated selector-query width changed"),
                    };
                }
                1 + u64::from(value.is_some())
            }
            None => {
                vcpu.jit_mem_trace = saved_trace;
                vcpu.jit_mem_log = saved_log;
                vcpu.mmu
                    .restore_mem_record_checkpoint(mem_record_checkpoint);
                0
            }
        };
    }

    let verify =
        encoding & !X86_SELECTOR_VERIFY_HELPER_OPTION_MASK == X86_SELECTOR_VERIFY_HELPER_TAG;
    if verify {
        let write = encoding & X86_SELECTOR_VERIFY_HELPER_WRITE != 0;
        let memory_source = encoding & X86_SELECTOR_VERIFY_HELPER_MEMORY != 0;
        let requires_apx = encoding & X86_SELECTOR_VERIFY_HELPER_APX != 0;
        if vcpu.sregs.cr0 & 1 == 0
            || vcpu.regs.rflags & crate::flags::bits::VM != 0
            || requires_apx && !(vcpu.sregs.cs.l && vcpu.apx_enabled())
        {
            return 0;
        }

        let saved_trace = vcpu.jit_mem_trace.clone();
        let saved_log = vcpu.jit_mem_log.clone();
        let mem_record_checkpoint = vcpu.mmu.mem_record_checkpoint();
        let verified = (|| -> Option<bool> {
            let selector = if memory_source {
                let last = operand.checked_add(1)?;
                if !is_canonical_48(operand)
                    || !is_canonical_48(last)
                    || !vcpu.mmu.read_range_is_plain_ram(operand, 2, &vcpu.sregs)
                {
                    return None;
                }
                vcpu.read_mem(operand, 2).ok()? as u16
            } else {
                operand as u16
            };

            if selector & 0xFFFC == 0 {
                return Some(false);
            }
            let ti = selector & 4 != 0;
            if ti && (vcpu.sregs.ldt.selector & 0xFFFC == 0 || vcpu.sregs.ldt.unusable) {
                return Some(false);
            }
            let (table_base, table_limit) = if ti {
                (vcpu.sregs.ldt.base, u64::from(vcpu.sregs.ldt.limit))
            } else {
                (vcpu.sregs.gdt.base, u64::from(vcpu.sregs.gdt.limit))
            };
            let offset = u64::from(selector >> 3) * 8;
            if offset.checked_add(7).is_none_or(|last| last > table_limit) {
                return Some(false);
            }
            let Some(descriptor_address) = table_base.checked_add(offset) else {
                return Some(false);
            };
            let Some(descriptor_last) = descriptor_address.checked_add(7) else {
                return Some(false);
            };
            if !is_canonical_48(descriptor_address) || !is_canonical_48(descriptor_last) {
                return Some(false);
            }
            if !vcpu.far_jump_plain_read(descriptor_address, 8, true) {
                return None;
            }
            let raw = vcpu
                .read_far_jump_descriptor_qword(descriptor_address)
                .ok()?;
            Some(x86_selector_verifies(
                selector,
                raw,
                vcpu.sregs.cs.selector as u8 & 3,
                if write {
                    X86SelectorVerifyAccess::Write
                } else {
                    X86SelectorVerifyAccess::Read
                },
            ))
        })();
        return match verified {
            Some(value) => 1 + u64::from(value),
            None => {
                vcpu.jit_mem_trace = saved_trace;
                vcpu.jit_mem_log = saved_log;
                vcpu.mmu
                    .restore_mem_record_checkpoint(mem_record_checkpoint);
                0
            }
        };
    }

    let memory_source = encoding & 1 != 0;
    let requires_apx = encoding & 0x2 != 0;
    let selector_id = (encoding >> 2) & 7;
    let memory64 = encoding & 0x20 != 0;
    let stack_source = encoding & 0x40 != 0;
    let far_pointer = encoding & 0x80 != 0;
    let far_dst = ((encoding >> 8) & 0x1F) as usize;
    let far_width_code = (encoding >> 13) & 3;
    let ordinary_target = match selector_id {
        2 => Some(X86SegmentLoadTarget::Es),
        4 => Some(X86SegmentLoadTarget::Ss),
        5 => Some(X86SegmentLoadTarget::Ds),
        6 => Some(X86SegmentLoadTarget::Fs),
        7 => Some(X86SegmentLoadTarget::Gs),
        _ => None,
    };
    let system_selector = selector_id <= 1;
    if encoding & !0x7FFF != 0
        || !far_pointer && encoding & 0x7F80 != 0
        || !(system_selector || ordinary_target.is_some())
        || memory64 && (!memory_source || system_selector)
        || far_pointer
            && (!memory_source
                || memory64
                || stack_source
                || system_selector
                || !matches!(
                    ordinary_target,
                    Some(
                        X86SegmentLoadTarget::Ss
                            | X86SegmentLoadTarget::Fs
                            | X86SegmentLoadTarget::Gs
                    )
                )
                || far_width_code == 3
                || far_dst >= 16 && !requires_apx
                || vcpu.sregs.efer & (1 << 10) == 0)
        || stack_source
            && (!memory_source
                || system_selector
                || !matches!(
                    ordinary_target,
                    Some(X86SegmentLoadTarget::Fs | X86SegmentLoadTarget::Gs)
                )
                || vcpu.sregs.efer & (1 << 10) == 0)
        || !vcpu.sregs.cs.l
        || vcpu.sregs.cr0 & 1 == 0
        || vcpu.regs.rflags & crate::flags::bits::VM != 0
        || system_selector && vcpu.sregs.cs.selector & 3 != 0
        || requires_apx && !vcpu.apx_enabled()
    {
        return 0;
    }

    // SWAPGS, WRMSR and WRFSBASE change the bases in `state` only. A load of
    // another segment register has to keep them.
    vcpu.sregs.fs.base = state.fs_base;
    vcpu.sregs.gs.base = state.gs_base;

    // A semantic descriptor failure deoptimizes and replays directly. Restrict
    // speculative accesses to ordinary RAM, then roll back buffered traces,
    // hooks, and verifier undo entries on failure so replay remains the sole
    // observable access. MMIO and translation faults deopt before data access.
    let saved_trace = vcpu.jit_mem_trace.clone();
    let saved_log = vcpu.jit_mem_log.clone();
    let mem_record_checkpoint = vcpu.mmu.mem_record_checkpoint();
    let loaded = (|| {
        let mut far_offset = None;
        let selector = if memory_source {
            let source_width = if far_pointer {
                match far_width_code {
                    0 => 2_usize,
                    1 => 4,
                    2 => 8,
                    _ => unreachable!("validated far-pointer width code changed"),
                }
            } else if memory64 {
                8
            } else {
                2
            };
            let transfer_width = source_width + if far_pointer { 2 } else { 0 };
            if stack_source || far_pointer {
                let Some(last) = operand.checked_add(transfer_width as u64 - 1) else {
                    return false;
                };
                if !is_canonical_48(operand) || !is_canonical_48(last) {
                    return false;
                }
            }
            if !vcpu
                .mmu
                .read_range_is_plain_ram(operand, transfer_width, &vcpu.sregs)
            {
                return false;
            }
            let Ok(value) = vcpu.read_mem(operand, source_width as u8) else {
                return false;
            };
            if far_pointer {
                far_offset = Some(value);
                let Ok(selector) = vcpu.read_mem(operand + source_width as u64, 2) else {
                    return false;
                };
                selector as u16
            } else {
                value as u16
            }
        } else {
            operand as u16
        };

        if let Some(target) = ordinary_target {
            if vcpu.load_segment_selector(target, selector, true).is_err() {
                return false;
            }
            if let Some(offset) = far_offset {
                state.gpr[far_dst] = match far_width_code {
                    0 => (state.gpr[far_dst] & !0xFFFF) | (offset & 0xFFFF),
                    1 => offset & 0xFFFF_FFFF,
                    2 => offset,
                    _ => unreachable!("validated far-pointer width code changed"),
                };
            } else if matches!(target, X86SegmentLoadTarget::Ss) {
                vcpu.inhibit_events_after_stack_segment_load();
                state.interrupt_inhibit = 1;
            }
            // Regions of the chain go on with these.
            state.fs_base = vcpu.sregs.fs.base;
            state.gs_base = vcpu.sregs.gs.base;
            return true;
        }

        let load_tr = selector_id == 1;
        if selector & 0xFFFC == 0 {
            if load_tr {
                return false;
            }
            vcpu.sregs.ldt = Segment {
                selector,
                unusable: true,
                ..Segment::default()
            };
            return true;
        }
        if selector & 0x4 != 0 {
            return false;
        }

        let offset = u64::from(selector >> 3) * 8;
        if offset + 15 > u64::from(vcpu.sregs.gdt.limit) {
            return false;
        }
        let descriptor_addr = vcpu.sregs.gdt.base.wrapping_add(offset);
        if !vcpu
            .mmu
            .read_range_is_plain_ram(descriptor_addr, 16, &vcpu.sregs)
        {
            return false;
        }
        let Ok(low) = vcpu.read_mem(descriptor_addr, 8) else {
            return false;
        };
        let Ok(high) = vcpu.read_mem(descriptor_addr.wrapping_add(8), 8) else {
            return false;
        };

        if !load_tr {
            let Ok(segment) = decode_x86_ldt_descriptor(selector, low, Some(high), true) else {
                return false;
            };
            vcpu.sregs.ldt = segment;
            return true;
        }

        let Ok(descriptor) = decode_x86_tss_descriptor(selector, low, Some(high), true, true)
        else {
            return false;
        };
        // LTR needs CPL 0.
        if !vcpu.far_transfer_may_store(descriptor_addr, 8, 0) {
            return false;
        }
        vcpu.commit_tr_descriptor(descriptor_addr, low, descriptor)
            .is_ok()
    })();
    if loaded {
        state.fs_base = vcpu.sregs.fs.base;
        state.gs_base = vcpu.sregs.gs.base;
        // Only this instruction can have set it.
        state.interrupt_inhibit = std::mem::take(&mut vcpu.interrupt_inhibit).into();
        state.tr_type = u64::from(vcpu.sregs.tr.type_ & 0x0F);
        1
    } else {
        vcpu.jit_mem_trace = saved_trace;
        vcpu.jit_mem_log = saved_log;
        vcpu.mmu
            .restore_mem_record_checkpoint(mem_record_checkpoint);
        0
    }
}
