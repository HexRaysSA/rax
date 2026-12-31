//! Changes of the privilege level that native code makes itself.
//!
//! A program with system calls goes to the kernel and back all the time, and
//! each of the two has its own regions, translation tables and rights.
//! [`X86_64Vcpu::jit_prepare_levels`] gives native code those of both levels
//! whenever the runtime has changed something that they depend on. Native code
//! then selects a level with a few loads and stores, and
//! [`X86_64Vcpu::jit_follow_level`] takes the change over before the runtime uses
//! the segment registers or the jump caches again.

use rax_smir::abi::aarch64::x86_guest::{X86A64ExtState, X86A64InterruptReturn};
use rax_state::x86_64::{DescriptorTable, Segment};

use super::context::NativeContext;
use crate::cpu::X86_64Vcpu;
use crate::execute::{control, system};
use crate::{flags, privilege};

const SUPERVISOR: usize = X86A64ExtState::SUPERVISOR;
const USER: usize = X86A64ExtState::USER;
/// CPL of each level.
const PRIVILEGES: [u8; 2] = {
    let mut privileges = [0; 2];
    privileges[USER] = 3;
    privileges
};

/// Elements of `X86A64ExtState::interrupt_returns`: one for programs, one for the
/// kernel, and one for a kernel that has been entered from a program through an
/// interrupt, which leaves a null selector in SS.
const RETURN_TO_USER: usize = 0;
const RETURN_WITHIN_KERNEL: usize = 1;
const RETURN_WITHOUT_STACK_SEGMENT: usize = 2;

/// A return with IRETQ that the runtime has executed.
struct InterruptReturn {
    /// Table that has the descriptors.
    table: DescriptorTable,
    /// CS and SS behind the return.
    segments: [Segment; 2],
    native: X86A64InterruptReturn,
}

/// What [`X86_64Vcpu::jit_follow_level`] needs besides the registers of the CPU.
#[derive(Default)]
pub(super) struct Levels {
    /// Jump cache of each level.
    caches: [usize; 2],
    returns: [Option<InterruptReturn>; X86A64ExtState::INTERRUPT_RETURNS],
}

/// Selectors of CS and SS as native code stores them.
fn selectors([code, stack]: &[Segment; 2]) -> u64 {
    u64::from(code.selector) | u64::from(stack.selector) << 16
}

impl X86_64Vcpu {
    /// Tell native code how it can change the privilege level. `context` has the
    /// current environment and its jump cache.
    pub(super) fn jit_prepare_levels(&mut self, context: &mut NativeContext) {
        let NativeContext {
            ext, jumps, levels, ..
        } = context;
        ext.level_changes = 0;
        if !self.jit_may_change_level() {
            return;
        }
        let tlbs = self.mmu.jit_fast_tlbs_by_level();
        let mut is_known = [false; 2];
        for (level, cpl) in PRIVILEGES.into_iter().enumerate() {
            let (Some(tlbs), Some(tables)) = (tlbs[level], jumps.tables_at(cpl)) else {
                continue;
            };
            is_known[level] = true;
            levels.caches[level] = tables.index;
            let native = &mut ext.levels[level];
            native.jump_table = tables.jump_table;
            native.return_table = tables.return_table;
            native.tlbs_by_ac = tlbs;
            // Native code leaves a change with IOPL or AC to the runtime.
            native.rights = self.jit_rights(cpl, 0);
        }

        let sregs = &self.sregs;
        let mut changes = [0; 2];
        if system::has_syscall(self) {
            if is_known[SUPERVISOR] && system::is_canonical_48(sregs.lstar) {
                changes = [X86A64ExtState::CHANGE_SYSCALL; 2];
                ext.syscall_entry = sregs.lstar;
                ext.syscall_flags = !sregs.fmask;
                let segments = system::system_call_segments(sregs.star);
                ext.levels[SUPERVISOR].selectors = selectors(&segments);
            }
            if is_known[USER] {
                changes[SUPERVISOR] |= X86A64ExtState::CHANGE_SYSRET;
                let segments = system::system_return_segments(sregs.star, true);
                ext.levels[USER].selectors = selectors(&segments);
            }
        }
        for (index, known) in levels.returns.iter().enumerate() {
            let is_possible = |known: &&InterruptReturn| {
                known.table == sregs.gdt
                    && (index != RETURN_TO_USER
                        || is_known[USER]
                            && control::outer_return_keeps_data_segments(sregs, PRIVILEGES[USER]))
            };
            let known = known.as_ref().filter(is_possible);
            ext.interrupt_returns[index] =
                known.map_or(X86A64InterruptReturn::NONE, |known| known.native);
            // The return ends the time without NMIs.
            if known.is_some() && !self.nmi_blocked {
                changes[SUPERVISOR] |= X86A64ExtState::CHANGE_IRET;
            }
        }
        ext.unconfirmed_code_ptr = self.mmu.native_source_checks();
        for (native, changes) in ext.levels.iter_mut().zip(changes) {
            native.level_changes = changes;
        }
        let current = PRIVILEGES.iter().position(|cpl| *cpl == self.cpl());
        ext.level_changes = current.map_or(0, |level| changes[level]);
    }

    /// Whether native code can leave the level without the runtime. The
    /// conditions belong to the CPU as a whole, and only the runtime changes them.
    fn jit_may_change_level(&self) -> bool {
        const EFER_LMA: u64 = 1 << 10;
        self.sregs.cs.l
            && self.sregs.efer & EFER_LMA != 0
            // The embedder of a user process gets its system calls.
            && !self.user_mode_enabled()
            // The change can set IF, which opens a requested window.
            && !self.irq_window_requested
            // A verified run ends where the environment changes.
            && self.jit_host.write_log.is_none()
            && !system::traces_process_creation()
            && !rax_memory::reservations::write_watches_active()
    }

    /// Remember the segments that an IRETQ of supervisor code has just loaded, so
    /// that native code can execute the next one like it.
    pub(super) fn jit_remember_interrupt_return(&mut self, context: &mut NativeContext) {
        const TABLE_INDICATOR: u16 = 1 << 2;
        const PAGE: u64 = !0xFFF;
        let segments = [self.sregs.cs.clone(), self.sregs.ss.clone()];
        let [code, stack] = &segments;
        let has_stack = stack.selector & !3 != 0;
        let index = match (self.cpl(), has_stack) {
            (3, _) => RETURN_TO_USER,
            (0, true) => RETURN_WITHIN_KERNEL,
            (0, false) => RETURN_WITHOUT_STACK_SEGMENT,
            _ => return,
        };
        if !code.l || (code.selector | stack.selector) & TABLE_INDICATOR != 0 {
            return;
        }
        let table = self.sregs.gdt.clone();
        let address_of = |segment: &Segment| {
            let offset = u64::from(segment.selector & !7);
            table.base.wrapping_add(offset)
        };
        let code_address = address_of(code);
        let stack_address = if has_stack {
            address_of(stack)
        } else {
            code_address
        };
        if (code_address ^ stack_address) & PAGE != 0 {
            return;
        }
        let (Some(code_descriptor), Some(stack_descriptor)) = (
            self.jit_read_descriptor(code_address),
            self.jit_read_descriptor(stack_address),
        ) else {
            return;
        };
        let native = X86A64InterruptReturn {
            selectors: selectors(&segments),
            code_address,
            code_descriptor,
            stack_distance: stack_address.wrapping_sub(code_address),
            stack_descriptor,
            entered: X86A64ExtState::ENTERED_BY_IRET + index as u64,
        };
        context.levels.returns[index] = Some(InterruptReturn {
            table,
            segments,
            native,
        });
    }

    /// Read a descriptor from RAM like the processor, whose accesses to
    /// descriptor tables have supervisor privilege.
    fn jit_read_descriptor(&mut self, address: u64) -> Option<u64> {
        let supervisor = privilege::supervisor(&self.sregs);
        self.mmu
            .read_plain_ram_scalar_fast(address, 8, &supervisor, false)
    }

    /// Let native code read what an IRETQ of supervisor code at `stack` reads.
    pub(super) fn jit_populate_interrupt_return(&mut self, stack: u64) {
        if self.cpl() == 0 {
            // The descriptors of a kernel are in one page.
            let selector = u64::from(self.sregs.cs.selector & !7);
            let descriptor = self.sregs.gdt.base.wrapping_add(selector);
            self.jit_populate_read_tlb(stack);
            self.jit_populate_read_tlb(descriptor);
        }
    }

    /// Take over a change of the privilege level or of its segments that native
    /// code has made. Everything that depends on the level comes afterwards.
    #[inline(always)]
    pub(super) fn jit_follow_level(&mut self, context: &mut NativeContext) {
        if context.ext.entered != 0 {
            self.jit_enter_level(context);
        }
    }

    fn jit_enter_level(&mut self, context: &mut NativeContext) {
        const AC: u64 = flags::bits::AC;
        let NativeContext {
            regs,
            ext,
            jumps,
            levels,
            ..
        } = context;
        let star = self.sregs.star;
        let segments = match std::mem::take(&mut ext.entered) {
            X86A64ExtState::ENTERED_BY_SYSCALL => system::system_call_segments(star),
            X86A64ExtState::ENTERED_BY_SYSRET => system::system_return_segments(star, true),
            entered => {
                let index = (entered - X86A64ExtState::ENTERED_BY_IRET) as usize;
                let known = levels.returns[index].as_ref();
                let known = known.expect("native code returns to segments that it has got");
                known.segments.clone()
            }
        };
        [self.sregs.cs, self.sregs.ss] = segments;
        let level = if privilege::is_user(&self.sregs) {
            USER
        } else {
            SUPERVISOR
        };
        jumps.follow(levels.caches[level]);
        self.regs.rflags = (self.regs.rflags & !AC) | (regs.x86_flags_shadow & AC);
        self.mmu.set_data_access_state(self.regs.rflags, self.pkru);
        self.mmu.select_jit_fast_tlb(&self.sregs, self.regs.rflags);
        #[cfg(test)]
        {
            self.jit_host.followed_levels += 1;
        }
    }
}
