//! Compares native runs with the interpreter for `RAX_JIT_VERIFY`.
//!
//! A verified run copies every page before native code first writes to it. It
//! then restores the pages and the registers, lets the interpreter execute the
//! same number of instructions and compares the results. The interpreter's
//! result remains.
//!
//! An instruction that has no native form, reaches a device or faults cannot be
//! repeated or needs no comparison, so native code leaves in front of it. The
//! exception is an instruction that looks up its operand before it has any
//! effect, for example a read-modify-write instruction, and whose operand missed
//! the fast TLB: the interpreter runs it once in place of native code, which has
//! the translation for the next one. If it faults, its effects are undone.

use std::fmt::Write;
use std::sync::Arc;

use super::super::JitRegion;
use crate::cpu::{FpuState, MAX_INSN_LEN, X86_64Vcpu};
use crate::flags;
use rax_state::x86_64::{Registers, SystemRegisters};

/// Instructions of a run, unless the region needs more to reach a backward
/// edge.
const MAX_RUN: u64 = 4096;
const PAGE_SIZE: usize = 0x1000;
/// Largest operand of an instruction that native code hands over after a TLB
/// miss, which is that of PUSHA.
const MAX_MISSED_BYTES: usize = 32;

type Page = Box<[u8; PAGE_SIZE]>;

/// Contents of pages before a native run wrote to them, by linear address.
#[derive(Default)]
pub(super) struct WriteLog {
    pages: Vec<(u64, Page)>,
}

/// Guest state that native code can change.
struct State {
    regs: Registers,
    fpu: FpuState,
    mxcsr: u32,
    sregs: SystemRegisters,
    kernel_gs_base: u64,
    interrupt_inhibit: bool,
    count: u64,
}

impl State {
    fn of(cpu: &X86_64Vcpu) -> Self {
        Self {
            regs: cpu.regs.clone(),
            fpu: cpu.fpu.clone(),
            mxcsr: cpu.mxcsr,
            sregs: cpu.sregs.clone(),
            kernel_gs_base: cpu.kernel_gs_base,
            interrupt_inhibit: cpu.interrupt_inhibit,
            count: cpu.insn_count,
        }
    }

    /// Lines of the state for a comparison and for its message.
    fn text(&self) -> String {
        format!(
            "{:#x?}\n{:#x?}\nmxcsr: {:#x}\n{:#x?}\nkernel_gs_base: {:#x}\ninterrupt_inhibit: {}",
            self.regs,
            self.fpu,
            self.mxcsr,
            self.sregs,
            self.kernel_gs_base,
            self.interrupt_inhibit
        )
    }
}

/// State in front of an instruction that the interpreter runs in the middle of
/// a verified run.
pub(super) struct Undo {
    regs: Registers,
    fpu: FpuState,
    /// Page of its operand.
    page: Option<(u64, Page)>,
}

/// Lines of `native` that `interpreted` does not repeat.
fn differences(native: &str, interpreted: &str) -> String {
    let mut found = String::new();
    let mut field = "";
    for (native, interpreted) in native.lines().zip(interpreted.lines()) {
        if native.starts_with("    ") && !native.starts_with("     ") {
            field = native.trim();
        }
        if native != interpreted {
            let (native, interpreted) = (native.trim(), interpreted.trim());
            let _ = writeln!(found, "  {field} native {native} interpreter {interpreted}");
        }
    }
    found
}

impl X86_64Vcpu {
    /// Whether the next native run has to be compared. The pages of a guest
    /// whose CPUs run at the same time cannot be restored.
    pub(super) fn jit_must_verify(&self) -> bool {
        self.jit_host.verify && !rax_memory::ordering::is_concurrent()
    }

    /// Like [`Self::jit_enter_native`], but compare the result with the
    /// interpreter. Panics if they differ.
    pub(super) fn jit_run_verified(
        &mut self,
        region: &JitRegion,
        cached: Option<&Arc<JitRegion>>,
        limit: u64,
    ) {
        self.materialize_flags();
        let slice = region.max_slice_insns.unwrap_or(1);
        let before = State::of(self);
        let entry = self.regs.rip;

        // The first write to each page has to reach the runtime.
        self.mmu.flush_jit_fast_tlb();
        self.jit_host.write_log = Some(WriteLog::default());
        self.jit_enter_native(region, cached, limit.min(MAX_RUN.max(slice)));
        let log = self.jit_host.write_log.take().unwrap_or_default();
        self.mmu.flush_jit_fast_tlb();
        let native = State::of(self);
        let native_pages = self.jit_copy_pages(&log);
        if native.count == before.count && native.regs.rcx == before.regs.rcx {
            // The run loop continues with the interpreter at the entry.
            return;
        }

        let retired = native.count.wrapping_sub(before.count);
        self.jit_return_to(before, &log.pages);
        self.jit_repeat(entry, retired);
        self.materialize_flags();
        self.jit_repeat_elements(&native);
        let (native, interpreted) = (native.text(), State::of(self).text());
        let mut found = if native == interpreted {
            String::new()
        } else {
            differences(&native, &interpreted)
        };
        for ((page, native), (_, interpreted)) in
            native_pages.iter().zip(&self.jit_copy_pages(&log))
        {
            self.jit_describe_page(*page, native, interpreted, &mut found);
        }
        assert!(
            found.is_empty(),
            "[RAX_JIT_VERIFY] x86 state differs after {retired} instructions from {entry:#x} \
             ({:02x?}):\n{found}",
            self.jit_code_at(entry)
        );
    }

    /// Replace the state and the contents of pages. The flags must be
    /// materialized. Two of the pages can be the same memory, whose oldest
    /// contents come first.
    fn jit_return_to(&mut self, state: State, pages: &[(u64, Page)]) {
        self.jit_restore_pages(pages);
        self.regs = state.regs;
        self.fpu = state.fpu;
        self.mxcsr = state.mxcsr;
        self.sregs = state.sregs;
        self.kernel_gs_base = state.kernel_gs_base;
        self.interrupt_inhibit = state.interrupt_inhibit;
        self.insn_count = state.count;
    }

    fn jit_restore_pages(&mut self, pages: &[(u64, Page)]) {
        self.jit_access_logged_pages(|cpu| {
            for (page, bytes) in pages.iter().rev() {
                // Writing marks a page as dirty that native code may only have
                // checked.
                if cpu.jit_copy_page(*page).as_ref() == Some(bytes) {
                    continue;
                }
                let written = cpu.mmu.write(*page, &bytes[..], &cpu.sregs);
                assert!(
                    written.is_ok(),
                    "[RAX_JIT_VERIFY] page {page:#x} is read-only"
                );
            }
        });
    }

    /// Copy what the interpreter can change before the instruction at RIP
    /// faults. `missed` is the address of its operand as for
    /// [`Self::jit_may_call_interpreter`]. Returns `None` outside of a verified
    /// run.
    pub(super) fn jit_prepare_undo(&mut self, missed: Option<u64>) -> Option<Undo> {
        self.jit_host.write_log.as_ref()?;
        let page =
            missed.map(|address| self.jit_normalize_linear(address) & !(PAGE_SIZE as u64 - 1));
        Some(Undo {
            regs: self.regs.clone(),
            fpu: self.fpu.clone(),
            page: page.and_then(|page| Some((page, self.jit_copy_page(page)?))),
        })
    }

    /// Return to the state in front of an instruction that has faulted. The
    /// comparison needs that state, and the run loop repeats the instruction.
    pub(super) fn jit_undo(&mut self, undo: Undo) {
        (self.regs, self.fpu) = (undo.regs, undo.fpu);
        self.jit_restore_pages(undo.page.as_slice());
        let _ = self.take_user_trap();
    }

    /// Execute `retired` instructions from `entry` with the interpreter.
    fn jit_repeat(&mut self, entry: u64, retired: u64) {
        let start = self.insn_count;
        while self.insn_count.wrapping_sub(start) < retired {
            let done = self.insn_count.wrapping_sub(start);
            let pc = self.regs.rip;
            let result = self.step();
            self.drain_smc();
            assert!(
                matches!(result, Ok(None)) && self.insn_count.wrapping_sub(start) == done + 1,
                "[RAX_JIT_VERIFY] native code retired {retired} instructions from {entry:#x}, but \
                 the interpreter stops at {pc:#x} ({:02x?}) after {done}: {result:?}",
                self.jit_code_at(pc)
            );
        }
    }

    /// Native code can leave a repeated string instruction after some of its
    /// elements. Execute the same number of elements with the interpreter.
    fn jit_repeat_elements(&mut self, native: &State) {
        let elements = self.regs.rcx.wrapping_sub(native.regs.rcx);
        if elements == 0 || self.regs.rip != native.regs.rip || !self.jit_at_repeated_string() {
            return;
        }
        let (pc, rflags, count) = (self.regs.rip, self.regs.rflags, self.insn_count);
        self.regs.rcx = elements;
        let result = self.step();
        assert!(
            matches!(result, Ok(None)),
            "[RAX_JIT_VERIFY] the interpreter stops in the string instruction at {pc:#x}: {result:?}"
        );
        // The status flags change only with the last element.
        self.materialize_flags();
        self.regs.rflags = rflags;
        self.regs.rip = pc;
        self.regs.rcx = native.regs.rcx;
        self.insn_count = count;
    }

    /// Bytes at `rip`, with zeros in place of those that cannot be read.
    fn jit_code_at(&mut self, rip: u64) -> [u8; MAX_INSN_LEN] {
        let pc = if self.sregs.cs.l {
            rip
        } else {
            self.segment_linear(self.sregs.cs.base, rip)
        };
        let mut code = [0; MAX_INSN_LEN];
        for (address, byte) in (0..).map(|offset| pc.wrapping_add(offset)).zip(&mut code) {
            let mut value = [0];
            if self.mmu.read(address, &mut value, &self.sregs).is_err() {
                break;
            }
            *byte = value[0];
        }
        code
    }

    fn jit_at_repeated_string(&mut self) -> bool {
        let mut repeated = false;
        for byte in self.jit_code_at(self.regs.rip) {
            match byte {
                0xF2 | 0xF3 => repeated = true,
                0x26 | 0x2E | 0x36 | 0x3E | 0x64..=0x67 | 0x40..=0x4F => {}
                0xA4..=0xA7 | 0xAA..=0xAF => return repeated,
                _ => return false,
            }
        }
        false
    }

    fn jit_copy_pages(&mut self, log: &WriteLog) -> Vec<(u64, Page)> {
        let pages = log.pages.iter().map(|(page, _)| *page);
        self.jit_access_logged_pages(|cpu| {
            pages
                .filter_map(|page| Some((page, cpu.jit_copy_page(page)?)))
                .collect()
        })
    }

    /// Run `access`, which concerns pages that native code has written to. AC
    /// allowed that if they are user pages, and it can be clear again.
    fn jit_access_logged_pages<T>(&mut self, access: impl FnOnce(&mut Self) -> T) -> T {
        self.mmu
            .set_data_access_state(self.regs.rflags | flags::bits::AC, self.pkru);
        let result = access(self);
        self.mmu.set_data_access_state(self.regs.rflags, self.pkru);
        result
    }

    fn jit_copy_page(&mut self, page: u64) -> Option<Page> {
        let mut bytes = Box::new([0; PAGE_SIZE]);
        self.mmu.read(page, &mut bytes[..], &self.sregs).ok()?;
        Some(bytes)
    }

    /// Add the first difference of a page to `found`. Native code and the
    /// interpreter walk the page tables at different times, so the accessed and
    /// dirty bits of what may be a page table are no difference.
    fn jit_describe_page(&self, page: u64, native: &Page, interpreted: &Page, found: &mut String) {
        const ACCESSED_DIRTY: u64 = 0x60;
        const CR0_PG: u64 = 1 << 31;
        let ignored = if self.sregs.cr0 & CR0_PG != 0 {
            ACCESSED_DIRTY
        } else {
            0
        };
        let words = native.chunks_exact(8).zip(interpreted.chunks_exact(8));
        for (index, (native, interpreted)) in words.enumerate() {
            if native == interpreted {
                continue;
            }
            let word = |bytes: &[u8]| {
                bytes
                    .iter()
                    .rev()
                    .fold(0, |word, byte| word << 8 | u64::from(*byte))
            };
            let (native, interpreted) = (word(native), word(interpreted));
            if (native ^ interpreted) & !ignored != 0 {
                let address = page + 8 * index as u64;
                let _ = writeln!(
                    found,
                    "  memory at {address:#x}: native {native:#018x} interpreter {interpreted:#018x}"
                );
                return;
            }
        }
    }

    /// Prepare a write of native code to `size` bytes at a normalized address.
    /// Returns false if a verified run could not undo it.
    pub(super) fn jit_log_write(&mut self, address: u64, size: usize) -> bool {
        if self.jit_host.write_log.is_none() {
            return true;
        }
        self.jit_is_plain_write(address, size) && self.jit_log_pages(address, size)
    }

    /// Copy the pages of a normalized address range unless the log has them.
    fn jit_log_pages(&mut self, address: u64, size: usize) -> bool {
        let first = address & !(PAGE_SIZE as u64 - 1);
        // The range can end with the address space.
        let last = (address + (size as u64 - 1)) & !(PAGE_SIZE as u64 - 1);
        for page in [first, last] {
            let Some(log) = &self.jit_host.write_log else {
                return true;
            };
            if log.pages.iter().any(|(logged, _)| *logged == page) {
                continue;
            }
            let Some(bytes) = self.jit_copy_page(page) else {
                return false;
            };
            if let Some(log) = &mut self.jit_host.write_log {
                log.pages.push((page, bytes));
            }
        }
        true
    }

    /// Whether a verified run can repeat an instruction that native code hands
    /// to the interpreter. `missed` is the address of an operand that missed
    /// the fast TLB.
    pub(super) fn jit_may_call_interpreter(&mut self, missed: Option<u64>) -> bool {
        if self.jit_host.write_log.is_none() {
            return true;
        }
        let Some(address) = missed else {
            return false;
        };
        // The size of the operand is unknown, and the next page may differ. The
        // instruction can still fault, so the page must not become dirty here.
        let address = self.jit_normalize_linear(address);
        !Self::jit_is_page_crossing(address, MAX_MISSED_BYTES)
            && !self.mmu.is_code_page(address)
            && self
                .mmu
                .read_range_is_plain_ram(address, MAX_MISSED_BYTES, &self.sregs)
            && self.jit_log_pages(address, MAX_MISSED_BYTES)
    }
}
