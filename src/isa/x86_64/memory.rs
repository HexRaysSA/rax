//! Memory Management Unit - page table translation with TLB caching.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use crate::devices::ioapic::{IOAPIC_BASE, IOAPIC_SIZE};
use crate::devices::pci::PciStub;

use vm_memory::{GuestAddress, GuestMemory, GuestMemoryMmap};

use crate::error::{Error, GuestMemoryFault, MemoryAccessKind, Result};
use crate::vm::memory::FlatTranslation;
use crate::vm::memory::atomic_ram;
use crate::vm::memory::code_pages::CodePageDirectory;
use crate::vm::memory::reservations::MemoryDomain;
use crate::vm::sync::kick::VcpuKick;
use crate::vm::timing;
use crate::vm::vcpu::SystemRegisters;

use super::linear::crossing_next;

#[path = "memory/atomic.rs"]
mod atomic;
pub(super) mod checkpoint;
#[path = "memory/ram.rs"]
mod ram;

#[path = "memory_fault.rs"]
mod fault;
mod paging;
mod paging_legacy32;
mod protection;
mod shared_ioapic;
mod shared_lapic;

#[cfg(feature = "profiling")]
use crate::observability::profiling;

// LAPIC constants
const LAPIC_BASE: u64 = 0xFEE00000;
const LAPIC_SIZE: u64 = 0x1000;
const LAPIC_ID: u64 = 0x020;
const LAPIC_VERSION: u64 = 0x030;
const LAPIC_TPR: u64 = 0x080;
const LAPIC_EOI: u64 = 0x0B0;
const LAPIC_LDR: u64 = 0x0D0;
const LAPIC_DFR: u64 = 0x0E0;
const LAPIC_SVR: u64 = 0x0F0;
const LAPIC_ISR_BASE: u64 = 0x100;
const LAPIC_TMR_BASE: u64 = 0x180;
const LAPIC_IRR_BASE: u64 = 0x200;
const LAPIC_ESR: u64 = 0x280;
const LAPIC_ICR_LOW: u64 = 0x300;
const LAPIC_ICR_HIGH: u64 = 0x310;
const LAPIC_LVT_TIMER: u64 = 0x320;
const LAPIC_LVT_LINT0: u64 = 0x350;
const LAPIC_LVT_LINT1: u64 = 0x360;
const LAPIC_LVT_ERROR: u64 = 0x370;
const LAPIC_TIMER_ICR: u64 = 0x380;
const LAPIC_TIMER_CCR: u64 = 0x390;
const LAPIC_TIMER_DCR: u64 = 0x3E0;

const LVT_MASK: u32 = 1 << 16;
const SVR_APIC_ENABLED: u32 = 1 << 8;

/// Inline LAPIC state for emulator
#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct InlineLapic {
    id: u32,
    version: u32,
    tpr: crate::devices::lapic::priority::TaskPriority,
    ldr: u32,
    dfr: u32,
    svr: u32,
    isr: [u32; 8],
    tmr: [u32; 8],
    irr: [u32; 8],
    esr: u32,
    icr: u64,
    lvt_timer: u32,
    lvt_lint0: u32,
    lvt_lint1: u32,
    lvt_error: u32,
    timer_initial_count: u32,
    timer_divide_config: u32,
    /// Nanoseconds elapsed since emulator start when timer was started (None = timer not running)
    timer_start_nanos: Option<u64>,
    /// Elapsed timer phase retained when rebasing a restored local clock.
    timer_elapsed_base: u64,
    /// Pending timer interrupt vector (not yet delivered)
    pending_timer_vector: Option<u8>,
}

impl InlineLapic {
    fn new() -> Self {
        InlineLapic {
            id: 0,
            version: 0x00050014, // Modern APIC
            tpr: crate::devices::lapic::priority::TaskPriority::new(0),
            ldr: 0,
            dfr: 0xFFFFFFFF,
            svr: 0x1FF, // APIC enabled (bit 8), spurious vector 0xFF - Virtual Wire Mode
            isr: [0; 8],
            tmr: [0; 8],
            irr: [0; 8],
            esr: 0,
            icr: 0,
            lvt_timer: LVT_MASK,
            lvt_lint0: 0x700, // ExtInt mode, not masked - Virtual Wire Mode
            lvt_lint1: 0x400, // NMI mode, not masked
            lvt_error: LVT_MASK,
            timer_initial_count: 0,
            timer_divide_config: 0,
            timer_start_nanos: None,
            timer_elapsed_base: 0,
            pending_timer_vector: None,
        }
    }

    fn timer_divisor(&self) -> u32 {
        let bits = (self.timer_divide_config & 0x3) | ((self.timer_divide_config >> 1) & 0x4);
        match bits {
            0b000 => 2,
            0b001 => 4,
            0b010 => 8,
            0b011 => 16,
            0b100 => 32,
            0b101 => 64,
            0b110 => 128,
            0b111 => 1,
            _ => 1,
        }
    }

    fn read(&self, offset: u64) -> u32 {
        match offset {
            LAPIC_ID => self.id,
            LAPIC_VERSION => self.version,
            LAPIC_TPR => self.tpr.load(),
            LAPIC_LDR => self.ldr,
            LAPIC_DFR => self.dfr,
            LAPIC_SVR => self.svr,
            o if o >= LAPIC_ISR_BASE && o < LAPIC_ISR_BASE + 0x80 => {
                let idx = ((o - LAPIC_ISR_BASE) / 0x10) as usize;
                if idx < 8 { self.isr[idx] } else { 0 }
            }
            o if o >= LAPIC_TMR_BASE && o < LAPIC_TMR_BASE + 0x80 => {
                let idx = ((o - LAPIC_TMR_BASE) / 0x10) as usize;
                if idx < 8 { self.tmr[idx] } else { 0 }
            }
            o if o >= LAPIC_IRR_BASE && o < LAPIC_IRR_BASE + 0x80 => {
                let idx = ((o - LAPIC_IRR_BASE) / 0x10) as usize;
                if idx < 8 { self.irr[idx] } else { 0 }
            }
            LAPIC_ESR => self.esr,
            LAPIC_ICR_LOW => self.icr as u32,
            LAPIC_ICR_HIGH => (self.icr >> 32) as u32,
            LAPIC_LVT_TIMER => self.lvt_timer,
            LAPIC_LVT_LINT0 => self.lvt_lint0,
            LAPIC_LVT_LINT1 => self.lvt_lint1,
            LAPIC_LVT_ERROR => self.lvt_error,
            LAPIC_TIMER_ICR => self.timer_initial_count,
            LAPIC_TIMER_CCR => {
                // Compute current count based on wall-clock time
                if self.timer_initial_count == 0 || self.timer_start_nanos.is_none() {
                    return 0;
                }
                let start_nanos = self.timer_start_nanos.unwrap();
                let current_nanos = timing::elapsed_nanos();
                let elapsed_nanos = self
                    .timer_elapsed_base
                    .saturating_add(current_nanos.saturating_sub(start_nanos));

                // Convert nanoseconds to timer ticks:
                // LAPIC timer base frequency is 1 GHz, so 1 tick = 1 nanosecond at divisor 1
                // With divisor, timer tick rate = 1 GHz / divisor
                // Timer ticks elapsed = elapsed_nanos / divisor
                let divisor = self.timer_divisor() as u64;
                let elapsed_ticks = elapsed_nanos / divisor;

                let initial = self.timer_initial_count as u64;
                let mode = (self.lvt_timer >> 17) & 0x3;

                match mode {
                    0 => {
                        // One-shot: count down to 0
                        if elapsed_ticks >= initial {
                            0
                        } else {
                            (initial - elapsed_ticks) as u32
                        }
                    }
                    1 => {
                        // Periodic: wrap around
                        if initial == 0 {
                            0
                        } else {
                            let remainder = elapsed_ticks % initial;
                            (initial - remainder) as u32
                        }
                    }
                    _ => 0, // TSC-deadline mode returns 0
                }
            }
            LAPIC_TIMER_DCR => self.timer_divide_config,
            _ => 0,
        }
    }

    fn write(&mut self, offset: u64, value: u32) {
        let lvt_mask = if self.is_enabled() { 0 } else { LVT_MASK };
        match offset {
            LAPIC_ID => self.id = value & 0xFF000000,
            LAPIC_TPR => self.tpr.store(value & 0xFF),
            LAPIC_EOI => {
                // Clear highest priority in-service bit
                for i in (0..8).rev() {
                    if self.isr[i] != 0 {
                        for bit in (0..32).rev() {
                            if self.isr[i] & (1 << bit) != 0 {
                                self.isr[i] &= !(1 << bit);
                                return;
                            }
                        }
                    }
                }
            }
            LAPIC_LDR => self.ldr = value,
            LAPIC_DFR => self.dfr = value,
            LAPIC_SVR => {
                if self.is_enabled() && value & SVR_APIC_ENABLED == 0 {
                    self.advance_timer();
                }
                self.svr = value;
                if !self.is_enabled() {
                    self.mask_local_vectors();
                }
            }
            LAPIC_ESR => self.esr = 0,
            LAPIC_ICR_LOW => self.icr = (self.icr & 0xFFFFFFFF00000000) | (value as u64),
            LAPIC_ICR_HIGH => self.icr = (self.icr & 0x00000000FFFFFFFF) | ((value as u64) << 32),
            LAPIC_LVT_TIMER => {
                self.advance_timer();
                let value = value | lvt_mask;
                tracing::debug!(
                    "LAPIC LVT_TIMER write: value={:#x}, vector={}, mode={}, masked={}",
                    value,
                    value & 0xFF,
                    (value >> 17) & 3,
                    (value & 0x10000) != 0
                );
                self.lvt_timer = value;
            }
            LAPIC_LVT_LINT0 => self.lvt_lint0 = value | lvt_mask,
            LAPIC_LVT_LINT1 => self.lvt_lint1 = value | lvt_mask,
            LAPIC_LVT_ERROR => self.lvt_error = value | lvt_mask,
            LAPIC_TIMER_ICR => {
                eprintln!(
                    "[LAPIC] TIMER_ICR write: count={:#x}, lvt_timer={:#x}, divisor={}, masked={}",
                    value,
                    self.lvt_timer,
                    self.timer_divisor(),
                    (self.lvt_timer & LVT_MASK) != 0
                );
                self.timer_initial_count = value;
                self.timer_elapsed_base = 0;
                if value > 0 {
                    self.timer_start_nanos = Some(timing::elapsed_nanos());
                    self.pending_timer_vector = None; // Clear any pending interrupt on restart
                } else {
                    self.timer_start_nanos = None;
                }
            }
            LAPIC_TIMER_DCR => self.timer_divide_config = value & 0xB,
            _ => {}
        }
    }

    fn mask_local_vectors(&mut self) {
        self.lvt_timer |= LVT_MASK;
        self.lvt_lint0 |= LVT_MASK;
        self.lvt_lint1 |= LVT_MASK;
        self.lvt_error |= LVT_MASK;
    }

    fn is_enabled(&self) -> bool {
        (self.svr & SVR_APIC_ENABLED) != 0
    }

    /// Check if there's a pending interrupt that hasn't been delivered yet
    fn has_pending(&self) -> bool {
        self.get_pending().is_some()
    }

    /// Get a deliverable interrupt vector without clearing the pending latch.
    fn get_pending(&self) -> Option<u8> {
        if self.is_enabled() {
            self.pending_timer_vector
        } else {
            None
        }
    }

    /// Clear the pending interrupt (called after successful injection)
    fn clear_pending(&mut self) {
        self.pending_timer_vector = None;
    }

    /// Check if timer interrupt should fire and return vector if so.
    /// If an interrupt fires but can't be delivered, it becomes pending.
    fn tick_timer(&mut self) -> Option<u8> {
        self.advance_timer();
        self.get_pending()
    }

    fn advance_timer(&mut self) {
        let Some(start_nanos) = self.timer_start_nanos else {
            return;
        };
        if self.timer_initial_count == 0 {
            return;
        }

        let current_nanos = timing::elapsed_nanos();
        let elapsed_nanos = self
            .timer_elapsed_base
            .saturating_add(current_nanos.saturating_sub(start_nanos));

        // Convert nanoseconds to timer ticks (same formula as in read)
        // LAPIC timer base frequency is 1 GHz, so 1 tick = 1 nanosecond at divisor 1
        let divisor = self.timer_divisor() as u64;
        let elapsed_ticks = elapsed_nanos / divisor;
        let initial = self.timer_initial_count as u64;

        if elapsed_ticks < initial {
            return;
        }
        match (self.lvt_timer >> 17) & 3 {
            0 => self.timer_start_nanos = None,
            1 => {
                self.timer_start_nanos = Some(current_nanos);
                self.timer_elapsed_base = elapsed_nanos % (initial * divisor);
            }
            _ => return,
        }
        if self.is_enabled() && self.lvt_timer & LVT_MASK == 0 {
            let vector = (self.lvt_timer & 0xff) as u8;
            self.pending_timer_vector.get_or_insert(vector);
        }
    }
}

/// Page table entry flags.
#[allow(dead_code)]
mod flags {
    pub const PRESENT: u64 = 1 << 0;
    pub const WRITABLE: u64 = 1 << 1;
    pub const USER: u64 = 1 << 2;
    pub const WRITE_THROUGH: u64 = 1 << 3;
    pub const CACHE_DISABLE: u64 = 1 << 4;
    pub const ACCESSED: u64 = 1 << 5;
    pub const DIRTY: u64 = 1 << 6;
    pub const HUGE_PAGE: u64 = 1 << 7;
    pub const GLOBAL: u64 = 1 << 8;
    pub const NO_EXECUTE: u64 = 1 << 63;
}

/// Control register bits.
mod cr0 {
    pub const PE: u64 = 1 << 0; // Protected Mode Enable
    pub const WP: u64 = 1 << 16; // Supervisor write protection
    pub const PG: u64 = 1 << 31; // Paging Enable
}

/// Physical address bits (must match CPUID 0x80000008 EAX[7:0])
const PHYS_BITS: u32 = 48;
/// Reserved bits mask: bits in PTE address field that must be zero
/// Address bits at or above PHYS_BITS are reserved in this profile.
const PTE_RSVD_MASK: u64 = !((1u64 << PHYS_BITS) - 1) & 0x000F_FFFF_FFFF_F000;

#[allow(dead_code)]
mod cr4 {
    pub const SMEP: u64 = 1 << 20; // Supervisor execution prevention
    pub const PAE: u64 = 1 << 5; // Physical Address Extension
}

mod efer {
    pub const LME: u64 = 1 << 8; // Long Mode Enable
    pub const NXE: u64 = 1 << 11; // No-execute enable
    pub const LMA: u64 = 1 << 10; // Long Mode Active
}

/// Memory access type.
#[derive(Debug, Clone, Copy)]
pub enum AccessType {
    Read,
    Write,
    Execute,
}

/// TLB entry - caches virtual to physical page translations.
#[derive(Clone, Copy)]
struct TlbEntry {
    /// Exact virtual page number (`vaddr >> 12`); flushed via `generation`.
    vpn: u64,
    /// Physical page base address (already shifted)
    phys_base: u64,
    /// Valid iff `generation == Mmu::tlb_generation` (`0` is always invalid).
    generation: u64,
    /// Page size shift: 12 for 4 KiB, 21 for 2 MiB, 22 for 4 MiB, 30 for 1 GiB
    page_shift: u8,
    /// Effective permissions accumulated across the translation hierarchy.
    writable: bool,
    user: bool,
    no_execute: bool,
    /// Leaf PTE already has the hardware DIRTY bit set, so subsequent writes
    /// can hit the TLB directly without repeating the page-table walk.
    dirty: bool,
    /// Protection key from the leaf paging entry (bits 62:59).
    protection_key: u8,
}

impl Default for TlbEntry {
    #[inline(always)]
    fn default() -> Self {
        TlbEntry {
            vpn: 0,
            phys_base: 0,
            generation: 0,
            page_shift: 12,
            writable: false,
            user: false,
            no_execute: false,
            dirty: false,
            protection_key: 0,
        }
    }
}

/// TLB size - must be power of 2 for fast indexing (4096 entries = 128 KiB).
const TLB_SIZE: usize = 4096;
const TLB_MASK: usize = TLB_SIZE - 1;

/// Direct-mapped inline JIT data TLB entry (`16` bytes, 16-byte aligned).
///
/// The emitted native x86-64 fast path indexes `jit_read_tlb` / `jit_write_tlb`
/// by `(vaddr >> 12) & (JIT_FAST_TLB_SIZE - 1)`, checks `entry.tag == (vaddr & !0xFFF)`,
/// and accesses `*(vaddr.wrapping_add(entry.addend))` directly without spilling
/// guest GPRs or calling into Rust.
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
pub(super) const JIT_FAST_TLB_SIZE: usize = 1024;
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
pub(super) const JIT_FAST_TLB_MASK: usize = JIT_FAST_TLB_SIZE - 1;
/// Impossible 4 KiB-aligned page base (bit 0 set), used as invalid tag sentinel.
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
pub(super) const JIT_FAST_TLB_INVALID: u64 = 1;

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub(super) struct JitFastTlbEntry {
    pub(super) tag: u64,
    pub(super) addend: u64,
}

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
impl Default for JitFastTlbEntry {
    #[inline(always)]
    fn default() -> Self {
        Self {
            tag: JIT_FAST_TLB_INVALID,
            addend: 0,
        }
    }
}

/// Code page bitmap size - tracks which pages have been executed from.
/// Each bit represents a 4KB page. 64KB of bitmap = 512MB of tracked memory.
/// For larger address spaces, we use a hash of the virtual address.
const CODE_PAGE_BITMAP_SIZE: usize = 64 * 1024; // 64KB = 512K pages = 2GB coverage
const CODE_PAGE_BITMAP_MASK: usize = CODE_PAGE_BITMAP_SIZE * 8 - 1;

/// Memory Management Unit for address translation with TLB.
pub struct Mmu {
    memory: Arc<GuestMemoryMmap>,
    /// Direct-mapped TLB for 4KB pages (heap-allocated to keep `Mmu` compact).
    tlb: Box<[TlbEntry; TLB_SIZE]>,
    /// Monotonic TLB generation (`>= 1`) enabling O(1) `flush_tlb()`.
    tlb_generation: u64,
    /// Last executable 4 KiB plain-RAM translation. Instruction bytes are
    /// always read again, including on a translation hit.
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    fetch_page: ram::FetchPage,
    /// Monotonic code-page bitmap epoch (`>= 1`), incremented on `clear_code_pages()`.
    code_page_epoch: u64,
    /// Inline JIT read fast-TLB (`[JitFastTlbEntry; 1024]`, plain non-MMIO RAM only).
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    jit_read_tlb: Box<[JitFastTlbEntry; JIT_FAST_TLB_SIZE]>,
    /// Inline JIT write fast-TLB (`[JitFastTlbEntry; 1024]`, dirty non-code plain RAM only).
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    jit_write_tlb: Box<[JitFastTlbEntry; JIT_FAST_TLB_SIZE]>,
    /// Paging context `(cr3, packed_prot_bits)` currently valid for `jit_{read,write}_tlb`.
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    jit_fast_tlb_cr3: u64,
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    jit_fast_tlb_ctx: u64,
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    jit_fast_tlb_read_populated: bool,
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    jit_fast_tlb_write_populated: bool,
    /// Cached CR3 for detecting context switches
    cached_cr3: u64,
    /// Paging mode/page-size selectors are part of the cached translation context.
    cached_paging_mode: u64,
    /// Derived AC/PKRU and explicit/implicit access context.
    protection: protection::ProtectionState,
    /// Bitmap tracking pages that have been executed from (code pages).
    /// Used for self-modifying code detection: writes to code pages
    /// require decode cache invalidation.
    code_page_bitmap: Box<[u8; CODE_PAGE_BITMAP_SIZE]>,
    /// Self-modifying-code journal: page bases (virtual) of code pages written
    /// since the vcpu last drained it. EVERY guest write funnels through the
    /// `write_u*` methods, which record code-page writes here; the vcpu drains
    /// this at each instruction boundary (`step`) and invalidates the decode +
    /// JIT caches for those pages. This is the single, complete SMC choke point
    /// (the old per-handler `check_smc` missed the ~39 sites that call
    /// `write_u*` directly).
    smc_dirty_pages: Vec<u64>,
    /// Inline LAPIC for emulator (handles MMIO to 0xFEE00000).
    /// Protected by `Mutex` so `Mmu` has no `!Sync` `RefCell`.
    lapic: Mutex<InlineLapic>,
    /// Shared reservation domain & physical code-page SMC directory for this backing.
    memory_domain: Arc<MemoryDomain>,
    code_pages: Arc<CodePageDirectory>,
    /// Optional owning vCPU's kick handle (excluded from self-originated SMC broadcasts).
    kick: Option<Arc<VcpuKick>>,
    /// Per-vCPU current RIP used for memory-access recording (`MemRecord.rip`),
    /// avoiding process-global `CURRENT_RIP` races across concurrent vCPUs.
    current_rip: u64,
    /// VM-owned controller shared with interrupt delivery and checkpoint capture.
    shared_lapic: Option<Arc<Mutex<crate::devices::lapic::LocalApic>>>,
    shared_priority: Option<crate::devices::lapic::priority::PriorityHandle>,
    shared_ioapic: Option<Arc<Mutex<crate::devices::ioapic::IoApic>>>,
    shared_hpet: Option<Arc<Mutex<crate::devices::hpet::Hpet>>>,
    ioapic_mmio: bool,
    /// Cached host base pointer + length of the contiguous RAM region at GPA 0.
    /// Lets read_phys/write_phys serve in-RAM accesses with a direct pointer copy,
    /// skipping vm-memory's per-access region search + bounds-checked volatile copy.
    /// Stored as usize (not a raw pointer) so Mmu remains Send.
    ram_host_base: usize,
    ram_len: u64,
    /// Upper bound (exclusive) of the RAM window that contains no MMIO hole, so
    /// any access fully below it is plain RAM. Equals `ram_len` when the LAPIC
    /// window sits entirely above RAM (the common small-guest case), else it is
    /// capped at `LAPIC_BASE`. Used by `ram_ptr` to elide the per-access MMIO
    /// overlap test on the hot path.
    ram_fast_len: u64,
    /// Optional PCI host bridge for routing BAR-mapped MMIO. `None` (the
    /// default) keeps the memory path byte-identical to a PCI-less machine.
    pci: Option<Arc<Mutex<PciStub>>>,
    /// Physical aperture [pci_ap_lo, pci_ap_hi) diverted from RAM to PCI BAR
    /// dispatch. Empty (lo=u64::MAX, hi=0) when no PCI devices are attached, so
    /// every aperture test is trivially false and the hot path is unaffected.
    pci_ap_lo: u64,
    pci_ap_hi: u64,
    /// Per-access memory recording for embedder memory hooks. `false` (the
    /// default) makes every record helper a single predicted-not-taken branch,
    /// so normal execution (and Linux boot) is unaffected. When `true`, each
    /// data load/store and instruction fetch is appended to `mem_rec`.
    mem_rec_on: bool,
    /// True while servicing an instruction fetch: data-access recording is
    /// suppressed so the fetch is reported once (as a single `Exec` record with
    /// the decoded length) instead of as one or more `Read`s of the fetch
    /// window.
    fetch_active: bool,
    /// Buffer of recorded accesses, drained at each instruction boundary.
    mem_rec: Vec<crate::vm::vcpu::MemRecord>,
    /// User-mode linear translation. When installed it replaces paging and
    /// the TLB entirely (see `crate::isa::x86_64::user_mode`); `None` keeps
    /// system-emulation translation unchanged.
    flat: Option<Arc<dyn FlatTranslation>>,
    /// User mode's descriptor tables (`super::user_gdt`), which supervisor
    /// accesses reach at their fixed address.
    pub(super) user_tables: Option<Box<super::user_gdt::UserTables>>,
}

impl Mmu {
    pub fn new(memory: Arc<GuestMemoryMmap>) -> Self {
        // Cache the host pointer + length of the contiguous RAM region mapped at
        // guest-physical 0 (rax allocates guest RAM as a single such region).
        let (ram_host_base, ram_len) = {
            use vm_memory::{Address, GuestMemory, GuestMemoryRegion};
            memory
                .iter()
                .find(|r| r.start_addr().raw_value() == 0)
                .map(|r| (r.as_ptr() as usize, r.len()))
                .unwrap_or((0, 0))
        };
        // If RAM ends at or below the LAPIC window, no in-RAM access can ever
        // overlap MMIO, so the whole region is "fast". Otherwise the region
        // straddles the LAPIC hole; only accesses strictly below LAPIC_BASE are
        // guaranteed MMIO-free and take the single-compare fast path.
        let ram_fast_len = if ram_len <= LAPIC_BASE {
            ram_len
        } else {
            LAPIC_BASE
        };
        let memory_domain = MemoryDomain::for_memory(&memory);
        let code_pages = CodePageDirectory::for_memory(&memory);
        Mmu {
            memory,
            tlb: vec![TlbEntry::default(); TLB_SIZE]
                .into_boxed_slice()
                .try_into()
                .unwrap_or_else(|_| unreachable!("Vec length matches TLB_SIZE")),
            tlb_generation: 1,
            #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
            fetch_page: Default::default(),
            code_page_epoch: 1,
            #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
            jit_read_tlb: vec![JitFastTlbEntry::default(); JIT_FAST_TLB_SIZE]
                .into_boxed_slice()
                .try_into()
                .unwrap_or_else(|_| unreachable!("Vec length matches JIT_FAST_TLB_SIZE")),
            #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
            jit_write_tlb: vec![JitFastTlbEntry::default(); JIT_FAST_TLB_SIZE]
                .into_boxed_slice()
                .try_into()
                .unwrap_or_else(|_| unreachable!("Vec length matches JIT_FAST_TLB_SIZE")),
            #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
            jit_fast_tlb_cr3: u64::MAX,
            #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
            jit_fast_tlb_ctx: u64::MAX,
            #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
            jit_fast_tlb_read_populated: false,
            #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
            jit_fast_tlb_write_populated: false,
            cached_cr3: 0,
            cached_paging_mode: u64::MAX,
            protection: Default::default(),
            code_page_bitmap: Box::new([0u8; CODE_PAGE_BITMAP_SIZE]),
            smc_dirty_pages: Vec::new(),
            lapic: Mutex::new(InlineLapic::new()),
            memory_domain,
            code_pages,
            kick: None,
            current_rip: 0,
            shared_lapic: None,
            shared_priority: None,
            shared_ioapic: None,
            shared_hpet: None,
            ioapic_mmio: false,
            ram_host_base,
            ram_len,
            ram_fast_len,
            pci: None,
            pci_ap_lo: u64::MAX,
            pci_ap_hi: 0,
            mem_rec_on: false,
            fetch_active: false,
            mem_rec: Vec::new(),
            flat: None,
            user_tables: None,
        }
    }

    /// Installs (or removes) a user-mode flat translation. While installed,
    /// every linear access is translated and permission-checked by it, and
    /// instruction fetches are checked as executes.
    pub fn set_flat_translation(&mut self, flat: Option<Arc<dyn FlatTranslation>>) {
        self.flat = flat;
        self.flush_tlb();
    }

    /// Whether a user-mode flat translation is installed.
    #[inline(always)]
    pub fn has_flat_translation(&self) -> bool {
        self.flat.is_some()
    }

    /// Enable/disable per-access memory recording (see [`Mmu::mem_rec`]).
    #[inline]
    pub fn set_mem_recording(&mut self, on: bool) {
        self.mem_rec_on = on;
        if on {
            #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
            self.flush_jit_fast_tlb();
        } else {
            self.mem_rec.clear();
            self.mem_rec.shrink_to_fit();
        }
    }

    /// Move all buffered access records into `out`.
    pub fn drain_mem_records(&mut self, out: &mut Vec<crate::vm::vcpu::MemRecord>) {
        out.append(&mut self.mem_rec);
    }

    /// Snapshot and restore the buffered embedder-visible access stream around
    /// a speculative native helper. A failed helper is replayed by the direct
    /// interpreter, so its discarded RAM probes must not be reported twice.
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    #[inline]
    pub(super) fn mem_record_checkpoint(&self) -> usize {
        self.mem_rec.len()
    }

    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    #[inline]
    pub(super) fn restore_mem_record_checkpoint(&mut self, checkpoint: usize) {
        self.mem_rec.truncate(checkpoint);
    }

    /// True while servicing an instruction fetch (sets the suppress window).
    #[inline]
    pub(super) fn set_fetch_active(&mut self, on: bool) {
        self.fetch_active = on;
    }

    /// Bind the owning vCPU's kick handle so SMC directory broadcasts skip self.
    pub(crate) fn attach_kick(&mut self, kick: Arc<VcpuKick>) {
        self.code_pages.register_kick(&kick);
        self.kick = Some(kick);
    }

    #[inline]
    pub(crate) fn code_pages(&self) -> &Arc<CodePageDirectory> {
        &self.code_pages
    }

    #[inline]
    pub(crate) fn memory_domain(&self) -> &Arc<MemoryDomain> {
        &self.memory_domain
    }

    #[inline]
    pub(super) fn set_current_rip(&mut self, rip: u64) {
        self.current_rip = rip;
    }

    /// Records a data read/write. Gated on `mem_rec_on`; suppressed during a
    /// fetch (the fetch is recorded separately via [`Mmu::record_fetch`]).
    #[inline]
    fn record(&mut self, access: crate::vm::vcpu::MemAccess, addr: u64, size: u8, value: u64) {
        if self.mem_rec_on && !self.fetch_active {
            self.mem_rec.push(crate::vm::vcpu::MemRecord {
                access,
                addr,
                size,
                value,
                rip: self.current_rip,
            });
        }
    }

    /// Records an instruction fetch of `size` bytes at `addr`. Called once per
    /// instruction by the fetch path, regardless of `fetch_active`.
    #[inline]
    pub(super) fn record_fetch(&mut self, addr: u64, size: u8) {
        if self.mem_rec_on {
            self.mem_rec.push(crate::vm::vcpu::MemRecord {
                access: crate::vm::vcpu::MemAccess::Exec,
                addr,
                size,
                value: 0,
                rip: addr,
            });
        }
    }

    /// Returns true when access recording is active (hot-path guard helper).
    #[inline]
    pub(super) fn mem_rec_on(&self) -> bool {
        self.mem_rec_on
    }

    /// Little-endian value of up to the low 8 bytes of `buf`.
    #[inline]
    fn le_value(buf: &[u8]) -> u64 {
        let mut t = [0u8; 8];
        let n = buf.len().min(8);
        t[..n].copy_from_slice(&buf[..n]);
        u64::from_le_bytes(t)
    }

    /// Attach the PCI host bridge and divert the physical aperture
    /// `[ap_base, ap_end)` from RAM to PCI BAR dispatch. Lowering `ram_fast_len`
    /// to `ap_base` pushes aperture accesses onto the cold path (`ram_ptr_high`
    /// / `read_phys`) where they are routed to the bridge; all RAM below the
    /// aperture (including the per-CPU overflow window) stays on the fast path.
    pub fn set_pci_bridge(&mut self, bridge: Arc<Mutex<PciStub>>, ap_base: u64, ap_end: u64) {
        self.pci = Some(bridge);
        self.pci_ap_lo = ap_base;
        self.pci_ap_hi = ap_end;
        if ap_base < self.ram_fast_len {
            self.ram_fast_len = ap_base;
        }
        #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
        self.flush_jit_fast_tlb();
    }

    /// True when `paddr` falls in the PCI MMIO aperture. Trivially false (one
    /// compare against `u64::MAX`) when no PCI devices are attached.
    #[inline(always)]
    fn in_pci_aperture(&self, paddr: u64) -> bool {
        paddr >= self.pci_ap_lo && paddr < self.pci_ap_hi
    }

    /// Get the size of guest memory in bytes
    pub fn memory_size(&self) -> u64 {
        use vm_memory::{Address, GuestMemory};
        self.memory.last_addr().raw_value() + 1
    }

    /// Check if an address is in the LAPIC MMIO range
    #[inline(always)]
    fn is_lapic_addr(paddr: u64) -> bool {
        paddr >= LAPIC_BASE && paddr < LAPIC_BASE + LAPIC_SIZE
    }

    /// Tick the inline LAPIC timer and return pending interrupt vector if any
    pub fn tick_lapic_timer(&self) -> Option<u8> {
        // The VMM owns polling when its controller is attached. Polling an
        // independent inline timer here would create two interrupt sources.
        if self.shared_lapic.is_some() {
            return None;
        }
        self.lapic
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .tick_timer()
    }

    /// Clear pending LAPIC timer interrupt (call after successful injection)
    pub fn clear_lapic_pending(&self) {
        self.lapic
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear_pending()
    }

    /// Check if there's a pending LAPIC timer interrupt
    pub fn has_lapic_pending(&self) -> bool {
        self.lapic
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .has_pending()
    }

    // =========================================================================
    // Self-modifying code detection
    // =========================================================================

    /// Compute the bitmap index for a virtual page.
    #[inline(always)]
    fn code_page_index(vaddr: u64) -> (usize, u8) {
        // Use page number (vaddr >> 12) and hash to fit in bitmap
        let page_num = (vaddr >> 12) as usize;
        let bit_index = page_num & CODE_PAGE_BITMAP_MASK;
        let byte_index = bit_index >> 3;
        let bit_offset = (bit_index & 7) as u8;
        (byte_index, 1u8 << bit_offset)
    }

    /// Mark a page as containing executed code.
    /// Called by direct instruction fetch and before a native JIT region uses
    /// instruction bytes from the page.
    #[inline(always)]
    pub fn mark_code_page(&mut self, vaddr: u64) {
        let (byte_idx, bit_mask) = Self::code_page_index(vaddr);
        if (self.code_page_bitmap[byte_idx] & bit_mask) == 0 {
            self.code_page_bitmap[byte_idx] |= bit_mask;
            #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
            if self.jit_fast_tlb_write_populated {
                let idx = ((vaddr >> 12) as usize) & JIT_FAST_TLB_MASK;
                self.jit_write_tlb[idx].tag = JIT_FAST_TLB_INVALID;
            }
        }
    }

    /// Register a compiled code page's physical RAM host frame in the shared
    /// [`CodePageDirectory`] so peer vCPUs writing to that physical page
    /// invalidate their write fast-TLBs and raise `kick_bits::SMC`.
    pub fn mark_code_page_in_directory(&mut self, vaddr: u64, sregs: &SystemRegisters) {
        self.mark_code_page(vaddr);
        if let Ok(paddr) = self.translate(vaddr, AccessType::Execute, sregs)
            && let Some(host_ptr) = self.ram_ptr::<1>(paddr)
        {
            self.code_pages.mark_code_page(host_ptr, self.kick.as_ref());
        }
    }

    /// Check if a page has been marked as code.
    /// Called when writing to memory to detect self-modifying code.
    #[inline(always)]
    pub fn is_code_page(&self, vaddr: u64) -> bool {
        let (byte_idx, bit_mask) = Self::code_page_index(vaddr);
        (self.code_page_bitmap[byte_idx] & bit_mask) != 0
    }

    /// Record that `vaddr` was written, if it lies on a known code page (SMC).
    /// Called from every `write_u*` entry point so no store can bypass SMC
    /// detection. The vcpu drains [`Self::take_smc_dirty`] each instruction.
    #[inline(always)]
    fn note_smc(&mut self, vaddr: u64) {
        if self.is_code_page(vaddr) {
            let page = vaddr & !0xFFF;
            if !self.smc_dirty_pages.contains(&page) {
                self.smc_dirty_pages.push(page);
            }
        }
    }

    /// True if any code page has been written since the last drain (cheap guard
    /// for the per-instruction hot path).
    #[inline(always)]
    pub fn has_smc_dirty(&self) -> bool {
        !self.smc_dirty_pages.is_empty()
    }

    /// Take and clear the set of code-page bases written since the last drain.
    pub fn take_smc_dirty(&mut self) -> Vec<u64> {
        std::mem::take(&mut self.smc_dirty_pages)
    }

    /// Clear the code page bitmap.
    /// Should be called on context switch or when JIT cache is fully cleared.
    #[inline]
    pub fn clear_code_pages(&mut self) {
        self.code_page_bitmap.fill(0);
        self.code_page_epoch = self.code_page_epoch.wrapping_add(1);
        if self.code_page_epoch == 0 {
            self.code_page_epoch = 1;
        }
    }

    /// Current monotonic code-page bitmap epoch (`>= 1`).
    #[inline(always)]
    pub(super) fn code_page_epoch(&self) -> u64 {
        self.code_page_epoch
    }

    /// O(1) execute-permission cache key `(tlb_generation, cr3, exec_ctx)` for
    /// cached JIT region source-page verification. Returns `None` when memory
    /// recording, implicit supervisor accesses, or standalone `user_tables`
    /// require per-entry checks. Under flat translation (`self.flat`),
    /// `run_loop` and `run_retirement_budget_inner` bump `tlb_generation` via
    /// `flush_tlb()` on every slice entry, so execute permissions remain
    /// invariant within one synchronous user-mode slice.
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    #[inline(always)]
    pub(super) fn jit_exec_validation_key(
        &self,
        sregs: &SystemRegisters,
    ) -> Option<(u64, u64, u64)> {
        if self.mem_rec_on
            || self.protection.is_implicit()
            || (self.flat.is_none() && self.user_tables.is_some())
        {
            return None;
        }
        // These control bits occupy disjoint positions in their architectural
        // registers. Bits 1 and 2 are free for CPL, and bit 3 for flat mode.
        let ctx = (sregs.cr0 & (cr0::PE | cr0::WP | cr0::PG))
            | (sregs.cr4 & ((1 << 4) | cr4::PAE | (1 << 20) | (1 << 21)))
            | (sregs.efer & (efer::LME | efer::LMA | (1 << 11)))
            | (u64::from(sregs.cs.selector & 3) << 1)
            | (u64::from(self.flat.is_some()) << 3);
        Some((self.tlb_generation, sregs.cr3, ctx))
    }

    /// Check if paging is enabled.
    #[inline(always)]
    fn paging_enabled(&self, sregs: &SystemRegisters) -> bool {
        (sregs.cr0 & cr0::PG) != 0 && (sregs.cr0 & cr0::PE) != 0
    }

    /// Check if we're in 64-bit long mode.
    #[inline(always)]
    fn long_mode(&self, sregs: &SystemRegisters) -> bool {
        (sregs.efer & efer::LMA) != 0 && (sregs.efer & efer::LME) != 0
    }

    /// Check whether a linear address is in canonical form.
    ///
    /// With 4-level paging the linear address is 48 bits, so bits 63:48 must be
    /// a sign-extension of bit 47. RAX only implements 4-level paging (see
    /// `translate_slow`), so the canonical boundary is fixed at bit 47. (Under
    /// 5-level paging / LA57 it would move to bit 56.)
    #[inline(always)]
    fn is_canonical(vaddr: u64) -> bool {
        // Replicate bit 47 across bits 63:48 via an arithmetic shift; if the
        // result is unchanged the address was already canonical.
        ((vaddr as i64) << 16 >> 16) as u64 == vaddr
    }

    /// Compute TLB index from virtual address (uses bits that vary most)
    #[inline(always)]
    fn tlb_index(vaddr: u64) -> usize {
        ((vaddr >> 12) as usize) & TLB_MASK
    }

    /// Flush entire TLB in O(1) by advancing the generation counter.
    #[inline(always)]
    pub fn flush_tlb(&mut self) {
        self.tlb_generation = self.tlb_generation.wrapping_add(1);
        if self.tlb_generation == 0 {
            self.tlb.fill(TlbEntry::default());
            #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
            {
                self.fetch_page = Default::default();
            }
            self.tlb_generation = 1;
        }
        #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
        self.flush_jit_fast_tlb();
    }

    /// Clear populated inline JIT read/write fast-TLB tables.
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    #[inline(always)]
    pub(super) fn flush_jit_fast_tlb(&mut self) {
        if self.jit_fast_tlb_read_populated {
            self.jit_read_tlb.fill(JitFastTlbEntry::default());
            self.jit_fast_tlb_read_populated = false;
        }
        if self.jit_fast_tlb_write_populated {
            self.jit_write_tlb.fill(JitFastTlbEntry::default());
            self.jit_fast_tlb_write_populated = false;
        }
    }

    /// Exact bijective paging/protection context key for the inline JIT fast-TLB.
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    #[inline(always)]
    fn compute_jit_fast_tlb_context(
        sregs: &SystemRegisters,
        rflags: u64,
        pkru: u32,
        has_flat: bool,
    ) -> (u64, u64) {
        let cpl = u64::from(sregs.cs.selector & 3);
        let wp = (sregs.cr0 >> 16) & 1;
        let pg = (sregs.cr0 >> 31) & 1;
        let pe = sregs.cr0 & 1;
        let pae = (sregs.cr4 >> 5) & 1;
        let pse = (sregs.cr4 >> 4) & 1;
        let smep = (sregs.cr4 >> 20) & 1;
        let smap = (sregs.cr4 >> 21) & 1;
        let pke = (sregs.cr4 >> 22) & 1;
        let ac = if smap != 0 { (rflags >> 18) & 1 } else { 0 };
        let pkru_eff = if pke != 0 { u64::from(pkru) } else { 0 };
        let lma = (sregs.efer >> 10) & 1;
        let lme = (sregs.efer >> 8) & 1;
        let nxe = (sregs.efer >> 11) & 1;
        let ctx = cpl
            | (wp << 2)
            | (pg << 3)
            | (pe << 4)
            | (pae << 5)
            | (pse << 6)
            | (smep << 7)
            | (smap << 8)
            | (pke << 9)
            | (ac << 10)
            | (lma << 11)
            | (lme << 12)
            | (nxe << 13)
            | (u64::from(has_flat) << 14)
            | (pkru_eff << 32);
        (sregs.cr3, ctx)
    }

    /// Ensure `jit_{read,write}_tlb` match the current paging/privilege/AC/PKRU
    /// context, flushing them if any control bit changed.
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    #[inline(always)]
    pub(super) fn sync_jit_fast_tlb_context(
        &mut self,
        sregs: &SystemRegisters,
        rflags: u64,
        pkru: u32,
    ) {
        let (cr3, ctx) =
            Self::compute_jit_fast_tlb_context(sregs, rflags, pkru, self.flat.is_some());
        if cr3 != self.jit_fast_tlb_cr3 || ctx != self.jit_fast_tlb_ctx {
            self.flush_jit_fast_tlb();
            self.jit_fast_tlb_cr3 = cr3;
            self.jit_fast_tlb_ctx = ctx;
        }
    }

    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    #[inline(always)]
    pub(super) fn jit_read_tlb_ptr(&self) -> u64 {
        self.jit_read_tlb.as_ptr() as u64
    }

    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    #[inline(always)]
    pub(super) fn jit_write_tlb_ptr(&self) -> u64 {
        self.jit_write_tlb.as_ptr() as u64
    }

    /// Populate one 4 KiB plain-RAM page into `jit_read_tlb` after a verified
    /// translation. Requires the entire 4 KiB physical page to reside in
    /// contiguous non-MMIO RAM (`ram_ptr::<4096>` or `FlatTranslation::jit_ram_page_host_ptr`).
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    #[inline(always)]
    pub(super) fn populate_jit_read_tlb(&mut self, vaddr: u64, paddr: u64) {
        if self.mem_rec_on
            || self.protection.is_implicit()
            || crate::observability::memtrace::is_active()
        {
            return;
        }
        let page_vaddr = vaddr & !0xFFF;
        let host_page = if let Some(ref flat) = self.flat {
            match flat.jit_ram_page_host_ptr(page_vaddr, false) {
                Some(ptr) => ptr as u64,
                None => return,
            }
        } else {
            if self.user_tables.is_some() {
                return;
            }
            let page_paddr = paddr & !0xFFF;
            match self.ram_ptr::<4096>(page_paddr) {
                Some(ptr) => ptr as u64,
                None => return,
            }
        };
        let idx = ((page_vaddr >> 12) as usize) & JIT_FAST_TLB_MASK;
        self.jit_read_tlb[idx] = JitFastTlbEntry {
            tag: page_vaddr,
            addend: host_page.wrapping_sub(page_vaddr),
        };
        self.jit_fast_tlb_read_populated = true;
    }

    /// Populate one 4 KiB plain-RAM, non-code, dirty page into `jit_write_tlb`
    /// after a verified store translation.
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    #[inline(always)]
    pub(super) fn populate_jit_write_tlb(&mut self, vaddr: u64, paddr: u64) {
        if self.mem_rec_on
            || self.protection.is_implicit()
            || self.is_code_page(vaddr)
            || crate::observability::memtrace::is_active()
        {
            return;
        }
        let page_vaddr = vaddr & !0xFFF;
        let host_page = if let Some(ref flat) = self.flat {
            if crate::vm::memory::reservations::write_watches_active() {
                return;
            }
            match flat.jit_ram_page_host_ptr(page_vaddr, true) {
                Some(ptr) => ptr as u64,
                None => return,
            }
        } else {
            if self.user_tables.is_some() {
                return;
            }
            let page_paddr = paddr & !0xFFF;
            match self.ram_write_ptr::<4096>(page_paddr) {
                Some(ptr) => ptr as u64,
                None => return,
            }
        };
        if self.code_pages.is_code_page(host_page as usize)
            || self.memory_domain.has_page_reservation(host_page as usize)
        {
            return;
        }
        let idx = ((page_vaddr >> 12) as usize) & JIT_FAST_TLB_MASK;
        self.jit_write_tlb[idx] = JitFastTlbEntry {
            tag: page_vaddr,
            addend: host_page.wrapping_sub(page_vaddr),
        };
        self.jit_fast_tlb_write_populated = true;
    }

    /// Fast-path 8-byte plain-RAM store via the armed `jit_write_tlb` (used by
    /// `rax_jit_call` to push `return_pc` without a full MMU translation).
    /// Returns `true` iff `[vaddr, vaddr + 7]` fits inside a single cached
    /// writable non-code RAM page and the store succeeded.
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    #[inline(always)]
    pub(super) fn jit_fast_tlb_write_u64(&self, vaddr: u64, val: u64) -> bool {
        if (vaddr & 0xFFF) > 0xFF8 {
            return false;
        }
        let page_vaddr = vaddr & !0xFFF;
        let idx = ((page_vaddr >> 12) as usize) & JIT_FAST_TLB_MASK;
        let entry = self.jit_write_tlb[idx];
        if entry.tag != page_vaddr {
            return false;
        }
        let host_ptr = vaddr.wrapping_add(entry.addend) as *mut u8;
        // SAFETY: `populate_jit_write_tlb` only inserts `entry` when the entire
        // 4 KiB page resides in contiguous writable non-MMIO guest RAM
        // (`ram_write_ptr::<4096>`), and `(vaddr & 0xFFF) <= 0xFF8` guarantees
        // all 8 bytes lie within that page.
        unsafe {
            atomic_ram::write_u64_le_relaxed_ptr(host_ptr, val);
        }
        true
    }

    /// Invalidate TLB entry for a virtual address.
    #[inline]
    pub fn invlpg(&mut self, _vaddr: u64) {
        // Intel permits INVLPG to invalidate additional translations, up to
        // the entire TLB. RAX's direct-mapped cache can contain several entries
        // for distinct 4 KiB subpages of one cached 2 MiB or 1 GiB mapping, so
        // an O(1) generation bump is both exact and essentially free.
        self.flush_tlb();
    }

    /// Translate a virtual address to a physical address.
    #[inline]
    pub fn translate(
        &mut self,
        vaddr: u64,
        access: AccessType,
        sregs: &SystemRegisters,
    ) -> Result<u64> {
        let access = if self.fetch_active && matches!(access, AccessType::Read) {
            AccessType::Execute
        } else {
            access
        };
        // User mode: the installed translation replaces paging. Long mode
        // still requires canonical linear addresses (SDM Vol. 1 §3.3.7.1), and
        // a non-canonical access is #GP(0), never a page fault.
        if let Some(flat) = self.flat.as_deref() {
            if self.long_mode(sregs) && !Self::is_canonical(vaddr) {
                return Err(Error::GeneralProtection { error_code: 0 });
            }
            let kind = match access {
                AccessType::Write => MemoryAccessKind::Write,
                AccessType::Execute => MemoryAccessKind::Fetch,
                AccessType::Read => MemoryAccessKind::Read,
            };
            return flat.translate(vaddr, kind).map_err(Error::from);
        }

        // A mode or page-size change invalidates mappings even when CR3 is
        // unchanged. Observe disabled paging too, so re-enabling cannot reuse
        // translations from before an intervening identity-mapped interval.
        let mode = (sregs.cr0 & cr0::PG)
            | (sregs.cr4 & (cr4::PAE | (1 << 4)))
            | (sregs.efer & (efer::LMA | efer::LME));
        if sregs.cr3 != self.cached_cr3 || mode != self.cached_paging_mode {
            self.flush_tlb();
            self.cached_cr3 = sregs.cr3;
            self.cached_paging_mode = mode;
        }

        // If paging is disabled, virtual = physical
        if !self.paging_enabled(sregs) {
            return Ok(vaddr);
        }

        // Legacy paging translates a 32-bit linear address. Normalize before
        // the TLB lookup so the walk and warm-cache path use the same width.
        let vaddr = if self.long_mode(sregs) {
            vaddr
        } else {
            u64::from(vaddr as u32)
        };

        // In 64-bit (long) mode the CPU validates that a linear address is
        // canonical *before* consulting the paging structures. A data access to
        // a non-canonical address raises #GP(0) (or #SS(0) for stack-segment
        // accesses) — it is never a page fault. Reject it here so the page-table
        // walk never runs on a bogus address and callers surface the correct
        // fault. (Intel SDM Vol. 1 §3.3.7.1 "Canonical Addressing".)
        if self.long_mode(sregs) && !Self::is_canonical(vaddr) {
            return Err(Error::GeneralProtection { error_code: 0 });
        }

        // Recheck current privilege and control state even on a TLB hit.
        // Writes hit directly once the leaf dirty bit has already been set;
        // a clean leaf walks once to set DIRTY and promote the TLB entry.
        let vpn = vaddr >> 12;
        let index = (vpn as usize) & TLB_MASK;
        let entry = &self.tlb[index];
        if entry.generation == self.tlb_generation
            && entry.vpn == vpn
            && (!matches!(access, AccessType::Write) || entry.dirty)
        {
            self.check_paging_access(vaddr, access, sregs, entry)?;
            let offset_mask = (1u64 << entry.page_shift) - 1;
            return Ok(entry.phys_base | (vaddr & offset_mask));
        }

        // TLB miss or first write to a clean page - full page table walk.
        self.translate_slow(vaddr, access, sregs, index, vpn)
    }

    /// Preflight every translated chunk of a write without modifying guest
    /// data. Multi-access architectural operations use this before their first
    /// store so a later translation or unmapped-physical-range failure cannot
    /// expose a partially written frame.
    pub(super) fn preflight_write_range(
        &mut self,
        vaddr: u64,
        len: usize,
        sregs: &SystemRegisters,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        if vaddr.checked_add(len as u64 - 1).is_none() {
            return Err(Error::Emulator(format!(
                "write range wraps the linear-address space at {vaddr:#x}"
            )));
        }
        self.preflight_operand_write(vaddr, len, sregs)
    }

    /// Check the pages and physical backing of one store using the same
    /// address progression as the actual write.
    pub(super) fn preflight_operand_write(
        &mut self,
        vaddr: u64,
        len: usize,
        sregs: &SystemRegisters,
    ) -> Result<()> {
        let mut current = vaddr;
        let mut remaining = len;
        while remaining != 0 {
            let page_remaining = (0x1000 - (current & 0xFFF)) as usize;
            let chunk = remaining.min(page_remaining);
            let paddr = self.translate(current, AccessType::Write, sregs)?;
            self.preflight_write_phys(paddr, chunk)?;
            remaining -= chunk;
            current = crossing_next(vaddr, current, chunk as u64, sregs);
        }
        Ok(())
    }

    fn preflight_write_phys(&self, paddr: u64, size: usize) -> Result<()> {
        let valid = if self.overlaps_ioapic(paddr, size as u64) {
            paddr >= IOAPIC_BASE
                && paddr
                    .checked_add(size as u64)
                    .is_some_and(|end| end <= IOAPIC_BASE + IOAPIC_SIZE)
        } else if self.overlaps_hpet(paddr, size as u64) {
            use crate::devices::hpet::{HPET_BASE, HPET_SIZE};
            paddr >= HPET_BASE
                && paddr
                    .checked_add(size as u64)
                    .is_some_and(|end| end <= HPET_BASE + HPET_SIZE)
        } else {
            Self::is_lapic_addr(paddr)
                || self.in_pci_aperture(paddr)
                || self.in_ram(paddr, size)
                || self.memory.check_range(GuestAddress(paddr), size)
        };
        if !valid {
            return Err(GuestMemoryFault::unmapped(paddr, size, MemoryAccessKind::Write).into());
        }
        Ok(())
    }

    /// Check that an entire translated access resolves to ordinary RAM without
    /// performing the data access. Native helpers that may subsequently deopt
    /// use this fail-closed probe to avoid speculatively touching MMIO and then
    /// repeating a device access during direct replay.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    fn range_is_plain_ram(
        &mut self,
        vaddr: u64,
        len: usize,
        access: AccessType,
        sregs: &SystemRegisters,
    ) -> bool {
        if len == 0 {
            return true;
        }
        if vaddr.checked_add(len as u64 - 1).is_none() {
            return false;
        }

        let mut current = vaddr;
        let mut remaining = len;
        while remaining != 0 {
            let page_remaining = (0x1000 - (current & 0xFFF)) as usize;
            let chunk = remaining.min(page_remaining);
            let Ok(paddr) = self.translate(current, access, sregs) else {
                return false;
            };
            let Some(physical_end) = paddr.checked_add(chunk as u64) else {
                return false;
            };
            let overlaps_lapic = paddr < LAPIC_BASE + LAPIC_SIZE && physical_end > LAPIC_BASE;
            let overlaps_pci = paddr < self.pci_ap_hi && physical_end > self.pci_ap_lo;
            if !self.in_ram(paddr, chunk)
                || overlaps_lapic
                || overlaps_pci
                || self.overlaps_ioapic(paddr, chunk as u64)
                || self.overlaps_hpet(paddr, chunk as u64)
            {
                return false;
            }

            remaining -= chunk;
            if remaining != 0 {
                let Some(next) = current.checked_add(chunk as u64) else {
                    return false;
                };
                current = next;
            }
        }
        true
    }

    /// Read-specific wrapper for native speculative-access admission.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    pub(super) fn read_range_is_plain_ram(
        &mut self,
        vaddr: u64,
        len: usize,
        sregs: &SystemRegisters,
    ) -> bool {
        self.range_is_plain_ram(vaddr, len, AccessType::Read, sregs)
    }

    /// Fused single-translation plain-RAM scalar read for `rax_jit_mem_load`.
    ///
    /// Returns `Some(val)` on a single-page non-MMIO plain-RAM hit with no
    /// memory recording or user-table interception active; returns `None` to
    /// fall back to the general crossing/recording/user-table slow path.
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    #[inline(always)]
    pub(super) fn read_plain_ram_scalar_fast(
        &mut self,
        vaddr: u64,
        size: u32,
        sregs: &SystemRegisters,
        populate_fast_tlb: bool,
    ) -> Option<u64> {
        if self.mem_rec_on
            || self.protection.is_implicit()
            || (self.flat.is_none() && self.user_tables.is_some())
        {
            return None;
        }
        if (vaddr & 0xFFF) + u64::from(size) > 0x1000 {
            return None;
        }
        let paddr = self.translate(vaddr, AccessType::Read, sregs).ok()?;
        let val = match size {
            1 => {
                let ptr = self.ram_ptr::<1>(paddr)?;
                // SAFETY: `ram_ptr::<1>` guarantees `[paddr, paddr + 1)` lies
                // in the contiguous non-MMIO host RAM mapping.
                unsafe { *(ptr as *const u8) as u64 }
            }
            2 => {
                let ptr = self.ram_ptr::<2>(paddr)?;
                // SAFETY: `ram_ptr::<2>` guarantees `[paddr, paddr + 2)` lies
                // in the contiguous non-MMIO host RAM mapping.
                u16::from_le(unsafe { (ptr as *const u16).read_unaligned() }) as u64
            }
            4 => {
                let ptr = self.ram_ptr::<4>(paddr)?;
                // SAFETY: `ram_ptr::<4>` guarantees `[paddr, paddr + 4)` lies
                // in the contiguous non-MMIO host RAM mapping.
                u32::from_le(unsafe { (ptr as *const u32).read_unaligned() }) as u64
            }
            8 => {
                let ptr = self.ram_ptr::<8>(paddr)?;
                // SAFETY: `ram_ptr::<8>` guarantees `[paddr, paddr + 8)` lies
                // in the contiguous non-MMIO host RAM mapping.
                u64::from_le(unsafe { (ptr as *const u64).read_unaligned() })
            }
            _ => return None,
        };
        if populate_fast_tlb && sregs.cs.l {
            self.populate_jit_read_tlb(vaddr, paddr);
        }
        Some(val)
    }

    /// Fused single-translation plain-RAM scalar store for `rax_jit_mem_store`.
    ///
    /// Populates `jit_write_tlb` on a single-page non-code plain-RAM hit in
    /// 64-bit mode when `populate_fast_tlb` is true. Returns `Some(())` on
    /// success, `None` to fall back to the general store path (crossing, MMIO,
    /// code page, write-watch, etc.).
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    #[inline(always)]
    pub(super) fn write_plain_ram_scalar_fast(
        &mut self,
        vaddr: u64,
        value: u64,
        size: u32,
        sregs: &SystemRegisters,
        populate_fast_tlb: bool,
    ) -> Option<()> {
        if self.mem_rec_on
            || self.protection.is_implicit()
            || (self.flat.is_none() && self.user_tables.is_some())
        {
            return None;
        }
        if (vaddr & 0xFFF) + u64::from(size) > 0x1000 {
            return None;
        }
        let paddr = self.translate(vaddr, AccessType::Write, sregs).ok()?;
        match size {
            1 => {
                let ptr = self.ram_write_ptr::<1>(paddr)?;
                // SAFETY: `ram_write_ptr::<1>` guarantees plain non-MMIO RAM
                // with no active write watches.
                unsafe { *(ptr as *mut u8) = value as u8 };
            }
            2 => {
                let ptr = self.ram_write_ptr::<2>(paddr)?;
                // SAFETY: `ram_write_ptr::<2>` guarantees plain non-MMIO RAM
                // with no active write watches.
                unsafe { (ptr as *mut u16).write_unaligned((value as u16).to_le()) };
            }
            4 => {
                let ptr = self.ram_write_ptr::<4>(paddr)?;
                // SAFETY: `ram_write_ptr::<4>` guarantees plain non-MMIO RAM
                // with no active write watches.
                unsafe { (ptr as *mut u32).write_unaligned((value as u32).to_le()) };
            }
            8 => {
                let ptr = self.ram_write_ptr::<8>(paddr)?;
                // SAFETY: `ram_write_ptr::<8>` guarantees plain non-MMIO RAM
                // with no active write watches.
                unsafe { (ptr as *mut u64).write_unaligned(value.to_le()) };
            }
            _ => return None,
        }
        if populate_fast_tlb && sregs.cs.l {
            self.populate_jit_write_tlb(vaddr, paddr);
        }
        Some(())
    }

    /// Supervisor-read wrapper for speculative implicit-system accesses such
    /// as the current TSS I/O-permission bitmap.
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    pub(super) fn read_supervisor_range_is_plain_ram(
        &mut self,
        vaddr: u64,
        len: usize,
        sregs: &SystemRegisters,
    ) -> bool {
        let mut supervisor_sregs = sregs.clone();
        supervisor_sregs.cs.selector &= !3;
        self.implicit_system_access(|mmu| {
            mmu.range_is_plain_ram(vaddr, len, AccessType::Read, &supervisor_sregs)
        })
    }

    /// Write-specific wrapper for native speculative-access admission. This
    /// checks translation permissions as well as excluding MMIO.
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    pub(super) fn write_range_is_plain_ram(
        &mut self,
        vaddr: u64,
        len: usize,
        sregs: &SystemRegisters,
    ) -> bool {
        self.range_is_plain_ram(vaddr, len, AccessType::Write, sregs)
    }

    /// Read bytes from guest memory (virtual address).
    /// Fast path for single-page access, handles page crossing.
    #[inline]
    pub fn read(&mut self, vaddr: u64, buf: &mut [u8], sregs: &SystemRegisters) -> Result<()> {
        let len = buf.len();

        // Fast path: access doesn't cross page boundary
        let page_offset = (vaddr & 0xFFF) as usize;
        if page_offset + len <= 0x1000 {
            let paddr = self.translate(vaddr, AccessType::Read, sregs)?;
            self.read_phys(paddr, buf)?;
        } else {
            // Slow path: handle page boundary crossing
            self.read_crossing(vaddr, buf, sregs)?;
        }
        // Record the access (suppressed during instruction fetch, which is
        // reported once via record_fetch). Zero cost when recording is off.
        if self.mem_rec_on && !self.fetch_active {
            self.record(
                crate::vm::vcpu::MemAccess::Read,
                vaddr,
                len.min(255) as u8,
                Self::le_value(buf),
            );
        }
        Ok(())
    }

    /// Read bytes from guest memory with supervisor privilege.
    /// Used for exception/interrupt delivery where the CPU always accesses
    /// kernel data structures (IDT, TSS, etc.) as supervisor, regardless of CPL.
    #[inline]
    pub fn read_supervisor(
        &mut self,
        vaddr: u64,
        buf: &mut [u8],
        sregs: &SystemRegisters,
    ) -> Result<()> {
        if self.user_table_read(vaddr, buf).is_some() {
            return Ok(());
        }
        // Create a temporary sregs with CPL=0 (supervisor)
        let mut supervisor_sregs = sregs.clone();
        supervisor_sregs.cs.selector &= !0x3; // Clear CPL bits to 0
        self.implicit_system_access(|mmu| mmu.read(vaddr, buf, &supervisor_sregs))
    }

    /// Read a u64 from guest memory with supervisor privilege.
    pub fn read_u64_supervisor(&mut self, vaddr: u64, sregs: &SystemRegisters) -> Result<u64> {
        let mut buf = [0u8; 8];
        self.read_supervisor(vaddr, &mut buf, sregs)?;
        Ok(u64::from_le_bytes(buf))
    }

    /// Write bytes to guest memory with supervisor privilege.
    /// Used for exception/interrupt delivery.
    #[inline]
    pub fn write_supervisor(
        &mut self,
        vaddr: u64,
        buf: &[u8],
        sregs: &SystemRegisters,
    ) -> Result<()> {
        if self.user_table_write(vaddr, buf).is_some() {
            return Ok(());
        }
        let mut supervisor_sregs = sregs.clone();
        supervisor_sregs.cs.selector &= !0x3;
        self.implicit_system_access(|mmu| mmu.write(vaddr, buf, &supervisor_sregs))
    }

    /// Write a u64 to guest memory with supervisor privilege.
    pub fn write_u64_supervisor(
        &mut self,
        vaddr: u64,
        value: u64,
        sregs: &SystemRegisters,
    ) -> Result<()> {
        self.write_supervisor(vaddr, &value.to_le_bytes(), sregs)
    }

    /// Slow path for reads that cross page boundaries
    #[cold]
    fn read_crossing(&mut self, vaddr: u64, buf: &mut [u8], sregs: &SystemRegisters) -> Result<()> {
        let mut offset = 0;
        let mut remaining = buf.len();
        let mut addr = vaddr;

        while remaining > 0 {
            let paddr = self.translate(addr, AccessType::Read, sregs)?;
            let page_offset = (paddr & 0xFFF) as usize;
            let bytes_in_page = std::cmp::min(remaining, 0x1000 - page_offset);

            self.read_phys(paddr, &mut buf[offset..offset + bytes_in_page])?;

            offset += bytes_in_page;
            remaining -= bytes_in_page;
            addr = crossing_next(vaddr, addr, bytes_in_page as u64, sregs);
        }

        Ok(())
    }

    /// Write bytes to guest memory (virtual address).
    /// Fast path for single-page access, handles page crossing.
    #[inline]
    pub fn write(&mut self, vaddr: u64, buf: &[u8], sregs: &SystemRegisters) -> Result<()> {
        self.write_with_progress(vaddr, buf, sregs, &mut 0)
    }

    /// Resume an already issued store after the last committed page chunk.
    pub(super) fn write_with_progress(
        &mut self,
        vaddr: u64,
        buf: &[u8],
        sregs: &SystemRegisters,
        written: &mut usize,
    ) -> Result<()> {
        let len = buf.len();
        self.note_smc(vaddr);
        if len > 1 {
            // A multi-byte write may straddle into the next page.
            self.note_smc(vaddr.wrapping_add(len as u64 - 1));
        }

        // Fast path: access doesn't cross page boundary
        let page_offset = (vaddr & 0xFFF) as usize;
        if page_offset + len <= 0x1000 {
            let paddr = self.translate(vaddr, AccessType::Write, sregs)?;
            self.write_phys(paddr, buf)?;
            *written = len;
        } else {
            // Slow path: handle page boundary crossing
            self.write_crossing(vaddr, buf, sregs, written)?;
        }
        if self.mem_rec_on && !self.fetch_active {
            self.record(
                crate::vm::vcpu::MemAccess::Write,
                vaddr,
                len.min(255) as u8,
                Self::le_value(buf),
            );
        }
        Ok(())
    }

    /// Slow path for writes that cross page boundaries
    #[cold]
    fn write_crossing(
        &mut self,
        vaddr: u64,
        buf: &[u8],
        sregs: &SystemRegisters,
        written: &mut usize,
    ) -> Result<()> {
        // Fault-class exceptions restore the instruction's pre-execution
        // machine state. Preflight every translated physical chunk before the
        // first write so a later page fault or unmapped physical range cannot
        // expose a partially completed ordinary store.
        let mut chunks = Vec::new();
        let mut offset = *written;
        let mut remaining = buf.len() - offset;
        let mut addr = crossing_next(vaddr, vaddr, offset as u64, sregs);

        while remaining > 0 {
            let paddr = self.translate(addr, AccessType::Write, sregs)?;
            let page_offset = (paddr & 0xFFF) as usize;
            let bytes_in_page = std::cmp::min(remaining, 0x1000 - page_offset);
            self.preflight_write_phys(paddr, bytes_in_page)?;
            chunks.push((paddr, offset, bytes_in_page));

            offset += bytes_in_page;
            remaining -= bytes_in_page;
            addr = crossing_next(vaddr, addr, bytes_in_page as u64, sregs);
        }

        for (paddr, offset, bytes_in_page) in chunks {
            self.write_phys(paddr, &buf[offset..offset + bytes_in_page])?;
            *written = offset + bytes_in_page;
        }

        Ok(())
    }

    /// Read a u8 from virtual address.
    #[inline(always)]
    pub fn read_u8(&mut self, vaddr: u64, sregs: &SystemRegisters) -> Result<u8> {
        #[cfg(feature = "profiling")]
        profiling::memory::record_read(1);

        let paddr = self.translate(vaddr, AccessType::Read, sregs)?;
        let v = if let Some(p) = self.ram_ptr::<1>(paddr) {
            // SAFETY: ram_ptr verified [paddr, paddr+1) is in the RAM region and
            // not in MMIO; p is the corresponding host address.
            unsafe { atomic_ram::read_u8_relaxed_ptr(p as *const u8) }
        } else {
            let mut buf = [0u8; 1];
            self.read_phys(paddr, &mut buf)?;
            buf[0]
        };
        self.record(crate::vm::vcpu::MemAccess::Read, vaddr, 1, v as u64);
        Ok(v)
    }

    /// Read a u16 from virtual address.
    #[inline(always)]
    pub fn read_u16(&mut self, vaddr: u64, sregs: &SystemRegisters) -> Result<u16> {
        #[cfg(feature = "profiling")]
        profiling::memory::record_read(2);

        // Fast path if not crossing page boundary
        if (vaddr & 0xFFF) <= 0xFFE {
            let paddr = self.translate(vaddr, AccessType::Read, sregs)?;
            let v = if let Some(p) = self.ram_ptr::<2>(paddr) {
                // SAFETY: ram_ptr verified [paddr, paddr+2) is in-RAM, non-MMIO.
                unsafe { atomic_ram::read_u16_le_relaxed_ptr(p as *const u8) }
            } else {
                let mut buf = [0u8; 2];
                self.read_phys(paddr, &mut buf)?;
                u16::from_le_bytes(buf)
            };
            self.record(crate::vm::vcpu::MemAccess::Read, vaddr, 2, v as u64);
            Ok(v)
        } else {
            let mut buf = [0u8; 2];
            self.read(vaddr, &mut buf, sregs)?;
            Ok(u16::from_le_bytes(buf))
        }
    }

    /// Read a u32 from virtual address.
    #[inline(always)]
    pub fn read_u32(&mut self, vaddr: u64, sregs: &SystemRegisters) -> Result<u32> {
        #[cfg(feature = "profiling")]
        profiling::memory::record_read(4);

        // Fast path if not crossing page boundary
        if (vaddr & 0xFFF) <= 0xFFC {
            let paddr = self.translate(vaddr, AccessType::Read, sregs)?;
            let v = if let Some(p) = self.ram_ptr::<4>(paddr) {
                // SAFETY: ram_ptr verified [paddr, paddr+4) is in-RAM, non-MMIO.
                unsafe { atomic_ram::read_u32_le_relaxed_ptr(p as *const u8) }
            } else {
                let mut buf = [0u8; 4];
                self.read_phys(paddr, &mut buf)?;
                u32::from_le_bytes(buf)
            };
            self.record(crate::vm::vcpu::MemAccess::Read, vaddr, 4, v as u64);
            Ok(v)
        } else {
            let mut buf = [0u8; 4];
            self.read(vaddr, &mut buf, sregs)?;
            Ok(u32::from_le_bytes(buf))
        }
    }

    /// Read a u64 from virtual address.
    #[inline(always)]
    pub fn read_u64(&mut self, vaddr: u64, sregs: &SystemRegisters) -> Result<u64> {
        #[cfg(feature = "profiling")]
        profiling::memory::record_read(8);

        // Fast path if not crossing page boundary
        if (vaddr & 0xFFF) <= 0xFF8 {
            let paddr = self.translate(vaddr, AccessType::Read, sregs)?;
            let v = if let Some(p) = self.ram_ptr::<8>(paddr) {
                // SAFETY: ram_ptr verified [paddr, paddr+8) is in-RAM, non-MMIO.
                unsafe { atomic_ram::read_u64_le_relaxed_ptr(p as *const u8) }
            } else {
                let mut buf = [0u8; 8];
                self.read_phys(paddr, &mut buf)?;
                u64::from_le_bytes(buf)
            };
            self.record(crate::vm::vcpu::MemAccess::Read, vaddr, 8, v);
            Ok(v)
        } else {
            let mut buf = [0u8; 8];
            self.read(vaddr, &mut buf, sregs)?;
            Ok(u64::from_le_bytes(buf))
        }
    }

    /// Read two adjacent qwords through one aligned 16-byte MMU transaction.
    ///
    /// APX POP2 requires a single both-or-neither fault boundary, while the
    /// embedder-facing memory recorder represents values as `u64`. Record the
    /// successful transfer as two logical qword reads so neither value is lost.
    #[inline]
    pub fn read_aligned_u64_pair(
        &mut self,
        vaddr: u64,
        sregs: &SystemRegisters,
    ) -> Result<(u64, u64)> {
        debug_assert_eq!(vaddr & 0xF, 0);
        let mut bytes = [0u8; 16];
        let paddr = self.translate(vaddr, AccessType::Read, sregs)?;
        let paddr_high = paddr.wrapping_add(8);
        if Self::is_lapic_addr(paddr)
            || Self::is_lapic_addr(paddr_high)
            || self.in_pci_aperture(paddr)
            || self.in_pci_aperture(paddr_high)
        {
            // MMIO models expose qword semantics; permission checking has
            // already succeeded for the containing aligned virtual page.
            self.read_phys(paddr, &mut bytes[..8])?;
            self.read_phys(paddr_high, &mut bytes[8..])?;
        } else {
            self.read_phys(paddr, &mut bytes)?;
        }
        let low = u64::from_le_bytes(bytes[..8].try_into().expect("low paired qword"));
        let high = u64::from_le_bytes(bytes[8..].try_into().expect("high paired qword"));
        self.record(crate::vm::vcpu::MemAccess::Read, vaddr, 8, low);
        self.record(
            crate::vm::vcpu::MemAccess::Read,
            vaddr.wrapping_add(8),
            8,
            high,
        );
        Ok((low, high))
    }

    /// Write a u8 to virtual address.
    #[inline(always)]
    pub fn write_u8(&mut self, vaddr: u64, value: u8, sregs: &SystemRegisters) -> Result<()> {
        self.note_smc(vaddr);
        #[cfg(feature = "profiling")]
        profiling::memory::record_write(1);

        let paddr = self.translate(vaddr, AccessType::Write, sregs)?;
        if let Some(p) = self.ram_write_ptr::<1>(paddr) {
            // SAFETY: ram_ptr verified [paddr, paddr+1) is in-RAM, non-MMIO.
            unsafe { atomic_ram::write_u8_relaxed_ptr(p as *mut u8, value) };
            self.memory_domain.notify_host_write(p, 1);
            self.code_pages.notify_write_host(p, 1, self.kick.as_ref());
        } else {
            self.write_phys(paddr, &[value])?;
        }
        self.record(crate::vm::vcpu::MemAccess::Write, vaddr, 1, value as u64);
        Ok(())
    }

    /// Write a u16 to virtual address.
    #[inline(always)]
    pub fn write_u16(&mut self, vaddr: u64, value: u16, sregs: &SystemRegisters) -> Result<()> {
        self.note_smc(vaddr);
        #[cfg(feature = "profiling")]
        profiling::memory::record_write(2);

        if (vaddr & 0xFFF) <= 0xFFE {
            let paddr = self.translate(vaddr, AccessType::Write, sregs)?;
            if let Some(p) = self.ram_write_ptr::<2>(paddr) {
                // SAFETY: ram_ptr verified [paddr, paddr+2) is in-RAM, non-MMIO.
                unsafe { atomic_ram::write_u16_le_relaxed_ptr(p as *mut u8, value) };
                self.memory_domain.notify_host_write(p, 2);
                self.code_pages.notify_write_host(p, 2, self.kick.as_ref());
            } else {
                self.write_phys(paddr, &value.to_le_bytes())?;
            }
            self.record(crate::vm::vcpu::MemAccess::Write, vaddr, 2, value as u64);
            Ok(())
        } else {
            self.write(vaddr, &value.to_le_bytes(), sregs)
        }
    }

    /// Write a u32 to virtual address.
    #[inline(always)]
    pub fn write_u32(&mut self, vaddr: u64, value: u32, sregs: &SystemRegisters) -> Result<()> {
        self.note_smc(vaddr);
        #[cfg(feature = "profiling")]
        profiling::memory::record_write(4);

        if (vaddr & 0xFFF) <= 0xFFC {
            let paddr = self.translate(vaddr, AccessType::Write, sregs)?;
            if let Some(p) = self.ram_write_ptr::<4>(paddr) {
                // SAFETY: ram_ptr verified [paddr, paddr+4) is in-RAM, non-MMIO.
                unsafe { atomic_ram::write_u32_le_relaxed_ptr(p as *mut u8, value) };
                self.memory_domain.notify_host_write(p, 4);
                self.code_pages.notify_write_host(p, 4, self.kick.as_ref());
            } else {
                self.write_phys(paddr, &value.to_le_bytes())?;
            }
            self.record(crate::vm::vcpu::MemAccess::Write, vaddr, 4, value as u64);
            Ok(())
        } else {
            self.write(vaddr, &value.to_le_bytes(), sregs)
        }
    }

    /// Write a u64 to virtual address.
    #[inline(always)]
    pub fn write_u64(&mut self, vaddr: u64, value: u64, sregs: &SystemRegisters) -> Result<()> {
        self.note_smc(vaddr);
        #[cfg(feature = "profiling")]
        profiling::memory::record_write(8);

        if (vaddr & 0xFFF) <= 0xFF8 {
            let paddr = self.translate(vaddr, AccessType::Write, sregs)?;
            if let Some(p) = self.ram_write_ptr::<8>(paddr) {
                // SAFETY: ram_ptr verified [paddr, paddr+8) is in-RAM, non-MMIO.
                unsafe { atomic_ram::write_u64_le_relaxed_ptr(p as *mut u8, value) };
                self.memory_domain.notify_host_write(p, 8);
                self.code_pages.notify_write_host(p, 8, self.kick.as_ref());
            } else {
                self.write_phys(paddr, &value.to_le_bytes())?;
            }
            self.record(crate::vm::vcpu::MemAccess::Write, vaddr, 8, value);
            Ok(())
        } else {
            self.write(vaddr, &value.to_le_bytes(), sregs)
        }
    }

    /// Write two adjacent qwords through one aligned 16-byte MMU transaction.
    ///
    /// The translation and complete physical write precede both logical memory
    /// records. Consequently a fault records and commits neither qword, while a
    /// successful APX PUSH2 remains observable as its two architectural stores.
    #[inline]
    pub fn write_aligned_u64_pair(
        &mut self,
        vaddr: u64,
        low: u64,
        high: u64,
        sregs: &SystemRegisters,
    ) -> Result<()> {
        debug_assert_eq!(vaddr & 0xF, 0);
        self.note_smc(vaddr);
        self.note_smc(vaddr.wrapping_add(15));
        let mut bytes = [0u8; 16];
        bytes[..8].copy_from_slice(&low.to_le_bytes());
        bytes[8..].copy_from_slice(&high.to_le_bytes());
        let paddr = self.translate(vaddr, AccessType::Write, sregs)?;
        let paddr_high = paddr.wrapping_add(8);
        if Self::is_lapic_addr(paddr)
            || Self::is_lapic_addr(paddr_high)
            || self.in_pci_aperture(paddr)
            || self.in_pci_aperture(paddr_high)
        {
            // Preserve the two architectural qword MMIO operations. These
            // device dispatch paths are non-faulting after translation.
            self.write_phys(paddr, &bytes[..8])?;
            self.write_phys(paddr_high, &bytes[8..])?;
        } else {
            self.write_phys(paddr, &bytes)?;
        }
        self.record(crate::vm::vcpu::MemAccess::Write, vaddr, 8, low);
        self.record(
            crate::vm::vcpu::MemAccess::Write,
            vaddr.wrapping_add(8),
            8,
            high,
        );
        Ok(())
    }
}
