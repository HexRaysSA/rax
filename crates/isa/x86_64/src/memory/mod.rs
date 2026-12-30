//! Memory Management Unit - page table translation with TLB caching.

use std::sync::{Arc, Mutex};

use rax_devices_core::pci::PciStub;
use rax_devices_pc::ioapic::{IOAPIC_BASE, IOAPIC_SIZE};

use vm_memory::{GuestAddress, GuestMemory, GuestMemoryMmap};

use rax_core::error::{Error, GuestMemoryFault, MemoryAccessKind, Result};
use rax_core::sync::kick::VcpuKick;
use rax_core::timing;
use rax_memory::FlatTranslation;
use rax_memory::access::MemWatch;
use rax_memory::atomic_ram;
use rax_memory::code_pages::CodePageDirectory;
use rax_memory::log::AccessLog;
use rax_memory::ordering::{self, HostOrdering};
use rax_memory::reservations::MemoryDomain;
use rax_state::snapshot::SystemRegisters;

use super::linear::crossing_next;
use super::privilege;

mod access;
pub(crate) mod area;
mod atomic;
pub(super) mod checkpoint;
mod code;
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
pub(crate) mod elements;
#[cfg(feature = "smir-jit")]
mod fast_tlb;
mod ram;
#[cfg(test)]
mod tests;

mod fault;
mod paging;
mod paging_legacy32;
mod pc_firmware;
mod protection;
mod shared_ioapic;
mod shared_lapic;
mod tlb;

#[cfg(feature = "profiling")]
use rax_observability::profiling;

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
    tpr: rax_devices_pc::lapic::priority::TaskPriority,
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
            tpr: rax_devices_pc::lapic::priority::TaskPriority::new(0),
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
                tracing::debug!(
                    "LAPIC TIMER_ICR write: count={:#x}, lvt_timer={:#x}, divisor={}, masked={}",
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
    pub const PGE: u64 = 1 << 7; // Global pages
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
    /// Valid iff it equals `Mmu::tlb_generation` or, for a global page,
    /// `Mmu::global_generation` (`0` is always invalid).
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

/// Memory Management Unit for address translation with TLB.
pub struct Mmu {
    memory: Arc<GuestMemoryMmap>,
    /// Direct-mapped TLB for 4KB pages (heap-allocated to keep `Mmu` compact).
    tlb: Box<[TlbEntry; TLB_SIZE]>,
    /// Monotonic TLB generation (`>= 1`) enabling O(1) `flush_tlb()`.
    tlb_generation: u64,
    /// Generation of the entries for global pages, which a load of CR3 keeps.
    /// It differs from every value of `tlb_generation`.
    global_generation: u64,
    /// Large pages of which `tlb` holds valid entries.
    large_pages: tlb::LargePages,
    /// Last executable 4 KiB plain-RAM translation. Instruction bytes are
    /// always read again, including on a translation hit.
    #[cfg(feature = "smir-jit")]
    fetch_page: ram::FetchPage,
    /// Comparisons of native code with its source.
    #[cfg(feature = "smir-jit")]
    source_checks: code::SourceChecks,
    /// Monotonic epoch of the code pages (`>= 1`), incremented on `clear_code_pages()`.
    code_page_epoch: u64,
    /// Pages that native code accesses inline.
    #[cfg(feature = "smir-jit")]
    jit_fast_tlb: fast_tlb::FastTlb,
    /// How the host thread keeps plain accesses in total store order.
    host_ordering: HostOrdering,
    /// The owner of the CPU reports changes of the flat translation.
    owner_reports_mappings: bool,
    /// Cached CR3 for detecting context switches
    cached_cr3: u64,
    /// Paging mode/page-size selectors are part of the cached translation context.
    cached_paging_mode: u64,
    /// Derived AC/PKRU and explicit/implicit access context.
    protection: protection::ProtectionState,
    /// Linear pages that have been executed from (code pages).
    /// Used for self-modifying code detection: writes to code pages
    /// require decode cache invalidation.
    linear_code: code::LinearCodePages,
    /// Self-modifying-code journal: page bases (virtual) of code pages written
    /// since the vcpu last drained it. EVERY guest write funnels through the
    /// `write_u*` methods, which record code-page writes here; the vcpu drains
    /// this at each instruction boundary (`step`) and invalidates the decode +
    /// JIT caches for those pages. This is the single, complete SMC choke point
    /// (the old per-handler `check_smc` missed the ~39 sites that call
    /// `write_u*` directly).
    smc_dirty_pages: Vec<u64>,
    /// One while `smc_dirty_pages` has an entry. Native code reads it.
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    native_chain_stop: u64,
    /// Inline LAPIC for emulator (handles MMIO to 0xFEE00000).
    /// Protected by `Mutex` so `Mmu` has no `!Sync` `RefCell`.
    lapic: Mutex<InlineLapic>,
    /// Shared reservation domain & physical code-page SMC directory for this backing.
    memory_domain: Arc<MemoryDomain>,
    code_pages: Arc<CodePageDirectory>,
    /// Where this CPU has native code.
    code_mappings: code::CodeMappings,
    /// Optional owning vCPU's kick handle (excluded from self-originated SMC broadcasts).
    kick: Option<Arc<VcpuKick>>,
    /// Per-vCPU current RIP used for memory-access recording (`MemRecord.rip`),
    /// avoiding process-global `CURRENT_RIP` races across concurrent vCPUs.
    current_rip: u64,
    /// VM-owned controller shared with interrupt delivery and checkpoint capture.
    shared_lapic: Option<Arc<Mutex<rax_devices_pc::lapic::LocalApic>>>,
    shared_priority: Option<rax_devices_pc::lapic::priority::PriorityHandle>,
    shared_ioapic: Option<Arc<Mutex<rax_devices_pc::ioapic::IoApic>>>,
    shared_hpet: Option<Arc<Mutex<rax_devices_pc::hpet::Hpet>>>,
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
    /// Optional real-firmware PC physical memory map (High BIOS ROM, i440FX PAM,
    /// legacy VGA aperture, A20 gate, and invalidation epoch).
    pc_firmware: Option<Arc<rax_devices_core::pc_firmware::PcFirmwareMap>>,
    seen_firmware_epoch: u64,
    /// Per-access memory recording for embedder memory hooks. `false` (the
    /// default) makes every record helper a single predicted-not-taken branch,
    /// so normal execution (and Linux boot) is unaffected. When `true`, each
    /// data load/store and instruction fetch is appended to `mem_rec`, or those
    /// in `mem_watch` if there is one.
    mem_rec_on: bool,
    /// The accesses that somebody observes. Native code leaves an access that
    /// can be one of them to the interpreter.
    mem_watch: Option<Arc<MemWatch>>,
    /// Whether `mem_rec` has got an access in `mem_watch`.
    has_watched_access: bool,
    /// True while servicing an instruction fetch: data-access recording is
    /// suppressed so the fetch is reported once (as a single `Exec` record with
    /// the decoded length) instead of as one or more `Read`s of the fetch
    /// window.
    fetch_active: bool,
    /// Buffer of recorded accesses, drained at each instruction boundary.
    mem_rec: Vec<rax_contracts::MemRecord>,
    /// Complete accesses of single instructions, for an owner that asks for
    /// them.
    access_log: AccessLog,
    /// User-mode linear translation. When installed it replaces paging and
    /// the TLB entirely (see `crate::user_mode`); `None` keeps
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
            global_generation: tlb::GLOBAL_PAGE | 1,
            large_pages: Default::default(),
            #[cfg(feature = "smir-jit")]
            fetch_page: Default::default(),
            #[cfg(feature = "smir-jit")]
            source_checks: Default::default(),
            code_page_epoch: 1,
            #[cfg(feature = "smir-jit")]
            jit_fast_tlb: Default::default(),
            host_ordering: HostOrdering::Relaxed,
            owner_reports_mappings: false,
            cached_cr3: 0,
            cached_paging_mode: u64::MAX,
            protection: Default::default(),
            linear_code: Default::default(),
            smc_dirty_pages: Vec::new(),
            #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
            native_chain_stop: 0,
            lapic: Mutex::new(InlineLapic::new()),
            memory_domain,
            code_pages,
            code_mappings: Default::default(),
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
            pc_firmware: None,
            seen_firmware_epoch: 0,
            mem_rec_on: false,
            mem_watch: None,
            has_watched_access: false,
            fetch_active: false,
            mem_rec: Vec::new(),
            access_log: AccessLog::default(),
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

    /// See [`X86_64Vcpu::set_owner_reports_mappings`](crate::cpu::X86_64Vcpu::set_owner_reports_mappings).
    pub(crate) fn set_owner_reports_mappings(&mut self, reports: bool) {
        self.owner_reports_mappings = reports;
        self.flush_tlb();
    }

    #[inline(always)]
    pub(crate) fn owner_reports_mappings(&self) -> bool {
        self.owner_reports_mappings
    }

    /// Forget the translations of user code before it runs, unless its owner
    /// reports changes. System calls change mappings between two runs.
    #[inline]
    pub(crate) fn begin_user_run(&mut self) {
        if self.flat.is_some() && !self.owner_reports_mappings {
            self.flush_tlb();
        }
    }

    /// Adopt the ordering that the calling host thread needs. A CPU can move to
    /// another thread between two runs.
    pub(crate) fn adopt_host_ordering(&mut self) {
        self.host_ordering = ordering::current();
    }

    pub(crate) fn host_ordering(&self) -> HostOrdering {
        self.host_ordering
    }

    #[cfg(all(test, feature = "smir-jit", target_arch = "aarch64"))]
    pub(crate) fn set_host_ordering(&mut self, ordering: HostOrdering) {
        self.host_ordering = ordering;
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
        self.mem_watch = None;
        self.has_watched_access = false;
        if on {
            #[cfg(feature = "smir-jit")]
            self.flush_jit_fast_tlb();
        } else {
            self.mem_rec.clear();
            self.mem_rec.shrink_to_fit();
        }
    }

    /// Record only the accesses in `watch`.
    pub(crate) fn set_mem_watch(&mut self, watch: &Arc<MemWatch>) {
        if self.mem_rec_on && self.mem_watch.as_ref() == Some(watch) {
            return;
        }
        self.set_mem_recording(true);
        self.mem_watch = Some(Arc::clone(watch));
    }

    /// Whether an access in the current watch has happened since the last call
    /// of [`Self::drain_mem_records`].
    #[inline(always)]
    pub(super) fn has_watched_access(&self) -> bool {
        self.has_watched_access
    }

    /// Whether every access has to be recorded.
    #[inline(always)]
    pub(super) fn records_everything(&self) -> bool {
        self.mem_rec_on && self.mem_watch.is_none()
    }

    /// Whether a load or store of some of the `len` bytes at `vaddr` has to be
    /// recorded.
    #[cfg(feature = "smir-jit")]
    #[inline(always)]
    fn observes_data(&self, vaddr: u64, len: u64) -> bool {
        self.mem_rec_on
            && self.mem_watch.as_ref().is_none_or(|watch| {
                watch.has_data_in(vaddr, vaddr.saturating_add(len.saturating_sub(1)))
            })
    }

    /// Whether the watch has some of the `len` bytes at `vaddr`. Native code
    /// leaves the access to the interpreter, which records it, and the run ends
    /// behind the instruction.
    #[cfg(feature = "smir-jit")]
    #[inline(always)]
    pub(super) fn is_watched(&self, vaddr: u64, len: u64) -> bool {
        self.mem_watch.is_some() && self.observes_data(vaddr, len)
    }

    /// Whether an instruction fetch in the page of `vaddr` can have to be
    /// recorded.
    #[cfg(feature = "smir-jit")]
    #[inline(always)]
    fn observes_fetches(&self, vaddr: u64) -> bool {
        self.mem_rec_on
            && self
                .mem_watch
                .as_ref()
                .is_none_or(|watch| watch.has_fetches_in_page(vaddr & !0xfff))
    }

    /// Move all buffered access records into `out`.
    pub fn drain_mem_records(&mut self, out: &mut Vec<rax_contracts::MemRecord>) {
        self.has_watched_access = false;
        out.append(&mut self.mem_rec);
    }

    /// Snapshot and restore the buffered embedder-visible access stream around
    /// a speculative native helper. A failed helper is replayed by the direct
    /// interpreter, so its discarded RAM probes must not be reported twice.
    #[cfg(feature = "smir-jit")]
    #[inline]
    pub(super) fn mem_record_checkpoint(&self) -> usize {
        self.mem_rec.len()
    }

    #[cfg(feature = "smir-jit")]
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

    /// Whether an access has to be recorded, which ends the run if it is in the
    /// watch.
    fn admits_record(&mut self, access: rax_contracts::MemAccess, addr: u64) -> bool {
        let Some(watch) = &self.mem_watch else {
            return true;
        };
        let is_watched = watch.records(access, addr);
        self.has_watched_access |= is_watched;
        is_watched
    }

    /// Records a data read/write of at most eight bytes. Gated on
    /// [`Self::observes_accesses`]; suppressed during a fetch (the fetch is
    /// recorded separately via [`Mmu::record_fetch`]).
    #[inline]
    fn record(&mut self, access: rax_contracts::MemAccess, addr: u64, size: u8, value: u64) {
        if self.observes_accesses() && !self.fetch_active {
            if self.access_log.is_on() {
                let is_write = access == rax_contracts::MemAccess::Write;
                self.access_log.word(is_write, addr, size, value);
            }
            self.add_record(access, addr, size, value);
        }
    }

    /// [`Self::record`] for a data read/write of any size.
    #[inline]
    fn record_bytes(&mut self, access: rax_contracts::MemAccess, addr: u64, bytes: &[u8]) {
        if self.observes_accesses() && !self.fetch_active {
            if self.access_log.is_on() {
                let is_write = access == rax_contracts::MemAccess::Write;
                self.access_log.add(is_write, addr, bytes);
            }
            let size = bytes.len().min(255) as u8;
            self.add_record(access, addr, size, Self::le_value(bytes));
        }
    }

    /// Adds an access to the log that has bypassed [`Self::record_bytes`].
    /// [`Self::mem_rec_on`] does not allow such an access.
    #[inline]
    pub(super) fn log_block(&mut self, is_write: bool, addr: u64, bytes: &[u8]) {
        if self.access_log.is_on() {
            self.access_log.add(is_write, addr, bytes);
        }
    }

    fn add_record(&mut self, access: rax_contracts::MemAccess, addr: u64, size: u8, value: u64) {
        if self.mem_rec_on && self.admits_record(access, addr) {
            self.mem_rec.push(rax_contracts::MemRecord {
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
        if self.mem_rec_on && self.admits_record(rax_contracts::MemAccess::Exec, addr) {
            self.mem_rec.push(rax_contracts::MemRecord {
                access: rax_contracts::MemAccess::Exec,
                addr,
                size,
                value: 0,
                rip: addr,
            });
        }
    }

    /// Returns true when access recording is active. Its records hold at most
    /// eight bytes.
    #[inline]
    pub(super) fn mem_rec_on(&self) -> bool {
        self.mem_rec_on
    }

    /// Whether each access has to happen on its own because somebody observes
    /// it (hot-path guard helper).
    #[inline(always)]
    pub(super) fn observes_accesses(&self) -> bool {
        self.mem_rec_on | self.access_log.is_on()
    }

    /// The log of the accesses of single instructions.
    #[inline(always)]
    pub(super) fn access_log(&mut self) -> &mut AccessLog {
        &mut self.access_log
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
        self.refresh_ram_fast_limit();
        #[cfg(feature = "smir-jit")]
        self.flush_jit_fast_tlb();
    }

    /// True when `paddr` falls in the PCI MMIO aperture. Trivially false (one
    /// compare against `u64::MAX`) when no PCI devices are attached.
    #[inline(always)]
    fn in_pci_aperture(&self, paddr: u64) -> bool {
        paddr >= self.pci_ap_lo && paddr < self.pci_ap_hi
    }

    /// True when `[paddr, paddr + size)` overlaps the PCI MMIO aperture.
    #[inline(always)]
    pub(super) fn overlaps_pci_aperture(&self, paddr: u64, size: u64) -> bool {
        self.pci_ap_lo < self.pci_ap_hi
            && size != 0
            && paddr < self.pci_ap_hi
            && paddr
                .checked_add(size)
                .is_none_or(|end| end > self.pci_ap_lo)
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

    /// O(1) execute-permission cache key `(tlb_generation, cr3, exec_ctx)` for
    /// cached JIT region source-page verification. Returns `None` when memory
    /// recording, implicit supervisor accesses, or standalone `user_tables`
    /// require per-entry checks. Under flat translation (`self.flat`),
    /// `run_loop`, `run_retirement_budget` and `step_insns` bump `tlb_generation`
    /// via `flush_tlb()` on every slice entry, so execute permissions remain
    /// invariant within one synchronous user-mode slice.
    #[cfg(feature = "smir-jit")]
    #[inline(always)]
    pub(super) fn jit_exec_validation_key(
        &self,
        sregs: &SystemRegisters,
    ) -> Option<(u64, u64, u64)> {
        if self.records_everything()
            || self.protection.is_implicit()
            || (self.flat.is_none() && self.user_tables.is_some())
        {
            return None;
        }
        // These control bits occupy disjoint positions in their architectural
        // registers. Bits 1 and 2 are free for CPL, bit 3 for flat mode, and
        // the upper half for the comparisons of the source.
        let ctx = self.source_checks.key()
            | (sregs.cr0 & (cr0::PE | cr0::WP | cr0::PG))
            | (sregs.cr4 & ((1 << 4) | cr4::PAE | (1 << 20) | (1 << 21)))
            | (sregs.efer & (efer::LME | efer::LMA | (1 << 11)))
            | (u64::from(privilege::cpl(sregs)) << 1)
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
            | (sregs.cr4 & (cr4::PAE | cr4::PGE | (1 << 4)))
            | (sregs.efer & (efer::LMA | efer::LME));
        if mode != self.cached_paging_mode {
            self.flush_tlb();
            self.cached_paging_mode = mode;
            self.cached_cr3 = sregs.cr3;
        } else if sregs.cr3 != self.cached_cr3 {
            self.flush_tlb_of_address_space();
            self.cached_cr3 = sregs.cr3;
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
        // On a cached permission denial, evict and re-walk the page tables so
        // permission relaxations performed without INVLPG (such as clearing NX
        // or setting R/W/U/S, Intel SDM Vol. 3A §4.10.4.3) are observed instead
        // of causing a permanent spurious #PF loop.
        let vpn = vaddr >> 12;
        let index = (vpn as usize) & TLB_MASK;
        let entry = &self.tlb[index];
        if (entry.generation == self.tlb_generation || entry.generation == self.global_generation)
            && entry.vpn == vpn
            && (!matches!(access, AccessType::Write) || entry.dirty)
        {
            if self
                .check_paging_access(vaddr, access, sregs, entry)
                .is_ok()
            {
                let offset_mask = (1u64 << entry.page_shift) - 1;
                return Ok(entry.phys_base | (vaddr & offset_mask));
            }
            self.tlb[index] = TlbEntry::default();
        }

        // TLB miss, first write to a clean page, or cached permission denial.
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
            use rax_devices_pc::hpet::{HPET_BASE, HPET_SIZE};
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
    /// repeating a device access during direct replay. Handlers that can leave
    /// an instruction to the evaluation of its lifted operations use it for the
    /// same reason.
    ///
    /// An access that might raise #AC is refused too. The size does not tell the
    /// alignment of every operand, so the strictest one with that size decides.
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
        #[cfg(feature = "smir-jit")]
        if self.is_watched(vaddr, len as u64) {
            return false;
        }
        let alignment = len.min(8).next_power_of_two() as u64;
        let kind = MemoryAccessKind::Read;
        if self.check_alignment(vaddr, alignment, kind, sregs).is_err() {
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
            #[cfg(feature = "smir-jit")]
            if matches!(access, AccessType::Write)
                && self.has_own_code(self.ram_host_base + paddr as usize)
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

    /// Read-specific wrapper for speculative-access admission.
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
    #[cfg(feature = "smir-jit")]
    #[inline(always)]
    pub(super) fn read_plain_ram_scalar_fast(
        &mut self,
        vaddr: u64,
        size: u32,
        sregs: &SystemRegisters,
        populate_fast_tlb: bool,
    ) -> Option<u64> {
        if self.observes_data(vaddr, u64::from(size))
            || self.protection.is_implicit()
            || (self.flat.is_none() && self.user_tables.is_some())
        {
            return None;
        }
        if (vaddr & 0xFFF) + u64::from(size) > 0x1000 {
            return None;
        }
        self.check_alignment(vaddr, size.into(), MemoryAccessKind::Read, sregs)
            .ok()?;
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
        if populate_fast_tlb {
            self.populate_jit_read_tlb(vaddr, paddr);
        }
        Some(val)
    }

    /// Fused single-translation plain-RAM scalar store for `rax_jit_mem_store`.
    ///
    /// Populates `jit_write_tlb` on a single-page non-code plain-RAM hit
    /// when `populate_fast_tlb` is true. Returns `Some(())` on
    /// success, `None` to fall back to the general store path (crossing, MMIO,
    /// write-watch, code of this vCPU, etc.). The store reports itself to other
    /// vCPUs that translated the page.
    #[cfg(feature = "smir-jit")]
    #[inline(always)]
    pub(super) fn write_plain_ram_scalar_fast(
        &mut self,
        vaddr: u64,
        value: u64,
        size: u32,
        sregs: &SystemRegisters,
        populate_fast_tlb: bool,
    ) -> Option<()> {
        if self.observes_data(vaddr, u64::from(size))
            || self.protection.is_implicit()
            || (self.flat.is_none() && self.user_tables.is_some())
        {
            return None;
        }
        if (vaddr & 0xFFF) + u64::from(size) > 0x1000 {
            return None;
        }
        self.check_alignment(vaddr, size.into(), MemoryAccessKind::Write, sregs)
            .ok()?;
        let paddr = self.translate(vaddr, AccessType::Write, sregs).ok()?;
        let host = match size {
            1 => self.ram_write_ptr::<1>(paddr),
            2 => self.ram_write_ptr::<2>(paddr),
            4 => self.ram_write_ptr::<4>(paddr),
            8 => self.ram_write_ptr::<8>(paddr),
            _ => None,
        }?;
        if self.has_own_code(host) {
            return None;
        }
        // SAFETY: `ram_write_ptr` guarantees `size` bytes of plain non-MMIO RAM
        // with no active write watches.
        unsafe {
            match size {
                1 => *(host as *mut u8) = value as u8,
                2 => (host as *mut u16).write_unaligned((value as u16).to_le()),
                4 => (host as *mut u32).write_unaligned((value as u32).to_le()),
                _ => (host as *mut u64).write_unaligned(value.to_le()),
            }
        }
        self.memory_domain.notify_host_write(host, size as usize);
        self.notify_code_write(host, size as usize);
        if populate_fast_tlb {
            self.populate_jit_write_tlb(vaddr, paddr);
        }
        Some(())
    }

    /// Supervisor-read wrapper for speculative implicit-system accesses such
    /// as the current TSS I/O-permission bitmap.
    #[cfg(feature = "smir-jit")]
    pub(super) fn read_supervisor_range_is_plain_ram(
        &mut self,
        vaddr: u64,
        len: usize,
        sregs: &SystemRegisters,
    ) -> bool {
        let supervisor_sregs = privilege::supervisor(sregs);
        self.implicit_system_access(|mmu| {
            mmu.range_is_plain_ram(vaddr, len, AccessType::Read, &supervisor_sregs)
        })
    }

    /// Write-specific wrapper for speculative-access admission. This checks
    /// translation permissions as well as excluding MMIO and pages with native
    /// code of this vCPU.
    pub(super) fn write_range_is_plain_ram(
        &mut self,
        vaddr: u64,
        len: usize,
        sregs: &SystemRegisters,
    ) -> bool {
        self.range_is_plain_ram(vaddr, len, AccessType::Write, sregs)
    }
}
