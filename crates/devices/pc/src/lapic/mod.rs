//! Local APIC (Local Advanced Programmable Interrupt Controller) emulation.
//!
//! The x86-64 Local APIC provides:
//! - Per-CPU interrupt handling
//! - Timer functionality (one-shot, periodic, TSC-deadline modes)
//! - Inter-Processor Interrupts (IPI)
//! - Local interrupt sources (LINT0, LINT1, error, thermal, PMC)
//!
//! MMIO region: 0xFEE00000 - 0xFEE00FFF (4KB)

use rax_core::time::Instant;
use rax_core::timing::LAPIC_TIMER_FREQ_HZ;
use rax_devices_core::bus::{MmioDevice, MmioRmwOp};

mod timer_clock;
pub mod tsc_deadline;
use serde::{Deserialize, Serialize};
use timer_clock::TimerClock;

/// LAPIC base address (fixed for x86-64)
pub const LAPIC_BASE: u64 = 0xFEE00000;
/// LAPIC region size
pub const LAPIC_SIZE: u64 = 0x1000;

// Register offsets (byte offsets from LAPIC_BASE)
const LAPIC_ID: u64 = 0x020;
const LAPIC_VERSION: u64 = 0x030;
const LAPIC_TPR: u64 = 0x080; // Task Priority Register
const LAPIC_APR: u64 = 0x090; // Arbitration Priority Register
const LAPIC_PPR: u64 = 0x0A0; // Processor Priority Register
const LAPIC_EOI: u64 = 0x0B0; // End of Interrupt
const LAPIC_RRD: u64 = 0x0C0; // Remote Read Register
const LAPIC_LDR: u64 = 0x0D0; // Logical Destination Register
const LAPIC_DFR: u64 = 0x0E0; // Destination Format Register
const LAPIC_SVR: u64 = 0x0F0; // Spurious Interrupt Vector Register
const LAPIC_ISR_BASE: u64 = 0x100; // In-Service Register (8 x 32-bit)
const LAPIC_TMR_BASE: u64 = 0x180; // Trigger Mode Register (8 x 32-bit)
const LAPIC_IRR_BASE: u64 = 0x200; // Interrupt Request Register (8 x 32-bit)
const LAPIC_ESR: u64 = 0x280; // Error Status Register
const LAPIC_ICR_LOW: u64 = 0x300; // Interrupt Command Register (low)
const LAPIC_ICR_HIGH: u64 = 0x310; // Interrupt Command Register (high)
const LAPIC_LVT_TIMER: u64 = 0x320; // LVT Timer Register
const LAPIC_LVT_THERMAL: u64 = 0x330; // LVT Thermal Sensor Register
const LAPIC_LVT_PMC: u64 = 0x340; // LVT Performance Counter Register
const LAPIC_LVT_LINT0: u64 = 0x350; // LVT LINT0 Register
const LAPIC_LVT_LINT1: u64 = 0x360; // LVT LINT1 Register
const LAPIC_LVT_ERROR: u64 = 0x370; // LVT Error Register
const LAPIC_TIMER_ICR: u64 = 0x380; // Timer Initial Count Register
const LAPIC_TIMER_CCR: u64 = 0x390; // Timer Current Count Register
const LAPIC_TIMER_DCR: u64 = 0x3E0; // Timer Divide Configuration Register

// LVT entry bits
const LVT_MASK: u32 = 1 << 16; // Interrupt masked
const LVT_TIMER_MODE_SHIFT: u32 = 17;
const LVT_TIMER_MODE_MASK: u32 = 0x3 << LVT_TIMER_MODE_SHIFT;

// Timer modes
const TIMER_MODE_ONESHOT: u32 = 0;
const TIMER_MODE_PERIODIC: u32 = 1;
const TIMER_MODE_TSC_DEADLINE: u32 = 2;

// SVR bits
const SVR_APIC_ENABLED: u32 = 1 << 8;

// ICR (Interrupt Command Register) field definitions
const ICR_VECTOR_MASK: u64 = 0xFF;
const ICR_DELIVERY_MODE_SHIFT: u64 = 8;
const ICR_DELIVERY_MODE_MASK: u64 = 0x7 << ICR_DELIVERY_MODE_SHIFT;
const ICR_DEST_MODE_LOGICAL: u64 = 1 << 11;
const ICR_DELIVERY_STATUS: u64 = 1 << 12; // Read-only, 0 = idle, 1 = pending
const ICR_LEVEL_ASSERT: u64 = 1 << 14;
const ICR_TRIGGER_LEVEL: u64 = 1 << 15;
const ICR_DEST_SHORTHAND_SHIFT: u64 = 18;
const ICR_DEST_SHORTHAND_MASK: u64 = 0x3 << ICR_DEST_SHORTHAND_SHIFT;
const ICR_DEST_FIELD_SHIFT: u64 = 56; // Bits 56-63 (in full 64-bit ICR)

// ICR Delivery Modes
const DELIVERY_MODE_FIXED: u64 = 0;
const DELIVERY_MODE_LOWEST_PRIORITY: u64 = 1;
const DELIVERY_MODE_SMI: u64 = 2;
const DELIVERY_MODE_NMI: u64 = 4;
const DELIVERY_MODE_INIT: u64 = 5;
const DELIVERY_MODE_SIPI: u64 = 6; // Start-up IPI

// ICR Destination Shorthands
const DEST_SHORTHAND_NONE: u64 = 0;
const DEST_SHORTHAND_SELF: u64 = 1;
const DEST_SHORTHAND_ALL_INCLUDING_SELF: u64 = 2;
const DEST_SHORTHAND_ALL_EXCLUDING_SELF: u64 = 3;

/// Represents an IPI request that needs to be delivered
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum IpiRequest {
    /// Fixed interrupt delivery - deliver vector to target CPU(s)
    Fixed { vector: u8, target: IpiTarget },
    /// Lowest priority - deliver to CPU with lowest priority (treated as Fixed for single CPU)
    LowestPriority { vector: u8, target: IpiTarget },
    /// Non-maskable interrupt
    Nmi { target: IpiTarget },
    /// System management interrupt
    Smi { target: IpiTarget },
    /// INIT - reset target CPU to wait-for-SIPI state
    Init { target: IpiTarget },
    /// Start-up IPI - start target CPU at specified vector * 0x1000
    Sipi { vector: u8, target: IpiTarget },
}

impl IpiRequest {
    pub fn target(&self) -> &IpiTarget {
        match self {
            Self::Fixed { target, .. }
            | Self::LowestPriority { target, .. }
            | Self::Nmi { target }
            | Self::Smi { target }
            | Self::Init { target }
            | Self::Sipi { target, .. } => target,
        }
    }
}

/// Target specification for an IPI
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum IpiTarget {
    /// Send to self only
    ToSelf,
    /// Send to all CPUs including self
    AllIncludingSelf,
    /// Send to all CPUs excluding self
    AllExcludingSelf,
    /// Send to specific CPU by physical APIC ID
    Physical(u8),
    /// Send to CPUs matching logical destination
    Logical { destination: u8 },
}

#[derive(Clone, Serialize, Deserialize)]
pub struct LocalApic {
    /// LAPIC ID (usually matches CPU ID)
    id: u32,
    /// LAPIC Version register
    version: u32,
    /// Task Priority Register
    tpr: priority::TaskPriority,
    /// Logical Destination Register
    ldr: u32,
    /// Destination Format Register
    dfr: u32,
    /// Spurious Interrupt Vector Register
    svr: u32,
    /// In-Service Register (256 bits = 8 x 32-bit words)
    isr: [u32; 8],
    /// Trigger Mode Register (256 bits = 8 x 32-bit words)
    tmr: [u32; 8],
    /// Interrupt Request Register (256 bits = 8 x 32-bit words)
    irr: [u32; 8],
    /// Error Status Register
    esr: u32,
    /// Interrupt Command Register (64-bit)
    icr: u64,
    /// LVT Timer Register
    lvt_timer: tsc_deadline::TimerLvt,
    /// LVT Thermal Sensor Register
    lvt_thermal: u32,
    /// LVT Performance Counter Register
    lvt_pmc: u32,
    /// LVT LINT0 Register
    lvt_lint0: u32,
    /// LVT LINT1 Register
    lvt_lint1: u32,
    /// LVT Error Register
    lvt_error: u32,
    /// Timer Initial Count Register
    timer_initial_count: u32,
    /// Timer Current Count (computed dynamically)
    timer_current_count: u32,
    /// Timer Divide Configuration Register
    timer_divide_config: u32,
    /// Timestamp when timer was started. Transient host wall-clock state — not
    /// part of the persisted device state; re-armed lazily after restore.
    #[serde(skip)]
    timer_start: Option<Instant>,
    /// Runtime clock binding; complete checkpoints carry relative timer age.
    #[serde(skip)]
    timer_clock: TimerClock,
    #[serde(skip)]
    timer_elapsed_base_nanos: u128,
    /// Pending timer interrupt
    timer_pending: bool,
    /// Pending IPI request (for VMM to process)
    pending_ipi: Option<IpiRequest>,
    /// Coordinator-owned outgoing messages. Base legacy codecs remain stable;
    /// the execution checkpoint section carries this complete FIFO explicitly.
    #[serde(skip)]
    pending_ipis: std::collections::VecDeque<IpiRequest>,
    /// Broadcasts emitted by completed level EOIs. The coordinator transfers
    /// them to external controllers; complete execution checkpoints own them.
    #[serde(skip)]
    pending_eois: std::collections::VecDeque<u8>,
    #[serde(skip)]
    coordinated_ipis: bool,
    /// Pending NMI to deliver
    nmi_pending: bool,
}

impl LocalApic {
    pub fn new(apic_id: u32) -> Self {
        // Configure for virtual wire mode (what BIOS would normally do):
        // - APIC enabled (SVR bit 8 = 1)
        // - LINT0 configured for ExtInt mode (delivery mode 7 = external interrupt)
        // - LINT1 configured for NMI (delivery mode 4)
        //
        // LINT0 value: delivery_mode=7 (ExtInt), not masked = 0x700
        // LINT1 value: delivery_mode=4 (NMI), not masked = 0x400
        LocalApic {
            id: apic_id << 24, // ID is in bits 24-31
            // Version: bits 0-7 = version (0x14 = modern APIC)
            // bits 16-23 = max LVT entry (6 entries = 0x05)
            version: 0x00050014,
            tpr: priority::TaskPriority::new(0),
            ldr: 0,
            dfr: 0xFFFFFFFF, // Flat model
            svr: 0x1FF,      // APIC enabled (bit 8), spurious vector 0xFF
            isr: [0; 8],
            tmr: [0; 8],
            irr: [0; 8],
            esr: 0,
            icr: 0,
            lvt_timer: tsc_deadline::TimerLvt::new(LVT_MASK),
            lvt_thermal: LVT_MASK,
            lvt_pmc: LVT_MASK,
            lvt_lint0: 0x700, // ExtInt mode, not masked - virtual wire mode
            lvt_lint1: 0x400, // NMI mode, not masked
            lvt_error: LVT_MASK,
            timer_initial_count: 0,
            timer_current_count: 0,
            timer_divide_config: 0,
            timer_start: None,
            timer_clock: TimerClock::selected(rax_core::timing::TimingContext::current()),
            timer_elapsed_base_nanos: 0,
            timer_pending: false,
            pending_ipi: None,
            pending_ipis: Default::default(),
            pending_eois: Default::default(),
            coordinated_ipis: false,
            nmi_pending: false,
        }
    }

    /// Check if APIC is enabled
    pub fn is_enabled(&self) -> bool {
        (self.svr & SVR_APIC_ENABLED) != 0
    }

    pub fn priority_handle(&self) -> priority::PriorityHandle {
        self.tpr.handle()
    }

    pub fn deadline_handle(&self) -> tsc_deadline::Handle {
        self.lvt_timer.handle()
    }

    /// Sample this CPU's virtual TSC outside all native callbacks. Expired
    /// vectors transfer to the same IRR used by ordinary controller routing.
    pub fn poll_tsc_deadline(&mut self, now: u64) {
        let timer = self.deadline_handle();
        timer.expire(now);
        for (word, mut pending) in timer.take_pending().into_iter().enumerate() {
            while pending != 0 {
                let bit = pending.trailing_zeros();
                let vector = (word * 64 + bit as usize) as u8;
                pending &= pending - 1;
                if vector < 16 {
                    self.record_error(1 << 6); // Send illegal vector.
                } else {
                    self.set_irr(vector);
                }
            }
        }
    }

    /// Keep CPU bindings live when replacing captured controller state.
    pub fn replace_state(&mut self, mut restored: Self) {
        if !restored.is_enabled() {
            restored.mask_local_vectors();
        }
        restored
            .timer_clock
            .retain_target_binding(&self.timer_clock);
        std::mem::swap(&mut restored.tpr, &mut self.tpr);
        restored.tpr.restore_from(&self.tpr);
        std::mem::swap(&mut restored.lvt_timer, &mut self.lvt_timer);
        restored.lvt_timer.restore_from(&self.lvt_timer);
        *self = restored;
    }

    fn mask_local_vectors(&mut self) {
        self.lvt_timer.mask();
        self.lvt_thermal |= LVT_MASK;
        self.lvt_pmc |= LVT_MASK;
        self.lvt_lint0 |= LVT_MASK;
        self.lvt_lint1 |= LVT_MASK;
        self.lvt_error |= LVT_MASK;
    }

    /// Get the timer divisor from the divide configuration register
    fn timer_divisor(&self) -> u32 {
        // DCR bits 0-1 and bit 3 encode the divisor
        // 0b0000 = /2, 0b0001 = /4, 0b0010 = /8, 0b0011 = /16
        // 0b1000 = /32, 0b1001 = /64, 0b1010 = /128, 0b1011 = /1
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

    /// Get the timer mode from LVT timer register
    fn timer_mode(&self) -> u32 {
        (self.lvt_timer.value() & LVT_TIMER_MODE_MASK) >> LVT_TIMER_MODE_SHIFT
    }

    /// Check if timer is masked
    fn timer_masked(&self) -> bool {
        (self.lvt_timer.value() & LVT_MASK) != 0
    }

    /// Get the timer vector
    pub fn timer_vector(&self) -> u8 {
        (self.lvt_timer.value() & 0xFF) as u8
    }

    // floor(elapsed_ns * frequency_hz / 1e9) without a potentially
    // overflowing product. The modeled frequency is at most1GHz, so both
    // the whole-second product and its fractional addition fit in u128.
    fn elapsed_timer_ticks(elapsed_nanos: u128, divisor: u64) -> u128 {
        const NANOS_PER_SECOND: u128 = 1_000_000_000;
        let frequency = u128::from(LAPIC_TIMER_FREQ_HZ / divisor);
        (elapsed_nanos / NANOS_PER_SECOND) * frequency
            + (elapsed_nanos % NANOS_PER_SECOND) * frequency / NANOS_PER_SECOND
    }

    /// Tick the timer and return pending interrupt vector if any
    pub fn tick(&mut self) -> Option<u8> {
        self.tick_at(Instant::now())
    }

    pub fn poll_countdown(&mut self) {
        self.tick();
        if self.has_pending_timer() {
            self.set_irr(self.timer_vector());
            self.clear_timer_pending();
        }
    }

    /// Time in nanoseconds until the countdown of the timer raises its next
    /// interrupt. `None` if it raises none, or if the CPU owns the deadline.
    pub fn nanos_to_timer_interrupt(&self) -> Option<u64> {
        self.nanos_to_timer_interrupt_at(Instant::now())
    }

    fn nanos_to_timer_interrupt_at(&self, now: Instant) -> Option<u64> {
        let counts_down = matches!(self.timer_mode(), TIMER_MODE_ONESHOT | TIMER_MODE_PERIODIC)
            && self.timer_initial_count != 0;
        if !counts_down || !self.is_enabled() || self.timer_masked() {
            return None;
        }
        let sample = self.timer_clock.sample(self.timer_start?, now);
        let elapsed = self
            .timer_elapsed_base_nanos
            .saturating_add(sample.elapsed_nanos);
        // `elapsed_timer_ticks` reaches the initial count after this time.
        let frequency = u128::from(LAPIC_TIMER_FREQ_HZ / u64::from(self.timer_divisor()));
        let period = (u128::from(self.timer_initial_count) * 1_000_000_000).div_ceil(frequency);
        u64::try_from(period.saturating_sub(elapsed)).ok()
    }

    fn tick_at(&mut self, now: Instant) -> Option<u8> {
        if self.timer_initial_count == 0 {
            return None;
        }

        let Some(start) = self.timer_start else {
            return None;
        };

        let sample = self.timer_clock.sample(start, now);
        let elapsed_nanos = self
            .timer_elapsed_base_nanos
            .saturating_add(sample.elapsed_nanos);
        let divisor = self.timer_divisor() as u64;

        // Calculate how many timer ticks have elapsed
        let elapsed_ticks = Self::elapsed_timer_ticks(elapsed_nanos, divisor);

        let initial = u128::from(self.timer_initial_count);
        let mode = self.timer_mode();
        let unmasked = self.is_enabled() && !self.timer_masked();

        match mode {
            TIMER_MODE_ONESHOT => {
                if elapsed_ticks >= initial {
                    // Timer expired
                    self.timer_current_count = 0;
                    self.timer_start = None; // Stop the timer
                    if unmasked && !self.timer_pending {
                        self.timer_pending = true;
                        return Some(self.timer_vector());
                    }
                } else {
                    self.timer_current_count = (initial - elapsed_ticks) as u32;
                }
            }
            TIMER_MODE_PERIODIC => {
                // In periodic mode, timer restarts automatically
                let periods = elapsed_ticks / initial;
                let remainder = elapsed_ticks % initial;
                self.timer_current_count = (initial - remainder) as u32;

                // Advance the phase even when a previous expiry remains
                // pending. Coalesced periods must not be delivered again after
                // that pending latch is accepted or transferred to IRR.
                if periods > 0 {
                    let period_nanos = initial * u128::from(divisor);
                    self.timer_elapsed_base_nanos = elapsed_nanos % period_nanos;
                    self.timer_start = Some(now);
                    self.timer_clock.rebase_to(sample);
                    if unmasked && !self.timer_pending {
                        self.timer_pending = true;
                        return Some(self.timer_vector());
                    }
                }
            }
            TIMER_MODE_TSC_DEADLINE => {
                // The CPU's virtual TSC, sampled by poll_tsc_deadline, owns
                // this mode independently of the initial-count clock.
            }
            _ => {}
        }

        None
    }

    /// Clear pending timer interrupt (called after injection)
    pub fn clear_timer_pending(&mut self) {
        self.timer_pending = false;
    }

    /// Check if there's a pending timer interrupt
    pub fn has_pending_timer(&self) -> bool {
        self.timer_pending
    }

    /// Get the APIC ID (bits 24-31 of the ID register)
    pub fn apic_id(&self) -> u8 {
        (self.id >> 24) as u8
    }

    /// Check if there's a pending NMI
    pub fn has_pending_nmi(&self) -> bool {
        self.nmi_pending
    }

    /// Clear pending NMI (called after delivery)
    pub fn clear_pending_nmi(&mut self) {
        self.nmi_pending = false;
    }

    /// Take pending IPI request (returns and clears it)
    pub fn take_pending_ipi(&mut self) -> Option<IpiRequest> {
        self.pending_ipi
            .take()
            .or_else(|| self.pending_ipis.pop_front())
    }

    /// Re-enqueue a deferred IPI request for coordinator processing.
    pub fn requeue_pending_ipi(&mut self, request: IpiRequest) {
        self.enqueue_ipi(request);
    }

    /// Check if there's a pending IPI
    pub fn has_pending_ipi(&self) -> bool {
        self.pending_ipi.is_some() || self.has_queued_ipis()
    }

    pub fn has_queued_ipis(&self) -> bool {
        !self.pending_ipis.is_empty()
    }

    pub fn enable_coordinated_delivery(&mut self) {
        self.coordinated_ipis = true;
        if let Some(request) = self.pending_ipi.take() {
            self.pending_ipis.push_front(request);
        }
    }

    fn enqueue_ipi(&mut self, request: IpiRequest) {
        if self.coordinated_ipis {
            self.pending_ipis.push_back(request);
        } else {
            self.pending_ipi = Some(request);
        }
    }

    pub fn set_pending_nmi(&mut self) {
        self.nmi_pending = true;
    }

    /// Intel SDM086 Vol.3A12.4.7.1/3: INIT clears controller registers,
    /// masks every LVT and disables the APIC, preserving its assigned ID.
    pub fn reset_for_init(&mut self) {
        let id = self.id;
        let version = self.version;
        let pending = self.pending_ipi.take();
        let pending_ipis = std::mem::take(&mut self.pending_ipis);
        let pending_eois = std::mem::take(&mut self.pending_eois);
        let coordinated = self.coordinated_ipis;
        self.replace_state(Self::new(u32::from(self.apic_id())));
        self.id = id;
        self.version = version;
        self.svr = 0xff;
        self.lvt_lint0 = LVT_MASK;
        self.lvt_lint1 = LVT_MASK;
        self.pending_ipi = pending;
        self.pending_ipis = pending_ipis;
        self.pending_eois = pending_eois;
        self.coordinated_ipis = coordinated;
    }

    fn record_error(&mut self, bits: u32) {
        self.esr |= bits;
        if self.is_enabled() && self.lvt_error & LVT_MASK == 0 {
            let vector = (self.lvt_error & 0xff) as u8;
            if vector >= 16 {
                self.set_irr(vector);
            } else {
                // An invalid error-LVT vector cannot recursively raise itself.
                self.esr |= 1 << 6;
            }
        }
    }

    pub fn receive_fixed_interrupt(&mut self, vector: u8) {
        if vector >= 16 {
            self.set_irr(vector);
        } else {
            self.record_error(1 << 6);
        }
    }

    /// Handle IPI delivery when ICR is written.
    /// For self-targeted IPIs, this updates local state (IRR/NMI).
    /// For other CPUs, returns an IpiRequest for the VMM to handle.
    fn handle_ipi(&mut self) {
        let icr = self.icr;
        let vector = (icr & ICR_VECTOR_MASK) as u8;
        let delivery_mode = (icr & ICR_DELIVERY_MODE_MASK) >> ICR_DELIVERY_MODE_SHIFT;
        let dest_mode_logical = (icr & ICR_DEST_MODE_LOGICAL) != 0;
        let level_assert = (icr & ICR_LEVEL_ASSERT) != 0;
        let shorthand = (icr & ICR_DEST_SHORTHAND_MASK) >> ICR_DEST_SHORTHAND_SHIFT;
        let dest_field = ((icr >> ICR_DEST_FIELD_SHIFT) & 0xFF) as u8;

        // Intel SDM086 Vol.3A12.5.3: vectors0..15 are illegal for
        // fixed/lowest-priority delivery; they never enter a recipient's IRR.
        if matches!(
            delivery_mode,
            DELIVERY_MODE_FIXED | DELIVERY_MODE_LOWEST_PRIORITY
        ) && vector < 16
        {
            self.record_error(1 << 5);
            return;
        }

        tracing::debug!(
            "LAPIC IPI: vector={:#x}, delivery_mode={}, dest_mode={}, shorthand={}, dest={:#x}, level_assert={}",
            vector,
            delivery_mode,
            if dest_mode_logical {
                "logical"
            } else {
                "physical"
            },
            shorthand,
            dest_field,
            level_assert
        );

        // Determine target
        let target = match shorthand {
            DEST_SHORTHAND_SELF => IpiTarget::ToSelf,
            DEST_SHORTHAND_ALL_INCLUDING_SELF => IpiTarget::AllIncludingSelf,
            DEST_SHORTHAND_ALL_EXCLUDING_SELF => IpiTarget::AllExcludingSelf,
            DEST_SHORTHAND_NONE => {
                if dest_mode_logical {
                    IpiTarget::Logical {
                        destination: dest_field,
                    }
                } else {
                    IpiTarget::Physical(dest_field)
                }
            }
            _ => return, // Invalid shorthand
        };

        // A standalone APIC keeps its existing immediate local-delivery
        // interface. A coordinated fabric resolves the full destination set,
        // including cluster mode and lowest-priority arbitration, exactly once.
        if self.coordinated_ipis && !matches!(target, IpiTarget::ToSelf) {
            let request = match delivery_mode {
                DELIVERY_MODE_FIXED => Some(IpiRequest::Fixed { vector, target }),
                DELIVERY_MODE_LOWEST_PRIORITY => {
                    Some(IpiRequest::LowestPriority { vector, target })
                }
                DELIVERY_MODE_NMI => Some(IpiRequest::Nmi { target }),
                DELIVERY_MODE_SMI => Some(IpiRequest::Smi { target }),
                DELIVERY_MODE_INIT if level_assert => Some(IpiRequest::Init { target }),
                DELIVERY_MODE_SIPI => Some(IpiRequest::Sipi { vector, target }),
                _ => None,
            };
            if let Some(request) = request {
                self.enqueue_ipi(request);
            }
            return;
        }

        // Check if this IPI targets self
        let targets_self = match &target {
            IpiTarget::ToSelf => true,
            IpiTarget::AllIncludingSelf => true,
            IpiTarget::AllExcludingSelf => false,
            IpiTarget::Physical(id) => *id == self.apic_id(),
            IpiTarget::Logical { destination } => {
                // Check if our logical ID matches
                // In flat model (DFR = 0xFFFFFFFF), LDR bits 24-31 are the logical ID
                // Match if any bit in destination matches any bit in our logical ID
                let our_logical_id = (self.ldr >> 24) as u8;
                (destination & our_logical_id) != 0
            }
        };

        // Handle delivery based on mode
        match delivery_mode {
            DELIVERY_MODE_FIXED | DELIVERY_MODE_LOWEST_PRIORITY => {
                if targets_self {
                    // Deliver to self immediately by setting IRR
                    self.set_irr(vector);
                    tracing::debug!("LAPIC: Self-IPI vector {:#x} delivered to IRR", vector);
                }
                // Store IPI request for VMM to deliver to other CPUs
                if !matches!(target, IpiTarget::ToSelf) {
                    self.enqueue_ipi(if delivery_mode == DELIVERY_MODE_FIXED {
                        IpiRequest::Fixed { vector, target }
                    } else {
                        IpiRequest::LowestPriority { vector, target }
                    });
                }
            }
            DELIVERY_MODE_NMI => {
                if targets_self {
                    self.nmi_pending = true;
                    tracing::debug!("LAPIC: Self-NMI pending");
                }
                if !matches!(target, IpiTarget::ToSelf) {
                    self.enqueue_ipi(IpiRequest::Nmi { target });
                }
            }
            DELIVERY_MODE_SMI => {
                // SMI is system-level, store for VMM
                self.enqueue_ipi(IpiRequest::Smi { target });
                tracing::debug!("LAPIC: SMI requested");
            }
            DELIVERY_MODE_INIT => {
                // INIT resets target CPU to wait-for-SIPI state
                // Level de-assert (level=0) is used for INIT synchronization, ignore it
                if level_assert {
                    self.enqueue_ipi(IpiRequest::Init {
                        target: target.clone(),
                    });
                    tracing::debug!("LAPIC: INIT IPI requested");
                } else {
                    tracing::debug!("LAPIC: INIT level de-assert (ignored)");
                }
            }
            DELIVERY_MODE_SIPI => {
                // Start-up IPI - vector specifies start address (vector * 0x1000)
                self.enqueue_ipi(IpiRequest::Sipi { vector, target });
                tracing::debug!(
                    "LAPIC: SIPI vector={:#x} (start addr={:#x})",
                    vector,
                    (vector as u32) * 0x1000
                );
            }
            _ => {
                tracing::warn!("LAPIC: Unknown delivery mode {}", delivery_mode);
            }
        }
    }

    /// Get pending interrupt vector (highest priority)
    pub fn get_pending_vector(&self) -> Option<u8> {
        // Check IRR for pending interrupts
        for i in (0..8).rev() {
            if self.irr[i] != 0 {
                for bit in (0..32).rev() {
                    if self.irr[i] & (1 << bit) != 0 {
                        return Some((i * 32 + bit) as u8);
                    }
                }
            }
        }
        None
    }

    /// Set an interrupt as pending in IRR
    pub fn set_irr(&mut self, vector: u8) {
        let idx = (vector / 32) as usize;
        let bit = vector % 32;
        self.irr[idx] |= 1 << bit;
        self.tmr[idx] &= !(1 << bit);
    }

    /// An external fixed/lowest-priority message carries its trigger mode.
    pub fn receive_external_interrupt(&mut self, vector: u8, level: bool) -> bool {
        if !self.is_enabled() {
            return false;
        }
        self.receive_fixed_interrupt(vector);
        if vector < 16 {
            return false;
        }
        if level {
            self.tmr[usize::from(vector / 32)] |= 1 << (vector % 32);
        }
        true
    }

    pub fn take_pending_eoi(&mut self) -> Option<u8> {
        self.pending_eois.pop_front()
    }

    pub fn has_pending_eoi(&self) -> bool {
        !self.pending_eois.is_empty()
    }

    /// Acknowledge interrupt (move from IRR to ISR)
    pub fn ack_interrupt(&mut self, vector: u8) {
        let idx = (vector / 32) as usize;
        let bit = vector % 32;
        self.irr[idx] &= !(1 << bit);
        self.isr[idx] |= 1 << bit;
    }

    /// End of interrupt - clear highest priority ISR bit
    fn eoi(&mut self) {
        // Find highest priority in-service interrupt and clear it
        for i in (0..8).rev() {
            if self.isr[i] != 0 {
                for bit in (0..32).rev() {
                    if self.isr[i] & (1 << bit) != 0 {
                        self.isr[i] &= !(1 << bit);
                        // SVR[12] suppresses EOI broadcasts. Directed I/O APIC
                        // EOI writes remain independent of this local setting.
                        if self.tmr[i] & (1 << bit) != 0 && self.svr & (1 << 12) == 0 {
                            self.pending_eois.push_back((i * 32 + bit) as u8);
                        }
                        return;
                    }
                }
            }
        }
    }

    pub fn read_register(&self, offset: u64) -> u32 {
        match offset {
            LAPIC_ID => self.id,
            LAPIC_VERSION => self.version,
            LAPIC_TPR => self.tpr.load(),
            LAPIC_APR => 0, // Arbitration priority (read-only, usually 0)
            LAPIC_PPR => {
                // Processor priority = max(TPR, highest ISR priority)
                let tpr_class = (self.tpr.load() >> 4) & 0xF;
                let mut max_isr = 0u32;
                for i in (0..8).rev() {
                    if self.isr[i] != 0 {
                        for bit in (0..32).rev() {
                            if self.isr[i] & (1 << bit) != 0 {
                                max_isr = ((i * 32 + bit) >> 4) as u32;
                                break;
                            }
                        }
                        break;
                    }
                }
                if tpr_class > max_isr {
                    self.tpr.load()
                } else {
                    max_isr << 4
                }
            }
            LAPIC_RRD => 0,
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
            LAPIC_LVT_TIMER => self.lvt_timer.value(),
            LAPIC_LVT_THERMAL => self.lvt_thermal,
            LAPIC_LVT_PMC => self.lvt_pmc,
            LAPIC_LVT_LINT0 => self.lvt_lint0,
            LAPIC_LVT_LINT1 => self.lvt_lint1,
            LAPIC_LVT_ERROR => self.lvt_error,
            LAPIC_TIMER_ICR => self.timer_initial_count,
            LAPIC_TIMER_CCR => {
                if self.timer_mode() == TIMER_MODE_TSC_DEADLINE {
                    return 0;
                }
                // Current count must be computed dynamically on every read
                // The kernel uses this for timer calibration
                if self.timer_initial_count == 0 {
                    0
                } else if let Some(start) = self.timer_start {
                    let now = Instant::now();
                    let elapsed_nanos = self
                        .timer_elapsed_base_nanos
                        .saturating_add(self.timer_clock.sample(start, now).elapsed_nanos);
                    let divisor = self.timer_divisor() as u64;

                    // Calculate how many timer ticks have elapsed
                    let elapsed_ticks = Self::elapsed_timer_ticks(elapsed_nanos, divisor);
                    let initial = u128::from(self.timer_initial_count);

                    let mode = self.timer_mode();
                    match mode {
                        TIMER_MODE_ONESHOT => {
                            if elapsed_ticks >= initial {
                                0
                            } else {
                                (initial - elapsed_ticks) as u32
                            }
                        }
                        TIMER_MODE_PERIODIC => {
                            // In periodic mode, wrap around
                            let remainder = elapsed_ticks % initial;
                            (initial - remainder) as u32
                        }
                        _ => 0, // TSC-deadline mode returns 0
                    }
                } else {
                    self.timer_current_count
                }
            }
            LAPIC_TIMER_DCR => self.timer_divide_config,
            _ => 0,
        }
    }

    pub fn write_register(&mut self, offset: u64, value: u32) {
        let lvt_mask = if self.is_enabled() { 0 } else { LVT_MASK };
        match offset {
            LAPIC_ID => {
                // ID is in bits 24-31
                self.id = value & 0xFF000000;
            }
            LAPIC_TPR => {
                self.tpr.store(value & 0xFF);
            }
            LAPIC_EOI => {
                // Any write triggers EOI
                self.eoi();
            }
            LAPIC_LDR => {
                self.ldr = value;
            }
            LAPIC_DFR => {
                self.dfr = value;
            }
            LAPIC_SVR => {
                let was_enabled = self.is_enabled();
                if was_enabled && value & SVR_APIC_ENABLED == 0 {
                    self.poll_countdown();
                }
                self.svr = value;
                if !self.is_enabled() {
                    // Intel SDM 3A 12.4.7.2: software disable latches every LVT mask.
                    self.mask_local_vectors();
                } else if !was_enabled {
                    // APIC just got enabled
                    tracing::debug!("LAPIC enabled, SVR={:#x}", value);
                }
            }
            LAPIC_ESR => {
                // Writing clears the ESR
                self.esr = 0;
            }
            LAPIC_ICR_LOW => {
                self.icr = (self.icr & 0xFFFFFFFF00000000) | (value as u64);
                // Writing to ICR_LOW triggers IPI delivery
                self.handle_ipi();
            }
            LAPIC_ICR_HIGH => {
                self.icr = (self.icr & 0x00000000FFFFFFFF) | ((value as u64) << 32);
            }
            LAPIC_LVT_TIMER => {
                // Advance elapsed edges under the previous mask and vector.
                self.poll_countdown();
                let value = value | lvt_mask;
                let old_mode = self.timer_mode();
                self.lvt_timer.write(value);
                if old_mode != self.timer_mode()
                    && (old_mode == TIMER_MODE_TSC_DEADLINE
                        || self.timer_mode() == TIMER_MODE_TSC_DEADLINE)
                {
                    // Mode selection does not start a count-down timer.
                    self.timer_start = None;
                    self.timer_current_count = 0;
                }
                tracing::debug!(
                    "LVT Timer set: vector={:#x}, mode={}, masked={}",
                    value & 0xFF,
                    (value >> 17) & 0x3,
                    (value & LVT_MASK) != 0
                );
            }
            LAPIC_LVT_THERMAL => {
                self.lvt_thermal = value | lvt_mask;
            }
            LAPIC_LVT_PMC => {
                self.lvt_pmc = value | lvt_mask;
            }
            LAPIC_LVT_LINT0 => {
                self.lvt_lint0 = value | lvt_mask;
            }
            LAPIC_LVT_LINT1 => {
                self.lvt_lint1 = value | lvt_mask;
            }
            LAPIC_LVT_ERROR => {
                self.lvt_error = value | lvt_mask;
            }
            LAPIC_TIMER_ICR => {
                if self.timer_mode() == TIMER_MODE_TSC_DEADLINE {
                    return;
                }
                self.timer_initial_count = value;
                self.timer_current_count = value;
                if value > 0 {
                    self.timer_start = Some(Instant::now());
                    self.timer_clock.restart();
                    self.timer_elapsed_base_nanos = 0;
                    self.timer_pending = false;
                    tracing::debug!(
                        "LAPIC timer started: initial_count={}, divisor={}, mode={}",
                        value,
                        self.timer_divisor(),
                        self.timer_mode()
                    );
                } else {
                    self.timer_start = None;
                }
            }
            LAPIC_TIMER_DCR => {
                self.timer_divide_config = value & 0xB; // Only bits 0,1,3 are valid
                tracing::debug!("LAPIC timer divisor set to {}", self.timer_divisor());
            }
            _ => {}
        }
    }
}

/// LAPIC MMIO device wrapper
pub struct LapicDevice {
    lapic: std::sync::Arc<std::sync::Mutex<LocalApic>>,
}

impl LapicDevice {
    pub fn new(lapic: std::sync::Arc<std::sync::Mutex<LocalApic>>) -> Self {
        LapicDevice { lapic }
    }
}

struct LockedLapic<'a>(&'a mut LocalApic);

impl MmioDevice for LockedLapic<'_> {
    fn read(&mut self, addr: u64, data: &mut [u8]) {
        let offset = addr - LAPIC_BASE;
        let value = self.0.read_register(offset & !0x3);
        match data.len() {
            1 => data[0] = (value >> ((offset & 3) * 8)) as u8,
            2 => data.copy_from_slice(&((value >> ((offset & 2) * 8)) as u16).to_le_bytes()),
            4 => data.copy_from_slice(&value.to_le_bytes()),
            _ => data.fill(0),
        }
    }
    fn write(&mut self, addr: u64, data: &[u8]) {
        let value = match data.len() {
            1 => u32::from(data[0]),
            2 => u32::from(u16::from_le_bytes([data[0], data[1]])),
            4 => u32::from_le_bytes([data[0], data[1], data[2], data[3]]),
            _ => return,
        };
        self.0.write_register((addr - LAPIC_BASE) & !3, value);
    }
}

impl MmioDevice for LapicDevice {
    fn read(&mut self, addr: u64, data: &mut [u8]) {
        if let Ok(mut lapic) = self.lapic.lock() {
            LockedLapic(&mut lapic).read(addr, data);
        } else {
            data.fill(0xff);
        }
    }
    fn write(&mut self, addr: u64, data: &[u8]) {
        if let Ok(mut lapic) = self.lapic.lock() {
            LockedLapic(&mut lapic).write(addr, data);
        }
    }
    fn read_modify_write(
        &mut self,
        addr: u64,
        size: u8,
        operation: MmioRmwOp,
    ) -> rax_core::error::Result<Vec<u8>> {
        operation.validate(size)?;
        let mut lapic = self
            .lapic
            .lock()
            .map_err(|_| rax_core::error::Error::Emulator("LAPIC RMW lock poisoned".into()))?;
        LockedLapic(&mut lapic).read_modify_write(addr, size, operation)
    }
}

#[cfg(test)]
mod tests;

mod checkpoint;
pub mod priority;
pub use checkpoint::LapicCheckpoint;

#[cfg(test)]
mod retired_clock_tests;
