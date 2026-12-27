//! GICv3 Generic Interrupt Controller
//!
//! This module implements the ARM GICv3 interrupt controller including:
//! - Distributor (GICD)
//! - Redistributor (GICR)
//! - CPU Interface (via system registers)
//! - SGI, PPI, and SPI support
//! - Interrupt prioritization and routing

mod active_priority;
pub mod checkpoint;
mod cpu_interface;
mod distributor_state;
mod forwarding;
mod routing;
mod sgi;
mod sources;

use std::collections::VecDeque;

// =============================================================================
// GIC Constants
// =============================================================================

/// Number of Software Generated Interrupts (SGI).
pub const NUM_SGI: usize = 16;

/// Number of Private Peripheral Interrupts (PPI).
pub const NUM_PPI: usize = 16;

/// Number of Shared Peripheral Interrupts (SPI).
pub const MAX_SPI: usize = 988;

/// Total number of interrupt IDs (0-1019).
pub const MAX_INTID: usize = 1020;

/// SGI range: 0-15.
pub const SGI_START: u32 = 0;
pub const SGI_END: u32 = 15;

/// PPI range: 16-31.
pub const PPI_START: u32 = 16;
pub const PPI_END: u32 = 31;

/// SPI range: 32-1019.
pub const SPI_START: u32 = 32;
pub const SPI_END: u32 = 1019;

/// Special interrupt IDs.
pub const INTID_SPURIOUS: u32 = 1023;

// =============================================================================
// GIC Version
// =============================================================================

/// GIC version.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum GicVersion {
    /// GICv2.
    V2,
    /// GICv3.
    V3,
    /// GICv4.
    V4,
}

// =============================================================================
// Interrupt State
// =============================================================================

/// State of an interrupt.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum InterruptState {
    /// Inactive - not pending and not active.
    Inactive,
    /// Pending - waiting to be serviced.
    Pending,
    /// Active - being serviced.
    Active,
    /// Active and Pending - being serviced and pending again.
    ActivePending,
}

impl InterruptState {
    /// Check if interrupt is pending.
    pub fn is_pending(&self) -> bool {
        matches!(self, Self::Pending | Self::ActivePending)
    }

    /// Check if interrupt is active.
    pub fn is_active(&self) -> bool {
        matches!(self, Self::Active | Self::ActivePending)
    }

    /// Set pending.
    pub fn set_pending(&mut self) {
        *self = match *self {
            Self::Inactive => Self::Pending,
            Self::Pending => Self::Pending,
            Self::Active => Self::ActivePending,
            Self::ActivePending => Self::ActivePending,
        };
    }

    /// Clear pending.
    pub fn clear_pending(&mut self) {
        *self = match *self {
            Self::Inactive => Self::Inactive,
            Self::Pending => Self::Inactive,
            Self::Active => Self::Active,
            Self::ActivePending => Self::Active,
        };
    }

    /// Set active.
    pub fn set_active(&mut self) {
        *self = match *self {
            Self::Inactive => Self::Active,
            Self::Pending => Self::Active,
            Self::Active => Self::Active,
            Self::ActivePending => Self::ActivePending,
        };
    }

    /// Clear active.
    pub fn clear_active(&mut self) {
        *self = match *self {
            Self::Inactive => Self::Inactive,
            Self::Pending => Self::Pending,
            Self::Active => Self::Inactive,
            Self::ActivePending => Self::Pending,
        };
    }
}

// =============================================================================
// Interrupt Configuration
// =============================================================================

/// Interrupt trigger type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum TriggerType {
    /// Level-sensitive.
    Level,
    /// Edge-triggered.
    Edge,
}

/// Interrupt routing mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum RoutingMode {
    /// Route to specific affinity, packed as Aff3:Aff2:Aff1:Aff0 in bits[31:0].
    /// This matches GICR_TYPER.Affinity_Value rather than MPIDR's bit layout.
    Affinity(u64),
    /// Route to any available PE.
    Any,
}

// =============================================================================
// Interrupt Descriptor
// =============================================================================

/// Per-interrupt configuration.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct InterruptConfig {
    /// Interrupt state.
    pub state: InterruptState,
    /// Enabled.
    pub enabled: bool,
    /// Priority (0-255, lower = higher priority).
    pub priority: u8,
    /// Target CPU (for SPIs).
    pub targets: u8,
    /// Trigger type.
    pub trigger: TriggerType,
    /// Group (0 or 1).
    pub group: u8,
    /// Routing mode.
    pub routing: RoutingMode,
    /// Non-secure.
    pub non_secure: bool,
}

impl Default for InterruptConfig {
    fn default() -> Self {
        Self {
            state: InterruptState::Inactive,
            enabled: false,
            priority: 0xA0, // Default priority
            targets: 0x01,  // CPU 0
            trigger: TriggerType::Level,
            group: 1,
            routing: RoutingMode::Affinity(0),
            non_secure: true,
        }
    }
}

// =============================================================================
// GIC Configuration
// =============================================================================

/// GIC configuration.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub struct GicConfig {
    /// GIC version.
    pub version: GicVersion,
    /// Number of CPUs.
    pub num_cpus: u8,
    /// Number of SPIs.
    pub num_spis: u16,
    /// Base address of distributor.
    pub dist_base: u64,
    /// Base address of redistributor.
    pub redist_base: u64,
    /// Stride between redistributor regions.
    pub redist_stride: u64,
}

impl Default for GicConfig {
    fn default() -> Self {
        Self {
            version: GicVersion::V3,
            num_cpus: 1,
            num_spis: 256,
            dist_base: 0x0800_0000,
            redist_base: 0x080A_0000,
            redist_stride: 0x2_0000,
        }
    }
}

// =============================================================================
// CPU Interface (per-CPU state)
// =============================================================================

/// Per-CPU GIC state.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct CpuInterface {
    /// CPU ID.
    pub cpu_id: u8,
    /// Affinity levels packed as Aff3:Aff2:Aff1:Aff0 in bits[31:0].
    pub affinity: u64,
    /// Enable Group 0.
    pub enable_grp0: bool,
    /// Enable Group 1.
    pub enable_grp1: bool,
    /// Enable Group 1 (Non-secure).
    pub enable_grp1_ns: bool,
    /// Priority mask (interrupts >= this are masked).
    pub priority_mask: u8,
    /// Binary point for group 0.
    pub bpr0: u8,
    /// Binary point for group 1.
    pub bpr1: u8,
    /// End of Interrupt mode (0 = ICC_EOIR writes deactivate).
    pub eoi_mode: bool,
    /// Currently running group priority, or the idle priority.
    pub running_priority: u8,
    /// Group priorities recorded at acknowledgement (stack).
    pub active_priorities: Vec<(u32, u8)>, // (INTID, priority)
    /// Physical active-priority registers, captured by the containing controller.
    #[serde(skip)]
    pub active_priority_registers: [[u32; 4]; 2],
    /// Highest pending priority.
    pub highest_pending_priority: u8,
    /// Highest pending interrupt ID.
    pub highest_pending_intid: u32,
    /// Group of the highest pending interrupt, derived alongside its INTID.
    /// The controller recomputes it after restoring the interrupt state.
    #[serde(skip)]
    pub highest_pending_group: Option<u8>,
    /// SGI/PPI state (per-CPU).
    pub private_interrupts: [InterruptConfig; NUM_SGI + NUM_PPI],
    /// Pending LPIs.
    pub pending_lpis: VecDeque<u32>,
    /// ICC_SRE_EL1 (System Register Enable).
    pub sre_el1: u64,
    /// ICC_SRE_EL2.
    pub sre_el2: u64,
    /// ICC_SRE_EL3.
    pub sre_el3: u64,
    /// ICC_CTLR_EL1.
    pub ctlr_el1: u64,
    /// ICC_CTLR_EL3.
    pub ctlr_el3: u64,
    /// ICC_IGRPEN0_EL1.
    pub igrpen0: u64,
    /// ICC_IGRPEN1_EL1.
    pub igrpen1: u64,
    /// ICC_IGRPEN1_EL3.
    pub igrpen1_el3: u64,
    /// GICR_WAKER.ProcessorSleep (redistributor wake handshake).
    pub waker_processor_sleep: bool,
}

impl CpuInterface {
    /// Create a new CPU interface.
    pub fn new(cpu_id: u8) -> Self {
        let mut private_interrupts: [InterruptConfig; NUM_SGI + NUM_PPI] =
            std::array::from_fn(|_| InterruptConfig::default());

        // SGIs are edge-triggered
        for config in private_interrupts.iter_mut().take(NUM_SGI) {
            config.trigger = TriggerType::Edge;
        }

        Self {
            cpu_id,
            affinity: cpu_id as u64,
            enable_grp0: false,
            enable_grp1: false,
            enable_grp1_ns: false,
            priority_mask: 0xFF,
            bpr0: 0,
            bpr1: 1,
            eoi_mode: false,
            running_priority: 0xFF,
            active_priorities: Vec::new(),
            active_priority_registers: [[0; 4]; 2],
            highest_pending_priority: 0xFF,
            highest_pending_intid: INTID_SPURIOUS,
            highest_pending_group: None,
            private_interrupts,
            pending_lpis: VecDeque::new(),
            sre_el1: 0x7, // System registers enabled
            sre_el2: 0x7,
            sre_el3: 0x7,
            ctlr_el1: 0,
            ctlr_el3: 0,
            igrpen0: 0,
            igrpen1: 0,
            igrpen1_el3: 0,
            waker_processor_sleep: true,
        }
    }

    /// Check if there's a pending interrupt to signal.
    pub fn pending_interrupt(&self) -> bool {
        self.preempting_group().is_some()
    }

    fn interrupt_config_mut<'a>(
        &'a mut self,
        intid: u32,
        spis: &'a mut [InterruptConfig],
    ) -> Option<&'a mut InterruptConfig> {
        if intid < SPI_START {
            self.private_interrupts.get_mut(intid as usize)
        } else {
            spis.get_mut((intid - SPI_START) as usize)
        }
    }

    /// Acknowledge interrupt (read ICC_IAR).
    pub fn acknowledge(&mut self, spis: &mut [InterruptConfig]) -> u32 {
        let intid = self.highest_pending_intid;

        let Some(group) = self.preempting_group() else {
            return INTID_SPURIOUS;
        };
        let priority = self.highest_pending_priority & self.group_priority_mask(group);

        let Some(config) = self.interrupt_config_mut(intid, spis) else {
            self.highest_pending_priority = 0xFF;
            self.highest_pending_intid = INTID_SPURIOUS;
            self.highest_pending_group = None;
            return INTID_SPURIOUS;
        };

        // Transition state
        // For level-triggered: Pending -> ActivePending (level still asserted)
        // For edge-triggered: Pending -> Active (edge consumed)
        if config.trigger == TriggerType::Level {
            // For level-triggered, keep pending state - become ActivePending
            config.state = match config.state {
                InterruptState::Pending => InterruptState::ActivePending,
                InterruptState::ActivePending => InterruptState::ActivePending,
                other => {
                    // Should not acknowledge non-pending interrupt, but handle gracefully
                    let mut s = other;
                    s.set_active();
                    s
                }
            };
        } else {
            // For edge-triggered, consume the pending - become Active
            config.state.set_active();
            config.state.clear_pending();
        }

        // Guest writes to the redistributor and APRs can recycle an INTID
        // without an EOIR. Retain at most one acknowledgement per INTID.
        self.active_priorities
            .retain(|(active, _)| *active != intid);
        self.active_priorities.push((intid, priority));
        self.activate_priority(group, priority);

        // Update pending
        self.update_pending(spis);

        intid
    }

    /// End of Interrupt (write ICC_EOIR).
    pub fn end_of_interrupt(&mut self, intid: u32, spis: &mut [InterruptConfig]) {
        if intid == INTID_SPURIOUS {
            return;
        }

        let Some(group) = self.interrupt_group(intid, spis) else {
            return;
        };

        // Find in active stack
        if let Some(pos) = self
            .active_priorities
            .iter()
            .position(|(id, _)| *id == intid)
        {
            self.active_priorities.remove(pos);
        }

        self.drop_active_priority(group);

        // Deactivate interrupt (if not in EOI mode 1)
        if !self.eoi_mode {
            if let Some(config) = self.interrupt_config_mut(intid, spis) {
                config.state.clear_active();
            }
        }

        self.update_pending(spis);
    }

    /// Deactivate interrupt (write ICC_DIR).
    pub fn deactivate(&mut self, intid: u32, spis: &mut [InterruptConfig]) {
        if intid == INTID_SPURIOUS {
            return;
        }

        let Some(config) = self.interrupt_config_mut(intid, spis) else {
            return;
        };

        config.state.clear_active();
        self.update_pending(spis);
    }

    /// Send SGI.
    pub fn send_sgi(&mut self, intid: u32) {
        if intid < NUM_SGI as u32 {
            self.private_interrupts[intid as usize].state.set_pending();
        }
    }
}

// =============================================================================
// GIC (Distributor + Redistributors + CPU Interfaces)
// =============================================================================

/// ARM GICv3 Generic Interrupt Controller.
pub struct Gic {
    /// Configuration.
    config: GicConfig,
    /// Independent distributor enables for the two implemented interrupt groups.
    dist_groups: u8,
    /// SPI configuration.
    spis: Vec<InterruptConfig>,
    /// Per-CPU interfaces.
    cpu_interfaces: Vec<CpuInterface>,
    sources: sources::SourceBank,
    /// Published aggregate per-CPU interrupt requests. The historical IRQ
    /// handle includes Group 0 (FIQ); delivery resolves the group under lock.
    irq_lines: Vec<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    /// Per-PE asynchronous wakeup handles signaled when an IRQ becomes pending.
    kicks: Vec<Option<std::sync::Arc<rax_core::sync::VcpuKick>>>,
    /// Whether nothing has changed since the last [`Self::update_all_cpus`]. An
    /// input that keeps its level then changes nothing either.
    is_up_to_date: bool,
}

impl Gic {
    /// Create a new GIC.
    pub fn new(config: GicConfig) -> Self {
        let num_spis = config.num_spis as usize;
        let num_cpus = config.num_cpus as usize;

        let mut spis = Vec::with_capacity(num_spis);
        for _ in 0..num_spis {
            spis.push(InterruptConfig::default());
        }

        let mut cpu_interfaces = Vec::with_capacity(num_cpus);
        for i in 0..num_cpus {
            cpu_interfaces.push(CpuInterface::new(i as u8));
        }

        let irq_lines = (0..num_cpus)
            .map(|_| std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)))
            .collect();

        Self {
            config,
            dist_groups: 0,
            spis,
            cpu_interfaces,
            irq_lines,
            kicks: vec![None; num_cpus],
            sources: sources::SourceBank::new(num_cpus, num_spis),
            is_up_to_date: false,
        }
    }

    /// Attach a per-PE asynchronous wakeup handle so SGI/SPI/PPI transitions
    /// immediately wake the target PE's host thread.
    pub fn register_kick(&mut self, cpu_id: usize, kick: std::sync::Arc<rax_core::sync::VcpuKick>) {
        if let Some(slot) = self.kicks.get_mut(cpu_id) {
            *slot = Some(kick);
        }
    }

    /// Shared aggregate interrupt-request handle, including IRQ and FIQ.
    /// Updated on every controller state change; retained across restore.
    pub fn irq_line(&self, cpu_id: usize) -> Option<std::sync::Arc<std::sync::atomic::AtomicBool>> {
        self.irq_lines.get(cpu_id).cloned()
    }

    /// Get GIC configuration.
    pub fn config(&self) -> &GicConfig {
        &self.config
    }

    /// Reset the GIC.
    pub fn reset(&mut self) {
        self.dist_groups = 0;

        for spi in &mut self.spis {
            *spi = InterruptConfig::default();
        }

        for (i, cpu) in self.cpu_interfaces.iter_mut().enumerate() {
            *cpu = CpuInterface::new(i as u8);
        }
        self.sources = sources::SourceBank::new(self.cpu_interfaces.len(), self.spis.len());
        self.update_all_cpus();
    }

    /// Get CPU interface.
    pub fn cpu(&self, cpu_id: usize) -> Option<&CpuInterface> {
        self.cpu_interfaces.get(cpu_id)
    }

    /// Get mutable CPU interface.
    pub fn cpu_mut(&mut self, cpu_id: usize) -> Option<&mut CpuInterface> {
        self.is_up_to_date = false;
        self.cpu_interfaces.get_mut(cpu_id)
    }

    /// Set interrupt pending.
    pub fn set_pending(&mut self, intid: u32) {
        if intid >= SPI_START && intid <= SPI_END {
            let idx = (intid - SPI_START) as usize;
            if idx < self.spis.len() {
                self.sources.spis[idx].software_pending(&mut self.spis[idx], true);
                self.update_all_cpus();
            }
        }
    }

    /// Clear interrupt pending.
    pub fn clear_pending(&mut self, intid: u32) {
        if intid >= SPI_START && intid <= SPI_END {
            let idx = (intid - SPI_START) as usize;
            if idx < self.spis.len() {
                self.sources.spis[idx].software_pending(&mut self.spis[idx], false);
                self.update_all_cpus();
            }
        }
    }

    /// Set interrupt enabled.
    pub fn set_enabled(&mut self, intid: u32, enabled: bool) {
        if intid >= SPI_START && intid <= SPI_END {
            let idx = (intid - SPI_START) as usize;
            if idx < self.spis.len() {
                self.spis[idx].enabled = enabled;
                self.update_all_cpus();
            }
        }
    }

    /// Set interrupt priority.
    pub fn set_priority(&mut self, intid: u32, priority: u8) {
        if intid >= SPI_START && intid <= SPI_END {
            let idx = (intid - SPI_START) as usize;
            if idx < self.spis.len() {
                self.spis[idx].priority = priority;
                self.update_all_cpus();
            }
        }
    }

    /// Set interrupt target CPUs.
    pub fn set_targets(&mut self, intid: u32, targets: u8) {
        if intid >= SPI_START && intid <= SPI_END {
            let idx = (intid - SPI_START) as usize;
            if idx < self.spis.len() {
                self.spis[idx].targets = targets;
                self.update_all_cpus();
            }
        }
    }

    /// Set interrupt routing (GICv3).
    pub fn set_routing(&mut self, intid: u32, routing: RoutingMode) {
        if intid >= SPI_START && intid <= SPI_END {
            let idx = (intid - SPI_START) as usize;
            if idx < self.spis.len() {
                self.spis[idx].routing = routing;
                self.update_all_cpus();
            }
        }
    }

    /// Send SGI to specified CPUs.
    pub fn send_sgi(&mut self, intid: u32, target_list: u16, irm: bool) {
        if intid >= NUM_SGI as u32 {
            return;
        }

        if irm {
            // Send to all other PEs
            for cpu in &mut self.cpu_interfaces {
                cpu.send_sgi(intid);
            }
        } else {
            // Send to specified PEs
            for (i, cpu) in self.cpu_interfaces.iter_mut().enumerate() {
                if i < 16 && (target_list >> i) & 1 != 0 {
                    cpu.send_sgi(intid);
                }
            }
        }

        self.update_all_cpus();
    }

    /// Check if CPU has pending interrupt.
    pub fn pending_interrupt(&self, cpu_id: usize) -> bool {
        self.cpu_interfaces
            .get(cpu_id)
            .map(|cpu| cpu.pending_interrupt())
            .unwrap_or(false)
    }

    /// Acknowledge interrupt for CPU.
    pub fn acknowledge(&mut self, cpu_id: usize) -> u32 {
        self.update_all_cpus();
        if let Some(cpu) = self.cpu_interfaces.get_mut(cpu_id) {
            let intid = cpu.acknowledge(&mut self.spis);
            self.acknowledge_source(cpu_id, intid);
            self.update_all_cpus();
            intid
        } else {
            INTID_SPURIOUS
        }
    }

    /// End of interrupt for CPU.
    pub fn end_of_interrupt(&mut self, cpu_id: usize, intid: u32) {
        if let Some(cpu) = self.cpu_interfaces.get_mut(cpu_id) {
            cpu.end_of_interrupt(intid, &mut self.spis);
            self.update_all_cpus();
        }
    }

    /// Update pending state for all CPUs.
    fn update_all_cpus(&mut self) {
        self.reconcile_sources();
        forwarding::update_selection(&mut self.cpu_interfaces, &self.spis, self.dist_groups);
        for (i, cpu) in self.cpu_interfaces.iter_mut().enumerate() {
            let pending = cpu.pending_interrupt();
            if let Some(line) = self.irq_lines.get(i) {
                let prev = line.swap(pending, std::sync::atomic::Ordering::AcqRel);
                if pending && !prev {
                    if let Some(Some(kick)) = self.kicks.get(i) {
                        kick.raise(rax_core::sync::kick_bits::IRQ);
                    }
                }
            }
        }
        self.is_up_to_date = true;
    }

    // =========================================================================
    // Distributor Register Access
    // =========================================================================

    /// Read distributor register.
    pub fn read_dist(&self, offset: u64) -> u32 {
        if let Some(value) = self.read_dist_state(offset) {
            return value;
        }
        if let Some(value) = self.read_dist_route(offset) {
            return value;
        }
        match offset {
            // GICD_CTLR
            0x0000 => {
                // The implemented GICv3/v4 profile has one Security state and
                // no legacy routing: DS and ARE are RAO/WI (IHI0069H12.9.4).
                let fixed = if self.config.version == GicVersion::V2 {
                    0
                } else {
                    (1 << 6) | (1 << 4)
                };
                fixed | u32::from(self.dist_groups)
            }
            // GICD_TYPER
            0x0004 => {
                // IHI0069H 12.9.38: N describes INTIDs through 32*(N+1)-1,
                // including 32 private IDs. Round a partial SPI bank upwards;
                // allocation slots for special INTIDs 1020-1023 are not SPIs.
                let it_lines = u32::from(self.config.num_spis.min(MAX_SPI as u16)).div_ceil(32);
                let cpu_number = if self.config.version == GicVersion::V2 {
                    u32::from(self.config.num_cpus.saturating_sub(1))
                } else {
                    0 // ARE is fixed on, so no legacy CPU targets exist.
                };
                let security = 0; // One Security state; matches GICD_CTLR.DS.
                let mbis = 0; // No message-based interrupts
                let lpis = 0; // No LPIs
                let dvis = 0; // No direct virtual LPI injection
                let id_bits = 0b1001; // 10 bits of INTID
                let a3v = 1; // Affinity 3 valid
                let no1n = 0; // 1-of-N supported

                (it_lines & 0x1F)
                    | ((cpu_number & 0x7) << 5)
                    | (security << 10)
                    | (mbis << 16)
                    | (lpis << 17)
                    | (dvis << 18)
                    | ((id_bits & 0x1F) << 19)
                    | (a3v << 24)
                    | (no1n << 25)
                    | (if self.config.version != GicVersion::V2 {
                        1 << 26
                    } else {
                        0
                    })
            }
            // GICD_IIDR
            0x0008 => {
                // Implementer ID (ARM = 0x43B)
                0x0200_043B
            }
            // GICD_TYPER2
            0x000C => 0,
            // GICD_IGROUPR0-31 (Interrupt Group Registers)
            0x0080..=0x00FC => {
                let reg = ((offset - 0x0080) / 4) as usize;
                let base = reg * 32;
                let mut val = 0u32;
                for bit in 0..32 {
                    let intid = base + bit;
                    if intid >= SPI_START as usize
                        && intid <= SPI_END as usize
                        && (intid - SPI_START as usize) < self.spis.len()
                    {
                        if self.spis[intid - SPI_START as usize].group == 1 {
                            val |= 1 << bit;
                        }
                    }
                }
                val
            }
            // GICD_IPRIORITYR0-254 (Interrupt Priority)
            0x0400..=0x07F8 => {
                let reg = ((offset - 0x0400) / 4) as usize;
                let base = reg * 4;
                let mut val = 0u32;
                for byte in 0..4 {
                    let intid = base + byte;
                    if intid >= SPI_START as usize
                        && intid <= SPI_END as usize
                        && (intid - SPI_START as usize) < self.spis.len()
                    {
                        val |=
                            (self.spis[intid - SPI_START as usize].priority as u32) << (byte * 8);
                    }
                }
                val
            }
            // IHI0069H 12.9.30: target bytes are RES0 with affinity routing.
            // Retain the legacy target view only for the GICv2 profile.
            0x0800..=0x08FC if self.config.version == GicVersion::V2 => 0x0101_0101,
            // GICD_ICFGR0-63 (Interrupt Configuration)
            0x0C00..=0x0CFC => {
                let reg = ((offset - 0x0C00) / 4) as usize;
                let base = reg * 16;
                let mut val = 0u32;
                for nibble in 0..16 {
                    let intid = base + nibble;
                    if intid >= SPI_START as usize
                        && intid <= SPI_END as usize
                        && (intid - SPI_START as usize) < self.spis.len()
                    {
                        if self.spis[intid - SPI_START as usize].trigger == TriggerType::Edge {
                            val |= 2 << (nibble * 2);
                        }
                    }
                }
                val
            }
            // GICD_PIDR2
            0xFFE8 => {
                // GICv3
                0x3B
            }
            _ => 0,
        }
    }

    /// Write distributor register.
    pub fn write_dist(&mut self, offset: u64, value: u32) {
        if self.write_dist_active(offset, value) {
            return;
        }
        if self.write_dist_route(offset, value) {
            return;
        }
        match offset {
            // GICD_CTLR
            0x0000 => {
                self.dist_groups = (value & 0x3) as u8;
                self.update_all_cpus();
            }
            // GICD_IGROUPR0-31
            0x0080..=0x00FC => {
                let reg = ((offset - 0x0080) / 4) as usize;
                let base = reg * 32;
                for bit in 0..32 {
                    let intid = base + bit;
                    if intid >= SPI_START as usize
                        && intid <= SPI_END as usize
                        && (intid - SPI_START as usize) < self.spis.len()
                    {
                        self.spis[intid - SPI_START as usize].group =
                            if (value >> bit) & 1 != 0 { 1 } else { 0 };
                    }
                }
                self.update_all_cpus();
            }
            // GICD_ISENABLER0-31
            0x0100..=0x017C => {
                let reg = ((offset - 0x0100) / 4) as usize;
                let base = reg * 32;
                for bit in 0..32 {
                    if (value >> bit) & 1 != 0 {
                        let intid = base + bit;
                        if intid >= SPI_START as usize
                            && intid <= SPI_END as usize
                            && (intid - SPI_START as usize) < self.spis.len()
                        {
                            self.spis[intid - SPI_START as usize].enabled = true;
                        }
                    }
                }
                self.update_all_cpus();
            }
            // GICD_ICENABLER0-31
            0x0180..=0x01FC => {
                let reg = ((offset - 0x0180) / 4) as usize;
                let base = reg * 32;
                for bit in 0..32 {
                    if (value >> bit) & 1 != 0 {
                        let intid = base + bit;
                        if intid >= SPI_START as usize
                            && intid <= SPI_END as usize
                            && (intid - SPI_START as usize) < self.spis.len()
                        {
                            self.spis[intid - SPI_START as usize].enabled = false;
                        }
                    }
                }
                self.update_all_cpus();
            }
            // GICD_ISPENDR0-31
            0x0200..=0x027C => {
                let reg = ((offset - 0x0200) / 4) as usize;
                let base = reg * 32;
                for bit in 0..32 {
                    if (value >> bit) & 1 != 0 {
                        let intid = base + bit;
                        if intid >= SPI_START as usize
                            && intid <= SPI_END as usize
                            && (intid - SPI_START as usize) < self.spis.len()
                        {
                            self.sources.spis[intid - SPI_START as usize]
                                .software_pending(&mut self.spis[intid - SPI_START as usize], true);
                        }
                    }
                }
                self.update_all_cpus();
            }
            // GICD_ICPENDR0-31
            0x0280..=0x02FC => {
                let reg = ((offset - 0x0280) / 4) as usize;
                let base = reg * 32;
                for bit in 0..32 {
                    if (value >> bit) & 1 != 0 {
                        let intid = base + bit;
                        if intid >= SPI_START as usize
                            && intid <= SPI_END as usize
                            && (intid - SPI_START as usize) < self.spis.len()
                        {
                            self.sources.spis[intid - SPI_START as usize].software_pending(
                                &mut self.spis[intid - SPI_START as usize],
                                false,
                            );
                        }
                    }
                }
                self.update_all_cpus();
            }
            // GICD_IPRIORITYR0-254
            0x0400..=0x07F8 => {
                let reg = ((offset - 0x0400) / 4) as usize;
                let base = reg * 4;
                for byte in 0..4 {
                    let intid = base + byte;
                    if intid >= SPI_START as usize
                        && intid <= SPI_END as usize
                        && (intid - SPI_START as usize) < self.spis.len()
                    {
                        self.spis[intid - SPI_START as usize].priority =
                            ((value >> (byte * 8)) & 0xFF) as u8;
                    }
                }
                self.update_all_cpus();
            }
            // GICD_ICFGR0-63
            0x0C00..=0x0CFC => {
                let reg = ((offset - 0x0C00) / 4) as usize;
                let base = reg * 16;
                for nibble in 0..16 {
                    let intid = base + nibble;
                    if intid >= SPI_START as usize
                        && intid <= SPI_END as usize
                        && (intid - SPI_START as usize) < self.spis.len()
                    {
                        self.spis[intid - SPI_START as usize].trigger =
                            if (value >> (nibble * 2 + 1)) & 1 != 0 {
                                TriggerType::Edge
                            } else {
                                TriggerType::Level
                            };
                    }
                }
                self.is_up_to_date = false;
            }
            _ => {}
        }
    }

    // =========================================================================
    // Redistributor Register Access (GICv3)
    // =========================================================================
    //
    // Each CPU owns one 128KB redistributor: the RD_base frame (control /
    // identification) at +0x0000 and the SGI_base frame (SGI/PPI
    // configuration) at +0x10000.

    /// Read redistributor register for a CPU (offset within its 128KB frame).
    pub fn read_redist(&self, cpu_id: usize, offset: u64) -> u32 {
        let Some(cpu) = self.cpu_interfaces.get(cpu_id) else {
            return 0;
        };
        match offset {
            // GICR_CTLR: no LPIs, no register writes in progress
            0x0000 => 0,
            // GICR_IIDR (same implementer as the distributor)
            0x0004 => 0x0200_043B,
            // GICR_TYPER (low): processor number, Last on the final CPU
            0x0008 => {
                let mut val = (cpu_id as u32) << 8;
                if cpu_id + 1 == self.cpu_interfaces.len() {
                    val |= 1 << 4; // Last
                }
                val
            }
            // GICR_TYPER (high): affinity value
            0x000C => cpu.affinity as u32,
            // GICR_WAKER
            0x0014 => {
                if cpu.waker_processor_sleep {
                    (1 << 1) | (1 << 2) // ProcessorSleep | ChildrenAsleep
                } else {
                    0
                }
            }
            // GICR_PIDR2: GICv3
            0xFFE8 => 0x3B,

            // ----- SGI_base frame -----
            // GICR_IGROUPR0
            0x10080 => {
                let mut val = 0u32;
                for (i, cfg) in cpu.private_interrupts.iter().enumerate() {
                    if cfg.group == 1 {
                        val |= 1 << i;
                    }
                }
                val
            }
            // GICR_ISENABLER0 / GICR_ICENABLER0
            0x10100 | 0x10180 => {
                let mut val = 0u32;
                for (i, cfg) in cpu.private_interrupts.iter().enumerate() {
                    if cfg.enabled {
                        val |= 1 << i;
                    }
                }
                val
            }
            // GICR_ISPENDR0 / GICR_ICPENDR0
            0x10200 | 0x10280 => {
                let mut val = 0u32;
                for (i, cfg) in cpu.private_interrupts.iter().enumerate() {
                    if cfg.state.is_pending() {
                        val |= 1 << i;
                    }
                }
                val
            }
            // GICR_ISACTIVER0 / GICR_ICACTIVER0
            0x10300 | 0x10380 => {
                let mut val = 0u32;
                for (i, cfg) in cpu.private_interrupts.iter().enumerate() {
                    if cfg.state.is_active() {
                        val |= 1 << i;
                    }
                }
                val
            }
            // GICR_IPRIORITYR0-7
            0x10400..=0x1041C => {
                let base = ((offset - 0x10400) / 4) as usize * 4;
                let mut val = 0u32;
                for byte in 0..4 {
                    if let Some(cfg) = cpu.private_interrupts.get(base + byte) {
                        val |= (cfg.priority as u32) << (byte * 8);
                    }
                }
                val
            }
            // GICR_ICFGR0: SGIs are always edge-triggered
            0x10C00 => 0xAAAA_AAAA,
            // GICR_ICFGR1: PPI trigger config
            0x10C04 => {
                let mut val = 0u32;
                for i in 0..NUM_PPI {
                    if cpu.private_interrupts[NUM_SGI + i].trigger == TriggerType::Edge {
                        val |= 0b10 << (i * 2);
                    }
                }
                val
            }
            _ => 0,
        }
    }

    /// Write redistributor register for a CPU.
    pub fn write_redist(&mut self, cpu_id: usize, offset: u64, value: u32) {
        let Some(cpu) = self.cpu_interfaces.get_mut(cpu_id) else {
            return;
        };
        match offset {
            // GICR_WAKER
            0x0014 => {
                cpu.waker_processor_sleep = (value >> 1) & 1 != 0;
            }
            // GICR_IGROUPR0
            0x10080 => {
                for (i, cfg) in cpu.private_interrupts.iter_mut().enumerate() {
                    cfg.group = ((value >> i) & 1) as u8;
                }
            }
            // GICR_ISENABLER0
            0x10100 => {
                for (i, cfg) in cpu.private_interrupts.iter_mut().enumerate() {
                    if (value >> i) & 1 != 0 {
                        cfg.enabled = true;
                    }
                }
            }
            // GICR_ICENABLER0
            0x10180 => {
                for (i, cfg) in cpu.private_interrupts.iter_mut().enumerate() {
                    if (value >> i) & 1 != 0 {
                        cfg.enabled = false;
                    }
                }
            }
            // GICR_ISPENDR0
            0x10200 => {
                for (i, cfg) in cpu.private_interrupts.iter_mut().enumerate() {
                    if (value >> i) & 1 != 0 {
                        if i < NUM_SGI {
                            cfg.state.set_pending();
                        } else {
                            self.sources.ppis[cpu_id][i - NUM_SGI].software_pending(cfg, true);
                        }
                    }
                }
            }
            // GICR_ICPENDR0
            0x10280 => {
                for (i, cfg) in cpu.private_interrupts.iter_mut().enumerate() {
                    if (value >> i) & 1 != 0 {
                        if i < NUM_SGI {
                            cfg.state.clear_pending();
                        } else {
                            self.sources.ppis[cpu_id][i - NUM_SGI].software_pending(cfg, false);
                        }
                    }
                }
            }
            // GICR_ISACTIVER0: activation does not consume a pending request.
            0x10300 => {
                for (i, cfg) in cpu.private_interrupts.iter_mut().enumerate() {
                    if (value >> i) & 1 != 0 {
                        cfg.state = if cfg.state.is_pending() {
                            InterruptState::ActivePending
                        } else {
                            InterruptState::Active
                        };
                    }
                }
            }
            // GICR_ICACTIVER0
            0x10380 => {
                for (i, cfg) in cpu.private_interrupts.iter_mut().enumerate() {
                    if (value >> i) & 1 != 0 {
                        cfg.state.clear_active();
                    }
                }
            }
            // GICR_IPRIORITYR0-7
            0x10400..=0x1041C => {
                let base = ((offset - 0x10400) / 4) as usize * 4;
                for byte in 0..4 {
                    if let Some(cfg) = cpu.private_interrupts.get_mut(base + byte) {
                        cfg.priority = ((value >> (byte * 8)) & 0xFF) as u8;
                    }
                }
            }
            // GICR_ICFGR1: PPI trigger config
            0x10C04 => {
                for i in 0..NUM_PPI {
                    let edge = (value >> (i * 2 + 1)) & 1 != 0;
                    cpu.private_interrupts[NUM_SGI + i].trigger = if edge {
                        TriggerType::Edge
                    } else {
                        TriggerType::Level
                    };
                }
            }
            _ => {}
        }
        self.update_all_cpus();
    }

    // =========================================================================
    // CPU-facing helpers (ICC system registers, device level lines)
    // =========================================================================

    /// ICC_PMR_EL1 write.
    pub fn set_priority_mask(&mut self, cpu_id: usize, mask: u8) {
        if let Some(cpu) = self.cpu_interfaces.get_mut(cpu_id) {
            cpu.priority_mask = mask;
        }
        self.update_all_cpus();
    }

    /// ICC_IGRPEN0/1_EL1 write.
    pub fn set_group_enable(&mut self, cpu_id: usize, group1: bool, enabled: bool) {
        if let Some(cpu) = self.cpu_interfaces.get_mut(cpu_id) {
            if group1 {
                cpu.enable_grp1 = enabled;
                cpu.igrpen1 = enabled as u64;
            } else {
                cpu.enable_grp0 = enabled;
                cpu.igrpen0 = enabled as u64;
            }
        }
        self.update_all_cpus();
    }

    /// ICC_DIR_EL1 write. GICv3 ignores it in combined EOI mode
    /// (Arm IHI0069H 12.2.8).
    pub fn deactivate(&mut self, cpu_id: usize, intid: u32) {
        let Some(cpu) = self.cpu_interfaces.get_mut(cpu_id) else {
            return;
        };
        if !cpu.eoi_mode {
            return;
        }
        cpu.deactivate(intid, &mut self.spis);
        self.update_all_cpus();
    }

    /// ICC_SGI1R_EL1 write: raise an SGI. On this single-/few-CPU machine the
    /// target list is interpreted over the local cluster (IRM targets all).
    pub fn raise_sgi(&mut self, value: u64) {
        self.raise_sgi_from(0, value);
    }
}

impl Default for Gic {
    fn default() -> Self {
        Self::new(GicConfig::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_interrupt_state() {
        let mut state = InterruptState::Inactive;
        assert!(!state.is_pending());
        assert!(!state.is_active());

        state.set_pending();
        assert!(state.is_pending());
        assert!(!state.is_active());

        state.set_active();
        assert!(!state.is_pending());
        assert!(state.is_active());

        state.set_pending();
        assert!(state.is_pending());
        assert!(state.is_active());
        assert_eq!(state, InterruptState::ActivePending);
    }

    #[test]
    fn test_gic_creation() {
        let gic = Gic::new(GicConfig::default());
        assert!(!gic.pending_interrupt(0));
    }

    #[test]
    fn test_sgi() {
        let mut gic = Gic::new(GicConfig::default());
        gic.write_dist(0, 2);

        // Enable group 1 and set priority mask
        if let Some(cpu) = gic.cpu_mut(0) {
            cpu.enable_grp1 = true;
            cpu.priority_mask = 0xFF;
            cpu.private_interrupts[0].enabled = true;
            cpu.private_interrupts[0].priority = 0x80;
        }

        // Send SGI
        gic.send_sgi(0, 1, false);

        // Should have pending interrupt
        assert!(gic.pending_interrupt(0));

        // Acknowledge
        let intid = gic.acknowledge(0);
        assert_eq!(intid, 0);

        // End of interrupt
        gic.end_of_interrupt(0, intid);
        assert!(!gic.pending_interrupt(0));
    }

    #[test]
    fn test_spi() {
        let mut gic = Gic::new(GicConfig::default());
        gic.write_dist(0, 2);

        // Configure SPI 32
        gic.set_enabled(32, true);
        gic.set_priority(32, 0x80);
        gic.set_routing(32, RoutingMode::Affinity(0));

        // Enable CPU interface
        if let Some(cpu) = gic.cpu_mut(0) {
            cpu.enable_grp1 = true;
            cpu.priority_mask = 0xFF;
        }

        // Set pending
        gic.set_pending(32);
        assert!(gic.pending_interrupt(0));

        // Acknowledge and EOI
        let intid = gic.acknowledge(0);
        assert_eq!(intid, 32);

        gic.end_of_interrupt(0, intid);
        // Level-sensitive - still pending
        assert!(gic.pending_interrupt(0));

        // Clear pending
        gic.clear_pending(32);
        assert!(!gic.pending_interrupt(0));
    }

    #[test]
    fn test_eoi_and_deactivate_ignore_unallocated_intids() {
        let mut gic = Gic::new(GicConfig::default());
        if let Some(cpu) = gic.cpu_mut(0) {
            cpu.active_priorities.push((0, 0x80));
            cpu.running_priority = 0x80;
        }

        let first_unallocated_spi = SPI_START + GicConfig::default().num_spis as u32;
        for intid in [
            first_unallocated_spi,
            MAX_INTID as u32,
            INTID_SPURIOUS - 1,
            INTID_SPURIOUS,
            u32::MAX,
        ] {
            gic.end_of_interrupt(0, intid);
            gic.deactivate(0, intid);
        }

        let cpu = gic.cpu(0).unwrap();
        assert_eq!(cpu.active_priorities, vec![(0, 0x80)]);
        assert_eq!(cpu.running_priority, 0x80);
    }

    #[test]
    fn test_dist_registers() {
        let gic = Gic::new(GicConfig::default());

        // GICD_TYPER
        let typer = gic.read_dist(0x0004);
        assert!((typer & 0x1F) > 0); // IT_Lines

        // GICD_IIDR
        let iidr = gic.read_dist(0x0008);
        assert_eq!(iidr & 0xFFF, 0x43B); // ARM implementer
    }
}

#[cfg(test)]
mod source_tests;

#[cfg(test)]
mod forwarding_tests;

#[cfg(test)]
mod cpu_interface_tests;

#[cfg(test)]
mod discovery_tests;
