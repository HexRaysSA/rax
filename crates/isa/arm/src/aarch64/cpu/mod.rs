//! The AArch64 CPU type, its configuration, state access and stepping loop.

use std::collections::HashSet;
use std::fmt::Debug;

use super::memory::mmu::Mmu;
use super::sysregs::SystemRegisters;
use super::{NUM_ELS, NUM_GPRS, NUM_SIMD_REGS};
use crate::aarch64::execute::math::mask_fpsr;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
use crate::aarch64::jit::Aarch64JitState;
use crate::aarch64::jit::NativeExecution;
use crate::aarch64::system::SystemCounterBinding;

use rax_core::attempt::AttemptLog;
use rax_devices_arm::gic::Gic;
use rax_memory::log::AccessLog;
use rax_model_arm::aarch64::aarch32_state;
use rax_model_arm::common::cpu::{
    ArmCpu, ArmError, ArmException, ArmProfile, ArmVersion, CpuExit, ProcessorState, WatchpointKind,
};
use rax_model_arm::common::features::ArmFeatures;
use rax_model_arm::common::memory::ArmMemory;

mod checkpoint;
mod coherency;
mod config;
mod construction;
mod entry;
#[cfg(test)]
mod event_tests;
mod events;
mod identity;
mod instruction;
mod interrupt_binding;
mod registers;
mod state;
#[cfg(feature = "test-instrumentation")]
mod test_support;
#[cfg(test)]
pub(super) mod tests;
#[cfg(test)]
mod user_cycle_counter_tests;
mod user_mode;

pub use crate::aarch64::system::SystemCounterState;
pub use checkpoint::CoreCheckpoint;
pub use coherency::Aarch64ClusterCoherency;
pub use config::AArch64Config;
pub use user_mode::UserDebugRegisters;

// =============================================================================
// AArch64 CPU
// =============================================================================

/// AArch64 CPU emulator.
pub struct AArch64Cpu {
    // Note: Debug derived manually below due to Box<dyn ArmMemory>
    // =========================================================================
    // General Purpose Registers
    // =========================================================================
    /// X0-X30 (64-bit general purpose registers).
    pub(super) x: [u64; NUM_GPRS],

    /// Stack pointers for each EL.
    pub(super) sp_el: [u64; NUM_ELS],

    /// Program Counter.
    pub(super) pc: u64,

    // =========================================================================
    // Processor State (PSTATE)
    // =========================================================================
    /// NZCV condition flags.
    pub(super) nzcv: u8,

    /// DAIF interrupt masks (D, A, I, F).
    pub(super) daif: u8,

    /// Current exception level (0-3).
    pub(super) current_el: u8,

    /// SP selection (false = SP_EL0, true = SP_ELx).
    pub(super) sp_sel: bool,

    /// Active AArch32-specific PSTATE fields; X/V registers remain shared.
    pub(super) aarch32: Option<aarch32_state::Aarch32Pstate>,
    pub(super) aarch32_monitor: crate::aarch32::execute::instructions::ExclusiveMonitor,

    /// PAN (Privileged Access Never).
    pub(super) pan: bool,

    /// UAO (User Access Override).
    pub(super) uao: bool,

    /// DIT (Data Independent Timing).
    pub(super) dit: bool,

    /// SSBS (Speculative Store Bypass Safe).
    pub(super) ssbs: bool,

    /// TCO (Tag Check Override).
    pub(super) tco: bool,

    /// BTYPE (Branch Type for BTI).
    pub(super) btype: u8,

    /// IL (Illegal execution state).
    pub(super) il: bool,

    /// SS (Software Step).
    pub(super) ss: bool,

    // =========================================================================
    // SIMD/FP Registers
    // =========================================================================
    /// V0-V31 (128-bit SIMD/FP registers).
    pub(super) v: [u128; NUM_SIMD_REGS],

    /// Floating-point Control Register.
    pub(super) fpcr: u32,

    /// Floating-point Status Register.
    pub(super) fpsr: u32,

    // =========================================================================
    // SVE (Scalable Vector Extension)
    // =========================================================================
    /// Vector length in bits for the direct interpreter (128 or 256).
    pub(super) sve_vl: u16,
    pub(super) z_upper: [u128; 32],
    pub(super) svcr: u8,
    pub(super) za: [u128; 16],

    /// SVE Predicate registers P0-P15.
    /// Each bit corresponds to one byte of the vector (VL/8 bits per predicate).
    /// For VL=128: 16 bits, VL=256: 32 bits, etc.
    /// We use u32 to support up to VL=256.
    pub(super) sve_p: [u32; 16],

    /// First-fault register (FFR) - special predicate for first-fault loads.
    pub(super) sve_ffr: u32,

    // =========================================================================
    // System Registers
    // =========================================================================
    /// All system registers.
    pub(super) sysregs: SystemRegisters,

    // =========================================================================
    // MMU
    // =========================================================================
    /// Memory Management Unit.
    pub(super) mmu: Mmu,

    // =========================================================================
    // GIC
    // =========================================================================
    /// Generic Interrupt Controller, shared with the memory bridge so that
    /// distributor/redistributor MMIO and the CPU's ICC system registers
    /// observe the same state.
    pub(super) gic: Option<std::sync::Arc<std::sync::Mutex<Gic>>>,
    pub(super) gic_cpu_id: usize,
    gic_shared: bool,
    pub(super) nonsecure_reset: bool,
    /// Lock-free mirror of this CPU's GIC IRQ line (published by the GIC on
    /// every state change); checked on the hot path of `step_system`.
    pub(super) gic_irq_line: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    /// Cached generic-timer output levels mirrored into GIC PPIs (virt PPI 27,
    /// phys PPI 30); avoids locking the GIC when nothing changed.
    pub(super) timer_levels: (bool, bool),
    /// Target-owned common system counter; standalone cores retain local ticks.
    pub(super) system_counter: Option<SystemCounterBinding>,
    /// Guarded-page attribute of the most recent successful instruction fetch.
    pub(super) instruction_guarded: std::sync::atomic::AtomicBool,
    /// Translation level of the most recent MMU fault, for abort syndromes.
    /// (Atomic only for interior mutability behind `&self`; the CPU is
    /// single-threaded.)
    pub(super) last_fault_level: std::sync::atomic::AtomicU8,
    /// Bits [63:56] of the most recent data address whose top byte
    /// translation ignored (TBI), with bit 0 set; 0 when the most recent
    /// data address kept its top byte. A fault on that access reports the
    /// address with its tag restored. (Atomic only for interior mutability
    /// behind `&self`.)
    pub(super) tbi_tag: std::sync::atomic::AtomicU64,
    /// Remaining debug-log quota for delivered faults.
    pub(super) fault_log_budget: u32,
    /// Ring buffer of recently executed PCs (boot debugging).
    pub(super) pc_ring: [u64; 64],
    pub(super) pc_ring_idx: usize,

    // =========================================================================
    // Memory
    // =========================================================================
    /// Physical memory.
    pub(super) memory: Box<dyn ArmMemory>,

    // =========================================================================
    // Execution State
    // =========================================================================
    /// Instruction count.
    pub(super) insn_count: u64,

    /// Width of the current instruction, for precise AArch32 exception IL.
    pub(super) last_instruction_size: u8,

    /// Cycle count.
    pub(super) cycle_count: u64,

    /// Trusted process-personality read source, not architectural PMU state.
    /// The argument is this core's modulo-2^64 retired-cycle count.
    pub(super) el0_cycle_counter: Option<fn(u64) -> u64>,

    /// Optional half-open `[lo, hi)` PC clamp for bounded user execution (used
    /// by Windows ARM64EC homogeneous code ranges so neither native regions nor
    /// budgeted interpreter steps execute across an ISA boundary).
    pub(super) pc_bounds: Option<(u64, u64)>,

    /// What the interpreter attempts, for an owner that observes execution.
    pub(super) attempts: AttemptLog,

    /// What the interpreter loads and stores, for the same owner.
    pub(super) access_log: AccessLog,

    /// The accesses of the current instruction compare no allocation tags.
    pub(super) skips_tag_checks: bool,

    /// Portable native continuation and per-instance execution policy.
    pub(super) execution: NativeExecution,

    /// SMIR hot-block JIT tier state (region cache + hotness counters). Present
    /// on aarch64 and x86_64 hosts with the `smir-jit` feature.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    pub(super) jit: Aarch64JitState,

    /// CPU halted.
    pub(super) halted: bool,

    /// Waiting for interrupt.
    pub(super) wfi: bool,

    /// Waiting for event.
    pub(super) wfe: bool,

    /// Event signaled.
    pub(super) event_register: std::sync::Arc<std::sync::atomic::AtomicBool>,

    /// Asynchronous host wakeup / JIT safepoint kick handle.
    pub(super) kick: std::sync::Arc<rax_core::sync::kick::VcpuKick>,

    /// Shared SMP cluster coherency epochs for cross-PE TLBI / IC broadcasts.
    pub(super) cluster_coherency: Option<std::sync::Arc<Aarch64ClusterCoherency>>,
    /// Last observed `cluster_coherency.tlbi_epoch`.
    pub(super) seen_tlbi_epoch: u64,
    /// Last observed `cluster_coherency.ic_epoch`.
    pub(super) seen_ic_epoch: u64,

    /// Pending exceptions.
    pub(super) pending_exceptions: Vec<ArmException>,

    // =========================================================================
    // Debug
    // =========================================================================
    /// Breakpoints (PC addresses).
    pub(super) breakpoints: HashSet<u64>,

    /// Watchpoints (address, size, kind).
    pub(super) watchpoints: Vec<(u64, usize, WatchpointKind)>,

    // =========================================================================
    // Configuration
    // =========================================================================
    /// CPU configuration.
    pub(super) config: AArch64Config,
}

impl std::fmt::Debug for AArch64Cpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AArch64Cpu")
            .field("pc", &format_args!("0x{:016x}", self.pc))
            .field("current_el", &self.current_el)
            .field("sp_sel", &self.sp_sel)
            .field("nzcv", &format_args!("{:04b}", self.nzcv))
            .field("daif", &format_args!("{:04b}", self.daif))
            .field("insn_count", &self.insn_count)
            .field("halted", &self.halted)
            .finish_non_exhaustive()
    }
}

impl AArch64Cpu {
    /// Access this core's asynchronous wakeup / JIT safepoint kick handle.
    pub fn kick(&self) -> &std::sync::Arc<rax_core::sync::kick::VcpuKick> {
        &self.kick
    }

    /// Replace this core's asynchronous wakeup / JIT safepoint kick handle.
    pub fn set_kick(&mut self, kick: std::sync::Arc<rax_core::sync::kick::VcpuKick>) {
        self.kick = kick;
    }

    /// Shared handle to the GIC (for the platform memory bridge to service
    /// distributor/redistributor MMIO).
    pub fn gic_handle(&self) -> Option<std::sync::Arc<std::sync::Mutex<Gic>>> {
        self.gic.clone()
    }

    /// Recently executed PCs, oldest first (boot debugging).
    pub fn recent_pcs(&self) -> Vec<u64> {
        let mut out = Vec::with_capacity(self.pc_ring.len());
        for i in 0..self.pc_ring.len() {
            let pc = self.pc_ring[(self.pc_ring_idx + i) % self.pc_ring.len()];
            if pc != 0 {
                out.push(pc);
            }
        }
        out
    }

    /// Restrict bounded user execution and JIT region admission to `[lo, hi)`.
    pub fn set_pc_bounds(&mut self, bounds: Option<(u64, u64)>) {
        self.pc_bounds = bounds;
    }

    /// Active half-open `[lo, hi)` PC clamp, if any.
    #[inline]
    pub fn pc_bounds(&self) -> Option<(u64, u64)> {
        self.pc_bounds
    }

    pub(super) fn step_direct(&mut self, system_mode: bool) -> Result<CpuExit, ArmError> {
        if let Some(error) = self.execution.native_fault.take() {
            return Err(error);
        }
        if self.halted {
            return Ok(CpuExit::Halt);
        }

        // Check for WFI/WFE completion
        if self.wfi {
            self.tick_system(0)?;
            // WFI wakeup is independent of PSTATE.I/F (DDI0487B.a D1.17.2).
            if self.pending_interrupts(system_mode)?.any() {
                self.wfi = false;
            } else {
                return Ok(CpuExit::Wfi);
            }
        }

        if self.wfe {
            self.tick_system(0)?;
            let interrupt = self.pending_interrupts(system_mode)?;
            if self.take_event() || interrupt.deliverable(self).is_some() {
                self.wfe = false;
            } else {
                return Ok(CpuExit::Wfe);
            }
        }

        // Check for pending interrupts
        if let Some(exit) = self.check_pending_interrupts(system_mode)? {
            return Ok(exit);
        }

        // Execute one instruction
        self.execute_instruction(system_mode)
    }
}

// =============================================================================
// ArmCpu Trait Implementation
// =============================================================================

impl ArmCpu for AArch64Cpu {
    fn step(&mut self) -> Result<CpuExit, ArmError> {
        self.step_direct(true)
    }

    fn reset(&mut self) {
        // Reset all registers
        self.x = [0; NUM_GPRS];
        self.sp_el = [0; NUM_ELS];
        self.pc = 0;

        self.nzcv = 0;
        self.daif = 0xF; // All exceptions masked
        self.current_el = self.config.initial_el;
        self.sp_sel = self.config.initial_el != 0;
        self.aarch32 = None;
        self.clear_exclusive_monitor();
        self.last_instruction_size = 4;
        self.pan = false;
        self.uao = false;
        self.dit = false;
        self.ssbs = false;
        self.tco = false;
        self.btype = 0;
        self.il = false;
        self.ss = false;

        self.v = [0; NUM_SIMD_REGS];
        self.fpcr = 0;
        self.fpsr = 0;

        // SVE state (mirrors `new()`): reset() previously left predicate/FFR/VL
        // state dirty, which is incorrect after an architectural reset.
        self.sve_vl = 128;
        self.z_upper = [0; 32];
        self.svcr = 0;
        self.za = [0; 16];
        self.sve_p = [0; 16];
        self.sve_ffr = 0;

        self.instruction_guarded
            .store(false, std::sync::atomic::Ordering::Relaxed);
        let mpidr = self.sysregs.mpidr_el1;
        self.sysregs.reset();
        self.sysregs.mpidr_el1 = mpidr;
        self.initialize_reset_control_state();
        if self.nonsecure_reset {
            self.sysregs.scr_el3 |= 1 | (1 << 8);
        }
        self.update_pauth_id_registers();
        self.update_debug_id_registers();
        self.mmu = Mmu::new();
        if !self.gic_shared {
            if let Some(ref gic) = self.gic {
                if let Ok(mut gic) = gic.lock() {
                    gic.reset();
                    self.timer_levels = (false, false);
                }
            } else {
                self.timer_levels = (false, false);
            }
        }
        // These are the last published levels. A retained controller, or a
        // failed controller reset, still needs the next timer poll to withdraw
        // its old outputs before another instruction can observe them.

        self.insn_count = 0;
        self.cycle_count = 0;
        self.el0_cycle_counter = None;
        self.halted = false;
        self.wfi = false;
        self.wfe = false;
        self.clear_event();
        self.pending_exceptions.clear();
        self.execution.native_fault = None;
        self.clear_jit_cache();
        self.breakpoints.clear();
        self.watchpoints.clear();
    }

    fn get_gpr(&self, reg: u8) -> u64 {
        self.get_x(reg)
    }

    fn set_gpr(&mut self, reg: u8, value: u64) {
        self.set_x(reg, value);
    }

    fn get_pc(&self) -> u64 {
        self.pc
    }

    fn set_pc(&mut self, value: u64) {
        // A trusted host selecting a new instruction frontier abandons a
        // previously produced synchronous event; cache/policy changes do not.
        self.execution.native_fault = None;
        self.pc = value;
    }

    fn get_sp(&self) -> u64 {
        self.current_sp()
    }

    fn set_sp(&mut self, value: u64) {
        self.set_current_sp(value);
    }

    fn get_lr(&self) -> u64 {
        if let Some(state) = self.aarch32 {
            let index = aarch32_state::register_index(14, state.mode)
                .expect("validated AArch32 register bank");
            return u64::from(self.x[usize::from(index)] as u32);
        }
        self.get_x(30) // X30 is the link register in AArch64
    }

    fn set_lr(&mut self, value: u64) {
        if let Some(state) = self.aarch32 {
            let index = aarch32_state::register_index(14, state.mode)
                .expect("validated AArch32 register bank");
            let register = &mut self.x[usize::from(index)];
            *register = (*register & 0xffff_ffff_0000_0000) | u64::from(value as u32);
            return;
        }
        self.set_x(30, value);
    }

    fn get_pstate(&self) -> ProcessorState {
        ProcessorState {
            n: self.get_n(),
            z: self.get_z(),
            c: self.get_c(),
            v: self.get_v(),
            q: self.aarch32.is_some_and(|state| state.q),
            ge: self.aarch32.map_or(0, |state| state.ge),
            el: self.current_el,
            sp_sel: self.sp_sel,
            t: self.aarch32.is_some_and(|state| state.t),
            i: (self.daif & 0x2) != 0,
            f: (self.daif & 0x1) != 0,
            a: (self.daif & 0x4) != 0,
            d: (self.daif & 0x8) != 0,
            e: self.aarch32.is_some_and(|state| state.e),
            it_state: self.aarch32.map_or(0, |state| state.it),
            mode: self.aarch32.map_or(0, |state| state.mode),
        }
    }

    fn set_pstate(&mut self, state: ProcessorState) {
        if state.mode & 16 != 0
            && (state.mode == 0x16 || aarch32_state::mode_el(state.mode).is_none())
        {
            return;
        }
        self.set_nzcv(state.n, state.z, state.c, state.v);
        if let Some(mode) = aarch32_state::mode_el(state.mode) {
            if state.mode != 0x16 {
                self.aarch32 = Some(aarch32_state::Aarch32Pstate {
                    mode: state.mode,
                    q: state.q,
                    it: state.it_state,
                    ge: state.ge & 15,
                    e: state.e,
                    t: state.t,
                });
                self.btype = 0;
                self.current_el = mode;
                self.sp_sel = !matches!(state.mode, 0x10 | 0x1f);
            }
        } else {
            self.aarch32 = None;
            self.current_el = state.el;
            self.sp_sel = state.sp_sel;
        }
        self.daif = ((state.d as u8) << 3)
            | ((state.a as u8) << 2)
            | ((state.i as u8) << 1)
            | (state.f as u8);
        self.update_mmu_config();
        self.execution.native_fault = None;
        self.clear_jit_cache();
    }

    fn is_privileged(&self) -> bool {
        self.current_el > 0
    }

    fn is_secure(&self) -> bool {
        // Check SCR_EL3.NS bit
        (self.sysregs.scr_el3 & 1) == 0
    }

    fn current_el(&self) -> u8 {
        self.current_el
    }

    fn read_memory(&self, addr: u64, size: usize) -> Result<Vec<u8>, ArmError> {
        let mut data = vec![0u8; size];
        for i in 0..size {
            data[i] = self.mem_read_u8(addr.wrapping_add(i as u64))?;
        }
        Ok(data)
    }

    fn write_memory(&mut self, addr: u64, data: &[u8]) -> Result<(), ArmError> {
        for (i, &byte) in data.iter().enumerate() {
            self.mem_write_u8(addr.wrapping_add(i as u64), byte)?;
        }
        Ok(())
    }

    fn arch_version(&self) -> ArmVersion {
        self.config.version
    }

    fn profile(&self) -> ArmProfile {
        ArmProfile::A
    }

    fn features(&self) -> ArmFeatures {
        self.config.features
    }

    fn pending_exceptions(&self) -> Vec<ArmException> {
        self.pending_exceptions.clone()
    }

    fn inject_exception(&mut self, exception: ArmException) -> Result<(), ArmError> {
        self.pending_exceptions.push(exception);
        Ok(())
    }

    fn set_breakpoint(&mut self, addr: u64) -> Result<(), ArmError> {
        self.breakpoints.insert(addr);
        Ok(())
    }

    fn clear_breakpoint(&mut self, addr: u64) -> Result<(), ArmError> {
        self.breakpoints.remove(&addr);
        Ok(())
    }

    fn set_watchpoint(
        &mut self,
        addr: u64,
        size: usize,
        kind: WatchpointKind,
    ) -> Result<(), ArmError> {
        // Check if watchpoint already exists
        if !self
            .watchpoints
            .iter()
            .any(|(a, s, k)| *a == addr && *s == size && *k == kind)
        {
            self.watchpoints.push((addr, size, kind));
            self.invalidate_cached_translations();
        }
        Ok(())
    }

    fn clear_watchpoint(&mut self, addr: u64) -> Result<(), ArmError> {
        self.watchpoints.retain(|(a, _, _)| *a != addr);
        Ok(())
    }

    fn instruction_count(&self) -> u64 {
        self.insn_count
    }

    fn cycle_count(&self) -> Option<u64> {
        Some(self.cycle_count)
    }

    fn has_fpu(&self) -> bool {
        true // AArch64 always has FP
    }

    fn get_simd_reg(&self, reg: u8) -> Option<(u64, u64)> {
        if reg < 32 {
            let val = self.v[reg as usize];
            Some((val as u64, (val >> 64) as u64))
        } else {
            None
        }
    }

    fn set_simd_reg(&mut self, reg: u8, low: u64, high: u64) -> Result<(), ArmError> {
        if reg < 32 {
            self.v[reg as usize] = (high as u128) << 64 | (low as u128);
            Ok(())
        } else {
            Err(ArmError::InvalidRegister(reg))
        }
    }

    fn get_fpcr(&self) -> Option<u32> {
        Some(self.fpcr_value())
    }

    fn set_fpcr(&mut self, value: u32) -> Result<(), ArmError> {
        self.set_fpcr_value(value);
        Ok(())
    }

    fn get_fpsr(&self) -> Option<u32> {
        Some(mask_fpsr(self.fpsr))
    }

    fn set_fpsr(&mut self, value: u32) -> Result<(), ArmError> {
        self.fpsr = mask_fpsr(value);
        Ok(())
    }
}
