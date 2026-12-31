//! Construction of a CPU in its architectural reset state.

use std::collections::HashSet;

use super::{AArch64Config, AArch64Cpu};
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
use crate::aarch64::jit::Aarch64JitState;
use crate::aarch64::jit::NativeExecution;
use crate::aarch64::memory::mmu::Mmu;
use crate::aarch64::sysregs::SystemRegisters;
use crate::aarch64::{NUM_ELS, NUM_GPRS, NUM_SIMD_REGS};
use rax_devices_arm::gic::Gic;
use rax_model_arm::common::memory::ArmMemory;

impl AArch64Cpu {
    /// Create a new AArch64 CPU.
    pub fn new(mut config: AArch64Config, memory: Box<dyn ArmMemory>) -> Self {
        config.num_breakpoints = config.num_breakpoints.clamp(2, 16);
        config.num_watchpoints = config.num_watchpoints.clamp(2, 16);
        let gic = config
            .gic_config
            .as_ref()
            .map(|gc| std::sync::Arc::new(std::sync::Mutex::new(Gic::new(gc.clone()))));
        let gic_irq_line = gic
            .as_ref()
            .and_then(|g| g.lock().ok().and_then(|g| g.irq_line(0)));

        let mut cpu = Self {
            x: [0; NUM_GPRS],
            sp_el: [0; NUM_ELS],
            pc: 0,

            nzcv: 0,
            daif: 0xF, // All exceptions masked on reset
            current_el: config.initial_el,
            sp_sel: config.initial_el != 0, // EL0 has only the EL0t mode.
            aarch32: None,
            aarch32_monitor: Default::default(),
            pan: false,
            uao: false,
            dit: false,
            ssbs: false,
            tco: false,
            btype: 0,
            il: false,
            ss: false,

            v: [0; NUM_SIMD_REGS],
            fpcr: 0,
            fpsr: 0,

            // SVE: Default VL=128 bits (16 bytes)
            sve_vl: 128,
            z_upper: [0; 32],
            svcr: 0,
            za: [0; 16],
            sve_p: [0; 16],
            sve_ffr: 0,

            sysregs: SystemRegisters::new(),
            mmu: Mmu::new(),
            gic,
            gic_cpu_id: 0,
            gic_shared: false,
            nonsecure_reset: false,
            gic_irq_line,
            timer_levels: (false, false),
            system_counter: None,
            instruction_guarded: std::sync::atomic::AtomicBool::new(false),
            last_fault_level: std::sync::atomic::AtomicU8::new(0),
            tbi_tag: std::sync::atomic::AtomicU64::new(0),
            fault_log_budget: 64,
            pc_ring: [0; 64],
            pc_ring_idx: 0,
            memory,

            insn_count: 0,
            last_instruction_size: 4,
            cycle_count: 0,
            el0_cycle_counter: None,
            pc_bounds: None,
            attempts: Default::default(),
            access_log: Default::default(),
            skips_tag_checks: false,
            execution: NativeExecution::default(),
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "aarch64", target_arch = "x86_64")
            ))]
            jit: Aarch64JitState::default(),
            halted: false,
            wfi: false,
            wfe: false,
            event_register: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            kick: std::sync::Arc::new(rax_core::sync::kick::VcpuKick::new()),
            cluster_coherency: None,
            seen_tlbi_epoch: 0,
            seen_ic_epoch: 0,
            pending_exceptions: Vec::new(),

            breakpoints: HashSet::new(),
            watchpoints: Vec::new(),

            config,
        };
        cpu.initialize_reset_control_state();
        cpu.update_pauth_id_registers();
        cpu.update_debug_id_registers();
        cpu
    }
}
