//! ARMv6 (ARM1176 / Samsung S3C64xx) vCPU: boots 32-bit ARM Linux on the
//! software emulator.
//!
//! Drives the AArch32 [`Armv7Cpu`] + [`Executor`] over guest memory with:
//!
//! - the ARMv6 short-descriptor MMU ([`crate::isa::arm::mmu_v6`]) applied in the
//!   memory bridge, configured from the CPU's CP15 state each step,
//! - architectural exception delivery (SVC, undef, data/prefetch aborts with
//!   DFSR/DFAR/IFSR/IFAR, IRQ from the VICs),
//! - the S3C64xx platform devices (PL192 VIC pair, Samsung UART console,
//!   PWM timer block, SYSCON/clock block) served at their physical windows.
//!
//! Boot protocol (DT): r0 = 0, r1 = 0xFFFF_FFFF, r2 = DTB physical address,
//! SVC mode, IRQ/FIQ masked, MMU off.

use std::sync::{Arc, Mutex, OnceLock};

use tracing::debug;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

use crate::devices::s3c64xx::{Pl192Vic, S3cPwmTimer, S3cSyscon, S3cUart};
#[path = "context.rs"]
mod context;
#[cfg(all(feature = "smir-jit", target_arch = "x86_64", target_os = "linux"))]
#[path = "jit.rs"]
mod jit;
#[cfg(all(feature = "smir-jit", target_arch = "x86_64", target_os = "linux"))]
#[path = "native.rs"]
mod native;
use crate::backend::emulator::aarch32::{apply_public_registers, apply_public_state, public_state};
use crate::error::{Error, Result};
use crate::isa::arm::decoder::DecodedInsn;
use crate::isa::arm::execution::{ArmMemory, MemoryError};
use crate::isa::arm::mmu_v6::{self, V6Access, V6Fault, V6MmuConfig};
#[cfg(test)]
use crate::isa::arm::vfp::Fpscr;
use crate::isa::arm::{
    Armv7Cpu, Decoder, ExceptionType, ExecResult, ExecutionState, Executor, Mnemonic, ProcessorMode,
};
#[cfg(test)]
use crate::vm::vcpu::Aarch32CpuState;
use crate::vm::vcpu::{CpuState, VCpu, VcpuExit};

/// Physical RAM window (SMDK6410: 128MB at 0x50000000).
pub const S3C_RAM_BASE: u32 = 0x5000_0000;
pub const S3C_RAM_SIZE: u32 = 0x0800_0000;

const VIC0_BASE: u32 = 0x7120_0000;
const VIC1_BASE: u32 = 0x7130_0000;
const SYSCON_BASE: u32 = 0x7E00_F000;
const UART0_BASE: u32 = 0x7F00_5000;
const PWM_BASE: u32 = 0x7F00_6000;

/// Synthetic power-off port for bare-metal guests (NOT real S3C64xx hardware).
/// A 32-bit store of [`POWEROFF_MAGIC`] to this physical address cleanly
/// terminates the machine, mirroring x86 ACPI port `0x604` and AArch64 PSCI
/// `SYSTEM_OFF`. It lives in an otherwise-unused open-bus window one page below
/// SYSCON, which the S3C64xx SoC and 32-bit Linux never touch, so real kernel
/// boots are unaffected — only a guest that deliberately writes the magic exits.
const POWEROFF_BASE: u32 = 0x7E00_E000;
const POWEROFF_MAGIC: u32 = 0xDEAD_0FF0;

/// VIC line assignments (S3C64xx interrupt map).
const VIC0_TIMER_LINES: [u32; 5] = [23, 24, 25, 27, 28];
const VIC1_UART0_LINE: u32 = 5;

/// Instructions per `run()` batch before yielding to the VMM loop.
const BATCH: u32 = 65_536;

/// Last memory fault recorded by the bridge (for DFSR/DFAR reporting).
#[derive(Clone, Copy, Default, serde::Serialize, serde::Deserialize)]
struct LastFault {
    addr: u32,
    fsr: u32,
    domain: u32,
    /// 0=read 1=write 2=execute, bit2 set if privileged.
    access: u32,
}

/// Memory bridge: VA->PA via the v6 MMU, device windows at their physical
/// addresses, RAM through the VMM's guest memory.
struct S3cBridge {
    mem: Arc<GuestMemoryMmap>,
    exclusive: crate::vm::memory::reservations::Monitor,
    inner: std::cell::RefCell<BridgeInner>,
}

/// Mutable bridge internals (RefCell: the executor's read path is `&self`).
struct BridgeInner {
    mmu: V6MmuConfig,
    privileged: bool,
    last_fault: LastFault,
    vic0: Pl192Vic,
    vic1: Pl192Vic,
    pwm: S3cPwmTimer,
    syscon: S3cSyscon,
    uart: Arc<OnceLock<Arc<Mutex<S3cUart>>>>,
    /// Set when the guest stores [`POWEROFF_MAGIC`] to [`POWEROFF_BASE`];
    /// surfaced by [`Armv6Vcpu::run`] as [`VcpuExit::Shutdown`].
    poweroff: bool,
    /// Debug: user-mode write watchpoint (RAX_WATCH_WRITE=<hex VA>).
    watch_va: Option<u32>,
    watch_hit: bool,
    watch_pa: u32,
    watch_access: u32,
}

impl S3cBridge {
    fn translate(
        mem: &GuestMemoryMmap,
        inner: &mut BridgeInner,
        va: u32,
        access: V6Access,
    ) -> std::result::Result<u32, MemoryError> {
        let walk = |pa: u32| -> Option<u32> {
            let mut buf = [0u8; 4];
            mem.read_slice(&mut buf, GuestAddress(pa as u64)).ok()?;
            Some(u32::from_le_bytes(buf))
        };
        match mmu_v6::translate_v6(&inner.mmu, va, inner.privileged, access, walk) {
            Ok(t) => Ok(t.pa),
            Err(V6Fault { fsr, domain }) => {
                inner.last_fault = LastFault {
                    addr: va,
                    fsr,
                    domain,
                    access: match access {
                        V6Access::Read => 0,
                        V6Access::Write => 1,
                        V6Access::Execute => 2,
                    } | if inner.privileged { 4 } else { 0 },
                };
                Err(MemoryError::PermissionDenied(va))
            }
        }
    }
}

impl BridgeInner {
    /// Device window read at a PHYSICAL address. Returns None for RAM.
    fn dev_read(&mut self, pa: u32) -> Option<u32> {
        match pa {
            _ if (VIC0_BASE..VIC0_BASE + 0x1000).contains(&pa) => {
                Some(self.vic0.read(pa - VIC0_BASE))
            }
            _ if (VIC1_BASE..VIC1_BASE + 0x1000).contains(&pa) => {
                Some(self.vic1.read(pa - VIC1_BASE))
            }
            _ if (SYSCON_BASE..SYSCON_BASE + 0x1000).contains(&pa) => {
                Some(self.syscon.read(pa - SYSCON_BASE))
            }
            _ if (UART0_BASE..UART0_BASE + 0x100).contains(&pa) => Some(
                self.uart
                    .get()
                    .and_then(|u| u.lock().ok().map(|mut u| u.read(pa - UART0_BASE)))
                    .unwrap_or(0),
            ),
            _ if (PWM_BASE..PWM_BASE + 0x1000).contains(&pa) => Some(self.pwm.read(pa - PWM_BASE)),
            // RAM?
            _ if (S3C_RAM_BASE..S3C_RAM_BASE + S3C_RAM_SIZE).contains(&pa) => None,
            // Anything else: open bus, reads as zero (probing drivers cope
            // better with RAZ/WI than with aborts).
            _ => Some(0),
        }
    }

    fn dev_write(&mut self, pa: u32, value: u32) -> bool {
        match pa {
            _ if (VIC0_BASE..VIC0_BASE + 0x1000).contains(&pa) => {
                self.vic0.write(pa - VIC0_BASE, value);
                true
            }
            _ if (VIC1_BASE..VIC1_BASE + 0x1000).contains(&pa) => {
                self.vic1.write(pa - VIC1_BASE, value);
                true
            }
            _ if (SYSCON_BASE..SYSCON_BASE + 0x1000).contains(&pa) => {
                self.syscon.write(pa - SYSCON_BASE, value);
                true
            }
            _ if (UART0_BASE..UART0_BASE + 0x100).contains(&pa) => {
                if let Some(u) = self.uart.get() {
                    if let Ok(mut u) = u.lock() {
                        u.write(pa - UART0_BASE, value);
                    }
                }
                true
            }
            _ if (PWM_BASE..PWM_BASE + 0x1000).contains(&pa) => {
                self.pwm.write(pa - PWM_BASE, value);
                true
            }
            _ if (POWEROFF_BASE..POWEROFF_BASE + 0x1000).contains(&pa) => {
                if value == POWEROFF_MAGIC {
                    self.poweroff = true;
                }
                true
            }
            _ if (S3C_RAM_BASE..S3C_RAM_BASE + S3C_RAM_SIZE).contains(&pa) => false,
            _ => true, // WI
        }
    }

    fn read_pa(
        &mut self,
        mem: &GuestMemoryMmap,
        pa: u32,
        buf: &mut [u8],
    ) -> std::result::Result<(), MemoryError> {
        if buf.len() <= 4 && !(S3C_RAM_BASE..S3C_RAM_BASE + S3C_RAM_SIZE).contains(&pa) {
            if let Some(v) = self.dev_read(pa & !0x3) {
                let lane = (pa & 0x3) as usize;
                let bytes = v.to_le_bytes();
                for (i, b) in buf.iter_mut().enumerate() {
                    *b = *bytes.get(lane + i).unwrap_or(&0);
                }
                return Ok(());
            }
        }
        mem.read_slice(buf, GuestAddress(pa as u64))
            .map_err(|_| MemoryError::BusError(pa))
    }

    fn write_pa(
        &mut self,
        mem: &GuestMemoryMmap,
        pa: u32,
        data: &[u8],
    ) -> std::result::Result<(), MemoryError> {
        if data.len() <= 4 {
            let reg = pa & !0x3;
            let lane = (pa & 0x3) as usize;
            // Only consult devices when the address is outside RAM.
            if !(S3C_RAM_BASE..S3C_RAM_BASE + S3C_RAM_SIZE).contains(&pa) {
                let mut cur = self.dev_read(reg).unwrap_or(0).to_le_bytes();
                for (i, b) in data.iter().enumerate() {
                    if lane + i < 4 {
                        cur[lane + i] = *b;
                    }
                }
                self.dev_write(reg, u32::from_le_bytes(cur));
                return Ok(());
            }
        }
        crate::vm::memory::reservations::write(mem, u64::from(pa), data)
            .map_err(|_| MemoryError::BusError(pa))
    }
}

impl S3cBridge {
    fn access(
        &self,
        addr: u32,
        access: V6Access,
        data: Option<&[u8]>,
        out: Option<&mut [u8]>,
    ) -> std::result::Result<(), MemoryError> {
        let mut inner = self.inner.borrow_mut();
        let pa = self.translate_watched(&mut inner, addr, access)?;
        if let Some(buf) = out {
            inner.read_pa(&self.mem, pa, buf)
        } else if let Some(d) = data {
            inner.write_pa(&self.mem, pa, d)
        } else {
            Ok(())
        }
    }

    fn exclusive_address(
        &self,
        va: u32,
        access: V6Access,
    ) -> std::result::Result<u32, MemoryError> {
        let pa = self.translate_watched(&mut self.inner.borrow_mut(), va, access)?;
        if !(S3C_RAM_BASE..S3C_RAM_BASE + S3C_RAM_SIZE).contains(&pa) {
            return Err(MemoryError::BusError(pa));
        }
        Ok(pa)
    }

    fn translate_watched(
        &self,
        inner: &mut BridgeInner,
        addr: u32,
        access: V6Access,
    ) -> std::result::Result<u32, MemoryError> {
        let watched = inner.watch_va.is_some_and(|w| addr & !3 == w);
        let pa = Self::translate(&self.mem, inner, addr, access)?;
        if watched {
            inner.watch_hit = true;
            inner.watch_pa = pa;
            inner.watch_access = match access {
                V6Access::Read => 0,
                V6Access::Write => 1,
                V6Access::Execute => 2,
            } | if inner.privileged { 4 } else { 0 };
        }
        Ok(pa)
    }
}

impl ArmMemory for S3cBridge {
    fn load_exclusive(
        &mut self,
        addr: u32,
        size: u8,
    ) -> Option<std::result::Result<u64, MemoryError>> {
        let result = self.exclusive_address(addr, V6Access::Read).and_then(|pa| {
            crate::backend::emulator::aarch32::exclusive::load(
                &self.exclusive,
                &self.mem,
                pa,
                size,
                false,
            )
            .map_err(|_| MemoryError::BusError(pa))
        });
        if result.is_err() {
            self.exclusive.clear();
        }
        Some(result)
    }

    fn store_exclusive(
        &mut self,
        addr: u32,
        size: u8,
        value: u64,
    ) -> Option<std::result::Result<bool, MemoryError>> {
        let result = self
            .exclusive_address(addr, V6Access::Write)
            .and_then(|pa| {
                crate::backend::emulator::aarch32::exclusive::store(
                    &self.exclusive,
                    &self.mem,
                    pa,
                    size,
                    value,
                    false,
                )
                .map_err(|_| MemoryError::BusError(pa))
            });
        if result.is_err() {
            self.exclusive.clear();
        }
        Some(result)
    }

    fn clear_exclusive(&mut self) {
        self.exclusive.clear();
    }

    fn read_word(&self, addr: u32) -> std::result::Result<u32, MemoryError> {
        let mut b = [0u8; 4];
        self.access(addr, V6Access::Read, None, Some(&mut b))?;
        Ok(u32::from_le_bytes(b))
    }

    fn write_word(&mut self, addr: u32, value: u32) -> std::result::Result<(), MemoryError> {
        self.access(addr, V6Access::Write, Some(&value.to_le_bytes()), None)
    }

    fn read_halfword(&self, addr: u32) -> std::result::Result<u16, MemoryError> {
        let mut b = [0u8; 2];
        self.access(addr, V6Access::Read, None, Some(&mut b))?;
        Ok(u16::from_le_bytes(b))
    }

    fn write_halfword(&mut self, addr: u32, value: u16) -> std::result::Result<(), MemoryError> {
        self.access(addr, V6Access::Write, Some(&value.to_le_bytes()), None)
    }

    fn read_byte(&self, addr: u32) -> std::result::Result<u8, MemoryError> {
        let mut b = [0u8; 1];
        self.access(addr, V6Access::Read, None, Some(&mut b))?;
        Ok(b[0])
    }

    fn write_byte(&mut self, addr: u32, value: u8) -> std::result::Result<(), MemoryError> {
        self.access(addr, V6Access::Write, Some(&[value]), None)
    }
}

/// ARMv6 vCPU backed by the AArch32 interpreter.
pub struct Armv6Vcpu {
    id: u32,
    cpu: Armv7Cpu,
    bridge: S3cBridge,
    decoder: Decoder,
    uart: Arc<OnceLock<Arc<Mutex<S3cUart>>>>,
    insn_count: u64,
    excl: crate::isa::arm::instructions::ExclusiveMonitor,
    pc_ring: [u32; 512],
    pc_ring_idx: usize,
    vector_log_budget: u32,
    trace_log_budget: u32,
    trace_pcs: Vec<u32>,
    fault_log_budget: u32,
    last_heartbeat: crate::host::time::Instant,
    shutdown: bool,
    checkpoint_publication: Option<context::PreparedPublication>,
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64", target_os = "linux"))]
    jit: jit::Jit,
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64", target_os = "linux"))]
    coordinated_jit: bool,
}

impl Armv6Vcpu {
    pub(crate) fn configure_fp_profile(&mut self, isa: crate::config::Aarch32Isa) {
        self.cpu.configure_fp_profile(isa);
        self.clear_jit();
    }

    fn clear_jit(&mut self) {
        #[cfg(all(feature = "smir-jit", target_arch = "x86_64", target_os = "linux"))]
        self.jit.clear();
    }

    pub(crate) fn set_coordinated_jit(&mut self, _enabled: bool) {
        #[cfg(all(feature = "smir-jit", target_arch = "x86_64", target_os = "linux"))]
        {
            self.coordinated_jit = _enabled;
        }
    }

    pub(super) fn coordinated_jit(&self) -> bool {
        #[cfg(all(feature = "smir-jit", target_arch = "x86_64", target_os = "linux"))]
        return self.coordinated_jit;
        #[cfg(not(all(feature = "smir-jit", target_arch = "x86_64", target_os = "linux")))]
        false
    }

    pub(crate) fn join_event_group(
        &mut self,
        group: &Arc<crate::isa::arm::aarch32::events::EventGroup>,
    ) {
        self.cpu.join_event_group(group);
    }

    pub fn new(id: u32, mem: Arc<GuestMemoryMmap>) -> Self {
        let uart = Arc::new(OnceLock::new());
        let bridge = S3cBridge {
            exclusive: crate::vm::memory::reservations::MemoryDomain::for_memory(&mem).register(),
            mem,
            inner: std::cell::RefCell::new(BridgeInner {
                mmu: V6MmuConfig::default(),
                privileged: true,
                last_fault: LastFault::default(),
                vic0: Pl192Vic::new(),
                vic1: Pl192Vic::new(),
                pwm: S3cPwmTimer::new(),
                syscon: S3cSyscon::new(),
                uart: uart.clone(),
                watch_va: std::env::var("RAX_WATCH_WRITE")
                    .ok()
                    .and_then(|v| u32::from_str_radix(v.trim_start_matches("0x"), 16).ok()),
                poweroff: false,
                watch_hit: false,
                watch_pa: 0,
                watch_access: 0,
            }),
        };
        let mut cpu = Armv7Cpu::new();
        // Identify as an ARM1176JZF-S (ARMv6K), the CPU this kernel's
        // proc-v6 support matches. The v6 cache-type register format matters
        // to cacheid_init().
        cpu.cp15.midr = 0x410F_B767;
        cpu.cp15.ctr = 0x1D15_2152;
        Armv6Vcpu {
            id,
            cpu,
            bridge,
            decoder: Decoder::new_aarch32(),
            uart,
            insn_count: 0,
            excl: crate::isa::arm::instructions::ExclusiveMonitor::default(),
            pc_ring: [0; 512],
            pc_ring_idx: 0,
            vector_log_budget: 60,
            trace_log_budget: 300,
            trace_pcs: std::env::var("RAX_TRACE_PC")
                .ok()
                .map(|v| {
                    v.split(',')
                        .filter_map(|a| u32::from_str_radix(a.trim_start_matches("0x"), 16).ok())
                        .collect()
                })
                .unwrap_or_default(),
            fault_log_budget: 32,
            last_heartbeat: crate::host::time::Instant::now(),
            shutdown: false,
            checkpoint_publication: None,
            #[cfg(all(feature = "smir-jit", target_arch = "x86_64", target_os = "linux"))]
            jit: jit::Jit::new(),
            #[cfg(all(feature = "smir-jit", target_arch = "x86_64", target_os = "linux"))]
            coordinated_jit: false,
        }
    }

    /// Refresh the bridge's MMU view from CP15 and the current mode.
    fn sync_mmu(&mut self) {
        let cp = &self.cpu.cp15;
        let mut inner = self.bridge.inner.borrow_mut();
        inner.mmu = V6MmuConfig {
            enabled: cp.sctlr.m(),
            ttbr0: cp.ttbr0 as u32,
            ttbr1: cp.ttbr1 as u32,
            ttbcr_n: cp.ttbcr & 0x7,
            dacr: cp.dacr,
            afe: false,
        };
        inner.privileged = self.cpu.cpsr.mode != ProcessorMode::User as u8;
    }

    /// Update VIC line levels from device state and return whether the CPU
    /// IRQ input is asserted.
    fn sync_irqs(&mut self) -> bool {
        let mut inner = self.bridge.inner.borrow_mut();
        for (t, line) in VIC0_TIMER_LINES.iter().enumerate() {
            let lvl = inner.pwm.irq_pending(t);
            inner.vic0.set_line(*line, lvl);
        }
        let uart_lvl = self
            .uart
            .get()
            .and_then(|u| u.lock().ok().map(|u| u.irq_pending()))
            .unwrap_or(false);
        inner.vic1.set_line(VIC1_UART0_LINE, uart_lvl);
        inner.vic0.irq_asserted() || inner.vic1.irq_asserted()
    }

    fn take_exception(&mut self, exc: ExceptionType) {
        let vbar = self.cpu.cp15.sctlr.vector_base();
        let mut exec = Executor::with_vbar(&mut self.cpu, &mut self.bridge, vbar);
        exec.exclusive_monitor = self.excl.clone();
        exec.take_exception(exc);
        self.excl = exec.exclusive_monitor.clone();
    }

    /// Execute one instruction with full system semantics.
    fn step(&mut self) -> StepOutcome {
        self.sync_mmu();
        self.bridge.inner.borrow_mut().pwm.tick(1);

        // IRQ delivery. A pending interrupt wakes WFI even while CPSR.I is
        // set (the architectural WFI wake condition); it is only DELIVERED
        // once IRQs are unmasked.
        let irq_pending = self.sync_irqs();
        let interrupt_unmasked = irq_pending && !self.cpu.cpsr.i;
        self.cpu.poll_wait(irq_pending, interrupt_unmasked);
        if interrupt_unmasked {
            let from = self.cpu.regs[15];
            self.take_exception(ExceptionType::Irq);
            if self.fault_log_budget > 0 {
                debug!(
                    from = format!("{from:#x}"),
                    to = format!("{:#x}", self.cpu.regs[15]),
                    insns = self.insn_count,
                    "irq delivered"
                );
            }
            return StepOutcome::Progress;
        }

        if self.cpu.is_halted {
            // Let time advance faster while idle so timer deadlines arrive.
            self.bridge.inner.borrow_mut().pwm.tick(256);
            return StepOutcome::Idle;
        }

        if let Some(exception) = ExceptionType::for_illegal_aarch32_state(&self.cpu) {
            self.take_exception(exception);
            return StepOutcome::Progress;
        }
        let pc = self.cpu.regs[15];
        self.pc_ring[self.pc_ring_idx] = pc;
        self.pc_ring_idx = (self.pc_ring_idx + 1) % self.pc_ring.len();
        let is_thumb = self.cpu.cpsr.t;

        // Fetch (with prefetch-abort delivery). Decode bytes are kept in
        // MEMORY order (hw1 then hw2) — the decoder reads hw1 from bytes[0..2]
        // and hw2 from bytes[2..4], so a 32-bit Thumb word must not be packed
        // as (hw1<<16)|hw2 and little-endian-serialised (that swaps the
        // halfwords).
        let mut insn_len = 4u32;
        let mut decode_bytes = [0u8; 4];
        let raw = if is_thumb {
            let hw1 = match self.bridge.read_halfword(pc) {
                Ok(v) => v,
                Err(_) => return self.prefetch_abort(pc),
            };
            decode_bytes[0..2].copy_from_slice(&hw1.to_le_bytes());
            if (hw1 >> 11) >= 0x1D {
                let hw2 = match self.bridge.read_halfword(pc.wrapping_add(2)) {
                    Ok(v) => v,
                    Err(_) => return self.prefetch_abort(pc),
                };
                decode_bytes[2..4].copy_from_slice(&hw2.to_le_bytes());
                ((hw1 as u32) << 16) | hw2 as u32
            } else {
                insn_len = 2;
                hw1 as u32
            }
        } else {
            let w = match self.bridge.read_word(pc) {
                Ok(v) => v,
                Err(_) => return self.prefetch_abort(pc),
            };
            decode_bytes.copy_from_slice(&w.to_le_bytes());
            w
        };
        // Patch up the fetch's fault classification (translate() recorded a
        // data-style fault; prefetch aborts report via IFSR/IFAR instead).

        if self.trace_pcs.contains(&pc) && self.trace_log_budget > 0 {
            self.trace_log_budget -= 1;
            let regs: Vec<String> = (0..16)
                .map(|i| format!("r{i}={:#x}", self.cpu.regs[i]))
                .collect();
            debug!(
                regs = regs.join(" "),
                cpsr = format!("{:#x}", self.cpu.cpsr.to_u32()),
                insns = self.insn_count,
                "trace-pc hit"
            );
        }
        if pc >= 0xFFFF_0000 && self.vector_log_budget > 0 {
            self.vector_log_budget -= 1;
            debug!(
                pc = format!("{pc:#x}"),
                raw = format!("{raw:#010x}"),
                lr = format!("{:#x}", self.cpu.regs[14]),
                sp = format!("{:#x}", self.cpu.regs[13]),
                cpsr = format!("{:#x}", self.cpu.cpsr.to_u32()),
                insns = self.insn_count,
                "vector-page exec"
            );
        }

        let state = if is_thumb {
            ExecutionState::Thumb
        } else {
            ExecutionState::Aarch32
        };
        let slice: &[u8] = if insn_len == 2 {
            &decode_bytes[..2]
        } else {
            &decode_bytes
        };
        self.decoder.set_state(state);
        #[cfg(all(feature = "smir-jit", target_arch = "x86_64", target_os = "linux"))]
        if self.jit.enabled {
            match self.jit.decode(&mut self.decoder, pc, is_thumb, raw, slice) {
                Some(insn) => {
                    let before = self.insn_count;
                    let outcome = self.execute_decoded(pc, &insn, irq_pending, interrupt_unmasked);
                    self.jit.helper_retired = self
                        .jit
                        .helper_retired
                        .wrapping_add(self.insn_count.wrapping_sub(before));
                    return outcome;
                }
                None => {
                    self.take_exception(ExceptionType::UndefinedInstruction);
                    return StepOutcome::Progress;
                }
            }
        }
        let insn = match self.decoder.decode(slice) {
            Ok(i) => i,
            Err(_) => {
                self.take_exception(ExceptionType::UndefinedInstruction);
                return StepOutcome::Progress;
            }
        };
        self.execute_decoded(pc, &insn, irq_pending, interrupt_unmasked)
    }

    fn execute_decoded(
        &mut self,
        pc: u32,
        insn: &DecodedInsn,
        irq_pending: bool,
        interrupt_unmasked: bool,
    ) -> StepOutcome {
        let raw = insn.raw;
        let insn_len = u32::from(insn.size);
        let vbar = self.cpu.cp15.sctlr.vector_base();
        let advance_it = insn.state.is_thumb() && self.cpu.cpsr.in_it_block();
        let mut exec = Executor::with_vbar(&mut self.cpu, &mut self.bridge, vbar);
        // Exclusive monitor state must survive across instructions (the
        // executor is rebuilt per step).
        exec.exclusive_monitor = self.excl.clone();
        let result = exec.execute_with_interrupt_wakeup(insn, irq_pending, interrupt_unmasked);
        self.excl = exec.exclusive_monitor.clone();
        // Decode/access/data faults enter an exception without retiring the
        // attempted instruction. The bounded coordinator observes that state
        // change before it can execute a handler or another guest instruction.
        if !matches!(
            result,
            ExecResult::Undefined
                | ExecResult::MemoryFault(_)
                | ExecResult::FpAccessTrap { .. }
                | ExecResult::Exception(
                    ExceptionType::UndefinedInstruction
                        | ExceptionType::FloatingPoint(_)
                        | ExceptionType::HypervisorTrap { .. }
                )
        ) {
            self.insn_count = self.insn_count.wrapping_add(1);
        }

        if self.bridge.inner.borrow().watch_hit {
            let (wpa, wacc) = {
                let mut i = self.bridge.inner.borrow_mut();
                i.watch_hit = false;
                (i.watch_pa, i.watch_access)
            };
            if self.trace_log_budget > 0 {
                self.trace_log_budget -= 1;
                let mut b = [0u8; 4];
                let _ = self.bridge.mem.read_slice(&mut b, GuestAddress(wpa as u64));
                debug!(
                    pc = format!("{pc:#x}"),
                    raw = format!("{raw:#010x}"),
                    pa = format!("{wpa:#x}"),
                    access = wacc,
                    val = format!("{:#x}", u32::from_le_bytes(b)),
                    insns = self.insn_count,
                    "watch hit"
                );
            }
        }

        match result {
            ExecResult::Continue => {
                self.cpu.regs[15] = self.cpu.regs[15].wrapping_add(insn_len);
                if advance_it {
                    self.cpu.cpsr.advance_it_state();
                }
                StepOutcome::Progress
            }
            ExecResult::Branch(target) => {
                if insn.mnemonic == Mnemonic::RFE {
                    // RFE restored CPSR (including T) itself.
                    self.cpu.regs[15] = target & !1;
                } else if target & 1 != 0 {
                    self.cpu.cpsr.t = true;
                    self.cpu.regs[15] = target & !1;
                } else {
                    // ARM<->Thumb interworking for BX-style branches is
                    // handled by the executor through the T bit in `target`;
                    // word-aligned targets stay in the current state unless
                    // the instruction switched it.
                    self.cpu.regs[15] = target;
                }
                if advance_it && !crate::isa::arm::aarch32::instructions::thumb_restores_cpsr(insn)
                {
                    self.cpu.cpsr.advance_it_state();
                }
                StepOutcome::Progress
            }
            ExecResult::Exception(exc) => {
                // regs[15] still points at the SVC itself; take_exception
                // computes LR = pc + 4 (the next instruction). Advancing here
                // too would double-count and skip an instruction on return.
                self.take_exception(exc);
                StepOutcome::Progress
            }
            ExecResult::FpAccessTrap {
                target_el,
                syndrome,
                undefined,
            } => {
                // Access traps complete no guest instruction or device access.
                if target_el != 2 {
                    return StepOutcome::Fault(Error::InvalidConfig(format!(
                        "AArch32-only machine cannot enter EL{target_el}"
                    )));
                }
                self.take_exception(ExceptionType::HypervisorTrap {
                    syndrome,
                    undefined,
                });
                StepOutcome::Progress
            }
            ExecResult::Halt => {
                self.cpu.regs[15] = pc.wrapping_add(insn_len);
                if advance_it {
                    self.cpu.cpsr.advance_it_state();
                }
                self.cpu.halt(insn.mnemonic == Mnemonic::WFE);
                StepOutcome::Idle
            }
            ExecResult::Undefined => {
                self.take_exception(ExceptionType::UndefinedInstruction);
                StepOutcome::Progress
            }
            ExecResult::MemoryFault(_) => {
                let f = self.bridge.inner.borrow().last_fault;
                if self.fault_log_budget > 0 {
                    self.fault_log_budget -= 1;
                    debug!(
                        pc = format!("{:#x}", self.cpu.regs[15]),
                        addr = format!("{:#x}", f.addr),
                        fsr = format!("{:#x}", f.fsr),
                        insns = self.insn_count,
                        "data abort"
                    );
                    if f.addr < 0x1000 {
                        let mut trace = Vec::with_capacity(self.pc_ring.len());
                        for i in 0..self.pc_ring.len() {
                            let idx = (self.pc_ring_idx + i) % self.pc_ring.len();
                            trace.push(format!("{:#x}", self.pc_ring[idx]));
                        }
                        let regs: Vec<String> = (0..16)
                            .map(|i| format!("r{i}={:#x}", self.cpu.regs[i]))
                            .collect();
                        debug!(
                            trace = trace.join(" "),
                            regs = regs.join(" "),
                            "pc trace before data abort"
                        );
                    }
                }
                // DFSR: FS[3:0] | domain[7:4] | WnR (bit 11). The kernel's
                // fault handler tests WnR to raise FAULT_FLAG_WRITE (COW and
                // dirty-bit emulation depend on it).
                self.cpu.cp15.dfsr =
                    f.fsr | (f.domain << 4) | if f.access & 3 == 1 { 1 << 11 } else { 0 };
                self.cpu.cp15.dfar = f.addr;
                self.take_exception(ExceptionType::DataAbort(f.addr));
                StepOutcome::Progress
            }
        }
    }

    fn prefetch_abort(&mut self, pc: u32) -> StepOutcome {
        let f = self.bridge.inner.borrow().last_fault;
        if self.fault_log_budget > 0 {
            self.fault_log_budget -= 1;
            debug!(
                pc = format!("{pc:#x}"),
                fsr = format!("{:#x}", f.fsr),
                lr = format!("{:#x}", self.cpu.regs[14]),
                insns = self.insn_count,
                "prefetch abort"
            );
            if pc < 0x1000 {
                let mut trace = Vec::with_capacity(self.pc_ring.len());
                for i in 0..self.pc_ring.len() {
                    let idx = (self.pc_ring_idx + i) % self.pc_ring.len();
                    trace.push(format!("{:#x}", self.pc_ring[idx]));
                }
                let regs: Vec<String> = (0..16)
                    .map(|i| format!("r{i}={:#x}", self.cpu.regs[i]))
                    .collect();
                debug!(
                    trace = trace.join(" "),
                    regs = regs.join(" "),
                    "pc trace before abort"
                );
            }
        }
        self.cpu.cp15.ifsr = f.fsr | (f.domain << 4);
        self.cpu.cp15.ifar = pc;
        self.take_exception(ExceptionType::PrefetchAbort(pc));
        StepOutcome::Progress
    }

    fn heartbeat(&mut self) {
        if self.last_heartbeat.elapsed() >= std::time::Duration::from_secs(2) {
            debug!(
                insns = self.insn_count,
                pc = format!("{:#x}", self.cpu.regs[15]),
                lr = format!("{:#x}", self.cpu.regs[14]),
                cpsr = format!("{:#x}", self.cpu.cpsr.to_u32()),
                dfar = format!("{:#x}", self.cpu.cp15.dfar),
                dfsr = format!("{:#x}", self.cpu.cp15.dfsr),
                ifar = format!("{:#x}", self.cpu.cp15.ifar),
                ttbr0 = format!("{:#x}", self.cpu.cp15.ttbr0),
                mmu = self.bridge.inner.borrow().mmu.enabled,
                "armv6 emulator heartbeat"
            );
            {
                // Decode the most recent data fault VA against the live
                // tables (debug aid).
                let inner = self.bridge.inner.borrow();
                let va = self.cpu.cp15.dfar;
                let base = inner.mmu.ttbr0 & !0x3FFF;
                let l1a = base | (((va >> 20) & 0xFFF) << 2);
                let rd = |pa: u32| -> u32 {
                    let mut b = [0u8; 4];
                    let _ = self.bridge.mem.read_slice(&mut b, GuestAddress(pa as u64));
                    u32::from_le_bytes(b)
                };
                let l1 = rd(l1a);
                let l2a = (l1 & 0xFFFF_FC00) | (((va >> 12) & 0xFF) << 2);
                let (l2, linux_pte) = if l1 & 3 == 1 {
                    (rd(l2a), rd(l2a.wrapping_sub(2048)))
                } else {
                    (0, 0)
                };
                debug!(
                    va = format!("{va:#x}"),
                    l1 = format!("{l1:#010x}"),
                    l2 = format!("{l2:#010x}"),
                    dacr = format!("{:#x}", inner.mmu.dacr),
                    linux_pte = format!("{linux_pte:#010x}"),
                    access = inner.last_fault.access,
                    "fault VA table walk"
                );
            }
            self.last_heartbeat = crate::host::time::Instant::now();
            // Debug aid: RAX_DUMP_PHYS=<hex-pa>:<hex-len>:<path> snapshots
            // guest physical memory each heartbeat (e.g. the printk buffer).
            if let Ok(spec) = std::env::var("RAX_DUMP_PHYS") {
                let parts: Vec<&str> = spec.split(':').collect();
                if parts.len() == 3 {
                    if let (Ok(pa), Ok(len)) = (
                        u64::from_str_radix(parts[0].trim_start_matches("0x"), 16),
                        usize::from_str_radix(parts[1].trim_start_matches("0x"), 16),
                    ) {
                        let mut buf = vec![0u8; len];
                        let mem = self.bridge.mem.clone();
                        if mem.read_slice(&mut buf, GuestAddress(pa)).is_ok() {
                            let _ = std::fs::write(parts[2], &buf);
                        }
                    }
                }
            }
        }
    }
}

enum StepOutcome {
    Progress,
    Idle,
    Fault(Error),
}

impl VCpu for Armv6Vcpu {
    #[cfg(all(
        test,
        feature = "smir-jit",
        target_arch = "x86_64",
        target_os = "linux"
    ))]
    fn bounded_native_test_count(&self) -> u64 {
        self.jit.native_retired
    }

    fn required_private_checkpoint_kind(&self) -> Option<u32> {
        Some(crate::vm::snapshot::S3C64XX_CONTEXT)
    }

    fn validate_legacy_checkpoint_frontier(&self) -> Result<()> {
        self.cpu.validate_legacy_event_checkpoint(self.id)
    }

    fn supports_stepping(&self) -> bool {
        true
    }

    #[cfg(all(feature = "smir-jit", target_arch = "x86_64", target_os = "linux"))]
    fn run_retirement_budget(&mut self, budget: u64) -> Result<crate::vm::vcpu::RetirementRun> {
        use crate::vm::vcpu::{RetirementRun, RetirementStop, budget as generic};

        if budget <= 1 || !self.jit.enabled || !self.coordinated_jit {
            return generic::run(self, budget, generic::ErrorRetirement::NoRetirement);
        }

        let mut retired = 0;
        while retired < budget {
            self.finish_publication()?;
            if self.shutdown || self.bridge.inner.borrow().poweroff {
                return Ok(RetirementRun {
                    retired,
                    stop: RetirementStop::Exit(VcpuExit::Shutdown),
                });
            }
            let native = self.try_native(budget - retired);
            if native != 0 {
                crate::vm::timing::record_retirement(native);
                retired += native;
                continue;
            }
            let result = generic::run(self, 1, generic::ErrorRetirement::NoRetirement)?;
            retired += result.retired;
            if !matches!(result.stop, RetirementStop::BudgetExhausted) {
                return Ok(RetirementRun {
                    retired,
                    stop: result.stop,
                });
            }
        }
        self.heartbeat();
        Ok(RetirementRun {
            retired,
            stop: RetirementStop::BudgetExhausted,
        })
    }

    fn step_insn(&mut self) -> Result<Option<VcpuExit>> {
        self.finish_publication()?;
        if self.shutdown || self.bridge.inner.borrow().poweroff {
            self.shutdown = true;
            return Ok(Some(VcpuExit::Shutdown));
        }
        let outcome = self.step();
        // A guest power-off store can retire during this exact step.
        if self.bridge.inner.borrow().poweroff {
            self.shutdown = true;
            return Ok(Some(VcpuExit::Shutdown));
        }
        match outcome {
            StepOutcome::Progress => {
                self.heartbeat();
                Ok(None)
            }
            StepOutcome::Idle => {
                self.heartbeat();
                Ok(Some(VcpuExit::Hlt))
            }
            StepOutcome::Fault(error) => Err(error),
        }
    }

    fn capture_backend_context(&self) -> Result<Option<crate::vm::snapshot::BackendContext>> {
        Ok(Some(self.capture_context_record()?))
    }

    fn checkpoint_owned_s3c_uarts(&self) -> Vec<Arc<Mutex<S3cUart>>> {
        self.uart.get().cloned().into_iter().collect()
    }

    fn capture_backend_context_in_scope(
        &self,
        scope: &crate::vm::memory::checkpoint::CheckpointPublication<'_>,
    ) -> Result<Option<crate::vm::snapshot::BackendContext>> {
        Ok(Some(self.capture_context_in_scope(Some(scope))?))
    }

    fn prepare_checkpoint_replacement(
        &self,
        state: &CpuState,
        emulator: &crate::vm::snapshot::EmulatorState,
        context: Option<&crate::vm::snapshot::BackendContext>,
        _resources: &crate::vm::snapshot::PreparedResources,
    ) -> Result<Option<Box<dyn VCpu>>> {
        self.validate_checkpoint_context(state, emulator, context)?;
        context
            .map(|raw| {
                self.prepare_context_replacement(state, raw)
                    .map(|cpu| Box::new(cpu) as Box<dyn VCpu>)
            })
            .transpose()
    }

    fn prepare_checkpoint_publication<'scope, 'bindings>(
        &mut self,
        scope: &'scope crate::vm::memory::checkpoint::CheckpointPublication<'bindings>,
    ) -> Result<crate::vm::memory::checkpoint::CpuPublication<'scope, 'bindings>> {
        self.publication(scope)
    }

    fn validate_checkpoint_context(
        &self,
        state: &CpuState,
        emulator: &crate::vm::snapshot::EmulatorState,
        context: Option<&crate::vm::snapshot::BackendContext>,
    ) -> Result<()> {
        self.validate_checkpoint_state(state, emulator)?;
        if let Some(context) = context {
            self.validate_context_record(state, context, emulator)?;
        }
        Ok(())
    }

    fn validate_checkpoint_state(
        &self,
        state: &CpuState,
        _emulator: &crate::vm::snapshot::EmulatorState,
    ) -> Result<()> {
        crate::backend::emulator::aarch32::validate_platform_checkpoint_state(&self.cpu, state)
    }

    fn restore_checkpoint_context(
        &mut self,
        state: &CpuState,
        emulator: &crate::vm::snapshot::EmulatorState,
        context: Option<&crate::vm::snapshot::BackendContext>,
    ) -> Result<()> {
        self.validate_checkpoint_context(state, emulator, context)?;
        if let Some(context) = context {
            self.apply_context_record(state, context)
        } else {
            self.set_state(state)?;
            self.set_emulator_state(emulator)
        }
    }

    fn wake(&mut self) {
        self.cpu.wake();
        self.shutdown = false;
    }

    fn run(&mut self) -> Result<VcpuExit> {
        self.finish_publication()?;
        if self.shutdown {
            return Ok(VcpuExit::Shutdown);
        }
        for _ in 0..BATCH {
            if self.bridge.inner.borrow().poweroff {
                self.shutdown = true;
                return Ok(VcpuExit::Shutdown);
            }
            match self.step() {
                StepOutcome::Progress => {}
                StepOutcome::Fault(error) => return Err(error),
                StepOutcome::Idle => {
                    self.heartbeat();
                    return Ok(VcpuExit::Hlt);
                }
            }
        }
        self.heartbeat();
        Ok(VcpuExit::Hlt)
    }

    fn get_state(&self) -> Result<CpuState> {
        Ok(public_state(&self.cpu))
    }

    fn get_emulator_state(&self) -> Option<crate::vm::snapshot::EmulatorState> {
        self.cpu
            .is_halted
            .then(|| crate::vm::snapshot::EmulatorState {
                halted: true,
                ..Default::default()
            })
    }

    fn set_emulator_state(&mut self, state: &crate::vm::snapshot::EmulatorState) -> Result<()> {
        self.cpu.restore_public_halt(state.halted);
        // The legacy projection cannot transfer exclusive reservations.
        self.excl = Default::default();
        self.bridge.exclusive.clear();
        Ok(())
    }

    fn set_state(&mut self, state: &CpuState) -> Result<()> {
        let state = match state {
            CpuState::Aarch32(s) => s,
            _ => {
                return Err(Error::Emulator(
                    "expected aarch32 state for armv6 vCPU".to_string(),
                ));
            }
        };
        let cpsr = crate::isa::arm::Psr::from_u32(state.regs.cpsr);
        self.cpu.validate_configured_mode(cpsr.mode)?;
        if state.sregs == Default::default() {
            // Older callers and public-only checkpoints supplied a zero CP15 bank.
            apply_public_registers(&mut self.cpu, state);
        } else {
            // The public short-descriptor view only carries each low word.
            let ttbr0_high = self.cpu.cp15.ttbr0 & 0xffff_ffff_0000_0000;
            let ttbr1_high = self.cpu.cp15.ttbr1 & 0xffff_ffff_0000_0000;
            apply_public_state(&mut self.cpu, state);
            self.cpu.cp15.ttbr0 |= ttbr0_high;
            self.cpu.cp15.ttbr1 |= ttbr1_high;
        }
        self.shutdown = false;
        self.clear_jit();
        Ok(())
    }

    fn complete_io_in(&mut self, _data: &[u8]) {}

    fn attach_s3c_uart(&mut self, uart: Arc<Mutex<S3cUart>>) {
        let _ = self.uart.set(uart);
    }

    fn id(&self) -> u32 {
        self.id
    }

    fn instruction_count(&self) -> u64 {
        self.insn_count
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::vcpu::RetirementStop;

    #[cfg(not(all(target_family = "wasm", any(target_os = "unknown", target_os = "none"))))]
    #[test]
    fn platform_continuous_stepping_polls_due_heartbeat_without_changing_guest_state() {
        let memory = create_test_memory();
        let code = S3C_RAM_BASE + 0x100;
        memory
            .write_obj(0xe320_f000u32.to_le(), GuestAddress(u64::from(code)))
            .unwrap();
        let mut due = Armv6Vcpu::new(0, memory.clone());
        let mut fresh = Armv6Vcpu::new(0, memory);
        due.cpu.regs[15] = code;
        fresh.cpu.regs[15] = code;
        due.last_heartbeat = crate::host::time::Instant::now()
            .checked_sub(std::time::Duration::from_secs(3))
            .unwrap();
        let old = due.last_heartbeat;
        assert!(due.step_insn().unwrap().is_none());
        assert!(fresh.step_insn().unwrap().is_none());
        assert!(due.last_heartbeat > old);
        assert_eq!(due.insn_count, 1);
        assert_eq!(due.cpu.regs[15], code + 4);
        assert_eq!(
            due.capture_context_record().unwrap(),
            fresh.capture_context_record().unwrap()
        );
    }

    #[test]
    fn platform_bounded_entry_preserves_zero_one_quantum_and_counter_wrap() {
        for thumb in [false, true] {
            for wrapping in [false, true] {
                let memory = create_test_memory();
                let code = S3C_RAM_BASE + 0x100;
                let nop = if thumb {
                    vec![0, 0xbf]
                } else {
                    0xe320_f000u32.to_le_bytes().to_vec()
                };
                memory
                    .write_slice(&nop.repeat(4096), GuestAddress(u64::from(code)))
                    .unwrap();
                let mut cpu = Armv6Vcpu::new(0, memory);
                cpu.cpu.regs[15] = code;
                cpu.cpu.cpsr.t = thumb;
                cpu.insn_count = if wrapping { u64::MAX - 1000 } else { 0 };
                let start = cpu.insn_count;
                let before = cpu.capture_context_record().unwrap();
                let zero = cpu.run_retirement_budget(0).unwrap();
                assert_eq!(zero.retired, 0);
                assert!(matches!(zero.stop, RetirementStop::BudgetExhausted));
                assert_eq!(cpu.capture_context_record().unwrap(), before);
                let mut retired = 0;
                for budget in [1, 999, 1000, 1001] {
                    let run = cpu.run_retirement_budget(budget).unwrap();
                    assert_eq!(run.retired, budget);
                    assert!(matches!(run.stop, RetirementStop::BudgetExhausted));
                    retired += budget;
                    assert_eq!(cpu.insn_count, start.wrapping_add(retired));
                    assert_eq!(
                        cpu.cpu.regs[15],
                        code + retired as u32 * if thumb { 2 } else { 4 }
                    );
                }
            }
        }
    }

    #[test]
    fn platform_capability_and_access_faults_yield_before_handler_retirement() {
        for thumb in [false, true] {
            for absent in [false, true] {
                let memory = create_test_memory();
                let code = S3C_RAM_BASE + 0x100;
                let raw = 0xeea0_0a81u32; // VFMA.F32 S0,S1,S2.
                let bytes = if thumb {
                    raw.rotate_left(16).to_le_bytes()
                } else {
                    raw.to_le_bytes()
                };
                memory
                    .write_slice(&bytes, GuestAddress(u64::from(code)))
                    .unwrap();
                let mut cpu = Armv6Vcpu::new(0, memory);
                cpu.cpu.regs[15] = code;
                cpu.cpu.cpsr.t = thumb;
                if absent {
                    cpu.cpu.vfp.mvfr1 = 0x0211_1111;
                } else {
                    cpu.cpu.cp15.cpacr = crate::isa::arm::cp15::Cpacr::from_bits(0);
                }
                cpu.insn_count = u64::MAX;
                let before = cpu.cpu.vfp.dregs;
                let status = cpu.cpu.vfp.fpscr.bits();
                let run = cpu.run_retirement_budget(1).unwrap();
                assert_eq!(run.retired, 0);
                assert!(matches!(run.stop, RetirementStop::StateChange));
                assert_eq!(cpu.insn_count, u64::MAX);
                assert_eq!(cpu.cpu.regs[15], 4);
                assert_eq!(cpu.cpu.cpsr.mode, ProcessorMode::Undefined as u8);
                assert_eq!(cpu.cpu.vfp.dregs, before);
                assert_eq!(cpu.cpu.vfp.fpscr.bits(), status);
            }
        }
    }

    #[test]
    fn platform_raw_fp_faults_do_not_retire() {
        let mut observed = Vec::new();
        for thumb in [false, true] {
            for absent in [false, true] {
                let memory = create_test_memory();
                let code = S3C_RAM_BASE + 0x100;
                let raw = 0xeea0_0a81u32; // VFMA.F32 S0,S1,S2.
                let bytes = if thumb {
                    raw.rotate_left(16).to_le_bytes()
                } else {
                    raw.to_le_bytes()
                };
                memory
                    .write_slice(&bytes, GuestAddress(u64::from(code)))
                    .unwrap();
                let mut cpu = Armv6Vcpu::new(0, memory);
                cpu.cpu.regs[15] = code;
                cpu.cpu.cpsr.t = thumb;
                if absent {
                    cpu.cpu.vfp.mvfr1 = 0x0211_1111;
                } else {
                    cpu.cpu.cp15.cpacr = crate::isa::arm::cp15::Cpacr::from_bits(0);
                }
                let before = (cpu.cpu.vfp.dregs, cpu.cpu.vfp.fpscr.bits());
                assert!(matches!(cpu.step(), StepOutcome::Progress));
                assert_eq!(cpu.cpu.regs[15], 4);
                assert_eq!((cpu.cpu.vfp.dregs, cpu.cpu.vfp.fpscr.bits()), before);
                observed.push((thumb, absent, cpu.insn_count));
            }
        }
        assert_eq!(
            observed,
            vec![
                (false, false, 0),
                (false, true, 0),
                (true, false, 0),
                (true, true, 0),
            ]
        );
    }

    #[test]
    fn platform_step_contract_preserves_wfi_wake_and_retiring_shutdown_store() {
        let memory = create_test_memory();
        let code = S3C_RAM_BASE + 0x100;
        for (index, raw) in [0xe320_f003u32, 0xe320_f000, 0xe581_0000]
            .into_iter()
            .enumerate()
        {
            memory
                .write_slice(
                    &raw.to_le_bytes(),
                    GuestAddress(u64::from(code) + index as u64 * 4),
                )
                .unwrap();
        }
        let mut cpu = Armv6Vcpu::new(0, memory);
        cpu.cpu.regs[15] = code;
        cpu.cpu.regs[0] = POWEROFF_MAGIC;
        cpu.cpu.regs[1] = POWEROFF_BASE;
        let first = cpu.run_retirement_budget(4).unwrap();
        assert_eq!(first.retired, 1);
        assert!(matches!(first.stop, RetirementStop::Exit(VcpuExit::Hlt)));
        let idle = cpu.run_retirement_budget(4).unwrap();
        assert_eq!(idle.retired, 0);
        assert!(matches!(idle.stop, RetirementStop::Exit(VcpuExit::Hlt)));
        assert_eq!(cpu.cpu.regs[15], code + 4);
        cpu.wake();
        let shutdown = cpu.run_retirement_budget(4).unwrap();
        assert_eq!(shutdown.retired, 2);
        assert!(matches!(
            shutdown.stop,
            RetirementStop::Exit(VcpuExit::Shutdown)
        ));
        assert_eq!(cpu.cpu.regs[15], code + 12);
        let stopped = cpu.run_retirement_budget(1).unwrap();
        assert_eq!(stopped.retired, 0);
        assert!(matches!(
            stopped.stop,
            RetirementStop::Exit(VcpuExit::Shutdown)
        ));
    }

    #[test]
    fn platform_wfi_traps_only_for_a_waiting_nonsecure_guest() {
        use crate::config::Aarch32Isa::{V7A, V7AVirt};

        let mut mismatches = Vec::new();
        for (profile, nonsecure, hcr, pending, traps, sleeps) in [
            (V7AVirt, true, true, false, true, false),
            (V7AVirt, true, true, true, false, false),
            (V7AVirt, false, true, false, false, true),
            (V7AVirt, true, false, false, false, true),
            (V7A, true, true, false, false, true),
        ] {
            for thumb in [false, true] {
                let memory = create_test_memory();
                let code = S3C_RAM_BASE + 0x100;
                let address = GuestAddress(u64::from(code));
                if thumb {
                    memory.write_obj(0xbf30u16.to_le(), address).unwrap();
                } else {
                    memory.write_obj(0xe320_f003u32.to_le(), address).unwrap();
                }
                let mut cpu = Armv6Vcpu::new(0, memory);
                cpu.configure_fp_profile(profile);
                cpu.cpu.regs[15] = code;
                cpu.cpu.cpsr.t = thumb;
                cpu.cpu.set_nonsecure(nonsecure);
                cpu.cpu.cp15.scr = u32::from(nonsecure);
                cpu.cpu.cp15.hcr = u32::from(hcr) << 13;
                cpu.cpu.cp15.hvbar = S3C_RAM_BASE + 0x200;
                let saved = cpu.cpu.cpsr.to_u32();
                if pending {
                    let mut inner = cpu.bridge.inner.borrow_mut();
                    inner.vic0.write(0x10, 1 << 12);
                    inner.vic0.write(0x18, 1 << 12);
                }

                let run = cpu.run_retirement_budget(1).unwrap();
                let expected_pc = if traps {
                    S3C_RAM_BASE + 0x214
                } else {
                    code + if thumb { 2 } else { 4 }
                };
                let expected_hsr = if traps {
                    if thumb { 0x0400_0000 } else { 0x07e0_0000 }
                } else {
                    0
                };
                if run.retired != u64::from(!traps)
                    || cpu.cpu.regs[15] != expected_pc
                    || cpu.cpu.is_halted != sleeps
                    || cpu.cpu.cp15.hsr != expected_hsr
                    || (traps
                        && (cpu.cpu.cpsr.mode != ProcessorMode::Hyp as u8
                            || cpu.cpu.spsr_hyp.to_u32() != saved
                            || cpu.cpu.cp15.elr_hyp != code
                            || !matches!(run.stop, RetirementStop::StateChange)))
                {
                    mismatches.push((profile, nonsecure, hcr, pending, thumb));
                }
            }
        }
        assert!(
            mismatches.is_empty(),
            "incorrect WFI frontiers: {mismatches:?}"
        );
    }

    #[test]
    fn platform_pending_irq_yields_without_executing_its_handler() {
        let memory = create_test_memory();
        let mut cpu = Armv6Vcpu::new(0, memory);
        cpu.cpu.regs[15] = S3C_RAM_BASE + 0x100;
        cpu.cpu.cpsr.i = false;
        {
            let mut inner = cpu.bridge.inner.borrow_mut();
            inner.vic0.write(0x10, 1 << 12);
            inner.vic0.write(0x18, 1 << 12);
        }
        let run = cpu.run_retirement_budget(1).unwrap();
        assert_eq!(run.retired, 0);
        assert!(matches!(run.stop, RetirementStop::StateChange));
        assert_eq!(cpu.cpu.regs[15], 0x18);
        assert_eq!(cpu.insn_count, 0);
    }

    #[test]
    fn platform_data_translation_abort_preserves_destination_and_retires_nothing() {
        let memory = create_test_memory();
        let code = S3C_RAM_BASE + 0x100;
        // VA 0x01000000 maps the RAM section; VA 0x02000000 has an invalid
        // first-level descriptor. Domain 0 client, AP=3, MMU enabled.
        memory
            .write_obj(
                (S3C_RAM_BASE | 0xc02).to_le(),
                GuestAddress(u64::from(S3C_RAM_BASE) + 16 * 4),
            )
            .unwrap();
        memory
            .write_obj(0xe591_0000u32.to_le(), GuestAddress(u64::from(code)))
            .unwrap();
        let mut cpu = Armv6Vcpu::new(0, memory);
        cpu.cpu.regs[15] = 0x0100_0100;
        cpu.cpu.regs[0] = 0xa5a5_1234;
        cpu.cpu.regs[1] = 0x0200_0000;
        cpu.cpu.cp15.ttbr0 = u64::from(S3C_RAM_BASE);
        cpu.cpu.cp15.dacr = 1;
        cpu.cpu.cp15.sctlr = crate::isa::arm::cp15::Sctlr::from_bits(cpu.cpu.cp15.sctlr.bits() | 1);
        let run = cpu.run_retirement_budget(1).unwrap();
        assert_eq!(run.retired, 0);
        assert!(matches!(run.stop, RetirementStop::StateChange));
        assert_eq!(cpu.insn_count, 0);
        assert_eq!(cpu.cpu.regs[0], 0xa5a5_1234);
        assert_eq!(cpu.cpu.regs[15], 0x10);
        assert_eq!(cpu.cpu.cp15.dfar, 0x0200_0000);
        assert_eq!(cpu.cpu.cp15.dfsr & 15, 5);
    }

    #[test]
    fn platform_wfi_retires_arm_thumb_it_and_resumes_without_pc_repair() {
        for thumb in [false, true] {
            for condition_passes in [false, true] {
                let memory = create_test_memory();
                let code = S3C_RAM_BASE + 0x100;
                let bytes = if thumb {
                    [0xbf30u16, 0x202a, 0xbf30]
                        .into_iter()
                        .flat_map(u16::to_le_bytes)
                        .collect::<Vec<_>>()
                } else {
                    [0x0320_f003u32, 0xe3a0_002a, 0xe320_f003]
                        .into_iter()
                        .flat_map(u32::to_le_bytes)
                        .collect::<Vec<_>>()
                };
                memory
                    .write_slice(&bytes, GuestAddress(u64::from(code)))
                    .unwrap();
                let mut cpu = Armv6Vcpu::new(0, memory);
                cpu.cpu.regs[15] = code;
                cpu.cpu.cpsr.t = thumb;
                cpu.cpu.cpsr.z = condition_passes;
                if thumb {
                    cpu.cpu.cpsr.set_it_state(0, 8);
                }
                let first = cpu.step();
                if condition_passes {
                    assert!(matches!(first, StepOutcome::Idle));
                    assert!(cpu.cpu.is_halted);
                    cpu.wake();
                    assert!(!cpu.cpu.is_halted);
                } else {
                    assert!(matches!(first, StepOutcome::Progress));
                    assert!(!cpu.cpu.is_halted);
                }
                let width = if thumb { 2 } else { 4 };
                assert_eq!(cpu.cpu.regs[15], code + width);
                assert!(!cpu.cpu.cpsr.in_it_block());
                assert!(matches!(cpu.step(), StepOutcome::Progress));
                assert_eq!(cpu.cpu.regs[0], 42);
                assert!(matches!(cpu.step(), StepOutcome::Idle));
                assert_eq!(cpu.cpu.regs[15], code + 3 * width);
                assert_eq!(cpu.insn_count, 3);
            }
        }
    }

    use vm_memory::{GuestRegionMmap, MmapRegion};

    fn create_test_memory() -> Arc<GuestMemoryMmap> {
        let region = GuestRegionMmap::new(
            MmapRegion::new(0x10000).unwrap(),
            GuestAddress(S3C_RAM_BASE as u64),
        )
        .unwrap();
        Arc::new(GuestMemoryMmap::from_regions(vec![region]).unwrap())
    }

    #[test]
    fn get_state_serializes_live_vfp_state() {
        let mem = create_test_memory();
        let mut vcpu = Armv6Vcpu::new(0, mem);

        vcpu.cpu.vfp.fpscr = Fpscr::from_bits(0x8100_0030);
        vcpu.cpu.vfp.write_s_bits(0, 0x1111_2222);
        vcpu.cpu.vfp.write_s_bits(31, 0x3333_4444);
        vcpu.cpu.vfp.write_d_bits(16, 0x5555_6666_7777_8888);
        vcpu.cpu.vfp.write_d_bits(31, 0x9999_AAAA_BBBB_CCCC);

        let state = vcpu.get_state().unwrap();
        let state = state.as_aarch32().unwrap();

        assert_eq!(state.regs.fpscr, 0x8100_0030);
        assert_eq!(state.regs.s[0], 0x1111_2222);
        assert_eq!(state.regs.s[31], 0x3333_4444);
        assert_eq!(state.regs.d_high[0], 0x5555_6666_7777_8888);
        assert_eq!(state.regs.d_high[15], 0x9999_AAAA_BBBB_CCCC);
    }

    #[test]
    fn set_state_restores_live_vfp_state() {
        let mem = create_test_memory();
        let mut vcpu = Armv6Vcpu::new(0, mem);
        let mut state = Aarch32CpuState::default();

        state.regs.fpscr = 0x0300_001F;
        state.regs.s[0] = 0xAAAA_0001;
        state.regs.s[31] = 0xBBBB_001F;
        state.regs.d_high[0] = 0xCCCC_0000_DDDD_0000;
        state.regs.d_high[15] = 0xEEEE_0000_FFFF_0000;

        vcpu.set_state(&CpuState::Aarch32(state)).unwrap();

        assert_eq!(vcpu.cpu.vfp.fpscr.bits(), 0x0300_001F);
        assert_eq!(vcpu.cpu.vfp.read_s_bits(0), 0xAAAA_0001);
        assert_eq!(vcpu.cpu.vfp.read_s_bits(31), 0xBBBB_001F);
        assert_eq!(vcpu.cpu.vfp.read_d_bits(16), 0xCCCC_0000_DDDD_0000);
        assert_eq!(vcpu.cpu.vfp.read_d_bits(31), 0xEEEE_0000_FFFF_0000);
    }
}
