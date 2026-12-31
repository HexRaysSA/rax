//! Runs firmware in native slices between the platform's actions.
//!
//! The platform acts at instruction boundaries: it samples interrupt lines,
//! runs hooks at known PCs and resets the hart. A slice ends at the next
//! boundary where one of these can happen. For an instruction in a slice that
//! accesses a device, the memory publishes the PC and the counter that devices
//! read.

use std::ops::ControlFlow;

use super::*;
use crate::riscv::cpu::execution::Step;
use crate::riscv::cpu::native_memory::{NativeMemory, PAGE_SIZE};
use rax_isa_riscv::memory::{AtomicOp, DeviceEffect, DeviceMoment};
use rax_memory::reservations::VcpuKick;

/// The bridge as the hart sees it, with the rules for host pointers.
pub(super) struct HartMemory {
    bridge: GscBridge,
    native: NativeMemory,
    /// The inputs before the instruction that accesses a device.
    before: Inputs,
}

/// Device state on which the platform acts at instruction boundaries. Only the
/// hart's own instructions change it.
#[derive(Clone, Copy, Default)]
struct Inputs {
    external: bool,
    timer_compare: u64,
    resets: bool,
}

impl std::fmt::Debug for HartMemory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("HartMemory").field(&self.bridge).finish()
    }
}

impl HartMemory {
    pub fn new(bridge: GscBridge) -> Self {
        Self {
            bridge,
            native: NativeMemory::default(),
            before: Inputs::default(),
        }
    }

    fn inputs(&self) -> Inputs {
        let shared = self.bridge.shared.lock().unwrap();
        Inputs {
            external: shared.uart_irq_armed && !shared.uart_rx.is_empty(),
            timer_compare: shared.timer_compare,
            resets: shared.reset_requested,
        }
    }

    fn is_device(address: u64) -> bool {
        in_mmio(address) || in_core_local(address)
    }

    /// Leave a device access to the interpreter while native code runs.
    fn check_deferral(&self, address: u64, size: usize) -> MemResult<()> {
        if Self::is_device(address) && self.native.defers() {
            return Err(MemError::OutOfBounds {
                addr: address,
                size,
            });
        }
        Ok(())
    }
}

impl Memory for HartMemory {
    fn read(&self, address: u64, bytes: &mut [u8]) -> MemResult<()> {
        self.check_deferral(address, bytes.len())?;
        self.bridge.read(address, bytes)
    }

    fn write(&mut self, address: u64, bytes: &[u8]) -> MemResult<()> {
        self.check_deferral(address, bytes.len())?;
        self.bridge.write(address, bytes)
    }

    fn probe(&self, address: u64, size: usize, write: bool) -> MemResult<()> {
        self.bridge.probe(address, size, write)
    }

    fn atomic(&mut self, address: u64, size: u8, operation: AtomicOp) -> MemResult<u128> {
        self.bridge.atomic(address, size, operation)
    }

    fn load_reserved(&mut self, address: u64, bytes: &mut [u8]) -> MemResult<()> {
        self.bridge.load_reserved(address, bytes)
    }

    fn store_conditional(&mut self, address: u64, bytes: &[u8], eligible: bool) -> MemResult<bool> {
        self.bridge.store_conditional(address, bytes, eligible)
    }

    fn clear_reservation(&mut self) {
        self.bridge.clear_reservation();
    }

    fn probe_fetch(&self, address: u64) -> MemResult<u16> {
        if Self::is_device(address) {
            return Err(MemError::OutOfBounds {
                addr: address,
                size: 2,
            });
        }
        self.bridge.read_u16(address)
    }

    fn jit_ram_page_host_ptr(&self, page: u64, write: bool) -> Option<*mut u8> {
        // A device window can start or end inside a page.
        let last = page.checked_add(PAGE_SIZE as u64 - 1)?;
        if Self::is_device(page) || Self::is_device(last) {
            return None;
        }
        self.native
            .host_page(&self.bridge.mem, &self.bridge.exclusive, page, write)
    }

    fn defer_device_access(&mut self, on: bool) {
        self.native.set_deferring(on);
    }

    fn take_deferred_access(&mut self) -> bool {
        self.native.take_deferred()
    }

    fn begin_device_access(&mut self, moment: &DeviceMoment) -> bool {
        self.bridge.pc.store(moment.pc, Ordering::Relaxed);
        self.bridge.time.store(moment.instret, Ordering::Relaxed);
        self.before = self.inputs();
        self.native.admits_devices = true;
        true
    }

    fn end_device_access(&mut self) -> DeviceEffect {
        self.native.admits_devices = false;
        let (before, after) = (self.before, self.inputs());
        let line = |changed: bool| if changed { MIP_MEIP } else { 0 };
        DeviceEffect {
            asserted: line(after.external && !before.external),
            deasserted: line(before.external && !after.external),
            // The length of a slice depends on the alarm.
            ends_slice: after.timer_compare != before.timer_compare || after.resets,
        }
    }

    fn watch_code_page(&mut self, host_page: *const u8) {
        self.native
            .watch(&self.bridge.mem, &self.bridge.exclusive, host_page);
    }

    fn unwatch_code_page(&mut self, host_page: *const u8) {
        self.native.unwatch(host_page);
    }

    fn code_epoch(&self) -> u64 {
        self.native.epoch()
    }

    fn code_epoch_counter(&self) -> Option<&AtomicU64> {
        self.native.epoch_counter(&self.bridge.exclusive)
    }

    fn begin_direct_stores(&mut self, kick: &Arc<VcpuKick>) -> bool {
        self.native.begin_stores(&self.bridge.exclusive, kick)
    }

    fn end_direct_stores(&mut self) {
        self.bridge.exclusive.end_direct_stores();
    }

    fn take_store_revocation(&mut self) -> bool {
        self.bridge.exclusive.take_revocation()
    }

    fn shared_with_harts(&self) -> bool {
        !self.bridge.exclusive.domain().has_single_monitor()
    }
}

impl GscVcpu {
    /// One platform action, followed by at most `budget` guest instructions
    /// that need no other. Host hooks yield without retirement rather than
    /// hiding an unbounded retry loop.
    pub(super) fn step_slice(&mut self, budget: u64) -> Result<Step> {
        self.finish_publication()?;
        let (exit, steps) = if self.halted {
            (Some(VcpuExit::Hlt), 1)
        } else {
            self.act(budget)
        };
        Ok(Step {
            exit,
            steps,
            yields: false,
        })
    }

    fn act(&mut self, budget: u64) -> (Option<VcpuExit>, u64) {
        self.sync_machine_external_irq();
        let pc = self.cpu.pc();
        self.pc_cell.store(pc, Ordering::Relaxed);
        self.time_cell.store(self.cpu.instret(), Ordering::Relaxed);
        if let ControlFlow::Break(exit) = self.run_hooks(pc) {
            return (exit, 1);
        }
        let (exit, steps) = self.execute(budget);
        (self.complete_step(exit), steps)
    }
}

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
impl GscVcpu {
    /// Leave the instructions at which [`run_hooks`](Self::run_hooks) can act
    /// out of native code. Call this before the first slice of a run.
    pub(super) fn prepare_slices(&mut self) {
        let mut pcs = vec![GPIO_SAMPLE];
        if self.plt_rst_event || (!self.tpm_cmds.is_empty() && !self.tpm_yield_mode) {
            pcs.push(self.tpm_trigger);
        }
        if self.entropy_hooks {
            pcs.extend([
                TPM_RAND_GENERATE,
                TPM_RAND_GENERATE_B,
                TPM_RAND_NONCE,
                TPM_RAND_NONCE_B,
            ]);
        }
        if !self.tpm_cmds.is_empty() && self.tpm_yield_mode {
            pcs.extend([TPM_RESPONSE_SEND, TPM_TASK_YIELD_ECALL]);
        }
        if self.ap_ro_stub {
            pcs.extend([AP_RO_DIGEST_COPY, AP_RO_VERIFY_RETURN]);
        }
        if self.ap_ro_crypto_stub {
            pcs.extend([AP_RO_HASH_COPY, CRYPTO_DIGEST_COPY]);
        }
        if self.print_trace {
            pcs.extend(PRINT_ENTRIES);
        }
        pcs.extend(self.break_pc);
        self.cpu.set_native_stops(&pcs);
    }

    /// Instructions that can run until the platform has to act, or zero while
    /// it acts before every instruction.
    fn slice_length(&self, budget: u64) -> u64 {
        // Trace lines name the PC, and a synthetic call is under a watchdog.
        let traces_commands = self.tpm.awaiting && self.tpm.trace_budget != 0;
        if self.cfg.trace != Trace::Off || self.tpm.in_call || traces_commands {
            return 0;
        }
        let compare = self.shared.lock().unwrap().timer_compare;
        let instret = self.cpu.instret();
        let assertion = u128::from(compare) * u128::from(self.cfg.timer_div.max(1));
        let until_assertion = match assertion.checked_sub(u128::from(instret)) {
            None | Some(0) => u64::MAX,
            Some(delay) => u64::try_from(delay).unwrap_or(u64::MAX),
        };
        // The timer is deasserted again when the counter wraps.
        budget.min(until_assertion).min(u64::MAX - instret)
    }

    /// Execute up to `budget` instructions that need no action of the platform,
    /// or one instruction with the interpreter. Returns the last exit and the
    /// number of instructions started.
    fn execute(&mut self, budget: u64) -> (RiscVExit, u64) {
        use rax_isa_riscv::{NativeOutcome, SliceOptions, SliceTime};

        if budget > 1 {
            let options = SliceOptions {
                // The board does not drive the hart's `time`.
                time: SliceTime::Fixed,
                ..Default::default()
            };
            let run = self
                .cpu
                .run_native_slice(self.slice_length(budget), &options);
            match run.outcome {
                NativeOutcome::Exit(exit) => return (exit, run.consumed),
                _ if run.consumed != 0 => return (RiscVExit::Continue, run.consumed),
                NativeOutcome::Boundary | NativeOutcome::Interpret | NativeOutcome::Device(_) => {}
            }
        }
        (self.cpu.step(), 1)
    }
}

#[cfg(not(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
)))]
impl GscVcpu {
    pub(super) fn prepare_slices(&mut self) {}

    fn execute(&mut self, _budget: u64) -> (RiscVExit, u64) {
        (self.cpu.step(), 1)
    }
}
