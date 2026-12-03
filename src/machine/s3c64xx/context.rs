//! ARM1176 state and the platform models owned by its memory bridge.

use super::{Armv6Vcpu, LastFault, S3C_RAM_BASE, S3C_RAM_SIZE, public_state};
use crate::devices::s3c64xx::{Pl192Vic, S3cPwmTimer, S3cSyscon, S3cUart};
use crate::error::{Error, Result};
use crate::isa::arm::Armv7Cpu;
use crate::isa::arm::aarch32::events::EventState;
use crate::isa::arm::instructions::ExclusiveMonitor;
use crate::vm::memory::checkpoint::{CheckpointBindings, CheckpointPublication, CpuPublication};
use crate::vm::memory::reservations::Reservation;
use crate::vm::snapshot::{BackendContext, EmulatorState, S3C64XX_CONTEXT};
use crate::vm::vcpu::{CpuState, VCpu};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

const EVENT_TAG: &[u8; 8] = b"RAXS3C10";
const PUBLIC_TAG: &[u8; 8] = b"RAXS3C08";
const PUBLIC_EXCLUSIVE_TAG: &[u8; 8] = b"RAXS3C09";
const SPSR_TAG: &[u8; 8] = b"RAXS3C06";
const SPSR_EXCLUSIVE_TAG: &[u8; 8] = b"RAXS3C07";
const EXCLUSIVE_TAG: &[u8; 8] = b"RAXS3C05";
const CHECKPOINT_TAG: &[u8; 8] = b"RAXS3C04";
const HSTR_TAG: &[u8; 8] = b"RAXS3C03";
const TAG: &[u8; 8] = b"RAXS3C02";
const LEGACY_TAG: &[u8; 8] = b"RAXS3C01";
const MAX_PAYLOAD: usize = 16 * 1024 * 1024 - 8;

pub(super) struct PreparedPublication {
    uart: Option<(Arc<Mutex<S3cUart>>, S3cUart)>,
    exclusive: Option<Reservation>,
    event: Option<(Arc<AtomicBool>, bool)>,
    completed: Arc<AtomicBool>,
}

#[derive(Serialize, Deserialize)]
struct Context<C = Armv7Cpu> {
    id: u32,
    cpu: C,
    exclusive_address: Option<u32>,
    exclusive_size: u8,
    #[serde(skip)]
    physical: Option<Reservation>,
    instruction_count: u64,
    shutdown: bool,
    last_fault: LastFault,
    poweroff: bool,
    vic0: Pl192Vic,
    vic1: Pl192Vic,
    pwm: S3cPwmTimer,
    syscon: S3cSyscon,
    uart: Option<S3cUart>,
}

impl Context<crate::isa::arm::aarch32::checkpoint::legacy::LegacyArmv7Cpu> {
    fn into_current(self) -> Context {
        Context {
            id: self.id,
            cpu: self.cpu.into_current(),
            exclusive_address: self.exclusive_address,
            exclusive_size: self.exclusive_size,
            physical: None,
            instruction_count: self.instruction_count,
            shutdown: self.shutdown,
            last_fault: self.last_fault,
            poweroff: self.poweroff,
            vic0: self.vic0,
            vic1: self.vic1,
            pwm: self.pwm,
            syscon: self.syscon,
            uart: self.uart,
        }
    }
}

fn invalid(message: impl std::fmt::Display) -> Error {
    Error::Emulator(format!("S3C64xx context: {message}"))
}

impl Context {
    fn decode(raw: &[u8], id: u32) -> Result<Self> {
        if raw.len() > TAG.len() + MAX_PAYLOAD {
            return Err(invalid("context exceeds budget"));
        }
        let (mut context, hstr): (Self, Option<u32>) = if let Some(payload) =
            raw.strip_prefix(EVENT_TAG)
        {
            let (mut context, hstr, physical, event): (Self, u32, Option<Reservation>, EventState) =
                crate::codec::deserialize_limited::<_, MAX_PAYLOAD>(payload).map_err(invalid)?;
            context.physical = physical;
            context.cpu.decode_event_state(event);
            (context, Some(hstr))
        } else if let Some(payload) = raw
            .strip_prefix(PUBLIC_EXCLUSIVE_TAG)
            .or_else(|| raw.strip_prefix(SPSR_EXCLUSIVE_TAG))
            .or_else(|| raw.strip_prefix(EXCLUSIVE_TAG))
        {
            let (mut context, hstr, physical): (Self, u32, Reservation) =
                crate::codec::deserialize_limited::<_, MAX_PAYLOAD>(payload).map_err(invalid)?;
            context.physical = Some(physical);
            (context, Some(hstr))
        } else if let Some(payload) = raw
            .strip_prefix(PUBLIC_TAG)
            .or_else(|| raw.strip_prefix(SPSR_TAG))
            .or_else(|| raw.strip_prefix(CHECKPOINT_TAG))
            .or_else(|| raw.strip_prefix(HSTR_TAG))
        {
            let (context, hstr): (Self, u32) =
                crate::codec::deserialize_limited::<_, MAX_PAYLOAD>(payload).map_err(invalid)?;
            (context, Some(hstr))
        } else if let Some(payload) = raw.strip_prefix(TAG) {
            (
                crate::codec::deserialize_limited::<_, MAX_PAYLOAD>(payload).map_err(invalid)?,
                None,
            )
        } else if let Some(payload) = raw.strip_prefix(LEGACY_TAG) {
            let old: Context<crate::isa::arm::aarch32::checkpoint::legacy::LegacyArmv7Cpu> =
                crate::codec::deserialize_limited::<_, MAX_PAYLOAD>(payload).map_err(invalid)?;
            (old.into_current(), None)
        } else {
            return Err(invalid("invalid context tag"));
        };
        context.cpu.standalone_hstr = hstr;
        if context.id != id {
            return Err(invalid("vCPU identity differs from target"));
        }
        crate::backend::emulator::aarch32::context::validate_cpu(&context.cpu)?;
        if let Some(address) = context.exclusive_address
            && (!matches!(context.exclusive_size, 1 | 2 | 4 | 8)
                || address % u32::from(context.exclusive_size) != 0)
        {
            return Err(invalid("invalid local exclusive reservation"));
        }
        if let Some(physical) = context.physical {
            let address = context
                .exclusive_address
                .ok_or_else(|| invalid("physical reservation has no local tag"))?;
            let ram = u64::from(S3C_RAM_BASE)..u64::from(S3C_RAM_BASE + S3C_RAM_SIZE);
            if !physical.valid()
                || physical.size != context.exclusive_size
                || physical.address & 0xfff != u64::from(address & 0xfff)
                || !ram.contains(&physical.address)
            {
                return Err(invalid("physical reservation disagrees with local tag"));
            }
        }
        context.syscon.validate_checkpoint()?;
        Ok(context)
    }

    fn physical_reservation(&self) -> Result<Option<Reservation>> {
        if self.physical.is_some() {
            return Ok(self.physical);
        }
        let Some(address) = self.exclusive_address else {
            return Ok(None);
        };
        if self.cpu.cp15.sctlr.m() {
            return Err(invalid("legacy translated reservation has no physical tag"));
        }
        if !(S3C_RAM_BASE..S3C_RAM_BASE + S3C_RAM_SIZE).contains(&address) {
            return Err(invalid("legacy reservation is outside RAM"));
        }
        Ok(Some(Reservation {
            address: u64::from(address),
            size: self.exclusive_size,
        }))
    }
}

impl Armv6Vcpu {
    pub(super) fn capture_context_record(&self) -> Result<BackendContext> {
        self.capture_context_in_scope(None)
    }

    pub(super) fn capture_context_in_scope(
        &self,
        scope: Option<&CheckpointPublication<'_>>,
    ) -> Result<BackendContext> {
        self.check_publication()?;
        let uart = self
            .uart
            .get()
            .map(|uart| match scope {
                Some(scope) => scope.capture_s3c_uart(uart),
                None => uart
                    .lock()
                    .map_err(|_| invalid("UART lock poisoned"))?
                    .checkpoint_clone(),
            })
            .transpose()?;
        let inner = self.bridge.inner.borrow();
        let physical = match scope {
            Some(scope) => scope.capture_reservation(&self.bridge.exclusive)?,
            None => self.bridge.exclusive.get(),
        };
        let context = Context {
            id: self.id,
            cpu: self.cpu.clone(),
            exclusive_address: physical.and(self.excl.address),
            exclusive_size: physical.map_or(0, |reservation| reservation.size),
            physical,
            instruction_count: self.insn_count,
            shutdown: self.shutdown,
            last_fault: inner.last_fault,
            poweroff: inner.poweroff,
            vic0: inner.vic0.clone(),
            vic1: inner.vic1.clone(),
            pwm: inner.pwm.clone(),
            syscon: inner.syscon.clone(),
            uart,
        };
        let hstr = self.cpu.standalone_hstr.unwrap_or_default();
        let event = self.cpu.event_state();
        let (tag, payload) = if event != EventState::default() {
            (
                EVENT_TAG,
                crate::codec::serialize_limited(&(&context, hstr, physical, event), MAX_PAYLOAD),
            )
        } else if let Some(physical) = physical {
            (
                PUBLIC_EXCLUSIVE_TAG,
                crate::codec::serialize_limited(&(&context, hstr, physical), MAX_PAYLOAD),
            )
        } else {
            (
                PUBLIC_TAG,
                crate::codec::serialize_limited(&(&context, hstr), MAX_PAYLOAD),
            )
        };
        let payload = payload.map_err(invalid)?;
        let mut data = Vec::with_capacity(tag.len() + payload.len());
        data.extend_from_slice(tag);
        data.extend_from_slice(&payload);
        // The producer must satisfy the same invariant as an imported record.
        Context::decode(&data, self.id)?;
        Ok(BackendContext {
            kind: S3C64XX_CONTEXT,
            data,
        })
    }

    pub(super) fn check_publication(&self) -> Result<()> {
        if self
            .checkpoint_publication
            .as_ref()
            .is_some_and(|pending| !pending.completed.load(Ordering::Acquire))
        {
            return Err(invalid("detached CPU has not been published"));
        }
        Ok(())
    }

    pub(super) fn finish_publication(&mut self) -> Result<()> {
        self.check_publication()?;
        self.checkpoint_publication = None;
        Ok(())
    }

    pub(super) fn prepare_context_replacement(
        &self,
        state: &CpuState,
        raw: &BackendContext,
    ) -> Result<Self> {
        let context = self.admit_context_record(state, raw)?;
        let exclusive = context.physical_reservation()?;
        let mut candidate = Self::new(self.id, self.bridge.mem.clone());
        candidate.set_coordinated_jit(self.coordinated_jit());
        if let Some(uart) = self.uart.get() {
            candidate.attach_s3c_uart(uart.clone());
        }
        candidate.cpu = context.cpu;
        let event = candidate.cpu.bind_checkpoint_events(&self.cpu);
        candidate.excl = ExclusiveMonitor {
            address: context.exclusive_address,
            size: context.exclusive_size,
        };
        candidate.insn_count = context.instruction_count;
        candidate.shutdown = context.shutdown;
        {
            let source = self.bridge.inner.borrow();
            let mut inner = candidate.bridge.inner.borrow_mut();
            inner.last_fault = context.last_fault;
            inner.poweroff = context.poweroff;
            inner.vic0 = context.vic0;
            inner.vic1 = context.vic1;
            inner.pwm = context.pwm;
            inner.syscon = context.syscon;
            // Keep the current host diagnostic configuration and history.
            inner.watch_va = source.watch_va;
            inner.watch_hit = source.watch_hit;
            inner.watch_pa = source.watch_pa;
            inner.watch_access = source.watch_access;
        }
        candidate.pc_ring = self.pc_ring;
        candidate.pc_ring_idx = self.pc_ring_idx;
        candidate.vector_log_budget = self.vector_log_budget;
        candidate.trace_log_budget = self.trace_log_budget;
        candidate.fault_log_budget = self.fault_log_budget;
        candidate.trace_pcs = self.trace_pcs.clone();
        candidate.last_heartbeat = self.last_heartbeat;
        candidate.checkpoint_publication = Some(PreparedPublication {
            uart: self.uart.get().cloned().zip(context.uart),
            exclusive,
            event,
            completed: Arc::new(AtomicBool::new(false)),
        });
        Ok(candidate)
    }

    pub(super) fn publication<'scope, 'bindings>(
        &mut self,
        scope: &'scope CheckpointPublication<'bindings>,
    ) -> Result<CpuPublication<'scope, 'bindings>> {
        match &self.checkpoint_publication {
            Some(pending) if !pending.completed.load(Ordering::Acquire) => scope
                .prepare_s3c(
                    pending
                        .uart
                        .as_ref()
                        .map(|(handle, state)| {
                            state
                                .checkpoint_clone()
                                .map(|state| (handle.clone(), state))
                        })
                        .transpose()?,
                    pending.completed.clone(),
                )?
                .with_arm11_reservation(self.bridge.exclusive.clone(), pending.exclusive)?
                .with_aarch32_event(pending.event.clone()),
            _ => Ok(scope.empty()),
        }
    }

    pub(super) fn validate_context_record(
        &self,
        state: &CpuState,
        context: &BackendContext,
        emulator: &EmulatorState,
    ) -> Result<()> {
        let decoded = self.admit_context_record(state, context)?;
        crate::backend::emulator::aarch32::context::validate_checkpoint_halt(
            decoded.cpu.is_halted,
            emulator.halted,
            [
                EVENT_TAG,
                PUBLIC_TAG,
                PUBLIC_EXCLUSIVE_TAG,
                SPSR_TAG,
                SPSR_EXCLUSIVE_TAG,
                CHECKPOINT_TAG,
                EXCLUSIVE_TAG,
            ]
            .iter()
            .any(|tag| context.data.starts_with(*tag)),
        )
    }

    fn admit_context_record(&self, state: &CpuState, context: &BackendContext) -> Result<Context> {
        if context.kind != S3C64XX_CONTEXT {
            return Err(invalid("context producer differs from target backend"));
        }
        let raw = &context.data;
        let mut context = Context::decode(raw, self.id)?;
        self.cpu.rebind_checkpoint_fp_isa(&mut context.cpu)?;
        let mut expected = public_state(&context.cpu);
        if !raw.starts_with(EVENT_TAG)
            && !raw.starts_with(PUBLIC_TAG)
            && !raw.starts_with(PUBLIC_EXCLUSIVE_TAG)
            && let CpuState::Aarch32(state) = &mut expected
        {
            // Legacy public rows omitted CP15 and, before version 6, SPSR.
            // The corresponding private banks remain authoritative.
            state.sregs = Default::default();
            if !raw.starts_with(SPSR_TAG) && !raw.starts_with(SPSR_EXCLUSIVE_TAG) {
                state.regs.spsr = 0;
            }
        }
        if crate::codec::serialize(&expected).map_err(invalid)?
            != crate::codec::serialize(state).map_err(invalid)?
        {
            return Err(invalid("public registers disagree with backend context"));
        }
        if context.uart.is_some() != self.uart.get().is_some() {
            return Err(invalid("UART attachment differs from target platform"));
        }
        if let Some(uart) = self.uart.get() {
            drop(uart.lock().map_err(|_| invalid("UART lock poisoned"))?);
        }
        Ok(context)
    }

    pub(super) fn apply_context_record(
        &mut self,
        state: &CpuState,
        raw: &BackendContext,
    ) -> Result<()> {
        let mut context = self.admit_context_record(state, raw)?;
        let physical = context.physical_reservation()?;
        let event = context.cpu.bind_checkpoint_events(&self.cpu);
        let mut uart = self
            .uart
            .get()
            .map(|uart| uart.lock().map_err(|_| invalid("UART lock poisoned")))
            .transpose()?;
        let bindings = CheckpointBindings::new(&self.bridge.mem, vec![]);
        let scope = bindings.enter()?;
        let permit = scope
            .prepare_memory(
                self.bridge.exclusive.clone(),
                physical,
                Arc::new(AtomicBool::new(false)),
            )?
            .with_aarch32_event(event)?;
        // Acquire every fallible model lock before changing this CPU or bridge.
        let mut inner = self.bridge.inner.borrow_mut();
        self.cpu = context.cpu;
        self.excl = ExclusiveMonitor {
            address: context.exclusive_address,
            size: context.exclusive_size,
        };
        self.insn_count = context.instruction_count;
        self.shutdown = context.shutdown;
        inner.last_fault = context.last_fault;
        inner.poweroff = context.poweroff;
        inner.vic0 = context.vic0;
        inner.vic1 = context.vic1;
        inner.pwm = context.pwm;
        inner.syscon = context.syscon;
        if let (Some(target), Some(source)) = (&mut uart, context.uart) {
            **target = source;
        }
        self.checkpoint_publication = None;
        permit.commit();
        drop(inner);
        drop(uart);
        self.clear_jit();
        // Translation/privilege are derived at the next instruction boundary;
        // decoder and host tracing caches do not contain guest-owned state.
        Ok(())
    }
}

#[cfg(test)]
#[path = "context_compat_tests.rs"]
mod compat_tests;

#[cfg(test)]
#[path = "context_publication_tests.rs"]
mod publication_tests;
