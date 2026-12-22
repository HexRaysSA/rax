//! Complete represented instruction-boundary state of the standalone backend.

use super::{Aarch32Vcpu, BridgeState};
use rax_checkpoint::CheckpointBindings;
use rax_core::error::{Error, Result};
use rax_isa_arm::aarch32::cpu::events::EventState;
use rax_isa_arm::aarch32::cpu::{Armv7Cpu, ProcessorMode};
use rax_isa_arm::aarch32::execute::instructions::ExclusiveMonitor;
use rax_isa_arm::aarch32::execute::jazelle::JazelleState;
use rax_isa_arm::aarch32::execute::xscale::XscaleState;
use rax_isa_arm::aarch32::memory::tcm::TcmState;
use rax_memory::reservations::Reservation;
use serde::{Deserialize, Serialize};
use std::sync::{Arc, atomic::AtomicBool};

const DCC_TAG: &[u8; 8] = b"RAXA3209";
const JAZELLE_TAG: &[u8; 8] = b"RAXA3208";
const PREV6_TAG: &[u8; 8] = b"RAXA3207";
const EVENT_TAG: &[u8; 8] = b"RAXA3206";
const EXCLUSIVE_TAG: &[u8; 8] = b"RAXA3205";
const CHECKPOINT_TAG: &[u8; 8] = b"RAXA3204";
const HSTR_TAG: &[u8; 8] = b"RAXA3203";
const TAG: &[u8; 8] = b"RAXA3202";
const LEGACY_TAG: &[u8; 8] = b"RAXA3201";
const MAX_PAYLOAD: usize = 64 * 1024;
const MAX_PREV6_PAYLOAD: usize = 4 * 1024 * 1024;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct PreV6ContextExt {
    tcm: TcmState,
    jazelle: JazelleState,
    psr_j_bits: u8,
    xscale: XscaleState,
}

#[derive(Serialize, Deserialize)]
struct Context<C = Armv7Cpu> {
    id: u32,
    cpu: C,
    exclusive_address: Option<u32>,
    exclusive_size: u8,
    instruction_count: u64,
}

pub(super) struct PreparedExclusive {
    pub(super) physical: Option<Reservation>,
    pub(super) completed: Arc<AtomicBool>,
}

impl Context<rax_isa_arm::aarch32::cpu::checkpoint::legacy::LegacyArmv7Cpu> {
    fn into_current(self) -> Context {
        Context {
            id: self.id,
            cpu: self.cpu.into_current(),
            exclusive_address: self.exclusive_address,
            exclusive_size: self.exclusive_size,
            instruction_count: self.instruction_count,
        }
    }
}

fn invalid(message: impl std::fmt::Display) -> Error {
    Error::Emulator(format!("AArch32 context: {message}"))
}

/// Validate the private processor state before publishing a restored CPU.
pub fn validate_cpu(cpu: &Armv7Cpu) -> Result<()> {
    if ProcessorMode::from_bits(cpu.cpsr.mode).is_none() {
        return Err(invalid("invalid current processor mode"));
    }
    for psr in [
        &cpu.cpsr,
        &cpu.spsr_fiq,
        &cpu.spsr_irq,
        &cpu.spsr_svc,
        &cpu.spsr_mon,
        &cpu.spsr_abt,
        &cpu.spsr_und,
        &cpu.spsr_hyp,
    ] {
        if psr.ge > 15 || psr.mode & !31 != 0 {
            return Err(invalid("status field exceeds its architectural width"));
        }
    }
    if cpu.cpsr.j && cpu.cpsr.t {
        return Err(invalid("reserved CPSR J=1, T=1 execution state"));
    }
    if let Some(profile) = cpu.configured_profile.filter(|profile| profile.is_pre_v6()) {
        // Both standalone and board images carry these model-owned fields.
        if cpu.cp15.midr != profile.midr
            || cpu.cp15.ctr != profile.ctr
            || cpu.vfp.is_vfp9_s() != profile.has_vfp()
            || (!profile.has_thumb1() && cpu.cpsr.t)
        {
            return Err(invalid(
                "saved CPU identity differs from target ARM profile",
            ));
        }
        if profile.has_xscale_acc0() {
            cpu.xscale.validate_saved(profile.isa).map_err(invalid)?;
        } else if !cpu.xscale.is_reset_default(profile.isa) {
            return Err(invalid("unexpected XScale state for ARM profile"));
        }
        if profile.has_jazelle_dbx() {
            if cpu.jazelle.jidr != JazelleState::new().jidr {
                return Err(invalid("invalid Jazelle identity"));
            }
        } else if cpu.psr_j_bits() != 0
            || cpu.jazelle.jidr != 0
            || cpu.jazelle.jmcr != 0
            || cpu.jazelle.joscr != 0
        {
            return Err(invalid("unexpected Jazelle state for ARM profile"));
        }
    }
    if !matches!(cpu.instruction_size, 2 | 4) {
        return Err(invalid("invalid instruction width"));
    }
    // This adapter owns a standalone A32 PE. An enclosing A64 PE must save
    // its own complete state instead of importing a projected access view.
    if cpu.fp_access_context.is_some() {
        return Err(invalid(
            "enclosing-PE access context is not standalone state",
        ));
    }
    if cpu.standalone_hstr.unwrap_or_default() & !cpu.standalone_hstr_mask() != 0 {
        return Err(invalid("HSTR contains bits outside the saved CPU profile"));
    }
    if !cpu.event_state_is_valid() {
        return Err(invalid("event wait without a halted CPU"));
    }
    Ok(())
}

impl Context {
    fn decode(raw: &[u8]) -> Result<(Self, Option<Reservation>)> {
        let budget = if raw.starts_with(PREV6_TAG)
            || raw.starts_with(JAZELLE_TAG)
            || raw.starts_with(DCC_TAG)
        {
            PREV6_TAG.len() + MAX_PREV6_PAYLOAD
        } else {
            TAG.len() + MAX_PAYLOAD
        };
        if raw.len() > budget {
            return Err(invalid("context exceeds budget"));
        }
        let (mut context, hstr, physical) = if let Some(payload) = raw
            .strip_prefix(PREV6_TAG)
            .or_else(|| raw.strip_prefix(JAZELLE_TAG))
            .or_else(|| raw.strip_prefix(DCC_TAG))
        {
            type Body = (
                Context,
                u32,
                Option<Reservation>,
                EventState,
                PreV6ContextExt,
            );
            let ((mut context, hstr, physical, event, ext), (dcc, lockdown)): (
                Body,
                (rax_isa_arm::aarch32::system::dcc::Dcc, u32),
            ) = if raw.starts_with(DCC_TAG) {
                rax_core::codec::deserialize_limited::<_, MAX_PREV6_PAYLOAD>(payload)
                    .map_err(invalid)?
            } else {
                (
                    rax_core::codec::deserialize_limited::<_, MAX_PREV6_PAYLOAD>(payload)
                        .map_err(invalid)?,
                    Default::default(),
                )
            };
            context.cpu.dcc = dcc;
            if lockdown & !0x1c00_0001 != 0 {
                return Err(invalid("invalid ARM926 lockdown register"));
            }
            context.cpu.tlb_lockdown = lockdown;
            context.cpu.decode_event_state(event);
            ext.jazelle
                .validate_saved(ext.psr_j_bits, raw.starts_with(PREV6_TAG))
                .map_err(invalid)?;
            context.cpu.tcm = ext.tcm;
            context.cpu.jazelle = ext.jazelle;
            context.cpu.restore_psr_j_bits(ext.psr_j_bits);
            context.cpu.xscale = ext.xscale;
            (context, hstr, physical)
        } else if let Some(payload) = raw.strip_prefix(EVENT_TAG) {
            let (mut context, hstr, physical, event): (Self, u32, Option<Reservation>, EventState) =
                rax_core::codec::deserialize_limited::<_, MAX_PAYLOAD>(payload).map_err(invalid)?;
            context.cpu.decode_event_state(event);
            (context, hstr, physical)
        } else if let Some(payload) = raw.strip_prefix(EXCLUSIVE_TAG) {
            let (context, hstr, physical) =
                rax_core::codec::deserialize_limited::<_, MAX_PAYLOAD>(payload).map_err(invalid)?;
            (context, hstr, Some(physical))
        } else {
            let (context, hstr) = Self::decode_legacy(raw)?;
            (context, hstr, None)
        };
        context.cpu.standalone_hstr = Some(hstr);
        if let Some(physical) = physical {
            let address = context
                .exclusive_address
                .ok_or_else(|| invalid("physical reservation has no local tag"))?;
            if !physical.valid()
                || physical.address > u64::from(u32::MAX)
                || physical.size != context.exclusive_size
                || physical.address & 0xfff != u64::from(address & 0xfff)
            {
                return Err(invalid("physical reservation disagrees with local tag"));
            }
        }
        Ok((context, physical))
    }

    fn decode_legacy(raw: &[u8]) -> Result<(Self, u32)> {
        if let Some(payload) = raw
            .strip_prefix(CHECKPOINT_TAG)
            .or_else(|| raw.strip_prefix(HSTR_TAG))
        {
            rax_core::codec::deserialize_limited::<_, MAX_PAYLOAD>(payload).map_err(invalid)
        } else if let Some(payload) = raw.strip_prefix(TAG) {
            Ok((
                rax_core::codec::deserialize_limited::<_, MAX_PAYLOAD>(payload).map_err(invalid)?,
                0,
            ))
        } else if let Some(payload) = raw.strip_prefix(LEGACY_TAG) {
            let old: Context<rax_isa_arm::aarch32::cpu::checkpoint::legacy::LegacyArmv7Cpu> =
                rax_core::codec::deserialize_limited::<_, MAX_PAYLOAD>(payload).map_err(invalid)?;
            Ok((old.into_current(), 0))
        } else {
            Err(invalid("invalid context tag"))
        }
    }

    fn validate(&self, id: u32) -> Result<()> {
        if self.id != id {
            return Err(invalid("vCPU identity differs from target"));
        }
        validate_cpu(&self.cpu)?;
        if let Some(address) = self.exclusive_address
            && (!matches!(self.exclusive_size, 1 | 2 | 4 | 8)
                || address % u32::from(self.exclusive_size) != 0)
        {
            return Err(invalid("invalid exclusive reservation width"));
        }
        Ok(())
    }
}

/// Older captures omitted the public halt flag even when the CPU was waiting.
pub fn validate_checkpoint_halt(
    private_halted: bool,
    public_halted: bool,
    halt_is_represented: bool,
) -> Result<()> {
    if private_halted != public_halted && (halt_is_represented || public_halted) {
        return Err(invalid("public halt state disagrees with backend context"));
    }
    Ok(())
}

impl Aarch32Vcpu {
    fn decode_context(&self, raw: &[u8]) -> Result<(Context, Option<Reservation>)> {
        let (mut context, physical) = Context::decode(raw)?;
        let profile = self.cpu.core_profile();
        let extended =
            raw.starts_with(PREV6_TAG) || raw.starts_with(JAZELLE_TAG) || raw.starts_with(DCC_TAG);
        if self.cpu.configured_profile.is_some()
            && !profile.is_pre_v6()
            && (extended
                || context.cpu.cp15.midr != self.cpu.cp15.midr
                || context.cpu.vfp.fpsid != self.cpu.vfp.fpsid)
        {
            // A valid but different profile ID must not re-label an older
            // core's image, including a compact image with no live bank.
            return Err(invalid(
                "saved CPU identity differs from target ARM profile",
            ));
        }
        if profile.is_pre_v6() && !extended {
            // Compact contexts omit reset banks, including read-only wCID.
            context.cpu.xscale = XscaleState::new_for_isa(profile.isa);
            if !profile.has_jazelle_dbx() {
                context.cpu.jazelle.jidr = 0;
            }
        }
        if (raw.starts_with(JAZELLE_TAG) || raw.starts_with(DCC_TAG)) && !profile.has_jazelle_dbx()
        {
            return Err(invalid("Jazelle state requires a DBX profile"));
        }
        self.cpu.rebind_checkpoint_fp_isa(&mut context.cpu)?;
        context.validate(self.id)?;
        Ok((context, physical))
    }

    pub(super) fn validate_context_record(
        &self,
        state: &rax_state::snapshot::CpuState,
        raw: &[u8],
        emulator: &rax_state::x86_64::emulator::EmulatorState,
    ) -> Result<()> {
        let (context, _) = self.decode_context(raw)?;
        validate_checkpoint_halt(
            context.cpu.is_halted,
            emulator.halted,
            [
                CHECKPOINT_TAG,
                EXCLUSIVE_TAG,
                EVENT_TAG,
                PREV6_TAG,
                JAZELLE_TAG,
                DCC_TAG,
            ]
            .into_iter()
            .any(|tag| raw.starts_with(tag)),
        )?;
        if rax_core::codec::serialize(&super::public_state(&context.cpu)).map_err(invalid)?
            != rax_core::codec::serialize(state).map_err(invalid)?
        {
            return Err(invalid("public registers disagree with backend context"));
        }
        Ok(())
    }

    /// Captures all represented standalone backend state, including banked
    /// registers, CP15, FP controls, exclusives, halt state and the retired count.
    /// Guest RAM remains owned by the caller and must be captured at this same
    /// instruction boundary. The opaque versioned format is separate from the
    /// public register projection returned by `VCpu::get_state`.
    pub fn save_context(&self) -> Result<Vec<u8>> {
        self.encode_context(false, self.bridge.exclusive.get())
    }

    pub(super) fn backend_context(
        &self,
        physical: Option<Reservation>,
    ) -> Result<Option<rax_contracts::backend_context::BackendContext>> {
        Ok(Some(rax_contracts::backend_context::BackendContext {
            kind: rax_contracts::backend_context::AARCH32_CONTEXT,
            data: self.encode_context(true, physical)?,
        }))
    }

    fn encode_context(&self, checkpoint: bool, physical: Option<Reservation>) -> Result<Vec<u8>> {
        self.check_publication()?;
        if let Some(reservation) = physical
            && (self.excl.address.is_none() || self.excl.size != reservation.size)
        {
            return Err(invalid("physical reservation lacks matching local state"));
        }
        let context = Context {
            id: self.id,
            cpu: self.cpu.clone(),
            exclusive_address: physical.and(self.excl.address),
            exclusive_size: physical.map_or(0, |reservation| reservation.size),
            instruction_count: self.insn_count,
        };
        context.validate(self.id)?;
        let hstr = self.cpu.standalone_hstr.unwrap_or_default();
        let event = self.cpu.event_state();
        let profile = self.cpu.core_profile();
        let psr_j_bits = self.cpu.psr_j_bits();
        let needs_prev6_ext = (profile.has_tcm() && !self.cpu.tcm.is_reset_default())
            || (profile.has_jazelle_dbx() && !self.cpu.jazelle.is_reset_default())
            || (profile.has_xscale_acc0() && !self.cpu.xscale.is_reset_default(profile.isa))
            || psr_j_bits != 0;
        // Keep the existing byte format when no live control needs a new field.
        let arm926_ext = self.cpu.dcc.status() != 0 || self.cpu.tlb_lockdown != 0;
        let (tag, payload) = if needs_prev6_ext || arm926_ext {
            let ext = PreV6ContextExt {
                tcm: self.cpu.tcm.clone(),
                jazelle: self.cpu.jazelle,
                psr_j_bits,
                xscale: self.cpu.xscale,
            };
            if arm926_ext {
                (
                    DCC_TAG,
                    rax_core::codec::serialize_limited(
                        &(
                            (&context, hstr, physical, event, ext),
                            (self.cpu.dcc, self.cpu.tlb_lockdown),
                        ),
                        MAX_PREV6_PAYLOAD,
                    ),
                )
            } else {
                (
                    if psr_j_bits != 0 || self.cpu.jazelle.joscr != 0 || self.cpu.jazelle.jmcr != 0
                    {
                        JAZELLE_TAG
                    } else {
                        PREV6_TAG
                    },
                    rax_core::codec::serialize_limited(
                        &(&context, hstr, physical, event, ext),
                        MAX_PREV6_PAYLOAD,
                    ),
                )
            }
        } else if event != EventState::default() {
            (
                EVENT_TAG,
                rax_core::codec::serialize_limited(&(&context, hstr, physical, event), MAX_PAYLOAD),
            )
        } else if let Some(physical) = physical {
            (
                EXCLUSIVE_TAG,
                rax_core::codec::serialize_limited(&(&context, hstr, physical), MAX_PAYLOAD),
            )
        } else if checkpoint {
            (
                CHECKPOINT_TAG,
                rax_core::codec::serialize_limited(&(&context, hstr), MAX_PAYLOAD),
            )
        } else if hstr == 0 {
            (
                TAG,
                rax_core::codec::serialize_limited(&context, MAX_PAYLOAD),
            )
        } else {
            (
                HSTR_TAG,
                rax_core::codec::serialize_limited(&(&context, hstr), MAX_PAYLOAD),
            )
        };
        let payload = payload.map_err(invalid)?;
        let mut raw = Vec::with_capacity(tag.len() + payload.len());
        raw.extend_from_slice(tag);
        raw.extend_from_slice(&payload);
        Ok(raw)
    }

    /// Restores a context into the same vCPU identity. Decoding and admission
    /// finish before any live state changes; rejected inputs preserve the target.
    /// Cached MMU/fault information is derived again before the next access.
    pub fn restore_context(&mut self, raw: &[u8]) -> Result<()> {
        self.check_publication()?;
        let (context, physical) = self.decode_context(raw)?;
        let physical = self.resolve_context_reservation(&context, physical, false)?;
        let bindings = CheckpointBindings::new(&self.bridge.mem, vec![]);
        let scope = bindings.enter()?;
        let permit = scope.prepare_memory(
            self.bridge.exclusive.clone(),
            physical,
            Arc::new(AtomicBool::new(false)),
        )?;
        self.apply_context(context);
        permit.commit();
        Ok(())
    }

    pub(super) fn prepare_context_replacement(&self, raw: &[u8]) -> Result<Self> {
        let (context, physical) = self.decode_context(raw)?;
        let physical = self.resolve_context_reservation(&context, physical, true)?;
        let mut candidate = Self::new(self.id, Arc::clone(&self.bridge.mem));
        candidate.apply_context(context);
        candidate.checkpoint_publication = Some(PreparedExclusive {
            physical,
            completed: Arc::new(AtomicBool::new(false)),
        });
        Ok(candidate)
    }

    fn resolve_context_reservation(
        &self,
        context: &Context,
        physical: Option<Reservation>,
        detached: bool,
    ) -> Result<Option<Reservation>> {
        if physical.is_some() {
            return Ok(physical);
        }
        let Some(address) = context.exclusive_address else {
            return Ok(None);
        };
        let state = BridgeState::for_cpu(&context.cpu);
        if detached && state.mmu.enabled {
            return Err(invalid(
                "legacy translated reservation requires restored RAM",
            ));
        }
        let pa = self
            .bridge
            .translate_with(
                state.mmu,
                state.privileged,
                address,
                rax_core::error::MemoryAccessKind::Read,
            )
            .map_err(|error| invalid(format!("legacy reservation translation: {error:?}")))?;
        Ok(Some(Reservation {
            address: u64::from(pa),
            size: context.exclusive_size,
        }))
    }

    fn apply_context(&mut self, context: Context) {
        self.cpu = context.cpu;
        self.excl = ExclusiveMonitor {
            address: context.exclusive_address,
            size: context.exclusive_size,
        };
        self.insn_count = context.instruction_count;
        *self.bridge.state.borrow_mut() = BridgeState::default();
        self.clear_jit_cache();
    }
}

#[cfg(test)]
mod tests;
