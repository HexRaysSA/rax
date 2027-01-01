//! The properties of a CPU that compiled code depends on.

use super::RegionEnv;
use super::coprocessor::fp_system;
use crate::aarch32::cpu::{ArmMemory, Armv7Cpu, MemoryError, ProcessorMode};
use crate::aarch32::execute::fp_controls::FpAccessContext;
use crate::aarch32::execute::instructions::Executor;
use rax_core::guest::Aarch32Isa;
use rax_model_arm::aarch32::profile::Aarch32CoreProfile;
use rax_model_arm::common::features::ArmFeatures;
use rax_model_arm::decoder::{DecodedInsn, Decoder};
use rax_smir::lower::cross::arm::aarch32::region::{
    Accumulators, FPSCR_MODES, FpConfig, RegionConfig, SavedStatus,
};

/// AHP, DN, FZ, RMode and FZ16.
const FPSCR_CONTROL: u32 = 0x07c8_0000;

/// The inputs of [`region_config`]. The configuration is computed again only
/// when one of them changed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Fingerprint {
    configured_profile: Option<Aarch32CoreProfile>,
    configured_fp_isa: Option<Aarch32Isa>,
    features: ArmFeatures,
    id_pfr0: u32,
    fp_access: FpAccessContext,
    has_mixed_fp_access: bool,
    fp_identity: [u32; 4],
    fpscr_modes: u32,
    sctlr: u32,
    mode: u8,
    big_endian: bool,
    unaligned_fixup: bool,
    shared: bool,
    foreign_code_changes: bool,
    jazelle: bool,
    /// CPAR of an XScale.
    coprocessor_access: u32,
    /// Somebody wants to know the exceptions and the memory accesses.
    is_recorded: bool,
    changes_state: bool,
}

impl Fingerprint {
    pub(super) fn of<E: RegionEnv>(env: &mut E) -> Self {
        let shared = env.is_shared();
        let foreign_code_changes = env.has_foreign_stores();
        let unaligned_fixup = env.unaligned_fixup();
        let big_endian = env.big_endian_data();
        let changes_state = changes_state(env);
        Fingerprint {
            unaligned_fixup,
            shared,
            foreign_code_changes,
            changes_state,
            ..Self::of_cpu(env.cpu(), big_endian)
        }
    }

    /// Whether `other` is the same CPU in another mode or with another data
    /// order, both of which an exception entry or return changes.
    pub(super) fn differs_in_mode_only(&self, other: &Self) -> bool {
        let same_mode = Fingerprint {
            mode: other.mode,
            big_endian: other.big_endian,
            fp_access: FpAccessContext {
                current_el: other.fp_access.current_el,
                ..self.fp_access
            },
            ..*self
        };
        same_mode == *other
    }

    /// The properties of `cpu` without those of its environment, which are
    /// false.
    pub(super) fn of_cpu(cpu: &Armv7Cpu, big_endian: bool) -> Self {
        Fingerprint {
            configured_profile: cpu.configured_profile,
            configured_fp_isa: cpu.configured_fp_isa,
            features: cpu.pstate_features,
            id_pfr0: cpu.cp15.id_pfr0,
            fp_access: cpu.fp_control_context(),
            has_mixed_fp_access: cpu.fp_access_context.is_some(),
            fp_identity: [cpu.vfp.fpsid, cpu.vfp.mvfr0, cpu.vfp.mvfr1, cpu.vfp.mvfr2],
            fpscr_modes: cpu.vfp.fpscr.bits() & FPSCR_MODES,
            sctlr: cpu.cp15.sctlr.bits(),
            mode: cpu.cpsr.mode,
            big_endian,
            unaligned_fixup: false,
            shared: false,
            foreign_code_changes: false,
            jazelle: cpu.jazelle.enabled(),
            coprocessor_access: cpu.xscale.cpar,
            is_recorded: cpu.attempts.is_listening(),
            changes_state: false,
        }
    }
}

/// [`RegionConfig::changes_state`]: whether native code can go between the
/// current mode and the others that bank no registers but SP and LR. The
/// architectural exception levels of an AArch64 CPU have other rules, and a log
/// of exceptions wants to know each one.
///
/// On ARMv8, HCR.TGE makes a return to Supervisor mode illegal. The other
/// illegal returns have a status for which there is no link.
fn changes_state<E: RegionEnv>(env: &mut E) -> bool {
    const HCR_TGE: u64 = 1 << 27;
    if !env.allows_native_state_changes() {
        return false;
    }
    let cpu = env.cpu();
    let context = cpu.fp_control_context();
    let has_plain_mode = matches!(
        ProcessorMode::from_bits(cpu.cpsr.mode),
        Some(
            ProcessorMode::User
                | ProcessorMode::Irq
                | ProcessorMode::Supervisor
                | ProcessorMode::Abort
                | ProcessorMode::Undefined
        )
    );
    has_plain_mode
        && cpu.fp_access_context.is_none()
        && !(context.el2_enabled && context.hcr & HCR_TGE != 0)
        && !cpu.attempts.is_listening()
}

/// The registers that select a translation of each address. Cached
/// translations hold in the state for which they were made, and again when it
/// returns.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct TranslationState {
    pub(super) sctlr: u32,
    pub(super) ttbr: [u64; 2],
    pub(super) ttbcr: u32,
    pub(super) dacr: u32,
    pub(super) fcse: u32,
    pub(super) context_id: u32,
}

impl TranslationState {
    /// Whether the translation tables have the long descriptor format
    /// (TTBCR.EAE).
    pub(super) fn has_long_descriptors(&self) -> bool {
        self.ttbcr >> 31 != 0
    }

    /// Whether the global mappings of the short descriptor format in `other`
    /// hold here, apart from the access that the DACR gives to domains. A TLB
    /// keeps them while the tables and the ASID change.
    pub(super) fn shares_global_mappings(&self, other: &Self) -> bool {
        (self.sctlr, self.ttbcr, self.fcse) == (other.sctlr, other.ttbcr, other.fcse)
            && !self.has_long_descriptors()
    }

    pub(super) fn of(cpu: &Armv7Cpu) -> Self {
        TranslationState {
            sctlr: cpu.cp15.sctlr.bits(),
            ttbr: [cpu.cp15.ttbr0, cpu.cp15.ttbr1],
            ttbcr: cpu.cp15.ttbcr,
            dacr: cpu.cp15.dacr,
            fcse: cpu.cp15.fcseidr,
            context_id: cpu.cp15.contextidr,
        }
    }
}

/// Memory for executor queries and operations that access none.
pub(super) struct NoMemory;

impl ArmMemory for NoMemory {
    fn read_word(&self, addr: u32) -> Result<u32, MemoryError> {
        Err(MemoryError::OutOfBounds(addr))
    }

    fn write_word(&mut self, addr: u32, _value: u32) -> Result<(), MemoryError> {
        Err(MemoryError::OutOfBounds(addr))
    }

    fn read_halfword(&self, addr: u32) -> Result<u16, MemoryError> {
        Err(MemoryError::OutOfBounds(addr))
    }

    fn write_halfword(&mut self, addr: u32, _value: u16) -> Result<(), MemoryError> {
        Err(MemoryError::OutOfBounds(addr))
    }

    fn read_byte(&self, addr: u32) -> Result<u8, MemoryError> {
        Err(MemoryError::OutOfBounds(addr))
    }

    fn write_byte(&mut self, addr: u32, _value: u8) -> Result<(), MemoryError> {
        Err(MemoryError::OutOfBounds(addr))
    }
}

/// Whether the CPU executes `insn` as its encoding describes.
pub(super) fn admits(cpu: &mut Armv7Cpu, insn: &DecodedInsn, it_state: u8) -> bool {
    Executor::new(cpu, &mut NoMemory).admits_native(insn, it_state)
}

/// What decides about [`admits`] besides the properties in a [`RegionConfig`].
/// Code holds only where all of it is the same.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Admission {
    /// SETEND exists (SCTLR.SED).
    setend: bool,
    /// The barriers of CP15 exist in User mode (SCTLR.CP15BEN).
    barriers: bool,
    /// The primary registers of CP15 that EL2 traps, one bit for each (HSTR).
    trapped_registers: u16,
    /// The groups of identification registers that EL2 traps (HCR.TID0 to
    /// HCR.TID3).
    trapped_identity: u64,
}

impl Admission {
    pub(super) fn of(cpu: &mut Armv7Cpu) -> Self {
        const HCR_TID: u64 = 0xf << 15;
        let access = cpu.fp_control_context();
        let is_below_el2 = access.current_el <= 1 && access.el2_enabled;
        Admission {
            setend: Executor::new(cpu, &mut NoMemory).has_setend(),
            barriers: cpu.cp15.sctlr.cp15ben(),
            trapped_registers: (0..16)
                .filter(|&register| access.traps_cp15(register))
                .fold(0, |registers, register| registers | 1 << register),
            trapped_identity: if is_below_el2 {
                access.hcr & HCR_TID
            } else {
                0
            },
        }
    }
}

/// The configuration regions are compiled under in the CPU's current state.
pub(super) fn region_config<E: RegionEnv>(env: &mut E) -> RegionConfig {
    let shared = env.is_shared();
    let foreign_code_changes = env.has_foreign_stores();
    let unaligned_fixup = env.unaligned_fixup();
    let big_endian = env.big_endian_data();
    let changes_state = changes_state(env);
    let cpu = env.cpu();
    let fp = fp_config(cpu);
    let saved_status = cpu.get_current_spsr().map(|_| SavedStatus {
        readable: cpu.readable_spsr_bits(),
        writable: cpu.writable_spsr_bits(),
    });
    RegionConfig {
        profile: cpu.core_profile(),
        strict_alignment: cpu.cp15.sctlr.a(),
        legacy_load_pc: cpu.cp15.sctlr.l4(),
        unaligned_fixup,
        big_endian,
        user_or_system: cpu.is_user_or_system(),
        privileged: cpu.is_privileged(),
        hypervisor: cpu.cpsr.mode == ProcessorMode::Hyp as u8,
        banks_stack: banks_stack(cpu.cpsr.mode),
        saved_status,
        changes_state,
        eret_keeps_masks: eret_keeps_masks(cpu),
        plain_status: cpu.pstate_features.is_empty(),
        shared,
        foreign_code_changes,
        jazelle: cpu.core_profile().has_jazelle_dbx() && cpu.jazelle.enabled(),
        accumulators: accumulators(cpu),
        plain_system_registers: has_plain_system_registers(cpu),
        baseline_host: false,
        fp,
    }
}

/// [`RegionConfig::eret_keeps_masks`].
fn eret_keeps_masks(cpu: &Armv7Cpu) -> bool {
    const SCTLR_NMFI: u32 = 1 << 27;
    let context = cpu.fp_control_context();
    let is_nonsecure = context.have_el3 && !context.secure;
    let has_nonmaskable_fiq = cpu.cp15.sctlr.bits() & SCTLR_NMFI != 0;
    !context.have_el2 && (is_nonsecure || has_nonmaskable_fiq)
}

/// [`RegionConfig::plain_system_registers`]. A log of memory accesses wants to
/// know the writes of the registers that select translations.
fn has_plain_system_registers(cpu: &Armv7Cpu) -> bool {
    let context = cpu.fp_control_context();
    let has_hyp_traps =
        context.current_el <= 1 && context.el2_enabled && (context.hcr != 0 || context.hstr != 0);
    context.current_el != 0
        && !has_hyp_traps
        && cpu.fp_access_context.is_none()
        && !cpu.attempts.is_listening()
}

fn accumulators(cpu: &Armv7Cpu) -> Accumulators {
    let profile = cpu.core_profile();
    if profile.has_iwmmxt() && cpu.xscale.iwmmxt_enabled() {
        Accumulators::DataRegisters
    } else if profile.has_xscale_acc0() && !profile.has_iwmmxt() && cpu.xscale.cp0_enabled() {
        Accumulators::Acc0
    } else {
        Accumulators::None
    }
}

/// [`RegionConfig::banks_stack`] of `mode`.
fn banks_stack(mode: u8) -> bool {
    match ProcessorMode::from_bits(mode) {
        Some(
            ProcessorMode::Irq
            | ProcessorMode::Supervisor
            | ProcessorMode::Monitor
            | ProcessorMode::Abort
            | ProcessorMode::Undefined,
        ) => true,
        Some(
            ProcessorMode::User | ProcessorMode::Fiq | ProcessorMode::Hyp | ProcessorMode::System,
        )
        | None => false,
    }
}

fn fp_config(cpu: &mut Armv7Cpu) -> FpConfig {
    const VADD_F32: u32 = 0xee30_0a00;
    const VLDR_D16: u32 = 0xedd0_0b00;
    const VAND_Q0: u32 = 0xf200_0150;
    const VMRS_FPEXC: u32 = 0xeef8_0a10;
    let mut admitted = |word: u32| {
        Decoder::new_arm()
            .decode(&word.to_le_bytes())
            .is_ok_and(|insn| admits(cpu, &insn, 0))
    };
    let enabled = admitted(VADD_F32);
    let double_bank = admitted(VLDR_D16);
    let simd = admitted(VAND_Q0);
    let has_system = admitted(VMRS_FPEXC);
    let fpscr = cpu.vfp.fpscr.bits();
    FpConfig {
        enabled,
        double_bank,
        simd,
        control: fpscr & FPSCR_CONTROL,
        writable: cpu.vfp.fpscr_mask(),
        scalar: enabled && fpscr & FPSCR_MODES & !FPSCR_CONTROL == 0,
        vfp11: cpu.vfp.is_arm11() || cpu.vfp.is_vfp9_s(),
        system: has_system.then(|| fp_system(&cpu.vfp)),
    }
}
