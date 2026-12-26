//! The properties of a CPU that compiled code depends on.

use super::RegionEnv;
use crate::aarch32::cpu::{ArmMemory, Armv7Cpu, MemoryError, ProcessorMode};
use crate::aarch32::execute::fp_controls::FpAccessContext;
use crate::aarch32::execute::instructions::Executor;
use rax_core::guest::Aarch32Isa;
use rax_model_arm::aarch32::profile::Aarch32CoreProfile;
use rax_model_arm::common::features::ArmFeatures;
use rax_model_arm::decoder::{DecodedInsn, Decoder};
use rax_smir::lower::cross::arm::aarch32::region::{
    FPSCR_MODES, FpConfig, RegionConfig, SavedStatus,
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
}

impl Fingerprint {
    pub(super) fn of<E: RegionEnv>(env: &mut E) -> Self {
        let shared = env.is_shared();
        let foreign_code_changes = env.has_foreign_stores();
        let unaligned_fixup = env.unaligned_fixup();
        let big_endian = env.big_endian_data();
        let cpu = env.cpu();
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
            unaligned_fixup,
            shared,
            foreign_code_changes,
        }
    }
}

/// The inputs of address translation. Cached translations are dropped when
/// one of them changed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct TranslationKey {
    writes: u32,
    sctlr: u32,
    ttbr: [u64; 2],
    ttbcr: u32,
    dacr: u32,
    fcse: u32,
    context_id: u32,
}

impl TranslationKey {
    pub(super) fn of(cpu: &Armv7Cpu) -> Self {
        TranslationKey {
            writes: cpu.translation_writes,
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

/// The configuration regions are compiled under in the CPU's current state.
pub(super) fn region_config<E: RegionEnv>(env: &mut E) -> RegionConfig {
    let shared = env.is_shared();
    let foreign_code_changes = env.has_foreign_stores();
    let unaligned_fixup = env.unaligned_fixup();
    let big_endian = env.big_endian_data();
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
        saved_status,
        plain_status: cpu.pstate_features.is_empty(),
        shared,
        foreign_code_changes,
        baseline_host: false,
        fp,
    }
}

fn fp_config(cpu: &mut Armv7Cpu) -> FpConfig {
    const VADD_F32: u32 = 0xee30_0a00;
    const VLDR_D16: u32 = 0xedd0_0b00;
    const VAND_Q0: u32 = 0xf200_0150;
    let mut admitted = |word: u32| {
        Decoder::new_arm()
            .decode(&word.to_le_bytes())
            .is_ok_and(|insn| admits(cpu, &insn, 0))
    };
    let enabled = admitted(VADD_F32);
    let double_bank = admitted(VLDR_D16);
    let simd = admitted(VAND_Q0);
    let fpscr = cpu.vfp.fpscr.bits();
    FpConfig {
        enabled,
        double_bank,
        simd,
        control: fpscr & FPSCR_CONTROL,
        writable: cpu.vfp.fpscr_mask(),
        scalar: enabled && fpscr & FPSCR_MODES & !FPSCR_CONTROL == 0,
        vfp11: cpu.vfp.is_arm11() || cpu.vfp.is_vfp9_s(),
    }
}
