//! The registers of the CPU in the state block of native code.

use crate::aarch32::cpu::{Armv7Cpu, ProcessorMode, Psr};
use rax_model_arm::common::vfp::Fpscr;
use rax_smir::abi::aarch32::links::{A32_NATIVE_STATUS, A32Bank};
use rax_smir::abi::aarch32::region::A32NativeState;
use rax_smir::lower::cross::arm::aarch32::region::{STATUS_A, STATUS_F, STATUS_I};

/// CPSR bits that the region state keeps in other fields: NZCVQ and GE.
const SEPARATE_STATUS: u32 = 0xf80f_0000;

// The native status has all bits that no other field has.
const _: () = assert!(A32_NATIVE_STATUS == !(SEPARATE_STATUS | Psr::EXECUTION_STATE));

/// What VCMP and VMSR write in native code: the condition flags, QC and the
/// cumulative exceptions.
const FPSCR_RESULTS: u32 = 0xf800_009f;
/// Flush to zero.
const FPSCR_FZ: u32 = 1 << 24;

pub(super) fn load_registers(state: &mut A32NativeState, cpu: &mut Armv7Cpu) {
    state.r.copy_from_slice(&cpu.regs[..15]);
    state.set_nzcv(cpu.cpsr.n, cpu.cpsr.z, cpu.cpsr.c, cpu.cpsr.v);
    state.saturated = u32::from(cpu.cpsr.q);
    state.set_ge(cpu.cpsr.ge);
    // Native code goes from one instruction set to the other without a change
    // here, so the state has no T bit.
    state.status = cpu.cpsr.to_u32() & A32_NATIVE_STATUS;
    state.saved_status = cpu.get_current_spsr().map_or(0, Psr::to_u32);
    state.thread_id = [cpu.cp15.tpidrurw, cpu.cp15.tpidruro];
    state.privileged_thread_id = cpu.cp15.tpidrprw;
    [state.banks[0].sp, state.banks[0].lr] = cpu.regs_usr;
    state.system_control = cpu.cp15.sctlr.bits();
    state.fpscr = cpu.vfp.read_fpscr();
    state.fp_raised = 0;
    // The host code for these units runs without a flush.
    let is_vfp11 = cpu.vfp.is_arm11() || cpu.vfp.is_vfp9_s();
    let ignored = if is_vfp11 { FPSCR_FZ } else { 0 };
    state.fp_control = host_fp_control(state.fpscr & !ignored);
    state.vector = cpu.vfp.dregs.as_mut_ptr();
    state.xscale = &raw mut cpu.xscale;
}

pub(super) fn store_registers(
    state: &A32NativeState,
    cpu: &mut Armv7Cpu,
    pc: u32,
    thumb: bool,
    it: u8,
) {
    cpu.regs[..15].copy_from_slice(&state.r);
    cpu.regs[15] = pc;
    let (n, z, c, v) = state.condition_flags();
    cpu.cpsr.n = n;
    cpu.cpsr.z = z;
    cpu.cpsr.c = c;
    cpu.cpsr.v = v;
    cpu.cpsr.q = state.saturated & 1 != 0;
    cpu.cpsr.ge = state.ge();
    cpu.cpsr.t = thumb;
    cpu.cpsr.it_state = it;
    // The CPU has the other bits already, also after a change of the mode.
    cpu.cpsr.a = state.status & STATUS_A != 0;
    cpu.cpsr.i = state.status & STATUS_I != 0;
    cpu.cpsr.f = state.status & STATUS_F != 0;
    if let Some(saved) = cpu.get_current_spsr_mut() {
        *saved = Psr::from_u32(state.saved_status);
    }
    [cpu.cp15.tpidrurw, cpu.cp15.tpidruro] = state.thread_id;
    cpu.cp15.tpidrprw = state.privileged_thread_id;
    cpu.regs_usr = [state.banks[0].sp, state.banks[0].lr];
    let before = cpu.vfp.fpscr.bits();
    let fpscr = before & !FPSCR_RESULTS | state.fpscr & FPSCR_RESULTS | state.fp_raised;
    if fpscr != before {
        let arm11 = cpu.vfp.fpscr.is_arm11();
        cpu.vfp.fpscr = Fpscr::from_bits(fpscr);
        cpu.vfp.fpscr.set_arm11(arm11);
    }
}

/// The modes that native code changes between with their SP, LR and SPSR. User
/// mode has only the first two, which [`load_registers`] copies.
fn banked_modes(cpu: &mut Armv7Cpu) -> [(ProcessorMode, &mut [u32; 2], &mut Psr); 4] {
    [
        (ProcessorMode::Irq, &mut cpu.regs_irq, &mut cpu.spsr_irq),
        (
            ProcessorMode::Supervisor,
            &mut cpu.regs_svc,
            &mut cpu.spsr_svc,
        ),
        (ProcessorMode::Abort, &mut cpu.regs_abt, &mut cpu.spsr_abt),
        (
            ProcessorMode::Undefined,
            &mut cpu.regs_und,
            &mut cpu.spsr_und,
        ),
    ]
}

/// The bank of `mode` in the native state.
fn bank_of(mode: ProcessorMode) -> usize {
    mode as usize & 0xf
}

/// Copies what native code needs besides [`load_registers`] to change the mode.
pub(super) fn load_banks(state: &mut A32NativeState, cpu: &mut Armv7Cpu) {
    for (mode, &mut [sp, lr], status) in banked_modes(cpu) {
        state.banks[bank_of(mode)] = A32Bank {
            sp,
            lr,
            status: status.to_u32(),
            reserved: 0,
        };
    }
    let control = &cpu.cp15.sctlr;
    state.vector_base = control.vector_base() | u32::from(control.te());
    state.supervisor_status = ProcessorMode::Supervisor as u32 | u32::from(control.ee()) << 9;
    let profile = cpu.core_profile();
    state.implemented_status = if profile.is_pre_v6() {
        profile.psr_implemented_mask()
    } else {
        u32::MAX
    };
}

/// Copies the mode and the registers of the other modes to the CPU after native
/// code has changed the mode. Like in the CPU, the bank of the current mode has
/// the registers from before its last entry. [`store_registers`] copies the
/// rest.
pub(super) fn store_banks(state: &A32NativeState, cpu: &mut Armv7Cpu) {
    for (mode, registers, status) in banked_modes(cpu) {
        let bank = &state.banks[bank_of(mode)];
        *registers = [bank.sp, bank.lr];
        *status = Psr::from_u32(bank.status);
    }
    cpu.cpsr = Psr::from_u32(state.status);
}

/// FPCR for scalar arithmetic: AHP, DN, FZ, RMode and FZ16 have the same
/// positions as in the FPSCR.
#[cfg(target_arch = "aarch64")]
fn host_fp_control(fpscr: u32) -> u32 {
    fpscr & 0x07c8_0000
}

/// MXCSR with all exceptions masked and the rounding mode. Native code does
/// not run arithmetic that flushes subnormal numbers.
#[cfg(target_arch = "x86_64")]
fn host_fp_control(fpscr: u32) -> u32 {
    // Arm orders the modes nearest, up, down, zero; x86 nearest, down, up,
    // zero.
    let rounding = [0, 2, 1, 3][(fpscr >> 22 & 3) as usize];
    0x1f80 | rounding << 13
}
