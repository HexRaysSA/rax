//! CP15 access policy for the represented FP/security/virtualization controls.
use super::*;
use crate::aarch32::execute::fp_admission::{effective_id_isar5, effective_id_isar6};
use crate::aarch32::execute::fp_controls::{D32DIS, NSD32DIS};
use rax_core::guest::Aarch32Isa;
use rax_model_arm::aarch64::aarch32_state::system_trap_rt;
use rax_model_arm::common::sysreg::Cp15Encoding;

const CPACR: (u8, u8, u8, u8) = (1, 0, 0, 2);
const HCPTR: (u8, u8, u8, u8) = (1, 4, 1, 2);
const HSTR: (u8, u8, u8, u8) = (1, 4, 1, 3);
const NSACR: (u8, u8, u8, u8) = (1, 0, 1, 2);
const NSACR_NONSECURE_DEFAULT: u32 = (1 << 10) | (1 << 11);

fn key(enc: Cp15Encoding) -> (u8, u8, u8, u8) {
    (enc.crn, enc.op1, enc.crm, enc.op2)
}

/// The condition in the syndrome of a trapped conditional instruction.
pub(crate) fn trap_condition(cpu: &Armv7Cpu, insn: &DecodedInsn) -> u32 {
    if insn.state.is_thumb() && cpu.cpsr.in_it_block() {
        u32::from(cpu.cpsr.it_condition())
    } else {
        insn.cond.map_or(14, |value| value as u32)
    }
}

/// The trap of a transfer of a register of coprocessor 14 or 15.
pub(crate) fn transfer_trap(
    cpu: &Armv7Cpu,
    insn: &DecodedInsn,
    target_el: u8,
    target_aarch64: bool,
) -> ExecResult {
    let raw = insn.raw;
    let read = raw & (1 << 20) != 0;
    let register = |shift: u32| {
        let r = ((raw >> shift) & 15) as u8;
        u32::from(if target_aarch64 {
            system_trap_rt(r, cpu.cpsr.mode, read)
        } else {
            r
        })
    };
    let is_debug = (raw >> 8) & 15 == 14;
    let (class, fields) = if matches!(insn.mnemonic, Mnemonic::MRRC | Mnemonic::MCRR) {
        (
            if is_debug { 0xc } else { 4 },
            (((raw >> 4) & 15) << 16) | (register(16) << 10),
        )
    } else {
        (
            if is_debug { 5 } else { 3 },
            (((raw >> 5) & 7) << 17) | (((raw >> 21) & 7) << 14) | (((raw >> 16) & 15) << 10),
        )
    };
    let iss = (1 << 24)
        | (trap_condition(cpu, insn) << 20)
        | fields
        | (register(12) << 5)
        | ((raw & 15) << 1)
        | u32::from(read);
    ExecResult::FpAccessTrap {
        target_el,
        syndrome: (class << 26) | (1 << 25) | iss,
        undefined: false,
    }
}

impl<'a, M: ArmMemory> Executor<'a, M> {
    fn fp_cp15_trap(&self, insn: &DecodedInsn, target_el: u8, target_aarch64: bool) -> ExecResult {
        transfer_trap(self.cpu, insn, target_el, target_aarch64)
    }

    pub(super) fn fp_cp15_pair_fault(&self, insn: &DecodedInsn) -> Option<ExecResult> {
        let context = self.cpu.fp_control_context();
        context
            .traps_cp15((insn.raw & 15) as u8)
            .then(|| self.fp_cp15_trap(insn, 2, context.el2_aarch64))
    }

    pub(super) fn fp_cp15_fault(
        &self,
        insn: &DecodedInsn,
        enc: Cp15Encoding,
        read: bool,
    ) -> Option<ExecResult> {
        let k = key(enc);
        let context = self.cpu.fp_control_context();
        let standalone_hstr = k == HSTR && self.cpu.standalone_hstr.is_some();
        if !self.cpu.is_privileged() && !self.pl0_cp15(insn, read, enc) {
            return Some(
                if standalone_hstr || context.rejects_unprivileged_cp15(enc, read) {
                    ExecResult::Exception(ExceptionType::UndefinedInstruction)
                } else {
                    ExecResult::Undefined
                },
            );
        }
        if context.traps_cp15(enc.crn) || context.traps_cp15_tidcp(enc) {
            // The scalar transfer already passed its predicate and EL0
            // privilege checks. The selector precedes register-specific traps.
            return Some(self.fp_cp15_trap(insn, 2, context.el2_aarch64));
        }
        if standalone_hstr {
            let monitor = context.current_el == 3
                && context.have_el3
                && self.cpu.cp15.scr & 1 != 0
                && (context.have_el2 || self.cpu.configured_fp_isa.is_none());
            return if (context.current_el == 2 && context.have_el2) || monitor {
                None
            } else {
                Some(ExecResult::Exception(ExceptionType::UndefinedInstruction))
            };
        }
        if k == HSTR && context.el3_aarch64 && context.current_el != 2 {
            return Some(ExecResult::Undefined);
        }
        if k == NSACR && context.el3_aarch64 {
            // The mixed-width PE has no AArch32 EL3 register bank. Its
            // Non-secure reads expose the architected default at EL1/EL2.
            return match context.current_el {
                1 if context.secure && context.el2_enabled && context.el2_aarch64 => {
                    Some(self.fp_cp15_trap(insn, 2, true))
                }
                1 if context.secure => Some(self.fp_cp15_trap(insn, 3, true)),
                1 | 2 if read && !context.secure => None,
                _ => Some(ExecResult::Undefined),
            };
        }
        let hyp = matches!(
            k,
            (1, 4, 1, 0) | (1, 4, 1, 2) | (1, 4, 0, 0) | (12, 4, 0, 0) | (5, 4, 2, 0)
        );
        if hyp {
            let monitor =
                self.cpu.cpsr.mode == ProcessorMode::Monitor as u8 && self.cpu.cp15.scr & 1 != 0;
            if !context.have_el2 || !(context.current_el == 2 || monitor) {
                return Some(ExecResult::Undefined);
            }
        }
        if matches!(k, (1, 0, 1, 0) | (1, 0, 1, 1) | NSACR) {
            if !context.have_el3 || context.el3_aarch64 || !context.secure && (k != NSACR || !read)
            {
                return Some(ExecResult::Undefined);
            }
        }
        let armv8 = self.cpu.fp_access_context.is_some()
            || self.cpu.configured_fp_isa == Some(Aarch32Isa::V8A32);
        if context.traps_cp15_id(enc, read, armv8) {
            return Some(self.fp_cp15_trap(insn, 2, context.el2_aarch64));
        }
        if k == CPACR && context.current_el == 1 && context.el2_enabled {
            let cptr = if context.el2_aarch64 {
                context.cptr_el2
            } else {
                u64::from(context.hcptr)
            };
            if cptr & (1 << 31) != 0 {
                return Some(self.fp_cp15_trap(insn, 2, context.el2_aarch64));
            }
        }
        if context.have_el3
            && context.el3_aarch64
            && context.cptr_el3 & (1 << 31) != 0
            && (k == CPACR && matches!(context.current_el, 1 | 2)
                || k == HCPTR && context.current_el == 2)
        {
            return Some(self.fp_cp15_trap(insn, 3, true));
        }
        None
    }

    fn fp_cp15_access_masks(&self, enc: Cp15Encoding) -> (u32, u32) {
        let register = key(enc);
        let (mut zero, mut one) = (0, 0);
        let arm11 = self.cpu.fp_access_context.is_none() && self.cpu.vfp.is_arm11();
        let d32_control = self.cpu.has_d32_disable();
        let armv8 = self.cpu.fp_access_context.is_some()
            || self.cpu.configured_fp_isa == Some(Aarch32Isa::V8A32);
        if register == CPACR && !d32_control {
            zero |= D32DIS;
        }
        if register == NSACR && armv8 {
            zero |= NSD32DIS;
        }
        if arm11 {
            // DDI0301H Tables 3-44 and 3-51 predate the Armv7 SIMD and
            // D32 disable bits. There are no attached external coprocessors.
            zero |= match register {
                CPACR => !0x00f0_0000,
                NSACR => !0x0007_3fff,
                _ => 0,
            };
        } else if self.cpu.fp_access_context.is_none() {
            let bank = self.cpu.vfp.mvfr0 & 15;
            // DDI0406C.d B4.1: the control reads as one on a D16 PE.
            match (bank, register) {
                (1, CPACR) if !armv8 => one |= D32DIS,
                (1, NSACR) if !armv8 => one |= NSD32DIS,
                (2, NSACR) if !d32_control => zero |= NSD32DIS,
                _ => {}
            }
            // CP10/CP11 exist when the profile has an execution unit.
            // The imported register bank can also exist on its own.
            if register == CPACR && !self.cpu.vfp.has_scalar_fp() && !self.cpu.vfp.has_advsimd() {
                zero |= 0x00f0_0000;
            }
            if !self.cpu.vfp.has_advsimd() {
                one |= match (bank, register) {
                    (1 | 2, CPACR) => 1 << 31,
                    (1 | 2, NSACR) | (0..=2, HCPTR) => 1 << 15,
                    _ => 0,
                };
            }
        }
        let c = self.cpu.fp_control_context();
        if !c.nsacr_clamps() {
            return (zero, one);
        }
        match register {
            CPACR => {
                if c.nsacr & (1 << 10) == 0 {
                    zero |= 3 << 20;
                }
                if c.nsacr & (1 << 11) == 0 {
                    zero |= 3 << 22;
                }
                if !arm11 && c.nsacr & (1 << 15) != 0 {
                    one |= 1 << 31;
                }
                if d32_control && c.nsacr & NSD32DIS != 0 {
                    one |= D32DIS;
                }
            }
            HCPTR => {
                if c.nsacr & (1 << 10) == 0 {
                    one |= 1 << 10;
                }
                if c.nsacr & (1 << 11) == 0 {
                    one |= 1 << 11;
                }
                if c.nsacr & (1 << 15) != 0 {
                    one |= 1 << 15;
                }
            }
            _ => {}
        }
        (zero, one)
    }

    pub(super) fn pre_v6_cp15_read(&self, enc: Cp15Encoding) -> Option<u32> {
        let profile = self.cpu.core_profile();
        if enc.op1 != 0 {
            return None;
        }
        match (enc.crn, enc.crm, enc.op2) {
            // CRn=0: ID registers (`ARM DDI 0198E` §2.3.1 Table 2-5).
            // Unallocated `c0, c0, op2` aliases MIDR; `CRm != 0` (ARMv6/v7 ID_*) is UNDEFINED.
            (0, 0, 0) => Some(self.cpu.cp15.midr),
            (0, 0, 1) => Some(self.cpu.cp15.ctr),
            (0, 0, 2) => Some(if profile.has_tcm() {
                self.cpu.cp15.tcmtr
            } else {
                self.cpu.cp15.midr
            }),
            (0, 0, 3..=7) => Some(self.cpu.cp15.midr),
            // CRn=1: Control Register (`SCTLR`), plus XScale Auxiliary Control (`c1, c0, 1`).
            (1, 0, 0) => Some(self.cpu.cp15.sctlr.bits()),
            (1, 0, 1) if profile.has_xscale_acc0() => Some(self.cpu.xscale.aux_cr),
            // CRn=2: Single Translation Table Base Register (`TTBR0` only).
            (2, 0, 0) => Some(self.cpu.cp15.ttbr0 as u32),
            // CRn=3: Domain Access Control Register (`DACR`).
            (3, 0, 0) => Some(self.cpu.cp15.dacr),
            // CRn=5: Data & Instruction Fault Status Registers (`DFSR`, `IFSR`).
            (5, 0, 0) => Some(self.cpu.cp15.dfsr),
            (5, 0, 1) => Some(self.cpu.cp15.ifsr),
            // CRn=6: Fault Address Register (`FAR`).
            (6, 0, 0) => Some(self.cpu.cp15.dfar),
            // CRn=7: ARM926EJ-S Test-and-Clean (`c7, c10, 3`) and Test-Clean-Invalidate
            // (`c7, c14, 3`) set Z=1 (`bit 30 = 1`) when the D-cache is clean!
            (7, 10, 3) | (7, 14, 3) => Some(0x4000_0000),
            // CRn=9: ARM926EJ-S Cache Lockdown (`c9, c0, 0/1`) and DTCM/ITCM Region (`c9, c1, 0/1`).
            (9, 0, 0) if profile.has_tcm() => Some(self.cpu.tcm.dcache_lockdown),
            (9, 0, 1) if profile.has_tcm() => Some(self.cpu.tcm.icache_lockdown),
            (9, 1, 0) if profile.has_tcm() => Some(self.cpu.tcm.dtcm.read_region_reg()),
            (9, 1, 1) if profile.has_tcm() => Some(self.cpu.tcm.itcm.read_region_reg()),
            (10, 0, 0) if profile.midr == 0x4106_9265 => Some(self.cpu.tlb_lockdown),
            // CRn=13: FCSE PID (`c13, c0, 0`) and Context/Process ID (`c13, c0, 1`); no `TPIDR*`.
            (13, 0, 0) => Some(self.cpu.cp15.fcseidr & 0xFE00_0000),
            (13, 0, 1) => Some(self.cpu.cp15.contextidr),
            // ARM DDI 0198E, Appendix B.1. No debug overrides are enabled.
            (15, 0, 0) if profile.midr == 0x4106_9265 => Some(0),
            // CRn=15: Intel XScale Coprocessor Access Register (`CPAR`: `c15, c1, 0`).
            (15, 1, 0) if profile.has_xscale_acc0() => Some(self.cpu.xscale.cpar),
            _ => None,
        }
    }

    pub(super) fn pre_v6_cp15_write(&mut self, enc: Cp15Encoding, value: u32) -> bool {
        let profile = self.cpu.core_profile();
        if enc.op1 != 0 {
            return false;
        }
        match (enc.crn, enc.crm, enc.op2) {
            (1, 0, 0) => {
                // Preserve ARM9 fixed-1 bits [6:4]=0b111 (0x70) and bit 3 (W=1, 0x08),
                // masking unimplemented upper ARMv6/v7 control bits.
                let fixed_ones = if profile.has_tcm() {
                    0x0005_0078
                } else {
                    0x0000_0078
                };
                let writable = 0x0000_FF87; // M, A, C, B, S, R, Z, I, V, RR, L4
                let merged = (value & writable) | fixed_ones;
                self.cpu.cp15.sctlr = crate::aarch32::system::cp15::Sctlr::from_bits(merged);
                true
            }
            (1, 0, 1) if profile.has_xscale_acc0() => {
                self.cpu.xscale.aux_cr = value & 0x3;
                true
            }
            (2, 0, 0) => {
                self.cpu.cp15.ttbr0 = (value & 0xFFFF_C000) as u64;
                true
            }
            (3, 0, 0) => {
                self.cpu.cp15.dacr = value;
                true
            }
            (5, 0, 0) => {
                self.cpu.cp15.dfsr = value & 0xFF;
                true
            }
            (5, 0, 1) => {
                self.cpu.cp15.ifsr = value & 0xF;
                true
            }
            (6, 0, 0) => {
                self.cpu.cp15.dfar = value;
                true
            }
            // CRn=7: ARMv4/ARMv5/ARM926EJ-S cache maintenance, prefetch, & Drain Write Buffer.
            (7, 0, 0)
            | (7, 5, 0 | 1 | 2 | 4 | 6)
            | (7, 6, 0 | 1 | 2)
            | (7, 7, 0 | 1 | 2)
            | (7, 10, 1 | 2 | 4)
            | (7, 13, 1)
            | (7, 14, 1 | 2) => true,
            // CRn=8: I-TLB, D-TLB, and Unified TLB invalidate all / by MVA.
            (8, 5 | 6 | 7, 0 | 1) => true,
            // CRn=9: ARM926EJ-S Cache Lockdown & DTCM/ITCM Region Registers.
            (9, 0, 0) if profile.has_tcm() => {
                self.cpu.tcm.dcache_lockdown = value;
                true
            }
            (9, 0, 1) if profile.has_tcm() => {
                self.cpu.tcm.icache_lockdown = value;
                true
            }
            (9, 1, 0) if profile.has_tcm() => {
                self.cpu.tcm.dtcm.write_region_reg(value);
                true
            }
            (9, 1, 1) if profile.has_tcm() => {
                self.cpu.tcm.itcm.write_region_reg(value);
                true
            }
            // ARM DDI 0198E, TLB lockdown c10. No cached TLB or latency
            // model exists here, so only writable register state is retained.
            (10, 0, 0) if profile.midr == 0x4106_9265 => {
                self.cpu.tlb_lockdown = value & 0x1c00_0001;
                true
            }
            // CRn=13: FCSE PID & Context/Process ID.
            (13, 0, 0) => {
                self.cpu.cp15.fcseidr = value & 0xFE00_0000;
                true
            }
            (13, 0, 1) => {
                self.cpu.cp15.contextidr = value;
                true
            }
            // CRn=15: Intel XScale Coprocessor Access Register (`CPAR`: `c15, c1, 0`).
            (15, 1, 0) if profile.has_xscale_acc0() => {
                self.cpu.xscale.cpar = value & crate::aarch32::execute::xscale::CPAR_MASK;
                true
            }
            _ => false,
        }
    }

    pub(super) fn fp_cp15_read(&self, enc: Cp15Encoding) -> Option<u32> {
        if key(enc) == HSTR
            && (self.cpu.fp_access_context.is_some() || self.cpu.standalone_hstr.is_some())
        {
            return Some(self.cpu.fp_control_context().hstr);
        }
        let mut value = self.cpu.cp15.read(enc)?;
        let vfp = &self.cpu.vfp;
        value = match key(enc) {
            NSACR if self.cpu.fp_control_context().el3_aarch64 => NSACR_NONSECURE_DEFAULT,
            (0, 0, 2, 5) => effective_id_isar5(value, vfp.mvfr0, vfp.mvfr1),
            (0, 0, 2, 7) => effective_id_isar6(value, vfp.mvfr0, vfp.mvfr1),
            _ => value,
        };
        let (zero, one) = self.fp_cp15_access_masks(enc);
        Some((value & !zero) | one)
    }

    pub(super) fn fp_cp15_write(&mut self, enc: Cp15Encoding, value: u32) -> bool {
        if key(enc) == HSTR {
            if let Some(context) = &mut self.cpu.fp_access_context {
                context.hstr = value;
                return true;
            }
            let mask = self.cpu.standalone_hstr_mask();
            if let Some(hstr) = &mut self.cpu.standalone_hstr {
                *hstr = value & mask;
                return true;
            }
        }
        let (zero, one) = self.fp_cp15_access_masks(enc);
        // RAZ/WI and RAO/WI views leave the underlying shared register intact.
        let ignored = zero | one;
        let previous = self.cpu.cp15.read(enc).unwrap_or(0);
        self.cpu
            .cp15
            .write(enc, (value & !ignored) | (previous & ignored))
    }
}
