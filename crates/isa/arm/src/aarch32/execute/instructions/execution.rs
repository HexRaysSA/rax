//! Instruction dispatch, condition checks and exception entry.

use crate::aarch32::cpu::{ArmMemory, Armv7Cpu, MemoryError, ProcessorMode, Psr, condition_passed};
use crate::aarch32::execute::instructions::*;
use rax_core::attempt::{Exception, Notice};
use rax_model_arm::common::vfp::RoundingMode;
use rax_model_arm::decoder::{Condition, DecodedInsn, Mnemonic, ThumbDecoder};

impl<'a, M: ArmMemory> Executor<'a, M> {
    /// Create a new executor.
    pub fn new(cpu: &'a mut Armv7Cpu, mem: &'a mut M) -> Self {
        Executor {
            cpu,
            mem: Logged(mem),
            exclusive_monitor: ExclusiveMonitor::new(),
            vbar: 0,
        }
    }

    /// Create a new executor with custom VBAR.
    pub fn with_vbar(cpu: &'a mut Armv7Cpu, mem: &'a mut M, vbar: u32) -> Self {
        Executor {
            cpu,
            mem: Logged(mem),
            exclusive_monitor: ExclusiveMonitor::new(),
            vbar,
        }
    }

    /// Condition evaluation shared with enclosing-PE memory/monitor bridges.
    pub fn condition_matches(&self, insn: &DecodedInsn) -> bool {
        // Thumb IT state predicates the following instruction(s); the IT
        // instruction itself is unconditional and installs the state.
        let cond = if insn.state.is_thumb()
            && self.cpu.cpsr.in_it_block()
            && insn.mnemonic != Mnemonic::IT
        {
            Some(Condition::from_bits(self.cpu.cpsr.it_condition()))
        } else {
            insn.cond
        };

        cond.is_none_or(|condition| self.condition_passed(condition))
    }

    /// These legacy exception and banked-transfer instructions are unavailable in Hyp.
    pub(super) fn undefined_in_hyp(insn: &DecodedInsn) -> bool {
        if matches!(insn.mnemonic, Mnemonic::RFE | Mnemonic::SRS) {
            return true;
        }
        if insn.state.is_thumb() {
            // SUBS PC, LR, #0 decodes separately as ERET.
            return thumb_subs_exception_return(insn);
        }
        Self::a32_legacy_uses_banked_state(insn)
    }

    /// A32 user-bank transfers and legacy exception returns require a banked mode.
    pub(super) fn a32_legacy_uses_banked_state(insn: &DecodedInsn) -> bool {
        if !Self::is_a32_state(insn.state) {
            return false;
        }
        if Self::a32_s_bit(insn) && insn.raw & 0x0e00_0000 == 0x0800_0000 {
            return true;
        }
        // A32 data processing with S=1 and Rd=PC, excluding the compare/test
        // opcodes and register-controlled shifts.
        insn.raw >> 28 != 15
            && insn.raw & 0x0c10_f000 == 0x0010_f000
            && !matches!((insn.raw >> 21) & 15, 8..=11)
            && (insn.raw & (1 << 25) != 0 || insn.raw & (1 << 4) == 0)
            && matches!(
                insn.mnemonic,
                Mnemonic::ANDS
                    | Mnemonic::EORS
                    | Mnemonic::SUBS
                    | Mnemonic::RSBS
                    | Mnemonic::ADDS
                    | Mnemonic::ADCS
                    | Mnemonic::SBCS
                    | Mnemonic::RSCS
                    | Mnemonic::ORRS
                    | Mnemonic::MOVS
                    | Mnemonic::BICS
                    | Mnemonic::MVNS
            )
    }

    /// Execute a single decoded instruction.
    pub(super) fn execute_admitted(&mut self, insn: &DecodedInsn) -> ExecResult {
        // A 16-bit Thumb data-processing instruction sets the flags only
        // outside an IT block (`setflags = !InITBlock()`); the comparisons
        // always set them.
        let in_it_unflagged;
        let insn = if insn.state.is_thumb()
            && insn.size == 2
            && insn.sets_flags
            && self.cpu.cpsr.in_it_block()
            && !matches!(insn.mnemonic, Mnemonic::CMP | Mnemonic::CMN | Mnemonic::TST)
        {
            in_it_unflagged = DecodedInsn {
                sets_flags: false,
                ..insn.clone()
            };
            &in_it_unflagged
        } else {
            insn
        };

        // A T32 Advanced SIMD instruction keeps its own encoding in `raw`;
        // the executors read the A32 one, whose U bit is bit 24.
        let a32_view;
        let insn = if insn.state.is_thumb()
            && insn.size == 4
            && let Some(a32) = ThumbDecoder::a32_equivalent(insn.raw)
            && a32 != insn.raw
        {
            a32_view = DecodedInsn {
                raw: a32,
                ..insn.clone()
            };
            &a32_view
        } else {
            insn
        };

        if let Some(result) = self.exec_short_vector(insn) {
            return result;
        }

        // Dispatch based on mnemonic
        match insn.mnemonic {
            // Data Processing - Arithmetic
            Mnemonic::ADD | Mnemonic::ADDS => self.exec_add(insn),
            Mnemonic::ADC | Mnemonic::ADCS => self.exec_adc(insn),
            Mnemonic::SUB | Mnemonic::SUBS => self.exec_sub(insn),
            Mnemonic::SBC | Mnemonic::SBCS => self.exec_sbc(insn),
            Mnemonic::RSB | Mnemonic::RSBS => self.exec_rsb(insn),
            Mnemonic::RSC | Mnemonic::RSCS => self.exec_rsc(insn),
            Mnemonic::NEG | Mnemonic::NEGS => self.exec_neg(insn),

            // Data Processing - Logical
            Mnemonic::AND | Mnemonic::ANDS => self.exec_and(insn),
            Mnemonic::ORR | Mnemonic::ORRS => self.exec_orr(insn),
            Mnemonic::EOR | Mnemonic::EORS => self.exec_eor(insn),
            Mnemonic::BIC | Mnemonic::BICS => self.exec_bic(insn),
            Mnemonic::ORN | Mnemonic::ORNS => self.exec_orn(insn),

            // Data Processing - Move
            Mnemonic::MOV | Mnemonic::MOVS => self.exec_mov(insn),
            Mnemonic::MVN | Mnemonic::MVNS => self.exec_mvn(insn),
            Mnemonic::MOVZ => self.exec_movw(insn),
            Mnemonic::MOVK => self.exec_movt(insn),

            // Data Processing - Compare
            Mnemonic::CMP => self.exec_cmp(insn),
            Mnemonic::CMN => self.exec_cmn(insn),
            Mnemonic::TST => self.exec_tst(insn),
            Mnemonic::TEQ => self.exec_teq(insn),

            // Data Processing - Shift
            Mnemonic::LSL | Mnemonic::LSLS => self.exec_lsl(insn),
            Mnemonic::LSR | Mnemonic::LSRS => self.exec_lsr(insn),
            Mnemonic::ASR | Mnemonic::ASRS => self.exec_asr(insn),
            Mnemonic::ROR | Mnemonic::RORS => self.exec_ror(insn),
            Mnemonic::RRX | Mnemonic::RRXS => self.exec_rrx(insn),

            // Multiply
            Mnemonic::MUL | Mnemonic::MULS => self.exec_mul(insn),
            Mnemonic::MLA => self.exec_mla(insn),
            Mnemonic::MLS => self.exec_mls(insn),
            Mnemonic::UMULL | Mnemonic::UMULLS => self.exec_umull(insn),
            Mnemonic::SMULL | Mnemonic::SMULLS => self.exec_smull(insn),
            Mnemonic::UMLAL => self.exec_umlal(insn),
            Mnemonic::SMLAL => self.exec_smlal(insn),
            Mnemonic::UMAAL => self.exec_umaal(insn),
            Mnemonic::SDIV => self.exec_sdiv(insn),
            Mnemonic::UDIV => self.exec_udiv(insn),

            // Branch
            Mnemonic::B | Mnemonic::BCC => self.exec_b(insn),
            Mnemonic::BL => self.exec_bl(insn),
            Mnemonic::BX => self.exec_bx(insn),
            Mnemonic::BXJ => self.exec_bxj(insn),
            Mnemonic::BLX => self.exec_blx(insn),
            Mnemonic::T16_BL_PREFIX => self.exec_t16_bl_prefix(insn),
            Mnemonic::T16_BL_SUFFIX => self.exec_t16_bl_suffix(insn),
            Mnemonic::T16_BLX_SUFFIX => self.exec_t16_blx_suffix(insn),
            Mnemonic::CBZ => self.exec_cbz(insn),
            Mnemonic::CBNZ => self.exec_cbnz(insn),
            Mnemonic::TBB => self.exec_tbb(insn),
            Mnemonic::TBH => self.exec_tbh(insn),

            // Load/Store of one register
            Mnemonic::LDR
            | Mnemonic::LDRB
            | Mnemonic::LDRH
            | Mnemonic::LDRSB
            | Mnemonic::LDRSH
            | Mnemonic::STR
            | Mnemonic::STRB
            | Mnemonic::STRH => self.exec_single_transfer(insn),

            // Load/Store Double (LDP/STP are the AArch64 names; A32/T32 LDRD/STRD)
            Mnemonic::LDP => self.exec_ldrd(insn),
            Mnemonic::STP => self.exec_strd(insn),

            // Load/Store Exclusive (preserving acquire/release fences for LDAEX*/STLEX*).
            Mnemonic::LDXR => self.exec_load_exclusive(insn, 4),
            Mnemonic::LDAXR => {
                let res = self.exec_load_exclusive(insn, 4);
                std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                res
            }
            Mnemonic::STXR => self.exec_store_exclusive(insn, 4),
            Mnemonic::STLXR => {
                std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                self.exec_store_exclusive(insn, 4)
            }
            Mnemonic::LDXRB => self.exec_load_exclusive(insn, 1),
            Mnemonic::LDAXRB => {
                let res = self.exec_load_exclusive(insn, 1);
                std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                res
            }
            Mnemonic::STXRB => self.exec_store_exclusive(insn, 1),
            Mnemonic::STLXRB => {
                std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                self.exec_store_exclusive(insn, 1)
            }
            Mnemonic::LDXRH => self.exec_load_exclusive(insn, 2),
            Mnemonic::LDAXRH => {
                let res = self.exec_load_exclusive(insn, 2);
                std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                res
            }
            Mnemonic::STXRH => self.exec_store_exclusive(insn, 2),
            Mnemonic::STLXRH => {
                std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                self.exec_store_exclusive(insn, 2)
            }
            Mnemonic::LDXP => self.exec_load_exclusive(insn, 8),
            Mnemonic::LDAXP => {
                let res = self.exec_load_exclusive(insn, 8);
                std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                res
            }
            Mnemonic::STXP => self.exec_store_exclusive(insn, 8),
            Mnemonic::STLXP => {
                std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                self.exec_store_exclusive(insn, 8)
            }
            Mnemonic::LDAR => self.exec_lda(insn, 4),
            Mnemonic::LDARB => self.exec_lda(insn, 1),
            Mnemonic::LDARH => self.exec_lda(insn, 2),
            Mnemonic::STLR => self.exec_stl(insn, 4),
            Mnemonic::STLRB => self.exec_stl(insn, 1),
            Mnemonic::STLRH => self.exec_stl(insn, 2),
            Mnemonic::CLREX => self.exec_clrex(insn),

            // Load/Store Multiple
            Mnemonic::LDM | Mnemonic::LDMIA => self.exec_ldm_stm(insn, true, false, true),
            Mnemonic::LDMIB => self.exec_ldm_stm(insn, true, true, true),
            Mnemonic::LDMDA => self.exec_ldm_stm(insn, true, false, false),
            Mnemonic::LDMDB => self.exec_ldm_stm(insn, true, true, false),
            Mnemonic::STM | Mnemonic::STMIA => self.exec_ldm_stm(insn, false, false, true),
            Mnemonic::STMIB => self.exec_ldm_stm(insn, false, true, true),
            Mnemonic::STMDA => self.exec_ldm_stm(insn, false, false, false),
            Mnemonic::STMDB => self.exec_ldm_stm(insn, false, true, false),
            Mnemonic::PUSH => self.exec_push(insn),
            Mnemonic::POP => self.exec_pop(insn),

            // System
            Mnemonic::SVC | Mnemonic::SWI => self.exec_svc(insn),
            Mnemonic::HVC => self.exec_hvc(insn),
            Mnemonic::ERET => self.exec_eret(insn),
            Mnemonic::YIELD => {
                std::hint::spin_loop();
                ExecResult::Continue
            }
            Mnemonic::NOP
            | Mnemonic::SEV
            | Mnemonic::SEVL
            | Mnemonic::DGH
            | Mnemonic::BTI
            | Mnemonic::WFET
            | Mnemonic::WFIT => ExecResult::Continue,
            // The other hints (CSDB, DBG, and the unallocated ones) execute
            // as NOP.
            Mnemonic::HINT => ExecResult::Continue,
            Mnemonic::WFI | Mnemonic::WFE => {
                if self.cpu.core_profile().is_pre_v6() {
                    ExecResult::Continue
                } else {
                    ExecResult::Halt
                }
            }
            Mnemonic::CPS => self.exec_cps(insn),
            Mnemonic::SETEND => self.exec_setend(insn),
            Mnemonic::SRS => self.exec_srs(insn),
            Mnemonic::RFE => self.exec_rfe(insn),
            Mnemonic::SWP => self.exec_swp(insn),
            Mnemonic::BKPT => self.exec_bkpt(insn),
            Mnemonic::UDF => ExecResult::Exception(ExceptionType::UndefinedInstruction),
            Mnemonic::MRS => self.exec_mrs(insn),
            Mnemonic::MSR => self.exec_msr(insn),
            // Memory barriers
            Mnemonic::DMB | Mnemonic::DSB | Mnemonic::ISB | Mnemonic::SB => {
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                ExecResult::Continue
            }
            Mnemonic::IT => self.exec_it(insn),

            // Coprocessor
            Mnemonic::MCR => self.exec_mcr(insn),
            Mnemonic::MRC => self.exec_mrc(insn),
            Mnemonic::MCRR => self.exec_mcrr(insn),
            Mnemonic::MRRC => self.exec_mrrc(insn),
            Mnemonic::CDP | Mnemonic::CDP2 => {
                let cp = (insn.raw >> 8) & 0xF;
                if (cp == 0 || cp == 1) && self.cpu.core_profile().has_iwmmxt() {
                    self.exec_xscale_cdp(insn)
                } else {
                    ExecResult::Undefined
                }
            }
            Mnemonic::LDC | Mnemonic::STC => {
                let cp = (insn.raw >> 8) & 0xF;
                if (cp == 0 || cp == 1) && self.cpu.core_profile().has_iwmmxt() {
                    self.exec_xscale_ldc_stc(insn)
                } else {
                    ExecResult::Undefined
                }
            }
            Mnemonic::VMSR => self.exec_mcr(insn),
            Mnemonic::VMRS => self.exec_mrc(insn),
            Mnemonic::VLDR => self.exec_vldr(insn),
            Mnemonic::VSTR => self.exec_vstr(insn),
            Mnemonic::VLDM | Mnemonic::VPOP => self.exec_vldm(insn),
            Mnemonic::VSTM | Mnemonic::VPUSH => self.exec_vstm(insn),
            Mnemonic::VLD1 => self.exec_vld1_multiple(insn),
            Mnemonic::VST1 => self.exec_vst1_multiple(insn),
            Mnemonic::VLD2 => self.exec_vld2_multiple(insn),
            Mnemonic::VST2 => self.exec_vst2_multiple(insn),
            Mnemonic::VLD3 => self.exec_vld3_multiple(insn),
            Mnemonic::VST3 => self.exec_vst3_multiple(insn),
            Mnemonic::VLD4 => self.exec_vld4_multiple(insn),
            Mnemonic::VST4 => self.exec_vst4_multiple(insn),
            Mnemonic::VMOV_F16_CORE | Mnemonic::VMOVX_F16 | Mnemonic::VINS_F16 => {
                self.exec_half_register_move(insn)
            }
            Mnemonic::VMOV => self.exec_vmov(insn),
            Mnemonic::VMOVL | Mnemonic::VSHLL => self.exec_neon_shift_left_long(insn),
            Mnemonic::VMOVN | Mnemonic::VQMOVN | Mnemonic::VQMOVUN => {
                self.exec_neon_narrow_move(insn)
            }
            Mnemonic::VAND
            | Mnemonic::VBIC
            | Mnemonic::VORR
            | Mnemonic::VORN
            | Mnemonic::VEOR
            | Mnemonic::VBSL
            | Mnemonic::VBIT
            | Mnemonic::VBIF => self.exec_neon_logical_register(insn),
            Mnemonic::VMVN => self.exec_neon_vmvn_register(insn),
            Mnemonic::VREV16 | Mnemonic::VREV32 | Mnemonic::VREV64 => {
                self.exec_neon_vrev_register(insn)
            }
            Mnemonic::VSWP => self.exec_neon_vswp(insn),
            Mnemonic::VDUP => self.exec_neon_vdup(insn),
            Mnemonic::VSHL => self.exec_vshl(insn),
            Mnemonic::VQSHL => self.exec_vqshl(insn),
            Mnemonic::VRSHL | Mnemonic::VQRSHL => self.exec_neon_shift_register(insn),
            Mnemonic::VQSHLU => self.exec_neon_saturating_shift_left_immediate(insn),
            Mnemonic::VSHR
            | Mnemonic::VRSHR
            | Mnemonic::VSRA
            | Mnemonic::VRSRA
            | Mnemonic::VSLI
            | Mnemonic::VSRI => self.exec_neon_shift_immediate(insn),
            Mnemonic::VSHRN
            | Mnemonic::VRSHRN
            | Mnemonic::VQSHRN
            | Mnemonic::VQRSHRN
            | Mnemonic::VQSHRUN
            | Mnemonic::VQRSHRUN => self.exec_neon_shift_narrow_immediate(insn),
            Mnemonic::VTRN | Mnemonic::VUZP | Mnemonic::VZIP => {
                self.exec_neon_pairwise_permute(insn)
            }
            Mnemonic::VPADD | Mnemonic::VPMAX | Mnemonic::VPMIN => {
                self.exec_neon_pairwise_integer(insn)
            }
            Mnemonic::VPADDL | Mnemonic::VPADAL => self.exec_neon_pairwise_add_long(insn),
            Mnemonic::VHADD | Mnemonic::VRHADD | Mnemonic::VHSUB => {
                self.exec_neon_halving_add_sub(insn)
            }
            Mnemonic::VCEQ | Mnemonic::VCGT | Mnemonic::VCGE | Mnemonic::VTST => {
                self.exec_neon_compare(insn)
            }
            Mnemonic::VCLE | Mnemonic::VCLT => self.exec_neon_compare_zero(insn),
            Mnemonic::VACGT | Mnemonic::VACGE => self.exec_neon_fp_compare(insn),
            Mnemonic::VQADD | Mnemonic::VQSUB => self.exec_neon_saturating_add_sub(insn),
            Mnemonic::VQDMULH | Mnemonic::VQRDMULH | Mnemonic::VQRDMLAH | Mnemonic::VQRDMLSH => {
                self.exec_neon_saturating_doubling_mulh(insn)
            }
            Mnemonic::VQABS | Mnemonic::VQNEG => self.exec_neon_saturating_abs_neg(insn),
            Mnemonic::VRECPE | Mnemonic::VRSQRTE => self.exec_neon_recip_estimate(insn),
            Mnemonic::VRECPS | Mnemonic::VRSQRTS => self.exec_neon_recip_step(insn),
            Mnemonic::VADDL | Mnemonic::VADDW | Mnemonic::VSUBL | Mnemonic::VSUBW => {
                self.exec_neon_long_wide_add_sub(insn)
            }
            Mnemonic::VADDHN | Mnemonic::VRADDHN | Mnemonic::VSUBHN | Mnemonic::VRSUBHN => {
                self.exec_neon_narrow_add_sub(insn)
            }
            Mnemonic::VMULL
            | Mnemonic::VMLAL
            | Mnemonic::VMLSL
            | Mnemonic::VQDMULL
            | Mnemonic::VQDMLAL
            | Mnemonic::VQDMLSL => self.exec_neon_long_multiply(insn),
            Mnemonic::VCLS | Mnemonic::VCLZ | Mnemonic::VCNT => self.exec_neon_count_register(insn),
            Mnemonic::VEXT => self.exec_neon_vext(insn),
            Mnemonic::VTBL | Mnemonic::VTBX => self.exec_neon_table_lookup(insn),
            Mnemonic::VMAX | Mnemonic::VMIN => self.exec_neon_minmax(insn),
            Mnemonic::VABD => self.exec_neon_absdiff(insn),
            Mnemonic::VABA => self.exec_neon_integer_absdiff_accum(insn),
            Mnemonic::VABDL | Mnemonic::VABAL => self.exec_neon_integer_absdiff_long(insn),
            Mnemonic::VADD | Mnemonic::VSUB => self.exec_vadd_vsub(insn),
            Mnemonic::VMUL => self.exec_vmul(insn),
            Mnemonic::VDIV => self.exec_vfp_binop(insn),
            Mnemonic::VNMUL => self.exec_vfp_binop(insn),
            Mnemonic::VMAXNM_F32
            | Mnemonic::VMAXNM_F16
            | Mnemonic::VMINNM_F32
            | Mnemonic::VMINNM_F16
                if rax_model_arm::decoder::Aarch32Decoder::decode_neon_fp_number_minmax(
                    insn.raw,
                )
                .is_some() =>
            {
                self.exec_neon_fp_minmax(insn)
            }
            Mnemonic::VMAXNM_F32
            | Mnemonic::VMAXNM_F64
            | Mnemonic::VMAXNM_F16
            | Mnemonic::VMINNM_F32
            | Mnemonic::VMINNM_F64
            | Mnemonic::VMINNM_F16 => self.exec_vfp_binop(insn),
            Mnemonic::VSELEQ | Mnemonic::VSELGE | Mnemonic::VSELGT | Mnemonic::VSELVS => {
                self.exec_vsel(insn)
            }
            Mnemonic::VMLA | Mnemonic::VMLS => self.exec_vmla_vmls(insn),
            Mnemonic::VFMAL | Mnemonic::VFMLS => self.exec_neon_fp16_fused_multiply_long(insn),
            Mnemonic::VCADD | Mnemonic::VCMLA => self.exec_neon_complex(insn),
            Mnemonic::VSDOT
            | Mnemonic::VUDOT
            | Mnemonic::VUSDOT
            | Mnemonic::VSUDOT
            | Mnemonic::VSMMLA
            | Mnemonic::VUMMLA
            | Mnemonic::VUSMMLA => self.exec_neon_int8_product(insn),
            Mnemonic::VCVTB_BF16_F32
            | Mnemonic::VCVTT_BF16_F32
            | Mnemonic::VCVT_BF16_F32
            | Mnemonic::VDOT_BF16
            | Mnemonic::VMMLA_BF16
            | Mnemonic::VFMAB_BF16
            | Mnemonic::VFMAT_BF16 => self.exec_bfloat(insn),
            Mnemonic::AESE
            | Mnemonic::AESD
            | Mnemonic::AESMC
            | Mnemonic::AESIMC
            | Mnemonic::SHA1C
            | Mnemonic::SHA1P
            | Mnemonic::SHA1M
            | Mnemonic::SHA1H
            | Mnemonic::SHA1SU0
            | Mnemonic::SHA1SU1
            | Mnemonic::SHA256H
            | Mnemonic::SHA256H2
            | Mnemonic::SHA256SU0
            | Mnemonic::SHA256SU1
            | Mnemonic::VMULL_P64 => self.exec_aarch32_crypto(insn),
            Mnemonic::VFMA
            | Mnemonic::VFMS
            | Mnemonic::VNMLA
            | Mnemonic::VNMLS
            | Mnemonic::VFNMA
            | Mnemonic::VFNMS => self.exec_vfp_accop(insn),
            Mnemonic::VABS | Mnemonic::VNEG if Self::is_neon_abs_neg(insn.raw) => {
                self.exec_neon_abs_neg(insn)
            }
            Mnemonic::VABS | Mnemonic::VNEG => self.exec_vfp_unop(insn),
            Mnemonic::VSQRT => self.exec_vfp_unop(insn),
            Mnemonic::VRINTA_F16
            | Mnemonic::VRINTA_F32
            | Mnemonic::VRINTM_F16
            | Mnemonic::VRINTM_F32
            | Mnemonic::VRINTN_F16
            | Mnemonic::VRINTN_F32
            | Mnemonic::VRINTP_F16
            | Mnemonic::VRINTP_F32
            | Mnemonic::VRINTX_F16
            | Mnemonic::VRINTX_F32
            | Mnemonic::VRINTZ_F16
            | Mnemonic::VRINTZ_F32
                if Self::is_neon_vrint_shape(insn.raw) =>
            {
                self.exec_neon_vrint(insn)
            }
            Mnemonic::VRINTA_F32
            | Mnemonic::VRINTA_F64
            | Mnemonic::VRINTM_F32
            | Mnemonic::VRINTM_F64
            | Mnemonic::VRINTN_F32
            | Mnemonic::VRINTN_F64
            | Mnemonic::VRINTP_F32
            | Mnemonic::VRINTP_F64
            | Mnemonic::VRINTP_F16
            | Mnemonic::VRINTR_F32
            | Mnemonic::VRINTR_F64
            | Mnemonic::VRINTR_F16
            | Mnemonic::VRINTX_F32
            | Mnemonic::VRINTX_F64
            | Mnemonic::VRINTX_F16
            | Mnemonic::VRINTZ_F32
            | Mnemonic::VRINTZ_F64
            | Mnemonic::VRINTZ_F16
            | Mnemonic::VRINTA_F16
            | Mnemonic::VRINTM_F16
            | Mnemonic::VRINTN_F16 => self.exec_vrint(insn),
            Mnemonic::VCMP | Mnemonic::VCMPE => self.exec_vcmp(insn),
            Mnemonic::VCVTA_S16_F16
            | Mnemonic::VCVTA_U16_F16
            | Mnemonic::VCVTN_S16_F16
            | Mnemonic::VCVTN_U16_F16
            | Mnemonic::VCVTP_S16_F16
            | Mnemonic::VCVTP_U16_F16
            | Mnemonic::VCVTM_S16_F16
            | Mnemonic::VCVTM_U16_F16
            | Mnemonic::VCVTA_S32_F32
            | Mnemonic::VCVTA_U32_F32
            | Mnemonic::VCVTA_S32_F16
            | Mnemonic::VCVTA_U32_F16
            | Mnemonic::VCVT_S32_F32
            | Mnemonic::VCVT_U32_F32
            | Mnemonic::VCVT_S32_F16
            | Mnemonic::VCVT_U32_F16
            | Mnemonic::VCVTM_S32_F32
            | Mnemonic::VCVTM_U32_F32
            | Mnemonic::VCVTM_S32_F16
            | Mnemonic::VCVTM_U32_F16
            | Mnemonic::VCVTN_S32_F32
            | Mnemonic::VCVTN_U32_F32
            | Mnemonic::VCVTN_S32_F16
            | Mnemonic::VCVTN_U32_F16
            | Mnemonic::VCVTP_S32_F16
            | Mnemonic::VCVTP_U32_F16
            | Mnemonic::VCVTP_S32_F32
            | Mnemonic::VCVTP_U32_F32
                if Self::is_neon_directed_convert_shape(insn.raw) =>
            {
                self.exec_neon_directed_convert(insn)
            }
            Mnemonic::VCVT_F16_S16
            | Mnemonic::VCVT_F16_U16
            | Mnemonic::VCVT_S16_F16
            | Mnemonic::VCVT_U16_F16
            | Mnemonic::VCVTB_F64_F16
            | Mnemonic::VCVTT_F64_F16
            | Mnemonic::VCVTB_F16_F64
            | Mnemonic::VCVTT_F16_F64
            | Mnemonic::VCVT_F16_S16_FIXED
            | Mnemonic::VCVT_S16_F16_FIXED
            | Mnemonic::VCVT_F16_U16_FIXED
            | Mnemonic::VCVT_U16_F16_FIXED
            | Mnemonic::VCVT_F16_S32_FIXED
            | Mnemonic::VCVT_S32_F16_FIXED
            | Mnemonic::VCVT_F16_U32_FIXED
            | Mnemonic::VCVT_U32_F16_FIXED
            | Mnemonic::VCVT_F32_S16_FIXED
            | Mnemonic::VCVT_S16_F32_FIXED
            | Mnemonic::VCVT_F32_U16_FIXED
            | Mnemonic::VCVT_U16_F32_FIXED
            | Mnemonic::VCVT_F64_S16_FIXED
            | Mnemonic::VCVT_S16_F64_FIXED
            | Mnemonic::VCVT_F64_U16_FIXED
            | Mnemonic::VCVT_U16_F64_FIXED
            | Mnemonic::VCVT_F32_S32
            | Mnemonic::VCVT_F32_U32
            | Mnemonic::VCVT_F16_S32
            | Mnemonic::VCVT_F16_U32
            | Mnemonic::VCVT_S32_F32
            | Mnemonic::VCVT_U32_F32
            | Mnemonic::VCVT_S32_F16
            | Mnemonic::VCVT_U32_F16
            | Mnemonic::VCVT_F64_S32
            | Mnemonic::VCVT_F64_U32
            | Mnemonic::VCVT_S32_F64
            | Mnemonic::VJCVT_S32_F64
            | Mnemonic::VCVT_U32_F64
            | Mnemonic::VCVT_F64_F32
            | Mnemonic::VCVT_F32_F64
            | Mnemonic::VCVT_F16_F32
            | Mnemonic::VCVT_F32_F16
            | Mnemonic::VCVTB_F32_F16
            | Mnemonic::VCVTT_F32_F16
            | Mnemonic::VCVTB_F16_F32
            | Mnemonic::VCVTT_F16_F32
            | Mnemonic::VCVT_F32_S32_FIXED
            | Mnemonic::VCVT_F32_U32_FIXED
            | Mnemonic::VCVT_S32_F32_FIXED
            | Mnemonic::VCVT_U32_F32_FIXED
            | Mnemonic::VCVT_F64_S32_FIXED
            | Mnemonic::VCVT_F64_U32_FIXED
            | Mnemonic::VCVT_S32_F64_FIXED
            | Mnemonic::VCVT_U32_F64_FIXED
            | Mnemonic::VCVTA_S32_F32
            | Mnemonic::VCVTA_U32_F32
            | Mnemonic::VCVTA_S32_F16
            | Mnemonic::VCVTA_U32_F16
            | Mnemonic::VCVTA_S32_F64
            | Mnemonic::VCVTA_U32_F64
            | Mnemonic::VCVTM_S32_F32
            | Mnemonic::VCVTM_U32_F32
            | Mnemonic::VCVTM_S32_F16
            | Mnemonic::VCVTM_U32_F16
            | Mnemonic::VCVTM_S32_F64
            | Mnemonic::VCVTM_U32_F64
            | Mnemonic::VCVTN_S32_F32
            | Mnemonic::VCVTN_U32_F32
            | Mnemonic::VCVTN_S32_F16
            | Mnemonic::VCVTN_U32_F16
            | Mnemonic::VCVTN_S32_F64
            | Mnemonic::VCVTN_U32_F64
            | Mnemonic::VCVTP_S32_F16
            | Mnemonic::VCVTP_U32_F16
            | Mnemonic::VCVTP_S32_F32
            | Mnemonic::VCVTP_U32_F32
            | Mnemonic::VCVTP_S32_F64
            | Mnemonic::VCVTP_U32_F64
            | Mnemonic::VCVTR_S32_F16
            | Mnemonic::VCVTR_U32_F16
            | Mnemonic::VCVTR_S32_F32
            | Mnemonic::VCVTR_U32_F32
            | Mnemonic::VCVTR_S32_F64
            | Mnemonic::VCVTR_U32_F64 => self.exec_vcvt(insn),

            // Bit manipulation
            Mnemonic::CLZ => self.exec_clz(insn),
            Mnemonic::REV => self.exec_rev(insn),
            Mnemonic::REV16 => self.exec_rev16(insn),
            Mnemonic::REVSH => self.exec_revsh(insn),
            Mnemonic::RBIT => self.exec_rbit(insn),

            // Bit field
            Mnemonic::BFC => self.exec_bfc(insn),
            Mnemonic::BFI => self.exec_bfi(insn),
            Mnemonic::UBFX => self.exec_ubfx(insn),
            Mnemonic::SBFX => self.exec_sbfx(insn),

            // Extension
            Mnemonic::SXTB => self.exec_sxtb(insn),
            Mnemonic::SXTH => self.exec_sxth(insn),
            Mnemonic::UXTB => self.exec_uxtb(insn),
            Mnemonic::UXTH => self.exec_uxth(insn),

            // Saturating arithmetic
            Mnemonic::USAT => self.exec_usat(insn),
            Mnemonic::SSAT => self.exec_ssat(insn),

            // AArch32 media / DSP
            Mnemonic::A32_PARALLEL => self.exec_a32_parallel(insn),
            Mnemonic::A32_PKH => self.exec_a32_pkh(insn),
            Mnemonic::A32_EXTEND => self.exec_a32_extend(insn),
            Mnemonic::A32_SAT16 => self.exec_a32_sat16(insn),
            Mnemonic::A32_SAT_ADDSUB => self.exec_a32_sat_addsub(insn),
            Mnemonic::A32_HMUL => self.exec_a32_hmul(insn),
            Mnemonic::A32_DUAL => self.exec_a32_dual(insn),
            Mnemonic::A32_SMLALD => self.exec_a32_smlald(insn),
            Mnemonic::A32_SMMUL => self.exec_a32_smmul(insn),
            Mnemonic::A32_USAD => self.exec_a32_usad(insn),
            Mnemonic::A32_SEL => self.exec_a32_sel(insn),

            // Undefined/Unknown
            Mnemonic::UNDEFINED | Mnemonic::UNKNOWN => ExecResult::Undefined,

            // Not yet implemented
            _ => ExecResult::Undefined,
        }
    }

    // =========================================================================
    // Exception Handling
    // =========================================================================

    /// Tell the log about an exception that is taken now. An entry to Hyp mode has
    /// its syndrome, return address and vector.
    fn log_exception(&mut self, exception: &ExceptionType, hyp_entry: Option<(u32, u32, u32)>) {
        if !self.cpu.attempts.is_listening() {
            return;
        }
        let cp15 = &self.cpu.cp15;
        let vector = hyp_entry.map_or(exception.vector_offset(), |entry| entry.2);
        let (detail, address) = match (hyp_entry, exception) {
            (Some((syndrome, ..)), _) => (syndrome, None),
            (None, ExceptionType::PrefetchAbort(address)) => (cp15.ifsr, Some(*address)),
            (None, ExceptionType::DataAbort(address)) => (cp15.dfsr, Some(*address)),
            _ => (0, None),
        };
        // Only the return address of a call skips an instruction.
        let source = match exception {
            ExceptionType::SupervisorCall(_) | ExceptionType::HypervisorCall(_) => {
                self.cpu.regs[15].wrapping_add(u32::from(self.cpu.instruction_size))
            }
            _ => self.cpu.regs[15],
        };
        self.cpu.attempts.notice(Notice::Exception(Exception {
            is_interrupt: matches!(exception, ExceptionType::Irq | ExceptionType::Fiq),
            number: u64::from(vector / 4),
            detail: detail.into(),
            address: address.map(u64::from),
            source: source.into(),
        }));
    }

    /// Take an exception and switch to the appropriate mode.
    pub fn take_exception(&mut self, exception: ExceptionType) {
        if matches!(
            exception,
            ExceptionType::UndefinedInstruction | ExceptionType::FloatingPoint(_)
        ) {
            let context = self.cpu.fp_control_context();
            let own_hyp = context.current_el == 2;
            let route = context.current_el == 0
                && context.el2_enabled
                && self.cpu.cp15.hcr & (1 << 27) != 0;
            if own_hyp || route {
                let syndrome = u32::from(self.cpu.instruction_size == 4) << 25;
                self.take_exception(ExceptionType::HypervisorTrap {
                    syndrome,
                    undefined: own_hyp,
                });
                return;
            }
        }
        // Exception entry clears the local exclusive monitor. Without this,
        // a LDREX/STREX pair interrupted by IRQ/FIQ can incorrectly complete
        // against stale state after the handler has run.
        self.exclusive_monitor.clear();
        self.mem.clear_exclusive();

        let hyp_entry = match exception {
            ExceptionType::HypervisorTrap { syndrome, .. } => {
                Some((syndrome, self.cpu.regs[15], exception.vector_offset()))
            }
            ExceptionType::HypervisorCall(immediate) => Some((
                (0x12 << 26) | (1 << 25) | u32::from(immediate),
                self.cpu.regs[15].wrapping_add(4),
                if self.cpu.cpsr.mode == ProcessorMode::Hyp as u8 {
                    8
                } else {
                    0x14
                },
            )),
            _ => None,
        };
        self.cpu.interrupt_attempt();
        self.log_exception(&exception, hyp_entry);
        let is_call = matches!(
            exception,
            ExceptionType::SupervisorCall(_) | ExceptionType::HypervisorCall(_)
        );
        if is_call && self.cpu.cpsr.t {
            // AArch32.TakeSVCException and AArch32.TakeHVCException: the saved
            // state is that of the instruction to return to.
            self.cpu.cpsr.advance_it_state();
        }
        if let Some((syndrome, return_pc, vector)) = hyp_entry {
            let saved = self.cpu.cpsr.clone();
            self.cpu.change_mode(ProcessorMode::Hyp);
            self.cpu.spsr_hyp = saved;
            self.cpu.cp15.hsr = syndrome;
            self.cpu.cp15.elr_hyp = return_pc;
            let scr = self.cpu.cp15.scr;
            if scr & (1 << 3) == 0 {
                self.cpu.cpsr.a = true;
            }
            if scr & (1 << 1) == 0 {
                self.cpu.cpsr.i = true;
            }
            if scr & (1 << 2) == 0 {
                self.cpu.cpsr.f = true;
            }
            self.cpu.cpsr.t = self.cpu.cp15.hsctlr.te();
            self.cpu.cpsr.j = false;
            self.cpu.cpsr.e = self.cpu.cp15.hsctlr.ee();
            self.cpu.cpsr.il = false;
            self.cpu.cpsr.it_state = 0;
            self.cpu.regs[15] = self.cpu.cp15.hvbar.wrapping_add(vector);
            return;
        }

        let target_mode = exception.target_mode();
        let vector_offset = exception.vector_offset();

        // Save CPSR to SPSR of target mode
        let cpsr_value = self.cpu.cpsr.to_u32();

        // Calculate return address based on exception type
        let return_addr = match &exception {
            ExceptionType::UndefinedInstruction | ExceptionType::FloatingPoint(_) => {
                self.cpu.regs[15].wrapping_add(if self.cpu.cpsr.t { 2 } else { 4 })
            }
            ExceptionType::SupervisorCall(_) => {
                self.cpu.regs[15].wrapping_add(u32::from(self.cpu.instruction_size))
            }
            ExceptionType::PrefetchAbort(_) => self.cpu.regs[15].wrapping_add(4),
            ExceptionType::DataAbort(_) => self.cpu.regs[15].wrapping_add(8),
            ExceptionType::Irq => self.cpu.regs[15].wrapping_add(4),
            ExceptionType::Fiq => self.cpu.regs[15].wrapping_add(4),
            ExceptionType::Breakpoint(_) => self.cpu.regs[15].wrapping_add(4),
            ExceptionType::Reset => 0,
            ExceptionType::HypervisorTrap { .. } | ExceptionType::HypervisorCall(_) => {
                unreachable!("handled above")
            }
        };

        // Switch mode
        if self.cpu.cpsr.mode == ProcessorMode::Monitor as u8 {
            self.cpu.cp15.scr &= !1;
            self.cpu.set_nonsecure(false);
        }
        self.cpu.change_mode(target_mode);

        // Set SPSR
        if let Some(spsr) = self.cpu.get_current_spsr_mut() {
            *spsr = Psr::from_u32(cpsr_value);
        }

        // Set LR to return address
        self.cpu.regs[14] = return_addr;

        // Update CPSR
        self.mask_interrupts(&exception);
        self.cpu.cpsr.t = self.cpu.cp15.sctlr.te();
        self.cpu.cpsr.j = false;
        self.cpu.cpsr.e = self.cpu.cp15.sctlr.ee();
        self.cpu.cpsr.il = false;
        self.cpu.cpsr.it_state = 0;

        // Branch to vector
        self.cpu.regs[15] = self.vbar.wrapping_add(vector_offset);
    }

    /// Sets the masks in CPSR for `exception`, whose mode the CPU has entered, as
    /// AArch32.EnterMode does. In Non-secure state without the Virtualization
    /// Extensions, SCR.AW and SCR.FW decide whether A and F can change (DDI 0406C.d
    /// Table B1-10). Bit 8 is reserved before ARMv6.
    fn mask_interrupts(&mut self, exception: &ExceptionType) {
        const SCR_FW: u32 = 1 << 4;
        const SCR_AW: u32 = 1 << 5;
        let is_reset = matches!(exception, ExceptionType::Reset);
        let masks_fiq = is_reset || matches!(exception, ExceptionType::Fiq);
        let masks_aborts = masks_fiq
            || matches!(
                exception,
                ExceptionType::PrefetchAbort(_)
                    | ExceptionType::Breakpoint(_)
                    | ExceptionType::DataAbort(_)
                    | ExceptionType::Irq
            );
        let context = self.cpu.fp_control_context();
        let needs_permission = !is_reset
            && self.cpu.fp_access_context.is_none()
            && context.have_el3
            && !context.secure
            && !context.have_el2;
        let scr = self.cpu.cp15.scr;
        let is_writable = |permission: u32| !needs_permission || scr & permission != 0;
        self.cpu.cpsr.i = true;
        if masks_fiq && is_writable(SCR_FW) {
            self.cpu.cpsr.f = true;
        }
        if masks_aborts && is_writable(SCR_AW) && !self.cpu.core_profile().is_pre_v6() {
            self.cpu.cpsr.a = true;
        }
    }

    /// DDI 0406C.d B1.3 chooses Undefined for a disallowed legacy
    /// exception return before committing the destination register bank.
    pub(crate) fn exception_return_mode_admitted(&self, saved: u32) -> bool {
        let mode = (saved & 31) as u8;
        if self.cpu.configured_hyp_unavailable(mode) {
            return false;
        }
        if self.cpu.fp_access_context.is_some()
            || self.cpu.configured_fp_isa == Some(rax_core::guest::Aarch32Isa::V8A32)
        {
            return true;
        }
        let Some(mode) = ProcessorMode::from_bits(mode) else {
            return false;
        };
        let control = self.cpu.fp_control_context();
        match mode {
            ProcessorMode::Monitor => control.have_el3 && control.secure,
            ProcessorMode::Fiq => control.secure || self.cpu.cp15.nsacr & (1 << 19) == 0,
            ProcessorMode::Hyp => {
                control.have_el2
                    && self.cpu.cp15.scr & 1 != 0
                    && matches!(control.current_el, 2 | 3)
            }
            _ => true,
        }
    }

    /// Return from exception (MOVS PC, LR or SUBS PC, LR, #imm with S bit).
    pub fn exception_return(&mut self) {
        if let Some(saved) = self.cpu.get_current_spsr().cloned()
            && self.restore_armv8_return_status(saved)
        {
            return;
        }
        if self.cpu.cpsr.mode == ProcessorMode::Monitor as u8 {
            self.cpu.nonsecure = self.cpu.cp15.scr & 1 != 0;
        }
        if let Some(spsr) = self.cpu.get_current_spsr() {
            let mut spsr_value = spsr.to_u32();
            if self.cpu.core_profile().is_pre_v6() {
                spsr_value &= self.cpu.core_profile().psr_implemented_mask();
            }

            if let Some(mode) = ProcessorMode::from_bits((spsr_value & 0x1F) as u8) {
                // Bank-switch first: change_mode reads the OLD mode from
                // cpsr.mode to save the outgoing SP/LR, so the full CPSR
                // restore must happen after it.
                self.cpu.change_mode(mode);
                self.cpu.cpsr = Psr::restored(spsr_value);
            }
        }
    }

    /// Install the status for an exception return in the configured Armv8-A32 engine.
    pub(crate) fn restore_armv8_return_status(&mut self, mut saved: Psr) -> bool {
        if self.cpu.configured_fp_isa != Some(rax_core::guest::Aarch32Isa::V8A32)
            || self.cpu.fp_access_context.is_some()
        {
            return false;
        }
        let control = self.cpu.fp_control_context();
        let returning_from_monitor = self.cpu.cpsr.mode == ProcessorMode::Monitor as u8;
        let below_el3_nonsecure = if returning_from_monitor {
            self.cpu.cp15.scr & 1 != 0
        } else {
            !control.secure
        };
        let destination = ProcessorMode::from_bits(saved.mode).and_then(|mode| {
            let el = match mode {
                ProcessorMode::Monitor if control.have_el3 => 3,
                ProcessorMode::Hyp if control.have_el2 && below_el3_nonsecure => 2,
                ProcessorMode::Monitor | ProcessorMode::Hyp => return None,
                ProcessorMode::User => 0,
                _ => 1,
            };
            let el1_blocked =
                el == 1 && control.have_el2 && below_el3_nonsecure && control.hcr & (1 << 27) != 0;
            (el <= control.current_el && !el1_blocked).then_some(mode)
        });
        if let Some(mode) = destination {
            if returning_from_monitor && mode != ProcessorMode::Monitor {
                self.cpu.set_nonsecure(below_el3_nonsecure);
            }
            self.cpu.change_mode(mode);
        } else {
            // An illegal return retains the current mode and sets IL.
            saved.mode = self.cpu.cpsr.mode;
            saved.il = true;
            saved.ssbs = false;
        }
        // Armv8-A AArch32 removed Jazelle execution state (SPSR.J is RES0).
        saved.j = false;
        // Arm permits choosing zero for T and IT while IL is set.
        if saved.il {
            saved.t = false;
        }
        let sctlr = if saved.mode == ProcessorMode::Hyp as u8 {
            self.cpu.cp15.hsctlr
        } else {
            self.cpu.cp15.sctlr
        };
        let multi_instruction_it = saved.it_state & 7 != 0;
        if !saved.t
            || saved.it_state & 15 == 0
            || (sctlr.bits() & (1 << 7) != 0 && multi_instruction_it)
        {
            saved.it_state = 0;
        }
        self.cpu.cpsr = saved;
        self.exclusive_monitor.clear();
        self.mem.clear_exclusive();
        true
    }

    /// Align the return PC for the state restored from SPSR.
    pub(crate) fn exception_return_branch(&mut self, target: u32) -> ExecResult {
        self.cpu.attempts.notice(Notice::Return);
        if self.cpu.supports_event_register() {
            self.cpu.send_event(true);
        }
        if self.cpu.cpsr.j {
            self.cpu.regs[14] = target;
            return ExecResult::Branch(target);
        }
        ExecResult::Branch(target & if self.cpu.cpsr.t { !1 } else { !3 })
    }

    /// Check if condition is passed.
    pub(crate) fn condition_passed(&self, cond: Condition) -> bool {
        condition_passed(
            cond as u8,
            self.cpu.cpsr.n,
            self.cpu.cpsr.z,
            self.cpu.cpsr.c,
            self.cpu.cpsr.v,
        )
    }

    /// Get register value with PC+8 handling.
    #[inline]
    pub(crate) fn reg(&self, r: usize) -> u32 {
        self.cpu.reg(r)
    }

    pub(crate) fn a32_s_bit(insn: &DecodedInsn) -> bool {
        Self::is_a32_state(insn.state) && (insn.raw >> 22) & 1 == 1
    }

    pub(crate) fn exec_rsc(&mut self, insn: &DecodedInsn) -> ExecResult {
        let (d, n, operand2) = self.decode_dp_operands(insn);
        let rn = self.dp_rn(insn, n);
        let result = self.cpu.add_with_carry(!rn, operand2, self.cpu.cpsr.c);

        if insn.sets_flags && d != 15 {
            self.set_flags_arithmetic(result);
        }
        self.set_reg_with_s(d, result, insn.sets_flags)
    }

    pub(crate) fn exec_neg(&mut self, insn: &DecodedInsn) -> ExecResult {
        // NEG Rd, Rm is RSB Rd, Rm, #0
        let (d, m) = if insn.state.is_thumb() {
            let (r, _) = Self::thumb_reg_ops(insn, 2);
            (r[0], r[1])
        } else {
            (((insn.raw >> 12) & 0xF) as usize, (insn.raw & 0xF) as usize)
        };
        let result = self.cpu.add_with_carry(!self.reg(m), 0, true);

        if insn.sets_flags && d != 15 {
            self.set_flags_arithmetic(result);
        }
        self.set_reg(d, result)
    }

    pub(crate) fn exec_orn(&mut self, insn: &DecodedInsn) -> ExecResult {
        let (d, n, operand2) = self.decode_dp_operands(insn);
        let result = self.reg(n) | !operand2;

        if insn.sets_flags && d != 15 {
            self.set_flags_logical(result);
        }
        self.set_reg(d, result)
    }

    pub(crate) fn exec_cmn(&mut self, insn: &DecodedInsn) -> ExecResult {
        let (_, n, operand2) = self.decode_dp_operands(insn);
        let result = self.cpu.add_with_carry(self.reg(n), operand2, false);
        self.set_flags_arithmetic(result);
        ExecResult::Continue
    }

    // =========================================================================
    // Branch Operations
    // =========================================================================

    pub(crate) fn exec_b(&mut self, insn: &DecodedInsn) -> ExecResult {
        if let Some(target) = self.decode_branch_target(insn) {
            ExecResult::Branch(target)
        } else {
            ExecResult::Undefined
        }
    }

    /// SRS: store return state (LR and SPSR of the current mode) to the
    /// stack of the mode given in the instruction.
    pub(crate) fn exec_srs(&mut self, insn: &DecodedInsn) -> ExecResult {
        if self.cpu.is_user_or_system() {
            return ExecResult::Undefined;
        }
        let (p, u, w) = Self::return_transfer_indexing(insn);
        let mode_bits = (insn.raw & 0x1f) as u8;
        if mode_bits == ProcessorMode::Hyp as u8
            || ProcessorMode::from_bits(mode_bits).is_none()
            || (!self.cpu.is_secure()
                && (mode_bits == ProcessorMode::Monitor as u8
                    || (mode_bits == ProcessorMode::Fiq as u8
                        && self.cpu.cp15.nsacr & (1 << 19) != 0)))
        {
            return ExecResult::Undefined;
        }
        let sp = self.banked_sp(mode_bits);
        let low = match (p, u) {
            (false, true) => sp,                  // IA
            (true, true) => sp.wrapping_add(4),   // IB
            (false, false) => sp.wrapping_sub(4), // DA
            (true, false) => sp.wrapping_sub(8),  // DB
        };
        if low & 3 != 0 {
            return ExecResult::MemoryFault(MemoryError::Unaligned(low));
        }
        let lr = self.cpu.regs[14];
        let spsr = self.current_spsr_bits();
        if let Err(e) = self.mem.write_word(low, lr) {
            return ExecResult::MemoryFault(e);
        }
        if let Err(e) = self.mem.write_word(low.wrapping_add(4), spsr) {
            return ExecResult::MemoryFault(e);
        }
        if w {
            let nb = if u {
                sp.wrapping_add(8)
            } else {
                sp.wrapping_sub(8)
            };
            self.set_banked_sp(mode_bits, nb);
        }
        ExecResult::Continue
    }

    /// RFE: return from exception — load PC and CPSR from [Rn].
    pub(crate) fn exec_rfe(&mut self, insn: &DecodedInsn) -> ExecResult {
        let n = ((insn.raw >> 16) & 0xf) as usize;
        if self.cpu.cpsr.mode == ProcessorMode::User as u8 || n == 15 {
            return ExecResult::Undefined;
        }
        let (p, u, w) = Self::return_transfer_indexing(insn);
        let base = self.cpu.regs[n];
        let low = match (p, u) {
            (false, true) => base,
            (true, true) => base.wrapping_add(4),
            (false, false) => base.wrapping_sub(4),
            (true, false) => base.wrapping_sub(8),
        };
        if low & 3 != 0 {
            return ExecResult::MemoryFault(MemoryError::Unaligned(low));
        }
        let new_pc = match self.mem.read_word(low) {
            Ok(v) => v,
            Err(e) => return ExecResult::MemoryFault(e),
        };
        let new_cpsr = match self.mem.read_word(low.wrapping_add(4)) {
            Ok(v) => v,
            Err(e) => return ExecResult::MemoryFault(e),
        };
        if !self.exception_return_mode_admitted(new_cpsr) {
            return ExecResult::Undefined;
        }
        if w {
            let nb = if u {
                base.wrapping_add(8)
            } else {
                base.wrapping_sub(8)
            };
            self.cpu.regs[n] = nb;
        }
        self.write_cpsr_all(new_cpsr);
        self.exception_return_branch(new_pc)
    }

    /// The P, U and W bits of SRS and RFE.
    pub(crate) fn return_transfer_indexing(insn: &DecodedInsn) -> (bool, bool, bool) {
        let u = insn.raw & (1 << 23) != 0;
        let p = if insn.state.is_thumb() {
            // Thumb has only IA and DB.
            !u
        } else {
            insn.raw & (1 << 24) != 0
        };
        (p, u, insn.raw & (1 << 21) != 0)
    }

    /// SP of an arbitrary mode (live register if it is the current mode).
    pub(crate) fn banked_sp(&self, mode_bits: u8) -> u32 {
        if mode_bits == self.cpu.cpsr.mode {
            return self.cpu.regs[13];
        }
        match ProcessorMode::from_bits(mode_bits) {
            Some(ProcessorMode::User) | Some(ProcessorMode::System) => self.cpu.regs_usr[0],
            Some(ProcessorMode::Fiq) => self.cpu.regs_fiq[5],
            Some(ProcessorMode::Irq) => self.cpu.regs_irq[0],
            Some(ProcessorMode::Supervisor) => self.cpu.regs_svc[0],
            Some(ProcessorMode::Monitor) => self.cpu.regs_mon[0],
            Some(ProcessorMode::Abort) => self.cpu.regs_abt[0],
            Some(ProcessorMode::Undefined) => self.cpu.regs_und[0],
            Some(ProcessorMode::Hyp) => self.cpu.sp_hyp,
            _ => self.cpu.regs[13],
        }
    }

    pub(crate) fn vrint_rounding(&self, mnemonic: Mnemonic) -> Option<(RoundingMode, bool)> {
        match mnemonic {
            Mnemonic::VRINTA_F16 | Mnemonic::VRINTA_F32 | Mnemonic::VRINTA_F64 => {
                Some((RoundingMode::RoundTiesAway, false))
            }
            Mnemonic::VRINTN_F16 | Mnemonic::VRINTN_F32 | Mnemonic::VRINTN_F64 => {
                Some((RoundingMode::RoundNearest, false))
            }
            Mnemonic::VRINTP_F16 | Mnemonic::VRINTP_F32 | Mnemonic::VRINTP_F64 => {
                Some((RoundingMode::RoundPlusInf, false))
            }
            Mnemonic::VRINTM_F16 | Mnemonic::VRINTM_F32 | Mnemonic::VRINTM_F64 => {
                Some((RoundingMode::RoundMinusInf, false))
            }
            Mnemonic::VRINTZ_F16 | Mnemonic::VRINTZ_F32 | Mnemonic::VRINTZ_F64 => {
                Some((RoundingMode::RoundZero, false))
            }
            Mnemonic::VRINTR_F16 | Mnemonic::VRINTR_F32 | Mnemonic::VRINTR_F64 => {
                Some((self.cpu.vfp.fpscr.rmode(), false))
            }
            Mnemonic::VRINTX_F16 | Mnemonic::VRINTX_F32 | Mnemonic::VRINTX_F64 => {
                Some((self.cpu.vfp.fpscr.rmode(), true))
            }
            _ => None,
        }
    }

    // =========================================================================
    // Operand Decoding Helpers
    // =========================================================================

    /// Collect up to `max` GPR numbers from the decoded operand list, in order.
    pub(crate) fn thumb_reg_ops(insn: &DecodedInsn, max: usize) -> ([usize; 4], usize) {
        use rax_model_arm::decoder::Operand;
        let mut regs = [0usize; 4];
        let mut cnt = 0;
        for o in &insn.operands {
            if let Operand::Reg(r) = o {
                if cnt < max && cnt < 4 {
                    regs[cnt] = r.num as usize;
                    cnt += 1;
                }
            }
        }
        (regs, cnt)
    }

    /// (Rd, Rm) for two-register ops: from operands in Thumb, from raw in A32.
    pub(crate) fn dm_ops(&self, insn: &DecodedInsn) -> (usize, usize) {
        if insn.state.is_thumb() {
            let (r, _) = Self::thumb_reg_ops(insn, 2);
            (r[0], r[1])
        } else {
            (((insn.raw >> 12) & 0xF) as usize, (insn.raw & 0xF) as usize)
        }
    }

    /// Carry-out of a Thumb data-processing immediate (ThumbExpandImm_C). The
    /// rotated forms produce carry = result[31]; plain forms leave C unchanged.
    pub(crate) fn thumb_imm_carry(&self, insn: &DecodedInsn, value: u32) -> bool {
        if insn.state == rax_model_arm::ExecutionState::Thumb2 {
            let raw = insn.raw;
            let imm12 = (((raw >> 26) & 1) << 11) | (((raw >> 12) & 0x7) << 8) | (raw & 0xFF);
            if (imm12 >> 8) >= 4 {
                return (value >> 31) & 1 != 0;
            }
        }
        self.cpu.cpsr.c
    }
}
