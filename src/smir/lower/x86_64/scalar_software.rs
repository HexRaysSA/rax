//! Baseline x86-64 software lowering for scalar ISA extensions when absent on
//! the host CPU (`BMI1`, `BMI2`, `LZCNT`, `POPCNT`, `ADX`, `SSE4.2` CRC32C).
//!
//! Every sequence here uses strictly baseline x86-64 instructions, preserves
//! every non-destination guest GPR, handles arbitrary source/destination
//! register aliasing, and reproduces exact Intel SDM RFLAGS updates.

use super::{BitTestRegOp, X86_64Lowerer, X86Cond, X86Emitter};
use crate::smir::ir::flags::{FlagSet, FlagUpdate};
use crate::smir::ir::ops::{X86AdxKind, X86AluEncoding, X86BlsKind, X86CountKind};
use crate::smir::ir::types::{DispSize, OpWidth};
use crate::smir::lower::LowerError;
use crate::smir::lower::regalloc::PhysReg;

/// Scalar x86-64 host ISA extensions available for direct native emission.
///
/// Standalone `X86_64Lowerer::new()` defaults to [`Self::all()`] so unit tests
/// asserting canonical BMI/ADX/POPCNT/LZCNT/CRC32 encodings are unaffected.
/// Production `X86_64Vcpu` JIT compilation configures [`Self::detect_host()`],
/// automatically falling back to baseline x86-64 software sequences for any
/// extension absent on the running CPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X86HostScalarCaps {
    pub bmi1: bool,
    pub bmi2: bool,
    pub lzcnt: bool,
    pub popcnt: bool,
    pub adx: bool,
    pub sse42: bool,
    pub rdrand: bool,
    pub rdseed: bool,
}

impl X86HostScalarCaps {
    /// All scalar extensions enabled (standalone default).
    pub const fn all() -> Self {
        Self {
            bmi1: true,
            bmi2: true,
            lzcnt: true,
            popcnt: true,
            adx: true,
            sse42: true,
            rdrand: true,
            rdseed: true,
        }
    }

    /// Strictly baseline x86-64 (forces software lowering for all extensions).
    pub const fn baseline() -> Self {
        Self {
            bmi1: false,
            bmi2: false,
            lzcnt: false,
            popcnt: false,
            adx: false,
            sse42: false,
            rdrand: false,
            rdseed: false,
        }
    }

    /// Detect available scalar extensions on the current host CPU.
    pub fn detect_host() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            Self {
                bmi1: std::is_x86_feature_detected!("bmi1"),
                bmi2: std::is_x86_feature_detected!("bmi2"),
                lzcnt: std::is_x86_feature_detected!("lzcnt"),
                popcnt: std::is_x86_feature_detected!("popcnt"),
                adx: std::is_x86_feature_detected!("adx"),
                sse42: std::is_x86_feature_detected!("sse4.2"),
                rdrand: std::is_x86_feature_detected!("rdrand"),
                rdseed: std::is_x86_feature_detected!("rdseed"),
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Self::baseline()
        }
    }
}

impl X86_64Lowerer {
    /// Configure available host scalar extensions for native vs. baseline
    /// software lowering.
    pub fn set_host_scalar_caps(&mut self, caps: X86HostScalarCaps) {
        self.host_scalar_caps = caps;
    }

    /// Query the configured host scalar extension capabilities.
    pub fn host_scalar_caps(&self) -> X86HostScalarCaps {
        self.host_scalar_caps
    }

    /// Emit `mov dst, [rsp + disp]` at `W16`, `W32`, or `W64` (preserving
    /// upper 48 bits for `W16`, zero-extending for `W32`, full 64-bit for `W64`)
    /// without modifying RFLAGS.
    fn emit_load_reg_from_rsp(&mut self, dst: PhysReg, disp: i32, width: OpWidth) {
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_rm_disp(dst, PhysReg::Rsp, disp, DispSize::Auto, width);
    }

    /// Merge masked `new_flags` in `rdx` (only bits inside `mask` matter) into
    /// the saved incoming `old_flags` at `[rsp + flags_off]`. Clobbers `rdx`,
    /// `rbx`, and host RFLAGS.
    fn emit_merge_flags_into_rsp(&mut self, flags_off: i32, mask: i64) {
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_and_ri(PhysReg::Rdx, mask, OpWidth::W64);
        emitter.emit_alu_mi_disp(
            4,
            PhysReg::Rsp,
            flags_off,
            DispSize::Auto,
            !mask,
            OpWidth::W64,
        );
        emitter.emit_alu_mem_disp(
            0x08,
            PhysReg::Rdx,
            PhysReg::Rsp,
            flags_off,
            DispSize::Auto,
            OpWidth::W64,
            X86AluEncoding::RmReg,
        );
    }

    /// Baseline x86-64 software lowering for BMI1 `BLSR`, `BLSMSK`, `BLSI`.
    pub(crate) fn emit_sw_x86_bls(
        &mut self,
        dst: PhysReg,
        src: PhysReg,
        width: OpWidth,
        kind: X86BlsKind,
        defined_rflags_mask: Option<i64>,
    ) {
        // Stack after prolog:
        // [rsp+0]=rbx, [rsp+8]=rdx, [rsp+16]=rcx, [rsp+24]=rax,
        // [rsp+32]=src (reused for result), [rsp+40]=old_flags
        self.code.emit_u8(0x9C); // pushfq
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_push(src);
            e.emit_push(PhysReg::Rax);
            e.emit_push(PhysReg::Rcx);
            e.emit_push(PhysReg::Rdx);
            e.emit_push(PhysReg::Rbx);
            e.emit_mov_rm_disp(PhysReg::Rcx, PhysReg::Rsp, 32, DispSize::Auto, width);
            e.emit_mov_rr(PhysReg::Rax, PhysReg::Rcx, width);
            match kind {
                X86BlsKind::Blsr => {
                    // CF = (src == 0), dst = src & (src - 1)
                    e.emit_alu_ri(5, PhysReg::Rax, 1, width); // sub rax/eax, 1
                    e.emit_setcc(X86Cond::B, PhysReg::Rbx); // bl = CF
                    e.emit_movzx(PhysReg::Rbx, PhysReg::Rbx, OpWidth::W8, OpWidth::W64);
                    e.emit_alu_rr(0x20, PhysReg::Rax, PhysReg::Rcx, width); // and rax, rcx
                }
                X86BlsKind::Blsmsk => {
                    // CF = (src == 0), dst = src ^ (src - 1)
                    e.emit_alu_ri(5, PhysReg::Rax, 1, width); // sub rax/eax, 1
                    e.emit_setcc(X86Cond::B, PhysReg::Rbx);
                    e.emit_movzx(PhysReg::Rbx, PhysReg::Rbx, OpWidth::W8, OpWidth::W64);
                    e.emit_alu_rr(0x30, PhysReg::Rax, PhysReg::Rcx, width); // xor rax, rcx
                }
                X86BlsKind::Blsi => {
                    // CF = (src != 0), dst = src & (-src)
                    e.emit_neg(PhysReg::Rax, width);
                    e.emit_setcc(X86Cond::B, PhysReg::Rbx);
                    e.emit_movzx(PhysReg::Rbx, PhysReg::Rbx, OpWidth::W8, OpWidth::W64);
                    e.emit_alu_rr(0x20, PhysReg::Rax, PhysReg::Rcx, width); // and rax, rcx
                }
            }
            // Capture SF (bit 7) and ZF (bit 6) from the logical op; OF=0, CF=rbx.
            e.code.emit_u8(0x9C); // pushfq
            e.emit_pop(PhysReg::Rdx);
            e.emit_and_ri(PhysReg::Rdx, 0xC0, OpWidth::W64); // keep SF|ZF only
            e.emit_alu_rr(0x08, PhysReg::Rdx, PhysReg::Rbx, OpWidth::W64); // or rdx, rbx (CF)
            e.emit_mov_mr(PhysReg::Rsp, 32, PhysReg::Rax, OpWidth::W64);
        }
        if let Some(mask) = defined_rflags_mask {
            self.emit_merge_flags_into_rsp(40, mask);
        }
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_pop(PhysReg::Rbx);
            e.emit_pop(PhysReg::Rdx);
            e.emit_pop(PhysReg::Rcx);
            e.emit_pop(PhysReg::Rax);
        }
        self.emit_load_reg_from_rsp(dst, 0, width);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 8);
        }
        self.code.emit_u8(0x9D); // popfq
    }

    /// Baseline x86-64 software lowering for BMI1 `BEXTR dst, src, ctrl`.
    pub(crate) fn emit_sw_bextr(
        &mut self,
        dst: PhysReg,
        src: PhysReg,
        ctrl: PhysReg,
        width: OpWidth,
        defined_rflags_mask: Option<i64>,
    ) -> Result<(), LowerError> {
        let bits = match width {
            OpWidth::W32 => 32i64,
            OpWidth::W64 => 64i64,
            _ => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("sw Bextr width {width:?}"),
                });
            }
        };
        // Stack: [0]=rbx, [8]=rdx, [16]=rcx, [24]=rax, [32]=ctrl, [40]=src/res, [48]=old_flags
        self.code.emit_u8(0x9C);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_push(src);
            e.emit_push(ctrl);
            e.emit_push(PhysReg::Rax);
            e.emit_push(PhysReg::Rcx);
            e.emit_push(PhysReg::Rdx);
            e.emit_push(PhysReg::Rbx);
            e.emit_mov_rm_disp(PhysReg::Rax, PhysReg::Rsp, 40, DispSize::Auto, width);
            e.emit_mov_rm_disp(PhysReg::Rcx, PhysReg::Rsp, 32, DispSize::Auto, OpWidth::W64);
            // edx = len = (ctrl >> 8) & 0xFF; ecx = start = ctrl & 0xFF
            e.emit_mov_rr(PhysReg::Rdx, PhysReg::Rcx, OpWidth::W32);
            e.emit_shr_ri(PhysReg::Rdx, 8, OpWidth::W32);
            e.emit_and_ri(PhysReg::Rdx, 0xFF, OpWidth::W32);
            e.emit_and_ri(PhysReg::Rcx, 0xFF, OpWidth::W32);
            e.emit_test_rr(PhysReg::Rdx, PhysReg::Rdx, OpWidth::W32);
        }
        let zero_len = self.emit_jcc_placeholder(X86Cond::E);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_cmp_ri(PhysReg::Rcx, bits, OpWidth::W32);
        }
        let start_oob = self.emit_jcc_placeholder(X86Cond::Ae);
        // rax >>= start (start < bits guaranteed)
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_shr_cl(PhysReg::Rax, width);
            // ebx = remaining = bits - start
            e.emit_mov_ri(PhysReg::Rbx, bits, OpWidth::W32);
            e.emit_alu_rr(0x28, PhysReg::Rbx, PhysReg::Rcx, OpWidth::W32); // sub ebx, ecx
            e.emit_cmp_rr(PhysReg::Rdx, PhysReg::Rbx, OpWidth::W32); // cmp len, remaining
        }
        let keep_all = self.emit_jcc_placeholder(X86Cond::Ae);
        // len < remaining <= bits -> mask = (1 << len) - 1
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rr(PhysReg::Rcx, PhysReg::Rdx, OpWidth::W32);
            e.emit_mov_ri(PhysReg::Rbx, 1, width);
            e.emit_shl_cl(PhysReg::Rbx, width);
            e.emit_alu_ri(5, PhysReg::Rbx, 1, width); // sub rbx, 1
            e.emit_alu_rr(0x20, PhysReg::Rax, PhysReg::Rbx, width); // and rax, rbx
        }
        let done_jmp = self.code.position();
        self.code.emit_u8(0xE9);
        self.code.emit_u32(0);

        self.patch_rel32_to_current(zero_len)?;
        self.patch_rel32_to_current(start_oob)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_alu_rr(0x30, PhysReg::Rax, PhysReg::Rax, OpWidth::W32); // xor eax, eax
        }

        self.patch_rel32_to_current(keep_all)?;
        self.patch_rel32_to_current(done_jmp + 1)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            // Defined flags: ZF = (res == 0), CF = 0, OF = 0.
            e.emit_test_rr(PhysReg::Rax, PhysReg::Rax, width);
            e.code.emit_u8(0x9C);
            e.emit_pop(PhysReg::Rdx);
            e.emit_and_ri(PhysReg::Rdx, 0x40, OpWidth::W64); // ZF only; CF=OF=0
            e.emit_mov_mr(PhysReg::Rsp, 40, PhysReg::Rax, OpWidth::W64);
        }
        if let Some(mask) = defined_rflags_mask {
            self.emit_merge_flags_into_rsp(48, mask);
        }
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_pop(PhysReg::Rbx);
            e.emit_pop(PhysReg::Rdx);
            e.emit_pop(PhysReg::Rcx);
            e.emit_pop(PhysReg::Rax);
        }
        self.emit_load_reg_from_rsp(dst, 8, width);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
        }
        self.code.emit_u8(0x9D);
        Ok(())
    }

    /// Baseline x86-64 software lowering for BMI2 `BZHI dst, src, index`.
    pub(crate) fn emit_sw_bzhi(
        &mut self,
        dst: PhysReg,
        src: PhysReg,
        index: PhysReg,
        width: OpWidth,
        defined_rflags_mask: Option<i64>,
    ) -> Result<(), LowerError> {
        let bits = match width {
            OpWidth::W32 => 32i64,
            OpWidth::W64 => 64i64,
            _ => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("sw Bzhi width {width:?}"),
                });
            }
        };
        // Stack: [0]=rbx, [8]=rdx, [16]=rcx, [24]=rax, [32]=index, [40]=src/res, [48]=old_flags
        self.code.emit_u8(0x9C);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_push(src);
            e.emit_push(index);
            e.emit_push(PhysReg::Rax);
            e.emit_push(PhysReg::Rcx);
            e.emit_push(PhysReg::Rdx);
            e.emit_push(PhysReg::Rbx);
            e.emit_mov_rm_disp(PhysReg::Rax, PhysReg::Rsp, 40, DispSize::Auto, width);
            e.emit_mov_rm_disp(PhysReg::Rcx, PhysReg::Rsp, 32, DispSize::Auto, OpWidth::W64);
            e.emit_and_ri(PhysReg::Rcx, 0xFF, OpWidth::W32);
            e.emit_cmp_ri(PhysReg::Rcx, bits, OpWidth::W32);
        }
        let clamp_ge = self.emit_jcc_placeholder(X86Cond::Ae);
        // index < bits: CF = 0, rax &= (1 << index) - 1
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_ri(PhysReg::Rbx, 1, width);
            e.emit_shl_cl(PhysReg::Rbx, width);
            e.emit_alu_ri(5, PhysReg::Rbx, 1, width);
            e.emit_alu_rr(0x20, PhysReg::Rax, PhysReg::Rbx, width);
            e.emit_alu_rr(0x30, PhysReg::Rbx, PhysReg::Rbx, OpWidth::W32); // cf = 0
        }
        let done_jmp = self.code.position();
        self.code.emit_u8(0xE9);
        self.code.emit_u32(0);

        self.patch_rel32_to_current(clamp_ge)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_ri(PhysReg::Rbx, 1, OpWidth::W32); // cf = 1
        }
        self.patch_rel32_to_current(done_jmp + 1)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            // Defined flags: SF, ZF from result; OF = 0; CF = rbx.
            e.emit_test_rr(PhysReg::Rax, PhysReg::Rax, width);
            e.code.emit_u8(0x9C);
            e.emit_pop(PhysReg::Rdx);
            e.emit_and_ri(PhysReg::Rdx, 0xC0, OpWidth::W64);
            e.emit_alu_rr(0x08, PhysReg::Rdx, PhysReg::Rbx, OpWidth::W64);
            e.emit_mov_mr(PhysReg::Rsp, 40, PhysReg::Rax, OpWidth::W64);
        }
        if let Some(mask) = defined_rflags_mask {
            self.emit_merge_flags_into_rsp(48, mask);
        }
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_pop(PhysReg::Rbx);
            e.emit_pop(PhysReg::Rdx);
            e.emit_pop(PhysReg::Rcx);
            e.emit_pop(PhysReg::Rax);
        }
        self.emit_load_reg_from_rsp(dst, 8, width);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
        }
        self.code.emit_u8(0x9D);
        Ok(())
    }

    /// Baseline x86-64 software lowering for `TZCNT`, `LZCNT`, and `POPCNT`
    /// (`W16`/`W32`/`W64`, exact Intel SDM flags including partial `W16` write).
    pub(crate) fn emit_sw_x86_count(
        &mut self,
        dst: PhysReg,
        src: PhysReg,
        width: OpWidth,
        kind: X86CountKind,
        flags: FlagUpdate,
    ) -> Result<(), LowerError> {
        let bits = match width {
            OpWidth::W16 => 16i64,
            OpWidth::W32 => 32i64,
            OpWidth::W64 => 64i64,
            _ => {
                return Err(LowerError::InvalidOperand {
                    op: format!("sw {kind:?}"),
                    operand: format!("unsupported width {width:?}"),
                });
            }
        };
        let requested = flags.as_set();
        // Stack: [0]=rbx, [8]=rdx, [16]=rcx, [24]=rax, [32]=src/res, [40]=old_flags
        self.code.emit_u8(0x9C);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_push(src);
            e.emit_push(PhysReg::Rax);
            e.emit_push(PhysReg::Rcx);
            e.emit_push(PhysReg::Rdx);
            e.emit_push(PhysReg::Rbx);
            match width {
                OpWidth::W16 => {
                    e.emit_mov_rm_disp(
                        PhysReg::Rcx,
                        PhysReg::Rsp,
                        32,
                        DispSize::Auto,
                        OpWidth::W16,
                    );
                    e.emit_movzx(PhysReg::Rcx, PhysReg::Rcx, OpWidth::W16, OpWidth::W64);
                }
                OpWidth::W32 => {
                    e.emit_mov_rm_disp(
                        PhysReg::Rcx,
                        PhysReg::Rsp,
                        32,
                        DispSize::Auto,
                        OpWidth::W32,
                    );
                }
                OpWidth::W64 => {
                    e.emit_mov_rm_disp(
                        PhysReg::Rcx,
                        PhysReg::Rsp,
                        32,
                        DispSize::Auto,
                        OpWidth::W64,
                    );
                }
                _ => unreachable!(),
            }
            e.emit_test_rr(PhysReg::Rcx, PhysReg::Rcx, OpWidth::W64);
        }
        match kind {
            X86CountKind::Tzcnt | X86CountKind::Lzcnt => {
                let nonzero = self.emit_jcc_placeholder(X86Cond::Ne);
                // src == 0: res = bits, CF = 1, ZF = 0
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_mov_ri(PhysReg::Rax, bits, OpWidth::W64);
                    e.emit_mov_ri(PhysReg::Rdx, 1, OpWidth::W64); // CF=1, ZF=0
                }
                let done_jmp = self.code.position();
                self.code.emit_u8(0xE9);
                self.code.emit_u32(0);

                self.patch_rel32_to_current(nonzero)?;
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    if kind == X86CountKind::Tzcnt {
                        e.emit_bsf(PhysReg::Rax, PhysReg::Rcx, OpWidth::W64);
                    } else {
                        e.emit_bsr(PhysReg::Rax, PhysReg::Rcx, OpWidth::W64);
                        e.emit_neg(PhysReg::Rax, OpWidth::W64);
                        e.emit_alu_ri(0, PhysReg::Rax, bits - 1, OpWidth::W64);
                    }
                    // CF = 0, ZF = (res == 0)
                    e.emit_test_rr(PhysReg::Rax, PhysReg::Rax, OpWidth::W64);
                    e.code.emit_u8(0x9C);
                    e.emit_pop(PhysReg::Rdx);
                    e.emit_and_ri(PhysReg::Rdx, 0x40, OpWidth::W64);
                }
                self.patch_rel32_to_current(done_jmp + 1)?;
            }
            X86CountKind::Popcnt => {
                let nonzero = self.emit_jcc_placeholder(X86Cond::Ne);
                // src == 0: res = 0, ZF = 1, CF=OF=SF=AF=PF=0
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_alu_rr(0x30, PhysReg::Rax, PhysReg::Rax, OpWidth::W32);
                    e.emit_mov_ri(PhysReg::Rdx, 0x40, OpWidth::W64); // ZF=1
                }
                let done_jmp = self.code.position();
                self.code.emit_u8(0xE9);
                self.code.emit_u32(0);

                self.patch_rel32_to_current(nonzero)?;
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_alu_rr(0x30, PhysReg::Rax, PhysReg::Rax, OpWidth::W32);
                }
                let loop_head = self.code.position();
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_lea(PhysReg::Rbx, PhysReg::Rcx, -1);
                    e.emit_inc(PhysReg::Rax, OpWidth::W32);
                    e.emit_alu_rr(0x20, PhysReg::Rcx, PhysReg::Rbx, OpWidth::W64);
                }
                let rel = loop_head as i64 - (self.code.position() as i64 + 6);
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_jcc_rel32(X86Cond::Ne, rel as i32);
                    // src != 0 => ZF=0, CF=OF=SF=AF=PF=0
                    e.emit_alu_rr(0x30, PhysReg::Rdx, PhysReg::Rdx, OpWidth::W32);
                }
                self.patch_rel32_to_current(done_jmp + 1)?;
            }
        }
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_mr(PhysReg::Rsp, 32, PhysReg::Rax, OpWidth::W64);
        }
        if !requested.is_empty() {
            let mask = Self::x86_status_rflags_mask(requested);
            self.emit_merge_flags_into_rsp(40, mask);
        }
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_pop(PhysReg::Rbx);
            e.emit_pop(PhysReg::Rdx);
            e.emit_pop(PhysReg::Rcx);
            e.emit_pop(PhysReg::Rax);
        }
        self.emit_load_reg_from_rsp(dst, 0, width);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 8);
        }
        self.code.emit_u8(0x9D);
        Ok(())
    }

    /// Baseline x86-64 software lowering for ADX `ADCX` and `ADOX` (`W32`/`W64`).
    pub(crate) fn emit_sw_x86_adx(
        &mut self,
        dst: PhysReg,
        src1: PhysReg,
        src2: PhysReg,
        width: OpWidth,
        kind: X86AdxKind,
        update_flag: bool,
    ) {
        let (carry_bit, out_mask): (u8, i64) = match kind {
            X86AdxKind::Adcx => (0, 1),
            X86AdxKind::Adox => (11, 1 << 11),
        };
        // Stack: [0]=rbx, [8]=rdx, [16]=rcx, [24]=rax, [32]=src2, [40]=src1/res, [48]=old_flags
        self.code.emit_u8(0x9C);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_push(src1);
            e.emit_push(src2);
            e.emit_push(PhysReg::Rax);
            e.emit_push(PhysReg::Rcx);
            e.emit_push(PhysReg::Rdx);
            e.emit_push(PhysReg::Rbx);
            e.emit_mov_rm_disp(PhysReg::Rax, PhysReg::Rsp, 40, DispSize::Auto, width);
            e.emit_mov_rm_disp(PhysReg::Rcx, PhysReg::Rsp, 32, DispSize::Auto, width);
            e.emit_mov_rm_disp(PhysReg::Rdx, PhysReg::Rsp, 48, DispSize::Auto, OpWidth::W64);
            // Load incoming CF (bit 0) or OF (bit 11) into host CF.
            e.emit_bit_test_ri(BitTestRegOp::Test, PhysReg::Rdx, carry_bit, OpWidth::W64);
            e.emit_alu_rr(0x10, PhysReg::Rax, PhysReg::Rcx, width); // adc rax/eax, rcx/ecx
            e.emit_setcc(X86Cond::B, PhysReg::Rdx);
            e.emit_movzx(PhysReg::Rdx, PhysReg::Rdx, OpWidth::W8, OpWidth::W64);
            if carry_bit != 0 {
                e.emit_shl_ri(PhysReg::Rdx, carry_bit, OpWidth::W64);
            }
            e.emit_mov_mr(PhysReg::Rsp, 40, PhysReg::Rax, OpWidth::W64);
        }
        if update_flag {
            self.emit_merge_flags_into_rsp(48, out_mask);
        }
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_pop(PhysReg::Rbx);
            e.emit_pop(PhysReg::Rdx);
            e.emit_pop(PhysReg::Rcx);
            e.emit_pop(PhysReg::Rax);
        }
        self.emit_load_reg_from_rsp(dst, 8, width);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
        }
        self.code.emit_u8(0x9D);
    }

    /// Baseline x86-64 software lowering for BMI2 `PDEP` and `PEXT` (`W32`/`W64`).
    pub(crate) fn emit_sw_pdep_pext(
        &mut self,
        dst: PhysReg,
        src: PhysReg,
        mask: PhysReg,
        width: OpWidth,
        is_pext: bool,
    ) -> Result<(), LowerError> {
        if !matches!(width, OpWidth::W32 | OpWidth::W64) {
            return Err(LowerError::UnsupportedOp {
                op: format!("sw Pdep/Pext width {width:?}"),
            });
        }
        // Stack: [0]=rdi, [8]=rbx, [16]=rdx, [24]=rcx, [32]=rax, [40]=mask, [48]=src/res, [56]=flags
        self.code.emit_u8(0x9C);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_push(src);
            e.emit_push(mask);
            e.emit_push(PhysReg::Rax);
            e.emit_push(PhysReg::Rcx);
            e.emit_push(PhysReg::Rdx);
            e.emit_push(PhysReg::Rbx);
            e.emit_push(PhysReg::Rdi);
            e.emit_mov_rm_disp(PhysReg::Rcx, PhysReg::Rsp, 48, DispSize::Auto, width);
            e.emit_mov_rm_disp(PhysReg::Rdx, PhysReg::Rsp, 40, DispSize::Auto, width);
            e.emit_alu_rr(0x30, PhysReg::Rax, PhysReg::Rax, OpWidth::W32); // result = 0
            if is_pext {
                e.emit_mov_ri(PhysReg::Rdi, 1, OpWidth::W64); // out_bit = 1
            }
        }
        let loop_head = self.code.position();
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_test_rr(PhysReg::Rdx, PhysReg::Rdx, OpWidth::W64);
        }
        let done = self.emit_jcc_placeholder(X86Cond::E);
        {
            let mut e = X86Emitter::new(&mut self.code);
            // rbx = lowest set bit of mask = rdx & -rdx
            e.emit_mov_rr(PhysReg::Rbx, PhysReg::Rdx, OpWidth::W64);
            e.emit_neg(PhysReg::Rbx, OpWidth::W64);
            e.emit_alu_rr(0x20, PhysReg::Rbx, PhysReg::Rdx, OpWidth::W64);
            if is_pext {
                e.emit_test_rr(PhysReg::Rcx, PhysReg::Rbx, OpWidth::W64);
            } else {
                e.emit_test_ri(PhysReg::Rcx, 1, OpWidth::W32);
            }
        }
        let skip = self.emit_jcc_placeholder(X86Cond::E);
        {
            let mut e = X86Emitter::new(&mut self.code);
            if is_pext {
                e.emit_alu_rr(0x08, PhysReg::Rax, PhysReg::Rdi, OpWidth::W64);
            } else {
                e.emit_alu_rr(0x08, PhysReg::Rax, PhysReg::Rbx, OpWidth::W64);
            }
        }
        self.patch_rel32_to_current(skip)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            if is_pext {
                e.emit_shl_ri(PhysReg::Rdi, 1, OpWidth::W64);
            } else {
                e.emit_shr_ri(PhysReg::Rcx, 1, OpWidth::W64);
            }
            e.emit_alu_rr(0x30, PhysReg::Rdx, PhysReg::Rbx, OpWidth::W64); // clear lowest bit
        }
        let back_rel = loop_head as i64 - (self.code.position() as i64 + 5);
        self.code.emit_u8(0xE9);
        self.code.emit_u32(back_rel as i32 as u32);

        self.patch_rel32_to_current(done)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_mr(PhysReg::Rsp, 48, PhysReg::Rax, OpWidth::W64);
            e.emit_pop(PhysReg::Rdi);
            e.emit_pop(PhysReg::Rbx);
            e.emit_pop(PhysReg::Rdx);
            e.emit_pop(PhysReg::Rcx);
            e.emit_pop(PhysReg::Rax);
        }
        self.emit_load_reg_from_rsp(dst, 8, width);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
        }
        self.code.emit_u8(0x9D);
        Ok(())
    }

    /// Baseline x86-64 software lowering for SSE4.2 `CRC32` (Castagnoli
    /// polynomial `0x82F6_3B78`, `W8`/`W16`/`W32`/`W64`, preserves RFLAGS).
    pub(crate) fn emit_sw_crc32c(
        &mut self,
        dst: PhysReg,
        data: PhysReg,
        data_width: OpWidth,
    ) -> Result<(), LowerError> {
        self.emit_sw_crc32c_inner(dst, Some(data), 0, data_width)
    }

    /// Baseline x86-64 software lowering for SSE4.2 `CRC32 dst, [rsp + disp]`.
    pub(crate) fn emit_sw_crc32c_from_rsp(
        &mut self,
        dst: PhysReg,
        data_rsp_disp: i32,
        data_width: OpWidth,
    ) -> Result<(), LowerError> {
        self.emit_sw_crc32c_inner(dst, None, data_rsp_disp, data_width)
    }

    fn emit_sw_crc32c_inner(
        &mut self,
        dst: PhysReg,
        data: Option<PhysReg>,
        data_rsp_disp: i32,
        data_width: OpWidth,
    ) -> Result<(), LowerError> {
        let rounds = match data_width {
            OpWidth::W8 => 8i64,
            OpWidth::W16 => 16i64,
            OpWidth::W32 => 32i64,
            OpWidth::W64 => 32i64, // two 32-bit halves
            _ => {
                return Err(LowerError::InvalidOperand {
                    op: "sw Crc32C".to_string(),
                    operand: format!("unsupported data width {data_width:?}"),
                });
            }
        };
        // Stack: [0]=rdx, [8]=rcx, [16]=rax, [24]=data, [32]=crc/res, [40]=flags
        // Total pushed before reads: 48 bytes -> caller's [rsp + data_rsp_disp] is at 48 + data_rsp_disp.
        let data_slot_disp = if data.is_some() {
            24
        } else {
            48 + data_rsp_disp
        };
        self.code.emit_u8(0x9C);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_push(dst);
            e.emit_push(data.unwrap_or(PhysReg::Rax));
            e.emit_push(PhysReg::Rax);
            e.emit_push(PhysReg::Rcx);
            e.emit_push(PhysReg::Rdx);
            e.emit_mov_rm_disp(PhysReg::Rax, PhysReg::Rsp, 32, DispSize::Auto, OpWidth::W32);
            match data_width {
                OpWidth::W8 => {
                    e.emit_mov_rm_disp(
                        PhysReg::Rdx,
                        PhysReg::Rsp,
                        data_slot_disp,
                        DispSize::Auto,
                        OpWidth::W8,
                    );
                    e.emit_movzx(PhysReg::Rdx, PhysReg::Rdx, OpWidth::W8, OpWidth::W32);
                }
                OpWidth::W16 => {
                    e.emit_mov_rm_disp(
                        PhysReg::Rdx,
                        PhysReg::Rsp,
                        data_slot_disp,
                        DispSize::Auto,
                        OpWidth::W16,
                    );
                    e.emit_movzx(PhysReg::Rdx, PhysReg::Rdx, OpWidth::W16, OpWidth::W32);
                }
                OpWidth::W32 => {
                    e.emit_mov_rm_disp(
                        PhysReg::Rdx,
                        PhysReg::Rsp,
                        data_slot_disp,
                        DispSize::Auto,
                        OpWidth::W32,
                    );
                }
                OpWidth::W64 => {
                    e.emit_mov_rm_disp(
                        PhysReg::Rdx,
                        PhysReg::Rsp,
                        data_slot_disp,
                        DispSize::Auto,
                        OpWidth::W64,
                    );
                }
                _ => unreachable!(),
            }
            e.emit_alu_rr(0x30, PhysReg::Rax, PhysReg::Rdx, OpWidth::W32);
            e.emit_mov_ri(PhysReg::Rcx, rounds, OpWidth::W32);
        }
        let emit_crc_loop = |this: &mut Self| -> Result<(), LowerError> {
            let head = this.code.position();
            {
                let mut e = X86Emitter::new(&mut this.code);
                e.emit_shr_ri(PhysReg::Rax, 1, OpWidth::W32);
            }
            let no_xor = this.emit_jcc_placeholder(X86Cond::Ae); // jnc
            {
                let mut e = X86Emitter::new(&mut this.code);
                e.emit_alu_ri(
                    6,
                    PhysReg::Rax,
                    i64::from(0x82F6_3B78u32 as i32),
                    OpWidth::W32,
                );
            }
            this.patch_rel32_to_current(no_xor)?;
            {
                let mut e = X86Emitter::new(&mut this.code);
                e.emit_dec(PhysReg::Rcx, OpWidth::W32);
            }
            let rel = head as i64 - (this.code.position() as i64 + 6);
            let mut e = X86Emitter::new(&mut this.code);
            e.emit_jcc_rel32(X86Cond::Ne, rel as i32);
            Ok(())
        };
        emit_crc_loop(self)?;
        if data_width == OpWidth::W64 {
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_shr_ri(PhysReg::Rdx, 32, OpWidth::W64);
                e.emit_alu_rr(0x30, PhysReg::Rax, PhysReg::Rdx, OpWidth::W32);
                e.emit_mov_ri(PhysReg::Rcx, 32, OpWidth::W32);
            }
            emit_crc_loop(self)?;
        }
        {
            let mut e = X86Emitter::new(&mut self.code);
            // Zero-extended 32-bit result into 64-bit slot (x86 CRC32 always
            // produces a zero-extended 32-bit result even for W64).
            e.emit_mov_mr(PhysReg::Rsp, 32, PhysReg::Rax, OpWidth::W64);
            e.emit_pop(PhysReg::Rdx);
            e.emit_pop(PhysReg::Rcx);
            e.emit_pop(PhysReg::Rax);
        }
        self.emit_load_reg_from_rsp(dst, 8, OpWidth::W64);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
        }
        self.code.emit_u8(0x9D);
        Ok(())
    }

    /// Baseline x86-64 software lowering for BMI2 `MULX dst_hi, dst_lo, src2`
    /// (implicit `RDX`, preserves RFLAGS, upper half wins if `dst_lo == dst_hi`).
    pub(crate) fn emit_sw_mulx(
        &mut self,
        dst_lo: PhysReg,
        dst_hi: PhysReg,
        src2: PhysReg,
        width: OpWidth,
    ) {
        // Stack: [0]=rcx, [8]=rdx, [16]=rax, [24]=lo_out, [32]=hi_out, [40]=flags
        self.code.emit_u8(0x9C);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_push(PhysReg::Rdx); // implicit src1 -> reused for hi_out
            e.emit_push(src2); // src2 -> reused for lo_out
            e.emit_push(PhysReg::Rax);
            e.emit_push(PhysReg::Rdx);
            e.emit_push(PhysReg::Rcx);
            e.emit_mov_rm_disp(PhysReg::Rax, PhysReg::Rsp, 32, DispSize::Auto, width);
            e.emit_mov_rm_disp(PhysReg::Rcx, PhysReg::Rsp, 24, DispSize::Auto, width);
            e.emit_mul(PhysReg::Rcx, width); // rdx:rax = rax * rcx
            e.emit_mov_mr(PhysReg::Rsp, 24, PhysReg::Rax, OpWidth::W64); // lo
            e.emit_mov_mr(PhysReg::Rsp, 32, PhysReg::Rdx, OpWidth::W64); // hi
            e.emit_pop(PhysReg::Rcx);
            e.emit_pop(PhysReg::Rdx);
            e.emit_pop(PhysReg::Rax);
        }
        // Commit lo first, then hi so dst_lo == dst_hi retains the upper half.
        self.emit_load_reg_from_rsp(dst_lo, 0, width);
        self.emit_load_reg_from_rsp(dst_hi, 8, width);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
        }
        self.code.emit_u8(0x9D);
    }
}

#[cfg(all(test, feature = "smir-jit", target_arch = "x86_64", unix))]
mod tests {
    use super::*;
    use crate::smir::ir::ops::{OpKind, SmirOp, X86OpHint};
    use crate::smir::ir::types::{ArchReg, BlockId, FunctionId, OpId, SrcOperand, VReg, X86Reg};
    use crate::smir::ir::{SmirBlock, SmirFunction, Terminator};
    use crate::smir::lower::SmirLowerer;
    use crate::smir::lower::runtime::{ExecMem, GuestRegs};

    fn r(reg: X86Reg) -> VReg {
        VReg::Arch(ArchReg::X86(reg))
    }

    fn run_with_caps(
        op: SmirOp,
        caps: X86HostScalarCaps,
        initial: GuestRegs,
    ) -> (GuestRegs, Vec<u8>) {
        let mut block = SmirBlock::new(BlockId(0), 0x1000);
        block.ops.push(op);
        block.set_terminator(Terminator::Return { values: vec![] });
        let mut func = SmirFunction::new(FunctionId(0), BlockId(0), 0x1000);
        func.add_block(block);

        let mut lowerer = X86_64Lowerer::new();
        lowerer.set_host_scalar_caps(caps);
        let lowered = lowerer.lower_function(&func).unwrap();
        let bytes = lowerer.finalize().unwrap();
        let exec = ExecMem::new(&bytes).unwrap();
        let mut regs = initial;
        exec.run(lowered.entry_offset, &mut regs);
        regs.host_mxcsr = 0;
        (regs, bytes)
    }

    fn seed_regs(rflags: u64) -> GuestRegs {
        let mut regs = GuestRegs::default();
        regs.rflags = rflags;
        for i in 0..16usize {
            regs.gpr[i] = 0x1234_5678_9ABC_DEF0u64.wrapping_add((i as u64) * 0x0101_0101_0001_0001);
        }
        regs
    }

    #[test]
    fn sw_bmi1_bls_and_bextr_match_hardware_on_all_widths_and_aliases() {
        if !std::is_x86_feature_detected!("bmi1") {
            return;
        }
        let bls_flags = FlagUpdate::Specific(
            FlagSet::CF
                .union(FlagSet::ZF)
                .union(FlagSet::SF)
                .union(FlagSet::OF),
        );
        for width in [OpWidth::W32, OpWidth::W64] {
            for kind in [X86BlsKind::Blsr, X86BlsKind::Blsmsk, X86BlsKind::Blsi] {
                for src_val in [0u64, 1, 0x8000_0000, u64::MAX, 0x00F0_0000_0000_0008] {
                    for (dst, src) in [(X86Reg::Rax, X86Reg::Rax), (X86Reg::R9, X86Reg::Rcx)] {
                        for rflags in [0x0002u64, 0x08D7] {
                            let mut init = seed_regs(rflags);
                            init.gpr[src.gpr_index().unwrap() as usize] = src_val;
                            let op = SmirOp::new(
                                OpId(0),
                                0x1000,
                                OpKind::X86Bls {
                                    dst: r(dst),
                                    src: r(src),
                                    width,
                                    kind,
                                    flags: bls_flags,
                                },
                            );
                            let (hw, _) = run_with_caps(op.clone(), X86HostScalarCaps::all(), init);
                            let (sw, bytes) =
                                run_with_caps(op, X86HostScalarCaps::baseline(), init);
                            assert!(!bytes.contains(&0xC4), "software BLS emitted VEX");
                            assert_eq!(sw, hw, "BLS {kind:?} {width:?} src={src_val:#x}");
                        }
                    }
                }
            }
        }

        let bextr_flags = FlagUpdate::Specific(FlagSet::CF.union(FlagSet::ZF).union(FlagSet::OF));
        for width in [OpWidth::W32, OpWidth::W64] {
            for ctrl in [0x0000u64, 0x0804, 0x2010, 0x4000, 0x0840, 0xFF03] {
                let mut init = seed_regs(0x08D7);
                init.gpr[0] = 0xDEAD_BEEF_CAFE_BABE;
                init.gpr[1] = ctrl;
                let op = SmirOp::new(
                    OpId(0),
                    0x1000,
                    OpKind::Bextr {
                        dst: r(X86Reg::R8),
                        src: r(X86Reg::Rax),
                        control: r(X86Reg::Rcx),
                        width,
                        flags: bextr_flags,
                    },
                );
                let (hw, _) = run_with_caps(op.clone(), X86HostScalarCaps::all(), init);
                let (sw, bytes) = run_with_caps(op, X86HostScalarCaps::baseline(), init);
                assert!(!bytes.contains(&0xC4), "software BEXTR emitted VEX");
                assert_eq!(sw, hw, "BEXTR {width:?} ctrl={ctrl:#x}");
            }
        }
    }

    #[test]
    fn sw_bmi2_bzhi_pdep_pext_mulx_match_hardware() {
        if !std::is_x86_feature_detected!("bmi2") {
            return;
        }
        let bzhi_flags = FlagUpdate::Specific(
            FlagSet::CF
                .union(FlagSet::ZF)
                .union(FlagSet::SF)
                .union(FlagSet::OF),
        );
        for width in [OpWidth::W32, OpWidth::W64] {
            for idx in [0u64, 1, 15, 31, 32, 63, 64, 255] {
                let mut init = seed_regs(0x08D7);
                init.gpr[0] = 0x8123_4567_89AB_CDEF;
                init.gpr[1] = idx;
                let op = SmirOp::new(
                    OpId(0),
                    0x1000,
                    OpKind::Bzhi {
                        dst: r(X86Reg::R10),
                        src: r(X86Reg::Rax),
                        index: r(X86Reg::Rcx),
                        width,
                        flags: bzhi_flags,
                    },
                );
                let (hw, _) = run_with_caps(op.clone(), X86HostScalarCaps::all(), init);
                let (sw, bytes) = run_with_caps(op, X86HostScalarCaps::baseline(), init);
                assert!(!bytes.contains(&0xC4));
                assert_eq!(sw, hw, "BZHI {width:?} idx={idx}");
            }

            for mask in [0u64, 1, 0x0F0F_0F0F, 0xAAAA_5555_1234_5678, u64::MAX] {
                let mut init = seed_regs(0x08D7);
                init.gpr[0] = 0xFEDC_BA98_7654_3210;
                init.gpr[2] = mask;
                for is_pext in [false, true] {
                    let kind = if is_pext {
                        OpKind::Pext {
                            dst: r(X86Reg::R11),
                            src: r(X86Reg::Rax),
                            mask: r(X86Reg::Rdx),
                            width,
                        }
                    } else {
                        OpKind::Pdep {
                            dst: r(X86Reg::R11),
                            src: r(X86Reg::Rax),
                            mask: r(X86Reg::Rdx),
                            width,
                        }
                    };
                    let op = SmirOp::new(OpId(0), 0x1000, kind);
                    let (hw, _) = run_with_caps(op.clone(), X86HostScalarCaps::all(), init);
                    let (sw, bytes) = run_with_caps(op, X86HostScalarCaps::baseline(), init);
                    assert!(!bytes.contains(&0xC4));
                    assert_eq!(
                        sw, hw,
                        "PDEP/PEXT is_pext={is_pext} {width:?} mask={mask:#x}"
                    );
                }
            }

            for (dlo, dhi) in [
                (X86Reg::R8, X86Reg::R9),
                (X86Reg::R8, X86Reg::R8),
                (X86Reg::Rdx, X86Reg::Rax),
            ] {
                let mut init = seed_regs(0x08D7);
                init.gpr[2] = 0xFFFF_FFFF_1234_5678;
                init.gpr[1] = 0x9ABC_DEF0_FEDC_BA98;
                let mut op = SmirOp::new(
                    OpId(0),
                    0x1000,
                    OpKind::MulU {
                        dst_lo: r(dlo),
                        dst_hi: Some(r(dhi)),
                        src1: r(X86Reg::Rdx),
                        src2: SrcOperand::Reg(r(X86Reg::Rcx)),
                        width,
                        flags: FlagUpdate::None,
                    },
                );
                op.x86_hint = Some(X86OpHint::Mulx);
                let (hw, _) = run_with_caps(op.clone(), X86HostScalarCaps::all(), init);
                let (sw, bytes) = run_with_caps(op, X86HostScalarCaps::baseline(), init);
                assert!(!bytes.contains(&0xC4));
                assert_eq!(sw, hw, "MULX {width:?} {dlo:?},{dhi:?}");
            }
        }
    }

    #[test]
    fn sw_count_adx_and_crc32c_match_hardware() {
        if std::is_x86_feature_detected!("bmi1")
            && std::is_x86_feature_detected!("lzcnt")
            && std::is_x86_feature_detected!("popcnt")
        {
            for width in [OpWidth::W16, OpWidth::W32, OpWidth::W64] {
                for (kind, flags) in [
                    (
                        X86CountKind::Tzcnt,
                        FlagUpdate::Specific(FlagSet::CF.union(FlagSet::ZF)),
                    ),
                    (
                        X86CountKind::Lzcnt,
                        FlagUpdate::Specific(FlagSet::CF.union(FlagSet::ZF)),
                    ),
                    (X86CountKind::Popcnt, FlagUpdate::All),
                ] {
                    for val in [
                        0u64,
                        1,
                        0x8000,
                        0x8000_0000,
                        1u64 << 63,
                        0xA5A5_5A5A_1234_5678,
                    ] {
                        let mut init = seed_regs(0x08D7);
                        init.gpr[1] = val;
                        let op = SmirOp::new(
                            OpId(0),
                            0x1000,
                            OpKind::X86Count {
                                dst: r(X86Reg::Rax),
                                src: r(X86Reg::Rcx),
                                width,
                                kind,
                                flags,
                            },
                        );
                        let (hw, _) = run_with_caps(op.clone(), X86HostScalarCaps::all(), init);
                        let (sw, _) = run_with_caps(op, X86HostScalarCaps::baseline(), init);
                        assert_eq!(sw, hw, "{kind:?} {width:?} val={val:#x}");
                    }
                }
            }
        }

        if std::is_x86_feature_detected!("adx") {
            for width in [OpWidth::W32, OpWidth::W64] {
                for (kind, out_flag) in [
                    (X86AdxKind::Adcx, FlagSet::CF),
                    (X86AdxKind::Adox, FlagSet::OF),
                ] {
                    for rflags in [0x0002u64, 0x0003, 0x0802, 0x08D7] {
                        for (a, b) in [
                            (0u64, 0u64),
                            (u64::MAX, 0),
                            (0xFFFF_FFFF, 1),
                            (0x8000_0000_0000_0000, 0x8000_0000_0000_0000),
                        ] {
                            let mut init = seed_regs(rflags);
                            init.gpr[0] = a;
                            init.gpr[1] = b;
                            let op = SmirOp::new(
                                OpId(0),
                                0x1000,
                                OpKind::X86Adx {
                                    dst: r(X86Reg::Rax),
                                    src1: r(X86Reg::Rax),
                                    src2: r(X86Reg::Rcx),
                                    width,
                                    kind,
                                    flags: FlagUpdate::Specific(out_flag),
                                },
                            );
                            let (hw, _) = run_with_caps(op.clone(), X86HostScalarCaps::all(), init);
                            let (sw, _) = run_with_caps(op, X86HostScalarCaps::baseline(), init);
                            assert_eq!(
                                sw, hw,
                                "{kind:?} {width:?} rflags={rflags:#x} a={a:#x} b={b:#x}"
                            );
                        }
                    }
                }
            }
        }

        if std::is_x86_feature_detected!("sse4.2") {
            for data_width in [OpWidth::W8, OpWidth::W16, OpWidth::W32, OpWidth::W64] {
                let mut init = seed_regs(0x08D7);
                init.gpr[0] = 0xFFFF_FFFF_1234_5678;
                init.gpr[1] = 0xDEADBEEF_CAFEBABE;
                let op = SmirOp::new(
                    OpId(0),
                    0x1000,
                    OpKind::Crc32C {
                        dst: r(X86Reg::Rax),
                        crc: r(X86Reg::Rax),
                        data: r(X86Reg::Rcx),
                        data_width,
                    },
                );
                let (hw, _) = run_with_caps(op.clone(), X86HostScalarCaps::all(), init);
                let (sw, _) = run_with_caps(op, X86HostScalarCaps::baseline(), init);
                assert_eq!(sw, hw, "CRC32C {data_width:?}");
            }
        }
    }
}
