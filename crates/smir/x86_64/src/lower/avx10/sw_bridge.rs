//! Host-adaptive software lowering bridge for core AVX-512 / AVX10 / VNNI
//! register-only operations when the running x86-64 CPU lacks the required
//! EVEX/AVX-512/AVX10 hardware silicon.
//!
//! Standalone [`X86_64Lowerer::new()`] defaults to [`X86HostVectorCaps::all()`]
//! with `avx10_sw_bridge_enabled = false`, keeping canonical EVEX byte emission
//! intact for encoding tests. Production `X86_64Vcpu` JIT compilation configures
//! [`X86HostVectorCaps::detect_host()`] and enables the bridge, invoking a pure,
//! non-faulting C-ABI leaf evaluator backed by [`SmirInterpreter::execute_op`]
//! with zero heap allocation and zero `GuestRegs` layout changes.

use crate::regalloc::PhysReg;
use crate::{
    LowerError, X86_GUEST_K_OFFSET, X86_GUEST_MXCSR_OFFSET, X86_GUEST_VECTOR_SCRATCH_OFFSET,
    X86_GUEST_ZMM_OFFSET, X86_STATE_PTR_AT_RBP,
};
use rax_smir::ir::memory::FlatMemory;
use rax_smir::ir::ops::{OpKind, SmirOp, X86OpHint};
use rax_smir::ir::types::{OpId, OpWidth, VecElementType, VecWidth};
use rax_smir_interpreter::context::{ArchRegState, SmirContext};
use rax_smir_interpreter::interpret::SmirInterpreter;

use super::sw_bridge_codec::{Avx10SwDesc, TAG_VSHUFFLE_BIT_QM, TAG_X86_SCALAR_FP_TO_INT_SAT};
use crate::lower::{X86_64Lowerer, X86Emitter};

/// CF, PF, AF, ZF, SF and OF in RFLAGS.
pub(in crate::lower) const X86_STATUS_FLAGS: u32 = 0x8D5;

/// Guest state other than vector registers, opmasks and MXCSR that needs
/// attention after a helper has changed it.
#[derive(Clone, Copy, Debug, Default)]
pub(in crate::lower) struct HelperResults {
    pub(in crate::lower) rbp: bool,
    /// The helper leaves the status flags in the vector transfer slot, in
    /// RFLAGS format.
    pub(in crate::lower) flags: bool,
}

/// Host x86-64 AVX-512 / AVX10 vector silicon capabilities used to choose
/// between native EVEX emission and the canonical software bridge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X86HostVectorCaps {
    pub avx512f: bool,
    pub avx512bw: bool,
    pub avx512dq: bool,
    pub avx512vl: bool,
    pub avx512cd: bool,
    pub avx512vnni: bool,
    pub avx512ifma: bool,
    pub avx512vbmi: bool,
    pub avx512vbmi2: bool,
    pub avx512bitalg: bool,
    pub avx512vpopcntdq: bool,
    pub avx512bf16: bool,
    pub avx512fp16: bool,
    pub avx10_2: bool,
    pub avx_vnni_int8: bool,
    pub avx_vnni_int16: bool,
}

impl X86HostVectorCaps {
    /// All extensions enabled (standalone lowerer default for byte-exact tests).
    pub const fn all() -> Self {
        Self {
            avx512f: true,
            avx512bw: true,
            avx512dq: true,
            avx512vl: true,
            avx512cd: true,
            avx512vnni: true,
            avx512ifma: true,
            avx512vbmi: true,
            avx512vbmi2: true,
            avx512bitalg: true,
            avx512vpopcntdq: true,
            avx512bf16: true,
            avx512fp16: true,
            avx10_2: true,
            avx_vnni_int8: true,
            avx_vnni_int16: true,
        }
    }

    /// No AVX-512 / AVX10 extensions (forces software bridge for all covered ops).
    pub const fn baseline() -> Self {
        Self {
            avx512f: false,
            avx512bw: false,
            avx512dq: false,
            avx512vl: false,
            avx512cd: false,
            avx512vnni: false,
            avx512ifma: false,
            avx512vbmi: false,
            avx512vbmi2: false,
            avx512bitalg: false,
            avx512vpopcntdq: false,
            avx512bf16: false,
            avx512fp16: false,
            avx10_2: false,
            avx_vnni_int8: false,
            avx_vnni_int16: false,
        }
    }

    /// Detect host AVX-512 / AVX10 capabilities via CPUID + OSXSAVE.
    pub fn detect_host() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            let (avx10_2, avx_vnni_int8, avx_vnni_int16) = detect_extended_avx_caps();
            Self {
                avx512f: crate::host_feature_detected!("avx512f"),
                avx512bw: crate::host_feature_detected!("avx512bw"),
                avx512dq: crate::host_feature_detected!("avx512dq"),
                avx512vl: crate::host_feature_detected!("avx512vl"),
                avx512cd: crate::host_feature_detected!("avx512cd"),
                avx512vnni: crate::host_feature_detected!("avx512vnni"),
                avx512ifma: crate::host_feature_detected!("avx512ifma"),
                avx512vbmi: crate::host_feature_detected!("avx512vbmi"),
                avx512vbmi2: crate::host_feature_detected!("avx512vbmi2"),
                avx512bitalg: crate::host_feature_detected!("avx512bitalg"),
                avx512vpopcntdq: crate::host_feature_detected!("avx512vpopcntdq"),
                avx512bf16: crate::host_feature_detected!("avx512bf16"),
                avx512fp16: crate::host_feature_detected!("avx512fp16"),
                avx10_2,
                avx_vnni_int8,
                avx_vnni_int16,
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Self::baseline()
        }
    }

    /// Whether the host CPU can natively execute `op` using hardware EVEX/VEX
    /// silicon (requiring the full AVX-512F+BW bridge for EVEX ops).
    pub fn supports_native_avx10_op(self, op: &OpKind, hint: Option<X86OpHint>) -> bool {
        let base_evex = self.avx512f && self.avx512bw;
        let vl = |w: VecWidth| w == VecWidth::V512 || self.avx512vl;
        match op {
            OpKind::VDotProduct { width, .. } => base_evex && vl(*width) && self.avx512vnni,
            OpKind::VDotProductExt {
                width, src_elem, ..
            } => {
                if matches!(hint, Some(X86OpHint::VexOp { .. })) {
                    match src_elem {
                        VecElementType::I8 => self.avx_vnni_int8,
                        VecElementType::I16 => self.avx_vnni_int16,
                        _ => false,
                    }
                } else {
                    base_evex && vl(*width) && self.avx10_2
                }
            }
            OpKind::VMultiplyAdd52 { width, .. } => base_evex && vl(*width) && self.avx512ifma,
            OpKind::VPopcnt { elem, width, .. } => {
                base_evex
                    && vl(*width)
                    && match elem {
                        VecElementType::I8 | VecElementType::I16 => self.avx512bitalg,
                        VecElementType::I32 | VecElementType::I64 => self.avx512vpopcntdq,
                        _ => false,
                    }
            }
            OpKind::VConflict { width, .. } | OpKind::VLeadingZeros { width, .. } => {
                base_evex && vl(*width) && self.avx512cd
            }
            // VEX.256 VPERMPS and VPERMD: AVX2, checked with the exact instruction.
            OpKind::VPermute {
                elem: VecElementType::I32 | VecElementType::F32,
                width: VecWidth::V256,
                src2: None,
                overwrite_table: false,
                ..
            } => true,
            OpKind::VPermute { elem, width, .. }
            | OpKind::X86PermuteBytesWords { elem, width, .. } => {
                base_evex
                    && vl(*width)
                    && match elem {
                        VecElementType::I8 => self.avx512vbmi,
                        VecElementType::I16 => self.avx512bw,
                        _ => false,
                    }
            }
            OpKind::VShuffleBitQM { width, .. } => base_evex && vl(*width) && self.avx512bitalg,
            OpKind::VCompress { elem, width, .. } | OpKind::VExpand { elem, width, .. } => {
                base_evex
                    && vl(*width)
                    && match elem {
                        VecElementType::I8 | VecElementType::I16 => self.avx512vbmi2,
                        VecElementType::I32 | VecElementType::I64 => true,
                        _ => false,
                    }
            }
            OpKind::X86NarrowInt { width, .. } => base_evex && vl(*width),
            OpKind::VDotProductBF16 { width, .. } | OpKind::VCvtFP32ToBF16 { width, .. } => {
                base_evex && vl(*width) && self.avx512bf16
            }
            OpKind::VCvtBF16ToFP32 { width, .. } => base_evex && vl(*width) && self.avx512bf16,
            OpKind::VFP16Arith { width, .. } => base_evex && vl(*width) && self.avx512fp16,
            OpKind::X86ScalarFpToIntSat { .. } => base_evex && self.avx10_2,
            OpKind::VCvtFpToIntSat { width, .. } => base_evex && vl(*width) && self.avx10_2,
            OpKind::VMinMax { width, scalar, .. } => {
                base_evex && (*scalar || vl(*width)) && self.avx10_2
            }
            OpKind::X86PackedShiftVariable { width, .. } => base_evex && vl(*width),
            OpKind::X86PackedRotate { width, .. } => base_evex && vl(*width),
            OpKind::X86TernaryLogic { width, .. } => base_evex && vl(*width),
            OpKind::X86PackedFunnelShift { width, .. } => {
                base_evex && vl(*width) && self.avx512vbmi2
            }
            OpKind::X86MultiShiftQB { width, .. } => base_evex && vl(*width) && self.avx512vbmi,
            OpKind::VMpsadbw { width, .. } => base_evex && vl(*width) && self.avx10_2,
            _ => true,
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn detect_extended_avx_caps() -> (bool, bool, bool) {
    if crate::host::has_forced_level() {
        return (false, false, false);
    }
    // SAFETY: CPUID is architecturally present on x86-64; leaf/subleaf bounds
    // and OSXSAVE (`CPUID.01H:ECX[27]`) are checked before `_xgetbv`.
    unsafe {
        let max_leaf = std::arch::x86_64::__cpuid(0).eax;
        let leaf1_ecx = std::arch::x86_64::__cpuid(1).ecx;
        if max_leaf < 7 || (leaf1_ecx & (1 << 27)) == 0 {
            return (false, false, false);
        }
        let max_sub7 = std::arch::x86_64::__cpuid_count(7, 0).eax;
        if max_sub7 < 1 {
            return (false, false, false);
        }
        let sub1 = std::arch::x86_64::__cpuid_count(7, 1);
        let xcr0 = std::arch::x86_64::_xgetbv(0);
        let has_avx_os = (xcr0 & 0x6) == 0x6;
        let has_avx512_os = (xcr0 & 0xE6) == 0xE6;
        let avx_vnni_int8 = has_avx_os && (sub1.edx & (1 << 4)) != 0;
        let avx_vnni_int16 = has_avx_os && (sub1.edx & (1 << 10)) != 0;
        let avx10_2 = if crate::host::can_probe_avx512()
            && max_leaf >= 0x24
            && has_avx512_os
            && (sub1.edx & (1 << 19)) != 0
        {
            let ebx24 = std::arch::x86_64::__cpuid_count(0x24, 0).ebx;
            ((ebx24 & 0xFF) as u8) >= 2
        } else {
            false
        };
        (avx10_2, avx_vnni_int8, avx_vnni_int16)
    }
}

/// Read 512-bit ZMM register `idx` from `GuestRegs` byte base `state`.
///
/// # Safety
/// `state` must point to a valid `GuestRegs` struct alive for this call and `idx < 32`.
unsafe fn load_zmm(state: *const u8, idx: u8) -> [u64; 16] {
    let mut out = [0u64; 16];
    let offset = (X86_GUEST_ZMM_OFFSET + i32::from(idx) * 64) as usize;
    // SAFETY: `X86_GUEST_ZMM_OFFSET + idx * 64` is 8-byte aligned within `GuestRegs.zmm`.
    let src = unsafe { state.add(offset) as *const u64 };
    for (i, slot) in out.iter_mut().take(8).enumerate() {
        *slot = unsafe { src.add(i).read_unaligned() };
    }
    out
}

/// Store 512-bit ZMM register `idx` into `GuestRegs` byte base `state`.
///
/// # Safety
/// `state` must point to a valid, exclusively owned `GuestRegs` struct and `idx < 32`.
unsafe fn store_zmm(state: *mut u8, idx: u8, val: &[u64; 16]) {
    let offset = (X86_GUEST_ZMM_OFFSET + i32::from(idx) * 64) as usize;
    // SAFETY: `X86_GUEST_ZMM_OFFSET + idx * 64` is within `GuestRegs.zmm`.
    let dst = unsafe { state.add(offset) as *mut u64 };
    for (i, &word) in val.iter().take(8).enumerate() {
        unsafe { dst.add(i).write_unaligned(word) };
    }
}

/// Pure leaf C-ABI evaluator for register-only AVX-512 / AVX10 / VNNI ops.
/// Marshals only the touched architectural registers (`zmm`, `k`, `mxcsr`,
/// and GPR for `X86ScalarFpToIntSat`) between `GuestRegs` and a stack-allocated
/// [`SmirContext`], then runs [`SmirInterpreter::execute_op`].
#[cfg(target_arch = "x86_64")]
extern "sysv64" fn rax_jit_avx10_sw_eval(state: *mut u8, desc_lo: u64, desc_hi: u64) {
    rax_jit_avx10_sw_eval_impl(state, desc_lo, desc_hi);
}

#[cfg(not(target_arch = "x86_64"))]
extern "C" fn rax_jit_avx10_sw_eval(state: *mut u8, desc_lo: u64, desc_hi: u64) {
    rax_jit_avx10_sw_eval_impl(state, desc_lo, desc_hi);
}

fn rax_jit_avx10_sw_eval_impl(state: *mut u8, desc_lo: u64, desc_hi: u64) {
    if state.is_null() {
        return;
    }
    let Some(kind) = Avx10SwDesc::decode(desc_lo, desc_hi) else {
        return;
    };
    let tag = (desc_lo & 0xFF) as u8;
    let dst_idx = ((desc_lo >> 8) & 0xFF) as u8;
    let src1_idx = ((desc_lo >> 16) & 0xFF) as u8;
    let src2_idx = ((desc_lo >> 24) & 0xFF) as u8;
    let src3_idx = ((desc_lo >> 32) & 0xFF) as u8;
    let mask_idx = ((desc_lo >> 40) & 0xFF) as u8;

    let mut ctx = SmirContext::new_x86_64();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        // SAFETY: `state` points to the live `GuestRegs` frame owned by the JIT trampoline.
        unsafe {
            x86.mxcsr = (state.add(X86_GUEST_MXCSR_OFFSET as usize) as *const u32).read_unaligned();
            if mask_idx < 8 {
                let k_off = (X86_GUEST_K_OFFSET + i32::from(mask_idx) * 8) as usize;
                x86.k[usize::from(mask_idx)] = (state.add(k_off) as *const u64).read_unaligned();
            }
            if tag == TAG_X86_SCALAR_FP_TO_INT_SAT {
                if dst_idx < 32 {
                    x86.gpr[usize::from(dst_idx)] =
                        (state.add(usize::from(dst_idx) * 8) as *const u64).read_unaligned();
                }
            } else if tag == TAG_VSHUFFLE_BIT_QM {
                if dst_idx < 8 {
                    let k_off = (X86_GUEST_K_OFFSET + i32::from(dst_idx) * 8) as usize;
                    x86.k[usize::from(dst_idx)] = (state.add(k_off) as *const u64).read_unaligned();
                }
            } else if dst_idx < 32 {
                x86.xmm[usize::from(dst_idx)] = load_zmm(state, dst_idx);
            }
            for idx in [src1_idx, src2_idx, src3_idx] {
                if idx < 32 {
                    x86.xmm[usize::from(idx)] = load_zmm(state, idx);
                }
            }
        }
    }

    let op = SmirOp::new(OpId(0), 0, kind);
    let mut mem = FlatMemory::new(0);
    let _ = SmirInterpreter::new().execute_op(&mut ctx, &mut mem, &op);

    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        // SAFETY: `state` points to the live `GuestRegs` frame owned by the JIT trampoline.
        unsafe {
            (state.add(X86_GUEST_MXCSR_OFFSET as usize) as *mut u32).write_unaligned(x86.mxcsr);
            if tag == TAG_X86_SCALAR_FP_TO_INT_SAT {
                if dst_idx < 32 {
                    (state.add(usize::from(dst_idx) * 8) as *mut u64)
                        .write_unaligned(x86.gpr[usize::from(dst_idx)]);
                }
            } else if tag == TAG_VSHUFFLE_BIT_QM {
                if dst_idx < 8 {
                    let k_off = (X86_GUEST_K_OFFSET + i32::from(dst_idx) * 8) as usize;
                    (state.add(k_off) as *mut u64).write_unaligned(x86.k[usize::from(dst_idx)]);
                }
            } else if dst_idx < 32 {
                store_zmm(state, dst_idx, &x86.xmm[usize::from(dst_idx)]);
            }
        }
    }
}

/// Whether `op` can be lowered through the AVX-512 / AVX10 software bridge.
pub(crate) fn x86_avx10_sw_bridge_eligible(op: &SmirOp) -> bool {
    Avx10SwDesc::encode(op).is_some()
}

/// Whether `op` will use the software bridge on the currently running host CPU
/// (eligible AND host lacks the op's native AVX-512/AVX10 hardware silicon).
pub(crate) fn x86_avx10_sw_bridge_active_on_host(op: &SmirOp) -> bool {
    x86_avx10_sw_bridge_eligible(op)
        && !X86HostVectorCaps::detect_host().supports_native_avx10_op(&op.kind, op.x86_hint)
}

impl X86_64Lowerer {
    /// Configure host vector capabilities used to decide native EVEX emission
    /// versus software-bridge lowering.
    pub fn set_host_vector_caps(&mut self, caps: X86HostVectorCaps) {
        self.host_vector_caps = caps;
    }

    /// Enable software-bridge lowering for AVX-512 / AVX10 / VNNI ops absent
    /// from [`Self::host_vector_caps`].
    pub fn set_avx10_sw_bridge(&mut self, on: bool) {
        self.avx10_sw_bridge_enabled = on;
    }

    /// Whether `op` will be lowered through the software AVX-512/AVX10 bridge
    /// under this lowerer's active configuration.
    pub(crate) fn will_lower_avx10_sw_bridge(&self, op: &SmirOp) -> bool {
        self.avx10_sw_bridge_enabled
            && x86_avx10_sw_bridge_eligible(op)
            && !self
                .host_vector_caps
                .supports_native_avx10_op(&op.kind, op.x86_hint)
    }

    /// Lower one software-bridge AVX-512/AVX10/VNNI operation via
    /// [`rax_jit_avx10_sw_eval`], preserving all GPRs, `RFLAGS`, `MMX`, active
    /// vector registers, `MXCSR`, and 16-byte System V stack alignment.
    pub(crate) fn try_lower_avx10_sw_bridge(&mut self, op: &SmirOp) -> Result<bool, LowerError> {
        if !self.avx10_sw_bridge_enabled
            || self
                .host_vector_caps
                .supports_native_avx10_op(&op.kind, op.x86_hint)
        {
            return Ok(false);
        }
        let Some(desc) = Avx10SwDesc::encode(op) else {
            return Ok(false);
        };
        self.emit_vector_helper_call(
            rax_jit_avx10_sw_eval as *const () as usize as u64,
            &[desc.lo, desc.hi],
            HelperResults {
                rbp: desc.dst_gpr == Some(5),
                flags: false,
            },
        );
        Ok(true)
    }

    /// Call `function(state, arguments..)` with the complete guest register
    /// state in `GuestRegs`, and reload it afterwards.
    pub(in crate::lower) fn emit_vector_helper_call(
        &mut self,
        function: u64,
        arguments: &[u64],
        results: HelperResults,
    ) {
        self.code.emit_u8(0x50); // push guest RAX
        self.emit_load_state_ptr_rax();
        self.code.emit_u8(0x9C); // pushfq (16-byte aligned!)
        self.emit_spill_legacy_gprs_to_state_from_rax(8);
        if self.preserve_mmx_helpers {
            self.emit_helper_mmx_state(PhysReg::Rax, true);
        }
        if self.native_vector_state_active {
            self.emit_helper_vector_state(PhysReg::Rax, true);
        }
        self.code.emit_u8(0xFC); // CLD for Rust SysV ABI

        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rr(PhysReg::Rdi, PhysReg::Rax, OpWidth::W64);
            for (register, &argument) in [PhysReg::Rsi, PhysReg::Rdx].into_iter().zip(arguments) {
                emitter.emit_mov_ri_imm64(register, argument as i64);
            }
            emitter.emit_mov_ri_imm64(PhysReg::Rax, function as i64);
        }
        self.emit_sysv_leaf_call_rax();

        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rm(
                PhysReg::Rcx,
                PhysReg::Rbp,
                X86_STATE_PTR_AT_RBP,
                OpWidth::W64,
            );
        }
        if self.native_vector_state_active {
            self.emit_helper_vector_state(PhysReg::Rcx, false);
        }
        if self.preserve_mmx_helpers {
            self.emit_helper_mmx_state(PhysReg::Rcx, false);
        }
        if results.rbp {
            self.emit_sync_saved_rbp_from_state(PhysReg::Rcx);
        }
        if results.flags {
            // Replace CF, PF, AF, ZF, SF and OF in the saved RFLAGS.
            self.code.emit_bytes(&[0x8B, 0x81]); // mov eax, [rcx + slot]
            self.code.emit_i32(X86_GUEST_VECTOR_SCRATCH_OFFSET);
            self.code.emit_bytes(&[0x48, 0x81, 0x24, 0x24]); // and qword [rsp], imm32
            self.code.emit_i32(!(X86_STATUS_FLAGS as i32));
            self.code.emit_bytes(&[0x48, 0x09, 0x04, 0x24]); // or [rsp], rax
        }
        self.emit_reload_all(PhysReg::Rcx);
        self.code.emit_u8(0x9D); // popfq
        self.emit_flag_preserving_stack_pop8();
    }
}
