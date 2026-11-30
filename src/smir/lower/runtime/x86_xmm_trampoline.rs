//! Baseline SSE2 XMM0-XMM15 wrapper for the native x86 entry trampoline.
//!
//! The inner trampoline remains authoritative for GPRs, RFLAGS, MXCSR, MMX,
//! and host-state sanitization. In vector mode four it deliberately skips
//! AVX-512 ZMM/K instructions; this wrapper imports and exports only the
//! architectural low 128 bits addressable by baseline SSE-family instructions
//! using SSE2 `movdqu` (zero VEX/EVEX/AVX instructions). Upper YMM/ZMM lanes
//! and all opmask registers remain untouched in `GuestRegs`.

use super::GuestRegs;

macro_rules! x86_enter_native_xmm16_wrapper {
    ($global:literal, $type_directive:literal, $label:literal, $call:literal) => {
        core::arch::global_asm!(
            ".text",
            ".p2align 4",
            $global,
            $type_directive,
            $label,
            "push rbx", // preserve callee-saved host RBX and align the inner call
            "mov rbx, rsi",
            "movdqu xmm0,  [rbx+RAX_XMM_ZMM_OFFSET]",
            "movdqu xmm1,  [rbx+RAX_XMM_ZMM_OFFSET+64]",
            "movdqu xmm2,  [rbx+RAX_XMM_ZMM_OFFSET+128]",
            "movdqu xmm3,  [rbx+RAX_XMM_ZMM_OFFSET+192]",
            "movdqu xmm4,  [rbx+RAX_XMM_ZMM_OFFSET+256]",
            "movdqu xmm5,  [rbx+RAX_XMM_ZMM_OFFSET+320]",
            "movdqu xmm6,  [rbx+RAX_XMM_ZMM_OFFSET+384]",
            "movdqu xmm7,  [rbx+RAX_XMM_ZMM_OFFSET+448]",
            "movdqu xmm8,  [rbx+RAX_XMM_ZMM_OFFSET+512]",
            "movdqu xmm9,  [rbx+RAX_XMM_ZMM_OFFSET+576]",
            "movdqu xmm10, [rbx+RAX_XMM_ZMM_OFFSET+640]",
            "movdqu xmm11, [rbx+RAX_XMM_ZMM_OFFSET+704]",
            "movdqu xmm12, [rbx+RAX_XMM_ZMM_OFFSET+768]",
            "movdqu xmm13, [rbx+RAX_XMM_ZMM_OFFSET+832]",
            "movdqu xmm14, [rbx+RAX_XMM_ZMM_OFFSET+896]",
            "movdqu xmm15, [rbx+RAX_XMM_ZMM_OFFSET+960]",
            $call,
            "movdqu [rbx+RAX_XMM_ZMM_OFFSET],     xmm0",
            "movdqu [rbx+RAX_XMM_ZMM_OFFSET+64],  xmm1",
            "movdqu [rbx+RAX_XMM_ZMM_OFFSET+128], xmm2",
            "movdqu [rbx+RAX_XMM_ZMM_OFFSET+192], xmm3",
            "movdqu [rbx+RAX_XMM_ZMM_OFFSET+256], xmm4",
            "movdqu [rbx+RAX_XMM_ZMM_OFFSET+320], xmm5",
            "movdqu [rbx+RAX_XMM_ZMM_OFFSET+384], xmm6",
            "movdqu [rbx+RAX_XMM_ZMM_OFFSET+448], xmm7",
            "movdqu [rbx+RAX_XMM_ZMM_OFFSET+512], xmm8",
            "movdqu [rbx+RAX_XMM_ZMM_OFFSET+576], xmm9",
            "movdqu [rbx+RAX_XMM_ZMM_OFFSET+640], xmm10",
            "movdqu [rbx+RAX_XMM_ZMM_OFFSET+704], xmm11",
            "movdqu [rbx+RAX_XMM_ZMM_OFFSET+768], xmm12",
            "movdqu [rbx+RAX_XMM_ZMM_OFFSET+832], xmm13",
            "movdqu [rbx+RAX_XMM_ZMM_OFFSET+896], xmm14",
            "movdqu [rbx+RAX_XMM_ZMM_OFFSET+960], xmm15",
            "pop rbx",
            "ret",
            ".set RAX_XMM_ZMM_OFFSET, {zmm_offset}",
            zmm_offset = const core::mem::offset_of!(GuestRegs, zmm),
        );
    };
}

#[cfg(target_vendor = "apple")]
x86_enter_native_xmm16_wrapper!(
    ".globl _rax_smir_enter_native_xmm16",
    "",
    "_rax_smir_enter_native_xmm16:",
    "call _rax_smir_enter_native"
);

#[cfg(all(not(target_vendor = "apple"), not(windows)))]
x86_enter_native_xmm16_wrapper!(
    ".globl rax_smir_enter_native_xmm16",
    ".type rax_smir_enter_native_xmm16,@function",
    "rax_smir_enter_native_xmm16:",
    "call rax_smir_enter_native"
);

// COFF symbol definition: storage class 2 (external), type 32 (function).
#[cfg(windows)]
x86_enter_native_xmm16_wrapper!(
    ".globl rax_smir_enter_native_xmm16",
    ".def rax_smir_enter_native_xmm16\n.scl 2\n.type 32\n.endef",
    "rax_smir_enter_native_xmm16:",
    "call rax_smir_enter_native"
);

// System V argument registers on every host, as for `rax_smir_enter_native`.
unsafe extern "sysv64" {
    fn rax_smir_enter_native_xmm16(entry: *const u8, state: *mut GuestRegs);
}

pub(super) unsafe fn enter_native_xmm16(entry: *const u8, state: *mut GuestRegs) {
    // SAFETY: the caller enforces the same trusted-lowered-code contract as
    // `ExecMem::run`; vector mode four uses strictly baseline x86-64 SSE2.
    unsafe { rax_smir_enter_native_xmm16(entry, state) };
}
