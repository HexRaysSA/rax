//! Native x86-64 entry and vector register transfer.

mod chain;
#[cfg(not(windows))]
mod chain_transfer;
mod xmm;
mod ymm;

use super::executable_memory::ExecutableMemory;
use crate::abi::x86_64::{
    GuestRegs, X86_CHAINED_CALL_AT_RBP, X86_CHAINED_CALL32_AT_RBP, X86_CHAINED_EXIT_AT_RBP,
    X86_CHAINED_JUMP_AT_RBP, X86_CHAINED_RETURN_AT_RBP, X86_CHAINED_RETURN32_AT_RBP,
    X86_VECTOR_STATE_XMM16, X86_VECTOR_STATE_YMM16,
};
use std::mem::offset_of;

pub(super) use chain::enter_x86_chain;

// The assembly below uses fixed displacements for each register bank.
// Check them at compile time alongside the code that consumes them.
const _: () = {
    assert!(offset_of!(GuestRegs, gpr) == 0);
    assert!(offset_of!(GuestRegs, rflags) == 256);
    assert!(offset_of!(GuestRegs, zmm) == 320);
    assert!(offset_of!(GuestRegs, k) == 2368);
    assert!(offset_of!(GuestRegs, vector_active) == 2432);
    assert!(offset_of!(GuestRegs, mxcsr) == 2440);
    assert!(offset_of!(GuestRegs, host_mxcsr) == 2444);
    assert!(offset_of!(GuestRegs, mm) == 2536);
    assert!(offset_of!(GuestRegs, mmx_active) == 2600);
};

impl ExecutableMemory {
    /// Enter a native x86-64 block and write its results back to the guest.
    ///
    /// # Safety
    /// The entry must be a trusted block using the trampoline's register
    /// mapping and host stack. The host must support all instructions used
    /// by the block and the selected vector mode. The caller must own a
    /// valid register file and keep its helper pointers live until return.
    pub unsafe fn run_x86_64(&self, entry_offset: usize, regs: *mut GuestRegs) {
        let entry = unsafe { self.as_ptr().add(entry_offset) };
        let mode = unsafe { (*regs).vector_active };

        match mode {
            X86_VECTOR_STATE_YMM16 => unsafe { ymm::enter_native_ymm16(entry, regs) },
            X86_VECTOR_STATE_XMM16 => unsafe { xmm::enter_native_xmm16(entry, regs) },
            _ => unsafe { rax_smir_enter_native(entry, regs) },
        }
    }
}

// enter_native(rdi = entry ptr, rsi = *mut GuestRegs):
//   preserve host callee-saved -> load guest GPRs+RFLAGS and, for an admitted
//   vector region, ZMM0-ZMM31+K0-K7 into the identical host regs -> `call` the
//   block -> store the live architectural state back into GuestRegs.
// RSP (gpr[4]) is NOT loaded — the block runs on the host stack (it owns no
// guest stack). Alignment: 6 callee pushes (48) + `sub rsp,88` (136 total) leaves
// rsp 16-aligned at the `call`.
#[cfg(target_arch = "x86_64")]
macro_rules! x86_enter_native_trampoline {
    ($global:literal, $type_directive:literal, $label:literal, $chain:literal, $chain_return:literal, $transfers:expr) => {
        core::arch::global_asm!(
            ".text",
            ".p2align 4",
            $global,
            $type_directive,
            $label,
            "push rbp",
            "push rbx",
            "push r12",
            "push r13",
            "push r14",
            "push r15",
            // [rsp]=entry [rsp+8]=state, then the words that `chain` describes:
            // [rsp+16]=continuation [rsp+24]=region, and the six routines of
            // `chain_transfer` from [rsp+32] on. The last word aligns the stack.
            "sub rsp, 88",
            "mov [rsp], rdi",
            "mov [rsp+8], rsi",
            $chain,
            "mov [rsp+16], rax",
            $transfers,
            // Preserve host FP control/status before any guest state is loaded.
            // Helper call boundaries use the saved copy while executing Rust.
            "stmxcsr [rsi+2444]",
            // Vector state is optional. The branch executes before guest RFLAGS
            // are installed, so its CMP cannot perturb architectural flags.
            "cmp qword ptr [rsi+2432], 0",
            "je 2f",
            // The registers are only stored behind the call.
            $chain_return,
            "mov [rsp+16], rax",
            // Modes three (AVX YMM0-YMM15) and four (SSE2 XMM0-XMM15) delegate
            // vector register marshalling to their outer wrappers. This
            // trampoline still owns guest/host MXCSR switching.
            "cmp qword ptr [rsi+2432], 3",
            "jae 9f",
            "vmovdqu64 zmm0,  [rsi+320]",
            "vmovdqu64 zmm1,  [rsi+384]",
            "vmovdqu64 zmm2,  [rsi+448]",
            "vmovdqu64 zmm3,  [rsi+512]",
            "vmovdqu64 zmm4,  [rsi+576]",
            "vmovdqu64 zmm5,  [rsi+640]",
            "vmovdqu64 zmm6,  [rsi+704]",
            "vmovdqu64 zmm7,  [rsi+768]",
            "vmovdqu64 zmm8,  [rsi+832]",
            "vmovdqu64 zmm9,  [rsi+896]",
            "vmovdqu64 zmm10, [rsi+960]",
            "vmovdqu64 zmm11, [rsi+1024]",
            "vmovdqu64 zmm12, [rsi+1088]",
            "vmovdqu64 zmm13, [rsi+1152]",
            "vmovdqu64 zmm14, [rsi+1216]",
            "vmovdqu64 zmm15, [rsi+1280]",
            "vmovdqu64 zmm16, [rsi+1344]",
            "vmovdqu64 zmm17, [rsi+1408]",
            "vmovdqu64 zmm18, [rsi+1472]",
            "vmovdqu64 zmm19, [rsi+1536]",
            "vmovdqu64 zmm20, [rsi+1600]",
            "vmovdqu64 zmm21, [rsi+1664]",
            "vmovdqu64 zmm22, [rsi+1728]",
            "vmovdqu64 zmm23, [rsi+1792]",
            "vmovdqu64 zmm24, [rsi+1856]",
            "vmovdqu64 zmm25, [rsi+1920]",
            "vmovdqu64 zmm26, [rsi+1984]",
            "vmovdqu64 zmm27, [rsi+2048]",
            "vmovdqu64 zmm28, [rsi+2112]",
            "vmovdqu64 zmm29, [rsi+2176]",
            "vmovdqu64 zmm30, [rsi+2240]",
            "vmovdqu64 zmm31, [rsi+2304]",
            "cmp qword ptr [rsi+2432], 2",
            "je 5f",
            "kmovq k0, [rsi+2368]",
            "kmovq k1, [rsi+2376]",
            "kmovq k2, [rsi+2384]",
            "kmovq k3, [rsi+2392]",
            "kmovq k4, [rsi+2400]",
            "kmovq k5, [rsi+2408]",
            "kmovq k6, [rsi+2416]",
            "kmovq k7, [rsi+2424]",
            "jmp 6f",
            "5:",
            "kmovw k0, word ptr [rsi+2368]",
            "kmovw k1, word ptr [rsi+2376]",
            "kmovw k2, word ptr [rsi+2384]",
            "kmovw k3, word ptr [rsi+2392]",
            "kmovw k4, word ptr [rsi+2400]",
            "kmovw k5, word ptr [rsi+2408]",
            "kmovw k6, word ptr [rsi+2416]",
            "kmovw k7, word ptr [rsi+2424]",
            "6:",
            "9:",
            "ldmxcsr [rsi+2440]",
            "2:",
            // MMX state is independent of the AVX-512 vector path. MOVQ itself
            // enters host MMX state; the matching exit path always executes
            // EMMS after exporting MM0-MM7.
            "cmp qword ptr [rsi+2600], 0",
            "je 4f",
            "movq mm0, qword ptr [rsi+2536]",
            "movq mm1, qword ptr [rsi+2544]",
            "movq mm2, qword ptr [rsi+2552]",
            "movq mm3, qword ptr [rsi+2560]",
            "movq mm4, qword ptr [rsi+2568]",
            "movq mm5, qword ptr [rsi+2576]",
            "movq mm6, qword ptr [rsi+2584]",
            "movq mm7, qword ptr [rsi+2592]",
            "4:",
            "mov rax, [rsi+256]", // RFLAGS
            // Never import guest TF/NT/AC into host CPL3 execution. DF remains
            // live because native string lowering implements guest direction.
            "and rax, -0x44101", // ~0x44100: clear TF(0x100)+NT(0x4000)+AC(0x40000)
            "push rax",
            "popfq",
            "mov rax, [rsi+0]",
            "mov rcx, [rsi+8]",
            "mov rdx, [rsi+16]",
            "mov rbx, [rsi+24]",
            "mov rbp, [rsi+40]",
            "mov rdi, [rsi+56]",
            "mov r8,  [rsi+64]",
            "mov r9,  [rsi+72]",
            "mov r10, [rsi+80]",
            "mov r11, [rsi+88]",
            "mov r12, [rsi+96]",
            "mov r13, [rsi+104]",
            "mov r14, [rsi+112]",
            "mov r15, [rsi+120]",
            "mov rsi, [rsi+48]", // rsi last (was the base pointer)
            "call [rsp]",
            "push rax",          // save guest RAX ; state now at [rsp+16]
            "mov rax, [rsp+16]", // rax = *mut GuestRegs
            "mov [rax+8],   rcx",
            "mov [rax+16],  rdx",
            "mov [rax+24],  rbx",
            "mov [rax+40],  rbp",
            "mov [rax+48],  rsi",
            "mov [rax+56],  rdi",
            "mov [rax+64],  r8",
            "mov [rax+72],  r9",
            "mov [rax+80],  r10",
            "mov [rax+88],  r11",
            "mov [rax+96],  r12",
            "mov [rax+104], r13",
            "mov [rax+112], r14",
            "mov [rax+120], r15",
            "pushfq",
            "pop rcx",
            "mov edi, ecx", // saved guest RDI is already in GuestRegs
            // Native execution owns only the six arithmetic status flags.
            // Preserve every other host-safe bit from the guest image: userspace
            // cannot import guest IF/IOPL through POPFQ, and exporting the raw
            // host image would otherwise inject host control state into the
            // guest. AC remains clear here because its guest value lives in the
            // dedicated ac_flag shadow.
            "mov rdx, [rax+256]",
            "and rcx, 0x8D5",    // CF|PF|AF|ZF|SF|OF
            "and rdx, -0x408D6", // complement of (0x8D5|AC)
            "or rcx, rdx",
            "mov [rax+256], rcx",
            // Guest flags are captured above, so the vector-active test can no
            // longer alter the state returned to the emulator.
            "cmp qword ptr [rax+2432], 0",
            "je 3f",
            // The outer AVX-YMM16 (mode 3) or SSE2-XMM16 (mode 4) wrapper
            // exports its vector subset after this call.
            "cmp qword ptr [rax+2432], 3",
            "jae 9f",
            "vmovdqu64 [rax+320],  zmm0",
            "vmovdqu64 [rax+384],  zmm1",
            "vmovdqu64 [rax+448],  zmm2",
            "vmovdqu64 [rax+512],  zmm3",
            "vmovdqu64 [rax+576],  zmm4",
            "vmovdqu64 [rax+640],  zmm5",
            "vmovdqu64 [rax+704],  zmm6",
            "vmovdqu64 [rax+768],  zmm7",
            "vmovdqu64 [rax+832],  zmm8",
            "vmovdqu64 [rax+896],  zmm9",
            "vmovdqu64 [rax+960],  zmm10",
            "vmovdqu64 [rax+1024], zmm11",
            "vmovdqu64 [rax+1088], zmm12",
            "vmovdqu64 [rax+1152], zmm13",
            "vmovdqu64 [rax+1216], zmm14",
            "vmovdqu64 [rax+1280], zmm15",
            "vmovdqu64 [rax+1344], zmm16",
            "vmovdqu64 [rax+1408], zmm17",
            "vmovdqu64 [rax+1472], zmm18",
            "vmovdqu64 [rax+1536], zmm19",
            "vmovdqu64 [rax+1600], zmm20",
            "vmovdqu64 [rax+1664], zmm21",
            "vmovdqu64 [rax+1728], zmm22",
            "vmovdqu64 [rax+1792], zmm23",
            "vmovdqu64 [rax+1856], zmm24",
            "vmovdqu64 [rax+1920], zmm25",
            "vmovdqu64 [rax+1984], zmm26",
            "vmovdqu64 [rax+2048], zmm27",
            "vmovdqu64 [rax+2112], zmm28",
            "vmovdqu64 [rax+2176], zmm29",
            "vmovdqu64 [rax+2240], zmm30",
            "vmovdqu64 [rax+2304], zmm31",
            "cmp qword ptr [rax+2432], 2",
            "je 7f",
            "kmovq [rax+2368], k0",
            "kmovq [rax+2376], k1",
            "kmovq [rax+2384], k2",
            "kmovq [rax+2392], k3",
            "kmovq [rax+2400], k4",
            "kmovq [rax+2408], k5",
            "kmovq [rax+2416], k6",
            "kmovq [rax+2424], k7",
            "jmp 8f",
            "7:",
            "kmovw word ptr [rax+2368], k0",
            "kmovw word ptr [rax+2376], k1",
            "kmovw word ptr [rax+2384], k2",
            "kmovw word ptr [rax+2392], k3",
            "kmovw word ptr [rax+2400], k4",
            "kmovw word ptr [rax+2408], k5",
            "kmovw word ptr [rax+2416], k6",
            "kmovw word ptr [rax+2424], k7",
            "8:",
            "9:",
            "stmxcsr [rax+2440]",
            "3:",
            // Export the complete guest MMX file before returning the host x87
            // unit to the empty-tag state required after MMX use.
            "cmp qword ptr [rax+2600], 0",
            "je 4f",
            "movq qword ptr [rax+2536], mm0",
            "movq qword ptr [rax+2544], mm1",
            "movq qword ptr [rax+2552], mm2",
            "movq qword ptr [rax+2560], mm3",
            "movq qword ptr [rax+2568], mm4",
            "movq qword ptr [rax+2576], mm5",
            "movq qword ptr [rax+2584], mm6",
            "movq qword ptr [rax+2592], mm7",
            "emms",
            "4:",
            "ldmxcsr [rax+2444]",
            // Sanitize HOST EFLAGS before returning to Rust. Entry already masks
            // TF/NT/AC, while guest DF remains live for native string semantics. Clear
            // DF and reassert the complete host-safety mask here: DF reverses host `rep`
            // string operations, AC can raise #AC/SIGBUS on unaligned host accesses, TF
            // would single-step, and NT is not host-process state. Arithmetic flags are
            // caller-saved scratch the host re-derives, so they need no restoration.
            // None of the intervening instructions changes these four flags.
            // Most exits already satisfy the host contract, including DF=0.
            "test edi, 0x44500",
            "jz 2f",
            "pushfq",
            "and qword ptr [rsp], -0x44501", // ~0x44500: clear TF(0x100)+DF(0x400)+NT(0x4000)+AC(0x40000)
            "popfq",
            "2:",
            "mov rcx, [rsp]", // saved guest RAX
            "mov [rax+0], rcx",
            "add rsp, 8",  // pop saved RAX
            "add rsp, 88", // pop locals
            "pop r15",
            "pop r14",
            "pop r13",
            "pop r12",
            "pop rbx",
            "pop rbp",
            "ret",
        );
    };
}

/// Store the addresses of the routines of `chain_transfer`, in the order of
/// their offsets from the frame pointer of a region.
#[cfg(all(target_arch = "x86_64", not(windows)))]
macro_rules! x86_store_chain_transfers {
    ($prefix:literal) => {
        concat!(
            concat!("lea rax, [rip + ", $prefix, "rax_smir_chained_exit]\n"),
            "mov [rsp + 32], rax\n",
            concat!("lea rax, [rip + ", $prefix, "rax_smir_chained_call]\n"),
            "mov [rsp + 40], rax\n",
            concat!("lea rax, [rip + ", $prefix, "rax_smir_chained_return]\n"),
            "mov [rsp + 48], rax\n",
            concat!("lea rax, [rip + ", $prefix, "rax_smir_chained_call32]\n"),
            "mov [rsp + 56], rax\n",
            concat!("lea rax, [rip + ", $prefix, "rax_smir_chained_return32]\n"),
            "mov [rsp + 64], rax\n",
            concat!("lea rax, [rip + ", $prefix, "rax_smir_chained_jump]\n"),
            "mov [rsp + 72], rax\n",
        )
    };
}

// A region finds the word at trampoline offset `n` at `n + 16` from its RBP.
#[cfg(target_arch = "x86_64")]
const _: () = {
    assert!(X86_CHAINED_EXIT_AT_RBP == 32 + 16);
    assert!(X86_CHAINED_CALL_AT_RBP == 40 + 16);
    assert!(X86_CHAINED_RETURN_AT_RBP == 48 + 16);
    assert!(X86_CHAINED_CALL32_AT_RBP == 56 + 16);
    assert!(X86_CHAINED_RETURN32_AT_RBP == 64 + 16);
    assert!(X86_CHAINED_JUMP_AT_RBP == 72 + 16);
};

#[cfg(all(target_arch = "x86_64", target_vendor = "apple"))]
x86_enter_native_trampoline!(
    ".globl _rax_smir_enter_native",
    "",
    "_rax_smir_enter_native:",
    "lea rax, [rip + _rax_smir_chain]",
    "lea rax, [rip + _rax_smir_chain_return]",
    x86_store_chain_transfers!("_")
);

#[cfg(all(target_arch = "x86_64", not(target_vendor = "apple"), not(windows)))]
x86_enter_native_trampoline!(
    ".globl rax_smir_enter_native",
    ".type rax_smir_enter_native,@function",
    "rax_smir_enter_native:",
    "lea rax, [rip + rax_smir_chain]",
    "lea rax, [rip + rax_smir_chain_return]",
    x86_store_chain_transfers!("")
);

// COFF symbol definition: storage class 2 (external), type 32 (function). The
// memory helpers have another ABI here, so the regions contain their transfers.
#[cfg(all(target_arch = "x86_64", windows))]
x86_enter_native_trampoline!(
    ".globl rax_smir_enter_native",
    ".def rax_smir_enter_native\n.scl 2\n.type 32\n.endef",
    "rax_smir_enter_native:",
    "lea rax, [rip + rax_smir_chain]",
    "lea rax, [rip + rax_smir_chain_return]",
    ""
);

// The trampoline reads its arguments from RDI/RSI on every host, so it is
// declared with the System V ABI; on Unix x86-64 that is the C ABI.
#[cfg(target_arch = "x86_64")]
unsafe extern "sysv64" {
    fn rax_smir_enter_native(entry: *const u8, state: *mut GuestRegs);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::x86_64::X86_VECTOR_STATE_INACTIVE;

    #[test]
    fn native_entry_preserves_unmodified_vector_lanes() {
        // mov eax, 42; ret
        let code = ExecutableMemory::new(&[0xb8, 42, 0, 0, 0, 0xc3]).unwrap();
        let mut modes = vec![X86_VECTOR_STATE_INACTIVE, X86_VECTOR_STATE_XMM16];

        if std::is_x86_feature_detected!("avx") {
            modes.push(X86_VECTOR_STATE_YMM16);
        }

        for mode in modes {
            let mut regs = GuestRegs {
                vector_active: mode,
                ..GuestRegs::default()
            };
            regs.zmm[0] = [1, 2, 3, 4, 5, 6, 7, 8];
            let before = regs.zmm;

            // SAFETY: The block returns a constant using the host stack.
            // SSE2 is baseline on x86-64 and AVX is checked above.
            unsafe { code.run_x86_64(0, &mut regs) };

            assert_eq!(regs.gpr[0], 42);
            assert_eq!(regs.zmm, before, "vector mode {mode}");
        }
    }
}
