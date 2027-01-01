//! Continuation of native code in another region.
//!
//! A region that ends at a guest PC of another region leaves through the word at
//! `[rsp + 24]` instead of its return address. The entry trampoline stores the
//! address of `rax_smir_chain` there. This routine looks for `exit_pc` in
//! `GuestRegs::chain_table` and jumps to the code of the entry, with every guest
//! register and flag in its host register. The target returns to the trampoline
//! that has called the first region. A miss returns to it at once, as does every
//! exit while `chain_limit` does not permit another region.
//!
//! The vector registers live in `GuestRegs` between the regions. A region that
//! needs all of them in host registers has the address of a routine in its
//! entry, one for each value of `GuestRegs::vector_active`: `rax_smir_chain_xmm16`,
//! `rax_smir_chain_ymm16`, or for ZMM registers and opmasks
//! `rax_smir_chain_zmm_k16` or `rax_smir_chain_zmm_k64`. They load the registers
//! and the guest MXCSR, run the region and store them again. A region that
//! transfers the registers that it names needs no such routine.
//!
//! The words on the host stack are the same at the entry and at the end of a
//! region. Upwards from RSP they are the return address, the host address of the
//! region, the state pointer, the address to leave through and the
//! `region_address` of the current entry.

use std::mem::{offset_of, size_of};

use super::GuestRegs;
use crate::abi::x86_64::{
    X86_CHAIN_SLOT_FACTOR, X86_CHAIN_SLOT_SHIFT, X86_LINK_ENTRY_AT_RBP, X86_LINK_FLAGS_AT_RBP,
    X86_LINK_FLAGS_KIND, X86_LINK_SAVED_AT_RBP, X86_LINK_SETTLE_AT_RBP, X86_LINK_TARGET_AT_RBP,
    X86_STATE_PTR_AT_RBP, X86_VECTOR_STATE_INACTIVE, X86_VECTOR_STATE_K16, X86_VECTOR_STATE_K64,
    X86_VECTOR_STATE_XMM16, X86_VECTOR_STATE_YMM16, X86ChainEntry, X86LinkedEntry,
};
use crate::runtime::executable_memory::ExecutableMemory;

const _: () = {
    // The lookup scales a slot by 8 * 8 bytes.
    assert!(size_of::<X86ChainEntry>() == 64);
    assert!(offset_of!(X86ChainEntry, guest_pc) == 0);
    // `x86_chain_opmasks`
    assert!(offset_of!(GuestRegs, k) == offset_of!(GuestRegs, zmm) + 32 * 64);
};

// Only the flags that LAHF and SETO read can change here.
macro_rules! x86_chain_lookup {
    ($chain:literal, $chain_return:literal) => {
        core::arch::global_asm!(
            ".text",
            ".p2align 4",
            $chain,
            "push rax",
            "lahf",
            "seto al",
            "push rax",
            "push rcx",
            "push rdx",
            "mov rcx, [rsp + 48]", // state
            "mov rax, [rcx + {retired_count}]",
            "cmp rax, [rcx + {chain_limit}]",
            "jae 2f",
            "mov rax, [rcx + {chain_stop}]",
            "cmp qword ptr [rax], 0",
            "jne 2f",
            // `x86_chain_slot`
            "imul edx, dword ptr [rcx + {exit_pc}], {slot_factor}",
            "shr edx, {slot_shift}",
            "shl edx, 3",
            "mov rax, [rcx + {chain_table}]",
            "lea rdx, [rax + 8*rdx]",
            "mov rax, [rcx + {exit_pc}]",
            "cmp rax, [rdx]",
            "je 3f",
            "add rdx, {entry_size}",
            "cmp rax, [rdx]",
            "jne 2f",
            "3:",
            "mov rax, [rdx + {host_address}]",
            "mov [rsp + 40], rax",
            "mov rax, [rdx + {region_address}]",
            "mov [rsp + 64], rax",
            "pop rdx",
            "pop rcx",
            "pop rax",
            "add al, 127", // OF
            "sahf",
            "pop rax",
            "jmp [rsp + 8]",
            "2:",
            "pop rdx",
            "pop rcx",
            "pop rax",
            "add al, 127",
            "sahf",
            "pop rax",
            $chain_return,
            "ret",
            retired_count = const offset_of!(GuestRegs, retired_count),
            chain_limit = const offset_of!(GuestRegs, chain_limit),
            chain_stop = const offset_of!(GuestRegs, chain_stop),
            chain_table = const offset_of!(GuestRegs, chain_table),
            exit_pc = const offset_of!(GuestRegs, exit_pc),
            slot_factor = const X86_CHAIN_SLOT_FACTOR as i32,
            slot_shift = const X86_CHAIN_SLOT_SHIFT,
            entry_size = const size_of::<X86ChainEntry>(),
            host_address = const offset_of!(X86ChainEntry, host_address),
            region_address = const offset_of!(X86ChainEntry, region_address),
        );
    };
}

// Linked address of an entry whose code expects the state in which the trampoline
// calls a region. A region has continued here with its frame, so RBP leads to the
// words of `abi::x86_64::chain_link`.
macro_rules! x86_chain_unlink {
    ($unlink:literal) => {
        core::arch::global_asm!(
            ".text",
            ".p2align 4",
            $unlink,
            "test byte ptr [rbp + {flags} + {kind_at}], {settled}",
            "jnz 2f",
            "call [rbp + {settle}]",
            "2:",
            "mov [rbp + {saved_rax}], rax",
            "mov [rbp + {saved_rsi}], rsi",
            "mov rsi, [rbp + {entry}]",
            "mov rax, [rsi + {host_address}]",
            "mov [rbp + 16], rax",
            "mov rax, [rsi + {region_address}]",
            "mov [rbp + 40], rax",
            "mov rsi, [rbp + {saved_rsi}]",
            "mov rax, [rbp + {flags}]",
            "add al, 127", // OF
            "sahf",
            "mov rax, [rbp + {saved_rax}]",
            "mov rsp, rbp",
            "pop rbp",
            "jmp [rsp + 8]",
            saved_rax = const X86_LINK_SAVED_AT_RBP[0],
            saved_rsi = const X86_LINK_SAVED_AT_RBP[1],
            entry = const X86_LINK_ENTRY_AT_RBP,
            flags = const X86_LINK_FLAGS_AT_RBP,
            kind_at = const X86_LINK_FLAGS_KIND.0,
            settled = const X86_LINK_FLAGS_KIND.1,
            settle = const X86_LINK_SETTLE_AT_RBP,
            host_address = const offset_of!(X86ChainEntry, host_address),
            region_address = const offset_of!(X86ChainEntry, region_address),
        );
    };
}

// Address of an entry for a region that has left the guest MXCSR in the host, if the
// code of the entry does not use it. This changes no flag.
macro_rules! x86_chain_release_mxcsr {
    ($release:literal) => {
        core::arch::global_asm!(
            ".text",
            ".p2align 4",
            $release,
            "mov [rbp + {saved_rax}], rax",
            "mov rax, [rbp + {state}]",
            "stmxcsr [rax + {mxcsr}]",
            "ldmxcsr [rax + {host_mxcsr}]",
            "mov rax, [rbp + {entry}]",
            "mov rax, [rax + {linked_address}]",
            "mov [rbp + {target}], rax",
            "mov rax, [rbp + {saved_rax}]",
            "jmp [rbp + {target}]",
            saved_rax = const X86_LINK_SAVED_AT_RBP[0],
            state = const X86_STATE_PTR_AT_RBP,
            entry = const X86_LINK_ENTRY_AT_RBP,
            target = const X86_LINK_TARGET_AT_RBP,
            mxcsr = const offset_of!(GuestRegs, mxcsr),
            host_mxcsr = const offset_of!(GuestRegs, host_mxcsr),
            linked_address = const offset_of!(X86ChainEntry, linked_address),
        );
    };
}

/// Loads or stores of K0 to K7 with the state in RBP. They follow ZMM31 there.
macro_rules! x86_chain_opmasks {
    (load, $move:literal, $width:literal) => {
        concat!(
            ".irp index, 0, 1, 2, 3, 4, 5, 6, 7\n",
            $move,
            " k\\index, ",
            $width,
            " ptr [rbp + {zmm} + 32*64 + 8*\\index]\n",
            ".endr"
        )
    };
    (store, $move:literal, $width:literal) => {
        concat!(
            ".irp index, 0, 1, 2, 3, 4, 5, 6, 7\n",
            $move,
            " ",
            $width,
            " ptr [rbp + {zmm} + 32*64 + 8*\\index], k\\index\n",
            ".endr"
        )
    };
}

// The region gets a stack of its own with the same layout. No instruction in
// front of the lookup changes a flag. RBP is the only free register.
macro_rules! x86_chain_vector_region {
    (
        $label:literal,
        $move:literal,
        $register:literal,
        $indices:literal,
        [$load_opmasks:expr, $store_opmasks:expr],
        $mode:expr,
        $continue:literal
    ) => {
        core::arch::global_asm!(
            ".text",
            ".p2align 4",
            $label,
            "push rbp",
            "mov rbp, [rsp + 24]", // state
            concat!(".irp index, ", $indices),
            concat!($move, " ", $register, "\\index, [rbp + {zmm} + 64*\\index]"),
            ".endr",
            $load_opmasks,
            "ldmxcsr [rbp + {mxcsr}]",
            "mov qword ptr [rbp + {vector_active}], {mode}",
            "lea rsp, [rsp - 56]",
            "mov [rsp + 16], rbp",
            "mov rbp, [rsp + 96]", // region_address
            "mov [rsp + 8], rbp",
            "lea rbp, [rip + 2f]",
            "mov [rsp], rbp",
            "lea rbp, [rip + 3f]",
            "mov [rsp + 24], rbp",
            "mov rbp, [rsp + 56]",
            "jmp [rsp + 8]",
            // The region has returned, and the run loop takes over.
            "2:",
            "lea rsp, [rsp - 8]",
            "mov [rsp + 56], rbp",
            "mov rbp, [rsp + 16]",
            concat!(".irp index, ", $indices),
            concat!($move, " [rbp + {zmm} + 64*\\index], ", $register, "\\index"),
            ".endr",
            $store_opmasks,
            "stmxcsr [rbp + {mxcsr}]",
            "ldmxcsr [rbp + {host_mxcsr}]",
            "mov qword ptr [rbp + {vector_active}], {inactive}",
            "lea rsp, [rsp + 56]",
            "pop rbp",
            "ret",
            // The region has left through `[rsp + 24]`.
            "3:",
            "mov [rsp + 56], rbp",
            "mov rbp, [rsp + 16]",
            concat!(".irp index, ", $indices),
            concat!($move, " [rbp + {zmm} + 64*\\index], ", $register, "\\index"),
            ".endr",
            $store_opmasks,
            "stmxcsr [rbp + {mxcsr}]",
            "ldmxcsr [rbp + {host_mxcsr}]",
            "mov qword ptr [rbp + {vector_active}], {inactive}",
            "lea rsp, [rsp + 56]",
            "pop rbp",
            $continue,
            zmm = const offset_of!(GuestRegs, zmm),
            mxcsr = const offset_of!(GuestRegs, mxcsr),
            host_mxcsr = const offset_of!(GuestRegs, host_mxcsr),
            vector_active = const offset_of!(GuestRegs, vector_active),
            mode = const $mode,
            inactive = const X86_VECTOR_STATE_INACTIVE,
        );
    };
}

macro_rules! x86_chain_vector_regions {
    (
        $xmm16:literal,
        $ymm16:literal,
        $zmm_k16:literal,
        $zmm_k64:literal,
        $continue:literal
    ) => {
        x86_chain_vector_region!(
            $xmm16,
            "movdqu",
            "xmm",
            "0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15",
            ["", ""],
            X86_VECTOR_STATE_XMM16,
            $continue
        );
        x86_chain_vector_region!(
            $ymm16,
            "vmovdqu",
            "ymm",
            "0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15",
            ["", ""],
            X86_VECTOR_STATE_YMM16,
            $continue
        );
        x86_chain_vector_region!(
            $zmm_k16,
            "vmovdqu64",
            "zmm",
            "0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, \
             16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31",
            [
                x86_chain_opmasks!(load, "kmovw", "word"),
                x86_chain_opmasks!(store, "kmovw", "word")
            ],
            X86_VECTOR_STATE_K16,
            $continue
        );
        x86_chain_vector_region!(
            $zmm_k64,
            "vmovdqu64",
            "zmm",
            "0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, \
             16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31",
            [
                x86_chain_opmasks!(load, "kmovq", "qword"),
                x86_chain_opmasks!(store, "kmovq", "qword")
            ],
            X86_VECTOR_STATE_K64,
            $continue
        );
    };
}

#[cfg(target_vendor = "apple")]
x86_chain_lookup!(
    ".globl _rax_smir_chain\n_rax_smir_chain:",
    ".globl _rax_smir_chain_return\n_rax_smir_chain_return:"
);
#[cfg(target_vendor = "apple")]
x86_chain_unlink!(".globl _rax_smir_chain_unlink\n_rax_smir_chain_unlink:");
#[cfg(target_vendor = "apple")]
x86_chain_release_mxcsr!(".globl _rax_smir_chain_release_mxcsr\n_rax_smir_chain_release_mxcsr:");
#[cfg(target_vendor = "apple")]
x86_chain_vector_regions!(
    ".globl _rax_smir_chain_xmm16\n_rax_smir_chain_xmm16:",
    ".globl _rax_smir_chain_ymm16\n_rax_smir_chain_ymm16:",
    ".globl _rax_smir_chain_zmm_k16\n_rax_smir_chain_zmm_k16:",
    ".globl _rax_smir_chain_zmm_k64\n_rax_smir_chain_zmm_k64:",
    "jmp _rax_smir_chain"
);

#[cfg(not(target_vendor = "apple"))]
x86_chain_lookup!(
    ".globl rax_smir_chain\nrax_smir_chain:",
    ".globl rax_smir_chain_return\nrax_smir_chain_return:"
);
#[cfg(not(target_vendor = "apple"))]
x86_chain_unlink!(".globl rax_smir_chain_unlink\nrax_smir_chain_unlink:");
#[cfg(not(target_vendor = "apple"))]
x86_chain_release_mxcsr!(".globl rax_smir_chain_release_mxcsr\nrax_smir_chain_release_mxcsr:");
#[cfg(not(target_vendor = "apple"))]
x86_chain_vector_regions!(
    ".globl rax_smir_chain_xmm16\nrax_smir_chain_xmm16:",
    ".globl rax_smir_chain_ymm16\nrax_smir_chain_ymm16:",
    ".globl rax_smir_chain_zmm_k16\nrax_smir_chain_zmm_k16:",
    ".globl rax_smir_chain_zmm_k64\nrax_smir_chain_zmm_k64:",
    "jmp rax_smir_chain"
);

// Regions enter these with the stack layout above. Rust uses their addresses.
unsafe extern "sysv64" {
    fn rax_smir_chain();
    fn rax_smir_chain_unlink();
    fn rax_smir_chain_release_mxcsr();
    fn rax_smir_chain_xmm16();
    fn rax_smir_chain_ymm16();
    fn rax_smir_chain_zmm_k16();
    fn rax_smir_chain_zmm_k64();
}

/// Enter the region that `GuestRegs::chain_table` has for `exit_pc`. Without an
/// entry, or if `chain_limit` or `chain_stop` permits no region, this changes
/// nothing. A vector region can continue in other regions from here, which one
/// that [`ExecutableMemory::run_x86_64`] enters cannot.
///
/// # Safety
/// The contract of [`ExecutableMemory::run_x86_64`] applies to every region of
/// the table. The table, `chain_stop` and the regions must stay valid until the
/// call returns.
pub(in crate::runtime) unsafe fn enter_x86_chain(regs: *mut GuestRegs) {
    // SAFETY: the lookup accepts the stack that the trampoline gives a region,
    // and the caller guarantees the rest.
    unsafe {
        (*regs).vector_active = X86_VECTOR_STATE_INACTIVE;
        super::rax_smir_enter_native(rax_smir_chain as *const u8, regs);
    }
}

impl ExecutableMemory {
    /// Table entry with which other regions continue in the code at
    /// `entry_offset` when they end at `guest_pc`. `vector_state` is the value
    /// of `GuestRegs::vector_active` that the code requires. A region that keeps
    /// its frame continues at `linked` if there is such an entry, under the
    /// convention of `abi::x86_64::chain_link`. Returns `None` for another vector
    /// state than the five that it has.
    ///
    /// The routine that reads the table uses LAHF and SAHF.
    pub(in crate::runtime) fn x86_chain_entry(
        &self,
        guest_pc: u64,
        entry_offset: usize,
        linked: Option<X86LinkedEntry>,
        vector_state: u64,
    ) -> Option<X86ChainEntry> {
        let region_address = self.as_ptr().wrapping_add(entry_offset) as u64;
        let host_address = match vector_state {
            X86_VECTOR_STATE_INACTIVE => region_address,
            X86_VECTOR_STATE_XMM16 => rax_smir_chain_xmm16 as *const () as u64,
            X86_VECTOR_STATE_YMM16 => rax_smir_chain_ymm16 as *const () as u64,
            X86_VECTOR_STATE_K16 => rax_smir_chain_zmm_k16 as *const () as u64,
            X86_VECTOR_STATE_K64 => rax_smir_chain_zmm_k64 as *const () as u64,
            _ => return None,
        };
        let address_of = |offset: usize| self.as_ptr().wrapping_add(offset) as u64;
        let linked = linked.filter(|_| vector_state == X86_VECTOR_STATE_INACTIVE);
        let with_mxcsr = linked.and_then(|linked| linked.with_mxcsr);
        Some(X86ChainEntry {
            guest_pc,
            host_address,
            region_address,
            linked_address: linked.map_or_else(unlinked_x86_address, |l| address_of(l.linked)),
            mxcsr_address: with_mxcsr.map_or_else(released_x86_mxcsr_address, address_of),
        })
    }
}

/// Linked address of an entry that has only the address of a routine or a region
/// for the state in which the trampoline calls one.
pub(super) fn unlinked_x86_address() -> u64 {
    rax_smir_chain_unlink as *const () as u64
}

/// [`X86ChainEntry::mxcsr_address`] of an entry whose code does not use the guest
/// MXCSR.
pub(super) fn released_x86_mxcsr_address() -> u64 {
    rax_smir_chain_release_mxcsr as *const () as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::x86_64::{X86_CHAIN_ENTRIES, x86_chain_slot};

    /// Leave the region through `[rsp + 24]`.
    const CONTINUE: [u8; 4] = [0xFF, 0x64, 0x24, 0x18];
    /// Return to the trampoline.
    const RET: [u8; 1] = [0xC3];

    /// Region at a guest PC, with the PC at which it ends.
    struct TestRegion {
        guest_pc: u64,
        code: ExecutableMemory,
        vector_state: u64,
    }

    impl TestRegion {
        /// Run `body`, count one instruction and leave for `next_pc` with
        /// `exit`. `body` sees the guest registers and must keep the stack.
        fn new(guest_pc: u64, vector_state: u64, body: &[u8], next_pc: u32, exit: &[u8]) -> Self {
            let state_disp = |code: &mut Vec<u8>, offset: usize| {
                code.extend_from_slice(&i32::try_from(offset).unwrap().to_le_bytes());
            };
            let mut code = body.to_vec();
            code.push(0x55); // push rbp
            code.extend_from_slice(&[0x48, 0x8B, 0x6C, 0x24, 0x18]); // mov rbp, [rsp + 24]
            code.extend_from_slice(&[0x48, 0xC7, 0x85]); // mov qword [rbp + exit_pc], imm32
            state_disp(&mut code, offset_of!(GuestRegs, exit_pc));
            code.extend_from_slice(&next_pc.to_le_bytes());
            code.push(0x50); // push rax
            code.extend_from_slice(&[0x48, 0x8B, 0x85]); // mov rax, [rbp + retired_count]
            state_disp(&mut code, offset_of!(GuestRegs, retired_count));
            code.extend_from_slice(&[0x48, 0x8D, 0x40, 0x01]); // lea rax, [rax + 1]
            code.extend_from_slice(&[0x48, 0x89, 0x85]); // mov [rbp + retired_count], rax
            state_disp(&mut code, offset_of!(GuestRegs, retired_count));
            code.extend_from_slice(&[0x58, 0x5D]); // pop rax; pop rbp
            code.extend_from_slice(exit);
            Self {
                guest_pc,
                code: ExecutableMemory::new(&code).unwrap(),
                vector_state,
            }
        }
    }

    /// Table of `regions`, each `distance` slots behind the first one of its PC.
    fn chain_table(regions: &[TestRegion], distance: usize) -> Vec<X86ChainEntry> {
        let mut table = vec![X86ChainEntry::EMPTY; X86_CHAIN_ENTRIES];
        for region in regions {
            table[x86_chain_slot(region.guest_pc) + distance] = region
                .code
                .x86_chain_entry(region.guest_pc, 0, None, region.vector_state)
                .unwrap();
        }
        table
    }

    /// Enter the first region with a table of all of them.
    fn run(regions: &[TestRegion], regs: &mut GuestRegs) {
        let table = chain_table(regions, 0);
        regs.chain_table = table.as_ptr() as u64;
        regs.vector_active = regions[0].vector_state;
        // SAFETY: the blocks keep the stack, and the callers check the vector
        // mode. The table and the code live until the call returns.
        unsafe { regions[0].code.run_x86_64(0, regs) };
    }

    #[test]
    fn a_region_continues_in_the_next_one_with_registers_and_flags() {
        let stop = 0u64;
        let regions = [
            // add rax, rcx
            TestRegion::new(
                0x1000,
                X86_VECTOR_STATE_INACTIVE,
                &[0x48, 0x01, 0xC8],
                0x2000,
                &CONTINUE,
            ),
            // setc r8b; seto r9b; mov rbp, rax
            TestRegion::new(
                0x2000,
                X86_VECTOR_STATE_INACTIVE,
                &[
                    0x41, 0x0F, 0x92, 0xC0, 0x41, 0x0F, 0x90, 0xC1, 0x48, 0x89, 0xC5,
                ],
                0x3000,
                &CONTINUE,
            ),
        ];
        for (left, right) in [(5u64, 6u64), (u64::MAX, 2), (i64::MAX as u64, 1)] {
            let mut regs = GuestRegs {
                chain_limit: 100,
                chain_stop: &stop as *const u64 as u64,
                ..GuestRegs::default()
            };
            regs.gpr[0] = left;
            regs.gpr[1] = right;
            regs.gpr[2] = 0x1234;
            run(&regions, &mut regs);

            let (sum, carry) = left.overflowing_add(right);
            let overflow = (left as i64).overflowing_add(right as i64).1;
            assert_eq!(regs.exit_pc, 0x3000);
            assert_eq!(regs.retired_count, 2);
            assert_eq!(regs.gpr[0], sum);
            assert_eq!(regs.gpr[1], right);
            assert_eq!(regs.gpr[2], 0x1234);
            assert_eq!(regs.gpr[5], sum);
            assert_eq!(regs.gpr[8] & 0xFF, u64::from(carry));
            assert_eq!(regs.gpr[9] & 0xFF, u64::from(overflow));
            assert_eq!(regs.rflags & 1, u64::from(carry));
            assert_eq!(regs.rflags >> 11 & 1, u64::from(overflow));
            assert_eq!(regs.rflags >> 6 & 1, u64::from(sum == 0));
        }
    }

    #[test]
    fn the_limit_a_store_to_code_and_a_return_end_the_chain() {
        // inc rax
        let step = |pc: u64, exit: &[u8]| {
            TestRegion::new(
                pc,
                X86_VECTOR_STATE_INACTIVE,
                &[0x48, 0xFF, 0xC0],
                0x1000,
                exit,
            )
        };
        let quiet = 0u64;
        let journaled = 1u64;
        for (exit, chain_limit, stop, steps) in [
            (&CONTINUE[..], 0, &quiet, 1),
            (&CONTINUE, 1, &quiet, 1),
            (&CONTINUE, 2, &quiet, 2),
            (&CONTINUE, 50, &quiet, 50),
            (&CONTINUE, 50, &journaled, 1),
            (&RET, 50, &quiet, 1),
        ] {
            let mut regs = GuestRegs {
                chain_limit,
                chain_stop: stop as *const u64 as u64,
                ..GuestRegs::default()
            };
            run(&[step(0x1000, exit)], &mut regs);
            assert_eq!(regs.gpr[0], steps, "limit {chain_limit}");
            assert_eq!(regs.retired_count, steps);
            assert_eq!(regs.exit_pc, 0x1000);
        }
    }

    #[test]
    fn a_vector_region_loads_and_stores_its_registers() {
        let quiet = 0u64;
        let mut modes = vec![X86_VECTOR_STATE_XMM16];
        if std::is_x86_feature_detected!("avx") {
            modes.push(X86_VECTOR_STATE_YMM16);
        }
        for mode in modes {
            for (exit, steps) in [(&CONTINUE[..], 3), (&RET, 2)] {
                let regions = [
                    // xorps xmm15, xmm15 without a claim to it
                    TestRegion::new(
                        0x1000,
                        X86_VECTOR_STATE_INACTIVE,
                        &[0x45, 0x0F, 0x57, 0xFF],
                        0x2000,
                        &CONTINUE,
                    ),
                    // movdqa xmm1, xmm15; stmxcsr [rsp - 8]; mov eax, [rsp - 8];
                    // mov rbp, 7
                    TestRegion::new(
                        0x2000,
                        mode,
                        &[
                            0x66, 0x41, 0x0F, 0x6F, 0xCF, 0x0F, 0xAE, 0x5C, 0x24, 0xF8, 0x8B, 0x44,
                            0x24, 0xF8, 0x48, 0xC7, 0xC5, 7, 0, 0, 0,
                        ],
                        0x3000,
                        exit,
                    ),
                    // stmxcsr [rsp - 8]; mov ecx, [rsp - 8]
                    TestRegion::new(
                        0x3000,
                        X86_VECTOR_STATE_INACTIVE,
                        &[0x0F, 0xAE, 0x5C, 0x24, 0xF8, 0x8B, 0x4C, 0x24, 0xF8],
                        0x4000,
                        &CONTINUE,
                    ),
                ];
                let guest_mxcsr = 0x1F80 | 3 << 13;
                let mut regs = GuestRegs {
                    chain_limit: 100,
                    chain_stop: &quiet as *const u64 as u64,
                    mxcsr: guest_mxcsr,
                    ..GuestRegs::default()
                };
                for (index, lanes) in regs.zmm.iter_mut().enumerate() {
                    *lanes = std::array::from_fn(|lane| (index * 8 + lane) as u64);
                }
                let mut expected = regs.zmm;
                let source = expected[15];
                expected[1][..2].copy_from_slice(&source[..2]);
                run(&regions, &mut regs);

                assert_eq!(regs.retired_count, steps, "mode {mode}");
                assert_eq!(regs.exit_pc, 0x1000 + 0x1000 * steps);
                assert_eq!(regs.zmm, expected, "mode {mode}");
                assert_eq!(regs.vector_active, X86_VECTOR_STATE_INACTIVE);
                assert_eq!(regs.gpr[0] as u32, guest_mxcsr);
                assert_eq!(regs.gpr[5], 7);
                assert_eq!(regs.mxcsr, guest_mxcsr);
                if steps == 3 {
                    assert_eq!(regs.gpr[1] as u32, regs.host_mxcsr);
                }
            }
        }
    }

    #[test]
    fn a_vector_region_that_the_trampoline_has_entered_returns_to_it() {
        let quiet = 0u64;
        let next = TestRegion::new(0x2000, X86_VECTOR_STATE_INACTIVE, &[], 0x3000, &CONTINUE);
        let first = TestRegion::new(0x1000, X86_VECTOR_STATE_XMM16, &[], 0x2000, &CONTINUE);
        let mut regs = GuestRegs {
            chain_limit: 100,
            chain_stop: &quiet as *const u64 as u64,
            mxcsr: 0x1F80,
            ..GuestRegs::default()
        };
        run(&[first, next], &mut regs);
        assert_eq!((regs.retired_count, regs.exit_pc), (1, 0x2000));
    }

    #[test]
    fn the_table_starts_a_chain_at_either_slot() {
        let quiet = 0u64;
        // paddq xmm1, xmm1
        let regions = [
            TestRegion::new(
                0x1000,
                X86_VECTOR_STATE_XMM16,
                &[0x66, 0x0F, 0xD4, 0xC9],
                0x2000,
                &CONTINUE,
            ),
            TestRegion::new(
                0x2000,
                X86_VECTOR_STATE_XMM16,
                &[0x66, 0x0F, 0xD4, 0xC9],
                0x3000,
                &CONTINUE,
            ),
        ];
        for (distance, guest_pc, chain_limit, steps) in [
            (0, 0x1000, 100, 2),
            (1, 0x1000, 100, 2),
            (2, 0x1000, 100, 0),
            (0, 0x2000, 100, 1),
            (0, 0x4000, 100, 0),
            (0, 0x1000, 1, 1),
            (0, 0x1000, 0, 0),
        ] {
            let table = chain_table(&regions, distance);
            let mut regs = GuestRegs {
                chain_limit,
                chain_stop: &quiet as *const u64 as u64,
                chain_table: table.as_ptr() as u64,
                exit_pc: guest_pc,
                mxcsr: 0x1F80,
                ..GuestRegs::default()
            };
            regs.zmm[1] = [3, 5, 7, 9, 11, 13, 15, 17];
            regs.gpr = std::array::from_fn(|index| index as u64);
            let gpr = regs.gpr;
            // SAFETY: as in `run`. The regions use SSE2 only.
            unsafe { enter_x86_chain(&mut regs) };

            let case = format!("distance {distance}, {guest_pc:#x}, limit {chain_limit}");
            assert_eq!(regs.retired_count, steps, "{case}");
            assert_eq!(regs.exit_pc, guest_pc + 0x1000 * steps, "{case}");
            assert_eq!(regs.zmm[1], [3 << steps, 5 << steps, 7, 9, 11, 13, 15, 17]);
            assert_eq!(regs.gpr, gpr, "{case}");
        }
    }

    /// KMOVW stores the low 16 bits of an opmask, as in the entry trampoline.
    #[test]
    fn a_region_with_zmm_registers_loads_and_stores_the_opmasks_as_well() {
        let quiet = 0u64;
        for (mode, is_available) in [
            (
                X86_VECTOR_STATE_K16,
                std::is_x86_feature_detected!("avx512f"),
            ),
            (
                X86_VECTOR_STATE_K64,
                std::is_x86_feature_detected!("avx512bw"),
            ),
        ] {
            let regions = [
                // vpxord zmm31, zmm31, zmm31; kxorw k7, k7, k7 without a claim
                // to them
                TestRegion::new(
                    0x1000,
                    X86_VECTOR_STATE_INACTIVE,
                    &[0x62, 0x01, 0x05, 0x40, 0xEF, 0xFF, 0xC5, 0xC4, 0x47, 0xFF],
                    0x2000,
                    &CONTINUE,
                ),
                // vmovdqa64 zmm3, zmm31; kmovw k1, k7
                TestRegion::new(
                    0x2000,
                    mode,
                    &[0x62, 0x91, 0xFD, 0x48, 0x6F, 0xDF, 0xC5, 0xF8, 0x90, 0xCF],
                    0x3000,
                    &CONTINUE,
                ),
                TestRegion::new(0x3000, X86_VECTOR_STATE_INACTIVE, &[], 0x4000, &CONTINUE),
            ];
            if !is_available {
                chain_table(&regions, 0);
                continue;
            }
            let mut regs = GuestRegs {
                chain_limit: 100,
                chain_stop: &quiet as *const u64 as u64,
                mxcsr: 0x1F80,
                ..GuestRegs::default()
            };
            for (index, lanes) in regs.zmm.iter_mut().enumerate() {
                *lanes = std::array::from_fn(|lane| (index * 8 + lane) as u64);
            }
            regs.k = std::array::from_fn(|index| 0x1357_9BDF_0246_8ACE << index);
            let (mut vectors, mut opmasks) = (regs.zmm, regs.k);
            vectors[3] = vectors[31];
            let upper = if mode == X86_VECTOR_STATE_K16 {
                opmasks[1] & !0xFFFF
            } else {
                0
            };
            opmasks[1] = upper | (opmasks[7] & 0xFFFF);
            run(&regions, &mut regs);

            assert_eq!(regs.exit_pc, 0x4000, "mode {mode}");
            assert_eq!(regs.zmm, vectors, "mode {mode}");
            assert_eq!(regs.k, opmasks, "mode {mode}");
            assert_eq!(regs.vector_active, X86_VECTOR_STATE_INACTIVE);
        }
    }
}
