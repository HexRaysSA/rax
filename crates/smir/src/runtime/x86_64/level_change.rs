//! SYSCALL, SYSRET and IRETQ between two regions.
//!
//! Each of these instructions has an entry in `GuestRegs::chain_table`, like a
//! region. A region that ends in front of one continues in a routine of this
//! module, which has the words of `chain` on the host stack. The routine calls
//! `GuestRegs::level_change_fn` with the registers that a function of the System
//! V ABI can change in the state. This function selects the table of the new
//! privilege level, and the routine continues in the region that the table has
//! for the new RIP. It returns to the trampoline if the function asks for that.

use std::mem::offset_of;

use super::GuestRegs;
use super::chain::{released_x86_mxcsr_address, unlinked_x86_address};
use crate::abi::x86_64::{X86ChainEntry, X86LevelChange};

macro_rules! x86_level_changes {
    ($syscall:literal, $sysret:literal, $iretq:literal, $continue:literal) => {
        core::arch::global_asm!(
            ".text",
            ".p2align 4",
            $syscall,
            "push rax",
            "mov eax, {syscall}",
            "jmp 2f",
            ".p2align 4",
            $sysret,
            "push rax",
            "mov eax, {sysret}",
            "jmp 2f",
            ".p2align 4",
            $iretq,
            "push rax",
            "mov eax, {iretq}",
            // Below are the guest RAX and the words of the region. No
            // instruction in front of PUSHFQ changes a flag.
            "2:",
            "push rdi",
            "mov rdi, [rsp + 32]", // state
            "mov [rdi + 8], rcx",
            "mov [rdi + 16], rdx",
            "mov [rdi + 48], rsi",
            "pop qword ptr [rdi + 56]",
            "mov [rdi + 64], r8",
            "mov [rdi + 72], r9",
            "mov [rdi + 80], r10",
            "mov [rdi + 88], r11",
            "pop qword ptr [rdi]",
            "mov edx, eax",
            "pushfq",
            "pop rax",
            // DF is up to date in the state.
            "and eax, 0x8D5", // CF, PF, AF, ZF, SF and OF
            "mov rcx, [rdi + {rflags}]",
            "and rcx, -0x8D6",
            "or rcx, rax",
            "mov [rdi + {rflags}], rcx",
            "mov rsi, [rsp + 32]", // the guest PC in place of `region_address`
            "sub rsp, 8",
            "cld",
            "call [rdi + {level_change_fn}]",
            "add rsp, 8",
            "mov rdi, [rsp + 16]",
            // Restore the registers and the flags. RDX tells whether to go on.
            "mov rdx, rax",
            "mov rax, [rdi + {rflags}]",
            "bt eax, 10",
            "jnc 3f",
            "std",
            "3:",
            "mov ecx, eax",
            "shr ecx, 11",
            "and ecx, 1",
            "mov r8, [rdi + 64]",
            "mov r9, [rdi + 72]",
            "mov r10, [rdi + 80]",
            "mov r11, [rdi + 88]",
            "mov rsi, [rdi + 48]",
            "test rdx, rdx",
            "mov rdx, [rdi + 16]",
            "jz 4f",
            "mov ah, al",
            "mov al, cl",
            "add al, 127", // OF
            "sahf",
            "mov rcx, [rdi + 8]",
            "mov rax, [rdi]",
            "mov rdi, [rdi + 56]",
            $continue,
            "4:",
            "mov ah, al",
            "mov al, cl",
            "add al, 127",
            "sahf",
            "mov rcx, [rdi + 8]",
            "mov rax, [rdi]",
            "mov rdi, [rdi + 56]",
            "ret",
            syscall = const X86LevelChange::Syscall as u64,
            sysret = const X86LevelChange::Sysret as u64,
            iretq = const X86LevelChange::Iretq as u64,
            rflags = const offset_of!(GuestRegs, rflags),
            level_change_fn = const offset_of!(GuestRegs, level_change_fn),
        );
    };
}

#[cfg(target_vendor = "apple")]
x86_level_changes!(
    ".globl _rax_smir_level_syscall\n_rax_smir_level_syscall:",
    ".globl _rax_smir_level_sysret\n_rax_smir_level_sysret:",
    ".globl _rax_smir_level_iretq\n_rax_smir_level_iretq:",
    "jmp _rax_smir_chain"
);

#[cfg(not(target_vendor = "apple"))]
x86_level_changes!(
    ".globl rax_smir_level_syscall\nrax_smir_level_syscall:",
    ".globl rax_smir_level_sysret\nrax_smir_level_sysret:",
    ".globl rax_smir_level_iretq\nrax_smir_level_iretq:",
    "jmp rax_smir_chain"
);

// Regions enter these with the stack layout of `chain`. Rust uses their
// addresses.
unsafe extern "sysv64" {
    fn rax_smir_level_syscall();
    fn rax_smir_level_sysret();
    fn rax_smir_level_iretq();
}

/// Entry of `GuestRegs::chain_table` for the instruction `change` at `guest_pc`.
/// While the table has it, `GuestRegs::level_change_fn` must be an
/// [`X86LevelChangeFn`](crate::abi::x86_64::X86LevelChangeFn).
pub fn x86_level_change_entry(change: X86LevelChange, guest_pc: u64) -> X86ChainEntry {
    let routine = match change {
        X86LevelChange::Syscall => rax_smir_level_syscall as *const (),
        X86LevelChange::Sysret => rax_smir_level_sysret as *const (),
        X86LevelChange::Iretq => rax_smir_level_iretq as *const (),
    };
    X86ChainEntry {
        guest_pc,
        host_address: routine as u64,
        region_address: guest_pc,
        linked_address: unlinked_x86_address(),
        mxcsr_address: released_x86_mxcsr_address(),
    }
}

#[cfg(test)]
mod tests {
    use super::super::enter_x86_chain;
    use super::*;
    use crate::abi::x86_64::{X86_CHAIN_ENTRIES, x86_chain_slot};

    const PC: u64 = 0x40_1000;
    const TARGET: u64 = 0xFFFF_FFFF_8123_4560;
    const CF: u64 = 1;
    const ZF: u64 = 1 << 6;
    const DF: u64 = 1 << 10;
    const OF: u64 = 1 << 11;

    /// What [`change_level`] does and what it has seen.
    struct Kernel {
        /// Entries of the new level.
        table: Vec<X86ChainEntry>,
        flags: u64,
        answers: Vec<u64>,
        seen: Vec<(u64, u64)>,
    }

    fn table(entries: &[X86ChainEntry]) -> Vec<X86ChainEntry> {
        let mut table = vec![X86ChainEntry::EMPTY; X86_CHAIN_ENTRIES];
        for entry in entries {
            table[x86_chain_slot(entry.guest_pc)] = *entry;
        }
        table
    }

    unsafe extern "sysv64" fn change_level(
        state: *mut GuestRegs,
        guest_pc: u64,
        change: u64,
    ) -> u64 {
        let host_flags: u64;
        let stack: u64;
        // SAFETY: this reads the flags through the host stack.
        unsafe { core::arch::asm!("pushfq", "pop {}", out(reg) host_flags) };
        // SAFETY: this only reads the stack pointer.
        unsafe { core::arch::asm!("mov {}, rsp", out(reg) stack) };
        assert_eq!(host_flags & DF, 0);
        // The compiler keeps this alignment in every frame.
        assert_eq!(stack % 16, 0);
        // SAFETY: `run` owns the state and its kernel.
        let state = unsafe { &mut *state };
        // SAFETY: as above.
        let kernel = unsafe { &mut *(state.ctx as *mut Kernel) };
        kernel.seen.push((guest_pc, change));
        state.exit_pc = TARGET + kernel.seen.len() as u64 - 1;
        state.retired_count += 1;
        state.chain_table = kernel.table.as_ptr() as u64;
        // Whatever the caller does not save must come from the state.
        for register in [0, 1, 2, 6, 7, 8, 9, 10, 11] {
            state.gpr[register] += 0x100;
        }
        state.rflags = kernel.flags;
        // SAFETY: the clobbers name every register that this writes.
        unsafe {
            core::arch::asm!(
                "xor ecx, ecx", "xor edx, edx", "xor esi, esi", "xor r8d, r8d", "xor r9d, r9d",
                "xor r10d, r10d", "xor r11d, r11d",
                out("rcx") _, out("rdx") _, out("rsi") _, out("r8") _, out("r9") _, out("r10") _,
                out("r11") _,
            );
        }
        kernel.answers[kernel.seen.len() - 1]
    }

    /// Start at `PC`, whose entry is `change`.
    fn run(change: X86LevelChange, flags: [u64; 2], kernel: &mut Kernel) -> GuestRegs {
        let quiet = 0u64;
        let user = table(&[x86_level_change_entry(change, PC)]);
        kernel.flags = flags[1];
        let mut regs = GuestRegs {
            chain_limit: 100,
            chain_stop: &quiet as *const u64 as u64,
            chain_table: user.as_ptr() as u64,
            exit_pc: PC,
            rflags: flags[0] | 2,
            ctx: std::ptr::from_mut(kernel) as u64,
            level_change_fn: change_level as *const () as u64,
            ..GuestRegs::default()
        };
        regs.gpr = std::array::from_fn(|index| 0x1000 + index as u64);
        // SAFETY: the tables have only entries of this module, whose function
        // is `change_level`. All of it lives until the call returns.
        unsafe { enter_x86_chain(&mut regs) };
        regs
    }

    #[test]
    fn the_function_gets_the_registers_and_changes_them() {
        for change in X86LevelChange::ALL {
            for flags in [[CF | OF, ZF], [ZF | DF, CF | OF], [0, OF | DF], [DF, 0]] {
                for answer in [0, 1] {
                    let mut kernel = Kernel {
                        table: table(&[]),
                        flags: 0,
                        answers: vec![answer],
                        seen: Vec::new(),
                    };
                    let regs = run(change, flags, &mut kernel);
                    let case = format!("{change:?} {flags:x?} {answer}");
                    assert_eq!(kernel.seen, [(PC, change as u64)], "{case}");
                    assert_eq!((regs.exit_pc, regs.retired_count), (TARGET, 1), "{case}");
                    assert_eq!(regs.rflags & 0xCD5, flags[1], "{case}");
                    for (index, value) in regs.gpr.into_iter().enumerate() {
                        let is_changed = matches!(index, 0..=2 | 6..=11);
                        let added = if is_changed { 0x100 } else { 0 };
                        assert_eq!(value, 0x1000 + index as u64 + added, "{case} {index}");
                    }
                }
            }
        }
    }

    /// The kernel returns at once, and its instruction has an entry in the table
    /// of the other level. The second answer ends the chain.
    #[test]
    fn the_next_entry_comes_from_the_table_of_the_new_level() {
        for (first, seen) in [
            (1, vec![(PC, 0), (TARGET, 2), (TARGET + 1, 1)]),
            (0, vec![(PC, 0)]),
        ] {
            let mut kernel = Kernel {
                table: table(&[
                    x86_level_change_entry(X86LevelChange::Iretq, TARGET),
                    x86_level_change_entry(X86LevelChange::Sysret, TARGET + 1),
                ]),
                flags: 0,
                answers: vec![first, 1, 0],
                seen: Vec::new(),
            };
            let regs = run(X86LevelChange::Syscall, [CF, ZF], &mut kernel);
            assert_eq!(kernel.seen, seen);
            assert_eq!(regs.retired_count, seen.len() as u64);
            assert_eq!(regs.exit_pc, TARGET + seen.len() as u64 - 1);
            assert_eq!(regs.rflags & 0xCD5, ZF);
        }
    }
}
