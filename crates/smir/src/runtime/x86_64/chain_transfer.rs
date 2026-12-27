//! CALL, RET and exits of a region that continue in another one.
//!
//! These routines do the work of a transfer and of the lookup in `chain`
//! together, so that the guest flags and three registers are saved once. A
//! region calls them through the words that the entry trampoline stores above
//! its state pointer (see `abi::x86_64::chain_site`). The words at the return
//! address are the operands. The routines release the frame of the region and
//! either continue in the next one or return to the trampoline. The region has
//! no vector register of the guest in a host register.
//!
//! The routine for a computed target has no operands. The region jumps to it
//! with the target and the count in registers, and has saved the other values
//! that the routine changes.
//!
//! CALL and RET access the guest stack through the inline TLB, and call the
//! memory helper of the region without an entry there. A refused access leaves
//! the region at the instruction, with nothing changed.

use std::mem::offset_of;

use super::GuestRegs;
use crate::abi::x86_64::{
    X86_CHAIN_SLOT_FACTOR, X86_CHAIN_SLOT_SHIFT, X86ChainEntry, X86ChainedCall, X86ChainedReturn,
};

// The lookups scale a slot by 3 * 8 bytes.
const _: () = {
    assert!(size_of::<X86ChainEntry>() == 24);
    assert!(offset_of!(X86ChainEntry, guest_pc) == 0);
    assert!(offset_of!(X86ChainedCall, target) == 0);
    assert!(offset_of!(X86ChainedReturn, guest_pc) == 0);
    assert!(offset_of!(X86ChainedCall, retired) == offset_of!(X86ChainedReturn, retired));
};

/// Save what the routine changes. Upwards from RSP are the guest RSI and RCX,
/// the status flags, the guest RAX and the address of the operands. RCX is the
/// state pointer behind this.
macro_rules! enter {
    () => {
        "
        push rax
        lahf
        seto al
        push rax
        push rcx
        push rsi
        mov rcx, [rbp + 24]
        "
    };
}

/// Restore the registers and flags and release the frame of the region. `$last`
/// is the register that was saved last.
macro_rules! leave {
    () => {
        leave!("rsi")
    };
    ($last:literal) => {
        concat!(
            concat!("pop ", $last, "\n"),
            "
            pop rcx
            pop rax
            add al, 127
            sahf
            pop rax
            mov rsp, rbp
            pop rbp
            "
        )
    };
}

/// Continue in the region of the entry at `$entry`. `$free` is a free register.
macro_rules! continue_at {
    ($entry:literal, $free:literal) => {
        continue_at!($entry, $free, "rsi")
    };
    ($entry:literal, $free:literal, $last:literal) => {
        concat!(
            concat!("mov ", $free, ", [", $entry, " + {host_address}]\n"),
            concat!("mov [rbp + 16], ", $free, "\n"),
            concat!("mov ", $free, ", [", $entry, " + {region_address}]\n"),
            concat!("mov [rbp + 40], ", $free, "\n"),
            leave!($last),
            "jmp [rsp + 8]\n",
        )
    };
}

/// Continue at the valid target in RDX, with the guest RDX and RCX, the status
/// flags and the guest RAX on the stack. RAX is the state pointer and RCX the
/// number of completed instructions.
macro_rules! chained_jump {
    () => {
        concat!(
            "
            add rcx, [rax + {retired_count}]
            mov [rax + {retired_count}], rcx
            cmp rcx, [rax + {chain_limit}]
            jae 3f
            mov rcx, [rax + {chain_stop}]
            cmp qword ptr [rcx], 0
            jne 3f
            imul ecx, edx, {slot_factor}
            shr ecx, {slot_shift}
            lea rcx, [rcx + 2*rcx]
            mov rax, [rax + {chain_table}]
            lea rcx, [rax + 8*rcx]
            cmp rdx, [rcx]
            jne 4f
            2:
            ",
            continue_at!("rcx", "rdx", "rdx"),
            "
            4:
            add rcx, {entry_size}
            cmp rdx, [rcx]
            je 2b
            mov rax, [rbp + 24]
            3:
            mov [rax + {exit_pc}], rdx
            ",
            leave!("rdx"),
            "ret\n",
        )
    };
}

/// Count the instructions of the operands at RAX and continue at their target.
/// RCX is the state pointer.
macro_rules! continue_at_target {
    () => {
        concat!(
            "
            mov esi, [rax + {retired}]
            add rsi, [rcx + {retired_count}]
            mov [rcx + {retired_count}], rsi
            cmp rsi, [rcx + {chain_limit}]
            jae 3f
            mov rsi, [rcx + {chain_stop}]
            cmp qword ptr [rsi], 0
            jne 3f
            mov esi, [rax + {slot_offset}]
            add rsi, [rcx + {chain_table}]
            mov rax, [rax]
            cmp rax, [rsi]
            jne 4f
            2:
            ",
            continue_at!("rsi", "rax"),
            "
            4:
            add rsi, {entry_size}
            cmp rax, [rsi]
            je 2b
            jmp 5f
            3:
            mov rax, [rax]
            5:
            mov [rcx + {exit_pc}], rax
            ",
            leave!(),
            "ret\n",
        )
    };
}

/// Translate the `$size` bytes at RSI with the table at `$table` of the state
/// in RCX, as the inline accesses of a region do. RSI is the host address
/// behind this. Without an entry, RSI stays as it is and the code continues at
/// `6`. RAX and RCX change.
macro_rules! translate {
    ($table:literal, $size:literal) => {
        concat!(
            "
            mov eax, esi
            shr eax, 8
            and eax, 0x3FF0
            ",
            concat!("add rax, [rcx + ", $table, "]\n"),
            concat!("lea rcx, [rsi + ", $size, " - 1]\n"),
            "
            and rcx, -4096
            cmp rcx, [rax]
            jne 6f
            add rsi, [rax + 8]
            "
        )
    };
}

/// Call the helper at `$function` of the state in RCX. `$arguments` sets RDX
/// and RCX, and can use the state in R8. RSI is the guest address. ZF tells
/// behind this that `$accepted` was zero. RAX is the result.
macro_rules! call_helper {
    ($function:literal, $arguments:expr, $accepted:literal) => {
        concat!(
            "
            push rdx
            push rdi
            push r8
            push r9
            push r10
            push r11
            push rbx
            pushfq
            mov rbx, rsp
            and rsp, -16
            cld
            mov r8, rcx
            mov rdi, [r8 + {ctx}]
            ",
            $arguments,
            concat!("\ncall [r8 + ", $function, "]\n"),
            "
            mov rsp, rbx
            popfq
            ",
            concat!("test ", $accepted, ", ", $accepted, "\n"),
            "
            pop rbx
            pop r11
            pop r10
            pop r9
            pop r8
            pop rdi
            pop rdx
            "
        )
    };
}

/// Leave the region at the instruction, whose access the helper has refused.
/// `$guest_pc` is the place of its PC in the operands.
macro_rules! refuse {
    ($guest_pc:literal) => {
        concat!(
            "
            mov rcx, [rbp + 24]
            mov rsi, [rsp + 32]
            mov eax, [rsi + {retired}]
            dec rax
            add [rcx + {retired_count}], rax
            ",
            concat!("mov rax, [rsi + ", $guest_pc, "]\n"),
            "mov [rcx + {exit_pc}], rax\n",
            leave!(),
            "ret\n",
        )
    };
}

/// Add `$size` to the guest RSP of the state in RCX, or subtract it. `$pointer`
/// is the width.
macro_rules! move_guest_rsp {
    ($operation:literal, $pointer:literal, $size:literal) => {
        concat!(
            $operation,
            " ",
            $pointer,
            " ptr [rcx + {guest_rsp}], ",
            $size,
            "\n"
        )
    };
}

/// CALL with operands of `$size` bytes. `$address` and `$value` are RSI and RCX
/// in this width.
macro_rules! chained_call {
    ($size:literal, $pointer:literal, $address:literal, $value:literal) => {
        concat!(
            enter!(),
            concat!("mov ", $address, ", [rcx + {guest_rsp}]\n"),
            concat!("add ", $address, ", -", $size, "\n"),
            translate!("{write_tlb}", $size),
            "
            mov rax, [rsp + 32]
            mov rcx, [rax + {return_pc}]
            ",
            concat!("mov [rsi], ", $value, "\n"),
            "
            7:
            mov rcx, [rbp + 24]
            ",
            move_guest_rsp!("sub", $pointer, $size),
            continue_at_target!(),
            "
            6:
            mov rcx, [rbp + 24]
            mov rax, [rsp + 32]
            ",
            call_helper!(
                "{store_fn}",
                concat!("mov rdx, [rax + {return_pc}]\nmov ecx, ", $size),
                "rax"
            ),
            "
            mov rax, [rsp + 32]
            jne 7b
            ",
            refuse!("{call_pc}"),
        )
    };
}

/// RET with operands of `$size` bytes. `$address` is RSI in this width.
/// `$check` jumps to `9` if the target in RSI is not canonical or not within the
/// limit of CS. It can use RAX and the state in RCX. No region of the table
/// starts at such an address.
macro_rules! chained_return {
    ($size:literal, $pointer:literal, $address:literal, $check:expr) => {
        concat!(
            enter!(),
            concat!("mov ", $address, ", [rcx + {guest_rsp}]\n"),
            translate!("{read_tlb}", $size),
            concat!("mov ", $address, ", [rsi]\n"),
            "
            7:
            mov rcx, [rbp + 24]
            mov rax, [rsp + 32]
            mov eax, [rax + {retired}]
            add rax, [rcx + {retired_count}]
            mov [rcx + {retired_count}], rax
            cmp rax, [rcx + {chain_limit}]
            jae 3f
            mov rax, [rcx + {chain_stop}]
            cmp qword ptr [rax], 0
            jne 3f
            imul eax, esi, {slot_factor}
            shr eax, {slot_shift}
            lea rax, [rax + 2*rax]
            mov rcx, [rcx + {chain_table}]
            lea rax, [rcx + 8*rax]
            cmp rsi, [rax]
            jne 4f
            2:
            mov rcx, [rbp + 24]
            ",
            move_guest_rsp!("add", $pointer, $size),
            continue_at!("rax", "rcx"),
            "
            4:
            add rax, {entry_size}
            cmp rsi, [rax]
            je 2b
            mov rcx, [rbp + 24]
            3:
            ",
            $check,
            move_guest_rsp!("add", $pointer, $size),
            "mov [rcx + {exit_pc}], rsi\n",
            leave!(),
            "
            ret
            9:
            dec qword ptr [rcx + {retired_count}]
            mov rsi, [rsp + 32]
            mov rsi, [rsi]
            mov [rcx + {exit_pc}], rsi
            ",
            leave!(),
            "
            ret
            6:
            mov rcx, [rbp + 24]
            ",
            call_helper!(
                "{load_fn}",
                concat!("mov edx, ", $size, "\nxor ecx, ecx"),
                "rdx"
            ),
            "
            mov rsi, rax
            jne 7b
            ",
            refuse!("0"),
        )
    };
}

/// Bits 63:47 of a canonical address are equal, or bits 63:56 with CR4.LA57.
macro_rules! canonical {
    () => {
        "
        mov rax, rsi
        sar rax, 47
        test dword ptr [rcx + {cr4}], 0x1000
        jz 8f
        sar rax, 9
        8:
        inc rax
        cmp rax, 1
        ja 9f
        "
    };
}

macro_rules! x86_chained_transfers {
    ($exit:literal, $call:literal, $ret:literal, $call32:literal, $ret32:literal, $jump:literal) => {
        core::arch::global_asm!(
            ".text",
            ".p2align 4",
            $exit,
            enter!(),
            "mov rax, [rsp + 32]",
            continue_at_target!(),
            ".p2align 4",
            $call,
            chained_call!("8", "qword", "rsi", "rcx"),
            ".p2align 4",
            $ret,
            chained_return!("8", "qword", "rsi", canonical!()),
            ".p2align 4",
            $call32,
            chained_call!("4", "dword", "esi", "ecx"),
            ".p2align 4",
            $ret32,
            chained_return!(
                "4",
                "dword",
                "esi",
                "cmp rsi, [rcx + {near_target_limit}]\nja 9f\n"
            ),
            ".p2align 4",
            $jump,
            chained_jump!(),
            guest_rsp = const 4 * 8,
            exit_pc = const offset_of!(GuestRegs, exit_pc),
            retired_count = const offset_of!(GuestRegs, retired_count),
            chain_limit = const offset_of!(GuestRegs, chain_limit),
            chain_stop = const offset_of!(GuestRegs, chain_stop),
            chain_table = const offset_of!(GuestRegs, chain_table),
            read_tlb = const offset_of!(GuestRegs, jit_read_tlb),
            write_tlb = const offset_of!(GuestRegs, jit_write_tlb),
            ctx = const offset_of!(GuestRegs, ctx),
            load_fn = const offset_of!(GuestRegs, load_fn),
            store_fn = const offset_of!(GuestRegs, store_fn),
            cr4 = const offset_of!(GuestRegs, cr4),
            near_target_limit = const offset_of!(GuestRegs, near_target_limit),
            retired = const offset_of!(X86ChainedCall, retired),
            slot_offset = const offset_of!(X86ChainedCall, slot_offset),
            call_pc = const offset_of!(X86ChainedCall, guest_pc),
            return_pc = const offset_of!(X86ChainedCall, return_pc),
            slot_factor = const X86_CHAIN_SLOT_FACTOR as i32,
            slot_shift = const X86_CHAIN_SLOT_SHIFT,
            entry_size = const size_of::<X86ChainEntry>(),
            host_address = const offset_of!(X86ChainEntry, host_address),
            region_address = const offset_of!(X86ChainEntry, region_address),
        );
    };
}

#[cfg(target_vendor = "apple")]
x86_chained_transfers!(
    ".globl _rax_smir_chained_exit\n_rax_smir_chained_exit:",
    ".globl _rax_smir_chained_call\n_rax_smir_chained_call:",
    ".globl _rax_smir_chained_return\n_rax_smir_chained_return:",
    ".globl _rax_smir_chained_call32\n_rax_smir_chained_call32:",
    ".globl _rax_smir_chained_return32\n_rax_smir_chained_return32:",
    ".globl _rax_smir_chained_jump\n_rax_smir_chained_jump:"
);

#[cfg(not(target_vendor = "apple"))]
x86_chained_transfers!(
    ".globl rax_smir_chained_exit\nrax_smir_chained_exit:",
    ".globl rax_smir_chained_call\nrax_smir_chained_call:",
    ".globl rax_smir_chained_return\nrax_smir_chained_return:",
    ".globl rax_smir_chained_call32\nrax_smir_chained_call32:",
    ".globl rax_smir_chained_return32\nrax_smir_chained_return32:",
    ".globl rax_smir_chained_jump\nrax_smir_chained_jump:"
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::x86_64::{
        X86_CHAIN_ENTRIES, X86_CHAINED_CALL_AT_RBP, X86_CHAINED_CALL32_AT_RBP,
        X86_CHAINED_EXIT_AT_RBP, X86_CHAINED_JUMP_AT_RBP, X86_CHAINED_RETURN_AT_RBP,
        X86_CHAINED_RETURN32_AT_RBP, x86_chain_slot, x86_chain_slot_offset,
    };
    use crate::runtime::executable_memory::ExecutableMemory;

    const PAGE: u64 = 0x1000;
    /// First of two guest pages. The inline tables have only this one.
    const BASE: u64 = 0x7654_3000;
    const PC: u64 = 0x40_1000;
    const TARGET: u64 = 0x40_2345;
    const CF: u64 = 1;
    const ZF: u64 = 1 << 6;
    const DF: u64 = 1 << 10;
    const OF: u64 = 1 << 11;
    /// RAX behind the second region.
    const CONTINUED: u64 = 77;

    #[repr(C)]
    struct Loaded {
        value: u64,
        accepted: u64,
    }

    struct Machine {
        memory: Vec<u8>,
        accesses: usize,
        refuses: bool,
        quiet: u64,
    }

    impl Machine {
        fn new() -> Box<Self> {
            Box::new(Self {
                memory: vec![0; 2 * PAGE as usize],
                accesses: 0,
                refuses: false,
                quiet: 0,
            })
        }

        /// Bytes of an access of a helper, whose code expects DF = 0.
        fn access(&mut self, address: u64, size: u64) -> Option<&mut [u8]> {
            let flags: u64;
            // SAFETY: this reads the flags through the host stack.
            unsafe { core::arch::asm!("pushfq", "pop {}", out(reg) flags) };
            assert_eq!(flags & DF, 0);
            self.accesses += 1;
            let start = (address - BASE) as usize;
            (!self.refuses).then(|| &mut self.memory[start..][..size as usize])
        }

        fn word(&self, address: u64) -> u64 {
            let start = (address - BASE) as usize;
            u64::from_le_bytes(self.memory[start..][..8].try_into().unwrap())
        }
    }

    unsafe extern "sysv64" fn load(
        machine: *mut Machine,
        address: u64,
        size: u64,
        signed: u64,
    ) -> Loaded {
        assert_eq!(signed, 0);
        // SAFETY: `run` passes its live machine as the context.
        let bytes = unsafe { (*machine).access(address, size) };
        let mut value = [0; 8];
        let accepted = bytes.is_some();
        if let Some(bytes) = bytes {
            value[..bytes.len()].copy_from_slice(bytes);
        }
        Loaded {
            value: u64::from_le_bytes(value),
            accepted: accepted.into(),
        }
    }

    unsafe extern "sysv64" fn store(
        machine: *mut Machine,
        address: u64,
        value: u64,
        size: u64,
    ) -> u64 {
        // SAFETY: as in `load`.
        let bytes = unsafe { (*machine).access(address, size) };
        let accepted = bytes.is_some();
        if let Some(bytes) = bytes {
            bytes.copy_from_slice(&value.to_le_bytes()[..size as usize]);
        }
        accepted.into()
    }

    /// Region that only calls the routine at `routine` from its frame pointer.
    fn region(routine: i32, operands: &[u8]) -> ExecutableMemory {
        let mut code = vec![
            0x55, // push rbp
            0x48, 0x89, 0xE5, // mov rbp, rsp
            0x48, 0x8D, 0x64, 0x24, 0xD8, // lea rsp, [rsp - 40]
            0xFF, 0x55, // call [rbp + disp8]
        ];
        code.push(i8::try_from(routine).unwrap() as u8);
        code.extend_from_slice(operands);
        ExecutableMemory::new(&code).unwrap()
    }

    fn call_operands(call: X86ChainedCall) -> Vec<u8> {
        let mut bytes = call.target.to_le_bytes().to_vec();
        bytes.extend_from_slice(&call.retired.to_le_bytes());
        bytes.extend_from_slice(&call.slot_offset.to_le_bytes());
        bytes.extend_from_slice(&call.guest_pc.to_le_bytes());
        bytes.extend_from_slice(&call.return_pc.to_le_bytes());
        bytes
    }

    fn return_operands(retired: u32) -> Vec<u8> {
        let mut bytes = PC.to_le_bytes().to_vec();
        bytes.extend_from_slice(&retired.to_le_bytes());
        bytes
    }

    /// What prevents the next region from following at once.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Table {
        FirstSlot,
        SecondSlot,
        NoEntry,
        AtLimit,
        Stopped,
        Off,
    }

    const TABLES: [Table; 6] = [
        Table::FirstSlot,
        Table::SecondSlot,
        Table::NoEntry,
        Table::AtLimit,
        Table::Stopped,
        Table::Off,
    ];

    /// Run `region` with 100 completed instructions. The region behind it, at
    /// `TARGET`, sets EAX and returns to the trampoline.
    fn run(region: &ExecutableMemory, machine: &mut Machine, regs: &mut GuestRegs, table: Table) {
        // mov eax, 77; ret
        let next = ExecutableMemory::new(&[0xB8, CONTINUED as u8, 0, 0, 0, 0xC3]).unwrap();
        let mut entries = vec![X86ChainEntry::EMPTY; X86_CHAIN_ENTRIES];
        let slot = x86_chain_slot(TARGET) + usize::from(table == Table::SecondSlot);
        if table != Table::NoEntry {
            entries[slot] = next.x86_chain_entry(TARGET, 0, 0).unwrap();
        }
        regs.retired_count = 100;
        machine.quiet = u64::from(table == Table::Stopped);
        if table != Table::Off {
            regs.chain_table = entries.as_ptr() as u64;
            regs.chain_stop = &raw const machine.quiet as u64;
            regs.chain_limit = if table == Table::AtLimit { 103 } else { 104 };
        }
        regs.ctx = &raw mut *machine as u64;
        regs.load_fn = load as *const () as u64;
        regs.store_fn = store as *const () as u64;
        // SAFETY: the regions keep the rules of the trampoline, and the table,
        // the machine and the code live until the call returns.
        unsafe { region.run_x86_64(0, regs) };
    }

    fn state(guest_rsp: u64) -> GuestRegs {
        let mut regs = GuestRegs {
            rflags: 2 | CF | ZF | DF | OF,
            ..GuestRegs::default()
        };
        regs.gpr = std::array::from_fn(|index| 0xF0F0_0000_0000_0000 | index as u64);
        regs.gpr[4] = guest_rsp;
        regs
    }

    /// Inline table with the page at `BASE`.
    fn inline_table(machine: &Machine) -> Vec<[u64; 2]> {
        let mut table = vec![[u64::MAX, 0]; 1024];
        let host = machine.memory.as_ptr() as u64;
        table[(BASE >> 12) as usize & 0x3FF] = [BASE, host.wrapping_sub(BASE)];
        table
    }

    /// Compare the state behind a completed transfer to `TARGET`, which counts
    /// three instructions.
    fn assert_transferred(regs: &GuestRegs, before: &GuestRegs, guest_rsp: u64, table: Table) {
        let continues = matches!(table, Table::FirstSlot | Table::SecondSlot);
        let mut gpr = before.gpr;
        gpr[4] = guest_rsp;
        if continues {
            gpr[0] = CONTINUED;
        }
        assert_eq!(regs.gpr, gpr, "{table:?}");
        assert_eq!(regs.retired_count, 103, "{table:?}");
        // The next region has no exit that would set the PC.
        let exit_pc = if continues { 0 } else { TARGET };
        assert_eq!(regs.exit_pc, exit_pc, "{table:?}");
        assert_eq!(regs.rflags, before.rflags, "{table:?}");
    }

    /// Compare the state behind a transfer that has not completed, with two
    /// instructions in front of it.
    fn assert_refused(regs: &GuestRegs, before: &GuestRegs) {
        assert_eq!(regs.gpr, before.gpr);
        assert_eq!(regs.retired_count, 102);
        assert_eq!(regs.exit_pc, PC);
        assert_eq!(regs.rflags, before.rflags);
    }

    #[test]
    fn an_exit_continues_with_every_register_and_flag() {
        let operands = call_operands(X86ChainedCall {
            target: TARGET,
            retired: 3,
            slot_offset: x86_chain_slot_offset(TARGET),
            guest_pc: PC,
            return_pc: 0,
        });
        let region = region(X86_CHAINED_EXIT_AT_RBP, &operands[..16]);
        for table in TABLES {
            let mut machine = Machine::new();
            let before = state(0x1234);
            let mut regs = before;
            run(&region, &mut machine, &mut regs, table);
            assert_transferred(&regs, &before, 0x1234, table);
            assert_eq!(machine.accesses, 0);
        }
    }

    #[test]
    fn a_jump_continues_at_a_computed_target() {
        let mut code = vec![
            0x55, // push rbp
            0x48, 0x89, 0xE5, // mov rbp, rsp
            0x48, 0x8D, 0x64, 0x24, 0xD8, // lea rsp, [rsp - 40]
            0x50, // push rax
            0x9F, // lahf
            0x0F, 0x90, 0xC0, // seto al
            0x50, 0x51, 0x52, // push rax; push rcx; push rdx
            0x48, 0x8B, 0x45, 0x18, // mov rax, [rbp + 24]
            0xB9, 3, 0, 0, 0,    // mov ecx, 3
            0xBA, // mov edx, imm32
        ];
        code.extend((TARGET as u32).to_le_bytes());
        code.extend([0xFF, 0x65, X86_CHAINED_JUMP_AT_RBP as u8]); // jmp [rbp + disp8]
        let region = ExecutableMemory::new(&code).unwrap();
        for table in TABLES {
            let mut machine = Machine::new();
            let before = state(0x1234);
            let mut regs = before;
            run(&region, &mut machine, &mut regs, table);
            assert_transferred(&regs, &before, 0x1234, table);
            assert_eq!(machine.accesses, 0);
        }
    }

    #[test]
    fn a_call_stores_its_return_address() {
        const RETURN_PC: u64 = 0x40_1005;
        let operands = call_operands(X86ChainedCall {
            target: TARGET,
            retired: 3,
            slot_offset: x86_chain_slot_offset(TARGET),
            guest_pc: PC,
            return_pc: RETURN_PC,
        });
        for (routine, size) in [(X86_CHAINED_CALL_AT_RBP, 8), (X86_CHAINED_CALL32_AT_RBP, 4)] {
            let region = region(routine, &operands);
            // The store ends at the end of the first page, crosses it, or is in
            // the page without an entry.
            for (guest_rsp, hits) in [
                (BASE + PAGE, true),
                (BASE + PAGE + 1, false),
                (BASE + 0x1800, false),
            ] {
                for table in TABLES {
                    let mut machine = Machine::new();
                    machine.memory.fill(0xA5);
                    let inline = inline_table(&machine);
                    let mut before = state(guest_rsp);
                    before.jit_write_tlb = inline.as_ptr() as u64;
                    let mut regs = before;
                    run(&region, &mut machine, &mut regs, table);

                    let address = guest_rsp - size;
                    assert_transferred(&regs, &before, address, table);
                    assert_eq!(machine.accesses, usize::from(!hits), "{guest_rsp:#x}");
                    let above = u64::MAX.checked_shl(8 * size as u32).unwrap_or(0);
                    let kept = 0xA5A5_A5A5_A5A5_A5A5 & above;
                    let stored = machine.word(address.min(BASE + 2 * PAGE - 8));
                    assert_eq!(stored, RETURN_PC | kept, "{guest_rsp:#x}, {size} bytes");
                    let changed = machine.memory.iter().filter(|&&byte| byte != 0xA5);
                    assert_eq!(changed.count(), size as usize);
                }
            }

            let mut machine = Machine::new();
            machine.refuses = true;
            let before = state(BASE + 0x100);
            let mut regs = before;
            run(&region, &mut machine, &mut regs, Table::FirstSlot);
            assert_refused(&regs, &before);
            assert_eq!(machine.accesses, 1);
        }
    }

    #[test]
    fn a_return_loads_its_target() {
        for (routine, size) in [
            (X86_CHAINED_RETURN_AT_RBP, 8),
            (X86_CHAINED_RETURN32_AT_RBP, 4),
        ] {
            let region = region(routine, &return_operands(3));
            for (guest_rsp, hits) in [
                (BASE + PAGE - size, true),
                (BASE + PAGE - 1, false),
                (BASE + 0x1800, false),
            ] {
                for table in TABLES {
                    let mut machine = Machine::new();
                    machine.memory.fill(0xA5);
                    let start = (guest_rsp - BASE) as usize;
                    machine.memory[start..][..size as usize]
                        .copy_from_slice(&TARGET.to_le_bytes()[..size as usize]);
                    let inline = inline_table(&machine);
                    let mut before = state(guest_rsp);
                    before.jit_read_tlb = inline.as_ptr() as u64;
                    let mut regs = before;
                    run(&region, &mut machine, &mut regs, table);
                    assert_transferred(&regs, &before, guest_rsp + size, table);
                    assert_eq!(machine.accesses, usize::from(!hits), "{guest_rsp:#x}");
                }
            }

            let mut machine = Machine::new();
            machine.refuses = true;
            let before = state(BASE + 0x100);
            let mut regs = before;
            run(&region, &mut machine, &mut regs, Table::FirstSlot);
            assert_refused(&regs, &before);
            assert_eq!(machine.accesses, 1);
        }
    }

    #[test]
    fn a_return_to_a_target_that_is_not_canonical_changes_nothing() {
        let region = region(X86_CHAINED_RETURN_AT_RBP, &return_operands(3));
        for (target, la57, is_canonical) in [
            (0x0000_7FFF_FFFF_FFFF, false, true),
            (0x0000_8000_0000_0000, false, false),
            (0xFFFF_7FFF_FFFF_FFFF, false, false),
            (0xFFFF_8000_0000_0000, false, true),
            (0x0000_8000_0000_0000, true, true),
            (0x00FF_FFFF_FFFF_FFFF, true, true),
            (0x0100_0000_0000_0000, true, false),
            (0xFEFF_FFFF_FFFF_FFFF, true, false),
            (0xFF00_0000_0000_0000, true, true),
        ] {
            for table in TABLES {
                let mut machine = Machine::new();
                machine.memory[..8].copy_from_slice(&u64::to_le_bytes(target));
                let mut before = state(BASE);
                before.cr4 = u64::from(la57) << 12;
                let mut regs = before;
                run(&region, &mut machine, &mut regs, table);
                if is_canonical {
                    assert_eq!(regs.exit_pc, target, "{table:?}");
                    assert_eq!(regs.gpr[4], BASE + 8);
                    assert_eq!(regs.retired_count, 103);
                } else {
                    assert_refused(&regs, &before);
                }
            }
        }
    }
}
