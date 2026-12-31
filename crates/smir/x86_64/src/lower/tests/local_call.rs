//! CALLs to the start of their own region, and the RETs behind them.

use super::chain_link::{FLAGS, HLT, Region, state_with};
use super::compact::native::{BASE, Memory};
use crate::admission::GuestRegs;
use rax_smir::abi::x86_64::{X86_CHAIN_ENTRIES, X86ChainEntry, x86_chain_slot};
use rax_smir::ir::X86LiftMode;

const PC: u64 = 0x40_1000;
/// Address behind the outer RET, which no region has.
const CALLER: u64 = 0x40_2345;
/// Guest RSP at the start.
const STACK: u64 = BASE + 0x800;

/// A function that calls itself RCX - 1 times.
struct Recursion {
    mode: X86LiftMode,
    code: Vec<u8>,
}

impl Recursion {
    /// `entry` and `behind` have four bytes each, and are the first instruction
    /// of the function and the one behind the CALL.
    fn new(mode: X86LiftMode, entry: [u8; 4], behind: [u8; 4]) -> Self {
        // dec rcx; jz .return
        let count: &[u8] = match mode {
            X86LiftMode::Mode64 => &[0x48, 0xFF, 0xC9, 0x74, 0x0A],
            _ => &[0x90, 0x90, 0x49, 0x74, 0x0A],
        };
        let mut code = entry.to_vec();
        code.extend(count);
        code.push(0xF9); // stc
        call(&mut code, PC);
        code.extend(behind);
        code.extend([0xF9, 0xC3]); // .return: stc; ret
        code.push(HLT);
        Self { mode, code }
    }

    /// Forms of the function that read the flags of the transfers, or that leave
    /// them alone.
    fn all() -> Vec<Self> {
        // adc r8, 0 or lea r8, [r8 + 1]; adc r9, 0 or lea r9, [r9 + 1]
        let wide = [
            ([0x49, 0x83, 0xD0, 0], [0x49, 0x83, 0xD1, 0]),
            ([0x4D, 0x8D, 0x40, 1], [0x49, 0x83, 0xD1, 0]),
            ([0x49, 0x83, 0xD0, 0], [0x4D, 0x8D, 0x49, 1]),
            ([0x4D, 0x8D, 0x40, 1], [0x4D, 0x8D, 0x49, 1]),
        ];
        // The same for EBX and EDX.
        let narrow = [
            ([0x90, 0x83, 0xD3, 0], [0x90, 0x83, 0xD2, 0]),
            ([0x90, 0x8D, 0x5B, 1], [0x90, 0x8D, 0x52, 1]),
        ];
        let wide = wide.map(|(entry, behind)| Self::new(X86LiftMode::Mode64, entry, behind));
        let narrow = narrow.map(|(entry, behind)| Self::new(X86LiftMode::Mode32, entry, behind));
        wide.into_iter().chain(narrow).collect()
    }

    fn region(&self) -> Region {
        Region::new(PC, &self.code, self.mode)
    }

    fn address_size(&self) -> usize {
        if self.mode == X86LiftMode::Mode64 {
            8
        } else {
            4
        }
    }

    /// Memory with the return address of the caller.
    fn memory(&self) -> Memory {
        let mut memory = Memory::new();
        memory.write(STACK, CALLER, self.address_size());
        memory
    }
}

/// Append a CALL of `target`.
fn call(code: &mut Vec<u8>, target: u64) {
    let next = PC + code.len() as u64 + 5;
    code.push(0xE8);
    code.extend((target.wrapping_sub(next) as i32).to_le_bytes());
}

fn start(calls: u64, flags: u64) -> GuestRegs {
    let mut state = state_with(STACK, flags);
    state.gpr[1] = calls;
    state.retired_count = 100;
    state
}

/// Let the accesses of `state` use an inline table for the first pages.
fn with_table<T>(state: &mut GuestRegs, table: &[T]) {
    state.jit_read_tlb = table.as_ptr() as u64;
    state.jit_write_tlb = state.jit_read_tlb;
}

const NO_REGIONS: [X86ChainEntry; X86_CHAIN_ENTRIES] = [X86ChainEntry::EMPTY; X86_CHAIN_ENTRIES];

/// Table with every entry of the region.
fn entries(region: &Region) -> Vec<X86ChainEntry> {
    let mut table = NO_REGIONS.to_vec();
    table[x86_chain_slot(PC)] = region.chain_entry();
    for &(pc, offset) in &region.continuations {
        let first = x86_chain_slot(pc);
        let slot = [first, first + 1]
            .into_iter()
            .find(|&slot| table[slot] == X86ChainEntry::EMPTY)
            .expect("an entry without a region");
        table[slot] = region.chain_entry_at(pc, offset);
    }
    table
}

/// Registers, flags, address and count.
type Compared = ([u64; 32], u64, u64, u64);

fn compared(state: &GuestRegs) -> Compared {
    let GuestRegs {
        gpr,
        rflags,
        exit_pc,
        retired_count,
        ..
    } = *state;
    (gpr, rflags, exit_pc, retired_count)
}

/// Run the region with an exit at every transfer, and start it again at its
/// target. Returns the state behind each of them.
fn steps(region: &Region, mut state: GuestRegs, memory: &mut Memory) -> Vec<Compared> {
    let mut steps = Vec::new();
    let mut offset = region.entry_at(PC);
    state.chain_limit = 0;
    while let Some(entry) = offset {
        region.run_at(entry, &mut state, memory, &NO_REGIONS, false);
        steps.push(compared(&state));
        offset = region.entry_at(state.exit_pc);
    }
    steps
}

#[test]
fn a_recursion_stays_in_its_region() {
    for function in Recursion::all() {
        let region = function.region();
        for flags in FLAGS {
            for calls in [1, 2, 3, 50] {
                let mut memory = function.memory();
                let inline = memory.table();
                let mut state = start(calls, flags);
                with_table(&mut state, &inline);
                let steps = steps(&region, state, &mut memory);
                assert_eq!(steps.len() as u64, 2 * calls - 1);
                let stack = memory.bytes.clone();

                let mut memory = function.memory();
                let inline = memory.table();
                with_table(&mut state, &inline);
                state.chain_limit = 10_000;
                let offset = region.entry_at(PC).expect("the entry");
                // No table has an entry for a target.
                region.run_at(offset, &mut state, &mut memory, &NO_REGIONS, false);
                let context = format!("{:02X?} {flags:#x} {calls}", function.code);
                assert_eq!(Some(&compared(&state)), steps.last(), "{context}");
                assert!(memory.bytes == stack, "{context}");
                assert_eq!(memory.accesses, 0, "{context}");

                assert_eq!(state.exit_pc, CALLER, "{context}");
                assert_eq!(state.gpr[4], STACK + function.address_size() as u64);
                let blocks = if function.mode == X86LiftMode::Mode64 {
                    [5, 8]
                } else {
                    // The padding of the instructions.
                    [8, 12]
                };
                let expected = 100 + blocks[0] + blocks[1] * (calls - 1);
                assert_eq!(state.retired_count, expected, "{context}");
            }
        }
    }
}

/// The count, the state and the flags are those of a transfer to another region.
#[test]
fn a_recursion_stops_behind_the_transfer_that_reaches_the_limit() {
    for function in Recursion::all() {
        let region = function.region();
        for flags in FLAGS {
            let mut memory = function.memory();
            let inline = memory.table();
            let mut state = start(4, flags);
            with_table(&mut state, &inline);
            let steps = steps(&region, state, &mut memory);
            let last = steps.last().expect("a step");
            for limit in 0..=last.3 + 2 {
                for stopped in [false, true] {
                    let mut memory = function.memory();
                    let inline = memory.table();
                    let mut state = start(4, flags);
                    with_table(&mut state, &inline);
                    state.chain_limit = limit;
                    let offset = region.entry_at(PC).expect("the entry");
                    region.run_at(offset, &mut state, &mut memory, &NO_REGIONS, stopped);
                    let expected = steps
                        .iter()
                        .find(|step| stopped || step.3 >= limit)
                        .unwrap_or(last);
                    let context = format!("{:02X?} {flags:#x} {limit}", function.code);
                    assert_eq!(compared(&state), *expected, "{context}");
                }
            }
        }
    }
}

/// An access without an entry in the inline table goes through the helper, which
/// can refuse it.
#[test]
fn a_call_without_a_translation_continues_through_the_chain() {
    const CALLS: u64 = 5;
    for function in Recursion::all() {
        let region = function.region();
        let table = entries(&region);
        for flags in FLAGS {
            for refused in 0..=2 * CALLS as usize {
                let mut memory = function.memory();
                memory.refused = refused;
                let steps = steps(&region, start(CALLS, flags), &mut memory);
                let (stack, accesses) = (memory.bytes, memory.accesses);
                assert_eq!(accesses, if refused == 0 { 9 } else { refused.min(9) });

                let mut memory = function.memory();
                memory.refused = refused;
                let mut state = start(CALLS, flags);
                state.chain_limit = 10_000;
                let offset = region.entry_at(PC).expect("the entry");
                region.run_at(offset, &mut state, &mut memory, &table, false);
                let context = format!("{:02X?} {flags:#x} {refused}", function.code);
                assert_eq!(Some(&compared(&state)), steps.last(), "{context}");
                assert!(memory.bytes == stack, "{context}");
                assert_eq!(memory.accesses, accesses, "{context}");
            }
        }
    }
}

/// Instructions that read or change RSP. The memory around it is valid, and each
/// list leaves RSP there.
const STACK_USERS: [&[u8]; 30] = [
    &[0x54, 0x58],                                                 // push rsp; pop rax
    &[0x54, 0x5C],                                                 // push rsp; pop rsp
    &[0x6A, 0x05, 0x5A],                                           // push 5; pop rdx
    &[0x9C, 0x9D],                                                 // pushfq; popfq
    &[0x54, 0x48, 0x8B, 0x24, 0x24],                               // push rsp; mov rsp, [rsp]
    &[0x48, 0x03, 0x44, 0x24, 8],                                  // add rax, [rsp+8]
    &[0x48, 0x8D, 0x64, 0x24, 0xF8],                               // lea rsp, [rsp-8]
    &[0x48, 0x8D, 0x04, 0x4C],                                     // lea rax, [rsp+rcx*2]
    &[0x48, 0x83, 0xC4, 0xF8],                                     // add rsp, -8
    &[0x48, 0x83, 0xEC, 0x10],                                     // sub rsp, 16
    &[0x83, 0xEC, 0x10],                                           // sub esp, 16
    &[0x48, 0x83, 0xE4, 0xF0],                                     // and rsp, -16
    &[0x48, 0x83, 0xD4, 0, 0x48, 0x83, 0xDC, 0],                   // adc rsp, 0; sbb rsp, 0
    &[0x48, 0x01, 0xE0],                                           // add rax, rsp
    &[0x48, 0x39, 0xEC],                                           // cmp rsp, rbp
    &[0x48, 0x85, 0xE4],                                           // test rsp, rsp
    &[0x48, 0x3B, 0x64, 0x24, 8],                                  // cmp rsp, [rsp+8]
    &[0x48, 0x94, 0x48, 0x94],                                     // xchg rax, rsp; xchg rax, rsp
    &[0x48, 0x89, 0xE0, 0x48, 0x83, 0xE8, 0x10, 0x48, 0x89, 0xC4], // rax = rsp - 16; rsp = rax
    &[0x48, 0xFF, 0xCC, 0x48, 0xFF, 0xC4],                         // dec rsp; inc rsp
    &[0x48, 0xD1, 0xE4, 0x48, 0xD1, 0xEC],                         // shl rsp, 1; shr rsp, 1
    &[0x48, 0xF7, 0xDC, 0x48, 0xF7, 0xDC],                         // neg rsp; neg rsp
    &[0x48, 0xF7, 0xD4, 0x48, 0xF7, 0xD4],                         // not rsp; not rsp
    &[0x48, 0x6B, 0xE4, 0x01],                                     // imul rsp, rsp, 1
    &[0x48, 0x0F, 0x45, 0xE5],                                     // cmovne rsp, rbp
    &[0x48, 0x0F, 0xCC, 0x48, 0x0F, 0xCC],                         // bswap rsp; bswap rsp
    &[0xC8, 0x10, 0, 0, 0xC9],                                     // enter 16, 0; leave
    &[0x0F, 0xB7, 0xE4],                                           // movzx esp, sp
    &[0x66, 0x83, 0xEC, 0x10],                                     // sub sp, 16
    &[
        0x48, 0x89, 0xE3, // mov rbx, rsp
        0x48, 0xC7, 0xC4, 0x00, 0x57, 0, 0, // mov rsp, 0x5700
        0x48, 0x8D, 0x44, 0x24, 8, // lea rax, [rsp+8]
        0x48, 0x89, 0xDC, // mov rsp, rbx
    ],
];

/// A copy of RSP in a register of the host follows every change.
#[test]
fn a_recursion_can_change_its_stack_pointer_in_any_way() {
    const CALLS: u64 = 3;
    for user in STACK_USERS {
        let mut code = vec![
            0x55, // push rbp
            0x48, 0x89, 0xE5, // mov rbp, rsp
            0x48, 0x83, 0xEC, 0x28, // sub rsp, 28h
            0x48, 0x89, 0x4C, 0x24, 0x08, // mov [rsp+8], rcx
        ];
        code.extend(user);
        code.extend([
            0x48, 0x8D, 0x54, 0x24, 0x08, // lea rdx, [rsp+8]
            0x48, 0x89, 0x55, 0xF0, // mov [rbp-10h], rdx
            0x48, 0xFF, 0xC9, // dec rcx
            0x74, 0x05, // jz .return
        ]);
        call(&mut code, PC);
        code.extend([
            0x48, 0x8D, 0x65, 0x00, // .return: lea rsp, [rbp]
            0x5D, 0xC3, // pop rbp; ret
            HLT,
        ]);
        let run = |lends| {
            let region = Region::with_registers(PC, &code, X86LiftMode::Mode64, lends);
            assert_eq!(region.has_stack_home, lends, "{user:02X?}");
            let mut memory = Memory::new();
            memory.write(STACK, CALLER, 8);
            let inline = memory.table();
            let mut state = start(CALLS, 0);
            with_table(&mut state, &inline);
            state.chain_limit = 10_000;
            let table = entries(&region);
            let offset = region.entry_at(PC).expect("the entry");
            region.run_at(offset, &mut state, &mut memory, &table, false);
            (compared(&state), memory.bytes)
        };
        let (expected, bytes) = run(false);
        let (state, lent_bytes) = run(true);
        assert_eq!(expected.2, CALLER, "{user:02X?}");
        assert_eq!(state, expected, "{user:02X?}");
        assert!(lent_bytes == bytes, "{user:02X?}");
    }
}

/// The RET of a function that has changed its return address.
#[test]
fn a_return_to_another_address_leaves_the_region() {
    let mut code = vec![
        0x48, 0xFF, 0xC9, // dec rcx
        0x74, 0x0A, // jz .last
    ];
    call(&mut code, PC);
    code.extend([
        0x49, 0x83, 0xD1, 0x00, // adc r9, 0
        0xC3, // ret
        0x48, 0x89, 0x14, 0x24, // .last: mov [rsp], rdx
        0xF9, // stc
        0xC3, // ret
        HLT,
    ]);
    let region = Region::new(PC, &code, X86LiftMode::Mode64);
    for target in [CALLER, PC + 0x1_0000_000A, 0x0000_8000_0000_0000] {
        for flags in FLAGS {
            let mut memory = Memory::new();
            let inline = memory.table();
            let mut state = start(3, flags);
            with_table(&mut state, &inline);
            state.gpr[2] = target;
            state.chain_limit = 1000;
            let offset = region.entry_at(PC).expect("the entry");
            region.run_at(offset, &mut state, &mut memory, &NO_REGIONS, false);
            // Three times two instructions, two CALLs and the store with STC.
            let is_canonical = target >> 47 == 0;
            assert_eq!(state.gpr[1], 0);
            if is_canonical {
                assert_eq!(state.exit_pc, target);
                assert_eq!(state.gpr[4], STACK - 16 + 8);
                assert_eq!(state.retired_count, 100 + 6 + 2 + 3);
            } else {
                // The RET has not completed.
                assert_eq!(state.exit_pc, PC + code.len() as u64 - 2);
                assert_eq!(state.gpr[4], STACK - 16);
                assert_eq!(state.retired_count, 100 + 6 + 2 + 2);
            }
        }
    }
}

/// A RET knows only some of the addresses behind the CALLs.
#[test]
fn a_function_with_many_calls_returns_to_each_of_them() {
    const CALLS: u64 = 7;
    // dec rcx; jz .return
    let mut code = vec![0x48, 0xFF, 0xC9, 0x74, 11 * CALLS as u8];
    for index in 0..CALLS as u8 {
        code.extend([0xB9, 1, 0, 0, 0]); // mov ecx, 1
        call(&mut code, PC);
        code.push([0xF9, 0xF8][usize::from(index % 2)]); // stc or clc
    }
    code.extend([0xC3, HLT]);
    let region = Region::new(PC, &code, X86LiftMode::Mode64);
    let table = entries(&region);
    for flags in FLAGS {
        let mut memory = Memory::new();
        memory.write(STACK, CALLER, 8);
        let inline = memory.table();
        let mut state = start(2, flags);
        with_table(&mut state, &inline);
        let steps = steps(&region, state, &mut memory);
        assert_eq!(steps.len() as u64, 2 * CALLS + 1);
        let last = steps.last().expect("a step");

        for table in [NO_REGIONS.as_slice(), &table] {
            let mut state = start(2, flags);
            with_table(&mut state, &inline);
            state.chain_limit = 1000;
            let offset = region.entry_at(PC).expect("the entry");
            region.run_at(offset, &mut state, &mut memory, table, false);
            if state.exit_pc == CALLER {
                assert_eq!(compared(&state), *last);
                assert_eq!(state.retired_count, 100 + 2 + CALLS * (2 + 3 + 1) + 1);
            } else {
                assert_eq!(table, NO_REGIONS);
                assert!(steps.contains(&compared(&state)));
                assert_eq!(state.retired_count, 100 + 2 + 5 * 5 + 4);
            }
        }
        assert_eq!(memory.accesses, 0);
    }
}
