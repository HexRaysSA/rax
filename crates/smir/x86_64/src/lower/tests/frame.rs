//! Stack frames of ENTER and LEAVE through the inline TLB.

use super::compact::native::{BASE, Memory, STATUS, state};
use super::*;
use crate::SmirLowerer;
use crate::admission::{ExecMem, GuestRegs};
use rax_smir::ir::types::BlockId;
use rax_smir::ir::{SmirBlock, X86InstructionBytes};
use rax_smir::lift::x86_64::X86LiftMode;

const PC: u64 = 0x1000;
const EXIT_PC: u64 = 0x55;
const RSP: usize = 4;
const RBP: usize = 5;

/// Mode of the code and kind of the stack segment.
#[derive(Clone, Copy, Debug)]
struct Stack {
    mode: X86LiftMode,
    /// The stack pointer has 16 bits.
    is_narrow: bool,
    /// Base of SS, or `None` for a flat segment.
    base: Option<u64>,
}

const fn stack(mode: X86LiftMode, is_narrow: bool, base: Option<u64>) -> Stack {
    Stack {
        mode,
        is_narrow,
        base,
    }
}

const STACKS: [Stack; 7] = [
    stack(X86LiftMode::Mode64, false, None),
    stack(X86LiftMode::Mode32, false, None),
    stack(X86LiftMode::Mode32, false, Some(0x1230)),
    stack(X86LiftMode::Mode32, true, Some(0x1230)),
    stack(X86LiftMode::Mode16, true, Some(0x1230)),
    stack(X86LiftMode::Mode16, true, Some(0)),
    stack(X86LiftMode::Mode16, false, Some(0x1230)),
];

impl Stack {
    fn mask(self) -> u64 {
        match self.mode {
            X86LiftMode::Mode64 => u64::MAX,
            _ if self.is_narrow => 0xFFFF,
            _ => 0xFFFF_FFFF,
        }
    }

    fn base(self) -> u64 {
        self.base.unwrap_or(0)
    }

    fn linear(self, offset: u64) -> u64 {
        let address = self.base().wrapping_add(offset & self.mask());
        match self.mode {
            X86LiftMode::Mode64 => address,
            _ => address & 0xFFFF_FFFF,
        }
    }

    /// `register` with the stack pointer `offset`.
    fn update(self, register: u64, offset: u64) -> u64 {
        if self.is_narrow {
            register & !0xFFFF | offset & 0xFFFF
        } else {
            offset & self.mask()
        }
    }

    /// Operand sizes, with the prefix that selects each.
    fn operands(self) -> [(&'static [u8], u64); 2] {
        match self.mode {
            X86LiftMode::Mode64 => [(&[], 8), (&[0x66], 2)],
            X86LiftMode::Mode32 => [(&[], 4), (&[0x66], 2)],
            X86LiftMode::Mode16 => [(&[], 2), (&[0x66], 4)],
        }
    }

    /// A state in which `register` addresses `address`.
    fn state(self, register: usize, address: u64) -> GuestRegs {
        let mut state = state();
        state.exit_pc = EXIT_PC;
        state.ss_base = self.base();
        let offset = address.wrapping_sub(self.base());
        if self.mode != X86LiftMode::Mode64 {
            // 32-bit code has no upper halves.
            state.gpr[RSP] &= 0xFFFF_FFFF;
            state.gpr[RBP] &= 0xFFFF_FFFF;
        }
        state.gpr[register] = self.update(state.gpr[register], offset);
        state
    }
}

/// `register` after a write of `value` with `size` bytes.
fn written(register: u64, value: u64, size: u64) -> u64 {
    match size {
        2 => register & !0xFFFF | value & 0xFFFF,
        4 => value & 0xFFFF_FFFF,
        _ => value,
    }
}

extern "C" fn refuse_enter(state: *mut GuestRegs) -> u64 {
    // SAFETY: the region passes its live state, which holds a pointer to a live
    // `Memory` that nothing else uses while the region runs.
    unsafe { (*((*state).ctx as *mut Memory)).accesses += 1 };
    0
}

fn compile(stack: Stack, bytes: &[u8], has_shared_code: bool) -> (ExecMem, usize) {
    let mut lifter = X86_64Lifter::strict();
    lifter.set_mode(stack.mode);
    lifter.set_stack_width_16(stack.is_narrow);
    lifter.set_segmented_addressing(stack.base.is_some());
    let mut context = LiftContext::new(SourceArch::X86_64);
    let lifted = lifter
        .lift_insn(PC, bytes, &mut context)
        .unwrap_or_else(|error| panic!("{stack:?} {bytes:02X?}: {error:?}"));
    assert_eq!(lifted.bytes_consumed, bytes.len());

    let mut block = SmirBlock::new(BlockId(0), PC);
    block.ops = lifted.ops;
    block.set_terminator(Terminator::Return { values: vec![] });
    let mut function = SmirFunction::new(FunctionId(0), block.id, PC);
    function.attrs.x86_mode32 = stack.mode == X86LiftMode::Mode32;
    function.attrs.x86_mode16 = stack.mode == X86LiftMode::Mode16;
    function.attrs.x86_stack16 = stack.is_narrow;
    function.attrs.x86_segmented = stack.base.is_some();
    function.add_block(block);
    let source = X86InstructionBytes::new(bytes).expect("a complete instruction");
    function
        .x86_instruction_bytes
        .insert((BlockId(0), PC), source);

    let mut lowerer = X86_64Lowerer::new();
    lowerer.set_inline_shared_code(!has_shared_code);
    lowerer.set_mem_helpers(true);
    lowerer.set_jit_fault_deopt_guards(true);
    let result = lowerer
        .lower_function(&function)
        .unwrap_or_else(|error| panic!("{stack:?} {bytes:02X?}: {error:?}"));
    let code = lowerer.finalize().expect("finalize");
    let exec = ExecMem::new(&code).expect("executable memory");
    (exec, result.entry_offset)
}

/// Run the code with a table that has the first two pages of the memory.
fn run((exec, entry): &(ExecMem, usize), state: &mut GuestRegs, memory: &mut Memory) {
    let table = memory.table();
    state.jit_read_tlb = table.as_ptr() as u64;
    state.jit_write_tlb = table.as_ptr() as u64;
    state.enter_fn = refuse_enter as usize as u64;
    state.ctx = (memory as *mut Memory) as u64;
    exec.run(*entry, state);
    assert_eq!(state.rflags & STATUS, STATUS, "the flags change");
}

/// Whether the table has all of the `size` bytes at `address` in one page.
fn is_hit(address: u64, size: u64) -> bool {
    let last = address + size - 1;
    address >> 12 == last >> 12 && (BASE..BASE + 0x2000).contains(&address)
}

/// A stack pointer of the caller and an allocation, for an operand of `size`
/// bytes.
fn frames(size: u64) -> impl Iterator<Item = (u64, u64)> {
    let tops = [
        0x0010, 0x0123, 0x0FF9, 0x1000, 0x1004, 0x1FFF, 0x2000, 0x2100,
    ];
    let allocations = [0, 1, 0x10, 0x7F, 0x80, 0x3E1, 0x1000 - size, 0x1001 - size];
    tops.into_iter()
        .flat_map(move |top| allocations.map(|allocation| (BASE + top, allocation)))
}

#[test]
fn a_frame_within_a_page_needs_no_helper() {
    let mut hits = 0;
    let mut misses = 0;
    for stack in STACKS {
        for (prefix, size) in stack.operands() {
            for (top, allocation) in frames(size) {
                let mut bytes = prefix.to_vec();
                bytes.push(0xC8);
                bytes.extend_from_slice(&(allocation as u16).to_le_bytes());
                bytes.push(0);
                let code = compile(stack, &bytes, true);
                let mut state = stack.state(RSP, top);
                let mut memory = Memory::new();
                let before = state.gpr;
                let name = format!("{stack:?} size {size} top {top:#x} allocation {allocation:#x}");

                let pointer = before[RSP];
                let lowest = stack.linear(pointer.wrapping_sub(size + allocation));
                let is_hit = is_hit(lowest, size + allocation);
                run(&code, &mut state, &mut memory);
                assert_eq!(memory.accesses, usize::from(!is_hit), "{name}");
                let mut expected = Memory::new();
                let mut registers = before;
                if is_hit {
                    hits += 1;
                    let push = pointer.wrapping_sub(size);
                    expected.write(stack.linear(push), before[RBP], size as usize);
                    let frame = stack.update(pointer, push);
                    registers[RBP] = written(before[RBP], frame, size);
                    registers[RSP] = stack.update(pointer, push.wrapping_sub(allocation));
                } else {
                    misses += 1;
                }
                assert_eq!(state.gpr, registers, "{name}");
                assert!(memory.bytes == expected.bytes, "{name}: memory");
                let exit = if is_hit { EXIT_PC } else { PC };
                assert_eq!(state.exit_pc, exit, "{name}");
            }
        }
    }
    assert!(hits > 300 && misses > 200, "{hits} hits, {misses} misses");
}

/// A frame below offset 0 continues at the end of a segment with 64 KiB, even if
/// both ends of the linear range are in one page.
#[test]
fn a_frame_that_wraps_in_its_segment_goes_to_the_helper() {
    let base = (BASE + 0xF00).wrapping_sub(0x1_0000) & 0xFFFF_FFFF;
    let stack = stack(X86LiftMode::Mode16, true, Some(base));
    let code = compile(stack, &[0xC8, 0x10, 0x00, 0x00], true);
    for (pointer, is_inline) in [(0x7_0010, false), (0x7_FFFE, true)] {
        let mut state = stack.state(RSP, base);
        state.gpr[RSP] = pointer;
        let before = state.gpr;
        let mut memory = Memory::new();
        run(&code, &mut state, &mut memory);
        assert_eq!(memory.accesses, usize::from(!is_inline), "{pointer:#x}");
        if is_inline {
            assert_eq!(state.gpr[RSP], pointer - 0x12);
            assert_eq!(state.gpr[RBP], before[RBP] & !0xFFFF | 0xFFFC);
        } else {
            assert_eq!(state.gpr, before);
            assert_eq!(state.exit_pc, PC);
        }
    }
}

#[test]
fn leave_loads_through_the_table_or_the_helper() {
    let mut hits = 0;
    let mut misses = 0;
    for stack in STACKS {
        for (prefix, size) in stack.operands() {
            let mut bytes = prefix.to_vec();
            bytes.push(0xC9);
            for has_shared_code in [true, false] {
                let code = compile(stack, &bytes, has_shared_code);
                for offset in [0, 0x123, 0xFF8, 0xFFF, 0x1FFC, 0x2000, 0x2FF0] {
                    for is_refused in [false, true] {
                        let address = BASE + offset;
                        let mut state = stack.state(RBP, address);
                        let mut memory = Memory::new();
                        memory.refused = usize::from(is_refused);
                        let before = state.gpr;
                        let value = memory.read(address, size as usize);
                        run(&code, &mut state, &mut memory);

                        let name = format!(
                            "{stack:?} size {size} shared {has_shared_code} offset {offset:#x} \
                             refused {is_refused}"
                        );
                        let is_hit = is_hit(address, size);
                        hits += usize::from(is_hit);
                        misses += usize::from(!is_hit);
                        assert_eq!(memory.accesses, usize::from(!is_hit), "{name}");
                        let mut registers = before;
                        let is_complete = is_hit || !is_refused;
                        if is_complete {
                            let pointer = before[RBP].wrapping_add(size);
                            registers[RSP] = stack.update(before[RSP], pointer);
                            registers[RBP] = written(before[RBP], value, size);
                        }
                        assert_eq!(state.gpr, registers, "{name}");
                        let exit = if is_complete { EXIT_PC } else { PC };
                        assert_eq!(state.exit_pc, exit, "{name}");
                    }
                }
            }
        }
    }
    assert!(hits > 200 && misses > 100, "{hits} hits, {misses} misses");
}
