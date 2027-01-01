//! Transfers to another region that keep the frame of the entry trampoline.

use std::collections::{HashMap, HashSet};

use super::compact::native::{BASE, Memory, STATUS, state};
use super::*;
use crate::SmirLowerer;
use crate::admission::{ExecMem, GuestRegs, X86_VECTOR_STATE_INACTIVE, X86_VECTOR_STATE_XMM16};
use rax_smir::abi::x86_64::{
    X86_CHAIN_ENTRIES, X86_LINK_PC_AT_RBP, X86ChainEntry, X86LinkedEntry, x86_chain_slot,
};
use rax_smir::ir::X86LiftMode;

const PC: u64 = 0x40_1000;
const TARGET: u64 = 0x40_1040;
/// Bytes of the guest code from [`PC`], up to the instruction at [`TARGET`].
const CODE_SIZE: usize = 0x41;
/// Ends every region at its address.
pub(super) const HLT: u8 = 0xF4;

const CF: u64 = 1;
const DF: u64 = 1 << 10;

/// What is in front of a transfer.
#[derive(Clone, Copy)]
struct Prefix {
    /// Two instructions. The flags stay where the entry leaves them, or CMC
    /// restores and changes them.
    code: [u8; 2],
    counts_in_frame: bool,
}

const PREFIXES: [Prefix; 4] = [
    Prefix {
        code: [0x90, 0x90],
        counts_in_frame: false,
    },
    Prefix {
        code: [0xF5, 0xF5],
        counts_in_frame: false,
    },
    Prefix {
        code: [0x90, 0x90],
        counts_in_frame: true,
    },
    Prefix {
        code: [0xF5, 0xF5],
        counts_in_frame: true,
    },
];

/// Status flags at the start, each with and without DF.
pub(super) const FLAGS: [u64; 6] = [
    0,
    STATUS,
    CF | 1 << 11,
    1 << 6 | 1 << 2,
    DF | STATUS,
    DF | 1 << 4,
];

/// How the code of a region uses the host registers and its frame.
#[derive(Clone, Copy, Debug)]
pub(super) struct Form {
    /// The region lends the registers that its instructions do not name.
    pub(super) lends: bool,
    /// Accesses at a constant distance share a lookup.
    pub(super) shares: bool,
    /// The frame has the distance of the retirement count from the limit of the
    /// loops.
    pub(super) counts_in_frame: bool,
}

impl Form {
    pub(super) const DEFAULT: Self = Self {
        lends: true,
        shares: true,
        counts_in_frame: false,
    };
}

/// Whether an operation names no vector register.
fn is_scalar(kind: &OpKind) -> bool {
    let is_vector = |register: VReg| {
        matches!(
            register,
            VReg::Arch(ArchReg::X86(
                X86Reg::Xmm(_) | X86Reg::Ymm(_) | X86Reg::Zmm(_)
            ))
        )
    };
    let registers = kind.dests().into_iter().chain(kind.source_vregs());
    !registers.into_iter().any(is_vector)
}

/// Native code of the instructions at a guest PC.
pub(super) struct Region {
    pub(super) code: Vec<u8>,
    exec: ExecMem,
    entry: usize,
    /// The entries for a region that keeps its frame, from each entry on.
    linked_entry: X86LinkedEntry,
    /// Address and entry behind each CALL.
    pub(super) continuations: Vec<(u64, usize)>,
    /// A host register has a copy of the guest RSP.
    pub(super) has_stack_home: bool,
    guest_pc: u64,
}

impl Region {
    /// Region that starts at `guest_pc` and ends at every HLT.
    pub(super) fn new(guest_pc: u64, code: &[u8], mode: X86LiftMode) -> Self {
        Self::with_registers(guest_pc, code, mode, true)
    }

    /// The same for a region that `lends` the registers that it does not name, or
    /// that keeps all of them for the guest.
    pub(super) fn with_registers(
        guest_pc: u64,
        code: &[u8],
        mode: X86LiftMode,
        lends: bool,
    ) -> Self {
        let form = Form {
            lends,
            ..Form::DEFAULT
        };
        Self::with_form(guest_pc, code, mode, form)
    }

    pub(super) fn with_form(guest_pc: u64, code: &[u8], mode: X86LiftMode, form: Form) -> Self {
        let mut lifter = X86_64Lifter::strict();
        lifter.set_mode(mode);
        lifter.set_interpreter_frontiers(true);
        lifter.set_instruction_retirement(true);
        lifter.set_native_indirect_branch(true, true);
        lifter.set_native_near_return(true);
        lifter.set_lift_through_calls(1024);
        let mut context = LiftContext::new(SourceArch::X86_64);
        let mut function = lifter
            .lift_function_from_slice(guest_pc, code, &mut context)
            .unwrap_or_else(|error| panic!("{code:02X?}: {error:?}"));
        function.attrs.x86_mode32 = mode == X86LiftMode::Mode32;
        let is_exit = |pc: u64| code.get((pc - guest_pc) as usize) == Some(&HLT);
        let exits: HashMap<_, _> = function
            .blocks
            .iter()
            .filter(|block| is_exit(block.guest_pc))
            .map(|block| (block.id, block.guest_pc))
            .collect();
        let mut lowerer = X86_64Lowerer::new();
        lowerer.set_mem_helpers(true);
        lowerer.set_jit_fault_deopt_guards(true);
        lowerer.set_call_helpers(true);
        lowerer.set_chained_calls(true);
        lowerer.set_native_chaining(true);
        lowerer.set_borrowed_registers(form.lends);
        lowerer.set_shared_pages(form.shares);
        if form.counts_in_frame {
            // Only a region with a loop has a limit. No edge is this one.
            let entry = function.entry;
            lowerer.set_native_exit_edges(HashMap::from([((entry, entry), guest_pc)]));
            lowerer.set_budgeted_native_exit_edges(true);
        }
        let mut ops = function.blocks.iter().flat_map(|block| &block.ops);
        if ops.any(|op| !is_scalar(&op.kind)) {
            let split_blocks = HashSet::new();
            let frame = X86VectorFrame::of(&function, &exits, &split_blocks, is_scalar, false);
            lowerer.set_native_vector_state_active(true);
            lowerer.set_avx_ymm16_vector_state(true);
            lowerer.set_preserve_vector_mem_helpers(true);
            lowerer.set_vector_frame(Some(frame.expect("a frame")));
        }
        lowerer.set_native_exits(exits);
        assert!(lowerer.native_chaining, "the host has no LAHF");
        let result = lowerer
            .lower_function(&function)
            .unwrap_or_else(|error| panic!("{code:02X?}: {error:?}"));
        assert!(result.relocations.is_empty());
        let linked_entry = lowerer.linked_entry().expect("a region with links");
        assert_eq!(lowerer.allowance.is_some(), form.counts_in_frame);
        let code = lowerer.finalize().expect("finalize");
        Self {
            entry: result.entry_offset,
            linked_entry,
            continuations: lowerer.continuation_entries().to_vec(),
            has_stack_home: lowerer.has_stack_home(),
            exec: ExecMem::new(&code).expect("map the code"),
            code,
            guest_pc,
        }
    }

    /// Region at [`PC`] of `prefix` and `transfer`.
    fn of_transfer(prefix: Prefix, transfer: &[u8], mode: X86LiftMode) -> Self {
        let mut code = vec![HLT; CODE_SIZE];
        code[..2].copy_from_slice(&prefix.code);
        code[2..][..transfer.len()].copy_from_slice(transfer);
        let form = Form {
            counts_in_frame: prefix.counts_in_frame,
            ..Form::DEFAULT
        };
        Self::with_form(PC, &code, mode, form)
    }

    /// Entry of the table with which another region continues here.
    pub(super) fn chain_entry(&self) -> X86ChainEntry {
        self.chain_entry_at(self.guest_pc, self.entry)
    }

    pub(super) fn chain_entry_at(&self, guest_pc: u64, offset: usize) -> X86ChainEntry {
        let linked = self.linked_entry.behind(offset);
        self.exec
            .chain_entry(guest_pc, offset, Some(linked), X86_VECTOR_STATE_INACTIVE)
            .expect("a region without vector registers")
    }

    /// Run the region with 100 completed instructions, and permit another one
    /// below `limit` instructions. `stopped` asks the chain to end. The limit of
    /// the loops does not matter.
    fn run(
        &self,
        state: &mut GuestRegs,
        memory: &mut Memory,
        table: &[X86ChainEntry],
        limit: u64,
        stopped: bool,
    ) {
        state.retired_count = 100;
        state.chain_limit = limit;
        self.run_at(self.entry, state, memory, table, stopped);
    }

    /// Run the region from its entry at `offset`, with the count and the limit in
    /// `state`.
    pub(super) fn run_at(
        &self,
        offset: usize,
        state: &mut GuestRegs,
        memory: &mut Memory,
        table: &[X86ChainEntry],
        stopped: bool,
    ) {
        let stop = u64::from(stopped);
        state.chain_table = table.as_ptr() as u64;
        state.chain_stop = &raw const stop as u64;
        state.ctx = &raw mut *memory as u64;
        self.exec.run(offset, state);
    }

    /// Whether the entries have another one for a host with the guest MXCSR.
    pub(super) fn has_mxcsr_entry(&self) -> bool {
        self.linked_entry.with_mxcsr.is_some()
    }

    /// Offset of the entry for `guest_pc`.
    pub(super) fn entry_at(&self, guest_pc: u64) -> Option<usize> {
        [(self.guest_pc, self.entry)]
            .iter()
            .chain(&self.continuations)
            .find_map(|&(pc, offset)| (pc == guest_pc).then_some(offset))
    }
}

/// What is at the target of a transfer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Next {
    /// Nothing that runs.
    Nothing(Prevention),
    /// `mov r15d, 77` in a region that keeps the frame, in one of the two slots.
    Linked(usize),
    /// `mov eax, 77` in one that expects the state of the trampoline.
    Unlinked,
    /// The same behind a routine that loads XMM0 to XMM15.
    WithVectors,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Prevention {
    NoEntry,
    AtLimit,
    Stopped,
    /// The caller has not provided a table.
    Off,
}

const NEXT: [Next; 8] = [
    Next::Linked(0),
    Next::Linked(1),
    Next::Unlinked,
    Next::WithVectors,
    Next::Nothing(Prevention::NoEntry),
    Next::Nothing(Prevention::AtLimit),
    Next::Nothing(Prevention::Stopped),
    Next::Nothing(Prevention::Off),
];

/// Value that the region at the target loads.
const LOADED: u8 = 77;

struct Target {
    next: Next,
    table: Vec<X86ChainEntry>,
    /// Code that the table points to.
    _regions: (Region, ExecMem),
}

impl Target {
    fn new(next: Next, mode: X86LiftMode) -> Self {
        // `mov r15d, 77` has a prefix that 32-bit code does not have.
        let load: &[u8] = match mode {
            X86LiftMode::Mode64 => &[0x41, 0xBF, LOADED, 0, 0, 0, HLT],
            _ => &[0xBB, LOADED, 0, 0, 0, HLT],
        };
        let linked = Region::new(TARGET, load, mode);
        // mov eax, 77; ret
        let unlinked = ExecMem::new(&[0xB8, LOADED, 0, 0, 0, 0xC3]).expect("map the code");
        let mut table = vec![X86ChainEntry::EMPTY; X86_CHAIN_ENTRIES];
        let slot = x86_chain_slot(TARGET);
        let other = |vectors| unlinked.chain_entry(TARGET, 0, None, vectors).unwrap();
        match next {
            Next::Linked(place) => table[slot + place] = linked.chain_entry(),
            Next::Unlinked => table[slot] = other(X86_VECTOR_STATE_INACTIVE),
            Next::WithVectors => table[slot] = other(X86_VECTOR_STATE_XMM16),
            Next::Nothing(Prevention::NoEntry) => {}
            Next::Nothing(_) => table[slot] = linked.chain_entry(),
        }
        Self {
            next,
            table,
            _regions: (linked, unlinked),
        }
    }

    fn all(mode: X86LiftMode) -> Vec<Self> {
        NEXT.map(|next| Self::new(next, mode)).into()
    }

    fn run(&self, region: &Region, state: &mut GuestRegs, memory: &mut Memory) {
        self.run_behind(2, region, state, memory);
    }

    /// Run a region with `count` instructions in front of its transfer, which is
    /// always number 103.
    fn run_behind(&self, count: u64, region: &Region, state: &mut GuestRegs, memory: &mut Memory) {
        state.chain_limit = match self.next {
            Next::Nothing(Prevention::AtLimit) => 103,
            Next::Nothing(Prevention::Off) => 0,
            _ => 104,
        };
        state.retired_count = 102 - count;
        let stopped = self.next == Next::Nothing(Prevention::Stopped);
        region.run_at(region.entry, state, memory, &self.table, stopped);
    }

    /// Compare the state behind a completed transfer, which counts three
    /// instructions and leaves `guest_rsp`.
    fn assert_transferred(&self, after: &GuestRegs, before: &GuestRegs, guest_rsp: u64) {
        let mut gpr = before.gpr;
        gpr[4] = guest_rsp;
        let mut retired = 103;
        let mut exit_pc = TARGET;
        match self.next {
            Next::Nothing(_) => {}
            Next::Linked(_) => {
                let is_wide = after.gpr[15] != before.gpr[15];
                gpr[if is_wide { 15 } else { 3 }] = LOADED.into();
                retired += 1;
                exit_pc += if is_wide { 6 } else { 5 };
            }
            // This code sets neither the PC nor the count.
            Next::Unlinked | Next::WithVectors => {
                gpr[0] = LOADED.into();
                exit_pc = before.exit_pc;
            }
        }
        let next = self.next;
        assert_eq!(after.gpr, gpr, "{next:?}");
        assert_eq!(after.retired_count, retired, "{next:?}");
        assert_eq!(after.exit_pc, exit_pc, "{next:?}");
        assert_eq!(after.rflags, before.rflags, "{next:?}");
        assert_eq!(after.zmm, before.zmm, "{next:?}");
    }
}

/// Compare the state in front of a transfer that has not completed, with two
/// instructions in front of it.
fn assert_refused(after: &GuestRegs, before: &GuestRegs) {
    assert_eq!(after.gpr, before.gpr);
    assert_eq!(after.retired_count, 102);
    assert_eq!(after.exit_pc, PC + 2);
    assert_eq!(after.rflags, before.rflags);
}

pub(super) fn state_with(guest_rsp: u64, flags: u64) -> GuestRegs {
    let mut state = state();
    state.rflags = 2 | flags;
    state.gpr[4] = guest_rsp;
    for (index, register) in state.zmm.iter_mut().enumerate() {
        register.fill(index as u64 + 1);
    }
    state.mxcsr = 0x1F80;
    state
}

/// Number of the flags for the next case, so that all of them occur.
struct Cases(usize);

impl Cases {
    fn flags(&mut self) -> u64 {
        self.0 += 1;
        FLAGS[self.0 % FLAGS.len()]
    }
}

/// `rel32` of a transfer of five bytes behind the prefix.
fn relative(target: u64) -> [u8; 4] {
    (target.wrapping_sub(PC + 7) as i32).to_le_bytes()
}

#[test]
fn an_exit_continues_with_every_register_and_flag() {
    let mode = X86LiftMode::Mode64;
    let mut jump = vec![0xE9];
    jump.extend(relative(TARGET));
    let targets = Target::all(mode);
    for prefix in PREFIXES {
        let region = Region::of_transfer(prefix, &jump, mode);
        for flags in FLAGS {
            for target in &targets {
                let mut memory = Memory::new();
                let before = state_with(0x1234, flags);
                let mut after = before.clone();
                target.run(&region, &mut after, &mut memory);
                target.assert_transferred(&after, &before, 0x1234);
                assert_eq!(memory.accesses, 0);
            }
        }
    }
}

#[test]
fn a_jump_continues_at_the_value_of_each_register() {
    let mode = X86LiftMode::Mode64;
    let targets = Target::all(mode);
    let mut cases = Cases(0);
    for register in 0..16u8 {
        let jump = [0x40 | register >> 3, 0xFF, 0xE0 | register & 7];
        for prefix in PREFIXES {
            let region = Region::of_transfer(prefix, &jump, mode);
            for target in &targets {
                let mut memory = Memory::new();
                let mut before = state_with(0x1234, cases.flags());
                before.gpr[usize::from(register)] = TARGET;
                let mut after = before.clone();
                target.run(&region, &mut after, &mut memory);
                target.assert_transferred(&after, &before, before.gpr[4]);
            }
        }
    }
}

#[test]
fn a_jump_loads_its_target() {
    let mode = X86LiftMode::Mode64;
    let targets = Target::all(mode);
    let mut cases = Cases(0);
    for prefix in PREFIXES {
        // jmp [rbx + 8]
        let region = Region::of_transfer(prefix, &[0xFF, 0x63, 0x08], mode);
        for (address, hits) in [
            (BASE + 0x20, true),
            (BASE + 0x1FFC, false),
            (BASE + 0x2800, false),
        ] {
            for target in &targets {
                let mut memory = Memory::new();
                memory.write(address, TARGET, 8);
                let inline = memory.table();
                let mut before = state_with(0x1234, cases.flags());
                before.jit_read_tlb = inline.as_ptr() as u64;
                before.gpr[3] = address - 8;
                let mut after = before.clone();
                target.run(&region, &mut after, &mut memory);
                target.assert_transferred(&after, &before, 0x1234);
                assert_eq!(memory.accesses, usize::from(!hits), "{address:#x}");
            }
        }
        let mut memory = Memory::new();
        memory.refused = 1;
        let mut before = state_with(0x1234, cases.flags());
        before.gpr[3] = BASE;
        let mut after = before.clone();
        targets[0].run(&region, &mut after, &mut memory);
        assert_refused(&after, &before);
        assert_eq!(memory.accesses, 1);
    }
}

/// JMP with an operand in memory, and what gives it an address.
type LoadedJump = (&'static [u8], fn(&mut GuestRegs, u64));

const LOADED_JUMPS: [LoadedJump; 3] = [
    // jmp [rbx + 8]
    (&[0xFF, 0x63, 0x08], |state, address| {
        state.gpr[3] = address - 8;
    }),
    // jmp [rbx + rdi*8 + 8]
    (&[0xFF, 0x64, 0xFB, 0x08], |state, address| {
        (state.gpr[3], state.gpr[7]) = (address - 48, 5);
    }),
    // jmp [rsp + 8]
    (&[0xFF, 0x64, 0x24, 0x08], |state, address| {
        state.gpr[4] = address - 8;
    }),
];

const WIDE_LOADED_JUMPS: [LoadedJump; 2] = [
    // jmp [r10 + 8]
    (&[0x41, 0xFF, 0x62, 0x08], |state, address| {
        state.gpr[10] = address - 8;
    }),
    // jmp fs:[rbx]
    (&[0x64, 0xFF, 0x23], |state, address| {
        (state.fs_base, state.gpr[3]) = (0x1000, address - 0x1000);
    }),
];

#[test]
fn a_jump_loads_its_target_with_the_registers_of_its_region() {
    /// An instruction in front of the jump, and the flags behind it for those at
    /// the entry.
    type Setter = (&'static [u8], fn(u64) -> u64);
    const SETTERS: [Setter; 3] = [
        (&[0x90], |flags| flags),
        (&[0xF5], |flags| flags ^ CF),
        // cmp ecx, edx, with 0 and 1
        (&[0x39, 0xD1], |flags| flags & !STATUS | 0x95),
    ];
    const VALUE: u64 = 0x1234_5678;
    let mut cases = Cases(0);
    for mode in [X86LiftMode::Mode64, X86LiftMode::Mode32] {
        let targets = Target::all(mode);
        let is_wide = mode == X86LiftMode::Mode64;
        let wide = WIDE_LOADED_JUMPS.iter().filter(|_| is_wide);
        for (jump, set_address) in LOADED_JUMPS.iter().chain(wide) {
            let forms = SETTERS.into_iter().flat_map(|(code, flags_behind)| {
                [false, true].map(|counts_in_frame| (code, flags_behind, counts_in_frame))
            });
            for (setter, flags_behind, counts_in_frame) in forms {
                // Three times mov eax, [rsi]
                let mut code = [0x8B, 0x06].repeat(3);
                code.extend(setter);
                let jump_pc = PC + code.len() as u64;
                code.extend(*jump);
                code.resize(CODE_SIZE, HLT);
                let form = Form {
                    counts_in_frame,
                    ..Form::DEFAULT
                };
                let region = Region::with_form(PC, &code, mode, form);

                // mov [rbp + X86_LINK_PC_AT_RBP], rax
                let links = |region: &Region| {
                    let store = [0x48, 0x89, 0x45, X86_LINK_PC_AT_RBP as u8];
                    let words = region.code.windows(4);
                    words.filter(|bytes| *bytes == store).count()
                };
                let other = Region::with_registers(PC, &code, mode, false);
                assert_eq!(links(&region), links(&other) + 1, "{jump:02X?}");

                let mut run = |target: &Target, address, refused| {
                    let mut memory = Memory::new();
                    memory.refused = refused;
                    memory.write(BASE + 0x40, VALUE, 4);
                    memory.write(address, TARGET, 8);
                    let inline = memory.table();
                    let mut before = state_with(0x1234, cases.flags());
                    if !is_wide {
                        before.gpr = before.gpr.map(|value| value & 0xFFFF_FFFF);
                    }
                    before.jit_read_tlb = inline.as_ptr() as u64;
                    (before.gpr[1], before.gpr[2]) = (0, 1);
                    before.gpr[6] = BASE + 0x40;
                    set_address(&mut before, address);
                    let mut after = before.clone();
                    target.run_behind(4, &region, &mut after, &mut memory);
                    before.gpr[0] = VALUE;
                    before.rflags = flags_behind(before.rflags);
                    (before, after, memory.accesses)
                };
                for (address, hits) in [
                    (BASE + 0x20, true),
                    (BASE + 0x1FFD, false),
                    (BASE + 0x2800, false),
                ] {
                    for target in &targets {
                        let (before, after, accesses) = run(target, address, 0);
                        target.assert_transferred(&after, &before, before.gpr[4]);
                        assert_eq!(accesses, usize::from(!hits), "{address:#x}");
                    }
                }
                let (before, after, accesses) = run(&targets[0], BASE + 0x2800, 1);
                assert_eq!(after.gpr, before.gpr);
                assert_eq!(after.rflags, before.rflags);
                assert_eq!((after.retired_count, after.exit_pc), (102, jump_pc));
                assert_eq!(accesses, 1);
            }
        }
    }
}

#[test]
fn a_call_stores_its_return_address() {
    let mut direct = vec![0xE8];
    direct.extend(relative(TARGET));
    // call rcx; call [rbx]
    let calls: [(&[u8], _, _); 4] = [
        (&direct, X86LiftMode::Mode64, 0),
        (&direct, X86LiftMode::Mode32, 0),
        (&[0xFF, 0xD1], X86LiftMode::Mode64, 0),
        (&[0xFF, 0x13], X86LiftMode::Mode64, 1),
    ];
    let mut cases = Cases(0);
    for (call, mode, loads) in calls {
        let size = if mode == X86LiftMode::Mode64 { 8 } else { 4 };
        let return_pc = PC + 2 + call.len() as u64;
        let targets = Target::all(mode);
        for prefix in PREFIXES {
            let region = Region::of_transfer(prefix, call, mode);
            let prepare = |memory: &mut Memory, guest_rsp, flags| {
                memory.write(BASE + 0x2000, TARGET, 8);
                let mut before = state_with(guest_rsp, flags);
                (before.gpr[1], before.gpr[3]) = (TARGET, BASE + 0x2000);
                before
            };
            // The store ends at the end of the first page, crosses the border to
            // a page without an entry, or is in that page.
            for (guest_rsp, hits) in [
                (BASE + 0x1000, true),
                (BASE + 0x2001, false),
                (BASE + 0x2800, false),
            ] {
                for target in &targets {
                    let mut memory = Memory::new();
                    let inline = memory.table();
                    let mut before = prepare(&mut memory, guest_rsp, cases.flags());
                    before.jit_write_tlb = inline.as_ptr() as u64;
                    let mut expected = memory.bytes.clone();
                    let start = (guest_rsp - size - BASE) as usize;
                    expected[start..][..size as usize]
                        .copy_from_slice(&return_pc.to_le_bytes()[..size as usize]);
                    let mut after = before.clone();
                    target.run(&region, &mut after, &mut memory);
                    target.assert_transferred(&after, &before, guest_rsp - size);
                    // The load of the target has no entry in its table.
                    let accesses = loads + usize::from(!hits);
                    assert_eq!(memory.accesses, accesses, "{call:02X?} {guest_rsp:#x}");
                    assert!(memory.bytes == expected, "{call:02X?} {guest_rsp:#x}");
                }
            }
            for refused in 1..=loads + 1 {
                let mut memory = Memory::new();
                let before = prepare(&mut memory, BASE + 0x100, cases.flags());
                let bytes = memory.bytes.clone();
                memory.refused = refused;
                let mut after = before.clone();
                targets[0].run(&region, &mut after, &mut memory);
                assert_refused(&after, &before);
                assert_eq!(memory.accesses, refused);
                assert!(memory.bytes == bytes);
            }
        }
    }
}

#[test]
fn a_return_loads_its_target() {
    // ret; ret 16
    let returns: [(&[u8], _, u64); 3] = [
        (&[0xC3], X86LiftMode::Mode64, 8),
        (&[0xC3], X86LiftMode::Mode32, 4),
        (&[0xC2, 16, 0], X86LiftMode::Mode64, 24),
    ];
    let mut cases = Cases(0);
    for (instruction, mode, released) in returns {
        let size = if mode == X86LiftMode::Mode64 { 8 } else { 4 };
        let targets = Target::all(mode);
        for prefix in PREFIXES {
            let region = Region::of_transfer(prefix, instruction, mode);
            for (guest_rsp, hits) in [
                (BASE + 0x1000 - size, true),
                (BASE + 0x1FFF, false),
                (BASE + 0x2800, false),
            ] {
                for target in &targets {
                    let mut memory = Memory::new();
                    memory.write(guest_rsp, TARGET, size as usize);
                    let inline = memory.table();
                    let mut before = state_with(guest_rsp, cases.flags());
                    before.jit_read_tlb = inline.as_ptr() as u64;
                    let mut after = before.clone();
                    target.run(&region, &mut after, &mut memory);
                    target.assert_transferred(&after, &before, guest_rsp + released);
                    assert_eq!(memory.accesses, usize::from(!hits), "{guest_rsp:#x}");
                }
            }

            let mut memory = Memory::new();
            memory.refused = 1;
            let before = state_with(BASE + 0x100, cases.flags());
            let mut after = before.clone();
            targets[0].run(&region, &mut after, &mut memory);
            assert_refused(&after, &before);
            assert_eq!(memory.accesses, 1);
        }
    }
}

/// The memory helper of a transfer runs behind the store of the vector registers,
/// when those of the host have lost their upper halves.
#[test]
fn a_transfer_without_a_translation_keeps_the_vector_registers() {
    if !std::arch::is_x86_feature_detected!("avx2") {
        return;
    }
    let mode = X86LiftMode::Mode64;
    let add = [0xC5, 0xED, 0xFE, 0xCB]; // vpaddd ymm1, ymm2, ymm3
    let mut call = vec![0xE8];
    call.extend((TARGET.wrapping_sub(PC + 9) as i32).to_le_bytes());
    for (transfer, guest_rsp) in [(call.as_slice(), BASE + 0xF8), (&[0xC3], BASE + 0x108)] {
        let mut code = vec![HLT; CODE_SIZE];
        code[..4].copy_from_slice(&add);
        code[4..][..transfer.len()].copy_from_slice(transfer);
        let region = Region::new(PC, &code, mode);
        for next in [
            Next::Linked(0),
            Next::Unlinked,
            Next::Nothing(Prevention::NoEntry),
        ] {
            let target = Target::new(next, mode);
            for refused in [0, 1] {
                let mut memory = Memory::new();
                memory.write(BASE + 0x100, TARGET, 8);
                memory.refused = refused;
                let before = state_with(BASE + 0x100, 0);
                let mut after = before.clone();
                target.run(&region, &mut after, &mut memory);
                let mut zmm = before.zmm;
                zmm[1] = [7, 7, 7, 7, 0, 0, 0, 0];
                assert_eq!(after.zmm, zmm, "{transfer:02X?} {next:?} {refused}");
                assert_eq!(memory.accesses, 1);
                let is_completed = after.gpr[4] == guest_rsp;
                assert_eq!(is_completed, refused == 0);
            }
        }
    }
}

#[test]
fn a_transfer_to_a_refused_target_changes_nothing() {
    let targets = Target::all(X86LiftMode::Mode64);
    // ret; jmp rcx
    let transfers: [(&[u8], u64); 2] = [(&[0xC3], 8), (&[0xFF, 0xE1], 0)];
    let mut cases = Cases(0);
    for (transfer, released) in transfers {
        for prefix in PREFIXES {
            let region = Region::of_transfer(prefix, transfer, X86LiftMode::Mode64);
            for (pc, la57, is_canonical) in [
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
                for target in &targets {
                    let mut memory = Memory::new();
                    memory.write(BASE, pc, 8);
                    let mut before = state_with(BASE, cases.flags());
                    before.gpr[1] = pc;
                    before.cr4 = u64::from(la57) << 12;
                    let mut after = before.clone();
                    target.run(&region, &mut after, &mut memory);
                    if is_canonical {
                        assert_eq!(after.exit_pc, pc);
                        assert_eq!(after.gpr[4], BASE + released);
                        assert_eq!(after.retired_count, 103);
                        assert_eq!(after.rflags, before.rflags);
                    } else {
                        assert_refused(&after, &before);
                    }
                }
            }
        }
    }

    // In 32-bit code the target has to be within the limit of CS.
    let targets = Target::all(X86LiftMode::Mode32);
    for (transfer, released) in [([0xC3, HLT], 4), ([0xFF, 0xE1], 0)] {
        let region = Region::of_transfer(PREFIXES[0], &transfer, X86LiftMode::Mode32);
        for (limit, is_permitted) in [(0x50_0000, true), (0x4F_FFFF, false)] {
            for target in &targets {
                let mut memory = Memory::new();
                memory.write(BASE, 0x50_0000, 4);
                let mut before = state_with(BASE, cases.flags());
                before.gpr[1] = 0xF00D_0000_0050_0000;
                before.near_target_limit = limit;
                let mut after = before.clone();
                target.run(&region, &mut after, &mut memory);
                if is_permitted {
                    assert_eq!(after.exit_pc, 0x50_0000);
                    assert_eq!(after.gpr[4], BASE + released);
                    assert_eq!(after.retired_count, 103);
                } else {
                    assert_refused(&after, &before);
                }
            }
        }
    }
}

/// A CALL, its callee and the code behind it are three passes through the words
/// of the trampoline. The code behind the CALL starts with the flags in one of
/// them, or needs them in the host. One of the regions counts in its frame.
#[test]
fn a_callee_returns_into_the_middle_of_its_caller() {
    let mode = X86LiftMode::Mode64;
    for prefix in PREFIXES {
        let form = |counts_in_frame| Form {
            counts_in_frame,
            ..Form::DEFAULT
        };
        // stc; adc r8, 0; stc; ret
        let callee = [0xF9, 0x49, 0x83, 0xD0, 0x00, 0xF9, 0xC3];
        let callee = Region::with_form(TARGET, &callee, mode, form(!prefix.counts_in_frame));
        // adc r9, 0, behind instructions that leave the flags alone or not
        let mut code = vec![0xE8];
        code.extend((TARGET.wrapping_sub(PC + 5) as i32).to_le_bytes());
        code.extend(prefix.code);
        code.extend([0x49, 0x83, 0xD1, 0x00, HLT]);
        let caller = Region::with_form(PC, &code, mode, form(prefix.counts_in_frame));
        let return_pc = PC + 5;
        let continuation = caller.entry_at(return_pc).expect("an entry there");
        let mut table = vec![X86ChainEntry::EMPTY; X86_CHAIN_ENTRIES];
        table[x86_chain_slot(TARGET)] = callee.chain_entry();
        let place = usize::from(x86_chain_slot(return_pc) == x86_chain_slot(TARGET));
        table[x86_chain_slot(return_pc) + place] = caller.chain_entry_at(return_pc, continuation);

        let mut memory = Memory::new();
        let inline = memory.table();
        let mut state = state_with(BASE + 0x100, 0);
        state.jit_read_tlb = inline.as_ptr() as u64;
        state.jit_write_tlb = state.jit_read_tlb;
        (state.gpr[8], state.gpr[9]) = (10, 20);
        let gpr = state.gpr;
        caller.run(&mut state, &mut memory, &table, 1000, false);

        let mut expected = gpr;
        (expected[8], expected[9]) = (11, 21);
        assert_eq!(state.gpr, expected);
        assert_eq!(state.exit_pc, PC + code.len() as u64 - 1);
        // Five instructions, the callee with four, and none twice.
        assert_eq!(state.retired_count, 100 + 1 + 4 + 3);
        assert_eq!(memory.accesses, 0);
    }
}

/// The flags of the back edge are in the host, while an entry leaves them in the
/// frame.
#[test]
fn a_loop_at_the_entry_reads_the_flags_of_its_back_edge() {
    let mut code = vec![
        0x4C, 0x89, 0x03, // mov [rbx], r8
        0x49, 0x83, 0xD2, 0x00, // adc r10, 0
        0x4D, 0x8D, 0x40, 0x01, // lea r8, [r8 + 1]
        0x4D, 0x39, 0xC8, // cmp r8, r9
        0x75, 0xF0, // jne, to the first instruction
    ];
    code.push(HLT);
    let region = Region::new(PC, &code, X86LiftMode::Mode64);
    let table = vec![X86ChainEntry::EMPTY; X86_CHAIN_ENTRIES];
    for flags in [0, CF, STATUS] {
        for (passes, hits) in [(1, true), (4, true), (4, false)] {
            let mut memory = Memory::new();
            let inline = memory.table();
            let mut state = state_with(0x1234, flags);
            if hits {
                state.jit_write_tlb = inline.as_ptr() as u64;
            }
            state.gpr[3] = BASE;
            (state.gpr[8], state.gpr[9], state.gpr[10]) = (0, passes, 0);
            region.run(&mut state, &mut memory, &table, 1000, false);
            // R8 is below R9 at each back edge.
            let carries = (flags & CF) + passes - 1;
            assert_eq!(state.gpr[10], carries, "{flags:#x}, {passes} passes");
            assert_eq!(state.retired_count, 100 + 5 * passes);
            assert_eq!(memory.read(BASE, 8), passes - 1);
        }
    }
}
