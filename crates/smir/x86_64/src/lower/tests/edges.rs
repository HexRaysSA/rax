//! Loops that stop at the edge where the count reaches the limit, with the
//! registers and the status flags of their last instruction.

use std::collections::HashMap;

use super::compact::native::{BASE, Memory, STATUS, state};
use super::flag_setters::{SETTERS, VALUES};
use super::*;
use crate::SmirLowerer;
use crate::admission::{ExecMem, GuestRegs};
use rax_smir::abi::x86_64::X86_LOOP_SLICE;
use rax_smir::ir::X86LiftMode;

const PC: u64 = 0x40_1000;
const AF: u64 = 1 << 4;
/// An element with an entry in the inline table.
const HIT: u64 = BASE + 0x100;

/// `mfence`, which keeps a region from counting in its frame.
const FENCE: [u8; 3] = [0x0F, 0xAE, 0xF0];
/// Three instructions `mov rax, [rsi]`. A region with fewer accesses lends no
/// registers.
const LOADS: [u8; 9] = [0x48, 0x8B, 0x06, 0x48, 0x8B, 0x06, 0x48, 0x8B, 0x06];

/// How a region counts and compares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Form {
    in_frame: bool,
    lends: bool,
}

const FORMS: [Form; 4] = [
    Form {
        in_frame: true,
        lends: false,
    },
    Form {
        in_frame: true,
        lends: true,
    },
    Form {
        in_frame: false,
        lends: false,
    },
    Form {
        in_frame: false,
        lends: true,
    },
];

impl Form {
    /// The code in front of the loop, and the number of its instructions.
    fn prefix(self) -> (Vec<u8>, u64) {
        let mut code = Vec::new();
        let mut instructions = 0;
        if !self.in_frame {
            code.extend(FENCE);
            instructions += 1;
        }
        if self.lends {
            code.extend(LOADS);
            instructions += 3;
        }
        (code, instructions)
    }
}

/// A region with an endless loop.
struct Loop {
    code: Vec<u8>,
    exec: ExecMem,
    entry: usize,
    /// Guest PC of the first instruction of the loop.
    head: u64,
}

impl Loop {
    /// The loop consists of `body` and a `jmp`. Without a `form`, the region
    /// leaves at the end of the first pass, and has nothing in front of the loop.
    fn new(form: Option<Form>, body: &[u8]) -> Self {
        let (mut guest, _) = form.map(Form::prefix).unwrap_or_default();
        let head = guest.len();
        guest.extend(body);
        guest.push(0xE9);
        let distance = guest.len() + 4 - head;
        guest.extend((-(distance as i32)).to_le_bytes());
        Self::of_code(form, &guest, head)
    }

    /// Region of `guest`, whose loop starts at the offset `head`.
    fn of_code(form: Option<Form>, guest: &[u8], head: usize) -> Self {
        let head = PC + head as u64;
        let mut lifter = X86_64Lifter::strict();
        lifter.set_mode(X86LiftMode::Mode64);
        lifter.set_interpreter_frontiers(true);
        lifter.set_instruction_retirement(true);
        let mut context = LiftContext::new(SourceArch::X86_64);
        let function = lifter
            .lift_function_from_slice(PC, guest, &mut context)
            .unwrap_or_else(|error| panic!("{guest:02X?}: {error:?}"));
        let pcs: HashMap<_, _> = function
            .blocks
            .iter()
            .map(|block| (block.id, block.guest_pc))
            .collect();
        let mut edges = HashMap::new();
        for block in &function.blocks {
            for target in block.terminator.successors() {
                if pcs[&target] <= block.guest_pc {
                    edges.insert((block.id, target), pcs[&target]);
                }
            }
        }
        assert!(!edges.is_empty());
        let stores_condition = |block: &&SmirBlock| {
            matches!(
                block.ops[..],
                [
                    SmirOp {
                        kind: OpKind::SetCC { .. },
                        ..
                    },
                    SmirOp {
                        kind: OpKind::Store { .. },
                        ..
                    }
                ]
            )
        };
        let staged = function.blocks.iter().filter(stores_condition);

        let mut lowerer = X86_64Lowerer::new();
        lowerer.set_staged_blocks(staged.map(|block| block.id).collect());
        lowerer.set_mem_helpers(true);
        lowerer.set_jit_fault_deopt_guards(true);
        lowerer.set_page_loops(false);
        lowerer.set_native_exit_edges(edges);
        lowerer.set_budgeted_native_exit_edges(form.is_some());
        lowerer.set_borrowed_registers(form.is_some_and(|form| form.lends));
        let result = lowerer
            .lower_function(&function)
            .unwrap_or_else(|error| panic!("{guest:02X?}: {error:?}"));
        assert!(result.relocations.is_empty());
        if let Some(form) = form {
            // The guard of an APX instruction does not permit a count in the frame.
            let mut ops = function.blocks.iter().flat_map(|block| &block.ops);
            let has_guard = ops.any(|op| matches!(op.kind, OpKind::X86RequireApx));
            let in_frame = lowerer.allowance.is_some();
            assert_eq!(in_frame, form.in_frame && !has_guard, "{guest:02X?}");
            assert_eq!(lowerer.lent_registers().is_empty(), !form.lends);
        }
        let code = lowerer.finalize().expect("finalize");
        Self {
            exec: ExecMem::new(&code).expect("map the code"),
            code,
            entry: result.entry_offset,
            head,
        }
    }

    /// Run the region with the memory in `state` until it leaves.
    fn run(&self, state: &mut GuestRegs) {
        self.exec.run(self.entry, state);
    }
}

/// `setc al; sets ah; setz bl; setp bh; seto dil`
const READ_FLAGS: [u8; 16] = [
    0x0F, 0x92, 0xC0, 0x0F, 0x98, 0xC4, 0x0F, 0x94, 0xC3, 0x0F, 0x9A, 0xC7, 0x40, 0x0F, 0x90, 0xC7,
];

#[test]
fn a_loop_leaves_with_the_flags_of_its_last_instruction() {
    for setter in &SETTERS {
        let register = setter.on_rcx.map_or(1, |(_, register)| register);
        let compared = if setter.is_logical { !AF } else { !0 };
        // The first instruction of a pass needs the flags of the last one, or
        // most of them have no use.
        for (reads, instructions) in [(&READ_FLAGS[..], 7), (&[][..], 2)] {
            let body = [reads, setter.code].concat();
            let pass = Loop::new(None, &body);
            for form in FORMS {
                let (_, before_loop) = form.prefix();
                let region = Loop::new(Some(form), &body);
                for (case, values) in VALUES.into_iter().enumerate() {
                    let mut memory = Memory::new();
                    memory.write(HIT + 0x20, values.1, 8);
                    let table = memory.table();
                    let mut start = state();
                    start.gpr[register] = values.0;
                    start.gpr[2] = values.1;
                    start.gpr[6] = HIT;
                    start.rflags = if case % 2 == 0 { 2 } else { 2 | STATUS };
                    start.apx_enabled = 1;
                    start.jit_read_tlb = table.as_ptr() as u64;
                    start.jit_write_tlb = start.jit_read_tlb;
                    start.ctx = &raw mut memory as u64;
                    start.retired_count = if case % 3 == 0 { u64::MAX - 5 } else { 100 };

                    let limits = [
                        1,
                        before_loop + instructions,
                        before_loop + instructions + 1,
                        before_loop + 3 * instructions,
                        before_loop + 4 * instructions + 1,
                    ];
                    for limit in limits {
                        let mut expected = start.clone();
                        if form.lends {
                            expected.gpr[0] = memory.read(HIT, 8);
                        }
                        let mut retired = before_loop;
                        while retired == before_loop || retired < limit {
                            pass.run(&mut expected);
                            retired += instructions;
                        }
                        let mut actual = start.clone();
                        actual.permit_loops(limit, false);
                        region.run(&mut actual);

                        let context = format!(
                            "{:02X?} {form:?} {values:x?} {limit} {instructions}",
                            setter.code
                        );
                        let count = actual.retired_count.wrapping_sub(start.retired_count);
                        assert_eq!(count, retired, "{context}");
                        assert_eq!(actual.gpr, expected.gpr, "{context}");
                        assert_eq!(actual.exit_pc, region.head, "{context}");
                        let difference = (actual.rflags ^ expected.rflags) & compared;
                        assert_eq!(difference, 0, "{context}");
                    }
                }
            }
        }
    }
}

/// Instructions that the endless loop of `inc rcx` completes with these limits.
fn retired(form: Form, start: u64, limit: u64, request: Option<u32>, is_known: bool) -> u64 {
    let region = Loop::new(Some(form), &[0x48, 0xFF, 0xC1]);
    // A helper would look for the request.
    let mut memory = Memory::new();
    let table = memory.table();
    let mut state = state();
    state.gpr[1] = 0;
    state.gpr[6] = HIT;
    state.jit_read_tlb = table.as_ptr() as u64;
    state.ctx = &raw mut memory as u64;
    state.retired_count = start;
    if let Some(request) = &request {
        state.exit_request_ptr = &raw const *request as u64;
    }
    state.permit_loops(limit, is_known);
    region.run(&mut state);
    let count = state.retired_count.wrapping_sub(start);
    let (_, before_loop) = form.prefix();
    assert_eq!(count, before_loop + 2 * state.gpr[1]);
    count
}

#[test]
fn a_loop_can_run_for_several_slices() {
    let slice = X86_LOOP_SLICE;
    for form in FORMS {
        let (_, before_loop) = form.prefix();
        for start in [0, u64::MAX - 7, u64::MAX - slice, i64::MAX as u64 - 9] {
            for limit in [
                slice - 1,
                slice,
                slice + 1,
                slice + 2,
                2 * slice,
                3 * slice + 5,
            ] {
                let passes = (limit - before_loop).div_ceil(2);
                for request in [None, Some(0)] {
                    let count = retired(form, start, limit, request, false);
                    assert_eq!(count, before_loop + 2 * passes, "{form:?} {start} {limit}");
                }
            }
        }
    }
}

#[test]
fn a_request_ends_a_loop_after_a_slice() {
    let slice = X86_LOOP_SLICE;
    for form in FORMS {
        let (_, before_loop) = form.prefix();
        // The limit of the first slice does not know the request.
        let count = retired(form, 77, 5 * slice, Some(1), false);
        let passes = (slice - before_loop).div_ceil(2);
        assert_eq!(count, before_loop + 2 * passes, "{form:?}");
        let count = retired(form, 77, 5 * slice, Some(1 << 31), true);
        assert_eq!(count, before_loop + 2, "{form:?}");
    }
}

/// A helper that asks the region to leave.
struct Asking {
    request: u32,
    accesses: u64,
    /// Number of the access that makes the request, from 1.
    asks_at: u64,
}

#[repr(C)]
struct Loaded {
    value: u64,
    ok: u64,
}

extern "C" fn load_and_ask(asking: *mut Asking, _: u64, _: u32, _: u32) -> Loaded {
    // SAFETY: the state holds a pointer to a live `Asking`, and nothing else uses
    // it while the region runs.
    let asking = unsafe { &mut *asking };
    asking.accesses += 1;
    if asking.accesses == asking.asks_at {
        asking.request = 4;
    }
    Loaded { value: 1, ok: 1 }
}

#[test]
fn a_request_of_a_helper_ends_the_loop_at_the_next_edge() {
    // .head: mov rax, [rsi]; add rcx, rax; mov rax, [rsi]; jmp .head
    let body = [
        0x48, 0x8B, 0x06, 0x48, 0x01, 0xC1, 0x48, 0x8B, 0x06, 0xE9, 0xF2, 0xFF, 0xFF, 0xFF,
    ];
    for form in FORMS {
        let (mut guest, before_loop) = form.prefix();
        let head = guest.len();
        guest.extend(body);
        let region = Loop::of_code(Some(form), &guest, head);
        let in_front = if form.lends { 3 } else { 0 };
        for (access, passes) in [(1, 1), (2, 1), (3, 2), (20, 10)] {
            let mut asking = Asking {
                request: 0,
                accesses: 0,
                asks_at: in_front + access,
            };
            let mut state = state();
            state.load_fn = load_and_ask as usize as u64;
            state.ctx = &raw mut asking as u64;
            state.exit_request_ptr = &raw const asking.request as u64;
            state.gpr[1] = 0;
            state.retired_count = 9;
            state.permit_loops(1000, false);
            region.run(&mut state);
            let context = format!("{form:?} {access}");
            assert_eq!(state.gpr[1], passes, "{context}");
            let count = 9 + before_loop + 4 * passes;
            assert_eq!(state.retired_count, count, "{context}");
            assert_eq!(state.exit_pc, region.head, "{context}");
            // Without the request, the loop runs up to its limit again.
            asking.request = 0;
            state.permit_loops(40, false);
            region.run(&mut state);
            assert!(state.retired_count >= count + 40, "{context}");
        }
    }
}

#[test]
fn a_store_of_a_condition_counts_where_its_region_does() {
    // .head: setnz [rsi + 8]; add rcx, -1; jmp .head
    let body = [0x0F, 0x95, 0x46, 0x08, 0x48, 0x83, 0xC1, 0xFF];
    for form in FORMS {
        let (_, before_loop) = form.prefix();
        let region = Loop::new(Some(form), &body);
        for limit in [1, 7, 10, 3000, 2 * X86_LOOP_SLICE] {
            let passes = limit.saturating_sub(before_loop).div_ceil(3).max(1);
            // RCX is zero behind the last pass but one, or behind an earlier one.
            for (rcx, stored) in [(passes.wrapping_sub(1), 0), (passes / 2, 1)] {
                if passes < 3 {
                    continue;
                }
                let mut memory = Memory::new();
                let table = memory.table();
                let mut state = state();
                state.jit_read_tlb = table.as_ptr() as u64;
                state.jit_write_tlb = state.jit_read_tlb;
                state.ctx = &raw mut memory as u64;
                (state.gpr[1], state.gpr[6]) = (rcx, HIT);
                state.retired_count = 100;
                state.permit_loops(limit, false);
                region.run(&mut state);
                let context = format!("{form:?} {limit} {rcx}");
                assert_eq!(state.gpr[1], rcx.wrapping_sub(passes), "{context}");
                let count = 100 + before_loop + 3 * passes;
                assert_eq!(state.retired_count, count, "{context}");
                assert_eq!(memory.read(HIT + 8, 1), stored, "{context}");
            }
        }
    }
}

#[test]
fn an_edge_of_a_region_with_a_count_in_its_frame_is_one_subtraction() {
    // .head: cmp rcx, rdx; jmp .head
    let form = FORMS[0];
    let code = Loop::new(Some(form), &[0x48, 0x39, 0xD1]).code;
    // sub qword [rbp + disp8], 2; jg rel32
    let edges = code.windows(7).filter(|bytes| {
        let displacement = bytes[3];
        *bytes == [0x48, 0x83, 0x6D, displacement, 2, 0x0F, 0x8F]
    });
    assert_eq!(edges.count(), 1, "{code:02X?}");
}
