//! Execution tests of the slices into which regions with exact bounds divide their
//! budget: where a loop ends for a budget, for a request, and after a callback.

use std::sync::atomic::{AtomicU32, Ordering};

#[cfg(target_arch = "aarch64")]
use super::aarch64::RiscVAarch64Lowerer as HostLowerer;
use super::engine::SLICE;
use super::region::{RiscVCallout, RiscVRegionExits};
#[cfg(target_arch = "x86_64")]
use super::x86_64::RiscVX86_64Lowerer as HostLowerer;
use crate::abi::riscv::RV_CALLOUT_NEXT;
use crate::abi::riscv::registers::{RiscVGuestRegs, RiscVLoadResult};
use crate::ir::types::{BlockId, FunctionId, SourceArch};
use crate::ir::{FunctionBuilder, Terminator};
use crate::lift::riscv::RiscVLifter;
use crate::lift::{LiftContext, SmirLifter};
use crate::lower::SmirLowerer;
use crate::runtime::executable_memory::ExecutableMemory;

/// `ld x5, 0(x6)`
const LOAD: u32 = 0x0003_3283;
/// `addi x7, x7, 1`
const COUNT: u32 = 0x0013_8393;

const HEAD: u64 = 0x1000;
/// Where the second block of the loop starts.
const SECOND: u64 = 0x2000;

/// What the callbacks do, and with whom they share it.
struct Runtime {
    calls: u64,
    /// The call that asks the hart to leave.
    requests_at: u64,
    request: AtomicU32,
    /// The call that takes the budget away.
    ends_at: u64,
    state: *mut RiscVGuestRegs,
}

impl Runtime {
    fn called(&mut self) {
        self.calls += 1;
        if self.calls == self.requests_at {
            self.request.store(1, Ordering::Relaxed);
        }
        if self.calls == self.ends_at {
            // SAFETY: `run` keeps the state alive during the call, and native code
            // expects changes of it by a callback.
            unsafe { (*self.state).retirement_budget = 0 };
        }
    }
}

macro_rules! host_fn {
    ($($item:tt)*) => {
        #[cfg(target_arch = "aarch64")]
        unsafe extern "C" $($item)*
        #[cfg(target_arch = "x86_64")]
        unsafe extern "sysv64" $($item)*
    };
}

// Loads the number of this call.
host_fn! {
    fn load(
        context: u64,
        _address: u64,
        _size: u64,
        _signed: u64,
        _block_retired: u64,
        _pc: u64,
    ) -> RiscVLoadResult {
        // SAFETY: The context is the `Runtime` of `run`, which does not use it before
        // native code returns.
        let runtime = unsafe { &mut *(context as *mut Runtime) };
        runtime.called();
        RiscVLoadResult {
            value: runtime.calls,
            success: 1,
        }
    }
}

host_fn! {
    fn callout(state: *mut RiscVGuestRegs, _guest_pc: u64, _token: u64) -> u64 {
        // SAFETY: As in `load`. Native code passes the state of `run`.
        unsafe { (*((*state).ctx as *mut Runtime)).called() };
        RV_CALLOUT_NEXT
    }
}

/// An endless loop. Its head has the instructions `head`, and its other block has two
/// or stands for an instruction that the runtime executes.
fn compile(head: &[u32], calls_out: bool) -> (ExecutableMemory, usize) {
    let mut builder = FunctionBuilder::new(FunctionId(0), HEAD);
    let mut context = LiftContext::new(SourceArch::RiscV64);
    let first = builder.current_block();
    let second = builder.create_block(SECOND);
    let mut add = |builder: &mut FunctionBuilder, start: u64, instructions: &[u32]| {
        for (pc, instruction) in (start..).step_by(4).zip(instructions) {
            let lifted = RiscVLifter::rv64gc()
                .lift_insn(pc, &instruction.to_le_bytes(), &mut context)
                .unwrap();
            for op in lifted.ops {
                builder.push_op(pc, op.kind);
            }
        }
    };
    add(&mut builder, HEAD, head);
    builder.set_terminator(Terminator::Branch { target: second });
    builder.switch_to_block(second);
    let mut exits = RiscVRegionExits {
        exact_budget: true,
        ..RiscVRegionExits::default()
    };
    if calls_out {
        let callout = RiscVCallout {
            guest_pc: SECOND,
            token: 0,
        };
        exits.callouts.insert(second, callout);
    } else {
        add(&mut builder, SECOND, &[COUNT, COUNT]);
    }
    builder.set_terminator(Terminator::Branch { target: first });

    let counts = [
        (first, head.len() as u64),
        (second, if calls_out { 1 } else { 2 }),
    ];
    let mut lowerer = HostLowerer::new();
    lowerer.set_block_insn_counts(counts.into());
    let edge: (BlockId, BlockId) = (second, first);
    lowerer.set_backedges([(edge, HEAD)].into());
    lowerer.set_region_exits(exits);
    let entry = lowerer
        .lower_function(&builder.finish())
        .unwrap()
        .entry_offset;
    let code = lowerer.finalize().unwrap();
    (ExecutableMemory::new(&code).unwrap(), entry)
}

/// Run the loop with `runtime` until it leaves for `EXIT_BUDGET`.
fn run(
    (memory, entry): &(ExecutableMemory, usize),
    budget: u64,
    runtime: &mut Runtime,
) -> RiscVGuestRegs {
    let mut state = RiscVGuestRegs {
        retirement_budget: budget,
        insn_fallback_fn: callout as *const () as u64,
        load_fn: load as *const () as u64,
        exit_request_ptr: runtime.request.as_ptr() as u64,
        exit_reason: u64::MAX,
        ..RiscVGuestRegs::default()
    };
    runtime.state = &raw mut state;
    state.ctx = &raw mut *runtime as u64;
    // SAFETY: The lowerer emitted the entry for this ABI, and every callback that the
    // instructions use is set in `state`.
    unsafe { memory.run_riscv(*entry, &mut state) };
    assert_eq!(state.exit_reason, RiscVGuestRegs::EXIT_BUDGET);
    state
}

fn runtime() -> Runtime {
    Runtime {
        calls: 0,
        requests_at: 0,
        request: AtomicU32::new(0),
        ends_at: 0,
        state: std::ptr::null_mut(),
    }
}

/// The PC and the retired count at which a loop with blocks of 3 and 2 instructions
/// ends for a bound of `limit`.
fn expected(limit: u64) -> (u64, u64) {
    let loops = limit / 5;
    if limit % 5 >= 3 {
        (SECOND, 5 * loops + 3)
    } else {
        (HEAD, 5 * loops)
    }
}

#[test]
fn a_budget_of_several_slices_is_exact() {
    let code = compile(&[COUNT; 3], false);
    let slice = SLICE as u64;
    for budget in [0, 2, 3, 4, 5]
        .into_iter()
        .chain((1..4).flat_map(|slices| slices * slice - 6..slices * slice + 6))
    {
        let state = run(&code, budget, &mut runtime());
        assert_eq!((state.pc, state.retired_count), expected(budget));
        assert_eq!(state.x[7], state.retired_count, "budget {budget}");
    }
}

#[test]
fn a_request_ends_a_loop_after_its_slice() {
    let code = compile(&[COUNT; 3], false);
    let mut runtime = runtime();
    runtime.request.store(1, Ordering::Relaxed);
    let state = run(&code, u64::MAX, &mut runtime);
    assert_eq!((state.pc, state.retired_count), expected(SLICE as u64));
    assert_eq!(state.x[7], state.retired_count);
}

/// Callbacks reload the budget. If that began another slice, a loop with a callback in
/// each iteration would never see a request.
#[test]
fn callbacks_do_not_make_a_slice_longer() {
    for calls_out in [false, true] {
        let code = compile(&[LOAD, COUNT, COUNT], calls_out);
        let mut runtime = runtime();
        runtime.requests_at = 10;
        let state = run(&code, u64::MAX, &mut runtime);
        let slice = SLICE as u64;
        assert!(state.retired_count <= slice, "callout: {calls_out}");
        assert!(state.retired_count > slice - 3, "callout: {calls_out}");
    }
}

/// The value of the load still reaches its register, and the block of the load is
/// complete.
#[test]
fn a_load_can_end_native_code_at_the_next_block() {
    let code = compile(&[LOAD, COUNT, COUNT], false);
    let mut runtime = runtime();
    runtime.ends_at = 7;
    let state = run(&code, u64::MAX, &mut runtime);
    assert_eq!(runtime.calls, 7);
    assert_eq!((state.pc, state.retired_count), (SECOND, 6 * 5 + 3));
    assert_eq!((state.x[5], state.x[7]), (7, 6 * 4 + 2));
}
