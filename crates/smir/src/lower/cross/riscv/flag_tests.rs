//! Execution tests of the floating-point flags at the borders of native code:
//! entries, exits and calls to functions that raise host flags themselves.

use std::hint::black_box;

#[cfg(target_arch = "aarch64")]
use super::aarch64::RiscVAarch64Lowerer as HostLowerer;
use super::region::{RiscVCallout, RiscVRegionExits};
#[cfg(target_arch = "x86_64")]
use super::x86_64::RiscVX86_64Lowerer as HostLowerer;
use crate::abi::riscv::registers::{RiscVGuestRegs, RiscVLoadResult};
use crate::abi::riscv::{RV_CALLOUT_NEXT, RV_CHAIN_ENTRIES, RvChainEntry};
use crate::ir::types::{FunctionId, SourceArch};
use crate::ir::{FunctionBuilder, Terminator};
use crate::lift::riscv::RiscVLifter;
use crate::lift::{LiftContext, SmirLifter};
use crate::lower::SmirLowerer;
use crate::runtime::executable_memory::ExecutableMemory;

/// `fdiv.d f1, f2, f3` in the dynamic rounding mode.
const DIVIDE: u32 = 0x1a31_70d3;
/// `csrr x16, fcsr`
const READ_FCSR: u32 = 0x0030_2873;
/// `ld x5, 0(x6)`
const LOAD: u32 = 0x0003_3283;

const INEXACT: u64 = 1;
const OVERFLOW: u64 = 1 << 2;
const INVALID: u64 = 1 << 4;

macro_rules! host_fn {
    ($($item:tt)*) => {
        #[cfg(target_arch = "aarch64")]
        unsafe extern "C" $($item)*
        #[cfg(target_arch = "x86_64")]
        unsafe extern "sysv64" $($item)*
    };
}

/// Raise the division-by-zero and the inexact flag of the host.
fn raise_host_flags() {
    for divisor in [0.0, 3.0] {
        black_box(black_box(1f64) / black_box(divisor));
    }
}

// Reports `fcsr` in `x14` and replaces it with `x15`.
host_fn! {
    fn replace_fcsr(state: *mut RiscVGuestRegs, _guest_pc: u64, _token: u64) -> u64 {
        // SAFETY: Native code passes the exclusive state of the caller.
        let state = unsafe { &mut *state };
        state.x[14] = state.fcsr;
        state.fcsr = state.x[15];
        raise_host_flags();
        RV_CALLOUT_NEXT
    }
}

host_fn! {
    fn load(
        _context: u64,
        address: u64,
        _size: u64,
        _signed: u64,
        _block_retired: u64,
        _pc: u64,
    ) -> RiscVLoadResult {
        raise_host_flags();
        RiscVLoadResult {
            value: address + 1,
            success: 1,
        }
    }
}

/// Consecutive instructions at `start`, between which `None` calls
/// [`replace_fcsr`]. The code after them is found in the chain table.
fn compile(start: u64, instructions: &[Option<u32>]) -> (ExecutableMemory, usize) {
    let mut builder = FunctionBuilder::new(FunctionId(0), start);
    let mut context = LiftContext::new(SourceArch::RiscV64);
    let mut exits = RiscVRegionExits {
        chained: true,
        ..RiscVRegionExits::default()
    };
    for (pc, instruction) in (start..).step_by(4).zip(instructions) {
        let block = builder.create_block(pc);
        builder.set_terminator(Terminator::Branch { target: block });
        builder.switch_to_block(block);
        let Some(instruction) = instruction else {
            let callout = RiscVCallout {
                guest_pc: pc,
                token: 0,
            };
            exits.callouts.insert(block, callout);
            continue;
        };
        let lifted = RiscVLifter::rv64gc()
            .lift_insn(pc, &instruction.to_le_bytes(), &mut context)
            .unwrap();
        for op in lifted.ops {
            builder.push_op(pc, op.kind);
        }
    }
    builder.set_terminator(Terminator::Return { values: vec![] });

    let mut lowerer = HostLowerer::new();
    lowerer.set_region_exits(exits);
    let entry = lowerer
        .lower_function(&builder.finish())
        .unwrap()
        .entry_offset;
    let code = lowerer.finalize().unwrap();
    (ExecutableMemory::new(&code).unwrap(), entry)
}

/// State for code that divides 1 by `divisor`.
fn state(divisor: f64, fcsr: u64) -> RiscVGuestRegs {
    let mut state = RiscVGuestRegs {
        retirement_budget: u64::MAX,
        insn_fallback_fn: replace_fcsr as *const () as u64,
        load_fn: load as *const () as u64,
        fcsr,
        ..RiscVGuestRegs::default()
    };
    state.f[2] = 1f64.to_bits();
    state.f[3] = divisor.to_bits();
    state
}

/// Run the instructions. The host starts with flags the guest has not raised.
fn run(instructions: &[Option<u32>], state: &mut RiscVGuestRegs) {
    let (memory, entry) = compile(0x1000, instructions);
    raise_host_flags();
    // SAFETY: The lowerer above emitted the entry for this ABI, and every
    // callback pointer that the instructions use is set in `state`.
    unsafe { memory.run_riscv(entry, state) };
}

#[test]
fn flags_of_the_host_do_not_reach_the_guest() {
    for fcsr in [0, INEXACT, OVERFLOW] {
        for (instructions, divisor, raised) in [
            (vec![Some(LOAD)], 1.0, 0),
            (vec![Some(DIVIDE)], 1.0, 0),
            (vec![Some(DIVIDE)], 3.0, INEXACT),
            (vec![Some(DIVIDE), Some(LOAD)], 1.0, 0),
            (vec![Some(LOAD), Some(DIVIDE), Some(LOAD)], 3.0, INEXACT),
        ] {
            let mut state = state(divisor, fcsr);
            run(&instructions, &mut state);
            let what = format!("{instructions:x?} by {divisor} from {fcsr:#x}");
            assert_eq!(state.fcsr, fcsr | raised, "{what}");
            let loaded = u64::from(instructions.contains(&Some(LOAD)));
            assert_eq!(state.x[5], loaded, "{what}");
        }
    }
}

/// The second region has no floating-point operation and therefore no host
/// environment of its own.
#[test]
fn the_next_region_sees_flags_of_the_one_before() {
    /// `csrrci x16, fflags, 1`
    const CLEAR_INEXACT: u32 = 0x0010_f873;
    let (first, entry) = compile(0x1000, &[Some(DIVIDE)]);
    for (instruction, remaining) in [(READ_FCSR, INEXACT), (CLEAR_INEXACT, 0)] {
        let (second, _) = compile(0x1004, &[Some(instruction), Some(LOAD)]);
        let mut table = vec![RvChainEntry::INVALID; RV_CHAIN_ENTRIES];
        table[RvChainEntry::index(0x1004, 7)] = RvChainEntry {
            pc: 0x1004,
            context: 7,
            code: second.as_ptr() as u64,
            region: 0,
        };
        for fcsr in [0, INEXACT, OVERFLOW] {
            let mut state = state(3.0, fcsr);
            state.chain_table_ptr = table.as_ptr() as u64;
            state.chain_context = 7;
            // SAFETY: The lowerer emitted both entries for this ABI. The table
            // and every callback pointer they use outlive the call.
            unsafe { first.run_riscv(entry, &mut state) };
            assert_eq!(state.pc, 0x100c);
            assert_eq!(state.x[16], fcsr | INEXACT, "{instruction:#x} {fcsr:#x}");
            let expected = fcsr & !INEXACT | remaining;
            assert_eq!(state.fcsr, expected, "{instruction:#x} {fcsr:#x}");
        }
    }
}

#[test]
fn callouts_see_and_replace_every_flag() {
    for replacement in [0, INEXACT, INVALID | OVERFLOW] {
        for (divisor, raised) in [(1.0, 0), (3.0, INEXACT)] {
            let before = [Some(DIVIDE), None];
            let after = [Some(DIVIDE), None, Some(READ_FCSR)];
            let again = [Some(DIVIDE), None, Some(DIVIDE), Some(READ_FCSR)];
            for (instructions, expected) in [
                (&before[..], replacement),
                (&after[..], replacement),
                (&again[..], replacement | raised),
            ] {
                let mut state = state(divisor, OVERFLOW);
                state.x[15] = replacement;
                run(instructions, &mut state);
                let what = format!("{instructions:x?} by {divisor}, then {replacement:#x}");
                assert_eq!(state.x[14], OVERFLOW | raised, "{what}");
                assert_eq!(state.fcsr, expected, "{what}");
                if instructions.last() == Some(&Some(READ_FCSR)) {
                    assert_eq!(state.x[16], expected, "{what}");
                }
            }
        }
    }
}
