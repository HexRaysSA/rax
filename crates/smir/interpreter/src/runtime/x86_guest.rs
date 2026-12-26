//! Instruction helper of x86-64 guest regions on an AArch64 host.
//!
//! [`x86_aarch64_op_helper`] runs the SMIR operations of one guest instruction
//! on the interpreter. Native code publishes its registers into
//! [`Aarch64GuestRegs`] and [`X86A64ExtState`], the helper copies the registers
//! that the instruction uses into an interpreter context, and copies the results
//! back if all operations complete. If one raises an exception or a memory
//! access fails, the published registers stay as they were and native code
//! leaves the region at the start of the guest instruction.

mod memory;

use std::cell::RefCell;

use memory::{ByteHelperMemory, Store};

use crate::context::{ArchRegState, SmirContext};
use crate::interpret::{
    SmirInterpreter, X86_EXP2_COEFFICIENTS, X86_RCP14_COEFFICIENTS, X86_RCP28_COEFFICIENTS,
    X86_RSQRT14_COEFFICIENTS, X86_RSQRT28_COEFFICIENTS,
};
use rax_smir::abi::aarch64::Aarch64GuestRegs;
use rax_smir::abi::aarch64::x86_guest::{
    X86A64EstimateTable, X86A64ExtState, X86A64HelperOp, fpsr_to_mxcsr_status, merge_mxcsr_status,
    mxcsr_to_fpcr, rflags_from_regs, set_regs_rflags,
};
use rax_smir::ir::context::X86RegState;
use rax_smir::ir::flags::MaterializedFlags;
use rax_smir::ir::ops::{OpKind, SmirOp, X86X87ControlKind};
use rax_smir::lower::aarch64::host_has_afp;

/// Coefficients for `VRCP14`, `VRSQRT14`, `VEXP2`, `VRCP28` and `VRSQRT28` in native
/// code. The address belongs in `X86A64ExtState::estimate_table`.
pub static X86_AARCH64_ESTIMATE_TABLE: X86A64EstimateTable = estimate_table();

const fn estimate_table() -> X86A64EstimateTable {
    let mut table = [0; X86A64ExtState::ESTIMATE_WORDS];
    let mut index = 0;
    while index < 64 {
        let (slope, offset) = X86_RCP14_COEFFICIENTS[index];
        table[index] = (slope | (2 * offset) << 10) as u32;
        // The interpreter has the parity of the unbiased exponent in bit 0 of
        // the index. The bias is odd.
        let is_odd = index >> 5 == 0;
        let (slope, offset) = X86_RSQRT14_COEFFICIENTS[2 * (index & 31) + is_odd as usize];
        table[X86A64ExtState::ESTIMATE_ROOT_ENTRY + index] = (slope | offset << 10) as u32;
        index += 1;
    }

    // The scales of the interpreter, which uses 53 fraction bits as well.
    let mut index = 0;
    while index < X86_EXP2_COEFFICIENTS.len() {
        let (a, b, c) = X86_EXP2_COEFFICIENTS[index];
        let first = X86A64ExtState::ESTIMATE_POWER_ENTRY + 4 * index;
        set_quadratic_function(&mut table, first, a << 24, (b << 9) as i32, (c << 9) as i32);
        index += 1;
    }
    let first = X86A64ExtState::ESTIMATE_RECIPROCAL28_ENTRY;
    set_approx28_functions(&mut table, first, &X86_RCP28_COEFFICIENTS);
    let first = X86A64ExtState::ESTIMATE_ROOT28_ENTRY;
    set_approx28_functions(&mut table, first, &X86_RSQRT28_COEFFICIENTS);
    table
}

const fn set_approx28_functions(
    table: &mut X86A64EstimateTable,
    first: usize,
    coefficients: &[(u64, u64, u64)],
) {
    let mut index = 0;
    while index < coefficients.len() {
        let (a, b, c) = coefficients[index];
        let b = (b as i32 - 0x40_0000) << 3;
        set_quadratic_function(table, first + 4 * index, a << 20, b, (c << 3) as i32);
        index += 1;
    }
}

const fn set_quadratic_function(
    table: &mut X86A64EstimateTable,
    first: usize,
    a: u64,
    b: i32,
    c: i32,
) {
    table[first] = a as u32;
    table[first + 1] = (a >> 32) as u32;
    table[first + 2] = b as u32;
    table[first + 3] = c as u32;
}

/// Interpreter, register file and store buffer that one thread keeps between
/// helper calls.
struct Evaluator {
    interpreter: SmirInterpreter,
    context: SmirContext,
    stores: Vec<Store>,
}

impl Evaluator {
    fn new() -> Self {
        Self {
            interpreter: SmirInterpreter::new(),
            context: SmirContext::new_x86_64(),
            stores: Vec::new(),
        }
    }
}

thread_local! {
    static EVALUATOR: RefCell<Evaluator> = RefCell::new(Evaluator::new());
}

/// The implementation of [`X86A64OpHelper`](rax_smir::abi::aarch64::x86_guest::X86A64OpHelper)
/// for `X86A64ExtState::op_helper_fn`.
///
/// # Safety
/// `state` must point to a register state that nothing else accesses during the
/// call. Its `x86_ext_ptr` must point to an extension state under the same
/// condition, with valid byte helper pointers. `instruction` must point to a
/// live descriptor.
pub unsafe extern "C" fn x86_aarch64_op_helper(
    state: *mut Aarch64GuestRegs,
    instruction: *const X86A64HelperOp,
) -> u64 {
    // SAFETY: the caller guarantees a live descriptor.
    let instruction = unsafe { &*instruction };
    let done = EVALUATOR.with(|evaluator| {
        // A byte helper can reach another region on the same thread.
        match evaluator.try_borrow_mut() {
            // SAFETY: the contract of this function is that of `execute`.
            Ok(mut evaluator) => unsafe { execute(&mut evaluator, state, instruction) },
            // SAFETY: as above.
            Err(_) => unsafe { execute(&mut Evaluator::new(), state, instruction) },
        }
    });
    if done {
        X86A64ExtState::HELPER_DONE
    } else {
        X86A64ExtState::HELPER_EXIT
    }
}

/// Run the instruction and return whether it completed.
///
/// # Safety
/// The contract of [`x86_aarch64_op_helper`] applies.
unsafe fn execute(
    evaluator: &mut Evaluator,
    state: *mut Aarch64GuestRegs,
    instruction: &X86A64HelperOp,
) -> bool {
    let Some(first) = instruction.ops.first() else {
        return true;
    };
    // SAFETY: the caller guarantees exclusive access. The references end before
    // an operation runs, because the byte helpers access the state as well.
    let (regs, ext) = unsafe {
        let ext = (*state).x86_ext_ptr as *mut X86A64ExtState;
        (&*state, &*ext)
    };
    if !x87_is_available(&instruction.ops, ext) {
        return false;
    }
    // SAFETY: the caller guarantees valid pointers for the whole call.
    let mut memory = unsafe { ByteHelperMemory::new(state, ext, &mut evaluator.stores) };
    let context = &mut evaluator.context;
    context.exit_reason = None;
    context.pc = first.guest_pc;
    context.vregs.clear();
    context.flags.lazy = None;
    let initial_rflags = MaterializedFlags::from_rflags(rflags_from_regs(regs, ext.rflags));
    context.flags.materialized = initial_rflags;
    let ArchRegState::X86_64(x86) = &mut context.arch_regs else {
        return false;
    };
    import_registers(x86, regs, ext, instruction);
    x86.rip = first.guest_pc;

    for op in &instruction.ops {
        let result = evaluator.interpreter.execute_op(context, &mut memory, op);
        if result.is_err() || context.exit_reason.is_some() {
            context.exit_reason = None;
            return false;
        }
    }

    context.flags.materialize_all();
    let rflags = context.flags.materialized.to_rflags();
    let ArchRegState::X86_64(x86) = &context.arch_regs else {
        return false;
    };
    if !memory.commit() {
        return false;
    }
    // SAFETY: the instruction is complete, so no byte helper runs any more.
    let (regs, ext) = unsafe {
        let ext = (*state).x86_ext_ptr as *mut X86A64ExtState;
        (&mut *state, &mut *ext)
    };
    export_registers(x86, regs, ext, instruction);
    // Native code can keep flags in other registers while the instruction does
    // not define them, so leave the published homes alone then.
    if rflags != initial_rflags.to_rflags() {
        set_regs_rflags(regs, rflags);
    }
    true
}

/// Whether no x87 operation raises #NM, or #MF for an exception that is already
/// pending (Intel SDM volume 1, sections 8.3.12 and 8.7). The SMIR interpreter
/// checks these conditions only for some operations. With CR0.NE clear a pending
/// exception is reported through FERR#, which also needs the direct CPU.
fn x87_is_available(ops: &[SmirOp], ext: &X86A64ExtState) -> bool {
    const CR0_EM: u64 = 1 << 2;
    const CR0_TS: u64 = 1 << 3;
    const FSW_ES: u16 = 1 << 7;
    ops.iter().all(|op| {
        let waits = match op.kind {
            OpKind::X86X87Data { .. } => true,
            OpKind::X86X87Control { kind, .. } => match kind {
                // MMX instructions. A region has none that CR0 stops.
                X86X87ControlKind::EnterMmx | X86X87ControlKind::EmptyMmx => {
                    return ext.fsw & FSW_ES == 0;
                }
                // The interpreter checks these.
                X86X87ControlKind::Wait | X86X87ControlKind::NoOperation { .. } => return true,
                X86X87ControlKind::LoadControlWord
                | X86X87ControlKind::LoadEnvironment(_)
                | X86X87ControlKind::RestoreState(_) => true,
                X86X87ControlKind::Init
                | X86X87ControlKind::ClearExceptions
                | X86X87ControlKind::StoreStatusAx
                | X86X87ControlKind::StoreStatusWord
                | X86X87ControlKind::StoreControlWord
                | X86X87ControlKind::StoreEnvironment(_)
                | X86X87ControlKind::SaveState(_) => false,
            },
            _ => return true,
        };
        ext.cr0 & (CR0_EM | CR0_TS) == 0 && !(waits && ext.fsw & FSW_ES != 0)
    })
}

fn import_registers(
    x86: &mut X86RegState,
    regs: &Aarch64GuestRegs,
    ext: &X86A64ExtState,
    instruction: &X86A64HelperOp,
) {
    x86.gpr[..16].copy_from_slice(&regs.x[..16]);
    x86.gpr[16..].copy_from_slice(&ext.egpr);
    x86.rflags = rflags_from_regs(regs, ext.rflags);
    x86.fs_base = regs.x86_fs_base;
    x86.gs_base = regs.x86_gs_base;
    [
        x86.es_cache.base,
        x86.cs_cache.base,
        x86.ss_cache.base,
        x86.ds_cache.base,
    ] = ext.segment_bases;
    x86.k = ext.k;
    x86.mm = ext.mm;
    for index in 0..32 {
        if instruction.vectors_read & (1 << index) != 0 {
            x86.xmm[index] = [0; 16];
            x86.xmm[index][..8].copy_from_slice(&ext.zmm(&regs.v, index));
        }
    }
    x86.mxcsr = ext.mxcsr | fpsr_to_mxcsr_status(regs.fpsr);
    if instruction.x87 {
        x86.x87 = ext.x87_state();
    }
    x86.cr0 = ext.cr0;
    x86.cr4 = ext.cr4;
    x86.xcr0 = ext.xcr0;
    x86.efer = ext.efer;
    x86.cpl = ext.cpl as u8;
    x86.cs_l = true;
    x86.sse4a = ext.features & X86A64ExtState::FEATURE_SSE4A != 0;
    x86.xop = ext.features & X86A64ExtState::FEATURE_XOP != 0;
    x86.tbm = ext.features & X86A64ExtState::FEATURE_TBM != 0;
    x86.apx_enabled = ext.features & X86A64ExtState::FEATURE_APX != 0;
}

fn export_registers(
    x86: &X86RegState,
    regs: &mut Aarch64GuestRegs,
    ext: &mut X86A64ExtState,
    instruction: &X86A64HelperOp,
) {
    regs.x[..16].copy_from_slice(&x86.gpr[..16]);
    ext.egpr.copy_from_slice(&x86.gpr[16..]);
    ext.k = x86.k;
    ext.mm = x86.mm;
    for index in 0..32 {
        if instruction.vectors_written & (1 << index) != 0 {
            let value = x86.xmm[index][..8].try_into().expect("eight words");
            ext.set_zmm(&mut regs.v, index, value);
        }
    }
    merge_mxcsr_status(regs, ext);
    if ext.mxcsr != x86.mxcsr {
        ext.mxcsr = x86.mxcsr;
        regs.fpcr = mxcsr_to_fpcr(x86.mxcsr, host_has_afp());
    }
    if instruction.x87 {
        let old_data_pointer = ext.fdp;
        ext.set_x87(&x86.x87);
        if instruction.linear32 && ext.fdp != old_data_pointer {
            // The interpreter adds the segment base without truncation.
            ext.fdp &= u64::from(u32::MAX);
        }
    }
}

#[cfg(test)]
mod tests;
