//! Entry points that generated RISC-V code calls: scalar memory, integer
//! cryptography, floating point, vector instructions and whole instructions.

use rax_model_riscv::vector::{VLENB, VectorUnit};
use rax_model_riscv::{Insn, Op, cause, crypto, decode, float};
use rax_smir::abi::riscv::helpers::{RISCV_FP_RESULT_INVALID, RiscVFpOpCode};
use rax_smir::abi::riscv::registers::{RiscVFpResult, RiscVGuestRegs, RiscVLoadResult};
use rax_smir::abi::riscv::{RV_CALLOUT_CHAIN, RV_CALLOUT_LEAVE, RV_CALLOUT_NEXT};
use rax_smir::runtime::page_changes::CHANGES_PER_REPORT;

use super::atomic::{
    jit_atomic_rmw, jit_clear_exclusive, jit_compare_and_swap, jit_compare_and_swap_pair,
    jit_load_exclusive, jit_settle_reservation, jit_store_exclusive,
};
use super::context::{ContextMemory, JitContext};
use super::devices::Accessor;
use crate::cpu::{RiscVCpu, RiscVExit};
use crate::execute::{mask_bytes, sign_extend};

/// Define the function that generated code calls for a helper.
///
/// The x86-64 code generator uses the SysV ABI on every operating system.
/// AArch64 uses AAPCS64, which is its C ABI.
macro_rules! define_jit_abi {
    ($name:ident, $implementation:ident, ($($arg:ident: $ty:ty),* $(,)?) -> $ret:ty) => {
        #[cfg(target_arch = "x86_64")]
        pub(super) unsafe extern "sysv64" fn $name($($arg: $ty),*) -> $ret {
            #[cfg(test)]
            $crate::jit::helpers::count_call();
            // SAFETY: Generated code upholds the contract of the helper.
            unsafe { $implementation($($arg),*) }
        }

        #[cfg(target_arch = "aarch64")]
        pub(super) unsafe extern "C" fn $name($($arg: $ty),*) -> $ret {
            #[cfg(test)]
            $crate::jit::helpers::count_call();
            // SAFETY: Generated code upholds the contract of the helper.
            unsafe { $implementation($($arg),*) }
        }
    };
}
pub(super) use define_jit_abi;

#[cfg(test)]
thread_local! {
    static CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static FETCHES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Count one instruction that the interpreter fetches and decodes.
#[cfg(test)]
pub(crate) fn count_fetch() {
    FETCHES.with(|fetches| fetches.set(fetches.get() + 1));
}

/// Instructions that the interpreter fetched on this thread.
#[cfg(test)]
pub(super) fn fetches() -> u64 {
    FETCHES.with(std::cell::Cell::get)
}

/// Count one call from generated code.
#[cfg(test)]
pub(super) fn count_call() {
    CALLS.with(|calls| calls.set(calls.get() + 1));
}

/// Calls from generated code on this thread, including callouts.
#[cfg(test)]
pub(super) fn calls() -> u64 {
    CALLS.with(std::cell::Cell::get)
}

/// A register file whose helper addresses are set.
pub(super) fn new_guest_registers() -> Box<RiscVGuestRegs> {
    Box::new(RiscVGuestRegs {
        load_fn: jit_load as *const () as usize as u64,
        store_fn: jit_store as *const () as usize as u64,
        atomic_rmw_fn: jit_atomic_rmw as *const () as usize as u64,
        cas_fn: jit_compare_and_swap as *const () as usize as u64,
        cas_pair_fn: jit_compare_and_swap_pair as *const () as usize as u64,
        load_exclusive_fn: jit_load_exclusive as *const () as usize as u64,
        store_exclusive_fn: jit_store_exclusive as *const () as usize as u64,
        clear_exclusive_fn: jit_clear_exclusive as *const () as usize as u64,
        settle_reservation_fn: jit_settle_reservation as *const () as usize as u64,
        int_crypto_fn: jit_int_crypto as *const () as usize as u64,
        fp_fn: jit_scalar_fp as *const () as usize as u64,
        vector_fn: jit_vector as *const () as usize as u64,
        cbo_zero_fn: jit_cbo_zero as *const () as usize as u64,
        time_fn: jit_time as *const () as usize as u64,
        resolve_fn: jit_resolve as *const () as usize as u64,
        insn_fallback_fn: jit_callout as *const () as usize as u64,
        page_changes_left: CHANGES_PER_REPORT,
        ..Default::default()
    })
}

fn valid_size(size: u64) -> Option<usize> {
    matches!(size, 1 | 2 | 4 | 8).then_some(size as usize)
}

/// `time` as an instruction reads it after `retired` others of this burst.
unsafe fn time(ctx: u64, retired: u64) -> RiscVLoadResult {
    // SAFETY: Generated code passes the context of the running burst.
    let Some(context) = (unsafe { JitContext::from_abi(ctx) }) else {
        return RiscVLoadResult::default();
    };
    if !context.update_time(retired) {
        return RiscVLoadResult::default();
    }
    RiscVLoadResult {
        value: context.cpu().time,
        success: 1,
    }
}

/// SFENCE.VMA with the operands that `operands` names. Returns 1 if the region
/// after it must be looked up again, and otherwise 0.
unsafe fn fence(ctx: u64, address: u64, asid: u64, operands: u64) -> u64 {
    // The stores to page tables come before the accesses that use them.
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    // SAFETY: Generated code passes the context of the running burst.
    let Some(context) = (unsafe { JitContext::from_abi(ctx) }) else {
        return 0;
    };
    let address = address & context.address_mask();
    let has = |operand: u64| operands & operand != 0;
    let changed = context.fence_translations(
        has(RiscVGuestRegs::FENCE_ADDRESS).then_some(address),
        has(RiscVGuestRegs::FENCE_ASID).then_some(asid as u16),
    );
    u64::from(changed)
}

/// Chain table entry for a region exit that the table does not serve, or 0. No
/// instruction needs this call, so `calls` does not count it.
unsafe fn resolve(state: *mut RiscVGuestRegs) -> u64 {
    // SAFETY: Generated code passes its register file, whose `ctx` belongs to
    // the running burst, and does not access it during the call.
    match unsafe { JitContext::from_abi((*state).ctx) } {
        Some(context) => context.resolve_chain(),
        None => 0,
    }
}

#[cfg(target_arch = "x86_64")]
unsafe extern "sysv64" fn jit_resolve(state: *mut RiscVGuestRegs) -> u64 {
    // SAFETY: Generated code upholds the contract of the helper.
    unsafe { resolve(state) }
}

#[cfg(target_arch = "aarch64")]
unsafe extern "C" fn jit_resolve(state: *mut RiscVGuestRegs) -> u64 {
    // SAFETY: Generated code upholds the contract of the helper.
    unsafe { resolve(state) }
}

unsafe fn load(
    ctx: u64,
    address: u64,
    size: u64,
    signed: u64,
    block_retired: u64,
    pc: u64,
) -> RiscVLoadResult {
    // SAFETY: Generated code passes the context of the running burst.
    let Some(context) = (unsafe { JitContext::from_abi(ctx) }) else {
        return RiscVLoadResult::default();
    };
    let address = address & context.address_mask();
    let Some(size) = valid_size(size) else {
        context.record_fault(cause::LOAD_ACCESS_FAULT, address);
        return RiscVLoadResult::default();
    };
    let mut bytes = [0u8; 8];
    let accessor = Some(Accessor { block_retired, pc });
    if let Err(trap) = context.load(address, &mut bytes[..size], accessor) {
        context.record_failure(trap);
        return RiscVLoadResult::default();
    }
    context.leave_after_load();
    let raw = u64::from_le_bytes(bytes);
    RiscVLoadResult {
        value: if signed != 0 {
            sign_extend(raw, size)
        } else {
            raw & mask_bytes(size)
        },
        success: 1,
    }
}

unsafe fn store(ctx: u64, address: u64, value: u64, size: u64, block_retired: u64, pc: u64) -> u64 {
    // SAFETY: Generated code passes the context of the running burst.
    let Some(context) = (unsafe { JitContext::from_abi(ctx) }) else {
        return 0;
    };
    let address = address & context.address_mask();
    let Some(size) = valid_size(size) else {
        context.record_fault(cause::STORE_ACCESS_FAULT, address);
        return 0;
    };
    let mark = context.undo_mark();
    let accessor = Some(Accessor { block_retired, pc });
    match context.store(address, &value.to_le_bytes()[..size], accessor) {
        // `finish_native` retires the instruction.
        Ok(()) if context.ends_slice => 0,
        Ok(()) => 1,
        Err(trap) => {
            context.record_failure(trap);
            // The first page of the access can already be written.
            context.revert_replayed(mark);
            0
        }
    }
}

unsafe fn cbo_zero(ctx: u64, address: u64) -> u64 {
    // SAFETY: Generated code passes the context of the running burst.
    let Some(context) = (unsafe { JitContext::from_abi(ctx) }) else {
        return 0;
    };
    let address = address & context.address_mask();
    match context.zero_cache_block(address) {
        Ok(()) => 1,
        Err(trap) => {
            context.record_failure(trap);
            0
        }
    }
}

fn int_crypto_op(code: u64) -> Option<Op> {
    Some(match code {
        0 => Op::Clmul,
        1 => Op::Clmulh,
        2 => Op::Clmulr,
        3 => Op::Xperm4,
        4 => Op::Xperm8,
        5 => Op::Sha512Sig0l,
        6 => Op::Sha512Sig0h,
        7 => Op::Sha512Sig1l,
        8 => Op::Sha512Sig1h,
        9 => Op::Sha512Sum0r,
        10 => Op::Sha512Sum1r,
        11 => Op::Sm4ed,
        12 => Op::Sm4ks,
        13 => Op::Aes32esi,
        14 => Op::Aes32esmi,
        15 => Op::Aes32dsi,
        16 => Op::Aes32dsmi,
        17 => Op::Aes64es,
        18 => Op::Aes64esm,
        19 => Op::Aes64ds,
        20 => Op::Aes64dsm,
        21 => Op::Aes64im,
        22 => Op::Aes64ks1i,
        23 => Op::Aes64ks2,
        _ => return None,
    })
}

unsafe fn int_crypto(op_code: u64, src1: u64, src2: u64, imm: u64, xlen: u64) -> u64 {
    let Some(op) = int_crypto_op(op_code) else {
        return 0;
    };
    let Ok(xlen) = u32::try_from(xlen) else {
        return 0;
    };
    crypto::eval_int_crypto(op, src1, src2, imm as u8, xlen).unwrap_or(0)
}

unsafe fn scalar_fp(
    op_code: u64,
    rm_field: u64,
    fcsr: u64,
    a: u64,
    b: u64,
    c: u64,
) -> RiscVFpResult {
    let result = RiscVFpOpCode::from_code(op_code)
        .and_then(|op| float::eval_scalar_fp(op.into_op(), rm_field as u8, fcsr as u32, a, b, c));
    match result {
        Some((value, fcsr)) => RiscVFpResult {
            value,
            fcsr_status: u64::from(fcsr),
        },
        None => RiscVFpResult {
            value: 0,
            fcsr_status: RISCV_FP_RESULT_INVALID,
        },
    }
}

/// View the vector registers as the flat file that [`VectorUnit`] indexes.
fn flat_vector_file(v: &mut [[u8; 16]; 32]) -> &mut [u8; 32 * VLENB as usize] {
    v.as_flattened_mut()
        .try_into()
        .expect("32 registers of VLENB bytes")
}

/// Execute one vector instruction on the live registers. A fault publishes the
/// completed elements and `vstart`, as direct execution does.
unsafe fn vector(state: *mut RiscVGuestRegs, raw: u64, xlen: u64) -> u64 {
    const OP_V: u32 = 0x57;
    if state.is_null() {
        return 0;
    }
    // SAFETY: Generated code passes its register file, whose `ctx` was stored
    // for the running burst, and does not access it before the helper returns.
    let Some(context) = (unsafe { JitContext::from_abi((*state).ctx) }) else {
        return 0;
    };
    let config = context.cpu().cfg;
    let Ok(raw) = u32::try_from(raw) else {
        return 0;
    };
    if u64::from(config.xlen.bits()) != xlen {
        return 0;
    }
    let insn = context
        .cpu()
        .jit
        .decoded_vector(raw, |raw| decode(raw, config.xlen, &config.isa));
    let is_scalar = matches!(
        insn.op,
        Op::Flw | Op::Fld | Op::Flh | Op::Fsw | Op::Fsd | Op::Fsh
    );
    if insn.is_illegal() || is_scalar {
        return 0;
    }

    // SAFETY: These references cover fields that `JitContext` never touches.
    // It updates only the TLB and chain fields through its own pointer.
    let (x, f, v) = unsafe { (&mut (*state).x, &mut (*state).f, &mut (*state).v) };
    // SAFETY: As above.
    let (fcsr, vl, vtype, vstart, vcsr) = unsafe {
        (
            &mut (*state).fcsr,
            &mut (*state).vl,
            &mut (*state).vtype,
            &mut (*state).vstart,
            &mut (*state).vcsr,
        )
    };
    let saved = (raw & 0x7f != OP_V).then_some((*v, *vl, *vtype, *vstart));
    let mark = context.undo_mark();
    let mut memory = ContextMemory(&mut *context);
    let mut unit = VectorUnit {
        xlen: config.xlen,
        x,
        f,
        v: flat_vector_file(v),
        fcsr: *fcsr as u32,
        vl: *vl,
        vtype: *vtype,
        vstart: *vstart,
        vxrm: (*vcsr >> 1) & 3,
        vxsat: *vcsr & 1,
        memory: &mut memory,
    };
    let result = unit.execute(&insn);
    *fcsr = u64::from(unit.fcsr);
    *vl = unit.vl;
    *vtype = unit.vtype;
    *vstart = unit.vstart;
    *vcsr = (unit.vxrm << 1) | unit.vxsat;
    match result {
        // A fault-only-first load succeeds with the elements before the first
        // one that it cannot read. A deferred device access is no such end, and
        // the record of it must not reach the next instruction.
        Ok(()) if saved.is_some() && context.cpu().mem.take_deferred_access() => {
            context.replay = true;
        }
        Ok(()) => return 1,
        Err(trap) => context.record_failure(trap),
    }
    if context.replay
        && let Some(before) = saved
    {
        (*v, *vl, *vtype, *vstart) = before;
    }
    context.revert_replayed(mark);
    0
}

/// One instruction that the runtime executes for a compiled region.
pub(super) struct Callout {
    pub insn: Insn,
    pub registers: Registers,
    /// The instruction can change the privilege, a translation or an interrupt
    /// enable, or invalidate code.
    pub system: bool,
    /// The result depends on the platform's current time.
    pub reads_time: bool,
}

/// Registers that a callout exchanges with generated code. Instructions of the
/// first two kinds do not access memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Registers {
    /// The instruction changes only privileged state and the PC.
    None,
    /// `rs1`, `rs2` and `rd`.
    Operands,
    /// The integer registers and unprivileged CSRs.
    Scalar,
    All,
}

impl Registers {
    fn import(self, cpu: &mut RiscVCpu, state: &RiscVGuestRegs, insn: &Insn) {
        match self {
            Self::None => {}
            Self::Operands => {
                for register in [insn.rd, insn.rs1, insn.rs2] {
                    cpu.set_x(register, state.x[usize::from(register & 31)]);
                }
            }
            Self::Scalar => cpu.import_scalar_state(state),
            Self::All => cpu.import_state(state),
        }
    }

    fn export(self, cpu: &RiscVCpu, state: &mut RiscVGuestRegs, insn: &Insn) {
        match self {
            Self::None => {}
            Self::Operands => state.x[usize::from(insn.rd & 31)] = cpu.x(insn.rd),
            Self::Scalar => cpu.export_scalar_state(state),
            Self::All => cpu.export_state(state),
        }
    }

    pub fn accesses_memory(self) -> bool {
        matches!(self, Self::Scalar | Self::All)
    }
}

/// Execute the instruction of one callout block as direct execution does after
/// it has fetched and decoded it.
unsafe fn callout(state: *mut RiscVGuestRegs, guest_pc: u64, token: u64) -> u64 {
    // SAFETY: Generated code passes its register file, whose `ctx` belongs to
    // the running burst. Generated code does not access it during the call, and
    // no reference to it outlives a statement of this function.
    let Some(context) = (unsafe { JitContext::from_abi((*state).ctx) }) else {
        return RV_CALLOUT_LEAVE;
    };
    // SAFETY: The token is the address of a callout owned by a region, and
    // regions are not dropped while native code runs.
    let callout = unsafe { &*(token as usize as *const Callout) };
    let leave = move |pc: u64, reason: u64| {
        // SAFETY: As for `state` above.
        unsafe {
            (*state).pc = pc;
            (*state).exit_reason = reason;
        }
        RV_CALLOUT_LEAVE
    };
    // SAFETY: As for `state` above.
    let retired = unsafe { (*state).retired_count };
    if context.undo.is_some() || (callout.reads_time && !context.update_time(retired)) {
        context.replay = true;
        return leave(guest_pc, RiscVGuestRegs::EXIT_TRAP);
    }

    // Counters read by the instruction include its own cycle.
    let cycle = context.base_cycle.wrapping_add(retired).wrapping_add(1);
    let instret = context.instret(retired);
    let cpu = context.cpu();
    // SAFETY: As for `state` above.
    unsafe { callout.registers.import(cpu, &*state, &callout.insn) };
    cpu.cycle = cycle;
    cpu.instret = instret;
    let next_pc = guest_pc.wrapping_add(u64::from(callout.insn.len)) & cpu.xmask();
    let result = cpu.execute(&callout.insn, guest_pc);
    context.publish_reservation();
    let mut modified_code = false;
    if callout.registers.accesses_memory() {
        context.drop_revoked_pointers();
        let cpu = context.cpu();
        if cpu.mem.take_deferred_access() {
            // `state` still holds the registers from before the instruction.
            context.replay = true;
            return leave(guest_pc, RiscVGuestRegs::EXIT_TRAP);
        }
        // The instruction can have stored to compiled code.
        modified_code = cpu.mem.code_epoch() != cpu.jit.code_epoch;
    }
    let cpu = context.cpu();
    // SAFETY: As for `state` above.
    unsafe { callout.registers.export(cpu, &mut *state, &callout.insn) };
    context.callouts += 1;
    let mut enters_handler = false;
    match result {
        Ok(RiscVExit::Continue) => {}
        Ok(RiscVExit::Ecall)
            if context.continues_in_handlers && context.cpu().has_call_handler() =>
        {
            context.cpu().deliver_ecall_trap();
            context.note_trapped();
        }
        Ok(RiscVExit::Wfi) => {
            context.exit = Some(RiscVExit::Wfi);
            let pc = context.cpu().pc;
            // SAFETY: As for `state` above.
            unsafe { (*state).retired_count += 1 };
            return leave(pc, RiscVGuestRegs::EXIT_RETURN);
        }
        Ok(exit) => {
            context.exit = Some(exit);
            return leave(guest_pc, RiscVGuestRegs::EXIT_TRAP);
        }
        Err(trap) if context.continues_in_handlers => {
            let deliver = context.deliver;
            deliver(context.cpu(), trap, guest_pc);
            context.note_trapped();
            enters_handler = true;
        }
        Err(trap) => {
            context.fault = Some(trap);
            return leave(guest_pc, RiscVGuestRegs::EXIT_TRAP);
        }
    }

    let is_system = callout.system || enters_handler;
    let cpu = context.cpu();
    let pc = cpu.pc;
    let interrupted = is_system && cpu.deliverable_interrupt().is_some();
    let changed = is_system && context.publish_translation();
    if !changed && !interrupted && !modified_code && pc == next_pc {
        return RV_CALLOUT_NEXT;
    }
    // SAFETY: As for `state` above.
    unsafe { (*state).retired_count += 1 };
    leave(pc, RiscVGuestRegs::EXIT_RETURN);
    if interrupted || modified_code {
        // An interrupt is taken before the instruction at `pc`, and that
        // instruction must be compared with memory.
        RV_CALLOUT_LEAVE
    } else {
        RV_CALLOUT_CHAIN
    }
}

define_jit_abi!(jit_load, load, (ctx: u64, address: u64, size: u64, signed: u64, block_retired: u64, pc: u64) -> RiscVLoadResult);
define_jit_abi!(jit_store, store, (ctx: u64, address: u64, value: u64, size: u64, block_retired: u64, pc: u64) -> u64);
define_jit_abi!(jit_cbo_zero, cbo_zero, (ctx: u64, address: u64) -> u64);
define_jit_abi!(jit_time, time, (ctx: u64, retired: u64) -> RiscVLoadResult);
define_jit_abi!(jit_fence, fence, (ctx: u64, address: u64, asid: u64, operands: u64) -> u64);
define_jit_abi!(jit_int_crypto, int_crypto, (op_code: u64, src1: u64, src2: u64, imm: u64, xlen: u64) -> u64);
define_jit_abi!(jit_scalar_fp, scalar_fp, (op_code: u64, rm_field: u64, fcsr: u64, a: u64, b: u64, c: u64) -> RiscVFpResult);
define_jit_abi!(jit_vector, vector, (state: *mut RiscVGuestRegs, raw: u64, xlen: u64) -> u64);
define_jit_abi!(jit_callout, callout, (state: *mut RiscVGuestRegs, guest_pc: u64, token: u64) -> u64);
