//! Register file and callback results shared by both RISC-V native backends.

use std::mem::offset_of;

/// Two-register SysV result of [`RiscVGuestRegs::cas_fn`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RiscVAtomicCasResult {
    pub old: u64,
    /// [`super::helpers::RiscVAtomicCasStatus`] encoded as a `u64`.
    pub status: u64,
}

/// Two-register SysV result for atomic RMW and exclusive-access helpers.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RiscVAtomicResult {
    pub value: u64,
    /// One for a completed access and zero for a guest-memory fault.
    pub access_success: u64,
}

/// Two-register SysV result of [`RiscVGuestRegs::load_fn`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RiscVLoadResult {
    pub value: u64,
    /// One for a completed access and zero for a guest-memory fault.
    pub success: u64,
}

/// Two-register native-ABI result of [`RiscVGuestRegs::fp_fn`].
///
/// A valid operation returns the raw destination in `value` and the updated
/// FCSR in `fcsr_status`. An illegal operation or rounding mode returns
/// [`super::helpers::RISCV_FP_RESULT_INVALID`] in `fcsr_status`; generated code then traps
/// without committing either destination.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RiscVFpResult {
    pub value: u64,
    pub fcsr_status: u64,
}

/// State ABI for RISC-V SMIR lowered to an x86-64 or AArch64 host.
///
/// The state-backed cross-lowerer accesses every field through the first native
/// ABI argument (RDI under x86-64 SysV; X0 under AAPCS64). All scalar fields use
/// eight-byte slots, including `fcsr`, so the layout is identical for RV32 and
/// RV64. Helper signatures follow the host ABI: x86-64 SysV or AAPCS64.
/// Atomic helpers share `ctx` and implement one indivisible transaction per
/// call. Integer-crypto and scalar-FP helpers are pure. `vector_fn(state, insn,
/// xlen)` returns exact success as one; every other status must leave both this
/// state and guest memory unchanged.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RiscVGuestRegs {
    /// Integer registers x0-x31.  The lowerer hard-wires reads of x0 to zero and
    /// discards writes, independently of this backing slot.
    pub x: [u64; 32],
    /// Floating-point registers f0-f31 as raw IEEE-754/NaN-boxed bits.
    pub f: [u64; 32],
    /// Program counter at dispatcher re-entry.
    pub pc: u64,
    /// FCSR in bits 7:0; upper bits are reserved and kept zero by the guest ISA.
    pub fcsr: u64,
    /// Native exit classification: 0=return/branch, 1=trap, 2=syscall,
    /// 3=breakpoint.
    pub exit_reason: u64,
    /// Opaque memory-helper context.
    pub ctx: u64,
    /// Address of `extern "sysv64" fn(ctx, addr, size, signed) -> {value, success}`.
    pub load_fn: u64,
    /// Address of `extern "sysv64" fn(ctx, addr, value, size) -> success`.
    /// Returning zero must leave guest memory unchanged.
    pub store_fn: u64,
    /// `extern "sysv64" fn(ctx, addr, operand, size, op_code, order_code) ->
    /// {old, access_success}`.
    pub atomic_rmw_fn: u64,
    /// `extern "sysv64" fn(ctx, addr, expected, new, size, order_code) ->
    /// {old, status}`, where status is [`super::helpers::RiscVAtomicCasStatus`].
    pub cas_fn: u64,
    /// `extern "sysv64" fn(ctx, addr, expected_lo, expected_hi, new_lo,
    /// new_hi, success_order_code, failure_order_code, out_old_hi) ->
    /// {old_lo, status}`. `out_old_hi` receives the high word only for a
    /// completed access.
    pub cas_pair_fn: u64,
    /// `extern "sysv64" fn(ctx, addr, size) -> {value, access_success}`;
    /// establishes a reservation on success.
    pub load_exclusive_fn: u64,
    /// `extern "sysv64" fn(ctx, addr, value, size) ->
    /// {reservation_success, access_success}`.
    pub store_exclusive_fn: u64,
    /// `extern "sysv64" fn(ctx)`; clears the reservation without storing.
    pub clear_exclusive_fn: u64,
    /// `extern "sysv64" fn(op_code, src1, src2, imm, xlen) -> value`.
    pub int_crypto_fn: u64,
    /// `extern "sysv64" fn(op_code, rm, fcsr, a, b, c) -> {value, fcsr_status}`.
    pub fp_fn: u64,
    /// Raw 128-bit RVV register file, v0-v31.
    pub v: [[u8; 16]; 32],
    /// RVV vector length CSR (`vl`).
    pub vl: u64,
    /// RVV vector type CSR (`vtype`).
    pub vtype: u64,
    /// RVV vector restart CSR (`vstart`).
    pub vstart: u64,
    /// RVV fixed-point control/status CSR (`vcsr`).
    pub vcsr: u64,
    /// `extern "sysv64" fn(state, insn, xlen) -> success`.
    /// Non-success must be transactional with respect to state and memory.
    pub vector_fn: u64,
    /// Zcmt jump-vector-table CSR. Bits 5:0 are the WARL mode field and are
    /// zero for the only currently defined mode.
    pub jvt: u64,
    /// `extern "sysv64" fn(ctx, addr) -> success`; atomically zeroes the
    /// 64-byte cache block containing `addr` (Zicboz `cbo.zero`), returning
    /// 1 on success and 0 on fault without partial writes.
    pub cbo_zero_fn: u64,
    /// Pointer to 1024-entry `[RvFastTlbEntry; 1024]` read fast-TLB (`0` when disarmed).
    pub read_tlb_ptr: u64,
    /// Pointer to 1024-entry `[RvFastTlbEntry; 1024]` write fast-TLB (`0` when disarmed).
    pub write_tlb_ptr: u64,
    /// Guest instructions retired so far during this multi-block native run.
    pub retired_count: u64,
    /// Maximum instructions allowed to retire before exiting with `EXIT_BUDGET`.
    pub retirement_budget: u64,
    /// Remaining backward-edge loop iterations before exiting with `EXIT_BUDGET`.
    pub loop_budget: u64,
    /// Optional per-instruction direct-interpreter fallback callback.
    pub insn_fallback_fn: u64,
    /// Pointer to this vCPU's `VcpuKick` atomic bits (`*const AtomicU32`, or 0
    /// when standalone). Checked on budgeted backedges for sub-microsecond
    /// asynchronous preemption without waiting for `loop_budget` exhaustion.
    pub exit_request_ptr: u64,
}

impl Default for RiscVGuestRegs {
    fn default() -> Self {
        Self {
            x: [0; 32],
            f: [0; 32],
            pc: 0,
            fcsr: 0,
            exit_reason: 0,
            ctx: 0,
            load_fn: 0,
            store_fn: 0,
            atomic_rmw_fn: 0,
            cas_fn: 0,
            cas_pair_fn: 0,
            load_exclusive_fn: 0,
            store_exclusive_fn: 0,
            clear_exclusive_fn: 0,
            int_crypto_fn: 0,
            fp_fn: 0,
            v: [[0; 16]; 32],
            vl: 0,
            vtype: 0,
            vstart: 0,
            vcsr: 0,
            vector_fn: 0,
            jvt: 0,
            cbo_zero_fn: 0,
            read_tlb_ptr: 0,
            write_tlb_ptr: 0,
            retired_count: 0,
            retirement_budget: 0,
            loop_budget: 0,
            insn_fallback_fn: 0,
            exit_request_ptr: 0,
        }
    }
}

impl RiscVGuestRegs {
    pub const X_OFFSET: i32 = offset_of!(Self, x) as i32;
    pub const F_OFFSET: i32 = offset_of!(Self, f) as i32;
    pub const PC_OFFSET: i32 = offset_of!(Self, pc) as i32;
    pub const FCSR_OFFSET: i32 = offset_of!(Self, fcsr) as i32;
    pub const EXIT_REASON_OFFSET: i32 = offset_of!(Self, exit_reason) as i32;
    pub const CTX_OFFSET: i32 = offset_of!(Self, ctx) as i32;
    pub const LOAD_FN_OFFSET: i32 = offset_of!(Self, load_fn) as i32;
    pub const STORE_FN_OFFSET: i32 = offset_of!(Self, store_fn) as i32;
    pub const ATOMIC_RMW_FN_OFFSET: i32 = offset_of!(Self, atomic_rmw_fn) as i32;
    pub const CAS_FN_OFFSET: i32 = offset_of!(Self, cas_fn) as i32;
    pub const CAS_PAIR_FN_OFFSET: i32 = offset_of!(Self, cas_pair_fn) as i32;
    pub const LOAD_EXCLUSIVE_FN_OFFSET: i32 = offset_of!(Self, load_exclusive_fn) as i32;
    pub const STORE_EXCLUSIVE_FN_OFFSET: i32 = offset_of!(Self, store_exclusive_fn) as i32;
    pub const CLEAR_EXCLUSIVE_FN_OFFSET: i32 = offset_of!(Self, clear_exclusive_fn) as i32;
    pub const INT_CRYPTO_FN_OFFSET: i32 = offset_of!(Self, int_crypto_fn) as i32;
    pub const FP_FN_OFFSET: i32 = offset_of!(Self, fp_fn) as i32;
    pub const V_OFFSET: i32 = offset_of!(Self, v) as i32;
    pub const VL_OFFSET: i32 = offset_of!(Self, vl) as i32;
    pub const VTYPE_OFFSET: i32 = offset_of!(Self, vtype) as i32;
    pub const VSTART_OFFSET: i32 = offset_of!(Self, vstart) as i32;
    pub const VCSR_OFFSET: i32 = offset_of!(Self, vcsr) as i32;
    pub const VECTOR_FN_OFFSET: i32 = offset_of!(Self, vector_fn) as i32;
    pub const JVT_OFFSET: i32 = offset_of!(Self, jvt) as i32;
    pub const CBO_ZERO_FN_OFFSET: i32 = offset_of!(Self, cbo_zero_fn) as i32;
    pub const READ_TLB_PTR_OFFSET: i32 = offset_of!(Self, read_tlb_ptr) as i32;
    pub const WRITE_TLB_PTR_OFFSET: i32 = offset_of!(Self, write_tlb_ptr) as i32;
    pub const RETIRED_COUNT_OFFSET: i32 = offset_of!(Self, retired_count) as i32;
    pub const RETIREMENT_BUDGET_OFFSET: i32 = offset_of!(Self, retirement_budget) as i32;
    pub const LOOP_BUDGET_OFFSET: i32 = offset_of!(Self, loop_budget) as i32;
    pub const INSN_FALLBACK_FN_OFFSET: i32 = offset_of!(Self, insn_fallback_fn) as i32;
    pub const EXIT_REQUEST_PTR_OFFSET: i32 = offset_of!(Self, exit_request_ptr) as i32;

    pub const EXIT_RETURN: u64 = 0;
    pub const EXIT_TRAP: u64 = 1;
    pub const EXIT_SYSCALL: u64 = 2;
    pub const EXIT_BREAKPOINT: u64 = 3;
    pub const EXIT_BUDGET: u64 = 4;
    pub const EXIT_FALLBACK_BAIL: u64 = 5;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_register_layout_preserves_the_original_offsets() {
        assert_eq!(size_of::<RiscVGuestRegs>(), 1248);
        assert_eq!(RiscVGuestRegs::X_OFFSET, 0);
        assert_eq!(RiscVGuestRegs::F_OFFSET, 256);
        assert_eq!(RiscVGuestRegs::PC_OFFSET, 512);
        assert_eq!(RiscVGuestRegs::LOAD_FN_OFFSET, 544);
        assert_eq!(RiscVGuestRegs::V_OFFSET, 624);
        assert_eq!(RiscVGuestRegs::VL_OFFSET, 1136);
        assert_eq!(RiscVGuestRegs::READ_TLB_PTR_OFFSET, 1192);
        assert_eq!(RiscVGuestRegs::RETIRED_COUNT_OFFSET, 1208);
        assert_eq!(RiscVGuestRegs::EXIT_REQUEST_PTR_OFFSET, 1240);
    }
}
