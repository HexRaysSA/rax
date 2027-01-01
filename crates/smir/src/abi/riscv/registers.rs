//! Register file and callback results shared by both RISC-V native backends.

use std::mem::offset_of;

use super::address_space::{NO_ADDRESS_SPACES, RiscVModeFields};

/// Word for [`RiscVGuestRegs::code_epoch_ptr`] of a runtime that has to look for
/// changed pages itself. The value differs from the initial `code_epoch`.
pub static NO_EPOCH: u64 = 1;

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
    /// Address of `extern "sysv64" fn(ctx, addr, size, signed, block_retired, pc)
    /// -> {value, success}`. `block_retired` is what `retired_count` was at the
    /// start of the block with the instruction at `pc`.
    pub load_fn: u64,
    /// Address of `extern "sysv64" fn(ctx, addr, value, size, block_retired, pc)
    /// -> success`. After zero, generated code leaves at `pc` with a trap.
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
    /// Maximum instructions allowed to retire before exiting with `EXIT_BUDGET`. With
    /// exact budgets, a region takes over a lower value after each callback of a load
    /// or a store.
    pub retirement_budget: u64,
    /// Remaining backward-edge loop iterations before exiting with `EXIT_BUDGET`.
    pub loop_budget: u64,
    /// `extern "sysv64" fn(state, guest_pc, token) -> status`. Executes the one
    /// instruction a callout block stands for; `token` is the value the
    /// runtime registered with that block. The status is one of the
    /// `RV_CALLOUT_*` values in [`super`].
    pub insn_fallback_fn: u64,
    /// Pointer to this vCPU's `VcpuKick` atomic bits (`*const AtomicU32`, or 0
    /// when standalone). A region with exact budgets looks at it after 16,384
    /// instructions, another one at every backward edge, and both before they go on in
    /// another region.
    pub exit_request_ptr: u64,
    /// Pointer to the `[RvChainEntry; RV_CHAIN_ENTRIES]` table a chained exit
    /// searches for its target, or 0 to return to the runtime instead.
    pub chain_table_ptr: u64,
    /// Address space, privilege and code generation in force. A chained exit
    /// only enters an entry recorded for the same value or for
    /// `global_context`. The bits from
    /// [`RV_CHAIN_INDEX_SHIFT`](super::RV_CHAIN_INDEX_SHIFT) on select the entry
    /// together with the PC.
    pub chain_context: u64,
    /// `RvChainEntry::region` of the region executing now. The runtime sets it
    /// for the region it enters and every chained exit replaces it.
    pub region_token: u64,
    /// State of the hart's LR reservation. 4 or 8 is the size of an open
    /// reservation: native code executed an LR, performed no other memory
    /// access since then, and executes the SC as a compare-and-swap with the
    /// loaded value. [`Self::RESERVATION_HELD`] means that the runtime has a
    /// reservation, and 0 that there is none.
    ///
    /// The runtime sets the field before it enters native code and in every
    /// callback that changes the reservation. When native code leaves an open
    /// reservation behind, the runtime treats it as `settle_reservation_fn`
    /// does.
    pub reservation: u64,
    /// Guest virtual address of an open reservation.
    pub reservation_address: u64,
    /// Zero-extended value that the LR of an open reservation loaded.
    pub reservation_value: u64,
    /// `extern "sysv64" fn(ctx)`; replaces an open reservation by one of the
    /// runtime if memory still has the loaded value, and ends it otherwise.
    /// Native code calls it before another instruction accesses memory.
    pub settle_reservation_fn: u64,
    /// Address of the hart, in which native code accesses privileged CSRs.
    pub hart: u64,
    /// Privilege of the hart, or 0 when native code must leave privileged CSRs
    /// to the runtime. Callbacks that change the privilege update it.
    pub csr_privilege: u64,
    /// Fast TLBs of the data address space that differs from the current one
    /// only in `sstatus.SUM`, or 0 when native code must leave a change of SUM
    /// to the runtime.
    pub other_read_tlb_ptr: u64,
    pub other_write_tlb_ptr: u64,
    /// Not 0 after native code changed SUM or the mode and exchanged the fast
    /// TLBs. The next callback then derives its translation from the hart again
    /// and clears the field.
    pub sum_changed: u64,
    /// PC of the last indirect jump that left a region and is in
    /// `RiscVRegionExits::observed_jumps`, or [`Self::NO_JUMP`].
    pub jump_pc: u64,
    /// Where that jump went.
    pub jump_target: u64,
    /// Value of `retired_count` from which a chained exit returns to the runtime
    /// instead of entering the next region.
    pub chain_budget: u64,
    /// Counters that the privilege of the hart may read and native code can
    /// provide, as a set of the `COUNTER_*` bits. Callbacks that change the
    /// privilege update it.
    pub readable_counters: u64,
    /// The `cycle` counter that an instruction reads is this value plus
    /// `retired_count` before the instruction.
    pub cycle_base: u64,
    /// The same for `instret`. Callbacks change it when an instruction in
    /// `retired_count` does not retire.
    pub instret_base: u64,
    /// `extern "sysv64" fn(ctx, retired) -> {time, success}`; the value of
    /// `time` that an instruction reads after `retired` others in this run.
    pub time_fn: u64,
    /// `extern "sysv64" fn(state) -> entry`; the address of a chain table entry
    /// for `pc` that a chained exit may enter now, or 0 to return to the
    /// runtime. Native code calls it when the table has no entry for `pc` and
    /// `chain_context`. It is 0 when only the runtime looks regions up.
    pub resolve_fn: u64,
    /// Generated code sets this to 1 before its first floating-point operation
    /// of a run. From then on the sticky flags of the host are flags of the
    /// guest. The entry function adds them to `fcsr` and clears this field.
    pub floats_active: u64,
    /// Fields for machine mode, which translates no addresses. The runtime takes
    /// every environment call while their chain context is 0.
    pub machine_fields: RiscVModeFields,
    /// Address of the [`RvAddressSpace`](super::address_space::RvAddressSpace)
    /// with the fields for user and supervisor mode and the `satp` of the hart.
    pub space: u64,
    /// Address of the table of address spaces, in which generated code finds the
    /// one for a new value of `satp`.
    pub spaces: u64,
    /// Chain context, without the kind in its low bits, of the regions whose
    /// pages every address space has. An exit may enter them as well.
    pub global_context: u64,
    /// Values of `readable_counters` in user, supervisor and machine mode.
    pub mode_counters: [u64; 3],
    /// Members of `readable_counters` that native code can provide in this run
    /// to a mode that may read them.
    pub provided_counters: u64,
    /// Address of a word that is `code_epoch` as long as compiled instructions
    /// are those in memory. FENCE.I then has no effect.
    pub code_epoch_ptr: u64,
    pub code_epoch: u64,
    /// The last distances between guest and host addresses that loads have found,
    /// one for each base register. Generated code expects them again, and compares
    /// them with the entry of the TLB before a load takes effect. Only generated
    /// code uses them.
    pub distances: [u64; 32],
    /// Loads that expected another distance than they found, since the runtime has
    /// set this to 0.
    pub distance_mistakes: u64,
    /// `extern "sysv64" fn(ctx, address, asid, operands) -> changed`; SFENCE.VMA
    /// with the operands that `operands`, a set of `FENCE_ADDRESS` and
    /// `FENCE_ASID`, names. The result is 1 when the region after the instruction
    /// must be looked up again, and otherwise 0. The field is 0 while only the
    /// runtime executes fences.
    pub fence_fn: u64,
    /// Counts down the accesses to another page than the last one through the same
    /// base register, see [`crate::abi::recent_pages`].
    pub page_changes_left: u64,
    /// Guest PC of the access that has counted down to 0.
    pub page_change_pc: u64,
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
            chain_table_ptr: 0,
            chain_context: 0,
            region_token: 0,
            reservation: 0,
            reservation_address: 0,
            reservation_value: 0,
            settle_reservation_fn: 0,
            hart: 0,
            csr_privilege: 0,
            other_read_tlb_ptr: 0,
            other_write_tlb_ptr: 0,
            sum_changed: 0,
            jump_pc: Self::NO_JUMP,
            jump_target: 0,
            chain_budget: u64::MAX,
            readable_counters: 0,
            cycle_base: 0,
            instret_base: 0,
            time_fn: 0,
            resolve_fn: 0,
            floats_active: 0,
            machine_fields: RiscVModeFields::default(),
            space: &raw const NO_ADDRESS_SPACES as usize as u64,
            spaces: &raw const NO_ADDRESS_SPACES as usize as u64,
            global_context: 0,
            mode_counters: [0; 3],
            provided_counters: 0,
            code_epoch_ptr: &raw const NO_EPOCH as usize as u64,
            code_epoch: 0,
            distances: [0; 32],
            distance_mistakes: 0,
            fence_fn: 0,
            page_changes_left: 0,
            page_change_pc: 0,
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
    pub const CHAIN_TABLE_PTR_OFFSET: i32 = offset_of!(Self, chain_table_ptr) as i32;
    pub const CHAIN_CONTEXT_OFFSET: i32 = offset_of!(Self, chain_context) as i32;
    pub const REGION_TOKEN_OFFSET: i32 = offset_of!(Self, region_token) as i32;
    pub const RESERVATION_OFFSET: i32 = offset_of!(Self, reservation) as i32;
    pub const RESERVATION_ADDRESS_OFFSET: i32 = offset_of!(Self, reservation_address) as i32;
    pub const RESERVATION_VALUE_OFFSET: i32 = offset_of!(Self, reservation_value) as i32;
    pub const SETTLE_RESERVATION_FN_OFFSET: i32 = offset_of!(Self, settle_reservation_fn) as i32;
    pub const HART_OFFSET: i32 = offset_of!(Self, hart) as i32;
    pub const CSR_PRIVILEGE_OFFSET: i32 = offset_of!(Self, csr_privilege) as i32;
    pub const OTHER_READ_TLB_PTR_OFFSET: i32 = offset_of!(Self, other_read_tlb_ptr) as i32;
    pub const OTHER_WRITE_TLB_PTR_OFFSET: i32 = offset_of!(Self, other_write_tlb_ptr) as i32;
    pub const SUM_CHANGED_OFFSET: i32 = offset_of!(Self, sum_changed) as i32;
    pub const JUMP_PC_OFFSET: i32 = offset_of!(Self, jump_pc) as i32;
    pub const JUMP_TARGET_OFFSET: i32 = offset_of!(Self, jump_target) as i32;
    pub const CHAIN_BUDGET_OFFSET: i32 = offset_of!(Self, chain_budget) as i32;
    pub const READABLE_COUNTERS_OFFSET: i32 = offset_of!(Self, readable_counters) as i32;
    pub const CYCLE_BASE_OFFSET: i32 = offset_of!(Self, cycle_base) as i32;
    pub const INSTRET_BASE_OFFSET: i32 = offset_of!(Self, instret_base) as i32;
    pub const TIME_FN_OFFSET: i32 = offset_of!(Self, time_fn) as i32;
    pub const RESOLVE_FN_OFFSET: i32 = offset_of!(Self, resolve_fn) as i32;
    pub const FLOATS_ACTIVE_OFFSET: i32 = offset_of!(Self, floats_active) as i32;
    pub const MACHINE_FIELDS_OFFSET: i32 = offset_of!(Self, machine_fields) as i32;
    pub const SPACE_OFFSET: i32 = offset_of!(Self, space) as i32;
    pub const SPACES_OFFSET: i32 = offset_of!(Self, spaces) as i32;
    pub const GLOBAL_CONTEXT_OFFSET: i32 = offset_of!(Self, global_context) as i32;
    pub const MODE_COUNTERS_OFFSET: i32 = offset_of!(Self, mode_counters) as i32;
    pub const PROVIDED_COUNTERS_OFFSET: i32 = offset_of!(Self, provided_counters) as i32;
    pub const CODE_EPOCH_PTR_OFFSET: i32 = offset_of!(Self, code_epoch_ptr) as i32;
    pub const CODE_EPOCH_OFFSET: i32 = offset_of!(Self, code_epoch) as i32;
    pub const DISTANCES_OFFSET: i32 = offset_of!(Self, distances) as i32;
    pub const DISTANCE_MISTAKES_OFFSET: i32 = offset_of!(Self, distance_mistakes) as i32;
    pub const FENCE_FN_OFFSET: i32 = offset_of!(Self, fence_fn) as i32;
    pub const PAGE_CHANGES_LEFT_OFFSET: i32 = offset_of!(Self, page_changes_left) as i32;
    pub const PAGE_CHANGE_PC_OFFSET: i32 = offset_of!(Self, page_change_pc) as i32;

    /// Members of the last argument of [`Self::fence_fn`].
    pub const FENCE_ADDRESS: u64 = 1 << 0;
    pub const FENCE_ASID: u64 = 1 << 1;

    /// Value of [`Self::jump_pc`] that is no address of an instruction.
    pub const NO_JUMP: u64 = u64::MAX;

    /// Members of [`Self::readable_counters`]. The first three are the bits of
    /// `mcounteren`.
    pub const COUNTER_CYCLE: u64 = 1 << 0;
    /// `time` keeps its value in the hart during this run.
    pub const COUNTER_TIME: u64 = 1 << 1;
    pub const COUNTER_INSTRET: u64 = 1 << 2;
    /// [`Self::time_fn`] provides `time`.
    pub const COUNTER_TIME_CALL: u64 = 1 << 3;

    /// Value of [`Self::reservation`] while the runtime has a reservation.
    pub const RESERVATION_HELD: u64 = 0x100;
    /// Added to the size argument of `load_exclusive_fn` when native code can
    /// continue with an open reservation. The callback then sets
    /// [`Self::reservation`] and the two fields after it.
    pub const OPENS_RESERVATION: u64 = 0x100;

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
        assert_eq!(size_of::<RiscVGuestRegs>(), 1816);
        assert_eq!(RiscVGuestRegs::X_OFFSET, 0);
        assert_eq!(RiscVGuestRegs::F_OFFSET, 256);
        assert_eq!(RiscVGuestRegs::PC_OFFSET, 512);
        assert_eq!(RiscVGuestRegs::LOAD_FN_OFFSET, 544);
        assert_eq!(RiscVGuestRegs::V_OFFSET, 624);
        assert_eq!(RiscVGuestRegs::VL_OFFSET, 1136);
        assert_eq!(RiscVGuestRegs::READ_TLB_PTR_OFFSET, 1192);
        assert_eq!(RiscVGuestRegs::RETIRED_COUNT_OFFSET, 1208);
        assert_eq!(RiscVGuestRegs::EXIT_REQUEST_PTR_OFFSET, 1240);
        assert_eq!(RiscVGuestRegs::CHAIN_TABLE_PTR_OFFSET, 1248);
        assert_eq!(RiscVGuestRegs::CHAIN_CONTEXT_OFFSET, 1256);
        assert_eq!(RiscVGuestRegs::REGION_TOKEN_OFFSET, 1264);
        assert_eq!(RiscVGuestRegs::RESERVATION_OFFSET, 1272);
        assert_eq!(RiscVGuestRegs::SETTLE_RESERVATION_FN_OFFSET, 1296);
        assert_eq!(RiscVGuestRegs::HART_OFFSET, 1304);
        assert_eq!(RiscVGuestRegs::CSR_PRIVILEGE_OFFSET, 1312);
        assert_eq!(RiscVGuestRegs::OTHER_READ_TLB_PTR_OFFSET, 1320);
        assert_eq!(RiscVGuestRegs::SUM_CHANGED_OFFSET, 1336);
        assert_eq!(RiscVGuestRegs::JUMP_PC_OFFSET, 1344);
        assert_eq!(RiscVGuestRegs::JUMP_TARGET_OFFSET, 1352);
        assert_eq!(RiscVGuestRegs::CHAIN_BUDGET_OFFSET, 1360);
        assert_eq!(RiscVGuestRegs::READABLE_COUNTERS_OFFSET, 1368);
        assert_eq!(RiscVGuestRegs::CYCLE_BASE_OFFSET, 1376);
        assert_eq!(RiscVGuestRegs::INSTRET_BASE_OFFSET, 1384);
        assert_eq!(RiscVGuestRegs::TIME_FN_OFFSET, 1392);
        assert_eq!(RiscVGuestRegs::RESOLVE_FN_OFFSET, 1400);
        assert_eq!(RiscVGuestRegs::FLOATS_ACTIVE_OFFSET, 1408);
        assert_eq!(RiscVGuestRegs::MACHINE_FIELDS_OFFSET, 1416);
        assert_eq!(RiscVGuestRegs::SPACE_OFFSET, 1456);
        assert_eq!(RiscVGuestRegs::SPACES_OFFSET, 1464);
        assert_eq!(RiscVGuestRegs::GLOBAL_CONTEXT_OFFSET, 1472);
        assert_eq!(RiscVGuestRegs::MODE_COUNTERS_OFFSET, 1480);
        assert_eq!(RiscVGuestRegs::PROVIDED_COUNTERS_OFFSET, 1504);
        assert_eq!(RiscVGuestRegs::CODE_EPOCH_PTR_OFFSET, 1512);
        assert_eq!(RiscVGuestRegs::CODE_EPOCH_OFFSET, 1520);
        assert_eq!(RiscVGuestRegs::DISTANCES_OFFSET, 1528);
        assert_eq!(RiscVGuestRegs::DISTANCE_MISTAKES_OFFSET, 1784);
        assert_eq!(RiscVGuestRegs::FENCE_FN_OFFSET, 1792);
        assert_eq!(RiscVGuestRegs::PAGE_CHANGES_LEFT_OFFSET, 1800);
        assert_eq!(RiscVGuestRegs::PAGE_CHANGE_PC_OFFSET, 1808);
    }
}
