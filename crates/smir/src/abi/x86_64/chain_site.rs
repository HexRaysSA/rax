//! Transfers between regions that a routine of the runtime completes.
//!
//! A region with its guest registers in host registers calls the routine through
//! a word of the entry trampoline. The return address of the call is the address
//! of the operands, and the routine does not return to it.

use super::x86_chain_slot;
use super::{X86_CHAIN_ENTRIES, X86ChainEntry};

/// Offsets from RBP, the frame pointer of a region, to the addresses of the
/// routines. Their code is in `runtime/x86_64/chain_transfer.rs`.
///
/// The first one leaves at a constant guest PC and takes the start of an
/// [`X86ChainedCall`] up to `slot_offset`.
pub const X86_CHAINED_EXIT_AT_RBP: i32 = 48;
/// CALL with a constant target and an [`X86ChainedCall`], in 64-bit code.
pub const X86_CHAINED_CALL_AT_RBP: i32 = 56;
/// RET without an immediate and with an [`X86ChainedReturn`], in 64-bit code.
pub const X86_CHAINED_RETURN_AT_RBP: i32 = 64;
/// As [`X86_CHAINED_CALL_AT_RBP`], with 32-bit operands on a flat 32-bit stack.
pub const X86_CHAINED_CALL32_AT_RBP: i32 = 72;
/// As [`X86_CHAINED_RETURN_AT_RBP`], with 32-bit operands on a flat 32-bit
/// stack.
pub const X86_CHAINED_RETURN32_AT_RBP: i32 = 80;
/// Transfer to the valid target in RDX, which the region enters with a jump. RCX
/// is the number of completed instructions that the state does not count yet,
/// with the transfer, and RAX the state pointer. Upwards from RSP, the stack has
/// the guest RDX and RCX, the status flags as LAHF and SETO leave them in AX, and
/// the guest RAX.
pub const X86_CHAINED_JUMP_AT_RBP: i32 = 88;

/// Operands behind the call for a CALL or an exit.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X86ChainedCall {
    /// Guest PC to continue at.
    pub target: u64,
    /// Completed instructions that the state does not count yet, with the CALL.
    pub retired: u32,
    /// Offset of the first entry for `target` in `GuestRegs::chain_table`.
    pub slot_offset: u32,
    /// Guest PC of the CALL, where the region ends if the store faults.
    pub guest_pc: u64,
    /// Return address that the CALL stores.
    pub return_pc: u64,
}

/// Operands behind the call for a RET.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X86ChainedReturn {
    /// Guest PC of the RET, where the region ends if it faults.
    pub guest_pc: u64,
    /// As [`X86ChainedCall::retired`], with the RET.
    pub retired: u32,
}

/// Value of [`X86ChainedCall::slot_offset`] for `target`.
pub const fn x86_chain_slot_offset(target: u64) -> u32 {
    // Every offset fits, also where `usize` has more than 32 bits.
    const _: () = assert!(X86_CHAIN_ENTRIES <= u32::MAX as usize / size_of::<X86ChainEntry>());
    (x86_chain_slot(target) * size_of::<X86ChainEntry>()) as u32
}
