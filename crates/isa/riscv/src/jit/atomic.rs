//! Native RISC-V atomic helpers.

use rax_model_riscv::cause;
use rax_smir::abi::riscv::helpers::RiscVAtomicCasStatus;
use rax_smir::abi::riscv::registers::{RiscVAtomicCasResult, RiscVAtomicResult, RiscVGuestRegs};

use super::context::JitContext;
use super::helpers::define_jit_abi;
use crate::memory::{Access, AtomicOp, Mapped};

fn valid_order(order: u64) -> bool {
    order <= 4
}

fn fence_before(order: u64) {
    use std::sync::atomic::{Ordering, fence};
    match order {
        2 | 3 => fence(Ordering::Release),
        4 => fence(Ordering::SeqCst),
        _ => {}
    }
}

fn fence_after(order: u64) {
    use std::sync::atomic::{Ordering, fence};
    match order {
        1 | 3 => fence(Ordering::Acquire),
        4 => fence(Ordering::SeqCst),
        _ => {}
    }
}

/// Translate and perform one aligned transaction. AMO faults are store faults
/// (Privileged 1.13, Machine Cause).
fn transact(context: &mut JitContext, address: u64, size: u8, operation: AtomicOp) -> Option<u128> {
    let mapped = match context.translate(address, Access::Store) {
        Ok(mapped) => mapped,
        Err(trap) => {
            context.record_failure(trap);
            return None;
        }
    };
    let physical = mapped.physical;
    if context.replays_code_store(physical, usize::from(size)) {
        return None;
    }
    let result = context.cpu().mem.atomic(physical, size, operation);
    context.drop_revoked_pointers();
    match result {
        Ok(old) => {
            context.note_store(physical);
            context.fill_fast_tlb(address, mapped, true);
            Some(old)
        }
        Err(_) => {
            context.record_fault(cause::STORE_ACCESS_FAULT, address);
            None
        }
    }
}

unsafe fn atomic_rmw(
    ctx: u64,
    address: u64,
    operand: u64,
    size: u64,
    op: u64,
    order: u64,
) -> RiscVAtomicResult {
    // SAFETY: Generated code passes the context of the running burst.
    let Some(context) = (unsafe { JitContext::from_abi(ctx) }) else {
        return RiscVAtomicResult::default();
    };
    let address = address & context.address_mask();
    if !matches!(size, 4 | 8) || address % size != 0 || !valid_order(order) || op > 11 {
        context.record_fault(cause::STORE_MISALIGNED, address);
        return RiscVAtomicResult::default();
    }
    if context.replays_unlogged_access() {
        return RiscVAtomicResult::default();
    }
    let operation = match op {
        0 => AtomicOp::Add(operand),
        1 => AtomicOp::Subtract(operand),
        2 => AtomicOp::Negate,
        3 => AtomicOp::And(operand),
        4 => AtomicOp::Or(operand),
        5 => AtomicOp::Xor(operand),
        6 => AtomicOp::Nand(operand),
        7 => AtomicOp::SignedMax(operand),
        8 => AtomicOp::SignedMin(operand),
        9 => AtomicOp::UnsignedMax(operand),
        10 => AtomicOp::UnsignedMin(operand),
        _ => AtomicOp::Exchange(operand),
    };
    fence_before(order);
    let Some(old) = transact(context, address, size as u8, operation) else {
        return RiscVAtomicResult::default();
    };
    fence_after(order);
    RiscVAtomicResult {
        value: old as u64,
        access_success: 1,
    }
}

unsafe fn compare_and_swap(
    ctx: u64,
    address: u64,
    expected: u64,
    new_value: u64,
    size: u64,
    order: u64,
) -> RiscVAtomicCasResult {
    // SAFETY: Generated code passes the context of the running burst.
    let Some(context) = (unsafe { JitContext::from_abi(ctx) }) else {
        return RiscVAtomicCasResult::default();
    };
    let address = address & context.address_mask();
    if !matches!(size, 4 | 8) || address % size != 0 || !valid_order(order) {
        context.record_fault(cause::STORE_MISALIGNED, address);
        return RiscVAtomicCasResult::default();
    }
    if context.replays_unlogged_access() {
        return RiscVAtomicCasResult::default();
    }
    let mask = if size == 8 {
        u64::MAX
    } else {
        u64::from(u32::MAX)
    };
    let operation = AtomicOp::CompareExchange {
        expected: u128::from(expected & mask),
        replacement: u128::from(new_value & mask),
    };
    fence_before(order);
    let result = transact(context, address, size as u8, operation);
    // Generated code settles an open reservation before any access but its SC.
    // The interpreter needs the reservation when it repeats the SC.
    if context.has_open_reservation() && !context.replay {
        context.publish_reservation();
    }
    let Some(old) = result else {
        return RiscVAtomicCasResult::default();
    };
    fence_after(order);
    let old = old as u64;
    RiscVAtomicCasResult {
        old,
        status: cas_status(old == expected & mask),
    }
}

fn cas_status(swapped: bool) -> u64 {
    if swapped {
        RiscVAtomicCasStatus::Swapped as u64
    } else {
        RiscVAtomicCasStatus::CompareFailed as u64
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn compare_and_swap_pair(
    ctx: u64,
    address: u64,
    expected_lo: u64,
    expected_hi: u64,
    new_lo: u64,
    new_hi: u64,
    order: u64,
    failure_order: u64,
    out_old_hi: *mut u64,
) -> RiscVAtomicCasResult {
    // SAFETY: Generated code passes the context of the running burst.
    let Some(context) = (unsafe { JitContext::from_abi(ctx) }) else {
        return RiscVAtomicCasResult::default();
    };
    let address = address & context.address_mask();
    let required_failure_order = u64::from(matches!(order, 1 | 3 | 4));
    if address % 16 != 0 {
        context.record_fault(cause::STORE_MISALIGNED, address);
        return RiscVAtomicCasResult::default();
    }
    if !valid_order(order) || failure_order != required_failure_order || out_old_hi.is_null() {
        context.record_fault(cause::STORE_ACCESS_FAULT, address);
        return RiscVAtomicCasResult::default();
    }
    if context.replays_unlogged_access() {
        return RiscVAtomicCasResult::default();
    }
    let expected = u128::from(expected_lo) | (u128::from(expected_hi) << 64);
    let replacement = u128::from(new_lo) | (u128::from(new_hi) << 64);
    let operation = AtomicOp::CompareExchange {
        expected,
        replacement,
    };
    fence_before(order);
    let Some(old) = transact(context, address, 16, operation) else {
        return RiscVAtomicCasResult::default();
    };
    let swapped = old == expected;
    fence_after(if swapped { order } else { failure_order });
    // SAFETY: the lowered ABI supplies a live high-word result slot; null was
    // rejected before accessing guest RAM. No result is published on a fault.
    unsafe { out_old_hi.write((old >> 64) as u64) };
    RiscVAtomicCasResult {
        old: old as u64,
        status: cas_status(swapped),
    }
}

/// Translate an LR or SC address. A failed translation ends the reservation.
fn reserved_address(context: &mut JitContext, address: u64, access: Access) -> Option<Mapped> {
    match context.translate(address, access) {
        Ok(mapped) => Some(mapped),
        Err(trap) => {
            context.clear_reservation();
            context.record_failure(trap);
            None
        }
    }
}

unsafe fn load_exclusive(ctx: u64, address: u64, size: u64) -> RiscVAtomicResult {
    // SAFETY: Generated code passes the context of the running burst.
    let Some(context) = (unsafe { JitContext::from_abi(ctx) }) else {
        return RiscVAtomicResult::default();
    };
    let address = address & context.address_mask();
    let opens = size & RiscVGuestRegs::OPENS_RESERVATION != 0;
    let size = size & !RiscVGuestRegs::OPENS_RESERVATION;
    if !matches!(size, 4 | 8) || address % size != 0 {
        context.record_fault(cause::LOAD_MISALIGNED, address);
        return RiscVAtomicResult::default();
    }
    if context.replays_unlogged_access() {
        return RiscVAtomicResult::default();
    }
    let Some(mapped) = reserved_address(context, address, Access::Load) else {
        return RiscVAtomicResult::default();
    };
    if opens && let Some(value) = context.open_reservation(address, mapped, size as usize) {
        return RiscVAtomicResult {
            value,
            access_success: 1,
        };
    }
    // An LR that fails may leave the reservation before it in place.
    context.settle_reservation();
    let mut bytes = [0u8; 8];
    let memory = &mut context.cpu().mem;
    let result = memory.load_reserved(mapped.physical, &mut bytes[..size as usize]);
    context.drop_revoked_pointers();
    if result.is_err() {
        context.record_fault(cause::LOAD_ACCESS_FAULT, address);
        return RiscVAtomicResult::default();
    }
    context.hold_reservation(mapped.physical);
    RiscVAtomicResult {
        value: u64::from_le_bytes(bytes),
        access_success: 1,
    }
}

unsafe fn store_exclusive(ctx: u64, address: u64, value: u64, size: u64) -> RiscVAtomicResult {
    // SAFETY: Generated code passes the context of the running burst.
    let Some(context) = (unsafe { JitContext::from_abi(ctx) }) else {
        return RiscVAtomicResult::default();
    };
    let address = address & context.address_mask();
    if !matches!(size, 4 | 8) || address % size != 0 {
        context.record_fault(cause::STORE_MISALIGNED, address);
        return RiscVAtomicResult::default();
    }
    if context.replays_unlogged_access() {
        return RiscVAtomicResult::default();
    }
    // The SC has another size than the LR or another address, which can be
    // mapped to the same memory.
    context.settle_reservation();
    let Some(mapped) = reserved_address(context, address, Access::Store) else {
        return RiscVAtomicResult::default();
    };
    let physical = mapped.physical;
    if context.replays_code_store(physical, size as usize) {
        return RiscVAtomicResult::default();
    }
    let cpu = context.cpu();
    let reservation = cpu.reservation.take();
    let eligible = reservation == Some(physical);
    let stored =
        cpu.mem
            .store_conditional(physical, &value.to_le_bytes()[..size as usize], eligible);
    let Ok(succeeds) = stored else {
        context.record_fault(cause::STORE_ACCESS_FAULT, address);
        if context.replay {
            // The interpreter executes the instruction and needs it.
            context.cpu().reservation = reservation;
        }
        context.publish_reservation();
        return RiscVAtomicResult::default();
    };
    context.publish_reservation();
    if succeeds {
        context.note_store(physical);
    } else if reservation.is_none() {
        // Generated code fails the next one itself if it finds the page.
        context.drop_revoked_pointers();
        context.fill_fast_tlb(address, mapped, true);
    }
    RiscVAtomicResult {
        value: u64::from(succeeds),
        access_success: 1,
    }
}

unsafe fn clear_exclusive(ctx: u64) {
    // SAFETY: Generated code passes the context of the running burst.
    if let Some(context) = unsafe { JitContext::from_abi(ctx) } {
        context.clear_reservation();
    }
}

unsafe fn settle_reservation(ctx: u64) {
    // SAFETY: Generated code passes the context of the running burst.
    if let Some(context) = unsafe { JitContext::from_abi(ctx) } {
        context.settle_reservation();
    }
}

define_jit_abi!(jit_atomic_rmw, atomic_rmw, (ctx: u64, address: u64, operand: u64, size: u64, op: u64, order: u64) -> RiscVAtomicResult);
define_jit_abi!(jit_compare_and_swap, compare_and_swap, (ctx: u64, address: u64, expected: u64, new_value: u64, size: u64, order: u64) -> RiscVAtomicCasResult);
define_jit_abi!(jit_compare_and_swap_pair, compare_and_swap_pair, (ctx: u64, address: u64, expected_lo: u64, expected_hi: u64, new_lo: u64, new_hi: u64, order: u64, failure_order: u64, out_old_hi: *mut u64) -> RiscVAtomicCasResult);
define_jit_abi!(jit_load_exclusive, load_exclusive, (ctx: u64, address: u64, size: u64) -> RiscVAtomicResult);
define_jit_abi!(jit_store_exclusive, store_exclusive, (ctx: u64, address: u64, value: u64, size: u64) -> RiscVAtomicResult);
define_jit_abi!(jit_clear_exclusive, clear_exclusive, (ctx: u64) -> ());
define_jit_abi!(jit_settle_reservation, settle_reservation, (ctx: u64) -> ());

#[cfg(test)]
mod tests {
    use rax_model_riscv::{FlatMemory, RiscVConfig};
    use rax_smir::optimize::OptLevel;

    use super::super::TimeSource;
    use super::super::helpers::new_guest_registers;
    use super::*;
    use crate::cpu::RiscVCpu;

    /// SMIR has three operations that no RISC-V instruction uses.
    #[test]
    fn all_twelve_rmw_operations_preserve_width_and_signedness() {
        const ADDRESS: u64 = 0x800;
        let memory = Box::new(FlatMemory::new(0, 0x1000));
        let mut cpu = RiscVCpu::new(RiscVConfig::rv64gc(), memory);
        let mut state = new_guest_registers();
        let mut context = JitContext {
            cpu: &raw mut cpu,
            state: &raw mut *state,
            data: None,
            fast_tlb: false,
            level: OptLevel::O2,
            time: TimeSource::Hart,
            continues_in_handlers: false,
            deliver: RiscVCpu::deliver_trap,
            base_cycle: 0,
            base_instret: 0,
            fault: None,
            exit: None,
            replay: false,
            callouts: 0,
            trapped: 0,
            undo: None,
        };
        for size in [4, 8] {
            let sign = 1u64 << (size * 8 - 1);
            let mask = u64::MAX >> (64 - size * 8);
            let old = sign + 1;
            let operand = sign - 1;
            let expected = [
                0,        // add
                2,        // subtract
                sign - 1, // negate
                1,        // and
                mask,     // or
                mask ^ 1, // xor
                mask ^ 1, // nand
                sign - 1, // signed maximum
                sign + 1, // signed minimum
                sign + 1, // unsigned maximum
                sign - 1, // unsigned minimum
                sign - 1, // exchange
            ];
            for (operation, new) in expected.into_iter().enumerate() {
                for order in 0..=4 {
                    let what = format!("size {size}, operation {operation}, order {order}");
                    let bytes = &old.to_le_bytes()[..size as usize];
                    context.cpu().write_memory(ADDRESS, bytes).unwrap();
                    let address = &raw mut context as usize as u64;
                    // SAFETY: `context`, the hart and the registers stay live
                    // during the call, and no reference to them does.
                    let result = unsafe {
                        atomic_rmw(address, ADDRESS, operand, size, operation as u64, order)
                    };
                    assert_eq!((result.value, result.access_success), (old, 1), "{what}");
                    assert!(context.fault.is_none(), "{what}");
                    let mut bytes = [0; 8];
                    let stored = &mut bytes[..size as usize];
                    context.cpu().read_memory(ADDRESS, stored).unwrap();
                    assert_eq!(u64::from_le_bytes(bytes), new, "{what}");
                }
            }
        }
    }
}
