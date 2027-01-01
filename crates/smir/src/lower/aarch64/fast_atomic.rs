//! Compare-and-swap on a page that the inline fast TLB maps for stores.
//!
//! `CAS` of FEAT_LSE performs the whole operation, so the probe and the access
//! need no more scratch registers than a pair does, and NZCV stays unchanged. A
//! host without it executes a loop of exclusive accesses, which has the same
//! results. Misses and addresses that are not aligned use the runtime callback.

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::ir::types::{Address, MemWidth, MemoryOrder, OpWidth, VReg};
use crate::lower::LowerError;

use super::Aarch64Lowerer;
use super::fast_tlb::FastTlbAccess;

/// The operands of a compare-and-swap in a region with memory helpers.
#[derive(Clone, Copy, Debug)]
pub(super) struct CompareAndSwap {
    pub(super) dst: VReg,
    pub(super) success: VReg,
    pub(super) expected: VReg,
    pub(super) new: VReg,
    pub(super) width: MemWidth,
    pub(super) order: MemoryOrder,
}

impl Aarch64Lowerer {
    /// Emit `swap` at `addr`, inline if the operands allow it.
    pub(super) fn emit_jit_compare_and_swap(
        &mut self,
        guest_pc: u64,
        addr: &Address,
        swap: CompareAndSwap,
    ) -> Result<(), LowerError> {
        if self.fast_swap_supported(addr, &swap) {
            self.emit_fast_swap(guest_pc, addr, swap)
        } else {
            self.emit_checked_swap(guest_pc, addr, swap)
        }
    }

    /// Emit `swap` as a call of the runtime callback.
    pub(super) fn emit_checked_swap(
        &mut self,
        guest_pc: u64,
        addr: &Address,
        swap: CompareAndSwap,
    ) -> Result<(), LowerError> {
        self.emit_jit_cas(
            guest_pc,
            swap.dst,
            Some(swap.success),
            addr,
            swap.expected,
            swap.new,
            swap.width,
            swap.order,
        )
    }

    fn fast_swap_supported(&self, addr: &Address, swap: &CompareAndSwap) -> bool {
        let readable = |register: VReg| {
            matches!(register, VReg::Imm(_))
                || self.resolve_hybrid_backing(register).is_some()
                || Self::gpr_arm_or_x86(register).is_ok()
        };
        let writable = |register: VReg| {
            self.resolve_hybrid_backing(register).is_some()
                || Self::dst_gpr_arm_or_x86(register).is_ok()
        };
        self.wide_fast_tlb_supported(addr)
            && Self::mem_size(swap.width).is_ok()
            && [swap.expected, swap.new].into_iter().all(readable)
            && [swap.dst, swap.success].into_iter().all(writable)
    }

    fn emit_fast_swap(
        &mut self,
        guest_pc: u64,
        addr: &Address,
        swap: CompareAndSwap,
    ) -> Result<(), LowerError> {
        let size = Self::mem_size(swap.width)?;
        let (acquire, release) = Self::atomic_order_bits(swap.order);
        let operands = [swap.dst, swap.success, swap.expected, swap.new];
        let table = Aarch64GuestRegs::WRITE_TLB_PTR_OFFSET;
        let probe =
            self.emit_fast_tlb_probe_in(guest_pc, table, addr, &operands, 1 << size, true)?;
        let stack_bytes = probe.stack_bytes();
        let [old, value] = probe.free();

        self.emit_fetch_stored(old, swap.expected, stack_bytes)?;
        let new = self.emit_stored_register(value, swap.new, stack_bytes)?;
        self.emit_cas(old, new, probe.host_addr(), size, acquire, release)?;

        // The swap succeeded if the old and the expected value agree in the bits
        // that the access compares. Only for a difference of zero the count of
        // leading zeros is the width, which is a single bit of the count.
        let (compared, count_bit) = if size == 3 {
            (OpWidth::W64, 6)
        } else {
            (OpWidth::W32, 5)
        };
        let expected = self.emit_stored_register(value, swap.expected, stack_bytes)?;
        self.emit_logic_shifted(value, old, expected, 0b10, false, 0, 0, compared)?; // eor
        if size < 2 {
            let mask = (1 << (8 << size)) - 1;
            self.emit_logic_imm_mask(value, value, 0b00, mask, OpWidth::W32)?;
        }
        const CLZ: u32 = 0x5ac0_1000;
        let register = u32::from(value);
        self.emit(CLZ | (Self::sf(compared)? << 31) | (register << 5) | register);
        self.emit_bitfield(value, value, 0b10, count_bit, count_bit, OpWidth::W32)?;

        self.emit_deliver_loaded(value, swap.success, stack_bytes)?;
        self.emit_deliver_loaded(old, swap.dst, stack_bytes)?;
        self.finish_fast_tlb_access(guest_pc, addr, probe, FastTlbAccess::Swap(swap));
        Ok(())
    }
}

#[cfg(all(test, feature = "jit", target_arch = "aarch64"))]
mod tests {
    use super::*;
    use crate::abi::aarch64::{A64_FAST_TLB_SIZE, A64FastTlbEntry, A64LoadRet};
    use crate::ir::ops::OpKind;
    use crate::ir::types::{ArchReg, ArmReg, FunctionId};
    use crate::ir::{FunctionBuilder, Terminator};
    use crate::lower::SmirLowerer;
    use crate::lower::aarch64::without_lse_for_test;
    use crate::runtime::executable_memory::ExecutableMemory;

    const PAGE: u64 = 0x10_0000;
    const NZCV: u64 = 0xA000_0000;
    /// What the callback reports as the old value.
    const FROM_CALLBACK: u64 = 0x55;

    fn x(number: u8) -> VReg {
        VReg::Arch(ArchReg::Arm(ArmReg::X(number)))
    }

    /// Counts its calls at `calls`.
    unsafe extern "C" fn callback(
        calls: *mut u32,
        _address: u64,
        _expected: u64,
        _new: u64,
        _size: u64,
        _order: u64,
    ) -> A64LoadRet {
        // SAFETY: `run` passes the address of its counter.
        unsafe { *calls += 1 };
        A64LoadRet {
            value: FROM_CALLBACK,
            ok: 1,
        }
    }

    /// Replaces the value at the address in X0, plus 8, if it is X1, by X2.
    /// `dst` receives the old value and `success` the outcome.
    fn compile(
        dst: VReg,
        success: VReg,
        width: MemWidth,
        order: MemoryOrder,
    ) -> (ExecutableMemory, usize) {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
        builder.push_op(
            0x1000,
            OpKind::Cas {
                dst,
                success,
                addr: Address::base_off(x(0), 8),
                expected: x(1),
                new_val: x(2),
                width,
                order,
            },
        );
        builder.set_terminator(Terminator::Return { values: Vec::new() });
        let mut lowerer = Aarch64Lowerer::new();
        lowerer.set_hybrid_state_regs(true);
        lowerer.set_mem_helpers(true);
        lowerer.set_fast_tlb(true);
        let entry = lowerer
            .lower_function(&builder.finish())
            .unwrap()
            .entry_offset;
        let code = lowerer.finalize().unwrap();
        (ExecutableMemory::new(&code).unwrap(), entry)
    }

    /// Runs `code` with `value` at `offset` + 8 of the mapped page. Returns the
    /// registers, the value afterwards and the number of callbacks.
    fn run(
        (memory, entry): &(ExecutableMemory, usize),
        offset: u64,
        value: u64,
        [expected, new]: [u64; 2],
    ) -> (Aarch64GuestRegs, u64, u32) {
        let mut page = vec![0_u64; 512];
        let index = (offset as usize + 8) / 8;
        if let Some(slot) = page.get_mut(index) {
            *slot = value;
        }
        let host = page.as_mut_ptr() as u64;
        let mut table = vec![A64FastTlbEntry::INVALID; A64_FAST_TLB_SIZE];
        table[(PAGE >> 12) as usize % A64_FAST_TLB_SIZE] = A64FastTlbEntry {
            vpage_tag: PAGE,
            host_addend: host.wrapping_sub(PAGE),
        };
        let mut calls = 0_u32;
        let mut registers = Aarch64GuestRegs::default();
        registers.x = std::array::from_fn(|number| 0x1_0000 + number as u64);
        registers.x[0] = PAGE + offset;
        registers.x[1] = expected;
        registers.x[2] = new;
        registers.nzcv = NZCV;
        registers.write_tlb_ptr = table.as_ptr() as u64;
        registers.ctx = &raw mut calls as u64;
        registers.cas_fn = callback as *const () as u64;
        // SAFETY: The code is that of `compile`, whose only memory accesses are
        // those to `page` and the callback. Both outlive the call.
        unsafe { memory.run_aarch64_identity(*entry, &mut registers) };
        (registers, page.get(index).copied().unwrap_or(0), calls)
    }

    #[test]
    fn a_swap_on_a_mapped_page_is_inline() {
        check_inline_swaps();
        without_lse_for_test(check_inline_swaps);
    }

    fn check_inline_swaps() {
        const VALUE: u64 = 0x8877_6655_4433_2211;
        const NEW: u64 = 0x1122_3344_5566_7788;
        // Registers with and without a host register, and the operands.
        let results = [
            (x(3), x(4)),
            (x(18), x(30)),
            (x(1), x(4)),
            (x(3), x(1)),
            (x(2), x(0)),
        ];
        for (width, mask) in [
            (MemWidth::B1, 0xFF),
            (MemWidth::B2, 0xFFFF),
            (MemWidth::B4, 0xFFFF_FFFF),
            (MemWidth::B8, u64::MAX),
        ] {
            for order in [MemoryOrder::Relaxed, MemoryOrder::AcqRel] {
                for (dst, success) in results {
                    let code = compile(dst, success, width, order);
                    let number = |register: VReg| match register {
                        VReg::Arch(ArchReg::Arm(ArmReg::X(number))) => usize::from(number),
                        _ => unreachable!(),
                    };
                    // The access ignores the other bits of the expected value.
                    let top_bit = mask ^ mask >> 1;
                    for (expected, equal) in [
                        (VALUE, true),
                        (VALUE ^ !mask, true),
                        (VALUE ^ 1, false),
                        (VALUE ^ top_bit, false),
                    ] {
                        let (registers, stored, calls) = run(&code, 0x20, VALUE, [expected, NEW]);
                        let context = format!("{width:?} {order:?} {dst:?} {expected:#x}");
                        let swapped = if equal {
                            VALUE & !mask | NEW & mask
                        } else {
                            VALUE
                        };
                        assert_eq!(stored, swapped, "{context}");
                        assert_eq!(registers.x[number(dst)], VALUE & mask, "{context}");
                        assert_eq!(registers.x[number(success)], u64::from(equal), "{context}");
                        assert_eq!((registers.nzcv, calls), (NZCV, 0), "{context}");
                        assert_eq!(registers.x[5], 0x1_0005, "{context}");
                    }
                }
            }
        }
    }

    /// An unaligned address, one in the page behind the mapped one, and one of
    /// an unmapped page with the same index.
    #[test]
    fn other_swaps_use_the_callback() {
        let code = compile(x(3), x(4), MemWidth::B4, MemoryOrder::Relaxed);
        for offset in [1, 2, 0xFFE - 8, 0xFF8, 0x40_0000] {
            for expected in [FROM_CALLBACK, 0] {
                let (registers, stored, calls) = run(&code, offset, 7, [expected, 9]);
                let context = format!("offset {offset:#x} expected {expected:#x}");
                assert_eq!(calls, 1, "{context}");
                assert_ne!(stored, 9, "{context}");
                assert_eq!(registers.x[3], FROM_CALLBACK, "{context}");
                let equal = expected == FROM_CALLBACK;
                assert_eq!(registers.x[4], u64::from(equal), "{context}");
                assert_eq!(registers.nzcv, NZCV, "{context}");
            }
        }
    }
}
