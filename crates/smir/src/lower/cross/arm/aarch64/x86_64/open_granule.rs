//! Exclusive accesses to open granules.
//!
//! A CPU with peers uses them if it accesses memory between a load-exclusive and its
//! store-exclusive, see `armed_monitor`. The [`OpenGranule`] at the location has a version
//! that changes whenever anybody stores there. The load-exclusive finds the granule in the
//! TLB for stores and notes the version in the frame before it reads the memory. The
//! store-exclusive changes the noted version to an odd one with a locked comparison, which
//! keeps all others out, stores, and counts the version up once more.
//!
//! If the granule is not open, the runtime makes both accesses, and opens the granule after
//! the store.

use rax_memory::reservations::OpenGranule;

use crate::abi::aarch64::exclusive_monitor::A64FrameMonitor;
use crate::abi::aarch64::open_pages::{A64OpenPage, A64OpenPages};
use crate::abi::aarch64::recent_pages::A64FastTlbTable;
use crate::ir::types::{DispSize, MemoryOrder, OpWidth, VReg};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;
use crate::lower::x86_64::X86Cond;

use super::asm::Mem;
use super::exclusive::{ExclusiveValue, access_width};
use super::tlb::{ADD_OPCODE, CMP_OPCODE, TlbTable};
use super::{ACC, ADDR, Aarch64X86_64Lowerer, B0, HI, RHS};

/// A store-exclusive of up to 8 bytes.
#[derive(Clone, Copy, Debug)]
pub(super) struct ExclusiveStore {
    pub(super) guest_pc: u64,
    /// `None` is `XZR`.
    pub(super) status: Option<VReg>,
    pub(super) value: ExclusiveValue,
    pub(super) address: PhysReg,
    pub(super) size: i64,
    pub(super) order: MemoryOrder,
}

impl Aarch64X86_64Lowerer {
    /// Find the page of `address` in the TLB. Sets `granule` to the address of the
    /// `OpenGranule` and then `host` to the host address of the location. Returns the jump
    /// of a miss, before which only `ACC` and `RHS` change.
    fn emit_open_lookup(&mut self, address: PhysReg, host: PhysReg, granule: PhysReg) -> usize {
        const ENTRY_SHIFT: u32 = A64OpenPage::SIZE.trailing_zeros();
        const ENTRY_MASK: i64 = ((A64OpenPages::ENTRIES - 1) << ENTRY_SHIFT) as i64;
        let field = |offset| Mem::at(ACC, A64FastTlbTable::OPEN_OFFSET + offset);

        {
            let mut e = self.asm();
            e.emit_mov_rr(ACC, address, OpWidth::W32);
            e.emit_shr_ri(ACC, 12 - ENTRY_SHIFT as u8, OpWidth::W32);
            e.emit_and_ri(ACC, ENTRY_MASK, OpWidth::W32);
        }
        self.emit_add_table(ACC, TlbTable::Write);
        {
            let mut e = self.asm();
            e.emit_mov_rr(RHS, address, OpWidth::W64);
            e.emit_and_ri(RHS, -4096, OpWidth::W64);
        }
        self.emit_alu_operand(CMP_OPCODE, RHS, field(A64OpenPage::PAGE_OFFSET));
        let miss = self.emit_jcc_placeholder(X86Cond::Ne);
        {
            let mut e = self.asm();
            e.emit_mov_rr(granule, address, OpWidth::W32);
            e.emit_and_ri(granule, OpenGranule::OFFSET_MASK as i64, OpWidth::W32);
        }
        self.emit_alu_operand(ADD_OPCODE, granule, field(A64OpenPage::GRANULES_OFFSET));
        let addend = field(A64OpenPage::HOST_ADDEND_OFFSET);
        let mut e = self.asm();
        e.emit_mov_rm(RHS, addend.base, addend.disp, OpWidth::W64);
        e.emit_lea_sib(host, Some(RHS), address, 1, 0);
        miss
    }

    /// Find the open granule for a load-exclusive of `size` bytes at `address`, and note
    /// its version in the frame. The caller then loads from the host address in `B0`.
    /// Returns the jumps of accesses that the runtime has to make.
    pub(super) fn emit_open_load(
        &mut self,
        address: PhysReg,
        size: i64,
        monitor: i32,
    ) -> Vec<usize> {
        const GRANULE_MASK: i64 = -(size_of::<OpenGranule>() as i64);

        let mut misses = Vec::with_capacity(3);
        misses.extend(self.emit_alignment_test(address, size));
        misses.push(self.emit_open_lookup(address, B0, HI));
        {
            // A store that is in progress makes the comparison fail later.
            let mut e = self.asm();
            e.emit_mov_rm(RHS, HI, OpenGranule::VERSION_OFFSET, OpWidth::W64);
            e.emit_and_ri(RHS, -2, OpWidth::W64);
            let version = monitor + A64FrameMonitor::VERSION_OFFSET;
            e.emit_mov_mr(PhysReg::Rbp, version, RHS, OpWidth::W64);
            let host = monitor + A64FrameMonitor::HOST_OFFSET;
            e.emit_mov_mr(PhysReg::Rbp, host, B0, OpWidth::W64);
            e.emit_mov_rr(ACC, B0, OpWidth::W64);
            e.emit_and_ri(ACC, GRANULE_MASK, OpWidth::W64);
        }
        self.emit_alu_operand(CMP_OPCODE, ACC, Mem::at(HI, OpenGranule::ADDRESS_OFFSET));
        misses.push(self.emit_jcc_placeholder(X86Cond::Ne));
        misses
    }

    /// Make a store-exclusive for which the monitor in the frame has the address, the size
    /// and a version.
    pub(super) fn emit_open_store(
        &mut self,
        store: ExclusiveStore,
        monitor: i32,
    ) -> Result<(), LowerError> {
        let mut lost = vec![self.emit_open_lookup(store.address, ADDR, B0)];
        self.compare_with_frame(ADDR, monitor + A64FrameMonitor::HOST_OFFSET);
        lost.push(self.emit_jcc_placeholder(X86Cond::Ne));
        {
            let mut e = self.asm();
            let version = monitor + A64FrameMonitor::VERSION_OFFSET;
            e.emit_mov_rm(ACC, PhysReg::Rbp, version, OpWidth::W64);
            e.emit_lea(HI, ACC, 1);
            e.emit_lock_prefix();
            let version = OpenGranule::VERSION_OFFSET;
            e.emit_cmpxchg_mr_disp(B0, version, DispSize::Auto, HI, OpWidth::W64);
        }
        let changed = self.emit_jcc_placeholder(X86Cond::Ne);

        let source = self.read_exclusive(store.value)?;
        let width = access_width(store.size);
        if store.order == MemoryOrder::Relaxed {
            self.asm().emit_mov_mr(ADDR, 0, source, width);
        } else {
            // A later load-acquire has to come after the store.
            self.emit_copy(RHS, source, OpWidth::W64);
            self.asm()
                .emit_xchg_mr_disp(ADDR, 0, DispSize::Auto, RHS, width);
        }
        self.asm().emit_alu_mi_disp(
            0, // ADD
            B0,
            OpenGranule::VERSION_OFFSET,
            DispSize::Auto,
            1,
            OpWidth::W64,
        );
        self.emit_mov_imm(ACC, 0, OpWidth::W32);
        let stored = self.emit_jmp_placeholder();
        self.patch_rel32_to_current(changed)?;
        self.emit_mov_imm(ACC, 1, OpWidth::W32);
        self.patch_rel32_to_current(stored)?;
        self.disarm_frame_monitor(monitor);
        self.write_status(store.status)?;

        // The page is another one or has left the TLB. The runtime finds out whether the
        // location is still the same.
        self.emit_cold_path(lost, move |s| {
            s.emit_spilled_hand_off()?;
            let address = monitor + A64FrameMonitor::ADDRESS_OFFSET;
            s.asm()
                .emit_mov_rm(ADDR, PhysReg::Rbp, address, OpWidth::W64);
            s.emit_runtime_store_exclusive(ExclusiveStore {
                address: ADDR,
                ..store
            })
        });
        Ok(())
    }
}
