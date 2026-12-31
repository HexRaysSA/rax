//! Guest memory accesses.
//!
//! The inline path checks the start address against a limit that holds for the
//! widest access. Accesses that miss it continue out of line: a stack address
//! may need its SBPF V0 frame gap removed, the table of all regions decides
//! the rest exactly, and what it does not hold goes to the runtime.
//!
//! Accesses to one object share a check of the whole object, which leaves its
//! host address in [`State::LOCATIONS`], or zero. With zero every access goes
//! out of line, where it is checked on its own.

use super::assembler::op_width;
use super::*;
use crate::abi::ebpf::{
    EbpfRegionRow, EbpfSegmentRow, REGION_ROW_BYTES, SEGMENT_ROW_BYTES, SEGMENT_ROWS, WIDEST_ACCESS,
};
use crate::ir::ops::X86AluEncoding;
use crate::ir::types::DispSize;
use crate::lower::cross::ebpf::plan::{Access, Address, Atomic, Located, Place, Value};
use crate::lower::x86_64::BitTestRegOp;

const ROW_LOAD_LIMIT: i32 = core::mem::offset_of!(EbpfSegmentRow, load_limit) as i32;
const ROW_GUEST_BASE: i32 = core::mem::offset_of!(EbpfSegmentRow, guest_base) as i32;
const ROW_STORE_LIMIT: i32 = core::mem::offset_of!(EbpfSegmentRow, store_limit) as i32;
const ROW_HOST_BASE: i32 = core::mem::offset_of!(EbpfSegmentRow, host_base) as i32;

/// Scratch registers of the code that keeps a row, which saves them.
const KEPT_LIMIT: PhysReg = Rsi;
const KEPT_ROW: PhysReg = Rdx;

/// Lowest address bit that selects a segment.
const SEGMENT_SHIFT: u32 = 32;

/// Field of a row with the limit for one direction.
const fn limit_field(store: bool) -> i32 {
    if store {
        ROW_STORE_LIMIT
    } else {
        ROW_LOAD_LIMIT
    }
}

/// What the out-of-line path passes to the runtime and does with its result.
#[derive(Clone, Copy)]
enum Transfer {
    Load(Place),
    /// The stored value in guest form.
    Store(Value),
    /// Operand, comparand and destination of the previous value.
    Atomic {
        operand: Value,
        expected: Option<Value>,
        dst: Option<Place>,
    },
}

/// The rest of an access whose inline check failed.
pub(super) struct ColdAccess {
    entry: Label,
    /// Inline code with the host address in the accumulator. An access to a
    /// located object has none.
    translated: Option<Label>,
    /// Inline code after the access. The accumulator holds the location of a
    /// located object there, which is zero after the out-of-line code.
    done: Label,
    address: Address,
    access: Access,
    transfer: Transfer,
    site: u32,
}

/// The rest of a shared check that failed inline.
pub(super) struct ColdLocation {
    entry: Label,
    /// Inline code after the check, with the location in the accumulator.
    done: Label,
    slot: u8,
    address: Address,
    bytes: u32,
    store: bool,
}

/// The rest of an atomic whose host address is not naturally aligned.
pub(super) struct UnalignedAtomic {
    entry: Label,
    done: Label,
    address: Address,
    transfer: Transfer,
    site: u32,
}

impl Atomic {
    /// The instruction of every operator but the exchange.
    fn alu(self) -> Option<Alu> {
        match self {
            Self::Add => Some(Alu::Add),
            Self::Or => Some(Alu::Or),
            Self::And => Some(Alu::And),
            Self::Xor => Some(Alu::Xor),
            Self::Exchange => None,
        }
    }
}

impl Transfer {
    /// Whether the access needs a writable region.
    fn stores(self) -> bool {
        !matches!(self, Self::Load(_))
    }
}

impl Lowerer<'_> {
    /// Displacement from `FRAME` of an access inside the current frame.
    fn window_offset(&self, address: Address, bytes: u32) -> Option<i32> {
        address.window_offset(self.options.window, bytes)
    }

    /// Put the guest address of the access into the accumulator.
    fn guest_address(&mut self, address: Address) {
        let offset = i32::try_from(address.offset).ok();
        match (self.operand(address.base, Width::W64, ACCUMULATOR), offset) {
            (Operand::Register(base), Some(offset)) if offset != 0 => {
                self.asm.lea(ACCUMULATOR, base, offset);
            }
            (base, _) => {
                self.asm.mov_operand(ACCUMULATOR, base, Width::W64);
                self.add_constant(ACCUMULATOR, address.offset as u64);
            }
        }
    }

    /// Check an access and leave its host address in the accumulator, or that
    /// of its object; the result is the displacement from there. The counter
    /// is free afterwards.
    fn check(
        &mut self,
        address: Address,
        access: Access,
        transfer: Transfer,
        site: u32,
    ) -> (i32, ColdAccess) {
        let mut cold = ColdAccess {
            entry: self.asm.new_label(),
            translated: None,
            done: self.asm.new_label(),
            address,
            access,
            transfer,
            site,
        };
        let held = self.held_location.take();
        if let Some(Located { slot, offset }) = address.located {
            if held != Some(slot) {
                self.asm.load_field(ACCUMULATOR, State::location(slot));
            }
            self.asm
                .emit()
                .emit_test_rr(ACCUMULATOR, ACCUMULATOR, OpWidth::W64);
            self.asm.jump_if(X86Cond::E, cold.entry);
            return (offset, cold);
        }
        self.guest_address(address);
        self.check_extent(access.bytes, transfer.stores(), address.recent, cold.entry);
        let translated = self.asm.new_label();
        self.asm.bind(translated);
        cold.translated = Some(translated);
        (0, cold)
    }

    /// Turn the guest address in the accumulator into the host address when
    /// the inline check finds `bytes` bytes there, using the counter.
    fn check_extent(&mut self, bytes: u32, store: bool, recent: Option<u8>, outside: Label) {
        // The limits are for starts of the widest access.
        let excess = bytes.saturating_sub(WIDEST_ACCESS as u32) as i32;
        if let EbpfMemoryModel::Segmented { .. } = self.options.memory {
            match recent {
                Some(row) => self.check_recent(row, excess, store, outside),
                None => self.check_segment(excess, store, outside),
            }
            return;
        }
        let (base, limit) = if store {
            (State::STORE_BASE, State::STORE_LIMIT)
        } else {
            (State::LOAD_BASE, State::LOAD_LIMIT)
        };
        let from_zero = !store && self.options.memory == EbpfMemoryModel::Flat { from_zero: true };
        let mut offset = ACCUMULATOR;
        if !from_zero || excess != 0 {
            offset = COUNTER;
            self.asm.mov(COUNTER, ACCUMULATOR, Width::W64);
        }
        if !from_zero {
            self.asm
                .alu(Alu::Subtract, COUNTER, Operand::Field(base), Width::W64);
        }
        let limit = Operand::Field(limit);
        self.asm.alu(Alu::Compare, offset, limit, Width::W64);
        self.asm.jump_if(X86Cond::Ae, outside);
        if excess != 0 {
            // The offset is below a limit, so the sum cannot wrap.
            self.asm.lea(COUNTER, COUNTER, excess);
            self.asm.alu(Alu::Compare, COUNTER, limit, Width::W64);
            self.asm.jump_if(X86Cond::Ae, outside);
        }
        let bias = Operand::Field(State::HOST_BIAS);
        self.asm.alu(Alu::Add, ACCUMULATOR, bias, Width::W64);
    }

    /// [`Self::check_extent`] with the table of segments; `excess` is the
    /// length beyond the widest access.
    fn check_segment(&mut self, excess: i32, store: bool, outside: Label) {
        const ROW_SHIFT: u32 = SEGMENT_ROW_BYTES.trailing_zeros();
        const ROW_MASK: i32 = ((SEGMENT_ROWS - 1) * SEGMENT_ROW_BYTES) as i32;
        const GUEST_BASE: i32 = State::SEGMENTS + ROW_GUEST_BASE;
        const HOST_BASE: i32 = State::SEGMENTS + ROW_HOST_BASE;
        let limit = State::SEGMENTS + limit_field(store);
        let asm = &mut self.asm;
        asm.mov(COUNTER, ACCUMULATOR, Width::W64);
        let shift = (SEGMENT_SHIFT - ROW_SHIFT) as u8;
        asm.emit().emit_shr_ri(COUNTER, shift, OpWidth::W64);
        asm.alu(Alu::And, COUNTER, Operand::Immediate(ROW_MASK), Width::W32);
        asm.alu_indexed_field(Alu::Subtract, ACCUMULATOR, COUNTER, GUEST_BASE);
        asm.alu_indexed_field(Alu::Compare, ACCUMULATOR, COUNTER, limit);
        asm.jump_if(X86Cond::Ae, outside);
        if excess != 0 {
            // The offset is below a limit, so the sum cannot wrap.
            asm.lea(ACCUMULATOR, ACCUMULATOR, excess);
            asm.alu_indexed_field(Alu::Compare, ACCUMULATOR, COUNTER, limit);
            asm.jump_if(X86Cond::Ae, outside);
        }
        asm.alu_indexed_field(Alu::Add, ACCUMULATOR, COUNTER, HOST_BASE);
        if excess != 0 {
            asm.lea(ACCUMULATOR, ACCUMULATOR, -excess);
        }
    }

    /// [`Self::check_segment`] with a recent row instead of the one that the
    /// address selects.
    fn check_recent(&mut self, row: u8, excess: i32, store: bool, outside: Label) {
        let row = State::recent(row);
        let limit = Operand::Field(row + limit_field(store));
        let guest_base = Operand::Field(row + ROW_GUEST_BASE);
        let host_base = Operand::Field(row + ROW_HOST_BASE);
        let asm = &mut self.asm;
        asm.alu(Alu::Subtract, ACCUMULATOR, guest_base, Width::W64);
        asm.alu(Alu::Compare, ACCUMULATOR, limit, Width::W64);
        asm.jump_if(X86Cond::Ae, outside);
        if excess != 0 {
            // The offset is below a limit, so the sum cannot wrap.
            asm.lea(COUNTER, ACCUMULATOR, excess);
            asm.alu(Alu::Compare, COUNTER, limit, Width::W64);
            asm.jump_if(X86Cond::Ae, outside);
        }
        asm.alu(Alu::Add, ACCUMULATOR, host_base, Width::W64);
    }

    /// Check the object of `bytes` bytes at `address` and put its host address
    /// into the location `slot`.
    pub(super) fn locate(&mut self, slot: u8, address: Address, bytes: u32, store: bool) {
        let entry = self.asm.new_label();
        let done = self.asm.new_label();
        self.guest_address(address);
        self.check_extent(bytes, store, address.recent, entry);
        self.asm.store_field(State::location(slot), ACCUMULATOR);
        self.asm.bind(done);
        self.held_location = Some(slot);
        self.cold_locations.push(ColdLocation {
            entry,
            done,
            slot,
            address,
            bytes,
            store,
        });
    }

    /// Emit the out-of-line rest of a shared check.
    pub(super) fn cold_location(&mut self, cold: ColdLocation) {
        self.asm.bind(cold.entry);
        self.guest_address(cold.address);
        self.asm
            .store_field_immediate(State::EXPECTED, cold.bytes as i32);
        self.translate(cold.store, Extent::Object, cold.address.recent);
        let located = self.asm.new_label();
        self.asm.jump_if(X86Cond::B, located);
        self.asm.mov_constant(ACCUMULATOR, 0);
        self.asm.bind(located);
        self.asm
            .store_field(State::location(cold.slot), ACCUMULATOR);
        self.asm.jump(cold.done);
    }

    /// Emit the out-of-line rest of an access.
    pub(super) fn cold_access(&mut self, cold: ColdAccess) {
        self.asm.bind(cold.entry);
        self.guest_address(cold.address);
        let extent = Extent::Access(cold.access.bytes);
        self.translate(cold.transfer.stores(), extent, cold.address.recent);
        if let Some(translated) = cold.translated {
            self.asm.jump_if(X86Cond::B, translated);
            self.call_runtime(cold.transfer, cold.site);
            self.asm.jump(cold.done);
            return;
        }

        let runtime = self.asm.new_label();
        let located = self.asm.new_label();
        self.asm.jump_if(X86Cond::Ae, runtime);
        match cold.transfer {
            Transfer::Load(dst) => self.load_from(dst, ACCUMULATOR, 0, cold.access),
            Transfer::Store(src) => self.store_to(ACCUMULATOR, 0, src, cold.access),
            // Only loads and stores share checks.
            Transfer::Atomic { .. } => {}
        }
        self.asm.jump(located);
        self.asm.bind(runtime);
        self.call_runtime(cold.transfer, cold.site);
        self.asm.bind(located);
        self.asm.mov_constant(ACCUMULATOR, 0);
        self.asm.jump(cold.done);
    }

    /// Complete an access in the runtime; its address is in the accumulator.
    fn call_runtime(&mut self, transfer: Transfer, site: u32) {
        match transfer {
            Transfer::Load(_) => {}
            Transfer::Store(value) => self.store_value(State::SCRATCH, value),
            Transfer::Atomic {
                operand, expected, ..
            } => {
                self.store_value(State::SCRATCH, operand);
                if let Some(expected) = expected {
                    self.store_value(State::EXPECTED, expected);
                }
            }
        }
        self.load_site(site);
        self.asm.call(self.memory_thunk);
        match transfer {
            Transfer::Load(dst) | Transfer::Atomic { dst: Some(dst), .. } => {
                self.commit(dst, ACCUMULATOR);
            }
            _ => {}
        }
    }

    /// Store `value` to a state field, using the counter.
    fn store_value(&mut self, field: i32, value: Value) {
        match self.operand(value, Width::W64, COUNTER) {
            Operand::Immediate(value) => self.asm.store_field_immediate(field, value),
            Operand::Register(register) => self.asm.store_field(field, register),
            Operand::Field(source) => {
                self.asm.load_field(COUNTER, source);
                self.asm.store_field(field, COUNTER);
            }
        }
    }

    /// Bind the end of an access and keep its out-of-line part for later.
    fn defer(&mut self, cold: ColdAccess) {
        self.asm.bind(cold.done);
        self.cold_accesses.push(cold);
    }

    // ------------------------------------------------------------------
    // Loads and stores
    // ------------------------------------------------------------------

    pub(super) fn load(&mut self, dst: Place, address: Address, access: Access, site: u32) {
        let keeps_accumulator = self.target(dst, ACCUMULATOR) != ACCUMULATOR;
        if let Some(offset) = self.window_offset(address, access.bytes) {
            self.load_from(dst, FRAME, offset, access);
            if !keeps_accumulator {
                self.held_location = None;
            }
            return;
        }
        let transfer = Transfer::Load(dst);
        if self.options.memory == EbpfMemoryModel::Opaque {
            self.guest_address(address);
            self.call_runtime(transfer, site);
            return;
        }
        let (offset, cold) = self.check(address, access, transfer, site);
        self.load_from(dst, ACCUMULATOR, offset, access);
        if keeps_accumulator {
            self.held_location = address.located.map(|located| located.slot);
        }
        self.defer(cold);
    }

    /// Load from a host address into register form.
    fn load_from(&mut self, dst: Place, base: PhysReg, offset: i32, access: Access) {
        let target = self.target(dst, ACCUMULATOR);
        // Byte-swapped values extend their sign after the swap.
        let signed = access.signed && !access.swap;
        self.asm.load(target, base, offset, access.bytes, signed);
        if access.swap {
            self.asm.reverse_extended(target, target, access.bytes);
            if access.signed && access.bytes < 8 {
                let from = super::assembler::access_width(access.bytes);
                self.asm
                    .emit()
                    .emit_movsx(target, target, from, OpWidth::W64);
            }
        }
        self.commit(dst, target);
    }

    pub(super) fn store(&mut self, src: Value, address: Address, access: Access, site: u32) {
        if let Some(offset) = self.window_offset(address, access.bytes) {
            self.store_to(FRAME, offset, src, access);
            return;
        }
        let transfer = Transfer::Store(src);
        if self.options.memory == EbpfMemoryModel::Opaque {
            self.guest_address(address);
            self.call_runtime(transfer, site);
            return;
        }
        let (offset, cold) = self.check(address, access, transfer, site);
        self.store_to(ACCUMULATOR, offset, src, access);
        self.held_location = address.located.map(|located| located.slot);
        self.defer(cold);
    }

    /// Store a value in register form to a host address, using the counter.
    fn store_to(&mut self, base: PhysReg, offset: i32, src: Value, access: Access) {
        let bytes = access.bytes;
        if let Value::Constant(constant) = src {
            let shift = 64 - 8 * bytes;
            let stored = if access.swap {
                constant.swap_bytes() >> shift
            } else {
                constant
            };
            let signed = ((stored << shift) as i64) >> shift;
            if let Ok(immediate) = i32::try_from(signed) {
                self.asm.store_immediate(base, offset, immediate, bytes);
            } else {
                self.asm.mov_constant(COUNTER, stored);
                self.asm.store(base, offset, COUNTER, bytes);
            }
            return;
        }
        let mut value = self.register(src, Width::W64, COUNTER);
        if access.swap {
            self.asm.reverse_bytes(COUNTER, value, bytes);
            value = COUNTER;
        }
        self.asm.store(base, offset, value, bytes);
    }

    // ------------------------------------------------------------------
    // Atomics
    // ------------------------------------------------------------------

    /// Check a read-modify-write and leave its host address in the
    /// accumulator. The runtime decides what an unaligned address means.
    fn check_atomic(
        &mut self,
        address: Address,
        access: Access,
        transfer: Transfer,
        site: u32,
    ) -> Option<ColdAccess> {
        if self.options.memory == EbpfMemoryModel::Opaque {
            self.guest_address(address);
            self.call_runtime(transfer, site);
            return None;
        }
        // Atomics share no check, so the address is that of the access.
        let (_, cold) = self.check(address, access, transfer, site);
        let low_bits = i64::from(access.bytes) - 1;
        self.asm
            .emit()
            .emit_test_ri(ACCUMULATOR, low_bits, OpWidth::W8);
        let entry = self.asm.new_label();
        self.asm.jump_if(X86Cond::Ne, entry);
        self.unaligned_atomics.push(UnalignedAtomic {
            entry,
            done: cold.done,
            address,
            transfer,
            site,
        });
        Some(cold)
    }

    pub(super) fn atomic_update(
        &mut self,
        op: Atomic,
        dst: Option<Place>,
        src: Value,
        address: Address,
        access: Access,
        site: u32,
    ) {
        let transfer = Transfer::Atomic {
            operand: src,
            expected: None,
            dst,
        };
        let Some(cold) = self.check_atomic(address, access, transfer, site) else {
            return;
        };
        let width = if access.bytes == 4 {
            Width::W32
        } else {
            Width::W64
        };
        match (op.alu(), dst) {
            (Some(alu), None) if !access.swap => self.locked_operation(alu, src, width),
            (Some(Alu::Add) | None, _) if !access.swap => {
                self.locked_exchange(op, dst, src, width);
            }
            _ => self.compare_loop(op, dst, src, access, width),
        }
        self.defer(cold);
    }

    /// `[ACCUMULATOR] = [ACCUMULATOR] op src`.
    fn locked_operation(&mut self, op: Alu, src: Value, width: Width) {
        let operand = self.register(src, width, COUNTER);
        let mut emitter = self.asm.emit();
        emitter.emit_lock_prefix();
        emitter.emit_alu_mem_disp(
            op.opcode(),
            operand,
            ACCUMULATOR,
            0,
            DispSize::Auto,
            op_width(width),
            X86AluEncoding::RmReg,
        );
    }

    /// Addition or exchange that returns the previous value.
    fn locked_exchange(&mut self, op: Atomic, dst: Option<Place>, src: Value, width: Width) {
        self.load_value(COUNTER, src, width);
        let host_width = op_width(width);
        let mut emitter = self.asm.emit();
        if op == Atomic::Exchange {
            emitter.emit_xchg_mr_disp(ACCUMULATOR, 0, DispSize::Auto, COUNTER, host_width);
        } else {
            emitter.emit_lock_prefix();
            emitter.emit_xadd_mr_disp(ACCUMULATOR, 0, DispSize::Auto, COUNTER, host_width);
        }
        if let Some(dst) = dst {
            self.commit(dst, COUNTER);
        }
    }

    /// Any update as a compare-and-exchange loop. The comparand has to be in
    /// the accumulator, so the address moves to the counter and the new value
    /// to the register of `r0`, whose value waits in the state.
    fn compare_loop(
        &mut self,
        op: Atomic,
        dst: Option<Place>,
        src: Value,
        access: Access,
        width: Width,
    ) {
        let host_width = op_width(width);
        self.asm.mov(COUNTER, ACCUMULATOR, Width::W64);
        self.asm.store_field(State::SCRATCH, UPPER);
        let operand = match src {
            Value::Constant(_) => {
                self.load_value(UPPER, src, width);
                self.asm.store_field(State::EXPECTED, UPPER);
                Operand::Field(State::EXPECTED)
            }
            _ => match self.operand(src, width, UPPER) {
                Operand::Register(UPPER) => Operand::Field(State::SCRATCH),
                operand => operand,
            },
        };
        self.asm.load(ACCUMULATOR, COUNTER, 0, access.bytes, false);
        let retry = self.asm.new_label();
        self.asm.bind(retry);
        if let Some(alu) = op.alu() {
            if access.swap {
                self.asm.reverse_bytes(UPPER, ACCUMULATOR, access.bytes);
            } else {
                self.asm.mov(UPPER, ACCUMULATOR, width);
            }
            self.asm.alu(alu, UPPER, operand, width);
        } else {
            self.asm.mov_operand(UPPER, operand, width);
        }
        if access.swap {
            self.asm.reverse_bytes(UPPER, UPPER, access.bytes);
        }
        self.locked_compare(UPPER, host_width);
        self.asm.jump_if(X86Cond::Ne, retry);
        self.asm.load_field(UPPER, State::SCRATCH);
        self.finish_previous(dst, access);
    }

    /// `lock cmpxchg [COUNTER], new`.
    fn locked_compare(&mut self, new: PhysReg, width: OpWidth) {
        let mut emitter = self.asm.emit();
        emitter.emit_lock_prefix();
        emitter.emit_cmpxchg_mr_disp(COUNTER, 0, DispSize::Auto, new, width);
    }

    /// Put the previous value in the accumulator into its place.
    fn finish_previous(&mut self, dst: Option<Place>, access: Access) {
        let Some(dst) = dst else {
            return;
        };
        if access.swap {
            self.asm
                .reverse_bytes(ACCUMULATOR, ACCUMULATOR, access.bytes);
        }
        self.commit(dst, ACCUMULATOR);
    }

    pub(super) fn compare_exchange(
        &mut self,
        dst: Place,
        expected: Value,
        new: Value,
        address: Address,
        access: Access,
        site: u32,
    ) {
        let bytes = access.bytes;
        let transfer = Transfer::Atomic {
            operand: new,
            expected: Some(expected),
            dst: Some(dst),
        };
        let Some(cold) = self.check_atomic(address, access, transfer, site) else {
            return;
        };
        let width = if bytes == 4 { Width::W32 } else { Width::W64 };
        self.asm.mov(COUNTER, ACCUMULATOR, Width::W64);
        self.load_value(ACCUMULATOR, expected, width);
        if access.swap {
            self.asm.reverse_bytes(ACCUMULATOR, ACCUMULATOR, bytes);
        }
        let direct = match new {
            Value::Constant(_) => None,
            _ => match self.operand(new, width, UPPER) {
                Operand::Register(register) if !access.swap => Some(register),
                _ => None,
            },
        };
        if let Some(new) = direct {
            self.locked_compare(new, op_width(width));
        } else {
            self.asm.store_field(State::SCRATCH, UPPER);
            self.load_value(UPPER, new, width);
            if access.swap {
                self.asm.reverse_bytes(UPPER, UPPER, bytes);
            }
            self.locked_compare(UPPER, op_width(width));
            self.asm.load_field(UPPER, State::SCRATCH);
        }
        self.finish_previous(Some(dst), access);
        self.defer(cold);
    }

    /// Out-of-line part of an atomic at an unaligned host address.
    pub(super) fn unaligned_atomic(&mut self, atomic: UnalignedAtomic) {
        self.asm.bind(atomic.entry);
        self.guest_address(atomic.address);
        self.call_runtime(atomic.transfer, atomic.site);
        self.asm.jump(atomic.done);
    }

    // ------------------------------------------------------------------
    // Translation out of line
    // ------------------------------------------------------------------

    /// Translate the guest address in the accumulator in a thunk for the
    /// direction and extent; [`State::EXPECTED`] holds the length of an object.
    /// The result is the carry flag with the host address, or no carry flag
    /// with the guest address when no region holds the whole extent. The region
    /// that the address is in replaces the `recent` row. This uses the counter
    /// and [`State::SCRATCH`].
    fn translate(&mut self, store: bool, extent: Extent, recent: Option<u8>) {
        if let Some(row) = recent {
            self.asm
                .store_field_immediate(State::RECENT_ROW, State::recent(row));
        }
        let translation = Translation {
            store,
            extent,
            keeps_row: recent.is_some(),
        };
        let thunk = match self.translations[translation.index()] {
            Some(thunk) => thunk,
            None => self.asm.new_label(),
        };
        self.translations[translation.index()] = Some(thunk);
        self.asm.call(thunk);
    }

    /// Emit the translation thunks that the program uses.
    pub(super) fn emit_translations(&mut self) {
        for translation in Translation::all() {
            let Some(thunk) = self.translations[translation.index()] else {
                continue;
            };
            self.asm.bind(thunk);
            self.asm.store_field(State::SCRATCH, ACCUMULATOR);
            if let EbpfMemoryModel::Segmented {
                stack_gap: Some(frame_bits),
            } = self.options.memory
            {
                self.translate_gapped_address(translation, frame_bits);
            }
            self.search_regions(translation);
        }
    }

    /// Return the host address in the accumulator.
    fn return_translated(&mut self) {
        self.asm.emit().emit_stc();
        self.asm.emit().emit_ret();
    }

    /// Save the registers that [`Self::keep_row`] uses.
    fn save_for_row(&mut self) {
        self.asm.emit().emit_push(KEPT_LIMIT);
        self.asm.emit().emit_push(KEPT_ROW);
    }

    /// Write the recent row that [`State::RECENT_ROW`] names and restore the
    /// registers. The host address of [`State::SCRATCH`] is in the accumulator
    /// and that of its region in the counter.
    fn keep_row(&mut self, writable: bool) {
        let asm = &mut self.asm;
        asm.load_field(KEPT_ROW, State::RECENT_ROW);
        asm.alu(Alu::Add, KEPT_ROW, Operand::Register(STATE), Width::W64);
        let field = |field: i32| field - STATE_BIAS;
        asm.store(KEPT_ROW, field(ROW_LOAD_LIMIT), KEPT_LIMIT, 8);
        if writable {
            asm.store(KEPT_ROW, field(ROW_STORE_LIMIT), KEPT_LIMIT, 8);
        } else {
            asm.store_immediate(KEPT_ROW, field(ROW_STORE_LIMIT), 0, 8);
        }
        asm.store(KEPT_ROW, field(ROW_HOST_BASE), COUNTER, 8);
        // Guest address minus the offset in the region.
        asm.alu(
            Alu::Subtract,
            COUNTER,
            Operand::Register(ACCUMULATOR),
            Width::W64,
        );
        asm.alu(
            Alu::Add,
            COUNTER,
            Operand::Field(State::SCRATCH),
            Width::W64,
        );
        asm.store(KEPT_ROW, field(ROW_GUEST_BASE), COUNTER, 8);
        asm.emit().emit_pop(KEPT_ROW);
        asm.emit().emit_pop(KEPT_LIMIT);
    }

    /// Subtract `operand` from the limit, with zero as the smallest result.
    fn reduce_limit(&mut self, operand: Operand) {
        let positive = self.asm.new_label();
        self.asm.alu(Alu::Subtract, KEPT_LIMIT, operand, Width::W64);
        self.asm.jump_if(X86Cond::Ae, positive);
        self.asm.mov_constant(KEPT_LIMIT, 0);
        self.asm.bind(positive);
    }

    /// Look for a region that holds the whole extent and return. The counter
    /// is the offset of the row behind the current one.
    fn search_regions(&mut self, translation: Translation) {
        let Translation {
            store,
            extent,
            keeps_row,
        } = translation;
        const STEP: i32 = REGION_ROW_BYTES as i32;
        const GUEST_BASE: i32 = core::mem::offset_of!(EbpfRegionRow, guest_base) as i32;
        const LENGTH: i32 = core::mem::offset_of!(EbpfRegionRow, len) as i32;
        const HOST_BASE: i32 = core::mem::offset_of!(EbpfRegionRow, host_base) as i32;
        let table = if store {
            State::STORE_REGIONS
        } else {
            State::LOAD_REGIONS
        };
        let row = table + 8;
        let asm = &mut self.asm;
        let next = asm.new_label();
        let test = asm.new_label();
        asm.mov_constant(COUNTER, 0);
        asm.jump(test);

        asm.bind(next);
        asm.load_field(ACCUMULATOR, State::SCRATCH);
        asm.alu_indexed_field(Alu::Subtract, ACCUMULATOR, COUNTER, row + GUEST_BASE);
        asm.alu(Alu::Add, COUNTER, Operand::Immediate(STEP), Width::W64);
        asm.alu_indexed_field(Alu::Compare, ACCUMULATOR, COUNTER, row + LENGTH - STEP);
        asm.jump_if(X86Cond::Ae, test);
        // The offset is below a length, so the end cannot wrap.
        match extent {
            Extent::Access(1) => {}
            Extent::Access(bytes) => {
                let last = bytes as i32 - 1;
                asm.lea(ACCUMULATOR, ACCUMULATOR, last);
                asm.alu_indexed_field(Alu::Compare, ACCUMULATOR, COUNTER, row + LENGTH - STEP);
                asm.jump_if(X86Cond::Ae, test);
                asm.lea(ACCUMULATOR, ACCUMULATOR, -last);
            }
            Extent::Object => {
                let bytes = Operand::Field(State::EXPECTED);
                asm.alu(Alu::Add, ACCUMULATOR, bytes, Width::W64);
                asm.alu_indexed_field(Alu::Compare, ACCUMULATOR, COUNTER, row + LENGTH - STEP);
                asm.jump_if(X86Cond::A, test);
                asm.alu(Alu::Subtract, ACCUMULATOR, bytes, Width::W64);
            }
        }
        asm.alu_indexed_field(Alu::Add, ACCUMULATOR, COUNTER, row + HOST_BASE - STEP);
        if keeps_row {
            self.save_for_row();
            let asm = &mut self.asm;
            let found = row - STEP - STATE_BIAS;
            asm.alu(Alu::Add, COUNTER, Operand::Register(STATE), Width::W64);
            asm.load(KEPT_LIMIT, COUNTER, found + LENGTH, 8, false);
            asm.load(COUNTER, COUNTER, found + HOST_BASE, 8, false);
            self.reduce_limit(Operand::Immediate(WIDEST_ACCESS as i32 - 1));
            // Every region of the store table can also be loaded from.
            self.keep_row(store);
        }
        self.return_translated();

        let asm = &mut self.asm;
        asm.bind(test);
        asm.alu(Alu::Compare, COUNTER, Operand::Field(table), Width::W64);
        asm.jump_if(X86Cond::B, next);
        asm.load_field(ACCUMULATOR, State::SCRATCH);
        asm.emit().emit_clc();
        asm.emit().emit_ret();
    }

    /// Return the host address of a stack address, which is also in
    /// [`State::SCRATCH`], in the contiguous backing. SBPF V0 maps every other
    /// frame: the address bit above the frame offset must be clear, and
    /// dropping it yields the backing offset. An access may run over the end of
    /// its frame in the backing; the fields of an object have to be in one
    /// frame, because each is translated on its own. Continues behind this
    /// code when the extent is outside the stack.
    fn translate_gapped_address(&mut self, translation: Translation, frame_bits: u32) {
        let Translation {
            extent, keeps_row, ..
        } = translation;
        let outside = self.asm.new_label();
        self.asm.mov(COUNTER, ACCUMULATOR, Width::W64);
        self.asm.alu(
            Alu::Subtract,
            COUNTER,
            Operand::Field(State::STACK_BASE),
            Width::W64,
        );
        self.asm.emit().emit_bit_test_ri(
            BitTestRegOp::Test,
            COUNTER,
            frame_bits as u8,
            OpWidth::W64,
        );
        self.asm.jump_if(X86Cond::B, outside);
        // offset - (offset >> (frame_bits + 1) << frame_bits)
        self.asm.mov(ACCUMULATOR, COUNTER, Width::W64);
        self.asm
            .emit()
            .emit_shr_ri(ACCUMULATOR, frame_bits as u8 + 1, OpWidth::W64);
        self.asm
            .emit()
            .emit_shl_ri(ACCUMULATOR, frame_bits as u8, OpWidth::W64);
        self.asm.alu(
            Alu::Subtract,
            COUNTER,
            Operand::Register(ACCUMULATOR),
            Width::W64,
        );
        self.asm.load_field(ACCUMULATOR, State::STACK_LIMIT);
        self.asm
            .emit()
            .emit_test_rr(ACCUMULATOR, ACCUMULATOR, OpWidth::W64);
        self.asm.jump_if(X86Cond::E, outside);
        // The limit is for starts of the widest access.
        match extent {
            Extent::Access(bytes) => {
                self.add_constant(ACCUMULATOR, WIDEST_ACCESS - u64::from(bytes));
                let limit = Operand::Register(ACCUMULATOR);
                self.asm.alu(Alu::Compare, COUNTER, limit, Width::W64);
                self.asm.jump_if(X86Cond::Ae, outside);
            }
            Extent::Object => {
                let bytes = Operand::Field(State::EXPECTED);
                self.add_constant(ACCUMULATOR, WIDEST_ACCESS - 1);
                let asm = &mut self.asm;
                asm.alu(
                    Alu::Subtract,
                    ACCUMULATOR,
                    Operand::Register(COUNTER),
                    Width::W64,
                );
                asm.jump_if(X86Cond::B, outside);
                asm.alu(Alu::Compare, ACCUMULATOR, bytes, Width::W64);
                asm.jump_if(X86Cond::B, outside);
                // The last byte is in the frame of the first one. The frame
                // size itself need not fit an immediate.
                let offset_mask = (1u32 << frame_bits) - 1;
                asm.mov(ACCUMULATOR, COUNTER, Width::W64);
                asm.alu(
                    Alu::And,
                    ACCUMULATOR,
                    Operand::Immediate(offset_mask as i32),
                    Width::W32,
                );
                asm.alu(Alu::Add, ACCUMULATOR, bytes, Width::W64);
                asm.lea(ACCUMULATOR, ACCUMULATOR, -1);
                asm.emit()
                    .emit_shr_ri(ACCUMULATOR, frame_bits as u8, OpWidth::W64);
                asm.jump_if(X86Cond::Ne, outside);
            }
        }
        self.asm.load_field(ACCUMULATOR, State::STACK_HOST);
        self.asm.alu(
            Alu::Add,
            ACCUMULATOR,
            Operand::Register(COUNTER),
            Width::W64,
        );
        if keeps_row {
            self.keep_frame(frame_bits);
        }
        self.return_translated();
        self.asm.bind(outside);
    }

    /// Keep the frame of a gapped stack as a recent row. The offset in the
    /// backing is in the counter, and its host address in the accumulator.
    fn keep_frame(&mut self, frame_bits: u32) {
        self.save_for_row();
        // Start of the frame in the backing.
        let frame_mask = Operand::Immediate((u32::MAX << frame_bits) as i32);
        self.asm.alu(Alu::And, COUNTER, frame_mask, Width::W64);
        // The backing can end within the frame.
        self.asm.load_field(KEPT_LIMIT, State::STACK_LIMIT);
        self.reduce_limit(Operand::Register(COUNTER));
        let limit = (1u64 << frame_bits) - (WIDEST_ACCESS - 1);
        let whole = Operand::Immediate(limit as i32);
        let is_shorter = self.asm.new_label();
        self.asm.alu(Alu::Compare, KEPT_LIMIT, whole, Width::W64);
        self.asm.jump_if(X86Cond::Be, is_shorter);
        self.asm.mov_constant(KEPT_LIMIT, limit);
        self.asm.bind(is_shorter);
        let host = Operand::Field(State::STACK_HOST);
        self.asm.alu(Alu::Add, COUNTER, host, Width::W64);
        self.keep_row(true);
    }
}
