//! Guest memory accesses.
//!
//! The inline path checks the start address against a limit that holds for the
//! widest access. Accesses that miss it continue out of line: a stack address
//! may need its SBPF V0 frame gap removed, the table of all regions decides
//! the rest exactly, and what it does not hold goes to the runtime.
//!
//! Accesses to one object share a check of the whole object, which leaves its
//! host address in one of the [`LOCATIONS`], or zero. With zero every access
//! goes out of line, where it is checked on its own.

use super::encoding::{AtomicMemory, Condition, Logic, ZERO, is_direct_offset};
use super::*;
use crate::abi::ebpf::{
    EbpfRegionRow, EbpfSegmentRow, REGION_ROW_BYTES, SEGMENT_ROW_BYTES, WIDEST_ACCESS,
};
use crate::lower::cross::ebpf::plan::{Access, Address, Atomic, Located, Place, Value};

const ROW_LOAD_LIMIT: i32 = core::mem::offset_of!(EbpfSegmentRow, load_limit) as i32;
const ROW_GUEST_BASE: i32 = core::mem::offset_of!(EbpfSegmentRow, guest_base) as i32;
const ROW_STORE_LIMIT: i32 = core::mem::offset_of!(EbpfSegmentRow, store_limit) as i32;
const ROW_HOST_BASE: i32 = core::mem::offset_of!(EbpfSegmentRow, host_base) as i32;

const _: () = {
    // The base and either limit are a pair, and so are the last two fields.
    assert!(ROW_GUEST_BASE == ROW_LOAD_LIMIT + 8);
    assert!(ROW_STORE_LIMIT == ROW_GUEST_BASE + 8);
    assert!(ROW_HOST_BASE == ROW_STORE_LIMIT + 8);
    assert!(SEGMENT_ROW_BYTES == 1 << ROW_SHIFT);
    // The search fetches the base and the length of a region as a pair.
    assert!(core::mem::offset_of!(EbpfRegionRow, guest_base) == 0);
    assert!(core::mem::offset_of!(EbpfRegionRow, len) == 8);
};

/// Log2 of the size of a segment row.
const ROW_SHIFT: u32 = 5;

/// What the out-of-line path passes to the runtime and does with its result.
#[derive(Clone, Copy)]
enum Transfer {
    Load(Place),
    /// Registers holding the value in guest form and as memory holds it.
    Store {
        value: u8,
        stored: u8,
    },
    /// Operand and comparand; the previous value goes to `TEMP0`.
    Atomic {
        operand: u8,
        expected: Option<u8>,
        /// Inline code with the host address in `SITE`.
        located: Label,
    },
}

/// The rest of an access whose inline check failed.
pub(super) struct ColdAccess {
    entry: Label,
    /// Inline code at which a segment offset is in `EXPECTED` and the host
    /// base in `OPERAND`, when the inline access uses these.
    translated: Option<Label>,
    /// Inline code after the access.
    done: Label,
    address: GuestAddress,
    /// Recent row of the check.
    recent: Option<u8>,
    access: Access,
    transfer: Transfer,
    site: u32,
}

/// The rest of a shared check that failed inline.
pub(super) struct ColdLocation {
    entry: Label,
    /// Inline code after the check.
    done: Label,
    /// Register holding the guest address.
    address: u8,
    /// Recent row of the check.
    recent: Option<u8>,
    /// Register for the host address.
    location: u8,
    bytes: u32,
    store: bool,
}

/// The rest of an atomic whose host address is not naturally aligned.
pub(super) struct UnalignedAtomic {
    entry: Label,
    done: Label,
    address: GuestAddress,
    transfer: Transfer,
    site: u32,
}

/// Guest address as the out-of-line code finds it.
#[derive(Clone, Copy)]
enum GuestAddress {
    /// In this register.
    Held(u8),
    /// Not computed by the inline code.
    Pending(Address),
}

/// Host operand of a checked access.
#[derive(Clone, Copy)]
enum HostAddress {
    /// Sum of two registers.
    Indexed { base: u8, index: u8 },
    /// Register plus a displacement that the access can encode.
    Displaced { base: u8, offset: i32 },
}

/// Where the segment check and the translation thunks leave a host address.
const TRANSLATED: HostAddress = HostAddress::Indexed {
    base: OPERAND,
    index: EXPECTED,
};

impl Transfer {
    /// Whether the access needs a writable region.
    fn stores(self) -> bool {
        !matches!(self, Self::Load(_))
    }
}

impl Lowerer<'_> {
    /// Host address of an access inside the current frame.
    fn window_address(&mut self, address: Address, bytes: u32) -> Option<HostAddress> {
        let offset = address.window_offset(self.options.window, bytes)?;
        Some(self.displaced(WINDOW, offset, bytes))
    }

    /// The host address `base + offset`. An offset without an encoding is
    /// added in `ADDRESS`.
    fn displaced(&mut self, base: u8, offset: i32, bytes: u32) -> HostAddress {
        if is_direct_offset(offset, bytes) {
            return HostAddress::Displaced { base, offset };
        }
        self.add_constant(ADDRESS, base, offset as u64);
        HostAddress::Displaced {
            base: ADDRESS,
            offset: 0,
        }
    }

    /// Put a host address into `SITE`.
    fn host_pointer(&mut self, host: HostAddress) {
        match host {
            HostAddress::Indexed { base, index } => self.asm.add(SITE, base, index, Width::W64),
            HostAddress::Displaced { base, offset } => self.add_constant(SITE, base, offset as u64),
        }
    }

    /// Put the guest address into `ADDRESS` for a thunk.
    fn pass_address(&mut self, address: GuestAddress) {
        let register = match address {
            GuestAddress::Held(register) => register,
            GuestAddress::Pending(address) => self.guest_address(address),
        };
        if register != ADDRESS {
            self.asm.mov(ADDRESS, register, Width::W64);
        }
    }

    /// Register holding the guest address of the access.
    fn guest_address(&mut self, address: Address) -> u8 {
        let base = self.operand(address.base, ADDRESS);
        if address.offset == 0 {
            return base;
        }
        self.add_constant(ADDRESS, base, address.offset as u64);
        ADDRESS
    }

    /// Check an access and return its host address. The caller binds the
    /// labels of the returned record around the access.
    fn check(
        &mut self,
        address: Address,
        access: Access,
        transfer: Transfer,
        site: u32,
    ) -> (HostAddress, ColdAccess) {
        let entry = self.asm.new_label();
        let done = self.asm.new_label();
        self.mark_cold();
        let mut cold = ColdAccess {
            entry,
            translated: None,
            done,
            address: GuestAddress::Pending(address),
            recent: address.recent,
            access,
            transfer,
            site,
        };
        if let Some(Located { slot, offset }) = address.located {
            let location = LOCATIONS[usize::from(slot)];
            self.asm.cbz(location, entry, Width::W64);
            return (self.displaced(location, offset, access.bytes), cold);
        }
        let recent = address.recent;
        let address = self.guest_address(address);
        cold.address = GuestAddress::Held(address);
        if let EbpfMemoryModel::Segmented { .. } = self.options.memory {
            self.find_row(address, recent, transfer.stores());
            self.asm.cmp(EXPECTED, OPERAND, Width::W64);
            self.asm.b_cond(Condition::HigherOrSame, entry);
            self.load_host_base(recent);
            let translated = self.asm.new_label();
            self.asm.bind(translated);
            cold.translated = Some(translated);
            return (TRANSLATED, cold);
        }
        let store = transfer.stores();
        let from_zero = !store && self.options.memory == EbpfMemoryModel::Flat { from_zero: true };
        let (base, limit) = if store {
            (STORE_BASE, STORE_LIMIT)
        } else {
            (LOAD_BASE, LOAD_LIMIT)
        };
        let mut offset = address;
        if !from_zero {
            self.asm.sub(SITE, address, base, Width::W64);
            offset = SITE;
        }
        self.asm.cmp(offset, limit, Width::W64);
        self.asm.b_cond(Condition::HigherOrSame, entry);
        let host = HostAddress::Indexed {
            base: address,
            index: HOST_BIAS,
        };
        (host, cold)
    }

    /// Offset of a recent row from the segment table, which `LOAD_BASE` holds.
    fn recent_offset(row: u8) -> i32 {
        State::recent(row) - State::SEGMENTS
    }

    /// Put the offset of the guest address in `address` in the region of a row
    /// into `EXPECTED` and the limit into `OPERAND`. Without a recent row, the
    /// address selects the segment, whose row goes to `SITE`.
    fn find_row(&mut self, address: u8, recent: Option<u8>, store: bool) {
        let asm = &mut self.asm;
        let (row, offset) = match recent {
            Some(row) => (LOAD_BASE, Self::recent_offset(row)),
            None => {
                asm.extract(SITE, address, 32, 3, Width::W64);
                asm.add_shifted(SITE, LOAD_BASE, SITE, ROW_SHIFT);
                (SITE, 0)
            }
        };
        if store {
            asm.load_pair(EXPECTED, OPERAND, row, offset + ROW_GUEST_BASE);
        } else {
            asm.load_pair(OPERAND, EXPECTED, row, offset + ROW_LOAD_LIMIT);
        }
        asm.sub(EXPECTED, address, EXPECTED, Width::W64);
    }

    /// Put the host address of the region that [`Self::find_row`] found into
    /// `OPERAND`.
    fn load_host_base(&mut self, recent: Option<u8>) {
        match recent {
            // A single load does not reach all rows.
            Some(row) => {
                let offset = Self::recent_offset(row) + ROW_STORE_LIMIT;
                self.asm.load_pair(ZERO, OPERAND, LOAD_BASE, offset);
            }
            None => self.asm.load_field(OPERAND, SITE, ROW_HOST_BASE),
        }
    }

    /// Check the object of `bytes` bytes at `address` and put its host address
    /// into the location register `slot`.
    pub(super) fn locate(&mut self, slot: u8, address: Address, bytes: u32, store: bool) {
        /// Condition flags of `HS`.
        const CARRY: u32 = 0b0010;
        let location = LOCATIONS[usize::from(slot)];
        let recent = address.recent;
        let address = self.guest_address(address);
        self.find_row(address, recent, store);
        // The limit is for starts of the widest access.
        let excess = bytes.saturating_sub(WIDEST_ACCESS as u32);
        if excess == 0 {
            self.asm.cmp(EXPECTED, OPERAND, Width::W64);
        } else {
            self.asm
                .subs_immediate(OPERAND, OPERAND, excess, Width::W64);
            self.asm.compare_if(
                EXPECTED,
                OPERAND,
                CARRY,
                Condition::HigherOrSame,
                Width::W64,
            );
        }
        let entry = self.asm.new_label();
        let done = self.asm.new_label();
        self.mark_cold();
        self.asm.b_cond(Condition::HigherOrSame, entry);
        self.load_host_base(recent);
        self.asm.add(location, OPERAND, EXPECTED, Width::W64);
        self.asm.bind(done);
        self.cold_locations.push(ColdLocation {
            entry,
            done,
            address,
            recent,
            location,
            bytes,
            store,
        });
    }

    /// Emit the out-of-line rest of a shared check.
    pub(super) fn cold_location(&mut self, cold: ColdLocation) {
        self.asm.bind(cold.entry);
        self.pass_address(GuestAddress::Held(cold.address));
        self.asm.mov_constant(TEMP1, u64::from(cold.bytes));
        self.translate(cold.store, Extent::Object, cold.recent);
        self.asm.add(cold.location, OPERAND, EXPECTED, Width::W64);
        self.asm.select(
            cold.location,
            cold.location,
            ZERO,
            Condition::Lower,
            Width::W64,
        );
        self.asm.b(cold.done);
    }

    /// Emit the out-of-line rest of an access.
    pub(super) fn cold_access(&mut self, cold: ColdAccess) {
        self.asm.bind(cold.entry);
        self.pass_address(cold.address);
        let extent = Extent::Access(cold.access.bytes);
        self.translate(cold.transfer.stores(), extent, cold.recent);
        if let Some(translated) = cold.translated {
            self.asm.b_cond(Condition::Lower, translated);
        } else {
            let runtime = self.asm.new_label();
            self.asm.b_cond(Condition::HigherOrSame, runtime);
            self.translated_access(&cold);
            self.asm.bind(runtime);
        }
        self.call_runtime(cold.transfer, cold.site);
        self.asm.b(cold.done);
    }

    /// Perform an access at [`TRANSLATED`] and return to the inline code.
    fn translated_access(&mut self, cold: &ColdAccess) {
        match cold.transfer {
            Transfer::Load(dst) => {
                self.load_from(dst, TRANSLATED, cold.access);
                self.asm.b(cold.done);
            }
            Transfer::Store { stored, .. } => {
                self.store_to(stored, TRANSLATED, cold.access.bytes);
                self.asm.b(cold.done);
            }
            Transfer::Atomic { located, .. } => {
                self.host_pointer(TRANSLATED);
                self.asm.b(located);
            }
        }
    }

    /// Complete an access in the runtime; its address is in `ADDRESS`.
    fn call_runtime(&mut self, transfer: Transfer, site: u32) {
        match transfer {
            Transfer::Load(_) => {}
            Transfer::Store { value, .. } => self.asm.mov(OPERAND, value, Width::W64),
            Transfer::Atomic {
                operand, expected, ..
            } => {
                self.asm.mov(OPERAND, operand, Width::W64);
                if let Some(expected) = expected {
                    self.asm.mov(EXPECTED, expected, Width::W64);
                }
            }
        }
        self.load_site(site);
        self.call_thunk(self.memory_thunk);
        match transfer {
            Transfer::Load(dst) => self.commit(dst, ADDRESS),
            Transfer::Store { .. } => {}
            Transfer::Atomic { .. } => self.asm.mov(TEMP0, ADDRESS, Width::W64),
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
        if let Some(host) = self.window_address(address, access.bytes) {
            self.load_from(dst, host, access);
            return;
        }
        let transfer = Transfer::Load(dst);
        if self.options.memory == EbpfMemoryModel::Opaque {
            self.opaque_access(address, transfer, site);
            return;
        }
        let (host, cold) = self.check(address, access, transfer, site);
        self.load_from(dst, host, access);
        self.defer(cold);
    }

    /// Load from a host address into register form.
    fn load_from(&mut self, dst: Place, host: HostAddress, access: Access) {
        let target = Self::target(dst, TEMP0);
        // Byte-swapped values extend their sign after the swap.
        let signed = access.signed && !access.swap;
        let bytes = access.bytes;
        match host {
            HostAddress::Indexed { base, index } => {
                self.asm.load_indexed(target, base, index, bytes, signed);
            }
            HostAddress::Displaced { base, offset } => {
                self.asm.load(target, base, offset, bytes, signed);
            }
        }
        if access.swap {
            self.reverse_low_bytes(target, target, bytes);
            if access.signed && bytes < 8 {
                self.asm.sign_extend(target, target, bytes * 8, Width::W64);
            }
        }
        self.commit(dst, target);
    }

    /// Store a register as memory holds the value.
    fn store_to(&mut self, stored: u8, host: HostAddress, bytes: u32) {
        match host {
            HostAddress::Indexed { base, index } => {
                self.asm.store_indexed(stored, base, index, bytes);
            }
            HostAddress::Displaced { base, offset } => {
                self.asm.store(stored, base, offset, bytes);
            }
        }
    }

    pub(super) fn store(&mut self, src: Value, address: Address, access: Access, site: u32) {
        let bytes = access.bytes;
        let value = match src {
            Value::Constant(0) => ZERO,
            _ => self.operand(src, TEMP2),
        };
        let stored = if access.swap {
            self.reverse_low_bytes(TEMP1, value, bytes);
            TEMP1
        } else {
            value
        };
        if let Some(host) = self.window_address(address, bytes) {
            self.store_to(stored, host, bytes);
            return;
        }
        let transfer = Transfer::Store { value, stored };
        if self.options.memory == EbpfMemoryModel::Opaque {
            self.opaque_access(address, transfer, site);
            return;
        }
        let (host, cold) = self.check(address, access, transfer, site);
        self.store_to(stored, host, bytes);
        self.defer(cold);
    }

    fn opaque_access(&mut self, address: Address, transfer: Transfer, site: u32) {
        self.pass_address(GuestAddress::Pending(address));
        self.call_runtime(transfer, site);
    }

    // ------------------------------------------------------------------
    // Atomics
    // ------------------------------------------------------------------

    /// Check a read-modify-write and leave its host address in `ADDRESS`.
    /// Host atomics need natural alignment; the runtime decides what an
    /// unaligned guest address means.
    fn check_atomic(
        &mut self,
        address: Address,
        access: Access,
        operand: u8,
        expected: Option<u8>,
        site: u32,
    ) -> Option<ColdAccess> {
        let located = self.asm.new_label();
        let transfer = Transfer::Atomic {
            operand,
            expected,
            located,
        };
        if self.options.memory == EbpfMemoryModel::Opaque {
            self.opaque_access(address, transfer, site);
            return None;
        }
        let (host, cold) = self.check(address, access, transfer, site);
        self.host_pointer(host);
        self.asm.bind(located);
        let low_bits = u64::from(access.bytes) - 1;
        self.asm.test_bits(SITE, low_bits);
        let entry = self.asm.new_label();
        self.asm.b_cond(Condition::NotEqual, entry);
        self.unaligned_atomics.push(UnalignedAtomic {
            entry,
            done: cold.done,
            address: cold.address,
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
        let operand = self.operand(src, TEMP2);
        if let Some(cold) = self.check_atomic(address, access, operand, None, site) {
            if self.options.large_system_extensions && !access.swap {
                self.single_update(op, operand, access.bytes);
            } else {
                self.exclusive_update(op, operand, access);
            }
            self.defer(cold);
        }
        if let Some(dst) = dst {
            self.commit(dst, TEMP0);
        }
    }

    /// One LSE instruction on `[SITE]`; the previous value goes to `TEMP0`.
    fn single_update(&mut self, op: Atomic, operand: u8, bytes: u32) {
        let (op, operand) = match op {
            Atomic::Add => (AtomicMemory::Add, operand),
            Atomic::Or => (AtomicMemory::Set, operand),
            Atomic::Xor => (AtomicMemory::Xor, operand),
            Atomic::Exchange => (AtomicMemory::Swap, operand),
            Atomic::And => {
                // LDCLR clears the bits that its operand has set.
                self.asm.not(TEMP1, operand);
                (AtomicMemory::Clear, TEMP1)
            }
        };
        self.asm.atomic(op, operand, TEMP0, SITE, bytes);
    }

    /// Exclusive loop on `[SITE]`; the previous value goes to `TEMP0`.
    fn exclusive_update(&mut self, op: Atomic, operand: u8, access: Access) {
        let bytes = access.bytes;
        let retry = self.asm.new_label();
        self.asm.bind(retry);
        self.asm.load_exclusive(TEMP0, SITE, bytes);
        if access.swap {
            self.reverse_bytes(TEMP0, TEMP0, bytes);
        }
        let width = Width::W64;
        let updated = match op {
            Atomic::Exchange => operand,
            _ => {
                match op {
                    Atomic::Add => self.asm.add(TEMP1, TEMP0, operand, width),
                    Atomic::Or => self.asm.logic(Logic::Or, TEMP1, TEMP0, operand, width),
                    Atomic::And => self.asm.logic(Logic::And, TEMP1, TEMP0, operand, width),
                    _ => self.asm.logic(Logic::Xor, TEMP1, TEMP0, operand, width),
                }
                TEMP1
            }
        };
        let stored = if access.swap {
            self.reverse_bytes(TEMP1, updated, bytes);
            TEMP1
        } else {
            updated
        };
        self.asm.store_exclusive(OPERAND, stored, SITE, bytes);
        self.asm.cbnz(OPERAND, retry, Width::W32);
        self.asm.full_barrier();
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
        let new = self.operand(new, TEMP2);
        let expected = self.operand(expected, TEMP1);
        if let Some(cold) = self.check_atomic(address, access, new, Some(expected), site) {
            let width = if bytes == 4 { Width::W32 } else { Width::W64 };
            if self.options.large_system_extensions {
                let stored = if access.swap {
                    self.reverse_bytes(TEMP0, expected, bytes);
                    self.reverse_bytes(OPERAND, new, bytes);
                    OPERAND
                } else {
                    self.asm.mov(TEMP0, expected, width);
                    new
                };
                self.asm.compare_and_swap(TEMP0, stored, SITE, bytes);
                if access.swap {
                    self.reverse_bytes(TEMP0, TEMP0, bytes);
                }
            } else {
                self.exclusive_compare(expected, new, access, width);
            }
            self.defer(cold);
        }
        self.commit(dst, TEMP0);
    }

    fn exclusive_compare(&mut self, expected: u8, new: u8, access: Access, width: Width) {
        let bytes = access.bytes;
        let retry = self.asm.new_label();
        let different = self.asm.new_label();
        self.asm.bind(retry);
        self.asm.load_exclusive(TEMP0, SITE, bytes);
        if access.swap {
            self.reverse_bytes(TEMP0, TEMP0, bytes);
        }
        self.asm.cmp(TEMP0, expected, width);
        self.asm.b_cond(Condition::NotEqual, different);
        let stored = if access.swap {
            self.reverse_bytes(OPERAND, new, bytes);
            OPERAND
        } else {
            new
        };
        self.asm.store_exclusive(EXPECTED, stored, SITE, bytes);
        self.asm.cbnz(EXPECTED, retry, Width::W32);
        self.asm.bind(different);
        self.asm.full_barrier();
    }

    /// Out-of-line part of an atomic at an unaligned host address.
    pub(super) fn unaligned_atomic(&mut self, atomic: UnalignedAtomic) {
        self.asm.bind(atomic.entry);
        self.pass_address(atomic.address);
        self.call_runtime(atomic.transfer, atomic.site);
        self.asm.b(atomic.done);
    }

    // ------------------------------------------------------------------
    // Translation out of line
    // ------------------------------------------------------------------

    /// Translate the guest address in `ADDRESS` in a thunk for the direction
    /// and extent; `TEMP1` holds the length of an object. The result is `LO`
    /// with the host address in [`TRANSLATED`], or `HS` when no region holds
    /// the whole extent. `ADDRESS`, `TEMP1`, `TEMP2` and the guest registers
    /// stay. The region that the address is in replaces the `recent` row.
    fn translate(&mut self, store: bool, extent: Extent, recent: Option<u8>) {
        if let Some(row) = recent {
            self.asm.mov_constant(SITE, State::recent(row) as u64);
            self.asm.store_field(SITE, STATE, State::RECENT_ROW);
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
        self.call_thunk(thunk);
    }

    /// Emit the translation thunks that the program uses.
    pub(super) fn emit_translations(&mut self) {
        for translation in Translation::all() {
            let Some(thunk) = self.translations[translation.index()] else {
                continue;
            };
            self.asm.bind(thunk);
            if let EbpfMemoryModel::Segmented {
                stack_gap: Some(frame_bits),
            } = self.options.memory
            {
                self.translate_gapped_address(translation, frame_bits);
            }
            self.search_regions(translation);
        }
    }

    /// Write the recent row that [`State::RECENT_ROW`] names. The address in
    /// `ADDRESS` is at the offset in `EXPECTED` of its region, whose host
    /// address is in `OPERAND` and whose limit in `SITE`. Uses `TEMP0`.
    fn keep_row(&mut self, writable: bool) {
        let asm = &mut self.asm;
        asm.load_field(TEMP0, STATE, State::RECENT_ROW);
        asm.add(TEMP0, STATE, TEMP0, Width::W64);
        asm.store_field(SITE, TEMP0, ROW_LOAD_LIMIT);
        let store_limit = if writable { SITE } else { ZERO };
        asm.store_field(store_limit, TEMP0, ROW_STORE_LIMIT);
        asm.sub(SITE, ADDRESS, EXPECTED, Width::W64);
        asm.store_field(SITE, TEMP0, ROW_GUEST_BASE);
        asm.store_field(OPERAND, TEMP0, ROW_HOST_BASE);
    }

    /// Return `LO`.
    fn return_translated(&mut self) {
        // The return address is above zero.
        self.asm.cmp(ZERO, LINK, Width::W64);
        self.asm.ret();
    }

    /// Look for a region that holds the whole extent and return.
    fn search_regions(&mut self, translation: Translation) {
        /// Distance of a field from the end of its row.
        const fn before_end(field: usize) -> i32 {
            field as i32 - REGION_ROW_BYTES as i32
        }
        let Translation {
            store,
            extent,
            keeps_row,
        } = translation;
        let table = if store {
            State::STORE_REGIONS
        } else {
            State::LOAD_REGIONS
        };
        let asm = &mut self.asm;
        let next = asm.new_label();
        let test = asm.new_label();
        asm.load_field(TEMP0, STATE, table);
        asm.add_immediate(SITE, STATE, table as u32 + 8, Width::W64);
        asm.add(TEMP0, SITE, TEMP0, Width::W64);
        asm.b(test);

        asm.bind(next);
        asm.load_pair_post(EXPECTED, OPERAND, SITE, REGION_ROW_BYTES as i32);
        asm.sub(EXPECTED, ADDRESS, EXPECTED, Width::W64);
        asm.cmp(EXPECTED, OPERAND, Width::W64);
        asm.b_cond(Condition::HigherOrSame, test);
        if extent != Extent::Access(1) {
            asm.sub(OPERAND, OPERAND, EXPECTED, Width::W64);
            match extent {
                Extent::Access(bytes) => {
                    asm.subs_immediate(ZERO, OPERAND, bytes, Width::W64);
                }
                Extent::Object => asm.cmp(OPERAND, TEMP1, Width::W64),
            }
            asm.b_cond(Condition::Lower, test);
        }
        let host_base = before_end(core::mem::offset_of!(EbpfRegionRow, host_base));
        asm.load(OPERAND, SITE, host_base, 8, false);
        if keeps_row {
            let len = before_end(core::mem::offset_of!(EbpfRegionRow, len));
            asm.load(SITE, SITE, len, 8, false);
            asm.subs_immediate(SITE, SITE, WIDEST_ACCESS as u32 - 1, Width::W64);
            asm.select(SITE, SITE, ZERO, Condition::HigherOrSame, Width::W64);
            // Every region of the store table can also be loaded from.
            self.keep_row(store);
        }
        self.return_translated();

        let asm = &mut self.asm;
        asm.bind(test);
        asm.cmp(SITE, TEMP0, Width::W64);
        asm.b_cond(Condition::Lower, next);
        asm.ret();
    }

    /// Return the place of a stack address in the contiguous backing. SBPF V0
    /// maps every other frame: the address bit above the frame offset must be
    /// clear, and dropping it yields the backing offset. An access may run over
    /// the end of its frame in the backing; the fields of an object have to be
    /// in one frame, because each is translated on its own. Continues behind
    /// this code when the extent is outside the stack.
    fn translate_gapped_address(&mut self, translation: Translation, frame_bits: u32) {
        let Translation {
            extent, keeps_row, ..
        } = translation;
        let asm = &mut self.asm;
        let outside = asm.new_label();
        asm.load_field(OPERAND, STATE, State::STACK_BASE);
        asm.sub(EXPECTED, ADDRESS, OPERAND, Width::W64);
        asm.tbnz(EXPECTED, frame_bits, outside);
        asm.shift_right(OPERAND, EXPECTED, frame_bits + 1, Width::W64);
        asm.insert(EXPECTED, OPERAND, frame_bits, 64 - frame_bits, Width::W64);
        asm.load_field(OPERAND, STATE, State::STACK_LIMIT);
        asm.cbz(OPERAND, outside, Width::W64);
        // The limit is for starts of the widest access.
        let widest = WIDEST_ACCESS as u32;
        match extent {
            Extent::Access(bytes) => {
                if bytes < widest {
                    asm.add_immediate(OPERAND, OPERAND, widest - bytes, Width::W64);
                }
                asm.cmp(EXPECTED, OPERAND, Width::W64);
                asm.b_cond(Condition::HigherOrSame, outside);
            }
            Extent::Object => {
                asm.add_immediate(OPERAND, OPERAND, widest - 1, Width::W64);
                asm.subs(OPERAND, OPERAND, EXPECTED, Width::W64);
                asm.b_cond(Condition::Lower, outside);
                asm.cmp(OPERAND, TEMP1, Width::W64);
                asm.b_cond(Condition::Lower, outside);
                // The last byte is in the frame of the first one. The frame
                // size itself need not fit an immediate.
                asm.extract(OPERAND, EXPECTED, 0, frame_bits, Width::W64);
                asm.add(OPERAND, OPERAND, TEMP1, Width::W64);
                asm.sub_immediate(OPERAND, OPERAND, 1, Width::W64);
                asm.shift_right(OPERAND, OPERAND, frame_bits, Width::W64);
                asm.cbnz(OPERAND, outside, Width::W64);
            }
        }
        if keeps_row {
            self.keep_frame(frame_bits);
        } else {
            asm.load_field(OPERAND, STATE, State::STACK_HOST);
        }
        self.return_translated();
        self.asm.bind(outside);
    }

    /// Keep the frame of a gapped stack as a recent row. The offset in the
    /// backing is in `EXPECTED`; the host address goes to [`TRANSLATED`].
    fn keep_frame(&mut self, frame_bits: u32) {
        let asm = &mut self.asm;
        let last = (1u64 << frame_bits) - (WIDEST_ACCESS - 1);
        // Offset in the frame, and start of the frame in the backing.
        asm.extract(SITE, EXPECTED, 0, frame_bits, Width::W64);
        asm.sub(EXPECTED, EXPECTED, SITE, Width::W64);
        // The backing can end within the frame.
        asm.load_field(OPERAND, STATE, State::STACK_LIMIT);
        asm.subs(OPERAND, OPERAND, EXPECTED, Width::W64);
        asm.select(OPERAND, OPERAND, ZERO, Condition::HigherOrSame, Width::W64);
        asm.mov_constant(TEMP0, last);
        asm.cmp(OPERAND, TEMP0, Width::W64);
        asm.select(TEMP0, OPERAND, TEMP0, Condition::Lower, Width::W64);

        asm.load_field(OPERAND, STATE, State::STACK_HOST);
        asm.add(OPERAND, OPERAND, EXPECTED, Width::W64);
        asm.mov(EXPECTED, SITE, Width::W64);
        asm.mov(SITE, TEMP0, Width::W64);
        self.keep_row(true);
    }
}
