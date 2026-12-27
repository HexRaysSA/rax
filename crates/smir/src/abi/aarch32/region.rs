//! State shared by native AArch32 regions and their runtime.

use core::ffi::c_void;
use core::mem::offset_of;

/// Entries of one [`A32TranslationTable`].
pub const A32_TLB_ENTRIES: usize = 1024;
/// Entries of the first part of an [`A32JumpTable`]. A host instruction can
/// address all of them with a constant offset.
pub const A32_JUMP_ENTRIES: usize = 2048;
/// Entries of the second part.
pub const A32_FAR_JUMP_ENTRIES: usize = 8192;
/// log2 of the page size of an inline translation.
pub const A32_PAGE_SHIFT: u32 = 12;
/// Host addresses that a block can keep for several accesses.
pub const A32_WINDOWS: usize = 3;

/// The site number of a service call is served by leaving the region.
pub const A32_SERVICE_EXIT: u32 = 0;
/// The runtime completed the instruction; go on after it.
pub const A32_SERVICE_CONTINUE: u32 = 1;
/// The runtime filled the inline translation; repeat the access.
pub const A32_SERVICE_RETRY: u32 = 2;
/// The runtime completed the instruction; go on with the block whose code is
/// at [`A32NativeState::jump_code`].
pub const A32_SERVICE_JUMP: u32 = 3;

/// The site number with which native code asks for the block at the address
/// that it passes, because the jump cache has no entry for it. The runtime
/// replies with [`A32_SERVICE_JUMP`] or with [`A32_SERVICE_EXIT`].
pub const A32_SITE_FIND: u32 = u32::MAX;

/// An inline translation from a guest page to host memory.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct A32TlbEntry {
    /// Guest page number, or [`u64::MAX`] when the entry is empty.
    pub page: u64,
    /// Added to the zero-extended guest address, gives the host address.
    pub addend: u64,
}

impl A32TlbEntry {
    pub const EMPTY: Self = A32TlbEntry {
        page: u64::MAX,
        addend: 0,
    };
}

/// A direct-mapped table of inline translations.
#[repr(C, align(64))]
#[derive(Clone, Debug)]
pub struct A32TranslationTable {
    pub entries: [A32TlbEntry; A32_TLB_ENTRIES],
}

impl A32TranslationTable {
    /// The slot of a guest page number.
    pub fn index(page: u32) -> usize {
        page as usize % A32_TLB_ENTRIES
    }
}

/// Host code of the block at a guest address.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct A32JumpEntry {
    /// Guest address with the T bit in bit 0, or [`u64::MAX`] when empty.
    pub target: u64,
    pub code: u64,
}

impl A32JumpEntry {
    pub const EMPTY: Self = A32JumpEntry {
        target: u64::MAX,
        code: 0,
    };
}

/// A table from guest addresses to region entries with two direct-mapped
/// parts. A target has a slot in each. Native code looks at the first one and
/// then, if another target is there, at the second one.
#[repr(C, align(64))]
#[derive(Clone, Debug)]
pub struct A32JumpTable {
    pub entries: [A32JumpEntry; A32_JUMP_ENTRIES + A32_FAR_JUMP_ENTRIES],
}

/// The slot of a jump target is taken from the bits of the target from this
/// one on, after [`A32_JUMP_FOLD`] or [`A32_FAR_JUMP_FOLD`].
pub const A32_JUMP_SHIFT: u32 = 1;
/// The target is combined with itself shifted right by this. Two pages of A32
/// code, which has no odd halfword addresses, then share the first part.
pub const A32_JUMP_FOLD: u32 = A32_JUMP_ENTRIES.ilog2();
/// The same for the second part, which has room for eight pages of A32 code.
pub const A32_FAR_JUMP_FOLD: u32 = A32_FAR_JUMP_ENTRIES.ilog2();

impl A32JumpTable {
    /// The slot of a guest address with the T bit in bit 0 in the first part.
    pub fn index(target: u32) -> usize {
        ((target ^ target >> A32_JUMP_FOLD) >> A32_JUMP_SHIFT) as usize % A32_JUMP_ENTRIES
    }

    /// Its slot in the second part, counted from the start of the table.
    pub fn far_index(target: u32) -> usize {
        let folded = (target ^ target >> A32_FAR_JUMP_FOLD) >> A32_JUMP_SHIFT;
        A32_JUMP_ENTRIES + folded as usize % A32_FAR_JUMP_ENTRIES
    }
}

/// The runtime entry a region calls: `(state, site, address)`. It returns
/// one of the `A32_SERVICE_*` codes. With [`A32_SERVICE_EXIT`] it has stored
/// [`A32NativeState::exit_pc`].
#[cfg(target_arch = "x86_64")]
pub type A32ServiceFn = unsafe extern "sysv64" fn(*mut A32NativeState, u32, u32) -> u32;
/// The runtime entry a region calls: `(state, site, address)`. It returns
/// one of the `A32_SERVICE_*` codes. With [`A32_SERVICE_EXIT`] it has stored
/// [`A32NativeState::exit_pc`].
#[cfg(not(target_arch = "x86_64"))]
pub type A32ServiceFn = unsafe extern "C" fn(*mut A32NativeState, u32, u32) -> u32;

/// The entry of the shared runtime code: `(state, region code)`.
#[cfg(target_arch = "x86_64")]
pub type A32EnterFn = unsafe extern "sysv64" fn(*mut A32NativeState, *const u8);
/// The entry of the shared runtime code: `(state, region code)`.
#[cfg(not(target_arch = "x86_64"))]
pub type A32EnterFn = unsafe extern "C" fn(*mut A32NativeState, *const u8);

/// Guest state and runtime links of native AArch32 code.
///
/// Emitted code addresses the fields by offset. New fields go at the end.
#[repr(C)]
#[derive(Debug)]
pub struct A32NativeState {
    /// R0-R14 of the current mode.
    pub r: [u32; 15],
    /// The address to go on at after an exit, with the T bit in bit 0.
    pub exit_pc: u32,
    /// N, Z, C and V in bits 31:28.
    pub nzcv: u32,
    /// N, Z, C and V as bytes of 0 or 1. x86-64 code uses these instead of
    /// `nzcv`; the entry and exit code converts.
    pub flags: [u8; 4],
    /// Bit 0 is CPSR.Q.
    pub saturated: u32,
    /// CPSR.GE as a mask with all bits of each selected byte set.
    pub ge_mask: u32,
    /// Instructions that may still start. Each block subtracts its length.
    pub budget: i32,
    /// The other CPSR bits, as MRS reads them in A32 state.
    pub status: u32,
    /// TPIDRURW and TPIDRURO.
    pub thread_id: [u32; 2],
    /// FPSCR without the cumulative bits native code has raised since entry.
    pub fpscr: u32,
    /// Cumulative exception bits (IOC, DZC, OFC, UFC, IXC, IDC and QC in
    /// their FPSCR positions) that native code has raised since entry.
    pub fp_raised: u32,
    /// The host floating-point control word for scalar VFP arithmetic.
    pub fp_control: u32,
    /// The host control word saved while guest code runs.
    pub host_fp_control: u32,
    /// D0-D31.
    pub vector: *mut u64,
    /// Inline translations for loads and for stores.
    pub read_table: *const A32TranslationTable,
    pub write_table: *const A32TranslationTable,
    pub jump_table: *const A32JumpTable,
    /// Code addresses set by `link_runtime`.
    pub exit: u64,
    pub service_thunk: u64,
    pub service: Option<A32ServiceFn>,
    /// For the runtime's use.
    pub context: *mut c_void,
    /// Scratch space of the service thunk.
    pub thunk_return: u64,
    /// Scratch space of an instruction, for values that do not fit the host
    /// registers.
    pub scratch: [u64; 4],
    /// The translations for stores that exclusive accesses use. It is the
    /// `closed_table` while the interpreter has a reservation.
    pub exclusive_table: *const A32TranslationTable,
    /// A table without translations. It is the `write_table` while native
    /// code has a reservation, so that every other store calls the runtime.
    pub closed_table: *const A32TranslationTable,
    /// The address and size in bytes of the reservation that a native
    /// exclusive load made. The size is 0 if there is none.
    pub reservation: [u32; 2],
    /// Not 0 while the interpreter has a reservation.
    pub monitor_open: u32,
    /// Address, with the T bit in bit 0, of an exclusive load that ran as
    /// half of a pair and whose store has not run. 0 if there is none.
    pub paired_load: u32,
    /// The bytes that `paired_load` loaded, in the order of the memory.
    pub paired_value: u64,
    /// CPSR.I and CPSR.F positions of the interrupts that wait to be
    /// unmasked. Native code leaves an instruction that unmasks one to the
    /// runtime.
    pub pending_interrupts: u32,
    /// The SPSR of the current mode, or 0 if it has none.
    pub saved_status: u32,
    /// TPIDRPRW.
    pub privileged_thread_id: u32,
    /// Host addresses that several accesses of a block share, where the host
    /// has no registers for them. Valid within the block.
    pub windows: [u64; A32_WINDOWS],
    /// The code address for [`A32_SERVICE_JUMP`].
    pub jump_code: u64,
    /// SP and LR of User mode, unless the current mode uses them itself.
    pub user_stack: [u32; 2],
    /// SCTLR.
    pub system_control: u32,
}

impl Default for A32NativeState {
    fn default() -> Self {
        A32NativeState {
            r: [0; 15],
            exit_pc: 0,
            nzcv: 0,
            flags: [0; 4],
            saturated: 0,
            ge_mask: 0,
            budget: 0,
            status: 0,
            thread_id: [0; 2],
            fpscr: 0,
            fp_raised: 0,
            fp_control: 0,
            host_fp_control: 0,
            vector: core::ptr::null_mut(),
            read_table: core::ptr::null(),
            write_table: core::ptr::null(),
            jump_table: core::ptr::null(),
            exit: 0,
            service_thunk: 0,
            service: None,
            context: core::ptr::null_mut(),
            thunk_return: 0,
            scratch: [0; 4],
            exclusive_table: core::ptr::null(),
            closed_table: core::ptr::null(),
            reservation: [0; 2],
            monitor_open: 0,
            paired_load: 0,
            paired_value: 0,
            pending_interrupts: 0,
            saved_status: 0,
            privileged_thread_id: 0,
            windows: [0; A32_WINDOWS],
            jump_code: 0,
            user_stack: [0; 2],
            system_control: 0,
        }
    }
}

impl A32NativeState {
    pub const R_OFFSET: u32 = offset_of!(Self, r) as u32;
    pub const EXIT_PC_OFFSET: u32 = offset_of!(Self, exit_pc) as u32;
    pub const NZCV_OFFSET: u32 = offset_of!(Self, nzcv) as u32;
    pub const FLAGS_OFFSET: u32 = offset_of!(Self, flags) as u32;
    pub const SATURATED_OFFSET: u32 = offset_of!(Self, saturated) as u32;
    pub const GE_MASK_OFFSET: u32 = offset_of!(Self, ge_mask) as u32;
    pub const BUDGET_OFFSET: u32 = offset_of!(Self, budget) as u32;
    pub const STATUS_OFFSET: u32 = offset_of!(Self, status) as u32;
    pub const THREAD_ID_OFFSET: u32 = offset_of!(Self, thread_id) as u32;
    pub const FPSCR_OFFSET: u32 = offset_of!(Self, fpscr) as u32;
    pub const FP_RAISED_OFFSET: u32 = offset_of!(Self, fp_raised) as u32;
    pub const FP_CONTROL_OFFSET: u32 = offset_of!(Self, fp_control) as u32;
    pub const HOST_FP_CONTROL_OFFSET: u32 = offset_of!(Self, host_fp_control) as u32;
    pub const VECTOR_OFFSET: u32 = offset_of!(Self, vector) as u32;
    pub const READ_TABLE_OFFSET: u32 = offset_of!(Self, read_table) as u32;
    pub const WRITE_TABLE_OFFSET: u32 = offset_of!(Self, write_table) as u32;
    pub const JUMP_TABLE_OFFSET: u32 = offset_of!(Self, jump_table) as u32;
    pub const EXIT_OFFSET: u32 = offset_of!(Self, exit) as u32;
    pub const SERVICE_THUNK_OFFSET: u32 = offset_of!(Self, service_thunk) as u32;
    pub const SERVICE_OFFSET: u32 = offset_of!(Self, service) as u32;
    pub const THUNK_RETURN_OFFSET: u32 = offset_of!(Self, thunk_return) as u32;
    pub const SCRATCH_OFFSET: u32 = offset_of!(Self, scratch) as u32;
    pub const EXCLUSIVE_TABLE_OFFSET: u32 = offset_of!(Self, exclusive_table) as u32;
    pub const CLOSED_TABLE_OFFSET: u32 = offset_of!(Self, closed_table) as u32;
    pub const RESERVATION_OFFSET: u32 = offset_of!(Self, reservation) as u32;
    pub const MONITOR_OPEN_OFFSET: u32 = offset_of!(Self, monitor_open) as u32;
    pub const PAIRED_LOAD_OFFSET: u32 = offset_of!(Self, paired_load) as u32;
    pub const PAIRED_VALUE_OFFSET: u32 = offset_of!(Self, paired_value) as u32;
    pub const PENDING_INTERRUPTS_OFFSET: u32 = offset_of!(Self, pending_interrupts) as u32;
    pub const SAVED_STATUS_OFFSET: u32 = offset_of!(Self, saved_status) as u32;
    pub const PRIVILEGED_THREAD_ID_OFFSET: u32 = offset_of!(Self, privileged_thread_id) as u32;
    pub const WINDOWS_OFFSET: u32 = offset_of!(Self, windows) as u32;
    pub const JUMP_CODE_OFFSET: u32 = offset_of!(Self, jump_code) as u32;
    pub const USER_STACK_OFFSET: u32 = offset_of!(Self, user_stack) as u32;
    pub const SYSTEM_CONTROL_OFFSET: u32 = offset_of!(Self, system_control) as u32;

    /// Stores the condition flags in the forms both hosts read.
    pub fn set_nzcv(&mut self, n: bool, z: bool, c: bool, v: bool) {
        self.nzcv =
            u32::from(n) << 31 | u32::from(z) << 30 | u32::from(c) << 29 | u32::from(v) << 28;
        self.flags = [n, z, c, v].map(u8::from);
    }

    /// The condition flags the host code left, as (N, Z, C, V).
    pub fn condition_flags(&self) -> (bool, bool, bool, bool) {
        if cfg!(target_arch = "x86_64") {
            let [n, z, c, v] = self.flags.map(|flag| flag != 0);
            (n, z, c, v)
        } else {
            let bit = |position: u32| self.nzcv >> position & 1 != 0;
            (bit(31), bit(30), bit(29), bit(28))
        }
    }

    /// Stores GE[3:0] as a byte mask.
    pub fn set_ge(&mut self, ge: u8) {
        self.ge_mask = (0..4)
            .filter(|lane| ge >> lane & 1 != 0)
            .fold(0, |mask, lane| mask | 0xff << (lane * 8));
    }

    /// GE[3:0].
    pub fn ge(&self) -> u8 {
        (0..4).fold(0, |ge, lane| {
            ge | ((self.ge_mask >> (lane * 8) & 1) as u8) << lane
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neighboring_code_does_not_share_jump_slots() {
        type Index = fn(u32) -> usize;
        let near: Index = A32JumpTable::index;
        let parts = [
            (near, 0..A32_JUMP_ENTRIES),
            (
                A32JumpTable::far_index,
                A32_JUMP_ENTRIES..A32_JUMP_ENTRIES + A32_FAR_JUMP_ENTRIES,
            ),
        ];
        for (index, slots) in parts {
            for size in [2, 4] {
                // One page of T32 or two of A32 code fill the first part.
                let code = slots.len() as u32 * size;
                for start in [0, 0x8000, 0x0040_8000, 0xc000_8000] {
                    let mut used = std::collections::BTreeSet::new();
                    for address in (start..start + code).step_by(size as usize) {
                        let target = address | u32::from(size == 2);
                        assert!(slots.contains(&index(target)), "{target:#x}");
                        assert!(used.insert(index(target)), "{target:#x}");
                    }
                }
            }
        }
    }

    #[test]
    fn state_layout_is_stable() {
        assert_eq!(A32NativeState::R_OFFSET, 0);
        assert_eq!(A32NativeState::EXIT_PC_OFFSET, 60);
        assert_eq!(A32NativeState::NZCV_OFFSET, 64);
        assert_eq!(A32NativeState::FLAGS_OFFSET, 68);
        assert_eq!(A32NativeState::SATURATED_OFFSET, 72);
        assert_eq!(A32NativeState::GE_MASK_OFFSET, 76);
        assert_eq!(A32NativeState::BUDGET_OFFSET, 80);
        assert_eq!(A32NativeState::STATUS_OFFSET, 84);
        assert_eq!(A32NativeState::THREAD_ID_OFFSET, 88);
        assert_eq!(A32NativeState::FPSCR_OFFSET, 96);
        assert_eq!(A32NativeState::VECTOR_OFFSET, 112);
        assert_eq!(A32NativeState::SCRATCH_OFFSET, 184);
        assert_eq!(A32NativeState::EXCLUSIVE_TABLE_OFFSET, 216);
        assert_eq!(A32NativeState::RESERVATION_OFFSET, 232);
        assert_eq!(A32NativeState::MONITOR_OPEN_OFFSET, 240);
        assert_eq!(A32NativeState::PAIRED_VALUE_OFFSET, 248);
        assert_eq!(A32NativeState::PENDING_INTERRUPTS_OFFSET, 256);
        assert_eq!(A32NativeState::SAVED_STATUS_OFFSET, 260);
        assert_eq!(A32NativeState::PRIVILEGED_THREAD_ID_OFFSET, 264);
        assert_eq!(A32NativeState::WINDOWS_OFFSET, 272);
        assert_eq!(A32NativeState::JUMP_CODE_OFFSET, 296);
        assert_eq!(A32NativeState::USER_STACK_OFFSET, 304);
        assert_eq!(A32NativeState::SYSTEM_CONTROL_OFFSET, 312);
        assert_eq!(size_of::<A32NativeState>(), 320);
        assert_eq!(size_of::<A32TlbEntry>(), 16);
        assert_eq!(size_of::<A32JumpEntry>(), 16);
    }

    #[test]
    fn ge_and_condition_flags_round_trip() {
        let mut state = A32NativeState::default();
        for bits in 0..16u8 {
            state.set_ge(bits);
            assert_eq!(state.ge(), bits);
            let flags = (bits & 8 != 0, bits & 4 != 0, bits & 2 != 0, bits & 1 != 0);
            state.set_nzcv(flags.0, flags.1, flags.2, flags.3);
            assert_eq!(state.condition_flags(), flags);
        }
        assert_eq!(state.ge_mask, u32::MAX);
    }
}
