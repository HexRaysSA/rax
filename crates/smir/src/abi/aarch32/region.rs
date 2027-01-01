//! State shared by native AArch32 regions and their runtime.

use core::ffi::c_void;
use core::mem::offset_of;

use super::links::{A32Bank, A32LinkTable};
use super::recent_pages::{A32RecentPages, CHANGES_PER_REPORT};
use rax_model_arm::aarch32::xscale::XscaleState;

/// Entries of one [`A32TranslationTable`]. They cover 16 MiB, so that the page
/// tables, the page descriptors and the data that a kernel works on together
/// seldom share a slot.
pub const A32_TLB_ENTRIES: usize = 4096;
/// Entries of the first part of an [`A32JumpTable`]. A host instruction can
/// address all of them with a constant offset.
pub const A32_JUMP_ENTRIES: usize = 2048;
/// Entries of the second part.
pub const A32_FAR_JUMP_ENTRIES: usize = 8192;
/// log2 of the page size of an inline translation.
pub const A32_PAGE_SHIFT: u32 = 12;
/// The longest access that native code does in two pages which are apart from each other in
/// the host. An `LDM` of all core registers has as many bytes.
pub const A32_CROSSING_BYTES: u32 = 64;
/// Host addresses that a block can keep for several accesses.
pub const A32_WINDOWS: usize = 3;
/// The one of the [`A32NativeState::distances`] that belongs to tables at constant
/// addresses. The others have the number of the base register.
pub const A32_CONSTANT_DISTANCE: usize = 15;

/// The site number of a service call is served by leaving the region.
pub const A32_SERVICE_EXIT: u32 = 0;
/// The runtime completed the instruction; go on after it.
pub const A32_SERVICE_CONTINUE: u32 = 1;
/// The runtime filled the inline translation; repeat the access.
pub const A32_SERVICE_RETRY: u32 = 2;
/// The runtime completed the instruction; go on with the block whose code is
/// at [`A32NativeState::jump_code`].
pub const A32_SERVICE_JUMP: u32 = 3;

/// The site number with which native code asks for the block of the
/// [target](a32_jump_target) that it passes, because the jump cache has no entry
/// for it. The runtime replies with [`A32_SERVICE_JUMP`] or with
/// [`A32_SERVICE_EXIT`].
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

/// A direct-mapped table of inline translations, and those that native code has found
/// there last.
#[repr(C, align(64))]
#[derive(Debug)]
pub struct A32TranslationTable {
    pub recent: A32RecentPages,
    pub entries: [A32TlbEntry; A32_TLB_ENTRIES],
}

impl A32TranslationTable {
    pub const EMPTY: Self = A32TranslationTable {
        recent: A32RecentPages::EMPTY,
        entries: [A32TlbEntry::EMPTY; A32_TLB_ENTRIES],
    };

    /// The second word of an entry is in reach of a load of two registers from here.
    pub const ENTRIES_OFFSET: u32 = offset_of!(Self, entries) as u32;

    /// The slot of a guest page number.
    pub fn index(page: u32) -> usize {
        page as usize % A32_TLB_ENTRIES
    }
}

/// The bits of CPSR.IT.
pub const A32_IT_STATUS: u32 = 0x0600_fc00;
/// The bits of CPSR.IT that are zero outside of an IT block: IT\[3:0\].
pub const A32_IT_MASK_STATUS: u32 = 0x0600_0c00;

/// The target of a jump of native code: a guest address with the T bit in bit
/// 0, and in the upper half the bits [`A32_IT_STATUS`] of the CPSR. An exception
/// can return into an IT block, and a region can end inside one.
pub fn a32_jump_target(address: u32, it_status: u32) -> u64 {
    u64::from(it_status) << 32 | u64::from(address)
}

/// Host code of the block at a guest address.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct A32JumpEntry {
    /// A [target](a32_jump_target), or [`u64::MAX`] when empty.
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

/// The runtime entry a region calls: `(state, site, target)`. The last one is a
/// [target](a32_jump_target) for [`A32_SITE_FIND`]. For another site its low half
/// is the address of the access, and the upper half has no meaning. The function
/// returns one of the `A32_SERVICE_*` codes. With [`A32_SERVICE_EXIT`] it has
/// stored [`A32NativeState::exit_pc`] and [`A32NativeState::exit_it`].
#[cfg(target_arch = "x86_64")]
pub type A32ServiceFn = unsafe extern "sysv64" fn(*mut A32NativeState, u32, u64) -> u32;
/// The runtime entry a region calls: `(state, site, target)`. The last one is a
/// [target](a32_jump_target) for [`A32_SITE_FIND`]. For another site its low half
/// is the address of the access, and the upper half has no meaning. The function
/// returns one of the `A32_SERVICE_*` codes. With [`A32_SERVICE_EXIT`] it has
/// stored [`A32NativeState::exit_pc`] and [`A32NativeState::exit_it`].
#[cfg(not(target_arch = "x86_64"))]
pub type A32ServiceFn = unsafe extern "C" fn(*mut A32NativeState, u32, u64) -> u32;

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
    /// The other CPSR bits, as MRS reads them.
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
    /// The bytes that the last native exclusive load has read, in the order
    /// of the memory. They belong to `reservation` or to `paired_load`.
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
    /// The configuration of the CPU and the state of its address translation,
    /// as the origin of [links](super::links).
    pub link_origin: u32,
    /// What native code has changed since the last service call, as
    /// `A32_CHANGED_*` bits.
    pub changes: u32,
    /// SCTLR.
    pub system_control: u32,
    /// The registers of the XScale coprocessors.
    pub xscale: *mut XscaleState,
    /// Inline translations for loads and for stores that have the permissions
    /// of User mode in another mode. Unlike `write_table`, the second one stays
    /// while native code has a reservation.
    pub user_tables: [*const A32TranslationTable; 2],
    /// The CPU, whose layout only the runtime knows. Native code accesses
    /// registers in it at offsets that the runtime gives.
    pub cpu: *mut c_void,
    pub links: *const A32LinkTable,
    /// The registers of the modes that are not current, by the low four bits of
    /// the mode. The first bank is that of User mode, which has no SPSR.
    pub banks: [A32Bank; 16],
    /// The address of the exception vectors, with SCTLR.TE in bit 0.
    pub vector_base: u32,
    /// CPSR.M and CPSR.E after a supervisor call.
    pub supervisor_status: u32,
    /// The bits of the CPSR that the core has.
    pub implemented_status: u32,
    /// The bits [`A32_IT_STATUS`] of the CPSR for `exit_pc`.
    pub exit_it: u32,
    /// Code addresses set by `link_runtime`.
    pub supervisor_call: u64,
    pub exception_return: u64,
    pub prepare_return: u64,
    pub finish_return: u64,
    /// By [`A32Change`](super::links::A32Change), from `DomainAccess` on.
    pub select_translation: [u64; 3],
    /// The part of the budget that a loop has set aside. `budget` has the rest
    /// while the copy of the loop runs that never calls the runtime.
    pub reserved_budget: i32,
    /// Iterations of a loop until native code looks again whether that copy can
    /// run.
    pub slow_iterations: i32,
    /// The difference between the host and the guest address of the last access that
    /// expected one, by base register. Any value is correct, because native code
    /// compares it with the inline translation.
    pub distances: [u64; 16],
    /// Changes of a [recent page](A32RecentPages) until native code reports one, see
    /// [`page_changes`](crate::runtime::page_changes).
    pub page_changes_left: u64,
    /// The guest address of the instruction in the last report.
    pub page_change_pc: u64,
    /// The bytes of an access to two pages that are apart from each other in the host.
    pub crossing_bytes: [u64; A32_CROSSING_BYTES as usize / 8],
    /// Host registers in the meantime.
    pub crossing_kept: [u64; 4],
    /// Code addresses set by `link_runtime`.
    pub load_crossing: u64,
    pub store_crossing: u64,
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
            link_origin: 0,
            changes: 0,
            system_control: 0,
            xscale: core::ptr::null_mut(),
            user_tables: [core::ptr::null(); 2],
            cpu: core::ptr::null_mut(),
            links: core::ptr::null(),
            banks: [A32Bank::default(); 16],
            vector_base: 0,
            supervisor_status: 0,
            implemented_status: 0,
            exit_it: 0,
            supervisor_call: 0,
            exception_return: 0,
            prepare_return: 0,
            finish_return: 0,
            select_translation: [0; 3],
            reserved_budget: 0,
            slow_iterations: 0,
            distances: [0; 16],
            page_changes_left: CHANGES_PER_REPORT,
            page_change_pc: 0,
            crossing_bytes: [0; _],
            crossing_kept: [0; 4],
            load_crossing: 0,
            store_crossing: 0,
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
    pub const LINK_ORIGIN_OFFSET: u32 = offset_of!(Self, link_origin) as u32;
    pub const CHANGES_OFFSET: u32 = offset_of!(Self, changes) as u32;
    pub const SYSTEM_CONTROL_OFFSET: u32 = offset_of!(Self, system_control) as u32;
    pub const XSCALE_OFFSET: u32 = offset_of!(Self, xscale) as u32;
    pub const USER_TABLES_OFFSET: u32 = offset_of!(Self, user_tables) as u32;
    pub const CPU_OFFSET: u32 = offset_of!(Self, cpu) as u32;
    pub const LINKS_OFFSET: u32 = offset_of!(Self, links) as u32;
    pub const BANKS_OFFSET: u32 = offset_of!(Self, banks) as u32;
    /// SP and LR of User mode, unless the current mode uses them itself.
    pub const USER_STACK_OFFSET: u32 = Self::BANKS_OFFSET;
    pub const VECTOR_BASE_OFFSET: u32 = offset_of!(Self, vector_base) as u32;
    pub const SUPERVISOR_STATUS_OFFSET: u32 = offset_of!(Self, supervisor_status) as u32;
    pub const IMPLEMENTED_STATUS_OFFSET: u32 = offset_of!(Self, implemented_status) as u32;
    pub const EXIT_IT_OFFSET: u32 = offset_of!(Self, exit_it) as u32;
    pub const SUPERVISOR_CALL_OFFSET: u32 = offset_of!(Self, supervisor_call) as u32;
    pub const EXCEPTION_RETURN_OFFSET: u32 = offset_of!(Self, exception_return) as u32;
    pub const PREPARE_RETURN_OFFSET: u32 = offset_of!(Self, prepare_return) as u32;
    pub const FINISH_RETURN_OFFSET: u32 = offset_of!(Self, finish_return) as u32;
    pub const SELECT_TRANSLATION_OFFSET: u32 = offset_of!(Self, select_translation) as u32;
    pub const RESERVED_BUDGET_OFFSET: u32 = offset_of!(Self, reserved_budget) as u32;
    pub const SLOW_ITERATIONS_OFFSET: u32 = offset_of!(Self, slow_iterations) as u32;
    pub const DISTANCES_OFFSET: u32 = offset_of!(Self, distances) as u32;
    pub const PAGE_CHANGES_LEFT_OFFSET: u32 = offset_of!(Self, page_changes_left) as u32;
    pub const PAGE_CHANGE_PC_OFFSET: u32 = offset_of!(Self, page_change_pc) as u32;
    pub const CROSSING_BYTES_OFFSET: u32 = offset_of!(Self, crossing_bytes) as u32;
    pub const CROSSING_KEPT_OFFSET: u32 = offset_of!(Self, crossing_kept) as u32;
    pub const LOAD_CROSSING_OFFSET: u32 = offset_of!(Self, load_crossing) as u32;
    pub const STORE_CROSSING_OFFSET: u32 = offset_of!(Self, store_crossing) as u32;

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
        assert_eq!(A32NativeState::LINK_ORIGIN_OFFSET, 304);
        assert_eq!(A32NativeState::CHANGES_OFFSET, 308);
        assert_eq!(A32NativeState::SYSTEM_CONTROL_OFFSET, 312);
        assert_eq!(A32NativeState::XSCALE_OFFSET, 320);
        assert_eq!(A32NativeState::USER_TABLES_OFFSET, 328);
        assert_eq!(A32NativeState::CPU_OFFSET, 344);
        assert_eq!(A32NativeState::LINKS_OFFSET, 352);
        assert_eq!(A32NativeState::BANKS_OFFSET, 360);
        assert_eq!(A32NativeState::VECTOR_BASE_OFFSET, 616);
        assert_eq!(A32NativeState::SUPERVISOR_STATUS_OFFSET, 620);
        assert_eq!(A32NativeState::IMPLEMENTED_STATUS_OFFSET, 624);
        assert_eq!(A32NativeState::EXIT_IT_OFFSET, 628);
        assert_eq!(A32NativeState::SUPERVISOR_CALL_OFFSET, 632);
        assert_eq!(A32NativeState::SELECT_TRANSLATION_OFFSET, 664);
        assert_eq!(A32NativeState::RESERVED_BUDGET_OFFSET, 688);
        assert_eq!(A32NativeState::SLOW_ITERATIONS_OFFSET, 692);
        assert_eq!(A32NativeState::DISTANCES_OFFSET, 696);
        assert_eq!(A32NativeState::PAGE_CHANGES_LEFT_OFFSET, 824);
        assert_eq!(A32NativeState::PAGE_CHANGE_PC_OFFSET, 832);
        assert_eq!(A32NativeState::CROSSING_BYTES_OFFSET, 840);
        assert_eq!(A32NativeState::CROSSING_KEPT_OFFSET, 904);
        assert_eq!(A32NativeState::LOAD_CROSSING_OFFSET, 936);
        assert_eq!(A32NativeState::STORE_CROSSING_OFFSET, 944);
        assert_eq!(size_of::<A32NativeState>(), 952);
        assert_eq!(A32TranslationTable::ENTRIES_OFFSET, 31 * 16);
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
