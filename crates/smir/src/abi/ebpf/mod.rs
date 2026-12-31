//! State record shared by native eBPF code and its runtime.
//!
//! One [`EbpfNativeState`] describes one activation of native code: the guest
//! registers, the shadow call stack, the remaining instruction budget, the
//! host view of guest memory, and the callbacks for everything native code
//! does not finish itself. The runtime fills it before entry and reads it
//! after the exit; native code addresses it through one host register with the
//! offsets below.

use core::ffi::c_void;
use core::mem::{offset_of, size_of};

use rax_model_ebpf::EbpfCallFrame;

/// Rows of the segment table. SBPF selects a segment with address bits 32 and
/// up; the bits above the index take part in the bounds check of the row.
pub const SEGMENT_ROWS: usize = 8;

/// Bytes of one [`EbpfSegmentRow`].
pub const SEGMENT_ROW_BYTES: usize = 32;

/// Rows that accesses in loops keep for themselves.
pub const RECENT_ROWS: usize = 16;

/// Entries of the register-call target table, a power of two.
pub const CALL_TABLE_ENTRIES: usize = 1024;

/// Spill slots for SMIR temporaries that do not fold into one host operation.
pub const TEMPORARY_SLOTS: usize = 48;

/// Objects whose host addresses native code keeps at a time.
pub const LOCATION_SLOTS: usize = 4;

/// Longest access the bounds checks cover. A limit counts the offsets at
/// which an access of this size still fits, so narrower accesses need a second
/// check only in the last bytes of a region.
pub const WIDEST_ACCESS: u64 = 8;

/// Host view of one guest region: an access at `address` hits when
/// `address - guest_base` is below the limit of its direction. Each limit is
/// beside the base, so that one AArch64 instruction loads both. The alignment
/// holds for every size of the pointers in front of the rows.
#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EbpfSegmentRow {
    /// Offsets that can start an 8-byte load; zero when unmapped.
    pub load_limit: u64,
    /// Guest address of the first byte.
    pub guest_base: u64,
    /// Offsets that can start an 8-byte store; zero when not writable.
    pub store_limit: u64,
    /// Host address of the first byte.
    pub host_base: u64,
}

/// Rows of an [`EbpfRegionTable`].
pub const REGION_ROWS: usize = 12;

/// Bytes of one [`EbpfRegionRow`].
pub const REGION_ROW_BYTES: usize = 24;

/// Host view of one guest range with its exact length: an access of `n` bytes
/// at `address` hits when `address - guest_base + n` does not exceed `len`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EbpfRegionRow {
    /// Guest address of the first byte.
    pub guest_base: u64,
    /// Length in bytes.
    pub len: u64,
    /// Host address of the first byte.
    pub host_base: u64,
}

/// Every range that accesses of one direction may reach directly. Native code
/// searches it when the inline check of an access fails.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EbpfRegionTable {
    /// Bytes of the rows in use.
    pub bytes: u64,
    /// The rows; their ranges are disjoint.
    pub rows: [EbpfRegionRow; REGION_ROWS],
}

impl EbpfRegionTable {
    /// Table of the first [`REGION_ROWS`] nonempty rows.
    pub fn new(rows: impl IntoIterator<Item = EbpfRegionRow>) -> Self {
        let mut table = Self::default();
        let used = rows.into_iter().filter(|row| row.len != 0);
        for (slot, row) in table.rows.iter_mut().zip(used) {
            *slot = row;
            table.bytes += REGION_ROW_BYTES as u64;
        }
        table
    }
}

/// One known register-call target.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EbpfCallTarget {
    /// Guest entry address, or [`EbpfCallTarget::VACANT`].
    pub guest_pc: u64,
    /// Host address of the function's native entry.
    pub native: u64,
}

impl EbpfCallTarget {
    /// An entry no aligned guest address matches.
    pub const VACANT: Self = Self {
        guest_pc: u64::MAX,
        native: 0,
    };

    /// Table index of the function at `guest_pc`.
    pub const fn index(guest_pc: u64) -> usize {
        (guest_pc >> 3) as usize & (CALL_TABLE_ENTRIES - 1)
    }
}

/// Why native code returned to the runtime.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EbpfExitReason {
    /// The block at the site does not fit in the remaining budget; none of it
    /// ran and the charge is undone.
    Budget = 1,
    /// `EXIT` without a native caller: the runtime pops the frame that native
    /// code did not push, or finishes the program.
    Return = 2,
    /// A call that native code cannot enter: the frame limit, an invalid
    /// target, or a register target without a known native entry.
    Call = 3,
    /// The interpreter executes the instruction at the site; its charge and
    /// that of the rest of the block are undone.
    Step = 4,
    /// Division or remainder by zero.
    DivideByZero = 5,
    /// Signed division or remainder of the minimum by minus one.
    DivideOverflow = 6,
    /// A callback reported a trap or a host exit and stored it in the runtime.
    Callback = 7,
    /// The instruction completed, but the code or the memory view changed; the
    /// runtime continues at the next instruction.
    Resync = 8,
    /// The frame window does not hold for the called function; the runtime
    /// continues at its entry.
    Window = 9,
}

impl EbpfExitReason {
    /// Decode the value native code stored.
    pub const fn from_raw(raw: u32) -> Option<Self> {
        Some(match raw {
            1 => Self::Budget,
            2 => Self::Return,
            3 => Self::Call,
            4 => Self::Step,
            5 => Self::DivideByZero,
            6 => Self::DivideOverflow,
            7 => Self::Callback,
            8 => Self::Resync,
            9 => Self::Window,
            _ => return None,
        })
    }
}

/// Performs the memory access of `site`: `address` is the guest address and
/// `value` the stored or combined operand in guest register form. Returns zero
/// to continue with [`EbpfNativeState::result`], the register form of a loaded
/// or previous value. A nonzero return leaves native code; the callback has
/// then stored [`EbpfNativeState::exit_reason`] and
/// [`EbpfNativeState::exit_site`].
pub type EbpfMemoryCallback =
    unsafe extern "C" fn(state: *mut EbpfNativeState, site: u32, address: u64, value: u64) -> u64;

/// Runs the host helper of `site` on the registers in the state. Returns zero
/// to continue with the registers it left there; a nonzero return leaves
/// native code as for [`EbpfMemoryCallback`].
pub type EbpfHelperCallback = unsafe extern "C" fn(state: *mut EbpfNativeState, site: u32) -> u64;

/// Entry of a compiled program: installs `state` and continues at `target`, a
/// block or function address of the same program. x86-64 code has the System V
/// convention on every operating system.
#[cfg(target_arch = "x86_64")]
pub type EbpfNativeEntry =
    unsafe extern "sysv64" fn(state: *mut EbpfNativeState, target: *const u8);

/// Entry of a compiled program: installs `state` and continues at `target`, a
/// block or function address of the same program.
#[cfg(not(target_arch = "x86_64"))]
pub type EbpfNativeEntry = unsafe extern "C" fn(state: *mut EbpfNativeState, target: *const u8);

/// Activation record of native eBPF code. Its alignment keeps each row within
/// one cache line.
#[repr(C, align(64))]
#[derive(Debug)]
pub struct EbpfNativeState {
    /// `r0` to `r10`.
    pub registers: [u64; 11],
    /// Host address of the lowest byte of the current stack frame.
    pub window: u64,
    /// Next free slot of the shadow call stack.
    pub frame_top: *mut EbpfCallFrame,
    /// Shadow call stack at entry: native code returns only above it.
    pub frame_base: *mut EbpfCallFrame,
    /// First slot no native call may fill.
    pub frame_limit: *mut EbpfCallFrame,
    /// Instructions that may still execute.
    pub budget: u64,
    /// Guest address of the flat view.
    pub load_base: u64,
    /// Offsets of the flat view that can start an 8-byte load.
    pub load_limit: u64,
    /// Host address minus guest address of the flat view.
    pub host_bias: u64,
    /// Guest address of the directly writable part of the flat view.
    pub store_base: u64,
    /// Offsets from `store_base` that can start an 8-byte store.
    pub store_limit: u64,
    /// Lowest `window` for which the whole frame is directly accessible.
    pub window_low: u64,
    /// Highest such `window`.
    pub window_high: u64,
    /// Value of a completed load, or the previous value of an atomic.
    pub result: u64,
    /// Comparand of a compare-and-exchange callback.
    pub expected: u64,
    /// Host scratch across short instruction sequences.
    pub scratch: u64,
    /// Guest address of the gapped stack.
    pub stack_base: u64,
    /// Offsets of the contiguous stack backing that can start an 8-byte access.
    pub stack_limit: u64,
    /// Host address of the stack backing.
    pub stack_host: u64,
    /// Host stack pointer after the entry sequence.
    pub host_stack: u64,
    /// Raw [`EbpfExitReason`] of the exit.
    pub exit_reason: u32,
    /// Site index of the exit.
    pub exit_site: u32,
    /// Slow path of loads, stores and atomics.
    pub memory_callback: EbpfMemoryCallback,
    /// Host helpers.
    pub helper_callback: EbpfHelperCallback,
    /// [`CALL_TABLE_ENTRIES`] register-call targets.
    pub call_table: *const EbpfCallTarget,
    /// Runtime data of the callbacks.
    pub context: *mut c_void,
    /// Offset in this record of the row in `recent` that a translation out of
    /// line replaces.
    pub recent_row: u64,
    /// The regions that accesses in loops found last. A row always describes
    /// the current memory, but any part of it.
    pub recent: [EbpfSegmentRow; RECENT_ROWS],
    /// Host views of the SBPF segments.
    pub segments: [EbpfSegmentRow; SEGMENT_ROWS],
    /// Spilled SMIR temporaries.
    pub temporaries: [u64; TEMPORARY_SLOTS],
    /// Ranges for loads that miss the inline check.
    pub load_regions: EbpfRegionTable,
    /// Ranges for stores and atomics that miss the inline check.
    pub store_regions: EbpfRegionTable,
    /// Host addresses of objects whose fields share a check.
    pub locations: [u64; LOCATION_SLOTS],
}

macro_rules! offsets {
    ($($name:ident = $field:ident),* $(,)?) => {
        impl EbpfNativeState {
            $(
                #[doc = concat!("Byte offset of `", stringify!($field), "`.")]
                pub const $name: i32 = offset_of!(EbpfNativeState, $field) as i32;
            )*
        }
    };
}

offsets! {
    REGISTERS = registers,
    WINDOW = window,
    FRAME_TOP = frame_top,
    FRAME_BASE = frame_base,
    FRAME_LIMIT = frame_limit,
    BUDGET = budget,
    LOAD_BASE = load_base,
    LOAD_LIMIT = load_limit,
    HOST_BIAS = host_bias,
    STORE_BASE = store_base,
    STORE_LIMIT = store_limit,
    WINDOW_LOW = window_low,
    WINDOW_HIGH = window_high,
    RESULT = result,
    EXPECTED = expected,
    SCRATCH = scratch,
    STACK_BASE = stack_base,
    STACK_LIMIT = stack_limit,
    STACK_HOST = stack_host,
    HOST_STACK = host_stack,
    EXIT_REASON = exit_reason,
    EXIT_SITE = exit_site,
    MEMORY_CALLBACK = memory_callback,
    HELPER_CALLBACK = helper_callback,
    CALL_TABLE = call_table,
    RECENT_ROW = recent_row,
    RECENT = recent,
    SEGMENTS = segments,
    TEMPORARIES = temporaries,
    LOAD_REGIONS = load_regions,
    STORE_REGIONS = store_regions,
    LOCATIONS = locations,
}

impl EbpfNativeState {
    /// Byte offset of register `r<index>`.
    pub const fn register(index: u8) -> i32 {
        Self::REGISTERS + index as i32 * 8
    }

    /// Byte offset of temporary slot `index`.
    pub const fn temporary(index: u8) -> i32 {
        Self::TEMPORARIES + index as i32 * 8
    }

    /// Byte offset of location slot `index`.
    pub const fn location(index: u8) -> i32 {
        Self::LOCATIONS + index as i32 * 8
    }

    /// Byte offset of row `index` of the recent regions.
    pub const fn recent(index: u8) -> i32 {
        Self::RECENT + index as i32 * SEGMENT_ROW_BYTES as i32
    }
}

/// Bytes of one shadow call-stack record.
pub const CALL_FRAME_BYTES: i32 = size_of::<EbpfCallFrame>() as i32;

/// Offsets into [`EbpfCallFrame`]: `r6` to `r9`, `r10`, the return address.
pub const CALL_FRAME_REGISTERS: i32 = offset_of!(EbpfCallFrame, caller_saved_regs) as i32;
/// Offset of the saved frame pointer.
pub const CALL_FRAME_POINTER: i32 = offset_of!(EbpfCallFrame, frame_pointer) as i32;
/// Offset of the return address.
pub const CALL_FRAME_RETURN: i32 = offset_of!(EbpfCallFrame, return_pc) as i32;

const _: () = {
    assert!(size_of::<EbpfSegmentRow>() == SEGMENT_ROW_BYTES);
    assert!(EbpfNativeState::RECENT as usize % SEGMENT_ROW_BYTES == 0);
    // Pairs in all recent rows are in reach of the segment table.
    assert!(EbpfNativeState::SEGMENTS - EbpfNativeState::RECENT == 512);
    assert!(size_of::<EbpfRegionRow>() == REGION_ROW_BYTES);
    // The emitters address the rows right after the byte count.
    assert!(offset_of!(EbpfRegionTable, bytes) == 0);
    assert!(offset_of!(EbpfRegionTable, rows) == 8);
    assert!(size_of::<EbpfCallTarget>() == 16);
    assert!(CALL_TABLE_ENTRIES.is_power_of_two());
    // The AArch64 emitter moves the frame with three register pairs.
    assert!(CALL_FRAME_BYTES == 48);
    assert!(CALL_FRAME_REGISTERS == 0);
    assert!(CALL_FRAME_POINTER == 32);
    assert!(CALL_FRAME_RETURN == 40);
    // Unsigned scaled AArch64 offsets reach every field.
    assert!(size_of::<EbpfNativeState>() <= 4096 * 8);
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hot_fields_are_reachable_with_eight_bit_x86_displacements() {
        // The x86-64 emitter biases its state register by 128 bytes.
        for offset in [
            EbpfNativeState::register(10),
            EbpfNativeState::FRAME_TOP,
            EbpfNativeState::FRAME_BASE,
            EbpfNativeState::FRAME_LIMIT,
            EbpfNativeState::LOAD_BASE,
            EbpfNativeState::LOAD_LIMIT,
            EbpfNativeState::HOST_BIAS,
            EbpfNativeState::STORE_BASE,
            EbpfNativeState::STORE_LIMIT,
            EbpfNativeState::WINDOW_LOW,
            EbpfNativeState::WINDOW_HIGH,
            EbpfNativeState::SCRATCH,
        ] {
            assert!(i8::try_from(offset - 128).is_ok(), "offset {offset}");
            assert_eq!(offset % 8, 0);
        }
    }

    #[test]
    fn exit_reasons_round_trip() {
        for raw in 0..=16 {
            if let Some(reason) = EbpfExitReason::from_raw(raw) {
                assert_eq!(reason as u32, raw);
            }
        }
        assert_eq!(EbpfExitReason::from_raw(0), None);
        assert_eq!(EbpfExitReason::from_raw(9), Some(EbpfExitReason::Window));
        assert_eq!(EbpfExitReason::from_raw(10), None);
    }

    #[test]
    fn region_tables_hold_the_first_nonempty_rows() {
        let row = |guest_base, len| EbpfRegionRow {
            guest_base,
            len,
            host_base: 0,
        };
        assert_eq!(EbpfRegionTable::new([]).bytes, 0);
        let table = EbpfRegionTable::new([row(1, 0), row(2, 8), row(3, 1)]);
        assert_eq!(table.bytes, 2 * REGION_ROW_BYTES as u64);
        assert_eq!(table.rows[..2], [row(2, 8), row(3, 1)]);
        let full = EbpfRegionTable::new((1..100).map(|base| row(base, 1)));
        assert_eq!(full.bytes, (REGION_ROWS * REGION_ROW_BYTES) as u64);
        assert_eq!(full.rows[REGION_ROWS - 1], row(REGION_ROWS as u64, 1));
    }

    #[test]
    fn call_table_index_uses_the_slot_number() {
        assert_eq!(EbpfCallTarget::index(0), 0);
        assert_eq!(EbpfCallTarget::index(8), 1);
        assert_eq!(EbpfCallTarget::index(0x1_0000_0000), 0);
        assert_eq!(EbpfCallTarget::index(8 * CALL_TABLE_ENTRIES as u64 + 16), 2);
    }
}
