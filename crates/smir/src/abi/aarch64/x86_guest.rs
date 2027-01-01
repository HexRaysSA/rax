//! Register-state ABI of an x86-64 guest on an AArch64 host that does not fit
//! into [`Aarch64GuestRegs`].
//!
//! `Aarch64GuestRegs` holds RAX..R15 in `x[0..16]`, bits 127:0 of XMM0..XMM15 in
//! `v[0..32]`, the status flags and the host floating-point control state.
//! Everything else that vector, x87 and MMX code reads or writes lives in one
//! [`X86A64ExtState`]. It follows the registers in memory at the distance
//! [`X86A64ExtState::DISTANCE`], and `Aarch64GuestRegs::x86_ext_ptr` points to it.
//!
//! `Aarch64GuestRegs::load_fn` and `store_fn` get the address of the registers as
//! their first argument, like all other functions of the runtime, and not `ctx`.
//! Each of them takes over a value of RFLAGS.AC that native code has changed.
//!
//! The layout is fixed because native code addresses it by offset.

use super::Aarch64GuestRegs;
use crate::ir::context::X86X87State;
use crate::ir::ops::SmirOp;

/// Vector, opmask, MMX, x87, APX and control state of an x86-64 guest.
///
/// Fields up to `x87` are architectural state: the region runtime writes them
/// before it enters a region and reads them back after the region returns.
#[repr(C, align(16))]
#[derive(Clone, Debug)]
pub struct X86A64ExtState {
    /// Bits 255:128 of YMM0..YMM15.
    pub ymm_high: [[u64; 2]; 16],
    /// Bits 511:256 of ZMM0..ZMM15.
    pub zmm_high: [[u64; 4]; 16],
    /// All 512 bits of ZMM16..ZMM31.
    pub zmm_ext: [[u64; 8]; 16],
    /// Opmask registers K0..K7.
    pub k: [u64; 8],
    /// MMX registers MM0..MM7.
    pub mm: [u64; 8],
    /// APX general-purpose registers R16..R31.
    pub egpr: [u64; 16],
    /// MXCSR without the status flags that are still accumulating in the host
    /// FPSR. [`merge_mxcsr_status`] adds those.
    pub mxcsr: u32,
    /// x87 control word.
    pub fcw: u16,
    /// x87 status word with TOP in bits 13:11.
    pub fsw: u16,
    /// Two tag bits for each physical x87 register.
    pub ftw: u16,
    /// Last x87 opcode, 11 bits.
    pub fop: u16,
    reserved: u32,
    /// Last x87 instruction pointer.
    pub fip: u64,
    /// Last x87 data pointer.
    pub fdp: u64,
    /// Physical x87 registers R0..R7: the significand in the first word and the
    /// sign and exponent in bits 15:0 of the second word.
    pub x87: [[u64; 2]; 8],

    /// CR0, CR4, XCR0 and IA32_EFER at region entry. Helpers read them to check
    /// the conditions for #UD and #NM; native code never changes them.
    pub cr0: u64,
    pub cr4: u64,
    pub xcr0: u64,
    pub efer: u64,
    /// RFLAGS at region entry. The bits in [`STATUS_FLAGS`] are not valid,
    /// because they live in host registers. See [`rflags_from_regs`].
    pub rflags: u64,
    /// Current privilege level.
    pub cpl: u64,
    /// `FEATURE_*` bits of the guest CPU model.
    pub features: u64,

    /// [`X86A64OpHelper`] that executes one guest instruction on this state.
    pub op_helper_fn: u64,
    /// [`X86A64ReadBytes`] for guest memory reads of up to 64 bytes.
    pub read_bytes_fn: u64,
    /// [`X86A64WriteBytes`] for guest memory writes of up to 64 bytes.
    pub write_bytes_fn: u64,
    /// [`X86A64ProbeBytes`] that checks an access without performing it.
    pub probe_bytes_fn: u64,
    /// Not used by native code. The region runtime may keep a pointer here.
    pub runtime_context: u64,

    /// Transfer buffer between native code and the byte helpers.
    pub transfer: [u64; 8],
    /// Spill area for intermediate results of one native sequence.
    pub scratch: [[u64; 2]; 16],

    /// Bases of ES, CS, SS and DS. Code outside 64-bit mode adds them if one of
    /// them is not zero.
    pub segment_bases: [u64; 4],

    /// Address of [`X86A64EstimateTable`].
    pub estimate_table: u64,
    /// Aligns the next field to 16 bytes.
    padding: u64,

    /// Continuation of the spill area [`Self::scratch`].
    pub more_scratch: [[u64; 2]; 16],

    /// Table of [`X86A64JumpEntry`], through which regions continue in each other.
    pub jump_table: u64,
    /// Not zero while V0 to V15, FPCR and FPSR hold the vector state of the
    /// guest. Code without vector instructions leaves it there, until it calls
    /// the runtime or returns to it.
    pub vectors_live: u64,
    /// Not zero while this state and `Aarch64GuestRegs::v`, or host registers,
    /// hold the vector, x87 and MMX registers of the guest. Otherwise the runtime
    /// has them.
    pub vectors_active: u64,
    /// [`X86A64EnterVectors`] for a vector instruction that finds
    /// [`Self::vectors_active`] clear.
    pub enter_vectors_fn: u64,

    /// `RIGHT_*` bits of the system instructions that complete without an
    /// exception in the current mode. The interpreter runs the others.
    pub rights: u64,
    /// Count of retired instructions at which maskable interrupts are inhibited.
    /// STI sets it to the count behind itself if it sets IF.
    pub interrupt_shadow: u64,
    /// IA32_KERNEL_GS_BASE.
    pub kernel_gs_base: u64,
    /// CR2 and CR3, which only the runtime changes.
    pub cr2: u64,
    pub cr3: u64,
    /// Selectors of ES, CS, SS, DS, FS and GS. Native code changes those of CS and
    /// SS together with [`Self::entered`].
    pub selectors: [u16; 6],
    more_reserved: [u16; 6],

    /// [`X86A64FindRegion`] for a guest PC without an entry in
    /// [`Self::jump_table`].
    pub find_region_fn: u64,
    /// Where native code goes on after an interpreter call that has ended its
    /// region: the entry of another region, or 0 to return to the trampoline.
    pub continuation: u64,
    /// Table of [`X86A64ReturnEntry`] for calls and returns.
    pub return_table: u64,
    /// `read_tlb_ptr` and `write_tlb_ptr` for RFLAGS.AC = 0 and 1, which decides
    /// with CR4.SMAP what supervisor code can access. CLAC and STAC select one of
    /// the pairs and change `x86_flags_shadow`, where the runtime sees it.
    pub tlbs_by_ac: [[u64; 2]; 2],

    /// `CHANGE_*` bits of the instructions with which native code itself can
    /// change the privilege level now. The runtime executes the others.
    pub level_changes: u64,
    /// What native code has done last to change the privilege level or its
    /// segments since the runtime has seen them: one of the `ENTERED_*` values
    /// or 0. The runtime then takes over the level before it does anything else.
    pub entered: u64,
    /// Address of two bytes that are zero unless the next serializing
    /// instruction has to compare the code of the regions with the memory.
    pub unconfirmed_code_ptr: u64,
    /// IA32_LSTAR.
    pub syscall_entry: u64,
    /// The bits of RFLAGS that SYSCALL keeps, the complement of IA32_FMASK.
    pub syscall_flags: u64,
    /// The supervisor level and CPL 3.
    pub levels: [X86A64Level; 2],
    /// Returns with IRETQ that native code can execute.
    pub interrupt_returns: [X86A64InterruptReturn; Self::INTERRUPT_RETURNS],

    /// [`X86A64HostAddress`] for an operand that missed the fast TLB.
    pub host_address_fn: u64,

    /// IA32_TSC_AUX.
    pub tsc_aux: u64,
    /// Limit and base of the GDT and the IDT.
    pub descriptor_tables: [[u64; 2]; 2],
    /// DR0 to DR3, two unused elements, DR6 and DR7.
    pub debug_registers: [u64; 8],
    /// Selectors of the LDT and the task.
    pub system_selectors: [u16; 2],
    end_reserved: [u16; 2],
    /// Loads that expected a wrong distance between guest and host addresses since
    /// the runtime has cleared this count, see [`Aarch64GuestRegs::distances`].
    pub distance_mistakes: u64,
}

/// What native code needs at a privilege level. A SYSCALL, SYSRET or IRETQ copies
/// it to the fields of [`X86A64ExtState`] with the same names, which hold the
/// values of the current level.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct X86A64Level {
    pub jump_table: u64,
    pub return_table: u64,
    pub tlbs_by_ac: [[u64; 2]; 2],
    pub rights: u64,
    pub level_changes: u64,
    /// The selectors that SYSCALL or SYSRET loads for this level, CS in bits 15:0
    /// and SS in bits 31:16.
    pub selectors: u64,
}

impl X86A64Level {
    pub const SIZE: usize = 72;
    pub const JUMP_TABLE_OFFSET: usize = 0;
    pub const TLBS_BY_AC_OFFSET: usize = 16;
    pub const RIGHTS_OFFSET: usize = 48;
    pub const SELECTORS_OFFSET: usize = 64;
}

/// Segments that an IRETQ of supervisor code has loaded from the global
/// descriptor table.
///
/// Native code repeats the reads of the descriptors and leaves the instruction to
/// the runtime if they have changed. Both are in the same 4 KiB page.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct X86A64InterruptReturn {
    /// CS in bits 15:0 and SS in bits 31:16, or [`Self::NO_SELECTORS`]. Bit 0
    /// tells whether CPL 3 comes next.
    pub selectors: u64,
    /// Linear address of the descriptor for CS.
    pub code_address: u64,
    pub code_descriptor: u64,
    /// Distance in bytes from there to the descriptor for SS. It is 0 for a null
    /// selector, which has none.
    pub stack_distance: u64,
    pub stack_descriptor: u64,
    /// Value of [`X86A64ExtState::entered`] behind the return.
    pub entered: u64,
}

impl X86A64InterruptReturn {
    pub const SIZE: usize = 48;
    pub const CODE_ADDRESS_OFFSET: usize = 8;
    pub const CODE_DESCRIPTOR_OFFSET: usize = 16;
    pub const STACK_DISTANCE_OFFSET: usize = 24;
    pub const STACK_DESCRIPTOR_OFFSET: usize = 32;
    pub const ENTERED_OFFSET: usize = 40;
    /// Differs from the selectors of every return.
    pub const NO_SELECTORS: u64 = u64::MAX;
    /// Contents of an unused element.
    pub const NONE: Self = Self {
        selectors: Self::NO_SELECTORS,
        code_address: 0,
        code_descriptor: 0,
        stack_distance: 0,
        stack_descriptor: 0,
        entered: 0,
    };
}

/// Entry of the table at [`X86A64ExtState::jump_table`].
///
/// The low bits of a guest PC select an entry. Its host address is there or in
/// one of the [`Self::WAYS`] entries whose index differs only in bits 0 and 1.
/// Native code compares those whose index is that of the first one XOR 0, 1, 2
/// and 3.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct X86A64JumpEntry {
    pub guest_pc: u64,
    /// Where the region expects control from another one.
    pub host_address: u64,
}

impl X86A64JumpEntry {
    pub const SIZE: usize = 16;
    /// Number of index bits.
    pub const INDEX_BITS: u32 = 14;
    /// Entries of one table, which has the alignment of a group.
    pub const TABLE_SIZE: usize = 1 << Self::INDEX_BITS;
    /// Entries of a group. A region that native code does not find costs much
    /// more than the comparison with four entries, and with two of them, a few
    /// regions of a large program always replace each other.
    pub const WAYS: usize = 4;
}

const _: () = assert!(size_of::<X86A64JumpEntry>() == X86A64JumpEntry::SIZE);

/// Entry of the table at [`X86A64ExtState::return_table`]. A call writes one, and
/// the near return from the callee reads it.
///
/// The address of the stack slot with the return address selects an entry. It
/// counts only if its guest PC is the return address, so another call can replace
/// it. The host return instruction then goes to the code behind the host call, as
/// the branch prediction of the host expects.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct X86A64ReturnEntry {
    pub guest_pc: u64,
    /// Code behind the call, for control from any region.
    pub host_address: u64,
}

impl X86A64ReturnEntry {
    pub const SIZE: usize = 16;
    /// Lowest bit of the stack address that belongs to the index.
    pub const INDEX_SHIFT: u32 = 3;
    /// Number of index bits. The entries of the current calls stay different if
    /// their frames have 8 KiB together.
    pub const INDEX_BITS: u32 = 10;
    pub const TABLE_SIZE: usize = 1 << Self::INDEX_BITS;
}

const _: () = assert!(size_of::<X86A64ReturnEntry>() == X86A64ReturnEntry::SIZE);

/// Moves the vector state of the guest into `state` and its extension and sets
/// [`X86A64ExtState::vectors_active`].
pub type X86A64EnterVectors = unsafe extern "C" fn(state: *mut Aarch64GuestRegs);

/// Returns the host address at which the region at `guest_pc` expects control
/// from another region, or zero if the dispatcher has to continue.
/// [`X86A64ExtState::REGION_UNREADABLE`] means that the CPU cannot fetch the
/// instruction at `guest_pc`, so that the interpreter has to report the fault.
///
/// Of what belongs to the guest, `state` has only the count of retired
/// instructions in `x[27]`.
pub type X86A64FindRegion =
    unsafe extern "C" fn(state: *mut Aarch64GuestRegs, guest_pc: u64) -> u64;

/// Coefficients of the functions that approximate reciprocals, reciprocal square
/// roots and powers of two.
///
/// The first 128 words are linear functions, 64 for `VRCP14` and, from
/// [`X86A64ExtState::ESTIMATE_ROOT_ENTRY`] on, 64 for `VRSQRT14`. The index of an
/// entry consists of the highest fraction bits of the operand, six for the
/// reciprocal and five for the reciprocal square root, which has the lowest bit
/// of the biased exponent above them. The ten bits below the index are the
/// position p in the segment. Bits 9:0 of the entry are the slope s and bits
/// 28:10 the offset t. The significand of the result, with 16 fraction bits, is
/// (128 * t - s * (p - 512)) >> 9.
///
/// The other entries are quadratic functions of four words: the 64-bit integer a
/// and the signed 32-bit integers b and c. `VEXP2` has 64 of them from
/// [`X86A64ExtState::ESTIMATE_POWER_ENTRY`] on, `VRCP28` 256 from
/// [`X86A64ExtState::ESTIMATE_RECIPROCAL28_ENTRY`] on and `VRSQRT28` 512 from
/// [`X86A64ExtState::ESTIMATE_ROOT28_ENTRY`] on. The 22 bits p below the index are
/// the position in the segment, and a + b * p + c * (p * p >> 24) is the result
/// with 53 fraction bits.
pub type X86A64EstimateTable = [u32; X86A64ExtState::ESTIMATE_WORDS];

/// Executes one guest instruction with the semantics of the SMIR interpreter.
///
/// Native code calls it after it has published the general-purpose registers,
/// NZCV, the XMM registers, FPCR and FPSR into `state`.
///
/// The result is one of the `HELPER_*` values.
pub type X86A64OpHelper =
    unsafe extern "C" fn(state: *mut Aarch64GuestRegs, instruction: *const X86A64HelperOp) -> u64;

/// Reads `size` (1..=64) bytes at the guest linear address `address` into
/// `destination`. Returns non-zero on success. A failed read writes nothing.
pub type X86A64ReadBytes = unsafe extern "C" fn(
    state: *mut Aarch64GuestRegs,
    address: u64,
    destination: *mut u8,
    size: u64,
) -> u64;

/// Writes `size` (1..=64) bytes from `source` to the guest linear address
/// `address`. Returns non-zero on success. A failed write leaves guest memory
/// unchanged, also when only the second of two pages refuses the access.
pub type X86A64WriteBytes = unsafe extern "C" fn(
    state: *mut Aarch64GuestRegs,
    address: u64,
    source: *const u8,
    size: u64,
) -> u64;

/// Checks whether `size` bytes at `address` are accessible, for writing if
/// `write` is not zero. Returns non-zero on success.
pub type X86A64ProbeBytes =
    unsafe extern "C" fn(state: *mut Aarch64GuestRegs, address: u64, size: u64, write: u64) -> u64;

/// Returns the host address of `size` (1..=64) bytes at the guest linear address
/// `address` and lets the fast TLB have their page. Returns zero if native code
/// cannot access them directly. `access` is a set of `X86_HOST_ADDRESS_*` bits.
///
/// The page can become accessed and dirty, so nothing else may keep the
/// instruction from its access after this function has returned an address.
pub type X86A64HostAddress =
    unsafe extern "C" fn(state: *mut Aarch64GuestRegs, address: u64, size: u64, access: u64) -> u64;

/// Native code writes the operand of an [`X86A64HostAddress`] call.
pub const X86_HOST_ADDRESS_WRITE: u64 = 1 << 0;
/// The operand of an [`X86A64HostAddress`] call needs natural alignment.
pub const X86_HOST_ADDRESS_ALIGNED: u64 = 1 << 1;

/// The SMIR operations of one guest instruction that native code hands to
/// [`X86A64OpHelper`].
///
/// Native code embeds the address of this descriptor, so it must stay at the
/// same address for as long as the code can run.
#[derive(Clone, Debug)]
pub struct X86A64HelperOp {
    /// All operations of the instruction. Virtual registers have no meaning
    /// outside this list.
    pub ops: Box<[SmirOp]>,
    /// Bit n is set if an operation reads or partially writes ZMMn.
    pub vectors_read: u32,
    /// Bit n is set if an operation writes ZMMn.
    pub vectors_written: u32,
    /// An operation reads or writes the x87 environment and registers.
    pub x87: bool,
    /// Linear addresses have 32 bits, as outside 64-bit mode.
    pub linear32: bool,
}

impl Default for X86A64ExtState {
    fn default() -> Self {
        let mut state = Self {
            ymm_high: [[0; 2]; 16],
            zmm_high: [[0; 4]; 16],
            zmm_ext: [[0; 8]; 16],
            k: [0; 8],
            mm: [0; 8],
            egpr: [0; 16],
            mxcsr: MXCSR_RESET,
            fcw: 0,
            fsw: 0,
            ftw: 0,
            fop: 0,
            reserved: 0,
            fip: 0,
            fdp: 0,
            x87: [[0; 2]; 8],
            cr0: 1,
            cr4: 0,
            xcr0: 1,
            efer: 0,
            rflags: 0x202,
            cpl: 0,
            features: 0,
            op_helper_fn: 0,
            read_bytes_fn: 0,
            write_bytes_fn: 0,
            probe_bytes_fn: 0,
            runtime_context: 0,
            transfer: [0; 8],
            scratch: [[0; 2]; 16],
            segment_bases: [0; 4],
            estimate_table: 0,
            padding: 0,
            more_scratch: [[0; 2]; 16],
            jump_table: 0,
            vectors_live: 0,
            vectors_active: 0,
            enter_vectors_fn: 0,
            rights: 0,
            interrupt_shadow: u64::MAX,
            kernel_gs_base: 0,
            cr2: 0,
            cr3: 0,
            selectors: [0; 6],
            more_reserved: [0; 6],
            find_region_fn: 0,
            continuation: 0,
            return_table: 0,
            tlbs_by_ac: [[0; 2]; 2],
            level_changes: 0,
            entered: 0,
            unconfirmed_code_ptr: 0,
            syscall_entry: 0,
            syscall_flags: 0,
            levels: [X86A64Level::default(); 2],
            interrupt_returns: [X86A64InterruptReturn::NONE; Self::INTERRUPT_RETURNS],
            host_address_fn: 0,
            tsc_aux: 0,
            descriptor_tables: [[0; 2]; 2],
            debug_registers: [0; 8],
            system_selectors: [0; 2],
            end_reserved: [0; 2],
            distance_mistakes: 0,
        };
        state.set_x87(&X86X87State::default());
        state
    }
}

impl X86A64ExtState {
    /// Distance in bytes from [`Aarch64GuestRegs`] to this state. Native code
    /// addresses the fields relative to the registers.
    pub const DISTANCE: usize = size_of::<Aarch64GuestRegs>().next_multiple_of(align_of::<Self>());

    pub const YMM_HIGH_OFFSET: i32 = 0;
    pub const ZMM_HIGH_OFFSET: i32 = 256;
    pub const ZMM_EXT_OFFSET: i32 = 768;
    pub const K_OFFSET: i32 = 1792;
    pub const MM_OFFSET: i32 = 1856;
    pub const EGPR_OFFSET: i32 = 1920;
    pub const MXCSR_OFFSET: i32 = 2048;
    pub const FCW_OFFSET: i32 = 2052;
    pub const FSW_OFFSET: i32 = 2054;
    pub const FTW_OFFSET: i32 = 2056;
    pub const FOP_OFFSET: i32 = 2058;
    pub const FIP_OFFSET: i32 = 2064;
    pub const FDP_OFFSET: i32 = 2072;
    pub const X87_OFFSET: i32 = 2080;
    pub const CR0_OFFSET: i32 = 2208;
    pub const CR4_OFFSET: i32 = 2216;
    pub const XCR0_OFFSET: i32 = 2224;
    pub const EFER_OFFSET: i32 = 2232;
    pub const RFLAGS_OFFSET: i32 = 2240;
    pub const CPL_OFFSET: i32 = 2248;
    pub const FEATURES_OFFSET: i32 = 2256;
    pub const OP_HELPER_FN_OFFSET: i32 = 2264;
    pub const READ_BYTES_FN_OFFSET: i32 = 2272;
    pub const WRITE_BYTES_FN_OFFSET: i32 = 2280;
    pub const PROBE_BYTES_FN_OFFSET: i32 = 2288;
    pub const RUNTIME_CONTEXT_OFFSET: i32 = 2296;
    pub const TRANSFER_OFFSET: i32 = 2304;
    pub const SCRATCH_OFFSET: i32 = 2368;
    pub const SEGMENT_BASES_OFFSET: i32 = 2624;
    pub const ESTIMATE_TABLE_OFFSET: i32 = 2656;
    pub const MORE_SCRATCH_OFFSET: i32 = 2672;
    pub const JUMP_TABLE_OFFSET: i32 = 2928;
    pub const VECTORS_LIVE_OFFSET: i32 = 2936;
    pub const VECTORS_ACTIVE_OFFSET: i32 = 2944;
    pub const ENTER_VECTORS_FN_OFFSET: i32 = 2952;
    pub const RIGHTS_OFFSET: i32 = 2960;
    pub const INTERRUPT_SHADOW_OFFSET: i32 = 2968;
    pub const KERNEL_GS_BASE_OFFSET: i32 = 2976;
    pub const CR2_OFFSET: i32 = 2984;
    pub const CR3_OFFSET: i32 = 2992;
    pub const SELECTORS_OFFSET: i32 = 3000;
    pub const FIND_REGION_FN_OFFSET: i32 = 3024;
    pub const CONTINUATION_OFFSET: i32 = 3032;
    pub const RETURN_TABLE_OFFSET: i32 = 3040;
    pub const TLBS_BY_AC_OFFSET: i32 = 3048;
    pub const LEVEL_CHANGES_OFFSET: i32 = 3080;
    pub const ENTERED_OFFSET: i32 = 3088;
    pub const UNCONFIRMED_CODE_PTR_OFFSET: i32 = 3096;
    pub const SYSCALL_ENTRY_OFFSET: i32 = 3104;
    pub const SYSCALL_FLAGS_OFFSET: i32 = 3112;
    pub const LEVELS_OFFSET: i32 = 3120;
    pub const INTERRUPT_RETURNS_OFFSET: i32 = 3264;
    pub const HOST_ADDRESS_FN_OFFSET: i32 = 3408;
    pub const TSC_AUX_OFFSET: i32 = 3416;
    pub const DESCRIPTOR_TABLES_OFFSET: i32 = 3424;
    pub const DEBUG_REGISTERS_OFFSET: i32 = 3456;
    pub const SYSTEM_SELECTORS_OFFSET: i32 = 3520;
    pub const DISTANCE_MISTAKES_OFFSET: i32 = 3528;
    pub const SIZE: usize = 3536;

    /// Index of the supervisor level in [`Self::levels`].
    pub const SUPERVISOR: usize = 0;
    /// Index of CPL 3 in [`Self::levels`].
    pub const USER: usize = 1;
    /// Number of [`Self::interrupt_returns`].
    pub const INTERRUPT_RETURNS: usize = 3;

    /// SYSCALL at CPL 3.
    pub const CHANGE_SYSCALL: u64 = 1 << 0;
    /// SYSRET of supervisor code to 64-bit code.
    pub const CHANGE_SYSRET: u64 = 1 << 1;
    /// IRETQ of supervisor code, for the elements of
    /// [`Self::interrupt_returns`].
    pub const CHANGE_IRET: u64 = 1 << 2;

    /// Values of [`Self::entered`]. The element of [`Self::interrupt_returns`]
    /// with the index n has the value `ENTERED_BY_IRET + n`.
    pub const ENTERED_BY_SYSCALL: u64 = 1;
    pub const ENTERED_BY_SYSRET: u64 = 2;
    pub const ENTERED_BY_IRET: u64 = 3;

    /// CLI, STI and POPF change IF.
    pub const RIGHT_INTERRUPT_FLAG: u64 = 1 << 0;
    /// Control registers are readable.
    pub const RIGHT_READ_CONTROL: u64 = 1 << 1;
    /// SWAPGS exchanges the bases.
    pub const RIGHT_SWAPGS: u64 = 1 << 2;
    /// The FSGSBASE instructions are enabled.
    pub const RIGHT_FSGSBASE: u64 = 1 << 3;
    /// CLAC and STAC change AC.
    pub const RIGHT_ALIGNMENT_CHECK: u64 = 1 << 4;
    /// PUSHF and POPF of 16-bit code transfer the flags themselves. In
    /// virtual-8086 mode they need an IOPL of 3 for that.
    pub const RIGHT_STACK_FLAGS: u64 = 1 << 5;
    /// MONITOR and MWAIT are available.
    pub const RIGHT_MONITOR: u64 = 1 << 6;
    /// SGDT, SIDT and SMSW are available, which CR4.UMIP can deny to programs.
    pub const RIGHT_STORE_SYSTEM: u64 = 1 << 7;
    /// SLDT and STR are available. Real mode and virtual-8086 mode have neither.
    pub const RIGHT_STORE_SELECTOR: u64 = 1 << 8;
    /// Debug registers are readable. DR4 and DR5 also depend on CR4.DE.
    pub const RIGHT_READ_DEBUG: u64 = 1 << 9;
    /// UMWAIT and TPAUSE are available, which CR4.TSD can deny to programs.
    pub const RIGHT_WAIT: u64 = 1 << 10;
    /// XGETBV is available because CR4.OSXSAVE is set.
    pub const RIGHT_READ_EXTENDED_CONTROL: u64 = 1 << 11;

    /// Result of [`X86A64FindRegion`] for a guest PC without readable code. It
    /// is not the address of an A64 instruction.
    pub const REGION_UNREADABLE: u64 = 1;

    /// Index of the first word for `VRSQRT14` in [`X86A64EstimateTable`].
    pub const ESTIMATE_ROOT_ENTRY: usize = 64;
    /// Index of the first word for `VEXP2`.
    pub const ESTIMATE_POWER_ENTRY: usize = 128;
    /// Index of the first word for `VRCP28`.
    pub const ESTIMATE_RECIPROCAL28_ENTRY: usize = Self::ESTIMATE_POWER_ENTRY + 4 * 64;
    /// Index of the first word for `VRSQRT28`.
    pub const ESTIMATE_ROOT28_ENTRY: usize = Self::ESTIMATE_RECIPROCAL28_ENTRY + 4 * 256;
    /// Number of words of the table.
    pub const ESTIMATE_WORDS: usize = Self::ESTIMATE_ROOT28_ENTRY + 4 * 512;

    /// The guest CPU model has AMD SSE4A.
    pub const FEATURE_SSE4A: u64 = 1 << 0;
    /// The guest CPU model has AMD XOP.
    pub const FEATURE_XOP: u64 = 1 << 1;
    /// The guest CPU model has AMD TBM.
    pub const FEATURE_TBM: u64 = 1 << 2;
    /// The guest CPU model has Intel APX.
    pub const FEATURE_APX: u64 = 1 << 3;

    /// The helper executed nothing. The region must exit at the start of the
    /// guest instruction so that the direct interpreter runs it.
    pub const HELPER_EXIT: u64 = 0;
    /// The instruction is complete and its results are in the state.
    pub const HELPER_DONE: u64 = 1;

    /// Read one 512-bit register. `v` is `Aarch64GuestRegs::v`.
    pub fn zmm(&self, v: &[u64; 64], index: usize) -> [u64; 8] {
        if index >= 16 {
            return self.zmm_ext[index - 16];
        }
        let mut value = [0; 8];
        value[..2].copy_from_slice(&v[2 * index..2 * index + 2]);
        value[2..4].copy_from_slice(&self.ymm_high[index]);
        value[4..].copy_from_slice(&self.zmm_high[index]);
        value
    }

    /// Write one 512-bit register. `v` is `Aarch64GuestRegs::v`.
    pub fn set_zmm(&mut self, v: &mut [u64; 64], index: usize, value: [u64; 8]) {
        if index >= 16 {
            self.zmm_ext[index - 16] = value;
            return;
        }
        v[2 * index..2 * index + 2].copy_from_slice(&value[..2]);
        self.ymm_high[index].copy_from_slice(&value[2..4]);
        self.zmm_high[index].copy_from_slice(&value[4..]);
    }

    /// Copy the x87 environment and registers from the SMIR register file.
    pub fn set_x87(&mut self, state: &X86X87State) {
        self.fcw = state.control_word;
        self.fsw = state.status_word;
        self.ftw = state.tag_word;
        self.fop = state.last_opcode;
        self.fip = state.instr_ptr;
        self.fdp = state.data_ptr;
        for (slot, bytes) in self.x87.iter_mut().zip(&state.regs) {
            let (significand, exponent) = bytes.split_at(8);
            slot[0] = u64::from_le_bytes(significand.try_into().expect("eight bytes"));
            slot[1] = u64::from(u16::from_le_bytes([exponent[0], exponent[1]]));
        }
    }

    /// Copy the x87 environment and registers to the SMIR register file.
    pub fn x87_state(&self) -> X86X87State {
        let mut regs = [[0; 10]; 8];
        for (bytes, slot) in regs.iter_mut().zip(&self.x87) {
            bytes[..8].copy_from_slice(&slot[0].to_le_bytes());
            bytes[8..].copy_from_slice(&(slot[1] as u16).to_le_bytes());
        }
        X86X87State {
            control_word: self.fcw,
            status_word: self.fsw,
            tag_word: self.ftw,
            data_ptr: self.fdp,
            instr_ptr: self.fip,
            last_opcode: self.fop,
            regs,
        }
    }
}

const RFLAGS_CF: u64 = 1 << 0;
const RFLAGS_PF: u64 = 1 << 2;
const RFLAGS_AF: u64 = 1 << 4;
const RFLAGS_ZF: u64 = 1 << 6;
const RFLAGS_SF: u64 = 1 << 7;
const RFLAGS_OF: u64 = 1 << 11;

/// The flags whose homes native code changes.
pub const STATUS_FLAGS: u64 = RFLAGS_CF | RFLAGS_PF | RFLAGS_AF | RFLAGS_ZF | RFLAGS_SF | RFLAGS_OF;

/// Element of `Aarch64GuestRegs::x` with AF in bit 4.
pub const AF_REGISTER: usize = 23;
/// Element of `Aarch64GuestRegs::x` whose low byte has even parity if PF is set.
pub const PF_REGISTER: usize = 24;

/// RFLAGS of the guest while a region runs: SF, ZF, CF and OF from NZCV, where C
/// equals CF, and PF and AF from their registers. The other bits come from
/// `rest`.
pub const fn rflags_from_regs(regs: &Aarch64GuestRegs, rest: u64) -> u64 {
    let nzcv = regs.nzcv;
    let host = (((nzcv >> 31) & 1) << 7)
        | (((nzcv >> 30) & 1) << 6)
        | ((nzcv >> 29) & 1)
        | (((nzcv >> 28) & 1) << 11);
    let odd_parity = (regs.x[PF_REGISTER] as u8).count_ones() & 1;
    let parity = if odd_parity == 0 { RFLAGS_PF } else { 0 };
    let auxiliary = regs.x[AF_REGISTER] & RFLAGS_AF;
    host | parity | auxiliary | (rest & !STATUS_FLAGS)
}

/// Reverse of [`rflags_from_regs`] for the bits that native code tracks.
pub const fn set_regs_rflags(regs: &mut Aarch64GuestRegs, rflags: u64) {
    let nzcv = (((rflags >> 7) & 1) << 31)
        | (((rflags >> 6) & 1) << 30)
        | ((rflags & 1) << 29)
        | (((rflags >> 11) & 1) << 28);
    regs.nzcv = nzcv;
    regs.x[AF_REGISTER] = rflags & RFLAGS_AF;
    // Region code relies on a low nibble that is neither 0 nor 15.
    regs.x[PF_REGISTER] = if rflags & RFLAGS_PF != 0 { 3 } else { 1 };
}

/// MXCSR after reset: all exceptions masked, round to nearest.
pub const MXCSR_RESET: u32 = 0x1f80;

const MXCSR_DAZ: u32 = 1 << 6;
const MXCSR_MASKS: u32 = 0x1f80;
const MXCSR_FTZ: u32 = 1 << 15;

pub(crate) const FPCR_FIZ: u64 = 1 << 0;
const FPCR_AH: u64 = 1 << 1;
const FPCR_NEP: u64 = 1 << 2;
pub(crate) const FPCR_FZ: u64 = 1 << 24;

/// Whether every SIMD floating-point exception is masked. Native arithmetic is
/// only exact in that case, because it reports status after the fact.
pub const fn mxcsr_all_masked(mxcsr: u32) -> bool {
    mxcsr & MXCSR_MASKS == MXCSR_MASKS
}

/// Host FPCR for native arithmetic under `mxcsr`.
///
/// With FEAT_AFP, `FPCR.AH` selects the x86 rules for NaN operands, the sign of
/// the default NaN, tininess and MIN/MAX, `FPCR.FIZ` is DAZ and `FPCR.FZ` is
/// FTZ. `FPCR.NEP` makes scalar instructions keep the upper lanes of a register
/// as `ADDSD` does. Without FEAT_AFP the host has no separate input and output
/// flushing, so native code keeps both off and sends the affected operands to a
/// helper.
pub const fn mxcsr_to_fpcr(mxcsr: u32, afp: bool) -> u64 {
    // MXCSR.RC is 00 nearest, 01 down, 10 up, 11 zero. FPCR.RMode is 00 nearest,
    // 01 up, 10 down, 11 zero.
    let down = (mxcsr as u64 >> 13) & 1;
    let up = (mxcsr as u64 >> 14) & 1;
    let mut fpcr = (up << 22) | (down << 23);
    if afp {
        fpcr |= FPCR_AH | FPCR_NEP;
        if mxcsr & MXCSR_DAZ != 0 {
            fpcr |= FPCR_FIZ;
        }
        if mxcsr & MXCSR_FTZ != 0 {
            fpcr |= FPCR_FZ;
        }
    }
    fpcr
}

/// MXCSR status flags for the cumulative flags in a host FPSR.
pub const fn fpsr_to_mxcsr_status(fpsr: u64) -> u32 {
    let fpsr = fpsr as u32;
    let invalid = fpsr & 1;
    let zero_divide = (fpsr >> 1) & 1;
    let overflow = (fpsr >> 2) & 1;
    let underflow = (fpsr >> 3) & 1;
    let inexact = (fpsr >> 4) & 1;
    let denormal = (fpsr >> 7) & 1;
    invalid
        | (denormal << 1)
        | (zero_divide << 2)
        | (overflow << 3)
        | (underflow << 4)
        | (inexact << 5)
}

/// Move the status that accumulated in the host FPSR into MXCSR.
pub fn merge_mxcsr_status(regs: &mut Aarch64GuestRegs, ext: &mut X86A64ExtState) {
    ext.mxcsr |= fpsr_to_mxcsr_status(regs.fpsr);
    regs.fpsr = 0;
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{align_of, offset_of, size_of};

    #[test]
    fn ext_state_layout_matches_native_offsets() {
        macro_rules! check {
            ($($field:ident => $offset:ident),+ $(,)?) => {
                $(assert_eq!(
                    offset_of!(X86A64ExtState, $field) as i32,
                    X86A64ExtState::$offset,
                    stringify!($field),
                );)+
            };
        }
        check!(
            ymm_high => YMM_HIGH_OFFSET,
            zmm_high => ZMM_HIGH_OFFSET,
            zmm_ext => ZMM_EXT_OFFSET,
            k => K_OFFSET,
            mm => MM_OFFSET,
            egpr => EGPR_OFFSET,
            mxcsr => MXCSR_OFFSET,
            fcw => FCW_OFFSET,
            fsw => FSW_OFFSET,
            ftw => FTW_OFFSET,
            fop => FOP_OFFSET,
            fip => FIP_OFFSET,
            fdp => FDP_OFFSET,
            x87 => X87_OFFSET,
            cr0 => CR0_OFFSET,
            cr4 => CR4_OFFSET,
            xcr0 => XCR0_OFFSET,
            efer => EFER_OFFSET,
            rflags => RFLAGS_OFFSET,
            cpl => CPL_OFFSET,
            features => FEATURES_OFFSET,
            op_helper_fn => OP_HELPER_FN_OFFSET,
            read_bytes_fn => READ_BYTES_FN_OFFSET,
            write_bytes_fn => WRITE_BYTES_FN_OFFSET,
            probe_bytes_fn => PROBE_BYTES_FN_OFFSET,
            runtime_context => RUNTIME_CONTEXT_OFFSET,
            transfer => TRANSFER_OFFSET,
            scratch => SCRATCH_OFFSET,
            segment_bases => SEGMENT_BASES_OFFSET,
            estimate_table => ESTIMATE_TABLE_OFFSET,
            more_scratch => MORE_SCRATCH_OFFSET,
            jump_table => JUMP_TABLE_OFFSET,
            vectors_live => VECTORS_LIVE_OFFSET,
            vectors_active => VECTORS_ACTIVE_OFFSET,
            enter_vectors_fn => ENTER_VECTORS_FN_OFFSET,
            rights => RIGHTS_OFFSET,
            interrupt_shadow => INTERRUPT_SHADOW_OFFSET,
            kernel_gs_base => KERNEL_GS_BASE_OFFSET,
            cr2 => CR2_OFFSET,
            cr3 => CR3_OFFSET,
            selectors => SELECTORS_OFFSET,
            find_region_fn => FIND_REGION_FN_OFFSET,
            continuation => CONTINUATION_OFFSET,
            return_table => RETURN_TABLE_OFFSET,
            tlbs_by_ac => TLBS_BY_AC_OFFSET,
            level_changes => LEVEL_CHANGES_OFFSET,
            entered => ENTERED_OFFSET,
            unconfirmed_code_ptr => UNCONFIRMED_CODE_PTR_OFFSET,
            syscall_entry => SYSCALL_ENTRY_OFFSET,
            syscall_flags => SYSCALL_FLAGS_OFFSET,
            levels => LEVELS_OFFSET,
            interrupt_returns => INTERRUPT_RETURNS_OFFSET,
            host_address_fn => HOST_ADDRESS_FN_OFFSET,
            tsc_aux => TSC_AUX_OFFSET,
            descriptor_tables => DESCRIPTOR_TABLES_OFFSET,
            debug_registers => DEBUG_REGISTERS_OFFSET,
            system_selectors => SYSTEM_SELECTORS_OFFSET,
            distance_mistakes => DISTANCE_MISTAKES_OFFSET,
        );
        assert_eq!(size_of::<X86A64ExtState>(), X86A64ExtState::SIZE);
        assert_eq!(align_of::<X86A64ExtState>(), 16);
        // Native code loads 16-byte pieces with scaled offsets.
        for offset in [
            X86A64ExtState::YMM_HIGH_OFFSET,
            X86A64ExtState::ZMM_HIGH_OFFSET,
            X86A64ExtState::ZMM_EXT_OFFSET,
            X86A64ExtState::X87_OFFSET,
            X86A64ExtState::TRANSFER_OFFSET,
            X86A64ExtState::SCRATCH_OFFSET,
            X86A64ExtState::MORE_SCRATCH_OFFSET,
        ] {
            assert_eq!(offset % 16, 0);
        }
    }

    #[test]
    fn records_of_privilege_levels_match_native_offsets() {
        assert_eq!(size_of::<X86A64Level>(), X86A64Level::SIZE);
        assert_eq!(
            offset_of!(X86A64Level, jump_table),
            X86A64Level::JUMP_TABLE_OFFSET
        );
        // Native code loads neighbors as pairs.
        assert_eq!(
            offset_of!(X86A64Level, return_table),
            X86A64Level::JUMP_TABLE_OFFSET + 8
        );
        assert_eq!(
            offset_of!(X86A64Level, tlbs_by_ac),
            X86A64Level::TLBS_BY_AC_OFFSET
        );
        assert_eq!(offset_of!(X86A64Level, rights), X86A64Level::RIGHTS_OFFSET);
        assert_eq!(
            offset_of!(X86A64Level, level_changes),
            X86A64Level::RIGHTS_OFFSET + 8
        );
        assert_eq!(
            offset_of!(X86A64Level, selectors),
            X86A64Level::SELECTORS_OFFSET
        );

        assert_eq!(
            size_of::<X86A64InterruptReturn>(),
            X86A64InterruptReturn::SIZE
        );
        assert_eq!(offset_of!(X86A64InterruptReturn, selectors), 0);
        assert_eq!(
            [
                offset_of!(X86A64InterruptReturn, code_address),
                offset_of!(X86A64InterruptReturn, code_descriptor),
                offset_of!(X86A64InterruptReturn, stack_distance),
                offset_of!(X86A64InterruptReturn, stack_descriptor),
                offset_of!(X86A64InterruptReturn, entered),
            ],
            [
                X86A64InterruptReturn::CODE_ADDRESS_OFFSET,
                X86A64InterruptReturn::CODE_DESCRIPTOR_OFFSET,
                X86A64InterruptReturn::STACK_DISTANCE_OFFSET,
                X86A64InterruptReturn::STACK_DESCRIPTOR_OFFSET,
                X86A64InterruptReturn::ENTERED_OFFSET,
            ]
        );
    }

    #[test]
    fn zmm_accessors_split_registers_over_both_structures() {
        let mut v = [0; 64];
        let mut ext = X86A64ExtState::default();
        for index in 0..32 {
            let value = core::array::from_fn(|word| (index * 16 + word) as u64);
            ext.set_zmm(&mut v, index, value);
        }
        for index in 0..32 {
            let value: [u64; 8] = core::array::from_fn(|word| (index * 16 + word) as u64);
            assert_eq!(ext.zmm(&v, index), value);
        }
        assert_eq!(v[6..8], [3 * 16, 3 * 16 + 1]);
        assert_eq!(ext.ymm_high[3], [3 * 16 + 2, 3 * 16 + 3]);
        assert_eq!(ext.zmm_high[3][0], 3 * 16 + 4);
        assert_eq!(ext.zmm_ext[1][7], 17 * 16 + 7);
        assert_eq!(v[32..], [0; 32]);
    }

    #[test]
    fn x87_registers_keep_all_eighty_bits() {
        let mut state = X86X87State {
            control_word: 0x027f,
            status_word: 0x3801,
            tag_word: 0x1234,
            data_ptr: 0x1122_3344_5566_7788,
            instr_ptr: 0x99aa_bbcc_ddee_ff00,
            last_opcode: 0x07ff,
            ..Default::default()
        };
        for (index, register) in state.regs.iter_mut().enumerate() {
            *register = core::array::from_fn(|byte| (index * 10 + byte) as u8 | 0x80);
        }
        let mut ext = X86A64ExtState::default();
        assert_eq!(ext.x87_state(), X86X87State::default());
        ext.set_x87(&state);
        assert_eq!(ext.x87_state(), state);
    }

    #[test]
    fn control_word_mapping_covers_every_rounding_and_flush_mode() {
        for (rc, rmode) in [(0b00, 0b00), (0b01, 0b10), (0b10, 0b01), (0b11, 0b11)] {
            let mxcsr = MXCSR_RESET | (rc << 13);
            assert_eq!(mxcsr_to_fpcr(mxcsr, false), u64::from(rmode as u32) << 22);
            assert_eq!(
                mxcsr_to_fpcr(mxcsr, true),
                (u64::from(rmode as u32) << 22) | 0b110
            );
        }
        let flushing = MXCSR_RESET | MXCSR_DAZ | MXCSR_FTZ;
        assert_eq!(mxcsr_to_fpcr(flushing, true), (1 << 24) | 0b111);
        assert_eq!(mxcsr_to_fpcr(flushing, false), 0);
    }

    #[test]
    fn flags_round_trip_through_host_registers() {
        let mut regs = Aarch64GuestRegs::default();
        for bits in 0..64u64 {
            let positions = [0, 2, 4, 6, 7, 11];
            let rflags = positions.iter().enumerate().fold(0, |value, (index, bit)| {
                value | (((bits >> index) & 1) << bit)
            });
            set_regs_rflags(&mut regs, rflags);
            assert_eq!(rflags_from_regs(&regs, 0x4_0202), rflags | 0x4_0202);
        }
        set_regs_rflags(&mut regs, RFLAGS_CF);
        assert_eq!(regs.nzcv, 1 << 29);
    }

    #[test]
    fn status_mapping_is_one_to_one() {
        for (host, guest) in [(0, 0), (1, 2), (2, 3), (3, 4), (4, 5), (7, 1)] {
            assert_eq!(fpsr_to_mxcsr_status(1 << host), 1 << guest);
        }
        assert_eq!(fpsr_to_mxcsr_status(!0x9f), 0);
        let mut regs = Aarch64GuestRegs {
            fpsr: 0x11,
            ..Default::default()
        };
        let mut ext = X86A64ExtState::default();
        merge_mxcsr_status(&mut regs, &mut ext);
        assert_eq!((ext.mxcsr, regs.fpsr), (MXCSR_RESET | 0x21, 0));
        assert!(mxcsr_all_masked(ext.mxcsr));
        assert!(!mxcsr_all_masked(ext.mxcsr & !0x80));
    }
}
