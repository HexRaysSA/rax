//! Native execution and interpretation of one lifted instruction on equal state.

use std::cell::Cell;
use std::mem::offset_of;

use rax_smir::abi::aarch64::x86_guest::{
    X86A64ExtState, X86A64HelperOp, merge_mxcsr_status, mxcsr_to_fpcr, rflags_from_regs,
    set_regs_rflags,
};
use rax_smir::abi::aarch64::{A64_FAST_TLB_SIZE, A64FastTlbEntry, Aarch64GuestRegs};
use rax_smir::ir::context::{X86RegState, X86X87State};
use rax_smir::ir::flags::{FlagSet, MaterializedFlags};
use rax_smir::ir::memory::{FlatMemory, MemoryReader};
use rax_smir::ir::ops::{OpKind, SmirOp, X86X87ControlKind};
use rax_smir::lower::aarch64::{Aarch64Lowerer, X86SimdStats, host_has_afp};
use rax_smir::lower::{LowerError, SmirLowerer};
use rax_smir::runtime::ExecMem;

use super::super::x86_aarch64_op_helper;
use super::encodings::{PC, Rng};
use crate::context::{ArchRegState, SmirContext};
use crate::interpret::SmirInterpreter;
use crate::runtime::X86_ESTIMATE_TABLE;

/// Guest address and size of the test memory.
pub(super) const MEMORY_BASE: u64 = 0x1_0000;
pub(super) const MEMORY_SIZE: usize = 0x3000;

/// CR0 with PG, AM, WP, NE, ET, MP and PE.
const CR0: u64 = 0x8005_0033;
pub(super) const CR0_MP: u64 = 1 << 1;
pub(super) const CR0_EM: u64 = 1 << 2;
pub(super) const CR0_TS: u64 = 1 << 3;
/// An unmasked x87 exception is pending.
pub(super) const FSW_ES: u16 = 1 << 7;

/// Lowering configuration of one test run.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Config {
    pub(super) helper_only: bool,
    pub(super) without_afp: bool,
    pub(super) exact_fp: bool,
    /// Code outside 64-bit mode.
    pub(super) mode32: bool,
    /// Flags that nothing reads behind the instruction.
    pub(super) dead_flags: FlagSet,
}

/// The architectural state that instructions of this module can change, and the
/// segment bases that they use.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct GuestState {
    /// Bases of ES, CS, SS, DS, FS and GS.
    pub(super) segment_bases: [u64; 6],
    pub(super) gpr: [u64; 32],
    pub(super) rflags: u64,
    pub(super) zmm: [[u64; 8]; 32],
    pub(super) k: [u64; 8],
    pub(super) mm: [u64; 8],
    pub(super) mxcsr: u32,
    pub(super) cr0: u64,
    pub(super) x87: X86X87State,
    pub(super) memory: Vec<u8>,
}

/// Outcome of an instruction.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Outcome {
    Completed(Box<GuestState>),
    /// The instruction must run again in the direct interpreter.
    Exited(Box<GuestState>),
}

fn random_vector(rng: &mut Rng) -> [u64; 8] {
    const HALF: [u16; 12] = [
        0, 0x8000, 0x3c00, 0xbc00, 0x7c00, 0xfc00, 0x7e01, 0xfd01, 0x0001, 0x83ff, 0x7bff, 0x0400,
    ];
    const SINGLE: [u32; 20] = [
        0,
        0x8000_0000,
        0x3f80_0000,
        0xbf80_0000,
        0x7f80_0000,
        0xff80_0000,
        0x7fc0_1234,
        0xffc0_0001,
        0x7f80_0001,
        0xffa0_5678,
        0x0000_0001,
        0x807f_ffff,
        0x0080_0000,
        0x7f7f_ffff,
        0x4f00_0000,
        0xcf00_0000,
        0x4eff_ffff,
        0x3f00_0000,
        0x3fc0_0000,
        0x3400_0000,
    ];
    const DOUBLE: [u64; 20] = [
        0,
        0x8000_0000_0000_0000,
        0x3ff0_0000_0000_0000,
        0xbff0_0000_0000_0000,
        0x7ff0_0000_0000_0000,
        0xfff0_0000_0000_0000,
        0x7ff8_0000_0000_1234,
        0xfff8_0000_0000_0001,
        0x7ff0_0000_0000_0001,
        0xfff4_0000_0000_5678,
        0x0000_0000_0000_0001,
        0x800f_ffff_ffff_ffff,
        0x0010_0000_0000_0000,
        0x7fef_ffff_ffff_ffff,
        0x41e0_0000_0000_0000,
        0xc1e0_0000_0020_0000,
        0x43e0_0000_0000_0000,
        0x3fe0_0000_0000_0000,
        0x3ff8_0000_0000_0000,
        0x36a0_0000_0000_0000,
    ];
    let style = rng.below(10);
    std::array::from_fn(|_| match style {
        0 => {
            u64::from(HALF[rng.below(12) as usize]) * 0x0001_0001_0001_0001 ^ (rng.next() & 0x8000)
        }
        1..=2 => {
            let mut lane = || {
                if rng.one_in(4) {
                    rng.next() as u32
                } else {
                    SINGLE[rng.below(20) as usize]
                }
            };
            u64::from(lane()) | (u64::from(lane()) << 32)
        }
        3..=4 => {
            if rng.one_in(4) {
                rng.next()
            } else {
                DOUBLE[rng.below(20) as usize]
            }
        }
        // Ordinary finite numbers of both widths.
        5 => {
            let mut lane = || {
                let exponent = 118 + rng.below(20) as u32;
                (rng.next() as u32 & 0x807f_ffff) | (exponent << 23)
            };
            u64::from(lane()) | (u64::from(lane()) << 32)
        }
        6 => (rng.next() & 0x800f_ffff_ffff_ffff) | ((1010 + rng.below(28)) << 52),
        // Small integers, which are also in-range gather indexes.
        7 => {
            let mut lane = || rng.below(64) as u32;
            u64::from(lane()) | (u64::from(lane()) << 32)
        }
        8 => rng.next() & 0x3f3f_3f3f_3f3f_3f3f,
        _ => rng.next(),
    })
}

impl GuestState {
    pub(super) fn random(rng: &mut Rng) -> Self {
        let mut gpr: [u64; 32] = std::array::from_fn(|_| rng.next());
        let center = MEMORY_BASE + 0x1000;
        let mut pointer = |spread: u64| {
            let offset = rng.below(spread);
            if rng.one_in(4) {
                center + offset
            } else {
                center + (offset & !63) + 8 * rng.below(2)
            }
        };
        gpr[3] = pointer(0xf00);
        // MASKMOVDQU and string compare lengths.
        gpr[7] = pointer(0x1000);
        if rng.one_in(8) {
            // Out of the test memory, or close to its end.
            gpr[3] = MEMORY_BASE + MEMORY_SIZE as u64 - rng.below(80);
        }
        gpr[14] = rng.below(16);
        if rng.one_in(2) {
            gpr[0] = rng.below(40).wrapping_sub(20);
            gpr[2] = rng.below(40).wrapping_sub(20);
        }
        let mut mxcsr = 0x1f80 | (rng.next() as u32 & 0x603f);
        if rng.one_in(3) {
            mxcsr |= rng.next() as u32 & 0x8040;
        }
        let mut cr0 = CR0;
        if rng.one_in(24) {
            cr0 |= if rng.one_in(2) { CR0_TS } else { CR0_EM };
        }
        let mut x87 = X86X87State {
            control_word: 0x037f,
            status_word: rng.next() as u16 & 0x7f40,
            tag_word: 0,
            ..Default::default()
        };
        match rng.below(8) {
            // Precision of 53 bits, as Windows sets it for 32-bit programs.
            0 | 1 => x87.control_word = 0x027f,
            2 => x87.control_word = rng.next() as u16 & 0x0f3f | 0x40,
            3 => x87.control_word |= rng.next() as u16 & 0x0c00,
            _ => {}
        }
        if rng.one_in(16) {
            x87.status_word |= FSW_ES;
        }
        // Half of the states have room for a push.
        let empty = match rng.below(4) {
            0 => rng.next() as u8,
            1 | 2 => 1 << ((x87.status_word >> 11).wrapping_sub(1) & 7),
            _ => 0,
        };
        let near = 0x3fff - 40 + rng.below(80) as u16;
        for (index, register) in x87.regs.iter_mut().enumerate() {
            let value = random_vector(rng)[0];
            let exponent = if rng.one_in(4) {
                let special = [0, 0x3fff, 0xbfff, 0x7fff, 0xffff, 0x8000, 0x4000, 0x401e];
                special[rng.below(8) as usize]
            } else {
                let distance = if rng.one_in(2) { 4 } else { 80 };
                (near + rng.below(distance) as u16) | (rng.next() as u16 & 0x8000)
            };
            let mut significand = value | (u64::from(exponent & 0x7fff != 0) << 63);
            if rng.one_in(4) {
                significand = if exponent & 0x7fff == 0 { 0 } else { 1 << 63 };
            }
            register[..8].copy_from_slice(&significand.to_le_bytes());
            register[8..].copy_from_slice(&exponent.to_le_bytes());
            let tag = if empty & (1 << index) != 0 {
                3
            } else if exponent & 0x7fff == 0x7fff {
                2
            } else if exponent & 0x7fff == 0 {
                if significand == 0 { 1 } else { 2 }
            } else {
                0
            };
            x87.tag_word |= tag << (2 * index);
        }
        let mut memory = vec![0; MEMORY_SIZE];
        for chunk in memory.chunks_exact_mut(64) {
            for (bytes, word) in chunk.chunks_exact_mut(8).zip(random_vector(rng)) {
                bytes.copy_from_slice(&word.to_le_bytes());
            }
        }
        Self {
            segment_bases: [0; 6],
            gpr,
            rflags: 0x202 | (rng.next() & 0xcd5),
            zmm: std::array::from_fn(|_| random_vector(rng)),
            k: std::array::from_fn(|_| match rng.below(4) {
                0 => 0,
                1 => u64::MAX,
                _ => rng.next(),
            }),
            mm: std::array::from_fn(|_| random_vector(rng)[0]),
            mxcsr,
            cr0,
            x87,
            memory,
        }
    }

    fn to_context(&self) -> SmirContext {
        let mut context = SmirContext::new_x86_64();
        context.pc = PC;
        context.flags.materialized = MaterializedFlags::from_rflags(self.rflags);
        let ArchRegState::X86_64(x86) = &mut context.arch_regs else {
            unreachable!("the context is an x86-64 context");
        };
        x86.gpr = self.gpr;
        x86.rflags = self.rflags;
        x86.rip = PC;
        for (register, value) in x86.xmm.iter_mut().zip(&self.zmm) {
            register[..8].copy_from_slice(value);
        }
        x86.k = self.k;
        x86.mm = self.mm;
        x86.mxcsr = self.mxcsr;
        x86.x87 = self.x87.clone();
        set_control_state(x86);
        x86.cr0 = self.cr0;
        [
            x86.es_cache.base,
            x86.cs_cache.base,
            x86.ss_cache.base,
            x86.ds_cache.base,
            x86.fs_base,
            x86.gs_base,
        ] = self.segment_bases;
        context
    }

    fn from_context(context: &mut SmirContext, memory: &FlatMemory) -> Self {
        context.flags.materialize_all();
        let flags = context.flags.materialized.to_rflags();
        let ArchRegState::X86_64(x86) = &context.arch_regs else {
            unreachable!("the context is an x86-64 context");
        };
        Self {
            segment_bases: [
                x86.es_cache.base,
                x86.cs_cache.base,
                x86.ss_cache.base,
                x86.ds_cache.base,
                x86.fs_base,
                x86.gs_base,
            ],
            gpr: x86.gpr,
            rflags: flags | 0x200,
            zmm: std::array::from_fn(|index| x86.xmm[index][..8].try_into().unwrap()),
            k: x86.k,
            mm: x86.mm,
            mxcsr: x86.mxcsr,
            cr0: x86.cr0,
            x87: x86.x87.clone(),
            memory: MemoryReader::read(memory, MEMORY_BASE, MEMORY_SIZE).unwrap(),
        }
    }

    /// Fields that differ from `other`, for failure messages.
    pub(super) fn difference(&self, other: &Self) -> String {
        use std::fmt::Write;
        let mut text = String::new();
        for (name, left, right) in [
            ("gpr", &self.gpr[..], &other.gpr[..]),
            ("k", &self.k[..], &other.k[..]),
            ("mm", &self.mm[..], &other.mm[..]),
        ] {
            for (index, (left, right)) in left.iter().zip(right).enumerate() {
                if left != right {
                    writeln!(text, "  {name}{index}: {left:016x} / {right:016x}").unwrap();
                }
            }
        }
        for (index, (left, right)) in self.zmm.iter().zip(&other.zmm).enumerate() {
            if left != right {
                writeln!(text, "  zmm{index}: {left:016x?}\n      /: {right:016x?}").unwrap();
            }
        }
        if self.rflags != other.rflags {
            writeln!(text, "  rflags {:x} / {:x}", self.rflags, other.rflags).unwrap();
        }
        if self.mxcsr != other.mxcsr {
            writeln!(text, "  mxcsr {:x} / {:x}", self.mxcsr, other.mxcsr).unwrap();
        }
        if self.x87 != other.x87 {
            writeln!(text, "  x87 {:x?}\n    / {:x?}", self.x87, other.x87).unwrap();
        }
        let bytes = self.memory.iter().zip(&other.memory).enumerate();
        for (offset, (left, right)) in bytes.filter(|(_, (left, right))| left != right).take(16) {
            writeln!(text, "  [{offset:#x}]: {left:02x} / {right:02x}").unwrap();
        }
        text
    }
}

/// CR0, CR4 and XCR0 with every vector extension enabled.
fn set_control_state(x86: &mut X86RegState) {
    let mut ext = X86A64ExtState::default();
    set_ext_control_state(&mut ext);
    x86.cr0 = ext.cr0;
    x86.cr4 = ext.cr4;
    x86.xcr0 = ext.xcr0;
    x86.efer = ext.efer;
    x86.cpl = ext.cpl as u8;
    x86.cs_l = true;
    x86.sse4a = true;
    x86.xop = true;
    x86.tbm = true;
    x86.apx_enabled = true;
}

fn set_ext_control_state(ext: &mut X86A64ExtState) {
    ext.cr0 = CR0;
    ext.cr4 = (1 << 5) | (1 << 9) | (1 << 10) | (1 << 18);
    ext.xcr0 = 0xe7;
    ext.efer = 0xd01;
    ext.cpl = 3;
    ext.features = X86A64ExtState::FEATURE_SSE4A
        | X86A64ExtState::FEATURE_XOP
        | X86A64ExtState::FEATURE_TBM
        | X86A64ExtState::FEATURE_APX;
}

/// Whether an x87 operation raises #NM or #MF before it executes. The direct
/// CPU checks this for every x87 instruction, the SMIR interpreter for some.
fn x87_faults(kind: &OpKind, state: &GuestState) -> bool {
    use X86X87ControlKind::{
        ClearExceptions, EmptyMmx, EnterMmx, Init, LoadControlWord, LoadEnvironment, NoOperation,
        RestoreState, Wait,
    };
    let is_waiting = match kind {
        OpKind::X86X87Data { .. } => true,
        OpKind::X86X87Control { kind, .. } => match kind {
            // The region key covers what CR0 does to MMX instructions.
            EnterMmx | EmptyMmx => return state.x87.status_word & FSW_ES != 0,
            // The interpreter checks these.
            Wait | NoOperation { .. } => return false,
            Init | ClearExceptions => false,
            LoadControlWord | LoadEnvironment(_) | RestoreState(_) => true,
            // The stores of the status word, control word and state image.
            _ => false,
        },
        _ => return false,
    };
    state.cr0 & (CR0_EM | CR0_TS) != 0 || (is_waiting && state.x87.status_word & FSW_ES != 0)
}

/// Run `ops` on the SMIR interpreter.
pub(super) fn interpret(ops: &[SmirOp], initial: &GuestState) -> Outcome {
    if ops.iter().any(|op| x87_faults(&op.kind, initial)) {
        return Outcome::Exited(Box::new(initial.clone()));
    }
    let mut context = initial.to_context();
    let mut memory = FlatMemory::with_base(MEMORY_BASE, MEMORY_SIZE);
    memory.load(0, &initial.memory);
    let interpreter = SmirInterpreter::new();
    for op in ops {
        let result = interpreter.execute_op(&mut context, &mut memory, op);
        if result.is_err() || context.exit_reason.is_some() {
            // Native code leaves an instruction in its initial state.
            return Outcome::Exited(Box::new(initial.clone()));
        }
    }
    Outcome::Completed(Box::new(GuestState::from_context(&mut context, &memory)))
}

/// Native code of one instruction.
pub(super) struct Compiled {
    code: ExecMem,
    entry: usize,
    words: Vec<u32>,
    without_afp: bool,
    mode32: bool,
    pub(super) stats: X86SimdStats,
    /// The code contains the addresses of these descriptors.
    _helper_ops: Vec<Box<X86A64HelperOp>>,
}

/// Lower `ops` as a region of one instruction.
pub(super) fn compile(ops: &[SmirOp], config: Config) -> Result<Compiled, LowerError> {
    let mut lowerer = Aarch64Lowerer::new();
    lowerer.set_x86_exact_fp(config.exact_fp);
    lowerer.set_x86_helper_only_for_test(config.helper_only);
    lowerer.set_x86_vector_mode32(config.mode32);
    if config.without_afp {
        lowerer.disable_x86_afp_for_test();
    }
    let live_flags = FlagSet::ALL_X86.difference(config.dead_flags);
    let entry = lowerer.lower_x86_vector_region(ops, live_flags)?;
    let code = lowerer.finalize()?;
    Ok(Compiled {
        words: code
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
            .collect(),
        code: ExecMem::new(&code).expect("executable mapping"),
        entry,
        without_afp: config.without_afp,
        mode32: config.mode32,
        stats: lowerer.x86_simd_stats(),
        _helper_ops: lowerer.take_x86_helper_ops(),
    })
}

thread_local! {
    static HELPER_CALLS: Cell<usize> = const { Cell::new(0) };
}

/// Number of instructions that called the operation helper on this thread since
/// the last call of this function.
pub(super) fn take_helper_calls() -> usize {
    HELPER_CALLS.take()
}

/// # Safety
/// As for [`x86_aarch64_op_helper`].
unsafe extern "C" fn counted_op_helper(
    state: *mut Aarch64GuestRegs,
    instruction: *const X86A64HelperOp,
) -> u64 {
    HELPER_CALLS.set(HELPER_CALLS.get() + 1);
    // SAFETY: the contract of this function is that of the helper.
    unsafe { x86_aarch64_op_helper(state, instruction) }
}

const PAGE_SIZE: usize = 0x1000;

/// Place in host memory of a byte of the test memory. The host has the pages in
/// reverse order, so an access that crosses a page boundary goes wrong if it
/// uses the translation of its first page for all bytes.
fn host_offset(offset: usize) -> usize {
    let last = MEMORY_SIZE / PAGE_SIZE - 1;
    (last - offset / PAGE_SIZE) * PAGE_SIZE + offset % PAGE_SIZE
}

/// Copy between the orders of guest and host. The exchange is its own inverse.
fn reorder_pages(memory: &[u8]) -> Vec<u8> {
    memory
        .chunks_exact(PAGE_SIZE)
        .rev()
        .flatten()
        .copied()
        .collect()
}

/// The register state in the layout of native code.
#[repr(C)]
#[derive(Default)]
struct NativeState {
    regs: Aarch64GuestRegs,
    ext: X86A64ExtState,
}

const _: () = assert!(offset_of!(NativeState, ext) == X86A64ExtState::DISTANCE);

struct HostMemory {
    data: *mut u8,
    /// Bits of a linear address in the mode of the guest.
    address_mask: u64,
}

impl HostMemory {
    /// Offset of an access that is completely inside the test memory.
    fn offset(&self, address: u64, size: u64) -> Option<usize> {
        let offset = (address & self.address_mask).checked_sub(MEMORY_BASE)?;
        (offset.checked_add(size)? <= MEMORY_SIZE as u64).then_some(offset as usize)
    }

    /// Host addresses of `size` bytes from the guest offset `offset` on.
    fn bytes(&self, offset: usize, size: u64) -> impl Iterator<Item = *mut u8> {
        let data = self.data;
        (offset..offset + size as usize).map(move |offset| data.wrapping_add(host_offset(offset)))
    }
}

unsafe extern "C" fn read_bytes(
    state: *mut Aarch64GuestRegs,
    address: u64,
    destination: *mut u8,
    size: u64,
) -> u64 {
    // SAFETY: `ctx` points to the memory of the running test.
    let memory = unsafe { &*((*state).ctx as *const HostMemory) };
    let Some(offset) = memory.offset(address, size) else {
        return 0;
    };
    for (index, byte) in memory.bytes(offset, size).enumerate() {
        // SAFETY: the test memory contains the checked range, and native code
        // passes a buffer of `size` bytes.
        unsafe { destination.add(index).write(byte.read()) };
    }
    1
}

unsafe extern "C" fn write_bytes(
    state: *mut Aarch64GuestRegs,
    address: u64,
    source: *const u8,
    size: u64,
) -> u64 {
    // SAFETY: as in `read_bytes`.
    let memory = unsafe { &*((*state).ctx as *const HostMemory) };
    let Some(offset) = memory.offset(address, size) else {
        return 0;
    };
    for (index, byte) in memory.bytes(offset, size).enumerate() {
        // SAFETY: as in `read_bytes`.
        unsafe { byte.write(source.add(index).read()) };
    }
    1
}

unsafe extern "C" fn probe_bytes(
    state: *mut Aarch64GuestRegs,
    address: u64,
    size: u64,
    _write: u64,
) -> u64 {
    // SAFETY: as in `read_bytes`.
    let memory = unsafe { &*((*state).ctx as *const HostMemory) };
    u64::from(memory.offset(address, size).is_some())
}

impl Compiled {
    /// Run the code. `tlb` selects whether the fast TLB maps the test memory.
    pub(super) fn run(&self, initial: &GuestState, tlb: bool) -> Outcome {
        self.run_with_pages(initial, if tlb { u8::MAX } else { 0 })
    }

    /// Run the code. The fast TLB maps page n of the test memory if bit n of
    /// `pages` is set.
    pub(super) fn run_with_pages(&self, initial: &GuestState, pages: u8) -> Outcome {
        let mut state = Box::new(NativeState::default());
        let NativeState { regs, ext } = &mut *state;
        let mut memory = reorder_pages(&initial.memory);
        let host = HostMemory {
            data: memory.as_mut_ptr(),
            address_mask: if self.mode32 {
                u64::from(u32::MAX)
            } else {
                u64::MAX
            },
        };
        let empty = (0..A64_FAST_TLB_SIZE).map(A64FastTlbEntry::empty);
        let mut entries: Vec<_> = empty.collect();
        for index in 0..MEMORY_SIZE / PAGE_SIZE {
            if pages >> index & 1 == 0 {
                continue;
            }
            let offset = index * PAGE_SIZE;
            let page = MEMORY_BASE + offset as u64;
            entries[(page >> 12) as usize % A64_FAST_TLB_SIZE] = A64FastTlbEntry {
                vpage_tag: page,
                host_addend: (host.data as u64)
                    .wrapping_add(host_offset(offset) as u64)
                    .wrapping_sub(page),
            };
        }

        regs.x[..16].copy_from_slice(&initial.gpr[..16]);
        for scratch in &mut regs.x[16..] {
            *scratch = 0xdead_beef_dead_beef;
        }
        ext.egpr.copy_from_slice(&initial.gpr[16..]);
        for (index, value) in initial.zmm.iter().enumerate() {
            ext.set_zmm(&mut regs.v, index, *value);
        }
        regs.v[32..].fill(0x5555_5555_5555_5555);
        ext.k = initial.k;
        ext.mm = initial.mm;
        ext.mxcsr = initial.mxcsr;
        ext.rflags = initial.rflags;
        ext.set_x87(&initial.x87);
        set_ext_control_state(ext);
        ext.cr0 = initial.cr0;
        let [es, cs, ss, ds, fs, gs] = initial.segment_bases;
        ext.segment_bases = [es, cs, ss, ds];
        regs.x86_fs_base = fs;
        regs.x86_gs_base = gs;
        ext.op_helper_fn = counted_op_helper as usize as u64;
        ext.estimate_table = X86_ESTIMATE_TABLE.as_ptr() as u64;
        ext.read_bytes_fn = read_bytes as usize as u64;
        ext.write_bytes_fn = write_bytes as usize as u64;
        ext.probe_bytes_fn = probe_bytes as usize as u64;
        set_regs_rflags(regs, initial.rflags);
        let afp = host_has_afp() && !self.without_afp;
        regs.fpcr = mxcsr_to_fpcr(initial.mxcsr, afp);
        regs.ctx = std::ptr::from_ref(&host) as u64;
        regs.x[25] = entries.as_ptr() as u64;
        regs.x[26] = entries.as_ptr() as u64;
        regs.x86_ext_ptr = std::ptr::from_mut(ext) as u64;

        self.code.run_aarch64_identity_fp(self.entry, regs);

        let tlb = entries.as_ptr() as u64;
        assert_eq!(
            regs.x[25..28],
            [tlb, tlb, 0xdead_beef_dead_beef],
            "registers that belong to the region"
        );
        merge_mxcsr_status(regs, ext);
        let mut gpr = [0; 32];
        gpr[..16].copy_from_slice(&regs.x[..16]);
        gpr[16..].copy_from_slice(&ext.egpr);
        let [es, cs, ss, ds] = ext.segment_bases;
        let state = Box::new(GuestState {
            segment_bases: [es, cs, ss, ds, regs.x86_fs_base, regs.x86_gs_base],
            gpr,
            rflags: rflags_from_regs(regs, ext.rflags),
            zmm: std::array::from_fn(|index| ext.zmm(&regs.v, index)),
            k: ext.k,
            mm: ext.mm,
            mxcsr: ext.mxcsr,
            cr0: ext.cr0,
            x87: ext.x87_state(),
            memory: reorder_pages(&memory),
        });
        if regs.exit_flags & Aarch64GuestRegs::EXIT_VALID == 0 {
            return Outcome::Completed(state);
        }
        assert_eq!(regs.exit_reason, Aarch64GuestRegs::EXIT_REASON_FAULT);
        assert_eq!(regs.pc, PC);
        Outcome::Exited(state)
    }

    /// The words that run if no rare case occurs, without the entry and the exit
    /// of the region.
    fn hot_words(&self) -> &[u32] {
        const RET: u32 = 0xd65f_03c0;
        let body = &self.words[self.entry / 4 + 1..];
        let end = body.iter().position(|word| *word == RET);
        // One word restores the link register.
        &body[..end.unwrap_or(body.len()) - 1]
    }

    pub(super) fn hot_length(&self) -> usize {
        self.hot_words().len()
    }

    /// The instruction words, one per line, for `llvm-mc --disassemble`.
    pub(super) fn listing(&self) -> String {
        Self::list(&self.words)
    }

    /// The same for the words that run if no rare case occurs.
    pub(super) fn hot_listing(&self) -> String {
        Self::list(self.hot_words())
    }

    fn list(words: &[u32]) -> String {
        words
            .iter()
            .map(|word| {
                let [a, b, c, d] = word.to_le_bytes();
                format!("{a:#04x} {b:#04x} {c:#04x} {d:#04x}\n")
            })
            .collect()
    }
}
