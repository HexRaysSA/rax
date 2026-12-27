//! Native execution of the generated encodings against the interpreter.
//!
//! Every region of the census runs from several operand states, twice from each:
//! the first run takes the memory helper, the second one hits the inline TLB.
//! The interpreter executes the same number of instructions from the same state.
//! Registers, defined flags and the operand memory must agree afterwards.

#[cfg(target_arch = "x86_64")]
use super::limits::must_exit;
use super::machine::{Direct, Machine, Mode};
use super::{LEAD, THREADS, frame, group, length, lift_mode, selected_encodings};
use crate::cpu::X86_64Vcpu;
use crate::execute::simd::lifted;
use crate::flags::bits;
use rax_smir::ir::ops::{OpKind, X86CountKind};
use rax_smir::ir::types::{OpWidth, SourceArch, SrcOperand};
use rax_smir::lift::x86_64::X86_64Lifter;
use rax_smir::lift::{LiftContext, SmirLifter};
#[cfg(all(target_arch = "x86_64", target_os = "macos"))]
use rax_smir::runtime::executable_memory::running_under_rosetta;
use std::collections::{BTreeMap, BTreeSet};
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

/// Operand states per encoding.
const STATES: u64 = 4;
/// Limit for the count of repeated string instructions.
pub(super) const MAX_REPETITIONS: u64 = 0x1F;
/// Encodings that one machine runs in order at least.
const MIN_CHUNK: usize = 256;
/// Reported differences per opcode group.
const EXAMPLES: usize = 2;
const STATUS_FLAGS: u64 = bits::CF | bits::PF | bits::AF | bits::ZF | bits::SF | bits::OF;
/// Sticky exception flags of MXCSR.
const MXCSR_STICKY: u32 = 0x3F;

const EDGES: [u64; 16] = [
    0,
    1,
    2,
    0x7F,
    0x80,
    0xFF,
    0x7FFF,
    0x8000,
    0xFFFF,
    0x7FFF_FFFF,
    0x8000_0000,
    0xFFFF_FFFF,
    0x7FFF_FFFF_FFFF_FFFF,
    0x8000_0000_0000_0000,
    u64::MAX,
    0x0123_4567_89AB_CDEF,
];

/// SplitMix64.
pub(in super::super) struct Random(pub(in super::super) u64);

impl Random {
    pub(in super::super) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        value ^ (value >> 31)
    }

    /// Boundary value in three of four cases.
    pub(in super::super) fn operand(&mut self) -> u64 {
        let choice = self.next();
        if choice & 3 == 0 {
            self.next()
        } else {
            EDGES[(choice >> 8) as usize % EDGES.len()]
        }
    }
}

/// Guest memory that the generated operands address. The last window is used
/// with an operand that crosses the end of the address space.
fn windows(mode: Mode) -> [(u64, usize); 4] {
    [
        (mode.data(), 0xA00),
        (mode.stack() - 0x100, 0x200),
        (0, 0x40),
        (0x3F_FE00, 0x200),
    ]
}

/// Put the machine at `pc` with the operands of state number `state`.
pub(in super::super) fn prepare(machine: &mut Machine, pc: u64, state: u64) {
    let mut random = Random(pc ^ (state << 56) ^ 0x5EED);
    let mode = machine.mode;
    machine.reset_cpu();
    let register_mask = if mode == Mode::Long {
        u64::MAX
    } else {
        0xFFFF_FFFF
    };
    let cpu = &mut machine.cpu;
    // An instruction that stops the vCPU leaves its exit for the run loop.
    cpu.jit_callout_exit = None;
    let pointers: &[u8] = if state & 1 == 0 {
        // Implicit string and frame operands stay valid.
        &[3, 4, 5, 6, 7, 16, 19]
    } else {
        &[3, 4, 19]
    };
    let registers = if mode == Mode::Long { 32 } else { 8 };
    for register in 0..registers {
        let value = random.operand();
        if !pointers.contains(&register) {
            cpu.set_reg(register, value & register_mask, 8);
        }
    }
    if mode == Mode::Long {
        cpu.regs.r19 = mode.data() + 0x900;
    }
    cpu.regs.rflags = mode.flags() | (random.next() & STATUS_FLAGS);
    cpu.regs.rip = pc;
    for (address, len) in windows(mode) {
        write_random(&machine.memory, address, len, &mut random);
    }
}

/// Fill `len` bytes at `address` with operands.
pub(super) fn write_random(
    memory: &GuestMemoryMmap,
    address: u64,
    len: usize,
    random: &mut Random,
) {
    // The tests run without optimization, where iterator chains over bytes are
    // slow.
    let mut bytes = vec![0; len];
    for chunk in bytes.chunks_mut(8) {
        let value = random.operand().to_le_bytes();
        chunk.copy_from_slice(&value[..chunk.len()]);
    }
    memory.write_slice(&bytes, GuestAddress(address)).unwrap();
}

/// Status flags that the architecture leaves undefined after `insn` with the
/// value `cl` in CL. On AArch64 hosts native code gives them the values of the
/// interpreter, because `RAX_JIT_VERIFY` compares all flags there.
///
/// A shift or rotate by zero changes no flag, and one by a single bit defines
/// OF.
pub(in super::super) fn undefined_flags(mode: Mode, insn: &[u8], cl: u8) -> u64 {
    if cfg!(target_arch = "aarch64") {
        return 0;
    }
    let shifted = |amount: &SrcOperand, width: OpWidth, others: u64| {
        let count = match amount {
            SrcOperand::Imm(count) | SrcOperand::Imm64(count) => *count as u8,
            _ => cl,
        };
        match count & if width == OpWidth::W64 { 0x3F } else { 0x1F } {
            0 => 0,
            1 => others,
            _ => others | bits::OF,
        }
    };
    let mut lifter = X86_64Lifter::strict();
    lifter.set_mode(lift_mode(mode));
    let mut context = LiftContext::new(SourceArch::X86_64);
    let Ok(lifted) = lifter.lift_insn(0x1000, insn, &mut context) else {
        return 0;
    };
    let operations = lifted.ops.iter().map(|op| match &op.kind {
        OpKind::And { flags, .. }
        | OpKind::Or { flags, .. }
        | OpKind::Xor { flags, .. }
        | OpKind::Shl { flags, .. }
        | OpKind::Shr { flags, .. }
        | OpKind::Sar { flags, .. }
        | OpKind::Rol { flags, .. }
        | OpKind::Ror { flags, .. }
        | OpKind::Rcl { flags, .. }
        | OpKind::Rcr { flags, .. }
        | OpKind::Shld { flags, .. }
        | OpKind::Shrd { flags, .. }
        | OpKind::X86NddDoubleShift { flags, .. }
        | OpKind::MulU { flags, .. }
        | OpKind::MulS { flags, .. }
        | OpKind::AndNot { flags, .. }
        | OpKind::Bzhi { flags, .. }
        | OpKind::Bextr { flags, .. }
        | OpKind::X86Bls { flags, .. }
        | OpKind::X86Tbm { flags, .. }
            if !flags.updates_any() =>
        {
            0
        }
        OpKind::And { .. } | OpKind::Or { .. } | OpKind::Xor { .. } | OpKind::Test { .. } => {
            bits::AF
        }
        OpKind::Shl { amount, width, .. }
        | OpKind::Shr { amount, width, .. }
        | OpKind::Sar { amount, width, .. }
        | OpKind::Shld { amount, width, .. }
        | OpKind::Shrd { amount, width, .. }
        | OpKind::X86NddDoubleShift { amount, width, .. } => shifted(amount, *width, bits::AF),
        OpKind::Rol { amount, width, .. }
        | OpKind::Ror { amount, width, .. }
        | OpKind::Rcl { amount, width, .. }
        | OpKind::Rcr { amount, width, .. } => shifted(amount, *width, 0),
        OpKind::MulU { .. } | OpKind::MulS { .. } => bits::SF | bits::ZF | bits::AF | bits::PF,
        OpKind::DivU { .. } | OpKind::DivS { .. } => STATUS_FLAGS,
        OpKind::Bt { .. } | OpKind::Bts { .. } | OpKind::Btr { .. } | OpKind::Btc { .. } => {
            bits::OF | bits::SF | bits::AF | bits::PF
        }
        OpKind::Bsf { .. } | OpKind::Bsr { .. } => STATUS_FLAGS & !bits::ZF,
        OpKind::X86Count {
            kind: X86CountKind::Tzcnt | X86CountKind::Lzcnt,
            ..
        } => STATUS_FLAGS & !(bits::ZF | bits::CF),
        OpKind::Bextr { .. } => bits::SF | bits::AF | bits::PF,
        OpKind::AndNot { .. }
        | OpKind::Bzhi { .. }
        | OpKind::X86Bls { .. }
        | OpKind::X86Tbm { .. } => bits::AF | bits::PF,
        _ => 0,
    });
    operations.fold(0, |all, flags| all | flags)
}

pub(in super::super) fn differences(
    native: &Machine,
    direct: &Machine,
    undefined: u64,
    windows: &[(u64, usize)],
) -> Vec<String> {
    let mut found = Vec::new();
    let mut compare = |name: String, native: &[u64], direct: &[u64]| {
        for (index, (native, direct)) in native.iter().zip(direct).enumerate() {
            if native != direct {
                found.push(format!(
                    "{name}[{index}]: native={native:x} interpreter={direct:x}"
                ));
            }
        }
    };
    let (n, d) = (&native.cpu, &direct.cpu);
    compare("rip".into(), &[n.regs.rip], &[d.regs.rip]);
    let registers = |cpu: &X86_64Vcpu| (0..32).map(|r| cpu.get_reg(r, 8)).collect::<Vec<_>>();
    compare("r".into(), &registers(n), &registers(d));
    compare(
        "rflags".into(),
        &[n.compute_materialized_rflags() & !undefined],
        &[d.compute_materialized_rflags() & !undefined],
    );
    compare(
        "xmm".into(),
        n.regs.xmm.as_flattened(),
        d.regs.xmm.as_flattened(),
    );
    compare(
        "ymm_high".into(),
        n.regs.ymm_high.as_flattened(),
        d.regs.ymm_high.as_flattened(),
    );
    compare(
        "zmm_high".into(),
        n.regs.zmm_high.as_flattened(),
        d.regs.zmm_high.as_flattened(),
    );
    compare(
        "zmm_ext".into(),
        n.regs.zmm_ext.as_flattened(),
        d.regs.zmm_ext.as_flattened(),
    );
    compare("k".into(), &n.regs.k, &d.regs.k);
    compare("mm".into(), &n.regs.mm, &d.regs.mm);
    let x87 = |cpu: &X86_64Vcpu| {
        let fpu = &cpu.fpu;
        [
            fpu.control_word.into(),
            fpu.status_word.into(),
            fpu.tag_word.into(),
            fpu.top.into(),
            fpu.data_ptr,
            fpu.instr_ptr,
            fpu.last_opcode.into(),
        ]
    };
    compare("x87 environment".into(), &x87(n), &x87(d));
    let stack = |cpu: &X86_64Vcpu| {
        let bytes = cpu.fpu.st.as_flattened().iter();
        bytes.map(|byte| u64::from(*byte)).collect::<Vec<_>>()
    };
    compare("x87 register byte".into(), &stack(n), &stack(d));
    compare("mxcsr".into(), &[u64::from(n.mxcsr)], &[u64::from(d.mxcsr)]);
    let system = |cpu: &X86_64Vcpu| {
        let sregs = &cpu.sregs;
        [
            sregs.cr0,
            sregs.cr2,
            sregs.cr3,
            sregs.cr4,
            sregs.fs.base,
            sregs.gs.base,
            cpu.kernel_gs_base,
            u64::from(cpu.interrupt_inhibit),
        ]
    };
    compare("system state".into(), &system(n), &system(d));
    for &(address, len) in windows {
        let read = |machine: &Machine| {
            let mut bytes = vec![0u8; len];
            machine
                .memory
                .read_slice(&mut bytes, GuestAddress(address))
                .unwrap();
            bytes
        };
        let (native, direct) = (read(native), read(direct));
        if native == direct {
            // Much faster than the search for a difference.
            continue;
        }
        if let Some(offset) = (0..len).find(|&offset| native[offset] != direct[offset]) {
            compare(
                format!("memory at {:#x}", address + offset as u64),
                &[native[offset].into()],
                &[direct[offset].into()],
            );
        }
    }
    found
}

/// Differences of a region that stopped in front of its instruction. The
/// interpreter then executes the instruction from the start and has to reach the
/// same state as without the native attempt, including the fault. Only the code
/// for x86-64 hosts can already have transferred some elements of a gather or
/// scatter and cleared their opmask bits, like an instruction that faults.
///
/// On an AArch64 host the interpreter can have attempted the instruction for the
/// region. A fault then leaves what the attempt has changed, for example the
/// exception flags of MXCSR.
fn differences_after_repetition(
    native: &mut Machine,
    direct: &mut Machine,
    insn: &[u8],
    undefined: u64,
    windows: &[(u64, usize)],
) -> Vec<String> {
    let has_progress = cfg!(target_arch = "x86_64") && is_gather_or_scatter(insn);
    let unchanged = if cfg!(target_arch = "aarch64") {
        windows
    } else {
        &[]
    };
    let in_front = |native: &Machine, direct: &Machine| {
        let mut found = differences(native, direct, undefined, unchanged);
        if has_progress {
            found.clear();
        }
        let [status, expected] = [native.cpu.mxcsr, direct.cpu.mxcsr];
        if status != expected {
            found.push(format!(
                "MXCSR is {status:#x} instead of {expected:#x} in front of the instruction"
            ));
        }
        found
    };
    let mut found = in_front(native, direct);
    if cfg!(target_arch = "aarch64") && !found.is_empty() && direct.cpu.step().is_err() {
        found = in_front(native, direct);
    }
    let [native_exit, direct_exit] = [&mut *native, &mut *direct].map(|machine| {
        let exit = machine.cpu.step();
        machine.cpu.drain_smc();
        format!("{exit:?}")
    });
    if native_exit != direct_exit {
        found.push(format!(
            "the instruction ends with {native_exit} after native code, otherwise with {direct_exit}"
        ));
    }
    found.extend(differences(native, direct, undefined, windows));
    found
}

/// Run the interpreter over the instructions that the region retired.
pub(in super::super) fn follow(cpu: &mut X86_64Vcpu, instructions: u64) -> Result<(), String> {
    for index in 0..instructions {
        let pc = cpu.regs.rip;
        let result = cpu.step();
        cpu.drain_smc();
        // The last instruction may leave the vCPU, for example in a callee.
        let last = index + 1 == instructions;
        if !matches!(result, Ok(None)) && !(last && matches!(result, Ok(Some(_)))) {
            return Err(format!(
                "interpreter stops at {pc:#x} (instruction {index} of {instructions}): {result:?}"
            ));
        }
    }
    Ok(())
}

/// Whether `insn` is a string instruction with a repeat prefix.
pub(in super::super) fn is_repeated(insn: &[u8]) -> bool {
    let opcode = insn
        .iter()
        .position(|byte| !matches!(byte, 0x66 | 0x67 | 0x48 | 0xF2 | 0xF3));
    opcode.is_some_and(|index| {
        matches!(insn[index], 0xA4..=0xA7 | 0xAA..=0xAF)
            && insn[..index]
                .iter()
                .any(|prefix| matches!(prefix, 0xF2 | 0xF3))
    })
}

/// Whether `insn` is an EVEX gather or scatter.
fn is_gather_or_scatter(insn: &[u8]) -> bool {
    let Some(prefix) = insn.iter().position(|byte| *byte == 0x62) else {
        return false;
    };
    matches!(
        insn[prefix..],
        [_, payload0, _, _, 0x90..=0x93 | 0xA0..=0xA3, ..] if payload0 & 7 == 2
    )
}

/// Whether the direct handler of `insn` ignores fields that native code honors.
/// The interpreter runs such an instruction with its lifted operations.
///
/// The handlers of the AVX10.2 dot products and VMINMAX instructions ignore the
/// opmask, the broadcast and the compressed displacement, and those of the
/// arithmetic ignore static rounding modes other than round to nearest.
pub(in super::super) fn handler_ignores_fields(insn: &[u8]) -> bool {
    let &[0x62, payload0, payload1, payload2, opcode, modrm, ..] = insn else {
        return false;
    };
    let rounding = payload2 & 0x10 != 0 && modrm >> 6 == 3 && payload2 & 0x60 != 0;
    match payload0 & 7 {
        1 if rounding => matches!(
            opcode,
            0x2A | 0x2D | 0x51 | 0x58..=0x5C | 0x5E | 0x79 | 0x7A | 0x7B | 0xE6
        ),
        2 if rounding
            && matches!(opcode, 0x2C | 0x2D | 0x96..=0x9F | 0xA6..=0xAF | 0xB6..=0xBF) =>
        {
            true
        }
        2 => match opcode {
            0x50 | 0x51 => payload1 & 3 != 1,
            _ => matches!(opcode, 0xD2 | 0xD3),
        },
        3 => matches!(opcode, 0x52 | 0x53),
        5 | 6 => payload2 & 0x10 != 0,
        _ => false,
    }
}

/// Whether the host evaluates `insn` as the architecture defines it. Rosetta
/// uses only the low byte of the 64-bit counts of VPSRLVQ and VPSLLVQ. Native
/// code for the EVEX forms and VPSRAVQ consists of these two.
pub(in super::super) fn host_deviates(insn: &[u8]) -> bool {
    let counts_quadwords = match *insn {
        [0xC4, map, payload, opcode, ..] => {
            map & 0x1F == 2 && payload & 0x80 != 0 && matches!(opcode, 0x45 | 0x47)
        }
        [0x62, map, payload, _, opcode, ..] => {
            map & 7 == 2 && payload & 0x83 == 0x81 && matches!(opcode, 0x45..=0x47)
        }
        _ => false,
    };
    counts_quadwords && short_shift_counts()
}

#[cfg(target_arch = "x86_64")]
fn short_shift_counts() -> bool {
    use core::arch::x86_64::{_mm_cvtsi128_si64, _mm_set1_epi64x, _mm_srlv_epi64};

    #[target_feature(enable = "avx2")]
    fn shifted_out(count: i64) -> bool {
        let shifted = _mm_srlv_epi64(_mm_set1_epi64x(-1), _mm_set1_epi64x(count));
        _mm_cvtsi128_si64(shifted) == 0
    }

    // SAFETY: the call runs only on a host with AVX2.
    std::is_x86_feature_detected!("avx2") && !unsafe { shifted_out(std::hint::black_box(1 << 63)) }
}

#[cfg(not(target_arch = "x86_64"))]
fn short_shift_counts() -> bool {
    false
}

/// Message for a region that stops in front of an instruction without a cause.
pub(in super::super) const HANDED_OVER: &str =
    "native code leaves the instruction to the interpreter";
/// State with valid pointers and, on x86-64 hosts, a half full x87 stack.
const REGULAR_STATE: u64 = 2;

/// Whether a region that stopped in front of `insn` has a defect: a guard that
/// always fails looks like native code to the classification. `next` is the
/// distance that the interpreter moved RIP from the start of the region. A
/// branch can leave the memory that native code may enter. The caller excludes
/// a fault, which leaves RIP at the instruction.
///
/// `reference` is the CPU behind the instruction. The interpreter has to run a
/// restore, such as FXRSTOR, that leaves an x87 exception pending, because
/// native MMX instructions do not check for one.
#[cfg(target_arch = "x86_64")]
fn hands_over(mode: Mode, insn: &[u8], state: u64, next: u64, reference: &X86_64Vcpu) -> bool {
    state == REGULAR_STATE
        && next < super::machine::SLOT
        && !must_exit(mode, insn)
        && !(mode == Mode::Virtual8086 && is_supervisor_state_access(insn))
        && !reference.fpu.has_pending_error()
}

/// XSAVES and XRSTORS, which raise #GP(0) above level 0.
#[cfg(target_arch = "x86_64")]
fn is_supervisor_state_access(insn: &[u8]) -> bool {
    match insn.iter().position(|&byte| byte == 0x0F) {
        Some(escape) => matches!(
            insn[escape + 1..],
            [0xC7, modrm, ..] if matches!(modrm >> 3 & 7, 3 | 5)
        ),
        None => false,
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn hands_over(_: Mode, _: &[u8], _: u64, _: u64, _: &X86_64Vcpu) -> bool {
    false
}

#[cfg(not(all(target_arch = "x86_64", target_os = "macos")))]
fn running_under_rosetta() -> bool {
    false
}

/// Exception flags of MXCSR that the host does not record for `insn` as the
/// architecture defines them.
///
/// Rosetta reports a denormal operand next to a NaN for most predicates of CMPPS
/// and its relatives, although a NaN has the higher priority (Intel SDM Vol. 1,
/// Section 4.9.2). It also records too few or too many exceptions for VFMADDSUB
/// and VFMSUBADD.
pub(in super::super) fn unreliable_exceptions(insn: &[u8]) -> u32 {
    const DENORMAL: u32 = 0x02;

    if !running_under_rosetta() {
        return 0;
    }
    let (map, opcode) = match *insn {
        [0xC5, _, opcode, ..] => (1, opcode),
        [0xC4, map, _, opcode, ..] => (map & 0x1F, opcode),
        [0x62, map, _, _, opcode, ..] => (map & 7, opcode),
        _ => match insn.iter().position(|&byte| byte == 0x0F) {
            Some(escape) if escape + 1 < insn.len() => (1, insn[escape + 1]),
            _ => return 0,
        },
    };
    match (map, opcode) {
        (1, 0xC2) => DENORMAL,
        (2 | 6, 0x96 | 0x97 | 0xA6 | 0xA7 | 0xB6 | 0xB7) => MXCSR_STICKY,
        _ => 0,
    }
}

/// Take the [`unreliable_exceptions`] of `native` from `direct`.
pub(in super::super) fn accept_host_exceptions(
    native: &mut Machine,
    direct: &Machine,
    insn: &[u8],
) {
    let unreliable = unreliable_exceptions(insn);
    native.cpu.mxcsr = (native.cpu.mxcsr & !unreliable) | (direct.cpu.mxcsr & unreliable);
}

/// Fill ST(0) to ST(3), so that instructions find operands and free registers.
pub(in super::super) fn fill_x87_stack(cpu: &mut X86_64Vcpu, random: &mut Random) {
    cpu.fpu.top = 4;
    cpu.fpu.tag_word = 0x00FF;
    cpu.fpu.status_word = 4 << 11;
    for register in 4..8 {
        let mut value = [0u8; 10];
        let significand = random.next() | 1 << 63;
        let exponent = 0x3FF0 + (random.next() & 0x1F) as u16;
        value[..8].copy_from_slice(&significand.to_le_bytes());
        value[8..].copy_from_slice(&exponent.to_le_bytes());
        cpu.fpu.st[register] = value;
    }
}

/// Implementation of an instruction that native code is compared with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) enum Reference {
    /// The interpreter as it runs guest code.
    Interpreter,
    /// The direct handlers alone, which share no code with SMIR. They do not
    /// record every exception flag of MXCSR.
    Handlers,
}

/// Differences of one encoding. `None` when it has no comparable region.
pub(in super::super) fn check(
    native: &mut Machine,
    direct: &mut Machine,
    insn: &[u8],
) -> Option<Vec<String>> {
    let evaluated = lifted::evaluations();
    let found = check_from(native, direct, insn, &|_, _| {})?;
    if !found.is_empty() || lifted::evaluations() == evaluated || handler_ignores_fields(insn) {
        return Some(found);
    }
    check_against(native, direct, insn, &|_, _| {}, Reference::Handlers)
}

/// [`check`] with further changes of both machines in front of each run. The
/// change receives a seed that is unique for the code address and the state.
pub(in super::super) fn check_from(
    native: &mut Machine,
    direct: &mut Machine,
    insn: &[u8],
    adjust: &dyn Fn(&mut Machine, u64),
) -> Option<Vec<String>> {
    check_against(native, direct, insn, adjust, Reference::Interpreter)
}

/// [`check_from`] with the direct CPU as `reference`.
pub(in super::super) fn check_against(
    native: &mut Machine,
    direct: &mut Machine,
    insn: &[u8],
    adjust: &dyn Fn(&mut Machine, u64),
    reference: Reference,
) -> Option<Vec<String>> {
    check_behind(native, direct, LEAD, insn, adjust, reference)
}

/// [`check_against`] with another instruction, `lead`, in front of `insn`. It
/// can give the region a register file that `insn` does not use.
pub(in super::super) fn check_behind(
    native: &mut Machine,
    direct: &mut Machine,
    lead: &[u8],
    insn: &[u8],
    adjust: &dyn Fn(&mut Machine, u64),
    reference: Reference,
) -> Option<Vec<String>> {
    // An override of the data segment with FS does not change the operation.
    let operation = insn.strip_prefix(&[0x64]).unwrap_or(insn);
    if host_deviates(operation) {
        return None;
    }
    let distance = lead.len() as u64;
    let code = frame(lead, insn);
    let pc = native.load(&code);
    assert_eq!(direct.load(&code), pc);
    let compile = |native: &mut Machine| {
        native
            .cpu
            .jit_compile_region_with_options(true, true, None)
            .expect("compilation reads only mapped code")
            .filter(|region| !region.uses_timestamp && !region.uses_io)
    };
    // The change may select a mode that has regions of its own.
    let mut region = compile(native)?;
    let mut region_tag = native.cpu.jit_mode_tag();
    let windows = windows(native.mode);
    let repeated = is_repeated(operation);
    let mut found = Vec::new();
    for state in 0..STATES {
        for warm in [false, true] {
            for machine in [&mut *native, &mut *direct] {
                prepare(machine, pc, state);
                if cfg!(target_arch = "x86_64") && state == REGULAR_STATE {
                    fill_x87_stack(&mut machine.cpu, &mut Random(pc));
                }
                adjust(machine, pc ^ (state << 48));
            }
            if repeated {
                // A long repetition leaves the region with partial progress.
                native.cpu.regs.rcx &= MAX_REPETITIONS;
                direct.cpu.regs.rcx &= MAX_REPETITIONS;
            }
            let undefined = undefined_flags(native.mode, insn, direct.cpu.regs.rcx as u8);
            let tag = native.cpu.jit_mode_tag();
            if tag != region_tag {
                let Some(compiled) = compile(native) else {
                    continue;
                };
                (region, region_tag) = (compiled, tag);
            }
            let before = native.cpu.insn_count;
            native.cpu.jit_run_region_native_with_budget(&region, 1);
            let retired = native.cpu.insn_count - before;
            let followed = match reference {
                Reference::Interpreter => follow(&mut direct.cpu, retired),
                Reference::Handlers => {
                    let result = lifted::with_handlers(|| follow(&mut direct.cpu, retired));
                    direct.cpu.mxcsr |= native.cpu.mxcsr & MXCSR_STICKY;
                    result
                }
            };
            accept_host_exceptions(native, direct, operation);
            let mut result = match followed {
                Ok(()) if native.cpu.regs.rip == pc + distance && retired == 1 => {
                    let mut found =
                        differences_after_repetition(native, direct, insn, undefined, &windows);
                    let next = direct.cpu.regs.rip.wrapping_sub(pc);
                    if next != distance && hands_over(native.mode, insn, state, next, &direct.cpu) {
                        found.push(HANDED_OVER.into());
                    }
                    found
                }
                Ok(()) => differences(native, direct, undefined, &windows),
                Err(error) if error.contains(lifted::NO_HANDLER) => return Some(found),
                Err(error) => vec![error],
            };
            for text in &mut result {
                *text =
                    format!("{reference:?} state {state} warm {warm} retired {retired}: {text}");
            }
            found.extend(result);
        }
    }
    Some(found)
}

/// Opcode groups with differences, and the number of compared encodings.
fn sweep(mode: Mode) -> (BTreeMap<String, BTreeSet<String>>, usize) {
    let work = selected_encodings(mode);
    let mut groups: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut compared = 0;
    std::thread::scope(|scope| {
        let workers: Vec<_> = work
            .chunks(work.len().div_ceil(THREADS).max(MIN_CHUNK))
            .map(|chunk| {
                scope.spawn(move || {
                    let mut scout = Machine::new(mode);
                    let mut native = Machine::new(mode);
                    let mut direct = Machine::new(mode);
                    let mut seen = BTreeSet::new();
                    let mut groups: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
                    let mut compared = 0;
                    for (map, bytes) in chunk {
                        let outcome = scout.step(bytes);
                        if matches!(outcome, Direct::Undefined | Direct::Missing(_)) {
                            continue;
                        }
                        let insn = bytes[..length(mode, bytes, &outcome)].to_vec();
                        if !seen.insert(insn.clone()) {
                            continue;
                        }
                        let Some(mut found) = check(&mut native, &mut direct, &insn) else {
                            continue;
                        };
                        compared += 1;
                        if !found.is_empty() && found.iter().all(|text| text.ends_with(HANDED_OVER))
                        {
                            // A store into a page that held code earlier exits.
                            let mut machines = [Machine::new(mode), Machine::new(mode)];
                            let [native, direct] = &mut machines;
                            found = check(native, direct, &insn).unwrap_or_default();
                        }
                        if !found.is_empty() {
                            let examples = groups.entry(group(*map, &insn)).or_default();
                            if examples.len() < EXAMPLES {
                                examples.insert(format!("{insn:02x?} {}", found.join("; ")));
                            }
                        }
                    }
                    (groups, compared)
                })
            })
            .collect();
        for worker in workers {
            let (found, count) = worker.join().unwrap();
            compared += count;
            for (name, examples) in found {
                groups.entry(name).or_default().extend(examples);
            }
        }
    });
    (groups, compared)
}

fn assert_native_matches(mode: Mode) {
    let (groups, compared) = sweep(mode);
    println!(
        "[census-differential] {} compared={compared} states={STATES} differing groups={}",
        mode.name(),
        groups.len()
    );
    for (name, examples) in &groups {
        for example in examples {
            println!("{} differs {name}: {example}", mode.name());
        }
    }
    assert!(
        groups.is_empty(),
        "native code differs from the interpreter: {:?}",
        groups.keys().collect::<Vec<_>>()
    );
    assert!(compared > 0);
}

#[test]
fn mode64_native_code_matches_the_interpreter() {
    assert_native_matches(Mode::Long);
}

#[test]
fn mode32_native_code_matches_the_interpreter() {
    assert_native_matches(Mode::Protected32);
}

#[test]
fn mode16_native_code_matches_the_interpreter() {
    assert_native_matches(Mode::Real16);
}

#[test]
fn virtual_8086_native_code_matches_the_interpreter() {
    assert_native_matches(Mode::Virtual8086);
}
