//! Vector instructions that the SMIR interpreter executes for the direct CPU.
//!
//! Two groups need more than the handlers provide. Floating-point instructions
//! follow every control bit of MXCSR and record every exception flag, or raise
//! #XM before they change a register. Memory operands with an opmask access only
//! the elements that the mask selects, so that the others neither fault nor
//! reach a device. The legacy arithmetic of [`fp_arithmetic`](super::fp_arithmetic)
//! has exact handlers of its own.
//!
//! Most instructions of both groups do not get here. [`ordinary`](super::ordinary)
//! performs floating-point instructions that leave MXCSR as it is, and the
//! handlers access masked operands that are completely in RAM.
//!
//! The instruction is lifted once and kept until its bytes, its address or the
//! mode change. Its operations run on a copy of the registers. Results and stores
//! reach the CPU after all operations have completed.

use std::cell::Cell;

use rax_contracts::VcpuExit;
use rax_core::error::{Error, MemoryAccessKind, Result};
use rax_smir::ir::X86LiftMode;
use rax_smir::ir::flags::MaterializedFlags;
use rax_smir::ir::memory::{MemoryError, SmirMemory};
use rax_smir::ir::ops::SmirOp;
use rax_smir::ir::types::{
    ArchReg, AtomicOp, FenceKind, GuestAddr, MemWidth, MemoryOrder, SourceArch, VReg, X86Reg,
};
use rax_smir::lift::x86_64::X86_64Lifter;
use rax_smir::lift::{ControlFlow, LiftContext, SmirLifter};
use rax_smir_interpreter::context::{ArchRegState, ExitReason, SmirContext, X86RegState};
use rax_smir_interpreter::interpret::SmirInterpreter;

use crate::cpu::{InsnContext, X86_64Vcpu};
use crate::decode::forms::evex::EvexForm;
use crate::decode::forms::extensions::Extensions;
use crate::flags;

use alignment::Operand;

mod alignment;
#[cfg(test)]
mod reference;
#[cfg(test)]
pub(super) mod tests;
#[cfg(test)]
mod throughput;

/// Mandatory prefixes, encoded as in VEX.pp.
const P66: u8 = 1;
const F3: u8 = 2;
const F2: u8 = 3;

/// Lifted instructions that a thread keeps.
const ENTRIES: usize = 256;

const UNDEFINED_INSTRUCTION: u8 = 6;
const SIMD_FLOATING_POINT_EXCEPTION: u8 = 19;
const CR4_OSXMMEXCPT: u64 = 1 << 10;
const STATUS_FLAGS: u64 = flags::bits::CF
    | flags::bits::PF
    | flags::bits::AF
    | flags::bits::ZF
    | flags::bits::SF
    | flags::bits::OF;

/// Whether a legacy instruction reads or changes MXCSR and has a handler that
/// does so only in part. `map` is 1 for 0F and 3 for 0F3A.
pub(crate) fn legacy_uses_mxcsr(map: u8, opcode: u8) -> bool {
    match map {
        1 => matches!(
            opcode,
            0x2A | 0x2C..=0x2F | 0x5A | 0x5B | 0x7C | 0x7D | 0xC2 | 0xD0 | 0xE6
        ),
        3 => matches!(opcode, 0x08..=0x0B | 0x40 | 0x41),
        _ => false,
    }
}

/// Whether a VEX instruction reads or changes MXCSR and has no exact handler,
/// as VCVTPS2PH does.
pub(crate) fn vex_uses_mxcsr(map: u8, pp: u8, opcode: u8) -> bool {
    match map {
        1 => {
            matches!(opcode, 0x2A | 0x2C..=0x2F | 0x51 | 0x58..=0x5F | 0xC2 | 0xE6)
                || (matches!(opcode, 0x7C | 0x7D | 0xD0) && matches!(pp, P66 | F2))
        }
        2 => pp == P66 && matches!(opcode, 0x13 | 0x96..=0x9F | 0xA6..=0xAF | 0xB6..=0xBF),
        3 => pp == P66 && matches!(opcode, 0x08..=0x0B | 0x40 | 0x41),
        _ => false,
    }
}

/// Whether the EVEX instruction `opcode` in `ctx` needs its lifted operations.
///
/// This includes the AVX10.2 dot products and minimum/maximum instructions,
/// whose handlers ignore the opmask, the broadcast and the compressed
/// displacement.
pub(crate) fn evex_needs_operations(
    cpu: &mut X86_64Vcpu,
    ctx: &InsnContext,
    map: u8,
    opcode: u8,
) -> bool {
    let Some(prefix) = &ctx.evex else {
        return false;
    };
    let pp = prefix.pp;
    (evex_uses_mxcsr(map, pp, opcode)
        || (map == 2 && matches!(opcode, 0x50 | 0x51) && pp != P66)
        || (map == 2 && matches!(opcode, 0xD2 | 0xD3))
        || (masks_memory(ctx, map, opcode) && !operand_is_plain_ram(cpu, ctx, map, opcode)))
        && has_extension(cpu, ctx)
}

/// Whether the instruction may access its whole memory operand, and the operand
/// is in RAM. The elements that an opmask leaves out then neither fault nor reach
/// a device, so that a handler can read them. The handlers of stores write only
/// the selected elements.
fn operand_is_plain_ram(cpu: &mut X86_64Vcpu, ctx: &InsnContext, map: u8, opcode: u8) -> bool {
    /// Bytes of the longest operand, and the largest factor of a compressed
    /// displacement.
    const LONGEST: i64 = 64;
    const PAGE: u64 = 0x1000;

    #[cfg(test)]
    if OPERATIONS_ONLY.get() {
        return false;
    }
    let Some(form) = EvexForm::decode(ctx, map, opcode, cpu.apx_enabled()) else {
        return false;
    };
    let Ok((address, address_bytes)) = cpu.decode_modrm_addr(ctx, ctx.cursor) else {
        return false;
    };
    let displacement = if form.modrm >> 6 == 1 {
        i64::from(ctx.bytes[ctx.cursor + address_bytes] as i8)
    } else {
        0
    };
    // The ranges below do not wrap at the address size.
    let wraps = !cpu.sregs.cs.l || ctx.address_size_override;
    if wraps && displacement != 0 {
        return false;
    }
    if let Some(StoredOperand {
        factor,
        length,
        element,
    }) = stored_operand(&form)
    {
        let start = address.wrapping_add_signed(displacement * (factor - 1));
        let elements = u64::MAX >> (64 - length / element);
        let selected = cpu.regs.k[usize::from(form.mask)] & elements;
        // The check marks every page as dirty. A store into the first page alone
        // does not change the second one, and one without elements changes none.
        return selected != 0
            && start % PAGE + length <= PAGE
            && cpu
                .mmu
                .write_range_is_plain_ram(start, length as usize, &cpu.sregs);
    }
    // The factor for a load depends on the instruction. This range includes the
    // operands for all factors.
    let scaling = displacement * (LONGEST - 1);
    let start = address.wrapping_add_signed(scaling.min(0));
    let length = (scaling.abs() + LONGEST) as usize;
    cpu.mmu.read_range_is_plain_ram(start, length, &cpu.sregs)
}

/// An operand that a masked instruction stores.
struct StoredOperand {
    /// Factor of the compressed displacement.
    factor: i64,
    /// Bytes of the operand and of the element that one bit of the opmask
    /// selects.
    length: u64,
    element: u64,
}

fn stored_operand(form: &EvexForm) -> Option<StoredOperand> {
    if !form.has_memory_destination() {
        return None;
    }
    let vector = 16 << form.length.min(2);
    let by_width = |wide, narrow| if form.w { wide } else { narrow };
    let packed = |length, element| StoredOperand {
        factor: length as i64,
        length,
        element,
    };
    Some(match (form.map, form.opcode) {
        // VMOVSS, VMOVSD and VMOVSH.
        (1, 0x11) if form.pp == F3 => packed(4, 4),
        (1, 0x11) if form.pp == F2 => packed(8, 8),
        (5, _) => packed(2, 2),
        // VMOVDQU8 and VMOVDQU16.
        (1, 0x7F) if form.pp == F2 => packed(vector, by_width(2, 1)),
        // Truncation from words to bytes, doublewords to bytes, quadwords to
        // bytes, doublewords to words, quadwords to words and quadwords to
        // doublewords.
        (2, 0x10..=0x3F) => match form.opcode & 0xF {
            0 => packed(vector / 2, 1),
            1 => packed(vector / 4, 1),
            2 => packed(vector / 8, 1),
            3 => packed(vector / 2, 2),
            4 => packed(vector / 4, 2),
            _ => packed(vector / 2, 4),
        },
        // VPCOMPRESSB and VPCOMPRESSW, VCOMPRESSPS and VPCOMPRESSD.
        (2, opcode) => {
            let element = if opcode == 0x63 {
                by_width(2, 1)
            } else {
                by_width(8, 4)
            };
            StoredOperand {
                factor: element as i64,
                length: vector,
                element,
            }
        }
        // Extraction of 128 bits and of 256 bits.
        (3, 0x19 | 0x39) => packed(16, by_width(8, 4)),
        (3, _) => packed(32, by_width(8, 4)),
        _ => packed(vector, by_width(8, 4)),
    })
}

/// Whether an EVEX instruction other than VCVTPS2PH reads or changes MXCSR.
pub(super) fn evex_uses_mxcsr(map: u8, pp: u8, opcode: u8) -> bool {
    match map {
        1 => matches!(
            opcode,
            0x2A | 0x2C..=0x2F | 0x51 | 0x58..=0x5F | 0x78..=0x7B | 0xC2 | 0xE6
        ),
        2 => match opcode {
            0x13 | 0x2C | 0x2D | 0x42 | 0x43 | 0x4C..=0x4F | 0xC8 | 0xCA..=0xCD => pp == P66,
            0x9A | 0x9B | 0xAA | 0xAB => pp == P66 || pp == F2,
            0x96..=0x9F | 0xA6..=0xAF | 0xB6..=0xBF => pp == P66,
            _ => false,
        },
        3 => matches!(
            opcode,
            0x08..=0x0B | 0x26 | 0x27 | 0x50..=0x57 | 0x66 | 0x67 | 0xC2
        ),
        // All instructions except the moves.
        5 => !matches!(opcode, 0x10 | 0x11 | 0x6E | 0x7E),
        6 => true,
        _ => false,
    }
}

/// Whether `cpu` has the extension of the instruction in `ctx`, provided that
/// the lifter knows the instruction.
pub(crate) fn has_extension(cpu: &X86_64Vcpu, ctx: &InsnContext) -> bool {
    !Extensions::of(cpu).has_no_instruction(mode(cpu), &ctx.bytes[..ctx.bytes_len])
}

/// Whether the opmask of an EVEX instruction selects elements in memory.
fn masks_memory(ctx: &InsnContext, map: u8, opcode: u8) -> bool {
    let has_opmask = match map {
        // APX gives the field another meaning in promoted instructions.
        1 => !matches!(opcode, 0x90..=0x93),
        // Instructions with a vector index record their progress in the opmask.
        2 => !matches!(
            opcode,
            0x90..=0x93 | 0xA0..=0xA3 | 0xC6 | 0xC7 | 0xE0..=0xFF
        ),
        // VCVTPS2PH, VEXTRACTF and VEXTRACTI have handlers with exact faults.
        3 => !matches!(opcode, 0x19 | 0x1B | 0x1D | 0x39 | 0x3B | 0xF0),
        5 | 6 => true,
        _ => false,
    };
    has_opmask
        && ctx.evex.as_ref().is_some_and(|prefix| prefix.aaa != 0)
        && ctx.peek_u8().is_ok_and(|modrm| modrm >> 6 != 3)
}

#[cfg(test)]
thread_local! {
    static HANDLERS_ONLY: Cell<bool> = const { Cell::new(false) };
    static OPERATIONS_ONLY: Cell<bool> = const { Cell::new(false) };
    static EVALUATIONS: Cell<u64> = const { Cell::new(0) };
}

/// Error of an instruction without a handler while [`with_handlers`] is active.
#[cfg(test)]
pub(crate) const NO_HANDLER: &str = "no direct handler";

/// Instructions that this thread has executed with their operations.
#[cfg(test)]
pub(crate) fn evaluations() -> u64 {
    EVALUATIONS.get()
}

/// Whether [`with_handlers`] is active.
#[cfg(test)]
pub(crate) fn handlers_only() -> bool {
    HANDLERS_ONLY.get()
}

/// Run `body` with the direct handlers in place of the lifted operations, which
/// gives comparisons an implementation that does not share code with SMIR.
#[cfg(test)]
pub(crate) fn with_handlers<T>(body: impl FnOnce() -> T) -> T {
    let before = HANDLERS_ONLY.replace(true);
    let result = body();
    HANDLERS_ONLY.set(before);
    result
}

/// Whether [`with_operations`] is active.
#[cfg(test)]
pub(crate) fn operations_only() -> bool {
    OPERATIONS_ONLY.get()
}

/// Run `body` with the lifted operations wherever the interpreter chooses
/// between them and another implementation.
#[cfg(test)]
pub(crate) fn with_operations<T>(body: impl FnOnce() -> T) -> T {
    let before = OPERATIONS_ONLY.replace(true);
    let result = body();
    OPERATIONS_ONLY.set(before);
    result
}

/// An instruction and the operations that perform it.
struct Lifted {
    rip: u64,
    mode: X86LiftMode,
    /// The instruction without the bytes behind it.
    bytes: Box<[u8]>,
    ops: Box<[SmirOp]>,
    /// Vector registers to copy before the operations and after them.
    vectors_used: u32,
    vectors_written: u32,
}

struct Evaluator {
    interpreter: SmirInterpreter,
    context: SmirContext,
    lifted: Vec<Option<Lifted>>,
}

impl Evaluator {
    fn new() -> Self {
        Self {
            interpreter: SmirInterpreter::new(),
            context: SmirContext::new_x86_64(),
            lifted: std::iter::repeat_with(|| None).take(ENTRIES).collect(),
        }
    }
}

thread_local! {
    static EVALUATOR: Cell<Option<Box<Evaluator>>> = const { Cell::new(None) };
}

fn vector_index(reg: &VReg) -> Option<u8> {
    match reg {
        VReg::Arch(ArchReg::X86(X86Reg::Xmm(n) | X86Reg::Ymm(n) | X86Reg::Zmm(n))) => Some(n & 31),
        _ => None,
    }
}

fn vector_set(registers: Vec<VReg>) -> u32 {
    registers
        .iter()
        .filter_map(vector_index)
        .fold(0, |set, index| set | 1 << index)
}

/// Lift the instruction at `rip`, or return `None` if the lifter does not know
/// it or `bytes` ends within it.
fn lift(rip: u64, mode: X86LiftMode, bytes: &[u8]) -> Option<Lifted> {
    let mut lifter = X86_64Lifter::strict();
    lifter.set_mode(mode);
    lifter.set_segmented_addressing(mode != X86LiftMode::Mode64);
    lifter.set_sse_alignment_checks(true);
    let result = lifter
        .lift_insn(rip, bytes, &mut LiftContext::new(SourceArch::X86_64))
        .ok()?;
    if !matches!(result.control_flow, ControlFlow::Fallthrough) {
        return None;
    }
    let (mut read, mut written) = (0, 0);
    for op in &result.ops {
        read |= vector_set(op.kind.source_vregs());
        written |= vector_set(op.kind.dests());
    }
    Some(Lifted {
        rip,
        mode,
        bytes: bytes.get(..result.bytes_consumed)?.into(),
        ops: result.ops.into(),
        // Some instructions keep a part of their destination.
        vectors_used: read | written,
        vectors_written: written,
    })
}

fn mode(cpu: &X86_64Vcpu) -> X86LiftMode {
    match (cpu.sregs.cs.l, cpu.sregs.cs.db) {
        (true, _) => X86LiftMode::Mode64,
        (false, true) => X86LiftMode::Mode32,
        (false, false) => X86LiftMode::Mode16,
    }
}

/// Whether `ctx` holds an instruction that `cpu` has.
pub(crate) fn is_instruction(cpu: &X86_64Vcpu, ctx: &InsnContext) -> bool {
    let bytes = &ctx.bytes[..ctx.bytes_len];
    has_extension(cpu, ctx) && lift(cpu.regs.rip, mode(cpu), bytes).is_some()
}

/// Execute the instruction in `ctx`. Returns `None` without any effect if it has
/// to run in its handler.
pub(crate) fn execute(
    cpu: &mut X86_64Vcpu,
    ctx: &mut InsnContext,
) -> Option<Result<Option<VcpuExit>>> {
    #[cfg(test)]
    if handlers_only() {
        return None;
    }
    let mode = mode(cpu);
    let rip = cpu.regs.rip;
    let bytes = &ctx.bytes[..ctx.bytes_len];

    // A device callback cannot reach this function, but would get its own
    // evaluator.
    let mut evaluator = EVALUATOR
        .take()
        .unwrap_or_else(|| Box::new(Evaluator::new()));
    let slot = (rip ^ (rip >> 8)) as usize % ENTRIES;
    let is_current = evaluator.lifted[slot].as_ref().is_some_and(|lifted| {
        lifted.rip == rip && lifted.mode == mode && bytes.starts_with(&lifted.bytes)
    });
    if !is_current {
        evaluator.lifted[slot] = lift(rip, mode, bytes);
    }
    let Evaluator {
        interpreter,
        context,
        lifted,
    } = &mut *evaluator;
    let result = lifted[slot]
        .as_ref()
        .and_then(|lifted| run(cpu, ctx, interpreter, context, lifted));
    #[cfg(test)]
    if result.is_some() {
        EVALUATIONS.set(EVALUATIONS.get() + 1);
    }
    EVALUATOR.set(Some(evaluator));
    result
}

fn run(
    cpu: &mut X86_64Vcpu,
    ctx: &mut InsnContext,
    interpreter: &SmirInterpreter,
    context: &mut SmirContext,
    lifted: &Lifted,
) -> Option<Result<Option<VcpuExit>>> {
    cpu.materialize_flags();
    context.exit_reason = None;
    context.pc = lifted.rip;
    context.vregs.clear();
    context.flags.lazy = None;
    context.flags.materialized = MaterializedFlags::from_rflags(cpu.regs.rflags);
    let ArchRegState::X86_64(x86) = &mut context.arch_regs else {
        return None;
    };
    import_registers(cpu, x86, lifted);

    let is_vector = alignment::is_compressed_vector(ctx);
    let checks_alignment = cpu.alignment_checks_enabled() && !is_vector;
    let mut memory = CpuMemory {
        cpu: &mut *cpu,
        error: None,
        operand: is_vector.then_some(Operand::VECTOR),
        stores: Vec::new(),
    };
    for op in &lifted.ops {
        if checks_alignment {
            memory.operand = alignment::operand(&lifted.ops, &op.kind);
        }
        let result = interpreter.execute_op(context, &mut memory, op);
        if let Some(error) = memory.error.take() {
            return Some(Err(error));
        }
        if result.is_err() {
            return None;
        }
        let Some(reason) = context.exit_reason.take() else {
            continue;
        };
        return match reason {
            ExitReason::SimdFloatingPoint { .. } => {
                if let ArchRegState::X86_64(x86) = &context.arch_regs {
                    cpu.mxcsr = x86.mxcsr;
                }
                let vector = if cpu.sregs.cr4 & CR4_OSXMMEXCPT != 0 {
                    SIMD_FLOATING_POINT_EXCEPTION
                } else {
                    UNDEFINED_INSTRUCTION
                };
                Some(cpu.inject_exception(vector, None).map(|_| None))
            }
            ExitReason::Undefined { .. } => Some(cpu.inject_undefined_instruction()),
            ExitReason::GeneralProtection { error_code, .. } => {
                Some(Err(Error::GeneralProtection {
                    error_code: error_code.into(),
                }))
            }
            _ => None,
        };
    }
    for (address, bytes) in std::mem::take(&mut memory.stores) {
        if let Err(error) = memory.commit(address, &bytes) {
            return Some(Err(error));
        }
    }

    context.flags.materialize_all();
    let rflags = context.flags.materialized.to_rflags();
    let ArchRegState::X86_64(x86) = &context.arch_regs else {
        return None;
    };
    export_registers(cpu, x86, lifted);
    cpu.regs.rflags = (cpu.regs.rflags & !STATUS_FLAGS) | (rflags & STATUS_FLAGS);
    // The dispatchers compare RIP with the cursor to see whether the
    // instruction has completed.
    ctx.cursor = lifted.bytes.len();
    cpu.regs.rip = lifted.rip.wrapping_add(ctx.cursor as u64);
    Some(Ok(None))
}

fn import_registers(cpu: &X86_64Vcpu, x86: &mut X86RegState, lifted: &Lifted) {
    for (index, value) in x86.gpr.iter_mut().enumerate() {
        *value = cpu.get_reg(index as u8, 8);
    }
    x86.rip = lifted.rip;
    x86.rflags = cpu.regs.rflags;
    x86.fs_base = cpu.sregs.fs.base;
    x86.gs_base = cpu.sregs.gs.base;
    x86.es_cache.base = cpu.sregs.es.base;
    x86.cs_cache.base = cpu.sregs.cs.base;
    x86.ss_cache.base = cpu.sregs.ss.base;
    x86.ds_cache.base = cpu.sregs.ds.base;
    x86.k = cpu.regs.k;
    x86.mm = cpu.regs.mm;
    for index in (0..32).filter(|index| lifted.vectors_used & (1 << index) != 0) {
        let register = &mut x86.xmm[index];
        *register = [0; 16];
        if index < 16 {
            register[..2].copy_from_slice(&cpu.regs.xmm[index]);
            register[2..4].copy_from_slice(&cpu.regs.ymm_high[index]);
            register[4..8].copy_from_slice(&cpu.regs.zmm_high[index]);
        } else {
            register[..8].copy_from_slice(&cpu.regs.zmm_ext[index - 16]);
        }
    }
    x86.mxcsr = cpu.mxcsr;
    x86.cr0 = cpu.sregs.cr0;
    x86.cr4 = cpu.sregs.cr4;
    x86.xcr0 = cpu.xcr0;
    x86.efer = cpu.sregs.efer;
    x86.cs_l = cpu.sregs.cs.l;
    x86.cpl = cpu.cpl();
    x86.apx_enabled = cpu.apx;
    x86.xeon_phi_avx512 = cpu.xeon_phi_avx512;
}

fn export_registers(cpu: &mut X86_64Vcpu, x86: &X86RegState, lifted: &Lifted) {
    for (index, value) in x86.gpr.iter().enumerate() {
        cpu.set_reg(index as u8, *value, 8);
    }
    cpu.regs.k = x86.k;
    // The dispatcher performs the transition to MMX state.
    cpu.regs.mm = x86.mm;
    for index in (0..32).filter(|index| lifted.vectors_written & (1 << index) != 0) {
        let register = &x86.xmm[index];
        if index < 16 {
            cpu.regs.xmm[index].copy_from_slice(&register[..2]);
            cpu.regs.ymm_high[index].copy_from_slice(&register[2..4]);
            cpu.regs.zmm_high[index].copy_from_slice(&register[4..8]);
        } else {
            cpu.regs.zmm_ext[index - 16].copy_from_slice(&register[..8]);
        }
    }
    cpu.mxcsr = x86.mxcsr;
}

/// Guest memory of the vCPU. Stores wait until the instruction has completed.
struct CpuMemory<'a> {
    cpu: &'a mut X86_64Vcpu,
    /// The fault that ended the last access.
    error: Option<Error>,
    /// The operand of the current operation. An access without one is an operand
    /// itself.
    operand: Option<Operand>,
    stores: Vec<(GuestAddr, Vec<u8>)>,
}

/// Largest access of the scalar memory functions that fits into `bytes`.
fn access_size(bytes: usize) -> usize {
    match bytes {
        8.. => 8,
        4..=7 => 4,
        2 | 3 => 2,
        _ => 1,
    }
}

impl CpuMemory<'_> {
    /// Linear addresses outside 64-bit mode have 32 bits.
    fn linear(&self, address: GuestAddr) -> GuestAddr {
        if self.cpu.sregs.cs.l {
            address
        } else {
            address & u64::from(u32::MAX)
        }
    }

    /// Raise #AC for an access of `length` bytes at `address`.
    fn check_alignment(
        &self,
        address: GuestAddr,
        length: usize,
        access: MemoryAccessKind,
    ) -> Result<()> {
        let Operand { bytes, offset } = self.operand.unwrap_or(Operand {
            bytes: length,
            offset: 0,
        });
        let start = self.linear(address.wrapping_add_signed(-offset));
        self.cpu.check_operand_alignment(start, bytes, access)
    }

    fn fault(&mut self, addr: GuestAddr, write: bool, error: Error) -> MemoryError {
        self.error = Some(error);
        MemoryError::AccessViolation { addr, write }
    }

    fn commit(&mut self, address: GuestAddr, bytes: &[u8]) -> Result<()> {
        let mut offset = 0;
        while offset < bytes.len() {
            let size = access_size(bytes.len() - offset);
            let mut value = [0; 8];
            value[..size].copy_from_slice(&bytes[offset..offset + size]);
            let address = self.linear(address.wrapping_add(offset as u64));
            self.cpu
                .write_mem_part(address, u64::from_le_bytes(value), size as u8)?;
            offset += size;
        }
        Ok(())
    }

    /// Refuse an access that no vector instruction makes.
    fn unexpected(&self, addr: GuestAddr, write: bool) -> MemoryError {
        MemoryError::AccessViolation { addr, write }
    }
}

impl SmirMemory for CpuMemory<'_> {
    fn read(&mut self, addr: GuestAddr, buf: &mut [u8]) -> std::result::Result<(), MemoryError> {
        if let Err(error) = self.check_alignment(addr, buf.len(), MemoryAccessKind::Read) {
            return Err(self.fault(addr, false, error));
        }
        let mut offset = 0;
        while offset < buf.len() {
            let size = access_size(buf.len() - offset);
            let address = self.linear(addr.wrapping_add(offset as u64));
            match self.cpu.read_mem_part(address, size as u8) {
                Ok(value) => {
                    buf[offset..offset + size].copy_from_slice(&value.to_le_bytes()[..size]);
                }
                Err(error) => return Err(self.fault(addr, false, error)),
            }
            offset += size;
        }
        Ok(())
    }

    fn write(&mut self, addr: GuestAddr, data: &[u8]) -> std::result::Result<(), MemoryError> {
        let address = self.linear(addr);
        let checked = self
            .check_alignment(addr, data.len(), MemoryAccessKind::Write)
            .and_then(|()| self.cpu.preflight_vector_store(address, data.len()));
        if let Err(error) = checked {
            return Err(self.fault(addr, true, error));
        }
        self.stores.push((addr, data.to_vec()));
        Ok(())
    }

    fn atomic_load(
        &mut self,
        addr: GuestAddr,
        _size: MemWidth,
        _order: MemoryOrder,
    ) -> std::result::Result<u64, MemoryError> {
        Err(self.unexpected(addr, false))
    }

    fn atomic_store(
        &mut self,
        addr: GuestAddr,
        _value: u64,
        _size: MemWidth,
        _order: MemoryOrder,
    ) -> std::result::Result<(), MemoryError> {
        Err(self.unexpected(addr, true))
    }

    fn compare_and_swap(
        &mut self,
        addr: GuestAddr,
        _expected: u64,
        _new: u64,
        _size: MemWidth,
        _success_order: MemoryOrder,
        _failure_order: MemoryOrder,
    ) -> std::result::Result<(u64, bool), MemoryError> {
        Err(self.unexpected(addr, true))
    }

    fn atomic_rmw(
        &mut self,
        addr: GuestAddr,
        _op: AtomicOp,
        _operand: u64,
        _size: MemWidth,
        _order: MemoryOrder,
    ) -> std::result::Result<u64, MemoryError> {
        Err(self.unexpected(addr, true))
    }

    fn load_exclusive(
        &mut self,
        addr: GuestAddr,
        _size: MemWidth,
    ) -> std::result::Result<u64, MemoryError> {
        Err(self.unexpected(addr, false))
    }

    fn store_exclusive(
        &mut self,
        addr: GuestAddr,
        _value: u64,
        _size: MemWidth,
    ) -> std::result::Result<bool, MemoryError> {
        Err(self.unexpected(addr, true))
    }

    fn clear_exclusive(&mut self) {}

    fn fence(&mut self, _kind: FenceKind) {}

    fn probe(
        &self,
        _addr: GuestAddr,
        _size: usize,
        _write: bool,
    ) -> std::result::Result<(), MemoryError> {
        // The access itself reports the fault.
        Ok(())
    }
}
