//! Native Hexagon packets use one private array of 64-bit cells. The first
//! 32 are GPRs, the next four are predicate bytes. No guest address is ever
//! a host pointer. The vCPU owns fetch, precise rollback and retirement.
//!
//! Only the complete result of the Hexagon lifter enters this target gate.
//! The generic hot-block gate deliberately rejects packet operations.
use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::VReg;
use crate::ir::types::{Condition, FunctionId, OpWidth, SourceArch};
use crate::ir::{FunctionBuilder, SmirFunction, Terminator};
use crate::lift::hexagon::HexagonLifter;
use crate::lift::{ControlFlow, LiftContext, SmirLifter};
use crate::lower::CodeBuffer;
use crate::optimize::{OptLevel, optimize_function};
use crate::runtime::executable_memory::ExecutableMemory;
use rax_core::guest::HexagonIsa;
use rax_model_hexagon::clocks::Profile;
use rax_state::hexagon::HexagonRegisters;

#[cfg(any(test, target_arch = "aarch64"))]
mod aarch64;
mod controls;
mod flow;
mod memory;
pub use memory::{Access, Action, IndexOp, IndexedIo, Transfer, TransferKind, VectorIo};
mod scalar;
mod vectors;
pub use controls::PacketState;
#[cfg(test)]
mod tests;
#[cfg(any(test, target_arch = "x86_64"))]
mod x86_64;

const PRED: usize = 32;
const OLD_PRED: usize = 36;
const CLAIMS: usize = 40;
const CONFLICT: usize = 41;
const NEXT_PC: usize = 42;
const STICKY: usize = 43;
// Scratch slots are private to a single operation. Every read follows
// a write in that operation, even when reusing the vCPU's frame.
const CONTROL: usize = 44;
const P3_SELECTED: usize = CONTROL + 32;
const SCRATCH: usize = P3_SELECTED + 1;
const FRAME_FAULT: usize = memory::VALUE + 1;
const SYSTEM_IN: usize = FRAME_FAULT + 1;
// Slot 3 owns either a register pair or one cell per hardware thread.
const MAX_THREADS: usize = rax_model_hexagon::hardware::MAX_THREADS;
const SYSTEM_OUT: usize = SYSTEM_IN + MAX_THREADS;
const RETURN_PC: usize = SYSTEM_OUT + MAX_THREADS;
const FIRST_TEMP: usize = RETURN_PC + 1;

/// A checked store can precede a precise frame exception. A rejected
/// packet has no outcome and must use the direct engine instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Ready,
    Exception(u8),
}

// DECbin reserves a bounded lookup table before its virtual registers.
const CABAC_ROWS: usize = 64;
// A64 unsigned scaled offsets have 12 bits. Both emitters use the same
// bound even for a sparse virtual register numbering after optimization.
const MAX_CELLS: usize = 4096;

#[derive(Clone, Copy)]
enum Reg {
    A,
    B,
    C,
}
#[derive(Clone, Copy)]
enum Binary {
    Add,
    Sub,
    And,
    Or,
    Xor,
    Mul,
    Shl,
    Shr,
    Sar,
    Rol,
    Ror,
}
use Binary::*;
use Reg::*;

/// Caller-saved scratch registers. Binary operations replace A with A op B.
/// Compare produces a boolean in A. Select uses C != 0 to choose A over B.
trait Host {
    fn load(&mut self, reg: Reg, cell: usize);
    fn store(&mut self, cell: usize, reg: Reg);
    fn immediate(&mut self, reg: Reg, value: u64);
    fn copy(&mut self, dst: Reg, src: Reg, width: OpWidth);
    fn binary(&mut self, op: Binary, width: OpWidth);
    fn compare(&mut self, cond: Condition, width: OpWidth) -> Option<()>;
    fn select(&mut self);
    /// Return the number of zero bits at one end, including for zero.
    fn count_zeros(&mut self, leading: bool, width: OpWidth);
    fn byte_reverse(&mut self, width: OpWidth);
    /// True if the host emitted a direct bit reversal instruction.
    fn bit_reverse(&mut self, _width: OpWidth) -> bool {
        false
    }
    /// Replace A by the packed row at FIRST_TEMP + (A & 63).
    fn cabac_row(&mut self);
    /// Read cell A & 15 of an allocated 16-cell input span into A.
    fn indexed_chunk(&mut self, base: usize);
    /// A = bins[A & 511]. The store uses B as its index and A as data.
    /// Both operations stay inside one private 512-cell histogram.
    fn load_bin(&mut self, bins: vectors::Bins);
    fn store_bin(&mut self, bins: vectors::Bins);
    /// The chunk index is a private host counter. No guest operation can
    /// read or overwrite it. Each indexed access uses base + index.
    fn begin_chunks(&mut self) -> usize;
    fn chunk_index(&mut self, reg: Reg);
    fn load_chunk(&mut self, reg: Reg, base: usize);
    fn store_chunk(&mut self, base: usize, reg: Reg);
    fn end_chunks(&mut self, start: usize, count: usize) -> Option<()>;
    fn fence(&mut self);
    /// End a leaf. The returned code length is a valid boundary
    /// between two leaves, never a guest-selected branch target.
    fn finish(&mut self) -> usize;
}

struct Layout {
    cells: usize,
    cabac: bool,
    controls: controls::Controls,
    vectors: vectors::Plan,
    transfers: Vec<memory::Boundary>,
    constant_pc: Option<u32>,
}

fn lift(
    isa: HexagonIsa,
    pc: u32,
    words: &[Option<u32>; 4],
    level: OptLevel,
) -> Option<SmirFunction> {
    let mut lifter = HexagonLifter::new(isa);
    let mut context = LiftContext::new(SourceArch::Hexagon);
    let mut builder = FunctionBuilder::new(FunctionId(0), u64::from(pc));
    let mut ended = false;
    let mut destination = None;
    for (i, word) in words.iter().enumerate() {
        let Some(word) = word else {
            if !ended {
                return None;
            }
            continue;
        };
        let parse = (word >> 14) & 3;
        if ended {
            return None;
        }
        ended = matches!(parse, 0 | 3);
        let addr = pc.wrapping_add(i as u32 * 4);
        let mut result = lifter
            .lift_insn(u64::from(addr), &word.to_le_bytes(), &mut context)
            .ok()?;
        if result.bytes_consumed != 4 {
            return None;
        }
        if ended {
            destination = Some(flow::destination(
                result.control_flow,
                addr.wrapping_add(4),
                &mut context,
                &mut result.ops,
            )?);
        } else if !matches!(result.control_flow, ControlFlow::Fallthrough) {
            return None;
        }
        for op in result.ops {
            if op.x86_hint.is_some() {
                return None;
            }
            builder.push_op(op.guest_pc, op.kind);
        }
    }
    if !ended {
        return None;
    }
    // A real exit operand prevents DCE from deleting the last use of a
    // computed target (especially the pre-link value in callr r31).
    builder.set_terminator(Terminator::IndirectBranch {
        target: destination?,
        possible_targets: Vec::new(),
    });
    let mut fun = builder.finish();
    optimize_function(&mut fun, level);
    Some(fun)
}

impl ExecutableMemory {
    /// Invoke a single Hexagon packet leaf at offset zero.
    ///
    /// # Safety
    /// The caller must own the output of the current host's Hexagon
    /// lowerer and supply its entire initialized slot array. No entry
    /// offsets, guest pointers or runtime call targets are accepted.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    unsafe fn run_hexagon(&self, slots: &mut [u64]) {
        #[cfg(target_arch = "x86_64")]
        type Entry = unsafe extern "sysv64" fn(*mut u64);
        #[cfg(target_arch = "aarch64")]
        type Entry = unsafe extern "C" fn(*mut u64);
        // SAFETY: the owner verifies the code and frame as a pair before
        // mapping. Neither emitter saves the pointer beyond this call.
        let entry: Entry = unsafe { core::mem::transmute(self.as_ptr()) };
        unsafe { entry(slots.as_mut_ptr()) };
    }
}

pub struct NativePacket {
    mapping: ExecutableMemory,
    continuations: Vec<(memory::Boundary, ExecutableMemory)>,
    layout: Layout,
}

impl NativePacket {
    pub fn compile(
        isa: HexagonIsa,
        pc: u32,
        words: &[Option<u32>; 4],
        level: OptLevel,
    ) -> Option<Self> {
        let function = lift(isa, pc, words, level)?;
        let block = function.entry_block()?;
        // Never associate a cached leaf with a different fetch image,
        // even if an optimizer altered a boundary in a valid packet.
        let crate::ir::ops::OpKind::HexagonEncodedCommit {
            isa: lifted,
            words: image,
        } = block.ops.last()?.kind
        else {
            return None;
        };
        if lifted != isa || image != words.map(|w| w.unwrap_or_default()) {
            return None;
        }
        let Terminator::IndirectBranch {
            target,
            ref possible_targets,
        } = block.terminator
        else {
            return None;
        };
        if function.blocks.len() != 1 || !possible_targets.is_empty() {
            return None;
        }
        let mut code = CodeBuffer::new();
        #[cfg(target_arch = "x86_64")]
        let mut emitter = x86_64::Emitter::new(&mut code);
        #[cfg(target_arch = "aarch64")]
        let mut emitter = aarch64::Emitter(&mut code);
        let layout = scalar::lower(&mut emitter, &block.ops, Profile::for_isa(isa), target)?;
        Self::map(code.as_slice(), layout)
    }

    fn map(code: &[u8], mut layout: Layout) -> Option<Self> {
        // Map complete leaves separately. Each starts at offset zero
        // and returns before another leaf or any runtime code can run.
        let mut steps = std::mem::take(&mut layout.transfers).into_iter().peekable();
        let entry_end = steps.peek().map_or(code.len(), |step| step.resume);
        let mapping = ExecutableMemory::new(code.get(..entry_end)?).ok()?;
        let mut continuations = Vec::with_capacity(steps.len());
        while let Some(step) = steps.next() {
            let end = steps.peek().map_or(code.len(), |next| next.resume);
            let tail = code.get(step.resume..end)?;
            if tail.is_empty() {
                return None;
            }
            continuations.push((step, ExecutableMemory::new(tail).ok()?));
        }
        Some(Self {
            mapping,
            continuations,
            layout,
        })
    }

    /// The private frame is reused, but no temporary can be read before
    /// definition. Discard all computed values on a failed write claim.
    pub fn compute(
        &self,
        registers: &HexagonRegisters,
        frame: &mut Vec<u64>,
        state: &PacketState,
        issue: impl FnMut(Transfer<'_>) -> rax_core::error::Result<Option<u64>>,
    ) -> rax_core::error::Result<Option<Outcome>> {
        // A two-access packet needs a temporary copy for a side-effect-free
        // preview. Reuse it with the vCPU frame, bounded by 2 * MAX_CELLS.
        let cells = self.layout.cells;
        let required = if self.continuations.len() == 2 {
            2 * cells
        } else {
            cells
        };
        if frame.len() < required {
            frame.resize(required, 0);
        }
        let (frame, scratch) = frame.split_at_mut(cells);
        self.layout.vectors.load(registers, frame);
        for (slot, value) in frame[..PRED].iter_mut().zip(registers.r) {
            *slot = u64::from(value);
        }
        for (index, value) in registers.p.into_iter().enumerate() {
            frame[PRED + index] = u64::from(value);
            frame[OLD_PRED + index] = u64::from(value);
        }
        frame[CLAIMS] = 0;
        frame[CONFLICT] = 0;
        frame[FRAME_FAULT] = 0;
        frame[P3_SELECTED] = 0;
        if !self.layout.controls.load_supervisor(state, frame) {
            return Ok(None);
        }
        self.layout.controls.load(registers, state, frame);
        frame[STICKY] = 0;
        if self.layout.cabac {
            frame[FIRST_TEMP..FIRST_TEMP + CABAC_ROWS].copy_from_slice(&scalar::CABAC_TABLE);
        }
        // SAFETY: only compile constructs the pair. Every address is an
        // aligned, checked cell index below layout.cells. DECbin masks
        // its index to six bits and has 64 reserved cells. Vector loops
        // traverse a checked span using a private counter from zero to
        // the span length exclusive. Indexed vector reads mask the
        // offset to four bits before adding a checked 16-cell base.
        // Histogram updates mask to nine bits within a separately
        // allocated 512-cell copy, initialized before the update loop.
        // The executable mapping is live and frame exclusively borrowed.
        unsafe { self.mapping.run_hexagon(frame) };
        self.complete_transfers(frame, scratch, issue)
    }

    pub fn publish(
        &self,
        registers: &mut HexagonRegisters,
        frame: &[u64],
        state: &mut PacketState,
    ) {
        self.layout.vectors.publish(registers, frame);
        self.layout.controls.publish(registers, state, frame);
        registers.set_pc(
            self.layout
                .constant_pc
                .unwrap_or_else(|| frame[NEXT_PC] as u32),
        );
        // OVF and the five FP exception flags become visible together.
        // Ordinary USR reads within the packet still use its entry value.
        if frame[STICKY] != 0 {
            registers.set_usr(registers.usr() | (frame[STICKY] as u32 & 0x3f));
        }
        for (slot, value) in registers.r.iter_mut().zip(&frame[..PRED]) {
            *slot = *value as u32;
        }
        // A read-only predicate may have temporary old/new SMIR writes.
        // Only actual packet writes may update the packed C4 backing word.
        for i in 0..4 {
            let pipeline = i == 3
                && state.inner_end
                && (frame[P3_SELECTED] != 0 || registers.p[3] != frame[PRED + 3] as u8);
            if pipeline || state.predicates & (1 << i) != 0 {
                registers.set_predicate(i, frame[PRED + i] as u8);
            }
        }
    }
}
