//! Stack frame of a staged block and the location of every value in it.

use super::super::{X86_64Lowerer, X86Emitter};
use crate::regalloc::PhysReg;
use crate::{LowerError, X86_STATE_PTR_AT_RBP};
use rax_smir::ir::ops::SmirOp;
use rax_smir::ir::types::{DispSize, OpWidth, SrcOperand, VReg, VirtualId};
use std::collections::{BTreeMap, HashMap, HashSet};

/// Frame slots of the guest registers that the block uses as scratch.
const SCRATCH: [(PhysReg, i32); 3] = [(PhysReg::Rax, 0), (PhysReg::Rcx, 8), (PhysReg::Rdx, 16)];
/// Status flags on entry to the block, in `LAHF`/`SETO` form.
const ENTRY_FLAGS: i32 = 24;
/// Status flags after the last completed operation, in the same form.
const CURRENT_FLAGS: i32 = 32;
/// Evaluated guest address of the current memory access.
pub(super) const ADDRESS: i32 = 40;
/// Value of the current memory access, or a temporary of an operation.
pub(super) const VALUE: i32 = 48;
const FIRST_VALUE_SLOT: i32 = 56;
/// Bound on the frame size. Lifted scalar instructions need far less.
const MAX_FRAME: i32 = 1024;

/// Error for an operation or operand that has no staged form.
pub(super) fn unsupported(what: impl Into<String>) -> LowerError {
    LowerError::UnsupportedOp {
        op: format!("staged block: {}", what.into()),
    }
}

/// Host register that holds a guest register outside the frame. RAX, RCX and
/// RDX are in the frame, and the state file holds RSP, RBP and R16 to R31.
fn host_register(index: u8) -> Option<PhysReg> {
    Some(match index {
        3 => PhysReg::Rbx,
        6 => PhysReg::Rsi,
        7 => PhysReg::Rdi,
        8 => PhysReg::R8,
        9 => PhysReg::R9,
        10 => PhysReg::R10,
        11 => PhysReg::R11,
        12 => PhysReg::R12,
        13 => PhysReg::R13,
        14 => PhysReg::R14,
        15 => PhysReg::R15,
        _ => return None,
    })
}

/// Current home of a value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) enum Location {
    Immediate(i64),
    /// Offset from the stack pointer while the frame is open.
    Slot(i32),
    Host(PhysReg),
    /// Offset in the guest state file.
    State(i32),
}

/// Host stack slots of one staged block.
#[derive(Debug, Default)]
pub(super) struct Frame {
    virtuals: HashMap<VirtualId, i32>,
    /// Virtual registers that an operation reads.
    reads: HashSet<VirtualId>,
    /// Slots for the new values of the guest registers that the block writes.
    shadows: BTreeMap<u8, i32>,
    pub(super) size: i32,
}

impl Frame {
    pub(super) fn new(ops: &[SmirOp]) -> Result<Self, LowerError> {
        let mut frame = Self::default();
        let mut next = FIRST_VALUE_SLOT;
        let mut allocate = || {
            next += 8;
            next - 8
        };
        for op in ops {
            for register in op.kind.dests() {
                if let Some(index) = X86_64Lowerer::x86_gpr_index(register) {
                    frame.shadows.entry(index).or_insert_with(&mut allocate);
                } else if let VReg::Virtual(id) = register {
                    frame.virtuals.entry(id).or_insert_with(&mut allocate);
                }
            }
            for register in op.kind.source_vregs() {
                if let VReg::Virtual(id) = register {
                    frame.reads.insert(id);
                }
            }
        }
        // The stack pointer stays 16-byte aligned for helper calls.
        frame.size = (next + 15) & !15;
        if frame.size > MAX_FRAME {
            return Err(unsupported("too many values"));
        }
        Ok(frame)
    }
}

/// Emission state of one staged block.
///
/// RAX, RCX, RDX and the host flags are scratch between operations. All other
/// host registers keep their architectural contents until the block commits.
pub(super) struct StagedBlock<'a> {
    pub(super) lowerer: &'a mut X86_64Lowerer,
    frame: Frame,
    pub(super) guest_pc: u64,
    /// Slot with the current guest status flags. `None` while only the host
    /// flags hold them.
    flag_slot: Option<i32>,
    /// Whether the host flags are the current guest status flags.
    host_flags: bool,
    /// Guest registers whose current value is in their shadow slot.
    shadowed: u32,
    /// Virtual registers that hold a value.
    defined: HashSet<VirtualId>,
}

impl<'a> StagedBlock<'a> {
    pub(super) fn new(lowerer: &'a mut X86_64Lowerer, frame: Frame, guest_pc: u64) -> Self {
        Self {
            lowerer,
            frame,
            guest_pc,
            flag_slot: Some(ENTRY_FLAGS),
            host_flags: true,
            shadowed: 0,
            defined: HashSet::new(),
        }
    }

    pub(super) fn emit(&mut self) -> X86Emitter<'_> {
        X86Emitter::new(&mut self.lowerer.code)
    }

    pub(super) fn bytes(&mut self, bytes: &[u8]) {
        self.lowerer.code.emit_bytes(bytes);
    }

    pub(super) fn frame_size(&self) -> i32 {
        self.frame.size
    }

    /// Whether an operation of the block reads the virtual register. A result
    /// without a reader needs no code, and stays undefined.
    pub(super) fn is_read(&self, register: VReg) -> bool {
        matches!(register, VReg::Virtual(id) if self.frame.reads.contains(&id))
    }

    pub(super) fn load_slot(&mut self, dst: PhysReg, slot: i32) {
        self.load(dst, Location::Slot(slot));
    }

    pub(super) fn store_slot(&mut self, slot: i32, src: PhysReg) {
        self.lowerer.emit_staged_store(slot, src);
    }

    pub(super) fn move_register(&mut self, dst: PhysReg, src: PhysReg) {
        self.emit().emit_mov_rr(dst, src, OpWidth::W64);
    }

    pub(super) fn load_immediate(&mut self, dst: PhysReg, value: i64) {
        self.load(dst, Location::Immediate(value));
    }

    // ------------------------------------------------------------------
    // Status flags
    // ------------------------------------------------------------------

    /// Store the host status flags in `slot`. Changes RAX only.
    fn save_host_flags(&mut self, slot: i32) {
        self.bytes(&[0x9F, 0x0F, 0x90, 0xC0]); // lahf; seto al
        self.store_slot(slot, PhysReg::Rax);
    }

    /// Keep a copy of the guest flags in the frame. The host flags do not
    /// change. May change RAX.
    pub(super) fn save_flags(&mut self) {
        if self.flag_slot.is_none() {
            self.save_host_flags(CURRENT_FLAGS);
            self.flag_slot = Some(CURRENT_FLAGS);
        }
    }

    /// Release the host flags for arithmetic that is not architectural. May
    /// change RAX.
    pub(super) fn release_flags(&mut self) {
        self.save_flags();
        self.host_flags = false;
    }

    /// Make the host flags current. May change RAX.
    pub(super) fn require_flags(&mut self) {
        if !self.host_flags {
            let slot = self
                .flag_slot
                .expect("the guest flags are in the host flags or in a slot");
            self.lowerer.emit_staged_flags(slot);
            self.host_flags = true;
        }
    }

    /// The host flags now hold the only copy of the guest flags.
    pub(super) fn define_flags(&mut self) {
        self.flag_slot = None;
        self.host_flags = true;
    }

    /// The host flags no longer matter. The guest flags must be in a slot.
    pub(super) fn discard_host_flags(&mut self) {
        debug_assert!(self.flag_slot.is_some());
        self.host_flags = false;
    }

    /// Replace the guest flags in `mask` with the flags in RAX. Both use the
    /// `LAHF`/`SETO` form. Changes RAX and RCX.
    pub(super) fn merge_flags(&mut self, mask: u32) {
        let slot = self
            .flag_slot
            .expect("a partial flag update keeps the previous flags in a slot");
        self.load_slot(PhysReg::Rcx, slot);
        let mut emitter = self.emit();
        emitter.emit_and_ri(PhysReg::Rax, i64::from(mask), OpWidth::W32);
        emitter.emit_and_ri(PhysReg::Rcx, i64::from(!mask as i32), OpWidth::W32);
        emitter.emit_or_rr(PhysReg::Rax, PhysReg::Rcx, OpWidth::W32);
        self.write_flags();
    }

    /// Load the guest flags in `LAHF`/`SETO` form.
    pub(super) fn read_flags(&mut self, dst: PhysReg) {
        self.release_flags();
        let slot = self.flag_slot.expect("released flags are in a slot");
        self.load_slot(dst, slot);
    }

    /// Set the guest flags from RAX in `LAHF`/`SETO` form.
    pub(super) fn write_flags(&mut self) {
        self.store_slot(CURRENT_FLAGS, PhysReg::Rax);
        self.flag_slot = Some(CURRENT_FLAGS);
        self.host_flags = false;
    }

    // ------------------------------------------------------------------
    // Values
    // ------------------------------------------------------------------

    /// Current location of `register`. It stays valid until the register is
    /// written.
    pub(super) fn locate(&self, register: VReg) -> Result<Location, LowerError> {
        match register {
            VReg::Imm(value) => Ok(Location::Immediate(value)),
            VReg::Virtual(id) if self.defined.contains(&id) => {
                Ok(Location::Slot(self.frame.virtuals[&id]))
            }
            VReg::Virtual(_) => Err(unsupported("undefined virtual register")),
            VReg::Arch(_) => X86_64Lowerer::x86_gpr_index(register)
                .map(|index| self.locate_guest(index))
                .ok_or_else(|| unsupported(format!("operand {register:?}"))),
        }
    }

    fn locate_guest(&self, index: u8) -> Location {
        if self.shadowed & (1 << index) != 0 {
            Location::Slot(self.frame.shadows[&index])
        } else if let Some(&(_, slot)) = SCRATCH.get(usize::from(index)) {
            Location::Slot(slot)
        } else if let Some(host) = host_register(index) {
            Location::Host(host)
        } else {
            Location::State(i32::from(index) * 8)
        }
    }

    pub(super) fn locate_operand(&self, operand: &SrcOperand) -> Result<Location, LowerError> {
        match operand {
            SrcOperand::Reg(register) => self.locate(*register),
            SrcOperand::Imm(value) | SrcOperand::Imm64(value) => Ok(Location::Immediate(*value)),
            SrcOperand::Shifted { .. } | SrcOperand::Extended { .. } => {
                Err(unsupported("shifted or extended operand"))
            }
        }
    }

    /// Load 64 bits into a scratch register without changing any other
    /// register or the flags.
    pub(super) fn load(&mut self, dst: PhysReg, location: Location) {
        self.lowerer.emit_staged_load(dst, location);
    }

    pub(super) fn read(&mut self, dst: PhysReg, src: VReg) -> Result<(), LowerError> {
        let location = self.locate(src)?;
        self.load(dst, location);
        Ok(())
    }

    pub(super) fn read_operand(
        &mut self,
        dst: PhysReg,
        src: &SrcOperand,
    ) -> Result<(), LowerError> {
        let location = self.locate_operand(src)?;
        self.load(dst, location);
        Ok(())
    }

    /// Zero-extend the low `width` bits of a scratch register.
    pub(super) fn truncate(&mut self, register: PhysReg, width: OpWidth) {
        match width {
            OpWidth::W8 | OpWidth::W16 => {
                self.emit()
                    .emit_movzx(register, register, width, OpWidth::W32);
            }
            OpWidth::W32 => self.emit().emit_mov_rr(register, register, OpWidth::W32),
            OpWidth::W64 | OpWidth::W128 => {}
        }
    }

    /// Give `dst` a frame slot with its current value, so that a partial or
    /// conditional write finds it there. A virtual register without a value
    /// receives zero. Changes RDX only.
    pub(super) fn seed(&mut self, dst: VReg) {
        if let VReg::Virtual(id) = dst {
            if self.defined.insert(id) {
                let slot = self.frame.virtuals[&id];
                self.emit()
                    .emit_mov_mi_disp(PhysReg::Rsp, slot, DispSize::Auto, 0, OpWidth::W64);
            }
        } else if let Some(index) = X86_64Lowerer::x86_gpr_index(dst)
            && self.shadowed & (1 << index) == 0
        {
            let current = self.locate_guest(index);
            self.load(PhysReg::Rdx, current);
            let slot = self.frame.shadows[&index];
            self.store_slot(slot, PhysReg::Rdx);
            self.shadowed |= 1 << index;
        }
    }

    /// Write the result of a `width`-bit host operation in RAX to `dst` under
    /// the partial-register rules: a write of 8 or 16 bits keeps the other bits
    /// of a guest register, and a virtual register receives the zero-extended
    /// value. A 32-bit host operation has already zero-extended RAX. Changes
    /// RAX and RDX, but not the flags.
    pub(super) fn write(&mut self, dst: VReg, width: OpWidth) -> Result<(), LowerError> {
        let partial = matches!(width, OpWidth::W8 | OpWidth::W16);
        match dst {
            VReg::Virtual(id) => {
                if partial {
                    self.truncate(PhysReg::Rax, width);
                }
                let slot = self.frame.virtuals[&id];
                self.store_slot(slot, PhysReg::Rax);
                self.defined.insert(id);
                Ok(())
            }
            VReg::Arch(_) => {
                let index = X86_64Lowerer::x86_gpr_index(dst)
                    .ok_or_else(|| unsupported(format!("destination {dst:?}")))?;
                if partial {
                    self.seed(dst);
                }
                let slot = self.frame.shadows[&index];
                let stored = if partial { width } else { OpWidth::W64 };
                self.emit()
                    .emit_mov_mr(PhysReg::Rsp, slot, PhysReg::Rax, stored);
                self.shadowed |= 1 << index;
                Ok(())
            }
            VReg::Imm(_) => Err(unsupported("immediate destination")),
        }
    }

    /// Write the low `width` bits of RAX to `dst` as [`Self::write`] does.
    pub(super) fn write_truncated(&mut self, dst: VReg, width: OpWidth) -> Result<(), LowerError> {
        if width == OpWidth::W32 {
            self.truncate(PhysReg::Rax, width);
        }
        self.write(dst, width)
    }

    // ------------------------------------------------------------------
    // Block boundaries
    // ------------------------------------------------------------------

    /// Allocate the frame and free the scratch registers.
    pub(super) fn open(&mut self) {
        let size = self.frame.size;
        self.emit().emit_lea(PhysReg::Rsp, PhysReg::Rsp, -size);
        for (register, slot) in SCRATCH {
            self.store_slot(slot, register);
        }
        self.save_host_flags(ENTRY_FLAGS);
    }

    pub(super) fn release_frame(&mut self) {
        let size = self.frame.size;
        self.emit().emit_lea(PhysReg::Rsp, PhysReg::Rsp, size);
    }

    /// Commit all guest registers that the block wrote and release the frame.
    /// The host flags must already be current. Changes no flags.
    pub(super) fn commit(&mut self) {
        let written: Vec<(u8, i32)> = self
            .frame
            .shadows
            .iter()
            .filter(|(index, _)| self.shadowed & (1 << **index) != 0)
            .map(|(&index, &slot)| (index, slot))
            .collect();
        let mut scratch = SCRATCH.map(|(_, slot)| slot);
        let mut state_loaded = false;
        for (index, slot) in written {
            if let Some(entry) = scratch.get_mut(usize::from(index)) {
                *entry = slot;
            } else if let Some(host) = host_register(index) {
                self.load_slot(host, slot);
            } else {
                if !state_loaded {
                    self.emit().emit_mov_rm(
                        PhysReg::Rcx,
                        PhysReg::Rbp,
                        X86_STATE_PTR_AT_RBP,
                        OpWidth::W64,
                    );
                    state_loaded = true;
                }
                self.load_slot(PhysReg::Rax, slot);
                let mut emitter = self.emit();
                emitter.emit_mov_mr(
                    PhysReg::Rcx,
                    i32::from(index) * 8,
                    PhysReg::Rax,
                    OpWidth::W64,
                );
                if index == 5 {
                    // The epilogue pops guest RBP from the native frame.
                    emitter.emit_mov_mr(PhysReg::Rbp, 0, PhysReg::Rax, OpWidth::W64);
                }
            }
        }
        for ((register, _), slot) in SCRATCH.into_iter().zip(scratch) {
            self.load_slot(register, slot);
        }
        self.release_frame();
    }
}

impl X86_64Lowerer {
    /// Load the status flags from a frame slot. Changes RAX.
    fn emit_staged_flags(&mut self, slot: i32) {
        self.emit_staged_load(PhysReg::Rax, Location::Slot(slot));
        self.code.emit_bytes(&[0x04, 0x7F, 0x9E]); // add al, 0x7F; sahf
    }

    pub(super) fn emit_staged_store(&mut self, slot: i32, src: PhysReg) {
        X86Emitter::new(&mut self.code).emit_mov_mr(PhysReg::Rsp, slot, src, OpWidth::W64);
    }

    /// Load 64 bits into `dst` without changing the flags.
    pub(super) fn emit_staged_load(&mut self, dst: PhysReg, location: Location) {
        let mut emitter = X86Emitter::new(&mut self.code);
        match location {
            Location::Immediate(value) => {
                let width = if u32::try_from(value).is_ok() {
                    OpWidth::W32
                } else {
                    OpWidth::W64
                };
                emitter.emit_mov_ri(dst, value, width);
            }
            Location::Slot(slot) => {
                emitter.emit_mov_rm(dst, PhysReg::Rsp, slot, OpWidth::W64);
            }
            Location::Host(register) => emitter.emit_mov_rr(dst, register, OpWidth::W64),
            Location::State(offset) => {
                emitter.emit_mov_rm(dst, PhysReg::Rbp, X86_STATE_PTR_AT_RBP, OpWidth::W64);
                emitter.emit_mov_rm(dst, dst, offset, OpWidth::W64);
            }
        }
    }

    /// Restore the scratch registers and flags of the block's entry. All other
    /// guest registers still hold their entry values.
    pub(super) fn emit_staged_entry_state(&mut self) {
        self.emit_staged_flags(ENTRY_FLAGS);
        for (register, slot) in SCRATCH {
            self.emit_staged_load(register, Location::Slot(slot));
        }
    }
}
