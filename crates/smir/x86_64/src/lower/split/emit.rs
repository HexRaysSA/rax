//! Emission of one split instruction: operands, borrowed registers and commits.
//!
//! RAX holds the state pointer while an instruction is open. Guest registers
//! YMM0 to YMM15 live in the host registers, and everything above them lives
//! in the state. Only instructions that keep the host flags are emitted, since
//! the host flags hold the guest flags.

use super::super::X86_64Lowerer;
use super::encoding::Evex;
use super::sse::{self, Sse};
use super::unsupported;
use crate::{
    LowerError, X86_GUEST_K_OFFSET, X86_GUEST_VECTOR_SCRATCH_OFFSET, X86_GUEST_ZMM_OFFSET,
};

/// Bytes of one half of a 512-bit register.
pub(super) const HALF: i32 = 32;

/// VEX instruction without its operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Vex {
    pub(super) map: u8,
    pub(super) pp: u8,
    pub(super) opcode: u8,
    pub(super) w: bool,
}

pub(super) const fn vex(map: u8, pp: u8, opcode: u8) -> Vex {
    Vex {
        map,
        pp,
        opcode,
        w: false,
    }
}

pub(super) const fn vex_w1(map: u8, pp: u8, opcode: u8) -> Vex {
    Vex {
        map,
        pp,
        opcode,
        w: true,
    }
}

pub(super) const VMOVDQU_LOAD: Vex = vex(1, 2, 0x6F);
pub(super) const VMOVDQU_STORE: Vex = vex(1, 2, 0x7F);
pub(super) const VPAND: Vex = vex(1, 1, 0xDB);
pub(super) const VPANDN: Vex = vex(1, 1, 0xDF);
pub(super) const VPOR: Vex = vex(1, 1, 0xEB);
pub(super) const VPXOR: Vex = vex(1, 1, 0xEF);
pub(super) const VPSHUFB: Vex = vex(2, 1, 0x00);
pub(super) const VPBLENDVB: Vex = vex(3, 1, 0x4C);
const VLDMXCSR_VSTMXCSR: Vex = vex(1, 0, 0xAE);

/// `VPCMPEQ` for elements of the given size.
pub(super) fn compare_equal(element: u32) -> Vex {
    match element {
        1 => vex(1, 1, 0x74),
        2 => vex(1, 1, 0x75),
        4 => vex(1, 1, 0x76),
        _ => vex(2, 1, 0x29),
    }
}

/// `VPBROADCAST` from the low element of a register or from memory.
pub(super) fn broadcast(element: u32) -> Vex {
    match element {
        1 => vex(2, 1, 0x78),
        2 => vex(2, 1, 0x79),
        4 => vex(2, 1, 0x58),
        _ => vex(2, 1, 0x59),
    }
}

/// Operand of the `ModRM.rm` field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Operand {
    Register(u8),
    /// Offset in the guest state.
    State(i32),
    /// Offset from the stack pointer.
    Stack(i32),
    /// Offset from RSI, the host address of an access that hits the inline TLB.
    Host(i32),
    /// Value in the constant pool of the function.
    Constant([u8; 32]),
}

/// Constant with the displacements that refer to it. A displacement is
/// relative to the end of its instruction.
pub(in super::super) struct PoolConstant {
    bytes: [u8; 32],
    uses: Vec<(usize, usize)>,
}

/// Same 32-bit value in every element.
pub(super) fn dwords(value: u32) -> Operand {
    constant(4, |_| u64::from(value))
}

/// Same 64-bit value in every element.
pub(super) fn qwords(value: u64) -> Operand {
    constant(8, |_| value)
}

/// Constant from the value of every element.
pub(super) fn constant(element: u32, value: impl Fn(u32) -> u64) -> Operand {
    let size = element as usize;
    let mut bytes = [0; 32];
    for (index, lane) in bytes.chunks_mut(size).enumerate() {
        lane.copy_from_slice(&value(index as u32).to_le_bytes()[..size]);
    }
    Operand::Constant(bytes)
}

/// Sign bit of every element.
pub(super) fn sign_bits(element: u32) -> Operand {
    constant(element, |_| 1 << (8 * element - 1))
}

pub(super) struct Split<'a> {
    pub(super) lowerer: &'a mut X86_64Lowerer,
    pub(super) insn: Evex,
    /// Registers of a host without AVX2, for which [`Self::op`] emits SSE
    /// instructions.
    pub(super) sse: Option<Sse>,
    /// Host registers that hold operands or temporaries, one bit for each.
    pub(super) occupied: u16,
    /// Temporaries whose guest values wait in the state.
    pub(super) borrowed: Vec<u8>,
    /// Temporaries in use, in order of allocation.
    in_use: Vec<u8>,
    free: Vec<u8>,
}

impl<'a> Split<'a> {
    pub(super) fn new(lowerer: &'a mut X86_64Lowerer, insn: Evex) -> Self {
        let mut occupied = 0u16;
        for register in [insn.reg, insn.rm, insn.source] {
            if register < 16 {
                occupied |= 1 << register;
            }
        }
        Self {
            lowerer,
            insn,
            sse: sse::is_needed().then(Sse::default),
            occupied,
            borrowed: Vec::new(),
            in_use: Vec::new(),
            free: Vec::new(),
        }
    }

    /// Keep `register`, an operand that has no field of its own, from being a
    /// temporary.
    pub(super) fn reserve(&mut self, register: u8) {
        debug_assert!(self.in_use.is_empty() && self.free.is_empty());
        if register < 16 {
            self.occupied |= 1 << register;
        }
    }

    /// Start the instruction: RAX becomes the state pointer.
    pub(super) fn open(&mut self) {
        self.lowerer.code.emit_u8(0x50); // push rax
        self.lowerer.emit_load_state_ptr_rax();
    }

    /// Return every borrowed register to the guest.
    pub(super) fn close(&mut self) {
        self.return_borrowed();
        self.lowerer.code.emit_u8(0x58); // pop rax
    }

    fn return_borrowed(&mut self) {
        for register in std::mem::take(&mut self.borrowed) {
            if self.sse.is_some() {
                self.return_host_register(register);
                continue;
            }
            let slot = Operand::State(slot(register));
            self.op(VMOVDQU_LOAD, true, register, 0, slot, None);
        }
    }

    /// Immediate that names the mask register of a blend. Bits 3:0 are not zero
    /// for a number from 16, which only a host without AVX2 has.
    pub(super) fn field(register: u8) -> u8 {
        register.rotate_left(4)
    }

    /// Emit a VEX instruction with 256-bit or 128-bit operands.
    pub(super) fn op(
        &mut self,
        insn: Vex,
        long: bool,
        reg: u8,
        source: u8,
        operand: Operand,
        immediate: Option<u8>,
    ) {
        if self.sse.is_some() {
            return self.replace(insn, long, reg, source, operand, immediate);
        }
        debug_assert!(reg < 16 && source < 16);
        let base = match operand {
            Operand::Register(register) => register,
            _ => 0,
        };
        let inverted = |register: u8| u8::from(register < 8);
        let code = &mut self.lowerer.code;
        code.emit_bytes(&[
            0xC4,
            (inverted(reg) << 7) | 0x40 | (inverted(base) << 5) | insn.map,
            (u8::from(insn.w) << 7) | ((!source & 15) << 3) | (u8::from(long) << 2) | insn.pp,
            insn.opcode,
        ]);
        self.operand(reg, operand, immediate);
    }

    /// Emit the ModRM byte with `reg` and `operand`, and the immediate.
    pub(super) fn operand(&mut self, reg: u8, operand: Operand, immediate: Option<u8>) {
        let code = &mut self.lowerer.code;
        let reg = (reg & 7) << 3;
        let mut pool_use = None;
        match operand {
            Operand::Register(register) => code.emit_u8(0xC0 | reg | (register & 7)),
            Operand::State(offset) => {
                code.emit_u8(0x80 | reg); // [rax + disp32]
                code.emit_i32(offset);
            }
            Operand::Host(offset) => {
                code.emit_u8(0x86 | reg); // [rsi + disp32]
                code.emit_i32(offset);
            }
            Operand::Stack(offset) => {
                code.emit_bytes(&[0x84 | reg, 0x24]); // [rsp + disp32]
                code.emit_i32(offset);
            }
            Operand::Constant(bytes) => {
                code.emit_u8(0x05 | reg); // [rip + disp32]
                pool_use = Some((bytes, code.position()));
                code.emit_i32(0);
            }
        }
        if let Some(immediate) = immediate {
            code.emit_u8(immediate);
        }
        let end = code.position();
        if let Some((bytes, displacement)) = pool_use {
            let pool = &mut self.lowerer.split_constants;
            let entry = match pool.iter().position(|constant| constant.bytes == bytes) {
                Some(index) => &mut pool[index],
                None => {
                    pool.push(PoolConstant {
                        bytes,
                        uses: Vec::new(),
                    });
                    pool.last_mut().expect("constant was just added")
                }
            };
            entry.uses.push((displacement, end));
        }
    }

    /// Emit a VEX instruction with the vector length of the halves.
    pub(super) fn half_op(&mut self, insn: Vex, reg: u8, source: u8, operand: Operand) {
        self.op(insn, self.long(), reg, source, operand, None);
    }

    /// As [`Self::half_op`], with an immediate.
    pub(super) fn half_op_imm(
        &mut self,
        insn: Vex,
        reg: u8,
        source: u8,
        operand: Operand,
        immediate: u8,
    ) {
        self.op(insn, self.long(), reg, source, operand, Some(immediate));
    }

    /// Whether a half has 256 valid bits.
    pub(super) fn long(&self) -> bool {
        self.insn.vector_bytes() >= 32
    }

    /// Number of 256-bit halves in the vector length.
    pub(super) fn halves(&self) -> usize {
        if self.insn.vector_bytes() == 64 { 2 } else { 1 }
    }

    /// Host register for a value of the instruction.
    pub(super) fn temporary(&mut self) -> Result<u8, LowerError> {
        let register = match self.free.pop() {
            Some(register) => register,
            None => self.occupy()?,
        };
        self.in_use.push(register);
        Ok(register)
    }

    /// Take one more host register.
    fn occupy(&mut self) -> Result<u8, LowerError> {
        if self.sse.is_some() {
            return self.occupy_half();
        }
        let (register, has_guest_value) = self.choose_register()?;
        if has_guest_value {
            let slot = Operand::State(slot(register));
            self.op(VMOVDQU_STORE, true, register, 0, slot, None);
            self.borrowed.push(register);
        }
        Ok(register)
    }

    /// Mark a free host register as occupied, if possible one without a guest
    /// value. Returns whether it has one.
    pub(super) fn choose_register(&mut self) -> Result<(u8, bool), LowerError> {
        let highest = |set: u16| set.checked_ilog2().map(|register| register as u8);
        let unused = self.lowerer.unused_vector_registers() & !self.occupied;
        let (register, has_guest_value) = match highest(unused) {
            Some(register) => (register, false),
            None => {
                let register = highest(!self.occupied);
                let register = register.ok_or_else(|| unsupported("too many temporaries"))?;
                (register, true)
            }
        };
        self.occupied |= 1 << register;
        Ok((register, has_guest_value))
    }

    /// Run `body` and release the temporaries that it allocates.
    pub(super) fn scoped<T>(
        &mut self,
        body: impl FnOnce(&mut Self) -> Result<T, LowerError>,
    ) -> Result<T, LowerError> {
        let mark = self.in_use.len();
        let result = body(self)?;
        let released = self.in_use.split_off(mark);
        self.free.extend(released);
        Ok(result)
    }

    /// Location of one half of a guest vector register.
    pub(super) fn half(&self, register: u8, half: usize) -> Operand {
        if half == 0 && register < 16 {
            Operand::Register(register)
        } else {
            Operand::State(slot(register) + half as i32 * HALF)
        }
    }

    /// One half of the first source register.
    pub(super) fn first(&self, half: usize) -> Operand {
        self.half(self.insn.source, half)
    }

    /// Both halves of the register or memory operand. The memory operand is in
    /// the transfer slot; a broadcast element is repeated into a temporary.
    pub(super) fn second(&mut self, element: u32) -> Result<[Operand; 2], LowerError> {
        if !self.insn.memory {
            let register = self.insn.rm;
            return Ok([self.half(register, 0), self.half(register, 1)]);
        }
        if self.insn.b {
            let repeated = self.temporary()?;
            let source = Operand::State(X86_GUEST_VECTOR_SCRATCH_OFFSET);
            self.op(broadcast(element), true, repeated, 0, source, None);
            return Ok([Operand::Register(repeated); 2]);
        }
        Ok([memory_operand(0), memory_operand(HALF)])
    }

    /// Host register that holds `operand`.
    pub(super) fn load(&mut self, operand: Operand) -> Result<u8, LowerError> {
        if let Operand::Register(register) = operand {
            return Ok(register);
        }
        let register = self.temporary()?;
        self.half_op(VMOVDQU_LOAD, register, 0, operand);
        Ok(register)
    }

    /// Temporary with the value of `register`, which a commit can clear above
    /// the vector length.
    pub(super) fn copy(&mut self, register: u8) -> Result<u8, LowerError> {
        let copy = self.temporary()?;
        self.half_op(VMOVDQU_LOAD, copy, 0, Operand::Register(register));
        Ok(copy)
    }

    /// Expand the bits of opmask `mask` that belong to one half to elements.
    pub(super) fn expand_mask(
        &mut self,
        mask: u8,
        half: usize,
        element: u32,
    ) -> Result<u8, LowerError> {
        let lanes = HALF as u32 / element;
        let first = half as u32 * lanes;
        let source = Operand::State(X86_GUEST_K_OFFSET + i32::from(mask) * 8 + (first / 8) as i32);
        let expanded = self.temporary()?;
        // Repeat the smallest unit that holds the bits of the half.
        let unit = match element {
            1 => 4,
            2 => 2,
            _ => 1,
        };
        self.op(broadcast(unit), true, expanded, 0, source, None);
        if element == 1 {
            let order = constant(1, |lane| u64::from(lane / 8));
            self.op(VPSHUFB, true, expanded, expanded, order, None);
        }
        let bits = match element {
            1 => constant(1, |lane| 1 << (lane % 8)),
            8 => constant(8, |lane| 1 << (lane + first % 8)),
            _ => constant(element, |lane| 1 << lane),
        };
        self.op(VPAND, true, expanded, expanded, bits, None);
        self.op(compare_equal(element), true, expanded, expanded, bits, None);
        Ok(expanded)
    }

    /// Selected elements of one half, or `None` without a writemask.
    pub(super) fn writemask(
        &mut self,
        half: usize,
        element: u32,
    ) -> Result<Option<u8>, LowerError> {
        match self.insn.mask {
            0 => Ok(None),
            mask => self.expand_mask(mask, half, element).map(Some),
        }
    }

    /// Host register that takes one half of the result: the destination
    /// itself where no other element depends on its old value.
    pub(super) fn result(&mut self, half: usize) -> Result<u8, LowerError> {
        if self.insn.mask == 0 && half == 0 && self.insn.reg < 16 {
            Ok(self.insn.reg)
        } else {
            self.temporary()
        }
    }

    /// Write one half of the destination register under the writemask. `value`
    /// is a temporary or comes from [`Self::result`].
    pub(super) fn commit(
        &mut self,
        half: usize,
        value: u8,
        element: u32,
    ) -> Result<(), LowerError> {
        let old = self.half(self.insn.reg, half);
        self.commit_half(self.insn.reg, half, value, old, element)
    }

    /// Write one half of register `destination`. Elements that the writemask
    /// clears are zero or come from `old`.
    pub(super) fn commit_half(
        &mut self,
        destination: u8,
        half: usize,
        value: u8,
        old: Operand,
        element: u32,
    ) -> Result<(), LowerError> {
        let target = self.half(destination, half);
        self.scoped(|split| {
            let mask = split.writemask(half, element)?;
            split.merge(target, value, old, mask)
        })
    }

    /// Write `value` where `mask` is set. Elsewhere the result is zero or
    /// comes from `old`. The mask register is a temporary that changes.
    pub(super) fn merge(
        &mut self,
        target: Operand,
        value: u8,
        old: Operand,
        mask: Option<u8>,
    ) -> Result<(), LowerError> {
        self.scoped(|split| {
            let long = split.long();
            let merged = match mask {
                None => value,
                Some(mask) if split.insn.zeroing => {
                    split.op(VPAND, long, mask, mask, Operand::Register(value), None);
                    mask
                }
                Some(mask) => {
                    let old = split.load(old)?;
                    let merged = match target {
                        Operand::Register(register) => register,
                        _ => split.temporary()?,
                    };
                    let value = Operand::Register(value);
                    let selection = Some(Self::field(mask));
                    split.op(VPBLENDVB, long, merged, old, value, selection);
                    merged
                }
            };
            split.store_half(target, merged)
        })
    }

    /// Copy a half into its target. The bits above a 128-bit vector become
    /// zero.
    pub(super) fn store_half(&mut self, target: Operand, value: u8) -> Result<(), LowerError> {
        match target {
            Operand::Register(register) => {
                // The VEX instruction that wrote the result has cleared the bits
                // above its vector length.
                if register != value {
                    let value = Operand::Register(value);
                    self.half_op(VMOVDQU_LOAD, register, 0, value);
                }
                Ok(())
            }
            _ if self.long() => {
                self.op(VMOVDQU_STORE, true, value, 0, target, None);
                Ok(())
            }
            _ => self.scoped(|split| {
                let extended = split.temporary()?;
                split.op(
                    VMOVDQU_LOAD,
                    false,
                    extended,
                    0,
                    Operand::Register(value),
                    None,
                );
                split.op(VMOVDQU_STORE, true, extended, 0, target, None);
                Ok(())
            }),
        }
    }

    /// Clear the destination register above a vector length below 512 bits.
    pub(super) fn clear_above(&mut self, destination: u8) -> Result<(), LowerError> {
        if self.halves() == 2 {
            return Ok(());
        }
        self.clear_state(slot(destination) + HALF)
    }

    /// Clear one half in the state.
    pub(super) fn clear_state(&mut self, offset: i32) -> Result<(), LowerError> {
        self.scoped(|split| {
            let zero = split.temporary()?;
            split.op(VPXOR, false, zero, zero, Operand::Register(zero), None);
            split.op(VMOVDQU_STORE, true, zero, 0, Operand::State(offset), None);
            Ok(())
        })
    }

    /// Run `body` for every half and commit the register that it returns. A
    /// half must not depend on the other one.
    pub(super) fn each_half(
        &mut self,
        element: u32,
        mut body: impl FnMut(&mut Self, usize) -> Result<u8, LowerError>,
    ) -> Result<(), LowerError> {
        for half in 0..self.halves() {
            self.scoped(|split| {
                let value = body(split, half)?;
                split.commit(half, value, element)
            })?;
        }
        self.clear_above(self.insn.reg)
    }

    /// As [`Self::each_half`], for operations in which a half reads elements of
    /// another half. `body` must return temporaries.
    pub(super) fn all_halves(
        &mut self,
        element: u32,
        mut body: impl FnMut(&mut Self, usize) -> Result<u8, LowerError>,
    ) -> Result<(), LowerError> {
        self.scoped(|split| {
            let mut values = Vec::with_capacity(2);
            for half in 0..split.halves() {
                values.push(body(split, half)?);
            }
            for (half, value) in values.into_iter().enumerate() {
                split.commit(half, value, element)?;
            }
            Ok(())
        })?;
        self.clear_above(self.insn.reg)
    }

    /// Mask all exceptions and select `rounding`, or keep the guest's rounding
    /// mode. The status flags of the instruction are lost with
    /// [`Self::restore_mxcsr`], as exception suppression requires.
    ///
    /// The guest value stays in the transfer slot. An instruction that
    /// overrides MXCSR has no memory operand that would need the slot.
    pub(super) fn override_mxcsr(&mut self, rounding: Option<u8>) -> Result<(), LowerError> {
        debug_assert!(!self.insn.memory);
        let saved = Operand::State(X86_GUEST_VECTOR_SCRATCH_OFFSET);
        let changed = Operand::State(X86_GUEST_VECTOR_SCRATCH_OFFSET + 4);
        self.op(VLDMXCSR_VSTMXCSR, false, 3, 0, saved, None);
        self.scoped(|split| {
            let value = split.temporary()?;
            split.op(vex(1, 1, 0x6E), false, value, 0, saved, None); // vmovd
            // FTZ, RC and DAZ survive the suppression of exceptions.
            let (kept, set) = match rounding {
                Some(mode) => (0x8040, 0x1F80 | u32::from(mode) << 13),
                None => (0xE040, 0x1F80),
            };
            split.op(VPAND, false, value, value, dwords(kept), None);
            split.op(VPOR, false, value, value, dwords(set), None);
            split.op(vex(1, 1, 0x7E), false, value, 0, changed, None);
            Ok(())
        })?;
        self.op(VLDMXCSR_VSTMXCSR, false, 2, 0, changed, None);
        Ok(())
    }

    pub(super) fn restore_mxcsr(&mut self) {
        self.load_mxcsr(Operand::State(X86_GUEST_VECTOR_SCRATCH_OFFSET));
    }

    pub(super) fn load_mxcsr(&mut self, source: Operand) {
        self.op(VLDMXCSR_VSTMXCSR, false, 2, 0, source, None);
    }

    pub(super) fn store_mxcsr(&mut self, target: Operand) {
        self.op(VLDMXCSR_VSTMXCSR, false, 3, 0, target, None);
    }

    /// Add `bytes` to the stack pointer.
    pub(super) fn move_stack(&mut self, bytes: i8) {
        let code = &mut self.lowerer.code;
        code.emit_bytes(&[0x48, 0x8D, 0x64, 0x24, bytes as u8]); // lea rsp, [rsp+disp8]
    }

    /// Run `body` and take back the exceptions that it records in MXCSR. The
    /// last bytes of the transfer slot hold the guest value.
    pub(super) fn without_exceptions<T>(
        &mut self,
        body: impl FnOnce(&mut Self) -> Result<T, LowerError>,
    ) -> Result<T, LowerError> {
        let saved = Operand::State(X86_GUEST_VECTOR_SCRATCH_OFFSET + 60);
        self.op(VLDMXCSR_VSTMXCSR, false, 3, 0, saved, None);
        let result = body(self)?;
        self.op(VLDMXCSR_VSTMXCSR, false, 2, 0, saved, None);
        Ok(result)
    }
}

/// State slot of a guest vector register.
pub(super) fn slot(register: u8) -> i32 {
    X86_GUEST_ZMM_OFFSET + i32::from(register) * 64
}

/// Position in the memory operand.
pub(super) fn memory_operand(offset: i32) -> Operand {
    Operand::State(X86_GUEST_VECTOR_SCRATCH_OFFSET + offset)
}

impl X86_64Lowerer {
    /// Store the doublewords or quadwords of the transfer slot that opmask
    /// `mask` selects to the operand of `size` bytes at `[RSI]`. RAX holds the
    /// state pointer.
    pub(in super::super) fn emit_selected_lanes(
        &mut self,
        element: u32,
        mask: u8,
        size: u32,
    ) -> Result<(), LowerError> {
        // VPMASKMOVD and VPMASKMOVQ write no other byte.
        const VPMASKMOVD: Vex = vex(2, 1, 0x8E);
        const VPMASKMOVQ: Vex = vex_w1(2, 1, 0x8E);
        let mut split = Split::new(self, Evex::without_operands(size));
        for half in 0..split.halves() {
            split.scoped(|split| {
                let lanes = split.expand_mask(mask, half, element)?;
                if size < 16 {
                    let operand = constant(4, |lane| if lane * 4 < size { u64::MAX } else { 0 });
                    split.half_op(VPAND, lanes, lanes, operand);
                }
                let position = half as i32 * HALF;
                let value = split.load(memory_operand(position))?;
                let store = if element == 8 { VPMASKMOVQ } else { VPMASKMOVD };
                split.half_op(store, value, lanes, Operand::Host(position));
                Ok(())
            })?;
        }
        split.return_borrowed();
        Ok(())
    }

    /// Emit the constants of all split instructions behind the code, which
    /// starts at a cache line. Legacy SSE instructions need aligned operands.
    pub(in super::super) fn emit_split_constants(&mut self) -> Result<(), LowerError> {
        const ALIGNMENT: usize = 32;

        let constants = std::mem::take(&mut self.split_constants);
        while !constants.is_empty() && !self.code.position().is_multiple_of(ALIGNMENT) {
            self.code.emit_u8(0xCC); // int3
        }
        for constant in constants {
            let position = self.code.position();
            for (displacement, end) in constant.uses {
                let distance = i32::try_from(position as i64 - end as i64)
                    .map_err(|_| unsupported("constant out of range"))?;
                self.code.patch_i32(displacement, distance);
            }
            self.code.emit_bytes(&constant.bytes);
        }
        Ok(())
    }
}
