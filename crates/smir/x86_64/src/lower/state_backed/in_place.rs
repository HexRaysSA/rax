//! State-backed moves, arithmetic, shifts and address computations in place.
//!
//! Guest RSP, RBP and R16 to R31 are words of the state block, and every other
//! guest register is live in the host register with its number. An operation on
//! both kinds needs the state pointer and at most one more scratch register. A
//! region that has lent registers to its probes has both already. Otherwise they
//! keep their guest values on the host stack. That is what this module emits for
//! 32-bit and 64-bit operands. Each function returns `false` without emitting
//! code for a shape that it does not cover, and the caller then works on a
//! snapshot of the register file.
//!
//! `MOV`, `LEA`, `PUSH` and `POP` leave the flags alone, so the flags behind a
//! sequence are those of its arithmetic instruction, if it has one.

use crate::X86_STATE_PTR_AT_RBP;
use crate::lower::{ShiftCount, ShiftRegOp, X86_64Lowerer, X86Cond, X86Emitter};
use crate::regalloc::PhysReg;
use rax_smir::ir::flags::FlagUpdate;
use rax_smir::ir::ops::X86AluEncoding;
use rax_smir::ir::types::{DispSize, OpWidth, SrcOperand, VReg};

use super::X86StateGroup1Op;

/// Second operand of an operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InPlaceSource {
    /// Guest register with this number.
    Register(u8),
    Immediate(i64),
}

/// Arithmetic of the group 1 instructions and TEST.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InPlaceAlu {
    Add,
    Sub,
    Other(X86StateGroup1Op),
}

impl InPlaceAlu {
    /// Number of the operation in the ModR/M byte of group 1. TEST is not in it.
    fn digit(self) -> Option<u8> {
        match self {
            Self::Add => Some(0),
            Self::Other(X86StateGroup1Op::Or) => Some(1),
            Self::Other(X86StateGroup1Op::Adc) => Some(2),
            Self::Other(X86StateGroup1Op::Sbb) => Some(3),
            Self::Other(X86StateGroup1Op::And) => Some(4),
            Self::Sub => Some(5),
            Self::Other(X86StateGroup1Op::Xor) => Some(6),
            Self::Other(X86StateGroup1Op::Cmp) => Some(7),
            Self::Other(X86StateGroup1Op::Test) => None,
        }
    }
}

/// Host register of a guest register that is live in one.
fn live(index: u8) -> Option<PhysReg> {
    Some(match index {
        0 => PhysReg::Rax,
        1 => PhysReg::Rcx,
        2 => PhysReg::Rdx,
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

/// Displacement of a guest register in the state block.
fn slot(index: u8) -> i32 {
    i32::from(index) * 8
}

/// Two host registers that hold none of the guest registers in `operands`.
fn scratch(operands: &[Option<u8>]) -> (PhysReg, PhysReg) {
    let mut free = [0u8, 1, 2, 3, 6, 7]
        .into_iter()
        .filter(|&index| !operands.contains(&Some(index)))
        .filter_map(live);
    match (free.next(), free.next()) {
        (Some(first), Some(second)) => (first, second),
        _ => unreachable!("an instruction names at most four registers here"),
    }
}

/// Registers of an operation that hold none of its operands.
#[derive(Clone, Copy)]
struct Frame {
    /// The state pointer.
    state: PhysReg,
    /// Free only if the operation has asked for it, or if the region has lent it.
    value: PhysReg,
    /// The region has lent both, and one more that is free.
    lent: Option<PhysReg>,
    saves_value: bool,
}

impl X86_64Lowerer {
    /// Get the state pointer and, for `needs_value`, a free register for an
    /// operation with these operands. The flags stay.
    fn begin_in_place(&mut self, operands: &[Option<u8>], needs_value: bool) -> Frame {
        if let &[value, other, _, state] = self.lent_registers() {
            return Frame {
                state,
                value,
                lent: Some(other),
                saves_value: false,
            };
        }
        let (state, value) = scratch(operands);
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_push(state);
        if needs_value {
            emitter.emit_push(value);
        }
        self.emit_in_place_state(state);
        Frame {
            state,
            value,
            lent: None,
            saves_value: needs_value,
        }
    }

    /// Return the registers of the frame to the guest.
    fn end_in_place(&mut self, frame: Frame) {
        if frame.lent.is_some() {
            return;
        }
        let mut emitter = X86Emitter::new(&mut self.code);
        if frame.saves_value {
            emitter.emit_pop(frame.value);
        }
        emitter.emit_pop(frame.state);
    }

    /// Host register that has the value of a guest register, which can be a copy.
    fn readable(&self, index: u8) -> Option<PhysReg> {
        match index {
            4 => self.stack_home(),
            _ => live(index),
        }
    }

    /// Load a register of the guest that is in the state to `to`, which holds no
    /// operand.
    fn emit_in_place_operand(&mut self, to: PhysReg, index: u8, width: OpWidth) {
        if let Some(from) = self.readable(index) {
            X86Emitter::new(&mut self.code).emit_mov_rr(to, from, width);
            return;
        }
        let state = match *self.lent_registers() {
            [_, _, _, state] => state,
            _ => {
                self.emit_in_place_state(to);
                to
            }
        };
        X86Emitter::new(&mut self.code).emit_mov_rm(to, state, slot(index), width);
    }

    fn emit_in_place_state(&mut self, state: PhysReg) {
        X86Emitter::new(&mut self.code).emit_mov_rm(
            state,
            PhysReg::Rbp,
            X86_STATE_PTR_AT_RBP,
            OpWidth::W64,
        );
    }

    /// Load any guest register. The flags stay.
    fn emit_in_place_load(&mut self, to: PhysReg, index: u8, state: PhysReg, width: OpWidth) {
        let from = self.readable(index);
        let mut emitter = X86Emitter::new(&mut self.code);
        match from {
            Some(from) => emitter.emit_mov_rr(to, from, width),
            None => emitter.emit_mov_rm(to, state, slot(index), width),
        }
    }

    /// Copy one 64-bit word through the host stack. The flags stay.
    fn emit_in_place_copy(&mut self, from: (PhysReg, i32), to: (PhysReg, i32)) {
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_group5_m_disp(6, from.0, from.1, DispSize::Auto); // push qword
        emitter.emit_rex_for_mem(to.0, None);
        emitter.code.emit_u8(0x8F); // pop qword
        emitter.emit_modrm_mem_disp(PhysReg::Rax, to.0, to.1, DispSize::Auto);
    }

    /// The prologue has saved the guest RBP at `[rbp]`, and the epilogue pops
    /// that word, so it follows every change of the slot.
    fn emit_in_place_rbp(&mut self, frame: Frame, destination: u8) {
        if destination != 5 {
            return;
        }
        let (state, rbp) = (frame.state, PhysReg::Rbp);
        if frame.lent.is_some() {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rm(frame.value, state, slot(5), OpWidth::W64);
            emitter.emit_mov_mr(rbp, 0, frame.value, OpWidth::W64);
        } else {
            self.emit_in_place_copy((state, slot(5)), (rbp, 0));
        }
    }

    /// Clear the upper half of a slot behind a 32-bit result.
    fn emit_in_place_zero_upper(&mut self, state: PhysReg, destination: u8, width: OpWidth) {
        if width == OpWidth::W32 {
            X86Emitter::new(&mut self.code).emit_mov_mi_disp(
                state,
                slot(destination) + 4,
                DispSize::Auto,
                0,
                OpWidth::W32,
            );
        }
    }

    /// `destination = source` for 32 and 64 bits.
    pub(crate) fn lower_in_place_mov(
        &mut self,
        destination: u8,
        source: InPlaceSource,
        width: OpWidth,
    ) -> bool {
        if !matches!(width, OpWidth::W32 | OpWidth::W64) {
            return false;
        }
        let source_register = match source {
            InPlaceSource::Register(index) => Some(index),
            InPlaceSource::Immediate(_) => None,
        };
        if let Some(to) = live(destination) {
            let Some(from) = source_register.filter(|&index| live(index).is_none()) else {
                return false;
            };
            self.emit_in_place_operand(to, from, width);
            return true;
        }

        let frame = self.begin_in_place(&[source_register], false);
        let state = frame.state;
        if let Some(index) = source_register
            && frame.lent.is_some()
        {
            // The stored value has its final upper half.
            let from = self.readable(index).filter(|_| width == OpWidth::W64);
            let from = from.unwrap_or_else(|| {
                self.emit_in_place_load(frame.value, index, state, width);
                frame.value
            });
            self.emit_in_place_result(Some(destination), state, from);
            return true;
        }
        match source {
            InPlaceSource::Register(index) => match live(index) {
                Some(from) => {
                    X86Emitter::new(&mut self.code).emit_mov_mr(
                        state,
                        slot(destination),
                        from,
                        width,
                    );
                }
                // A 32-bit move to itself only clears the upper half.
                None if index == destination => {}
                None => {
                    self.emit_in_place_copy((state, slot(index)), (state, slot(destination)));
                }
            },
            InPlaceSource::Immediate(value) => {
                let mut emitter = X86Emitter::new(&mut self.code);
                if width == OpWidth::W64 && i32::try_from(value).is_err() {
                    for (offset, half) in [(0, value), (4, value >> 32)] {
                        emitter.emit_mov_mi_disp(
                            state,
                            slot(destination) + offset,
                            DispSize::Auto,
                            half,
                            OpWidth::W32,
                        );
                    }
                } else {
                    emitter.emit_mov_mi_disp(
                        state,
                        slot(destination),
                        DispSize::Auto,
                        value,
                        width,
                    );
                }
            }
        }
        self.emit_in_place_zero_upper(state, destination, width);
        self.emit_in_place_rbp(frame, destination);
        self.end_in_place(frame);
        true
    }

    /// `register = register OP source`. A word of the state is relative to
    /// `state`.
    fn emit_in_place_alu(
        &mut self,
        alu: InPlaceAlu,
        register: PhysReg,
        source: InPlaceSource,
        state: PhysReg,
        width: OpWidth,
    ) {
        let from = match source {
            InPlaceSource::Register(index) => self.readable(index),
            InPlaceSource::Immediate(_) => None,
        };
        let mut emitter = X86Emitter::new(&mut self.code);
        match (source, alu.digit()) {
            (InPlaceSource::Immediate(value), Some(digit)) => {
                emitter.emit_alu_ri(digit, register, value, width);
            }
            (InPlaceSource::Immediate(value), None) => emitter.emit_test_ri(register, value, width),
            (InPlaceSource::Register(index), digit) => match (from, digit) {
                (Some(from), Some(digit)) => emitter.emit_alu_rr(digit << 3, register, from, width),
                (Some(from), None) => emitter.emit_test_rr(register, from, width),
                (None, Some(digit)) => emitter.emit_alu_mem_disp(
                    digit << 3,
                    register,
                    state,
                    slot(index),
                    DispSize::Auto,
                    width,
                    X86AluEncoding::RegRm,
                ),
                (None, None) => {
                    emitter.emit_test_mr_disp(state, slot(index), DispSize::Auto, register, width)
                }
            },
        }
    }

    /// `destination = first OP second` for 32 and 64 bits. Without
    /// `sets_flags`, the flags stay as they are, which only additions support.
    pub(crate) fn lower_in_place_alu(
        &mut self,
        alu: InPlaceAlu,
        destination: Option<u8>,
        first: u8,
        second: InPlaceSource,
        width: OpWidth,
        sets_flags: bool,
    ) -> bool {
        if !matches!(width, OpWidth::W32 | OpWidth::W64) {
            return false;
        }
        // The displacement of the LEA that adds without flags.
        let displacement = match (alu, second) {
            (InPlaceAlu::Add, InPlaceSource::Immediate(value)) => i32::try_from(value).ok(),
            (InPlaceAlu::Sub, InPlaceSource::Immediate(value)) => value
                .checked_neg()
                .and_then(|value| i32::try_from(value).ok()),
            _ => None,
        };
        if !sets_flags && displacement.is_none() {
            return false;
        }
        let second_register = match second {
            InPlaceSource::Register(index) => Some(index),
            InPlaceSource::Immediate(_) => None,
        };
        let second_is_state = second_register.is_some_and(|index| live(index).is_none());

        // The copy of RSP takes the place of its word in the state.
        if let Some(home) = self.readable(first)
            && live(first).is_none()
            && sets_flags
            && destination.is_none_or(|destination| destination == first)
        {
            let frame = self.begin_in_place(&[], false);
            self.emit_in_place_alu(alu, home, second, frame.state, width);
            self.emit_in_place_result(destination, frame.state, home);
            return true;
        }

        // The result replaces a live register that is no other operand.
        if let Some(to) = destination.and_then(live)
            && live(first).is_none()
            && second_register != destination
            && !second_is_state
        {
            self.emit_in_place_operand(to, first, width);
            match displacement {
                Some(value) if !sets_flags => {
                    let mut emitter = X86Emitter::new(&mut self.code);
                    emitter.emit_lea_disp_width(to, to, value, DispSize::Auto, width);
                }
                _ => self.emit_in_place_alu(alu, to, second, to, width),
            }
            return true;
        }

        let operands = [destination, Some(first), second_register];
        // An operand in the state can be the memory operand of the instruction.
        // A 32-bit result has to clear the upper half of its register.
        let in_memory = live(first).is_none()
            && !second_is_state
            && sets_flags
            && match destination {
                Some(destination) => destination == first && width == OpWidth::W64,
                None => true,
            };
        // The same holds for a live register with a second operand in the state.
        let in_register = live(first)
            .filter(|_| sets_flags && second_is_state)
            .filter(|_| destination.is_none_or(|destination| destination == first));
        if in_memory || in_register.is_some() {
            let frame = self.begin_in_place(&operands, false);
            if let Some(register) = in_register {
                self.emit_in_place_alu(alu, register, second, frame.state, width);
            } else {
                self.emit_in_place_memory_alu(alu, frame.state, slot(first), second, width);
                if destination.is_some() {
                    self.emit_in_place_rbp(frame, first);
                }
            }
            self.end_in_place(frame);
            return true;
        }

        let frame = self.begin_in_place(&operands, true);
        let Frame { state, value, .. } = frame;
        self.emit_in_place_load(value, first, state, width);
        match displacement {
            Some(displacement) if !sets_flags => {
                X86Emitter::new(&mut self.code).emit_lea_disp_width(
                    value,
                    value,
                    displacement,
                    DispSize::Auto,
                    width,
                );
            }
            _ => self.emit_in_place_alu(alu, value, second, state, width),
        }
        self.emit_in_place_result(destination, state, value);
        self.end_in_place(frame);
        true
    }

    /// `[state + offset] = [state + offset] OP source`, or only the flags.
    fn emit_in_place_memory_alu(
        &mut self,
        alu: InPlaceAlu,
        state: PhysReg,
        offset: i32,
        source: InPlaceSource,
        width: OpWidth,
    ) {
        let mut emitter = X86Emitter::new(&mut self.code);
        match (source, alu.digit()) {
            (InPlaceSource::Immediate(value), Some(digit)) => {
                emitter.emit_alu_mi_disp(digit, state, offset, DispSize::Auto, value, width);
            }
            (InPlaceSource::Immediate(value), None) => {
                emitter.emit_test_mi_disp(state, offset, DispSize::Auto, value, width);
            }
            (InPlaceSource::Register(index), digit) => {
                let Some(from) = live(index) else {
                    unreachable!("the caller has one memory operand");
                };
                match digit {
                    Some(digit) => emitter.emit_alu_mem_disp(
                        digit << 3,
                        from,
                        state,
                        offset,
                        DispSize::Auto,
                        width,
                        X86AluEncoding::RmReg,
                    ),
                    None => emitter.emit_test_mr_disp(state, offset, DispSize::Auto, from, width),
                }
            }
        }
    }

    /// Commit all 64 bits of `value`. A 32-bit result has cleared the upper
    /// half already.
    fn emit_in_place_result(&mut self, destination: Option<u8>, state: PhysReg, value: PhysReg) {
        let Some(destination) = destination else {
            return;
        };
        let mut emitter = X86Emitter::new(&mut self.code);
        match live(destination) {
            Some(to) => emitter.emit_mov_rr(to, value, OpWidth::W64),
            None => emitter.emit_mov_mr(state, slot(destination), value, OpWidth::W64),
        }
        match destination {
            4 => self.emit_stack_home_copy(value),
            5 => emitter.emit_mov_mr(PhysReg::Rbp, 0, value, OpWidth::W64),
            _ => {}
        }
    }

    /// `destination = source SHIFT count` for 32 and 64 bits, except for the
    /// rotates through CF. The host instruction on the operand sets the flags,
    /// so those that are undefined get the value that they get behind a shift of
    /// a live register.
    pub(crate) fn lower_in_place_shift(
        &mut self,
        kind: ShiftRegOp,
        destination: VReg,
        source: VReg,
        count: &SrcOperand,
        width: OpWidth,
        flags: FlagUpdate,
    ) -> bool {
        if !matches!(width, OpWidth::W32 | OpWidth::W64)
            || matches!(kind, ShiftRegOp::Rcl | ShiftRegOp::Rcr)
        {
            return false;
        }
        let (Some(destination), Some(source)) = (
            Self::x86_gpr_index(destination),
            Self::x86_gpr_index(source),
        ) else {
            return false;
        };
        let (count_register, count) = match count {
            SrcOperand::Imm(1) => (None, ShiftCount::One),
            SrcOperand::Imm(value) => (None, ShiftCount::Imm(*value as u8)),
            SrcOperand::Reg(register) => match Self::x86_gpr_index(*register) {
                Some(index) => (Some(index), ShiftCount::Cl),
                None => return false,
            },
            _ => return false,
        };

        // A variable count has to be in RCX.
        let rcx = count_register.map(|_| 1);
        let operands = [Some(destination), Some(source), count_register, rcx];
        let in_memory = destination == source && live(destination).is_none();
        let frame = self.begin_in_place(&operands, !in_memory);
        let Frame { state, value, .. } = frame;
        if !in_memory {
            self.emit_in_place_load(value, source, state, width);
        }
        let other_count = count_register.filter(|&index| index != 1);
        if let Some(index) = other_count {
            // The count is loaded behind the source, which can be RCX.
            X86Emitter::new(&mut self.code).emit_push(PhysReg::Rcx);
            self.emit_in_place_load(PhysReg::Rcx, index, state, OpWidth::W32);
        }

        let keeps_flags = !flags.updates_any();
        if keeps_flags {
            self.code.emit_u8(0x9C); // pushfq
        }
        if in_memory {
            X86Emitter::new(&mut self.code).emit_shift_m_disp(
                kind.digit(),
                state,
                slot(destination),
                DispSize::Auto,
                width,
                count,
            );
        } else {
            match count {
                ShiftCount::One => self.emit_shift_reg_imm(kind, value, 1, width),
                ShiftCount::Imm(count) => self.emit_shift_reg_imm(kind, value, count, width),
                ShiftCount::Cl => self.emit_shift_reg_cl(kind, value, width),
            }
        }
        if keeps_flags {
            self.code.emit_u8(0x9D); // popfq
        }

        if other_count.is_some() {
            // The result can replace RCX, so it is stored behind this.
            X86Emitter::new(&mut self.code).emit_pop(PhysReg::Rcx);
        }
        if in_memory {
            self.emit_in_place_zero_upper(state, destination, width);
            self.emit_in_place_rbp(frame, destination);
        } else {
            self.emit_in_place_result(Some(destination), state, value);
        }
        self.end_in_place(frame);
        true
    }

    /// `if condition { destination = source }` for 32 and 64 bits. The 32-bit
    /// form clears the upper half of the destination in both cases.
    pub(crate) fn lower_in_place_cmov(
        &mut self,
        condition: X86Cond,
        destination: u8,
        source: u8,
        width: OpWidth,
    ) -> bool {
        if !matches!(width, OpWidth::W32 | OpWidth::W64) {
            return false;
        }
        let is_live = live(destination).is_some();
        let frame = self.begin_in_place(&[Some(destination), Some(source)], !is_live);
        let Frame { state, value, .. } = frame;
        let result = live(destination).unwrap_or(value);
        let mut emitter = X86Emitter::new(&mut self.code);
        if !is_live {
            emitter.emit_mov_rm(value, state, slot(destination), width);
        }
        match live(source) {
            Some(from) => emitter.emit_cmovcc(condition, result, from, width),
            None => emitter.emit_cmovcc_rm_disp(
                condition,
                result,
                state,
                slot(source),
                DispSize::Auto,
                width,
            ),
        }
        if !is_live {
            self.emit_in_place_result(Some(destination), state, value);
        }
        self.end_in_place(frame);
        true
    }

    /// `destination = base + index * scale + displacement` for 32 and 64 bits.
    pub(crate) fn lower_in_place_lea(
        &mut self,
        destination: u8,
        base: Option<u8>,
        index: Option<(u8, u8)>,
        displacement: i32,
        width: OpWidth,
    ) -> bool {
        if !matches!(width, OpWidth::W32 | OpWidth::W64) {
            return false;
        }
        let index_register = index.map(|(index, _)| index);
        let in_state =
            |operand: Option<u8>| operand.filter(|&index| self.readable(index).is_none());
        let state_operands = [in_state(base), in_state(index_register)];

        // The address is relative to the copy of RSP.
        if let (Some(to), [None, None]) = (live(destination), state_operands) {
            self.emit_in_place_address(to, base, index, displacement, width, |_| to);
            return true;
        }

        // One operand from the state can use the destination as its register.
        if let Some(to) = live(destination)
            && let ([Some(from), None] | [None, Some(from)]) = state_operands
            && base != Some(destination)
            && index_register != Some(destination)
        {
            self.emit_in_place_operand(to, from, OpWidth::W64);
            self.emit_in_place_address(to, base, index, displacement, width, |_| to);
            return true;
        }

        let frame = self.begin_in_place(&[Some(destination), base, index_register], true);
        let Frame { state, value, .. } = frame;
        let second = frame.lent.unwrap_or(state);
        let mut emitter = X86Emitter::new(&mut self.code);
        // The state pointer is the last register that an operand replaces.
        let registers = match state_operands {
            [Some(base), Some(index)] => {
                emitter.emit_mov_rm(value, state, slot(base), OpWidth::W64);
                emitter.emit_mov_rm(second, state, slot(index), OpWidth::W64);
                [value, second]
            }
            [Some(operand), None] | [None, Some(operand)] => {
                emitter.emit_mov_rm(value, state, slot(operand), OpWidth::W64);
                [value, value]
            }
            [None, None] => [value, value],
        };
        self.emit_in_place_address(value, base, index, displacement, width, |is_index| {
            registers[usize::from(is_index)]
        });
        if matches!(state_operands, [Some(_), Some(_)]) && frame.lent.is_none() {
            self.emit_in_place_state(state);
        }
        self.emit_in_place_result(Some(destination), state, value);
        self.end_in_place(frame);
        true
    }

    /// LEA with `loaded` as the register of an operand from the state. Its
    /// argument tells whether the operand is the index.
    fn emit_in_place_address(
        &mut self,
        to: PhysReg,
        base: Option<u8>,
        index: Option<(u8, u8)>,
        displacement: i32,
        width: OpWidth,
        loaded: impl Fn(bool) -> PhysReg,
    ) {
        let base = base.map(|base| self.readable(base).unwrap_or_else(|| loaded(false)));
        let mut emitter = X86Emitter::new(&mut self.code);
        match (base, index) {
            (Some(base), None) => {
                emitter.emit_lea_disp_width(to, base, displacement, DispSize::Auto, width);
            }
            (base, Some((index, scale))) => emitter.emit_lea_sib_disp_width(
                to,
                base,
                live(index).unwrap_or_else(|| loaded(true)),
                scale,
                displacement,
                DispSize::Auto,
                width,
            ),
            (None, None) => emitter.emit_mov_ri(to, i64::from(displacement), OpWidth::W64),
        }
    }
}
