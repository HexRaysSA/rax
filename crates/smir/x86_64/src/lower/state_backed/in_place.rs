//! State-backed moves, arithmetic and address computations in place.
//!
//! Guest RSP, RBP and R16 to R31 are words of the state block, and every other
//! guest register is live in the host register with its number. An operation on
//! both kinds needs the state pointer and at most one more scratch register,
//! which keep their guest values on the host stack. That is what this module
//! emits for 32-bit and 64-bit operands. Each function returns `false` without
//! emitting code for a shape that it does not cover, and the caller then works
//! on a snapshot of the register file.
//!
//! `MOV`, `LEA`, `PUSH` and `POP` leave the flags alone, so the flags behind a
//! sequence are those of its arithmetic instruction, if it has one.

use crate::X86_STATE_PTR_AT_RBP;
use crate::lower::{X86_64Lowerer, X86Emitter};
use crate::regalloc::PhysReg;
use rax_smir::ir::ops::X86AluEncoding;
use rax_smir::ir::types::{DispSize, OpWidth};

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

impl X86_64Lowerer {
    fn emit_in_place_state(&mut self, state: PhysReg) {
        X86Emitter::new(&mut self.code).emit_mov_rm(
            state,
            PhysReg::Rbp,
            X86_STATE_PTR_AT_RBP,
            OpWidth::W64,
        );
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
    fn emit_in_place_rbp(&mut self, state: PhysReg, destination: u8) {
        if destination == 5 {
            self.emit_in_place_copy((state, slot(5)), (PhysReg::Rbp, 0));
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
            self.emit_in_place_state(to);
            X86Emitter::new(&mut self.code).emit_mov_rm(to, to, slot(from), width);
            return true;
        }

        let (state, _) = scratch(&[source_register]);
        X86Emitter::new(&mut self.code).emit_push(state);
        self.emit_in_place_state(state);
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
        self.emit_in_place_rbp(state, destination);
        X86Emitter::new(&mut self.code).emit_pop(state);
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
        let mut emitter = X86Emitter::new(&mut self.code);
        match (source, alu.digit()) {
            (InPlaceSource::Immediate(value), Some(digit)) => {
                emitter.emit_alu_ri(digit, register, value, width);
            }
            (InPlaceSource::Immediate(value), None) => emitter.emit_test_ri(register, value, width),
            (InPlaceSource::Register(index), digit) => match (live(index), digit) {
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

        // The result replaces a live register that is no other operand.
        if let Some(to) = destination.and_then(live)
            && live(first).is_none()
            && second_register != destination
            && !second_is_state
        {
            self.emit_in_place_state(to);
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rm(to, to, slot(first), width);
            match displacement {
                Some(value) if !sets_flags => {
                    emitter.emit_lea_disp_width(to, to, value, DispSize::Auto, width);
                }
                _ => self.emit_in_place_alu(alu, to, second, to, width),
            }
            return true;
        }

        let (state, value) = scratch(&[destination, Some(first), second_register]);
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
            X86Emitter::new(&mut self.code).emit_push(state);
            self.emit_in_place_state(state);
            if let Some(register) = in_register {
                self.emit_in_place_alu(alu, register, second, state, width);
            } else {
                self.emit_in_place_memory_alu(alu, state, slot(first), second, width);
                if destination.is_some() {
                    self.emit_in_place_rbp(state, first);
                }
            }
            X86Emitter::new(&mut self.code).emit_pop(state);
            return true;
        }

        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_push(state);
        emitter.emit_push(value);
        self.emit_in_place_state(state);
        let mut emitter = X86Emitter::new(&mut self.code);
        match live(first) {
            Some(from) => emitter.emit_mov_rr(value, from, width),
            None => emitter.emit_mov_rm(value, state, slot(first), width),
        }
        match displacement {
            Some(displacement) if !sets_flags => {
                emitter.emit_lea_disp_width(value, value, displacement, DispSize::Auto, width);
            }
            _ => self.emit_in_place_alu(alu, value, second, state, width),
        }
        self.emit_in_place_result(destination, state, value);
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_pop(value);
        emitter.emit_pop(state);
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
        if destination == 5 {
            emitter.emit_mov_mr(PhysReg::Rbp, 0, value, OpWidth::W64);
        }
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
        let in_state = |operand: Option<u8>| operand.filter(|&index| live(index).is_none());
        let state_operands = [in_state(base), in_state(index_register)];

        // One operand from the state can use the destination as its register.
        if let Some(to) = live(destination)
            && let ([Some(from), None] | [None, Some(from)]) = state_operands
            && base != Some(destination)
            && index_register != Some(destination)
        {
            self.emit_in_place_state(to);
            X86Emitter::new(&mut self.code).emit_mov_rm(to, to, slot(from), OpWidth::W64);
            self.emit_in_place_address(to, base, index, displacement, width, |_| to);
            return true;
        }

        let (state, value) = scratch(&[Some(destination), base, index_register]);
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_push(state);
        emitter.emit_push(value);
        self.emit_in_place_state(state);
        let mut emitter = X86Emitter::new(&mut self.code);
        // The state pointer is the last register that an operand replaces.
        let registers = match state_operands {
            [Some(base), Some(index)] => {
                emitter.emit_mov_rm(value, state, slot(base), OpWidth::W64);
                emitter.emit_mov_rm(state, state, slot(index), OpWidth::W64);
                [value, state]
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
        if matches!(state_operands, [Some(_), Some(_)]) {
            self.emit_in_place_state(state);
        }
        self.emit_in_place_result(Some(destination), state, value);
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_pop(value);
        emitter.emit_pop(state);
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
        let base = base.map(|base| live(base).unwrap_or_else(|| loaded(false)));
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
