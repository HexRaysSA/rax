//! The code of a replacement with several steps.
//!
//! The frame below the stack pointer has the slots of the steps and then the vector
//! registers that they change. LEA moves the stack pointer, because it keeps the flags.
//! The constants are behind the code. SSE wants aligned memory, so that a register takes
//! a constant in front of the step that needs it.

use super::exact;
use super::fused::{CONTROL, Fused, TO_NEAREST};
use super::steps::*;
use super::{MemoryStep, Replacement, Source, VexInstruction};

const MOVMSKPS: Insn = insn(1, 0, 0x50);

const RAX: u8 = 0;
const RCX: u8 = 1;

/// Registers for the values of the steps.
const SPARES: usize = 5;
/// Slot for RAX and RCX. The steps use those in front of it.
const GENERAL: i32 = 16 * 9;
/// Place of the vector registers.
const SAVED: i32 = GENERAL + 16;
/// Bytes of the frame, for a constant and a memory operand besides the spares.
const FRAME: i32 = SAVED + 16 * (SPARES as i32 + 2) + 16;

/// Bytes with the places that refer to them.
struct Constant {
    bytes: [u8; 16],
    /// Positions of the displacements in the code.
    uses: Vec<usize>,
}

pub(super) struct Sequence {
    code: Vec<u8>,
    constants: Vec<Constant>,
    spares: [u8; SPARES],
    /// Register for a constant, and the one that it holds.
    constant: u8,
    held: Option<[u8; 16]>,
    operand: u8,
    /// Whether [`Self::operand`] has to come from the memory of the caller.
    is_loaded: bool,
    /// Registers that the frame keeps: those of the steps, with a bit for each.
    own: u16,
    changed: u16,
}

impl Sequence {
    pub fn begin(instruction: VexInstruction) -> Self {
        let mut taken = 1u16 << instruction.register | 1 << instruction.first;
        if let Source::Register(source) = instruction.source {
            taken |= 1 << source;
        }
        // A blend has its mask register in the immediate operand. For another
        // instruction, one register fewer to choose from does not matter.
        if let Some(immediate) = instruction.immediate {
            taken |= 1 << (immediate >> 4);
        }
        let mut own = 0;
        let mut take = || {
            let register = (!(taken | own)).ilog2() as u8;
            own |= 1 << register;
            register
        };
        let spares = std::array::from_fn(|_| take());
        let constant = take();
        let (operand, is_loaded) = match instruction.source {
            Source::Register(source) => (source, false),
            Source::Memory { .. } => (take(), true),
        };
        Self {
            code: Vec::new(),
            constants: Vec::new(),
            spares,
            constant,
            held: None,
            operand,
            is_loaded,
            own,
            changed: if is_loaded { 1 << operand } else { 0 },
        }
    }

    /// Registers for the values of the steps.
    pub fn spares(&self) -> [u8; SPARES] {
        self.spares
    }

    /// Register with the operand of the `ModRM.rm` field.
    pub fn operand(&self) -> u8 {
        self.operand
    }

    fn mark(&mut self, register: u8) {
        self.changed |= self.own & 1 << (register & 15);
    }

    fn slot_step(&mut self, insn: Insn, register: u8, offset: i32) {
        emit_stack(&mut self.code, insn, register, offset);
    }

    /// An instruction with a constant as its memory operand.
    fn constant_step(&mut self, insn: Insn, register: u8, bytes: [u8; 16]) {
        emit_opcode(&mut self.code, insn, register, 0);
        self.code.push((register & 7) << 3 | 5); // [rip + disp32]
        let position = self.code.len();
        self.code.extend([0; 4]);
        match self.constants.iter_mut().find(|known| known.bytes == bytes) {
            Some(constant) => constant.uses.push(position),
            None => self.constants.push(Constant {
                bytes,
                uses: vec![position],
            }),
        }
    }

    /// Register with a constant.
    fn hold(&mut self, bytes: [u8; 16]) -> u8 {
        let register = self.constant;
        if self.held != Some(bytes) {
            self.get(register, Value::Constant(bytes));
            self.held = Some(bytes);
        }
        register
    }

    /// `jmp rel32`. Returns the position of its displacement.
    pub fn jump(&mut self) -> usize {
        self.code.push(0xE9);
        let position = self.code.len();
        self.code.extend([0; 4]);
        position
    }

    /// Let the jump with this displacement end here.
    pub fn land(&mut self, position: usize) {
        patch(&mut self.code, position);
        self.held = None;
    }

    /// Jump if a doubleword of `register` has its sign bit set. [`Self::end_test`] has
    /// to follow on both ways.
    pub fn jump_if_signed(&mut self, register: u8) -> usize {
        self.move_general(false, RCX);
        self.registers(MOVMSKPS, RCX, register);
        self.code.extend([0xE3, 0x05]); // jrcxz over the next jump
        self.jump()
    }

    pub fn end_test(&mut self) {
        self.move_general(true, RCX);
    }

    /// Load or store RAX or RCX.
    fn move_general(&mut self, is_load: bool, register: u8) {
        let offset = GENERAL + 8 * i32::from(register);
        let opcode = if is_load { 0x8B } else { 0x89 };
        self.code.extend([0x48, opcode]);
        emit_stack_operand(&mut self.code, register, offset);
    }

    /// Calculate `operation` for the operands in the slots of [`super::fused`], in a
    /// function. RCX changes.
    pub fn call_exact(&mut self, operation: Fused) {
        self.move_general(false, RAX);
        self.step(LDMXCSR_STMXCSR, STORE, slot(CONTROL), None);
        self.step(LDMXCSR_STMXCSR, LOAD, dwords(TO_NEAREST), None);
        self.code.push(0xB9); // mov ecx, imm32
        self.code.extend(operation.descriptor().to_le_bytes());
        self.code.extend([0x48, 0xB8]); // mov rax, imm64
        self.code.extend(exact::entry().to_le_bytes());
        self.code.extend([0xFF, 0xD0]); // call rax
        self.step(LDMXCSR_STMXCSR, LOAD, slot(CONTROL), None);
        self.move_general(true, RAX);
    }

    /// The complete code, which copies `result` to `target`.
    pub fn finish(mut self, target: u8, result: u8) -> Replacement {
        self.get(target, Value::Register(result));
        let saved = (0..16u8)
            .filter(|register| self.changed >> register & 1 != 0)
            .zip((SAVED..).step_by(16))
            .collect::<Vec<_>>();
        let mut before = Vec::new();
        move_stack(&mut before, -FRAME);
        for (register, offset) in &saved {
            emit_stack(&mut before, MOVUPS_STORE, *register, *offset);
        }
        for (register, offset) in &saved {
            emit_stack(&mut self.code, MOVUPS, *register, *offset);
        }
        move_stack(&mut self.code, FRAME);

        let mut after = self.code;
        if !self.constants.is_empty() {
            after.push(0xE9); // jmp rel32
            after.extend((16 * self.constants.len() as u32).to_le_bytes());
        }
        for constant in &self.constants {
            for position in &constant.uses {
                patch(&mut after, *position);
            }
            after.extend(constant.bytes);
        }
        let memory = self.is_loaded.then_some(MemoryStep {
            insn: MOVUPS,
            register: self.operand,
            immediate: None,
            depth: FRAME,
        });
        if memory.is_none() {
            before.append(&mut after);
        }
        Replacement {
            before,
            memory,
            after,
        }
    }
}

impl Steps for Sequence {
    fn step(&mut self, insn: Insn, register: u8, source: Value, immediate: Option<u8>) {
        self.mark(register);
        match source {
            Value::Slot(offset) => {
                debug_assert!(immediate.is_none());
                self.slot_step(insn, register, offset);
            }
            // This instruction takes any address.
            Value::Constant(bytes) if insn == LDMXCSR_STMXCSR => {
                self.constant_step(insn, register, bytes);
            }
            Value::Constant(bytes) => {
                let source = self.hold(bytes);
                emit_registers(&mut self.code, insn, register, source, immediate);
            }
            Value::Register(source) => {
                self.mark(source);
                emit_registers(&mut self.code, insn, register, source, immediate);
            }
        }
    }

    fn get(&mut self, register: u8, source: Value) {
        self.mark(register);
        match source {
            Value::Register(source) if source == register => {}
            Value::Register(source) => {
                emit_registers(&mut self.code, MOVAPS, register, source, None);
            }
            ZERO => emit_registers(&mut self.code, PXOR, register, register, None),
            Value::Constant(bytes) => self.constant_step(MOVUPS, register, bytes),
            Value::Slot(offset) => self.slot_step(MOVUPS, register, offset),
        }
    }

    fn put(&mut self, index: i32, register: u8) {
        self.slot_step(MOVUPS_STORE, register, 16 * index);
    }
}

/// Let the displacement at `position` refer to the end of `code`.
fn patch(code: &mut [u8], position: usize) {
    let distance = (code.len() - position - 4) as u32;
    code[position..position + 4].copy_from_slice(&distance.to_le_bytes());
}

/// `lea rsp, [rsp + distance]`
fn move_stack(code: &mut Vec<u8>, distance: i32) {
    code.extend([0x48, 0x8D, 0xA4, 0x24]);
    code.extend(distance.to_le_bytes());
}

/// The bytes of a legacy instruction in front of its `ModRM` byte.
pub(crate) fn emit_opcode(code: &mut Vec<u8>, insn: Insn, register: u8, base: u8) {
    match insn.prefix {
        1 => code.push(0x66),
        2 => code.push(0xF3),
        3 => code.push(0xF2),
        _ => {}
    }
    let rex = 0x40 | u8::from(insn.wide) << 3 | (register >> 3) << 2 | base >> 3;
    if rex != 0x40 {
        code.push(rex);
    }
    code.push(0x0F);
    match insn.map {
        2 => code.push(0x38),
        3 => code.push(0x3A),
        _ => {}
    }
    code.push(insn.opcode);
}

/// A legacy instruction with two registers.
pub(super) fn emit_registers(
    code: &mut Vec<u8>,
    insn: Insn,
    register: u8,
    source: u8,
    immediate: Option<u8>,
) {
    emit_opcode(code, insn, register, source);
    code.push(0xC0 | (register & 7) << 3 | source & 7);
    code.extend(immediate);
}

/// A legacy instruction with `[rsp + offset]`.
fn emit_stack(code: &mut Vec<u8>, insn: Insn, register: u8, offset: i32) {
    emit_opcode(code, insn, register, 0);
    emit_stack_operand(code, register, offset);
}

fn emit_stack_operand(code: &mut Vec<u8>, register: u8, offset: i32) {
    /// SIB byte with RSP as the base and without an index.
    const STACK: u8 = 0x24;
    let register = (register & 7) << 3;
    match i8::try_from(offset) {
        Ok(offset) => code.extend([0x44 | register, STACK, offset as u8]),
        Err(_) => {
            code.extend([0x84 | register, STACK]);
            code.extend(offset.to_le_bytes());
        }
    }
}
