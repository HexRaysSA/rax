//! Host registers whose guest values the region does not use.
//!
//! Each guest register from R8 to R15 lives in the host register of the same
//! name. A region that names some of them nowhere keeps their values in its
//! frame and has the host registers for its probes. Every exit returns them.
//! Helpers preserve them like any other register of the guest, and none of them
//! reads a register that its instruction does not name.

use super::super::super::{X86_64Lowerer, X86Emitter};
use crate::X86_STATE_PTR_AT_RBP;
use crate::regalloc::PhysReg;
use rax_smir::ir::types::{ArchReg, OpWidth, VReg};
use rax_smir::ir::{SmirFunction, X86LiftMode};

/// Three registers for a probe, and one for the state pointer.
const MAX_BORROWED: usize = 4;

/// The load and the store of the borrowed registers cost as much as the probes
/// of fewer accesses save.
const MIN_ACCESSES: usize = 3;

/// The candidates. R12 and R13 take one more byte as a base register.
const CANDIDATES: [PhysReg; 8] = [
    PhysReg::R8,
    PhysReg::R9,
    PhysReg::R10,
    PhysReg::R11,
    PhysReg::R14,
    PhysReg::R15,
    PhysReg::R13,
    PhysReg::R12,
];

/// The borrowed registers of a region, in the order of their use.
#[derive(Default)]
pub(super) struct BorrowedRegisters {
    registers: Vec<PhysReg>,
    /// Displacements of the guest values from the frame pointer.
    slots: Vec<i32>,
}

impl BorrowedRegisters {
    pub(super) fn registers(&self) -> &[PhysReg] {
        &self.registers
    }
}

/// Opcodes of the one-byte or of the two-byte map whose low three bits are a
/// register.
fn opcode_registers(is_two_byte: bool) -> fn(u8) -> bool {
    if is_two_byte {
        |opcode| matches!(opcode, 0xC8..=0xCF)
    } else {
        |opcode| matches!(opcode, 0x50..=0x5F | 0x90..=0x97 | 0xB0..=0xBF)
    }
}

/// Registers R8 to R15 that the encoding of a 64-bit instruction can name, one
/// bit each. The number of a vector register counts as well.
fn extended_registers(bytes: &[u8]) -> u8 {
    let at = |position: usize| bytes.get(position).copied().unwrap_or(0);
    let mut position = 0;
    while matches!(
        at(position),
        0x26 | 0x2E | 0x36 | 0x3E | 0x64..=0x67 | 0xF0 | 0xF2 | 0xF3
    ) {
        position += 1;
    }
    let mut named = 0u8;
    let mut name = |is_extended: bool, number: u8| {
        if is_extended {
            named |= 1 << (number & 7);
        }
    };
    let mut name_operand = |payload: u8| {
        let number = !(payload >> 3) & 0xF;
        name(number >= 8, number);
    };
    // Opcodes whose low three bits are a register.
    let mut has_register: fn(u8) -> bool = |_| false;
    let (reg, index, base) = match at(position) {
        // XOP shares its first byte with POP.
        0x8F => return u8::MAX,
        // The payload of REX2 is M0:R4:X4:B4:W:R3:X3:B3. The registers above
        // R15 have the fourth bit.
        0xD5 => {
            let payload = at(position + 1);
            position += 2;
            has_register = opcode_registers(payload & 0x80 != 0);
            let names = |bit: u8| payload >> bit & 0x11 == 1;
            (names(2), names(1), names(0))
        }
        0xC5 => {
            let payload = at(position + 1);
            name_operand(payload);
            position += 2;
            (payload & 0x80 == 0, false, false)
        }
        escape @ (0xC4 | 0x62) => {
            let payload = at(position + 1);
            name_operand(at(position + 2));
            position += if escape == 0x62 { 4 } else { 3 };
            (
                payload & 0x80 == 0,
                payload & 0x40 == 0,
                payload & 0x20 == 0,
            )
        }
        first => {
            let rex = if (0x40..=0x4F).contains(&first) {
                position += 1;
                first
            } else {
                0
            };
            let is_two_byte = at(position) == 0x0F;
            has_register = opcode_registers(is_two_byte);
            if is_two_byte {
                position += 1;
                if matches!(at(position), 0x38 | 0x3A) {
                    position += 1;
                }
            }
            (rex & 4 != 0, rex & 2 != 0, rex & 1 != 0)
        }
    };
    let opcode = at(position);
    name(base && has_register(opcode), opcode);
    let modrm = at(position + 1);
    name(reg, modrm >> 3);
    name(base, modrm);
    if modrm >> 6 != 3 && modrm & 7 == 4 {
        let sib = at(position + 2);
        name(index, sib >> 3);
        name(base, sib);
    }
    named
}

impl X86_64Lowerer {
    /// Permit the region to use the host registers of guest registers that it
    /// does not name. None of its helpers may execute another instruction of the
    /// guest.
    pub fn set_borrowed_registers(&mut self, on: bool) {
        self.host_operands.borrows = on;
    }

    /// Number of registers that the last function has lent to its probes. They
    /// were not available to its operations.
    pub fn borrowed_registers(&self) -> usize {
        self.lent_registers().len()
    }

    /// Registers without a guest value while the region runs. The fourth one
    /// has the state pointer.
    pub(in super::super::super) fn lent_registers(&self) -> &[PhysReg] {
        &self.host_operands.borrowed.registers
    }

    /// Choose the registers for a region with this number of accesses.
    pub(super) fn borrow_registers(&mut self, func: &SmirFunction, accesses: usize) {
        if !self.host_operands.borrows || accesses < MIN_ACCESSES {
            return;
        }
        let mut named = 0u8;
        for block in &func.blocks {
            if self.native_exits.contains_key(&block.id) {
                continue;
            }
            for op in &block.ops {
                let registers = op.kind.dests().into_iter().chain(op.kind.source_vregs());
                for register in registers {
                    if let VReg::Arch(ArchReg::X86(register)) = register
                        && let Some(number @ 8..=15) = register.gpr_index()
                    {
                        named |= 1 << (number - 8);
                    }
                }
            }
        }
        if self.x86_lift_mode() == X86LiftMode::Mode64 {
            for ((block, _), instruction) in &self.x86_instruction_bytes {
                if !self.native_exits.contains_key(block) {
                    named |= extended_registers(instruction.as_slice());
                }
            }
        }
        for register in CANDIDATES {
            let is_named = named >> (register.encoding() - 8) & 1 != 0;
            if is_named || !self.regalloc.reserve_register(register) {
                continue;
            }
            let slot = self.regalloc.alloc_stack_slot();
            let borrowed = &mut self.host_operands.borrowed;
            borrowed.registers.push(register);
            borrowed.slots.push(slot);
            if borrowed.registers.len() == MAX_BORROWED {
                break;
            }
        }
    }

    /// Load the registers that the region holds itself at an entry, or return
    /// them at an exit. No flag changes.
    pub(in super::super::super) fn emit_region_registers(&mut self, leaves: bool) {
        self.emit_vector_frame(leaves);
        let rbp = PhysReg::Rbp;
        let mut emitter = X86Emitter::new(&mut self.code);
        let BorrowedRegisters { registers, slots } = &self.host_operands.borrowed;
        for (&register, &slot) in registers.iter().zip(slots) {
            if leaves {
                emitter.emit_mov_rm(register, rbp, slot, OpWidth::W64);
            } else {
                emitter.emit_mov_mr(rbp, slot, register, OpWidth::W64);
            }
        }
        if !leaves && let Some(&state) = registers.get(MAX_BORROWED - 1) {
            emitter.emit_mov_rm(state, rbp, X86_STATE_PTR_AT_RBP, OpWidth::W64);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::extended_registers;

    /// Bit of a register from R8 to R15.
    fn bits(registers: &[u8]) -> u8 {
        registers.iter().fold(0, |bits, r| bits | 1 << (r - 8))
    }

    #[test]
    fn encodings_name_their_extended_registers() {
        // Each set may be larger than the operands, but never smaller.
        let cases: [(&[u8], &[u8]); 15] = [
            (&[0x48, 0x89, 0xC8], &[]),                       // mov rax, rcx
            (&[0x4C, 0x89, 0xC0], &[8]),                      // mov rax, r8
            (&[0x49, 0x89, 0xC7], &[15]),                     // mov r15, rax
            (&[0x41, 0x54], &[12]),                           // push r12
            (&[0x49, 0x0F, 0xCB], &[11]),                     // bswap r11
            (&[0x4B, 0x8B, 0x04, 0xD1], &[9, 10]),            // mov rax, [r9+r10*8]
            (&[0x66, 0x45, 0x0F, 0xBE, 0xEE], &[13, 14]),     // movsx r13w, r14b
            (&[0xC4, 0xC2, 0xA8, 0xF2, 0xC1], &[9, 10]),      // andn eax, r10d, r9d
            (&[0xC5, 0x78, 0x50, 0xC8], &[9]),                // vmovmskps r9d, xmm0
            (&[0x4C, 0x0F, 0x38, 0xF6, 0xD8], &[11]),         // wrssq [rax], r11
            (&[0x8F, 0x00], &[8, 9, 10, 11, 12, 13, 14, 15]), // pop [rax]
            (&[0xC5, 0xF8, 0x77], &[]),                       // vzeroupper
            (&[0xD5, 0x4C, 0x89, 0xC0], &[]),                 // mov rax, r24
            (&[0xD5, 0x1C, 0x89, 0xC0], &[8]),                // mov r16, r8
            (&[0xD5, 0xA3, 0xB6, 0x04, 0xD1], &[9]),          // movzx eax, byte [r9+r26*8]
        ];
        for (encoding, registers) in cases {
            let (named, expected) = (extended_registers(encoding), bits(registers));
            assert_eq!(named & expected, expected, "{encoding:02X?}: {named:08b}");
        }
        // An instruction without such an operand leaves all of them free.
        for encoding in [cases[0].0, cases[11].0, cases[12].0] {
            assert_eq!(extended_registers(encoding), 0, "{encoding:02X?}");
        }
        // cmp byte [r9], 5. The opcode is no register.
        assert_eq!(extended_registers(&[0x41, 0x80, 0x39, 0x05]), bits(&[9]));
    }
}
