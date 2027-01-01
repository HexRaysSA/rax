//! Host registers whose guest values the region does not use.
//!
//! Each guest register from R8 to R15 lives in the host register of the same
//! name. A region that names some of them nowhere keeps their values in its
//! frame and has the host registers for its probes. Every exit returns them.
//! Helpers preserve them like any other register of the guest, and none of them
//! reads a register that its instruction does not name.

use super::super::super::{X86_64Lowerer, X86Emitter};
use super::super::Boundary;
use super::super::compact::resident;
use crate::X86_STATE_PTR_AT_RBP;
use crate::regalloc::PhysReg;
use rax_smir::ir::ops::SmirOp;
use rax_smir::ir::types::{ArchReg, OpWidth, VReg};
use rax_smir::ir::{SmirFunction, X86LiftMode};

/// Three registers for a probe, and one for the state pointer.
pub(super) const MAX_BORROWED: usize = 4;

/// The load and the store of the borrowed registers cost as much as the probes
/// of fewer accesses save. An instruction with a register from the state counts
/// as an access, because it needs the state pointer.
const MIN_ACCESSES: usize = 3;

/// The candidates. R12 and R13 take one more byte as a base register.
pub(super) const CANDIDATES: [PhysReg; 8] = [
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

/// Operands of an instruction that are vector or MMX registers for certain. An
/// operand in memory is none.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct VectorFields {
    /// The register field of the ModR/M byte, and the operand of a VEX prefix.
    reg: bool,
    /// The other field.
    rm: bool,
}

/// Classes of encodings with an opcode in one of the maps 0F, 0F38 and 0F3A.
#[derive(Clone, Copy, PartialEq, Eq)]
enum MapEncoding {
    Legacy,
    Vex,
    Evex,
}

impl VectorFields {
    const BOTH: Self = Self {
        reg: true,
        rm: true,
    };
    const REG: Self = Self {
        reg: true,
        rm: false,
    };
    const RM: Self = Self {
        reg: false,
        rm: true,
    };

    /// `map` is 1 to 3. `repeats` says whether the instruction has the prefix F3.
    fn of(encoding: MapEncoding, map: u8, opcode: u8, repeats: bool) -> Self {
        let is_vector = match (map, opcode) {
            // CVTSI2SD and others, MOVD and MOVQ, and PINSRW
            (1, 0x2A | 0x6E | 0xC4) => return Self::REG,
            (1, 0x7E) => return if repeats { Self::BOTH } else { Self::REG },
            // CVTTSD2SI and others, MOVMSKPS, PEXTRW and PMOVMSKB
            (1, 0x2C | 0x2D | 0x50 | 0xC5 | 0xD7) => return Self::RM,
            (
                1,
                0x10..=0x17
                | 0x28
                | 0x29
                | 0x2B
                | 0x2E
                | 0x2F
                | 0x51..=0x6D
                | 0x6F..=0x76
                | 0x7C
                | 0x7D
                | 0x7F
                | 0xC2
                | 0xC6
                | 0xD0..=0xFE,
            ) => true,
            (2, _) => match encoding {
                MapEncoding::Legacy => matches!(
                    opcode,
                    0x00..=0x0B
                        | 0x10
                        | 0x14
                        | 0x15
                        | 0x17
                        | 0x1C..=0x1E
                        | 0x20..=0x2B
                        | 0x30..=0x41
                        | 0xC8..=0xCD
                        | 0xCF
                        | 0xDB..=0xDF
                ),
                MapEncoding::Vex => opcode < 0xE0,
                // VPBROADCASTB, VPBROADCASTW, VPBROADCASTD and VPBROADCASTQ
                MapEncoding::Evex if matches!(opcode, 0x7A..=0x7C) => return Self::REG,
                MapEncoding::Evex => opcode < 0xE0,
            },
            // PEXTRB to EXTRACTPS, PINSRB, and PINSRD
            (3, 0x14..=0x17 | 0x20 | 0x22) => return Self::REG,
            // RORX, and operations on mask registers
            (3, 0x30..=0x33 | 0xF0) => false,
            (3, _) => true,
            _ => false,
        };
        if is_vector {
            Self::BOTH
        } else {
            Self::default()
        }
    }
}

/// Whether an operand of the 64-bit instruction is a vector or MMX register.
pub(super) fn names_vector(bytes: &[u8]) -> bool {
    named_registers(bytes).1 != VectorFields::default()
}

/// Registers R8 to R15 that the encoding of a 64-bit instruction can name, one
/// bit each.
pub(super) fn extended_registers(bytes: &[u8]) -> u8 {
    named_registers(bytes).0
}

/// [`extended_registers`], and the vector registers among the operands.
fn named_registers(bytes: &[u8]) -> (u8, VectorFields) {
    let at = |position: usize| bytes.get(position).copied().unwrap_or(0);
    let mut position = 0;
    let mut repeats = false;
    while matches!(
        at(position),
        0x26 | 0x2E | 0x36 | 0x3E | 0x64..=0x67 | 0xF0 | 0xF2 | 0xF3
    ) {
        repeats |= at(position) == 0xF3;
        position += 1;
    }
    let mut named = 0u8;
    let mut name = |is_extended: bool, number: u8| {
        if is_extended {
            named |= 1 << (number & 7);
        }
    };
    // Encoding and map of an instruction that can have vector registers, and the
    // register in its prefix.
    let mut vector_map = None;
    let mut operand = 0;
    let operand_of = |payload: u8| !(payload >> 3) & 0xF;
    // Opcodes whose low three bits are a register.
    let mut has_register: fn(u8) -> bool = |_| false;
    let (reg, index, base) = match at(position) {
        // XOP shares its first byte with POP.
        0x8F => return (u8::MAX, VectorFields::default()),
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
            operand = operand_of(payload);
            repeats = payload & 3 == 2;
            vector_map = Some((MapEncoding::Vex, 1));
            position += 2;
            (payload & 0x80 == 0, false, false)
        }
        escape @ (0xC4 | 0x62) => {
            let (payload, fields) = (at(position + 1), at(position + 2));
            operand = operand_of(fields);
            repeats = fields & 3 == 2;
            let (encoding, map) = if escape == 0x62 {
                (MapEncoding::Evex, payload & 7)
            } else {
                (MapEncoding::Vex, payload & 0x1F)
            };
            vector_map = Some((encoding, map));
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
                let map = match at(position) {
                    0x38 => 2,
                    0x3A => 3,
                    _ => 1,
                };
                vector_map = Some((MapEncoding::Legacy, map));
                position += usize::from(map != 1);
            }
            (rex & 4 != 0, rex & 2 != 0, rex & 1 != 0)
        }
    };
    let opcode = at(position);
    let vectors = vector_map.map_or(VectorFields::default(), |(encoding, map)| {
        VectorFields::of(encoding, map, opcode, repeats)
    });
    let modrm = at(position + 1);
    let is_register = modrm >> 6 == 3;
    let has_sib = !is_register && modrm & 7 == 4;
    name(base && has_register(opcode), opcode);
    // An instruction with a vector in either field has none but vectors in its
    // prefix.
    name(operand >= 8 && vectors == VectorFields::default(), operand);
    name(reg && !vectors.reg, modrm >> 3);
    name(base && !has_sib && !(is_register && vectors.rm), modrm);
    if has_sib {
        let sib = at(position + 2);
        name(index, sib >> 3);
        name(base, sib);
    }
    (named, vectors)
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

    /// Whether the region has the state pointer and the three registers of a
    /// probe.
    pub(in super::super::super) fn lends_state_pointer(&self) -> bool {
        self.lent_registers().len() == MAX_BORROWED
    }

    /// Instructions that use a guest register in the state.
    fn count_state_users(&self, func: &SmirFunction) -> usize {
        let in_state = |register: VReg| match register {
            VReg::Arch(ArchReg::X86(register)) => register
                .gpr_index()
                .is_some_and(|index| resident(index).is_none()),
            _ => false,
        };
        let uses_state = |op: &SmirOp| {
            let registers = op.kind.dests().into_iter().chain(op.kind.source_vregs());
            registers.into_iter().any(in_state)
        };
        func.blocks
            .iter()
            .filter(|block| !self.native_exits.contains_key(&block.id))
            .filter(|block| block.ops.iter().any(uses_state))
            .count()
    }

    /// Choose the registers for a region with this number of accesses. One with a
    /// CALL of itself always gains, because each pass avoids an exit and an entry.
    pub(super) fn borrow_registers(&mut self, func: &SmirFunction, accesses: usize) {
        if !self.host_operands.borrows {
            return;
        }
        let is_frequent = self.host_operands.spared != 0
            || !self.local_calls.is_empty()
            || accesses + self.count_state_users(func) >= MIN_ACCESSES;
        if !is_frequent {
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
        self.choose_stack_home(func, named);
    }

    /// Load the registers that the region holds itself at an entry, or return
    /// them where it ends. No flag changes.
    pub(in super::super::super) fn emit_region_registers(&mut self, boundary: Boundary) {
        let leaves = boundary != Boundary::Entry;
        self.emit_vector_frame(boundary);
        self.emit_mmx_frame(leaves);
        let rbp = PhysReg::Rbp;
        let BorrowedRegisters { registers, slots } = &self.host_operands.borrowed;
        let homes: Vec<(PhysReg, i32)> = registers.iter().copied().zip(slots.clone()).collect();
        let state = homes.get(MAX_BORROWED - 1).copied();
        let has_spared = self.host_operands.spared != 0;
        if let Some((state, slot)) = state
            && leaves
            && has_spared
        {
            // Not every exit has the state pointer in its register.
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rm(state, rbp, X86_STATE_PTR_AT_RBP, OpWidth::W64);
            self.emit_spared_registers(state, slot, leaves);
        }
        for &(register, slot) in &homes {
            let is_spared = self.is_spared(register);
            let mut emitter = X86Emitter::new(&mut self.code);
            match (leaves, is_spared) {
                (true, true) => {}
                (true, false) => emitter.emit_mov_rm(register, rbp, slot, OpWidth::W64),
                (false, true) if state.is_some_and(|(state, _)| state != register) => {}
                (false, _) => emitter.emit_mov_mr(rbp, slot, register, OpWidth::W64),
            }
        }
        if let Some((state, slot)) = state {
            if !leaves {
                let mut emitter = X86Emitter::new(&mut self.code);
                emitter.emit_mov_rm(state, rbp, X86_STATE_PTR_AT_RBP, OpWidth::W64);
            }
            if !leaves && has_spared {
                self.emit_spared_registers(state, slot, leaves);
            }
            self.emit_stack_home_transfer(state, leaves);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{extended_registers, names_vector};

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

    #[test]
    fn the_numbers_of_vector_registers_do_not_count() {
        let cases: [(&[u8], &[u8], bool); 16] = [
            (&[0xF2, 0x45, 0x0F, 0x58, 0xC1], &[], true), // addsd xmm8, xmm9
            (&[0xF2, 0x45, 0x0F, 0x58, 0x01], &[9], true), // addsd xmm8, [r9]
            // movsd xmm9, [r10+r11*8]
            (&[0xF2, 0x47, 0x0F, 0x10, 0x0C, 0xDA], &[10, 11], true),
            (&[0xF2, 0x4C, 0x0F, 0x2C, 0xC1], &[8], true), // cvttsd2si r8, xmm1
            (&[0xF2, 0x4D, 0x0F, 0x2A, 0xC1], &[9], true), // cvtsi2sd xmm8, r9
            (&[0x66, 0x4D, 0x0F, 0x6E, 0xC1], &[9], true), // movq xmm8, r9
            (&[0x66, 0x4D, 0x0F, 0x7E, 0xC1], &[9], true), // movq r9, xmm8
            (&[0xF3, 0x45, 0x0F, 0x7E, 0xC1], &[], true),  // movq xmm8, xmm9
            (&[0x66, 0x45, 0x0F, 0xD7, 0xC1], &[8], true), // pmovmskb r8d, xmm9
            (&[0x66, 0x45, 0x0F, 0x38, 0x00, 0xC1], &[], true), // pshufb xmm8, xmm9
            // pinsrd xmm8, r9d, 1
            (&[0x66, 0x45, 0x0F, 0x3A, 0x22, 0xC1, 1], &[9], true),
            (&[0xC4, 0x41, 0x33, 0x58, 0xC1], &[], true), // vaddsd xmm8, xmm9, xmm9
            // vfmadd231sd xmm8, xmm9, [r10]
            (&[0xC4, 0x42, 0xB1, 0xB9, 0x02], &[10], true),
            // rorx r8d, r9d, 1, and cmpbexadd [r9], r8d, r10d
            (&[0xC4, 0x43, 0x7B, 0xF0, 0xC1, 1], &[8, 9], false),
            (&[0xC4, 0x42, 0x29, 0xE6, 0x01], &[8, 9, 10], false),
            (&[0x4D, 0x0F, 0xAF, 0xC1], &[8, 9], false), // imul r8, r9
        ];
        for (encoding, registers, has_vectors) in cases {
            let named = extended_registers(encoding);
            assert_eq!(named, bits(registers), "{encoding:02X?}: {named:08b}");
            assert_eq!(names_vector(encoding), has_vectors, "{encoding:02X?}");
        }
    }
}
