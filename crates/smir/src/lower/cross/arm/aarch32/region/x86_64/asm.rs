//! x86-64 instruction encoding for the region emitter.
//!
//! Only the forms the emitter uses are here. Operands follow the Intel order:
//! destination first. All sizes are 32 bits unless a method name says
//! otherwise.

use super::super::emit::Label;
use super::HostFeatures;

pub(super) type Reg = u8;

pub(super) const RAX: Reg = 0;
pub(super) const RCX: Reg = 1;
pub(super) const RDX: Reg = 2;
pub(super) const RBX: Reg = 3;
pub(super) const RSP: Reg = 4;
pub(super) const RBP: Reg = 5;
pub(super) const RSI: Reg = 6;
pub(super) const RDI: Reg = 7;
pub(super) const R8: Reg = 8;
pub(super) const R9: Reg = 9;
pub(super) const R10: Reg = 10;
pub(super) const R11: Reg = 11;
pub(super) const R12: Reg = 12;
pub(super) const R13: Reg = 13;
pub(super) const R14: Reg = 14;
pub(super) const R15: Reg = 15;

/// A register or memory operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Rm {
    Reg(Reg),
    Mem { base: Reg, disp: i32 },
}

/// `[base + disp]`.
pub(super) const fn mem(base: Reg, disp: u32) -> Rm {
    Rm::Mem {
        base,
        disp: disp as i32,
    }
}

/// Two-operand arithmetic, by the opcode extension of its immediate form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Arith {
    Add = 0,
    Or = 1,
    Adc = 2,
    Sbb = 3,
    And = 4,
    Sub = 5,
    Xor = 6,
    Cmp = 7,
}

/// Shifts and rotates, by opcode extension.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ShiftOp {
    Rol = 0,
    Ror = 1,
    Rcr = 3,
    Shl = 4,
    Shr = 5,
    Sar = 7,
}

/// Condition codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Cond {
    Overflow = 0,
    NoOverflow = 1,
    Below = 2,
    AboveEqual = 3,
    Equal = 4,
    NotEqual = 5,
    BelowEqual = 6,
    Above = 7,
    Sign = 8,
    NoSign = 9,
    /// Also an unordered comparison of floating-point numbers.
    Parity = 10,
    Less = 12,
    GreaterEqual = 13,
    LessEqual = 14,
    Greater = 15,
}

/// A growing buffer of code with labels. All branches use 32-bit offsets.
#[derive(Default)]
pub(super) struct Assembler {
    code: Vec<u8>,
    labels: Vec<Option<usize>>,
    bound: usize,
    /// Position of each 32-bit field to patch with the distance to a label.
    fixups: Vec<(usize, Label)>,
    /// The host lacks FMA, F16C or AVX2, so other instructions replace theirs.
    lacks_vex: bool,
    /// The same for AES-NI and for PCLMULQDQ.
    lacks_aes: bool,
    lacks_pclmulqdq: bool,
}

impl Assembler {
    /// Code for a host with these extensions.
    pub(super) fn new(features: &HostFeatures) -> Self {
        Self {
            lacks_vex: !features.modern,
            lacks_aes: !features.aes,
            lacks_pclmulqdq: !features.pclmulqdq,
            ..Self::default()
        }
    }

    pub(super) fn lacks_vex(&self) -> bool {
        self.lacks_vex
    }

    pub(super) fn lacks_aes(&self) -> bool {
        self.lacks_aes
    }

    pub(super) fn lacks_pclmulqdq(&self) -> bool {
        self.lacks_pclmulqdq
    }

    pub(super) fn position(&self) -> usize {
        self.code.len()
    }

    pub(super) fn new_label(&mut self) -> Label {
        self.labels.push(None);
        Label(self.labels.len() - 1)
    }

    pub(super) fn bind(&mut self, label: Label) {
        debug_assert!(self.labels[label.0].is_none(), "a label is bound once");
        self.labels[label.0] = Some(self.code.len());
        self.bound += 1;
    }

    /// The number of labels in front of this point. While it stays the same, no
    /// other code leads here.
    pub(super) fn labels_so_far(&self) -> usize {
        self.bound
    }

    /// The instructions between two labels, for a copy of them elsewhere. Returns `None`
    /// if one of them branches to a label.
    pub(super) fn code_between(&self, start: Label, end: Label) -> Option<Vec<u8>> {
        let [start, end] = [start, end].map(|label| self.labels[label.0]);
        let place = start?..end?;
        let has_branch = self.fixups.iter().any(|(at, _)| place.contains(at));
        (!has_branch).then(|| self.code[place].to_vec())
    }

    /// Emits instructions from [`Self::code_between`], or others that run anywhere.
    pub(super) fn repeat(&mut self, code: &[u8]) {
        self.code.extend(code);
    }

    pub(super) fn finish(mut self) -> Vec<u8> {
        for (position, label) in std::mem::take(&mut self.fixups) {
            let target = self.labels[label.0].expect("every referenced label is bound");
            let distance = target as i64 - (position as i64 + 4);
            self.code[position..position + 4].copy_from_slice(&(distance as i32).to_le_bytes());
        }
        self.code
    }

    /// Emits prefixes, opcode, ModRM and displacement. `byte` marks operands
    /// that name SPL, BPL, SIL and DIL, which exist only with a REX prefix.
    pub(super) fn encode(
        &mut self,
        prefix: Option<u8>,
        wide: bool,
        opcode: &[u8],
        reg: u8,
        rm: Rm,
        byte: bool,
    ) {
        self.code.extend(prefix);
        let base = match rm {
            Rm::Reg(register) => register,
            Rm::Mem { base, .. } => base,
        };
        let rex = u8::from(wide) << 3 | (reg >> 3) << 2 | base >> 3;
        let high_byte = |register: u8| (4..8).contains(&register);
        let needs_rex = byte && (high_byte(reg) || matches!(rm, Rm::Reg(r) if high_byte(r)));
        if rex != 0 || needs_rex {
            self.code.push(0x40 | rex);
        }
        self.code.extend(opcode);
        let reg = (reg & 7) << 3;
        match rm {
            Rm::Reg(register) => self.code.push(0xc0 | reg | register & 7),
            Rm::Mem { base, disp } => {
                // A base of RBP or R13 has no form without displacement.
                let short = i8::try_from(disp).is_ok();
                let mode = match (disp, base & 7) {
                    (0, 0..=4 | 6 | 7) => 0x00,
                    _ if short => 0x40,
                    _ => 0x80,
                };
                self.code.push(mode | reg | base & 7);
                if base & 7 == RSP {
                    self.code.push(0x24);
                }
                match mode {
                    0x40 => self.code.push(disp as u8),
                    0x80 => self.code.extend(disp.to_le_bytes()),
                    _ => {}
                }
            }
        }
    }

    pub(super) fn byte(&mut self, value: u8) {
        self.code.push(value);
    }

    fn imm32(&mut self, value: u32) {
        self.code.extend(value.to_le_bytes());
    }

    pub(super) fn mov(&mut self, rd: Reg, source: Rm) {
        if source != Rm::Reg(rd) {
            self.encode(None, false, &[0x8b], rd, source, false);
        }
    }

    pub(super) fn mov_64(&mut self, rd: Reg, source: Rm) {
        self.encode(None, true, &[0x8b], rd, source, false);
    }

    pub(super) fn store(&mut self, destination: Rm, rs: Reg) {
        if destination != Rm::Reg(rs) {
            self.encode(None, false, &[0x89], rs, destination, false);
        }
    }

    pub(super) fn store_64(&mut self, destination: Rm, rs: Reg) {
        self.encode(None, true, &[0x89], rs, destination, false);
    }

    pub(super) fn store_16(&mut self, destination: Rm, rs: Reg) {
        self.encode(Some(0x66), false, &[0x89], rs, destination, false);
    }

    pub(super) fn store_8(&mut self, destination: Rm, rs: Reg) {
        self.encode(None, false, &[0x88], rs, destination, true);
    }

    /// Exchanges `size` bytes of memory and of a register atomically.
    pub(super) fn exchange(&mut self, memory: Rm, register: Reg, size: u8) {
        match size {
            1 => self.encode(None, false, &[0x86], register, memory, true),
            2 => self.encode(Some(0x66), false, &[0x87], register, memory, false),
            _ => self.encode(None, false, &[0x87], register, memory, false),
        }
    }

    /// Stores `size` bytes of a register if the memory equals RAX, which
    /// becomes the old value otherwise. ZF tells whether it stored.
    pub(super) fn compare_and_exchange(&mut self, memory: Rm, register: Reg, size: u8) {
        const LOCK: u8 = 0xf0;
        self.code.push(LOCK);
        let prefix = (size == 2).then_some(0x66);
        let opcode = [0x0f, if size == 1 { 0xb0 } else { 0xb1 }];
        self.encode(prefix, size == 8, &opcode, register, memory, size == 1);
    }

    /// Copies 1, 2 or 4 bytes from the address in RSI to the one in RDI, and adds as many to
    /// both.
    pub(super) fn move_string(&mut self, size: u32) {
        match size {
            1 => self.code.push(0xa4),
            2 => self.code.extend([0x66, 0xa5]),
            _ => self.code.push(0xa5),
        }
    }

    /// Loads a constant without changing the flags.
    pub(super) fn mov_imm(&mut self, destination: Rm, value: u32) {
        match destination {
            Rm::Reg(register) => {
                if register >= 8 {
                    self.code.push(0x41);
                }
                self.code.push(0xb8 | register & 7);
            }
            Rm::Mem { .. } => self.encode(None, false, &[0xc7], 0, destination, false),
        }
        self.imm32(value);
    }

    pub(super) fn mov_imm_64(&mut self, register: Reg, value: u64) {
        self.code.push(0x48 | register >> 3);
        self.code.push(0xb8 | register & 7);
        self.code.extend(value.to_le_bytes());
    }

    pub(super) fn mov_imm_8(&mut self, destination: Rm, value: u8) {
        self.encode(None, false, &[0xc6], 0, destination, true);
        self.code.push(value);
    }

    pub(super) fn zero_extend_8(&mut self, rd: Reg, source: Rm) {
        self.encode(None, false, &[0x0f, 0xb6], rd, source, true);
    }

    pub(super) fn zero_extend_16(&mut self, rd: Reg, source: Rm) {
        self.encode(None, false, &[0x0f, 0xb7], rd, source, false);
    }

    pub(super) fn sign_extend_8(&mut self, rd: Reg, source: Rm) {
        self.encode(None, false, &[0x0f, 0xbe], rd, source, true);
    }

    pub(super) fn sign_extend_16(&mut self, rd: Reg, source: Rm) {
        self.encode(None, false, &[0x0f, 0xbf], rd, source, false);
    }

    /// Sign-extends 32 bits to 64.
    pub(super) fn sign_extend_32(&mut self, rd: Reg, source: Rm) {
        self.encode(None, true, &[0x63], rd, source, false);
    }

    /// Sign-extends 16 bits to 64.
    pub(super) fn sign_extend_16_64(&mut self, rd: Reg, source: Rm) {
        self.encode(None, true, &[0x0f, 0xbf], rd, source, false);
    }

    /// `rd = base + disp` modulo 2^32.
    pub(super) fn lea(&mut self, rd: Reg, base: Reg, disp: i32) {
        self.encode(None, false, &[0x8d], rd, Rm::Mem { base, disp }, false);
    }

    /// `rd = base + (index << scale)` modulo 2^32, with a scale of up to 3. RSP
    /// is no index.
    pub(super) fn lea_index(&mut self, rd: Reg, base: Reg, index: Reg, scale: u8) {
        debug_assert!(index != RSP && scale < 4);
        let rex = (rd >> 3) << 2 | (index >> 3) << 1 | base >> 3;
        if rex != 0 {
            self.code.push(0x40 | rex);
        }
        self.code.push(0x8d);
        // A base of RBP or R13 has no form without displacement.
        let has_displacement = base & 7 == RBP;
        let mode = if has_displacement { 0x40 } else { 0x00 };
        self.code.push(mode | (rd & 7) << 3 | RSP);
        self.code.push(scale << 6 | (index & 7) << 3 | base & 7);
        if has_displacement {
            self.code.push(0);
        }
    }

    pub(super) fn arith(&mut self, op: Arith, rd: Reg, source: Rm) {
        self.encode(None, false, &[(op as u8) << 3 | 3], rd, source, false);
    }

    pub(super) fn arith_64(&mut self, op: Arith, rd: Reg, source: Rm) {
        self.encode(None, true, &[(op as u8) << 3 | 3], rd, source, false);
    }

    /// The form with a memory destination.
    pub(super) fn arith_store(&mut self, op: Arith, destination: Rm, rs: Reg) {
        self.encode(None, false, &[(op as u8) << 3 | 1], rs, destination, false);
    }

    /// Compares a 64-bit memory operand with a register.
    pub(super) fn cmp_mem_64(&mut self, destination: Rm, rs: Reg) {
        self.encode(None, true, &[0x39], rs, destination, false);
    }

    pub(super) fn arith_imm(&mut self, op: Arith, destination: Rm, value: u32) {
        self.arith_imm_sized(op, destination, value, false);
    }

    /// The immediate is sign-extended to 64 bits.
    pub(super) fn arith_imm_64(&mut self, op: Arith, destination: Rm, value: i32) {
        self.arith_imm_sized(op, destination, value as u32, true);
    }

    fn arith_imm_sized(&mut self, op: Arith, destination: Rm, value: u32, wide: bool) {
        if let Ok(short) = i8::try_from(value as i32) {
            self.encode(None, wide, &[0x83], op as u8, destination, false);
            self.code.push(short as u8);
        } else {
            self.encode(None, wide, &[0x81], op as u8, destination, false);
            self.imm32(value);
        }
    }

    pub(super) fn arith_imm_8(&mut self, op: Arith, destination: Rm, value: u8) {
        self.encode(None, false, &[0x80], op as u8, destination, true);
        self.code.push(value);
    }

    /// An 8-bit operation with a register destination.
    pub(super) fn arith_8(&mut self, op: Arith, rd: Reg, source: Rm) {
        self.encode(None, false, &[(op as u8) << 3 | 2], rd, source, true);
    }

    /// An 8-bit operation with a memory destination.
    pub(super) fn arith_store_8(&mut self, op: Arith, destination: Rm, rs: Reg) {
        self.encode(None, false, &[(op as u8) << 3], rs, destination, true);
    }

    pub(super) fn test(&mut self, a: Rm, b: Reg) {
        self.encode(None, false, &[0x85], b, a, false);
    }

    pub(super) fn test_64(&mut self, a: Rm, b: Reg) {
        self.encode(None, true, &[0x85], b, a, false);
    }

    pub(super) fn test_imm(&mut self, a: Rm, value: u32) {
        self.encode(None, false, &[0xf7], 0, a, false);
        self.imm32(value);
    }

    pub(super) fn test_imm_8(&mut self, a: Rm, value: u8) {
        self.encode(None, false, &[0xf6], 0, a, true);
        self.code.push(value);
    }

    pub(super) fn not(&mut self, operand: Rm) {
        self.encode(None, false, &[0xf7], 2, operand, false);
    }

    pub(super) fn neg(&mut self, operand: Rm) {
        self.encode(None, false, &[0xf7], 3, operand, false);
    }

    pub(super) fn neg_64(&mut self, operand: Rm) {
        self.encode(None, true, &[0xf7], 3, operand, false);
    }

    /// Divides EDX:EAX; the quotient is in EAX.
    pub(super) fn div(&mut self, divisor: Rm) {
        self.encode(None, false, &[0xf7], 6, divisor, false);
    }

    /// Divides RDX:RAX; the quotient is in RAX.
    pub(super) fn idiv_64(&mut self, divisor: Rm) {
        self.encode(None, true, &[0xf7], 7, divisor, false);
    }

    /// Sign-extends RAX to RDX:RAX.
    pub(super) fn cqo(&mut self) {
        self.code.extend([0x48, 0x99]);
    }

    pub(super) fn imul(&mut self, rd: Reg, source: Rm) {
        self.encode(None, false, &[0x0f, 0xaf], rd, source, false);
    }

    pub(super) fn imul_64(&mut self, rd: Reg, source: Rm) {
        self.encode(None, true, &[0x0f, 0xaf], rd, source, false);
    }

    pub(super) fn imul_imm(&mut self, rd: Reg, source: Rm, value: u32) {
        self.encode(None, false, &[0x69], rd, source, false);
        self.imm32(value);
    }

    pub(super) fn shift_imm(&mut self, op: ShiftOp, operand: Rm, amount: u8) {
        self.encode(None, false, &[0xc1], op as u8, operand, false);
        self.code.push(amount);
    }

    pub(super) fn shift_imm_64(&mut self, op: ShiftOp, operand: Rm, amount: u8) {
        self.encode(None, true, &[0xc1], op as u8, operand, false);
        self.code.push(amount);
    }

    pub(super) fn shift_imm_16(&mut self, op: ShiftOp, operand: Rm, amount: u8) {
        self.encode(Some(0x66), false, &[0xc1], op as u8, operand, false);
        self.code.push(amount);
    }

    /// Shifts by CL modulo 32.
    pub(super) fn shift_cl(&mut self, op: ShiftOp, operand: Rm) {
        self.encode(None, false, &[0xd3], op as u8, operand, false);
    }

    /// Shifts by CL modulo 64.
    pub(super) fn shift_cl_64(&mut self, op: ShiftOp, operand: Rm) {
        self.encode(None, true, &[0xd3], op as u8, operand, false);
    }

    /// Copies a bit to CF.
    pub(super) fn bit_test(&mut self, operand: Rm, bit: u8) {
        self.encode(None, false, &[0x0f, 0xba], 4, operand, false);
        self.code.push(bit);
    }

    /// Inverts CF.
    pub(super) fn complement_carry(&mut self) {
        self.code.push(0xf5);
    }

    pub(super) fn bit_test_64(&mut self, operand: Rm, bit: u8) {
        self.encode(None, true, &[0x0f, 0xba], 4, operand, false);
        self.code.push(bit);
    }

    /// The index of the highest set bit. ZF is set if there is none.
    pub(super) fn bit_scan_reverse(&mut self, rd: Reg, source: Rm) {
        self.encode(None, false, &[0x0f, 0xbd], rd, source, false);
    }

    pub(super) fn bswap(&mut self, register: Reg) {
        if register >= 8 {
            self.code.push(0x41);
        }
        self.code.extend([0x0f, 0xc8 | register & 7]);
    }

    pub(super) fn bswap_64(&mut self, register: Reg) {
        let prefix = if register >= 8 { 0x49 } else { 0x48 };
        self.code.extend([prefix, 0x0f, 0xc8 | register & 7]);
    }

    pub(super) fn setcc(&mut self, condition: Cond, destination: Rm) {
        self.encode(
            None,
            false,
            &[0x0f, 0x90 | condition as u8],
            0,
            destination,
            true,
        );
    }

    pub(super) fn cmov(&mut self, condition: Cond, rd: Reg, source: Rm) {
        let opcode = [0x0f, 0x40 | condition as u8];
        self.encode(None, false, &opcode, rd, source, false);
    }

    pub(super) fn cmov_64(&mut self, condition: Cond, rd: Reg, source: Rm) {
        let opcode = [0x0f, 0x40 | condition as u8];
        self.encode(None, true, &opcode, rd, source, false);
    }

    pub(super) fn push(&mut self, register: Reg) {
        if register >= 8 {
            self.code.push(0x41);
        }
        self.code.push(0x50 | register & 7);
    }

    pub(super) fn pop(&mut self, register: Reg) {
        if register >= 8 {
            self.code.push(0x41);
        }
        self.code.push(0x58 | register & 7);
    }

    /// Pushes 8 bytes of memory.
    pub(super) fn push_value(&mut self, source: Rm) {
        self.encode(None, false, &[0xff], 6, source, false);
    }

    pub(super) fn ret(&mut self) {
        self.code.push(0xc3);
    }

    pub(super) fn mfence(&mut self) {
        self.code.extend([0x0f, 0xae, 0xf0]);
    }

    pub(super) fn jmp(&mut self, label: Label) {
        self.code.push(0xe9);
        self.relative(label);
    }

    pub(super) fn call(&mut self, label: Label) {
        self.code.push(0xe8);
        self.relative(label);
    }

    pub(super) fn jcc(&mut self, condition: Cond, label: Label) {
        self.code.extend([0x0f, 0x80 | condition as u8]);
        self.relative(label);
    }

    fn relative(&mut self, label: Label) {
        self.fixups.push((self.code.len(), label));
        self.imm32(0);
    }

    pub(super) fn jmp_indirect(&mut self, target: Rm) {
        self.encode(None, false, &[0xff], 4, target, false);
    }

    pub(super) fn call_indirect(&mut self, target: Rm) {
        self.encode(None, false, &[0xff], 2, target, false);
    }

    /// Moves 32 bits to an XMM register and clears the rest.
    pub(super) fn movd_to_xmm(&mut self, xmm: Reg, source: Rm) {
        self.encode(Some(0x66), false, &[0x0f, 0x6e], xmm, source, false);
    }

    pub(super) fn movd_from_xmm(&mut self, destination: Rm, xmm: Reg) {
        self.encode(Some(0x66), false, &[0x0f, 0x7e], xmm, destination, false);
    }

    pub(super) fn movq_store(&mut self, destination: Rm, xmm: Reg) {
        self.encode(Some(0x66), false, &[0x0f, 0xd6], xmm, destination, false);
    }

    pub(super) fn movups_load(&mut self, xmm: Reg, source: Rm) {
        self.encode(None, false, &[0x0f, 0x10], xmm, source, false);
    }

    pub(super) fn movups_store(&mut self, destination: Rm, xmm: Reg) {
        self.encode(None, false, &[0x0f, 0x11], xmm, destination, false);
    }

    pub(super) fn mov_xmm(&mut self, xmm: Reg, source: Reg) {
        self.encode(
            Some(0x66),
            false,
            &[0x0f, 0x6f],
            xmm,
            Rm::Reg(source),
            false,
        );
    }

    /// Takes the halfwords whose bit is set in `select` from `source`.
    pub(super) fn blend_words(&mut self, xmm: Reg, source: Reg, select: u8) {
        self.encode(
            Some(0x66),
            false,
            &[0x0f, 0x3a, 0x0e],
            xmm,
            Rm::Reg(source),
            false,
        );
        self.code.push(select);
    }

    pub(super) fn shuffle_words_32(&mut self, xmm: Reg, source: Reg, order: u8) {
        self.encode(
            Some(0x66),
            false,
            &[0x0f, 0x70],
            xmm,
            Rm::Reg(source),
            false,
        );
        self.code.push(order);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(emit: impl FnOnce(&mut Assembler)) -> Vec<u8> {
        let mut asm = Assembler::default();
        emit(&mut asm);
        asm.finish()
    }

    /// Expected bytes are the output of `clang -c` for the instruction in
    /// the comment.
    #[test]
    fn encodings_match_the_assembler() {
        // mov eax, dword ptr [rbp + 32]
        assert_eq!(bytes(|asm| asm.mov(RAX, mem(RBP, 32))), [0x8b, 0x45, 0x20]);
        // mov dword ptr [r12 + 256], r9d
        assert_eq!(
            bytes(|asm| asm.store(mem(R12, 256), R9)),
            [0x45, 0x89, 0x8c, 0x24, 0x00, 0x01, 0x00, 0x00]
        );
        // mov byte ptr [rax], sil
        assert_eq!(
            bytes(|asm| asm.store_8(mem(RAX, 0), RSI)),
            [0x40, 0x88, 0x30]
        );
        // xchg dword ptr [rax], r9d
        assert_eq!(
            bytes(|asm| asm.exchange(mem(RAX, 0), R9, 4)),
            [0x44, 0x87, 0x08]
        );
        // xchg word ptr [rax], dx
        assert_eq!(
            bytes(|asm| asm.exchange(mem(RAX, 0), RDX, 2)),
            [0x66, 0x87, 0x10]
        );
        // xchg byte ptr [rax], sil
        assert_eq!(
            bytes(|asm| asm.exchange(mem(RAX, 0), RSI, 1)),
            [0x40, 0x86, 0x30]
        );
        // lock cmpxchg byte ptr [rcx], dl
        assert_eq!(
            bytes(|asm| asm.compare_and_exchange(mem(RCX, 0), RDX, 1)),
            [0xf0, 0x0f, 0xb0, 0x11]
        );
        // lock cmpxchg word ptr [rcx], dx, with the prefixes exchanged
        assert_eq!(
            bytes(|asm| asm.compare_and_exchange(mem(RCX, 0), RDX, 2)),
            [0xf0, 0x66, 0x0f, 0xb1, 0x11]
        );
        // lock cmpxchg qword ptr [rcx], rdx
        assert_eq!(
            bytes(|asm| asm.compare_and_exchange(mem(RCX, 0), RDX, 8)),
            [0xf0, 0x48, 0x0f, 0xb1, 0x11]
        );
        // movsb, movsw and movsd
        let strings = [1, 2, 4].map(|size| bytes(|asm| asm.move_string(size)));
        assert_eq!(strings, [vec![0xa4], vec![0x66, 0xa5], vec![0xa5]]);
        // movzx r10d, byte ptr [r13]
        assert_eq!(
            bytes(|asm| asm.zero_extend_8(R10, mem(R13, 0))),
            [0x45, 0x0f, 0xb6, 0x55, 0x00]
        );
        // sub r14d, 4096
        assert_eq!(
            bytes(|asm| asm.arith_imm(Arith::Sub, Rm::Reg(R14), 4096)),
            [0x41, 0x81, 0xee, 0x00, 0x10, 0x00, 0x00]
        );
        // bt dword ptr [rbp + 68], 16
        assert_eq!(
            bytes(|asm| asm.bit_test(mem(RBP, 68), 16)),
            [0x0f, 0xba, 0x65, 0x44, 0x10]
        );
        // cmc
        assert_eq!(bytes(|asm| asm.complement_carry()), [0xf5]);
        // setae byte ptr [rbp + 70]
        assert_eq!(
            bytes(|asm| asm.setcc(Cond::AboveEqual, mem(RBP, 70))),
            [0x0f, 0x93, 0x45, 0x46]
        );
        // movabs rdx, 0x123456789abcdef0
        assert_eq!(
            bytes(|asm| asm.mov_imm_64(RDX, 0x1234_5678_9abc_def0)),
            [0x48, 0xba, 0xf0, 0xde, 0xbc, 0x9a, 0x78, 0x56, 0x34, 0x12]
        );
        // movsxd rcx, r11d
        assert_eq!(
            bytes(|asm| asm.sign_extend_32(RCX, Rm::Reg(R11))),
            [0x49, 0x63, 0xcb]
        );
        // jmp qword ptr [rcx + 8]
        assert_eq!(
            bytes(|asm| asm.jmp_indirect(mem(RCX, 8))),
            [0xff, 0x61, 0x08]
        );
        // push qword ptr [rcx + 8]
        assert_eq!(bytes(|asm| asm.push_value(mem(RCX, 8))), [0xff, 0x71, 0x08]);
    }

    /// Expected bytes are the output of `llvm-mc -triple=x86_64 -show-encoding`.
    #[test]
    fn sums_of_registers_match_the_assembler() {
        // lea r12d, [rbx + rsi]
        assert_eq!(
            bytes(|asm| asm.lea_index(R12, RBX, RSI, 0)),
            [0x44, 0x8d, 0x24, 0x33]
        );
        // lea r8d, [r13 + 4 * r14]
        assert_eq!(
            bytes(|asm| asm.lea_index(R8, R13, R14, 2)),
            [0x47, 0x8d, 0x44, 0xb5, 0x00]
        );
        // lea eax, [rbp + 8 * r15]
        assert_eq!(
            bytes(|asm| asm.lea_index(RAX, RBP, R15, 3)),
            [0x42, 0x8d, 0x44, 0xfd, 0x00]
        );
        // lea r9d, [r12 + 2 * rdi]
        assert_eq!(
            bytes(|asm| asm.lea_index(R9, R12, RDI, 1)),
            [0x45, 0x8d, 0x0c, 0x7c]
        );
    }

    #[test]
    fn branches_reach_labels_in_both_directions() {
        let code = bytes(|asm| {
            let back = asm.new_label();
            let ahead = asm.new_label();
            asm.bind(back);
            asm.jcc(Cond::Equal, ahead);
            asm.jmp(back);
            asm.call(back);
            asm.bind(ahead);
            asm.ret();
        });
        assert_eq!(
            code,
            [
                0x0f, 0x84, 0x0a, 0x00, 0x00, 0x00, // je +10
                0xe9, 0xf5, 0xff, 0xff, 0xff, // jmp -11
                0xe8, 0xf0, 0xff, 0xff, 0xff, // call -16
                0xc3,
            ]
        );
    }
}
