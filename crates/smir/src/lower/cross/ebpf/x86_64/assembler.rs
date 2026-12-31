//! Labels, state fields and operands on top of the shared x86-64 encoder.

use super::super::label::Label;
use super::super::plan::Width;
use crate::ir::ops::X86AluEncoding;
use crate::ir::types::{DispSize, OpWidth};
use crate::lower::regalloc::PhysReg;
use crate::lower::x86_64::{X86Cond, X86Emitter};
use crate::lower::{CodeBuffer, LowerError};

/// Register that addresses the state.
const STATE: PhysReg = PhysReg::Rbp;

/// Distance of [`STATE`] from the start of the state. It puts the first 256
/// bytes within reach of 8-bit displacements.
pub(super) const STATE_BIAS: i32 = 128;

/// Bytes of a 32-bit branch displacement.
const REL32_BYTES: usize = 4;

/// An instruction operand. Fields are byte offsets into the state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Operand {
    Register(PhysReg),
    Field(i32),
    /// Sign-extended to the operation width.
    Immediate(i32),
}

/// Two-operand instructions of the first opcode group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Alu {
    Add,
    Or,
    And,
    Subtract,
    Xor,
    Compare,
}

impl Alu {
    /// Opcode extension of the immediate forms.
    const fn digit(self) -> u8 {
        match self {
            Self::Add => 0,
            Self::Or => 1,
            Self::And => 4,
            Self::Subtract => 5,
            Self::Xor => 6,
            Self::Compare => 7,
        }
    }

    /// First opcode of the register and memory forms.
    pub const fn opcode(self) -> u8 {
        self.digit() << 3
    }
}

pub(super) const fn op_width(width: Width) -> OpWidth {
    match width {
        Width::W32 => OpWidth::W32,
        Width::W64 => OpWidth::W64,
    }
}

/// Scalar width of an access of `bytes`.
pub(super) const fn access_width(bytes: u32) -> OpWidth {
    match bytes {
        1 => OpWidth::W8,
        2 => OpWidth::W16,
        4 => OpWidth::W32,
        _ => OpWidth::W64,
    }
}

/// Assembler with labels that may be bound after their use.
#[derive(Default)]
pub(super) struct Assembler {
    code: CodeBuffer,
    /// Code offset of each bound label.
    labels: Vec<Option<u32>>,
    /// Displacements to fill in, as code offset and target.
    fixups: Vec<(usize, Label)>,
}

impl Assembler {
    /// The instruction encoder at the current position.
    pub fn emit(&mut self) -> X86Emitter<'_> {
        X86Emitter::new(&mut self.code)
    }

    pub fn code(&mut self) -> &mut CodeBuffer {
        &mut self.code
    }

    pub fn offset(&self) -> u32 {
        self.code.position() as u32
    }

    // ------------------------------------------------------------------
    // Labels and branches
    // ------------------------------------------------------------------

    pub fn new_label(&mut self) -> Label {
        self.labels.push(None);
        Label(self.labels.len() as u32 - 1)
    }

    pub fn bind(&mut self, label: Label) {
        self.labels[label.0 as usize] = Some(self.offset());
    }

    /// Record that the displacement just emitted leads to `label`.
    fn refer(&mut self, label: Label) {
        self.fixups
            .push((self.code.position() - REL32_BYTES, label));
    }

    pub fn jump(&mut self, label: Label) {
        self.emit().emit_jmp_rel32(0);
        self.refer(label);
    }

    pub fn jump_if(&mut self, condition: X86Cond, label: Label) {
        self.emit().emit_jcc_rel32(condition, 0);
        self.refer(label);
    }

    pub fn call(&mut self, label: Label) {
        self.emit().emit_call_rel32(0);
        self.refer(label);
    }

    /// Resolve all branches and return the code with the label offsets.
    pub fn finish(mut self) -> Result<(Vec<u8>, Vec<Option<u32>>), LowerError> {
        for (at, label) in std::mem::take(&mut self.fixups) {
            let target =
                self.labels[label.0 as usize].ok_or_else(|| LowerError::UndefinedLabel {
                    label: format!("eBPF label {}", label.0),
                })?;
            let distance = i64::from(target) - (at + REL32_BYTES) as i64;
            let distance =
                i32::try_from(distance).map_err(|_| LowerError::RelocationOutOfRange {
                    offset: at,
                    target: target as usize,
                })?;
            self.code.patch_i32(at, distance);
        }
        Ok((self.code.into_data(), self.labels))
    }

    // ------------------------------------------------------------------
    // State fields
    // ------------------------------------------------------------------

    pub fn load_field(&mut self, dst: PhysReg, field: i32) {
        self.emit()
            .emit_mov_rm(dst, STATE, field - STATE_BIAS, OpWidth::W64);
    }

    pub fn store_field(&mut self, field: i32, src: PhysReg) {
        self.emit()
            .emit_mov_mr(STATE, field - STATE_BIAS, src, OpWidth::W64);
    }

    /// Store a sign-extended immediate.
    pub fn store_field_immediate(&mut self, field: i32, value: i32) {
        self.emit().emit_mov_mi_disp(
            STATE,
            field - STATE_BIAS,
            DispSize::Auto,
            i64::from(value),
            OpWidth::W64,
        );
    }

    /// Store the low half of `src` to a 32-bit field.
    pub fn store_field_word(&mut self, field: i32, src: PhysReg) {
        self.emit()
            .emit_mov_mr(STATE, field - STATE_BIAS, src, OpWidth::W32);
    }

    /// `field = field op immediate`, or the comparison of both.
    pub fn alu_field_immediate(&mut self, op: Alu, field: i32, value: i32, width: Width) {
        self.emit().emit_alu_mi_disp(
            op.digit(),
            STATE,
            field - STATE_BIAS,
            DispSize::Auto,
            i64::from(value),
            op_width(width),
        );
    }

    /// `field = field op src`.
    pub fn alu_field_register(&mut self, op: Alu, field: i32, src: PhysReg, width: Width) {
        self.emit().emit_alu_mem_disp(
            op.opcode(),
            src,
            STATE,
            field - STATE_BIAS,
            DispSize::Auto,
            op_width(width),
            X86AluEncoding::RmReg,
        );
    }

    /// Call through an address in the state.
    pub fn call_field(&mut self, field: i32) {
        const CALL: u8 = 2;
        self.emit()
            .emit_group5_m_disp(CALL, STATE, field - STATE_BIAS, DispSize::Auto);
    }

    // ------------------------------------------------------------------
    // Operands
    // ------------------------------------------------------------------

    pub fn mov(&mut self, dst: PhysReg, src: PhysReg, width: Width) {
        self.emit().emit_mov_rr(dst, src, op_width(width));
    }

    /// Load a constant without changing the flags.
    pub fn mov_constant(&mut self, dst: PhysReg, value: u64) {
        if u32::try_from(value).is_ok() {
            // Writing 32 bits clears the upper half.
            self.emit().emit_mov_ri(dst, value as i64, OpWidth::W32);
        } else {
            self.emit().emit_mov_ri(dst, value as i64, OpWidth::W64);
        }
    }

    /// `dst = src`; a 32-bit move clears the upper half.
    pub fn mov_operand(&mut self, dst: PhysReg, src: Operand, width: Width) {
        match src {
            Operand::Register(src) => self.mov(dst, src, width),
            Operand::Field(field) => {
                self.emit()
                    .emit_mov_rm(dst, STATE, field - STATE_BIAS, op_width(width));
            }
            Operand::Immediate(value) => {
                let value = width.truncate(i64::from(value) as u64);
                self.mov_constant(dst, value);
            }
        }
    }

    /// `dst = dst op src`, or the comparison of both.
    pub fn alu(&mut self, op: Alu, dst: PhysReg, src: Operand, width: Width) {
        let width = op_width(width);
        match src {
            Operand::Register(src) => self.emit().emit_alu_rr(op.opcode(), dst, src, width),
            Operand::Field(field) => self.emit().emit_alu_mem_disp(
                op.opcode(),
                dst,
                STATE,
                field - STATE_BIAS,
                DispSize::Auto,
                width,
                X86AluEncoding::RegRm,
            ),
            Operand::Immediate(value) => {
                self.emit()
                    .emit_alu_ri(op.digit(), dst, i64::from(value), width);
            }
        }
    }

    /// `dst = src + value` without changing the flags.
    pub fn lea(&mut self, dst: PhysReg, src: PhysReg, value: i32) {
        self.emit().emit_lea(dst, src, value);
    }

    /// Load `bytes` at `[base]` extended to 64 bits.
    pub fn load(&mut self, dst: PhysReg, base: PhysReg, disp: i32, bytes: u32, signed: bool) {
        let from = access_width(bytes);
        match (from, signed) {
            (OpWidth::W64, _) => self.emit().emit_mov_rm(dst, base, disp, OpWidth::W64),
            (_, true) => {
                self.emit()
                    .emit_movsx_rm_disp(dst, base, disp, DispSize::Auto, from, OpWidth::W64)
            }
            (_, false) => {
                self.emit()
                    .emit_movzx_rm_disp(dst, base, disp, DispSize::Auto, from, OpWidth::W32)
            }
        }
    }

    /// Store the low `bytes` of `src` at `[base + disp]`.
    pub fn store(&mut self, base: PhysReg, disp: i32, src: PhysReg, bytes: u32) {
        self.emit()
            .emit_mov_mr(base, disp, src, access_width(bytes));
    }

    /// Store an immediate, sign-extended to `bytes`.
    pub fn store_immediate(&mut self, base: PhysReg, disp: i32, value: i32, bytes: u32) {
        self.emit().emit_mov_mi_disp(
            base,
            disp,
            DispSize::Auto,
            i64::from(value),
            access_width(bytes),
        );
    }

    /// Compare the 64 bits at `[base + disp]` with `register`.
    pub fn compare_memory(&mut self, base: PhysReg, disp: i32, register: PhysReg) {
        self.emit().emit_alu_mem_disp(
            Alu::Compare.opcode(),
            register,
            base,
            disp,
            DispSize::Auto,
            OpWidth::W64,
            X86AluEncoding::RmReg,
        );
    }

    /// `dst = dst op [STATE + index + field]`, or the comparison of both.
    pub fn alu_indexed_field(&mut self, op: Alu, dst: PhysReg, index: PhysReg, field: i32) {
        self.emit().emit_alu_mem_sib_disp(
            op.opcode(),
            dst,
            Some(STATE),
            index,
            1,
            field - STATE_BIAS,
            DispSize::Auto,
            OpWidth::W64,
            X86AluEncoding::RegRm,
        );
    }

    /// Reverse the low `bytes` bytes of `src` and clear the rest.
    pub fn reverse_bytes(&mut self, dst: PhysReg, src: PhysReg, bytes: u32) {
        if bytes == 2 {
            self.emit().emit_movzx(dst, src, OpWidth::W16, OpWidth::W32);
            self.reverse_extended(dst, dst, bytes);
        } else {
            self.reverse_extended(dst, src, bytes);
        }
    }

    /// Reverse the low `bytes` bytes of `src`, whose other ones are zero.
    pub fn reverse_extended(&mut self, dst: PhysReg, src: PhysReg, bytes: u32) {
        let mut emitter = self.emit();
        emitter.emit_mov_rr(dst, src, OpWidth::W64);
        match bytes {
            2 => emitter.emit_rol_ri(dst, 8, OpWidth::W16),
            // This clears the upper half.
            4 => emitter.emit_bswap(dst, OpWidth::W32),
            _ => emitter.emit_bswap(dst, OpWidth::W64),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::PhysReg::{R8, R9, R10, R12, R13, R15, Rax, Rcx, Rdx, Rsi};
    use super::*;

    fn bytes(build: fn(&mut Assembler)) -> Vec<u8> {
        let mut assembler = Assembler::default();
        build(&mut assembler);
        assembler.finish().unwrap().0
    }

    #[test]
    fn instruction_bytes() {
        use Operand::{Field, Immediate, Register};
        use Width::{W32, W64};

        // Bytes from `llvm-mc -triple=x86_64 -x86-asm-syntax=intel`.
        let cases: [(&str, fn(&mut Assembler), &[u8]); 29] = [
            (
                "mov rcx, [rbp - 120]",
                |a| a.load_field(Rcx, 8),
                &[0x48, 0x8b, 0x4d, 0x88],
            ),
            (
                "mov rcx, [rbp + 872]",
                |a| a.load_field(Rcx, 1000),
                &[0x48, 0x8b, 0x8d, 0x68, 0x03, 0x00, 0x00],
            ),
            (
                "mov [rbp - 112], r8",
                |a| a.store_field(16, R8),
                &[0x4c, 0x89, 0x45, 0x90],
            ),
            (
                "mov [rbp - 112], r8d",
                |a| a.store_field_word(16, R8),
                &[0x44, 0x89, 0x45, 0x90],
            ),
            (
                "mov qword ptr [rbp - 104], -2",
                |a| a.store_field_immediate(24, -2),
                &[0x48, 0xc7, 0x45, 0x98, 0xfe, 0xff, 0xff, 0xff],
            ),
            (
                "add dword ptr [rbp - 96], 5",
                |a| a.alu_field_immediate(Alu::Add, 32, 5, W32),
                &[0x83, 0x45, 0xa0, 0x05],
            ),
            (
                "sub [rbp - 96], r9",
                |a| a.alu_field_register(Alu::Subtract, 32, R9, W64),
                &[0x4c, 0x29, 0x4d, 0xa0],
            ),
            ("call [rbp - 88]", |a| a.call_field(40), &[0xff, 0x55, 0xa8]),
            (
                "mov r10d, 0xffffffff",
                |a| a.mov_constant(R10, 0xffff_ffff),
                &[0x41, 0xba, 0xff, 0xff, 0xff, 0xff],
            ),
            (
                "mov r10, -1",
                |a| a.mov_constant(R10, u64::MAX),
                &[0x49, 0xc7, 0xc2, 0xff, 0xff, 0xff, 0xff],
            ),
            (
                "movabs r10, 0x100000000",
                |a| a.mov_constant(R10, 1 << 32),
                &[0x49, 0xba, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00],
            ),
            (
                "cmp rdx, 7",
                |a| a.alu(Alu::Compare, Rdx, Immediate(7), W64),
                &[0x48, 0x83, 0xfa, 0x07],
            ),
            (
                "cmp rdx, 0x1000",
                |a| a.alu(Alu::Compare, Rdx, Immediate(0x1000), W64),
                &[0x48, 0x81, 0xfa, 0x00, 0x10, 0x00, 0x00],
            ),
            (
                "xor rdx, [rbp - 120]",
                |a| a.alu(Alu::Xor, Rdx, Field(8), W64),
                &[0x48, 0x33, 0x55, 0x88],
            ),
            (
                "and r12d, r15d",
                |a| a.alu(Alu::And, R12, Register(R15), W32),
                &[0x45, 0x21, 0xfc],
            ),
            (
                "lea rax, [r13 - 8]",
                |a| a.lea(Rax, R13, -8),
                &[0x49, 0x8d, 0x45, 0xf8],
            ),
            (
                "movzx edx, byte ptr [r13]",
                |a| a.load(Rdx, R13, 0, 1, false),
                &[0x41, 0x0f, 0xb6, 0x55, 0x00],
            ),
            (
                "movsx rdx, word ptr [r12 + 4]",
                |a| a.load(Rdx, R12, 4, 2, true),
                &[0x49, 0x0f, 0xbf, 0x54, 0x24, 0x04],
            ),
            (
                "movsxd rdx, dword ptr [rcx]",
                |a| a.load(Rdx, Rcx, 0, 4, true),
                &[0x48, 0x63, 0x11],
            ),
            (
                "mov edx, [rcx]",
                |a| a.load(Rdx, Rcx, 0, 4, false),
                &[0x8b, 0x11],
            ),
            (
                "mov [rcx], sil",
                |a| a.store(Rcx, 0, Rsi, 1),
                &[0x40, 0x88, 0x31],
            ),
            (
                "mov word ptr [r12 + 8], 0xffff",
                |a| a.store_immediate(R12, 8, -1, 2),
                &[0x66, 0x41, 0xc7, 0x44, 0x24, 0x08, 0xff, 0xff],
            ),
            (
                "cmp [rcx + 4], rax",
                |a| a.compare_memory(Rcx, 4, Rax),
                &[0x48, 0x39, 0x41, 0x04],
            ),
            (
                "cmp rax, [rbp + rcx + 896]",
                |a| a.alu_indexed_field(Alu::Compare, Rax, Rcx, 1024),
                &[0x48, 0x3b, 0x84, 0x0d, 0x80, 0x03, 0x00, 0x00],
            ),
            (
                "movzx r8d, r9w; rol r8w, 8",
                |a| a.reverse_bytes(R8, R9, 2),
                &[0x45, 0x0f, 0xb7, 0xc1, 0x66, 0x41, 0xc1, 0xc0, 0x08],
            ),
            (
                "rol r8w, 8",
                |a| a.reverse_extended(R8, R8, 2),
                &[0x66, 0x41, 0xc1, 0xc0, 0x08],
            ),
            (
                "mov r8, r9; bswap r8d",
                |a| a.reverse_bytes(R8, R9, 4),
                &[0x4d, 0x89, 0xc8, 0x41, 0x0f, 0xc8],
            ),
            (
                "bswap r8d",
                |a| a.reverse_bytes(R8, R8, 4),
                &[0x41, 0x0f, 0xc8],
            ),
            (
                "mov r8, r9; bswap r8",
                |a| a.reverse_bytes(R8, R9, 8),
                &[0x4d, 0x89, 0xc8, 0x49, 0x0f, 0xc8],
            ),
        ];
        for (text, build, expected) in cases {
            assert_eq!(bytes(build), expected, "{text}");
        }
    }

    #[test]
    fn branches_reach_labels_in_both_directions() {
        let mut assembler = Assembler::default();
        let start = assembler.new_label();
        let end = assembler.new_label();
        assembler.bind(start);
        assembler.jump_if(X86Cond::E, end);
        assembler.call(start);
        assembler.jump(start);
        assembler.bind(end);
        let (code, labels) = assembler.finish().unwrap();
        // je +10; call -11; jmp -16
        let expected = [
            [0x0f, 0x84, 10, 0, 0, 0].as_slice(),
            &[0xe8, 0xf5, 0xff, 0xff, 0xff],
            &[0xe9, 0xf0, 0xff, 0xff, 0xff],
        ]
        .concat();
        assert_eq!((code, labels), (expected, vec![Some(0), Some(16)]));
    }

    #[test]
    fn unbound_labels_are_an_error() {
        let mut assembler = Assembler::default();
        let label = assembler.new_label();
        assembler.jump(label);
        assert!(matches!(
            assembler.finish(),
            Err(LowerError::UndefinedLabel { .. })
        ));
    }
}
