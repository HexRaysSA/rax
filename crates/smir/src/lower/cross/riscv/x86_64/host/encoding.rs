//! x86-64 instruction encoding for the RISC-V region compiler.
//!
//! Encodings follow the Intel Software Developer's Manual, volume 2. Branches
//! and constant operands use 32-bit displacements that are filled in when the
//! code is complete.

use crate::lower::LowerError;
use crate::lower::cross::riscv::engine::masm::{Cc, Label};
use crate::lower::cross::riscv::engine::return_tables::ReturnTables;
use crate::lower::return_table::TableIndex;
use crate::lower::x86_64::older_hosts::steps::Insn;
use crate::lower::x86_64::older_hosts::{
    Source, VexInstruction, replace, replace_cipher, replace_mix_columns,
};

pub(super) const RAX: u8 = 0;
pub(super) const RCX: u8 = 1;
pub(super) const RDX: u8 = 2;
pub(super) const RBX: u8 = 3;
pub(super) const RSP: u8 = 4;
pub(super) const RDI: u8 = 7;

/// `ModRM.rm` operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Rm {
    Reg(u8),
    /// `[base + displacement]`
    At(u8, i32),
    /// `[base + index * 2^shift + displacement]`. The index is not `rsp`.
    Indexed(u8, u8, u32, i32),
    /// Constant behind the code, or a place in it.
    Constant(Label),
}

/// Opcode with its mandatory prefix and map.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Op {
    /// 0, 0x66, 0xf3 or 0xf2.
    prefix: u8,
    /// 0 for one-byte opcodes, then `0F`, `0F 38` and `0F 3A`.
    map: u8,
    opcode: u8,
    /// `REX.W` or `VEX.W`.
    wide: bool,
    /// `VEX.L`, which selects 256-bit registers.
    long: bool,
}

pub(super) const fn op(prefix: u8, map: u8, opcode: u8) -> Op {
    Op {
        prefix,
        map,
        opcode,
        wide: false,
        long: false,
    }
}

/// One-byte opcode.
pub(super) const fn basic(opcode: u8) -> Op {
    op(0, 0, opcode)
}

impl Op {
    pub const fn wide(self, wide: bool) -> Self {
        Self { wide, ..self }
    }

    pub const fn long(self) -> Self {
        Self { long: true, ..self }
    }
}

/// Condition code of `Jcc`, `SETcc` and `CMOVcc`.
pub(super) fn condition(cc: Cc) -> u8 {
    match cc {
        Cc::Ult => 0x2,
        Cc::Uge => 0x3,
        Cc::Eq => 0x4,
        Cc::Ne => 0x5,
        Cc::Ule => 0x6,
        Cc::Ugt => 0x7,
        Cc::Slt => 0xc,
        Cc::Sge => 0xd,
        Cc::Sle => 0xe,
        Cc::Sgt => 0xf,
    }
}

/// Signed overflow.
pub(super) const OVERFLOW: u8 = 0x0;
/// Parity, which `UCOMISS` sets for unordered operands.
pub(super) const PARITY: u8 = 0xa;

/// 32-bit displacement that refers to a label.
struct Fixup {
    at: usize,
    /// End of the instruction, to which the displacement is relative.
    end: usize,
    label: Label,
}

/// Code bytes with symbolic targets and constants.
#[derive(Default)]
pub(super) struct Code {
    bytes: Vec<u8>,
    labels: Vec<Option<usize>>,
    fixups: Vec<Fixup>,
    constants: Vec<(Vec<u8>, Label)>,
    return_tables: ReturnTables,
    /// Whether [`Self::vex`] writes legacy instructions.
    lacks_avx: bool,
    /// First instruction for which there are none.
    missing: Option<Op>,
}

impl Code {
    /// Code for a host that may lack AVX.
    pub fn new(lacks_avx: bool) -> Self {
        Self {
            lacks_avx,
            ..Self::default()
        }
    }

    pub fn new_label(&mut self) -> Label {
        self.labels.push(None);
        Label(self.labels.len() - 1)
    }

    pub fn bind(&mut self, label: Label) {
        self.labels[label.0] = Some(self.bytes.len());
    }

    pub fn offset_of(&self, label: Label) -> usize {
        self.labels[label.0].unwrap_or(0)
    }

    /// Operand that refers to `bytes`, whose number is a multiple of 16. That
    /// aligns all constants to 16 bytes.
    pub fn constant(&mut self, bytes: &[u8]) -> Rm {
        debug_assert!(bytes.len().is_multiple_of(16));
        if let Some((_, label)) = self.constants.iter().find(|(known, _)| known == bytes) {
            return Rm::Constant(*label);
        }
        let label = self.new_label();
        self.constants.push((bytes.to_vec(), label));
        Rm::Constant(label)
    }

    /// Operand that refers to the table for `places`, with its index.
    pub fn return_table(&mut self, places: &[(u64, Label)]) -> Option<(Rm, TableIndex)> {
        let new_label = || {
            self.labels.push(None);
            Label(self.labels.len() - 1)
        };
        let (label, index) = self.return_tables.table_for(places, new_label)?;
        Some((Rm::Constant(label), index))
    }

    /// Place the constants and tables, and resolve every reference.
    pub fn finish(&mut self) -> Result<Vec<u8>, LowerError> {
        if let Some(op) = self.missing {
            return Err(LowerError::UnsupportedOp {
                op: format!("{op:02x?} on a host without AVX"),
            });
        }
        while !self.bytes.len().is_multiple_of(16) {
            self.bytes.push(0xcc);
        }
        for (bytes, label) in std::mem::take(&mut self.constants) {
            self.bind(label);
            self.bytes.extend_from_slice(&bytes);
        }
        let offset_of = |label: Label| self.labels[label.0];
        let tables = self.return_tables.take_entries(self.bytes.len(), offset_of);
        for (label, entries) in tables {
            self.bind(label);
            for value in entries.concat() {
                self.bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        for fixup in std::mem::take(&mut self.fixups) {
            let Some(target) = self.labels[fixup.label.0] else {
                return Err(LowerError::UndefinedLabel {
                    label: format!("{:?}", fixup.label),
                });
            };
            let distance = target as i64 - fixup.end as i64;
            let Ok(distance) = i32::try_from(distance) else {
                return Err(LowerError::RelocationOutOfRange {
                    offset: fixup.at,
                    target,
                });
            };
            self.bytes[fixup.at..fixup.at + 4].copy_from_slice(&distance.to_le_bytes());
        }
        Ok(std::mem::take(&mut self.bytes))
    }

    pub fn raw(&mut self, bytes: &[u8]) {
        self.bytes.extend_from_slice(bytes);
    }

    fn reference(&mut self, label: Label, trailing: usize) {
        let at = self.bytes.len();
        self.fixups.push(Fixup {
            at,
            end: at + 4 + trailing,
            label,
        });
        self.bytes.extend_from_slice(&[0; 4]);
    }

    /// `JMP rel32`
    pub fn jump(&mut self, label: Label) {
        self.bytes.push(0xe9);
        self.reference(label, 0);
    }

    /// `CALL rel32`
    pub fn call(&mut self, label: Label) {
        self.bytes.push(0xe8);
        self.reference(label, 0);
    }

    /// `Jcc rel32`
    pub fn jump_if(&mut self, condition: u8, label: Label) {
        self.bytes.extend_from_slice(&[0x0f, 0x80 | condition]);
        self.reference(label, 0);
    }

    /// `ModRM`, `SIB` and displacement. `trailing` counts the immediate bytes
    /// that follow.
    fn operand(&mut self, reg: u8, rm: Rm, trailing: usize) {
        let reg = (reg & 7) << 3;
        match rm {
            Rm::Reg(rm) => self.bytes.push(0xc0 | reg | (rm & 7)),
            Rm::Constant(label) => {
                self.bytes.push(reg | 5);
                self.reference(label, trailing);
            }
            Rm::At(base, displacement) => {
                let mode = Self::mode(base, displacement);
                self.bytes.push(mode | reg | (base & 7));
                if base & 7 == RSP {
                    self.bytes.push(0x24);
                }
                self.displacement(mode, displacement);
            }
            Rm::Indexed(base, index, shift, displacement) => {
                debug_assert_ne!(index, RSP);
                let mode = Self::mode(base, displacement);
                self.bytes.push(mode | reg | 4);
                self.bytes
                    .push(((shift as u8) << 6) | ((index & 7) << 3) | (base & 7));
                self.displacement(mode, displacement);
            }
        }
    }

    /// `ModRM.mod` for a displacement. `rbp` and `r13` always need one.
    fn mode(base: u8, displacement: i32) -> u8 {
        if displacement == 0 && base & 7 != 5 {
            0
        } else if i8::try_from(displacement).is_ok() {
            0x40
        } else {
            0x80
        }
    }

    fn displacement(&mut self, mode: u8, displacement: i32) {
        match mode {
            0x40 => self.bytes.push(displacement as u8),
            0x80 => self.bytes.extend_from_slice(&displacement.to_le_bytes()),
            _ => {}
        }
    }

    /// `(X, B)` extension bits of an operand.
    fn extensions(rm: Rm) -> (bool, bool) {
        match rm {
            Rm::Reg(rm) => (false, rm >= 8),
            Rm::At(base, _) => (false, base >= 8),
            Rm::Indexed(base, index, ..) => (index >= 8, base >= 8),
            Rm::Constant(_) => (false, false),
        }
    }

    /// Legacy encoding. `reg` is a register or an opcode extension.
    pub fn legacy(&mut self, op: Op, reg: u8, rm: Rm, immediate: &[u8]) {
        self.legacy_with(op, reg, rm, immediate, false);
    }

    /// Legacy encoding with byte registers, which need a REX prefix to name
    /// `spl`, `bpl`, `sil` and `dil`.
    pub fn legacy_byte(&mut self, op: Op, reg: u8, rm: Rm, immediate: &[u8]) {
        self.legacy_with(op, reg, rm, immediate, true);
    }

    fn legacy_with(&mut self, op: Op, reg: u8, rm: Rm, immediate: &[u8], force: bool) {
        if op.prefix != 0 {
            self.bytes.push(op.prefix);
        }
        let (x, b) = Self::extensions(rm);
        let rex =
            (u8::from(op.wide) << 3) | (u8::from(reg >= 8) << 2) | (u8::from(x) << 1) | u8::from(b);
        if rex != 0 || force {
            self.bytes.push(0x40 | rex);
        }
        match op.map {
            0 => {}
            1 => self.bytes.push(0x0f),
            2 => self.bytes.extend_from_slice(&[0x0f, 0x38]),
            _ => self.bytes.extend_from_slice(&[0x0f, 0x3a]),
        }
        self.bytes.push(op.opcode);
        self.operand(reg, rm, immediate.len());
        self.bytes.extend_from_slice(immediate);
    }

    /// 128-bit VEX encoding with `first` in `VEX.vvvv`, or legacy instructions with
    /// the same effect on a host without AVX.
    pub fn vex(&mut self, op: Op, reg: u8, first: u8, rm: Rm, immediate: &[u8]) {
        if self.lacks_avx {
            if self.replace_vex(op, reg, first, rm, immediate).is_none() {
                self.missing.get_or_insert(op);
            }
            return;
        }
        let (x, b) = Self::extensions(rm);
        let prefix = match op.prefix {
            0x66 => 1,
            0xf3 => 2,
            0xf2 => 3,
            _ => 0,
        };
        let last = ((!first & 0xf) << 3) | (u8::from(op.long) << 2) | prefix;
        let r = u8::from(reg < 8) << 7;
        if op.map == 1 && !op.wide && !x && !b {
            self.bytes.extend_from_slice(&[0xc5, r | last]);
        } else {
            let extensions = r | (u8::from(!x) << 6) | (u8::from(!b) << 5);
            let wide = u8::from(op.wide) << 7;
            self.bytes
                .extend_from_slice(&[0xc4, extensions | op.map, wide | last]);
        }
        self.bytes.push(op.opcode);
        self.operand(reg, rm, immediate.len());
        self.bytes.extend_from_slice(immediate);
    }

    /// Legacy instructions up to SSE4.2 with the effect of one of AES-NI or PCLMULQDQ
    /// that has the sources `reg` and `source`.
    pub fn cipher_steps(&mut self, op: Op, reg: u8, source: u8, immediate: &[u8]) {
        let replacement = replace_cipher(VexInstruction {
            insn: op.into(),
            register: reg,
            first: reg,
            source: Source::Register(source),
            immediate: immediate.first().copied(),
        });
        match replacement {
            Some(steps) => {
                self.bytes.extend(steps.before);
                self.bytes.extend(steps.after);
            }
            None => {
                self.missing.get_or_insert(op);
            }
        }
    }

    /// MixColumns of AES for `register`.
    pub fn mix_columns_steps(&mut self, register: u8) {
        self.bytes
            .extend(replace_mix_columns(register, register).before);
    }

    fn replace_vex(&mut self, op: Op, reg: u8, first: u8, rm: Rm, immediate: &[u8]) -> Option<()> {
        if op.long {
            return None;
        }
        let source = match rm {
            Rm::Reg(source) => Source::Register(source),
            // The frame of a region and its constants are aligned.
            Rm::At(RSP, offset) => Source::Memory {
                is_aligned: offset % 16 == 0,
            },
            Rm::Constant(_) => Source::Memory { is_aligned: true },
            Rm::At(..) | Rm::Indexed(..) => Source::Memory { is_aligned: false },
        };
        let replacement = replace(VexInstruction {
            insn: op.into(),
            register: reg,
            first,
            source,
            immediate: immediate.first().copied(),
        })?;
        self.bytes.extend(replacement.before);
        if let Some(step) = replacement.memory {
            let rm = match rm {
                Rm::At(RSP, offset) => Rm::At(RSP, offset + step.depth),
                Rm::Indexed(RSP, index, shift, offset) => {
                    Rm::Indexed(RSP, index, shift, offset + step.depth)
                }
                _ => rm,
            };
            let immediate = step.immediate.as_slice();
            self.legacy(step.insn.into(), step.register, rm, immediate);
        }
        self.bytes.extend(replacement.after);
        Some(())
    }
}

impl From<Op> for Insn {
    fn from(op: Op) -> Self {
        Self {
            map: op.map,
            prefix: match op.prefix {
                0x66 => 1,
                0xf3 => 2,
                0xf2 => 3,
                _ => 0,
            },
            opcode: op.opcode,
            wide: op.wide,
        }
    }
}

impl From<Insn> for Op {
    fn from(insn: Insn) -> Self {
        let prefix = [0, 0x66, 0xf3, 0xf2][usize::from(insn.prefix & 3)];
        op(prefix, insn.map, insn.opcode).wide(insn.wide)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn legacy(op: Op, reg: u8, rm: Rm, immediate: &[u8]) -> Vec<u8> {
        let mut code = Code::default();
        code.legacy(op, reg, rm, immediate);
        code.bytes
    }

    fn vex(op: Op, reg: u8, first: u8, rm: Rm, immediate: &[u8]) -> Vec<u8> {
        let mut code = Code::default();
        code.vex(op, reg, first, rm, immediate);
        code.bytes
    }

    #[test]
    fn operands_match_the_llvm_assembler() {
        // llvm-mc -triple=x86_64 -show-encoding
        let load = basic(0x8b).wide(true);
        let cases: [(Vec<u8>, &[u8]); 14] = [
            // vcvtph2ps %xmm12, %ymm4
            (
                vex(op(0x66, 2, 0x13).long(), 4, 0, Rm::Reg(12), &[]),
                &[0xc4, 0xc2, 0x7d, 0x13, 0xe4],
            ),
            // vpaddq (%rax), %ymm5, %ymm5
            (
                vex(op(0x66, 1, 0xd4).long(), 5, 5, Rm::At(0, 0), &[]),
                &[0xc5, 0xd5, 0xd4, 0x28],
            ),
            // movq 512(%r15), %rax
            (
                legacy(load, 0, Rm::At(15, 512), &[]),
                &[0x49, 0x8b, 0x87, 0x00, 0x02, 0x00, 0x00],
            ),
            // movq (%rsp), %r12
            (
                legacy(load, 12, Rm::At(4, 0), &[]),
                &[0x4c, 0x8b, 0x24, 0x24],
            ),
            // movq (%r13), %rcx
            (
                legacy(load, 1, Rm::At(13, 0), &[]),
                &[0x49, 0x8b, 0x4d, 0x00],
            ),
            // movq (%r12), %rcx
            (
                legacy(load, 1, Rm::At(12, 0), &[]),
                &[0x49, 0x8b, 0x0c, 0x24],
            ),
            // movq (%rbp,%r9,8), %rbx
            (
                legacy(load, 3, Rm::Indexed(5, 9, 3, 0), &[]),
                &[0x4a, 0x8b, 0x5c, 0xcd, 0x00],
            ),
            // movl %esi, %r8d
            (legacy(basic(0x8b), 8, Rm::Reg(6), &[]), &[0x44, 0x8b, 0xc6]),
            // vaddss %xmm3, %xmm2, %xmm1
            (
                vex(op(0xf3, 1, 0x58), 1, 2, Rm::Reg(3), &[]),
                &[0xc5, 0xea, 0x58, 0xcb],
            ),
            // vaddpd %xmm13, %xmm12, %xmm11
            (
                vex(op(0x66, 1, 0x58), 11, 12, Rm::Reg(13), &[]),
                &[0xc4, 0x41, 0x19, 0x58, 0xdd],
            ),
            // vpshufd $78, (%r10,%r11), %xmm4
            (
                vex(op(0x66, 1, 0x70), 4, 0, Rm::Indexed(10, 11, 0, 0), &[78]),
                &[0xc4, 0x81, 0x79, 0x70, 0x24, 0x1a, 0x4e],
            ),
            // vpextrq $1, %xmm9, %r11
            (
                vex(op(0x66, 3, 0x16).wide(true), 9, 0, Rm::Reg(11), &[1]),
                &[0xc4, 0x43, 0xf9, 0x16, 0xcb, 0x01],
            ),
            // shlxq %rcx, %rdi, %r8
            (
                vex(op(0x66, 2, 0xf7).wide(true), 8, 1, Rm::Reg(7), &[]),
                &[0xc4, 0x62, 0xf1, 0xf7, 0xc7],
            ),
            // vfmadd231sd %xmm3, %xmm2, %xmm1
            (
                vex(op(0x66, 2, 0xb9).wide(true), 1, 2, Rm::Reg(3), &[]),
                &[0xc4, 0xe2, 0xe9, 0xb9, 0xcb],
            ),
        ];
        for (code, expected) in cases {
            assert_eq!(code, expected);
        }
    }

    #[test]
    fn constants_follow_the_code_and_count_immediates() {
        let mut code = Code::default();
        let constant = code.constant(&[7; 16]);
        assert_eq!(code.constant(&[7; 16]), constant);
        // pshufd $0, constant(%rip), %xmm1
        code.legacy(op(0x66, 1, 0x70), 1, constant, &[0]);
        let bytes = code.finish().unwrap();
        assert_eq!(bytes[..9], [0x66, 0x0f, 0x70, 0x0d, 7, 0, 0, 0, 0]);
        assert_eq!(bytes[16..], [7; 16]);
    }
}
