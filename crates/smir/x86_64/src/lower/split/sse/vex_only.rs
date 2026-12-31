//! VEX instructions without an EVEX instruction for the same operation.
//!
//! A host with AVX2 executes them itself, so only a host without it needs a
//! split form of them.

use super::super::emit::{
    HALF, Operand, Split, VMOVDQU_LOAD, VMOVDQU_STORE, VPAND, VPANDN, VPOR, Vex, sign_bits, slot,
    vex,
};
use super::super::encoding::Evex;
use super::{PMOVMSKB, ZERO, is_needed, unsupported};
use crate::LowerError;
use crate::lower::vector::masked_elements::{FRAME_SIZE, MASK_OFFSET, VALUE_OFFSET};
use crate::lower::{X86_64Lowerer, X86Emitter};
use crate::regalloc::PhysReg;
use rax_smir::ir::types::{Address, MemWidth};

const MOVMSKPS: Vex = vex(1, 0, 0x50);
const MOVMSKPD: Vex = vex(1, 1, 0x50);
const VPTEST: Vex = vex(2, 1, 0x17);
const VPUNPCKLQDQ: Vex = vex(1, 1, 0x6C);
const VPUNPCKHQDQ: Vex = vex(1, 1, 0x6D);
/// Bytes of the saved RAX in front of the stack slots of an open instruction.
const SAVED_RAX: i32 = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) enum VexOnly {
    /// `VMOVMSKPS`, `VMOVMSKPD`, `VPMOVMSKB`.
    SignMask(Vex),
    /// `VPTEST`, or `VTESTPS` and `VTESTPD` for the signs of elements of this
    /// many bytes.
    Test(Option<u32>),
    /// `VZEROALL` with `all`, or `VZEROUPPER`.
    Zero { all: bool },
    /// `VPCMPESTRM`, `VPCMPESTRI`, `VPCMPISTRM`, `VPCMPISTRI`.
    CompareStrings,
    /// `VMASKMOVPS`, `VMASKMOVPD`, `VPMASKMOVD`, `VPMASKMOVQ`.
    MaskedMove(MaskedMove),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) struct MaskedMove {
    is_load: bool,
    element: MemWidth,
}

/// The operation of `insn` on a host that needs a split form of it.
pub(in super::super) fn vex_only(insn: &Evex) -> Option<VexOnly> {
    if !is_needed() {
        return None;
    }
    let element = |is_wide: bool| if is_wide { MemWidth::B8 } else { MemWidth::B4 };
    Some(match (insn.map, insn.pp, insn.opcode) {
        (1, 0, 0x50) => VexOnly::SignMask(MOVMSKPS),
        (1, 1, 0x50) => VexOnly::SignMask(MOVMSKPD),
        (1, 1, 0xD7) => VexOnly::SignMask(PMOVMSKB),
        (1, 0, 0x77) => VexOnly::Zero {
            all: insn.length != 0,
        },
        (2, 1, 0x0E) => VexOnly::Test(Some(4)),
        (2, 1, 0x0F) => VexOnly::Test(Some(8)),
        (2, 1, 0x17) => VexOnly::Test(None),
        (2, 1, 0x2C..=0x2F) if insn.memory => VexOnly::MaskedMove(MaskedMove {
            is_load: insn.opcode <= 0x2D,
            element: element(insn.opcode & 1 != 0),
        }),
        (2, 1, 0x8C | 0x8E) if insn.memory => VexOnly::MaskedMove(MaskedMove {
            is_load: insn.opcode == 0x8C,
            element: element(insn.w),
        }),
        (3, 1, 0x60..=0x63) => VexOnly::CompareStrings,
        _ => return None,
    })
}

impl VexOnly {
    pub(in super::super) fn memory_bytes(&self, insn: &Evex) -> u32 {
        match self {
            Self::CompareStrings => 16,
            _ => insn.vector_bytes(),
        }
    }
}

impl Split<'_> {
    /// Execute `operation`, which is not a masked move.
    pub(in super::super) fn vex_only(&mut self, operation: VexOnly) -> Result<(), LowerError> {
        match operation {
            VexOnly::SignMask(insn) => {
                let source = self.half(self.insn.rm, 0);
                let long = self.long();
                self.write_general(self.insn.reg, |split, target| {
                    split.op(insn, long, target, 0, source, None);
                });
                Ok(())
            }
            VexOnly::Test(signs) => self.test(signs),
            VexOnly::Zero { all } => {
                self.clear_registers(all);
                Ok(())
            }
            VexOnly::CompareStrings => self.compare_strings(),
            VexOnly::MaskedMove(_) => Err(unsupported("a masked move has no staged operand")),
        }
    }

    /// Set ZF if the AND of both operands is zero, and CF if the one with the
    /// inverted first operand is.
    fn test(&mut self, signs: Option<u32>) -> Result<(), LowerError> {
        let first = self.half(self.insn.reg, 0);
        let second = self.scalar_source();
        let mut zero = self.operand_to_test(self.part(second, false), signs)?;
        let mut tested = self.insn.reg;
        if self.long() {
            // Both results of a half are quadwords of one register.
            let lower = self.combine_for_test(self.part(first, false), zero)?;
            let second = self.operand_to_test(self.part(second, true), signs)?;
            let upper = self.combine_for_test(self.part(first, true), second)?;
            self.op(VPOR, false, lower, lower, Operand::Register(upper), None);
            // The first quadword sets ZF, and the other one CF.
            zero = lower;
            tested = self.temporary()?;
            let mut quadword = [0; 32];
            quadword[..8].fill(0xFF);
            let selection = Operand::Constant(quadword);
            self.op(VMOVDQU_LOAD, false, tested, 0, selection, None);
        }
        self.op(VPTEST, false, tested, 0, Operand::Register(zero), None);
        // Some hosts do not clear the other status flags.
        self.lowerer.emit_ptest_defined_flag_canonicalization();
        Ok(())
    }

    /// One half of the second operand of a test. Only the signs count for
    /// elements of `signs` bytes.
    fn operand_to_test(&mut self, half: Operand, signs: Option<u32>) -> Result<u8, LowerError> {
        let value = self.temporary()?;
        self.op(VMOVDQU_LOAD, false, value, 0, half, None);
        if let Some(element) = signs {
            self.op(VPAND, false, value, value, sign_bits(element), None);
        }
        Ok(value)
    }

    /// Register whose first quadword is zero if `first & second` is, and whose
    /// second quadword is zero if `!first & second` is. `second` changes.
    fn combine_for_test(&mut self, first: Operand, second: u8) -> Result<u8, LowerError> {
        let both = self.temporary()?;
        let inverted = self.temporary()?;
        let operand = Operand::Register(second);
        self.op(VMOVDQU_LOAD, false, both, 0, first, None);
        self.op(VPANDN, false, inverted, both, operand, None);
        self.op(VPAND, false, both, both, operand, None);
        // OR the quadwords of each result.
        let results = Operand::Register(inverted);
        self.op(VPUNPCKLQDQ, false, second, both, results, None);
        self.op(VPUNPCKHQDQ, false, both, both, results, None);
        self.op(VPOR, false, both, both, operand, None);
        Ok(both)
    }

    /// Clear bits 511:128 of the registers of the mode, and with `all` also the
    /// bits below.
    fn clear_registers(&mut self, all: bool) {
        let mode64 = !self.lowerer.x86_mode32 && !self.lowerer.x86_mode16;
        let count = if mode64 { 16 } else { 8 };
        let zero = if all {
            // No register may keep its guest value for later.
            for register in 0..count {
                self.get(register, ZERO);
            }
            0
        } else {
            let register = self.spare(0);
            self.get(register, ZERO);
            register
        };
        for register in 0..count {
            for offset in [16, HALF, HALF + 16] {
                self.put(Operand::State(slot(register) + offset), zero);
            }
        }
    }

    /// Execute the legacy form, which has the same operands. The explicit
    /// lengths are in RAX and RDX.
    fn compare_strings(&mut self) -> Result<(), LowerError> {
        let returns_mask = self.insn.opcode & 1 == 0;
        if returns_mask {
            self.reserve(0);
        }
        let source = self.scalar_source();
        let second = self.temporary()?;
        self.op(VMOVDQU_LOAD, false, second, 0, source, None);
        let insn = Vex {
            w: self.insn.w && self.insn.opcode <= 0x61,
            ..vex(3, 1, self.insn.opcode)
        };
        // mov rax, [rsp]
        self.lowerer.code.emit_bytes(&[0x48, 0x8B, 0x04, 0x24]);
        let (first, immediate) = (self.insn.reg, self.insn.immediate);
        self.sse_op(insn, first, Operand::Register(second), Some(immediate));
        self.lowerer.emit_load_state_ptr_rax();
        if returns_mask {
            self.op(VMOVDQU_LOAD, false, 0, 0, Operand::Register(0), None);
            self.clear_above(0)?;
        }
        Ok(())
    }
}

impl X86_64Lowerer {
    /// Load or store the elements whose signs in the first source are set. Each
    /// is an access of its own, and the others are none.
    ///
    /// A load commits its result behind the last access. A store keeps the
    /// elements in front of one that faults.
    pub(in super::super) fn emit_split_masked_move(
        &mut self,
        insn: Evex,
        MaskedMove { is_load, element }: MaskedMove,
        guest_pc: u64,
        address: &Address,
    ) -> Result<(), LowerError> {
        self.emit_masked_move_stack(-FRAME_SIZE);
        let value = Operand::Stack(SAVED_RAX + VALUE_OFFSET);
        self.with_split(insn, |split| {
            let mask = Operand::Stack(SAVED_RAX + MASK_OFFSET);
            split.op(VMOVDQU_STORE, split.long(), insn.source, 0, mask, None);
            let (register, long) = if is_load {
                let zero = split.temporary()?;
                split.op(VMOVDQU_LOAD, false, zero, 0, ZERO, None);
                (zero, true)
            } else {
                (insn.reg, split.long())
            };
            split.op(VMOVDQU_STORE, long, register, 0, value, None);
            Ok(())
        })?;
        let bytes = element.bytes();
        for lane in 0..(insn.vector_bytes() / bytes) as usize {
            self.emit_vex_masked_lane_helper(
                guest_pc,
                address,
                lane,
                bytes as i32,
                element,
                is_load,
            )?;
        }
        if is_load {
            self.with_split(insn, |split| {
                split.op(VMOVDQU_LOAD, split.long(), insn.reg, 0, value, None);
                split.clear_above(insn.reg)
            })?;
        }
        self.emit_masked_move_stack(FRAME_SIZE);
        Ok(())
    }

    fn emit_masked_move_stack(&mut self, distance: i32) {
        X86Emitter::new(&mut self.code).emit_lea(PhysReg::Rsp, PhysReg::Rsp, distance);
    }

    fn with_split(
        &mut self,
        insn: Evex,
        body: impl FnOnce(&mut Split<'_>) -> Result<(), LowerError>,
    ) -> Result<(), LowerError> {
        let mut split = Split::new(self, insn);
        split.open();
        body(&mut split)?;
        split.check_replacements()?;
        split.close();
        Ok(())
    }
}
