//! Vector instructions with a memory operand behind the inline TLB probe.
//!
//! A hit leaves the host address in RSI, and the guest instruction runs with
//! `[RSI]` as its operand. The vector registers of the guest are in the host
//! registers with the same number, so nothing is copied. A miss transfers the
//! operand between guest memory and `GuestRegs.vector_scratch` through the
//! shared helper call, and the instruction uses that slot.

use super::super::{X86_64Lowerer, X86Emitter};
use super::access_helper::AccessHelper;
use super::fast_tlb::host_supports_lahf_lm;
use super::shared::SharedCode;
use crate::regalloc::PhysReg;
use crate::{
    LowerError, X86_GUEST_VECTOR_SCRATCH_OFFSET, X86_JIT_VECTOR_SCRATCH_INDEX, X86_STATE_PTR_AT_RBP,
};
use rax_smir::abi::x86_64::X86_JIT_VECTOR_LOAD_CLEAR;
use rax_smir::ir::X86InstructionBytes;
use rax_smir::ir::types::{Address, OpWidth, VecWidth};

/// What an instruction changes apart from vector registers and memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) enum OperandResult {
    Vector,
    /// All status flags.
    Flags,
    /// ZF and CF. The other status flags are clear.
    TestFlags,
    /// The guest general-purpose register in the register field.
    Register(u8),
}

/// One instruction that reads or writes `size` bytes of guest memory.
#[derive(Clone, Copy)]
pub(in super::super) struct OperandInstruction {
    pub(in super::super) guest_pc: u64,
    pub(in super::super) is_load: bool,
    pub(in super::super) size: u32,
    /// Alignment that the address needs: 1, or 16 or 32 and at least `size`.
    /// Any other address leaves the region without the access.
    pub(in super::super) alignment: u8,
    /// A legacy or VEX encoding with any memory operand in the form of 32-bit
    /// and 64-bit addresses.
    pub(in super::super) instruction: X86InstructionBytes,
    /// Run the instruction in the leaf of `emit_narrow_vector_leaf`.
    pub(in super::super) narrow_leaf: bool,
    pub(in super::super) result: OperandResult,
}

/// Code of a miss, emitted behind the hot code of the function.
pub(in super::super) struct DeferredOperandSlowPath {
    /// `rel32` field of the jump to this code.
    miss: usize,
    /// The hot instruction of a load, or the release of the frame behind a
    /// store.
    resume: usize,
    /// Completed instructions in front of the access that no code has counted.
    retired: i32,
    operand: OperandInstruction,
    /// The instruction with the operand `[RSI]`.
    rewritten: X86InstructionBytes,
}

#[cfg(test)]
thread_local! {
    static BORROWED_OPERANDS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Load memory operands into borrowed registers, as regions with ZMM state do,
/// until the value drops. This affects the calling thread.
#[cfg(test)]
pub(crate) struct BorrowedOperands(());

#[cfg(test)]
impl BorrowedOperands {
    pub(crate) fn new() -> Self {
        BORROWED_OPERANDS.set(true);
        Self(())
    }
}

#[cfg(test)]
impl Drop for BorrowedOperands {
    fn drop(&mut self) {
        BORROWED_OPERANDS.set(false);
    }
}

/// Replace the memory operand of a legacy or VEX instruction by `[RSI]`. The
/// register field is replaced by RAX with `to_rax`.
fn with_rsi_operand(
    instruction: &X86InstructionBytes,
    to_rax: bool,
) -> Option<X86InstructionBytes> {
    const REX_R: u8 = 0x04;
    const REX_XB: u8 = 0x03;
    const VEX_R: u8 = 0x80;
    const VEX_XB: u8 = 0x60;

    let source = instruction.as_slice();
    let mut rewritten = Vec::with_capacity(source.len());
    let mut position = 0;
    // The probe has applied a segment base and the address size.
    while let Some(&prefix) = source.get(position) {
        match prefix {
            0x26 | 0x2E | 0x36 | 0x3E | 0x64 | 0x65 | 0x67 => {}
            0x66 | 0xF2 | 0xF3 => rewritten.push(prefix),
            _ => break,
        }
        position += 1;
    }
    match *source.get(position)? {
        0xC5 => {
            let fields = *source.get(position + 1)?;
            rewritten.extend([0xC5, if to_rax { fields | VEX_R } else { fields }]);
            position += 2;
        }
        0xC4 => {
            // R, X and B are inverted.
            let map = *source.get(position + 1)? | VEX_XB;
            rewritten.extend([0xC4, if to_rax { map | VEX_R } else { map }]);
            rewritten.push(*source.get(position + 2)?);
            position += 3;
        }
        first => {
            if (0x40..=0x4F).contains(&first) {
                let cleared = if to_rax { REX_XB | REX_R } else { REX_XB };
                rewritten.push(first & !cleared);
                position += 1;
            }
            if *source.get(position)? != 0x0F {
                return None;
            }
            rewritten.push(0x0F);
            position += 1;
            if let escape @ (0x38 | 0x3A) = *source.get(position)? {
                rewritten.push(escape);
                position += 1;
            }
        }
    }
    rewritten.push(*source.get(position)?); // opcode
    let operand = source.get(position + 1..)?;
    let immediate = operand.get(memory_operand_len(operand)?..)?;
    let register = if to_rax { 0 } else { operand[0] & 0x38 };
    rewritten.push(register | 0x06); // mod=00 rm=110
    rewritten.extend_from_slice(immediate);
    X86InstructionBytes::new(&rewritten)
}

/// Length of the ModR/M byte at the start of `bytes` with its SIB byte and
/// displacement. `None` stands for a register operand.
fn memory_operand_len(bytes: &[u8]) -> Option<usize> {
    let modrm = *bytes.first()?;
    let (mode, rm) = (modrm >> 6, modrm & 7);
    let (sib, base) = if rm == 4 {
        (1, bytes.get(1)? & 7)
    } else {
        (0, rm)
    };
    let displacement = match (mode, base) {
        (0, 5) | (2, _) => 4,
        (0, _) => 0,
        (1, _) => 1,
        _ => return None,
    };
    Some(1 + sib + displacement)
}

impl X86_64Lowerer {
    /// Emit the probe for `addr` and the instruction with the host address as
    /// its operand. Returns false without any code if the access has no inline
    /// form.
    pub(in super::super) fn try_emit_operand_instruction(
        &mut self,
        operand: &OperandInstruction,
        addr: &Address,
    ) -> Result<bool, LowerError> {
        if self.shared_code.is_none() || self.resident_vector_bytes(true).is_none() {
            return Ok(false);
        }
        #[cfg(test)]
        if BORROWED_OPERANDS.get() {
            return Ok(false);
        }
        // The frame of the probe holds RAX, RSI and RDI, and the state holds RSP,
        // RBP and R16 to R31. The instruction can write any other register
        // directly.
        let to_rax = matches!(operand.result, OperandResult::Register(0 | 4..=7 | 16..=31));
        let Some(rewritten) = with_rsi_operand(&operand.instruction, to_rax) else {
            return Ok(false);
        };
        let Some(fast_addr) = self.classify_fast_tlb_addr(addr) else {
            return Ok(false);
        };

        let use_lahf = host_supports_lahf_lm();
        let miss = self.emit_fast_tlb_probe(
            fast_addr,
            operand.is_load,
            operand.size as i32,
            operand.alignment.into(),
            0,
            use_lahf,
        );
        let instruction = self.code.position();
        self.emit_rewritten_operand(operand, &rewritten)?;
        let release = self.code.position();
        self.emit_operand_result(operand.result, use_lahf);

        self.deferred_operand_slow_paths
            .push(DeferredOperandSlowPath {
                miss,
                resume: if operand.is_load {
                    instruction
                } else {
                    release
                },
                retired: self.unpublished_retirement,
                operand: *operand,
                rewritten,
            });
        Ok(true)
    }

    fn emit_rewritten_operand(
        &mut self,
        operand: &OperandInstruction,
        rewritten: &X86InstructionBytes,
    ) -> Result<(), LowerError> {
        let width = if operand.narrow_leaf {
            VecWidth::V128
        } else {
            VecWidth::V256
        };
        self.emit_narrow_vector_leaf(width, |lowerer| {
            lowerer.code.emit_bytes(rewritten.as_slice());
            Ok(())
        })
    }

    /// Release the frame of the probe and keep the result of the instruction.
    fn emit_operand_result(&mut self, result: OperandResult, use_lahf: bool) {
        const SAVED_FLAGS: i32 = 0;
        const SAVED_RDI: i32 = 8;
        const SAVED_RSI: i32 = 16;
        const SAVED_RAX: i32 = 24;

        let (rax, rsp) = (PhysReg::Rax, PhysReg::Rsp);
        match result {
            OperandResult::Vector => {}
            OperandResult::TestFlags if use_lahf => {
                // Bits 15:8 are SF:ZF:0:AF:0:PF:1:CF, and bit 0 is OF.
                self.code.emit_u8(0x9F); // lahf
                self.code.emit_u8(0x25); // and eax, imm32
                self.code.emit_u32(0x4300);
                X86Emitter::new(&mut self.code).emit_mov_mr(rsp, SAVED_FLAGS, rax, OpWidth::W64);
            }
            OperandResult::Flags | OperandResult::TestFlags => {
                if result == OperandResult::TestFlags {
                    self.emit_ptest_defined_flag_canonicalization();
                }
                // The new flags stay in RFLAGS.
                X86Emitter::new(&mut self.code).emit_lea(rsp, rsp, SAVED_RDI);
                self.code.emit_u8(0x5F); // pop rdi
                self.code.emit_u8(0x5E); // pop rsi
                self.code.emit_u8(0x58); // pop rax
                return;
            }
            OperandResult::Register(destination) => {
                let mut emitter = X86Emitter::new(&mut self.code);
                match destination {
                    0 => emitter.emit_mov_mr(rsp, SAVED_RAX, rax, OpWidth::W64),
                    6 => emitter.emit_mov_mr(rsp, SAVED_RSI, rax, OpWidth::W64),
                    7 => emitter.emit_mov_mr(rsp, SAVED_RDI, rax, OpWidth::W64),
                    4 | 5 | 16..=31 => {
                        let (rdi, rbp) = (PhysReg::Rdi, PhysReg::Rbp);
                        emitter.emit_mov_rm(rdi, rbp, X86_STATE_PTR_AT_RBP, OpWidth::W64);
                        emitter.emit_mov_mr(rdi, i32::from(destination) * 8, rax, OpWidth::W64);
                        if destination == 5 {
                            // The frame of the region also holds the guest RBP.
                            emitter.emit_mov_mr(rbp, 0, rax, OpWidth::W64);
                        }
                    }
                    // The instruction has written the register.
                    _ => {}
                }
            }
        }
        self.emit_fast_tlb_release(use_lahf);
    }

    /// Emit the misses of all operands at the tail of the function.
    pub(in super::super) fn emit_deferred_operand_slow_paths(&mut self) -> Result<(), LowerError> {
        for deferred in std::mem::take(&mut self.deferred_operand_slow_paths) {
            self.patch_rel32_to_current(deferred.miss)?;
            self.unpublished_retirement = deferred.retired;
            self.emit_operand_slow_path(&deferred)?;
        }
        self.unpublished_retirement = 0;
        Ok(())
    }

    /// RSI holds the linear address, and the frame of the probe is on the
    /// stack.
    fn emit_operand_slow_path(
        &mut self,
        deferred: &DeferredOperandSlowPath,
    ) -> Result<(), LowerError> {
        let (rax, rsi) = (PhysReg::Rax, PhysReg::Rsi);
        let operand = &deferred.operand;
        let misaligned = if operand.alignment > 1 {
            self.code.emit_bytes(&[0xF7, 0xC6]); // test esi, imm32
            self.code.emit_u32(u32::from(operand.alignment - 1));
            Some(self.emit_short_jump(0x75)) // jnz
        } else {
            None
        };

        if !operand.is_load {
            // The instruction writes the slot, which holds no guest state.
            X86Emitter::new(&mut self.code).emit_mov_rr(rax, rsi, OpWidth::W64);
            self.emit_point_rsi_to_vector_scratch();
            self.emit_rewritten_operand(operand, &deferred.rewritten)?;
            X86Emitter::new(&mut self.code).emit_mov_rr(rsi, rax, OpWidth::W64);
        }
        // A load clears the rest of the slot, like every load into it.
        let flags = u32::from(operand.is_load) * X86_JIT_VECTOR_LOAD_CLEAR;
        self.code.emit_u8(0xB8); // mov eax, index | size << 8 | flags << 16
        self.code
            .emit_u32(X86_JIT_VECTOR_SCRATCH_INDEX | operand.size << 8 | flags << 16);
        self.emit_shared_call(SharedCode::Access(AccessHelper::Vector {
            is_load: operand.is_load,
            vectors: true,
        }));
        let refused = self.emit_short_jump(0x74); // jz
        if operand.is_load {
            self.emit_point_rsi_to_vector_scratch();
        }
        self.emit_jump_back(&[0xE9], deferred.resume)?; // jmp

        self.patch_short_jump(refused);
        if let Some(jump) = misaligned {
            self.patch_short_jump(jump);
        }
        self.emit_access_fault(operand.guest_pc, 0);
        Ok(())
    }

    /// Set RSI to the address of `GuestRegs.vector_scratch`. RDI is free.
    fn emit_point_rsi_to_vector_scratch(&mut self) {
        self.emit_load_state_ptr_rdi();
        X86Emitter::new(&mut self.code).emit_lea(
            PhysReg::Rsi,
            PhysReg::Rdi,
            X86_GUEST_VECTOR_SCRATCH_OFFSET,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[track_caller]
    fn check(source: &[u8], to_rax: bool, expected: Option<&[u8]>) {
        let source = X86InstructionBytes::new(source).unwrap();
        let rewritten = with_rsi_operand(&source, to_rax);
        assert_eq!(
            rewritten.as_ref().map(X86InstructionBytes::as_slice),
            expected,
            "{:02X?}",
            source.as_slice()
        );
    }

    #[test]
    fn the_operand_becomes_rsi_and_everything_else_stays() {
        // ADDSD XMM1, [RSP]
        let addsd = [0xF2, 0x0F, 0x58, 0x0C, 0x24];
        check(&addsd, false, Some(&[0xF2, 0x0F, 0x58, 0x0E]));
        // PALIGNR XMM9, FS:[R12+R13*4+0x12345678], 7
        let palignr = [
            0x64, 0x66, 0x47, 0x0F, 0x3A, 0x0F, 0x8C, 0xAC, 0x78, 0x56, 0x34, 0x12, 7,
        ];
        let expected = [0x66, 0x44, 0x0F, 0x3A, 0x0F, 0x0E, 7];
        check(&palignr, false, Some(&expected));
        // CVTSD2SI R9, [RSP+8]
        let convert = [0xF2, 0x4C, 0x0F, 0x2D, 0x4C, 0x24, 0x08];
        check(&convert, true, Some(&[0xF2, 0x48, 0x0F, 0x2D, 0x06]));
        // VADDPS YMM9, YMM2, [RIP+0x10]
        let vaddps = [0xC5, 0x6C, 0x58, 0x0D, 0x10, 0, 0, 0];
        check(&vaddps, false, Some(&[0xC5, 0x6C, 0x58, 0x0E]));
        // VPSHUFB XMM1, XMM2, [R8+R9]
        let vpshufb = [0xC4, 0x82, 0x69, 0x00, 0x0C, 0x08];
        check(&vpshufb, false, Some(&[0xC4, 0xE2, 0x69, 0x00, 0x0E]));
        // VSHUFPS XMM1, XMM2, [R9*4+0x10], 0xE4
        let vshufps = [0xC4, 0xA1, 0x68, 0xC6, 0x0C, 0x8D, 0x10, 0, 0, 0, 0xE4];
        let expected = [0xC4, 0xE1, 0x68, 0xC6, 0x0E, 0xE4];
        check(&vshufps, false, Some(&expected));
        // VCVTTSS2SI R9D, [RSI]
        let convert = [0xC5, 0x7A, 0x2C, 0x0E];
        check(&convert, true, Some(&[0xC5, 0xFA, 0x2C, 0x06]));
    }

    #[test]
    fn a_register_operand_or_a_truncated_instruction_has_no_rewritten_form() {
        check(&[0x0F, 0x58, 0xC1], false, None);
        check(&[0x01, 0x0E], false, None);
        check(&[0xC5, 0xF8, 0x58], false, None);
        check(&[0x0F, 0x58, 0x44, 0x24], false, None);
        check(&[0x0F, 0x58, 0x05, 0, 0], false, None);
    }
}
