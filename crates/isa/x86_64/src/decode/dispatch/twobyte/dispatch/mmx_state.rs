//! Transition from x87 to MMX state behind two-byte opcodes.

use rax_contracts::VcpuExit;
use rax_core::error::Result;

use crate::cpu::{InsnContext, X86_64Vcpu};

/// Two-byte opcodes that can name an MMX register.
fn may_enter_mmx(opcode: u8) -> bool {
    matches!(
        opcode,
        0x0F | 0x2A
            | 0x2C
            | 0x2D
            | 0x38
            | 0x3A
            | 0x60..=0x76
            | 0x7E
            | 0x7F
            | 0xC4
            | 0xC5
            | 0xD1..=0xFE
    )
}

/// Whether the instruction with the two-byte opcode at `offset` names an MMX
/// register. EMMS and FEMMS do not.
fn enters_mmx(ctx: &InsnContext, offset: usize) -> bool {
    let opcode = ctx.bytes[offset];
    let next = ctx.bytes.get(offset + 1).copied().unwrap_or(0);
    match (ctx.rep_prefix, ctx.operand_size_override) {
        (None, false) => match opcode {
            0x38 => matches!(next, 0x00..=0x0B | 0x1C..=0x1E),
            0x3A => next == 0x0F,
            _ => !matches!(opcode, 0x6C | 0x6D | 0xD6 | 0xE6 | 0xF0),
        },
        // CVTPI2PD from memory leaves the x87 state alone.
        (None, true) => match opcode {
            0x2A => next >= 0xC0,
            _ => matches!(opcode, 0x0F | 0x2C | 0x2D),
        },
        (Some(_), _) => matches!(opcode, 0x0F | 0xD6),
    }
}

impl X86_64Vcpu {
    /// Execute an instruction behind the 0F escape. A completed MMX
    /// instruction marks all x87 registers as valid (Intel SDM Vol. 1, 9.5.1).
    #[inline(always)]
    pub(crate) fn execute_0f(&mut self, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
        let (start, offset) = (self.regs.rip, ctx.cursor);
        let exit = self.execute_0f_opcode(ctx)?;
        if may_enter_mmx(ctx.bytes[offset])
            && self.regs.rip == start.wrapping_add(ctx.cursor as u64)
            && enters_mmx(ctx, offset)
        {
            self.fpu.tag_word = 0;
        }
        Ok(exit)
    }
}
