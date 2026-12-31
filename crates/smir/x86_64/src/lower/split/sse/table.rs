//! Tables in the memory of the process.

use super::super::emit::{Operand, Split, Vex, vex, vex_w1};

const RCX: u8 = 1;
const RDX: u8 = 2;

const MOVQ_STORE: Vex = vex_w1(1, 1, 0x7E);
const PEXTRQ: Vex = vex_w1(3, 1, 0x16);
const MOVQ_LOAD: Vex = vex(1, 2, 0x7E);
const MOVHPS: Vex = vex(1, 0, 0x16);

impl Split<'_> {
    /// Load the quadword at `table + 8 * index + offset` for every quadword of
    /// `indices`.
    pub(in super::super) fn load_from_table(
        &mut self,
        table: u64,
        long: bool,
        target: u8,
        indices: u8,
        offset: u8,
    ) {
        self.lowerer.code.emit_bytes(&[0x51, 0x52]); // push rcx; push rdx
        self.lowerer.emit_movabs(RDX, table);
        self.write_halves(long, target, |split, upper| {
            let half = split.register_part(indices, upper);
            let index = split.host(half, 1);
            let result = split.spare(0);
            let general = Operand::Register(RCX);
            split.sse_op(MOVQ_STORE, index, general, None);
            split.load_table_quadword(MOVQ_LOAD, result, offset);
            split.sse_op(PEXTRQ, index, general, Some(1));
            split.load_table_quadword(MOVHPS, result, offset);
            result
        });
        self.lowerer.code.emit_bytes(&[0x5A, 0x59]); // pop rdx; pop rcx
    }

    /// Execute the load `insn` from `[rdx + 8 * rcx + offset]`.
    fn load_table_quadword(&mut self, insn: Vex, target: u8, offset: u8) {
        let code = &mut self.lowerer.code;
        if insn.pp == 2 {
            code.emit_u8(0xF3);
        }
        if target >= 8 {
            code.emit_u8(0x44); // rex.r
        }
        code.emit_bytes(&[0x0F, insn.opcode]);
        code.emit_u8(0x44 | (target & 7) << 3); // [sib + disp8]
        code.emit_bytes(&[0xCA, offset]); // rdx + 8 * rcx
    }
}
