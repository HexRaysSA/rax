//! Region code for x86-64 hosts, entered with the System V convention. RDI
//! holds the frame. RAX and RCX are scratch in single operations. The budget
//! and the translation table are addressed through the frame.
use super::super::*;
use super::float::FloatCode;
use super::machine::{Label, Labels, Machine, Operand, Phys, Place, Recent, Test, replay};
use super::values::{Id, Micro};
use super::{
    BUDGET, LINES, LINK_CHARGE, LINK_CODE, LINK_ENTRIES, LINK_LOADER, LINK_PC, LINK_STRIDE, LINKS,
    PAGE, Probe, REQUEST, TABLE, TABLE_ENTRIES, TABLE_HOST,
};
use crate::lower::regalloc::PhysReg::{self, *};
use crate::lower::x86_64::{X86Cond, X86Emitter};
use OpWidth::{W8, W16, W32, W64};

const REGISTERS: [PhysReg; 16] = [
    Rax, Rcx, Rdx, Rbx, Rsp, Rbp, Rsi, Rdi, R8, R9, R10, R11, R12, R13, R14, R15,
];
const SAVED: [PhysReg; 6] = [Rbx, Rbp, R12, R13, R14, R15];
pub(super) fn reg(number: Phys) -> PhysReg {
    REGISTERS[usize::from(number)]
}

fn at(cell: usize) -> i32 {
    (cell * 8) as i32
}

/// A 64-bit operation sign-extends its 32-bit immediate.
fn immediate(width: OpWidth, value: u64) -> Option<i64> {
    if width == W32 {
        return Some(i64::from(value as u32 as i32));
    }
    let value = value as i64;
    (i32::try_from(value).is_ok()).then_some(value)
}

/// Hexagon threads see the accesses of each other in one sequential order
/// (V69 HVX PRM §3.7). The host only lets a load overtake an earlier store.
/// With `ordered`, every store therefore completes before the next access,
/// either as a locked exchange or with a fence behind it.
pub(super) struct Emitter<'a> {
    pub(super) x: X86Emitter<'a>,
    pub(super) labels: Labels,
    ordered: bool,
}

impl<'a> Emitter<'a> {
    pub(super) fn new(code: &'a mut CodeBuffer, ordered: bool) -> Self {
        Self {
            x: X86Emitter { code },
            labels: Labels::default(),
            ordered,
        }
    }

    /// Complete the stores before any access that follows.
    fn end_stores(&mut self) {
        if self.ordered {
            self.x.emit_mfence();
        }
    }

    fn load_scalar(&mut self, dst: Phys, host: PhysReg, bytes: u32) {
        let width = Self::scalar_width(bytes);
        if bytes < 4 {
            let disp = crate::ir::types::DispSize::Auto;
            self.x
                .emit_movzx_rm_disp(reg(dst), host, 0, disp, width, W32);
        } else {
            self.x.emit_mov_rm(reg(dst), host, 0, width);
        }
    }

    pub(super) fn jcc(&mut self, condition: X86Cond, label: Label) {
        self.x.emit_jcc_rel32(condition, 0);
        self.labels.branch(self.x.code.position() - 4, label);
    }

    fn compare_operands(&mut self, width: OpWidth, a: PhysReg, b: Operand) {
        match b {
            Operand::Register(b) => self.x.emit_cmp_rr(a, reg(b), width),
            Operand::Constant(value) => match immediate(width, value) {
                Some(0) => self.x.emit_test_rr(a, a, width),
                Some(value) => self.x.emit_cmp_ri(a, value, width),
                None => {
                    self.x.emit_mov_ri(Rcx, value as i64, W64);
                    self.x.emit_cmp_rr(a, Rcx, width);
                }
            },
            Operand::Shifted(..) => unreachable!("SHIFTED_OPERANDS is false"),
        }
    }

    /// Subtract the page address of a stream from RCX, or compare them.
    fn subtract_page(&mut self, page: Place, compare: bool) {
        match page {
            Place::Register(page) if compare => self.x.emit_cmp_rr(Rcx, reg(page), W64),
            Place::Register(page) => self.x.emit_sub_rr(Rcx, reg(page), W64),
            Place::Cell(cell) => {
                // CMP or SUB RCX, [RDI + cell]
                let opcode = if compare { 0x3b } else { 0x2b };
                self.x.code.emit_bytes(&[0x48, opcode]);
                self.x.emit_modrm_mem(Rcx, Rdi, at(cell));
            }
        }
    }

    /// Find the page of an address in the table. `dst` gets the difference
    /// between host and guest addresses, and RCX the page address.
    fn probe(&mut self, dst: PhysReg, address: PhysReg, probe: Probe, miss: Label) {
        if !probe.aligned {
            self.x.emit_mov_rr(Rcx, address, W32);
            self.x.emit_and_ri(Rcx, 0xfff, W32);
            self.x.emit_cmp_ri(Rcx, i64::from(PAGE - probe.bytes), W32);
            self.jcc(X86Cond::A, miss);
        }
        // Index times 32: address bits 12 and up, moved to bit 5.
        self.x.emit_mov_rr(Rax, address, W32);
        self.x.emit_shr_ri(Rax, 7, W32);
        self.x
            .emit_and_ri(Rax, ((TABLE_ENTRIES as i64) - 1) << 5, W32);
        // A misaligned scalar keeps low bits that no page address has.
        let kept = 0xffff_f000 | probe.low_bits();
        self.x.emit_mov_rr(Rcx, address, W32);
        self.x.emit_and_ri(Rcx, i64::from(kept as i32), W32);
        let tag = probe.access.tag();
        self.x
            .emit_mov_rm_sib(dst, Some(Rdi), Rax, 1, at(TABLE + tag), W64);
        self.x.emit_cmp_rr(dst, Rcx, W64);
        self.jcc(X86Cond::Ne, miss);
        self.x
            .emit_mov_rm_sib(dst, Some(Rdi), Rax, 1, at(TABLE + TABLE_HOST), W64);
    }

    fn line(&mut self, load: bool, host: PhysReg, cell: usize) {
        for part in 0..8u8 {
            let (from, from_at, to, to_at) = if load {
                (host, 0, Rdi, at(cell))
            } else {
                (Rdi, at(cell), host, 0)
            };
            let offset = 16 * i32::from(part);
            self.unaligned(0x10, part, from, from_at + offset);
            self.unaligned(0x11, part, to, to_at + offset);
        }
    }

    /// MOVUPS between an XMM register and `[base + displacement]`.
    fn unaligned(&mut self, opcode: u8, xmm: u8, base: PhysReg, displacement: i32) {
        debug_assert!(xmm < 8);
        if base.encoding() >= 8 {
            self.x.code.emit_u8(0x41);
        }
        self.x.code.emit_bytes(&[0x0f, opcode]);
        self.x
            .emit_modrm_mem(REGISTERS[usize::from(xmm)], base, displacement);
    }

    fn scalar_width(bytes: u32) -> OpWidth {
        match bytes {
            1 => W8,
            2 => W16,
            4 => W32,
            _ => W64,
        }
    }
}

fn inverted(condition: X86Cond) -> X86Cond {
    use X86Cond::*;
    match condition {
        O => No,
        No => O,
        B => Ae,
        Ae => B,
        E => Ne,
        Ne => E,
        Be => A,
        A => Be,
        S => Ns,
        Ns => S,
        P => Np,
        Np => P,
        L => Ge,
        Ge => L,
        Le => G,
        G => Le,
    }
}

impl Machine for Emitter<'_> {
    const TEMPORARIES: &'static [Phys] = &[2, 8, 6, 9, 10, 11];
    const PINNED: &'static [Phys] = &[3, 5, 12, 13, 14, 15];
    const LOOP_REGISTERS: &'static [Phys] = &[2, 8];
    const ZERO: Option<Phys> = None;
    const SCRATCH: Phys = 0;
    const SHIFTED_OPERANDS: bool = false;
    const KEEPS_FLAGS: bool = false;

    fn position(&self) -> usize {
        self.x.code.position()
    }

    fn label(&mut self) -> Label {
        self.labels.create()
    }

    fn bind(&mut self, label: Label) {
        self.labels.bind(label, self.x.code.position());
    }

    fn finish(&mut self) -> Option<()> {
        for fixup in std::mem::take(&mut self.labels.fixups) {
            let target = self.labels.position(fixup.label)?;
            let distance = target as i64 - (fixup.at as i64 + 4);
            self.x
                .code
                .patch_i32(fixup.at, i32::try_from(distance).ok()?);
        }
        Some(())
    }

    fn prologue(&mut self, pinned: &[(Phys, usize)], lines: u64) -> usize {
        for register in SAVED {
            self.x.emit_push(register);
        }
        self.x.emit_mov_mr(Rdi, at(BUDGET), Rdx, W64);
        let loader = self.x.code.position();
        if lines != 0 {
            self.x.emit_mov_ri(Rax, lines as i64, W64);
            self.x.emit_mov_rm(Rcx, Rdi, at(LINES), W64);
            self.x.emit_or_rr(Rcx, Rax, W64);
            self.x.emit_mov_mr(Rdi, at(LINES), Rcx, W64);
        }
        for &(register, cell) in pinned {
            self.load_cell(register, cell);
        }
        self.x.emit_jmp_reg(Rsi);
        loader
    }

    fn leave(&mut self, number: u32, pc: Option<u32>, link: Label) {
        self.x.emit_mov_ri(Rax, number.into(), W32);
        match pc {
            Some(pc) => self.x.emit_mov_ri(Rcx, pc.into(), W32),
            None => self.x.emit_mov_rm(Rcx, Rdi, at(NEXT_PC), W64),
        }
        self.jump(link);
    }

    fn ends(&mut self, changed: &[(Phys, usize)], identity: u16, link: Label, epilogue: Label) {
        let out = self.label();
        self.bind(link);
        for &(register, cell) in changed {
            self.store_cell(cell, register);
        }
        // The packet is complete, so its temporaries are free. RCX holds the
        // guest address and RAX the exit number.
        const { assert!(LINK_STRIDE == 4) };
        self.x.emit_mov_rr(Rdx, Rcx, W32);
        self.x.emit_shl_ri(Rdx, 3, W32);
        self.x.emit_and_ri(Rdx, (LINK_ENTRIES as i64 - 1) << 5, W32);
        self.x.emit_add_rr(Rdx, Rdi, W64);
        self.x.emit_mov_rm(R8, Rdx, at(LINKS + LINK_PC), W64);
        self.x.emit_cmp_rr(R8, Rcx, W64);
        self.jcc(X86Cond::Ne, out);
        self.x.emit_mov_rm(R9, Rdi, at(BUDGET), W64);
        self.x.emit_mov_rm(R8, Rdx, at(LINKS + LINK_CHARGE), W64);
        self.x.emit_sub_rr(R9, R8, W64);
        self.jcc(X86Cond::S, out);
        self.x.emit_mov_mr(Rdi, at(BUDGET), R9, W64);
        self.x.emit_mov_rm(Rsi, Rdx, at(LINKS + LINK_CODE), W64);
        self.x.emit_mov_rm(Rdx, Rdx, at(LINKS + LINK_LOADER), W64);
        self.x.emit_jmp_reg(Rdx);

        self.bind(epilogue);
        for &(register, cell) in changed {
            self.store_cell(cell, register);
        }
        self.bind(out);
        if identity != 0 {
            self.x.emit_mov_ri(Rcx, i64::from(identity) << 32, W64);
            self.x.emit_or_rr(Rax, Rcx, W64);
        }
        for register in SAVED.into_iter().rev() {
            self.x.emit_pop(register);
        }
        self.x.emit_ret();
    }

    fn exit(&mut self, number: u32, epilogue: Label) {
        self.x.emit_mov_ri(Rax, number.into(), W32);
        self.jump(epilogue);
    }

    fn charge(&mut self, packets: u32, exhausted: Label) {
        // SUB qword [RDI + budget], packets
        self.x.code.emit_bytes(&[0x48, 0x81]);
        self.x.emit_modrm_mem(Rbp, Rdi, at(BUDGET));
        self.x.code.emit_u32(packets);
        self.jcc(X86Cond::S, exhausted);
    }

    fn budget(&mut self, dst: Phys, charged: u32) {
        self.load_cell(dst, BUDGET);
        self.x.emit_add_ri(reg(dst), charged.into(), W64);
    }

    fn constant(&mut self, dst: Phys, value: u64) {
        let width = if value <= u64::from(u32::MAX) {
            W32
        } else {
            W64
        };
        self.x.emit_mov_ri(reg(dst), value as i64, width);
    }

    fn copy(&mut self, dst: Phys, src: Phys) {
        if dst != src {
            self.x.emit_mov_rr(reg(dst), reg(src), W64);
        }
    }

    fn load_cell(&mut self, dst: Phys, cell: usize) {
        self.x.emit_mov_rm(reg(dst), Rdi, at(cell), W64);
    }

    fn store_cell(&mut self, cell: usize, src: Phys) {
        self.x.emit_mov_mr(Rdi, at(cell), reg(src), W64);
    }

    fn encodable(op: Binary, width: OpWidth, value: u64) -> bool {
        matches!(op, Shl | Shr | Sar | Rol | Ror) || immediate(width, value).is_some()
    }

    fn binary(&mut self, op: Binary, width: OpWidth, dst: Phys, a: Phys, b: Operand) {
        let (dst, a) = (reg(dst), reg(a));
        if let Operand::Constant(value) = b {
            if matches!(op, Mul) {
                let value = immediate(width, value).expect("checked immediate");
                self.x.emit_imul_rri(dst, a, value as i32, width);
                return;
            }
            if matches!(op, Add) && dst != a {
                // LEA, with a 32-bit result for a word operation.
                let value = immediate(width, value).expect("checked immediate");
                self.x.emit_lea(dst, a, value as i32);
                if width == W32 {
                    self.x.emit_mov_rr(dst, dst, W32);
                }
                return;
            }
            if dst != a {
                self.x.emit_mov_rr(dst, a, width);
            }
            let bits = if width == W64 { 63 } else { 31 };
            let count = value as u8 & bits;
            if matches!(op, Shl | Shr | Sar | Rol | Ror) && count == 0 {
                if width == W32 {
                    self.x.emit_mov_rr(dst, dst, W32);
                }
                return;
            }
            match op {
                Shl => self.x.emit_shl_ri(dst, count, width),
                Shr => self.x.emit_shr_ri(dst, count, width),
                Sar => self.x.emit_sar_ri(dst, count, width),
                Rol => self.x.emit_rol_ri(dst, count, width),
                Ror => self.x.emit_ror_ri(dst, count, width),
                _ => {
                    let value = immediate(width, value).expect("checked immediate");
                    let digit = match op {
                        Add => 0,
                        Or => 1,
                        And => 4,
                        Sub => 5,
                        _ => 6,
                    };
                    self.x.emit_alu_ri(digit, dst, value, width);
                }
            }
            return;
        }
        let Operand::Register(b) = b else {
            unreachable!("handled above");
        };
        let b = reg(b);
        if matches!(op, Shl | Shr | Sar | Rol | Ror) {
            self.x.emit_mov_rr(Rcx, b, W32);
            if dst != a {
                self.x.emit_mov_rr(dst, a, width);
            }
            match op {
                Shl => self.x.emit_shl_cl(dst, width),
                Shr => self.x.emit_shr_cl(dst, width),
                Sar => self.x.emit_sar_cl(dst, width),
                Rol => self.x.emit_rol_cl(dst, width),
                _ => self.x.emit_ror_cl(dst, width),
            }
            if width == W32 {
                // A zero count leaves the upper half unchanged.
                self.x.emit_mov_rr(dst, dst, W32);
            }
            return;
        }
        let (first, second) = if dst == b && dst != a {
            if matches!(op, Sub) {
                self.x.emit_mov_rr(Rcx, b, W64);
                self.x.emit_mov_rr(dst, a, W64);
                (dst, Rcx)
            } else {
                (dst, a)
            }
        } else {
            if dst != a {
                self.x.emit_mov_rr(dst, a, width);
            }
            (dst, b)
        };
        match op {
            Add => self.x.emit_add_rr(first, second, width),
            Sub => self.x.emit_sub_rr(first, second, width),
            And => self.x.emit_and_rr(first, second, width),
            Or => self.x.emit_or_rr(first, second, width),
            Xor => self.x.emit_xor_rr(first, second, width),
            _ => self.x.emit_imul_rr(first, second, width),
        }
    }

    fn set_flags(&mut self, test: Test) {
        match test {
            Test::NotZero(a) | Test::Zero(a) => self.x.emit_test_rr(reg(a), reg(a), W64),
            Test::Bit(a, bit) | Test::ClearBit(a, bit) => {
                if bit < 31 {
                    self.x.emit_test_ri(reg(a), 1 << bit, W32);
                } else {
                    self.x.emit_mov_rr(Rcx, reg(a), W64);
                    self.x.emit_shr_ri(Rcx, bit, W64);
                    self.x.emit_test_ri(Rcx, 1, W32);
                }
            }
            Test::Compare(_, width, a, b) => self.compare_operands(width, reg(a), b),
        }
    }

    fn truth(&mut self, dst: Phys, condition: Condition) {
        self.x.emit_setcc(X86Cond::from_condition(condition), Rax);
        self.x.emit_movzx(reg(dst), Rax, W8, W32);
    }

    fn select(&mut self, dst: Phys, condition: Condition, a: Phys, b: Phys) {
        let condition = X86Cond::from_condition(condition);
        let (dst, a, b) = (reg(dst), reg(a), reg(b));
        if dst == a {
            self.x.emit_cmovcc(inverted(condition), dst, b, W64);
        } else {
            if dst != b {
                self.x.emit_mov_rr(dst, b, W64);
            }
            self.x.emit_cmovcc(condition, dst, a, W64);
        }
    }

    fn count_zeros(&mut self, dst: Phys, leading: bool, width: OpWidth, src: Phys) {
        // BSF and BSR do not define the result for zero. See the packet
        // emitter for the correction through the zero flag.
        let bits = i64::from(width.bits());
        self.x
            .emit_mov_ri(Rcx, if leading { 2 * bits - 1 } else { bits }, W32);
        if leading {
            self.x.emit_bsr(Rax, reg(src), width);
        } else {
            self.x.emit_bsf(Rax, reg(src), width);
        }
        self.x.emit_cmovcc(X86Cond::E, Rax, Rcx, width);
        if leading {
            self.x.emit_xor_ri(Rax, bits - 1, width);
        }
        self.x.emit_mov_rr(reg(dst), Rax, W64);
    }

    fn byte_reverse(&mut self, dst: Phys, width: OpWidth, src: Phys) {
        if dst != src || width == W32 {
            self.x.emit_mov_rr(reg(dst), reg(src), width);
        }
        self.x.emit_bswap(reg(dst), width);
    }

    fn bit_reverse(&mut self, _dst: Phys, _width: OpWidth, _src: Phys) {
        unreachable!("the recorder expands bit reversal for this host");
    }

    fn field(&mut self, dst: Phys, src: Phys, lsb: u8, bits: u8, signed: bool) {
        let (dst, src) = (reg(dst), reg(src));
        let width = match bits {
            8 => Some(W8),
            16 => Some(W16),
            32 => Some(W32),
            _ => None,
        };
        if lsb == 0
            && let Some(width) = width
        {
            match (width, signed) {
                (W32, false) => self.x.emit_mov_rr(dst, src, W32),
                (_, false) => self.x.emit_movzx(dst, src, width, W32),
                (_, true) => self.x.emit_movsx(dst, src, width, W64),
            }
            return;
        }
        if dst != src {
            self.x.emit_mov_rr(dst, src, W64);
        }
        if !signed && lsb == 0 && bits < 32 {
            self.x.emit_and_ri(dst, (1i64 << bits) - 1, W32);
            return;
        }
        if !signed && lsb + bits <= 32 && bits < 32 {
            self.x.emit_shr_ri(dst, lsb, W32);
            if lsb + bits < 32 {
                self.x.emit_and_ri(dst, (1i64 << bits) - 1, W32);
            }
            return;
        }
        let left = 64 - lsb - bits;
        if left != 0 {
            self.x.emit_shl_ri(dst, left, W64);
        }
        let right = 64 - bits;
        if right != 0 {
            if signed {
                self.x.emit_sar_ri(dst, right, W64);
            } else {
                self.x.emit_shr_ri(dst, right, W64);
            }
        }
    }

    fn row(&mut self, dst: Phys, base: usize, mask: u64, index: Phys) {
        self.x.emit_mov_rr(Rax, reg(index), W32);
        self.x.emit_and_ri(Rax, mask as i64, W32);
        self.x
            .emit_mov_rm_sib(reg(dst), Some(Rdi), Rax, 8, at(base), W64);
    }

    fn store_row(&mut self, base: usize, mask: u64, index: Phys, src: Phys) {
        self.x.emit_mov_rr(Rax, reg(index), W32);
        self.x.emit_and_ri(Rax, mask as i64, W32);
        self.x
            .emit_mov_mr_sib(Some(Rdi), Rax, 8, at(base), reg(src), W64);
    }

    fn jump(&mut self, label: Label) {
        self.x.emit_jmp_rel32(0);
        self.labels.branch(self.x.code.position() - 4, label);
    }

    fn jump_if(&mut self, test: Test, sense: bool, label: Label) {
        self.set_flags(test);
        self.jump_flags(test.condition(), sense, label);
    }

    fn jump_flags(&mut self, condition: Condition, sense: bool, label: Label) {
        let condition = X86Cond::from_condition(condition);
        self.jcc(
            if sense {
                condition
            } else {
                inverted(condition)
            },
            label,
        );
    }

    fn replay(&mut self, body: &[Micro], count: usize) -> Option<()> {
        replay(&mut self.x, body, count)
    }

    fn vectors(&mut self, kernel: &simd::Kernel, hosts: &[(Id, Phys)]) -> Option<()> {
        let hosts = simd::Hosts {
            registers: hosts,
            ordered: self.ordered,
        };
        kernel.emit(self.x.code, hosts)?;
        if kernel.writes_guest() {
            self.end_stores();
        }
        Some(())
    }

    fn copy_line(&mut self, to: usize, from: usize) {
        for part in 0..8u8 {
            self.unaligned(0x10, part, Rdi, at(from) + 16 * i32::from(part));
        }
        for part in 0..8u8 {
            self.unaligned(0x11, part, Rdi, at(to) + 16 * i32::from(part));
        }
    }

    fn fence(&mut self) {
        self.x.emit_mfence();
    }

    fn float(&mut self, dst: Phys, code: &FloatCode) {
        self.emit_float(dst, code);
    }

    fn float_slow(&mut self, code: &FloatCode, function: Label) {
        self.emit_float_slow(code, function);
    }

    fn request(&mut self, dst: Phys, number: u32, operands: [Phys; 2], function: Label) {
        for (cell, operand) in (REQUEST + 1..).zip(operands) {
            self.store_cell(cell, operand);
        }
        self.emit_call(number, function);
        self.copy(dst, Self::SCRATCH);
    }

    fn function(&mut self, arguments: usize, callee: *const ()) {
        self.emit_function(arguments, callee);
    }

    fn find_page(&mut self, scratch: Phys, address: Phys, probe: Probe, miss: Label) -> Phys {
        self.probe(reg(scratch), reg(address), probe, miss);
        scratch
    }

    fn recall_page(
        &mut self,
        scratch: Phys,
        address: Phys,
        probe: Probe,
        recent: Recent,
        other: Label,
    ) -> Phys {
        self.x.emit_mov_rr(Rcx, reg(address), W32);
        if probe.low_bits() == 0 {
            // The distance from the page also finds the end of the access on
            // the next one.
            self.subtract_page(recent.page, false);
            self.x.emit_cmp_ri(Rcx, i64::from(PAGE - probe.bytes), W64);
            self.jcc(X86Cond::A, other);
        } else {
            let kept = 0xffff_f000 | probe.low_bits();
            self.x.emit_and_ri(Rcx, i64::from(kept as i32), W32);
            self.subtract_page(recent.page, true);
            self.jcc(X86Cond::Ne, other);
        }
        match recent.distance {
            Place::Register(register) => register,
            Place::Cell(cell) => {
                self.load_cell(scratch, cell);
                scratch
            }
        }
    }

    fn keep_page(&mut self, recent: Recent, distance: Phys) {
        // `probe` leaves the page address in RCX.
        for (place, value) in [(recent.page, Rcx), (recent.distance, reg(distance))] {
            match place {
                Place::Register(register) => self.x.emit_mov_rr(reg(register), value, W64),
                Place::Cell(cell) => self.x.emit_mov_mr(Rdi, at(cell), value, W64),
            }
        }
        if let Some(cell) = recent.second_place() {
            self.store_cell(cell, distance);
        }
    }

    fn host_address(&mut self, dst: Phys, address: Phys, distance: Phys) {
        if dst == distance {
            self.x.emit_add_rr(reg(dst), reg(address), W64);
        } else {
            self.x
                .emit_lea_sib(reg(dst), Some(reg(distance)), reg(address), 1, 0);
        }
    }

    fn fetch_near(&mut self, dst: Phys, _scratch: Phys, address: Phys, distance: Phys, bytes: u32) {
        let (dst, distance, address) = (reg(dst), Some(reg(distance)), reg(address));
        let width = Self::scalar_width(bytes);
        if bytes < 4 {
            let disp = crate::ir::types::DispSize::Auto;
            self.x
                .emit_movzx_rm_sib_disp(dst, distance, address, 1, 0, disp, width, W32);
        } else {
            self.x.emit_mov_rm_sib(dst, distance, address, 1, 0, width);
        }
    }

    fn fetch(&mut self, dst: Phys, host: Phys, bytes: u32, optional: bool) {
        let skip = optional.then(|| {
            self.copy(dst, host);
            let skip = self.label();
            self.jump_if(Test::NotZero(dst), false, skip);
            skip
        });
        self.load_scalar(dst, reg(if optional { dst } else { host }), bytes);
        if let Some(skip) = skip {
            self.bind(skip);
        }
    }

    fn fetch_line(&mut self, host: Phys, to: usize, optional: bool) {
        let skip = self.label();
        if optional {
            self.jump_if(Test::NotZero(host), false, skip);
        }
        self.line(true, reg(host), to);
        self.bind(skip);
    }

    fn store(&mut self, host: Phys, src: Phys, bytes: u32, optional: bool) {
        let skip = self.label();
        if optional {
            self.jump_if(Test::NotZero(host), false, skip);
        }
        let width = Self::scalar_width(bytes);
        if self.ordered {
            let disp = crate::ir::types::DispSize::Auto;
            self.x.emit_mov_rr(Rax, reg(src), W64);
            self.x.emit_xchg_mr_disp(reg(host), 0, disp, Rax, width);
        } else {
            self.x.emit_mov_mr(reg(host), 0, reg(src), width);
        }
        self.bind(skip);
    }

    fn store_line(&mut self, host: Phys, from: usize, mask: Option<usize>, optional: bool) {
        let skip = self.label();
        if optional {
            self.jump_if(Test::NotZero(host), false, skip);
        }
        let host = reg(host);
        if let Some(mask) = mask {
            // Write whole cells where all eight bytes are selected and
            // single bytes otherwise. Other bytes are never touched.
            for cell in 0..16usize {
                let (next, bytes) = (self.label(), self.label());
                self.x.emit_mov_rm(Rax, Rdi, at(mask + cell), W64);
                self.x.emit_test_rr(Rax, Rax, W64);
                self.jcc(X86Cond::E, next);
                self.x.emit_mov_rm(Rcx, Rdi, at(from + cell), W64);
                self.x.emit_cmp_ri(Rax, -1, W64);
                self.jcc(X86Cond::Ne, bytes);
                self.x.emit_mov_mr(host, at(cell), Rcx, W64);
                self.jump(next);
                self.bind(bytes);
                for byte in 0..8i32 {
                    let after = self.label();
                    self.x.emit_test_ri(Rax, 1, W32);
                    self.jcc(X86Cond::E, after);
                    self.x.emit_mov_mr(host, at(cell) + byte, Rcx, W8);
                    self.bind(after);
                    self.x.emit_ror_ri(Rcx, 8, W64);
                    self.x.emit_shr_ri(Rax, 8, W64);
                }
                self.bind(next);
            }
        } else {
            self.line(false, host, from);
        }
        self.end_stores();
        self.bind(skip);
    }

    fn fetch_element(&mut self, dst: Phys, host: Phys, bytes: u32) {
        self.load_scalar(dst, reg(host), bytes);
    }

    fn store_element(&mut self, host: Phys, src: Phys, bytes: u32) {
        self.x
            .emit_mov_mr(reg(host), 0, reg(src), Self::scalar_width(bytes));
    }

    fn add_element(&mut self, host: Phys, addend: Phys, bytes: u32) {
        let width = Self::scalar_width(bytes);
        let (host, addend) = (reg(host), reg(addend));
        if self.ordered {
            let disp = crate::ir::types::DispSize::Auto;
            self.x.emit_lock_prefix();
            self.x.emit_xadd_mr_disp(host, 0, disp, addend, width);
        } else {
            self.load_scalar(Self::SCRATCH, host, bytes);
            self.x.emit_add_rr(Rax, addend, W32);
            self.x.emit_mov_mr(host, 0, Rax, width);
        }
    }

    fn begin_elements(&mut self, _store: bool) {}

    fn end_elements(&mut self, store: bool) {
        if store {
            self.end_stores();
        }
    }
}
