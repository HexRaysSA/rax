//! Region code for AArch64 hosts. X0 holds the frame, X28 the budget and X30
//! the translation table. X16 and X17 are scratch in single operations.
use super::super::*;
use super::float::FloatCode;
use super::machine::{Label, Labels, Machine, Operand, Phys, Place, Recent, Test, replay};
use super::values::{Id, Micro};
use super::{
    BUDGET, LINES, LINK_CHARGE, LINK_CODE, LINK_ENTRIES, LINK_LOADER, LINK_PC, LINK_STRIDE, LINKS,
    MISS, PAGE, Probe, REQUEST, TABLE, TABLE_ENTRIES, TABLE_HOST,
};
use OpWidth::W64;

pub(super) const FRAME: u32 = 0;
const BUDGET_REGISTER: u32 = 28;
pub(super) const TABLE_REGISTER: u32 = 30;
pub(super) const ZERO_REGISTER: u32 = 31;
pub(super) const X16: u32 = 16;
pub(super) const X17: u32 = 17;

/// Barriers for all accesses, for stores, and for loads with what follows.
const DMB_ISH: u32 = 0xd503_3bbf;
const DMB_ISHST: u32 = 0xd503_3abf;
const DMB_ISHLD: u32 = 0xd503_39bf;

/// Hexagon threads see the accesses of each other in one sequential order
/// (V69 HVX PRM §3.7). With `ordered`, scalars therefore use LDAR and STLR,
/// which keep their order among themselves. The accesses to a vector line are
/// plain, so an LDAR in front of its loads, or an STLR behind its stores,
/// gives them their place in that order, with a barrier on the other side.
pub(super) struct Emitter<'a> {
    pub(super) code: &'a mut CodeBuffer,
    labels: Labels,
    ordered: bool,
}

fn wide(width: OpWidth) -> u32 {
    u32::from(width == W64) << 31
}

fn all_ones(width: OpWidth) -> u64 {
    if width == W64 {
        u64::MAX
    } else {
        u32::MAX.into()
    }
}

fn condition_code(condition: Condition) -> u32 {
    use Condition::*;
    match condition {
        Eq => 0,
        Ne => 1,
        Uge => 2,
        Ult => 3,
        Ugt => 8,
        Ule => 9,
        Sge => 10,
        Slt => 11,
        Sgt => 12,
        Sle => 13,
        _ => unreachable!("the recorder only admits integer comparisons"),
    }
}

/// Fields N, immr and imms of a logical immediate (Arm ARM, DecodeBitMasks).
pub(super) fn logical(value: u64, width: OpWidth) -> Option<u32> {
    let value = if width == W64 {
        value
    } else {
        (value & 0xffff_ffff) | (value << 32)
    };
    if value == 0 || value == u64::MAX {
        return None;
    }
    let mut size = 64u32;
    while size > 2 {
        let half = size / 2;
        let mask = (1u64 << half) - 1;
        if value & mask != (value >> half) & mask {
            break;
        }
        size = half;
    }
    let mask = u64::MAX >> (64 - size);
    let element = value & mask;
    let ones = element.count_ones();
    let run = (1u64 << ones) - 1;
    let rotation = (0..size).find(|&r| {
        let rotated = if r == 0 {
            run
        } else {
            ((run >> r) | (run << (size - r))) & mask
        };
        rotated == element
    })?;
    let prefix = (!(size - 1) << 1) & 0x3f;
    Some(u32::from(size == 64) << 22 | rotation << 16 | (prefix | (ones - 1)) << 10)
}

impl<'a> Emitter<'a> {
    pub(super) fn new(code: &'a mut CodeBuffer, ordered: bool) -> Self {
        Self {
            code,
            labels: Labels::default(),
            ordered,
        }
    }

    #[track_caller]
    pub(super) fn word(&mut self, word: u32) {
        self.code.emit_a64(word);
    }

    pub(super) fn immediate(&mut self, dst: u32, value: u64) {
        let parts: [u32; 4] = std::array::from_fn(|i| (value >> (16 * i)) as u16 as u32);
        let zeros = parts.iter().filter(|&&part| part == 0).count();
        let ones = parts.iter().filter(|&&part| part == 0xffff).count();
        if zeros < 3
            && ones < 3
            && let Some(fields) = logical(value, W64)
        {
            self.word(0xb200_03e0 | fields | dst); // ORR Xd,XZR,#imm
            return;
        }
        let (skip, first) = if ones > zeros {
            (0xffff, 0x9280_0000) // MOVN
        } else {
            (0, 0xd280_0000) // MOVZ
        };
        let mut started = false;
        for (hw, &part) in parts.iter().enumerate() {
            if part == skip && !(hw == 3 && !started) {
                continue;
            }
            let shift = (hw as u32) << 21;
            if started {
                self.word(0xf280_0000 | shift | part << 5 | dst); // MOVK
            } else {
                let encoded = if skip == 0 { part } else { part ^ 0xffff };
                self.word(first | shift | encoded << 5 | dst);
                started = true;
            }
        }
    }

    pub(super) fn bitfield(&mut self, dst: u32, src: u32, immr: u32, imms: u32, signed: bool) {
        let base = if signed { 0x9340_0000 } else { 0xd340_0000 };
        self.word(base | immr << 16 | imms << 10 | src << 5 | dst);
    }

    pub(super) fn branch(&mut self, word: u32, label: Label) {
        self.labels.branch(self.code.position(), label);
        self.word(word);
    }

    fn compare_operands(&mut self, width: OpWidth, a: u32, b: Operand) {
        let register = match b {
            Operand::Register(b) => b.into(),
            Operand::Constant(value) => {
                let value = if width == W64 {
                    value
                } else {
                    value & 0xffff_ffff
                };
                if value < 4096 {
                    self.word(wide(width) | 0x7100_001f | (value as u32) << 10 | a << 5);
                    return;
                }
                let negated = if width == W64 {
                    value.wrapping_neg()
                } else {
                    u64::from((value as u32).wrapping_neg())
                };
                // CMN #n sets the flags of CMP #-n for every n but zero.
                if negated != 0 && negated < 4096 {
                    self.word(wide(width) | 0x3100_001f | (negated as u32) << 10 | a << 5);
                    return;
                }
                self.immediate(X17, value);
                X17
            }
            Operand::Shifted(..) => unreachable!("comparisons have no shifted operands"),
        };
        self.word(wide(width) | 0x6b00_001f | register << 16 | a << 5);
    }

    fn cell(&mut self, base: u32, register: u32, cell: usize) {
        self.word(base | (cell as u32) << 10 | FRAME << 5 | register);
    }

    /// Eight 16-byte moves between a host address and a frame span.
    fn line(&mut self, host: u32, cell: usize, load: bool) {
        for part in 0..8u32 {
            let offset = cell as u32 / 2 + part;
            debug_assert!(cell.is_multiple_of(2));
            let (from, to) = if load {
                (
                    0x3dc0_0000 | part << 10 | host << 5,
                    0x3d80_0000 | offset << 10 | FRAME << 5,
                )
            } else {
                (
                    0x3dc0_0000 | offset << 10 | FRAME << 5,
                    0x3d80_0000 | part << 10 | host << 5,
                )
            };
            self.word(from | part);
            self.word(to | part);
        }
    }

    fn plain_scalar(bytes: u32, load: bool) -> u32 {
        let size = bytes.trailing_zeros();
        0x3900_0000 | size << 30 | u32::from(load) << 22
    }

    /// Find the page of an address in the table. X17 gets the difference
    /// between host and guest addresses, X16 the page address, and `scratch`
    /// is undefined.
    fn probe(&mut self, scratch: u32, address: u32, probe: Probe, miss: Label) {
        let index_bits = TABLE_ENTRIES.trailing_zeros();
        if !probe.aligned {
            self.word(0x1200_2c00 | address << 5 | scratch); // AND Ws,Wa,#0xfff
            self.word(0x7100_001f | (PAGE - probe.bytes) << 10 | scratch << 5); // CMP Ws,#imm
            self.branch(0x5400_0008, miss); // B.HI
        }
        self.bitfield(X17, address, 12, 12 + index_bits - 1, false);
        // ADD X17,X30,X17,LSL #5
        self.word(0x8b00_1400 | X17 << 16 | TABLE_REGISTER << 5 | X17);
        let tag = probe.access.tag();
        self.word(0xf940_0000 | (tag as u32) << 10 | X17 << 5 | X16);
        self.page_address(scratch, address, probe);
        self.word(0xeb00_001f | scratch << 16 | X16 << 5); // CMP X16,Xs
        self.branch(0x5400_0001, miss);
        self.word(0xf940_0000 | (TABLE_HOST as u32) << 10 | X17 << 5 | X17);
    }

    /// Address of the page of an access. A misaligned scalar keeps low bits
    /// that no page address has.
    fn page_address(&mut self, dst: u32, address: u32, probe: Probe) {
        let fields = logical(u64::from(0xffff_f000 | probe.low_bits()), OpWidth::W32)
            .expect("page mask with alignment bits");
        self.word(0x1200_0000 | fields | address << 5 | dst);
    }

    /// Access to an aligned scalar at the address in a register.
    fn scalar(&self, bytes: u32, load: bool) -> u32 {
        if !self.ordered {
            return Self::plain_scalar(bytes, load);
        }
        let size = bytes.trailing_zeros();
        0x089f_fc00 | size << 30 | u32::from(load) << 22 // LDAR or STLR
    }

    /// Order the plain loads that follow behind all earlier accesses.
    fn begin_loads(&mut self) {
        if self.ordered {
            // LDAR X17,[X0]. Any LDAR stays behind the earlier STLRs.
            self.word(0xc8df_fc00 | FRAME << 5 | X17);
        }
    }

    /// Order all accesses that follow behind the plain stores before.
    fn end_stores(&mut self) {
        if self.ordered {
            // Any STLR stays behind the plain stores and in front of every
            // later LDAR. This one leaves a cell of the frame as it is.
            self.cell(0xf940_0000, X17, 0);
            self.word(0xc89f_fc00 | FRAME << 5 | X17); // STLR X17,[X0]
        }
    }

    fn barrier(&mut self, word: u32) {
        if self.ordered {
            self.word(word);
        }
    }
}

impl Machine for Emitter<'_> {
    const TEMPORARIES: &'static [Phys] = &[1, 2, 3, 4, 5, 6, 7, 8, 9];
    const PINNED: &'static [Phys] = &[19, 20, 21, 22, 23, 24, 25, 26, 27, 10, 11, 12, 13, 14, 15];
    const LOOP_REGISTERS: &'static [Phys] = &[1, 2, 3, 4, 5];
    const ZERO: Option<Phys> = Some(ZERO_REGISTER as Phys);
    const SCRATCH: Phys = X16 as Phys;
    const SHIFTED_OPERANDS: bool = true;
    const KEEPS_FLAGS: bool = true;

    fn position(&self) -> usize {
        self.code.position()
    }

    fn label(&mut self) -> Label {
        self.labels.create()
    }

    fn bind(&mut self, label: Label) {
        self.labels.bind(label, self.code.position());
    }

    fn finish(&mut self) -> Option<()> {
        for fixup in std::mem::take(&mut self.labels.fixups) {
            let target = self.labels.position(fixup.label)?;
            let at = fixup.at;
            let words = (target as i64 - at as i64) / 4;
            let word = u32::from_le_bytes(self.code.as_slice().get(at..at + 4)?.try_into().ok()?);
            let (bits, shift) = match word >> 24 {
                0x14 | 0x94 => (26, 0), // B, BL
                0x36 | 0x37 => (14, 5), // TBZ, TBNZ of a low bit
                0xb6 | 0xb7 => (14, 5), // TBZ, TBNZ of a high bit
                _ => (19, 5),           // B.cond, CBZ, CBNZ
            };
            let limit = 1i64 << (bits - 1);
            if words < -limit || words >= limit {
                return None;
            }
            let field = words as u32 & ((1u32 << bits) - 1);
            self.code.patch_u32(at, word | field << shift);
        }
        Some(())
    }

    fn prologue(&mut self, pinned: &[(Phys, usize)], lines: u64) -> usize {
        // STP with a 16-byte aligned frame of six pairs.
        self.word(0xa9ba_53f3); // STP X19,X20,[SP,#-96]!
        for (index, first) in [21u32, 23, 25, 27].into_iter().enumerate() {
            let offset = 2 * (index as u32 + 1);
            self.word(0xa900_0000 | offset << 15 | (first + 1) << 10 | 31 << 5 | first);
        }
        self.word(0xf900_2bfe); // STR X30,[SP,#80]
        self.word(0xaa01_03f0); // MOV X16,X1
        self.word(0xaa02_03e0 | BUDGET_REGISTER);
        // ADD X30,X0,#TABLE (a multiple of 4096 bytes)
        const { assert!((TABLE * 8).is_multiple_of(4096) && TABLE * 8 / 4096 < 4096) };
        self.word(0x9140_0000 | ((TABLE * 8 / 4096) as u32) << 10 | FRAME << 5 | TABLE_REGISTER);
        let loader = self.code.position();
        if lines != 0 {
            self.load_cell(X17 as Phys, LINES);
            self.immediate(1, lines);
            self.word(0xaa01_0000 | X17 << 5 | X17); // ORR X17,X17,X1
            self.store_cell(LINES, X17 as Phys);
        }
        for &(register, cell) in pinned {
            self.load_cell(register, cell);
        }
        self.word(0xd61f_0200); // BR X16
        loader
    }

    fn leave(&mut self, number: u32, pc: Option<u32>, link: Label) {
        self.immediate(X16, number.into());
        match pc {
            Some(pc) => self.immediate(X17, pc.into()),
            None => self.load_cell(X17 as Phys, NEXT_PC),
        }
        self.jump(link);
    }

    fn ends(&mut self, changed: &[(Phys, usize)], identity: u16, link: Label, epilogue: Label) {
        let out = self.label();
        self.bind(link);
        for &(register, cell) in changed {
            self.store_cell(cell, register);
        }
        // The packet is complete, so its temporaries are free. X17 holds the
        // guest address and X16 the exit number.
        let index_bits = LINK_ENTRIES.trailing_zeros();
        const { assert!(((LINKS - TABLE) * 8).is_multiple_of(4096) && LINK_STRIDE == 4) };
        self.bitfield(1, X17, 2, 2 + index_bits - 1, false);
        // ADD X2,X30,#links and ADD X1,X2,X1,LSL #5
        self.word(
            0x9140_0000 | (((LINKS - TABLE) * 8 / 4096) as u32) << 10 | TABLE_REGISTER << 5 | 2,
        );
        self.word(0x8b01_1441);
        const { assert!(LINK_PC == 0 && LINK_LOADER == 1 && LINK_CODE == 2 && LINK_CHARGE == 3) };
        self.word(0xa940_0c22); // LDP X2,X3,[X1]
        self.word(0xeb00_005f | X17 << 16); // CMP X2,X17
        self.branch(0x5400_0001, out);
        self.word(0xa941_1424); // LDP X4,X5,[X1,#16]
        self.word(0xeb05_0005 | BUDGET_REGISTER << 5); // SUBS X5,X28,X5
        self.branch(0x5400_0004, out);
        self.word(0xaa05_03e0 | BUDGET_REGISTER); // MOV X28,X5
        self.word(0xaa04_03e0 | X16); // MOV X16,X4
        self.word(0xd61f_0060); // BR X3

        self.bind(epilogue);
        for &(register, cell) in changed {
            self.store_cell(cell, register);
        }
        self.bind(out);
        self.store_cell(BUDGET, BUDGET_REGISTER as Phys);
        self.word(0xf2c0_0000 | u32::from(identity) << 5 | X16); // MOVK X16,#identity,LSL #32
        for (index, first) in [21u32, 23, 25, 27].into_iter().enumerate() {
            let offset = 2 * (index as u32 + 1);
            self.word(0xa940_0000 | offset << 15 | (first + 1) << 10 | 31 << 5 | first);
        }
        self.word(0xf940_2bfe); // LDR X30,[SP,#80]
        self.word(0xa8c6_53f3); // LDP X19,X20,[SP],#96
        self.word(0xaa10_03e0); // MOV X0,X16
        self.word(0xd65f_03c0); // RET
    }

    fn exit(&mut self, number: u32, epilogue: Label) {
        self.immediate(X16, number.into());
        self.jump(epilogue);
    }

    fn charge(&mut self, packets: u32, exhausted: Label) {
        debug_assert!(packets < 4096);
        // SUBS X28,X28,#packets and B.MI
        self.word(0xf100_0000 | packets << 10 | BUDGET_REGISTER << 5 | BUDGET_REGISTER);
        self.branch(0x5400_0004, exhausted);
    }

    fn budget(&mut self, dst: Phys, charged: u32) {
        debug_assert!(charged < 4096);
        // ADD Xd,X28,#charged
        self.word(0x9100_0000 | charged << 10 | BUDGET_REGISTER << 5 | u32::from(dst));
    }

    fn constant(&mut self, dst: Phys, value: u64) {
        self.immediate(dst.into(), value);
    }

    fn copy(&mut self, dst: Phys, src: Phys) {
        if dst != src {
            self.word(0xaa00_03e0 | u32::from(src) << 16 | u32::from(dst));
        }
    }

    fn load_cell(&mut self, dst: Phys, cell: usize) {
        self.cell(0xf940_0000, dst.into(), cell);
    }

    fn store_cell(&mut self, cell: usize, src: Phys) {
        self.cell(0xf900_0000, src.into(), cell);
    }

    fn encodable(op: Binary, width: OpWidth, value: u64) -> bool {
        let value = if width == W64 {
            value
        } else {
            value & 0xffff_ffff
        };
        match op {
            Add | Sub => {
                let negated = if width == W64 {
                    value.wrapping_neg()
                } else {
                    u64::from((value as u32).wrapping_neg())
                };
                [value, negated]
                    .into_iter()
                    .any(|v| v < 1 << 12 || (v < 1 << 24 && v & 0xfff == 0))
            }
            Xor if value == all_ones(width) => true,
            And | Or | Xor => logical(value, width).is_some(),
            Shl | Shr | Sar | Rol | Ror => true,
            Mul => false,
        }
    }

    fn binary(&mut self, op: Binary, width: OpWidth, dst: Phys, a: Phys, b: Operand) {
        let (dst, a) = (u32::from(dst), u32::from(a));
        let sf = wide(width);
        let (register, shift) = match b {
            Operand::Register(b) => (u32::from(b), 0),
            Operand::Shifted(b, count) => (u32::from(b), u32::from(count)),
            Operand::Constant(value) => {
                let value = if width == W64 {
                    value
                } else {
                    value & 0xffff_ffff
                };
                match op {
                    Add | Sub => {
                        let negated = if width == W64 {
                            value.wrapping_neg()
                        } else {
                            u64::from((value as u32).wrapping_neg())
                        };
                        let fits = |v: u64| v < 1 << 12 || (v < 1 << 24 && v & 0xfff == 0);
                        let (subtract, value) = if fits(value) {
                            (matches!(op, Sub), value)
                        } else {
                            (matches!(op, Add), negated)
                        };
                        let (shift, field) = if value < 1 << 12 {
                            (0, value as u32)
                        } else {
                            (1 << 22, (value >> 12) as u32)
                        };
                        let base = if subtract { 0x5100_0000 } else { 0x1100_0000 };
                        self.word(sf | base | shift | field << 10 | a << 5 | dst);
                    }
                    Xor if value == all_ones(width) => {
                        self.word(sf | 0x2a20_03e0 | a << 16 | dst); // MVN
                    }
                    And | Or | Xor => {
                        let base = match op {
                            And => 0x1200_0000,
                            Or => 0x3200_0000,
                            _ => 0x5200_0000,
                        };
                        let fields = logical(value, width).expect("checked logical immediate");
                        self.word(sf | base | fields | a << 5 | dst);
                    }
                    Shl | Shr | Sar | Rol | Ror => {
                        let bits = if width == W64 { 64 } else { 32 };
                        let count = value as u32 & (bits - 1);
                        let n = u32::from(width == W64) << 22;
                        let (base, immr, imms) = match op {
                            Shl => (0x5300_0000, (bits - count) % bits, bits - 1 - count),
                            Shr => (0x5300_0000, count, bits - 1),
                            Sar => (0x1300_0000, count, bits - 1),
                            _ => {
                                let count = if matches!(op, Rol) {
                                    (bits - count) % bits
                                } else {
                                    count
                                };
                                // EXTR Rd,Rn,Rn,#count
                                self.word(
                                    sf | 0x1380_0000 | n | a << 16 | count << 10 | a << 5 | dst,
                                );
                                return;
                            }
                        };
                        self.word(sf | base | n | immr << 16 | imms << 10 | a << 5 | dst);
                    }
                    Mul => unreachable!("a multiplication has no immediate form"),
                }
                return;
            }
        };
        let base = match op {
            Add => 0x0b00_0000,
            Sub => 0x4b00_0000,
            And => 0x0a00_0000,
            Or => 0x2a00_0000,
            Xor => 0x4a00_0000,
            Mul => 0x1b00_7c00,
            Shl => 0x1ac0_2000,
            Shr => 0x1ac0_2400,
            Sar => 0x1ac0_2800,
            Ror => 0x1ac0_2c00,
            Rol => {
                self.word(sf | 0x4b00_03e0 | register << 16 | X17); // NEG
                self.word(sf | 0x1ac0_2c00 | X17 << 16 | a << 5 | dst);
                return;
            }
        };
        debug_assert!(shift == 0 || matches!(op, Add | Sub | And | Or | Xor));
        self.word(sf | base | register << 16 | shift << 10 | a << 5 | dst);
    }

    fn set_flags(&mut self, test: Test) {
        match test {
            Test::NotZero(reg) | Test::Zero(reg) => {
                self.word(0xf100_001f | u32::from(reg) << 5); // CMP Xn,#0
            }
            Test::Bit(reg, bit) | Test::ClearBit(reg, bit) => {
                let fields = logical(1 << bit, W64).expect("one bit is a logical immediate");
                self.word(0xf200_001f | fields | u32::from(reg) << 5); // TST
            }
            Test::Compare(_, width, a, b) => self.compare_operands(width, a.into(), b),
        }
    }

    fn truth(&mut self, dst: Phys, condition: Condition) {
        let condition = condition_code(condition);
        self.word(0x1a9f_07e0 | (condition ^ 1) << 12 | u32::from(dst)); // CSET
    }

    fn select(&mut self, dst: Phys, condition: Condition, a: Phys, b: Phys) {
        let condition = condition_code(condition);
        self.word(
            0x9a80_0000 | u32::from(b) << 16 | condition << 12 | u32::from(a) << 5 | u32::from(dst),
        );
    }

    fn count_zeros(&mut self, dst: Phys, leading: bool, width: OpWidth, src: Phys) {
        let mut src = u32::from(src);
        if !leading {
            self.word(wide(width) | 0x5ac0_0000 | src << 5 | u32::from(dst)); // RBIT
            src = dst.into();
        }
        self.word(wide(width) | 0x5ac0_1000 | src << 5 | u32::from(dst)); // CLZ
    }

    fn byte_reverse(&mut self, dst: Phys, width: OpWidth, src: Phys) {
        let base = if width == W64 {
            0xdac0_0c00
        } else {
            0x5ac0_0800
        };
        self.word(base | u32::from(src) << 5 | u32::from(dst));
    }

    fn bit_reverse(&mut self, dst: Phys, width: OpWidth, src: Phys) {
        self.word(wide(width) | 0x5ac0_0000 | u32::from(src) << 5 | u32::from(dst));
    }

    fn field(&mut self, dst: Phys, src: Phys, lsb: u8, bits: u8, signed: bool) {
        let (lsb, bits) = (u32::from(lsb), u32::from(bits));
        self.bitfield(dst.into(), src.into(), lsb, lsb + bits - 1, signed);
    }

    fn row(&mut self, dst: Phys, base: usize, mask: u64, index: Phys) {
        let bits = mask.trailing_ones();
        self.bitfield(X17, index.into(), 0, bits - 1, false);
        self.word(0x9100_0000 | (base as u32) << 10 | X17 << 5 | X17); // ADD
        self.word(0xf860_7800 | X17 << 16 | FRAME << 5 | u32::from(dst)); // LDR
    }

    fn store_row(&mut self, base: usize, mask: u64, index: Phys, src: Phys) {
        let bits = mask.trailing_ones();
        self.bitfield(X17, index.into(), 0, bits - 1, false);
        self.word(0x9100_0000 | (base as u32) << 10 | X17 << 5 | X17); // ADD
        self.word(0xf820_7800 | X17 << 16 | FRAME << 5 | u32::from(src)); // STR
    }

    fn jump(&mut self, label: Label) {
        self.branch(0x1400_0000, label);
    }

    fn jump_if(&mut self, test: Test, sense: bool, label: Label) {
        // CBZ and TBZ branch if the bits are clear, CBNZ and TBNZ otherwise.
        let set = sense == (test.condition() == Condition::Ne);
        match test {
            Test::NotZero(reg) | Test::Zero(reg) => {
                let base = if set { 0xb500_0000 } else { 0xb400_0000 };
                self.branch(base | u32::from(reg), label);
            }
            Test::Bit(reg, bit) | Test::ClearBit(reg, bit) => {
                let base = if set { 0x3700_0000 } else { 0x3600_0000 };
                let bit = u32::from(bit);
                self.branch(
                    base | (bit >> 5) << 31 | (bit & 31) << 19 | u32::from(reg),
                    label,
                );
            }
            Test::Compare(condition, ..) => {
                self.set_flags(test);
                self.jump_flags(condition, sense, label);
            }
        }
    }

    fn jump_flags(&mut self, condition: Condition, sense: bool, label: Label) {
        self.branch(
            0x5400_0000 | condition_code(condition) ^ u32::from(!sense),
            label,
        );
    }

    fn replay(&mut self, body: &[Micro], count: usize) -> Option<()> {
        replay(
            &mut super::super::aarch64::Emitter(&mut *self.code),
            body,
            count,
        )
    }

    fn vectors(&mut self, kernel: &simd::Kernel, hosts: &[(Id, Phys)]) -> Option<()> {
        if kernel.reads_guest() {
            self.begin_loads();
        }
        let hosts = simd::Hosts {
            registers: hosts,
            ordered: self.ordered,
        };
        kernel.emit(self.code, hosts)?;
        if kernel.writes_guest() {
            self.end_stores();
        }
        Some(())
    }

    fn copy_line(&mut self, to: usize, from: usize) {
        for part in 0..8u32 {
            self.word(0x3dc0_0000 | (from as u32 / 2 + part) << 10 | FRAME << 5 | part);
        }
        for part in 0..8u32 {
            self.word(0x3d80_0000 | (to as u32 / 2 + part) << 10 | FRAME << 5 | part);
        }
    }

    fn fence(&mut self) {
        self.word(DMB_ISH);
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
        self.copy(dst, X16 as Phys);
    }

    fn function(&mut self, arguments: usize, callee: *const ()) {
        self.emit_function(arguments, callee);
    }

    fn find_page(&mut self, scratch: Phys, address: Phys, probe: Probe, miss: Label) -> Phys {
        self.probe(scratch.into(), address.into(), probe, miss);
        X17 as Phys
    }

    fn recall_page(
        &mut self,
        _scratch: Phys,
        address: Phys,
        probe: Probe,
        recent: Recent,
        other: Label,
    ) -> Phys {
        let address = u32::from(address);
        let page = match recent.page {
            Place::Register(register) => register.into(),
            Place::Cell(cell) => {
                self.load_cell(X16 as Phys, cell);
                X16
            }
        };
        if probe.low_bits() == 0 {
            // SUB X17,Xa,Xpage and CMP X17,#(PAGE - bytes) also find the end
            // of the access on the next page.
            self.word(0xcb00_0000 | page << 16 | address << 5 | X17);
            self.word(0xf100_001f | (PAGE - probe.bytes) << 10 | X17 << 5);
            self.branch(0x5400_0008, other); // B.HI
        } else {
            self.page_address(X17, address, probe);
            self.word(0xeb00_001f | page << 16 | X17 << 5); // CMP X17,Xpage
            self.branch(0x5400_0001, other); // B.NE
        }
        match recent.distance {
            Place::Register(register) => register,
            Place::Cell(cell) => {
                self.load_cell(X17 as Phys, cell);
                X17 as Phys
            }
        }
    }

    fn keep_page(&mut self, recent: Recent, distance: Phys) {
        // `probe` leaves the page address in X16.
        for (place, value) in [(recent.page, X16 as Phys), (recent.distance, distance)] {
            match place {
                Place::Register(register) => self.copy(register, value),
                Place::Cell(cell) => self.store_cell(cell, value),
            }
        }
        if let Some(cell) = recent.second_place() {
            self.store_cell(cell, distance);
        }
    }

    fn host_address(&mut self, dst: Phys, address: Phys, distance: Phys) {
        // ADD Xd,Xdistance,Xa
        let sources = u32::from(address) << 16 | u32::from(distance) << 5;
        self.word(0x8b00_0000 | sources | u32::from(dst));
    }

    fn fetch_near(&mut self, dst: Phys, scratch: Phys, address: Phys, distance: Phys, bytes: u32) {
        if self.ordered {
            self.host_address(scratch, address, distance);
            self.fetch(dst, scratch, bytes, false);
            return;
        }
        // LDR Rd,[Xdistance,Xa], or the form for a smaller size.
        let size = bytes.trailing_zeros();
        let load = 0x3860_6800 | size << 30;
        let sources = u32::from(address) << 16 | u32::from(distance) << 5;
        self.word(load | sources | u32::from(dst));
    }

    fn fetch(&mut self, dst: Phys, host: Phys, bytes: u32, optional: bool) {
        let skip = optional.then(|| {
            self.copy(dst, host);
            let skip = self.label();
            self.jump_if(Test::NotZero(dst), false, skip);
            skip
        });
        let source = if optional { dst } else { host };
        self.word(self.scalar(bytes, true) | u32::from(source) << 5 | u32::from(dst));
        if let Some(skip) = skip {
            self.bind(skip);
        }
    }

    fn fetch_line(&mut self, host: Phys, to: usize, optional: bool) {
        let skip = self.label();
        if optional {
            self.jump_if(Test::NotZero(host), false, skip);
        }
        self.begin_loads();
        self.line(host.into(), to, true);
        self.barrier(DMB_ISHLD);
        self.bind(skip);
    }

    fn store(&mut self, host: Phys, src: Phys, bytes: u32, optional: bool) {
        let skip = self.label();
        if optional {
            self.jump_if(Test::NotZero(host), false, skip);
        }
        self.word(self.scalar(bytes, false) | u32::from(host) << 5 | u32::from(src));
        self.bind(skip);
    }

    fn store_line(&mut self, host: Phys, from: usize, mask: Option<usize>, optional: bool) {
        let skip = self.label();
        if optional {
            self.jump_if(Test::NotZero(host), false, skip);
        }
        let host = u32::from(host);
        self.barrier(DMB_ISHST);
        if let Some(mask) = mask {
            // Write whole cells where all eight bytes are selected and
            // single bytes otherwise. Other bytes are never touched.
            for cell in 0..16u32 {
                let (next, bytes) = (self.label(), self.label());
                self.cell(0xf940_0000, X16, mask + cell as usize);
                self.branch(0xb400_0000 | X16, next); // CBZ
                self.cell(0xf940_0000, X17, from + cell as usize);
                self.word(0xb100_061f); // CMN X16,#1
                self.branch(0x5400_0001, bytes); // B.NE
                self.word(0xf900_0000 | cell << 10 | host << 5 | X17);
                self.jump(next);
                self.bind(bytes);
                for byte in 0..8u32 {
                    let after = self.label();
                    let bit = 8 * byte;
                    self.branch(
                        0x3600_0000 | (bit >> 5) << 31 | (bit & 31) << 19 | X16,
                        after,
                    );
                    self.word(0x3900_0000 | (8 * cell + byte) << 10 | host << 5 | X17);
                    self.bind(after);
                    self.word(0x93c0_0000 | X17 << 16 | 8 << 10 | X17 << 5 | X17); // ROR #8
                }
                self.bind(next);
            }
        } else {
            self.line(host, from, false);
        }
        self.end_stores();
        self.bind(skip);
    }

    fn fetch_element(&mut self, dst: Phys, host: Phys, bytes: u32) {
        self.word(Self::plain_scalar(bytes, true) | u32::from(host) << 5 | u32::from(dst));
    }

    fn store_element(&mut self, host: Phys, src: Phys, bytes: u32) {
        self.word(Self::plain_scalar(bytes, false) | u32::from(host) << 5 | u32::from(src));
    }

    fn add_element(&mut self, host: Phys, addend: Phys, bytes: u32) {
        let address = u32::from(host) << 5;
        let add = 0x0b00_0000 | u32::from(addend) << 16 | X16 << 5 | X16;
        if !self.ordered {
            self.word(Self::plain_scalar(bytes, true) | address | X16);
            self.word(add);
            self.word(Self::plain_scalar(bytes, false) | address | X16);
            return;
        }
        let size = bytes.trailing_zeros() << 30;
        let again = self.label();
        self.bind(again);
        self.word(0x085f_7c00 | size | address | X16); // LDXR W16,[host]
        self.word(add);
        self.word(0x0800_7c00 | size | X17 << 16 | address | X16); // STXR W17,W16,[host]
        self.branch(0x3500_0000 | X17, again); // CBNZ W17
    }

    fn begin_elements(&mut self, store: bool) {
        if store {
            self.barrier(DMB_ISHST);
        } else {
            self.begin_loads();
        }
    }

    fn end_elements(&mut self, store: bool) {
        if store {
            self.end_stores();
        } else {
            self.barrier(DMB_ISHLD);
        }
    }
}

const _: () = assert!(MISS < 4096);
