//! Operations that few instructions lift to: bit fields, rotations, wide
//! products, divisions, bit tests, sums of two registers as an address, and
//! pairs of loads and stores.
//!
//! Many of them have more than one destination, leave a destination unchanged
//! for some operands, update only a part of the status flags, or read
//! registers that they do not name.

use rax_smir::ir::flags::{FlagSet, FlagUpdate};
use rax_smir::ir::ops::{OpKind, X86AdxKind, X86BlsKind, X86CountKind};
use rax_smir::ir::types::{
    Address, ArchReg, DispSize, ExtendOp, MemWidth, OpWidth, ShiftOp, SignExtend, SrcOperand, VReg,
    X86Reg,
};

use super::{DATA_SIZE, Generator, Guest};

const WORDS: [OpWidth; 2] = [OpWidth::W32, OpWidth::W64];
const CF_ZF: FlagSet = FlagSet::CF.union(FlagSet::ZF);
const CF_OF: FlagSet = FlagSet::CF.union(FlagSet::OF);

impl Generator<'_> {
    /// A register that AArch64 rotates or extends before the operation.
    pub(super) fn modified_register(&mut self) -> SrcOperand {
        let reg = self.register();
        if self.random.percent(40) {
            return SrcOperand::Shifted {
                reg,
                shift: ShiftOp::Ror,
                amount: self.random.below(32) as u8,
            };
        }
        SrcOperand::Extended {
            reg,
            extend: self.random.pick(&[
                ExtendOp::Uxtb,
                ExtendOp::Uxth,
                ExtendOp::Uxtw,
                ExtendOp::Uxtx,
                ExtendOp::Sxtb,
                ExtendOp::Sxth,
                ExtendOp::Sxtw,
                ExtendOp::Sxtx,
            ]),
            shift: self.random.below(5) as u8,
        }
    }

    /// Define a register, or two, with one of the operations of this module.
    pub(super) fn rare(&mut self) {
        let dst = self.destination();
        let choice = self.random.below(20);
        let kind = match (choice, self.shape.guest) {
            (0..=2, _) => self.bit_field(dst),
            (3..=4, _) => self.product(dst),
            (5..=6, _) => self.division(),
            (7, _) => self.bit_search(dst),
            (8, _) => OpKind::Lea {
                dst,
                addr: self.sum(),
            },
            (9..=10, Guest::X86) => self.access_through_sum(dst),
            (9..=12, Guest::Aarch64) => self.pair(),
            (11, Guest::X86) => OpKind::X86Lea {
                dst,
                addr: Address::X86Addr32(Box::new(self.sum())),
                width: match self.width() {
                    OpWidth::W8 => OpWidth::W16,
                    width => width,
                },
            },
            (12..=13, Guest::X86) => self.bit_test(dst),
            (14..=16, Guest::X86) => self.partial_flags(dst),
            (17, Guest::X86) => self.exchange(dst),
            _ => self.rotation(dst),
        };
        let defined = kind.dests();
        self.push(kind);
        defined.into_iter().for_each(|dst| self.define(dst));
    }

    fn word(&mut self) -> OpWidth {
        if self.shape.guest == Guest::Hexagon {
            OpWidth::W32
        } else {
            self.random.pick(&WORDS)
        }
    }

    fn bit_field(&mut self, dst: VReg) -> OpKind {
        let src = self.register();
        let op_width = self.word();
        let lsb = self.random.below(op_width.bits() as usize);
        let width_bits = 1 + self.random.below(op_width.bits() as usize - lsb);
        let (lsb, width_bits) = (lsb as u8, width_bits as u8);
        match self.random.below(5) {
            0 | 1 => OpKind::Bfi {
                dst,
                dst_in: self.register(),
                src,
                lsb,
                width_bits,
                op_width,
            },
            2 => OpKind::Truncate {
                dst,
                src,
                from_width: OpWidth::W64,
                to_width: OpWidth::W32,
            },
            _ => OpKind::Bfx {
                dst,
                src,
                lsb,
                width_bits,
                sign_extend: self.random.percent(50),
                op_width,
            },
        }
    }

    /// A product with a high half, or one that is added to a register.
    fn product(&mut self, dst: VReg) -> OpKind {
        let (src1, width) = (self.register(), self.word());
        if self.shape.guest != Guest::X86 && self.random.percent(50) {
            let (acc, src2) = (self.register(), self.register());
            return if self.random.percent(50) {
                OpKind::MulAdd {
                    dst,
                    acc,
                    src1,
                    src2,
                    width,
                }
            } else {
                OpKind::MulSub {
                    dst,
                    acc,
                    src1,
                    src2,
                    width,
                }
            };
        }
        let flags = self.flags();
        let src2 = self.operand();
        let high = self.destination();
        let dst_hi = (high != dst && self.random.percent(60)).then_some(high);
        if self.random.percent(50) {
            OpKind::MulU {
                dst_lo: dst,
                dst_hi,
                src1,
                src2,
                width,
                flags,
            }
        } else {
            OpKind::MulS {
                dst_lo: dst,
                dst_hi,
                src1,
                src2,
                width,
                flags,
            }
        }
    }

    /// A division by a register, which often leaves the program. The x86 form
    /// also reads the high half of its dividend from RDX.
    fn division(&mut self) -> OpKind {
        let (quot, rem, src1) = if self.shape.guest == Guest::X86 {
            let [rax, rdx] = [X86Reg::Rax, X86Reg::Rdx].map(|n| VReg::Arch(ArchReg::X86(n)));
            if self.random.percent(80) {
                // As compilers do: extend the dividend in RAX.
                self.push(OpKind::Cwd {
                    dst: rdx,
                    src: rax,
                    width: OpWidth::W64,
                });
                self.pc += 4;
            }
            (rax, Some(rdx), rax)
        } else {
            let (quot, rem) = (self.destination(), self.destination());
            let rem = (rem != quot && self.random.percent(30)).then_some(rem);
            (quot, rem, self.register())
        };
        let width = self.word();
        let flags = FlagUpdate::None;
        let src2 = if self.random.percent(40) {
            SrcOperand::Imm(self.random.immediate())
        } else {
            SrcOperand::Reg(self.register())
        };
        if self.random.percent(50) {
            OpKind::DivU {
                quot,
                rem,
                src1,
                src2,
                width,
                flags,
            }
        } else {
            OpKind::DivS {
                quot,
                rem,
                src1,
                src2,
                width,
                flags,
            }
        }
    }

    fn bit_search(&mut self, dst: VReg) -> OpKind {
        let (src, width) = (self.register(), self.word());
        match self.random.below(3) {
            0 => OpKind::Clz { dst, src, width },
            1 => OpKind::Ctz { dst, src, width },
            _ => OpKind::Rbit { dst, src, width },
        }
    }

    /// The sum of up to two registers and a constant.
    fn sum(&mut self) -> Address {
        Address::BaseIndexScale {
            base: self.random.percent(80).then(|| self.register()),
            index: self.register(),
            scale: self.random.pick(&[1, 2, 4, 8]),
            disp: self.random.immediate() as i32,
            disp_size: DispSize::Auto,
        }
    }

    /// An x86 access whose address contains an index.
    fn access_through_sum(&mut self, dst: VReg) -> OpKind {
        let index = self.random.pick(&self.pool);
        self.push(OpKind::And {
            dst: index,
            src1: index,
            src2: SrcOperand::Imm(0x1f),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        });
        self.pc += 4;
        let addr = Address::BaseIndexScale {
            base: Some(self.shape.guest.base()),
            index,
            scale: self.random.pick(&[1, 2, 4, 8]),
            disp: self.random.below(DATA_SIZE / 2) as i32,
            disp_size: DispSize::Auto,
        };
        let addr = if self.random.percent(25) {
            Address::X86Addr32(Box::new(addr))
        } else {
            addr
        };
        let width = self
            .random
            .pick(&[MemWidth::B1, MemWidth::B2, MemWidth::B4, MemWidth::B8]);
        if self.random.percent(50) {
            let src = self.register();
            OpKind::Store { src, addr, width }
        } else {
            OpKind::Load {
                dst,
                addr,
                width,
                sign: SignExtend::Zero,
            }
        }
    }

    /// Two registers next to each other in memory. The second access can fault
    /// when the first one does not.
    fn pair(&mut self) -> OpKind {
        let width = self.random.pick(&[MemWidth::B4, MemWidth::B8]);
        let addr = if self.random.percent(8) {
            Address::BaseOffset {
                base: self.shape.guest.base(),
                offset: DATA_SIZE as i64 - i64::from(width.bytes()),
                disp_size: DispSize::Auto,
            }
        } else {
            self.address(MemWidth::B16)
        };
        let (first, second) = (self.destination(), self.destination());
        if first != second && self.random.percent(50) {
            return OpKind::LoadPair {
                dst1: first,
                dst2: second,
                addr,
                width,
            };
        }
        OpKind::StorePair {
            src1: self.register(),
            src2: self.register(),
            addr,
            width,
        }
    }

    fn bit_test(&mut self, dst: VReg) -> OpKind {
        let (src, index, width) = (self.register(), self.count(), self.word());
        match self.random.below(5) {
            0 | 1 => OpKind::Bt { src, index, width },
            2 => OpKind::Bts {
                dst,
                src,
                index,
                width,
            },
            3 => OpKind::Btr {
                dst,
                src,
                index,
                width,
            },
            _ => OpKind::Btc {
                dst,
                src,
                index,
                width,
            },
        }
    }

    /// Number of a bit or of positions to shift by.
    fn count(&mut self) -> SrcOperand {
        if self.random.percent(65) {
            SrcOperand::Imm(self.random.below(64) as i64)
        } else {
            SrcOperand::Reg(self.register())
        }
    }

    /// An x86 operation that defines some flags and keeps the others, or keeps
    /// its destination for a source of zero.
    fn partial_flags(&mut self, dst: VReg) -> OpKind {
        let (src, width) = (self.register(), self.random.pick(&WORDS));
        let defined = |set: FlagSet| FlagUpdate::Specific(set);
        let selector = self.register();
        match self.random.below(9) {
            0 => OpKind::Bsf {
                dst: self.random.pick(&self.pool),
                src,
                width,
                flags: defined(FlagSet::ZF),
            },
            1 => OpKind::Bsr {
                dst: self.random.pick(&self.pool),
                src,
                width,
                flags: defined(FlagSet::ZF),
            },
            2 => OpKind::X86Count {
                dst,
                src,
                width,
                kind: self
                    .random
                    .pick(&[X86CountKind::Tzcnt, X86CountKind::Lzcnt]),
                flags: defined(CF_ZF),
            },
            3 => OpKind::X86Bls {
                dst,
                src,
                width,
                kind: self
                    .random
                    .pick(&[X86BlsKind::Blsr, X86BlsKind::Blsmsk, X86BlsKind::Blsi]),
                flags: defined(CF_ZF.union(FlagSet::SF).union(FlagSet::OF)),
            },
            4 => OpKind::Bextr {
                dst,
                src,
                control: selector,
                width,
                flags: defined(CF_ZF.union(FlagSet::OF)),
            },
            5 => OpKind::Bzhi {
                dst,
                src,
                index: selector,
                width,
                flags: defined(CF_ZF.union(FlagSet::SF).union(FlagSet::OF)),
            },
            6 => OpKind::X86Adx {
                dst,
                src1: src,
                src2: selector,
                width,
                kind: X86AdxKind::Adcx,
                flags: defined(FlagSet::CF),
            },
            7 => OpKind::X86Adx {
                dst,
                src1: src,
                src2: selector,
                width,
                kind: X86AdxKind::Adox,
                flags: defined(FlagSet::OF),
            },
            _ => OpKind::AndNot {
                dst,
                src1: src,
                src2: SrcOperand::Reg(selector),
                width,
                flags: defined(CF_ZF.union(FlagSet::SF).union(FlagSet::OF)),
            },
        }
    }

    /// An x86 operation that moves two registers at a time.
    fn exchange(&mut self, dst: VReg) -> OpKind {
        let (first, second) = (self.random.pick(&self.pool), self.random.pick(&self.pool));
        let width = self.width();
        match self.random.below(4) {
            0 | 1 => OpKind::Xchg {
                reg1: first,
                reg2: second,
                width,
            },
            2 => OpKind::ReadFlags { dst },
            _ => OpKind::Cwd {
                dst: first,
                src: second,
                width: self.random.pick(&WORDS),
            },
        }
    }

    fn rotation(&mut self, dst: VReg) -> OpKind {
        let (src, amount, width) = (self.register(), self.count(), self.width());
        let has_flags = self.shape.guest == Guest::X86;
        let flags = if has_flags && self.random.percent(50) {
            FlagUpdate::Specific(CF_OF)
        } else {
            FlagUpdate::None
        };
        let operation = self.random.below(if has_flags { 6 } else { 2 });
        match operation {
            0 => OpKind::Rol {
                dst,
                src,
                amount,
                width,
                flags,
            },
            1 => OpKind::Ror {
                dst,
                src,
                amount,
                width,
                flags,
            },
            2 => OpKind::Rcl {
                dst,
                src,
                amount,
                width,
                flags,
            },
            3 => OpKind::Rcr {
                dst,
                src,
                amount,
                width,
                flags,
            },
            // Both also read their destination.
            4 => OpKind::Shld {
                dst: self.random.pick(&self.pool),
                src,
                amount,
                width: self.random.pick(&WORDS),
                flags: self.flags(),
            },
            _ => OpKind::Shrd {
                dst: self.random.pick(&self.pool),
                src,
                amount,
                width: self.random.pick(&WORDS),
                flags: self.flags(),
            },
        }
    }
}
