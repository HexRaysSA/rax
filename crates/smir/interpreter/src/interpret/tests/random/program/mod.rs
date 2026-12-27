//! Random multi-block SMIR programs with fixed seeds.

mod rare;

use rax_smir::ir::flags::{FlagSet, FlagUpdate};
use rax_smir::ir::ops::{OpKind, SmirOp};
use rax_smir::ir::types::{
    Address, ArchReg, ArmReg, BlockId, Condition, DispSize, EbpfReg, FunctionId, HexagonReg,
    MemWidth, OpId, OpWidth, RiscVReg, ShiftOp, SignExtend, SrcOperand, VReg, X86Reg,
};
use rax_smir::ir::{SmirBlock, SmirFunction, Terminator};

/// Data that the programs load and store.
pub(super) const DATA: u64 = 0x10_0000;
pub(super) const DATA_SIZE: usize = 0x200;
/// Iterations that each counted loop starts with, at most.
const MAX_TRIPS: u64 = 5;

/// Generator of a fixed sequence for each seed (xorshift64*).
pub(super) struct Random(u64);

impl Random {
    pub(super) fn new(seed: u64) -> Self {
        // Spread consecutive seeds; the state must not be zero.
        Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    pub(super) fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    pub(super) fn below(&mut self, bound: usize) -> usize {
        ((self.next() >> 32) as usize) % bound
    }

    fn percent(&mut self, probability: usize) -> bool {
        self.below(100) < probability
    }

    fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.below(items.len())]
    }

    /// A value with a high chance of hitting a boundary.
    pub(super) fn value(&mut self) -> u64 {
        match self.below(8) {
            0 => 0,
            1 => 1,
            2 => u64::MAX,
            3 => 1 << self.below(64),
            4 => (1u64 << self.below(64)).wrapping_sub(1),
            5 => self.next() as u32 as u64,
            6 => self.next() as i8 as u64,
            _ => self.next(),
        }
    }

    fn immediate(&mut self) -> i64 {
        match self.below(6) {
            0 => 0,
            1 => -1,
            2 => self.below(64) as i64,
            3 => 1 << self.below(63),
            4 => i64::from(self.next() as i32),
            _ => self.below(4096) as i64,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Guest {
    X86,
    Aarch64,
    RiscV,
    Hexagon,
    Ebpf,
}

impl Guest {
    pub(super) const ALL: [Guest; 5] = [
        Guest::X86,
        Guest::Aarch64,
        Guest::RiscV,
        Guest::Hexagon,
        Guest::Ebpf,
    ];

    /// Registers that random operations read and write.
    pub(super) fn pool(self) -> Vec<VReg> {
        use X86Reg::*;
        match self {
            Guest::X86 => [Rax, Rcx, Rdx, Rbx, Rsi, Rdi, R8, R9]
                .into_iter()
                .map(|register| VReg::Arch(ArchReg::X86(register)))
                .collect(),
            Guest::Aarch64 => (0..8)
                .map(|n| VReg::Arch(ArchReg::Arm(ArmReg::X(n))))
                .collect(),
            Guest::RiscV => (5..13)
                .map(|n| VReg::Arch(ArchReg::RiscV(RiscVReg::X(n))))
                .collect(),
            Guest::Hexagon => (0..8)
                .map(|n| VReg::Arch(ArchReg::Hexagon(HexagonReg::R(n))))
                .collect(),
            Guest::Ebpf => (0..6)
                .map(|n| VReg::Arch(ArchReg::Ebpf(EbpfReg::R(n))))
                .collect(),
        }
    }

    /// Register that holds the address of the data.
    pub(super) fn base(self) -> VReg {
        VReg::Arch(match self {
            Guest::X86 => ArchReg::X86(X86Reg::R12),
            Guest::Aarch64 => ArchReg::Arm(ArmReg::X(19)),
            Guest::RiscV => ArchReg::RiscV(RiscVReg::X(18)),
            Guest::Hexagon => ArchReg::Hexagon(HexagonReg::R(16)),
            Guest::Ebpf => ArchReg::Ebpf(EbpfReg::R(6)),
        })
    }

    /// Registers that only the counted loops write.
    pub(super) fn counters(self) -> [VReg; 2] {
        let register = |index: u8| {
            VReg::Arch(match self {
                Guest::X86 => ArchReg::X86([X86Reg::R13, X86Reg::R14][index as usize]),
                Guest::Aarch64 => ArchReg::Arm(ArmReg::X(20 + index)),
                Guest::RiscV => ArchReg::RiscV(RiscVReg::X(19 + index)),
                Guest::Hexagon => ArchReg::Hexagon(HexagonReg::R(17 + index)),
                Guest::Ebpf => ArchReg::Ebpf(EbpfReg::R(7 + index)),
            })
        };
        [register(0), register(1)]
    }

    /// Whether the status flags are architectural state of the guest.
    pub(super) fn has_status_flags(self) -> bool {
        matches!(self, Guest::X86 | Guest::Aarch64)
    }

    fn widths(self) -> &'static [OpWidth] {
        match self {
            Guest::X86 => &[OpWidth::W8, OpWidth::W16, OpWidth::W32, OpWidth::W64],
            Guest::Hexagon => &[OpWidth::W32],
            _ => &[OpWidth::W32, OpWidth::W64],
        }
    }
}

/// Attributes and content of a program that a test selects.
#[derive(Clone, Copy, Debug)]
pub(super) struct Shape {
    pub(super) guest: Guest,
    pub(super) precise_memory_exits: bool,
    pub(super) yield_backward_edges: bool,
}

struct Generator<'a> {
    random: &'a mut Random,
    shape: Shape,
    pool: Vec<VReg>,
    next_virtual: u32,
    /// Virtual registers of the current block, usable until its end.
    defined: Vec<VReg>,
    /// Virtual registers that the entry block defines for the whole function.
    global: Vec<VReg>,
    /// Operations of any block that a later instruction may repeat.
    history: Vec<OpKind>,
    ops: Vec<SmirOp>,
    pc: u64,
}

impl Generator<'_> {
    fn push(&mut self, kind: OpKind) {
        let counters = self.shape.guest.counters();
        let is_repeatable =
            |register: &VReg| !matches!(register, VReg::Virtual(_)) && !counters.contains(register);
        if kind.dests().iter().all(is_repeatable) && kind.source_vregs().iter().all(is_repeatable) {
            self.history.push(kind.clone());
        }
        let id = OpId(self.ops.len() as u16);
        self.ops.push(SmirOp::new(id, self.pc, kind));
    }

    /// Repeat an earlier operation that `wanted` accepts. Compiled code
    /// computes the same values and conditions again in other blocks.
    fn repeat(&mut self, wanted: fn(&OpKind) -> bool) -> bool {
        if self.history.is_empty() {
            return false;
        }
        let kind = self.history[self.random.below(self.history.len())].clone();
        let repeats = wanted(&kind);
        if repeats {
            let id = OpId(self.ops.len() as u16);
            self.ops.push(SmirOp::new(id, self.pc, kind));
        }
        repeats
    }

    fn fresh(&mut self) -> VReg {
        self.next_virtual += 1;
        VReg::virt(self.next_virtual)
    }

    fn source(&mut self) -> VReg {
        if !self.defined.is_empty() && self.random.percent(35) {
            return self.random.pick(&self.defined);
        }
        if !self.global.is_empty() && self.random.percent(5) {
            return self.random.pick(&self.global);
        }
        if self.shape.guest == Guest::Aarch64 && self.random.percent(4) {
            return VReg::Arch(ArchReg::Arm(ArmReg::Nzcv));
        }
        if self.random.percent(3) {
            return VReg::Imm(self.random.immediate());
        }
        self.random.pick(&self.pool)
    }

    /// A source register other than an immediate.
    fn register(&mut self) -> VReg {
        loop {
            let source = self.source();
            if !matches!(source, VReg::Imm(_)) {
                return source;
            }
        }
    }

    fn operand(&mut self) -> SrcOperand {
        if self.random.percent(45) {
            return SrcOperand::Imm(self.random.immediate());
        }
        if self.shape.guest == Guest::Aarch64 && self.random.percent(8) {
            return self.modified_register();
        }
        // RISC-V has no such operand, but the last pass makes some.
        let has_shifts = matches!(self.shape.guest, Guest::Aarch64 | Guest::RiscV);
        if has_shifts && self.random.percent(10) {
            return SrcOperand::Shifted {
                reg: self.register(),
                shift: self
                    .random
                    .pick(&[ShiftOp::Lsl, ShiftOp::Lsr, ShiftOp::Asr]),
                amount: self.random.below(32) as u8,
            };
        }
        SrcOperand::Reg(self.register())
    }

    /// A destination, which becomes readable through [`Generator::define`].
    fn destination(&mut self) -> VReg {
        if self.random.percent(35) {
            self.fresh()
        } else {
            self.random.pick(&self.pool)
        }
    }

    fn define(&mut self, register: VReg) {
        if register.is_virtual() {
            self.defined.push(register);
        }
    }

    fn width(&mut self) -> OpWidth {
        self.random.pick(self.shape.guest.widths())
    }

    fn flags(&mut self) -> FlagUpdate {
        if !self.shape.guest.has_status_flags() || self.random.percent(50) {
            FlagUpdate::None
        } else {
            FlagUpdate::All
        }
    }

    fn condition(&mut self) -> Condition {
        use Condition::*;
        let shared = [
            Eq, Ne, Ult, Ule, Ugt, Uge, Slt, Sle, Sgt, Sge, Negative, Positive, Overflow,
            NoOverflow,
        ];
        if self.shape.guest == Guest::X86 && self.random.percent(10) {
            return self.random.pick(&[Parity, NoParity]);
        }
        self.random.pick(&shared)
    }

    /// An address that the instruction computes in virtual registers, as the
    /// AArch64 lifter does for an index register and a pre-indexed base.
    fn computed_address(&mut self) -> Address {
        let base = self.shape.guest.base();
        let flags = FlagUpdate::None;
        let sum = self.fresh();
        let addend = if self.random.percent(40) {
            SrcOperand::Imm(self.random.below(DATA_SIZE / 2) as i64)
        } else {
            let index = self.random.pick(&self.pool);
            self.push(OpKind::And {
                dst: index,
                src1: index,
                src2: SrcOperand::Imm(0x1f),
                width: OpWidth::W64,
                flags,
            });
            self.pc += 4;
            let (extended, shifted) = (self.fresh(), self.fresh());
            let from_width = self.random.pick(&[OpWidth::W32, OpWidth::W64]);
            self.push(OpKind::ZeroExtend {
                dst: extended,
                src: index,
                from_width,
                to_width: OpWidth::W64,
            });
            let shift = self.random.below(4) as i64;
            if shift == 0 {
                SrcOperand::Reg(extended)
            } else {
                self.push(OpKind::Shl {
                    dst: shifted,
                    src: extended,
                    amount: SrcOperand::Imm(shift),
                    width: OpWidth::W64,
                    flags,
                });
                SrcOperand::Reg(shifted)
            }
        };
        self.push(OpKind::Add {
            dst: sum,
            src1: base,
            src2: addend,
            width: OpWidth::W64,
            flags,
        });
        if self.random.percent(50) {
            return Address::Direct(sum);
        }
        Address::BaseOffset {
            base: sum,
            offset: self.random.below(DATA_SIZE / 8) as i64,
            disp_size: DispSize::Auto,
        }
    }

    fn address(&mut self, width: MemWidth) -> Address {
        if self.shape.guest == Guest::Aarch64 && self.random.percent(30) {
            return self.computed_address();
        }
        let base = self.shape.guest.base();
        // A few accesses fault, before or behind the data.
        let limit = if self.random.percent(6) {
            2 * DATA_SIZE
        } else {
            DATA_SIZE - width.bytes() as usize
        };
        match self.random.below(4) {
            0 => Address::Direct(base),
            1 if self.shape.guest != Guest::Hexagon => Address::Absolute(
                DATA + self.random.below(DATA_SIZE - width.bytes() as usize) as u64,
            ),
            _ => Address::BaseOffset {
                base,
                offset: self.random.below(limit) as i64,
                disp_size: DispSize::Auto,
            },
        }
    }

    fn compare(&mut self) {
        let is_compare = |kind: &OpKind| {
            matches!(
                kind,
                OpKind::Cmp { .. } | OpKind::Cmn { .. } | OpKind::Test { .. }
            )
        };
        if self.random.percent(35) && (0..8).any(|_| self.repeat(is_compare)) {
            return;
        }
        let (src1, src2, width) = (self.register(), self.operand(), self.width());
        let kind = match self.random.below(5) {
            0 => OpKind::Test { src1, src2, width },
            1 if self.shape.guest == Guest::Aarch64 => OpKind::Cmn { src1, src2, width },
            _ => OpKind::Cmp { src1, src2, width },
        };
        self.push(kind);
    }

    /// One operation that defines `dst` from random operands.
    fn arithmetic(&mut self, dst: VReg) {
        let width = self.width();
        let flags = self.flags();
        let (src1, src2) = (self.source(), self.operand());
        let guest = self.shape.guest;
        let x86 = guest == Guest::X86;
        let kind = match self.random.below(34) {
            0..=3 => OpKind::Mov {
                dst,
                src: src2,
                width,
            },
            4..=6 => OpKind::Mov {
                dst,
                src: SrcOperand::Reg(self.register()),
                width: if guest == Guest::Hexagon {
                    OpWidth::W32
                } else {
                    OpWidth::W64
                },
            },
            7..=9 => OpKind::Add {
                dst,
                src1,
                src2,
                width,
                flags,
            },
            10..=11 => OpKind::Sub {
                dst,
                src1,
                src2,
                width,
                flags,
            },
            12 => OpKind::And {
                dst,
                src1,
                src2,
                width,
                flags,
            },
            13 => OpKind::Or {
                dst,
                src1,
                src2,
                width,
                flags,
            },
            14 => OpKind::Xor {
                dst,
                src1,
                src2,
                width,
                flags,
            },
            15 => OpKind::AndNot {
                dst,
                src1,
                src2,
                width,
                flags,
            },
            16..=18 => {
                let src = self.register();
                let amount = if self.random.percent(70) {
                    SrcOperand::Imm(self.random.below(64) as i64)
                } else {
                    SrcOperand::Reg(self.register())
                };
                match self.random.below(5) {
                    0 | 1 => OpKind::Shl {
                        dst,
                        src,
                        amount,
                        width,
                        flags,
                    },
                    2 => OpKind::Shr {
                        dst,
                        src,
                        amount,
                        width,
                        flags,
                    },
                    3 => OpKind::Sar {
                        dst,
                        src,
                        amount,
                        width,
                        flags,
                    },
                    _ => OpKind::Ror {
                        dst,
                        src,
                        amount,
                        width,
                        flags,
                    },
                }
            }
            19..=20 => {
                let from_width = self.random.pick(&[OpWidth::W8, OpWidth::W16, OpWidth::W32]);
                let to_width = if from_width == OpWidth::W32 || self.random.percent(50) {
                    OpWidth::W64
                } else {
                    OpWidth::W32
                };
                let src = self.register();
                if self.random.percent(50) {
                    OpKind::ZeroExtend {
                        dst,
                        src,
                        from_width,
                        to_width,
                    }
                } else {
                    OpKind::SignExtend {
                        dst,
                        src,
                        from_width,
                        to_width,
                    }
                }
            }
            21 => OpKind::MulU {
                dst_lo: dst,
                dst_hi: None,
                src1: self.register(),
                src2,
                width,
                flags,
            },
            22 if !x86 => OpKind::DivU {
                quot: dst,
                rem: None,
                src1: self.register(),
                src2: SrcOperand::Imm(1 + self.random.below(100) as i64),
                width,
                flags: FlagUpdate::None,
            },
            23 => OpKind::Not {
                dst,
                src: self.register(),
                width,
            },
            24 => OpKind::Neg {
                dst,
                src: self.register(),
                width,
                flags,
            },
            25 if x86 => {
                let src = self.register();
                if self.random.percent(50) {
                    OpKind::Inc {
                        dst,
                        src,
                        width,
                        flags,
                    }
                } else {
                    OpKind::Dec {
                        dst,
                        src,
                        width,
                        flags,
                    }
                }
            }
            26 => OpKind::Adc {
                dst,
                src1,
                src2,
                width,
                flags,
            },
            27 => OpKind::Sbb {
                dst,
                src1,
                src2,
                width,
                flags,
            },
            28 if x86 => OpKind::CMove {
                dst: self.random.pick(&self.pool),
                src: self.register(),
                cond: self.condition(),
                width: self.random.pick(&[OpWidth::W32, OpWidth::W64]),
            },
            29 => OpKind::SetCC {
                dst,
                cond: self.condition(),
                width: if x86 { OpWidth::W8 } else { width },
            },
            30 => OpKind::Select {
                dst,
                cond: self.register(),
                src_true: self.register(),
                src_false: self.source(),
                width,
            },
            31 => OpKind::Bswap {
                dst,
                src: self.register(),
                width: self.random.pick(&[OpWidth::W32, OpWidth::W64]),
            },
            32 => OpKind::Lea {
                dst,
                addr: Address::BaseOffset {
                    base: self.register(),
                    offset: self.random.immediate() as i32 as i64,
                    disp_size: DispSize::Auto,
                },
            },
            _ => OpKind::Popcnt {
                dst,
                src: self.register(),
                width: self.random.pick(&[OpWidth::W32, OpWidth::W64]),
            },
        };
        let defined = kind.dests();
        self.push(kind);
        defined.into_iter().for_each(|dst| self.define(dst));
    }

    /// A load that keeps the value of a register, or a zero in a temporary,
    /// when its condition is false.
    fn predicated_load(&mut self, width: MemWidth, signed: SignExtend) {
        let (cond, addr) = (self.register(), self.address(width));
        let mut dst = self.random.pick(&self.pool);
        if self.random.percent(50) {
            dst = self.fresh();
            self.push(OpKind::Mov {
                dst,
                src: SrcOperand::Imm(0),
                width: OpWidth::W64,
            });
        }
        self.push(OpKind::PredLoad {
            dst,
            cond,
            addr,
            width,
            signed,
        });
        self.define(dst);
    }

    /// One guest instruction: an address-independent computation, a memory
    /// access or an update of the flags, with one to three operations.
    fn instruction(&mut self) {
        if self.random.percent(20) && self.repeat(|_| true) {
            self.pc += 4;
            return;
        }
        if self.random.percent(25) {
            self.rare();
            self.pc += 4;
            return;
        }
        let flags = self.shape.guest.has_status_flags();
        match self.random.below(20) {
            0..=1 => {
                let width =
                    self.random
                        .pick(&[MemWidth::B1, MemWidth::B2, MemWidth::B4, MemWidth::B8]);
                let sign = self.random.pick(&[SignExtend::Zero, SignExtend::Sign]);
                if self.random.percent(25) {
                    self.predicated_load(width, sign);
                    self.pc += 4;
                    return;
                }
                let (dst, addr) = (self.destination(), self.address(width));
                self.push(OpKind::Load {
                    dst,
                    addr,
                    width,
                    sign,
                });
                self.define(dst);
            }
            2..=3 => {
                let width =
                    self.random
                        .pick(&[MemWidth::B1, MemWidth::B2, MemWidth::B4, MemWidth::B8]);
                let (src, addr) = (self.register(), self.address(width));
                self.push(OpKind::Store { src, addr, width });
            }
            4 if flags => self.compare(),
            5 if self.shape.guest == Guest::X86 => {
                let value = self.random.percent(50);
                let kind = if self.random.percent(30) {
                    OpKind::CmcCF
                } else {
                    OpKind::SetCF { value }
                };
                self.push(kind);
            }
            5 if self.shape.guest == Guest::Aarch64 => {
                // MSR NZCV and the reads that the lifter emits for MRS.
                let nzcv = VReg::Arch(ArchReg::Arm(ArmReg::Nzcv));
                let src = self.register();
                let narrowed = self.fresh();
                self.push(OpKind::And {
                    dst: narrowed,
                    src1: src,
                    src2: SrcOperand::Imm(0xf000_0000),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.define(narrowed);
                self.push(OpKind::Mov {
                    dst: nzcv,
                    src: SrcOperand::Reg(narrowed),
                    width: OpWidth::W32,
                });
            }
            6 => {
                // A chain through a private temporary, as lifters emit it.
                let temporary = self.fresh();
                self.arithmetic(temporary);
                self.define(temporary);
                let dst = self.destination();
                self.push(OpKind::Mov {
                    dst,
                    src: SrcOperand::Reg(temporary),
                    width: if self.shape.guest == Guest::Hexagon {
                        OpWidth::W32
                    } else {
                        OpWidth::W64
                    },
                });
                self.define(dst);
            }
            7 => {
                // Constant built in two steps.
                let dst = self.random.pick(&self.pool);
                let width = self.random.pick(self.shape.guest.widths());
                let (high, low) = (self.random.immediate(), self.random.immediate());
                self.push(OpKind::Mov {
                    dst,
                    src: SrcOperand::Imm(high),
                    width,
                });
                self.pc += 4;
                self.push(OpKind::Add {
                    dst,
                    src1: dst,
                    src2: SrcOperand::Imm(low),
                    width,
                    flags: FlagUpdate::None,
                });
            }
            _ => {
                let dst = self.destination();
                self.arithmetic(dst);
            }
        }
        self.pc += 4;
    }

    /// Condition value for a branch, computed at the end of the block.
    fn branch_condition(&mut self) -> VReg {
        if self.random.percent(25) {
            return self.register();
        }
        if self.random.percent(70) {
            self.compare();
        }
        let value = self.fresh();
        let cond = self.condition();
        self.push(OpKind::TestCondition { dst: value, cond });
        value
    }

    /// Jump through a table of two blocks, with a small index that often
    /// selects the default block. Both entries can name the same block.
    fn switch(&mut self, targets: [BlockId; 2], default: BlockId) -> Terminator {
        let (index, src1) = (self.fresh(), self.register());
        self.push(OpKind::And {
            dst: index,
            src1,
            src2: SrcOperand::Imm(3),
            width: OpWidth::W32,
            flags: FlagUpdate::None,
        });
        Terminator::Switch {
            index,
            targets: targets.to_vec(),
            default,
        }
    }

    /// Branch back while a counter is not zero.
    fn counted_branch(&mut self, counter: VReg, head: BlockId, exit: BlockId) -> Terminator {
        self.push(OpKind::Sub {
            dst: counter,
            src1: counter,
            src2: SrcOperand::Imm(1),
            width: if self.shape.guest == Guest::Hexagon {
                OpWidth::W32
            } else {
                OpWidth::W64
            },
            flags: FlagUpdate::None,
        });
        Terminator::CondBranch {
            cond: counter,
            true_target: head,
            false_target: exit,
        }
    }
}

/// A random program of `shape`.
pub(super) fn program(random: &mut Random, shape: Shape) -> SmirFunction {
    let count = 1 + random.below(8);
    // The address order differs from the block order, so that branches go
    // backward in the address space without closing a loop.
    let mut addresses: Vec<u64> = (0..count as u64).map(|n| 0x1000 + n * 0x400).collect();
    if random.percent(40) {
        for index in (1..count).rev() {
            addresses.swap(index, random.below(index + 1));
        }
    }

    let mut function = SmirFunction::new(FunctionId(0), BlockId(0), addresses[0]);
    function.attrs.precise_memory_exits = shape.precise_memory_exits;
    function.attrs.yield_backward_edges = shape.yield_backward_edges;
    let mut generator = Generator {
        random,
        shape,
        pool: shape.guest.pool(),
        next_virtual: 0,
        defined: Vec::new(),
        global: Vec::new(),
        history: Vec::new(),
        ops: Vec::new(),
        pc: 0,
    };
    for index in 0..count {
        generator.pc = addresses[index];
        generator.defined.clear();
        for _ in 0..generator.random.below(9) {
            generator.instruction();
        }
        let next = BlockId((index + 1) as u32);
        let any = |random: &mut Random| BlockId(random.below(count) as u32);
        let forward =
            |random: &mut Random| BlockId((index + 1 + random.below(count - index - 1)) as u32);
        let terminator = if index + 1 == count {
            Terminator::Return { values: Vec::new() }
        } else {
            match generator.random.below(11) {
                0 => Terminator::Return { values: Vec::new() },
                10 => {
                    let targets = [forward(generator.random), forward(generator.random)];
                    let default = forward(generator.random);
                    generator.switch(targets, default)
                }
                1..=3 => Terminator::Branch {
                    target: forward(generator.random),
                },
                4..=5 => {
                    let counter = generator.shape.guest.counters()[generator.random.below(2)];
                    let head = BlockId(generator.random.below(index + 1) as u32);
                    generator.counted_branch(counter, head, next)
                }
                kind => {
                    let cond = generator.branch_condition();
                    let true_target = if kind == 6 {
                        any(generator.random)
                    } else {
                        forward(generator.random)
                    };
                    Terminator::CondBranch {
                        cond,
                        true_target,
                        false_target: forward(generator.random),
                    }
                }
            }
        };
        if index == 0 {
            generator.global = generator.defined.clone();
        }
        let mut block = SmirBlock::new(BlockId(index as u32), addresses[index]);
        block.ops = std::mem::take(&mut generator.ops);
        block.set_terminator(terminator);
        function.add_block(block);
    }
    function
}

/// Initial register values: random data, a data pointer and loop counters.
pub(super) fn registers(random: &mut Random, guest: Guest) -> Vec<(VReg, u64)> {
    let mut values: Vec<(VReg, u64)> = guest
        .pool()
        .into_iter()
        .map(|register| (register, random.value()))
        .collect();
    values.push((guest.base(), DATA));
    for counter in guest.counters() {
        values.push((counter, 1 + random.next() % MAX_TRIPS));
    }
    values
}

/// Flags that a comparison of `guest` states covers.
pub(super) fn observed_flags(guest: Guest) -> FlagSet {
    match guest {
        Guest::X86 => FlagSet::ALL_X86,
        Guest::Aarch64 => FlagSet::NZCV,
        _ => FlagSet::EMPTY,
    }
}
