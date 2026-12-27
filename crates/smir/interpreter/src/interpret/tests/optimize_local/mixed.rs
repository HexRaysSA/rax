//! Random straight-line code with status flags, temporaries, bit fields,
//! products, divisions and rotations by registers.
//!
//! [`super::dense`] applies the scalar rules to plain arithmetic. The programs
//! here also run through every pass alone, through both optimization levels and
//! through the second level twice, so that a pass meets what another one left.
//!
//! `RAX_OPT_PROGRAMS` sets the number of programs per guest and `RAX_OPT_SEED`
//! the first seed, as for [`crate::interpret::tests::random`].

use std::collections::BTreeMap;

use rax_smir::ir::SmirFunction;
use rax_smir::ir::flags::{FlagSet, FlagUpdate};
use rax_smir::ir::ops::{OpKind, X86BlsKind, X86CountKind};
use rax_smir::ir::types::{
    Address, Condition, DispSize, ExtendOp, OpWidth, ShiftOp, SrcOperand, VReg,
};
use rax_smir::optimize::{
    OptLevel, RegionContract, optimize_function, pass_names, run_passes, simplify_scalars_with,
};

use super::dense::Random;
use super::{BOUNDARIES, Guest, State, execute, function};

const PROGRAMS: u64 = 1500;
/// A program has at least this many operations.
const OPERATIONS: usize = 18;
/// Registers of the guest that the programs use.
const REGISTERS: u64 = 4;
/// Virtual registers that every second program defines first.
const TEMPORARIES: u64 = 3;

pub(super) fn environment(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

struct Generator {
    random: Random,
    guest: Guest,
    /// Virtual registers of the program. Most rules for x86 and Arm leave an
    /// operation over one alone.
    temporaries: u64,
    /// Whether operations of x86 and Arm set flags, which keeps their form.
    sets_flags: bool,
    /// First result of the last operation, which the next ones often use.
    recent: VReg,
}

impl Generator {
    fn percent(&mut self, probability: u64) -> bool {
        self.random.below(100) < probability
    }

    fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.random.below(items.len() as u64) as usize]
    }

    fn register(&mut self) -> VReg {
        if self.percent(25) {
            return self.recent;
        }
        let index = self.random.below(REGISTERS + self.temporaries);
        if index < REGISTERS {
            self.guest.register(index as u8)
        } else {
            VReg::virt((index - REGISTERS) as u32 + 1)
        }
    }

    fn constant(&mut self) -> i64 {
        match self.random.below(4) {
            0 => self.random.below(5) as i64 - 2,
            1 => 1 << self.random.below(63),
            2 => self.pick(&BOUNDARIES) as i64,
            _ => self.random.mask(),
        }
    }

    fn operand(&mut self, width: OpWidth) -> SrcOperand {
        let choice = self.random.below(10);
        let has_modifiers = self.guest == Guest::Arm && width.bits() >= 32;
        match choice {
            0..=3 => SrcOperand::Imm(self.constant()),
            4 if has_modifiers => SrcOperand::Shifted {
                reg: self.register(),
                shift: self.pick(&[ShiftOp::Lsl, ShiftOp::Lsr, ShiftOp::Asr, ShiftOp::Ror]),
                amount: self.random.below(u64::from(width.bits())) as u8,
            },
            5 if has_modifiers => SrcOperand::Extended {
                reg: self.register(),
                extend: self.pick(&[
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
            },
            _ => SrcOperand::Reg(self.register()),
        }
    }

    fn count(&mut self) -> SrcOperand {
        if self.percent(65) {
            SrcOperand::Imm(self.random.count())
        } else {
            SrcOperand::Reg(self.register())
        }
    }

    fn word(&mut self) -> OpWidth {
        self.pick(&[OpWidth::W32, OpWidth::W64])
    }

    /// RISC-V and eBPF have no status flags, and the flags of a narrow A64
    /// operation do not exist.
    fn flags(&mut self, width: OpWidth) -> FlagUpdate {
        let has_flags = match self.guest {
            Guest::X86 => true,
            Guest::Arm => width.bits() >= 32,
            Guest::RiscV | Guest::Ebpf => false,
        };
        if self.sets_flags && has_flags && self.percent(45) {
            FlagUpdate::All
        } else {
            FlagUpdate::None
        }
    }

    fn condition(&mut self) -> Condition {
        use Condition::*;
        self.pick(&[
            Eq, Ne, Ult, Ule, Ugt, Uge, Slt, Sle, Sgt, Sge, Negative, Positive, Overflow,
            NoOverflow,
        ])
    }

    fn arithmetic(&mut self) -> OpKind {
        let width = self.random.width();
        let flags = self.flags(width);
        let (dst, src1) = (self.register(), self.register());
        let src2 = self.operand(width);
        match self.random.below(10) {
            0 | 1 => OpKind::Add {
                dst,
                src1,
                src2,
                width,
                flags,
            },
            2 | 3 => OpKind::Sub {
                dst,
                src1,
                src2,
                width,
                flags,
            },
            4 => OpKind::And {
                dst,
                src1,
                src2,
                width,
                flags,
            },
            5 => OpKind::Or {
                dst,
                src1,
                src2,
                width,
                flags,
            },
            6 => OpKind::Xor {
                dst,
                src1,
                src2,
                width,
                flags,
            },
            7 => OpKind::AndNot {
                dst,
                src1,
                src2,
                width,
                flags,
            },
            8 => OpKind::Adc {
                dst,
                src1,
                src2,
                width,
                flags,
            },
            _ => OpKind::Sbb {
                dst,
                src1,
                src2,
                width,
                flags,
            },
        }
    }

    fn unary(&mut self) -> OpKind {
        let (dst, src) = (self.register(), self.register());
        let width = self.random.width();
        let flags = self.flags(width);
        match self.random.below(12) {
            0 => OpKind::Neg {
                dst,
                src,
                width,
                flags,
            },
            1 => OpKind::Inc {
                dst,
                src,
                width,
                flags,
            },
            2 => OpKind::Dec {
                dst,
                src,
                width,
                flags,
            },
            3 => OpKind::Not { dst, src, width },
            4 => OpKind::Clz {
                dst,
                src,
                width: self.word(),
            },
            5 => OpKind::Ctz {
                dst,
                src,
                width: self.word(),
            },
            6 => OpKind::Popcnt {
                dst,
                src,
                width: self.word(),
            },
            7 => OpKind::Rbit {
                dst,
                src,
                width: self.word(),
            },
            8 => OpKind::Bswap {
                dst,
                src,
                width: self.word(),
            },
            9 => OpKind::Truncate {
                dst,
                src,
                from_width: OpWidth::W64,
                to_width: self.pick(&[OpWidth::W8, OpWidth::W16, OpWidth::W32]),
            },
            choice => {
                let from_width = self.pick(&[OpWidth::W8, OpWidth::W16, OpWidth::W32]);
                let to_width = if from_width == OpWidth::W32 {
                    OpWidth::W64
                } else {
                    self.word()
                };
                if choice == 10 {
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
        }
    }

    fn shift(&mut self) -> OpKind {
        let (dst, src, amount) = (self.register(), self.register(), self.count());
        let width = self.random.width();
        let flags = self.flags(width);
        match self.random.below(6) {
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
            choice => {
                let flags = if flags == FlagUpdate::None || self.guest != Guest::X86 {
                    FlagUpdate::None
                } else {
                    FlagUpdate::Specific(FlagSet::CF.union(FlagSet::OF))
                };
                if choice == 4 {
                    OpKind::Rol {
                        dst,
                        src,
                        amount,
                        width,
                        flags,
                    }
                } else {
                    OpKind::Ror {
                        dst,
                        src,
                        amount,
                        width,
                        flags,
                    }
                }
            }
        }
    }

    fn bit_field(&mut self) -> OpKind {
        let op_width = self.word();
        let bits = u64::from(op_width.bits());
        let lsb = self.random.below(bits);
        let width_bits = 1 + self.random.below(bits - lsb);
        let (lsb, width_bits) = (lsb as u8, width_bits as u8);
        let (dst, src) = (self.register(), self.register());
        if self.percent(50) {
            OpKind::Bfi {
                dst,
                dst_in: self.register(),
                src,
                lsb,
                width_bits,
                op_width,
            }
        } else {
            OpKind::Bfx {
                dst,
                src,
                lsb,
                width_bits,
                sign_extend: self.percent(50),
                op_width,
            }
        }
    }

    fn product(&mut self) -> OpKind {
        let width = self.word();
        let (dst, src1) = (self.register(), self.register());
        if self.guest != Guest::X86 && self.percent(40) {
            let (acc, src2) = (self.register(), self.register());
            return if self.percent(50) {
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
        let src2 = if self.percent(60) {
            SrcOperand::Imm(self.constant())
        } else {
            SrcOperand::Reg(self.register())
        };
        let high = self.register();
        let dst_hi = (high != dst && self.percent(40)).then_some(high);
        let flags = if self.guest == Guest::X86 {
            self.flags(width)
        } else {
            FlagUpdate::None
        };
        if self.percent(50) {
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

    /// A division by a constant that cannot trap: a zero can for every guest,
    /// and a signed division by -1 for SBPF. x86 has no such form.
    fn division(&mut self) -> OpKind {
        if self.guest == Guest::X86 {
            return self.product();
        }
        let width = self.word();
        let mut divisor = self.constant();
        let bits = divisor as u64 & width.mask();
        if bits == 0 || (self.guest == Guest::Ebpf && bits == width.mask()) {
            divisor = 1 << self.random.below(u64::from(width.bits()) - 1);
        }
        let (quot, src1, src2) = (self.register(), self.register(), SrcOperand::Imm(divisor));
        let remainder = self.register();
        let rem = (remainder != quot && self.percent(40)).then_some(remainder);
        let flags = FlagUpdate::None;
        if self.percent(60) {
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

    fn move_or_address(&mut self) -> OpKind {
        let dst = self.register();
        match self.random.below(6) {
            0 | 1 => OpKind::Mov {
                dst,
                src: SrcOperand::Reg(self.register()),
                width: OpWidth::W64,
            },
            2 => {
                let width = self.random.width();
                OpKind::Mov {
                    dst,
                    src: self.operand(width),
                    width,
                }
            }
            3 => OpKind::Lea {
                dst,
                addr: Address::BaseOffset {
                    base: self.register(),
                    offset: i64::from(self.constant() as i32),
                    disp_size: DispSize::Auto,
                },
            },
            _ => OpKind::Lea {
                dst,
                addr: Address::BaseIndexScale {
                    base: self.percent(80).then(|| self.register()),
                    index: self.register(),
                    scale: self.pick(&[1, 2, 4, 8]),
                    disp: self.constant() as i32,
                    disp_size: DispSize::Auto,
                },
            },
        }
    }

    /// A comparison, often with zero, or a use of the flags.
    fn comparison(&mut self) -> OpKind {
        let width = if self.guest == Guest::X86 {
            self.random.width()
        } else {
            self.word()
        };
        let src1 = self.register();
        match self.random.below(8) {
            0 => OpKind::Cmp {
                src1,
                src2: SrcOperand::Imm(0),
                width,
            },
            1 => OpKind::Test {
                src1,
                src2: SrcOperand::Reg(src1),
                width,
            },
            2 => OpKind::Cmp {
                src1,
                src2: self.operand(width),
                width,
            },
            3 => OpKind::Test {
                src1,
                src2: self.operand(width),
                width,
            },
            4 => OpKind::TestCondition {
                dst: src1,
                cond: self.condition(),
            },
            5 => OpKind::SetCC {
                dst: src1,
                cond: self.condition(),
                width: if self.guest == Guest::X86 {
                    OpWidth::W8
                } else {
                    width
                },
            },
            6 => OpKind::Select {
                dst: src1,
                cond: self.register(),
                src_true: self.register(),
                src_false: self.register(),
                width: self.word(),
            },
            _ => OpKind::CMove {
                dst: src1,
                src: self.register(),
                cond: self.condition(),
                width: self.word(),
            },
        }
    }

    /// An x86 operation that defines only some flags.
    fn partial_flags(&mut self) -> OpKind {
        let width = self.word();
        let (dst, src) = (self.register(), self.register());
        let zero_and_carry = FlagSet::ZF.union(FlagSet::CF);
        match self.random.below(4) {
            0 => OpKind::Bt {
                src,
                index: self.count(),
                width,
            },
            1 => OpKind::X86Bls {
                dst,
                src,
                width,
                kind: self.pick(&[X86BlsKind::Blsr, X86BlsKind::Blsmsk, X86BlsKind::Blsi]),
                flags: FlagUpdate::Specific(zero_and_carry.union(FlagSet::SF).union(FlagSet::OF)),
            },
            2 => OpKind::X86Count {
                dst,
                src,
                width,
                kind: self.pick(&[X86CountKind::Tzcnt, X86CountKind::Lzcnt]),
                flags: FlagUpdate::Specific(zero_and_carry),
            },
            _ => OpKind::Bsf {
                dst,
                src,
                width,
                flags: FlagUpdate::Specific(FlagSet::ZF),
            },
        }
    }

    fn operation(&mut self) -> OpKind {
        match self.random.below(24) {
            0..=6 => self.arithmetic(),
            7..=10 => self.shift(),
            11..=13 => self.unary(),
            14 | 15 => self.bit_field(),
            16 => self.product(),
            17 => self.division(),
            18..=20 => self.move_or_address(),
            21 if self.guest == Guest::X86 => self.partial_flags(),
            _ => self.comparison(),
        }
    }

    fn program(&mut self) -> Vec<OpKind> {
        let mut kinds: Vec<OpKind> = (0..self.temporaries)
            .map(|index| OpKind::Mov {
                dst: VReg::virt(index as u32 + 1),
                src: SrcOperand::Reg(self.guest.register(index as u8)),
                width: OpWidth::W64,
            })
            .collect();
        while kinds.len() < OPERATIONS {
            let kind = self.operation();
            if let Some(&result) = kind.dests().first() {
                self.recent = result;
            }
            let test = self.zero_test(&kind);
            kinds.push(kind);
            kinds.extend(test);
        }
        kinds
    }

    /// A comparison of the result of `kind` with zero for some operations. Often
    /// a condition reads it, and another comparison replaces its flags.
    fn zero_test(&mut self, kind: &OpKind) -> Vec<OpKind> {
        let (src1, width) = match *kind {
            OpKind::Add { dst, width, .. }
            | OpKind::Sub { dst, width, .. }
            | OpKind::And { dst, width, .. }
            | OpKind::Or { dst, width, .. }
            | OpKind::Xor { dst, width, .. } => (dst, width),
            _ => return Vec::new(),
        };
        if self.percent(70) {
            return Vec::new();
        }
        let mut kinds = vec![if self.percent(50) {
            OpKind::Cmp {
                src1,
                src2: SrcOperand::Imm(0),
                width,
            }
        } else {
            OpKind::Test {
                src1,
                src2: SrcOperand::Reg(src1),
                width,
            }
        }];
        if self.percent(70) {
            kinds.push(OpKind::TestCondition {
                dst: self.register(),
                cond: self.condition(),
            });
        }
        if self.percent(70) {
            kinds.push(OpKind::Cmp {
                src1: self.register(),
                src2: SrcOperand::Imm(self.constant()),
                width,
            });
        }
        kinds
    }

    fn inputs(&mut self) -> [u64; 3] {
        std::array::from_fn(|_| match self.random.below(3) {
            0 => self.random.next(),
            _ => self.pick(&BOUNDARIES),
        })
    }
}

/// What the program leaves. The flags of RISC-V and eBPF are private to their
/// lifters.
fn outcome(guest: Guest, program: &SmirFunction, inputs: [u64; 3]) -> State {
    let mut state = execute(guest, program, inputs);
    match guest {
        Guest::X86 => {}
        // The flags that hold N, Z, C and V.
        Guest::Arm => state.rflags &= 0x8c1,
        Guest::RiscV | Guest::Ebpf => state.rflags = 0,
    }
    state
}

/// Inputs for which `transform` changes the result of `kinds`.
fn difference(
    guest: Guest,
    kinds: &[OpKind],
    inputs: &[[u64; 3]],
    transform: &dyn Fn(&mut SmirFunction),
) -> Option<([u64; 3], State, State)> {
    let original = function(kinds);
    let mut optimized = original.clone();
    transform(&mut optimized);
    inputs.iter().find_map(|&inputs| {
        let expected = outcome(guest, &original, inputs);
        let actual = outcome(guest, &optimized, inputs);
        (actual != expected).then_some((inputs, expected, actual))
    })
}

/// Remove operations while the difference remains.
fn minimize(
    guest: Guest,
    kinds: &[OpKind],
    inputs: &[[u64; 3]],
    transform: &dyn Fn(&mut SmirFunction),
) -> Vec<OpKind> {
    let mut smallest = kinds.to_vec();
    let mut index = 0;
    while index < smallest.len() {
        let mut candidate = smallest.clone();
        candidate.remove(index);
        if difference(guest, &candidate, inputs, transform).is_some() {
            smallest = candidate;
            index = 0;
        } else {
            index += 1;
        }
    }
    smallest
}

/// Fail with a reduced program when `transform` changes the result of `kinds`.
pub(super) fn assert_equivalent(
    guest: Guest,
    kinds: &[OpKind],
    inputs: &[[u64; 3]],
    name: &str,
    transform: &dyn Fn(&mut SmirFunction),
) {
    if difference(guest, kinds, inputs, transform).is_none() {
        return;
    }
    let smallest = minimize(guest, kinds, inputs, transform);
    let (inputs, expected, actual) =
        difference(guest, &smallest, inputs, transform).expect("the reduced program differs");
    let mut optimized = function(&smallest);
    transform(&mut optimized);
    let result: Vec<_> = optimized
        .blocks
        .iter()
        .flat_map(|block| block.ops.iter().map(|op| &op.kind))
        .collect();
    panic!(
        "{guest:?} after {name}, inputs {inputs:x?}\nexpected {expected:x?}\nactual   \
         {actual:x?}\n{smallest:#?}\nbecame\n{result:#?}"
    );
}

fn compare_programs(guest: Guest) {
    let first = environment("RAX_OPT_SEED", 0);
    let programs = environment("RAX_OPT_PROGRAMS", PROGRAMS);
    let passes = pass_names();
    let mut fired = BTreeMap::<&'static str, usize>::new();
    for seed in first..first + programs {
        let mut generator = Generator {
            random: Random::new(seed),
            guest,
            temporaries: if seed % 2 == 0 { TEMPORARIES } else { 0 },
            sets_flags: seed % 4 < 2,
            recent: guest.register(0),
        };
        let kinds = generator.program();
        let inputs: Vec<[u64; 3]> = (0..6).map(|_| generator.inputs()).collect();
        let compare = |name: &str, transform: &dyn Fn(&mut SmirFunction)| {
            let name = format!("{name} seed {seed}");
            assert_equivalent(guest, &kinds, &inputs, &name, transform);
        };
        compare("scalar rules", &|function| {
            for _ in 0..3 {
                simplify_scalars_with(function, &mut |_| {});
            }
        });
        for &pass in &passes {
            compare(pass, &|function| {
                run_passes(function, &[pass], &RegionContract::default()).expect("a known pass");
            });
            let changes = run_passes(&mut function(&kinds), &[pass], &RegionContract::default());
            *fired.entry(pass).or_default() += changes.expect("a known pass");
        }
        for level in [OptLevel::O1, OptLevel::O2] {
            compare(&format!("{level:?}"), &|function| {
                optimize_function(function, level);
            });
        }
        compare("O2 twice", &|function| {
            optimize_function(function, OptLevel::O2);
            optimize_function(function, OptLevel::O2);
        });
        simplify_scalars_with(&mut function(&kinds), &mut |rule| {
            *fired.entry(rule).or_default() += 1;
        });
    }
    println!("{guest:?} {fired:#?}");
    let mut expected = vec!["scalar-simplification", "value-numbering"];
    if guest == Guest::RiscV {
        expected.push("absorbed-definitions");
    }
    for pass in expected {
        assert_ne!(fired[pass], 0, "{pass} changed no program");
    }
    let rules = fired.len() - passes.len();
    // The x86 lowerers accept two-address operations only. 1,500 programs apply
    // about 21 different rules for x86 and, depending on the seed, 29 to 41 for
    // the other guests.
    let expected = if guest == Guest::X86 { 15 } else { 20 };
    assert!(rules > expected, "{rules} rules fired");
}

#[test]
fn mixed_x86_code_matches_interpretation() {
    compare_programs(Guest::X86);
}

#[test]
fn mixed_arm_code_matches_interpretation() {
    compare_programs(Guest::Arm);
}

#[test]
fn mixed_riscv_code_matches_interpretation() {
    compare_programs(Guest::RiscV);
}

#[test]
fn mixed_ebpf_code_matches_interpretation() {
    compare_programs(Guest::Ebpf);
}
