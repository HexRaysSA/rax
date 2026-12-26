//! Comparisons of the local optimizer passes with interpretation.
//!
//! Each case is a short operation sequence that one rule has to match. The
//! sequence runs before and after the pass over boundary operands, and all
//! registers and status flags must agree.

mod absorb;
mod algebra;
mod copies;
mod dense;
mod fields;
mod flags;
mod idioms;
mod merging;
mod mixed;
mod near_misses;
mod temporaries;

use rax_smir::ir::flags::{FlagUpdate, MaterializedFlags};
use rax_smir::ir::memory::FlatMemory;
use rax_smir::ir::ops::{OpKind, SmirOp};
use rax_smir::ir::types::{
    ArchReg, ArmReg, EbpfReg, FunctionId, OpId, OpWidth, RiscVReg, SrcOperand, VReg, X86Reg,
};
use rax_smir::ir::{FunctionBuilder, SmirFunction, Terminator, TrapKind};
use rax_smir::optimize::simplify_scalars_with;

use crate::context::{ExitReason, SmirContext};
use crate::interpret::{BlockResult, SmirInterpreter};

const PC: u64 = 0x1000;

/// Guest whose registers a case uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Guest {
    X86,
    Arm,
    RiscV,
    Ebpf,
}

impl Guest {
    pub(super) const ALL: [Guest; 4] = [Guest::X86, Guest::Arm, Guest::RiscV, Guest::Ebpf];

    /// Register number `index`, up to 7.
    pub(super) fn register(self, index: u8) -> VReg {
        use X86Reg::{R8, R9, Rax, Rbx, Rcx, Rdi, Rdx, Rsi};
        assert!(index < 8);
        VReg::Arch(match self {
            Guest::X86 => ArchReg::X86([Rax, Rbx, Rcx, Rdx, Rsi, Rdi, R8, R9][index as usize]),
            Guest::Arm => ArchReg::Arm(ArmReg::X(index)),
            Guest::RiscV => ArchReg::RiscV(RiscVReg::X(index + 10)),
            Guest::Ebpf => ArchReg::Ebpf(EbpfReg::R(index)),
        })
    }

    pub(super) fn context(self) -> SmirContext {
        match self {
            Guest::X86 => SmirContext::new_x86_64(),
            Guest::Arm => SmirContext::new_aarch64(),
            Guest::RiscV => SmirContext::new_riscv(),
            Guest::Ebpf => SmirContext::new_ebpf(),
        }
    }
}

/// Operands at the boundaries of the 8-, 16-, 32- and 64-bit ranges.
pub(super) const BOUNDARIES: [u64; 20] = [
    0,
    1,
    2,
    0x1f,
    0x20,
    0x3f,
    0x7f,
    0x80,
    0xff,
    0x8000,
    0xffff,
    0x7fff_ffff,
    0x8000_0000,
    0xffff_ffff,
    0x1_0000_0000,
    0x7fff_ffff_ffff_ffff,
    0x8000_0000_0000_0000,
    0xffff_ffff_ffff_fffe,
    u64::MAX,
    0xfedc_ba98_7654_3210,
];

/// Constructors for the operations of a case. `d`, `a` and `b` are register
/// numbers of the guest.
#[derive(Clone, Copy)]
pub(super) struct Ops {
    pub(super) guest: Guest,
    pub(super) width: OpWidth,
}

/// Second operand of a case operation: a register number or an immediate.
pub(super) enum Operand {
    R(u8),
    I(i64),
}

pub(super) use Operand::{I, R};

macro_rules! two_operand_constructors {
    ($($name:ident => $kind:ident),+ $(,)?) => {
        $(pub(super) fn $name(self, d: u8, a: u8, b: Operand) -> OpKind {
            OpKind::$kind {
                dst: self.r(d),
                src1: self.r(a),
                src2: self.operand(b),
                width: self.width,
                flags: FlagUpdate::None,
            }
        })+
    };
}

macro_rules! shift_constructors {
    ($($name:ident => $kind:ident),+ $(,)?) => {
        $(pub(super) fn $name(self, d: u8, a: u8, amount: Operand) -> OpKind {
            OpKind::$kind {
                dst: self.r(d),
                src: self.r(a),
                amount: self.operand(amount),
                width: self.width,
                flags: FlagUpdate::None,
            }
        })+
    };
}

macro_rules! unary_constructors {
    ($($name:ident => $kind:ident),+ $(,)?) => {
        $(pub(super) fn $name(self, d: u8, a: u8) -> OpKind {
            OpKind::$kind {
                dst: self.r(d),
                src: self.r(a),
                width: self.width,
            }
        })+
    };
}

macro_rules! extension_constructors {
    ($($name:ident => $kind:ident),+ $(,)?) => {
        $(pub(super) fn $name(self, d: u8, a: u8, from_width: OpWidth) -> OpKind {
            OpKind::$kind {
                dst: self.r(d),
                src: self.r(a),
                from_width,
                to_width: self.width,
            }
        })+
    };
}

impl Ops {
    pub(super) fn r(self, index: u8) -> VReg {
        self.guest.register(index)
    }

    fn operand(self, operand: Operand) -> SrcOperand {
        match operand {
            R(index) => SrcOperand::Reg(self.r(index)),
            I(value) => SrcOperand::Imm(value),
        }
    }

    /// The same constructors at another width.
    pub(super) fn at(self, width: OpWidth) -> Self {
        Self { width, ..self }
    }

    /// Bits of the operation width.
    pub(super) fn bits(self) -> i64 {
        i64::from(self.width.bits())
    }

    two_operand_constructors! {
        add => Add,
        sub => Sub,
        and => And,
        or => Or,
        xor => Xor,
        and_not => AndNot,
    }
    shift_constructors! {
        shl => Shl,
        shr => Shr,
        sar => Sar,
        rol => Rol,
        ror => Ror,
    }
    unary_constructors! {
        not => Not,
        bswap => Bswap,
        rbit => Rbit,
        clz => Clz,
    }
    extension_constructors! {
        zero_extend => ZeroExtend,
        sign_extend => SignExtend,
    }

    pub(super) fn neg(self, d: u8, a: u8) -> OpKind {
        OpKind::Neg {
            dst: self.r(d),
            src: self.r(a),
            width: self.width,
            flags: FlagUpdate::None,
        }
    }

    pub(super) fn mov(self, d: u8, a: Operand) -> OpKind {
        OpKind::Mov {
            dst: self.r(d),
            src: self.operand(a),
            width: self.width,
        }
    }

    pub(super) fn select(self, d: u8, cond: u8, src_true: u8, src_false: u8) -> OpKind {
        OpKind::Select {
            dst: self.r(d),
            cond: self.r(cond),
            src_true: self.r(src_true),
            src_false: self.r(src_false),
            width: self.width,
        }
    }
}

pub(super) fn function(kinds: &[OpKind]) -> SmirFunction {
    let mut builder = FunctionBuilder::new(FunctionId(0), PC);
    builder.set_terminator(Terminator::Trap {
        kind: TrapKind::Halt,
    });
    let mut function = builder.finish();
    function.blocks[0].ops = kinds
        .iter()
        .enumerate()
        .map(|(index, kind)| SmirOp::new(OpId(index as u16), PC, kind.clone()))
        .collect();
    function
}

/// Final registers and flags of a run.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct State {
    registers: [u64; 8],
    rflags: u64,
}

/// Execute the entry block with registers 0, 1 and 2 set to `inputs`. The
/// other registers hold distinct values.
pub(super) fn execute(guest: Guest, function: &SmirFunction, inputs: [u64; 3]) -> State {
    let mut context = guest.context();
    for index in 0..8u8 {
        let value = inputs
            .get(usize::from(index))
            .copied()
            .unwrap_or(0x0101_0101_0101_0101 * u64::from(index) + 0x8000_0000_8000_0080);
        context.write_vreg(guest.register(index), value);
    }
    context.flags.materialized = MaterializedFlags::from_rflags(0x895);
    context.flags.lazy = None;
    let mut memory = FlatMemory::new(0x100);
    let exit = SmirInterpreter::new().execute_block(&mut context, &mut memory, &function.blocks[0]);
    assert!(
        matches!(exit, BlockResult::Exit(ExitReason::Halt)),
        "{exit:?}"
    );
    context.flags.materialize_all();
    State {
        registers: std::array::from_fn(|index| context.read_vreg(guest.register(index as u8))),
        rflags: context.flags.materialized.to_rflags(),
    }
}

/// Run the pass, compare both forms over boundary operands, and return the
/// optimized operations with the rules that fired.
pub(super) fn simplify_and_compare(
    guest: Guest,
    kinds: &[OpKind],
) -> (Vec<OpKind>, Vec<&'static str>) {
    let original = function(kinds);
    let mut optimized = original.clone();
    let mut rules = Vec::new();
    let changes = simplify_scalars_with(&mut optimized, &mut |rule| rules.push(rule));
    assert_eq!(changes == 0, rules.is_empty());
    let result: Vec<OpKind> = optimized.blocks[0]
        .ops
        .iter()
        .map(|op| op.kind.clone())
        .collect();
    if changes != 0 {
        for (position, &first) in BOUNDARIES.iter().enumerate() {
            for (offset, &second) in BOUNDARIES.iter().enumerate() {
                let third = BOUNDARIES[(position + offset) % BOUNDARIES.len()];
                let inputs = [first, second, third];
                let expected = execute(guest, &original, inputs);
                let actual = execute(guest, &optimized, inputs);
                assert_eq!(
                    actual, expected,
                    "{guest:?} {rules:?} inputs {inputs:x?}\n{kinds:#?}\nbecame\n{result:#?}"
                );
            }
        }
    }
    (result, rules)
}

/// One rule and a sequence that it has to match.
pub(super) type Case = (&'static str, fn(Ops) -> Vec<OpKind>);

/// Check `cases` for each guest and width. The rule must fire for `required`
/// guests; for the others the rewrite only has to be correct.
pub(super) fn check(cases: &[Case], required: &[Guest], widths: &[OpWidth]) {
    let mut unmatched = Vec::new();
    for guest in Guest::ALL {
        for &width in widths {
            for (index, (rule, build)) in cases.iter().enumerate() {
                let kinds = build(Ops { guest, width });
                let (result, rules) = simplify_and_compare(guest, &kinds);
                if required.contains(&guest) && !rules.contains(rule) {
                    unmatched.push(format!(
                        "{guest:?} {width:?} case {index}: {rule} did not match, {rules:?} gave \
                         {result:?}"
                    ));
                }
            }
        }
    }
    assert!(unmatched.is_empty(), "{}", unmatched.join("\n"));
}

pub(super) const ALL_WIDTHS: [OpWidth; 4] = [OpWidth::W8, OpWidth::W16, OpWidth::W32, OpWidth::W64];
pub(super) const WORD_WIDTHS: [OpWidth; 2] = [OpWidth::W32, OpWidth::W64];
