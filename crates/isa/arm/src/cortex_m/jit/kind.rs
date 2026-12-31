//! The decoded form of an instruction.

use crate::cortex_m::execute::alu::Shift;

/// The instruction set extensions that select encodings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Features {
    /// The Armv7-M Thumb-2 instructions; clear for Armv6-M and Armv8-M
    /// Baseline.
    pub thumb2: bool,
    /// The Armv7E-M DSP instructions.
    pub dsp: bool,
}

/// The operation of a two-operand data-processing instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AluOp {
    And,
    Bic,
    Orr,
    Orn,
    Eor,
    Add,
    Adc,
    Sbc,
    Sub,
    Rsb,
    /// The second operand alone.
    Mov,
    /// The complement of the second operand.
    Mvn,
}

impl AluOp {
    /// Whether the operation sets C from the shifter and leaves V.
    pub fn is_logical(self) -> bool {
        !matches!(
            self,
            AluOp::Add | AluOp::Adc | AluOp::Sbc | AluOp::Sub | AluOp::Rsb
        )
    }

    /// Whether the operation reads APSR.C.
    pub fn reads_carry(self) -> bool {
        matches!(self, AluOp::Adc | AluOp::Sbc)
    }
}

/// The second operand of a data-processing instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Operand {
    /// An immediate and the carry out of its expansion (`None` leaves APSR.C).
    Imm { value: u32, carry: Option<bool> },
    /// A register shifted by an immediate amount.
    Reg { m: u8, shift: Shift, amount: u8 },
}

/// The address of a data access.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Addr {
    /// A PC-relative address.
    Const(u32),
    /// `R[n] + offset`.
    Offset { n: u8, offset: i32 },
    /// `R[n] + (R[m] << shift)`.
    Index { n: u8, m: u8, shift: u8 },
}

/// A base register update: `R[n] += delta`, after the access.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Writeback {
    pub n: u8,
    pub delta: i32,
}

/// Whether two 32-bit multiply operands are accumulated and how.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LongAcc {
    /// The product alone.
    None,
    /// `RdHi:RdLo` as one 64-bit accumulator.
    Pair,
    /// `RdHi` and `RdLo` as two 32-bit accumulators (UMAAL).
    Halves,
}

/// The halfword products of the DSP multiplies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HalfProduct {
    /// One halfword of each operand: `(top half of Rn, top half of Rm)`.
    Single { n_top: bool, m_top: bool },
    /// Both halfword products, added or subtracted; `exchange` swaps the
    /// halfwords of Rm.
    Dual { subtract: bool, exchange: bool },
}

/// The lane operation of the parallel additions and subtractions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Parallel {
    pub signed: bool,
    /// The A5.3.13 `op1` field: ADD8, ADD16, ASX, SUB8, SUB16, SAX.
    pub op: u8,
    /// 0 modular (sets GE), 1 saturating, 2 halving.
    pub kind: u8,
}

/// A single-operand bit or byte rearrangement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Unary {
    Rev,
    Rev16,
    Revsh,
    Rbit,
    Clz,
}

/// The extracted field of an extend instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Extend {
    Byte,
    Half,
    /// Two bytes into two halfwords.
    DualByte,
}

/// A special register that MRS reads or MSR writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Special {
    /// The xPSR views: `apsr` selects the flags, `ipsr` the exception number.
    Psr {
        apsr: bool,
        ipsr: bool,
    },
    Msp,
    Psp,
    Primask,
    Basepri,
    /// BASEPRI for writes that can only raise the execution priority.
    BasepriMax,
    Faultmask,
    Control,
    /// Reads as zero, ignores writes.
    Zero,
}

/// Why an instruction leaves the region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Exit {
    /// UNDEFINED, UNPREDICTABLE, or for a missing coprocessor.
    Undefined,
    /// SVC enters an exception.
    Supervisor,
    /// BKPT stops or enters an exception.
    Breakpoint,
    /// WFI puts the processor to sleep.
    Sleep,
    /// The access of an instruction that [`Kind::is_misaligned`]. The decoder
    /// gives its kind.
    Unaligned,
}

/// A decoded instruction. Register fields 0 to 14 are general registers; the
/// PC never appears as a source, because its value is a constant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Nop,
    Yield,
    /// SEV sets the event register.
    SendEvent,
    /// WFE clears the event register, or waits if it is clear.
    WaitForEvent,
    /// DSB and DMB.
    Barrier,
    /// ISB, after which the processor executes the code that others wrote
    /// before it.
    InstructionBarrier,
    /// IT: the instruction only selects the conditions of the next ones.
    It(u8),
    /// `d` receives a constant (ADR, MOVW, a PC-relative ADD).
    Const {
        d: u8,
        value: u32,
    },
    Movt {
        d: u8,
        imm16: u16,
    },
    /// `d` is `None` for the compare and test forms. `n` is unused by
    /// [`AluOp::Mov`] and [`AluOp::Mvn`].
    Alu {
        op: AluOp,
        d: Option<u8>,
        n: u8,
        operand: Operand,
        s: bool,
    },
    ShiftReg {
        shift: Shift,
        d: u8,
        n: u8,
        m: u8,
        s: bool,
    },
    /// The 32-bit product; `s` sets N and Z only.
    Mul {
        d: u8,
        n: u8,
        m: u8,
        s: bool,
    },
    MulAcc {
        d: u8,
        n: u8,
        m: u8,
        a: u8,
        subtract: bool,
    },
    LongMul {
        lo: u8,
        hi: u8,
        n: u8,
        m: u8,
        signed: bool,
        acc: LongAcc,
    },
    Div {
        d: u8,
        n: u8,
        m: u8,
        signed: bool,
    },
    BitField {
        d: u8,
        n: u8,
        lsb: u8,
        width: u8,
        signed: bool,
    },
    /// `n` is `None` for BFC.
    BitInsert {
        d: u8,
        n: Option<u8>,
        lsb: u8,
        width: u8,
    },
    /// `n` is the register the extended value is added to.
    Extend {
        d: u8,
        n: Option<u8>,
        m: u8,
        rotate: u8,
        what: Extend,
        signed: bool,
    },
    Unary {
        d: u8,
        m: u8,
        op: Unary,
    },
    /// SSAT and USAT of a shifted register to `bits` bits.
    Saturate {
        d: u8,
        n: u8,
        shift: Shift,
        amount: u8,
        signed: bool,
        bits: u8,
    },
    Saturate16 {
        d: u8,
        n: u8,
        signed: bool,
        bits: u8,
    },
    /// QADD, QSUB, QDADD, QDSUB.
    SaturatingAdd {
        d: u8,
        n: u8,
        m: u8,
        double: bool,
        subtract: bool,
    },
    Parallel {
        d: u8,
        n: u8,
        m: u8,
        op: Parallel,
    },
    Select {
        d: u8,
        n: u8,
        m: u8,
    },
    /// PKHBT (`tb` clear) and PKHTB.
    Pack {
        d: u8,
        n: u8,
        m: u8,
        shift: Shift,
        amount: u8,
        tb: bool,
    },
    /// The 32-bit halfword multiplies; `a` is the accumulator.
    HalfMul {
        d: u8,
        n: u8,
        m: u8,
        a: Option<u8>,
        product: HalfProduct,
    },
    /// The halfword multiplies with a 64-bit accumulator.
    HalfMulLong {
        lo: u8,
        hi: u8,
        n: u8,
        m: u8,
        product: HalfProduct,
    },
    /// SMLAW, SMULW.
    WideMul {
        d: u8,
        n: u8,
        m: u8,
        a: Option<u8>,
        m_top: bool,
    },
    /// SMMLA, SMMLS, SMMUL.
    HighMul {
        d: u8,
        n: u8,
        m: u8,
        a: Option<u8>,
        subtract: bool,
        round: bool,
    },
    /// USAD8, USADA8.
    AbsDiffSum {
        d: u8,
        n: u8,
        m: u8,
        a: Option<u8>,
    },
    Load {
        t: u8,
        addr: Addr,
        size: u8,
        signed: bool,
        writeback: Option<Writeback>,
    },
    Store {
        t: u8,
        addr: Addr,
        size: u8,
        writeback: Option<Writeback>,
    },
    /// LDR to the PC, with the interworking rules of BX.
    LoadPc {
        addr: Addr,
        writeback: Option<Writeback>,
    },
    /// LDRD. Both words must be word-aligned.
    LoadDual {
        t: u8,
        t2: u8,
        addr: Addr,
        writeback: Option<Writeback>,
    },
    StoreDual {
        t: u8,
        t2: u8,
        addr: Addr,
        writeback: Option<Writeback>,
    },
    /// Ascending words from `R[n] + start`. Bit 15 of `list` loads the PC.
    LoadMulti {
        n: u8,
        list: u16,
        start: i32,
        writeback: Option<i32>,
    },
    StoreMulti {
        n: u8,
        list: u16,
        start: i32,
        writeback: Option<i32>,
    },
    LoadExclusive {
        t: u8,
        n: u8,
        offset: u16,
        size: u8,
    },
    StoreExclusive {
        d: u8,
        t: u8,
        n: u8,
        offset: u16,
        size: u8,
    },
    ClearExclusive,
    Mrs {
        d: u8,
        from: Special,
    },
    /// `ge` and `nzcvq` select the APSR fields.
    MsrApsr {
        n: u8,
        nzcvq: bool,
        ge: bool,
    },
    Msr {
        n: u8,
        to: Special,
    },
    /// CPSID (`disable`) and CPSIE of PRIMASK, FAULTMASK or both.
    Cps {
        disable: bool,
        primask: bool,
        faultmask: bool,
    },
    Branch {
        target: u32,
    },
    BranchCond {
        cond: u8,
        target: u32,
    },
    BranchLink {
        target: u32,
    },
    CompareBranch {
        n: u8,
        nonzero: bool,
        target: u32,
    },
    /// BX and BLX (register). `m` is `None` for the PC, which clears EPSR.T.
    BranchExchange {
        m: Option<u8>,
        link: bool,
    },
    /// A PC write without interworking: `R[m] + offset`.
    BranchRegister {
        m: u8,
        offset: u32,
    },
    /// TBB, TBH. `n` is `None` for the PC.
    TableBranch {
        n: Option<u8>,
        m: u8,
        halfwords: bool,
    },
    Exit(Exit),
}

impl Kind {
    /// Whether the instruction can lower the execution priority below that of
    /// a pending exception. MSR can only set FAULTMASK.
    pub fn can_unmask(&self) -> bool {
        matches!(
            self,
            Kind::Msr {
                to: Special::Primask | Special::Basepri,
                ..
            } | Kind::Cps { disable: false, .. }
        )
    }

    /// Whether the instruction never completes because of its constant address,
    /// which is not a multiple of the access size. A load of the PC is
    /// UNPREDICTABLE then. `traps` is CCR.UNALIGN_TRP, with which other
    /// accesses fault.
    pub fn is_misaligned(&self, traps: bool) -> bool {
        match *self {
            Kind::Load {
                addr: Addr::Const(address),
                size,
                ..
            } => traps && address & (u32::from(size) - 1) != 0,
            Kind::LoadPc {
                addr: Addr::Const(address),
                ..
            } => address & 3 != 0,
            _ => false,
        }
    }
}

/// One instruction of a region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Decoded {
    pub kind: Kind,
    /// Whether the encoding has two halfwords.
    pub wide: bool,
    /// The halfword, or `hw1 << 16 | hw2`.
    pub insn: u32,
}
