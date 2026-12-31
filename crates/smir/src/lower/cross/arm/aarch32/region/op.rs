//! Operations of an AArch32 region.
//!
//! One operation holds the effect of one A32 or T32 instruction after its
//! operands are resolved: a source that names the PC is a constant, a shift
//! amount of zero has been replaced by the shift it encodes, and the rules
//! that depend on the core (interworking, alignment) are explicit. Both host
//! emitters read the same operations, so an operand is decoded in one place.
//!
//! The reference semantics are those of the direct interpreter in
//! `rax-isa-arm`. An instruction that has no operation here is an
//! [`Op::System`], which the runtime executes from its decoding, an
//! [`Op::Raise`], whose exception the runtime raises, or an [`Op::Callout`],
//! which runs in the interpreter.

use super::simd::SimdOp;
use crate::abi::aarch32::links::A32Change;
use crate::abi::aarch32::region::A32NativeState;
use core::mem::offset_of;
use rax_model_arm::aarch32::xscale::XscaleState;
use rax_model_arm::decoder::Condition;

/// Sets of condition flags, with the bit order of NZCV.
pub mod flags {
    use super::Condition;

    pub const N: u8 = 8;
    pub const Z: u8 = 4;
    pub const C: u8 = 2;
    pub const V: u8 = 1;
    pub const ALL: u8 = N | Z | C | V;

    /// The flags a condition tests.
    pub fn read_by(condition: Condition) -> u8 {
        match condition {
            Condition::EQ | Condition::NE => Z,
            Condition::CS | Condition::CC => C,
            Condition::MI | Condition::PL => N,
            Condition::VS | Condition::VC => V,
            Condition::HI | Condition::LS => C | Z,
            Condition::GE | Condition::LT => N | V,
            Condition::GT | Condition::LE => N | Z | V,
            Condition::AL | Condition::NV => 0,
        }
    }
}

/// A source that is a core register (R0-R14) or a constant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Value {
    Reg(u8),
    Const(u32),
}

impl Value {
    /// Whether one of `bits` can be zero in the value.
    pub fn can_clear(self, bits: u32) -> bool {
        match self {
            Value::Reg(_) => bits != 0,
            Value::Const(value) => bits & !value != 0,
        }
    }
}

/// A shift by a constant or register amount. RRX is a separate operand form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShiftKind {
    Lsl,
    Lsr,
    Asr,
    Ror,
}

/// The flexible second operand with the carry its shifter produces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operand2 {
    /// A constant. `carry` is the shifter carry-out, or `None` when the
    /// encoding leaves C unchanged.
    Const { value: u32, carry: Option<bool> },
    /// An unshifted register, which leaves C unchanged.
    Reg(u8),
    /// A register shifted by a constant: 1-31 for LSL and ROR, 1-32 for LSR
    /// and ASR.
    Shift { rm: u8, kind: ShiftKind, amount: u8 },
    /// Rotate right with extend: C enters bit 31 and bit 0 leaves as carry.
    Rrx { rm: u8 },
    /// A register shifted by the low byte of another register.
    ShiftReg { rm: u8, kind: ShiftKind, rs: u8 },
}

/// The operation of a data-processing instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AluKind {
    And,
    Eor,
    Sub,
    Rsb,
    Add,
    Adc,
    Sbc,
    Rsc,
    Orr,
    Mov,
    Bic,
    Mvn,
    Orn,
}

impl AluKind {
    /// Whether the flags come from the shifter carry and leave V unchanged.
    pub fn is_logical(self) -> bool {
        matches!(
            self,
            AluKind::And
                | AluKind::Eor
                | AluKind::Orr
                | AluKind::Mov
                | AluKind::Bic
                | AluKind::Mvn
                | AluKind::Orn
        )
    }

    /// Whether the result depends on the C flag.
    pub fn reads_carry(self) -> bool {
        matches!(self, AluKind::Adc | AluKind::Sbc | AluKind::Rsc)
    }

    /// Whether the first source is unused.
    pub fn is_unary(self) -> bool {
        matches!(self, AluKind::Mov | AluKind::Mvn)
    }
}

/// How a value written to the PC selects the address and the instruction set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PcWrite {
    /// Bit 0 selects T32; the address is the value with bit 0 clear.
    Interwork,
    /// Stay in A32; bits 1:0 are ignored.
    Arm,
    /// Stay in T32; bit 0 is ignored.
    Thumb,
    /// Return from an exception: the SPSR becomes the CPSR, and its T bit
    /// selects the instruction set.
    Return,
}

/// The destination of a data-processing instruction or word load.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dest {
    /// A comparison, which writes only the flags.
    None,
    Reg(u8),
    Pc(PcWrite),
}

/// The accumulator of a 32 by 32 to 64-bit multiply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LongAccumulate {
    None,
    /// RdHi:RdLo.
    Pair,
    /// RdHi and RdLo as two 32-bit addends (UMAAL).
    Halves,
}

/// The shape of a sign or zero extension.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExtendKind {
    Byte,
    Half,
    /// Bytes 0 and 2 to the two halfwords.
    TwoBytes,
}

/// QADD, QSUB, QDADD and QDSUB.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SaturatingKind {
    Add,
    Sub,
    DoubleAdd,
    DoubleSub,
}

/// A signed halfword or word-by-halfword multiply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HalfMultiply {
    /// Halfword by halfword.
    Halves { n_top: bool, m_top: bool },
    /// Bits 47:16 of a word by a halfword.
    Wide { m_top: bool },
}

/// The lane arithmetic of a parallel add or subtract.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParallelMode {
    /// Modular; sets GE.
    Signed,
    /// Modular; sets GE.
    Unsigned,
    SignedSaturating,
    UnsignedSaturating,
    SignedHalving,
    UnsignedHalving,
}

/// The lane layout of a parallel add or subtract.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParallelShape {
    Add16,
    /// Top halfword adds, bottom subtracts, with the halves of Rm exchanged.
    AddSubExchange,
    /// Top halfword subtracts, bottom adds, with the halves of Rm exchanged.
    SubAddExchange,
    Sub16,
    Add8,
    Sub8,
}

/// The offset of a single-register transfer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Offset {
    /// Added to the base, modulo 2^32.
    Const(u32),
    Reg {
        rm: u8,
        /// `None` for an unshifted register.
        shift: Option<(ShiftKind, u8)>,
        /// Rotate right with extend instead of `shift`.
        rrx: bool,
        subtract: bool,
    },
}

/// When the offset applies and whether the base register is written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Index {
    /// Base plus offset, no writeback.
    Offset,
    /// Base plus offset, written back.
    Pre,
    /// Base, with base plus offset written back.
    Post,
}

/// The address of a single-register or dual transfer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Address {
    /// A constant base is a PC-relative access and never writes back.
    pub base: Value,
    pub offset: Offset,
    pub index: Index,
    /// Address bits that must be zero for the inline access. Any other
    /// address takes the slow path, which rotates, splits or faults.
    pub align_mask: u8,
    /// Whether the access has the permissions of User mode although the
    /// current mode is another one.
    pub as_user: bool,
}

/// The size and extension of a single-register load.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadKind {
    Word,
    Half,
    Byte,
    SignedHalf,
    SignedByte,
}

impl LoadKind {
    /// Access size in bytes.
    pub fn size(self) -> u8 {
        match self {
            LoadKind::Word => 4,
            LoadKind::Half | LoadKind::SignedHalf => 2,
            LoadKind::Byte | LoadKind::SignedByte => 1,
        }
    }
}

/// LDM, STM, PUSH and POP. The lowest register uses the lowest address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Multiple {
    pub rn: u8,
    pub list: u16,
    /// From the base to the lowest address transferred.
    pub first: i32,
    /// From the base to the written-back base, or `None` without writeback.
    pub writeback: Option<i32>,
    /// SP and LR in the list are those of User mode (LDM and STM with `^`).
    /// There is no writeback.
    pub user: bool,
}

impl Multiple {
    /// Bytes transferred.
    pub fn size(&self) -> u32 {
        self.list.count_ones() * 4
    }
}

/// The transfer of an exclusive load or store at `rn + offset`. The address
/// must be a multiple of the size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Exclusive {
    pub rt: u8,
    /// The register at the higher address of a doubleword.
    pub rt2: Option<u8>,
    /// Access size in bytes: 1, 2, 4 or 8.
    pub size: u8,
    pub rn: u8,
    pub offset: u32,
    /// The load acquires or the store releases.
    pub ordered: bool,
}

/// Where the code goes on after an instruction that has no native form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CalloutFlow {
    /// The instruction falls through, so the block goes on after it.
    Falls,
    /// The instruction can branch or change the execution state, so the
    /// region ends after it.
    Ends,
}

/// The effect of one instruction.
#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    /// No architectural effect: NOP, IT, the preload hints, and the hints
    /// this model executes as NOP.
    Nop,
    /// DMB, DSB, ISB and SB.
    Barrier,
    Alu {
        kind: AluKind,
        dest: Dest,
        rn: Value,
        operand2: Operand2,
        /// Set N, Z, C and, for arithmetic, V.
        flags: bool,
    },
    /// Replaces the top halfword (MOVT).
    MoveTop {
        rd: u8,
        value: u16,
    },
    /// `rd = ra +/- rn * rm`, or the plain product.
    Multiply {
        rd: u8,
        rn: u8,
        rm: u8,
        ra: Option<u8>,
        subtract: bool,
        /// Set N and Z.
        flags: bool,
    },
    MultiplyLong {
        lo: u8,
        hi: u8,
        rn: u8,
        rm: u8,
        signed: bool,
        accumulate: LongAccumulate,
        /// Set N and Z from the 64-bit result.
        flags: bool,
    },
    /// Division by zero gives zero.
    Divide {
        rd: u8,
        rn: u8,
        rm: u8,
        signed: bool,
    },
    CountLeadingZeros {
        rd: u8,
        rm: u8,
    },
    ReverseBytes {
        rd: u8,
        rm: u8,
    },
    ReverseBytes16 {
        rd: u8,
        rm: u8,
    },
    ReverseBytesSignedHalf {
        rd: u8,
        rm: u8,
    },
    ReverseBits {
        rd: u8,
        rm: u8,
    },
    BitfieldExtract {
        rd: u8,
        rn: u8,
        lsb: u8,
        width: u8,
        signed: bool,
    },
    /// BFI, or BFC when `rn` is `None`.
    BitfieldInsert {
        rd: u8,
        rn: Option<u8>,
        lsb: u8,
        width: u8,
    },
    Extend {
        rd: u8,
        /// The addend, if any.
        rn: Option<u8>,
        rm: u8,
        /// Rotate right by 0, 8, 16 or 24 first.
        rotate: u8,
        kind: ExtendKind,
        signed: bool,
    },
    /// PKHBT (`top_from_shift`) takes the top half from Rm shifted left,
    /// PKHTB the bottom half from Rm shifted right arithmetically (1-32).
    PackHalves {
        rd: u8,
        rn: u8,
        rm: u8,
        shift: u8,
        top_from_shift: bool,
    },
    /// SSAT and USAT to `bits` bits; sets Q.
    Saturate {
        rd: u8,
        rn: u8,
        /// LSL 0-31 or ASR 1-32.
        shift: (ShiftKind, u8),
        bits: u8,
        signed: bool,
    },
    /// SSAT16 and USAT16; sets Q.
    SaturateHalves {
        rd: u8,
        rn: u8,
        bits: u8,
        signed: bool,
    },
    /// QADD and its doubling forms, `rm op rn`; sets Q.
    SaturatingAddSub {
        rd: u8,
        rn: u8,
        rm: u8,
        kind: SaturatingKind,
    },
    /// SMUL, SMLA, SMULW and SMLAW; an accumulate sets Q on overflow.
    MultiplyHalf {
        rd: u8,
        rn: u8,
        rm: u8,
        ra: Option<u8>,
        kind: HalfMultiply,
    },
    /// SMLAL of two halfwords.
    MultiplyHalfLong {
        lo: u8,
        hi: u8,
        rn: u8,
        rm: u8,
        n_top: bool,
        m_top: bool,
    },
    /// SMUAD, SMUSD, SMLAD and SMLSD; sets Q on overflow.
    MultiplyDual {
        rd: u8,
        rn: u8,
        rm: u8,
        ra: Option<u8>,
        exchange: bool,
        subtract: bool,
    },
    /// SMLALD and SMLSLD.
    MultiplyDualLong {
        lo: u8,
        hi: u8,
        rn: u8,
        rm: u8,
        exchange: bool,
        subtract: bool,
    },
    /// SMMUL, SMMLA and SMMLS.
    MultiplyHigh {
        rd: u8,
        rn: u8,
        rm: u8,
        ra: Option<u8>,
        round: bool,
        subtract: bool,
    },
    /// USAD8 and USADA8.
    SumAbsoluteDifferences {
        rd: u8,
        rn: u8,
        rm: u8,
        ra: Option<u8>,
    },
    /// Selects each byte by its GE flag.
    SelectBytes {
        rd: u8,
        rn: u8,
        rm: u8,
    },
    Parallel {
        rd: u8,
        rn: u8,
        rm: u8,
        mode: ParallelMode,
        shape: ParallelShape,
    },
    /// MRS of the CPSR.
    ReadStatus {
        rd: u8,
    },
    /// MSR of the flag bits (NZCVQ) and the GE bits only.
    WriteFlags {
        source: Value,
        nzcvq: bool,
        ge: bool,
    },
    /// CPS and MSR of the control fields of the CPSR. The CPSR bits in
    /// `masks`, which are among A, I and F, take their value from the source,
    /// and NZCVQ and GE do if they are selected. The runtime executes the
    /// instruction if the source differs from the CPSR in a bit of `fixed`,
    /// or if it unmasks a pending interrupt.
    WriteStatus {
        source: Value,
        nzcvq: bool,
        ge: bool,
        masks: u32,
        fixed: u32,
    },
    /// MRS of the SPSR, whose bits outside `readable` read as zero.
    ReadSavedStatus {
        rd: u8,
        readable: u32,
    },
    /// MSR of the bits of the SPSR in `mask`.
    WriteSavedStatus {
        source: Value,
        mask: u32,
    },
    /// MRC of a coprocessor register the region state holds a copy of.
    ReadThreadId {
        rd: u8,
        which: ThreadId,
    },
    /// MCR of such a register.
    WriteThreadId {
        rt: u8,
        which: ThreadId,
    },
    /// MRC of SCTLR.
    ReadSystemControl {
        rd: u8,
    },
    /// MRC or VMRS of a register that only the runtime knows. Without `rd`,
    /// the top four bits become the condition flags.
    ReadSystemRegister {
        rd: Option<u8>,
        source: SystemValue,
    },
    /// MCR of the bits in `mask` to the word at `offset` in the CPU. The others
    /// become zero. The value decides nothing about how code executes.
    WriteSystemRegister {
        rt: u8,
        offset: u32,
        mask: u32,
    },
    /// The same for a register that selects translations. The code goes on with
    /// the translations of the new state, or with those that it has if the
    /// value stays the same. TTBR0 has 64 bits, of which the upper ones become
    /// zero.
    SelectTranslation {
        rt: u8,
        change: A32Change,
        offset: u32,
        mask: u32,
        /// The [target](crate::abi::aarch32::region::a32_jump_target) of the next
        /// instruction.
        next: u64,
    },
    /// MCR or VMSR of a register that decides how code executes. The register at
    /// `offset` in the CPU takes the bits of `rt` in `mask`, keeps its own in
    /// `kept`, and has those in `ones` always. The runtime makes a change. If
    /// the value stays the same, nothing happens.
    KeepSystemRegister {
        rt: u8,
        offset: u32,
        mask: u32,
        ones: u32,
        kept: u32,
    },
    /// MIA, MIAPH and MIAxy: adds a signed product to the accumulator.
    Accumulate {
        accumulator: Accumulator,
        rn: u8,
        rm: u8,
        product: LongProduct,
    },
    /// MRA: `hi:lo` becomes the sign-extended value of the accumulator.
    ReadAccumulator {
        accumulator: Accumulator,
        lo: u8,
        hi: u8,
    },
    /// MAR: the accumulator becomes `hi:lo`, of which acc0 takes 40 bits.
    WriteAccumulator {
        accumulator: Accumulator,
        lo: u8,
        hi: u8,
    },
    Load {
        dest: Dest,
        kind: LoadKind,
        address: Address,
    },
    Store {
        source: Value,
        /// Access size in bytes: 1, 2 or 4.
        size: u8,
        address: Address,
    },
    /// Both words are read before either register is written.
    LoadDual {
        rt: u8,
        rt2: u8,
        address: Address,
    },
    StoreDual {
        rt: u8,
        rt2: u8,
        address: Address,
    },
    /// `pc` is the rule for R15 when it is in the list.
    LoadMultiple {
        transfer: Multiple,
        pc: Option<PcWrite>,
    },
    /// `pc` is the value stored for R15 when it is in the list.
    StoreMultiple {
        transfer: Multiple,
        pc: u32,
    },
    /// LDREX and LDAEX. The load reserves the bytes it reads.
    LoadExclusive(Exclusive),
    /// STREX and STLEX. `rd` is 0 after a store and 1 without a reservation.
    StoreExclusive {
        rd: u8,
        access: Exclusive,
    },
    /// CLREX.
    ClearExclusive,
    /// LDA, which extends with zeros. `rn` must be a multiple of the size.
    LoadAcquire {
        rt: u8,
        rn: u8,
        /// Access size in bytes: 1, 2 or 4.
        size: u8,
    },
    /// STL. `rn` must be a multiple of the size.
    StoreRelease {
        rt: u8,
        rn: u8,
        /// Access size in bytes: 1, 2 or 4.
        size: u8,
    },
    /// SWP and SWPB: `rt` becomes the old value of the memory that `rm` is
    /// stored to.
    Swap {
        rt: u8,
        rm: u8,
        rn: u8,
        /// Access size in bytes: 1 or 4.
        size: u8,
    },
    /// A VFP or Advanced SIMD instruction.
    Simd(SimdOp),
    /// B, BL and BLX (immediate). `link` is the value written to LR.
    Branch {
        target: u32,
        thumb: bool,
        link: Option<u32>,
    },
    /// CBZ and CBNZ.
    CompareBranch {
        rn: u8,
        nonzero: bool,
        target: u32,
    },
    /// BX and BLX (register). The target is read before LR is written.
    BranchRegister {
        target: Value,
        link: Option<u32>,
        write: PcWrite,
    },
    /// The second halfword of a Thumb-1 BL or BLX: branches to LR plus
    /// `offset` and links. `exchange` selects A32.
    BranchLinkSuffix {
        offset: u32,
        link: u32,
        exchange: bool,
    },
    /// TBB and TBH.
    TableBranch {
        base: Value,
        rm: u8,
        half: bool,
        /// The PC the scaled table entry is added to.
        origin: u32,
    },
    /// SVC in User mode. `link` is the
    /// [target](crate::abi::aarch32::region::a32_jump_target) of a return from
    /// it.
    SupervisorCall {
        link: u64,
    },
    /// An instruction of the system level (a transfer of a coprocessor
    /// register, a change of the mode, or an entry to or a return from an
    /// exception) or one with UNPREDICTABLE operands. The runtime executes its
    /// decoding.
    System(CalloutFlow),
    /// An instruction that the CPU does not have or cannot access. The runtime
    /// raises its exception. If the instruction has a condition, the CPU decides
    /// whether a failed one prevents the exception.
    Raise,
    /// The interpreter runs the instruction.
    Callout(CalloutFlow),
}

/// What a system register reads as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SystemValue {
    Constant(u32),
    /// The bits in `mask` of the word at `offset` in the CPU, and those in
    /// `ones`.
    Register {
        offset: u32,
        mask: u32,
        ones: u32,
    },
}

/// A register of the XScale coprocessor 0 that sums products.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Accumulator {
    /// acc0, which has 40 bits.
    Acc0,
    /// One of the 64-bit registers wR0-wR15 of Wireless MMX.
    Data(u8),
}

impl Accumulator {
    /// The offset of its 64 bits in the state. The CPU keeps acc0
    /// sign-extended.
    pub fn offset(self) -> u32 {
        let number = match self {
            Accumulator::Acc0 => 0,
            Accumulator::Data(number) => u32::from(number),
        };
        offset_of!(XscaleState, wr) as u32 + 8 * number
    }
}

/// The value of 64 bits that two core registers contribute to a sum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LongProduct {
    /// The product of the words.
    Words,
    /// The product of the low halves plus that of the high halves.
    Pairs,
    /// The product of one half of each.
    Halves { n_top: bool, m_top: bool },
}

/// Software thread ID registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThreadId {
    /// TPIDRURW.
    ReadWrite,
    /// TPIDRURO.
    ReadOnly,
    /// TPIDRPRW.
    Privileged,
}

impl ThreadId {
    /// The offset of the copy in the region state.
    pub fn state_offset(self) -> u32 {
        match self {
            ThreadId::ReadWrite => A32NativeState::THREAD_ID_OFFSET,
            ThreadId::ReadOnly => A32NativeState::THREAD_ID_OFFSET + 4,
            ThreadId::Privileged => A32NativeState::PRIVILEGED_THREAD_ID_OFFSET,
        }
    }
}

impl Op {
    /// Whether the instruction can leave the straight line. The region
    /// builder ends a block after it.
    pub fn is_control(&self) -> bool {
        match self {
            Op::Alu { dest, .. } | Op::Load { dest, .. } => matches!(dest, Dest::Pc(_)),
            Op::LoadMultiple { pc, .. } => pc.is_some(),
            Op::Branch { .. }
            | Op::CompareBranch { .. }
            | Op::BranchRegister { .. }
            | Op::BranchLinkSuffix { .. }
            | Op::TableBranch { .. }
            | Op::SelectTranslation { .. }
            | Op::SupervisorCall { .. }
            | Op::System(CalloutFlow::Ends)
            | Op::Raise
            | Op::Callout(CalloutFlow::Ends) => true,
            _ => false,
        }
    }

    /// Whether an instruction that [ends its block](Self::is_control) goes on
    /// with the next one unless it leads elsewhere.
    pub fn falls_through(&self) -> bool {
        matches!(
            self,
            Op::CompareBranch { .. } | Op::SelectTranslation { .. }
        )
    }

    /// Whether the instruction ends its block also before the end of an IT block.
    /// Its operation has the state of the IT block for the code after it.
    pub fn splits_it_block(&self) -> bool {
        matches!(
            self,
            Op::SelectTranslation { .. } | Op::SupervisorCall { .. }
        )
    }

    /// Whether the instruction changes the mode or the address translation. Its
    /// code calls the runtime for a change that native code has no
    /// [link](crate::abi::aarch32::links) for.
    pub fn changes_state(&self) -> bool {
        match self {
            Op::Alu { dest, .. } => *dest == Dest::Pc(PcWrite::Return),
            Op::LoadMultiple { pc, .. } => *pc == Some(PcWrite::Return),
            Op::SelectTranslation { .. } | Op::SupervisorCall { .. } => true,
            _ => false,
        }
    }

    /// Whether the runtime or the interpreter always runs the instruction. It
    /// can change any flag.
    pub fn is_served(&self) -> bool {
        matches!(self, Op::System(_) | Op::Raise | Op::Callout(_))
    }

    /// Whether the operation is an exclusive, acquiring or releasing access,
    /// a swap or CLREX.
    pub fn is_synchronization(&self) -> bool {
        matches!(
            self,
            Op::LoadExclusive(_)
                | Op::StoreExclusive { .. }
                | Op::ClearExclusive
                | Op::LoadAcquire { .. }
                | Op::StoreRelease { .. }
                | Op::Swap { .. }
        )
    }

    /// The condition flags the operation reads, besides its condition.
    pub fn flags_read(&self) -> u8 {
        match self {
            Op::Alu {
                kind,
                operand2,
                flags: sets_flags,
                ..
            } => {
                let shifter = match operand2 {
                    Operand2::Rrx { .. } => true,
                    // An amount of zero keeps C.
                    Operand2::ShiftReg { .. } => *sets_flags && kind.is_logical(),
                    _ => false,
                };
                if kind.reads_carry() || shifter {
                    flags::C
                } else {
                    0
                }
            }
            Op::Load { address, .. }
            | Op::Store { address, .. }
            | Op::LoadDual { address, .. }
            | Op::StoreDual { address, .. } => match address.offset {
                Offset::Reg { rrx: true, .. } => flags::C,
                _ => 0,
            },
            Op::ReadStatus { .. } => flags::ALL,
            op if op.is_served() => flags::ALL,
            Op::Simd(op) => op.condition().map_or(0, flags::read_by),
            _ => 0,
        }
    }

    /// The condition flags the operation always writes. An operation that
    /// can write a flag writes at least one unconditionally.
    pub fn flags_written(&self) -> u8 {
        match self {
            Op::Alu {
                kind,
                operand2,
                flags: true,
                ..
            } => {
                let carry = match operand2 {
                    Operand2::Const { carry, .. } => carry.is_some(),
                    Operand2::Reg(_) => false,
                    _ => true,
                };
                match (kind.is_logical(), carry) {
                    (false, _) => flags::ALL,
                    (true, true) => flags::N | flags::Z | flags::C,
                    (true, false) => flags::N | flags::Z,
                }
            }
            Op::Multiply { flags: true, .. } | Op::MultiplyLong { flags: true, .. } => {
                flags::N | flags::Z
            }
            Op::WriteFlags { nzcvq: true, .. } | Op::WriteStatus { nzcvq: true, .. } => flags::ALL,
            Op::ReadSystemRegister { rd: None, .. } => flags::ALL,
            Op::Simd(op) if op.writes_flags() => flags::ALL,
            _ => 0,
        }
    }
}

/// CPSR.IT as an IT instruction sets it: the condition of the next
/// instruction in bits 7:4 and the remaining mask in bits 3:0.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ItState(pub u8);

impl ItState {
    /// The state after an IT instruction (T16 encoding).
    pub fn begin(halfword: u32) -> Self {
        ItState(halfword as u8)
    }

    /// Whether the next instruction is in an IT block.
    pub fn is_active(self) -> bool {
        self.0 & 0xf != 0
    }

    /// Whether the next instruction is the last of an IT block.
    pub fn is_last(self) -> bool {
        self.0 & 0xf == 8
    }

    /// The condition of the next instruction.
    pub fn condition(self) -> Condition {
        Condition::from_bits(self.0 >> 4)
    }

    /// The bits [`A32_IT_STATUS`](crate::abi::aarch32::region::A32_IT_STATUS) of
    /// a CPSR with this state.
    pub fn status(self) -> u32 {
        let bits = u32::from(self.0);
        bits >> 2 << 10 | (bits & 3) << 25
    }

    /// The state in a CPSR.
    pub fn of_status(status: u32) -> Self {
        let upper = status >> 10 & 0x3f;
        let lower = status >> 25 & 3;
        ItState((upper << 2 | lower) as u8)
    }

    /// The state after the next instruction.
    pub fn advance(self) -> Self {
        let mask = self.0 << 1 & 0x1f;
        if mask & 0xf == 0 {
            ItState(0)
        } else {
            ItState(self.0 & 0xe0 | mask)
        }
    }
}

/// One instruction of a block.
#[derive(Clone, Debug, PartialEq)]
pub struct Insn {
    /// Address of the instruction.
    pub pc: u32,
    /// Encoded length in bytes.
    pub size: u8,
    /// CPSR.IT before the instruction, which the emitted code does not keep.
    pub it: ItState,
    /// The condition the instruction executes under, `None` for always. An
    /// IT block's condition is already applied.
    pub condition: Option<Condition>,
    pub op: Op,
}

impl Insn {
    /// Address of the next instruction in memory.
    pub fn next(&self) -> u32 {
        self.pc.wrapping_add(u32::from(self.size))
    }
}
