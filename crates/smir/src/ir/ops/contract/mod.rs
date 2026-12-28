//! An operation has one rule for operand validation, ordered register
//! accesses, implicit state, effects and generic native eligibility. The
//! exhaustive dispatch below only partitions the enum. The rules are in the
//! family modules. Host admission still owns encoding and runtime constraints.

use super::*;
use crate::ir::flags::{FlagSet, FlagState};
use rax_model_arm::aarch64::pauth_instruction::PauthInstruction;

mod alu;
mod floating;
mod guest;
mod memory;
mod operands;
mod packed;
mod system;
mod vector;
use operands::*;
pub(crate) use operands::{address, integer};

/// Memory accesses include reads that can fault even with a dead result.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
enum Memory {
    #[default]
    None,
    Read,
    Write,
    ReadWrite,
}

impl Memory {
    fn from_access(read: bool, write: bool) -> Self {
        match (read, write) {
            (false, false) => Self::None,
            (true, false) => Self::Read,
            (false, true) => Self::Write,
            (true, true) => Self::ReadWrite,
        }
    }
}

/// May-writes and unconditional definitions differ for operations that can
/// preserve incoming flags, leave them undefined or fault before publication.
#[derive(Clone, Copy, Default)]
pub(crate) struct Contract {
    pub(crate) candidate: bool,
    pub(crate) valid: bool,
    memory: Memory,
    pub(crate) output_width: Option<OpWidth>,
    pub(crate) conditional: bool,
    exit: Option<bool>,
    pub(crate) read: FlagSet,
    pub(crate) written: FlagSet,
    pub(crate) must_write: FlagSet,
    observable: bool,
    packet: bool,
    pub(super) clocks: Option<rax_model_hexagon::clocks::Profile>,
    fp: bool,
    hexagon_fp: bool,
}

impl Contract {
    /// Width of the register result, including zero extension. Absent for
    /// operations without a single known result width.
    fn width(mut self, width: OpWidth) -> Self {
        self.output_width = Some(width);
        self
    }

    fn vector_width(self, width: VecWidth) -> Self {
        match width {
            VecWidth::V64 => self.width(OpWidth::W64),
            VecWidth::V128 => self.width(OpWidth::W128),
            _ => self,
        }
    }

    fn conditional(mut self) -> Self {
        self.conditional = true;
        self
    }

    /// Overrides the default for precise exits other than ordinary memory
    /// faults. Includes privilege checks and state changes ending a region.
    fn exit_if(mut self, exits: bool) -> Self {
        self.exit = Some(exits);
        self
    }

    pub(crate) fn exit_observes_state(self, precise_memory: bool) -> bool {
        let memory = self.memory != Memory::None;
        (precise_memory && memory)
            || self
                .exit
                .unwrap_or(!memory && self.has_side_effects() && !self.fp)
    }

    fn memory(mut self, access: Memory) -> Self {
        self.memory = access;
        self
    }

    fn reads(mut self, flags: FlagSet) -> Self {
        self.read = flags;
        self
    }

    fn writes(self, flags: FlagSet) -> Self {
        self.defines(flags, flags)
    }

    fn may_write(self, flags: FlagSet) -> Self {
        self.defines(flags, FlagSet::EMPTY)
    }

    fn defines(mut self, written: FlagSet, must_write: FlagSet) -> Self {
        self.written = written;
        self.must_write = must_write;
        self
    }

    fn observable(self) -> Self {
        self.observable_if(true)
    }

    fn observable_if(mut self, condition: bool) -> Self {
        self.observable |= condition;
        self
    }

    fn packet(mut self) -> Self {
        self.packet = true;
        self
    }

    fn fp(mut self, observable: bool) -> Self {
        self.fp = observable;
        self
    }

    fn hexagon_fp(mut self) -> Self {
        self.hexagon_fp = true;
        self.fp = true;
        self
    }

    pub(crate) fn has_side_effects(self) -> bool {
        self.observable || self.memory != Memory::None || self.packet || self.fp
    }
}

/// Preserve operand order and duplicates. Callers may collect into reusable
/// storage or check a register immediately without allocating a list.
struct Registers<'a>(&'a mut dyn FnMut(VReg));

impl Registers<'_> {
    fn push(&mut self, reg: VReg) {
        (self.0)(reg);
    }

    fn extend(&mut self, regs: impl IntoIterator<Item = VReg>) {
        regs.into_iter().for_each(&mut self.0);
    }
}

/// Only perform the requested work. In particular, descriptor queries never
/// run operand checks or enumerate architectural state.
enum Query<'a> {
    Effects,
    /// Emit all reads before any writes. Validation also checks the operand
    /// domain before enumerating payloads that assume a valid instruction.
    Inspect {
        mode: Inspection,
        visit: &'a mut dyn FnMut(VReg, bool),
    },
    Sources(Registers<'a>),
    Destinations(Registers<'a>),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Inspection {
    Analyze,
    Validate,
    Native,
}

impl Query<'_> {
    #[inline]
    fn rule(
        self,
        candidate: bool,
        check: impl FnOnce() -> bool,
        sources: impl FnOnce(&mut Registers<'_>),
        destinations: impl FnOnce(&mut Registers<'_>),
    ) -> Contract {
        let mut rule = Contract {
            candidate,
            ..Contract::default()
        };
        match self {
            Self::Effects => {}
            Self::Sources(mut regs) => sources(&mut regs),
            Self::Destinations(mut regs) => destinations(&mut regs),
            Self::Inspect { mode, visit } => {
                if mode != Inspection::Analyze {
                    rule.valid = (mode != Inspection::Native || candidate) && check();
                    if !rule.valid {
                        return rule;
                    }
                }
                sources(&mut Registers(&mut |reg| visit(reg, false)));
                destinations(&mut Registers(&mut |reg| visit(reg, true)));
            }
        }
        rule
    }

    #[inline]
    fn native(
        self,
        check: impl FnOnce() -> bool,
        sources: impl FnOnce(&mut Registers<'_>),
        destinations: impl FnOnce(&mut Registers<'_>),
    ) -> Contract {
        self.rule(true, check, sources, destinations)
    }

    #[inline]
    fn portable(
        self,
        check: impl FnOnce() -> bool,
        sources: impl FnOnce(&mut Registers<'_>),
        destinations: impl FnOnce(&mut Registers<'_>),
    ) -> Contract {
        self.rule(false, check, sources, destinations)
    }
}

impl OpKind {
    pub(crate) fn effects(&self) -> Contract {
        self.describe(Query::Effects)
    }

    /// The callback receives the register and whether this is a write.
    pub(crate) fn inspect(&self, mode: Inspection, mut visit: impl FnMut(VReg, bool)) -> Contract {
        self.describe(Query::Inspect {
            mode,
            visit: &mut visit,
        })
    }

    pub(crate) fn visit_sources(&self, mut visit: impl FnMut(VReg)) {
        self.describe(Query::Sources(Registers(&mut visit)));
    }

    pub(crate) fn visit_dests(&self, mut visit: impl FnMut(VReg)) {
        self.describe(Query::Destinations(Registers(&mut visit)));
    }

    pub fn reads_memory(&self) -> bool {
        matches!(self.effects().memory, Memory::Read | Memory::ReadWrite)
    }

    pub fn writes_memory(&self) -> bool {
        matches!(self.effects().memory, Memory::Write | Memory::ReadWrite)
    }

    pub(crate) fn has_fp_status_side_effects(&self) -> bool {
        self.effects().fp
    }

    pub fn requires_hexagon_packet(&self) -> bool {
        self.effects().packet
    }

    pub fn is_hexagon_fp(&self) -> bool {
        self.effects().hexagon_fp
    }

    fn describe(&self, query: Query<'_>) -> Contract {
        match self {
            Self::ArmInstructionBegin { .. }
            | Self::ArmInstructionCommit { .. }
            | Self::ArmPauth(..)
            | Self::ArmHost(..)
            | Self::ArmHostAccess(..)
            | Self::ArmRuntime(..)
            | Self::EbpfInstruction { .. }
            | Self::ArmRegShift { .. }
            | Self::ArmDpRegShift { .. }
            | Self::HexagonLoadBytes { .. }
            | Self::HexagonZeroLine { .. }
            | Self::HexagonPacketBegin
            | Self::HexagonPacketCommit
            | Self::HexagonEncodedCommit { .. }
            | Self::HexagonCyclePacketCommit
            | Self::HexagonLegacyPacketCommit
            | Self::HexagonWritePacketCount { .. }
            | Self::HexagonBreak
            | Self::HexagonTrace(..)
            | Self::HexagonCheckFrame { .. }
            | Self::HexagonSupervisor(..)
            | Self::HexagonSystem(..)
            | Self::HexagonGuestRead { .. }
            | Self::HexagonGuestWrite { .. }
            | Self::HexagonCheckGprWrites { .. }
            | Self::HexagonCheckVectorWrites(..)
            | Self::HvxArithmetic(..)
            | Self::HvxConvert(..)
            | Self::ArmSimdLong(..)
            | Self::ArmSimdNarrow(..)
            | Self::ArmSimdSaturating(..)
            | Self::HvxMemory(..)
            | Self::HvxIndexed(..)
            | Self::HexFp { .. }
            | Self::HexFp3 { .. }
            | Self::HexFpRecip { .. }
            | Self::HexFpDf { .. }
            | Self::HexFpScFma { .. }
            | Self::HexCabacDecBin { .. }
            | Self::HexTlbMatch { .. }
            | Self::RvFp { .. }
            | Self::RvIntCrypto { .. }
            | Self::RvVector { .. } => self.guest_contract(query),
            Self::Add { .. }
            | Self::Sub { .. }
            | Self::Adc { .. }
            | Self::Sbb { .. }
            | Self::Neg { .. }
            | Self::Inc { .. }
            | Self::Dec { .. }
            | Self::Cmp { .. }
            | Self::Cmn { .. }
            | Self::MulU { .. }
            | Self::MulS { .. }
            | Self::MulAdd { .. }
            | Self::MulSub { .. }
            | Self::DivU { .. }
            | Self::DivS { .. }
            | Self::And { .. }
            | Self::Or { .. }
            | Self::Xor { .. }
            | Self::Not { .. }
            | Self::Test { .. }
            | Self::AndNot { .. }
            | Self::Shl { .. }
            | Self::Shr { .. }
            | Self::Sar { .. }
            | Self::Shld { .. }
            | Self::Shrd { .. }
            | Self::X86NddDoubleShift { .. }
            | Self::Rol { .. }
            | Self::Ror { .. }
            | Self::Rcl { .. }
            | Self::Rcr { .. }
            | Self::BidirShift { .. }
            | Self::SatN { .. }
            | Self::ClMul { .. }
            | Self::Crc32C { .. }
            | Self::CmpyW128Sat { .. }
            | Self::SatOrigShl { .. }
            | Self::Bt { .. }
            | Self::Bts { .. }
            | Self::Btr { .. }
            | Self::Btc { .. }
            | Self::Bsf { .. }
            | Self::Bsr { .. }
            | Self::Bextr { .. }
            | Self::Bzhi { .. }
            | Self::X86Bls { .. }
            | Self::X86Tbm { .. }
            | Self::X86Adx { .. }
            | Self::Pdep { .. }
            | Self::Pext { .. }
            | Self::Clz { .. }
            | Self::Ctz { .. }
            | Self::Popcnt { .. }
            | Self::X86Count { .. }
            | Self::Bswap { .. }
            | Self::Rbit { .. }
            | Self::Bfx { .. }
            | Self::Bfi { .. }
            | Self::Mov { .. }
            | Self::CMove { .. }
            | Self::Select { .. }
            | Self::ZeroExtend { .. }
            | Self::SignExtend { .. }
            | Self::Cwd { .. }
            | Self::Truncate { .. }
            | Self::Lea { .. }
            | Self::X86Lea { .. }
            | Self::Xchg { .. }
            | Self::X86Xadd(..)
            | Self::X86Cmpxchg(..)
            | Self::ReadFlags { .. }
            | Self::WriteFlags { .. }
            | Self::SetCF { .. }
            | Self::SetDF { .. }
            | Self::CmcCF
            | Self::MaterializeFlags => self.alu_contract(query),
            Self::Load { .. }
            | Self::Store { .. }
            | Self::PredLoad { .. }
            | Self::PredStore { .. }
            | Self::RepStos { .. }
            | Self::RepMovs { .. }
            | Self::X86String { .. }
            | Self::LoadPair { .. }
            | Self::StorePair { .. }
            | Self::AtomicLoad { .. }
            | Self::AtomicStore { .. }
            | Self::AtomicRmw { .. }
            | Self::Cas { .. }
            | Self::CasPair { .. }
            | Self::AtomicCmpXadd { .. }
            | Self::LoadExclusive { .. }
            | Self::StoreExclusive { .. }
            | Self::ClearExclusive
            | Self::SpinHint
            | Self::Prefetch { .. }
            | Self::CheckMemoryAlignment { .. }
            | Self::X86CacheControl { .. }
            | Self::X86CheckAlignment { .. }
            | Self::X86CheckAlignmentAc { .. }
            | Self::X86CheckStore { .. }
            | Self::Fence { .. } => self.memory_contract(query),
            Self::FAdd { .. }
            | Self::FSub { .. }
            | Self::FMul { .. }
            | Self::FDiv { .. }
            | Self::FFma { .. }
            | Self::FAbs { .. }
            | Self::FNeg { .. }
            | Self::FSqrt { .. }
            | Self::FMin { .. }
            | Self::FMax { .. }
            | Self::FCmp { .. }
            | Self::X86FpCompare { .. }
            | Self::X86VectorFpCompare { .. }
            | Self::X86GetExponent { .. }
            | Self::X86GetMantissa { .. }
            | Self::X86RoundScale { .. }
            | Self::X86Reduce { .. }
            | Self::X86Range { .. }
            | Self::X86FixupImm { .. }
            | Self::X86Exp2 { .. }
            | Self::X86Recip14 { .. }
            | Self::X86Rsqrt14 { .. }
            | Self::X86RecipFp16 { .. }
            | Self::X86RsqrtFp16 { .. }
            | Self::X86Recip28 { .. }
            | Self::X86Rsqrt28 { .. }
            | Self::X86ScaleF { .. }
            | Self::X86FpToInt { .. }
            | Self::X86ScalarFpToIntSat { .. }
            | Self::X86IntToFp { .. }
            | Self::X86FpConvert { .. }
            | Self::X86PackedFpConvert { .. }
            | Self::X86PackedIntToFp { .. }
            | Self::X86PackedFpToInt { .. }
            | Self::X86PackedIntToFp16 { .. }
            | Self::X86PackedFp16ToInt { .. }
            | Self::X86PackedFpConvertStore { .. }
            | Self::FConvert { .. }
            | Self::IntToFp { .. }
            | Self::FpToInt { .. }
            | Self::FRound { .. }
            | Self::X86Round { .. }
            | Self::X86DotProduct { .. }
            | Self::X86FpBinary { .. } => self.floating_contract(query),
            Self::VAdd { .. }
            | Self::VSub { .. }
            | Self::VAddSubSat { .. }
            | Self::VMax { .. }
            | Self::VX86MinMax { .. }
            | Self::VMul { .. }
            | Self::VDiv { .. }
            | Self::VUnary { .. }
            | Self::VReduce { .. }
            | Self::VFMinMaxNm { .. }
            | Self::VPermute2 { .. }
            | Self::VTableLookup { .. }
            | Self::VAnd { .. }
            | Self::VAndNot { .. }
            | Self::VOr { .. }
            | Self::VXor { .. }
            | Self::VBitSelect { .. }
            | Self::VLane { .. }
            | Self::VWidenMul { .. }
            | Self::VWidenExt { .. }
            | Self::VWidenAddSub { .. }
            | Self::VLaneUnary { .. }
            | Self::VNavg { .. }
            | Self::VShiftAcc { .. }
            | Self::VPack { .. }
            | Self::VPackSat { .. }
            | Self::VLut16 { .. }
            | Self::VLut { .. }
            | Self::VDelta { .. }
            | Self::VShuffVdd { .. }
            | Self::VDealB4W { .. }
            | Self::VAlign { .. }
            | Self::VShuffle2 { .. }
            | Self::VShuffleEO { .. }
            | Self::VCmpToQ { .. }
            | Self::VQFromVAndR { .. }
            | Self::VMaskZero { .. }
            | Self::VBlend { .. }
            | Self::VLaneCond { .. }
            | Self::VCarry { .. }
            | Self::VSwap { .. }
            | Self::VShuffleEOPair { .. }
            | Self::VShuffleDeal { .. }
            | Self::VDealVdd { .. }
            | Self::VUnpackOAcc { .. }
            | Self::VInsertWordR { .. }
            | Self::VExtractWord { .. }
            | Self::VLut4 { .. }
            | Self::VRotr { .. }
            | Self::VAddSubMixedSat { .. }
            | Self::VSetPredQ { .. }
            | Self::VShuffEqQ { .. }
            | Self::VMpaHhSat { .. }
            | Self::VMpyHsatAcc { .. }
            | Self::VAsrInto { .. }
            | Self::V6Mpy { .. }
            | Self::VHist { .. }
            | Self::VHistReg { .. }
            | Self::VCondMove { .. }
            | Self::VPrefixSumQ { .. }
            | Self::VShiftV { .. }
            | Self::VMulShiftSat { .. }
            | Self::VNarrowShiftSat { .. }
            | Self::VSatDW { .. }
            | Self::VNarrowShiftV { .. }
            | Self::VMulSubLane { .. }
            | Self::VMulSubLaneFrac { .. }
            | Self::VMulSubLaneSh { .. }
            | Self::VMulWord64Pair { .. }
            | Self::VMulEvenWiden { .. }
            | Self::VPairPairReduceMul { .. }
            | Self::VPairReduceMul { .. }
            | Self::VSlideReduceMul { .. }
            | Self::VRotReduceMulPair { .. }
            | Self::VReduceMul { .. }
            | Self::VShift { .. }
            | Self::VCmp { .. }
            | Self::VMov { .. }
            | Self::VInsertLane { .. }
            | Self::VExtractLane { .. }
            | Self::VShuffle { .. }
            | Self::VInterleave { .. }
            | Self::VByteShuffle { .. }
            | Self::VHorizontalBin { .. }
            | Self::VLoad { .. }
            | Self::PredVLoad { .. }
            | Self::VStore { .. }
            | Self::IoIn { .. }
            | Self::IoOut { .. }
            | Self::VBroadcast { .. }
            | Self::VMin { .. }
            | Self::VFma { .. }
            | Self::VDotProduct { .. }
            | Self::VMultiplyAdd52 { .. }
            | Self::VPopcnt { .. }
            | Self::VLeadingZeros { .. }
            | Self::VConflict { .. }
            | Self::VPermute { .. }
            | Self::VShuffleBitQM { .. }
            | Self::VCompress { .. }
            | Self::VExpand { .. }
            | Self::VDotProductBF16 { .. }
            | Self::VCvtFP32ToBF16 { .. }
            | Self::VCvtBF16ToFP32 { .. }
            | Self::VFP16Arith { .. }
            | Self::VCvtFpToIntSat { .. }
            | Self::VMinMax { .. }
            | Self::VMpsadbw { .. }
            | Self::VSadBytes { .. }
            | Self::VDotProductExt { .. } => self.vector_contract(query),
            Self::X86Sqrt { .. }
            | Self::X86Fma(..)
            | Self::X86FP16Fma { .. }
            | Self::X86FP16Complex { .. }
            | Self::X86FourFma { .. }
            | Self::X86FourDotProduct { .. }
            | Self::X86PermuteBytesWords { .. }
            | Self::X86NarrowInt { .. }
            | Self::X86Phminposuw { .. }
            | Self::X86MovMask { .. }
            | Self::X86MovdQ { .. }
            | Self::X86Aes { .. }
            | Self::X86Sha32 { .. }
            | Self::X86PackedStringCompare { .. }
            | Self::X86Sha512Msg1 { .. }
            | Self::X86Sha512Msg2 { .. }
            | Self::X86Sha512Rounds2 { .. }
            | Self::X86Sm3Msg1 { .. }
            | Self::X86Sm3Msg2 { .. }
            | Self::X86Sm3Rounds2 { .. }
            | Self::X86Sm4 { .. }
            | Self::X86Convert16ToFp32 { .. }
            | Self::X86PackedShiftImm { .. }
            | Self::X86PackedAlignRight { .. }
            | Self::X86PackedShuffleImm { .. }
            | Self::X86ThreeDNow { .. }
            | Self::X86PackedShift { .. }
            | Self::X86PackedShiftVariable { .. }
            | Self::X86PackedRotate { .. }
            | Self::X86XopPackedBit { .. }
            | Self::X86TernaryLogic { .. }
            | Self::X86PackedFunnelShift { .. }
            | Self::X86MultiShiftQB { .. } => self.packed_contract(query),
            Self::SetAC { .. }
            | Self::X86RequireApx
            | Self::X86RequireSse4a
            | Self::X86RequireTbm
            | Self::X86RequireXop
            | Self::X86Sse4aBitfield { .. }
            | Self::X86Sse4aMovntStore { .. }
            | Self::X86Cli { .. }
            | Self::X86Sti { .. }
            | Self::X86XTest
            | Self::X86LoadMxcsr { .. }
            | Self::X86StoreMxcsr { .. }
            | Self::X86X87Control { .. }
            | Self::X86X87Data { .. }
            | Self::X86FxSave { .. }
            | Self::X86FxRstor { .. }
            | Self::X86XSave { .. }
            | Self::X86XRstor { .. }
            | Self::X86Cmpxchg8b16b { .. }
            | Self::X86Opmask(..)
            | Self::X86Random { .. }
            | Self::X86ReadPid { .. }
            | Self::X86XGetBv { .. }
            | Self::X86XSetBv { .. }
            | Self::X86Clts
            | Self::X86CacheMaintenance { .. }
            | Self::X86Enter(..)
            | Self::X86StackFlags(..)
            | Self::X86Leave(..)
            | Self::X86Msr(..)
            | Self::X86ReadControl { .. }
            | Self::X86Smsw(..)
            | Self::X86SystemSelectorStore(..)
            | Self::X86SystemSelectorLoad(..)
            | Self::X86SelectorVerify(..)
            | Self::X86SelectorQuery(..)
            | Self::X86FarJump(..)
            | Self::X86FarCall(..)
            | Self::X86FarReturn(..)
            | Self::X86FastSystemTransfer(..)
            | Self::X86Lmsw(..)
            | Self::X86DescriptorTableStore(..)
            | Self::X86DescriptorTableLoad(..)
            | Self::X86Invlpg(..)
            | Self::X86Invpcid(..)
            | Self::X86WriteControl { .. }
            | Self::X86ReadDebug { .. }
            | Self::X86WriteDebug { .. }
            | Self::X86FsGsBase { .. }
            | Self::X86SwapGs { .. }
            | Self::X86MonitorMwait(..)
            | Self::X86WaitPkg(..)
            | Self::X86Pkru { .. }
            | Self::TestCondition { .. }
            | Self::SetCC { .. }
            | Self::Syscall { .. }
            | Self::Swi { .. }
            | Self::ReadSysReg { .. }
            | Self::WriteSysReg { .. }
            | Self::X86ReadTsc(..)
            | Self::X86ReadPmc(..)
            | Self::X86Cpuid { .. }
            | Self::Nop
            | Self::Undefined { .. }
            | Self::Breakpoint => self.system_contract(query),
        }
    }
}

fn when(condition: bool, flags: FlagSet) -> FlagSet {
    if condition { flags } else { FlagSet::EMPTY }
}

#[cfg(test)]
mod tests;
