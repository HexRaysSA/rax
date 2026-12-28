//! Static effects. Operand-dependent cases use the payload-specific rules in
//! metadata and scalar_metadata. No default for new operations.

use super::OpKind;
use crate::ir::flags::FlagSet;

#[derive(Clone, Copy)]
pub(super) enum Memory {
    NoMemory,
    Read,
    Write,
    ReadWrite,
    Conditional,
}

#[derive(Clone, Copy)]
pub(super) enum Flags {
    Fixed(FlagSet),
    Computed,
}

pub(super) struct Effects {
    pub memory: Memory,
    pub read: Flags,
    pub written: Flags,
    /// Observable even when no destination is live and no memory is touched.
    pub observable: bool,
}

impl OpKind {
    pub(super) fn effects(&self) -> Effects {
        use Flags::*;
        use Memory::*;
        match self {
            Self::ArmInstructionBegin { .. } | Self::ArmInstructionCommit { .. } => Effects {
                memory: NoMemory,
                read: Fixed(FlagSet::NZCV),
                written: Fixed(FlagSet::EMPTY),
                observable: true,
            },
            Self::ArmPauth(..) => Effects {
                memory: Conditional,
                read: Fixed(FlagSet::NZCV),
                written: Computed,
                observable: true,
            },
            Self::ArmHost(..)
            | Self::ArmRegShift { .. }
            | Self::ArmDpRegShift { .. }
            | Self::X86Adx { .. }
            | Self::Mov { .. } => Effects {
                memory: NoMemory,
                read: Computed,
                written: Computed,
                observable: false,
            },
            Self::ArmHostAccess(..)
            | Self::X86CacheControl { .. }
            | Self::HvxMemory(..)
            | Self::HvxIndexed(..)
            | Self::X86XSave { .. }
            | Self::X86Smsw(..)
            | Self::X86SystemSelectorStore(..)
            | Self::X86SystemSelectorLoad(..)
            | Self::X86Lmsw(..)
            | Self::X86MonitorMwait(..) => Effects {
                memory: Conditional,
                read: Fixed(FlagSet::EMPTY),
                written: Fixed(FlagSet::EMPTY),
                observable: true,
            },
            Self::ArmRuntime(..) | Self::X86X87Data { .. } => Effects {
                memory: Conditional,
                read: Computed,
                written: Computed,
                observable: true,
            },
            Self::EbpfInstruction { .. }
            | Self::DivU { .. }
            | Self::DivS { .. }
            | Self::ClearExclusive
            | Self::SpinHint
            | Self::CheckMemoryAlignment { .. }
            | Self::X86CheckAlignment { .. }
            | Self::X86CheckAlignmentAc { .. }
            | Self::X86CheckStore { .. }
            | Self::Fence { .. }
            | Self::IoIn { .. }
            | Self::IoOut { .. }
            | Self::SetDF { .. }
            | Self::SetAC { .. }
            | Self::X86RequireApx
            | Self::X86RequireSse4a
            | Self::X86RequireTbm
            | Self::X86RequireXop
            | Self::X86Cli { .. }
            | Self::X86Sti { .. }
            | Self::MaterializeFlags
            | Self::X86XGetBv { .. }
            | Self::X86XSetBv { .. }
            | Self::X86Clts
            | Self::X86CacheMaintenance { .. }
            | Self::X86Msr(..)
            | Self::X86ReadControl { .. }
            | Self::X86FastSystemTransfer(..)
            | Self::X86Invlpg(..)
            | Self::X86WriteControl { .. }
            | Self::X86ReadDebug { .. }
            | Self::X86WriteDebug { .. }
            | Self::X86FsGsBase { .. }
            | Self::X86SwapGs { .. }
            | Self::X86Pkru { .. }
            | Self::Syscall { .. }
            | Self::Swi { .. }
            | Self::WriteSysReg { .. }
            | Self::X86ReadTsc(..)
            | Self::X86ReadPmc(..)
            | Self::X86Cpuid { .. }
            | Self::Breakpoint => Effects {
                memory: NoMemory,
                read: Fixed(FlagSet::EMPTY),
                written: Fixed(FlagSet::EMPTY),
                observable: true,
            },
            Self::Add { .. }
            | Self::Sub { .. }
            | Self::Neg { .. }
            | Self::Inc { .. }
            | Self::Dec { .. }
            | Self::MulU { .. }
            | Self::MulS { .. }
            | Self::And { .. }
            | Self::Or { .. }
            | Self::Xor { .. }
            | Self::AndNot { .. }
            | Self::Shl { .. }
            | Self::Shr { .. }
            | Self::Sar { .. }
            | Self::Shld { .. }
            | Self::Shrd { .. }
            | Self::X86NddDoubleShift { .. }
            | Self::Rol { .. }
            | Self::Ror { .. }
            | Self::Bsf { .. }
            | Self::Bsr { .. }
            | Self::Bextr { .. }
            | Self::Bzhi { .. }
            | Self::X86Bls { .. }
            | Self::X86Tbm { .. }
            | Self::X86Count { .. }
            | Self::X86Xadd(..)
            | Self::X86Cmpxchg(..) => Effects {
                memory: NoMemory,
                read: Fixed(FlagSet::EMPTY),
                written: Computed,
                observable: false,
            },
            Self::Adc { .. } | Self::Sbb { .. } | Self::Rcl { .. } | Self::Rcr { .. } => Effects {
                memory: NoMemory,
                read: Fixed(FlagSet::CF),
                written: Computed,
                observable: false,
            },
            Self::Cmp { .. }
            | Self::Cmn { .. }
            | Self::Test { .. }
            | Self::FCmp { .. }
            | Self::X86FpCompare { .. }
            | Self::X86PackedStringCompare { .. } => Effects {
                memory: NoMemory,
                read: Fixed(FlagSet::EMPTY),
                written: Fixed(FlagSet::ALL_X86),
                observable: false,
            },
            Self::MulAdd { .. }
            | Self::MulSub { .. }
            | Self::Not { .. }
            | Self::BidirShift { .. }
            | Self::SatN { .. }
            | Self::ClMul { .. }
            | Self::Crc32C { .. }
            | Self::CmpyW128Sat { .. }
            | Self::SatOrigShl { .. }
            | Self::Pdep { .. }
            | Self::Pext { .. }
            | Self::Clz { .. }
            | Self::Ctz { .. }
            | Self::Popcnt { .. }
            | Self::Bswap { .. }
            | Self::Rbit { .. }
            | Self::Bfx { .. }
            | Self::Bfi { .. }
            | Self::Select { .. }
            | Self::ZeroExtend { .. }
            | Self::SignExtend { .. }
            | Self::Cwd { .. }
            | Self::Truncate { .. }
            | Self::Lea { .. }
            | Self::X86Lea { .. }
            | Self::Xchg { .. }
            | Self::Prefetch { .. }
            | Self::HexagonPacketBegin
            | Self::HexagonWritePacketCount { .. }
            | Self::HexagonBreak
            | Self::HexagonTrace(..)
            | Self::HexagonCheckFrame { .. }
            | Self::HexagonSupervisor(..)
            | Self::HexagonGuestRead { .. }
            | Self::HexagonGuestWrite { .. }
            | Self::HexagonCheckGprWrites { .. }
            | Self::HexagonCheckVectorWrites(..)
            | Self::FAdd { .. }
            | Self::FSub { .. }
            | Self::FMul { .. }
            | Self::FDiv { .. }
            | Self::FFma { .. }
            | Self::FAbs { .. }
            | Self::FNeg { .. }
            | Self::FSqrt { .. }
            | Self::FMin { .. }
            | Self::FMax { .. }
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
            | Self::FConvert { .. }
            | Self::IntToFp { .. }
            | Self::FpToInt { .. }
            | Self::FRound { .. }
            | Self::X86Round { .. }
            | Self::X86DotProduct { .. }
            | Self::X86FpBinary { .. }
            | Self::VAdd { .. }
            | Self::VSub { .. }
            | Self::VAddSubSat { .. }
            | Self::HvxArithmetic(..)
            | Self::HvxConvert(..)
            | Self::VMax { .. }
            | Self::VX86MinMax { .. }
            | Self::VMul { .. }
            | Self::VDiv { .. }
            | Self::VUnary { .. }
            | Self::X86Sqrt { .. }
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
            | Self::ArmSimdLong(..)
            | Self::ArmSimdNarrow(..)
            | Self::ArmSimdSaturating(..)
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
            | Self::VBroadcast { .. }
            | Self::VMin { .. }
            | Self::VFma { .. }
            | Self::X86Fma(..)
            | Self::X86FP16Fma { .. }
            | Self::X86FP16Complex { .. }
            | Self::X86FourFma { .. }
            | Self::X86FourDotProduct { .. }
            | Self::VDotProduct { .. }
            | Self::VMultiplyAdd52 { .. }
            | Self::VPopcnt { .. }
            | Self::VLeadingZeros { .. }
            | Self::VConflict { .. }
            | Self::VPermute { .. }
            | Self::X86PermuteBytesWords { .. }
            | Self::VShuffleBitQM { .. }
            | Self::VCompress { .. }
            | Self::VExpand { .. }
            | Self::X86NarrowInt { .. }
            | Self::VDotProductBF16 { .. }
            | Self::VCvtFP32ToBF16 { .. }
            | Self::VCvtBF16ToFP32 { .. }
            | Self::VFP16Arith { .. }
            | Self::VCvtFpToIntSat { .. }
            | Self::VMinMax { .. }
            | Self::VMpsadbw { .. }
            | Self::VSadBytes { .. }
            | Self::X86Phminposuw { .. }
            | Self::X86MovMask { .. }
            | Self::X86MovdQ { .. }
            | Self::X86Aes { .. }
            | Self::X86Sha32 { .. }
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
            | Self::X86MultiShiftQB { .. }
            | Self::VDotProductExt { .. }
            | Self::X86Sse4aBitfield { .. }
            | Self::X86ReadPid { .. }
            | Self::ReadSysReg { .. }
            | Self::HexFp { .. }
            | Self::HexFp3 { .. }
            | Self::HexFpRecip { .. }
            | Self::HexFpDf { .. }
            | Self::HexFpScFma { .. }
            | Self::HexCabacDecBin { .. }
            | Self::HexTlbMatch { .. }
            | Self::RvFp { .. }
            | Self::RvIntCrypto { .. }
            | Self::Nop
            | Self::Undefined { .. } => Effects {
                memory: NoMemory,
                read: Fixed(FlagSet::EMPTY),
                written: Fixed(FlagSet::EMPTY),
                observable: false,
            },
            Self::Bt { .. } | Self::Bts { .. } | Self::Btr { .. } | Self::Btc { .. } => Effects {
                memory: NoMemory,
                read: Fixed(FlagSet::EMPTY),
                written: Fixed(FlagSet::CF),
                observable: false,
            },
            Self::CMove { .. } | Self::TestCondition { .. } | Self::SetCC { .. } => Effects {
                memory: NoMemory,
                read: Computed,
                written: Fixed(FlagSet::EMPTY),
                observable: false,
            },
            Self::Load { .. }
            | Self::HexagonLoadBytes { .. }
            | Self::PredLoad { .. }
            | Self::LoadPair { .. }
            | Self::AtomicLoad { .. }
            | Self::LoadExclusive { .. }
            | Self::VHist { .. }
            | Self::VLoad { .. }
            | Self::PredVLoad { .. }
            | Self::X86Leave(..)
            | Self::X86LoadMxcsr { .. }
            | Self::X86FxRstor { .. }
            | Self::X86XRstor { .. }
            | Self::X86DescriptorTableLoad(..)
            | Self::X86Invpcid(..) => Effects {
                memory: Read,
                read: Fixed(FlagSet::EMPTY),
                written: Fixed(FlagSet::EMPTY),
                observable: false,
            },
            Self::HexagonZeroLine { .. }
            | Self::Store { .. }
            | Self::PredStore { .. }
            | Self::RepStos { .. }
            | Self::StorePair { .. }
            | Self::AtomicStore { .. }
            | Self::StoreExclusive { .. }
            | Self::HexagonPacketCommit
            | Self::HexagonEncodedCommit { .. }
            | Self::HexagonCyclePacketCommit
            | Self::HexagonLegacyPacketCommit
            | Self::X86PackedFpConvertStore { .. }
            | Self::VStore { .. }
            | Self::X86Sse4aMovntStore { .. }
            | Self::X86StoreMxcsr { .. }
            | Self::X86FxSave { .. }
            | Self::X86DescriptorTableStore(..) => Effects {
                memory: Write,
                read: Fixed(FlagSet::EMPTY),
                written: Fixed(FlagSet::EMPTY),
                observable: false,
            },
            Self::RepMovs { .. }
            | Self::AtomicRmw { .. }
            | Self::Cas { .. }
            | Self::CasPair { .. }
            | Self::X86Enter(..)
            | Self::X86FarJump(..)
            | Self::X86FarCall(..)
            | Self::X86FarReturn(..)
            | Self::RvVector { .. } => Effects {
                memory: ReadWrite,
                read: Fixed(FlagSet::EMPTY),
                written: Fixed(FlagSet::EMPTY),
                observable: false,
            },
            Self::X86String { .. } | Self::X86WaitPkg(..) => Effects {
                memory: Conditional,
                read: Fixed(FlagSet::EMPTY),
                written: Computed,
                observable: true,
            },
            Self::AtomicCmpXadd { .. } => Effects {
                memory: ReadWrite,
                read: Fixed(FlagSet::EMPTY),
                written: Fixed(FlagSet::ALL_X86),
                observable: false,
            },
            Self::HexagonSystem(..) | Self::X86X87Control { .. } => Effects {
                memory: Conditional,
                read: Fixed(FlagSet::EMPTY),
                written: Fixed(FlagSet::EMPTY),
                observable: false,
            },
            Self::X86StackFlags(..) => Effects {
                memory: Conditional,
                read: Fixed(FlagSet::ALL_X86),
                written: Computed,
                observable: true,
            },
            Self::ReadFlags { .. } => Effects {
                memory: NoMemory,
                read: Fixed(FlagSet::ALL_X86),
                written: Fixed(FlagSet::EMPTY),
                observable: false,
            },
            Self::WriteFlags { .. } | Self::X86XTest | Self::X86Random { .. } => Effects {
                memory: NoMemory,
                read: Fixed(FlagSet::EMPTY),
                written: Fixed(FlagSet::ALL_X86),
                observable: true,
            },
            Self::SetCF { .. } => Effects {
                memory: NoMemory,
                read: Fixed(FlagSet::EMPTY),
                written: Fixed(FlagSet::CF),
                observable: true,
            },
            Self::CmcCF => Effects {
                memory: NoMemory,
                read: Fixed(FlagSet::CF),
                written: Fixed(FlagSet::CF),
                observable: true,
            },
            Self::X86Cmpxchg8b16b { .. } => Effects {
                memory: ReadWrite,
                read: Fixed(FlagSet::EMPTY),
                written: Fixed(FlagSet::ZF),
                observable: false,
            },
            Self::X86Opmask(..) => Effects {
                memory: Conditional,
                read: Fixed(FlagSet::EMPTY),
                written: Computed,
                observable: false,
            },
            Self::X86SelectorVerify(..) | Self::X86SelectorQuery(..) => Effects {
                memory: Read,
                read: Fixed(FlagSet::EMPTY),
                written: Fixed(FlagSet::ZF),
                observable: false,
            },
        }
    }
}
