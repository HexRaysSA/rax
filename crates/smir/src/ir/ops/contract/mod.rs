//! Operand domains and generic admission. The interpreter, optimizer and
//! target gates share the same operation contracts. A native candidate still
//! needs the host's encoding, state, helper and fault-frontier checks.

use super::*;

mod operands;
use operands::*;
pub(crate) use operands::{address, integer};

pub(crate) struct Admission {
    pub valid: bool,
    pub candidate: bool,
}

impl OpKind {
    /// Every opcode selects an operand domain and a generic admission class.
    /// Typed fields with no further restrictions still undergo the common
    /// read/write register checks in the function validator.
    pub(crate) fn admission(&self) -> Admission {
        let native = |valid| Admission {
            valid,
            candidate: true,
        };
        let portable = |valid| Admission {
            valid,
            candidate: false,
        };
        let x87 = |valid| {
            if self.x86_x87_state_jit_shape_valid() {
                native(valid)
            } else {
                portable(valid)
            }
        };
        match self {
            Self::ArmInstructionBegin { .. }
            | Self::ArmInstructionCommit { .. }
            | Self::ClearExclusive
            | Self::HexagonPacketBegin
            | Self::HexagonPacketCommit
            | Self::HexagonEncodedCommit { .. }
            | Self::HexagonCyclePacketCommit
            | Self::HexagonLegacyPacketCommit
            | Self::HexagonWritePacketCount { .. }
            | Self::HexagonBreak
            | Self::HexagonTrace(..)
            | Self::HexagonCheckFrame { .. }
            | Self::X86Leave(..)
            | Self::SetCF { .. }
            | Self::SetDF { .. }
            | Self::CmcCF
            | Self::MaterializeFlags
            | Self::X86XTest
            | Self::Syscall { .. }
            | Self::Swi { .. }
            | Self::Undefined { .. }
            | Self::Breakpoint => portable(true),
            Self::HvxArithmetic(op) => {
                let (dst, partner) = op.outputs();
                portable(
                    vector(dst)
                        && partner.is_none_or(vector)
                        && op.inputs().into_iter().all(vector),
                )
            }
            Self::HvxConvert(op) => {
                let (src, second) = op.inputs();
                let (dst, partner) = op.outputs();
                portable(
                    vector(src)
                        && second.is_none_or(vector)
                        && vector(dst)
                        && partner.is_none_or(vector),
                )
            }
            Self::HvxMemory(op) => portable(hvx_memory(op)),
            Self::HvxIndexed(op) => portable(hvx_indexed(op)),
            Self::X86Sha512Msg2 { dst, src } => portable(vector(*dst) && vector(*src)),
            Self::X86Sha512Rounds2 { dst, state, wk } => {
                portable([*dst, *state, *wk].into_iter().all(vector))
            }
            Self::ReadFlags { dst }
            | Self::ReadSysReg { dst, .. }
            | Self::WriteFlags { src: dst }
            | Self::WriteSysReg { src: dst, .. } => portable(integer(*dst)),
            Self::HexFp {
                dst, src1, src2, ..
            }
            | Self::HexTlbMatch { dst, src1, src2 } => {
                portable([*dst, *src1, *src2].into_iter().all(integer))
            }
            Self::HexFp3 {
                dst,
                src1,
                src2,
                src3,
                ..
            }
            | Self::HexFpDf {
                dst,
                src1,
                src2,
                src3,
                ..
            }
            | Self::HexCabacDecBin {
                dst,
                pred: src3,
                src1,
                src2,
            } => portable([*dst, *src1, *src2, *src3].into_iter().all(integer)),
            Self::HexFpScFma {
                dst,
                src1,
                src2,
                src3,
                scale,
            } => portable([*dst, *src1, *src2, *src3, *scale].into_iter().all(integer)),
            Self::HexFpRecip {
                dst,
                pred,
                src1,
                src2,
                ..
            } => {
                portable([*dst, *src1, *src2].into_iter().all(integer) && pred.is_none_or(integer))
            }
            Self::X86FpCompare {
                src1, src2, elem, ..
            } => portable(vector(*src1) && vector(*src2) && elem.is_float()),
            Self::X86DotProduct {
                dst,
                src1,
                src2,
                elem,
                ..
            } => portable([*dst, *src1, *src2].into_iter().all(vector) && elem.is_float()),
            Self::X86Phminposuw { dst, src }
            | Self::X86Sha512Msg1 { dst, src }
            | Self::X86Convert16ToFp32 { dst, src, .. }
            | Self::X86PackedShiftImm { dst, src, .. }
            | Self::X86PackedShuffleImm { dst, src, .. } => portable(vector(*dst) && vector(*src)),
            Self::X86Aes {
                dst, src1, src2, ..
            } => portable(vector(*dst) && vector(*src1) && src2.is_none_or(vector)),
            Self::X86Sha32 {
                dst,
                src1,
                src2,
                wk,
                ..
            } => portable([*dst, *src1, *src2].into_iter().all(vector) && wk.is_none_or(vector)),
            Self::X86Sm3Msg1 {
                dst, src1, src2, ..
            }
            | Self::X86Sm3Msg2 {
                dst, src1, src2, ..
            }
            | Self::X86Sm3Rounds2 {
                dst,
                state: src1,
                words: src2,
                ..
            }
            | Self::X86Sm4 {
                dst, src1, src2, ..
            }
            | Self::X86PackedAlignRight {
                dst,
                high: src1,
                low: src2,
                ..
            }
            | Self::X86ThreeDNow {
                dst, src1, src2, ..
            }
            | Self::X86PackedShift {
                dst,
                src: src1,
                count: src2,
                ..
            } => portable([*dst, *src1, *src2].into_iter().all(vector)),
            Self::VQFromVAndR {
                dst, src1, src2, ..
            } => portable(vector(*dst) && vector(*src1) && integer(*src2)),
            Self::VMaskZero {
                dst, src, mask_q, ..
            } => portable([*dst, *src, *mask_q].into_iter().all(vector)),
            Self::VBlend {
                dst,
                src_true,
                src_false,
                mask_q,
            } => portable(
                [*dst, *src_true, *src_false, *mask_q]
                    .into_iter()
                    .all(vector),
            ),
            Self::VCarry {
                dst,
                src1,
                src2,
                q_inout,
                ..
            } => portable([*dst, *src1, *src2, *q_inout].into_iter().all(vector)),
            Self::VSwap {
                dst_lo,
                dst_hi,
                src1,
                src2,
                mask_q,
            } => portable(
                [*dst_lo, *dst_hi, *src1, *src2, *mask_q]
                    .into_iter()
                    .all(vector),
            ),
            Self::VInsertWordR { dst, scalar } | Self::VSetPredQ { dst, scalar, .. } => {
                portable(vector(*dst) && integer(*scalar))
            }
            Self::VExtractWord { dst, src, sel } => {
                portable(integer(*dst) && vector(*src) && integer(*sel))
            }
            Self::VCondMove {
                dst_lo,
                dst_hi,
                src_lo,
                src_hi,
                pred,
                ..
            } => portable(
                integer(*pred)
                    && vector(*dst_lo)
                    && vector(*src_lo)
                    && dst_hi.is_none_or(|hi| vector(hi) && vector(*src_hi)),
            ),
            Self::ArmPauth(op) => portable(op.valid()),
            Self::ArmHost(op) => portable(op.valid()),
            Self::ArmRuntime(op) => portable(op.valid()),
            Self::HexagonSupervisor(op) => portable(op.valid()),
            Self::HexagonSystem(op) => portable(op.valid()),
            Self::HexagonCheckVectorWrites(op) => portable(op.valid()),
            Self::ArmHostAccess(op) => portable(
                op.bytes().is_some()
                    && address(&op.address)
                    && op.writeback.as_ref().is_none_or(|wb| source(&wb.amount)),
            ),
            Self::EbpfInstruction { size, .. } => portable(matches!(size, 8 | 16)),
            Self::Add {
                dst,
                src1,
                src2,
                width,
                ..
            }
            | Self::Sub {
                dst,
                src1,
                src2,
                width,
                ..
            }
            | Self::Adc {
                dst,
                src1,
                src2,
                width,
                ..
            }
            | Self::Sbb {
                dst,
                src1,
                src2,
                width,
                ..
            }
            | Self::And {
                dst,
                src1,
                src2,
                width,
                ..
            }
            | Self::Or {
                dst,
                src1,
                src2,
                width,
                ..
            }
            | Self::Xor {
                dst,
                src1,
                src2,
                width,
                ..
            } => native(
                [*dst, *src1].into_iter().all(integer) && scalar_source(src2) && scalar(width),
            ),
            Self::Neg {
                dst, src, width, ..
            }
            | Self::Inc {
                dst, src, width, ..
            }
            | Self::Dec {
                dst, src, width, ..
            }
            | Self::Not {
                dst, src, width, ..
            }
            | Self::Bsf {
                dst, src, width, ..
            }
            | Self::Bsr {
                dst, src, width, ..
            }
            | Self::Clz {
                dst, src, width, ..
            }
            | Self::Ctz {
                dst, src, width, ..
            }
            | Self::Popcnt {
                dst, src, width, ..
            }
            | Self::Bswap {
                dst, src, width, ..
            }
            | Self::Cwd {
                dst, src, width, ..
            } => native([*dst, *src].into_iter().all(integer) && scalar(width)),
            Self::Cmp {
                src1, src2, width, ..
            }
            | Self::Test {
                src1, src2, width, ..
            } => native(integer(*src1) && scalar_source(src2) && scalar(width)),
            Self::Cmn {
                src1, src2, width, ..
            } => portable(integer(*src1) && scalar_source(src2) && scalar(width)),
            Self::MulU {
                dst_lo,
                dst_hi,
                src1,
                src2,
                width,
                ..
            }
            | Self::MulS {
                dst_lo,
                dst_hi,
                src1,
                src2,
                width,
                ..
            } => native(
                dst_hi.is_none_or(integer)
                    && [*dst_lo, *src1].into_iter().all(integer)
                    && scalar_source(src2)
                    && scalar(width),
            ),
            Self::MulAdd {
                acc,
                dst,
                src1,
                src2,
                width,
                ..
            }
            | Self::MulSub {
                acc,
                dst,
                src1,
                src2,
                width,
                ..
            } => portable([*dst, *acc, *src1, *src2].into_iter().all(integer) && scalar(width)),
            Self::DivU {
                quot,
                rem,
                src1,
                src2,
                width,
                ..
            }
            | Self::DivS {
                quot,
                rem,
                src1,
                src2,
                width,
                ..
            } => portable(
                rem.is_none_or(integer)
                    && [*quot, *src1].into_iter().all(integer)
                    && scalar_source(src2)
                    && scalar(width),
            ),
            Self::AndNot {
                dst,
                src1,
                src2,
                width,
                ..
            } => portable(
                [*dst, *src1].into_iter().all(integer) && scalar_source(src2) && scalar(width),
            ),
            Self::Shl {
                amount,
                dst,
                src,
                width,
                ..
            }
            | Self::Shr {
                amount,
                dst,
                src,
                width,
                ..
            }
            | Self::Sar {
                amount,
                dst,
                src,
                width,
                ..
            }
            | Self::Rol {
                amount,
                dst,
                src,
                width,
                ..
            }
            | Self::Ror {
                amount,
                dst,
                src,
                width,
                ..
            }
            | Self::Rcl {
                amount,
                dst,
                src,
                width,
                ..
            }
            | Self::Rcr {
                amount,
                dst,
                src,
                width,
                ..
            } => native(
                [*dst, *src].into_iter().all(integer) && scalar_source(amount) && scalar(width),
            ),
            Self::Shld {
                amount,
                dst,
                src,
                width,
                ..
            }
            | Self::Shrd {
                amount,
                dst,
                src,
                width,
                ..
            } => native(
                [*dst, *src].into_iter().all(integer) && scalar_source(amount) && word(width),
            ),
            Self::X86NddDoubleShift {
                amount,
                base,
                dst,
                fill,
                width,
                ..
            } => native(
                [*dst, *base, *fill].into_iter().all(integer)
                    && scalar_source(amount)
                    && word(width),
            ),
            Self::ArmRegShift {
                amount,
                dst,
                src,
                width,
                ..
            } => portable(
                [*dst, *src].into_iter().all(integer) && scalar_source(amount) && scalar(width),
            ),
            Self::ArmDpRegShift { dst, kind, rn, .. } => {
                portable(kind.uses_rn() == rn.is_some() && kind.writes_result() == dst.is_some())
            }
            Self::BidirShift {
                amount,
                dst,
                kind,
                src,
                width,
                ..
            } => portable(
                integer(*dst) && source(src) && scalar_source(amount) && *kind < 4 && wide(width),
            ),
            Self::SatN {
                dst,
                sat_bits,
                src,
                width,
                ..
            } => portable(
                integer(*dst) && source(src) && scalar(width) && (1..=64).contains(sat_bits),
            ),
            Self::ClMul {
                elem_bits,
                lanes,
                src1,
                src2,
                ..
            } => portable(
                source(src1)
                    && scalar_source(src2)
                    && matches!((*elem_bits, *lanes), (16, 2) | (32, 1) | (64, 1)),
            ),
            Self::Crc32C {
                dst,
                crc,
                data,
                data_width,
            } => native([*dst, *crc, *data].into_iter().all(integer) && scalar(data_width)),
            Self::CmpyW128Sat { w0, w1, w2, w3, .. } => {
                portable([*w0, *w1, *w2, *w3].into_iter().all(|index| index < 2))
            }
            Self::SatOrigShl {
                amount,
                dst,
                src,
                width,
                ..
            } => portable(integer(*dst) && source(src) && scalar_source(amount) && scalar(width)),
            Self::Bt {
                index, src, width, ..
            } => native(integer(*src) && source(index) && scalar(width)),
            Self::Bts {
                dst,
                index,
                src,
                width,
                ..
            }
            | Self::Btr {
                dst,
                index,
                src,
                width,
                ..
            }
            | Self::Btc {
                dst,
                index,
                src,
                width,
                ..
            } => native([*dst, *src].into_iter().all(integer) && source(index) && scalar(width)),
            Self::Bextr {
                control,
                dst,
                src,
                width,
                ..
            } => native([*dst, *src, *control].into_iter().all(integer) && scalar(width)),
            Self::Bzhi {
                dst,
                index,
                src,
                width,
                ..
            } => native([*dst, *src, *index].into_iter().all(integer) && scalar(width)),
            Self::X86Bls {
                dst, src, width, ..
            }
            | Self::X86Tbm {
                dst, src, width, ..
            } => portable([*dst, *src].into_iter().all(integer) && wide(width)),
            Self::X86Adx {
                dst,
                src1,
                src2,
                width,
                ..
            } => portable([*dst, *src1, *src2].into_iter().all(integer) && wide(width)),
            Self::Pdep {
                dst,
                mask,
                src,
                width,
                ..
            }
            | Self::Pext {
                dst,
                mask,
                src,
                width,
                ..
            } => native([*dst, *src, *mask].into_iter().all(integer) && scalar(width)),
            Self::X86Count {
                dst, src, width, ..
            } => native([*dst, *src].into_iter().all(integer) && word(width)),
            Self::Rbit {
                dst, src, width, ..
            } => portable([*dst, *src].into_iter().all(integer) && scalar(width)),
            Self::Bfx {
                lsb,
                op_width,
                width_bits,
                ..
            }
            | Self::Bfi {
                lsb,
                op_width,
                width_bits,
                ..
            } => portable(
                scalar(op_width)
                    && *width_bits != 0
                    && u32::from(*lsb) + u32::from(*width_bits) <= op_width.bits(),
            ),
            Self::Mov { dst, src, width } => {
                native(integer(*dst) && scalar_source(src) && scalar(width))
            }
            Self::CMove {
                dst, src, width, ..
            } => native(integer(*dst) && integer(*src) && scalar(width)),
            Self::Select {
                dst,
                cond,
                src_true,
                src_false,
                width,
            } => portable(
                [*dst, *cond, *src_true, *src_false]
                    .into_iter()
                    .all(integer)
                    && scalar(width),
            ),
            Self::ZeroExtend {
                from_width,
                to_width,
                ..
            }
            | Self::SignExtend {
                from_width,
                to_width,
                ..
            } => native(from_width.bits() <= to_width.bits() && scalar(to_width)),
            Self::Truncate {
                from_width,
                to_width,
                ..
            } => portable(from_width.bits() >= to_width.bits() && scalar(from_width)),
            Self::Lea { dst, addr } => native(integer(*dst) && address(addr)),
            Self::X86Lea {
                addr, dst, width, ..
            } => native(integer(*dst) && address(addr) && word(width)),
            Self::Xchg {
                reg1, reg2, width, ..
            } => native([*reg1, *reg2].into_iter().all(integer) && scalar(width)),
            Self::X86Xadd(op) => portable(op.is_valid()),
            Self::X86Cmpxchg(op) => portable(op.is_valid()),
            Self::LoadPair {
                addr,
                width,
                dst1: a,
                dst2: b,
            }
            | Self::StorePair {
                addr,
                width,
                src1: a,
                src2: b,
            } => portable(
                address(addr)
                    && match (a, b) {
                        (
                            VReg::Arch(ArchReg::Arm(ArmReg::V(_))),
                            VReg::Arch(ArchReg::Arm(ArmReg::V(_))),
                        ) => matches!(width, MemWidth::B4 | MemWidth::B8 | MemWidth::B16),
                        _ => width.bytes() <= 8,
                    },
            ),
            Self::Load { addr, width, .. }
            | Self::Store { addr, width, .. }
            | Self::PredLoad { addr, width, .. }
            | Self::AtomicRmw { addr, width, .. }
            | Self::Cas { addr, width, .. }
            | Self::LoadExclusive { addr, width, .. }
            | Self::StoreExclusive { addr, width, .. } => {
                portable(address(addr) && width.bytes() <= 8)
            }
            Self::AtomicLoad {
                addr,
                width,
                order,
                dst,
            } => portable(
                integer(*dst)
                    && address(addr)
                    && width.bytes() <= 8
                    && !matches!(order, MemoryOrder::Release | MemoryOrder::AcqRel),
            ),
            Self::AtomicStore {
                addr,
                width,
                order,
                src,
            } => portable(
                integer(*src)
                    && address(addr)
                    && width.bytes() <= 8
                    && !matches!(order, MemoryOrder::Acquire | MemoryOrder::AcqRel),
            ),
            Self::HexagonLoadBytes { addr, width, .. } => {
                portable(address(addr) && matches!(width, MemWidth::B2 | MemWidth::B4))
            }
            Self::HexagonZeroLine { addr, .. }
            | Self::Prefetch { addr, .. }
            | Self::CheckMemoryAlignment { addr, .. }
            | Self::X86CacheControl { addr, .. }
            | Self::X86LoadMxcsr { addr, .. }
            | Self::X86StoreMxcsr { addr, .. }
            | Self::X86FxSave { addr, .. }
            | Self::X86FxRstor { addr, .. }
            | Self::X86XSave { addr, .. }
            | Self::X86XRstor { addr, .. }
            | Self::X86Cmpxchg8b16b { addr, .. } => portable(address(addr)),
            Self::PredStore {
                addr, src, width, ..
            } => portable(source(src) && address(addr) && width.bytes() <= 8),
            Self::RepStos { width, .. } | Self::RepMovs { width, .. } => {
                portable(width.bytes() <= 8)
            }
            Self::X86String {
                address_width,
                width,
                ..
            } => portable(width.bytes() <= 8 && word(address_width)),
            Self::CasPair {
                addr,
                failure_order,
                ..
            } => portable(
                address(addr)
                    && !matches!(failure_order, MemoryOrder::Release | MemoryOrder::AcqRel),
            ),
            Self::AtomicCmpXadd { addr, width, .. }
            | Self::X86Sse4aMovntStore { addr, width, .. } => {
                portable(address(addr) && matches!(width, MemWidth::B4 | MemWidth::B8))
            }
            Self::SpinHint
            | Self::Fence { .. }
            | Self::SetAC { .. }
            | Self::X86RequireApx
            | Self::X86RequireSse4a
            | Self::X86RequireTbm
            | Self::X86RequireXop
            | Self::X86Cli { .. }
            | Self::X86Sti { .. }
            | Self::X86ReadPid { .. }
            | Self::X86XGetBv { .. }
            | Self::X86XSetBv { .. }
            | Self::X86Clts
            | Self::X86CacheMaintenance { .. }
            | Self::X86Msr(..)
            | Self::X86ReadControl { .. }
            | Self::X86FastSystemTransfer(..)
            | Self::X86WriteControl { .. }
            | Self::X86ReadDebug { .. }
            | Self::X86WriteDebug { .. }
            | Self::X86SwapGs { .. }
            | Self::X86Pkru { .. }
            | Self::TestCondition { .. }
            | Self::X86ReadTsc(..)
            | Self::X86ReadPmc(..)
            | Self::X86Cpuid { .. }
            | Self::Nop => native(true),
            Self::HexagonGuestRead { index, .. } | Self::HexagonGuestWrite { index, .. } => {
                portable(*index < 32)
            }
            Self::HexagonCheckGprWrites { mask, .. } => portable(*mask != 0),
            Self::X86CheckAlignment {
                addr, alignment, ..
            } => portable(address(addr) && alignment.is_power_of_two()),
            Self::X86CheckAlignmentAc {
                access_size,
                addr,
                alignment,
                ..
            } => portable(address(addr) && alignment.is_power_of_two() && *access_size != 0),
            Self::X86CheckStore { addr, bytes, .. } => {
                portable(address(addr) && *bytes > 0 && *bytes <= 64)
            }
            Self::FAdd {
                dst, src1, src2, ..
            }
            | Self::FSub {
                dst, src1, src2, ..
            }
            | Self::FMul {
                dst, src1, src2, ..
            }
            | Self::FDiv {
                dst, src1, src2, ..
            }
            | Self::FMin {
                dst, src1, src2, ..
            }
            | Self::FMax {
                dst, src1, src2, ..
            } => portable([*dst, *src1, *src2].into_iter().all(float)),
            Self::FFma {
                dst,
                src1,
                src2,
                src3,
                ..
            } => portable([*dst, *src1, *src2, *src3].into_iter().all(float)),
            Self::FAbs { dst, src, .. }
            | Self::FNeg { dst, src, .. }
            | Self::FSqrt { dst, src, .. }
            | Self::FConvert { dst, src, .. }
            | Self::FRound { dst, src, .. } => portable([*dst, *src].into_iter().all(float)),
            Self::FCmp { src1, src2, .. } => {
                portable(float(*src1) && (float(*src2) || *src2 == VReg::Imm(0)))
            }
            Self::X86VectorFpCompare {
                dst,
                src1,
                src2,
                mask_destination,
                scalar,
                elem,
                lanes,
                mask,
                predicate,
                width,
                ..
            } => portable(
                (if *mask_destination {
                    mask_reg(*dst)
                } else {
                    vector(*dst)
                }) && vector(*src1)
                    && vector(*src2)
                    && elem.is_float()
                    && (!*scalar || *lanes == 1)
                    && mask.is_none_or(mask_reg)
                    && fits(*lanes, *elem, width.bytes())
                    && *predicate < 32,
            ),
            Self::X86GetExponent {
                dst,
                elem,
                lanes,
                mask,
                width,
                ..
            }
            | Self::X86GetMantissa {
                dst,
                elem,
                lanes,
                mask,
                width,
                ..
            }
            | Self::X86RoundScale {
                dst,
                elem,
                lanes,
                mask,
                width,
                ..
            }
            | Self::X86Reduce {
                dst,
                elem,
                lanes,
                mask,
                width,
                ..
            }
            | Self::X86Range {
                dst,
                elem,
                lanes,
                mask,
                width,
                ..
            }
            | Self::X86FixupImm {
                dst,
                elem,
                lanes,
                mask,
                width,
                ..
            }
            | Self::X86Exp2 {
                dst,
                elem,
                lanes,
                mask,
                width,
                ..
            }
            | Self::X86Recip14 {
                dst,
                elem,
                lanes,
                mask,
                width,
                ..
            }
            | Self::X86Rsqrt14 {
                dst,
                elem,
                lanes,
                mask,
                width,
                ..
            }
            | Self::X86Recip28 {
                dst,
                elem,
                lanes,
                mask,
                width,
                ..
            }
            | Self::X86Rsqrt28 {
                dst,
                elem,
                lanes,
                mask,
                width,
                ..
            }
            | Self::X86ScaleF {
                dst,
                elem,
                lanes,
                mask,
                width,
                ..
            } => portable(
                vector(*dst) && mask.is_none_or(mask_reg) && fits(*lanes, *elem, width.bytes()),
            ),
            Self::X86RecipFp16 {
                dst,
                lanes,
                mask,
                width,
                ..
            }
            | Self::X86RsqrtFp16 {
                dst,
                lanes,
                mask,
                width,
                ..
            } => portable(
                vector(*dst)
                    && mask.is_none_or(mask_reg)
                    && *lanes > 0
                    && u32::from(*lanes) * 2 <= width.bytes(),
            ),
            Self::X86FpToInt {
                dst,
                src,
                elem,
                int_width,
                ..
            }
            | Self::X86ScalarFpToIntSat {
                dst,
                src,
                elem,
                int_width,
                ..
            } => portable(integer(*dst) && vector(*src) && elem.is_float() && wide(int_width)),
            Self::X86IntToFp {
                dst,
                src,
                merge,
                elem,
                int_width,
                ..
            } => portable(
                vector(*dst)
                    && vector(*merge)
                    && integer(*src)
                    && elem.is_float()
                    && wide(int_width),
            ),
            // AArch64 conversions can have a vector register on the integer side.
            Self::IntToFp { dst, int_width, .. }
            | Self::FpToInt {
                src: dst,
                int_width,
                ..
            } => portable(float(*dst) && scalar(int_width)),
            Self::X86FpConvert { mask, .. }
            | Self::X86FourFma { mask, .. }
            | Self::X86FourDotProduct { mask, .. }
            | Self::X86PermuteBytesWords { mask, .. }
            | Self::VShuffleBitQM { mask, .. }
            | Self::X86NarrowInt { mask, .. }
            | Self::X86PackedShiftVariable { mask, .. }
            | Self::X86PackedRotate { mask, .. }
            | Self::X86TernaryLogic { mask, .. }
            | Self::X86PackedFunnelShift { mask, .. }
            | Self::X86MultiShiftQB { mask, .. } => portable(mask.is_none_or(mask_reg)),
            Self::X86PackedFpConvert {
                dst,
                src,
                mask,
                lanes,
                from,
                to,
                dst_width,
                ..
            } => portable(
                vector(*dst)
                    && vector(*src)
                    && mask.is_none_or(mask_reg)
                    && from.is_float()
                    && to.is_float()
                    && fits(*lanes, *from, 64)
                    && fits(*lanes, *to, dst_width.bytes()),
            ),
            Self::X86PackedIntToFp {
                dst,
                src,
                mask,
                lanes,
                int_elem,
                fp_elem,
                src_width,
                dst_width,
                ..
            }
            | Self::X86PackedFpToInt {
                dst,
                src,
                mask,
                lanes,
                int_elem,
                fp_elem,
                src_width,
                dst_width,
                ..
            } => {
                let (from, to) = if matches!(self, Self::X86PackedIntToFp { .. }) {
                    (*int_elem, *fp_elem)
                } else {
                    (*fp_elem, *int_elem)
                };
                portable(
                    !int_elem.is_float()
                        && fp_elem.is_float()
                        && packed_conversion(
                            *src, *dst, *mask, *lanes, from, to, *src_width, *dst_width,
                        ),
                )
            }
            Self::X86PackedIntToFp16 {
                dst,
                src,
                mask,
                lanes,
                int_elem,
                src_width,
                dst_width,
                ..
            }
            | Self::X86PackedFp16ToInt {
                dst,
                src,
                mask,
                lanes,
                int_elem,
                src_width,
                dst_width,
                ..
            } => {
                let (from, to) = if matches!(self, Self::X86PackedIntToFp16 { .. }) {
                    (*int_elem, VecElementType::F16)
                } else {
                    (VecElementType::F16, *int_elem)
                };
                portable(
                    !int_elem.is_float()
                        && packed_conversion(
                            *src, *dst, *mask, *lanes, from, to, *src_width, *dst_width,
                        ),
                )
            }
            Self::X86PackedFpConvertStore {
                addr,
                src,
                lanes,
                mask,
                ..
            } => portable(
                address(addr)
                    && vector(*src)
                    && mask.is_none_or(mask_reg)
                    && fits(*lanes, VecElementType::F32, 64),
            ),
            Self::X86Round {
                dst,
                elem,
                lanes,
                width,
                ..
            } => portable(vector(*dst) && fits(*lanes, *elem, width.bytes())),
            Self::X86FpBinary {
                dst,
                elem,
                lanes,
                mask,
                ..
            } => portable(vector(*dst) && mask.is_none_or(mask_reg) && fits(*lanes, *elem, 64)),
            Self::VCmp {
                dst,
                elem,
                lanes,
                src1,
                src2,
                ..
            } => portable(
                vector(*dst)
                    && vector(*src1)
                    && (vector(*src2) || *src2 == VReg::Imm(0))
                    && fits(*lanes, *elem, capacity(*dst)),
            ),
            Self::VAdd {
                dst,
                elem,
                lanes,
                src1,
                src2,
                ..
            }
            | Self::VSub {
                dst,
                elem,
                lanes,
                src1,
                src2,
                ..
            }
            | Self::VAddSubSat {
                dst,
                elem,
                lanes,
                src1,
                src2,
                ..
            }
            | Self::VMax {
                dst,
                elem,
                lanes,
                src1,
                src2,
                ..
            }
            | Self::VX86MinMax {
                dst,
                elem,
                lanes,
                src1,
                src2,
                ..
            }
            | Self::VMul {
                dst,
                elem,
                lanes,
                src1,
                src2,
                ..
            }
            | Self::VDiv {
                dst,
                elem,
                lanes,
                src1,
                src2,
                ..
            }
            | Self::VFMinMaxNm {
                dst,
                elem,
                lanes,
                src1,
                src2,
                ..
            }
            | Self::VPermute2 {
                dst,
                elem,
                lanes,
                src1,
                src2,
                ..
            }
            | Self::VLane {
                dst,
                elem,
                lanes,
                src1,
                src2,
                ..
            }
            | Self::VNavg {
                dst,
                elem,
                lanes,
                src1,
                src2,
                ..
            }
            | Self::VMin {
                dst,
                elem,
                lanes,
                src1,
                src2,
                ..
            }
            | Self::VFma {
                dst,
                elem,
                lanes,
                src1,
                src2,
                ..
            } => portable(
                [*dst, *src1, *src2].into_iter().all(vector) && fits(*lanes, *elem, capacity(*dst)),
            ),
            Self::VUnary {
                dst,
                elem,
                lanes,
                src,
                ..
            }
            | Self::VLaneCond {
                dst,
                elem,
                lanes,
                src,
                ..
            }
            | Self::VShiftV {
                dst,
                elem,
                lanes,
                src,
                ..
            } => portable(
                [*dst, *src].into_iter().all(vector) && fits(*lanes, *elem, capacity(*dst)),
            ),
            Self::X86Sqrt {
                dst, elem, lanes, ..
            } => portable(vector(*dst) && fits(*lanes, *elem, 64)),
            Self::VReduce { elem, lanes, .. } | Self::VCmpToQ { elem, lanes, .. } => {
                portable(fits(*lanes, *elem, 128))
            }
            Self::VTableLookup {
                dst,
                lanes,
                num_tables,
                ..
            } => portable(
                vector(*dst)
                    && *lanes > 0
                    && u32::from(*lanes) <= 128
                    && (1..=4).contains(num_tables),
            ),
            Self::VAnd {
                dst, src1, src2, ..
            }
            | Self::VAndNot {
                dst, src1, src2, ..
            }
            | Self::VOr {
                dst, src1, src2, ..
            }
            | Self::VXor {
                dst, src1, src2, ..
            }
            | Self::VPack {
                dst, src1, src2, ..
            }
            | Self::VDealB4W {
                dst, src1, src2, ..
            }
            | Self::VShuffleEO {
                dst, src1, src2, ..
            }
            | Self::VAddSubMixedSat {
                dst, src1, src2, ..
            }
            | Self::VMulSubLane {
                dst, src1, src2, ..
            }
            | Self::VMulSubLaneFrac {
                dst, src1, src2, ..
            }
            | Self::VMulSubLaneSh {
                dst, src1, src2, ..
            }
            | Self::VMulEvenWiden {
                dst, src1, src2, ..
            }
            | Self::VSadBytes {
                dst, src1, src2, ..
            } => portable([*dst, *src1, *src2].into_iter().all(vector)),
            Self::VBitSelect { dst, .. }
            | Self::VSatDW { dst, .. }
            | Self::VNarrowShiftV { dst, .. } => portable(vector(*dst)),
            Self::ArmSimdLong(op) => portable(op.shape_valid()),
            Self::ArmSimdNarrow(op) => portable(op.shape_valid()),
            Self::ArmSimdSaturating(op) => portable(op.shape_valid()),
            Self::X86Fma(op) => portable(
                op.shape_valid()
                    && [op.dst, op.src1, op.src2, op.src3].into_iter().all(vector)
                    && op.mask.is_none_or(mask_reg),
            ),
            Self::VWidenMul {
                dst_hi,
                dst_lo,
                src1,
                src2,
                ..
            }
            | Self::VWidenAddSub {
                dst_hi,
                dst_lo,
                src1,
                src2,
                ..
            }
            | Self::VShuffleEOPair {
                dst_hi,
                dst_lo,
                src1,
                src2,
                ..
            }
            | Self::VMulWord64Pair {
                dst_hi,
                dst_lo,
                src1,
                src2,
                ..
            } => portable([*src1, *src2, *dst_lo, *dst_hi].into_iter().all(vector)),
            Self::VWidenExt {
                dst_hi,
                dst_lo,
                src,
                ..
            }
            | Self::VUnpackOAcc {
                dst_hi,
                dst_lo,
                src,
                ..
            }
            | Self::VMpyHsatAcc {
                dst_hi,
                dst_lo,
                src,
                ..
            }
            | Self::VAsrInto {
                dst_hi,
                dst_lo,
                src,
                ..
            } => portable([*src, *dst_lo, *dst_hi].into_iter().all(vector)),
            Self::VLaneUnary {
                dst,
                elem,
                lanes,
                op,
                src,
                ..
            } => portable(
                [*dst, *src].into_iter().all(vector)
                    && fits(*lanes, *elem, capacity(*dst))
                    && *op < 8,
            ),
            Self::VShiftAcc {
                amount,
                dst,
                elem,
                lanes,
                src,
                ..
            }
            | Self::VShift {
                amount,
                dst,
                elem,
                lanes,
                src,
                ..
            } => portable(
                [*dst, *src].into_iter().all(vector)
                    && scalar_source(amount)
                    && fits(*lanes, *elem, capacity(*dst)),
            ),
            Self::VPackSat {
                block_lanes,
                dst,
                src1,
                src2,
                src_elem,
                src_lanes,
                ..
            } => portable(
                [*dst, *src1, *src2].into_iter().all(vector)
                    && *src_lanes > 0
                    && u32::from(*src_lanes) * src_elem.bytes() <= 128
                    && *block_lanes != 0
                    && src_lanes.is_multiple_of(*block_lanes),
            ),
            Self::VLut16 {
                dst_hi,
                dst_lo,
                sel,
                ..
            } => portable([*dst_lo, *dst_hi].into_iter().all(vector) && source(sel)),
            Self::VLut { dst, sel, .. } => portable(vector(*dst) && source(sel)),
            Self::VDelta { dst, src, .. }
            | Self::VShuffle2 { dst, src, .. }
            | Self::VLut4 { dst, src, .. }
            | Self::VRotr { dst, src, .. }
            | Self::VMpaHhSat { dst, src, .. }
            | Self::VCvtBF16ToFP32 { dst, src, .. } => {
                portable([*dst, *src].into_iter().all(vector))
            }
            Self::VShuffVdd {
                amount,
                dst_hi,
                dst_lo,
                ..
            }
            | Self::VDealVdd {
                amount,
                dst_hi,
                dst_lo,
                ..
            } => portable([*dst_lo, *dst_hi].into_iter().all(vector) && scalar_source(amount)),
            Self::VAlign {
                amount,
                dst,
                src1,
                src2,
                ..
            } => portable([*dst, *src1, *src2].into_iter().all(vector) && scalar_source(amount)),
            Self::VShuffleDeal { amount, .. } => portable(scalar_source(amount)),
            Self::VShuffEqQ { stride, .. } => portable(matches!(stride, 1 | 2)),
            Self::V6Mpy {
                dst_hi,
                dst_lo,
                phase,
                ..
            } => portable([*dst_lo, *dst_hi].into_iter().all(vector) && *phase < 4),
            Self::VHist { input, kind, .. } => portable(address(input) && *kind < 3),
            Self::VHistReg { kind, .. } => portable(*kind < 3),
            Self::VPrefixSumQ {
                dst, elem, lanes, ..
            } => portable(vector(*dst) && fits(*lanes, *elem, capacity(*dst))),
            Self::VMulShiftSat {
                dst,
                lanes,
                src1,
                src2,
                src_elem,
                ..
            } => portable(
                [*dst, *src1, *src2].into_iter().all(vector)
                    && *lanes > 0
                    && u32::from(*lanes) * src_elem.bytes() <= 128,
            ),
            Self::VNarrowShiftSat {
                amount,
                dst,
                sat,
                src_elem,
                ..
            } => portable(
                vector(*dst)
                    && scalar_source(amount)
                    && *sat < 3
                    && matches!(src_elem, VecElementType::I16 | VecElementType::I32),
            ),
            Self::VPairPairReduceMul { dst_hi, dst_lo, .. } => {
                portable([*dst_lo, *dst_hi].into_iter().all(vector))
            }
            Self::VPairReduceMul {
                dst_hi,
                dst_lo,
                src2,
                ..
            }
            | Self::VSlideReduceMul {
                dst_hi,
                dst_lo,
                src2,
                ..
            }
            | Self::VRotReduceMulPair {
                dst_hi,
                dst_lo,
                src2,
                ..
            } => portable([*src2, *dst_lo, *dst_hi].into_iter().all(vector)),
            Self::VReduceMul {
                dst,
                src1,
                src2,
                taps,
                ..
            } => {
                portable([*dst, *src1, *src2].into_iter().all(vector) && matches!(taps, 1 | 2 | 4))
            }
            Self::VMov { dst, src, .. } => portable(vector(*src) && vector(*dst)),
            Self::VInsertLane {
                dst,
                elem,
                lane,
                vec,
                ..
            } => portable(
                vector(*vec) && vector(*dst) && u32::from(*lane) < capacity(*vec) / elem.bytes(),
            ),
            Self::VExtractLane {
                elem, lane, vec, ..
            } => portable(vector(*vec) && u32::from(*lane) < capacity(*vec) / elem.bytes()),
            Self::VShuffle {
                dst,
                elem,
                lanes,
                src1,
                ..
            } => portable(
                [*dst, *src1].into_iter().all(vector) && fits(*lanes, *elem, capacity(*dst)),
            ),
            Self::VInterleave {
                block_lanes,
                dst,
                elem,
                lanes,
                src1,
                src2,
                ..
            }
            | Self::VHorizontalBin {
                block_lanes,
                dst,
                elem,
                lanes,
                src1,
                src2,
                ..
            } => portable(
                [*dst, *src1, *src2].into_iter().all(vector)
                    && fits(*lanes, *elem, capacity(*dst))
                    && *block_lanes != 0
                    && lanes.is_multiple_of(*block_lanes),
            ),
            Self::VByteShuffle {
                block_lanes,
                dst,
                lanes,
                src,
                ..
            } => portable(
                [*dst, *src].into_iter().all(vector)
                    && *lanes > 0
                    && u32::from(*lanes) <= 128
                    && *block_lanes != 0
                    && lanes.is_multiple_of(*block_lanes),
            ),
            Self::VLoad { addr, dst, .. } | Self::PredVLoad { addr, dst, .. } => {
                portable(vector(*dst) && address(addr))
            }
            Self::VStore { addr, src, .. } => portable(vector(*src) && address(addr)),
            Self::X86Enter(op) => portable(word(&op.width) && op.nesting_level < 32),
            Self::X86StackFlags(op) => portable(word(&op.width)),
            Self::IoIn { width, .. } | Self::IoOut { width, .. } => portable(width.bytes() <= 4),
            Self::VBroadcast {
                dst, elem, lanes, ..
            } => portable(vector(*dst) && fits(*lanes, *elem, capacity(*dst))),
            Self::X86FP16Fma {
                dst, lanes, mask, ..
            } => portable(
                vector(*dst)
                    && mask.is_none_or(mask_reg)
                    && *lanes > 0
                    && u32::from(*lanes) * 2 <= 64,
            ),
            Self::X86FP16Complex { mask, pairs, .. } => {
                portable(mask.is_none_or(mask_reg) && (1..=16).contains(pairs))
            }
            Self::VDotProduct {
                dst,
                mask,
                src1,
                src2,
                ..
            }
            | Self::VMultiplyAdd52 {
                dst,
                mask,
                src1,
                src2,
                ..
            }
            | Self::VDotProductBF16 {
                dst,
                mask,
                src1,
                src2,
                ..
            }
            | Self::VMinMax {
                dst,
                mask,
                src1,
                src2,
                ..
            }
            | Self::VMpsadbw {
                dst,
                mask,
                src1,
                src2,
                ..
            }
            | Self::VDotProductExt {
                dst,
                mask,
                src1,
                src2,
                ..
            } => {
                portable([*dst, *src1, *src2].into_iter().all(vector) && mask.is_none_or(mask_reg))
            }
            Self::VPopcnt { dst, mask, src, .. }
            | Self::VLeadingZeros { dst, mask, src, .. }
            | Self::VConflict { dst, mask, src, .. }
            | Self::VCompress { dst, mask, src, .. }
            | Self::VExpand { dst, mask, src, .. }
            | Self::VCvtFpToIntSat { dst, mask, src, .. } => {
                portable([*dst, *src].into_iter().all(vector) && mask.is_none_or(mask_reg))
            }
            Self::VPermute { dst, src1, .. } => portable([*dst, *src1].into_iter().all(vector)),
            Self::VCvtFP32ToBF16 {
                dst, mask, src1, ..
            } => portable([*dst, *src1].into_iter().all(vector) && mask.is_none_or(mask_reg)),
            Self::VFP16Arith {
                dst,
                lanes,
                mask,
                src1,
                src2,
                width,
                ..
            } => portable(
                [*dst, *src1, *src2].into_iter().all(vector)
                    && mask.is_none_or(mask_reg)
                    && *lanes > 0
                    && u32::from(*lanes) * 2 <= width.bytes(),
            ),
            Self::X86MovMask {
                dst_width,
                elem,
                lanes,
                ..
            } => portable(fits(*lanes, *elem, 64) && scalar(dst_width)),
            Self::X86MovdQ { width, .. } => portable(wide(width)),
            Self::X86PackedStringCompare {
                len1,
                len2,
                length_width,
                ..
            } => portable(wide(length_width) && len1.is_some() == len2.is_some()),
            Self::X86XopPackedBit { count, .. } => portable(source(count)),
            Self::X86Sse4aBitfield { index, length, .. } => native(matches!(
                (length, index),
                (None, None) | (Some(0..=63), Some(0..=63))
            )),
            Self::X86X87Control { kind, addr } => x87(x87_control(*kind, addr)),
            Self::X86X87Data {
                kind,
                addr,
                fop,
                st,
            } => x87(x87_data(*kind, addr) && *st < 8 && *fop <= 0x7ff),
            Self::X86Opmask(op) => portable(opmask(op)),
            Self::X86Random { dst, width, .. } => native(integer(*dst) && word(width)),
            Self::X86Smsw(op) => native(match &op.target {
                X86SmswTarget::Register { width, .. } => word(width),
                X86SmswTarget::Memory { addr } => address(addr),
            }),
            Self::X86SystemSelectorStore(op) => native(match &op.target {
                X86SystemSelectorTarget::Register { width, .. } => word(width),
                X86SystemSelectorTarget::Memory { addr } => address(addr),
                X86SystemSelectorTarget::Stack { width, .. } => {
                    matches!(width, MemWidth::B2 | MemWidth::B8)
                }
            }),
            Self::X86SystemSelectorLoad(op) => native(match &op.source {
                X86SystemSelectorSource::Register { .. } => true,
                X86SystemSelectorSource::Memory { addr, width, .. } => {
                    address(addr) && matches!(width, MemWidth::B2 | MemWidth::B8)
                }
                X86SystemSelectorSource::FarPointer {
                    addr, offset_width, ..
                } => address(addr) && word(offset_width),
                X86SystemSelectorSource::Stack { width, .. } => {
                    matches!(width, MemWidth::B2 | MemWidth::B8)
                }
            }),
            Self::X86SelectorVerify(op) => native(match &op.source {
                X86SelectorVerifySource::Register { .. } => true,
                X86SelectorVerifySource::Memory { addr, .. } => address(addr),
            }),
            Self::X86SelectorQuery(op) => native(
                word(&op.width)
                    && match &op.source {
                        X86SelectorQuerySource::Register { .. } => true,
                        X86SelectorQuerySource::Memory { addr, .. } => address(addr),
                    },
            ),
            Self::X86FarJump(op) => native(word(&op.offset_width) && address(&op.addr)),
            Self::X86FarCall(op) => native(word(&op.offset_width) && address(&op.addr)),
            Self::X86FarReturn(op) => native(word(&op.offset_width)),
            Self::X86Lmsw(op) => native(match &op.source {
                X86LmswSource::Register { .. } => true,
                X86LmswSource::Memory { addr, .. } => address(addr),
            }),
            Self::X86DescriptorTableStore(op) => native(address(&op.addr)),
            Self::X86DescriptorTableLoad(op) => native(address(&op.addr)),
            Self::X86Invlpg(op) => native(address(&op.addr)),
            Self::X86Invpcid(op) => native(address(&op.addr)),
            Self::X86FsGsBase {
                base,
                operand,
                width,
                ..
            } => native([*operand, *base].into_iter().all(integer) && wide(width)),
            Self::X86MonitorMwait(op) => native(op.addr.as_ref().is_none_or(address)),
            Self::X86WaitPkg(op) => native(match op {
                X86WaitPkgOp::Umonitor { addr, .. } => address(addr),
                X86WaitPkgOp::Tpause { .. } | X86WaitPkgOp::Umwait { .. } => true,
            }),
            Self::SetCC { dst, width, .. } => native(integer(*dst) && scalar(width)),
            Self::RvFp { rm_field, xlen, .. } => portable(matches!(xlen, 32 | 64) && *rm_field < 8),
            Self::RvIntCrypto { xlen, .. } | Self::RvVector { xlen, .. } => {
                portable(matches!(xlen, 32 | 64))
            }
        }
    }
}
