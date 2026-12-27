//! State classes of the operations in a region.

use rax_smir::ir::SmirBlock;
use rax_smir::ir::ops::{OpKind, X86SystemSelector, X86SystemSelectorLoadOp};
use rax_smir::ir::types::FenceKind;

/// Whether the operation belongs to a serializing instruction (Intel SDM
/// Vol. 3A, "Serializing Instructions"). The helpers of INVLPG, INVPCID and
/// WRMSR report themselves to the CPU, and the others need the caller of the
/// region for that.
pub(in crate::cpu::jit) fn is_serializing(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::Fence {
            kind: FenceKind::ISync | FenceKind::InstructionSerialize
        } | OpKind::X86Cpuid { .. }
            | OpKind::X86CacheMaintenance { .. }
            | OpKind::X86WriteControl { .. }
            | OpKind::X86Lmsw(..)
            | OpKind::X86WriteDebug { .. }
            | OpKind::X86DescriptorTableLoad(..)
    ) || matches!(kind, OpKind::X86SystemSelectorLoad(_) if !is_segment_load(kind))
}

/// Whether the operation loads ES, SS, DS, FS or GS.
///
/// Its helper, or the callout for it, leaves the bases of the segments in the
/// register file. A region with such an operation can follow others: 64-bit code
/// does not depend on the descriptors, and a callout compares the mode.
pub(in crate::cpu::jit) fn is_segment_load(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::X86SystemSelectorLoad(X86SystemSelectorLoadOp {
            selector: X86SystemSelector::Es
                | X86SystemSelector::Ss
                | X86SystemSelector::Ds
                | X86SystemSelector::Fs
                | X86SystemSelector::Gs,
            ..
        })
    )
}

/// Whether the operation is a far JMP, CALL or RET, SYSENTER or SYSEXIT of 64-bit
/// code.
///
/// Its helper loads CS and possibly SS into the CPU, and the region ends behind
/// it. A region with such an operation can follow others, and the chain goes on
/// in the state that the helper leaves.
pub(in crate::cpu::jit) fn is_far_transfer(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::X86FarJump(..)
            | OpKind::X86FarCall(..)
            | OpKind::X86FarReturn(..)
            | OpKind::X86FastSystemTransfer(..)
    )
}

/// Whether the chain can run `block` in the interpreter. The instruction finds
/// the general registers, the flags and the system registers in the CPU then,
/// but not the vector registers and the x87 state.
pub(in crate::cpu::jit) fn can_call_out_of_chain(block: &SmirBlock) -> bool {
    block.ops.iter().all(|op| {
        is_segment_load(&op.kind)
            || is_kernel_control(&op.kind)
            || is_integer_computation(&op.kind) && !is_serializing(&op.kind)
    })
}

/// Whether the operation reads and changes only guest memory, the flags, the
/// general, vector and mask registers, MXCSR and the x87 state.
///
/// A region of such operations needs none of the control, debug and model
/// specific registers in `GuestRegs`, and it cannot change how the CPU
/// translates addresses. Every operation that is not named here counts as one
/// that does.
pub(in crate::cpu::jit) fn is_computation(kind: &OpKind) -> bool {
    is_scalar_computation(kind) || is_vector_computation(kind) || is_evex_computation(kind)
}

/// Whether the operation belongs to CLI, STI, CLAC, STAC, SWAPGS, PUSHF or POPF.
///
/// These instructions change the flags of the system and the base of GS, which
/// every entry into native code loads. The inline TLBs for both values of
/// RFLAGS.AC are ready there as well. A region with such an operation can
/// follow others without the run loop.
pub(in crate::cpu::jit) fn is_kernel_control(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::SetAC { .. }
            | OpKind::X86Cli { .. }
            | OpKind::X86Sti { .. }
            | OpKind::X86SwapGs { .. }
            | OpKind::X86StackFlags(..)
    )
}

/// Whether the operation only reads registers of the system, or writes the base
/// of FS or GS.
///
/// It needs the registers of `load_system_registers`, and changes nothing that
/// the selection of a region or the translation of an address depends on. A
/// region with such an operation can follow others without the run loop.
pub(in crate::cpu::jit) fn is_system_query(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::X86ReadTsc(..)
            | OpKind::X86ReadPmc(..)
            | OpKind::X86ReadPid { .. }
            | OpKind::X86Random { .. }
            | OpKind::X86XGetBv { .. }
            | OpKind::X86XTest { .. }
            | OpKind::X86Smsw(..)
            | OpKind::X86SystemSelectorStore(..)
            | OpKind::X86SelectorQuery(..)
            | OpKind::X86SelectorVerify(..)
            | OpKind::X86DescriptorTableStore(..)
            | OpKind::X86ReadDebug { .. }
            | OpKind::X86FsGsBase { .. }
            | OpKind::X86CacheControl { .. }
            | OpKind::X86Pkru { write: false, .. }
            | OpKind::X86RequireSse4a { .. }
            | OpKind::X86RequireTbm { .. }
            | OpKind::X86RequireXop { .. }
    )
}

/// Whether the operation depends neither on a vector register that it does not
/// name nor on MXCSR.
pub(in crate::cpu::jit) fn is_independent_of_vectors(kind: &OpKind) -> bool {
    is_scalar_computation(kind) || is_kernel_control(kind) || is_system_query(kind)
}

/// Whether the operation reads and changes only guest memory, the flags, the
/// general registers and the x87 state. It can load or store a vector register
/// that it names, but it depends on no other one and not on MXCSR.
fn is_scalar_computation(kind: &OpKind) -> bool {
    is_integer_computation(kind) && !is_serializing(kind)
        || matches!(
            kind,
            OpKind::X86X87Data { .. } | OpKind::X86X87Control { .. }
        )
}

fn is_integer_computation(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::Add { .. }
            | OpKind::Sub { .. }
            | OpKind::MulU { .. }
            | OpKind::MulS { .. }
            | OpKind::DivU { .. }
            | OpKind::DivS { .. }
            | OpKind::Neg { .. }
            | OpKind::Adc { .. }
            | OpKind::Sbb { .. }
            | OpKind::Inc { .. }
            | OpKind::Dec { .. }
            | OpKind::And { .. }
            | OpKind::AndNot { .. }
            | OpKind::Or { .. }
            | OpKind::Xor { .. }
            | OpKind::Not { .. }
            | OpKind::Shl { .. }
            | OpKind::Shr { .. }
            | OpKind::Sar { .. }
            | OpKind::Rol { .. }
            | OpKind::Ror { .. }
            | OpKind::Rcl { .. }
            | OpKind::Rcr { .. }
            | OpKind::Shld { .. }
            | OpKind::Shrd { .. }
            | OpKind::X86NddDoubleShift { .. }
            | OpKind::Cmp { .. }
            | OpKind::Test { .. }
            | OpKind::TestCondition { .. }
            | OpKind::Mov { .. }
            | OpKind::CMove { .. }
            | OpKind::Select { .. }
            | OpKind::SetCC { .. }
            | OpKind::SetCF { .. }
            | OpKind::CmcCF
            | OpKind::SetDF { .. }
            | OpKind::ZeroExtend { .. }
            | OpKind::SignExtend { .. }
            | OpKind::Truncate { .. }
            | OpKind::Cwd { .. }
            | OpKind::Bswap { .. }
            | OpKind::Rbit { .. }
            | OpKind::Crc32C { .. }
            | OpKind::Bt { .. }
            | OpKind::Bts { .. }
            | OpKind::Btr { .. }
            | OpKind::Btc { .. }
            | OpKind::Bsf { .. }
            | OpKind::Bsr { .. }
            | OpKind::Bextr { .. }
            | OpKind::Bzhi { .. }
            | OpKind::Pdep { .. }
            | OpKind::Pext { .. }
            | OpKind::Popcnt { .. }
            | OpKind::Clz { .. }
            | OpKind::Ctz { .. }
            | OpKind::Lea { .. }
            | OpKind::X86Lea { .. }
            | OpKind::Load { .. }
            | OpKind::Store { .. }
            | OpKind::Xchg { .. }
            | OpKind::AtomicRmw { .. }
            | OpKind::Cas { .. }
            | OpKind::Fence { .. }
            | OpKind::Nop
            | OpKind::SpinHint
            | OpKind::X86Xadd(..)
            | OpKind::X86Cmpxchg(..)
            | OpKind::X86Cmpxchg8b16b { .. }
            | OpKind::X86CheckAlignment { .. }
            | OpKind::X86CheckAlignmentAc { .. }
            // Every register file tells whether the CPU has APX.
            | OpKind::X86RequireApx
            // POPF has an operation of its own. The other instructions that
            // write an image of RFLAGS change the status flags only, and the
            // lowerers refuse an image with other control flags.
            | OpKind::ReadFlags { .. }
            | OpKind::WriteFlags { .. }
            | OpKind::X86String { .. }
            | OpKind::X86Enter { .. }
            | OpKind::X86Leave { .. }
            | OpKind::X86Tbm { .. }
            | OpKind::AtomicCmpXadd { .. }
            | OpKind::X86Adx { .. }
            | OpKind::X86Count { .. }
            | OpKind::X86Bls { .. }
    )
}

fn is_vector_computation(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::ClMul { .. }
            | OpKind::VAdd { .. }
            | OpKind::VSub { .. }
            | OpKind::VAddSubSat { .. }
            | OpKind::VMax { .. }
            | OpKind::VMin { .. }
            | OpKind::VMinMax { .. }
            | OpKind::VX86MinMax { .. }
            | OpKind::VMul { .. }
            | OpKind::VDiv { .. }
            | OpKind::VUnary { .. }
            | OpKind::VAnd { .. }
            | OpKind::VAndNot { .. }
            | OpKind::VOr { .. }
            | OpKind::VXor { .. }
            | OpKind::VBitSelect { .. }
            | OpKind::VBlend { .. }
            | OpKind::VLane { .. }
            | OpKind::VMulShiftSat { .. }
            | OpKind::VPackSat { .. }
            | OpKind::VShift { .. }
            | OpKind::VShiftV { .. }
            | OpKind::VCmp { .. }
            | OpKind::VMov { .. }
            | OpKind::VInsertLane { .. }
            | OpKind::VExtractLane { .. }
            | OpKind::VShuffle { .. }
            | OpKind::VInterleave { .. }
            | OpKind::VByteShuffle { .. }
            | OpKind::VPermute { .. }
            | OpKind::VPermute2 { .. }
            | OpKind::VHorizontalBin { .. }
            | OpKind::VBroadcast { .. }
            | OpKind::VLoad { .. }
            | OpKind::VStore { .. }
            | OpKind::VFma { .. }
            | OpKind::VDotProduct { .. }
            | OpKind::VDotProductExt { .. }
            | OpKind::VMultiplyAdd52 { .. }
            | OpKind::VMpsadbw { .. }
            | OpKind::VSadBytes { .. }
            | OpKind::VPopcnt { .. }
            | OpKind::VCvtFpToIntSat { .. }
            | OpKind::X86Aes { .. }
            | OpKind::X86DotProduct { .. }
            | OpKind::X86Fma(..)
            | OpKind::X86FpBinary { .. }
            | OpKind::X86FpCompare { .. }
            | OpKind::X86FpConvert { .. }
            | OpKind::X86FpToInt { .. }
            | OpKind::X86IntToFp { .. }
            | OpKind::X86MovMask { .. }
            | OpKind::X86MovdQ { .. }
            | OpKind::X86NarrowInt { .. }
            | OpKind::X86PackedAlignRight { .. }
            | OpKind::X86PackedFpConvert { .. }
            | OpKind::X86PackedFpToInt { .. }
            | OpKind::X86PackedIntToFp { .. }
            | OpKind::X86PackedShift { .. }
            | OpKind::X86PackedShiftImm { .. }
            | OpKind::X86PackedShiftVariable { .. }
            | OpKind::X86PackedShuffleImm { .. }
            | OpKind::X86PackedStringCompare { .. }
            | OpKind::X86PermuteBytesWords { .. }
            | OpKind::X86Phminposuw { .. }
            | OpKind::X86Round { .. }
            | OpKind::X86ScalarFpToIntSat { .. }
            | OpKind::X86Sha32 { .. }
            | OpKind::X86Sha512Msg1 { .. }
            | OpKind::X86Sha512Msg2 { .. }
            | OpKind::X86Sha512Rounds2 { .. }
            | OpKind::X86Sm3Msg1 { .. }
            | OpKind::X86Sm3Msg2 { .. }
            | OpKind::X86Sm3Rounds2 { .. }
            | OpKind::X86Sm4 { .. }
            | OpKind::X86Sse4aBitfield { .. }
            | OpKind::X86Sse4aMovntStore { .. }
            | OpKind::X86XopPackedBit { .. }
            | OpKind::X86Sqrt { .. }
            | OpKind::X86LoadMxcsr { .. }
            | OpKind::X86StoreMxcsr { .. }
            | OpKind::X86VectorFpCompare { .. }
    )
}

/// Operations that the lifter uses for EVEX instructions only.
fn is_evex_computation(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::PredLoad { .. }
            | OpKind::PredStore { .. }
            | OpKind::X86CheckStore { .. }
            | OpKind::PredVLoad { .. }
            | OpKind::VCompress { .. }
            | OpKind::VConflict { .. }
            | OpKind::VCvtBF16ToFP32 { .. }
            | OpKind::VCvtFP32ToBF16 { .. }
            | OpKind::VDotProductBF16 { .. }
            | OpKind::VExpand { .. }
            | OpKind::VFP16Arith { .. }
            | OpKind::VLeadingZeros { .. }
            | OpKind::VShuffleBitQM { .. }
            | OpKind::X86FP16Complex { .. }
            | OpKind::X86FP16Fma { .. }
            | OpKind::X86FixupImm { .. }
            | OpKind::X86GetExponent { .. }
            | OpKind::X86GetMantissa { .. }
            | OpKind::X86MultiShiftQB { .. }
            | OpKind::X86Opmask(..)
            | OpKind::X86PackedFp16ToInt { .. }
            | OpKind::X86PackedFpConvertStore { .. }
            | OpKind::X86PackedFunnelShift { .. }
            | OpKind::X86PackedIntToFp16 { .. }
            | OpKind::X86PackedRotate { .. }
            | OpKind::X86Range { .. }
            | OpKind::X86Recip14 { .. }
            | OpKind::X86RecipFp16 { .. }
            | OpKind::X86Reduce { .. }
            | OpKind::X86RoundScale { .. }
            | OpKind::X86Rsqrt14 { .. }
            | OpKind::X86RsqrtFp16 { .. }
            | OpKind::X86ScaleF { .. }
            | OpKind::X86TernaryLogic { .. }
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use rax_smir::ir::ops::X86X87ControlKind;
    use rax_smir::ir::types::{Address, ArchReg, OpWidth, SrcOperand, VReg, VecWidth, X86Reg};

    #[test]
    fn only_computations_leave_the_control_state_alone() {
        let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
        let xmm0 = VReg::Arch(ArchReg::X86(X86Reg::Xmm(0)));
        let integer = OpKind::Mov {
            dst: rax,
            src: SrcOperand::Imm(1),
            width: OpWidth::W64,
        };
        let vector = OpKind::VMov {
            dst: xmm0,
            src: xmm0,
            width: VecWidth::V128,
        };
        let store_mxcsr = OpKind::X86StoreMxcsr {
            addr: Address::Direct(rax),
            requires_apx: false,
        };
        let wait = OpKind::X86X87Control {
            kind: X86X87ControlKind::Wait,
            addr: None,
        };
        let load_mxcsr = OpKind::X86LoadMxcsr {
            addr: Address::Direct(rax),
            requires_apx: false,
            next_pc: 0,
        };
        assert!(is_computation(&integer));
        assert!(is_computation(&vector));
        assert!(is_computation(&store_mxcsr));
        assert!(is_computation(&wait));
        assert!(is_computation(&load_mxcsr));
        assert!(!is_computation(&OpKind::X86Clts));
    }

    /// SERIALIZE is a fence with an effect on the regions behind it.
    #[test]
    fn only_a_fence_for_memory_is_a_computation() {
        let fence = |kind| OpKind::Fence { kind };
        for kind in [FenceKind::LoadLoad, FenceKind::StoreStore, FenceKind::Full] {
            assert!(is_computation(&fence(kind)));
            assert!(!is_serializing(&fence(kind)));
        }
        assert!(!is_computation(&fence(FenceKind::InstructionSerialize)));
        assert!(is_serializing(&fence(FenceKind::InstructionSerialize)));
    }
}
