//! AArch64 arithmetic and shared Advanced SIMD operations.

mod bf16;
mod fp;
mod integer;
mod sve;

pub(crate) use bf16::*;
pub(crate) use fp::*;
pub(crate) use integer::*;
pub(crate) use rax_isa_arm::simd::bfloat16::*;
pub(crate) use rax_isa_arm::simd::crypto::*;
pub(crate) use sve::*;

use crate::isa::arm::aarch64::cpu::*;
use std::collections::HashSet;
use std::fmt::Debug;

use crate::isa::arm::aarch64::exceptions::{
    ExceptionType, SyndromeRegister, build_spsr, exception_target_el, parse_spsr, vector_offset,
};
use crate::isa::arm::aarch64::gic::{Gic, GicConfig};
use crate::isa::arm::aarch64::mmu::{Mmu, MmuConfig, TranslationFault, TranslationGranule};
use crate::isa::arm::aarch64::sysregs::SystemRegisters;
use crate::isa::arm::aarch64::{NUM_ELS, NUM_GPRS, NUM_SIMD_REGS, sctlr};

use crate::isa::arm::common::cpu::{
    ArmCpu, ArmError, ArmException, ArmProfile, ArmVersion, CpuExit, MemoryFaultInfo,
    MemoryFaultType, ProcessorState, WatchpointKind,
};
use crate::isa::arm::common::features::ArmFeatures;
use crate::isa::arm::common::memory::ArmMemory;
use crate::isa::arm::common::sysreg::Aarch64SysRegEncoding;
use crate::vm::vcpu::Aarch64SystemRegisters;

/// Advanced SIMD three-same floating-point operation kind.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum FpKind {
    Add,
    Sub,
    Mul,
    Div,
    Mulx,
    Mla,
    Mls,
    Max,
    Min,
    MaxNm,
    MinNm,
    CmEq,
    CmGe,
    CmGt,
    AcGe,
    AcGt,
    Abd,
    Recps,
    Rsqrts,
    Addp,
    Maxp,
    Minp,
    MaxNmp,
    MinNmp,
}

pub(crate) const FPSR_IOC: u32 = 1 << 0;
pub(crate) const FPSR_DZC: u32 = 1 << 1;
pub(crate) const FPSR_OFC: u32 = 1 << 2;
pub(crate) const FPSR_UFC: u32 = 1 << 3;
pub(crate) const FPSR_IXC: u32 = 1 << 4;
pub(crate) const FPSR_IDC: u32 = 1 << 7;
pub(crate) const FPSR_QC: u32 = 1 << 27;
pub(crate) const FPSR_ARCH_MASK: u32 = 0xf800_009f;
pub(crate) const FPCR_FIZ: u32 = 1 << 0;
pub(crate) const FPCR_AH: u32 = 1 << 1;
pub(crate) const FPCR_FZ16: u32 = 1 << 19;
pub(crate) const FPCR_FZ: u32 = 1 << 24;
pub(crate) const FPCR_ARCH_MASK: u32 = 0x07c8_0007;

/// Deterministic two-register-misc floating-point unary operation kind.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum TwoRegFp {
    Fabs,
    Fneg,
    Fsqrt,
    RintN,
    RintP,
    RintM,
    RintZ,
    RintA,
    RintX,
    RintI,
    CvtNS,
    CvtMS,
    CvtPS,
    CvtZS,
    CvtAS,
    CvtNU,
    CvtMU,
    CvtPU,
    CvtZU,
    CvtAU,
    CmGt,
    CmGe,
    CmEq,
    CmLe,
    CmLt,
}

/// FEXPA coefficient tables (ARM pseudocode): the low bits of Zn index a
/// significand, the next bits supply the result exponent.
pub(crate) const FEXPA_H: [u16; 32] = [
    0x0000, 0x0016, 0x002d, 0x0045, 0x005d, 0x0075, 0x008e, 0x00a8, 0x00c2, 0x00dc, 0x00f8, 0x0114,
    0x0130, 0x014d, 0x016b, 0x0189, 0x01a8, 0x01c8, 0x01e8, 0x0209, 0x022b, 0x024e, 0x0271, 0x0295,
    0x02ba, 0x02e0, 0x0306, 0x032e, 0x0356, 0x037f, 0x03a9, 0x03d4,
];
pub(crate) const FEXPA_S: [u32; 64] = [
    0x000000, 0x0164d2, 0x02cd87, 0x043a29, 0x05aac3, 0x071f62, 0x08980f, 0x0a14d5, 0x0b95c2,
    0x0d1adf, 0x0ea43a, 0x1031dc, 0x11c3d3, 0x135a2b, 0x14f4f0, 0x16942d, 0x1837f0, 0x19e046,
    0x1b8d3a, 0x1d3eda, 0x1ef532, 0x20b051, 0x227043, 0x243516, 0x25fed7, 0x27cd94, 0x29a15b,
    0x2b7a3a, 0x2d583f, 0x2f3b79, 0x3123f6, 0x3311c4, 0x3504f3, 0x36fd92, 0x38fbaf, 0x3aff5b,
    0x3d08a4, 0x3f179a, 0x412c4d, 0x4346cd, 0x45672a, 0x478d75, 0x49b9be, 0x4bec15, 0x4e248c,
    0x506334, 0x52a81e, 0x54f35b, 0x5744fd, 0x599d16, 0x5bfbb8, 0x5e60f5, 0x60ccdf, 0x633f89,
    0x65b907, 0x68396a, 0x6ac0c7, 0x6d4f30, 0x6fe4ba, 0x728177, 0x75257d, 0x77d0df, 0x7a83b3,
    0x7d3e0c,
];
pub(crate) const FEXPA_D: [u64; 64] = [
    0x0000000000000,
    0x02C9A3E778061,
    0x059B0D3158574,
    0x0874518759BC8,
    0x0B5586CF9890F,
    0x0E3EC32D3D1A2,
    0x11301D0125B51,
    0x1429AAEA92DE0,
    0x172B83C7D517B,
    0x1A35BEB6FCB75,
    0x1D4873168B9AA,
    0x2063B88628CD6,
    0x2387A6E756238,
    0x26B4565E27CDD,
    0x29E9DF51FDEE1,
    0x2D285A6E4030B,
    0x306FE0A31B715,
    0x33C08B26416FF,
    0x371A7373AA9CB,
    0x3A7DB34E59FF7,
    0x3DEA64C123422,
    0x4160A21F72E2A,
    0x44E086061892D,
    0x486A2B5C13CD0,
    0x4BFDAD5362A27,
    0x4F9B2769D2CA7,
    0x5342B569D4F82,
    0x56F4736B527DA,
    0x5AB07DD485429,
    0x5E76F15AD2148,
    0x6247EB03A5585,
    0x6623882552225,
    0x6A09E667F3BCD,
    0x6DFB23C651A2F,
    0x71F75E8EC5F74,
    0x75FEB564267C9,
    0x7A11473EB0187,
    0x7E2F336CF4E62,
    0x82589994CCE13,
    0x868D99B4492ED,
    0x8ACE5422AA0DB,
    0x8F1AE99157736,
    0x93737B0CDC5E5,
    0x97D829FDE4E50,
    0x9C49182A3F090,
    0xA0C667B5DE565,
    0xA5503B23E255D,
    0xA9E6B5579FDBF,
    0xAE89F995AD3AD,
    0xB33A2B84F15FB,
    0xB7F76F2FB5E47,
    0xBCC1E904BC1D2,
    0xC199BDD85529C,
    0xC67F12E57D14B,
    0xCB720DCEF9069,
    0xD072D4A07897C,
    0xD5818DCFBA487,
    0xDA9E603DB3285,
    0xDFC97337B9B5F,
    0xE502EE78B3FF6,
    0xEA4AFA2A490DA,
    0xEFA1BEE615A27,
    0xF50765B6E4540,
    0xFA7C1819E90D8,
];

/// SVE FTMAD coefficient tables (ARM ASL): index = imm + (8 if Zm<0). The
/// fused multiply-add is Zdn*|Zm| + coeff[index] (FPCR.AH=0 default).
pub(crate) const FTMAD_COEFF_H: [u16; 16] = [
    0x3c00, 0xb155, 0x2030, 0, 0, 0, 0, 0, 0x3c00, 0xb800, 0x293a, 0, 0, 0, 0, 0,
];
pub(crate) const FTMAD_COEFF_S: [u32; 16] = [
    0x3f80_0000,
    0xbe2a_aaab,
    0x3c08_8886,
    0xb950_08b9,
    0x3636_9d6d,
    0,
    0,
    0,
    0x3f80_0000,
    0xbf00_0000,
    0x3d2a_aaa6,
    0xbab6_0705,
    0x37cd_37cc,
    0,
    0,
    0,
];
pub(crate) const FTMAD_COEFF_D: [u64; 16] = [
    0x3ff0_0000_0000_0000,
    0xbfc5_5555_5555_5543,
    0x3f81_1111_1110_f30c,
    0xbf2a_01a0_19b9_2fc6,
    0x3ec7_1de3_51f3_d22b,
    0xbe5a_e5e2_b60f_7b91,
    0x3de5_d840_8868_552f,
    0,
    0x3ff0_0000_0000_0000,
    0xbfe0_0000_0000_0000,
    0x3fa5_5555_5555_5536,
    0xbf56_c16c_16c1_3a0b,
    0x3efa_01a0_19b1_e8d8,
    0xbe92_7e4f_7282_f468,
    0x3e21_ee96_d264_1b13,
    0xbda8_f763_80fb_b401,
];
