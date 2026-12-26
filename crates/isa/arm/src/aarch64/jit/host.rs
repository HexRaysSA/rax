//! Guest instructions that native code keeps in their original encoding.
//!
//! An AArch64 host executes them. On an x86-64 host, the lowerer translates the
//! encodings that have no SMIR.

#[cfg(target_arch = "aarch64")]
use std::arch::is_aarch64_feature_detected;
#[cfg(target_arch = "aarch64")]
use std::sync::OnceLock;

use super::*;
use crate::aarch64::execute::fp_profile::instruction_features;
use rax_smir::ir::flags::FlagUpdate;
use rax_smir::ir::ops::{ArmHostAccess, ArmHostOp, ArmWriteback, OpKind};
use rax_smir::ir::types::{
    Address, ArchReg, ArmReg, DispSize, ExtendOp, OpWidth, SrcOperand, VReg,
};
#[cfg(target_arch = "x86_64")]
use rax_smir::lower::cross::arm::aarch64::x86_64::lowers_encoded_instruction;

/// Cryptographic extensions and FEAT_RDM, which the guest's FP/SIMD profile does
/// not select. Bits are private to this module.
#[cfg(target_arch = "aarch64")]
mod extension {
    pub(super) const AES: u8 = 1 << 0;
    pub(super) const PMULL: u8 = 1 << 1;
    pub(super) const SHA2: u8 = 1 << 2;
    pub(super) const SHA3: u8 = 1 << 3;
    pub(super) const SM4: u8 = 1 << 4;
    pub(super) const RDM: u8 = 1 << 5;
}

/// (mask, value, extension) of the instructions in the Advanced SIMD encoding
/// space that need an extension of [`extension`]. Arm DDI 0602, sections
/// "Cryptographic AES" to "Cryptographic four-register" and SQRDML[AS]H.
#[cfg(target_arch = "aarch64")]
const EXTENSION_ENCODINGS: &[(u32, u32, u8)] = &[
    // AESE, AESD, AESMC and AESIMC.
    (0xffff_cc00, 0x4e28_4800, extension::AES),
    // PMULL and PMULL2 of 64-bit elements.
    (0xbfe0_fc00, 0x0ee0_e000, extension::PMULL),
    // SHA1 and SHA256 with three and with two registers.
    (0xffe0_8c00, 0x5e00_0000, extension::SHA2),
    (0xffff_cc00, 0x5e28_0800, extension::SHA2),
    // EOR3 and BCAX, XAR, RAX1.
    (0xffc0_8000, 0xce00_0000, extension::SHA3),
    (0xffe0_0000, 0xce80_0000, extension::SHA3),
    (0xffe0_fc00, 0xce60_8c00, extension::SHA3),
    // SHA512H, SHA512H2 and SHA512SU1, SHA512SU0. The host reports both
    // extensions together.
    (0xffe0_f800, 0xce60_8000, extension::SHA3),
    (0xffe0_fc00, 0xce60_8800, extension::SHA3),
    (0xffff_fc00, 0xcec0_8000, extension::SHA3),
    // SM3SS1, SM3TT, SM3PARTW and SM4EKEY, SM4E. The host reports SM3 and SM4
    // together.
    (0xffe0_8000, 0xce40_0000, extension::SM4),
    (0xffe0_c000, 0xce40_8000, extension::SM4),
    (0xffe0_f000, 0xce60_c000, extension::SM4),
    (0xffff_fc00, 0xcec0_8400, extension::SM4),
    // SQRDMLAH and SQRDMLSH, by vector and by element.
    (0x9f20_f400, 0x1e00_8400, extension::RDM),
    (0x9f20_f400, 0x0e00_8400, extension::RDM),
    (0xaf00_d400, 0x2f00_d000, extension::RDM),
];

/// The optional accesses to general-purpose registers that the host supports in
/// their original encoding.
#[derive(Clone, Copy)]
struct HostAccesses {
    /// FEAT_LSE: atomic memory operations and compare and swap.
    atomics: bool,
    /// FEAT_LRCPC: `LDAPR`.
    load_acquire_rcpc: bool,
    /// FEAT_LRCPC2: `LDAPUR` and `STLUR`.
    rcpc_offsets: bool,
}

/// What the host supports.
#[cfg(target_arch = "aarch64")]
struct Host {
    /// Features that the guest profile names, and the FP and SIMD base.
    profile: ArmFeatures,
    extensions: u8,
    flag_manipulation: bool,
    accesses: HostAccesses,
}

#[cfg(target_arch = "aarch64")]
fn host_accesses() -> HostAccesses {
    host().accesses
}

/// Every x86-64 host supports ordered loads and stores. The atomic operations
/// have SMIR operations.
#[cfg(target_arch = "x86_64")]
fn host_accesses() -> HostAccesses {
    HostAccesses {
        atomics: false,
        load_acquire_rcpc: true,
        rcpc_offsets: true,
    }
}

#[cfg(target_arch = "aarch64")]
fn host() -> &'static Host {
    static HOST: OnceLock<Host> = OnceLock::new();
    HOST.get_or_init(|| {
        let mut profile = ArmFeatures::empty();
        profile.set(ArmFeatures::FP16, is_aarch64_feature_detected!("fp16"));
        profile.set(ArmFeatures::FHM, is_aarch64_feature_detected!("fhm"));
        profile.set(ArmFeatures::JSCVT, is_aarch64_feature_detected!("jsconv"));
        profile.set(ArmFeatures::FCMA, is_aarch64_feature_detected!("fcma"));
        profile.set(
            ArmFeatures::FRINTTS,
            is_aarch64_feature_detected!("frintts"),
        );
        profile.set(ArmFeatures::BF16, is_aarch64_feature_detected!("bf16"));
        profile.set(ArmFeatures::I8MM, is_aarch64_feature_detected!("i8mm"));
        profile.set(
            ArmFeatures::DOTPROD,
            is_aarch64_feature_detected!("dotprod"),
        );
        let extensions = [
            (is_aarch64_feature_detected!("aes"), extension::AES),
            (is_aarch64_feature_detected!("pmull"), extension::PMULL),
            (is_aarch64_feature_detected!("sha2"), extension::SHA2),
            (is_aarch64_feature_detected!("sha3"), extension::SHA3),
            (is_aarch64_feature_detected!("sm4"), extension::SM4),
            (is_aarch64_feature_detected!("rdm"), extension::RDM),
        ];
        Host {
            profile,
            extensions: extensions
                .iter()
                .filter(|(present, _)| *present)
                .fold(0, |all, (_, extension)| all | extension),
            flag_manipulation: is_aarch64_feature_detected!("flagm"),
            accesses: HostAccesses {
                atomics: is_aarch64_feature_detected!("lse"),
                load_acquire_rcpc: is_aarch64_feature_detected!("rcpc"),
                rcpc_offsets: is_aarch64_feature_detected!("rcpc2"),
            },
        }
    })
}

/// The operation that executes `word` on this host in its original encoding, or
/// `None` if the host does not implement the instruction, or if it is not in a
/// class that [`ArmHostOp`] represents.
#[cfg(target_arch = "aarch64")]
pub(super) fn host_instruction(word: u32) -> Option<ArmHostOp> {
    let operation = ArmHostOp::decode(word)?;
    let host = host();
    if !matches!((word >> 25) & 15, 7 | 15) {
        return host.flag_manipulation.then_some(operation);
    }
    // `None` stands for unallocated words. The FP8 multiplications are newer than
    // the features that a host can report here.
    let features = instruction_features(word)?;
    let is_fp8 = word & 0xbfc0_f400 == 0x0fc0_0000;
    let needs = EXTENSION_ENCODINGS
        .iter()
        .filter(|(mask, value, _)| word & mask == *value)
        .fold(0, |needs, (_, _, extension)| needs | extension);
    let supported = !is_fp8 && host.profile.contains(features) && host.extensions & needs == needs;
    supported.then_some(operation)
}

/// The operation for `word`, or `None` if the lowerer has no x86-64 code for the
/// instruction.
#[cfg(target_arch = "x86_64")]
pub(super) fn host_instruction(word: u32) -> Option<ArmHostOp> {
    let operation = ArmHostOp::decode(word)?;
    let changes_flags_only = !matches!((word >> 25) & 15, 7 | 15);
    let allocated = changes_flags_only || instruction_features(word).is_some();
    (allocated && lowers_encoded_instruction(&operation)).then_some(operation)
}

/// How a load or store forms its address and updates its base register.
enum Addressing {
    Base,
    Offset(i64),
    PreIndex(i64),
    PostIndex(SrcOperand),
    /// Adds the operand, which is an extended register.
    Register(SrcOperand),
}

/// The guest register that holds the base address of a load or store.
fn base_register(word: u32) -> VReg {
    match word >> 5 & 31 {
        31 => VReg::Arch(ArchReg::Arm(ArmReg::Sp)),
        number => VReg::Arch(ArchReg::Arm(ArmReg::X(number as u8))),
    }
}

/// The address `offset` bytes after the base register.
fn base_offset(base: VReg, offset: i64) -> Address {
    Address::BaseOffset {
        base,
        offset,
        disp_size: DispSize::Auto,
    }
}

/// The operation that executes `word`, an ordered, atomic, exclusive or
/// unprivileged access to general-purpose registers, in its original encoding.
/// `None` if it is another instruction or the host does not implement it. The
/// ordinary loads and stores have SMIR operations.
pub(super) fn general_access(word: u32) -> Option<ArmHostAccess> {
    let host_features = host_accesses();
    // Without the base register and without an unscaled offset.
    let direct = word & !(31 << 5);
    let indexed = direct & !(0x1ff << 12);
    let offset = i64::from((word << 11) as i32 >> 23);

    let unprivileged = word & 0x3f20_0c00 == 0x3800_0800;
    let (host, offset) = if unprivileged {
        // LDTR and STTR. The host uses LDR and STR (unsigned offset), because it
        // is not privileged itself.
        (indexed & !0x800 | 0x0100_0000, offset)
    } else if word & 0x3f20_0c00 == 0x1900_0000 && host_features.rcpc_offsets {
        // LDAPUR and STLUR.
        (indexed, offset)
    } else if word & 0x3fbf_7c00 == 0x089f_7c00 {
        // LDAR and STLR. They serve for LDLAR and STLLR too, whose ordering is
        // weaker.
        (direct | 1 << 15, 0)
    } else if word & 0x3fff_fc00 == 0x38bf_c000 && host_features.load_acquire_rcpc {
        // LDAPR.
        (direct, 0)
    } else if host_features.atomics
        && (word & 0x3f20_0c00 == 0x3820_0000 && word >> 12 & 15 <= 8
            || word & 0x3fa0_7c00 == 0x08a0_7c00
            || word & 0xbfa0_7c00 == 0x0820_7c00)
    {
        // Atomic memory operations and SWP, CAS, then CASP. The registers of a
        // pair have to be host registers.
        let is_pair = word & 0xbfa0_7c00 == 0x0820_7c00;
        let pairs = [word & 31, word >> 16 & 31];
        if is_pair && pairs.iter().any(|first| matches!(first, 18 | 28 | 30)) {
            return None;
        }
        (direct, 0)
    } else if host_features.atomics
        && (word & 0x3fa0_7c00 == 0x0800_7c00 || word & 0xffa0_0000 == 0xc820_0000)
    {
        // LDXR and STXR, then LDXP and STXP of doublewords. A status register
        // that is also the base is CONSTRAINED UNPREDICTABLE.
        let status = word >> 16 & 31;
        if status != 31 && status == word >> 5 & 31 {
            return None;
        }
        (direct, 0)
    } else {
        return None;
    };

    let base = base_register(word);
    let access = ArmHostAccess {
        host,
        address: if offset == 0 {
            Address::Direct(base)
        } else {
            base_offset(base, offset)
        },
        writeback: None,
        unprivileged,
    };
    access.bytes().is_some().then_some(access)
}

/// The operations that execute the load or store of vector registers `word` at
/// `pc` in its original encoding, or `None` if it is another instruction or not
/// allocated. `temporary` names a new virtual register.
///
/// The transfers are part of the base Advanced SIMD instructions, which every
/// host has.
pub(super) fn host_access(
    word: u32,
    pc: u64,
    temporary: impl FnOnce() -> VReg,
) -> Option<Vec<OpKind>> {
    let bit = |position: u32| word >> position & 1 != 0;
    let field = |low: u32, bits: u32| word >> low & ((1 << bits) - 1);
    let register = |number: u32| VReg::Arch(ArchReg::Arm(ArmReg::X(number as u8)));
    let rt = field(0, 5);
    let base = base_register(word);

    // LDR and STR with an unsigned offset, one register of B, H, S, D or Q.
    let single_register = |size: u32, opc: u32| 0x3d00_0000 | size << 30 | opc << 22 | rt;
    let (host, addressing) = if word & 0xbe00_0000 == 0x0c00_0000 {
        // LD1 to LD4 and ST1 to ST4 of multiple or single structures.
        let single = bit(24);
        let rm = field(16, 5);
        if !single && bit(21) || !bit(23) && rm != 0 {
            return None;
        }
        let host = word & !(1 << 23 | 0x1f << 16 | 0x1f << 5);
        let addressing = match (bit(23), rm) {
            (false, _) => Addressing::Base,
            (true, 31) => {
                let access = ArmHostAccess {
                    host,
                    address: Address::Direct(base),
                    writeback: None,
                    unprivileged: false,
                };
                Addressing::PostIndex(SrcOperand::Imm(i64::from(access.bytes()?)))
            }
            (true, rm) => Addressing::PostIndex(SrcOperand::Reg(register(rm))),
        };
        (host, addressing)
    } else if word & 0x3f00_0000 == 0x1c00_0000 {
        // LDR (literal) of S, D and Q.
        let host = match field(30, 2) {
            0 => single_register(2, 1),
            1 => single_register(3, 1),
            2 => single_register(0, 3),
            _ => return None,
        };
        let offset = i64::from((word << 8) as i32 >> 13) * 4;
        let access = ArmHostAccess {
            host,
            address: Address::Absolute(pc.wrapping_add_signed(offset)),
            writeback: None,
            unprivileged: false,
        };
        return Some(vec![OpKind::ArmHostAccess(access)]);
    } else if word & 0x3e00_0000 == 0x3c00_0000 {
        let (size, opc) = (field(30, 2), field(22, 2));
        let scale = match (opc >> 1, size) {
            (0, size) => size,
            (_, 0) => 4,
            _ => return None,
        };
        let immediate = i64::from((word << 11) as i32 >> 23);
        let addressing = match (bit(24), bit(21), field(10, 2)) {
            (true, _, _) => Addressing::Offset(i64::from(field(10, 12)) << scale),
            (false, false, 0) => Addressing::Offset(immediate),
            (false, false, 1) => Addressing::PostIndex(SrcOperand::Imm(immediate)),
            (false, false, 3) => Addressing::PreIndex(immediate),
            (false, true, 2) => {
                let extend = match field(13, 3) {
                    2 => ExtendOp::Uxtw,
                    3 => ExtendOp::Uxtx,
                    6 => ExtendOp::Sxtw,
                    7 => ExtendOp::Sxtx,
                    _ => return None,
                };
                let reg = match field(16, 5) {
                    31 => VReg::Imm(0),
                    number => register(number),
                };
                let shift = if bit(12) { scale as u8 } else { 0 };
                Addressing::Register(SrcOperand::Extended { reg, extend, shift })
            }
            _ => return None,
        };
        (single_register(size, opc), addressing)
    } else if word & 0x3e00_0000 == 0x2c00_0000 {
        // LDP, STP, LDNP and STNP of S, D and Q.
        let opc = field(30, 2);
        let offset = i64::from((word << 10) as i32 >> 25) << (2 + opc);
        let addressing = match field(23, 2) {
            0 | 2 => Addressing::Offset(offset),
            1 => Addressing::PostIndex(SrcOperand::Imm(offset)),
            _ => Addressing::PreIndex(offset),
        };
        let host = 0x2d00_0000 | opc << 30 | field(22, 1) << 22 | field(10, 5) << 10 | rt;
        (host, addressing)
    } else {
        return None;
    };

    let mut operations = Vec::new();
    let (address, amount) = match addressing {
        Addressing::Base => (Address::Direct(base), None),
        Addressing::Offset(offset) => (base_offset(base, offset), None),
        Addressing::PreIndex(offset) => (base_offset(base, offset), Some(SrcOperand::Imm(offset))),
        Addressing::PostIndex(amount) => (Address::Direct(base), Some(amount)),
        Addressing::Register(index) => {
            let address = temporary();
            operations.push(OpKind::Add {
                dst: address,
                src1: base,
                src2: index,
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            });
            (Address::Direct(address), None)
        }
    };
    let access = ArmHostAccess {
        host,
        address,
        writeback: amount.map(|amount| ArmWriteback {
            register: base,
            amount,
        }),
        unprivileged: false,
    };
    access.bytes()?;
    operations.push(OpKind::ArmHostAccess(access));
    Some(operations)
}

/// Whether the writeback of `operations` keeps a 16-byte aligned SP aligned.
pub(super) fn writeback_keeps_sp_aligned(operations: &[OpKind]) -> bool {
    operations.iter().all(|operation| {
        let OpKind::ArmHostAccess(ArmHostAccess {
            writeback: Some(writeback),
            ..
        }) = operation
        else {
            return true;
        };
        writeback.register != VReg::Arch(ArchReg::Arm(ArmReg::Sp))
            || matches!(writeback.amount, SrcOperand::Imm(amount) if amount % 16 == 0)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn access(word: u32) -> Option<ArmHostAccess> {
        let operations = host_access(word, 0x1000, || VReg::virt(0))?;
        match operations.last() {
            Some(OpKind::ArmHostAccess(access)) => Some(access.clone()),
            _ => None,
        }
    }

    #[test]
    fn accesses_keep_the_transfer_and_split_off_the_address() {
        let x = |number| VReg::Arch(ArchReg::Arm(ArmReg::X(number)));
        let offset = |base, offset| Address::BaseOffset {
            base,
            offset,
            disp_size: DispSize::Auto,
        };
        let sp = VReg::Arch(ArchReg::Arm(ArmReg::Sp));
        let after = |register, amount| Some(ArmWriteback { register, amount });
        // (word, host word, address, writeback)
        let cases = [
            // ld1 {v0.16b-v3.16b}, [x1]
            (0x4c40_2020, 0x4c40_2000, Address::Direct(x(1)), None),
            // st1 {v2.4s}, [sp], #16
            (
                0x4c9f_7be2,
                0x4c00_7802,
                Address::Direct(sp),
                after(sp, SrcOperand::Imm(16)),
            ),
            // ld1 {v0.s}[1], [x3], x4
            (
                0x0dc4_9060,
                0x0d40_9000,
                Address::Direct(x(3)),
                after(x(3), SrcOperand::Reg(x(4))),
            ),
            // ldr h5, [x6, #6]
            (0x7d40_0cc5, 0x7d40_0005, offset(x(6), 6), None),
            // str q7, [x8, #-16]!
            (
                0x3c9f_0d07,
                0x3d80_0007,
                offset(x(8), -16),
                after(x(8), SrcOperand::Imm(-16)),
            ),
            // ldr d9, .-4
            (0x5cff_ffe9, 0xfd40_0009, Address::Absolute(0xffc), None),
            // ldp s1, s2, [x0], #-8
            (
                0x2cff_0801,
                0x2d40_0801,
                Address::Direct(x(0)),
                after(x(0), SrcOperand::Imm(-8)),
            ),
        ];
        for (word, host, address, writeback) in cases {
            let expected = ArmHostAccess {
                host,
                address,
                writeback,
                unprivileged: false,
            };
            assert_eq!(access(word), Some(expected), "{word:#010x}");
        }
        // ldr q0, [x1, w2, sxtw #4]
        let operations = host_access(0x3ce2_d820, 0, || VReg::virt(3)).unwrap();
        let OpKind::Add {
            dst, src1, src2, ..
        } = &operations[0]
        else {
            panic!("{operations:?}");
        };
        let index = SrcOperand::Extended {
            reg: x(2),
            extend: ExtendOp::Sxtw,
            shift: 4,
        };
        assert_eq!((dst, src1, src2), (&VReg::virt(3), &x(1), &index));
    }

    #[test]
    fn ordered_and_unprivileged_accesses_keep_their_registers() {
        let x = |number| VReg::Arch(ArchReg::Arm(ArmReg::X(number)));
        let sp = VReg::Arch(ArchReg::Arm(ArmReg::Sp));
        // (word, host word, address, unprivileged)
        let mut accesses = vec![
            // ldtr x3, [x4, #-8]
            (0xf85f_8883_u32, 0xf940_0003, base_offset(x(4), -8), true),
            // sttrb w3, [sp]
            (0x3800_0be3, 0x3900_0003, Address::Direct(sp), true),
            // ldtrsw x5, [x6]
            (0xb880_08c5, 0xb980_0005, Address::Direct(x(6)), true),
            // ldapur x3, [x4, #16]
            (0xd941_0083, 0xd940_0003, base_offset(x(4), 16), false),
            // ldlar x1, [x2]
            (0xc8df_7c41, 0xc8df_fc01, Address::Direct(x(2)), false),
        ];
        if host_accesses().atomics {
            accesses.extend([
                // ldaddal w1, w30, [sp]
                (0xb8e1_03fe, 0xb8e1_001e, Address::Direct(sp), false),
                // casp x2, x3, x4, x5, [x6]
                (0x4822_7cc4, 0x4822_7c04, Address::Direct(x(6)), false),
                // ldaxrb w1, [x1]
                (0x085f_fc21, 0x085f_fc01, Address::Direct(x(1)), false),
                // stlxr w30, x2, [sp]
                (0xc81e_ffe2, 0xc81e_fc02, Address::Direct(sp), false),
                // ldxp x0, x1, [x2]
                (0xc87f_0440, 0xc87f_0400, Address::Direct(x(2)), false),
                // stxp wzr, x4, x5, [x3]
                (0xc83f_1464, 0xc83f_1404, Address::Direct(x(3)), false),
            ]);
        }
        for (word, host, address, unprivileged) in accesses {
            let expected = ArmHostAccess {
                host,
                address,
                writeback: None,
                unprivileged,
            };
            assert_eq!(general_access(word), Some(expected), "{word:#010x}");
        }
        for word in [
            0xf940_0020, // ldr x0, [x1]
            0xf840_0020, // ldur x0, [x1]
            0xc801_7c20, // stxr w1, x0, [x1], CONSTRAINED UNPREDICTABLE
            0x887f_0440, // ldxp w0, w1, [x2]
            0x4832_7cc4, // casp x18, x19, x4, x5, [x6]
            0xf8a0_4820, // prfm
        ] {
            assert_eq!(general_access(word), None, "{word:#010x}");
        }
    }

    #[test]
    fn other_and_unallocated_words_have_no_access() {
        for word in [
            0xf940_0020, // ldr x0, [x1]
            0x0c60_7000, // bit 21 of a multiple structure access
            0x0d41_8420, // ldap1 {v0.d}[0], [x1]
            0x3c40_0800, // unprivileged form
            0x7cc0_0000, // Q register with a halfword size
            0x3ce2_9820, // extend option 100
            0xdc00_0000, // literal of size 3
            0xec40_0400, // pair of size 3
        ] {
            assert_eq!(access(word), None, "{word:#010x}");
        }
    }

    #[test]
    fn only_multiples_of_sixteen_keep_sp_aligned() {
        for (word, aligned) in [
            (0x4c9f_7be2, true),  // st1 {v2.4s}, [sp], #16
            (0x0c9f_7be2, false), // st1 {v2.2s}, [sp], #8
            (0x4c81_7be2, false), // st1 {v2.4s}, [sp], x1
            (0x0c9f_7822, true),  // st1 {v2.2s}, [x1], #8
        ] {
            let operations = host_access(word, 0, || VReg::virt(0)).unwrap();
            assert_eq!(
                writeback_keeps_sp_aligned(&operations),
                aligned,
                "{word:#010x}"
            );
        }
    }
}
