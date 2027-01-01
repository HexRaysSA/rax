//! Guest instructions that native code keeps in their original encoding.
//!
//! An AArch64 host executes them. On an x86-64 host, the lowerer translates the
//! encodings that have no SMIR.

use super::*;
use crate::aarch64::execute::fp_profile::instruction_features;
#[cfg(target_arch = "aarch64")]
use rax_core::extensions::aarch64::{self as extensions, Extensions};
#[cfg(target_arch = "x86_64")]
use rax_core::extensions::x86_64::{self as extensions, Extensions};
use rax_smir::ir::flags::FlagUpdate;
use rax_smir::ir::ops::{ArmHostAccess, ArmHostOp, ArmWriteback, OpKind};
use rax_smir::ir::types::{
    Address, ArchReg, ArmReg, DispSize, ExtendOp, OpWidth, SrcOperand, VReg,
};
#[cfg(target_arch = "aarch64")]
use rax_smir::lower::aarch64::executes_on_host;
#[cfg(target_arch = "x86_64")]
use rax_smir::lower::cross::arm::aarch64::x86_64::lowers_encoded_instruction;

/// Whether the lowerer takes atomic operations and exclusive accesses to one register
/// in their original encoding. The one for AArch64 hosts has loops for the atomic
/// operations if the host lacks FEAT_LSE. For x86-64 hosts, they have SMIR operations.
const HAS_ENCODED_ATOMICS: bool = cfg!(target_arch = "aarch64");

/// The optional accesses to general-purpose registers that the host supports in
/// their original encoding.
#[derive(Clone, Copy)]
struct HostAccesses {
    /// FEAT_LRCPC: `LDAPR`.
    load_acquire_rcpc: bool,
    /// FEAT_LRCPC2: `LDAPUR` and `STLUR`.
    rcpc_offsets: bool,
    /// FEAT_LSE2: `LDP` and `STP` are one access to 16 aligned bytes. The lowerer
    /// for x86-64 has such code if the host has AVX.
    single_quadword: bool,
}

#[cfg(target_arch = "aarch64")]
fn host_accesses() -> HostAccesses {
    let host = extensions::host();
    HostAccesses {
        load_acquire_rcpc: host.contains(Extensions::RCPC),
        rcpc_offsets: host.contains(Extensions::RCPC2),
        single_quadword: host.contains(Extensions::LSE2),
    }
}

/// Every x86-64 host supports ordered loads and stores.
#[cfg(target_arch = "x86_64")]
fn host_accesses() -> HostAccesses {
    HostAccesses {
        load_acquire_rcpc: true,
        rcpc_offsets: true,
        single_quadword: extensions::host().contains(Extensions::AVX),
    }
}

/// The operation that executes `word` on this host in its original encoding, or
/// `None` if it is not in a class that [`ArmHostOp`] represents, or if the host does
/// not implement the instruction and the lowerer has no replacement for it.
#[cfg(target_arch = "aarch64")]
pub(super) fn host_instruction(word: u32) -> Option<ArmHostOp> {
    let operation = ArmHostOp::decode(word)?;
    let changes_flags_only = !matches!((word >> 25) & 15, 7 | 15);
    // The FP8 multiplications are newer than what `extensions` knows.
    let is_fp8 = word & 0xbfc0_f400 == 0x0fc0_0000;
    let allocated = changes_flags_only || !is_fp8 && instruction_features(word).is_some();
    (allocated && executes_on_host(word)).then_some(operation)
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

/// Whether native code can use `LDAPR`.
pub(super) fn supports_load_acquire_rcpc() -> bool {
    host_accesses().load_acquire_rcpc
}

/// Whether native code of `LDP` and `STP` can access two registers of `1 << size`
/// bytes at once if all their bytes are in 16 aligned ones. Two words are one
/// doubleword for every x86-64 host.
pub(super) fn supports_single_pair(size: u32) -> bool {
    const WORD: u32 = 2;
    host_accesses().single_quadword || cfg!(target_arch = "x86_64") && size == WORD
}

/// The guest register that holds the base address of a load or store.
pub(super) fn base_register(word: u32) -> VReg {
    match word >> 5 & 31 {
        31 => VReg::Arch(ArchReg::Arm(ArmReg::Sp)),
        number => VReg::Arch(ArchReg::Arm(ArmReg::X(number as u8))),
    }
}

/// The address `offset` bytes after the base register.
pub(super) fn base_offset(base: VReg, offset: i64) -> Address {
    Address::BaseOffset {
        base,
        offset,
        disp_size: DispSize::Auto,
    }
}

/// The access of `LDTP`, `STTP`, `LDTNP` or `STTNP`. The host uses `LDP` or
/// `STP`, because it is not privileged itself.
fn unprivileged_pair(word: u32) -> Option<ArmHostAccess> {
    if word & 0xfe00_0000 != 0xe800_0000 {
        return None;
    }
    let [rt, rn, rt2] = [0, 5, 10].map(|low| word >> low & 31);
    let loads = word >> 22 & 1 != 0;
    let amount = i64::from((word << 10) as i32 >> 25) * 8;
    let (offset, writes_back) = match word >> 23 & 3 {
        0 | 2 => (amount, false),
        1 => (0, true),
        _ => (amount, true),
    };
    // A load to the base register is CONSTRAINED UNPREDICTABLE. The register
    // keeps the loaded value.
    let replaces_base = loads && rn != 31 && [rt, rt2].contains(&rn);
    let base = base_register(word);
    let access = ArmHostAccess {
        host: 0xa900_0000 | u32::from(loads) << 22 | rt2 << 10 | rt,
        address: base_offset(base, offset),
        writeback: (writes_back && !replaces_base).then_some(ArmWriteback {
            register: base,
            amount: SrcOperand::Imm(amount),
        }),
        unprivileged: true,
    };
    access.bytes().is_some().then_some(access)
}

/// The access of a pre-indexed store of its own base register. This is
/// CONSTRAINED UNPREDICTABLE, and the register is stored without the offset. The
/// SMIR of other pre-indexed stores changes the base register first.
fn store_of_own_base(word: u32) -> Option<ArmHostAccess> {
    let [rt, rn, rt2] = [0, 5, 10].map(|low| word >> low & 31);
    let is_single = word & 0x3fe0_0c00 == 0x3800_0c00;
    let is_pair = word & 0x7fc0_0000 == 0x2980_0000;
    let stores_base = rn != 31 && (rt == rn || is_pair && rt2 == rn);
    if !(is_single || is_pair) || !stores_base {
        return None;
    }
    let (host, offset) = if is_pair {
        let bytes = 4 << (word >> 31);
        let offset = i64::from((word << 10) as i32 >> 25) * bytes;
        (word & !(0x7f << 15 | 31 << 5 | 1 << 23), offset)
    } else {
        let offset = i64::from((word << 11) as i32 >> 23);
        (word & 0xc000_001f | 0x3900_0000, offset)
    };
    let base = base_register(word);
    Some(ArmHostAccess {
        host,
        address: base_offset(base, offset),
        writeback: Some(ArmWriteback {
            register: base,
            amount: SrcOperand::Imm(offset),
        }),
        unprivileged: false,
    })
}

/// The operation that executes `word`, an ordered, atomic, exclusive or
/// unprivileged access to general-purpose registers, in its original encoding.
/// `None` if it is another instruction or the host does not implement it. The
/// ordinary loads and stores have SMIR operations, except a few that store their
/// base register.
pub(super) fn general_access(word: u32) -> Option<ArmHostAccess> {
    if let Some(access) = unprivileged_pair(word).or_else(|| store_of_own_base(word)) {
        return Some(access);
    }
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
    } else if word & 0x3fa0_0c00 == 0x1900_0000 {
        // The same as LDAR and STLR at the address, whose ordering is stronger.
        let size_and_direction = word & (3 << 30 | 1 << 22);
        (0x089f_fc00 | size_and_direction | word & 31, offset)
    } else if word & 0x3fbf_7c00 == 0x089f_7c00 {
        // LDAR and STLR. They serve for LDLAR and STLLR too, whose ordering is
        // weaker.
        (direct | 1 << 15, 0)
    } else if word & 0x3fff_fc00 == 0x38bf_c000 {
        // LDAPR, or LDAR in its place.
        let host = if host_features.load_acquire_rcpc {
            direct
        } else {
            word & 3 << 30 | 0x08df_fc00 | word & 31
        };
        (host, 0)
    } else if HAS_ENCODED_ATOMICS
        && (word & 0x3f20_0c00 == 0x3820_0000 && word >> 12 & 15 <= 8
            || word & 0x3fa0_7c00 == 0x08a0_7c00
            || word & 0xbfa0_7c00 == 0x0820_7c00)
    {
        // Atomic memory operations and SWP, CAS, then CASP.
        (direct, 0)
    } else if HAS_ENCODED_ATOMICS && word & 0x3fa0_7c00 == 0x0800_7c00
        || word & 0xbfa0_0000 == 0x8820_0000
    {
        // LDXR and STXR, then LDXP and STXP. A status register that is also the
        // base or a source is CONSTRAINED UNPREDICTABLE. As in the interpreter,
        // it receives the status after the store.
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

/// `LDAPURSB`, `LDAPURSH` and `LDAPURSW` on a host without FEAT_LRCPC2: `LDAPUR` or
/// `LDAR`, and an extension of the register. If the runtime executes the instruction,
/// the extension changes nothing.
pub(super) fn signed_ordered_load(word: u32) -> Option<Vec<OpKind>> {
    let is_signed = word & 0x3fa0_0c00 == 0x1980_0000;
    if !is_signed || host_accesses().rcpc_offsets {
        return None;
    }
    const LOADS: u32 = 1 << 22;
    let to_width = if word >> 22 & 1 != 0 {
        OpWidth::W32
    } else {
        OpWidth::W64
    };
    let from_width = match (word >> 30, to_width) {
        (0, _) => OpWidth::W8,
        (1, _) => OpWidth::W16,
        (2, OpWidth::W64) => OpWidth::W32,
        // Not allocated.
        _ => return None,
    };
    let access = general_access(word & !(3 << 22) | LOADS)?;
    let mut operations = vec![OpKind::ArmHostAccess(access)];
    let number = word & 31;
    if number != 31 {
        let register = VReg::Arch(ArchReg::Arm(ArmReg::X(number as u8)));
        operations.push(OpKind::SignExtend {
            dst: register,
            src: register,
            from_width,
            to_width,
        });
    }
    Some(operations)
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
        // `LDAR` stands for `LDAPUR` on a host without the latter.
        let load_with_offset = if host_accesses().rcpc_offsets {
            0xd940_0003
        } else {
            0xc8df_fc03
        };
        // (word, host word, address, unprivileged)
        let mut accesses = vec![
            // ldtr x3, [x4, #-8]
            (0xf85f_8883_u32, 0xf940_0003, base_offset(x(4), -8), true),
            // sttrb w3, [sp]
            (0x3800_0be3, 0x3900_0003, Address::Direct(sp), true),
            // ldtrsw x5, [x6]
            (0xb880_08c5, 0xb980_0005, Address::Direct(x(6)), true),
            // ldapur x3, [x4, #16]
            (0xd941_0083, load_with_offset, base_offset(x(4), 16), false),
            // ldlar x1, [x2]
            (0xc8df_7c41, 0xc8df_fc01, Address::Direct(x(2)), false),
        ];
        if HAS_ENCODED_ATOMICS {
            accesses.extend([
                // ldaddal w1, w30, [sp]
                (0xb8e1_03fe, 0xb8e1_001e, Address::Direct(sp), false),
                // casp x2, x3, x4, x5, [x6]
                (0x4822_7cc4, 0x4822_7c04, Address::Direct(x(6)), false),
                // casp x18, x19, x30, xzr, [x6]
                (0x4832_7cde, 0x4832_7c1e, Address::Direct(x(6)), false),
                // ldaxrb w1, [x1]
                (0x085f_fc21, 0x085f_fc01, Address::Direct(x(1)), false),
                // stlxr w30, x2, [sp]
                (0xc81e_ffe2, 0xc81e_fc02, Address::Direct(sp), false),
                // ldxp x0, x1, [x2]
                (0xc87f_0440, 0xc87f_0400, Address::Direct(x(2)), false),
                // stxp wzr, x4, x5, [x3]
                (0xc83f_1464, 0xc83f_1404, Address::Direct(x(3)), false),
                // ldxp w0, w1, [x2] and stlxp w5, w1, w0, [x2]
                (0x887f_0440, 0x887f_0400, Address::Direct(x(2)), false),
                (0x8825_8041, 0x8825_8001, Address::Direct(x(2)), false),
                // stxr w1, x0, [x1], which is CONSTRAINED UNPREDICTABLE
                (0xc801_7c20, 0xc801_7c00, Address::Direct(x(1)), false),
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
            0xc87f_0040, // ldxp x0, x0, [x2], which is UNDEFINED
            0x4823_7cc4, // casp x3, x4, x4, x5, [x6], which is UNDEFINED
            0xf8a0_4820, // prfm
        ] {
            assert_eq!(general_access(word), None, "{word:#010x}");
        }
    }

    #[test]
    fn unprivileged_pairs_and_stores_of_the_base_register_have_ordinary_transfers() {
        let x3 = VReg::Arch(ArchReg::Arm(ArmReg::X(3)));
        // (word, host word, offset, writeback, unprivileged)
        for (word, host, offset, writeback, unprivileged) in [
            (0xe97f_0861_u32, 0xa940_0801, -16, None, true), // ldtp x1, x2, [x3, #-16]
            (0xe881_0861, 0xa900_0801, 0, Some(16), true),   // sttp x1, x2, [x3], #16
            (0xe844_0861, 0xa940_0801, 64, None, true),      // ldtnp x1, x2, [x3, #64]
            // ldtp x3, x2, [x3, #16]! and ldtp x1, x3, [x3], #-32
            (0xe9c1_0863, 0xa940_0803, 16, None, true),
            (0xe8fe_0c61, 0xa940_0c01, 0, None, true),
            (0xe982_0463, 0xa900_0403, 32, Some(32), true), // sttp x3, x1, [x3, #32]!
            (0xf800_8c63, 0xf900_0003, 8, Some(8), false),  // str x3, [x3, #8]!
            (0xb81f_cc63, 0xb900_0003, -4, Some(-4), false), // str w3, [x3, #-4]!
            (0x7800_2c63, 0x7900_0003, 2, Some(2), false),  // strh w3, [x3, #2]!
            (0x381f_fc63, 0x3900_0003, -1, Some(-1), false), // strb w3, [x3, #-1]!
            (0xa981_1063, 0xa900_1003, 16, Some(16), false), // stp x3, x4, [x3, #16]!
            (0x29bf_0c64, 0x2900_0c04, -8, Some(-8), false), // stp w4, w3, [x3, #-8]!
        ] {
            let expected = ArmHostAccess {
                host,
                address: base_offset(x3, offset),
                writeback: writeback.map(|amount| ArmWriteback {
                    register: x3,
                    amount: SrcOperand::Imm(amount),
                }),
                unprivileged,
            };
            assert_eq!(general_access(word), Some(expected), "{word:#010x}");
        }
        for word in [
            0xf800_8c64, // str x4, [x3, #8]!
            0xf800_8463, // str x3, [x3], #8
            0xa981_1464, // stp x4, x5, [x3, #16]!
            0xa9c1_1063, // ldp x3, x4, [x3, #16]!
            0xf800_8fff, // str xzr, [sp, #8]!
        ] {
            assert_eq!(general_access(word), None, "{word:#010x}");
        }
    }

    /// The profile of the guest and the table of the host describe the same words.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn features_of_the_guest_are_extensions_of_the_host() {
        let pairs = [
            (ArmFeatures::FP16, Extensions::FP16),
            (ArmFeatures::FHM, Extensions::FHM),
            (ArmFeatures::JSCVT, Extensions::JSCVT),
            (ArmFeatures::FCMA, Extensions::FCMA),
            (ArmFeatures::FRINTTS, Extensions::FRINTTS),
            (ArmFeatures::BF16, Extensions::BF16),
            (ArmFeatures::I8MM, Extensions::I8MM),
            (ArmFeatures::DOTPROD, Extensions::DOTPROD),
        ];
        let mut counts = [0; 8];
        let mut state = 0x9e37_79b9_u32;
        for _ in 0..4_000_000 {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            // Scalar floating point and Advanced SIMD.
            let word = state & !(15 << 25) | (state >> 28 & 1) << 28 | 7 << 25;
            let Some(features) = instruction_features(word) else {
                continue;
            };
            let extensions = extensions::needed_by(word);
            for (index, (feature, extension)) in pairs.into_iter().enumerate() {
                // FEAT_FHM requires FEAT_FP16, which the profile of the guest checks.
                let implied = feature == ArmFeatures::FP16 && features.contains(ArmFeatures::FHM);
                assert_eq!(
                    features.contains(feature) && !implied,
                    extensions.contains(extension),
                    "{word:#010x}: {features:?}, {extensions:?}"
                );
                counts[index] += usize::from(extensions.contains(extension));
            }
        }
        assert!(counts.iter().all(|&count| count > 0), "{counts:?}");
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
}
