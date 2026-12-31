//! AArch64 instruction words used by the RISC-V region compiler.
//!
//! Encodings follow the Arm Architecture Reference Manual (DDI 0487), chapter
//! C4. Register number 31 is SP or ZR as the instruction class defines.

use crate::lower::cross::riscv::engine::masm::{Cc, Fsz};

/// Zero register, and SP in address and immediate-add operands.
pub(super) const ZR: u8 = 31;

/// Condition field of `B.cond`, `CSEL` and `CSINC`.
pub(super) fn condition(cc: Cc) -> u32 {
    match cc {
        Cc::Eq => 0,
        Cc::Ne => 1,
        Cc::Uge => 2,
        Cc::Ult => 3,
        Cc::Ugt => 8,
        Cc::Ule => 9,
        Cc::Sge => 10,
        Cc::Slt => 11,
        Cc::Sgt => 12,
        Cc::Sle => 13,
    }
}

/// `VS`: the last `FCMP` was unordered, or an addition overflowed.
pub(super) const OVERFLOW: u32 = 6;
/// `VC`: the opposite of [`OVERFLOW`].
pub(super) const NO_OVERFLOW: u32 = 7;
/// `MI`: the last `FCMP` found the first operand smaller.
pub(super) const MINUS: u32 = 4;

fn sf(wide: bool) -> u32 {
    u32::from(wide) << 31
}

/// `Rd`, `Rn` and `Rm` fields.
pub(super) fn registers(rd: u8, rn: u8, rm: u8) -> u32 {
    (u32::from(rm) << 16) | (u32::from(rn) << 5) | u32::from(rd)
}

/// Data-processing (shifted register) with `Rm LSL amount`.
pub(super) fn three_registers(opcode: u32, wide: bool, rd: u8, rn: u8, rm: u8, amount: u32) -> u32 {
    opcode | sf(wide) | (amount << 10) | registers(rd, rn, rm)
}

pub(super) const ADD: u32 = 0x0b00_0000;
pub(super) const SUB: u32 = 0x4b00_0000;
pub(super) const SUBS: u32 = 0x6b00_0000;
pub(super) const AND: u32 = 0x0a00_0000;
pub(super) const BIC: u32 = 0x0a20_0000;
pub(super) const ORR: u32 = 0x2a00_0000;
pub(super) const ORN: u32 = 0x2a20_0000;
pub(super) const EOR: u32 = 0x4a00_0000;
pub(super) const EON: u32 = 0x4a20_0000;
pub(super) const UDIV: u32 = 0x1ac0_0800;
pub(super) const SDIV: u32 = 0x1ac0_0c00;
pub(super) const LSLV: u32 = 0x1ac0_2000;
pub(super) const LSRV: u32 = 0x1ac0_2400;
pub(super) const ASRV: u32 = 0x1ac0_2800;
pub(super) const RORV: u32 = 0x1ac0_2c00;

/// 64-bit `CASPAL` with the compared pair in `Rm`.
pub(super) const CASPAL: u32 = 0x4860_fc00;
/// 64-bit `CCMP` that compares after `EQ` and otherwise clears the flags.
pub(super) const CCMP_EQ: u32 = 0xfa40_0000;

/// `CBNZ` without its displacement.
pub(super) fn compare_and_branch(wide: bool, rt: u8) -> u32 {
    0x3500_0000 | sf(wide) | u32::from(rt)
}

/// `ADD`, `SUB` or `SUBS` with a 12-bit immediate, shifted left by 12 when
/// `shifted` is set.
pub(super) fn add_immediate(
    opcode: u32,
    wide: bool,
    rd: u8,
    rn: u8,
    value: u32,
    shifted: bool,
) -> u32 {
    debug_assert!(value < 1 << 12);
    // The immediate class differs from the register class in bits 28 and 27.
    (opcode ^ 0x1a00_0000)
        | sf(wide)
        | (u32::from(shifted) << 22)
        | (value << 10)
        | registers(rd, rn, 0)
}

pub(super) const AND_IMMEDIATE: u32 = 0x1200_0000;
pub(super) const ORR_IMMEDIATE: u32 = 0x3200_0000;
pub(super) const EOR_IMMEDIATE: u32 = 0x5200_0000;
pub(super) const ANDS_IMMEDIATE: u32 = 0x7200_0000;

/// Field `N:immr:imms` of a bitmask immediate in bits 22:10.
///
/// The value repeats an element of 2 to 64 bits, which is a rotated run of
/// ones. `None` when the value has no such form.
pub(super) fn bitmask(value: u64, wide: bool) -> Option<u32> {
    let value = if wide {
        value
    } else {
        let low = value & 0xffff_ffff;
        low | (low << 32)
    };
    if value == 0 || value == u64::MAX {
        return None;
    }
    let mut size = 64u32;
    while size > 2 {
        let half = size / 2;
        let mask = (1u64 << half) - 1;
        if value & mask != (value >> half) & mask {
            break;
        }
        size = half;
    }
    let mask = u64::MAX >> (64 - size);
    let element = value & mask;
    let ones = element.count_ones();
    // Rotate the run down to bit 0: it starts above the last zero below it.
    let start = if element & 1 != 0 && element >> (size - 1) != 0 {
        size - (!element & mask).leading_zeros().wrapping_sub(64 - size)
    } else {
        element.trailing_zeros()
    };
    let start = start % size;
    let rotated = ((element >> start) | (element << ((size - start) % size))) & mask;
    if rotated != (1u64 << ones) - 1 {
        return None;
    }
    let rotation = (size - start) % size;
    let n = u32::from(size == 64);
    let length = (!(2 * size - 1) & 0x3f) | (ones - 1);
    Some((n << 22) | (rotation << 16) | (length << 10))
}

/// `SBFM` or `UBFM`.
pub(super) fn bitfield(signed: bool, wide: bool, rd: u8, rn: u8, rotation: u32, last: u32) -> u32 {
    let opcode = if signed { 0x1300_0000 } else { 0x5300_0000 };
    opcode
        | sf(wide)
        | (u32::from(wide) << 22)
        | (rotation << 16)
        | (last << 10)
        | registers(rd, rn, 0)
}

/// `EXTR`; with equal sources a rotation to the right.
pub(super) fn extract(wide: bool, rd: u8, high: u8, low: u8, amount: u32) -> u32 {
    0x1380_0000 | sf(wide) | (u32::from(wide) << 22) | (amount << 10) | registers(rd, high, low)
}

/// `MADD` or `MSUB`: `rd = ra ± rn * rm`.
pub(super) fn multiply_add(subtract: bool, wide: bool, rd: u8, ra: u8, rn: u8, rm: u8) -> u32 {
    0x1b00_0000
        | sf(wide)
        | (u32::from(subtract) << 15)
        | (u32::from(ra) << 10)
        | registers(rd, rn, rm)
}

/// `SMULH` or `UMULH`.
pub(super) fn multiply_high(signed: bool, rd: u8, rn: u8, rm: u8) -> u32 {
    let opcode = if signed { 0x9b40_7c00 } else { 0x9bc0_7c00 };
    opcode | registers(rd, rn, rm)
}

pub(super) const RBIT: u32 = 0x5ac0_0000;
pub(super) const CLZ: u32 = 0x5ac0_1000;

/// `RBIT` or `CLZ`.
pub(super) fn one_register(opcode: u32, wide: bool, rd: u8, rn: u8) -> u32 {
    opcode | sf(wide) | registers(rd, rn, 0)
}

/// Reverse all bytes of the register.
pub(super) fn reverse_bytes(wide: bool, rd: u8, rn: u8) -> u32 {
    let opcode = if wide { 0xdac0_0c00 } else { 0x5ac0_0800 };
    opcode | registers(rd, rn, 0)
}

/// `CSEL`: `rd = condition ? rn : rm`.
pub(super) fn select(cc: Cc, rd: u8, rn: u8, rm: u8) -> u32 {
    0x9a80_0000 | (condition(cc) << 12) | registers(rd, rn, rm)
}

/// `CSET` with a raw condition field.
pub(super) fn set(condition: u32, rd: u8) -> u32 {
    0x9a80_0400 | ((condition ^ 1) << 12) | registers(rd, ZR, ZR)
}

/// Access size in bytes to the `size` field.
fn size_field(size: u32) -> u32 {
    size.trailing_zeros() << 30
}

/// How an address is formed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Offset {
    Immediate(i32),
    Register(u8),
}

/// Bits of a load or store that depend on the address form, or `None` when an
/// immediate does not fit. `size` is the access size in bytes.
fn address_bits(size: u32, offset: Offset) -> Option<u32> {
    match offset {
        Offset::Register(index) => Some(0x3820_6800 | (u32::from(index) << 16)),
        Offset::Immediate(value) => {
            let scaled = value >= 0 && value as u32 % size == 0 && (value as u32 / size) < 1 << 12;
            if scaled {
                Some(0x3900_0000 | ((value as u32 / size) << 10))
            } else if (-256..256).contains(&value) {
                Some(0x3800_0000 | ((value as u32 & 0x1ff) << 12))
            } else {
                None
            }
        }
    }
}

/// Operation of a general-purpose load or store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Access {
    Store,
    LoadZero,
    LoadSigned,
}

/// Load or store of 1, 2, 4 or 8 bytes.
pub(super) fn access(kind: Access, size: u32, rt: u8, rn: u8, offset: Offset) -> Option<u32> {
    let operation = match kind {
        Access::Store => 0,
        Access::LoadSigned if size < 8 => 2,
        Access::LoadZero | Access::LoadSigned => 1,
    };
    address_bits(size, offset)
        .map(|bits| bits | size_field(size) | (operation << 22) | registers(rt, rn, 0))
}

/// Load or store of 2, 4, 8 or 16 bytes in a SIMD register.
pub(super) fn simd_access(load: bool, size: u32, rt: u8, rn: u8, offset: Offset) -> Option<u32> {
    let (field, operation) = if size == 16 {
        (0, 2)
    } else {
        (size_field(size), 0)
    };
    let operation = operation | u32::from(load);
    address_bits(size, offset)
        .map(|bits| bits | (1 << 26) | field | (operation << 22) | registers(rt, rn, 0))
}

/// `STP` or `LDP` of 64-bit registers with an offset in bytes.
pub(super) fn pair(load: bool, simd: bool, rt: u8, rt2: u8, rn: u8, offset: i32) -> u32 {
    debug_assert!(offset % 8 == 0 && (-512..512).contains(&offset));
    let opcode = if simd { 0x6d00_0000 } else { 0xa900_0000 };
    opcode
        | (u32::from(load) << 22)
        | (((offset / 8) as u32 & 0x7f) << 15)
        | (u32::from(rt2) << 10)
        | registers(rt, rn, 0)
}

/// `STP` or `LDP` of 32-bit registers with an offset in bytes.
pub(super) fn word_pair(load: bool, rt: u8, rt2: u8, rn: u8, offset: i32) -> u32 {
    debug_assert!(offset % 4 == 0 && (-256..256).contains(&offset));
    0x2900_0000
        | (u32::from(load) << 22)
        | (((offset / 4) as u32 & 0x7f) << 15)
        | (u32::from(rt2) << 10)
        | registers(rt, rn, 0)
}

/// `stp x29, x30, [sp, #-16]!`
pub(super) const PUSH_FRAME: u32 = 0xa9bf_7bfd;
/// `ldp x29, x30, [sp], #16`
pub(super) const POP_FRAME: u32 = 0xa8c1_7bfd;
/// `dmb ish`
pub(super) const BARRIER: u32 = 0xd503_3bbf;
/// `dmb ishld`
pub(super) const LOAD_BARRIER: u32 = 0xd503_39bf;
/// `dmb ishst`
pub(super) const STORE_BARRIER: u32 = 0xd503_3abf;
/// `isb sy`
pub(super) const INSTRUCTION_BARRIER: u32 = 0xd503_3fdf;
pub(super) const RET: u32 = 0xd65f_03c0;
pub(super) const BR: u32 = 0xd61f_0000;
pub(super) const BLR: u32 = 0xd63f_0000;
/// `BL` and `ADR` without their displacements.
pub(super) const BL: u32 = 0x9400_0000;
pub(super) const ADR: u32 = 0x1000_0000;

/// `RET` to the address in `rn`.
pub(super) fn return_through(rn: u8) -> u32 {
    0xd65f_0000 | registers(0, rn, 0)
}

pub(super) const FPCR: u32 = 0xd51b_4400;
pub(super) const FPSR: u32 = 0xd51b_4420;

/// `MSR` for [`FPCR`] or [`FPSR`].
pub(super) fn write_system(register: u32, rt: u8) -> u32 {
    register | u32::from(rt)
}

/// `MRS` for [`FPCR`] or [`FPSR`].
pub(super) fn read_system(register: u32, rt: u8) -> u32 {
    register | (1 << 21) | u32::from(rt)
}

/// Scalar floating-point `ftype` field.
pub(super) fn float_type(size: Fsz) -> u32 {
    (match size {
        Fsz::S => 0,
        Fsz::D => 1,
        Fsz::H => 3,
    }) << 22
}

/// `FMOV` between a general-purpose register and the low half of a SIMD
/// register.
pub(super) fn move_general(to_simd: bool, wide: bool, rd: u8, rn: u8) -> u32 {
    let direction = u32::from(to_simd) << 16;
    let opcode = if wide { 0x9e66_0000 } else { 0x1e26_0000 };
    opcode | direction | registers(rd, rn, 0)
}

/// `FMOV Xd, Vn.D[1]`
pub(super) fn read_high(rd: u8, rn: u8) -> u32 {
    0x9eae_0000 | registers(rd, rn, 0)
}

/// Advanced SIMD three-same on 16 bytes. `bits` is the lane width.
pub(super) fn lanes(opcode: u32, bits: u32, rd: u8, rn: u8, rm: u8) -> u32 {
    opcode | (lane_size(bits) << 22) | registers(rd, rn, rm)
}

/// `size` field of a lane width.
pub(super) fn lane_size(bits: u32) -> u32 {
    bits.trailing_zeros() - 3
}

pub(super) const V_ADD: u32 = 0x4e20_8400;
pub(super) const V_SUB: u32 = 0x6e20_8400;
pub(super) const V_MUL: u32 = 0x4e20_9c00;
pub(super) const V_MLA: u32 = 0x4e20_9400;
pub(super) const V_MLS: u32 = 0x6e20_9400;
pub(super) const V_CMEQ: u32 = 0x6e20_8c00;
pub(super) const V_CMTST: u32 = 0x4e20_8c00;
/// Signed comparison with zero.
pub(super) const V_CMGE_ZERO: u32 = 0x6e20_8800;
pub(super) const V_CMGT: u32 = 0x4e20_3400;
pub(super) const V_CMHI: u32 = 0x6e20_3400;
pub(super) const V_SMAX: u32 = 0x4e20_6400;
pub(super) const V_UMAX: u32 = 0x6e20_6400;
pub(super) const V_SMIN: u32 = 0x4e20_6c00;
pub(super) const V_UMIN: u32 = 0x6e20_6c00;
pub(super) const V_SQADD: u32 = 0x4e20_0c00;
pub(super) const V_UQADD: u32 = 0x6e20_0c00;
pub(super) const V_SQSUB: u32 = 0x4e20_2c00;
pub(super) const V_UQSUB: u32 = 0x6e20_2c00;
pub(super) const V_SSHL: u32 = 0x4e20_4400;
pub(super) const V_USHL: u32 = 0x6e20_4400;
/// Bitwise operations encode their operation in the size field.
pub(super) const V_AND: u32 = 0x4e20_1c00;
pub(super) const V_BIC: u32 = 0x4e60_1c00;
pub(super) const V_ORR: u32 = 0x4ea0_1c00;
pub(super) const V_ORN: u32 = 0x4ee0_1c00;
pub(super) const V_EOR: u32 = 0x6e20_1c00;
pub(super) const V_BSL: u32 = 0x6e60_1c00;
pub(super) const V_BIT: u32 = 0x6ea0_1c00;
pub(super) const V_BIF: u32 = 0x6ee0_1c00;
/// Widening multiplications of the low half; bit 30 selects the high half.
pub(super) const V_SMULL: u32 = 0x0e20_c000;
pub(super) const V_UMULL: u32 = 0x2e20_c000;
/// Sums of adjacent lanes, first in the original width, then in twice the
/// width.
pub(super) const V_ADDP: u32 = 0x4e20_bc00;
pub(super) const V_SADDLP: u32 = 0x4e20_2800;
pub(super) const V_UADDLP: u32 = 0x6e20_2800;
/// Permutations.
pub(super) const V_UZP1: u32 = 0x4e00_1800;
pub(super) const V_UZP2: u32 = 0x4e00_5800;
pub(super) const V_ZIP1: u32 = 0x4e00_3800;
/// Two-register operations.
pub(super) const V_NEG: u32 = 0x6e20_b800;
pub(super) const V_MVN: u32 = 0x6e20_5800;
pub(super) const V_XTN: u32 = 0x0e21_2800;
pub(super) const V_CNT: u32 = 0x0e20_5800;
pub(super) const AESE: u32 = 0x4e28_4800;
pub(super) const AESD: u32 = 0x4e28_5800;
pub(super) const AESMC: u32 = 0x4e28_6800;
pub(super) const AESIMC: u32 = 0x4e28_7800;
/// `LDR Qt, label`
pub(super) const LDR_LITERAL_Q: u32 = 0x9c00_0000;
/// `UDF #0`
pub(super) const UDF: u32 = 0;
/// Reductions across lanes.
pub(super) const V_ADDV: u32 = 0x4e31_b800;
pub(super) const V_UMAXV: u32 = 0x6e30_a800;
pub(super) const V_UMINV: u32 = 0x6e31_a800;
/// `ADDP Dd, Vn.2D`
pub(super) const V_ADDP_D: u32 = 0x5ef1_b800;
/// `UMAXP Vd.2S`
pub(super) const V_UMAXP_2S: u32 = 0x2ea0_a400;
/// `UMINP Vd.2S`
pub(super) const V_UMINP_2S: u32 = 0x2ea0_ac00;
/// `PMULL Vd.1Q, Vn.1D, Vm.1D`
pub(super) const PMULL: u32 = 0x0ee0_e000;
/// `TBL Vd.16B, {Vn.16B}, Vm.16B`
pub(super) const V_TBL: u32 = 0x4e00_0000;
/// Selects the 8-byte form of an operation on 16 bytes.
pub(super) const HALF: u32 = 1 << 30;

/// Shift by an immediate. `field` is `immh:immb`.
pub(super) fn lanes_immediate(opcode: u32, field: u32, rd: u8, rn: u8) -> u32 {
    opcode | (field << 16) | registers(rd, rn, 0)
}

pub(super) const V_SHL: u32 = 0x4f00_5400;
/// Shift left and insert above the lowest bits of the destination.
pub(super) const V_SLI: u32 = 0x6f00_5400;
pub(super) const V_USHR: u32 = 0x6f00_0400;
pub(super) const V_SSHR: u32 = 0x4f00_0400;
/// Extensions of the low half; bit 30 selects the high half.
pub(super) const V_SSHLL: u32 = 0x0f00_a400;
pub(super) const V_USHLL: u32 = 0x2f00_a400;
/// Narrowing shift into the low half.
pub(super) const V_SHRN: u32 = 0x0f00_8400;

/// `imm5` naming lane `index` of `bits` wide lanes, in bits 20:16.
fn lane_index(bits: u32, index: u32) -> u32 {
    let bytes = bits / 8;
    ((2 * index + 1) * bytes) << 16
}

/// `DUP Vd.T, Rn`
pub(super) fn duplicate_general(bits: u32, rd: u8, rn: u8) -> u32 {
    0x4e00_0c00 | lane_index(bits, 0) | registers(rd, rn, 0)
}

/// `DUP Vd.T, Vn.T[0]`
pub(super) fn duplicate_lane(bits: u32, rd: u8, rn: u8) -> u32 {
    0x4e00_0400 | lane_index(bits, 0) | registers(rd, rn, 0)
}

/// `UMOV Rd, Vn.T[index]`
pub(super) fn read_lane(bits: u32, rd: u8, rn: u8, index: u32) -> u32 {
    let wide = u32::from(bits == 64) << 30;
    0x0e00_3c00 | wide | lane_index(bits, index) | registers(rd, rn, 0)
}

/// `INS Vd.T[index], Rn`
pub(super) fn write_lane(bits: u32, rd: u8, index: u32, rn: u8) -> u32 {
    0x4e00_1c00 | lane_index(bits, index) | registers(rd, rn, 0)
}

/// `INS Vd.T[to], Vn.T[0]`
pub(super) fn copy_lane(bits: u32, rd: u8, to: u32, rn: u8) -> u32 {
    0x6e00_0400 | lane_index(bits, to) | registers(rd, rn, 0)
}

/// `EXT Vd.16B, Vn.16B, Vm.16B, #first`: 16 bytes of `rm:rn` from `first`.
pub(super) fn extract_vector(rd: u8, rn: u8, rm: u8, first: u32) -> u32 {
    0x6e00_0000 | (first << 11) | registers(rd, rn, rm)
}

/// `MOVI Vd.4S, #(value << shift)` with `shift` 0, 8, 16 or 24.
pub(super) fn splat_word(rd: u8, value: u8, shift: u32) -> u32 {
    let value = u32::from(value);
    0x4f00_0400 | ((shift / 8) << 13) | ((value >> 5) << 16) | ((value & 0x1f) << 5) | u32::from(rd)
}

/// `MOVI Vd.8H, #(value << 8)`
pub(super) fn splat_upper_byte(rd: u8, value: u8) -> u32 {
    splat_word(rd, value, 8) | 0x8000
}

/// `MOVI Vd.16B, #value`
pub(super) fn splat_byte(rd: u8, value: u8) -> u32 {
    let value = u32::from(value);
    0x4f00_e400 | ((value >> 5) << 16) | ((value & 0x1f) << 5) | u32::from(rd)
}

/// Lanewise floating-point operation. The opcodes below are those for binary32.
pub(super) fn float_lanes(opcode: u32, size: Fsz, rd: u8, rn: u8, rm: u8) -> u32 {
    /// Set in operations on three registers.
    const THREE_REGISTERS: u32 = 1 << 10;
    let opcode = match size {
        Fsz::S => opcode,
        Fsz::D => opcode | (1 << 22),
        // Binary16 has classes of its own with a shorter operation field.
        Fsz::H if opcode & THREE_REGISTERS != 0 => opcode ^ 0x0060_c000,
        Fsz::H => opcode | 0x0058_0000,
    };
    opcode | registers(rd, rn, rm)
}

pub(super) const V_FADD: u32 = 0x4e20_d400;
pub(super) const V_FSUB: u32 = 0x4ea0_d400;
pub(super) const V_FMUL: u32 = 0x6e20_dc00;
pub(super) const V_FDIV: u32 = 0x6e20_fc00;
pub(super) const V_FMAX: u32 = 0x4e20_f400;
pub(super) const V_FMIN: u32 = 0x4ea0_f400;
/// These prefer a number to a quiet NaN.
pub(super) const V_FMAXNM: u32 = 0x4e20_c400;
pub(super) const V_FMINNM: u32 = 0x4ea0_c400;
pub(super) const V_FMLA: u32 = 0x4e20_cc00;
pub(super) const V_FMLS: u32 = 0x4ea0_cc00;
pub(super) const V_FCMEQ: u32 = 0x4e20_e400;
pub(super) const V_FCMGE: u32 = 0x6e20_e400;
pub(super) const V_FCMGT: u32 = 0x6ea0_e400;
pub(super) const V_FNEG: u32 = 0x6ea0_f800;
pub(super) const V_FSQRT: u32 = 0x6ea1_f800;
/// Compares magnitudes.
pub(super) const V_FACGT: u32 = 0x6ea0_ec00;
/// Greater than or equal to zero.
pub(super) const V_FCMGE_ZERO: u32 = 0x6ea0_c800;
/// Rounds in the mode of FPCR and reports inexact results.
pub(super) const V_FRINTX: u32 = 0x6e21_9800;
/// These round to an integral value without a report.
pub(super) const V_FRINTN: u32 = 0x4e21_8800;
pub(super) const V_FRINTM: u32 = 0x4e21_9800;
pub(super) const V_FRINTP: u32 = 0x4ea1_8800;
pub(super) const V_FRINTZ: u32 = 0x4ea1_9800;
pub(super) const V_FRINTA: u32 = 0x6e21_8800;
pub(super) const V_FRINTI: u32 = 0x6ea1_9800;
pub(super) const V_SCVTF: u32 = 0x4e21_d800;
pub(super) const V_UCVTF: u32 = 0x6e21_d800;
/// Conversions to signed integers; [`UNSIGNED`] selects unsigned ones.
pub(super) const V_FCVTNS: u32 = 0x4e21_a800;
pub(super) const V_FCVTMS: u32 = 0x4e21_b800;
pub(super) const V_FCVTAS: u32 = 0x4e21_c800;
pub(super) const V_FCVTPS: u32 = 0x4ea1_a800;
pub(super) const V_FCVTZS: u32 = 0x4ea1_b800;
pub(super) const UNSIGNED: u32 = 1 << 29;
/// To the format of twice the size, which selects the instruction. [`HALF`]
/// selects the upper lanes of the source.
pub(super) const V_FCVTL: u32 = 0x0e21_7800;
/// From the format of twice the size, which selects the instruction. [`HALF`]
/// selects the upper lanes of the result.
pub(super) const V_FCVTN: u32 = 0x0e21_6800;
/// Binary64 to binary32, rounded to odd.
pub(super) const V_FCVTXN: u32 = 0x2e61_6800;

#[cfg(test)]
mod tests {
    use super::*;

    /// Expand `N:immr:imms` as the architecture's `DecodeBitMasks` does.
    fn decode(field: u32) -> u64 {
        let n = (field >> 22) & 1;
        let rotation = (field >> 16) & 0x3f;
        let length = (field >> 10) & 0x3f;
        let size = 1u32 << (31 - ((n << 6) | (!length & 0x3f)).leading_zeros());
        let ones = (length & (size - 1)) + 1;
        let rotation = rotation & (size - 1);
        let mut value = 0u64;
        for bit in 0..64 {
            if (bit + rotation) % size < ones {
                value |= 1 << bit;
            }
        }
        value
    }

    #[test]
    fn bitmask_accepts_exactly_the_rotated_runs() {
        let mut count = 0;
        for size in [2u32, 4, 8, 16, 32, 64] {
            for ones in 1..size {
                for rotation in 0..size {
                    let mut value = 0u64;
                    for bit in 0..64 {
                        if (bit + rotation) % size < ones {
                            value |= 1 << bit;
                        }
                    }
                    let field = bitmask(value, true).expect("encodable");
                    assert_eq!(decode(field), value, "{value:#x}");
                    if size <= 32 {
                        let field = bitmask(value, false).expect("encodable");
                        assert_eq!(decode(field) as u32, value as u32);
                        assert_eq!(field >> 22, 0);
                    }
                    count += 1;
                }
            }
        }
        assert_eq!(count, 5334);
        for value in [0, u64::MAX, 5, 0x1234, 0xffff_ffff_0000_0005] {
            assert_eq!(bitmask(value, true), None, "{value:#x}");
        }
        assert_eq!(bitmask(0xffff_ffff, false), None);
    }

    #[test]
    fn words_match_the_llvm_assembler() {
        // llvm-mc -triple=aarch64 -mattr=+aes,+lse,+fullfp16 -show-encoding
        for (word, expected) in [
            (three_registers(ADD, true, 1, 2, 3, 4), 0x8b03_1041),
            (three_registers(SUBS, false, 31, 2, 3, 1), 0x6b03_045f),
            (add_immediate(ADD, true, 1, 2, 5, false), 0x9100_1441),
            (add_immediate(SUBS, true, 1, 2, 5, true), 0xf140_1441),
            (bitfield(false, true, 1, 2, 12, 21), 0xd34c_5441),
            (bitfield(true, false, 1, 2, 0, 7), 0x1300_1c41),
            (extract(true, 1, 2, 2, 9), 0x93c2_2441),
            (multiply_add(true, true, 1, 4, 2, 3), 0x9b03_9041),
            (select(Cc::Ult, 1, 2, 3), 0x9a83_3041),
            (set(OVERFLOW, 1), 0x9a9f_77e1),
            (pair(true, false, 1, 2, 3, -16), 0xa97f_0861),
            (pair(false, true, 1, 2, 3, 32), 0x6d02_0861),
            (word_pair(false, 1, 2, 31, 32), 0x2904_0be1),
            (CASPAL | registers(16, 2, 0), 0x4860_fc50),
            (CCMP_EQ | registers(0, 1, 17), 0xfa51_0020),
            (
                access(Access::LoadSigned, 2, 1, 2, Offset::Immediate(6)).unwrap(),
                0x7980_0c41,
            ),
            (
                access(Access::Store, 8, 1, 2, Offset::Immediate(-8)).unwrap(),
                0xf81f_8041,
            ),
            (
                access(Access::LoadZero, 1, 1, 2, Offset::Register(3)).unwrap(),
                0x3863_6841,
            ),
            (
                simd_access(true, 16, 1, 2, Offset::Immediate(32)).unwrap(),
                0x3dc0_0841,
            ),
            (
                simd_access(false, 8, 1, 2, Offset::Register(3)).unwrap(),
                0xfc23_6841,
            ),
            (move_general(true, true, 1, 2), 0x9e67_0041),
            (move_general(false, false, 1, 2), 0x1e26_0041),
            (lanes(V_CMHI, 16, 1, 2, 3), 0x6e63_3441),
            (lanes(V_ADDP, 32, 1, 2, 3), 0x4ea3_bc41),
            (lanes(V_SADDLP, 16, 1, 2, 0), 0x4e60_2841),
            (lanes(V_UADDLP, 16, 1, 2, 0), 0x6e60_2841),
            (lanes_immediate(V_SHL, 32 + 3, 1, 2), 0x4f23_5441),
            (lanes_immediate(V_SLI, 32 + 31, 1, 2), 0x6f3f_5441),
            (lanes(V_CMGE_ZERO, 64, 1, 2, 0), 0x6ee0_8841),
            (duplicate_general(32, 1, 2), 0x4e04_0c41),
            (read_lane(64, 1, 2, 1), 0x4e18_3c41),
            (write_lane(8, 1, 5, 2), 0x4e0b_1c41),
            (extract_vector(1, 2, 3, 7), 0x6e03_3841),
            (splat_word(1, 0x40, 16), 0x4f02_4401),
            (splat_byte(1, 63), 0x4f01_e7e1),
            (float_lanes(V_FMLS, Fsz::D, 1, 2, 3), 0x4ee3_cc41),
            (float_lanes(V_FACGT, Fsz::D, 1, 2, 3), 0x6ee3_ec41),
            (float_lanes(V_FCMGE_ZERO, Fsz::S, 1, 2, 0), 0x6ea0_c841),
            (float_lanes(V_FRINTX, Fsz::D, 1, 2, 0), 0x6e61_9841),
            (float_lanes(V_SCVTF, Fsz::S, 1, 2, 0), 0x4e21_d841),
            (float_lanes(V_UCVTF, Fsz::D, 1, 2, 0), 0x6e61_d841),
            (float_lanes(V_FDIV, Fsz::H, 1, 2, 3), 0x6e43_3c41),
            (float_lanes(V_FMLS, Fsz::H, 1, 2, 3), 0x4ec3_0c41),
            (float_lanes(V_FCMGT, Fsz::H, 1, 2, 3), 0x6ec3_2441),
            (float_lanes(V_FCMGE_ZERO, Fsz::H, 1, 2, 0), 0x6ef8_c841),
            (float_lanes(V_FSQRT, Fsz::H, 1, 2, 0), 0x6ef9_f841),
            (float_lanes(V_SCVTF, Fsz::H, 1, 2, 0), 0x4e79_d841),
            (
                float_lanes(V_FCVTZS | UNSIGNED, Fsz::H, 1, 2, 0),
                0x6ef9_b841,
            ),
            (float_lanes(V_FCVTL | HALF, Fsz::S, 1, 2, 0), 0x4e21_7841),
            (float_lanes(V_FCVTN | HALF, Fsz::D, 1, 2, 0), 0x4e61_6841),
            (splat_upper_byte(1, 0x10), 0x4f00_a601),
            (V_FCVTXN | HALF | registers(1, 2, 0), 0x6e61_6841),
            (float_lanes(V_FMINNM, Fsz::S, 1, 2, 3), 0x4ea3_c441),
            (float_lanes(V_FMAXNM, Fsz::H, 1, 2, 3), 0x4e43_0441),
            (float_lanes(V_FRINTN, Fsz::D, 1, 2, 0), 0x4e61_8841),
            (float_lanes(V_FRINTM, Fsz::S, 1, 2, 0), 0x4e21_9841),
            (float_lanes(V_FRINTP, Fsz::H, 1, 2, 0), 0x4ef9_8841),
            (float_lanes(V_FRINTZ, Fsz::S, 1, 2, 0), 0x4ea1_9841),
            (float_lanes(V_FRINTA, Fsz::D, 1, 2, 0), 0x6e61_8841),
            (float_lanes(V_FRINTI, Fsz::S, 1, 2, 0), 0x6ea1_9841),
            (lanes(V_UMINV, 32, 1, 2, 0), 0x6eb1_a841),
            (V_UMINP_2S | registers(1, 2, 3), 0x2ea3_ac41),
            (V_ORN | registers(1, 2, 3), 0x4ee3_1c41),
            (V_MVN | registers(1, 2, 0), 0x6e20_5841),
            (float_lanes(V_FCVTNS, Fsz::D, 1, 2, 0), 0x4e61_a841),
            (float_lanes(V_FCVTMS, Fsz::S, 1, 2, 0), 0x4e21_b841),
            (float_lanes(V_FCVTAS, Fsz::D, 1, 2, 0), 0x4e61_c841),
            (float_lanes(V_FCVTPS, Fsz::S, 1, 2, 0), 0x4ea1_a841),
            (
                float_lanes(V_FCVTZS | UNSIGNED, Fsz::D, 1, 2, 0),
                0x6ee1_b841,
            ),
        ] {
            assert_eq!(word, expected, "{word:#010x}");
        }
    }
}
