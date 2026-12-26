//! RISC-V instruction decoder.
//!
//! [`decode`] resolves a 32-bit instruction word into a fully-populated
//! [`Insn`]; [`decode_compressed`] handles the 16-bit RVC encodings.
//! [`decode_at`] fetches from memory, selecting the width from the low two bits
//! of the first parcel, and is the entry point used by the execution loop.
//!
//! Decoding is gated by the active [`Isa`]: encodings belonging to a disabled
//! extension resolve to [`Op::Illegal`] so the CPU raises an illegal-instruction
//! exception, exactly as hardware would when the extension is absent.

use super::{DecodeError, Insn, Op};
use crate::memory::Memory;
use crate::{Isa, Xlen};

mod atomic;
use atomic::decode_amo;
mod hypervisor;
mod op_imm;
mod zfa_moves;
use hypervisor::decode_hypervisor_mem;
use op_imm::{decode_op_imm, decode_op_imm32};
use zfa_moves::decode_zfa_rv32_move;

// ---------------------------------------------------------------------------
// Field extraction helpers (operate on the 32-bit instruction word).
// ---------------------------------------------------------------------------

#[inline]
fn opcode(w: u32) -> u32 {
    w & 0x7f
}
#[inline]
fn rd(w: u32) -> u8 {
    ((w >> 7) & 0x1f) as u8
}
#[inline]
fn funct3(w: u32) -> u8 {
    ((w >> 12) & 0x7) as u8
}
#[inline]
fn rs1(w: u32) -> u8 {
    ((w >> 15) & 0x1f) as u8
}
#[inline]
fn rs2(w: u32) -> u8 {
    ((w >> 20) & 0x1f) as u8
}
#[inline]
fn rs3(w: u32) -> u8 {
    ((w >> 27) & 0x1f) as u8
}
#[inline]
fn funct7(w: u32) -> u32 {
    (w >> 25) & 0x7f
}
#[inline]
fn funct2(w: u32) -> u32 {
    (w >> 25) & 0x3
}

// Sign-extended immediates.
#[inline]
fn imm_i(w: u32) -> i64 {
    (w as i32 as i64) >> 20
}
#[inline]
fn imm_s(w: u32) -> i64 {
    let hi = (w >> 25) & 0x7f;
    let lo = (w >> 7) & 0x1f;
    let v = (hi << 5) | lo;
    // sign extend 12 bits
    ((v as i32) << 20 >> 20) as i64
}
#[inline]
fn imm_b(w: u32) -> i64 {
    let b12 = (w >> 31) & 1;
    let b11 = (w >> 7) & 1;
    let b10_5 = (w >> 25) & 0x3f;
    let b4_1 = (w >> 8) & 0xf;
    let v = (b12 << 12) | (b11 << 11) | (b10_5 << 5) | (b4_1 << 1);
    ((v as i32) << 19 >> 19) as i64
}
#[inline]
fn imm_u(w: u32) -> i64 {
    (w & 0xffff_f000) as i32 as i64
}
#[inline]
fn imm_j(w: u32) -> i64 {
    let b20 = (w >> 31) & 1;
    let b19_12 = (w >> 12) & 0xff;
    let b11 = (w >> 20) & 1;
    let b10_1 = (w >> 21) & 0x3ff;
    let v = (b20 << 20) | (b19_12 << 12) | (b11 << 11) | (b10_1 << 1);
    ((v as i32) << 11 >> 11) as i64
}

/// Build a base [`Insn`] with the common register/length fields populated.
fn base(op: Op, w: u32) -> Insn {
    Insn {
        op,
        rd: rd(w),
        rs1: rs1(w),
        rs2: rs2(w),
        rs3: rs3(w),
        imm: 0,
        funct3: funct3(w),
        csr: ((w >> 20) & 0xfff) as u16,
        aq: (w >> 26) & 1 != 0,
        rl: (w >> 25) & 1 != 0,
        len: 4,
        raw: w,
    }
}

/// Decode a 32-bit instruction word under the given XLEN and ISA.
pub fn decode(w: u32, xlen: Xlen, isa: &Isa) -> Insn {
    let rv64 = xlen == Xlen::Rv64;
    match opcode(w) {
        0x37 => with_imm(Op::Lui, w, imm_u(w)),
        0x17 => with_imm(Op::Auipc, w, imm_u(w)),
        0x6f => with_imm(Op::Jal, w, imm_j(w)),
        0x67 if funct3(w) == 0 => with_imm(Op::Jalr, w, imm_i(w)),
        0x63 => decode_branch(w),
        0x03 => decode_load(w, rv64, isa),
        0x23 => decode_store(w, rv64, isa),
        0x13 => decode_op_imm(w, rv64, isa),
        0x1b if rv64 => decode_op_imm32(w, isa),
        0x33 => decode_op(w, rv64, isa),
        0x3b if rv64 => decode_op32(w, isa),
        0x0f => decode_fence(w, isa),
        0x73 => decode_system(w, rv64, isa),
        0x2f if isa.a || isa.zacas => decode_amo(w, rv64, isa),
        0x07 if isa.f || isa.v => decode_load_fp(w, isa),
        0x27 if isa.f || isa.v => decode_store_fp(w, isa),
        0x53 if isa.f => decode_op_fp(w, rv64, isa),
        0x43 if isa.f => decode_fma(Op::FmaddS, Op::FmaddD, Op::FmaddH, Op::FmaddQ, w, isa),
        0x47 if isa.f => decode_fma(Op::FmsubS, Op::FmsubD, Op::FmsubH, Op::FmsubQ, w, isa),
        0x4b if isa.f => decode_fma(Op::FnmsubS, Op::FnmsubD, Op::FnmsubH, Op::FnmsubQ, w, isa),
        0x4f if isa.f => decode_fma(Op::FnmaddS, Op::FnmaddD, Op::FnmaddH, Op::FnmaddQ, w, isa),
        0x57 if isa.v => decode_vector(w),
        0x0b => decode_custom0(w, rv64, isa),
        0x2b => decode_custom1(w, rv64, isa),
        0x5b if isa.xandes => decode_andes_custom2(w, rv64),
        _ => Insn::illegal(w, 4),
    }
}

fn decode_custom0(w: u32, rv64: bool, isa: &Isa) -> Insn {
    if isa.xsoteria && !rv64 {
        let i = decode_xsoteria_custom0(w);
        if !i.is_illegal() {
            return i;
        }
    }
    if isa.xandes {
        let i = decode_andes_custom0(w);
        if !i.is_illegal() {
            return i;
        }
    }
    if isa.xthead {
        let i = decode_thead_custom0(w);
        if !i.is_illegal() {
            return i;
        }
    }
    if isa.xhazard3 {
        let i = decode_hazard3_custom0(w);
        if !i.is_illegal() {
            return i;
        }
    }
    Insn::illegal(w, 4)
}

fn decode_custom1(w: u32, rv64: bool, isa: &Isa) -> Insn {
    if isa.xsoteria && !rv64 {
        let i = decode_xsoteria_custom1(w);
        if !i.is_illegal() {
            return i;
        }
    }
    if isa.xandes {
        let i = decode_andes_custom1(w, rv64);
        if !i.is_illegal() {
            return i;
        }
    }
    Insn::illegal(w, 4)
}

fn thead_bimm6(w: u32) -> u8 {
    ((w >> 20) & 0x3f) as u8
}

fn thead_bimm2(w: u32) -> u8 {
    ((w >> 25) & 0x3) as u8
}

fn decode_thead_custom0(w: u32) -> Insn {
    let f3 = funct3(w);
    let f7 = funct7(w) as u8;
    match f3 {
        0b000 => decode_thead_subop0(w, f7),
        0b001 | 0b010 | 0b011 => decode_thead_arithmetic(w, f3, f7),
        0b100 | 0b101 => decode_thead_mem(w, f3, f7),
        0b110 | 0b111 => {
            let i = decode_thead_mem(w, f3, f7);
            if i.is_illegal() {
                decode_thead_vec(w, f3, f7)
            } else {
                i
            }
        }
        _ => Insn::illegal(w, 4),
    }
}

fn decode_thead_subop0(w: u32, f7: u8) -> Insn {
    use Op::*;

    let rd = rd(w);
    let rs1 = rs1(w);
    let rs2 = rs2(w);
    if rd != 0 {
        return Insn::illegal(w, 4);
    }

    let op = match f7 {
        0 if rs1 == 0 => match rs2 {
            0b00001 => ThDcacheCall,
            0b00011 => ThDcacheCiall,
            0b00010 => ThDcacheIall,
            0b10000 => ThIcacheIall,
            0b10001 => ThIcacheIalls,
            0b10101 => ThL2cacheCall,
            0b10111 => ThL2cacheCiall,
            0b10110 => ThL2cacheIall,
            0b11000 => ThSync,
            0b11001 => ThSyncS,
            0b11010 => ThSyncI,
            0b11011 => ThSyncIS,
            0b00100 => ThIpush,
            0b00101 => ThIpop,
            _ => return Insn::illegal(w, 4),
        },
        1 => match rs2 {
            0b01001 => ThDcacheCpa,
            0b01011 => ThDcacheCipa,
            0b01010 => ThDcacheIpa,
            0b00101 => ThDcacheCva,
            0b00111 => ThDcacheCiva,
            0b00110 => ThDcacheIva,
            0b00001 => ThDcacheCsw,
            0b00011 => ThDcacheCisw,
            0b00010 => ThDcacheIsw,
            0b01000 => ThDcacheCpal1,
            0b00100 => ThDcacheCval1,
            0b11000 => ThIcacheIpa,
            0b10000 => ThIcacheIva,
            _ => return Insn::illegal(w, 4),
        },
        2 => ThSfenceVmas,
        _ => return Insn::illegal(w, 4),
    };
    base(op, w)
}

fn decode_thead_arithmetic(w: u32, f3: u8, f7: u8) -> Insn {
    use Op::*;

    if f3 == 0b010 || f3 == 0b011 {
        let msb = f7 >> 1;
        let lsb = thead_bimm6(w);
        if msb < lsb {
            return Insn::illegal(w, 4);
        }
        let mut i = base(if f3 == 0b011 { ThExtu } else { ThExt }, w);
        i.rs2 = msb;
        i.imm = lsb as i64;
        return i;
    }

    let op = match f7 {
        0b0000000..=0b0000011 => ThAddsl,
        0b0001000 | 0b0001001 => ThSrri,
        0b0001010 => ThSrriw,
        0b1000100 | 0b1000101 => ThTst,
        0b0100000 => ThMveqz,
        0b0100001 => ThMvnez,
        0b0010000 => ThMula,
        0b0010100 => ThMulah,
        0b0010010 => ThMulaw,
        0b0010001 => ThMuls,
        0b0010101 => ThMulsh,
        0b0010011 => ThMulsw,
        0b1000010 => ThFf0,
        0b1000011 => ThFf1,
        0b1000001 => ThRev,
        0b1001000 => ThRevw,
        0b1010000 => ThFmvHwX,
        0b1100000 => ThFmvXHw,
        0b1000000 => ThTstNbz,
        0b0000100 => ThAndn,
        0b0000101 => ThOrn,
        0b0000110 => ThXorn,
        0b0001100 => ThPackl,
        0b0001101 => ThPackh,
        0b0001110 => ThPackhl,
        _ => return Insn::illegal(w, 4),
    };

    let mut i = base(op, w);
    match op {
        ThAddsl => i.imm = thead_bimm2(w) as i64,
        ThSrri | ThTst => i.imm = thead_bimm6(w) as i64,
        ThSrriw => i.imm = rs2(w) as i64,
        _ => {}
    }
    i
}

fn decode_thead_vec(w: u32, f3: u8, f7: u8) -> Insn {
    use Op::*;

    let key = f7 >> 1;
    let op = match f3 {
        0b110 => match key {
            0x20 | 0x21 => ThVmaqa,
            0x22 | 0x23 => ThVmaqau,
            0x24 | 0x25 => ThVmaqasu,
            0x27 => ThVmaqaus,
            _ => return Insn::illegal(w, 4),
        },
        0b111 => match key {
            0x20 | 0x21 => ThVpmaqa,
            0x22 | 0x23 => ThVpmaqau,
            0x24 | 0x25 => ThVpmaqasu,
            0x27 => ThVpmaqaus,
            0x28 | 0x29 => ThVpnclip,
            0x2a | 0x2b => ThVpnclipu,
            0x2c | 0x2d => ThVpwadd,
            0x2e | 0x2f => ThVpwaddu,
            _ => return Insn::illegal(w, 4),
        },
        _ => return Insn::illegal(w, 4),
    };
    base(op, w)
}

fn decode_thead_mem(w: u32, f3: u8, f7: u8) -> Insn {
    use Op::*;

    let key = f7 & 0b1111100;
    let op = match f3 {
        0b100 => match key {
            0b0001100 => ThLbia,
            0b0000100 => ThLbib,
            0b1001100 => ThLbuia,
            0b1000100 => ThLbuib,
            0b0011100 => ThLhia,
            0b0010100 => ThLhib,
            0b1011100 => ThLhuia,
            0b1010100 => ThLhuib,
            0b0101100 => ThLwia,
            0b0100100 => ThLwib,
            0b1101100 => ThLwuia,
            0b1100100 => ThLwuib,
            0b0111100 => ThLdia,
            0b0110100 => ThLdib,
            0b0000000 => ThLrb,
            0b1000000 => ThLrbu,
            0b0010000 => ThLrh,
            0b1010000 => ThLrhu,
            0b0100000 => ThLrw,
            0b1100000 => ThLrwu,
            0b0110000 => ThLrd,
            0b0001000 => ThLurb,
            0b1001000 => ThLurbu,
            0b0011000 => ThLurh,
            0b1011000 => ThLurhu,
            0b0101000 => ThLurw,
            0b1101000 => ThLurwu,
            0b0111000 => ThLurd,
            0b1111100 => ThLdd,
            0b1110000 => ThLwd,
            0b1111000 => ThLwud,
            _ => return Insn::illegal(w, 4),
        },
        0b101 => match key {
            0b0001100 => ThSbia,
            0b0000100 => ThSbib,
            0b0011100 => ThShia,
            0b0010100 => ThShib,
            0b0101100 => ThSwia,
            0b0100100 => ThSwib,
            0b0111100 => ThSdia,
            0b0110100 => ThSdib,
            0b0000000 => ThSrb,
            0b0010000 => ThSrh,
            0b0100000 => ThSrw,
            0b0110000 => ThSrd,
            0b0001000 => ThSurb,
            0b0011000 => ThSurh,
            0b0101000 => ThSurw,
            0b0111000 => ThSurd,
            0b1111100 => ThSdd,
            0b1110000 => ThSwd,
            _ => return Insn::illegal(w, 4),
        },
        0b110 => match key {
            0b0110000 => ThFlrd,
            0b0100000 => ThFlrw,
            0b0111000 => ThFlurd,
            0b0101000 => ThFlurw,
            _ => return Insn::illegal(w, 4),
        },
        0b111 => match key {
            0b0110000 => ThFsrd,
            0b0100000 => ThFsrw,
            0b0111000 => ThFsurd,
            0b0101000 => ThFsurw,
            _ => return Insn::illegal(w, 4),
        },
        _ => return Insn::illegal(w, 4),
    };

    let mut i = base(op, w);
    if thead_auto_mem_op(op) {
        if thead_auto_load_op(op) && i.rd == i.rs1 {
            return Insn::illegal(w, 4);
        }
        i.rs2 = rs2(w);
        i.imm = thead_bimm2(w) as i64;
    } else if thead_pair_mem_op(op) {
        if thead_pair_load_op(op) && i.rd == i.rs2 && i.rd == i.rs1 {
            return Insn::illegal(w, 4);
        }
        let slot_size_shift = if matches!(op, ThLdd | ThSdd) { 4 } else { 3 };
        i.imm = ((f7 & 0b11) as i64) << slot_size_shift;
    } else {
        i.imm = thead_bimm2(w) as i64;
    }
    i
}

fn thead_auto_mem_op(op: Op) -> bool {
    use Op::*;
    matches!(
        op,
        ThLbia
            | ThLbib
            | ThLbuia
            | ThLbuib
            | ThLhia
            | ThLhib
            | ThLhuia
            | ThLhuib
            | ThLwia
            | ThLwib
            | ThLwuia
            | ThLwuib
            | ThLdia
            | ThLdib
            | ThSbia
            | ThSbib
            | ThShia
            | ThShib
            | ThSwia
            | ThSwib
            | ThSdia
            | ThSdib
    )
}

fn thead_auto_load_op(op: Op) -> bool {
    use Op::*;
    matches!(
        op,
        ThLbia
            | ThLbib
            | ThLbuia
            | ThLbuib
            | ThLhia
            | ThLhib
            | ThLhuia
            | ThLhuib
            | ThLwia
            | ThLwib
            | ThLwuia
            | ThLwuib
            | ThLdia
            | ThLdib
    )
}

fn thead_pair_mem_op(op: Op) -> bool {
    use Op::*;
    matches!(op, ThLdd | ThLwd | ThLwud | ThSdd | ThSwd)
}

fn thead_pair_load_op(op: Op) -> bool {
    use Op::*;
    matches!(op, ThLdd | ThLwd | ThLwud)
}

fn andes_base(op: Op, w: u32, imm: i64) -> Insn {
    let mut i = with_imm(op, w, imm);
    i.rs1 = 3; // gp is the implicit base for XAndesPerf GP-relative forms.
    i
}

fn sign_flagged(mut imm: i64, w: u32, sign_extend_from_bit: u32) -> i64 {
    if w & 0x8000_0000 != 0 {
        imm |= !((1i64 << sign_extend_from_bit) - 1);
    }
    imm
}

fn andes_gp_lb_imm(w: u32) -> i64 {
    let imm = ((w >> 14) & 0x1)
        | (((w >> 21) & 0x3ff) << 1)
        | (((w >> 20) & 0x1) << 11)
        | (((w >> 17) & 0x7) << 12)
        | (((w >> 15) & 0x3) << 15);
    sign_flagged(imm as i64, w, 17)
}

fn andes_gp_lh_imm(w: u32) -> i64 {
    let imm = (((w >> 21) & 0x3ff) << 1)
        | (((w >> 20) & 0x1) << 11)
        | (((w >> 17) & 0x7) << 12)
        | (((w >> 15) & 0x3) << 15);
    sign_flagged(imm as i64, w, 17)
}

fn andes_gp_lw_imm(w: u32) -> i64 {
    let imm = (((w >> 22) & 0x1ff) << 2)
        | (((w >> 20) & 0x1) << 11)
        | (((w >> 17) & 0x7) << 12)
        | (((w >> 15) & 0x3) << 15)
        | (((w >> 21) & 0x1) << 17);
    sign_flagged(imm as i64, w, 18)
}

fn andes_gp_ld_imm(w: u32) -> i64 {
    let imm = (((w >> 23) & 0xff) << 3)
        | (((w >> 20) & 0x1) << 11)
        | (((w >> 17) & 0x7) << 12)
        | (((w >> 15) & 0x3) << 15)
        | (((w >> 21) & 0x3) << 17);
    sign_flagged(imm as i64, w, 19)
}

fn andes_gp_sb_imm(w: u32) -> i64 {
    let imm = ((w >> 14) & 0x1)
        | (((w >> 8) & 0xf) << 1)
        | (((w >> 25) & 0x3f) << 5)
        | (((w >> 7) & 0x1) << 11)
        | (((w >> 17) & 0x7) << 12)
        | (((w >> 15) & 0x3) << 15);
    sign_flagged(imm as i64, w, 17)
}

fn andes_gp_sh_imm(w: u32) -> i64 {
    let imm = (((w >> 8) & 0xf) << 1)
        | (((w >> 25) & 0x3f) << 5)
        | (((w >> 7) & 0x1) << 11)
        | (((w >> 17) & 0x7) << 12)
        | (((w >> 15) & 0x3) << 15);
    sign_flagged(imm as i64, w, 17)
}

fn andes_gp_sw_imm(w: u32) -> i64 {
    let imm = (((w >> 9) & 0x7) << 2)
        | (((w >> 25) & 0x3f) << 5)
        | (((w >> 7) & 0x1) << 11)
        | (((w >> 17) & 0x7) << 12)
        | (((w >> 15) & 0x3) << 15)
        | (((w >> 8) & 0x1) << 17);
    sign_flagged(imm as i64, w, 18)
}

fn andes_gp_sd_imm(w: u32) -> i64 {
    let imm = (((w >> 10) & 0x3) << 3)
        | (((w >> 25) & 0x3f) << 5)
        | (((w >> 7) & 0x1) << 11)
        | (((w >> 17) & 0x7) << 12)
        | (((w >> 15) & 0x3) << 15)
        | (((w >> 8) & 0x3) << 17);
    sign_flagged(imm as i64, w, 19)
}

fn andes_stype_imm10(w: u32) -> i64 {
    let imm = (((w >> 8) & 0xf) << 1) | (((w >> 25) & 0x1f) << 5);
    if w & 0x8000_0000 != 0 {
        (imm as i64) | !((1i64 << 10) - 1)
    } else {
        imm as i64
    }
}

fn decode_andes_custom0(w: u32) -> Insn {
    match (w >> 12) & 0x3 {
        0b00 => andes_base(Op::NdsLbgp, w, andes_gp_lb_imm(w)),
        0b01 => andes_base(Op::NdsAddigp, w, andes_gp_lb_imm(w)),
        0b10 => andes_base(Op::NdsLbugp, w, andes_gp_lb_imm(w)),
        0b11 => {
            let mut i = andes_base(Op::NdsSbgp, w, andes_gp_sb_imm(w));
            i.rs2 = rs2(w);
            i
        }
        _ => unreachable!(),
    }
}

fn decode_andes_custom1(w: u32, rv64: bool) -> Insn {
    match funct3(w) {
        0b000 => {
            let mut i = andes_base(Op::NdsShgp, w, andes_gp_sh_imm(w));
            i.rs2 = rs2(w);
            i
        }
        0b001 => andes_base(Op::NdsLhgp, w, andes_gp_lh_imm(w)),
        0b010 => andes_base(Op::NdsLwgp, w, andes_gp_lw_imm(w)),
        0b100 => {
            let mut i = andes_base(Op::NdsSwgp, w, andes_gp_sw_imm(w));
            i.rs2 = rs2(w);
            i
        }
        0b101 => andes_base(Op::NdsLhugp, w, andes_gp_lh_imm(w)),
        0b011 if rv64 => andes_base(Op::NdsLdgp, w, andes_gp_ld_imm(w)),
        0b110 if rv64 => andes_base(Op::NdsLwugp, w, andes_gp_lw_imm(w)),
        0b111 if rv64 => {
            let mut i = andes_base(Op::NdsSdgp, w, andes_gp_sd_imm(w));
            i.rs2 = rs2(w);
            i
        }
        _ => Insn::illegal(w, 4),
    }
}

fn decode_andes_custom2(w: u32, rv64: bool) -> Insn {
    match funct3(w) {
        0b000 => {
            let op = match funct7(w) {
                0x05 => Op::NdsLeaH,
                0x06 => Op::NdsLeaW,
                0x07 => Op::NdsLeaD,
                0x08 if rv64 => Op::NdsLeaBZe,
                0x09 if rv64 => Op::NdsLeaHZe,
                0x0a if rv64 => Op::NdsLeaWZe,
                0x0b if rv64 => Op::NdsLeaDZe,
                0x10 => Op::NdsFfb,
                0x11 => Op::NdsFfzmism,
                0x12 => Op::NdsFfmism,
                0x13 => Op::NdsFlmism,
                _ => return Insn::illegal(w, 4),
            };
            base(op, w)
        }
        0b010 | 0b011 => {
            let msb = ((w >> 26) & 0x3f) as u8;
            let lsb = ((w >> 20) & 0x3f) as u8;
            if !rv64 && (msb > 0x1f || lsb > 0x1f) {
                return Insn::illegal(w, 4);
            }
            let mut i = base(
                if funct3(w) == 0b010 {
                    Op::NdsBfoz
                } else {
                    Op::NdsBfos
                },
                w,
            );
            i.rs2 = msb;
            i.imm = lsb as i64;
            i
        }
        0b101 | 0b110 => {
            let imm7 = ((w >> 20) & 0x1f) | (((w >> 7) & 0x1) << 5) | (((w >> 30) & 0x1) << 6);
            let mut i = with_imm(
                if funct3(w) == 0b101 {
                    Op::NdsBeqc
                } else {
                    Op::NdsBnec
                },
                w,
                andes_stype_imm10(w),
            );
            i.rs2 = imm7 as u8;
            i
        }
        0b111 => {
            let cimm = ((w >> 20) & 0x1f) | (((w >> 7) & 0x1) << 5);
            if !rv64 && cimm > 0x1f {
                return Insn::illegal(w, 4);
            }
            let mut i = with_imm(
                if (w >> 30) & 0x1 != 0 {
                    Op::NdsBbs
                } else {
                    Op::NdsBbc
                },
                w,
                andes_stype_imm10(w),
            );
            i.rs2 = cimm as u8;
            i
        }
        _ => Insn::illegal(w, 4),
    }
}

/// Hazard3 Xh3bextm CUSTOM-0 (opcode 0x0b).
///
/// `h3.bextm rd, rs1, rs2, nbits`: `funct3=0`, `funct7[6:4]=0`,
/// `funct7[0]=0`, and `nbits = funct7[3:1] + 1`.
///
/// `h3.bextmi rd, rs1, shamt, nbits`: `funct3=4`, `imm[11:9]=0`,
/// `imm[5]=0`, `shamt=imm[4:0]`, and `nbits = imm[8:6] + 1`.
fn decode_hazard3_custom0(w: u32) -> Insn {
    match funct3(w) {
        0b000 => {
            let f7 = funct7(w);
            if f7 & 0x71 != 0 {
                return Insn::illegal(w, 4);
            }
            with_imm(Op::H3Bextm, w, (((f7 >> 1) & 0x7) + 1) as i64)
        }
        0b100 => {
            let imm12 = (w >> 20) & 0xfff;
            if imm12 & 0xe20 != 0 {
                return Insn::illegal(w, 4);
            }
            let mut i = with_imm(Op::H3Bextmi, w, (((imm12 >> 6) & 0x7) + 1) as i64);
            i.rs2 = (imm12 & 0x1f) as u8;
            i
        }
        _ => Insn::illegal(w, 4),
    }
}

/// Xsoteria CUSTOM-0 (opcode 0x0b): immediate and unary bit-manipulation.
///
/// Field layout matches the standard R/I positions: `funct7 = w[31:25]`,
/// `imm5 = w[24:20]`, `rs1 = w[19:15]`, `funct3 = w[14:12]`, `rd = w[11:7]`.
/// Mirrors the IDA `ana_soteria_custom0` decoder. RV32 only (enforced by the
/// caller).
fn decode_xsoteria_custom0(w: u32) -> Insn {
    let f3 = funct3(w);
    let f7 = funct7(w);
    let imm5 = ((w >> 20) & 0x1f) as i64;
    match f3 {
        0b000 if f7 == 0x00 => with_imm(Op::Grevi, w, imm5),
        0b001 if f7 == 0x00 => with_imm(Op::Bitci, w, imm5),
        0b001 if f7 == 0x20 => with_imm(Op::Bitsi, w, imm5),
        // fls / clz / pcnt are unary: the rs2 field (w[24:20]) must be zero.
        0b010 if f7 == 0x00 && imm5 == 0 => base(Op::Fls, w),
        0b010 if f7 == 0x20 && imm5 == 0 => base(Op::Clz, w),
        0b011 if f7 == 0x00 && imm5 == 0 => base(Op::Pcnt, w),
        _ => Insn::illegal(w, 4),
    }
}

/// Xsoteria CUSTOM-1 (opcode 0x2b): register-register bit-manipulation.
/// Mirrors the IDA `ana_soteria_custom1` decoder. RV32 only.
fn decode_xsoteria_custom1(w: u32) -> Insn {
    let f3 = funct3(w);
    let f7 = funct7(w);
    match f3 {
        0b000 if f7 == 0x00 => base(Op::Grev, w),
        0b001 if f7 == 0x00 => base(Op::Bitc, w),
        0b001 if f7 == 0x20 => base(Op::Bits, w),
        _ => Insn::illegal(w, 4),
    }
}

/// OP-V (0x57): vector configuration (funct3 == 0b111) and integer arithmetic
/// (OPIVV/OPIVX/OPIVI).
fn decode_vector(w: u32) -> Insn {
    let f3 = funct3(w);
    // Integer arithmetic: OPIVV(000) / OPIVI(011) / OPIVX(100), op in funct6.
    if f3 == 0b000 || f3 == 0b011 || f3 == 0b100 {
        let funct6 = w >> 26;
        let op = match funct6 {
            0b000000 => Op::Vadd,
            0b000010 if f3 != 0b011 => Op::Vsub, // no OPIVI form
            0b000011 if f3 != 0b000 => Op::Vrsub, // no OPIVV form
            0b001001 => Op::Vand,
            0b001010 => Op::Vor,
            0b001011 => Op::Vxor,
            0b000100 if f3 != 0b011 => Op::Vminu, // vv/vx
            0b000101 if f3 != 0b011 => Op::Vmin,
            0b000110 if f3 != 0b011 => Op::Vmaxu,
            0b000111 if f3 != 0b011 => Op::Vmax,
            0b100101 => Op::Vsll,
            0b101000 => Op::Vsrl,
            0b101001 => Op::Vsra,
            0b010111 => Op::Vmerge, // vmerge (vm=0) / vmv.v.* (vm=1)
            0b011000 => Op::Vmseq,  // vv/vx/vi
            0b011001 => Op::Vmsne,
            0b011010 if f3 != 0b011 => Op::Vmsltu, // vv/vx
            0b011011 if f3 != 0b011 => Op::Vmslt,
            0b011100 => Op::Vmsleu, // vv/vx/vi
            0b011101 => Op::Vmsle,
            0b011110 if f3 != 0b000 => Op::Vmsgtu, // vx/vi
            0b011111 if f3 != 0b000 => Op::Vmsgt,
            // Slides (vx/vi forms; OPIVV 0b001110 is vrgatherei16).
            0b001110 if f3 != 0b000 => Op::Vslideup,
            0b001111 if f3 != 0b000 => Op::Vslidedown,
            // Gathers: vrgather (vv/vx/vi), vrgatherei16 (vv only).
            0b001100 => Op::Vrgather,
            0b001110 if f3 == 0b000 => Op::Vrgatherei16,
            // Widening integer sum reductions (.vs form, OPIVV only).
            0b110000 if f3 == 0b000 => Op::Vwredsumu,
            0b110001 if f3 == 0b000 => Op::Vwredsum,
            // Add/subtract with carry/borrow (vsbc/vmsbc have no immediate form).
            0b010000 => Op::Vadc,
            0b010001 => Op::Vmadc,
            0b010010 if f3 != 0b011 => Op::Vsbc,
            0b010011 if f3 != 0b011 => Op::Vmsbc,
            // Saturating add/subtract (ssub variants have no immediate form).
            0b100000 => Op::Vsaddu,
            0b100001 => Op::Vsadd,
            0b100010 if f3 != 0b011 => Op::Vssubu,
            0b100011 if f3 != 0b011 => Op::Vssub,
            // Scaling shift right (vv/vx/vi) and fractional multiply (vv/vx).
            0b101010 => Op::Vssrl,
            0b101011 => Op::Vssra,
            0b100111 if f3 != 0b011 => Op::Vsmul,
            0b100111 if f3 == 0b011 => Op::Vmvr, // vmv<nr>r.v whole-register move
            // Narrowing shift / clip (wide 2*SEW vs2 source).
            0b101100 => Op::Vnsrl,
            0b101101 => Op::Vnsra,
            0b101110 => Op::Vnclipu,
            0b101111 => Op::Vnclip,
            _ => return Insn::illegal(w, 4),
        };
        return base(op, w);
    }
    // OPMVV(010) / OPMVX(110): integer multiply/divide.
    if f3 == 0b010 || f3 == 0b110 {
        let funct6 = w >> 26;
        let op = match funct6 {
            0b100101 => Op::Vmul,
            0b100111 => Op::Vmulh,
            0b100100 => Op::Vmulhu,
            0b100110 => Op::Vmulhsu,
            0b100000 => Op::Vdivu,
            0b100001 => Op::Vdiv,
            0b100010 => Op::Vremu,
            0b100011 => Op::Vrem,
            // Integer multiply-add.
            0b101101 => Op::Vmacc,
            0b101111 => Op::Vnmsac,
            0b101001 => Op::Vmadd,
            0b101011 => Op::Vnmsub,
            // Integer reductions are OPMVV-only (funct3 == 0b010).
            0b000000 if f3 == 0b010 => Op::Vredsum,
            0b000001 if f3 == 0b010 => Op::Vredand,
            0b000010 if f3 == 0b010 => Op::Vredor,
            0b000011 if f3 == 0b010 => Op::Vredxor,
            0b000100 if f3 == 0b010 => Op::Vredminu,
            0b000101 if f3 == 0b010 => Op::Vredmin,
            0b000110 if f3 == 0b010 => Op::Vredmaxu,
            0b000111 if f3 == 0b010 => Op::Vredmax,
            // Scalar element moves (VWXUNARY0 / VRXUNARY0), funct6 = 010000.
            0b010000 if f3 == 0b010 && (w >> 15) & 0x1f == 0 => Op::VmvXS,
            0b010000 if f3 == 0b010 && (w >> 15) & 0x1f == 0b10000 => Op::Vcpop,
            0b010000 if f3 == 0b010 && (w >> 15) & 0x1f == 0b10001 => Op::Vfirst,
            0b010000 if f3 == 0b110 && (w >> 20) & 0x1f == 0 => Op::VmvSX,
            // Mask set / iota / id (VMUNARY0); vs1 field selects the variant.
            0b010100 if f3 == 0b010 => match (w >> 15) & 0x1f {
                0b00001 => Op::Vmsbf,
                0b00010 => Op::Vmsof,
                0b00011 => Op::Vmsif,
                0b10000 => Op::Viota,
                0b10001 => Op::Vid,
                _ => return Insn::illegal(w, 4),
            },
            // Averaging add/subtract (OPMVV/OPMVX).
            0b001000 => Op::Vaaddu,
            0b001001 => Op::Vaadd,
            0b001010 => Op::Vasubu,
            0b001011 => Op::Vasub,
            // Widening integer add/subtract (.w forms take a wide vs2).
            0b110000 => Op::Vwaddu,
            0b110001 => Op::Vwadd,
            0b110010 => Op::Vwsubu,
            0b110011 => Op::Vwsub,
            0b110100 => Op::VwadduW,
            0b110101 => Op::VwaddW,
            0b110110 => Op::VwsubuW,
            0b110111 => Op::VwsubW,
            // Widening multiply / multiply-accumulate (vwmaccus is vx-only).
            0b111000 => Op::Vwmulu,
            0b111010 => Op::Vwmulsu,
            0b111011 => Op::Vwmul,
            0b111100 => Op::Vwmaccu,
            0b111101 => Op::Vwmacc,
            0b111110 if f3 == 0b110 => Op::Vwmaccus,
            0b111111 => Op::Vwmaccsu,
            // Slide-by-one (OPMVX form, funct3 == 0b110).
            0b001110 if f3 == 0b110 => Op::Vslide1up,
            0b001111 if f3 == 0b110 => Op::Vslide1down,
            // Compress active vs2 elements into vd (OPMVV).
            0b010111 if f3 == 0b010 => Op::Vcompress,
            // Mask-register logical ops are OPMVV-only (funct3 == 0b010).
            0b011000 if f3 == 0b010 => Op::Vmandn,
            0b011001 if f3 == 0b010 => Op::Vmand,
            0b011010 if f3 == 0b010 => Op::Vmor,
            0b011011 if f3 == 0b010 => Op::Vmxor,
            0b011100 if f3 == 0b010 => Op::Vmorn,
            0b011101 if f3 == 0b010 => Op::Vmnand,
            0b011110 if f3 == 0b010 => Op::Vmnor,
            0b011111 if f3 == 0b010 => Op::Vmxnor,
            // Integer extension (VXUNARY0); the vs1 field selects the variant.
            0b010010 if f3 == 0b010 => match (w >> 15) & 0x1f {
                0b00010 => Op::VzextVf8,
                0b00011 => Op::VsextVf8,
                0b00100 => Op::VzextVf4,
                0b00101 => Op::VsextVf4,
                0b00110 => Op::VzextVf2,
                0b00111 => Op::VsextVf2,
                _ => return Insn::illegal(w, 4),
            },
            _ => return Insn::illegal(w, 4),
        };
        return base(op, w);
    }
    // OPFVV(001) / OPFVF(101): floating-point arithmetic.
    if f3 == 0b001 || f3 == 0b101 {
        let vf = f3 == 0b101;
        let funct6 = w >> 26;
        let vs1 = (w >> 15) & 0x1f;
        let op = match funct6 {
            0b000000 => Op::Vfadd,
            0b000010 => Op::Vfsub,
            0b100111 if vf => Op::Vfrsub,
            0b001110 if vf => Op::Vfslide1up,
            0b001111 if vf => Op::Vfslide1down,
            0b010111 if vf => Op::Vfmerge, // vfmerge.vfm (vm=0) / vfmv.v.f (vm=1)
            // Widening FP arithmetic.
            0b110000 => Op::Vfwadd,
            0b110010 => Op::Vfwsub,
            0b110100 => Op::VfwaddW,
            0b110110 => Op::VfwsubW,
            0b111000 => Op::Vfwmul,
            0b111100 => Op::Vfwmacc,
            0b111101 => Op::Vfwnmacc,
            0b111110 => Op::Vfwmsac,
            0b111111 => Op::Vfwnmsac,
            0b100100 => Op::Vfmul,
            0b100000 => Op::Vfdiv,
            0b100001 if vf => Op::Vfrdiv,
            0b000100 => Op::Vfmin,
            0b000110 => Op::Vfmax,
            0b001000 => Op::Vfsgnj,
            0b001001 => Op::Vfsgnjn,
            0b001010 => Op::Vfsgnjx,
            0b011000 => Op::Vmfeq,
            0b011001 => Op::Vmfle,
            0b011011 => Op::Vmflt,
            0b011100 => Op::Vmfne,
            0b011101 if vf => Op::Vmfgt,
            0b011111 if vf => Op::Vmfge,
            0b101100 => Op::Vfmacc,
            0b101101 => Op::Vfnmacc,
            0b101110 => Op::Vfmsac,
            0b101111 => Op::Vfnmsac,
            0b101000 => Op::Vfmadd,
            0b101001 => Op::Vfnmadd,
            0b101010 => Op::Vfmsub,
            0b101011 => Op::Vfnmsub,
            // FP reductions are OPFVV-only (.vs form).
            0b000001 if !vf => Op::Vfredusum,
            0b000011 if !vf => Op::Vfredosum,
            0b000101 if !vf => Op::Vfredmin,
            0b000111 if !vf => Op::Vfredmax,
            0b110001 if !vf => Op::Vfwredusum,
            0b110011 if !vf => Op::Vfwredosum,
            // FP scalar element moves (VWFUNARY0 / VRFUNARY0), funct6 = 010000.
            0b010000 if !vf && vs1 == 0 => Op::VfmvFS,
            0b010000 if vf && (w >> 20) & 0x1f == 0 => Op::VfmvSF,
            // Single-width conversions (VFUNARY0); vs1 field selects the variant.
            0b010010 if !vf => match vs1 {
                0b00000 => Op::VfcvtXuF,
                0b00001 => Op::VfcvtXF,
                0b00010 => Op::VfcvtFXu,
                0b00011 => Op::VfcvtFX,
                0b00110 => Op::VfcvtRtzXuF,
                0b00111 => Op::VfcvtRtzXF,
                0b01000 => Op::VfwcvtXuF,
                0b01001 => Op::VfwcvtXF,
                0b01010 => Op::VfwcvtFXu,
                0b01011 => Op::VfwcvtFX,
                0b01100 => Op::VfwcvtFF,
                0b01110 => Op::VfwcvtRtzXuF,
                0b01111 => Op::VfwcvtRtzXF,
                0b10000 => Op::VfncvtXuF,
                0b10001 => Op::VfncvtXF,
                0b10010 => Op::VfncvtFXu,
                0b10011 => Op::VfncvtFX,
                0b10100 => Op::VfncvtFF,
                0b10101 => Op::VfncvtRodFF,
                0b10110 => Op::VfncvtRtzXuF,
                0b10111 => Op::VfncvtRtzXF,
                _ => return Insn::illegal(w, 4),
            },
            0b010011 if !vf && vs1 == 0 => Op::Vfsqrt,
            0b010011 if !vf && vs1 == 0b00100 => Op::Vfrsqrt7,
            0b010011 if !vf && vs1 == 0b00101 => Op::Vfrec7,
            0b010011 if !vf && vs1 == 0b10000 => Op::Vfclass,
            _ => return Insn::illegal(w, 4),
        };
        return base(op, w);
    }
    if f3 != 0b111 {
        return Insn::illegal(w, 4);
    }
    if (w >> 31) & 1 == 0 {
        // vsetvli: 11-bit vtypei in bits[30:20].
        let mut i = base(Op::Vsetvli, w);
        i.imm = ((w >> 20) & 0x7ff) as i64;
        i
    } else if (w >> 30) & 1 == 1 {
        // vsetivli: 10-bit vtypei in bits[29:20]; AVL is the 5-bit rs1 field.
        let mut i = base(Op::Vsetivli, w);
        i.imm = ((w >> 20) & 0x3ff) as i64;
        i
    } else if (w >> 25) & 0x3f == 0 {
        // vsetvl: vtype comes from rs2.
        base(Op::Vsetvl, w)
    } else {
        Insn::illegal(w, 4)
    }
}

#[inline]
fn with_imm(op: Op, w: u32, imm: i64) -> Insn {
    let mut i = base(op, w);
    i.imm = imm;
    i
}

fn decode_branch(w: u32) -> Insn {
    let op = match funct3(w) {
        0 => Op::Beq,
        1 => Op::Bne,
        4 => Op::Blt,
        5 => Op::Bge,
        6 => Op::Bltu,
        7 => Op::Bgeu,
        _ => return Insn::illegal(w, 4),
    };
    with_imm(op, w, imm_b(w))
}

fn decode_load(w: u32, rv64: bool, isa: &Isa) -> Insn {
    let op = match funct3(w) {
        0 => Op::Lb,
        1 => Op::Lh,
        2 => Op::Lw,
        3 if rv64 => Op::Ld,
        3 if isa.zilsd && rd(w) & 1 == 0 => Op::LdPair,
        4 => Op::Lbu,
        5 => Op::Lhu,
        6 if rv64 => Op::Lwu,
        _ => return Insn::illegal(w, 4),
    };
    with_imm(op, w, imm_i(w))
}

fn decode_store(w: u32, rv64: bool, isa: &Isa) -> Insn {
    let op = match funct3(w) {
        0 => Op::Sb,
        1 => Op::Sh,
        2 => Op::Sw,
        3 if rv64 => Op::Sd,
        3 if isa.zilsd && rs2(w) & 1 == 0 => Op::SdPair,
        _ => return Insn::illegal(w, 4),
    };
    with_imm(op, w, imm_s(w))
}

// OP (R-type): base, M, Zba/Zbb/Zbc/Zbs overlays.
fn decode_op(w: u32, rv64: bool, isa: &Isa) -> Insn {
    let f3 = funct3(w);
    let f7 = funct7(w);
    // M extension.
    if isa.m && f7 == 0b0000001 {
        let op = match f3 {
            0 => Op::Mul,
            1 => Op::Mulh,
            2 => Op::Mulhsu,
            3 => Op::Mulhu,
            4 => Op::Div,
            5 => Op::Divu,
            6 => Op::Rem,
            7 => Op::Remu,
            _ => unreachable!(),
        };
        return base(op, w);
    }
    // Zba.
    if isa.zba && f7 == 0b0010000 {
        let op = match f3 {
            2 => Op::Sh1add,
            4 => Op::Sh2add,
            6 => Op::Sh3add,
            _ => return Insn::illegal(w, 4),
        };
        return base(op, w);
    }
    // Zbb logical-with-negate.
    if isa.zbb && f7 == 0b0100000 {
        match f3 {
            7 => return base(Op::Andn, w),
            6 => return base(Op::Orn, w),
            4 => return base(Op::Xnor, w),
            _ => {}
        }
    }
    // Zbb rotate.
    if isa.zbb && f7 == 0b0110000 {
        match f3 {
            1 => return base(Op::Rol, w),
            5 => return base(Op::Ror, w),
            _ => {}
        }
    }
    // Zbb min/max and Zbc carry-less multiply share funct7=0b0000101.
    if f7 == 0b0000101 {
        if isa.zbc {
            match f3 {
                1 => return base(Op::Clmul, w),
                2 => return base(Op::Clmulr, w),
                3 => return base(Op::Clmulh, w),
                _ => {}
            }
        }
        if isa.zbb {
            match f3 {
                4 => return base(Op::Min, w),
                5 => return base(Op::Minu, w),
                6 => return base(Op::Max, w),
                7 => return base(Op::Maxu, w),
                _ => {}
            }
        }
    }
    // Zbs single-bit (register).
    if isa.zbs {
        match (f7, f3) {
            (0b0100100, 1) => return base(Op::Bclr, w),
            (0b0100100, 5) => return base(Op::Bext, w),
            (0b0110100, 1) => return base(Op::Binv, w),
            (0b0010100, 1) => return base(Op::Bset, w),
            _ => {}
        }
    }
    // Zicond integer conditional.
    if isa.zicond && f7 == 0b0000111 {
        match f3 {
            5 => return base(Op::CzeroEqz, w),
            7 => return base(Op::CzeroNez, w),
            _ => {}
        }
    }
    // Zknh SHA-512 RV32 register-pair helpers.
    if isa.zknh && !rv64 && f3 == 0 {
        match f7 {
            0x28 => return base(Op::Sha512Sum0r, w),
            0x29 => return base(Op::Sha512Sum1r, w),
            0x2a => return base(Op::Sha512Sig0l, w),
            0x2b => return base(Op::Sha512Sig1l, w),
            0x2e => return base(Op::Sha512Sig0h, w),
            0x2f => return base(Op::Sha512Sig1h, w),
            _ => {}
        }
    }
    // Zbkb pack/packh.
    if isa.zbkb && f7 == 0b0000100 {
        match f3 {
            4 => return base(Op::Pack, w),
            7 => return base(Op::Packh, w),
            _ => {}
        }
    }
    // Zbkx crossbar permute.
    if isa.zbkx && f7 == 0b0010100 {
        match f3 {
            2 => return base(Op::Xperm4, w),
            4 => return base(Op::Xperm8, w),
            _ => {}
        }
    }
    if f3 == 0 {
        // AES-32 round helpers (Zkne / Zknd), RV32-only. funct7[6:5] is `bs`.
        if !rv64 {
            let bs = (f7 >> 5) as i64;
            match f7 {
                0b0010001 | 0b0110001 | 0b1010001 | 0b1110001 if isa.zkne => {
                    return with_imm(Op::Aes32esi, w, bs);
                }
                0b0010011 | 0b0110011 | 0b1010011 | 0b1110011 if isa.zkne => {
                    return with_imm(Op::Aes32esmi, w, bs);
                }
                0b0010101 | 0b0110101 | 0b1010101 | 0b1110101 if isa.zknd => {
                    return with_imm(Op::Aes32dsi, w, bs);
                }
                0b0010111 | 0b0110111 | 0b1010111 | 0b1110111 if isa.zknd => {
                    return with_imm(Op::Aes32dsmi, w, bs);
                }
                _ => {}
            }
        }
        // AES-64 round / key-schedule (Zkne / Zknd), RV64-only.
        if rv64 {
            match f7 {
                0b0011001 if isa.zkne => return base(Op::Aes64es, w),
                0b0011011 if isa.zkne => return base(Op::Aes64esm, w),
                0b0011101 if isa.zknd => return base(Op::Aes64ds, w),
                0b0011111 if isa.zknd => return base(Op::Aes64dsm, w),
                0b0111111 if isa.zkne || isa.zknd => return base(Op::Aes64ks2, w),
                _ => {}
            }
        }
        // SM4 (Zksed): funct7 low 5 bits select ed/ks, top 2 bits carry `bs`.
        if isa.zksed {
            let bs = (f7 >> 5) as i64;
            match f7 & 0b0011111 {
                0b11000 => return with_imm(Op::Sm4ed, w, bs),
                0b11010 => return with_imm(Op::Sm4ks, w, bs),
                _ => {}
            }
        }
    }
    // Zihintntl: ADD x0, x0, x2..x5.
    if isa.zihintntl && f7 == 0 && f3 == 0 && rd(w) == 0 && rs1(w) == 0 {
        match rs2(w) {
            2 => return base(Op::NtlP1, w),
            3 => return base(Op::NtlPall, w),
            4 => return base(Op::NtlS1, w),
            5 => return base(Op::NtlAll, w),
            _ => {}
        }
    }
    // Hazard3 Xh3power hints: SLT x0, x0, x0/x1.
    if isa.xhazard3 && f7 == 0 && f3 == 2 && rd(w) == 0 && rs1(w) == 0 {
        match rs2(w) {
            0 => return base(Op::H3Block, w),
            1 => return base(Op::H3Unblock, w),
            _ => {}
        }
    }
    // Base RV32I/RV64I.
    let op = match (f7, f3) {
        (0b0000000, 0) => Op::Add,
        (0b0100000, 0) => Op::Sub,
        (0b0000000, 1) => Op::Sll,
        (0b0000000, 2) => Op::Slt,
        (0b0000000, 3) => Op::Sltu,
        (0b0000000, 4) => Op::Xor,
        (0b0000000, 5) => Op::Srl,
        (0b0100000, 5) => Op::Sra,
        (0b0000000, 6) => Op::Or,
        (0b0000000, 7) => Op::And,
        _ => return Insn::illegal(w, 4),
    };
    base(op, w)
}

// OP-32 (RV64 R-type word ops): base, M, Zba/Zbb overlays.
fn decode_op32(w: u32, isa: &Isa) -> Insn {
    let f3 = funct3(w);
    let f7 = funct7(w);
    if isa.m && f7 == 0b0000001 {
        let op = match f3 {
            0 => Op::Mulw,
            4 => Op::Divw,
            5 => Op::Divuw,
            6 => Op::Remw,
            7 => Op::Remuw,
            _ => return Insn::illegal(w, 4),
        };
        return base(op, w);
    }
    if isa.zba {
        match (f7, f3) {
            (0b0000100, 0) => return base(Op::AddUw, w),
            (0b0010000, 2) => return base(Op::Sh1addUw, w),
            (0b0010000, 4) => return base(Op::Sh2addUw, w),
            (0b0010000, 6) => return base(Op::Sh3addUw, w),
            _ => {}
        }
    }
    if isa.zbb {
        // ZEXT.H (RV64): funct7=0b0000100, funct3=4, rs2=0.
        if f7 == 0b0000100 && f3 == 4 && rs2(w) == 0 {
            return base(Op::ZextH, w);
        }
        if f7 == 0b0110000 {
            match f3 {
                1 => return base(Op::Rolw, w),
                5 => return base(Op::Rorw, w),
                _ => {}
            }
        }
    }
    // Zbkb packw (RV64): funct7=0b0000100, funct3=4, rs2 != 0.
    if isa.zbkb && f7 == 0b0000100 && f3 == 4 && rs2(w) != 0 {
        return base(Op::Packw, w);
    }
    let op = match (f7, f3) {
        (0b0000000, 0) => Op::Addw,
        (0b0100000, 0) => Op::Subw,
        (0b0000000, 1) => Op::Sllw,
        (0b0000000, 2) if isa.xida_sltw => Op::Sltw,
        (0b0000000, 5) => Op::Srlw,
        (0b0100000, 5) => Op::Sraw,
        _ => return Insn::illegal(w, 4),
    };
    base(op, w)
}

fn decode_fence(w: u32, isa: &Isa) -> Insn {
    match funct3(w) {
        0 if isa.zihintpause
            && rd(w) == 0
            && rs1(w) == 0
            && ((w >> 28) & 0xf) == 0
            && ((w >> 24) & 0xf) == 1
            && ((w >> 20) & 0xf) == 0 =>
        {
            base(Op::Pause, w)
        }
        0 => base(Op::Fence, w),
        1 if isa.zifencei => base(Op::FenceI, w),
        2 if rd(w) == 0 && funct7(w) == 0 => match rs2(w) {
            0 if isa.zicbom => base(Op::CboInval, w),
            1 if isa.zicbom => base(Op::CboClean, w),
            2 if isa.zicbom => base(Op::CboFlush, w),
            4 if isa.zicboz => base(Op::CboZero, w),
            _ => Insn::illegal(w, 4),
        },
        _ => Insn::illegal(w, 4),
    }
}

fn decode_system(w: u32, rv64: bool, isa: &Isa) -> Insn {
    let f3 = funct3(w);
    if f3 == 0 {
        // PRIV: distinguished by funct7/rs2 and requires rd == x0.
        if rd(w) != 0 {
            return Insn::illegal(w, 4);
        }
        return match funct7(w) {
            0x00 if rs1(w) == 0 => match rs2(w) {
                0x00 => base(Op::Ecall, w),
                0x01 => base(Op::Ebreak, w),
                0x0d if isa.zawrs => base(Op::WrsNto, w),
                0x1d if isa.zawrs => base(Op::WrsSto, w),
                _ => Insn::illegal(w, 4),
            },
            0x08 if rs1(w) == 0 && rs2(w) == 0x02 => base(Op::Sret, w),
            0x08 if rs1(w) == 0 && rs2(w) == 0x05 => base(Op::Wfi, w),
            0x09 => base(Op::SfenceVma, w),
            0x0b if isa.svinval => base(Op::SinvalVma, w),
            0x0c if isa.svinval && rs1(w) == 0 && rs2(w) == 0 => base(Op::SfenceWInval, w),
            0x0c if isa.svinval && rs1(w) == 0 && rs2(w) == 1 => base(Op::SfenceInvalIr, w),
            0x11 if isa.h => base(Op::HfenceVvma, w),
            0x13 if isa.h && isa.svinval => base(Op::HinvalVvma, w),
            0x18 if rs1(w) == 0 && rs2(w) == 0x02 => base(Op::Mret, w),
            0x31 if isa.h => base(Op::HfenceGvma, w),
            0x33 if isa.h && isa.svinval => base(Op::HinvalGvma, w),
            _ => Insn::illegal(w, 4),
        };
    }
    if f3 == 4 && isa.h {
        return decode_hypervisor_mem(w, rv64);
    }
    if !isa.zicsr {
        return Insn::illegal(w, 4);
    }
    let op = match f3 {
        1 => Op::Csrrw,
        2 => Op::Csrrs,
        3 => Op::Csrrc,
        5 => Op::Csrrwi,
        6 => Op::Csrrsi,
        7 => Op::Csrrci,
        _ => return Insn::illegal(w, 4),
    };
    base(op, w)
}

/// `mew` of vector loads and stores. Encodings that set it are reserved.
const VECTOR_MEW: u32 = 1 << 28;

fn decode_load_fp(w: u32, isa: &Isa) -> Insn {
    let f3 = funct3(w);
    // Vector unit-stride load (width 8/16/32/64 in funct3).
    if isa.v && matches!(f3, 0 | 5 | 6 | 7) {
        let nf = (w >> 29) & 7;
        let mop = (w >> 26) & 3;
        let lumop = (w >> 20) & 0x1f;
        if w & VECTOR_MEW != 0 {
            return Insn::illegal(w, 4);
        }
        return match mop {
            0b00 => match lumop {
                0b00000 if nf == 0 => base(Op::Vle, w),
                0b00000 => base(Op::Vlseg, w), // unit-stride segment (nf+1 fields)
                0b01000 => base(Op::Vlre, w),  // whole register (nf+1 regs)
                0b01011 if nf == 0 && f3 == 0 => base(Op::Vlm, w),
                0b10000 if nf == 0 => base(Op::Vleff, w), // fault-only-first
                0b10000 => base(Op::Vlseg, w),            // segment fault-only-first
                _ => Insn::illegal(w, 4),
            },
            0b10 if nf == 0 => base(Op::Vlse, w), // strided
            0b10 => base(Op::Vlseg, w),           // strided segment
            0b01 | 0b11 if nf == 0 => base(Op::Vlxei, w), // indexed
            0b01 | 0b11 => base(Op::Vlseg, w),    // indexed segment
            _ => Insn::illegal(w, 4),
        };
    }
    let op = match f3 {
        1 if isa.f && isa.zfh => Op::Flh,
        2 if isa.f => Op::Flw,
        3 if isa.f && isa.d => Op::Fld,
        4 if isa.f && isa.q => Op::Flq,
        _ => return Insn::illegal(w, 4),
    };
    with_imm(op, w, imm_i(w))
}

fn decode_store_fp(w: u32, isa: &Isa) -> Insn {
    let f3 = funct3(w);
    // Vector unit-stride store (width 8/16/32/64 in funct3).
    if isa.v && matches!(f3, 0 | 5 | 6 | 7) {
        let nf = (w >> 29) & 7;
        let mop = (w >> 26) & 3;
        let sumop = (w >> 20) & 0x1f;
        if w & VECTOR_MEW != 0 {
            return Insn::illegal(w, 4);
        }
        return match mop {
            0b00 => match sumop {
                0b00000 if nf == 0 => base(Op::Vse, w),
                0b00000 => base(Op::Vsseg, w), // unit-stride segment
                0b01000 => base(Op::Vsre, w),  // whole register
                0b01011 if nf == 0 && f3 == 0 => base(Op::Vsm, w),
                _ => Insn::illegal(w, 4),
            },
            0b10 if nf == 0 => base(Op::Vsse, w), // strided
            0b10 => base(Op::Vsseg, w),           // strided segment
            0b01 | 0b11 if nf == 0 => base(Op::Vsxei, w), // indexed
            0b01 | 0b11 => base(Op::Vsseg, w),    // indexed segment
            _ => Insn::illegal(w, 4),
        };
    }
    let op = match f3 {
        1 if isa.f && isa.zfh => Op::Fsh,
        2 if isa.f => Op::Fsw,
        3 if isa.f && isa.d => Op::Fsd,
        4 if isa.f && isa.q => Op::Fsq,
        _ => return Insn::illegal(w, 4),
    };
    with_imm(op, w, imm_s(w))
}

fn decode_fma(single: Op, double: Op, half: Op, quad: Op, w: u32, isa: &Isa) -> Insn {
    match funct2(w) {
        0b00 => base(single, w),
        0b01 if isa.d => base(double, w),
        0b10 if isa.zfh => base(half, w),
        0b11 if isa.q => base(quad, w),
        _ => Insn::illegal(w, 4),
    }
}

// OP-FP (0x53): selected by funct7, with funct3 reused as rm or sub-op.
/// Zfa additional FP ops layered over the OP-FP encoding space.
fn decode_zfa(f7: u32, f3: u8, rs2f: u8, isa: &Isa) -> Option<Op> {
    Some(match (f7, f3, rs2f) {
        (0b0010100, 2, _) => Op::FminmS,
        (0b0010100, 3, _) => Op::FmaxmS,
        (0b0010101, 2, _) if isa.d => Op::FminmD,
        (0b0010101, 3, _) if isa.d => Op::FmaxmD,
        (0b0100000, _, 4) => Op::FroundS,
        (0b0100000, _, 5) => Op::FroundnxS,
        (0b0100001, _, 4) if isa.d => Op::FroundD,
        (0b0100001, _, 5) if isa.d => Op::FroundnxD,
        (0b1010000, 4, _) => Op::FleqS,
        (0b1010000, 5, _) => Op::FltqS,
        (0b1010001, 4, _) if isa.d => Op::FleqD,
        (0b1010001, 5, _) if isa.d => Op::FltqD,
        (0b1111000, 0, 1) => Op::FliS,
        (0b1111001, 0, 1) if isa.d => Op::FliD,
        (0b1100001, 1, 8) if isa.d => Op::FcvtmodWD,
        _ => return None,
    })
}

/// Zfh half-precision ops layered over the OP-FP encoding space (`fmt = 10`).
fn decode_zfh(f7: u32, f3: u8, rs2f: u8, rv64: bool, isa: &Isa) -> Option<Op> {
    let zfa = isa.zfa;
    Some(match (f7, f3, rs2f) {
        (0b0000010, _, _) => Op::FaddH,
        (0b0000110, _, _) => Op::FsubH,
        (0b0001010, _, _) => Op::FmulH,
        (0b0001110, _, _) => Op::FdivH,
        (0b0101110, _, 0) => Op::FsqrtH,
        (0b0010010, 0, _) => Op::FsgnjH,
        (0b0010010, 1, _) => Op::FsgnjnH,
        (0b0010010, 2, _) => Op::FsgnjxH,
        (0b0010110, 0, _) => Op::FminH,
        (0b0010110, 1, _) => Op::FmaxH,
        (0b0010110, 2, _) if zfa => Op::FminmH,
        (0b0010110, 3, _) if zfa => Op::FmaxmH,
        (0b0100000, _, 2) => Op::FcvtSH,
        (0b0100010, _, 0) => Op::FcvtHS,
        (0b0100001, _, 2) if isa.d => Op::FcvtDH,
        (0b0100010, _, 1) if isa.d => Op::FcvtHD,
        (0b0100010, _, 3) if isa.q => Op::FcvtHQ,
        (0b0100010, _, 4) if zfa => Op::FroundH,
        (0b0100010, _, 5) if zfa => Op::FroundnxH,
        (0b1100010, _, 0) => Op::FcvtWH,
        (0b1100010, _, 1) => Op::FcvtWuH,
        (0b1100010, _, 2) if rv64 => Op::FcvtLH,
        (0b1100010, _, 3) if rv64 => Op::FcvtLuH,
        (0b1101010, _, 0) => Op::FcvtHW,
        (0b1101010, _, 1) => Op::FcvtHWu,
        (0b1101010, _, 2) if rv64 => Op::FcvtHL,
        (0b1101010, _, 3) if rv64 => Op::FcvtHLu,
        (0b1110010, 0, 0) => Op::FmvXH,
        (0b1110010, 1, 0) => Op::FclassH,
        (0b1111010, 0, 0) => Op::FmvHX,
        (0b1111010, 0, 1) if zfa => Op::FliH,
        (0b1010010, 0, _) => Op::FleH,
        (0b1010010, 1, _) => Op::FltH,
        (0b1010010, 2, _) => Op::FeqH,
        (0b1010010, 4, _) if zfa => Op::FleqH,
        (0b1010010, 5, _) if zfa => Op::FltqH,
        _ => return None,
    })
}

fn decode_op_fp(w: u32, rv64: bool, isa: &Isa) -> Insn {
    let f7 = funct7(w);
    let f3 = funct3(w);
    let rs2f = rs2(w);
    let d = isa.d;
    if isa.zfa {
        if let Some(op) = decode_zfa_rv32_move(f7, f3, rs2f, rv64, isa) {
            return base(op, w);
        }
        if let Some(op) = decode_zfa(f7, f3, rs2f, isa) {
            return base(op, w);
        }
    }
    if isa.zfh {
        if let Some(op) = decode_zfh(f7, f3, rs2f, rv64, isa) {
            return base(op, w);
        }
    }
    let op = match f7 {
        0b0000000 => Op::FaddS,
        0b0000001 if d => Op::FaddD,
        0b0000011 if isa.q => Op::FaddQ,
        0b0000100 => Op::FsubS,
        0b0000101 if d => Op::FsubD,
        0b0000111 if isa.q => Op::FsubQ,
        0b0001000 => Op::FmulS,
        0b0001001 if d => Op::FmulD,
        0b0001011 if isa.q => Op::FmulQ,
        0b0001100 => Op::FdivS,
        0b0001101 if d => Op::FdivD,
        0b0001111 if isa.q => Op::FdivQ,
        0b0101100 if rs2f == 0 => Op::FsqrtS,
        0b0101101 if d && rs2f == 0 => Op::FsqrtD,
        0b0101111 if isa.q && rs2f == 0 => Op::FsqrtQ,
        0b0010000 => match f3 {
            0 => Op::FsgnjS,
            1 => Op::FsgnjnS,
            2 => Op::FsgnjxS,
            _ => return Insn::illegal(w, 4),
        },
        0b0010001 if d => match f3 {
            0 => Op::FsgnjD,
            1 => Op::FsgnjnD,
            2 => Op::FsgnjxD,
            _ => return Insn::illegal(w, 4),
        },
        0b0010011 if isa.q => match f3 {
            0 => Op::FsgnjQ,
            1 => Op::FsgnjnQ,
            2 => Op::FsgnjxQ,
            _ => return Insn::illegal(w, 4),
        },
        0b0010100 => match f3 {
            0 => Op::FminS,
            1 => Op::FmaxS,
            _ => return Insn::illegal(w, 4),
        },
        0b0010101 if d => match f3 {
            0 => Op::FminD,
            1 => Op::FmaxD,
            _ => return Insn::illegal(w, 4),
        },
        0b0010111 if isa.q => match f3 {
            0 => Op::FminQ,
            1 => Op::FmaxQ,
            _ => return Insn::illegal(w, 4),
        },
        0b0100000 if d && rs2f == 1 => Op::FcvtSD,
        0b0100000 if isa.q && rs2f == 3 => Op::FcvtSQ,
        0b0100001 if d && rs2f == 0 => Op::FcvtDS,
        0b0100001 if d && isa.q && rs2f == 3 => Op::FcvtDQ,
        0b0100011 if isa.q => match rs2f {
            0 => Op::FcvtQS,
            1 if d => Op::FcvtQD,
            2 if isa.zfh => Op::FcvtQH,
            _ => return Insn::illegal(w, 4),
        },
        0b1100000 => match rs2f {
            0 => Op::FcvtWS,
            1 => Op::FcvtWuS,
            2 if rv64 => Op::FcvtLS,
            3 if rv64 => Op::FcvtLuS,
            _ => return Insn::illegal(w, 4),
        },
        0b1100001 if d => match rs2f {
            0 => Op::FcvtWD,
            1 => Op::FcvtWuD,
            2 if rv64 => Op::FcvtLD,
            3 if rv64 => Op::FcvtLuD,
            _ => return Insn::illegal(w, 4),
        },
        0b1100011 if isa.q => match rs2f {
            0 => Op::FcvtWQ,
            1 => Op::FcvtWuQ,
            2 if rv64 => Op::FcvtLQ,
            3 if rv64 => Op::FcvtLuQ,
            _ => return Insn::illegal(w, 4),
        },
        0b1101000 => match rs2f {
            0 => Op::FcvtSW,
            1 => Op::FcvtSWu,
            2 if rv64 => Op::FcvtSL,
            3 if rv64 => Op::FcvtSLu,
            _ => return Insn::illegal(w, 4),
        },
        0b1101001 if d => match rs2f {
            0 => Op::FcvtDW,
            1 => Op::FcvtDWu,
            2 if rv64 => Op::FcvtDL,
            3 if rv64 => Op::FcvtDLu,
            _ => return Insn::illegal(w, 4),
        },
        0b1101011 if isa.q => match rs2f {
            0 => Op::FcvtQW,
            1 => Op::FcvtQWu,
            2 if rv64 => Op::FcvtQL,
            3 if rv64 => Op::FcvtQLu,
            _ => return Insn::illegal(w, 4),
        },
        0b1110000 if rs2f == 0 => match f3 {
            0 => Op::FmvXW,
            1 => Op::FclassS,
            _ => return Insn::illegal(w, 4),
        },
        0b1110001 if d && rs2f == 0 => match f3 {
            0 if rv64 => Op::FmvXD,
            1 => Op::FclassD,
            _ => return Insn::illegal(w, 4),
        },
        0b1110011 if isa.q && rs2f == 0 => match f3 {
            1 => Op::FclassQ,
            _ => return Insn::illegal(w, 4),
        },
        0b1010000 => match f3 {
            0 => Op::FleS,
            1 => Op::FltS,
            2 => Op::FeqS,
            _ => return Insn::illegal(w, 4),
        },
        0b1010001 if d => match f3 {
            0 => Op::FleD,
            1 => Op::FltD,
            2 => Op::FeqD,
            _ => return Insn::illegal(w, 4),
        },
        0b1010011 if isa.q => match f3 {
            0 => Op::FleQ,
            1 => Op::FltQ,
            2 => Op::FeqQ,
            _ => return Insn::illegal(w, 4),
        },
        0b1111000 if rs2f == 0 && f3 == 0 => Op::FmvWX,
        0b1111001 if d && rv64 && rs2f == 0 && f3 == 0 => Op::FmvDX,
        _ => return Insn::illegal(w, 4),
    };
    base(op, w)
}

/// Fetch and decode the instruction at `pc`, selecting 16- or 32-bit width.
pub fn decode_at(mem: &dyn Memory, pc: u64, xlen: Xlen, isa: &Isa) -> Result<Insn, DecodeError> {
    decode_with_parcel_fetch(pc, xlen, isa, |addr| {
        mem.fetch_u16(addr).map_err(DecodeError::Fetch)
    })
}

/// Decode using a caller-supplied fetch so each parcel can fault at its own address.
pub fn decode_with_parcel_fetch<E>(
    pc: u64,
    xlen: Xlen,
    isa: &Isa,
    mut fetch: impl FnMut(u64) -> Result<u16, E>,
) -> Result<Insn, E> {
    let lo = fetch(pc)?;
    if lo & 0b11 != 0b11 {
        // 16-bit compressed parcel.
        return Ok(decode_compressed(lo, xlen, isa));
    }
    let hi = fetch(pc.wrapping_add(2) & xlen.mask())?;
    let w = (lo as u32) | ((hi as u32) << 16);
    Ok(decode(w, xlen, isa))
}

/// Decode a 16-bit compressed parcel. When `C` is disabled (or the parcel is
/// the reserved all-zero word) the result is an illegal instruction.
pub fn decode_compressed(half: u16, xlen: Xlen, isa: &Isa) -> Insn {
    if !isa.c || half == 0 {
        return Insn::illegal(half as u32, 2);
    }
    decode_rvc(half, xlen, isa)
}

/// Decode a non-zero 16-bit compressed parcel into the equivalent base
/// operation. Implemented in full by the C-extension phase.
fn decode_rvc(half: u16, xlen: Xlen, isa: &Isa) -> Insn {
    crate::compressed::decode_rvc(half, xlen, isa)
}

#[cfg(test)]
mod tests;
