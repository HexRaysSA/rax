//! Encoders of the instructions that test programs are written with.

fn i_type(opcode: u32, funct3: u32, rd: u32, rs1: u32, imm: i32) -> u32 {
    assert!((-2048..2048).contains(&imm), "{imm}");
    ((imm as u32) << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode
}

fn r_type(opcode: u32, funct3: u32, funct7: u32, rd: u32, rs1: u32, rs2: u32) -> u32 {
    (funct7 << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode
}

fn branch(funct3: u32, rs1: u32, rs2: u32, offset: i32) -> u32 {
    assert!(
        (-4096..4096).contains(&offset) && offset % 2 == 0,
        "{offset}"
    );
    let imm = offset as u32;
    ((imm >> 12 & 1) << 31)
        | ((imm >> 5 & 0x3f) << 25)
        | (rs2 << 20)
        | (rs1 << 15)
        | (funct3 << 12)
        | ((imm >> 1 & 0xf) << 8)
        | ((imm >> 11 & 1) << 7)
        | 0x63
}

pub fn addi(rd: u32, rs1: u32, imm: i32) -> u32 {
    i_type(0x13, 0, rd, rs1, imm)
}

pub fn andi(rd: u32, rs1: u32, imm: i32) -> u32 {
    i_type(0x13, 7, rd, rs1, imm)
}

pub fn sltiu(rd: u32, rs1: u32, imm: i32) -> u32 {
    i_type(0x13, 3, rd, rs1, imm)
}

pub fn slli(rd: u32, rs1: u32, amount: i32) -> u32 {
    i_type(0x13, 1, rd, rs1, amount)
}

pub fn lui(rd: u32, value: u32) -> u32 {
    assert_eq!(value & 0xfff, 0);
    value | (rd << 7) | 0x37
}

pub fn auipc(rd: u32, offset: u32) -> u32 {
    assert_eq!(offset & 0xfff, 0);
    offset | (rd << 7) | 0x17
}

pub fn add(rd: u32, rs1: u32, rs2: u32) -> u32 {
    r_type(0x33, 0, 0, rd, rs1, rs2)
}

pub fn mul(rd: u32, rs1: u32, rs2: u32) -> u32 {
    r_type(0x33, 0, 1, rd, rs1, rs2)
}

pub fn lbu(rd: u32, rs1: u32, imm: i32) -> u32 {
    i_type(0x03, 4, rd, rs1, imm)
}

pub fn lhu(rd: u32, rs1: u32, imm: i32) -> u32 {
    i_type(0x03, 5, rd, rs1, imm)
}

pub fn lw(rd: u32, rs1: u32, imm: i32) -> u32 {
    i_type(0x03, 2, rd, rs1, imm)
}

pub fn ld(rd: u32, rs1: u32, imm: i32) -> u32 {
    i_type(0x03, 3, rd, rs1, imm)
}

pub fn fld(rd: u32, rs1: u32, imm: i32) -> u32 {
    i_type(0x07, 3, rd, rs1, imm)
}

fn s_type(opcode: u32, funct3: u32, rs2: u32, rs1: u32, imm: i32) -> u32 {
    assert!((-2048..2048).contains(&imm), "{imm}");
    let imm = imm as u32;
    ((imm >> 5 & 0x7f) << 25)
        | (rs2 << 20)
        | (rs1 << 15)
        | (funct3 << 12)
        | ((imm & 0x1f) << 7)
        | opcode
}

fn store(funct3: u32, rs2: u32, rs1: u32, imm: i32) -> u32 {
    s_type(0x23, funct3, rs2, rs1, imm)
}

pub fn fsd(rs2: u32, rs1: u32, imm: i32) -> u32 {
    s_type(0x27, 3, rs2, rs1, imm)
}

pub fn sb(rs2: u32, rs1: u32, imm: i32) -> u32 {
    store(0, rs2, rs1, imm)
}

pub fn sw(rs2: u32, rs1: u32, imm: i32) -> u32 {
    store(2, rs2, rs1, imm)
}

pub fn sd(rs2: u32, rs1: u32, imm: i32) -> u32 {
    store(3, rs2, rs1, imm)
}

pub fn beq(rs1: u32, rs2: u32, offset: i32) -> u32 {
    branch(0, rs1, rs2, offset)
}

pub fn bne(rs1: u32, rs2: u32, offset: i32) -> u32 {
    branch(1, rs1, rs2, offset)
}

pub fn blt(rs1: u32, rs2: u32, offset: i32) -> u32 {
    branch(4, rs1, rs2, offset)
}

pub fn jal(rd: u32, offset: i32) -> u32 {
    assert!(
        (-(1 << 20)..1 << 20).contains(&offset) && offset % 2 == 0,
        "{offset}"
    );
    let imm = offset as u32;
    ((imm >> 20 & 1) << 31)
        | ((imm >> 1 & 0x3ff) << 21)
        | ((imm >> 11 & 1) << 20)
        | ((imm >> 12 & 0xff) << 12)
        | (rd << 7)
        | 0x6f
}

pub fn jalr(rd: u32, rs1: u32, imm: i32) -> u32 {
    i_type(0x67, 0, rd, rs1, imm)
}

pub fn csrrw(rd: u32, csr: u32, rs1: u32) -> u32 {
    (csr << 20) | (rs1 << 15) | (1 << 12) | (rd << 7) | 0x73
}

pub fn csrrs(rd: u32, csr: u32, rs1: u32) -> u32 {
    (csr << 20) | (rs1 << 15) | (2 << 12) | (rd << 7) | 0x73
}

pub fn csrr(rd: u32, csr: u32) -> u32 {
    csrrs(rd, csr, 0)
}

pub fn lr_w(rd: u32, rs1: u32) -> u32 {
    r_type(0x2f, 2, 0b0001000, rd, rs1, 0)
}

pub fn sc_w(rd: u32, rs1: u32, rs2: u32) -> u32 {
    r_type(0x2f, 2, 0b0001100, rd, rs1, rs2)
}

pub fn vsetvli(rd: u32, rs1: u32, vtype: u32) -> u32 {
    assert!(vtype < 1 << 11, "{vtype:#x}");
    (vtype << 20) | (rs1 << 15) | (7 << 12) | (rd << 7) | 0x57
}

/// `vadd.vi vd, vs2, imm`, unmasked.
pub fn vadd_vi(vd: u32, vs2: u32, imm: u32) -> u32 {
    assert!(imm < 16, "{imm}");
    (1 << 25) | (vs2 << 20) | (imm << 15) | (3 << 12) | (vd << 7) | 0x57
}

pub fn sfence_vma(rs1: u32, rs2: u32) -> u32 {
    r_type(0x73, 0, 0b0001001, 0, rs1, rs2)
}

pub const ECALL: u32 = 0x0000_0073;
pub const MRET: u32 = 0x3020_0073;
pub const SRET: u32 = 0x1020_0073;
pub const WFI: u32 = 0x1050_0073;
pub const FENCE_I: u32 = 0x0000_100f;
pub const NOP: u32 = 0x0000_0013;

/// Little-endian bytes of a program.
pub fn assemble(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}
