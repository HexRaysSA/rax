//! Instruction words of the native execution tests.

use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

const fn i_type(opcode: u32, funct3: u32, rd: u32, rs1: u32, imm: i32) -> u32 {
    (imm as u32 & 0xfff) << 20 | rs1 << 15 | funct3 << 12 | rd << 7 | opcode
}

const fn r_type(opcode: u32, funct3: u32, funct7: u32, rd: u32, rs1: u32, rs2: u32) -> u32 {
    funct7 << 25 | rs2 << 20 | rs1 << 15 | funct3 << 12 | rd << 7 | opcode
}

pub const fn addi(rd: u32, rs1: u32, imm: i32) -> u32 {
    i_type(0x13, 0, rd, rs1, imm)
}

pub const fn andi(rd: u32, rs1: u32, imm: i32) -> u32 {
    i_type(0x13, 7, rd, rs1, imm)
}

pub const fn add(rd: u32, rs1: u32, rs2: u32) -> u32 {
    r_type(0x33, 0, 0, rd, rs1, rs2)
}

pub const fn sub(rd: u32, rs1: u32, rs2: u32) -> u32 {
    r_type(0x33, 0, 0b010_0000, rd, rs1, rs2)
}

pub const fn srli(rd: u32, rs1: u32, amount: i32) -> u32 {
    i_type(0x13, 5, rd, rs1, amount)
}

pub const fn lbu(rd: u32, rs1: u32, imm: i32) -> u32 {
    i_type(0x03, 4, rd, rs1, imm)
}

pub const fn lw(rd: u32, rs1: u32, imm: i32) -> u32 {
    i_type(0x03, 2, rd, rs1, imm)
}

pub const fn ld(rd: u32, rs1: u32, imm: i32) -> u32 {
    i_type(0x03, 3, rd, rs1, imm)
}

/// A store to the address in `rs1`.
const fn store(funct3: u32, rs2: u32, rs1: u32) -> u32 {
    rs2 << 20 | rs1 << 15 | funct3 << 12 | 0x23
}

pub const fn sb(rs2: u32, rs1: u32) -> u32 {
    store(0, rs2, rs1)
}

pub const fn sw(rs2: u32, rs1: u32) -> u32 {
    store(2, rs2, rs1)
}

pub const fn sd(rs2: u32, rs1: u32) -> u32 {
    store(3, rs2, rs1)
}

pub const fn csrr(rd: u32, csr: u32) -> u32 {
    csr << 20 | 2 << 12 | rd << 7 | 0x73
}

pub const fn csrrw(rd: u32, csr: u32, rs1: u32) -> u32 {
    csr << 20 | rs1 << 15 | 1 << 12 | rd << 7 | 0x73
}

pub const fn csrw(csr: u32, rs1: u32) -> u32 {
    csrrw(0, csr, rs1)
}

/// SFENCE.VMA for the address in `rs1` and the address space in `rs2`.
pub const fn sfence_vma(rs1: u32, rs2: u32) -> u32 {
    r_type(0x73, 0, 0b000_1001, 0, rs1, rs2)
}

const fn branch(funct3: u32, rs1: u32, rs2: u32, offset: i32) -> u32 {
    let imm = offset as u32;
    (imm >> 12 & 1) << 31
        | (imm >> 5 & 0x3f) << 25
        | rs2 << 20
        | rs1 << 15
        | funct3 << 12
        | (imm >> 1 & 0xf) << 8
        | (imm >> 11 & 1) << 7
        | 0x63
}

pub const fn bne(rs1: u32, rs2: u32, offset: i32) -> u32 {
    branch(1, rs1, rs2, offset)
}

pub const fn blt(rs1: u32, rs2: u32, offset: i32) -> u32 {
    branch(4, rs1, rs2, offset)
}

pub const fn bge(rs1: u32, rs2: u32, offset: i32) -> u32 {
    branch(5, rs1, rs2, offset)
}

pub const fn jal(rd: u32, offset: i32) -> u32 {
    let imm = offset as u32;
    (imm >> 20 & 1) << 31
        | (imm >> 1 & 0x3ff) << 21
        | (imm >> 11 & 1) << 20
        | (imm >> 12 & 0xff) << 12
        | rd << 7
        | 0x6f
}

pub const fn jump(offset: i32) -> u32 {
    jal(0, offset)
}

pub const fn jalr(rd: u32, rs1: u32) -> u32 {
    i_type(0x67, 0, rd, rs1, 0)
}

pub const fn lr_w(rd: u32, rs1: u32) -> u32 {
    r_type(0x2f, 2, 0b000_1000, rd, rs1, 0)
}

pub const fn sc_w(rd: u32, rs1: u32, rs2: u32) -> u32 {
    r_type(0x2f, 2, 0b000_1100, rd, rs1, rs2)
}

pub const fn amoadd_w(rd: u32, rs1: u32, rs2: u32) -> u32 {
    r_type(0x2f, 2, 0, rd, rs1, rs2)
}

pub const fn amoswap_w(rd: u32, rs1: u32, rs2: u32) -> u32 {
    r_type(0x2f, 2, 0b000_0100, rd, rs1, rs2)
}

pub const FENCE: u32 = 0x0ff0_000f;
pub const ECALL: u32 = 0x0000_0073;
pub const EBREAK: u32 = 0x0010_0073;
pub const WFI: u32 = 0x1050_0073;
pub const MRET: u32 = 0x3020_0073;
pub const SRET: u32 = 0x1020_0073;
pub const SFENCE_VMA: u32 = sfence_vma(0, 0);

pub fn write_words(memory: &GuestMemoryMmap, address: u64, words: &[u32]) {
    for (index, word) in words.iter().enumerate() {
        let address = GuestAddress(address + 4 * index as u64);
        memory.write_slice(&word.to_le_bytes(), address).unwrap();
    }
}
