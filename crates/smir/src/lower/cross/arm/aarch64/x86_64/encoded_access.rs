//! Loads and stores that keep their A64 encoding, see [`ArmHostAccess`].
//!
//! The runtime completes an access that misses the fast TLB, including its
//! writeback. Other code follows from the encoding: structures of two to four
//! elements are taken apart and put together with byte shuffles. A host without
//! those leaves such accesses to the runtime.

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::ir::flags::FlagUpdate;
use crate::ir::ops::ArmHostAccess;
use crate::ir::types::{ArchReg, ArmReg, DispSize, OpWidth, VReg, VecElementType};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;

use super::access::Stored;
use super::asm::{
    Mem, POR, PSHUFB, PUNPCKHDQ, PUNPCKHQDQ, PUNPCKLDQ, PUNPCKLQDQ, Sse, X0, X1, X2, X3, X4, X5,
};
use super::integer::AddSub;
use super::runtime_call::CalloutAccess;
use super::tlb::{GuestRange, TlbTable};
use super::{ADDR, Aarch64X86_64Lowerer, B0, HI, RHS};

/// Up to four vector registers of one access.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Registers {
    numbers: [u8; 4],
    count: u8,
}

impl Registers {
    /// `count` registers from `first` on. V0 follows V31.
    fn consecutive(first: u32, count: u32) -> Self {
        Self {
            numbers: [0, 1, 2, 3].map(|offset| (first + offset & 31) as u8),
            count: count as u8,
        }
    }

    fn iter(self) -> impl Iterator<Item = VReg> {
        self.numbers
            .into_iter()
            .take(usize::from(self.count))
            .map(|number| VReg::Arch(ArchReg::Arm(ArmReg::V(number))))
    }

    fn get(self, index: usize) -> VReg {
        VReg::Arch(ArchReg::Arm(ArmReg::V(self.numbers[index])))
    }
}

/// How an access maps memory to registers. Sizes are in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Transfer {
    General {
        /// `None` is `XZR`.
        register: Option<VReg>,
        size: u8,
        /// The width that a load sign-extends to.
        extends_to: Option<OpWidth>,
    },
    /// `size` bytes of each register. `None` is `XZR`.
    GeneralPair {
        registers: [Option<VReg>; 2],
        size: u8,
    },
    /// `LDXP` or `STXP` with `size` bytes of each register. A store writes its
    /// `status`. `None` is `XZR`.
    ExclusivePair {
        registers: [Option<VReg>; 2],
        status: Option<VReg>,
        size: u8,
    },
    /// The low `size` bytes of each register, one register after the other.
    Vectors { registers: Registers, size: u8 },
    /// Structures with one element for each register, which are full or halves.
    Structures {
        registers: Registers,
        element: u8,
        full: bool,
    },
    /// One structure, for one lane of each register.
    Lane {
        registers: Registers,
        element: u8,
        lane: u8,
    },
    /// One structure, for all lanes of each register.
    Replicate {
        registers: Registers,
        element: u8,
        full: bool,
    },
    /// `DC ZVA`.
    ZeroBlock,
}

impl Transfer {
    /// The vector registers, one bit for each, or `None` for another transfer.
    pub(super) fn vectors(self) -> Option<u32> {
        match self {
            Self::General { .. }
            | Self::GeneralPair { .. }
            | Self::ExclusivePair { .. }
            | Self::ZeroBlock => None,
            Self::Vectors { registers, .. }
            | Self::Structures { registers, .. }
            | Self::Lane { registers, .. }
            | Self::Replicate { registers, .. } => {
                let numbers = registers.numbers.iter().take(usize::from(registers.count));
                Some(numbers.fold(0, |mask, number| mask | 1 << number))
            }
        }
    }
}

/// What `host` transfers, or `None` for an atomic operation or an exclusive
/// access to one register, which have SMIR operations.
pub(super) fn decode(host: u32) -> Option<Transfer> {
    let field = |low: u32, bits: u32| host >> low & ((1 << bits) - 1);
    let full = field(30, 1) != 0;
    let first = field(0, 5);
    if host == 0xd50b_7420 {
        return Some(Transfer::ZeroBlock);
    }
    // LD1 to LD4 and ST1 to ST4, multiple structures.
    if host & 0xbfbf_03e0 == 0x0c00_0000 {
        let (count, interleaved) = match field(12, 4) {
            0b0000 => (4, true),
            0b0010 => (4, false),
            0b0100 => (3, true),
            0b0110 => (3, false),
            0b0111 => (1, false),
            0b1000 => (2, true),
            0b1010 => (2, false),
            _ => return None,
        };
        let registers = Registers::consecutive(first, count);
        return Some(if interleaved {
            Transfer::Structures {
                registers,
                element: 1 << field(10, 2),
                full,
            }
        } else {
            Transfer::Vectors {
                registers,
                size: if full { 16 } else { 8 },
            }
        });
    }
    // Single structures.
    if host & 0xbf9f_03e0 == 0x0d00_0000 {
        let opcode = field(13, 3);
        let size = field(10, 2) as u8;
        let selected = field(12, 1) as u8;
        let registers = Registers::consecutive(first, ((opcode & 1) << 1 | field(21, 1)) + 1);
        // Q:S:size, of which larger elements use fewer bits.
        let index = u8::from(full) << 3 | selected << 2 | size;
        let (element, lane) = match (opcode >> 1, size) {
            (0, _) => (1, index),
            (1, 0 | 2) => (2, index >> 1),
            (2, 0) => (4, index >> 2),
            (2, 1) if selected == 0 => (8, index >> 3),
            (3, _) if selected == 0 => {
                return Some(Transfer::Replicate {
                    registers,
                    element: 1 << size,
                    full,
                });
            }
            _ => return None,
        };
        return Some(Transfer::Lane {
            registers,
            element,
            lane,
        });
    }
    // LDR and STR of B, H, S, D and Q registers.
    if host & 0x3f3f_ffe0 == 0x3d00_0000 {
        let size = match (field(23, 1), field(30, 2)) {
            (0, size) => 1 << size,
            (_, 0) => 16,
            _ => return None,
        };
        let registers = Registers::consecutive(first, 1);
        return Some(Transfer::Vectors { registers, size });
    }
    // LDP and STP of S, D and Q registers.
    if host & 0x3fbf_83e0 == 0x2d00_0000 {
        let registers = Registers {
            numbers: [first as u8, field(10, 5) as u8, 0, 0],
            count: 2,
        };
        let size = 4 << field(30, 2);
        return Some(Transfer::Vectors { registers, size });
    }
    decode_general(host)
}

/// LDR, STR, LDAPUR, STLUR, LDAR, STLR and LDAPR of a general register, LDP, STP,
/// LDXP and STXP of two.
fn decode_general(host: u32) -> Option<Transfer> {
    let register = |low: u32| match host >> low & 31 {
        31 => None,
        number => Some(VReg::Arch(ArchReg::Arm(ArmReg::X(number as u8)))),
    };
    if host & 0x7fbf_83e0 == 0x2900_0000 {
        return Some(Transfer::GeneralPair {
            registers: [0, 10].map(register),
            size: 4 << (host >> 31),
        });
    }
    if host & 0xbfa0_03e0 == 0x8820_0000 {
        let load = host >> 22 & 1 != 0;
        return Some(Transfer::ExclusivePair {
            registers: [0, 10].map(register),
            status: register(16).filter(|_| !load),
            size: 4 << (host >> 30 & 1),
        });
    }
    let size = 1 << (host >> 30);
    let extends_to = if matches!(host & 0x3f3f_ffe0, 0x3900_0000 | 0x1900_0000) {
        match host >> 22 & 3 {
            2 => Some(OpWidth::W64),
            3 => Some(OpWidth::W32),
            _ => None,
        }
    } else if matches!(host & 0x3fff_ffe0, 0x08df_fc00 | 0x089f_fc00 | 0x38bf_c000) {
        None
    } else {
        return None;
    };
    Some(Transfer::General {
        register: register(0),
        size,
        extends_to,
    })
}

fn exclusive_pair_error() -> LowerError {
    LowerError::UnsupportedOp {
        op: "AArch64 LDXP or STXP without its monitor".into(),
    }
}

/// Whether `Aarch64X86_64Lowerer` supports `access`.
pub fn lowers_encoded_access(access: &ArmHostAccess) -> bool {
    access.bytes().is_some() && decode(access.host).is_some()
}

/// A byte shuffle that takes byte `source(i)` for each byte `i`, or zero.
fn shuffle(source: impl Fn(usize) -> Option<usize>) -> u128 {
    let bytes = std::array::from_fn(|byte| source(byte).map_or(0x80, |byte| byte as u8));
    u128::from_le_bytes(bytes)
}

/// The position in a vector of `16 / element` elements of byte `byte` after the
/// elements for each of `count` registers have been moved together.
fn grouped_position(count: usize, element: usize, byte: usize) -> usize {
    let index = byte / element;
    let group = 16 / count;
    index % count * group + index / count * element + byte % element
}

/// Moves the elements for each of `count` registers together.
fn group_mask(count: usize, element: usize) -> u128 {
    shuffle(|target| (0..16).find(|&byte| grouped_position(count, element, byte) == target))
}

/// Undoes [`group_mask`].
fn spread_mask(count: usize, element: usize) -> u128 {
    shuffle(|byte| Some(grouped_position(count, element, byte)))
}

/// Which byte of three interleaved registers is at `offset` in memory: the
/// number of the register and the byte in it.
fn byte_of_three(element: usize, offset: usize) -> (usize, usize) {
    let index = offset / element;
    (index % 3, index / 3 * element + offset % element)
}

impl Aarch64X86_64Lowerer {
    /// Whether an access to a page in the fast TLB calls nothing.
    pub(super) fn accesses_inline(&self, access: &ArmHostAccess) -> bool {
        self.fast_tlb_enabled && decode(access.host).is_some()
    }

    pub(super) fn lower_encoded_access(
        &mut self,
        guest_pc: u64,
        access: &ArmHostAccess,
    ) -> Result<(), LowerError> {
        let decoded = access.bytes().zip(decode(access.host));
        let Some((bytes, transfer)) = decoded else {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch64 access {:#010x}", access.host),
            });
        };
        let store = access.stores();
        if let Transfer::ExclusivePair {
            registers,
            status,
            size,
        } = transfer
        {
            let address = &access.address;
            return self.lower_exclusive_pair(guest_pc, registers, status, address, size, store);
        }
        let mut flags = 0;
        if store {
            flags |= Aarch64GuestRegs::ACCESS_WRITES;
        }
        if access.unprivileged {
            flags |= Aarch64GuestRegs::ACCESS_UNPRIVILEGED;
        }
        let callout = CalloutAccess {
            bytes,
            access: flags,
        };
        let position = self.position(guest_pc);
        let size = i64::from(bytes);
        let is_inline = self.accesses_inline(access);
        let is_aligned = access.needs_alignment();
        let writeback = access.writeback.clone();
        let inline = move |s: &mut Self, mem: Mem| {
            if store {
                s.emit_encoded_store(transfer, mem, is_aligned)?;
            } else {
                s.emit_encoded_load(transfer, mem)?;
            }
            let Some(writeback) = &writeback else {
                return Ok(());
            };
            let register = writeback.register;
            let amount = &writeback.amount;
            let (width, flags) = (OpWidth::W64, FlagUpdate::None);
            s.lower_add_sub(AddSub::Add, register, register, amount, width, flags)
        };
        if is_inline && access.is_ordinary() {
            let translation = self.begin_access(guest_pc, &access.address, size, store)?;
            inline(self, translation.mem)?;
            self.finish_access(guest_pc, translation, inline, move |s, address| {
                s.emit_access_callout(position, address, callout)
            });
            return Ok(());
        }
        let mut address = self.guest_address(&access.address, guest_pc)?;
        if access.clears_block() {
            self.emit_copy(ADDR, address, OpWidth::W64);
            self.asm()
                .emit_and_ri(ADDR, -i64::from(bytes), OpWidth::W64);
            address = ADDR;
        }
        if !is_inline {
            return self.emit_access_callout(position, address, callout);
        }

        let (mem, misses) = if is_aligned {
            let misses = self.emit_aligned_tlb_lookup(guest_pc, address, size, store, B0)?;
            (Mem::at(B0, 0), misses)
        } else {
            let (mem, miss) = self.emit_range_lookup(GuestRange {
                guest_pc,
                address,
                size,
                table: TlbTable::of(access),
                aligned: access.clears_block(),
            })?;
            (mem, vec![miss])
        };
        inline(self, mem)?;
        self.emit_cold_path(misses, move |s| {
            s.emit_access_callout(position, address, callout)
        });
        Ok(())
    }

    pub(super) fn emit_encoded_load(
        &mut self,
        transfer: Transfer,
        mem: Mem,
    ) -> Result<(), LowerError> {
        match transfer {
            Transfer::General { register: None, .. } | Transfer::ZeroBlock => Ok(()),
            Transfer::ExclusivePair { .. } => Err(exclusive_pair_error()),
            Transfer::General {
                register: Some(register),
                size,
                extends_to,
            } => {
                let signed = extends_to.is_some();
                let work = self.dst_gpr(register, HI);
                self.emit_host_load(work, mem, i64::from(size), signed);
                self.store_reg_to(register, work, extends_to.unwrap_or(OpWidth::W64))
            }
            Transfer::GeneralPair { registers, size } => {
                let mut loaded = Vec::with_capacity(2);
                for (index, scratch) in [HI, RHS].into_iter().enumerate() {
                    let Some(register) = registers[index] else {
                        continue;
                    };
                    let mut work = self.dst_gpr(register, scratch);
                    // The second load still needs the address.
                    if mem.index == Some(work) || mem.base == work {
                        work = scratch;
                    }
                    let mem = mem.offset(index as i32 * i32::from(size));
                    self.emit_host_load(work, mem, i64::from(size), false);
                    loaded.push((register, work));
                }
                for (register, work) in loaded {
                    self.write_gpr(register, work)?;
                }
                Ok(())
            }
            Transfer::Vectors { registers, size } => {
                for (index, register) in registers.iter().enumerate() {
                    let work = self.dst_vector(register, X0);
                    let mem = mem.offset(index as i32 * i32::from(size));
                    self.emit_element_load(work, mem, size);
                    self.write_vector(register, work)?;
                }
                Ok(())
            }
            Transfer::Structures {
                registers,
                element,
                full,
            } => match registers.count {
                3 => self.emit_load_threes(registers, usize::from(element), full, mem),
                _ => self.emit_deinterleave(registers, usize::from(element), full, mem),
            },
            Transfer::Lane {
                registers,
                element,
                lane,
            } => {
                for (index, register) in registers.iter().enumerate() {
                    let mem = mem.offset(index as i32 * i32::from(element));
                    self.emit_host_load(HI, mem, i64::from(element), false);
                    let work = self.dst_vector(register, X0);
                    let old = self.read_vector(register, work)?;
                    self.copy_vector(work, old);
                    self.emit_insert_element(work, HI, u32::from(element), lane);
                    self.write_vector(register, work)?;
                }
                Ok(())
            }
            Transfer::Replicate {
                registers,
                element,
                full,
            } => {
                let elem = match element {
                    1 => VecElementType::I8,
                    2 => VecElementType::I16,
                    4 => VecElementType::I32,
                    _ => VecElementType::I64,
                };
                for (index, register) in registers.iter().enumerate() {
                    let mem = mem.offset(index as i32 * i32::from(element));
                    self.emit_element_load(X0, mem, element);
                    self.emit_splat_lane(X1, X0, elem, 0);
                    self.write_vector_bytes(register, X1, if full { 16 } else { 8 })?;
                }
                Ok(())
            }
        }
    }

    /// Store to `mem`. An `ordered` store comes before every later load.
    pub(super) fn emit_encoded_store(
        &mut self,
        transfer: Transfer,
        mem: Mem,
        ordered: bool,
    ) -> Result<(), LowerError> {
        match transfer {
            Transfer::ExclusivePair { .. } => return Err(exclusive_pair_error()),
            Transfer::General { register, size, .. } => {
                let value = register.unwrap_or(VReg::Imm(0));
                if ordered {
                    let width = match size {
                        1 => OpWidth::W8,
                        2 => OpWidth::W16,
                        4 => OpWidth::W32,
                        _ => OpWidth::W64,
                    };
                    self.load_vreg_to(value, HI, OpWidth::W64)?;
                    self.asm()
                        .emit_xchg_mr_disp(mem.base, mem.disp, DispSize::Auto, HI, width);
                } else {
                    let value = self.read_gpr(value, HI)?;
                    self.emit_host_store(mem, Stored::General(value), i64::from(size));
                }
            }
            Transfer::GeneralPair { registers, size } => {
                for (index, register) in registers.into_iter().enumerate() {
                    let mem = mem.offset(index as i32 * i32::from(size));
                    let value = self.read_gpr(register.unwrap_or(VReg::Imm(0)), HI)?;
                    self.emit_host_store(mem, Stored::General(value), i64::from(size));
                }
            }
            Transfer::Vectors { registers, size } => {
                for (index, register) in registers.iter().enumerate() {
                    let mem = mem.offset(index as i32 * i32::from(size));
                    let source = self.read_vector(register, X0)?;
                    if size >= 4 {
                        self.emit_host_vector_store(mem, source, i64::from(size));
                    } else {
                        self.vector_to_gpr32(HI, source);
                        self.emit_host_store(mem, Stored::General(HI), i64::from(size));
                    }
                }
            }
            Transfer::Structures {
                registers,
                element,
                full,
            } => match registers.count {
                3 => self.emit_store_threes(registers, usize::from(element), full, mem)?,
                _ => self.emit_interleave(registers, usize::from(element), full, mem)?,
            },
            Transfer::Lane {
                registers,
                element,
                lane,
            } => {
                for (index, register) in registers.iter().enumerate() {
                    let mem = mem.offset(index as i32 * i32::from(element));
                    let source = self.read_vector(register, X0)?;
                    self.emit_extract_element(HI, source, u32::from(element), lane);
                    self.emit_host_store(mem, Stored::General(HI), i64::from(element));
                }
            }
            Transfer::Replicate { .. } => {
                return Err(LowerError::UnsupportedOp {
                    op: "AArch64 store of all lanes".into(),
                });
            }
            Transfer::ZeroBlock => {
                self.zero_vector(X0);
                for offset in [0, 16, 32, 48] {
                    self.emit_host_vector_store(mem.offset(offset), X0, 16);
                }
            }
        }
        Ok(())
    }

    /// Load `size` bytes and clear the rest of `dst`. Uses `HI`.
    fn emit_element_load(&mut self, dst: PhysReg, mem: Mem, size: u8) {
        if size >= 4 {
            self.emit_host_vector_load(dst, mem, i64::from(size));
        } else {
            self.emit_host_load(HI, mem, i64::from(size), false);
            self.gpr32_to_vector(dst, HI);
        }
    }

    /// Load the 16 bytes at each multiple of 16 to `X0` up to `X3`, with the
    /// elements for each register moved together. Uses `X4`.
    fn emit_load_groups(&mut self, count: usize, element: usize, chunks: usize, mem: Mem) {
        for (index, chunk) in [X0, X1, X2, X3].into_iter().enumerate().take(chunks) {
            self.emit_host_vector_load(chunk, mem.offset(16 * index as i32), 16);
        }
        if element < 16 / count {
            self.load_constant(X4, group_mask(count, element));
            for chunk in [X0, X1, X2, X3].into_iter().take(chunks) {
                self.vector_op(PSHUFB, chunk, chunk, X4);
            }
        }
    }

    /// Publish the low halves of `both` as register `index` and the high halves
    /// as the next one.
    fn emit_halves(
        &mut self,
        registers: Registers,
        index: usize,
        both: (PhysReg, PhysReg),
        scratch: PhysReg,
    ) -> Result<(), LowerError> {
        for (offset, op) in [PUNPCKLQDQ, PUNPCKHQDQ].into_iter().enumerate() {
            let dst = registers.get(index + offset);
            let work = self.dst_vector(dst, scratch);
            self.vector_op(op, work, both.0, both.1);
            self.write_vector(dst, work)?;
        }
        Ok(())
    }

    /// Load structures of two or four elements.
    fn emit_deinterleave(
        &mut self,
        registers: Registers,
        element: usize,
        full: bool,
        mem: Mem,
    ) -> Result<(), LowerError> {
        let count = usize::from(registers.count);
        let chunks = if full { count } else { count / 2 };
        self.emit_load_groups(count, element, chunks, mem);
        match (count, full) {
            (2, true) => self.emit_halves(registers, 0, (X0, X1), X2),
            (2, false) => self.emit_split(registers, 0, X0),
            (_, true) if element == 8 => {
                self.emit_halves(registers, 0, (X0, X2), X4)?;
                self.emit_halves(registers, 2, (X1, X3), X4)
            }
            (_, true) => {
                self.vector_op(PUNPCKLDQ, X4, X0, X1);
                self.vector_op(PUNPCKHDQ, X0, X0, X1);
                self.vector_op(PUNPCKLDQ, X5, X2, X3);
                self.vector_op(PUNPCKHDQ, X1, X2, X3);
                self.emit_halves(registers, 0, (X4, X5), X2)?;
                self.emit_halves(registers, 2, (X0, X1), X2)
            }
            (_, false) => {
                self.vector_op(PUNPCKLDQ, X2, X0, X1);
                self.vector_op(PUNPCKHDQ, X3, X0, X1);
                self.emit_split(registers, 0, X2)?;
                self.emit_split(registers, 2, X3)
            }
        }
    }

    /// Publish the low half of `both` as register `index` and the high half as
    /// the next one. Uses `X4`.
    fn emit_split(
        &mut self,
        registers: Registers,
        index: usize,
        both: PhysReg,
    ) -> Result<(), LowerError> {
        self.vector_op(PUNPCKHQDQ, X4, both, both);
        self.write_vector_low(registers.get(index), both)?;
        self.write_vector_low(registers.get(index + 1), X4)
    }

    /// Store structures of two or four elements.
    fn emit_interleave(
        &mut self,
        registers: Registers,
        element: usize,
        full: bool,
        mem: Mem,
    ) -> Result<(), LowerError> {
        let count = usize::from(registers.count);
        let spread = element < 16 / count;
        // Pairs of registers whose low halves, then high halves are chunks.
        let mut pairs = Vec::with_capacity(2);
        let first = self.read_vector(registers.get(0), X0)?;
        let second = self.read_vector(registers.get(1), X1)?;
        if count == 2 {
            pairs.push((first, second));
        } else if element == 8 {
            let third = self.read_vector(registers.get(2), X2)?;
            let fourth = self.read_vector(registers.get(3), X3)?;
            for (op, offset) in [(PUNPCKLQDQ, 0), (PUNPCKHQDQ, 32)] {
                self.vector_op(op, X4, first, second);
                self.emit_host_vector_store(mem.offset(offset), X4, 16);
                self.vector_op(op, X4, third, fourth);
                self.emit_host_vector_store(mem.offset(offset + 16), X4, 16);
            }
            return Ok(());
        } else {
            self.vector_op(PUNPCKLDQ, X4, first, second);
            self.vector_op(PUNPCKHDQ, X0, first, second);
            let third = self.read_vector(registers.get(2), X1)?;
            let fourth = self.read_vector(registers.get(3), X2)?;
            self.vector_op(PUNPCKLDQ, X5, third, fourth);
            self.vector_op(PUNPCKHDQ, X1, third, fourth);
            pairs.push((X4, X5));
            if full {
                pairs.push((X0, X1));
            }
        }
        if spread {
            self.load_constant(X3, spread_mask(count, element));
        }
        let halves: &[Sse] = if full || count == 4 {
            &[PUNPCKLQDQ, PUNPCKHQDQ]
        } else {
            &[PUNPCKLQDQ]
        };
        let mut offset = 0;
        for (low, high) in pairs {
            for &half in halves {
                self.vector_op(half, X2, low, high);
                if spread {
                    self.vector_op(PSHUFB, X2, X2, X3);
                }
                self.emit_host_vector_store(mem.offset(offset), X2, 16);
                offset += 16;
            }
        }
        Ok(())
    }

    /// Offsets and sizes of the parts of three interleaved registers.
    fn three_chunks(full: bool) -> &'static [(usize, usize)] {
        if full {
            &[(0, 16), (16, 16), (32, 16)]
        } else {
            &[(0, 16), (16, 8)]
        }
    }

    /// Load structures of three elements. Each result has bytes from every part.
    fn emit_load_threes(
        &mut self,
        registers: Registers,
        element: usize,
        full: bool,
        mem: Mem,
    ) -> Result<(), LowerError> {
        let bytes = if full { 16 } else { 8 };
        for (number, register) in registers.iter().enumerate() {
            self.zero_vector(X0);
            for &(start, size) in Self::three_chunks(full) {
                let mask = shuffle(|byte| {
                    let wanted = (number, byte);
                    (0..size)
                        .find(|&at| byte < bytes && byte_of_three(element, start + at) == wanted)
                });
                self.emit_host_vector_load(X1, mem.offset(start as i32), size as i64);
                self.load_constant(X2, mask);
                self.vector_op(PSHUFB, X1, X1, X2);
                self.vector_op(POR, X0, X0, X1);
            }
            self.write_vector(register, X0)?;
        }
        Ok(())
    }

    /// Store structures of three elements.
    fn emit_store_threes(
        &mut self,
        registers: Registers,
        element: usize,
        full: bool,
        mem: Mem,
    ) -> Result<(), LowerError> {
        for &(start, size) in Self::three_chunks(full) {
            self.zero_vector(X0);
            for (number, register) in registers.iter().enumerate() {
                let mask = shuffle(|byte| {
                    let (owner, position) = byte_of_three(element, start + byte);
                    (byte < size && owner == number).then_some(position)
                });
                let source = self.read_vector(register, X1)?;
                self.load_constant(X2, mask);
                self.vector_op(PSHUFB, X1, source, X2);
                self.vector_op(POR, X0, X0, X1);
            }
            self.emit_host_vector_store(mem.offset(start as i32), X0, size as i64);
        }
        Ok(())
    }
}
