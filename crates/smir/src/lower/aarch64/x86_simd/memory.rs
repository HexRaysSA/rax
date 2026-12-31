//! Guest memory accesses of 1 to 64 bytes.
//!
//! An access probes the fast TLB once for all of its bytes. If the probe fails,
//! a deferred path calls the byte helper of the extension state, which moves the
//! data through `X86A64ExtState::transfer`. A failed helper call leaves the
//! instruction before it has changed any state.

use crate::abi::aarch64::A64_FAST_TLB_BITS;
use crate::abi::aarch64::x86_guest::X86A64ExtState;
use crate::ir::types::OpWidth;
use crate::lower::LowerError;

use super::super::Aarch64Lowerer;
use super::helper::Thunk;
use super::{EXT, READ_TLB, TMP, TMP2, WRITE_TLB};

/// What to do with an operand that the fast TLB does not cover.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Miss {
    /// Access all bytes through the byte helper.
    Bytes,
    /// The same, but leave the instruction if the address is not a multiple of
    /// the size of the operand. The probe fails for such an address.
    Aligned,
    /// Load all bytes through the byte helper. If it declines, run the whole
    /// instruction in the helper. Loads with a mask need this, because the bytes
    /// that are masked off can be in a page that is not accessible.
    Helper,
}

/// Where an operand is.
#[derive(Clone, Copy, Debug)]
pub(super) enum Place {
    /// At the linear address in an X register, or at the sum of the register and the
    /// pin of the instruction.
    Register(u8),
    /// This number of bytes behind the pin of the instruction.
    Constant(u32),
}

impl Place {
    /// The place of an operand of `bytes` bytes at a distance from the pin, if all
    /// loads and stores can name it.
    pub(super) fn constant(distance: u64, bytes: u32) -> Option<Self> {
        const LIMIT: u32 = 4096 - 4;
        let unit = bytes.min(16);
        let distance = u32::try_from(distance).ok()?;
        let is_encodable = distance % unit == 0 && distance / unit < LIMIT;
        is_encodable.then_some(Self::Constant(distance))
    }
}

/// Registers that an access transfers.
#[derive(Clone, Copy, Debug)]
pub(super) enum Data {
    /// Up to 64 bytes in V registers, 16 bytes in each. Unused parts of a load
    /// have no register.
    Vector([Option<u8>; 4]),
    /// Up to 8 bytes in an X register.
    Scalar(u8),
}

/// The part of an access that follows a failed fast-TLB probe.
pub(super) struct DeferredAccess {
    /// Compare-and-branch site that leads here.
    branch: usize,
    resume: usize,
    /// [`X86VectorExit::id`](super::X86VectorExit::id) of the instruction.
    id: u64,
    /// Register with the linear address.
    address: u8,
    data: Data,
    bytes: u32,
    load: bool,
    /// The address must be a multiple of `bytes`.
    aligned: bool,
    /// Index of the helper call for an operand that the byte helper declines.
    /// Without one, the instruction ends there.
    pub(super) helper: Option<usize>,
}

/// The bits of a linear address that select its page.
const PAGE: i64 = !0xfff;

impl Aarch64Lowerer {
    /// Translate the operand of `bytes` bytes at `[address]`. X30 plus `address`
    /// is its host address afterwards. Clobbers X16 and X17. Returns the site of
    /// the branch that a failed probe takes, if it can fail. The probe fails for
    /// an operand that is not `aligned` if it has to be.
    fn probe_fast_tlb(
        &mut self,
        address: u8,
        bytes: u32,
        load: bool,
        aligned: bool,
    ) -> Result<Option<usize>, LowerError> {
        if self.load_pin() {
            return Ok(None);
        }
        let tlb = if load { READ_TLB } else { WRITE_TLB };
        // Index of the entry, whose size is 16 bytes.
        let last_index_bit = 12 + A64_FAST_TLB_BITS as u32 - 1;
        self.emit_bitfield(TMP, address, 0b10, 12, last_index_bit, OpWidth::W64)?;
        self.emit_addsub_shifted(TMP2, tlb, TMP, false, false, 0, 4, OpWidth::W64)?;
        // Tag and distance from guest to host address.
        self.x_ldst_pair(TMP, TMP2, TMP2, 0, true);
        let distance = i64::from(bytes) - 1;
        if aligned {
            // An aligned operand is in one page, and every tag of a page has
            // zeros in the bits that tell whether the operand is aligned.
            self.emit_logic_imm_mask(EXT, address, 0b00, PAGE | distance, OpWidth::W64)?;
        } else {
            // The page of the last byte must match the tag. An access that ends
            // in the next page cannot match, because that page has another entry.
            let mut last = address;
            if distance != 0 {
                self.emit_addsub_imm(EXT, address, distance, false, false, OpWidth::W64)?;
                last = EXT;
            }
            self.emit_logic_imm_mask(EXT, last, 0b00, PAGE, OpWidth::W64)?;
        }
        self.emit_logic_reg_n(TMP, TMP, EXT, 0b10, false, OpWidth::W64)?;
        let branch = self.code.position();
        self.emit(0xb500_0000 | u32::from(TMP)); // cbnz
        Ok(Some(branch))
    }

    /// Put the pin of the instruction into X30, if it has one.
    fn load_pin(&mut self) -> bool {
        let pin = self.x86_simd.insn.pin;
        if let Some(pin) = pin {
            self.emit_state_access(TMP2, pin.slot as u32, true);
        }
        pin.is_some()
    }

    pub(super) fn x86_guest_load(
        &mut self,
        place: Place,
        data: Data,
        bytes: u32,
        miss: Miss,
    ) -> Result<(), LowerError> {
        let address = match place {
            Place::Register(address) => address,
            Place::Constant(distance) => {
                self.pinned_access(distance, data, bytes, true);
                self.emit_tso_after_load();
                return Ok(());
            }
        };
        let branch = self.probe_fast_tlb(address, bytes, true, miss == Miss::Aligned)?;
        self.host_access(address, data, bytes, true)?;
        self.emit_tso_after_load();
        self.defer_access(branch, address, data, bytes, true, miss);
        Ok(())
    }

    pub(super) fn x86_guest_store(
        &mut self,
        place: Place,
        data: Data,
        bytes: u32,
        miss: Miss,
    ) -> Result<(), LowerError> {
        let address = match place {
            Place::Register(address) => address,
            Place::Constant(distance) => {
                self.emit_tso_before_store();
                self.pinned_access(distance, data, bytes, false);
                return Ok(());
            }
        };
        let branch = self.probe_fast_tlb(address, bytes, false, miss == Miss::Aligned)?;
        self.emit_tso_before_store();
        self.host_access(address, data, bytes, false)?;
        self.defer_access(branch, address, data, bytes, false, miss);
        Ok(())
    }

    /// Store the lanes of `lane` bytes whose bit in `mask` is set.
    pub(super) fn x86_guest_masked_store(
        &mut self,
        address: u8,
        data: [Option<u8>; 4],
        bytes: u32,
        mask: u8,
        lane: u32,
    ) -> Result<(), LowerError> {
        self.x86_guest_check_store(address, bytes)?;
        self.emit_tso_before_store();
        self.emit_addsub_reg(TMP2, TMP2, address, false, false, OpWidth::W64)?;
        for index in 0..bytes / lane {
            let Some(register) = data[(index * lane / 16) as usize] else {
                continue;
            };
            // Skip the store if the bit is clear.
            let skip = if index == 0 { 2 } else { 3 };
            let bit = ((index >> 5) << 31) | ((index & 31) << 19);
            self.emit(0x3600_0000 | bit | (skip << 5) | u32::from(mask)); // tbz
            let mut base = TMP2;
            if index != 0 {
                let offset = i64::from(index * lane);
                self.emit_addsub_imm(EXT, TMP2, offset, false, false, OpWidth::W64)?;
                base = EXT;
            }
            self.store_lane(register, index * lane % 16 / lane, lane, base);
        }
        Ok(())
    }

    /// Move the 10 bytes at `[address]` between memory and the X registers `low`
    /// (8 bytes) and `high` (2 bytes). The helper runs the instruction if the
    /// fast TLB does not cover them, because the first part must not change if
    /// the second one faults.
    pub(super) fn x86_guest_access_extended(
        &mut self,
        address: u8,
        [low, high]: [u8; 2],
        load: bool,
    ) -> Result<(), LowerError> {
        if let Some(branch) = self.probe_fast_tlb(address, 10, load, false)? {
            self.use_helper_from(branch);
        }
        self.emit_addsub_reg(TMP2, TMP2, address, false, false, OpWidth::W64)?;
        if !load {
            self.emit_tso_before_store();
        }
        self.emit_ldst_unsigned(low, TMP2, 3, u32::from(load), 0);
        self.emit_ldst_unsigned(high, TMP2, 1, u32::from(load), 4);
        if load {
            self.emit_tso_after_load();
        }
        Ok(())
    }

    /// Use the helper if the fast TLB does not cover a store of `bytes` bytes.
    pub(super) fn x86_guest_check_store(
        &mut self,
        address: u8,
        bytes: u32,
    ) -> Result<(), LowerError> {
        if let Some(branch) = self.probe_fast_tlb(address, bytes, false, false)? {
            self.use_helper_from(branch);
        }
        Ok(())
    }

    /// Store lane `index` of a register, or the whole register if `lane` is 16,
    /// at an address that has passed [`Self::x86_guest_check_store`].
    pub(super) fn x86_guest_store_checked(
        &mut self,
        address: u8,
        register: u8,
        index: u32,
        lane: u32,
    ) -> Result<(), LowerError> {
        if !self.load_pin() {
            let last_index_bit = 12 + A64_FAST_TLB_BITS as u32 - 1;
            self.emit_bitfield(TMP, address, 0b10, 12, last_index_bit, OpWidth::W64)?;
            self.emit_addsub_shifted(TMP2, WRITE_TLB, TMP, false, false, 0, 4, OpWidth::W64)?;
            // The second word of the entry is the distance to the host address.
            self.emit_ldst_unsigned(TMP2, TMP2, 3, 0b01, 1);
        }
        self.emit_addsub_reg(TMP2, TMP2, address, false, false, OpWidth::W64)?;
        if lane == 16 {
            self.v_ldst(register, TMP2, 0, 16, false);
        } else {
            self.store_lane(register, index, lane, TMP2);
        }
        Ok(())
    }

    /// `ST1 {Vt.lane}[index], [Xn]`.
    fn store_lane(&mut self, t: u8, index: u32, lane: u32, n: u8) {
        // The index is spread over Q, S and size.
        let (opcode, position) = match lane {
            1 => (0b000, index),
            2 => (0b010, index << 1),
            4 => (0b100, index << 2),
            _ => (0b100, index << 3 | 1),
        };
        let (q, s, size) = (position >> 3 & 1, position >> 2 & 1, position & 3);
        self.emit(
            0x0d00_0000
                | (q << 30)
                | (opcode << 13)
                | (s << 12)
                | (size << 10)
                | (u32::from(n) << 5)
                | u32::from(t),
        );
    }

    /// Move `bytes` bytes between the host address X30 plus `address` and
    /// registers.
    fn host_access(
        &mut self,
        address: u8,
        data: Data,
        bytes: u32,
        load: bool,
    ) -> Result<(), LowerError> {
        match data {
            Data::Scalar(register) => {
                let size = bytes.trailing_zeros();
                let word = 0x3820_6800 | (size << 30) | (u32::from(load) << 22);
                self.v3(word, register, TMP2, address);
            }
            Data::Vector([register, ..]) if bytes <= 16 => {
                let Some(register) = register else {
                    return Ok(());
                };
                let word = if bytes == 16 {
                    0x3ca0_6800
                } else {
                    0x3c20_6800 | (bytes.trailing_zeros() << 30)
                };
                self.v3(word | (u32::from(load) << 22), register, TMP2, address);
            }
            Data::Vector(registers) => {
                self.emit_addsub_reg(TMP2, TMP2, address, false, false, OpWidth::W64)?;
                self.vector_block(TMP2, 0, registers, bytes, load);
            }
        }
        Ok(())
    }

    /// Move `bytes` bytes between registers and a [`Place::Constant`].
    fn pinned_access(&mut self, distance: u32, data: Data, bytes: u32, load: bool) {
        self.load_pin();
        match data {
            Data::Scalar(register) => {
                let size = bytes.trailing_zeros();
                let unit = distance >> size;
                self.emit_ldst_unsigned(register, TMP2, size, u32::from(load), unit);
            }
            Data::Vector([register, ..]) if bytes <= 16 => {
                if let Some(register) = register {
                    self.v_ldst(register, TMP2, distance, bytes, load);
                }
            }
            Data::Vector(registers) => self.vector_block(TMP2, distance, registers, bytes, load),
        }
    }

    /// Move `bytes` bytes, at least 16, between `[xn, #offset]` and registers.
    fn vector_block(
        &mut self,
        base: u8,
        offset: u32,
        registers: [Option<u8>; 4],
        bytes: u32,
        load: bool,
    ) {
        let count = bytes.div_ceil(16) as usize;
        for (index, pair) in registers[..count].chunks(2).enumerate() {
            let offset = offset + 32 * index as u32;
            match *pair {
                [Some(first), Some(second)] if offset < 1024 => {
                    self.v_ldst_pair(first, second, base, offset as i32, load);
                }
                _ => {
                    for (half, register) in (0u32..).zip(pair) {
                        if let Some(register) = register {
                            self.v_ldst(*register, base, offset + 16 * half, 16, load);
                        }
                    }
                }
            }
        }
    }

    fn defer_access(
        &mut self,
        branch: Option<usize>,
        address: u8,
        data: Data,
        bytes: u32,
        load: bool,
        miss: Miss,
    ) {
        let Some(branch) = branch else {
            return;
        };
        if miss == Miss::Helper {
            let index = self.x86_simd.deferred_accesses.len();
            self.x86_simd.insn.helper_accesses.push(index);
        }
        let access = DeferredAccess {
            branch,
            resume: self.code.position(),
            id: self.x86_simd.insn.id,
            address,
            data,
            bytes,
            load,
            aligned: miss == Miss::Aligned,
            helper: None,
        };
        self.x86_simd.deferred_accesses.push(access);
    }

    /// Emit the paths of accesses that missed the fast TLB. The deferred helper
    /// calls have to follow, because these paths can lead to them.
    pub(super) fn emit_deferred_accesses(&mut self) -> Result<(), LowerError> {
        for access in std::mem::take(&mut self.x86_simd.deferred_accesses) {
            self.patch_imm19_to_current(access.branch)?;
            if access.aligned {
                let low = i64::from(access.bytes) - 1;
                self.emit_logic_imm_mask(TMP, access.address, 0b00, low, OpWidth::W64)?;
                self.exit_if_nonzero(TMP, access.id);
            }
            if !access.load {
                self.load_ext_pointer(TMP);
                self.transfer_access(TMP, &access);
            }
            self.emit_mov_reg(EXT, access.address, OpWidth::W64)?;
            self.emit_mov_imm(TMP, i64::from(access.bytes), OpWidth::W64)?;
            self.emit_thunk_call(if access.load {
                Thunk::Read
            } else {
                Thunk::Write
            });
            match access.helper {
                Some(helper) => self.call_deferred_helper_if_zero(TMP, helper),
                None => self.exit_if_zero(TMP, access.id),
            }
            if access.load {
                self.load_ext_pointer(TMP);
                self.transfer_access(TMP, &access);
            }
            self.emit_branch_to_offset(access.resume)?;
        }
        Ok(())
    }

    /// Move the data of `access` between its registers and the transfer buffer.
    fn transfer_access(&mut self, base: u8, access: &DeferredAccess) {
        let transfer = X86A64ExtState::TRANSFER_OFFSET as u32;
        match access.data {
            Data::Vector(registers) if access.bytes > 16 => {
                self.vector_block(base, transfer, registers, access.bytes, access.load);
            }
            Data::Vector([register, ..]) => {
                if let Some(register) = register {
                    self.v_ldst(register, base, transfer, access.bytes, access.load);
                }
            }
            Data::Scalar(register) => {
                let size = access.bytes.trailing_zeros();
                self.emit_ldst_unsigned(
                    register,
                    base,
                    size,
                    u32::from(access.load),
                    transfer >> size,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::SmirLowerer;

    /// Expected words come from `llvm-mc -triple=aarch64`.
    #[test]
    fn single_structure_stores_encode_the_lane_index() {
        let mut lowerer = Aarch64Lowerer::new();
        lowerer.store_lane(1, 5, 1, 2);
        lowerer.store_lane(1, 5, 2, 2);
        lowerer.store_lane(1, 3, 4, 2);
        lowerer.store_lane(1, 1, 8, 2);
        let code = lowerer.finalize().unwrap();
        let words: Vec<u32> = code
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
            .collect();
        assert_eq!(words, [0x0d00_1441, 0x4d00_4841, 0x4d00_9041, 0x4d00_8441]);
    }
}
