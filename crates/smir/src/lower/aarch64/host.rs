//! A64 instructions emitted in their original encoding.

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::ir::flags::FlagUpdate;
use crate::ir::ops::{ArmHostAccess, ArmHostOp, GeneralUse, OpKind, SmirOp};
use crate::ir::types::{Address, ArchReg, ArmReg, OpId, OpWidth, VReg};
use crate::lower::LowerError;

use super::Aarch64Lowerer;
use super::fast_tlb::{FastTlbAccess, FastTlbProbe};
use super::older_hosts::replaced_instruction;
use super::runtime::InstructionPosition;
use super::state_regs::A64OperandBacking;

/// One guest load or store that the runtime interprets if the host cannot
/// access its memory directly.
#[derive(Clone, Copy, Debug)]
pub(super) struct InterpretedAccess {
    position: InstructionPosition,
    bytes: u32,
    /// `Aarch64GuestRegs::ACCESS_*`
    access: u64,
    /// Offset of the inline access, if the runtime can ask for its repetition.
    start: Option<usize>,
}

impl InterpretedAccess {
    /// Permit the repetition of the inline access at the code offset `start`.
    pub(super) fn repeatable_at(self, start: usize) -> Self {
        Self {
            access: self.access | Aarch64GuestRegs::ACCESS_REPEATABLE,
            start: Some(start),
            ..self
        }
    }

    /// Permit the repetition of the inline access at the code offset `start` once the
    /// TLB has its page. The access must have a lookup of its own: another one that it
    /// shares is not repeated.
    pub(super) fn retried_at(self, start: usize, probe: &FastTlbProbe) -> Self {
        if probe.shared.is_some() {
            return self;
        }
        Self {
            access: self.access | Aarch64GuestRegs::ACCESS_RETRIES,
            start: Some(start),
            ..self
        }
    }
}

impl Aarch64Lowerer {
    /// Emit the instruction of `operation`, whose general-purpose register is a
    /// host register here. The other operands are guest registers that live in
    /// the host registers of the same name.
    /// An instruction of an extension that the host lacks becomes several ones.
    pub(super) fn lower_host_instruction(
        &mut self,
        guest_pc: u64,
        operation: ArmHostOp,
    ) -> Result<(), LowerError> {
        if let Some(sequence) = replaced_instruction(operation) {
            return self.lower_sequence(guest_pc, &sequence);
        }
        let word = match operation.general {
            _ if !operation.valid() => None,
            None => Some(operation.raw),
            Some(register) => operation.with_general(Self::gpr_arm_or_x86(register)?),
        };
        let Some(word) = word else {
            return Err(LowerError::InvalidOperand {
                op: "ArmHost".into(),
                operand: format!("{operation:x?}"),
            });
        };
        self.emit(word);
        Ok(())
    }

    /// Offset of the pointer to the TLB that serves `access`.
    pub(super) fn host_access_table(access: &ArmHostAccess) -> i32 {
        match (access.unprivileged, access.stores()) {
            (false, false) => Aarch64GuestRegs::READ_TLB_PTR_OFFSET,
            (false, true) => Aarch64GuestRegs::WRITE_TLB_PTR_OFFSET,
            (true, false) => Aarch64GuestRegs::USER_READ_TLB_PTR_OFFSET,
            (true, true) => Aarch64GuestRegs::USER_WRITE_TLB_PTR_OFFSET,
        }
    }

    /// The access of the instruction at `guest_pc`, for the runtime.
    pub(super) fn interpreted_access(
        &self,
        guest_pc: u64,
        bytes: u32,
        stores: bool,
        unprivileged: bool,
    ) -> InterpretedAccess {
        let mut access = 0;
        if stores {
            access |= Aarch64GuestRegs::ACCESS_WRITES;
        }
        if unprivileged {
            access |= Aarch64GuestRegs::ACCESS_UNPRIVILEGED;
        }
        InterpretedAccess {
            position: self.instruction_position(guest_pc),
            bytes,
            access,
            start: None,
        }
    }

    /// Emit the transfer of `access` at the host address of an inline TLB hit,
    /// then its writeback. A miss interprets the whole instruction.
    pub(super) fn lower_host_access(
        &mut self,
        guest_pc: u64,
        access: &ArmHostAccess,
    ) -> Result<(), LowerError> {
        let bytes = access.bytes().filter(|_| self.mem_helpers);
        let Some(bytes) = bytes else {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch64 host access {access:x?}"),
            });
        };
        // The host zeroes the block that contains the address, so only the page
        // of the address matters. The comparison of tags needs all granules, which
        // the lookup finds from the address of the block.
        let bytes = if access.clears_block() && !self.has_tagged_memory() {
            1
        } else {
            bytes
        };
        let interpreted =
            self.interpreted_access(guest_pc, bytes, access.stores(), access.unprivileged);
        if !self.wide_fast_tlb_supported(&access.address) {
            return self.emit_access_callout(interpreted, &access.address);
        }
        if access.is_exclusive() {
            return self.lower_exclusive_access(guest_pc, access, bytes, interpreted);
        }

        let operands: Vec<VReg> = access
            .general_fields()
            .flat_map(|field| field.registers(access.host))
            .collect();
        let start = self.code.position();
        let probe = if access.is_ordinary() {
            let elements = access.elements().unwrap_or(1);
            let is_load = !access.stores();
            self.emit_fast_tlb_probe(
                guest_pc,
                &access.address,
                &operands,
                bytes,
                elements,
                is_load,
            )?
        } else {
            self.emit_fast_tlb_probe_in(
                guest_pc,
                Self::host_access_table(access),
                &access.address,
                &operands,
                bytes,
                access.needs_alignment() || access.clears_block(),
            )?
        };
        self.emit_host_transfer(access, &probe, bytes)?;
        let access_after_miss = FastTlbAccess::Transfer {
            host: access.host,
            interpreted: interpreted.retried_at(start, &probe),
        };
        self.finish_fast_tlb_access(guest_pc, &access.address, probe, access_after_miss);
        if let Some(writeback) = &access.writeback {
            let update = OpKind::Add {
                dst: writeback.register,
                src1: writeback.register,
                src2: writeback.amount.clone(),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            };
            self.lower_op(&SmirOp::new(OpId(0), guest_pc, update))?;
            self.resume_slow_path_here();
        }
        Ok(())
    }

    /// The word of `access`, which transfers `bytes` bytes, at the host address of
    /// `probe`.
    fn emit_host_operand(
        &mut self,
        access: &ArmHostAccess,
        probe: &FastTlbProbe,
        bytes: u32,
    ) -> Result<u32, LowerError> {
        let (base, offset) = (probe.host_addr(), probe.offset());
        match (access.elements(), probe.index) {
            (Some(_), None) => return Ok(access.with_offset(base, offset)),
            (Some(_), Some(index)) => {
                return Ok(access.with_index(base, index, probe.index_is_scaled));
            }
            (None, None) if offset == 0 => return Ok(access.with_base(base)),
            _ => {}
        }
        // The encoding has no field for a distance, and no general-purpose
        // register that needs the free ones.
        let [own, _] = probe.free();
        if let Some(index) = probe.index {
            let shift = if probe.index_is_scaled {
                bytes.trailing_zeros()
            } else {
                0
            };
            self.emit_addsub_shifted(own, base, index, false, false, 0, shift, OpWidth::W64)?;
        } else {
            let distance = i64::from(offset) * i64::from(bytes);
            self.emit_addsub_imm(own, base, distance, false, false, OpWidth::W64)?;
        }
        Ok(access.with_base(own))
    }

    /// Emit the transfer of `access` at the host address of `probe`. A guest
    /// register that is in no host register passes through a free one.
    fn emit_host_transfer(
        &mut self,
        access: &ArmHostAccess,
        probe: &FastTlbProbe,
        bytes: u32,
    ) -> Result<(), LowerError> {
        let mut word = self.emit_host_operand(access, probe, bytes)?;
        if access.general_fields().any(|field| field.pair) {
            return self.emit_swap_of_pairs(word, access, probe.stack_bytes());
        }
        let mut results = Vec::new();
        for (field, scratch) in access.general_fields().zip(probe.free()) {
            let renamed = field.registers(access.host).find_map(|register| {
                let backing = self.resolve_hybrid_backing(register);
                match (backing, register) {
                    (
                        Some(A64OperandBacking::Phys(host)),
                        VReg::Arch(ArchReg::Arm(ArmReg::X(number))),
                    ) if host == number => None,
                    (backing, register) => Some((backing, register)),
                }
            });
            let Some((backing, register)) = renamed else {
                continue;
            };
            let host = match backing {
                Some(A64OperandBacking::Phys(host)) => host,
                _ => scratch,
            };
            word = word & !(31 << field.shift) | u32::from(host) << field.shift;
            if host != scratch {
                continue;
            }
            if field.usage != GeneralUse::Write {
                self.emit_fetch_stored(scratch, register, probe.stack_bytes())?;
            }
            if field.usage != GeneralUse::Read {
                results.push((scratch, register));
            }
        }
        self.emit_atomic_word(word)?;
        for (scratch, register) in results {
            self.emit_deliver_loaded(scratch, register, probe.stack_bytes())?;
        }
        Ok(())
    }

    /// Emit `word`, a `CASP` with the operands of `access` at a host address.
    ///
    /// It takes an even register and the next one. If one of the two guest
    /// registers is not in the host register of its name, the pair passes through
    /// two others, whose values are on the host stack meanwhile, on top of
    /// `stack_bytes` bytes.
    fn emit_swap_of_pairs(
        &mut self,
        mut word: u32,
        access: &ArmHostAccess,
        stack_bytes: u32,
    ) -> Result<(), LowerError> {
        /// Two operands name up to four registers, the address is in another one.
        const CANDIDATES: std::ops::Range<u8> = 0..8;
        let named = |register: VReg| match register {
            VReg::Arch(ArchReg::Arm(ArmReg::X(number))) => Some(number),
            _ => None,
        };

        let operands = access
            .general_fields()
            .flat_map(|field| field.registers(access.host));
        let mut used = self.physical_registers(operands);
        used.push((word >> 5 & 31) as u8);
        let mut moved = Vec::new();
        for field in access.general_fields() {
            let is_in_place = field
                .registers(access.host)
                .all(|register| self.host_register(register) == named(register));
            if is_in_place {
                continue;
            }
            let pair = CANDIDATES
                .map(|number| [2 * number, 2 * number + 1])
                .find(|pair| !pair.iter().any(|register| used.contains(register)));
            let Some(pair) = pair else {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 host access to pairs {access:x?}"),
                });
            };
            used.extend(pair);
            self.emit_push_pair(pair[0], pair[1]);
            word = word & !(31 << field.shift) | u32::from(pair[0]) << field.shift;
            moved.push((field, pair));
        }

        let stack_bytes = stack_bytes + 16 * moved.len() as u32;
        for &(field, pair) in &moved {
            let values = field.registers(access.host).chain([VReg::Imm(0)]);
            for (host, value) in pair.into_iter().zip(values) {
                self.emit_fetch_stored(host, value, stack_bytes)?;
            }
        }
        self.emit_atomic_word(word)?;
        for &(field, pair) in moved.iter().rev() {
            if field.usage != GeneralUse::Read {
                for (host, register) in pair.into_iter().zip(field.registers(access.host)) {
                    self.emit_deliver_loaded(host, register, stack_bytes)?;
                }
            }
            self.emit_pop_pair(pair[0], pair[1]);
        }
        Ok(())
    }

    /// Call `access_callout_fn(state, guest_pc, completed, addr, bytes, access)`.
    ///
    /// The callback executes the instruction on the state, so its writeback and
    /// its vector registers arrive with the reload.
    pub(super) fn emit_access_callout(
        &mut self,
        access: InterpretedAccess,
        addr: &Address,
    ) -> Result<(), LowerError> {
        self.emit_mem_helper_spill()?;
        self.emit_push_scratch(30);
        self.emit_mem_helper_addr(addr)?; // x1 = addr
        self.emit_mov_reg(3, 1, OpWidth::W64)?;
        self.emit_mov_imm(4, i64::from(access.bytes), OpWidth::W64)?;
        self.emit_mov_imm(5, access.access as i64, OpWidth::W64)?;
        let callback = Aarch64GuestRegs::ACCESS_CALLOUT_FN_OFFSET;
        self.emit_instruction_callback(access.position, callback, None, access.start)
    }
}
