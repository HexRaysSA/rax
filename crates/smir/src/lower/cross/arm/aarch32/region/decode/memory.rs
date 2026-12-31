//! Loads and stores of core registers.

use super::super::op::{
    Address, Dest, Index, LoadKind, Multiple, Offset, Op, PcWrite, ShiftKind, Value,
};
use super::alu::shift_kind;
use super::{Decoder, core_register};
use rax_model_arm::ExecutionState;
use rax_model_arm::decoder::{AddressingMode, MemOffset, Mnemonic, Operand, ShiftType};

impl Decoder<'_> {
    pub(super) fn memory(&self) -> Option<Op> {
        match self.insn.mnemonic {
            Mnemonic::LDR => self.load(LoadKind::Word),
            Mnemonic::LDRB => self.load(LoadKind::Byte),
            Mnemonic::LDRH => self.load(LoadKind::Half),
            Mnemonic::LDRSB => self.load(LoadKind::SignedByte),
            Mnemonic::LDRSH => self.load(LoadKind::SignedHalf),
            Mnemonic::STR => self.store(4),
            Mnemonic::STRB => self.store(1),
            Mnemonic::STRH => self.store(2),
            Mnemonic::LDP => self.dual(true),
            Mnemonic::STP => self.dual(false),
            Mnemonic::LDM | Mnemonic::LDMIA => self.multiple(true, false, true),
            Mnemonic::LDMIB => self.multiple(true, true, true),
            Mnemonic::LDMDA => self.multiple(true, false, false),
            Mnemonic::LDMDB => self.multiple(true, true, false),
            Mnemonic::STM | Mnemonic::STMIA => self.multiple(false, false, true),
            Mnemonic::STMIB => self.multiple(false, true, true),
            Mnemonic::STMDA => self.multiple(false, false, false),
            Mnemonic::STMDB => self.multiple(false, true, false),
            Mnemonic::PUSH => self.push(),
            Mnemonic::POP => self.pop(),
            Mnemonic::TBB => self.table_branch(false),
            Mnemonic::TBH => self.table_branch(true),
            _ => None,
        }
    }

    /// `LoadWritePC`.
    fn load_pc_write(&self) -> PcWrite {
        if self
            .config
            .profile
            .load_pc_interworks(self.config.legacy_load_pc)
        {
            PcWrite::Interwork
        } else if self.thumb {
            PcWrite::Thumb
        } else {
            PcWrite::Arm
        }
    }

    fn load(&self, kind: LoadKind) -> Option<Op> {
        let (rt, address) = self.address(kind.size())?;
        let dest = match core_register(rt) {
            Some(rt) => Dest::Reg(rt),
            None if kind == LoadKind::Word => Dest::Pc(self.load_pc_write()),
            None if self.thumb => return Some(Op::Nop),
            None => return None,
        };
        Some(Op::Load {
            dest,
            kind,
            address,
        })
    }

    fn store(&self, size: u8) -> Option<Op> {
        let (rt, address) = self.address(size)?;
        let source = match core_register(rt) {
            Some(rt) => Value::Reg(rt),
            None if size == 4 && !self.thumb => {
                Value::Const(self.pc.wrapping_add(self.config.profile.str_pc_offset))
            }
            None => Value::Const(self.pc_value()),
        };
        Some(Op::Store {
            source,
            size,
            address,
        })
    }

    fn dual(&self, load: bool) -> Option<Op> {
        let (rt, mut address) = self.address(4)?;
        let rt2 = if self.thumb {
            self.field(8, 4)
        } else {
            rt + 1 & 15
        };
        address.align_mask = if self.config.rotates_unaligned() && self.config.strict_alignment {
            7
        } else {
            3
        };
        let rt = core_register(rt)?;
        let rt2 = core_register(rt2)?;
        Some(if load {
            Op::LoadDual { rt, rt2, address }
        } else {
            Op::StoreDual { rt, rt2, address }
        })
    }

    /// Rt and the address of a transfer of `size` bytes.
    fn address(&self, size: u8) -> Option<(u32, Address)> {
        let (rt, mut address) = if self.thumb {
            self.thumb_address_operand()?
        } else {
            self.arm_address_operand()?
        };
        address.as_user = self.config.privileged && self.insn.accesses_as_user();
        if self.config.inline_requires_alignment() {
            address.align_mask = size - 1;
        }
        if matches!(address.base, Value::Const(_)) {
            // The PC is never written back, so a post-indexed form ignores
            // its offset.
            if address.index == Index::Post {
                address.offset = Offset::Const(0);
            }
            address.index = Index::Offset;
        }
        // LDRT and its relatives have only the post-indexed form in A32 code.
        // If LDRD loads its base, the write-back wins, also the one of zero.
        if address.offset == Offset::Const(0) && self.insn.mnemonic != Mnemonic::LDP {
            address.index = Index::Offset;
        }
        Some((rt, address))
    }

    fn arm_address_operand(&self) -> Option<(u32, Address)> {
        let extra = self.field(25, 3) == 0;
        let add = self.bit(23);
        let signed = |value: u32| if add { value } else { value.wrapping_neg() };
        let register = |shift, rrx| -> Option<Offset> {
            Some(Offset::Reg {
                rm: core_register(self.field(0, 4))?,
                shift,
                rrx,
                subtract: !add,
            })
        };
        let offset = if extra {
            if self.bit(22) {
                Offset::Const(signed(self.field(8, 4) << 4 | self.field(0, 4)))
            } else {
                register(None, false)?
            }
        } else if self.bit(25) {
            let amount = self.field(7, 5) as u8;
            match (ShiftType::from_bits(self.field(5, 2) as u8), amount) {
                (ShiftType::LSL, 0) => register(None, false)?,
                (ShiftType::LSR, 0) => register(Some((ShiftKind::Lsr, 32)), false)?,
                (ShiftType::ASR, 0) => register(Some((ShiftKind::Asr, 32)), false)?,
                (ShiftType::ROR, 0) => register(None, true)?,
                (kind, amount) => register(Some((shift_kind(kind)?, amount)), false)?,
            }
        } else {
            Offset::Const(signed(self.field(0, 12)))
        };
        let index = match (self.bit(24), self.bit(21)) {
            (true, false) => Index::Offset,
            (true, true) => Index::Pre,
            (false, _) => Index::Post,
        };
        Some((
            self.field(12, 4),
            Address {
                base: self.source(self.field(16, 4)),
                offset,
                index,
                align_mask: 0,
                as_user: false,
            },
        ))
    }

    fn thumb_address_operand(&self) -> Option<(u32, Address)> {
        let rt = self
            .insn
            .operands
            .iter()
            .find_map(|operand| match operand {
                Operand::Reg(register) => Some(u32::from(register.num)),
                _ => None,
            })?;
        let aligned_pc = self.pc_value() & !3;
        let literal = |offset: u32| Address {
            base: Value::Const(aligned_pc),
            offset: Offset::Const(offset),
            index: Index::Offset,
            align_mask: 0,
            as_user: false,
        };
        let label = self.insn.operands.iter().find_map(|operand| match operand {
            Operand::Label(offset) => Some(*offset),
            _ => None,
        });
        if let Some(offset) = label {
            return Some((rt, literal(offset as u32)));
        }
        let memory = self
            .insn
            .operands
            .iter()
            .find_map(|operand| match operand {
                Operand::Mem(memory) => Some(memory),
                _ => None,
            })?;
        let offset = match &memory.offset {
            MemOffset::None => Offset::Const(0),
            MemOffset::Imm(offset) => Offset::Const(*offset as u32),
            MemOffset::Reg(rm) => Offset::Reg {
                rm: core_register(u32::from(rm.num))?,
                shift: None,
                rrx: false,
                subtract: false,
            },
            MemOffset::ShiftedReg(shifted) => {
                let amount = shifted.immediate_amount()?;
                Offset::Reg {
                    rm: core_register(u32::from(shifted.reg.num))?,
                    shift: (amount != 0).then_some((shift_kind(shifted.shift_type)?, amount)),
                    rrx: false,
                    subtract: false,
                }
            }
            MemOffset::ExtendedReg(_) => return None,
        };
        let is_store = matches!(
            self.insn.mnemonic,
            Mnemonic::STR | Mnemonic::STRB | Mnemonic::STRH | Mnemonic::STP
        );
        if memory.base.num == 15 && memory.mode == AddressingMode::Offset && !is_store {
            let Offset::Const(offset) = offset else {
                return None;
            };
            return Some((rt, literal(offset)));
        }
        let index = match memory.mode {
            AddressingMode::Offset => Index::Offset,
            AddressingMode::PreIndex => Index::Pre,
            AddressingMode::PostIndex => Index::Post,
        };
        Some((
            rt,
            Address {
                base: self.source(u32::from(memory.base.num)),
                offset,
                index,
                align_mask: 0,
                as_user: false,
            },
        ))
    }

    /// LDM and STM. `before` and `up` are the P and U bits.
    fn multiple(&self, load: bool, before: bool, up: bool) -> Option<Op> {
        let mut user = false;
        let (rn, list, writeback) = if self.thumb {
            let mut rn = None;
            let mut list = None;
            for operand in &self.insn.operands {
                match operand {
                    Operand::Reg(register) if rn.is_none() => rn = Some(u32::from(register.num)),
                    Operand::RegList(registers) => list = Some(registers.mask),
                    _ => {}
                }
            }
            let writeback = self.insn.state != ExecutionState::Thumb2 || self.bit(21);
            (rn?, list?, writeback)
        } else {
            let is_return = self.returns_with_list(load);
            if is_return && !self.has_native_return() {
                return None;
            }
            user = self.bit(22) && !is_return;
            if user && !self.has_native_user_registers() {
                return None;
            }
            (self.field(16, 4), self.field(0, 16) as u16, self.bit(21))
        };
        let bytes = list.count_ones() as i32 * 4;
        let first = match (up, before) {
            (true, false) => 0,
            (true, true) => 4,
            (false, true) => -bytes,
            (false, false) => 4 - bytes,
        };
        let rn = core_register(rn)?;
        let keeps_loaded_base = load && list >> rn & 1 != 0;
        self.block_transfer(
            load,
            Multiple {
                rn,
                list,
                first,
                writeback: (writeback && !keeps_loaded_base).then_some(if up {
                    bytes
                } else {
                    -bytes
                }),
                user,
            },
        )
    }

    /// Whether an A32 LDM or STM with `^` returns from an exception. It loads the
    /// PC then, and its other registers are those of the current mode.
    fn returns_with_list(&self, load: bool) -> bool {
        load && !self.thumb && self.bit(22) && self.bit(15)
    }

    /// Whether native code can execute an A32 LDM or STM with `^` that does not
    /// return from an exception. Writeback is UNPREDICTABLE.
    fn has_native_user_registers(&self) -> bool {
        self.config.banks_stack && !self.config.big_endian && !self.bit(21)
    }

    fn push(&self) -> Option<Op> {
        let list = self.stack_list()?;
        let bytes = list.count_ones() as i32 * 4;
        self.block_transfer(
            false,
            Multiple {
                rn: 13,
                list,
                first: -bytes,
                writeback: Some(-bytes),
                user: false,
            },
        )
    }

    fn pop(&self) -> Option<Op> {
        // A list with the SP is UNPREDICTABLE.
        if self.returns_with_list(true) && !self.bit(13) {
            return self.multiple(true, false, true);
        }
        let list = self.stack_list()?;
        if list & 1 << 13 != 0 {
            return None;
        }
        let bytes = list.count_ones() as i32 * 4;
        self.block_transfer(
            true,
            Multiple {
                rn: 13,
                list,
                first: 0,
                writeback: Some(bytes),
                user: false,
            },
        )
    }

    /// The register list of PUSH or POP without a user-bank transfer.
    fn stack_list(&self) -> Option<u16> {
        if !self.thumb && self.bit(22) {
            return None;
        }
        self.insn.operands.iter().find_map(|operand| match operand {
            Operand::RegList(registers) => Some(registers.mask),
            _ => None,
        })
    }

    fn block_transfer(&self, load: bool, transfer: Multiple) -> Option<Op> {
        if transfer.list == 0 {
            return None;
        }
        let has_pc = transfer.list & 0x8000 != 0;
        Some(if load {
            let write = if self.returns_with_list(load) {
                PcWrite::Return
            } else {
                self.load_pc_write()
            };
            Op::LoadMultiple {
                transfer,
                pc: has_pc.then_some(write),
            }
        } else {
            let pc = if self.thumb {
                self.pc_value()
            } else {
                self.pc.wrapping_add(self.config.profile.str_pc_offset)
            };
            Op::StoreMultiple { transfer, pc }
        })
    }

    fn table_branch(&self, half: bool) -> Option<Op> {
        Some(Op::TableBranch {
            base: self.source(self.field(16, 4)),
            rm: core_register(self.field(0, 4))?,
            half,
            origin: self.pc.wrapping_add(4),
        })
    }
}
