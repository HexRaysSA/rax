//! Branches, hints, barriers and status register transfers.

use super::super::op::{Dest, Op, PcWrite, ThreadId, Value};
use super::super::{RegionConfig, STATUS_A, STATUS_F, STATUS_I};
use super::alu::move_constant;
use super::{Decoder, core_register};
use crate::abi::aarch32::region::a32_jump_target;
use rax_model_arm::decoder::{Mnemonic, Operand};

/// CPSR.E, the endianness of data accesses.
const STATUS_E: u32 = 1 << 9;
/// CPSR.M, the mode.
const STATUS_MODE: u32 = 0x1f;

impl Decoder<'_> {
    pub(super) fn control(&self) -> Option<Op> {
        match self.insn.mnemonic {
            Mnemonic::B | Mnemonic::BCC => Some(Op::Branch {
                target: self.branch_target()?,
                thumb: self.thumb,
                link: None,
            }),
            Mnemonic::BL => Some(Op::Branch {
                target: self.branch_target()?,
                thumb: self.thumb,
                link: Some(self.link(4)),
            }),
            Mnemonic::BLX => self.branch_exchange_link(),
            Mnemonic::BX => Some(Op::BranchRegister {
                target: self.branch_register()?,
                link: None,
                write: PcWrite::Interwork,
            }),
            Mnemonic::BXJ if !self.config.jazelle => {
                let target = self.branch_register()?;
                matches!(target, Value::Reg(_)).then_some(Op::BranchRegister {
                    target,
                    link: None,
                    write: PcWrite::Interwork,
                })
            }
            Mnemonic::T16_BL_PREFIX => {
                let offset = self.suffix_offset()?;
                Some(move_constant(
                    Dest::Reg(14),
                    self.pc_value().wrapping_add(offset),
                ))
            }
            Mnemonic::T16_BL_SUFFIX => self.branch_link_suffix(false),
            Mnemonic::T16_BLX_SUFFIX => self.branch_link_suffix(true),
            Mnemonic::CBZ => self.compare_branch(false),
            Mnemonic::CBNZ => self.compare_branch(true),
            Mnemonic::NOP
            | Mnemonic::HINT
            | Mnemonic::YIELD
            | Mnemonic::DGH
            | Mnemonic::BTI
            | Mnemonic::WFET
            | Mnemonic::WFIT
            | Mnemonic::IT => Some(Op::Nop),
            // Before ARMv6 their encodings are an MSR that writes no field.
            Mnemonic::WFE | Mnemonic::WFI | Mnemonic::SEV | Mnemonic::SEVL
                if self.config.profile.is_pre_v6() =>
            {
                Some(Op::Nop)
            }
            Mnemonic::DMB | Mnemonic::DSB | Mnemonic::SB => Some(Op::Barrier),
            Mnemonic::ISB => self.synchronize_context(),
            Mnemonic::MRS => self.read_status(),
            Mnemonic::MSR => self.write_status(),
            Mnemonic::CPS => self.change_masks(),
            Mnemonic::SETEND => Some(self.select_data_order()),
            Mnemonic::MRC => self
                .transfer_thread_id()
                .or_else(|| self.read_system_control()),
            Mnemonic::MCR => self.transfer_thread_id().or_else(|| self.maintain_cache()),
            Mnemonic::SVC => self.supervisor_call(),
            _ => None,
        }
    }

    /// SVC in User mode. The SPSR of a call in an IT block has the state of the
    /// block after the call.
    fn supervisor_call(&self) -> Option<Op> {
        let is_native = self.config.changes_state && !self.config.privileged;
        let address = self.link(u32::from(self.insn.size));
        is_native.then(|| Op::SupervisorCall {
            link: a32_jump_target(address, self.it.advance().status()),
        })
    }

    /// The return address of a call instruction of `size` bytes.
    fn link(&self, size: u32) -> u32 {
        self.pc.wrapping_add(size) | u32::from(self.thumb)
    }

    fn branch_target(&self) -> Option<u32> {
        self.insn.operands.iter().find_map(|operand| match operand {
            Operand::Label(offset) => Some(self.pc_value().wrapping_add(*offset as u32)),
            _ => None,
        })
    }

    fn branch_register(&self) -> Option<Value> {
        match self.insn.operands.first()? {
            Operand::Reg(rm) => Some(self.source(u32::from(rm.num))),
            _ => None,
        }
    }

    fn branch_exchange_link(&self) -> Option<Op> {
        if let Some(target) = self.branch_register() {
            return Some(Op::BranchRegister {
                target,
                link: Some(self.link(u32::from(self.insn.size))),
                write: PcWrite::Interwork,
            });
        }
        let target = self.branch_target()?;
        let target = if self.thumb {
            // The offset is relative to the word-aligned PC.
            target.wrapping_sub(self.pc_value() & 3)
        } else {
            target & !1
        };
        Some(Op::Branch {
            target,
            thumb: !self.thumb,
            link: Some(self.link(4)),
        })
    }

    fn suffix_offset(&self) -> Option<u32> {
        match self.insn.operands.first()? {
            Operand::Imm(imm) => Some(imm.value as u32),
            _ => None,
        }
    }

    fn branch_link_suffix(&self, exchange: bool) -> Option<Op> {
        Some(Op::BranchLinkSuffix {
            offset: self.suffix_offset()?,
            link: self.pc.wrapping_add(2) | 1,
            exchange,
        })
    }

    fn compare_branch(&self, nonzero: bool) -> Option<Op> {
        Some(Op::CompareBranch {
            rn: self.field(0, 3) as u8,
            nonzero,
            target: self.branch_target()?,
        })
    }

    /// MRS. The CPSR reads without the instruction set and the state of an IT
    /// block, which the region state does not keep.
    fn read_status(&self) -> Option<Op> {
        let (rd, is_saved) = if self.thumb {
            (self.field(8, 4), self.bit(20))
        } else {
            (self.field(12, 4), self.bit(22))
        };
        let rd = core_register(rd)?;
        if is_saved {
            let readable = self.config.saved_status?.readable;
            return Some(Op::ReadSavedStatus { rd, readable });
        }
        Some(Op::ReadStatus { rd })
    }

    /// MSR. The control and extension fields of the CPSR select the mode, the
    /// interrupt masks and the data endianness.
    fn write_status(&self) -> Option<Op> {
        let (is_saved, fields, source) = if self.thumb {
            (
                self.bit(20),
                self.field(8, 4),
                self.source(self.field(16, 4)),
            )
        } else if self.bit(25) {
            let value = self.field(0, 8).rotate_right(self.field(8, 4) * 2);
            (self.bit(22), self.field(16, 4), Value::Const(value))
        } else {
            (
                self.bit(22),
                self.field(16, 4),
                self.source(self.field(0, 4)),
            )
        };
        if is_saved {
            let selected = (0..4)
                .filter(|byte| fields >> byte & 1 != 0)
                .fold(0, |bits, byte| bits | 0xff << (byte * 8));
            let mask = self.config.saved_status?.writable & selected;
            return Some(Op::WriteSavedStatus { source, mask });
        }

        let RegionConfig {
            profile,
            privileged,
            ..
        } = self.config;
        let [writes_control, writes_extension, writes_status, nzcvq] =
            [0, 1, 2, 3].map(|bit| fields >> bit & 1 != 0);
        let has_plain_fields = (!writes_status || self.config.plain_status)
            && (!nzcvq || profile.has_edsp())
            && !(writes_control && self.config.hypervisor);
        if !has_plain_fields {
            return None;
        }
        let ge = writes_status && profile.has_v6_media();
        let (mut masks, mut fixed) = (0, 0);
        if writes_extension && profile.has_v6_media() {
            fixed |= STATUS_E;
            masks |= if *privileged { STATUS_A } else { 0 };
        }
        if writes_control && *privileged {
            fixed |= STATUS_MODE;
            masks |= STATUS_I | STATUS_F;
        }
        Some(if masks | fixed == 0 {
            Op::WriteFlags { source, nzcvq, ge }
        } else {
            Op::WriteStatus {
                source,
                nzcvq,
                ge,
                masks,
                fixed,
            }
        })
    }

    /// SETEND. The runtime executes it if it changes CPSR.E, because the
    /// region is compiled for one byte order, and goes on in a region for the
    /// other one.
    fn select_data_order(&self) -> Op {
        let is_big_endian = self.bit(if self.thumb { 3 } else { 9 });
        Op::WriteStatus {
            source: Value::Const(if is_big_endian { STATUS_E } else { 0 }),
            nzcvq: false,
            ge: false,
            masks: 0,
            fixed: STATUS_E,
        }
    }

    /// CPS, which has no effect in User mode.
    fn change_masks(&self) -> Option<Op> {
        if !self.config.privileged {
            return Some(Op::Nop);
        }
        let (operation, selected, writes_mode) = if !self.thumb {
            (self.field(18, 2), self.field(6, 3), self.bit(17))
        } else if self.insn.size == 2 {
            (0b10 | self.field(4, 1), self.field(0, 3), false)
        } else {
            (self.field(9, 2), self.field(5, 3), self.bit(8))
        };
        if writes_mode && self.config.hypervisor {
            return None;
        }
        // The fields are in the order of the CPSR: A, I, F.
        let selected = selected * STATUS_F;
        let masks = if operation & 0b10 != 0 { selected } else { 0 };
        let values = if operation == 0b11 { masks } else { 0 };
        let (mode, fixed) = if writes_mode {
            (self.field(0, 5), STATUS_MODE)
        } else {
            (0, 0)
        };
        Some(Op::WriteStatus {
            source: Value::Const(values | mode),
            nzcvq: false,
            ge: false,
            masks,
            fixed,
        })
    }

    /// MRC or MCR p15, 0, Rt, c13, c0 with opcode 2, 3 or 4. The access rules
    /// are part of the admission.
    fn transfer_thread_id(&self) -> Option<Op> {
        const READS: u32 = 1 << 20;

        if self.config.profile.is_pre_v6() {
            return None;
        }
        let which = match self.raw & 0x0fff_0fff & !READS {
            0x0e0d_0f50 => ThreadId::ReadWrite,
            0x0e0d_0f70 => ThreadId::ReadOnly,
            0x0e0d_0f90 => ThreadId::Privileged,
            _ => return None,
        };
        let rt = core_register(self.field(12, 4))?;
        Some(if self.raw & READS != 0 {
            Op::ReadThreadId { rd: rt, which }
        } else {
            Op::WriteThreadId { rt, which }
        })
    }

    /// MRC p15, 0, Rt, c1, c0, 0. Linux compares the register with the value
    /// that it wants for each system call. Cores before ARMv6 have read-only
    /// bits that differ between them.
    fn read_system_control(&self) -> Option<Op> {
        let is_read = self.raw & 0x0fff_0fff == 0x0e11_0f10;
        if !is_read || self.config.profile.is_pre_v6() {
            return None;
        }
        core_register(self.field(12, 4)).map(|rd| Op::ReadSystemControl { rd })
    }

    /// ISB. The instructions after it are those that other CPUs and devices
    /// have written before (ARM DDI 0406C.d, A3.5.4), which only the runtime
    /// can find out. Stores of this CPU leave native code when they change
    /// compiled code.
    fn synchronize_context(&self) -> Option<Op> {
        (!self.config.foreign_code_changes).then_some(Op::Barrier)
    }

    /// Invalidation of the instruction cache on a core before ARMv6. These
    /// cores have no ISB, so this takes its place in front of new code.
    fn invalidate_instruction_cache(&self) -> Option<Op> {
        (!self.config.foreign_code_changes).then_some(Op::Nop)
    }

    /// MCR p15, 0, Rt, c7, cm, op2: the barriers and cache maintenance. The
    /// interpreter has no caches, so maintenance does nothing.
    fn maintain_cache(&self) -> Option<Op> {
        if self.raw & 0x00ff_0f10 != 0x0007_0f10 {
            return None;
        }
        let is_pre_v6 = self.config.profile.is_pre_v6();
        match (self.field(0, 4), self.field(5, 3)) {
            // Wait for interrupt.
            (0, 4) => None,
            // CP15DSB, CP15ISB and CP15DMB.
            (10, 4) => Some(Op::Barrier),
            (5, 4) => self.synchronize_context(),
            (10, 5) if !is_pre_v6 => Some(Op::Barrier),
            (5 | 7, 0..=2) if is_pre_v6 => self.invalidate_instruction_cache(),
            // The operations of the cores before ARMv6. Others are undefined.
            (0, 0) | (5, 0..=2 | 6) | (6 | 7, 0..=2) | (10, 1 | 2) | (13, 1) | (14, 1 | 2) => {
                Some(Op::Nop)
            }
            _ => (!is_pre_v6).then_some(Op::Nop),
        }
    }
}
