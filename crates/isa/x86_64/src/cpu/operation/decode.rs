//! Selection of an [`Operation`] by the encoding of its instruction.

use rax_model_x86_64::apx::rex2_reserved_opcode_len;
use rax_smir::lift::x86_64::{X87Form, x87_form};

use super::Operation;
use crate::cpu::{DecodeCacheEntry, X86_64Vcpu};
use crate::decode::forms::legacy::prefix_is_reserved;
use crate::decode::{
    InsnContext, MemoryOperand, Operand, StateTransfer, group_15_memory_is_reserved,
};
use crate::execute::control::{FarPointer, FarTransfer};
use crate::execute::data::{
    FrameSize, consume_evex_prefix, frame_op_size, has_evex_prefix, segment_load_target,
    segment_source_size, stack_op_size,
};
use crate::execute::io::{Port, StringPort, ax_eax_size};
use crate::execute::system::{
    DescriptorTableRegister, SystemSelector, X86SegmentLoadTarget, X86SelectorQueryAccess,
    X86SelectorVerifyAccess, control_register_exists, has_selector_instructions,
    parse_register_move,
};

const REPNE: Option<u8> = Some(0xF2);
const REPE: Option<u8> = Some(0xF3);

/// The state of the decoder behind the prefixes and the opcode of `entry`, or in
/// front of the opcode if REX2 selects the map of 0F.
fn context(entry: &DecodeCacheEntry) -> InsnContext {
    let has_opcode_byte = !entry.rex2.is_some_and(|rex2| rex2.m);
    InsnContext {
        bytes: entry.bytes,
        bytes_len: entry.bytes_len,
        cursor: entry.cursor + usize::from(has_opcode_byte),
        rex: entry.rex,
        rex2: entry.rex2,
        operand_size_override: entry.operand_size_override,
        address_size_override: entry.address_size_override,
        rep_prefix: entry.rep_prefix,
        op_size: entry.op_size,
        rip_relative_offset: 0,
        segment_override: entry.segment_override,
        evex: None,
        opcode: entry.opcode,
        has_lock: entry.has_lock,
        aligned_operand: false,
        narrow_address: None,
        boundary_gp: false,
        boundary_fault: None,
    }
}

/// Whether the interpreter raises #UD because of LOCK, REX or REX2. No operation
/// accepts LOCK.
fn has_reserved_prefix(cpu: &X86_64Vcpu, ctx: &InsnContext) -> bool {
    let Some(rex2) = ctx.rex2 else {
        return ctx.has_lock;
    };
    let bytes = &ctx.bytes[..ctx.bytes_len];
    let (opcode, following) = if rex2.m {
        (
            bytes.get(ctx.cursor).copied(),
            bytes.get(ctx.cursor + 1).copied(),
        )
    } else {
        (Some(ctx.opcode), None)
    };
    let is_reserved =
        opcode.is_none_or(|opcode| rex2_reserved_opcode_len(rex2.m, opcode, following).is_some());
    ctx.has_lock || ctx.rex.is_some() || !cpu.apx_enabled() || is_reserved
}

/// The memory operand of a ModRM byte. `None` if it names a register.
fn memory(cpu: &X86_64Vcpu, ctx: &mut InsnContext) -> Option<(u8, MemoryOperand)> {
    match ctx.parse_modrm(cpu).ok()? {
        (register, Operand::Memory(operand)) => Some((register, operand)),
        (_, Operand::Register(_)) => None,
    }
}

/// Bits 5 to 3 of the ModRM byte at the cursor, which select an instruction.
fn group(ctx: &InsnContext) -> Option<u8> {
    Some(ctx.peek_u8().ok()? >> 3 & 7)
}

impl Operation {
    /// The operation of the instruction `entry` in the current mode, and the
    /// length of the instruction. `None` for an instruction that always raises
    /// #UD, or that native code completes by itself.
    pub(in crate::cpu) fn decode(
        cpu: &X86_64Vcpu,
        entry: &DecodeCacheEntry,
    ) -> Option<(Self, u64)> {
        let mut ctx = context(entry);
        if has_reserved_prefix(cpu, &ctx) {
            return None;
        }
        let operation = match entry.opcode {
            0x0F => Self::decode_two_byte(cpu, &mut ctx),
            0x62 if has_evex_prefix(cpu, &ctx) => Self::decode_extended(cpu, &mut ctx),
            opcode if cpu.sregs.cs.l => Self::decode_one_byte(cpu, &mut ctx, opcode),
            opcode => Self::decode_legacy(cpu, &mut ctx, opcode)
                .or_else(|| Self::decode_one_byte(cpu, &mut ctx, opcode)),
        }?;
        Some((operation, ctx.cursor as u64))
    }

    /// An instruction that 64-bit mode does not have.
    fn decode_legacy(cpu: &X86_64Vcpu, ctx: &mut InsnContext, opcode: u8) -> Option<Self> {
        let op_size = ctx.op_size;
        Some(match opcode {
            0x07 | 0x17 | 0x1F => Self::PopSegment {
                target: segment_load_target(opcode >> 3)?,
                op_size: stack_op_size(cpu, ctx),
            },
            0x62 => {
                let (register, bounds) = memory(cpu, ctx)?;
                Self::CheckBounds {
                    register,
                    bounds,
                    op_size,
                }
            }
            0x63 if !cpu.has_real_mode_segments() => {
                let (register, operand) = ctx.parse_modrm(cpu).ok()?;
                Self::AdjustPrivilegeLevel { register, operand }
            }
            0x9A | 0xEA => Self::TransferFar {
                transfer: if opcode == 0x9A {
                    FarTransfer::Call
                } else {
                    FarTransfer::Jump
                },
                pointer: FarPointer::parse_immediate(ctx).ok()?,
                offset_size: op_size,
            },
            // The register form is a VEX prefix.
            0xC4 | 0xC5 if ctx.peek_u8().ok()? < 0xC0 => {
                let target = if opcode == 0xC4 {
                    X86SegmentLoadTarget::Es
                } else {
                    X86SegmentLoadTarget::Ds
                };
                Self::decode_far_pointer(cpu, ctx, target)?
            }
            0xCE => Self::InterruptOnOverflow,
            _ => return None,
        })
    }

    fn decode_far_pointer(
        cpu: &X86_64Vcpu,
        ctx: &mut InsnContext,
        target: X86SegmentLoadTarget,
    ) -> Option<Self> {
        let (register, source) = memory(cpu, ctx)?;
        Some(Self::LoadFarPointer {
            target,
            register,
            source,
            op_size: ctx.op_size,
        })
    }

    fn decode_one_byte(cpu: &X86_64Vcpu, ctx: &mut InsnContext, opcode: u8) -> Option<Self> {
        let op_size = ctx.op_size;
        let data_size = if opcode & 1 == 0 {
            1
        } else {
            ax_eax_size(op_size)
        };
        Some(match opcode {
            0x6C | 0x6D => Self::StringInput(StringPort::new(cpu, ctx, data_size)),
            0x6E | 0x6F => Self::StringOutput(StringPort::new(cpu, ctx, data_size)),
            0x8E => {
                let target = segment_load_target(group(ctx)?)?;
                let (_, source) = ctx.parse_modrm(cpu).ok()?;
                Self::MoveToSegment {
                    target,
                    source,
                    size: segment_source_size(ctx),
                }
            }
            0xC8 => Self::EnterFrame(FrameSize {
                bytes: ctx.consume_u16().ok()?,
                nesting_level: ctx.consume_u8().ok()? & 0x1F,
                op_size: frame_op_size(cpu, ctx),
            }),
            0xCA => Self::ReturnFar {
                op_size,
                pop_bytes: ctx.consume_u16().ok()?,
            },
            0xCB => Self::ReturnFar {
                op_size,
                pop_bytes: 0,
            },
            0xCC => Self::Breakpoint,
            0xCD => Self::Interrupt {
                vector: ctx.consume_u8().ok()?,
            },
            0xCF => Self::ReturnFromInterrupt { op_size },
            0xD8..=0xDF => {
                let modrm = ctx.consume_u8().ok()?;
                // The operand size selects the format of an image in memory.
                let form = x87_form(opcode, false, modrm, false);
                if modrm < 0xC0 || form == X87Form::Invalid {
                    return None;
                }
                Self::X87 {
                    encoding: [opcode, modrm],
                    form,
                }
            }
            0xE4..=0xE7 | 0xEC..=0xEF => {
                let port = if opcode < 0xE8 {
                    Port::Immediate(ctx.consume_u8().ok()?)
                } else {
                    Port::Dx
                };
                let size = data_size;
                if opcode & 2 == 0 {
                    Self::Input { port, size }
                } else {
                    Self::Output { port, size }
                }
            }
            0xF1 => Self::DebugTrap,
            0xFF => {
                let transfer = match group(ctx)? {
                    3 => FarTransfer::Call,
                    5 => FarTransfer::Jump,
                    _ => return None,
                };
                let (_, pointer) = memory(cpu, ctx)?;
                Self::TransferFar {
                    transfer,
                    pointer: FarPointer::Memory(pointer),
                    offset_size: op_size,
                }
            }
            _ => return None,
        })
    }

    fn decode_two_byte(cpu: &X86_64Vcpu, ctx: &mut InsnContext) -> Option<Self> {
        let opcode = ctx.consume_u8().ok()?;
        if prefix_is_reserved(1, opcode, ctx.operand_size_override, ctx.rep_prefix) {
            return None;
        }
        let op_size = ctx.op_size;
        Some(match opcode {
            0x00 if has_selector_instructions(cpu) => Self::decode_group_6(cpu, ctx)?,
            0x01 => Self::decode_group_7(cpu, ctx)?,
            0x02 | 0x03 if has_selector_instructions(cpu) => {
                let (register, source) = ctx.parse_modrm(cpu).ok()?;
                Self::QuerySelector {
                    access: if opcode == 0x02 {
                        X86SelectorQueryAccess::AccessRights
                    } else {
                        X86SelectorQueryAccess::Limit
                    },
                    register,
                    source,
                    op_size,
                }
            }
            0x05 => Self::SystemCall,
            0x06 => Self::ClearTaskSwitched,
            0x07 => Self::SystemReturn {
                is_64: ctx.any_rex_w(),
            },
            0x08 | 0x09 => Self::MaintainCaches,
            0x20..=0x23 => {
                let (system, register) = parse_register_move(ctx).ok()?;
                let is_control = opcode & 1 == 0;
                let exists = if is_control {
                    control_register_exists(cpu, system)
                } else {
                    system < 8
                };
                match (opcode, system) {
                    _ if !exists => return None,
                    (0x20, control) => Self::ReadControl { control, register },
                    (0x21, debug) => Self::ReadDebug { debug, register },
                    (0x22, control) => Self::WriteControl { control, register },
                    (_, debug) => Self::WriteDebug { debug, register },
                }
            }
            0x30 => Self::WriteModelSpecific,
            0x31 => Self::ReadTimeStamp {
                reads_processor: false,
            },
            0x32 => Self::ReadModelSpecific,
            0x33 if ctx.rex2.is_none() => Self::ReadPerformanceCounter,
            0x34 => Self::SystemEnter,
            0x35 => Self::SystemExit { is_64: ctx.rex_w() },
            0x38 => {
                let is_invpcid = ctx.consume_u8().ok()? == 0x82 && ctx.operand_size_override;
                if !is_invpcid
                    || ctx.rex2.is_some()
                    || prefix_is_reserved(2, 0x82, true, ctx.rep_prefix)
                {
                    return None;
                }
                Self::decode_context_invalidation(cpu, ctx)?
            }
            0xA1 | 0xA9 => Self::PopSegment {
                target: segment_load_target(opcode >> 3 & 7)?,
                op_size: stack_op_size(cpu, ctx),
            },
            0xA2 => Self::Identify,
            0xAE => Self::decode_group_15(cpu, ctx)?,
            0xB2 => Self::decode_far_pointer(cpu, ctx, X86SegmentLoadTarget::Ss)?,
            0xB4 => Self::decode_far_pointer(cpu, ctx, X86SegmentLoadTarget::Fs)?,
            0xB5 => Self::decode_far_pointer(cpu, ctx, X86SegmentLoadTarget::Gs)?,
            0xC7 => Self::decode_group_9(cpu, ctx)?,
            _ => return None,
        })
    }

    fn decode_group_6(cpu: &X86_64Vcpu, ctx: &mut InsnContext) -> Option<Self> {
        let group = group(ctx)?;
        let (_, operand) = ctx.parse_modrm(cpu).ok()?;
        let selector = if group & 1 == 0 {
            SystemSelector::LocalDescriptorTable
        } else {
            SystemSelector::Task
        };
        Some(match group {
            0 | 1 => Self::StoreSystemSelector {
                selector,
                destination: operand,
                op_size: ctx.op_size,
            },
            2 | 3 => Self::LoadSystemSelector {
                selector,
                source: operand,
            },
            4 | 5 => Self::VerifySelector {
                access: if group == 4 {
                    X86SelectorVerifyAccess::Read
                } else {
                    X86SelectorVerifyAccess::Write
                },
                source: operand,
            },
            _ => return None,
        })
    }

    fn decode_group_7(cpu: &X86_64Vcpu, ctx: &mut InsnContext) -> Option<Self> {
        let modrm = ctx.peek_u8().ok()?;
        let group = group(ctx)?;
        let table = if group & 1 == 0 {
            DescriptorTableRegister::Global
        } else {
            DescriptorTableRegister::Interrupt
        };
        let (_, operand) = ctx.parse_modrm(cpu).ok()?;
        Some(match (group, operand) {
            (0 | 1, Operand::Memory(destination)) => {
                Self::StoreDescriptorTable { table, destination }
            }
            (2 | 3, Operand::Memory(source)) => Self::LoadDescriptorTable {
                table,
                source,
                op_size: ctx.op_size,
            },
            (4, destination) => Self::StoreStatusWord {
                destination,
                op_size: ctx.op_size,
            },
            (6, source) => Self::LoadStatusWord { source },
            (7, Operand::Memory(page)) => Self::InvalidatePage(page),
            (_, Operand::Register(_)) => match modrm {
                0xD0 => Self::ReadExtendedControl,
                0xD1 => Self::WriteExtendedControl,
                0xD5 => Self::EndTransaction,
                // F2 and F3 select instructions of other extensions.
                0xE8 if ctx.rep_prefix.is_none() => Self::Serialize,
                0xF9 => Self::ReadTimeStamp {
                    reads_processor: true,
                },
                _ => return None,
            },
            _ => return None,
        })
    }

    fn decode_group_9(cpu: &X86_64Vcpu, ctx: &mut InsnContext) -> Option<Self> {
        let group = group(ctx)?;
        let (_, operand) = ctx.parse_modrm(cpu).ok()?;
        match operand {
            Operand::Memory(area) => Some(Self::TransferState {
                transfer: StateTransfer::in_group_9(ctx, group)?,
                area,
                wide_pointers: ctx.any_rex_w(),
            }),
            // F3 selects SENDUIPI and RDPID.
            Operand::Register(register) if group >= 6 && ctx.rep_prefix != REPE => {
                Some(Self::ReadRandom {
                    is_seed: group == 7,
                    register,
                    op_size: ctx.op_size,
                })
            }
            Operand::Register(_) => None,
        }
    }

    fn decode_group_15(cpu: &X86_64Vcpu, ctx: &mut InsnContext) -> Option<Self> {
        let group = group(ctx)?;
        let (_, operand) = ctx.parse_modrm(cpu).ok()?;
        match operand {
            Operand::Register(control) if group == 6 => match ctx.rep_prefix {
                REPE => Some(Self::MonitorAddress(MemoryOperand::at_register(
                    cpu, ctx, control,
                ))),
                REPNE => Some(Self::WaitForDeadline { control }),
                // Without a prefix it is MFENCE.
                _ => ctx
                    .operand_size_override
                    .then_some(Self::WaitForDeadline { control }),
            },
            Operand::Register(_) => None,
            Operand::Memory(_) if group_15_memory_is_reserved(ctx, group) => None,
            Operand::Memory(operand) => match StateTransfer::in_group_15(ctx, group) {
                Some(transfer) => Some(Self::TransferState {
                    transfer,
                    area: operand,
                    wide_pointers: ctx.any_rex_w(),
                }),
                None => (group >= 6).then_some(Self::FlushCacheLine(operand)),
            },
        }
    }

    fn decode_context_invalidation(cpu: &X86_64Vcpu, ctx: &mut InsnContext) -> Option<Self> {
        let (register, descriptor) = memory(cpu, ctx)?;
        Some(Self::InvalidateProcessContext {
            register,
            descriptor,
        })
    }

    /// An instruction with an EVEX prefix: INVPCID of APX.
    fn decode_extended(cpu: &X86_64Vcpu, ctx: &mut InsnContext) -> Option<Self> {
        if !cpu.apx_enabled() || !consume_evex_prefix(cpu, ctx).ok()? {
            return None;
        }
        let is_invpcid = ctx.evex.is_some_and(|evex| {
            evex.mm == 4
                && evex.pp == 2
                && !(evex.nd || evex.nf || evex.z)
                && evex.ll == 0
                && evex.aaa == 0
                && evex.vvvv == 0xF
                && evex.v_prime
        });
        if !is_invpcid || ctx.consume_u8().ok()? != 0xF2 {
            return None;
        }
        Self::decode_context_invalidation(cpu, ctx)
    }
}
