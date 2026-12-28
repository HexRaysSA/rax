//! Operand and effect rules for system operations.

use super::*;

impl OpKind {
    pub(super) fn system_contract(&self, query: Query<'_>) -> Contract {
        match self {
            Self::SetAC { .. }
            | Self::X86RequireApx
            | Self::X86RequireSse4a
            | Self::X86RequireTbm
            | Self::X86RequireXop
            | Self::X86Cli { .. }
            | Self::X86Sti { .. }
            | Self::X86Clts
            | Self::X86CacheMaintenance { .. } => {
                query.native(|| true, |_| {}, |_| {}).observable()
            }
            Self::X86Sse4aBitfield {
                dst,
                source,
                length,
                index,
                ..
            } => query.native(
                || matches!((length, index), (None, None) | (Some(0..=63), Some(0..=63))),
                |out| out.extend([*dst, *source]),
                |out| out.push(*dst),
            ),
            Self::X86Sse4aMovntStore { src, addr, width } => query
                .portable(
                    || address(addr) && matches!(width, MemWidth::B4 | MemWidth::B8),
                    |out| {
                        out.push(*src);
                        out.extend(addr.registers());
                    },
                    |_| {},
                )
                .memory(Memory::Write),
            Self::X86XTest => query
                .portable(|| true, |_| {}, |_| {})
                .writes(FlagSet::ALL_X86)
                .observable()
                .exit_if(false),
            Self::X86LoadMxcsr { addr, .. } | Self::X86FxRstor { addr, .. } => query
                .portable(|| address(addr), |out| out.extend(addr.registers()), |_| {})
                .memory(Memory::Read)
                .exit_if(true),
            Self::X86StoreMxcsr { addr, .. } | Self::X86FxSave { addr, .. } => query
                .portable(|| address(addr), |out| out.extend(addr.registers()), |_| {})
                .memory(Memory::Write)
                .exit_if(true),
            Self::X86X87Control { kind, addr } => query
                .rule(
                    self.x86_x87_state_jit_shape_valid(),
                    || x87_control(*kind, addr),
                    |out| {
                        if let Some(addr) = addr {
                            out.extend(addr.registers());
                        }
                    },
                    |out| {
                        if *kind == X86X87ControlKind::StoreStatusAx {
                            out.push(VReg::Arch(ArchReg::X86(X86Reg::Rax)));
                        }
                    },
                )
                .memory(x87_control_access(*kind, addr.is_some()))
                .observable_if(x87_observable(*kind))
                .exit_if(true),
            Self::X86X87Data {
                kind,
                addr,
                st,
                fop,
            } => query
                .rule(
                    self.x86_x87_state_jit_shape_valid(),
                    || x87_data(*kind, addr) && *st < 8 && *fop <= 0x7ff,
                    |out| {
                        if let Some(addr) = addr {
                            out.extend(addr.registers());
                        }
                    },
                    |_| {},
                )
                .memory(x87_data_access(*kind, addr.is_some()))
                .reads(if let X86X87DataKind::ConditionalMove(cond) = kind {
                    FlagState::required_flags(*cond)
                } else {
                    FlagSet::EMPTY
                })
                .x87_flags(*kind)
                .observable()
                .exit_if(true),
            Self::X86XSave {
                addr,
                kind,
                src_low,
                src_high,
                ..
            } => query
                .portable(
                    || address(addr),
                    |out| {
                        out.extend(addr.registers());
                        out.extend([*src_low, *src_high]);
                    },
                    |_| {},
                )
                .memory(Memory::from_access(
                    matches!(kind, X86XSaveKind::XSave | X86XSaveKind::XSaveOpt),
                    true,
                ))
                .observable()
                .exit_if(true),
            Self::X86XRstor {
                addr,
                src_low,
                src_high,
                ..
            } => query
                .portable(
                    || address(addr),
                    |out| {
                        out.extend(addr.registers());
                        out.extend([*src_low, *src_high]);
                    },
                    |_| {},
                )
                .memory(Memory::Read)
                .exit_if(true),
            Self::X86Cmpxchg8b16b {
                addr,
                compare_lo,
                compare_hi,
                new_lo,
                new_hi,
                dst_lo,
                dst_hi,
                ..
            } => query
                .portable(
                    || address(addr),
                    |out| {
                        out.extend(addr.registers());
                        out.extend([*compare_lo, *compare_hi, *new_lo, *new_hi]);
                    },
                    |out| out.extend([*dst_lo, *dst_hi]),
                )
                .memory(Memory::ReadWrite)
                .writes(FlagSet::ZF)
                .exit_if(true),
            Self::X86Opmask(op) => query
                .portable(
                    || opmask(op),
                    |out| out.extend(op.source_vregs()),
                    |out| out.extend(op.dests()),
                )
                .memory(Memory::from_access(op.reads_memory(), op.writes_memory()))
                .writes(when(op.is_test(), FlagSet::ALL_X86)),
            Self::X86Random { dst, width, .. } => query
                .native(
                    || integer(*dst) && word(width),
                    |_| {},
                    |out| out.push(*dst),
                )
                .writes(FlagSet::ALL_X86)
                .observable(),
            Self::X86ReadPid { dst } => query.native(|| true, |_| {}, |out| out.push(*dst)),
            Self::X86XGetBv {
                dst_low,
                dst_high,
                selector,
            } => query
                .native(
                    || true,
                    |out| out.push(*selector),
                    |out| out.extend([*dst_low, *dst_high]),
                )
                .observable(),
            Self::X86XSetBv {
                selector,
                src_low,
                src_high,
            } => query
                .native(
                    || true,
                    |out| out.extend([*selector, *src_low, *src_high]),
                    |_| {},
                )
                .observable(),
            Self::X86Enter(op) => query
                .portable(
                    || word(&op.width) && op.nesting_level < 32,
                    |out| {
                        out.push(VReg::Arch(ArchReg::X86(X86Reg::Rsp)));
                        out.push(VReg::Arch(ArchReg::X86(X86Reg::Rbp)));
                    },
                    |out| {
                        out.extend([
                            VReg::Arch(ArchReg::X86(X86Reg::Rsp)),
                            VReg::Arch(ArchReg::X86(X86Reg::Rbp)),
                        ])
                    },
                )
                .memory(Memory::ReadWrite)
                .exit_if(true),
            Self::X86StackFlags(op) => query
                .portable(
                    || word(&op.width),
                    |out| out.push(VReg::Arch(ArchReg::X86(X86Reg::Rsp))),
                    |out| out.push(VReg::Arch(ArchReg::X86(X86Reg::Rsp))),
                )
                .memory(if op.kind == X86StackFlagsKind::Push {
                    Memory::Write
                } else {
                    Memory::Read
                })
                .reads(FlagSet::ALL_X86)
                .may_write(when(op.kind == X86StackFlagsKind::Pop, FlagSet::ALL_X86))
                .observable()
                .exit_if(true),
            Self::X86Leave(..) => query
                .portable(
                    || true,
                    |out| out.push(VReg::Arch(ArchReg::X86(X86Reg::Rbp))),
                    |out| {
                        out.extend([
                            VReg::Arch(ArchReg::X86(X86Reg::Rsp)),
                            VReg::Arch(ArchReg::X86(X86Reg::Rbp)),
                        ])
                    },
                )
                .memory(Memory::Read)
                .exit_if(true),
            Self::X86Msr(op) => query
                .native(
                    || true,
                    |out| {
                        out.push(op.ecx);
                        if op.write {
                            out.extend([op.eax, op.edx]);
                        }
                    },
                    |out| {
                        if op.write {
                            {}
                        } else {
                            out.extend([op.eax, op.edx])
                        }
                    },
                )
                .observable(),
            Self::X86ReadControl { dst, .. } | Self::X86ReadDebug { dst, .. } => query
                .native(|| true, |_| {}, |out| out.push(*dst))
                .observable(),
            Self::X86Smsw(op) => query
                .native(
                    || match &op.target {
                        X86SmswTarget::Register { width, .. } => word(width),
                        X86SmswTarget::Memory { addr } => address(addr),
                    },
                    |out| match op {
                        X86SmswOp {
                            target: X86SmswTarget::Memory { addr },
                            ..
                        } => out.extend(addr.registers()),
                        X86SmswOp {
                            target: X86SmswTarget::Register { .. },
                            ..
                        } => {}
                    },
                    |out| match op {
                        X86SmswOp {
                            target: X86SmswTarget::Register { dst, .. },
                            ..
                        } => out.push(*dst),
                        X86SmswOp {
                            target: X86SmswTarget::Memory { .. },
                            ..
                        } => {}
                    },
                )
                .memory(Memory::from_access(
                    false,
                    matches!(op.target, X86SmswTarget::Memory { .. }),
                ))
                .observable()
                .exit_if(true),
            Self::X86SystemSelectorStore(op) => query
                .native(
                    || match &op.target {
                        X86SystemSelectorTarget::Register { width, .. } => word(width),
                        X86SystemSelectorTarget::Memory { addr } => address(addr),
                        X86SystemSelectorTarget::Stack { width, .. } => {
                            matches!(width, MemWidth::B2 | MemWidth::B8)
                        }
                    },
                    |out| match op {
                        X86SystemSelectorStoreOp {
                            target: X86SystemSelectorTarget::Memory { addr },
                            ..
                        } => out.extend(addr.registers()),
                        X86SystemSelectorStoreOp {
                            target: X86SystemSelectorTarget::Stack { stack_pointer, .. },
                            ..
                        } => out.push(*stack_pointer),
                        X86SystemSelectorStoreOp {
                            target: X86SystemSelectorTarget::Register { .. },
                            ..
                        } => {}
                    },
                    |out| match op {
                        X86SystemSelectorStoreOp {
                            target: X86SystemSelectorTarget::Register { dst, .. },
                            ..
                        } => out.push(*dst),
                        X86SystemSelectorStoreOp {
                            target: X86SystemSelectorTarget::Stack { stack_pointer, .. },
                            ..
                        } => out.push(*stack_pointer),
                        X86SystemSelectorStoreOp {
                            target: X86SystemSelectorTarget::Memory { .. },
                            ..
                        } => {}
                    },
                )
                .memory(Memory::from_access(
                    false,
                    matches!(
                        op.target,
                        X86SystemSelectorTarget::Memory { .. }
                            | X86SystemSelectorTarget::Stack { .. }
                    ),
                ))
                .observable()
                .exit_if(true),
            Self::X86SystemSelectorLoad(op) => query
                .native(
                    || match &op.source {
                        X86SystemSelectorSource::Register { .. } => true,
                        X86SystemSelectorSource::Memory { addr, width, .. } => {
                            address(addr) && matches!(width, MemWidth::B2 | MemWidth::B8)
                        }
                        X86SystemSelectorSource::FarPointer {
                            addr, offset_width, ..
                        } => address(addr) && word(offset_width),
                        X86SystemSelectorSource::Stack { width, .. } => {
                            matches!(width, MemWidth::B2 | MemWidth::B8)
                        }
                    },
                    |out| match op {
                        X86SystemSelectorLoadOp {
                            source: X86SystemSelectorSource::Register { src },
                            ..
                        } => out.push(*src),
                        X86SystemSelectorLoadOp {
                            source: X86SystemSelectorSource::Memory { addr, .. },
                            ..
                        } => out.extend(addr.registers()),
                        X86SystemSelectorLoadOp {
                            source: X86SystemSelectorSource::Stack { stack_pointer, .. },
                            ..
                        } => out.push(*stack_pointer),
                        X86SystemSelectorLoadOp {
                            source:
                                X86SystemSelectorSource::FarPointer {
                                    addr,
                                    dst,
                                    offset_width,
                                    ..
                                },
                            ..
                        } => {
                            out.extend(addr.registers());
                            if *offset_width == OpWidth::W16 {
                                out.push(*dst);
                            }
                        }
                    },
                    |out| match op {
                        X86SystemSelectorLoadOp {
                            source: X86SystemSelectorSource::Stack { stack_pointer, .. },
                            ..
                        } => out.push(*stack_pointer),
                        X86SystemSelectorLoadOp {
                            source: X86SystemSelectorSource::FarPointer { dst, .. },
                            ..
                        } => out.push(*dst),
                        _ => {}
                    },
                )
                .memory(Memory::from_access(
                    true,
                    matches!(
                        op.selector,
                        X86SystemSelector::Tr
                            | X86SystemSelector::Es
                            | X86SystemSelector::Ss
                            | X86SystemSelector::Ds
                            | X86SystemSelector::Fs
                            | X86SystemSelector::Gs
                    ),
                ))
                .observable()
                .exit_if(true),
            Self::X86SelectorVerify(op) => query
                .native(
                    || match &op.source {
                        X86SelectorVerifySource::Register { .. } => true,
                        X86SelectorVerifySource::Memory { addr, .. } => address(addr),
                    },
                    |out| match op {
                        X86SelectorVerifyOp {
                            source: X86SelectorVerifySource::Register { src },
                            ..
                        } => out.push(*src),
                        X86SelectorVerifyOp {
                            source: X86SelectorVerifySource::Memory { addr, .. },
                            ..
                        } => out.extend(addr.registers()),
                    },
                    |_| {},
                )
                .memory(Memory::Read)
                .writes(FlagSet::ZF)
                .exit_if(true),
            Self::X86SelectorQuery(op) => query
                .native(
                    || {
                        word(&op.width)
                            && match &op.source {
                                X86SelectorQuerySource::Register { .. } => true,
                                X86SelectorQuerySource::Memory { addr, .. } => address(addr),
                            }
                    },
                    |out| match op {
                        X86SelectorQueryOp {
                            dst,
                            source: X86SelectorQuerySource::Register { src },
                            ..
                        } => out.extend([*dst, *src]),
                        X86SelectorQueryOp {
                            dst,
                            source: X86SelectorQuerySource::Memory { addr, .. },
                            ..
                        } => {
                            out.push(*dst);
                            out.extend(addr.registers());
                        }
                    },
                    |out| out.push(op.dst),
                )
                .memory(Memory::Read)
                .writes(FlagSet::ZF)
                .exit_if(true),
            Self::X86FarJump(op) => query
                .native(
                    || word(&op.offset_width) && address(&op.addr),
                    |out| out.extend(op.addr.registers()),
                    |out| out.push(op.target),
                )
                .memory(Memory::ReadWrite)
                .exit_if(true),
            Self::X86FarCall(op) => query
                .native(
                    || word(&op.offset_width) && address(&op.addr),
                    |out| out.extend(op.addr.registers()),
                    |out| out.push(op.target),
                )
                .memory(Memory::ReadWrite)
                .exit_if(true),
            Self::X86FarReturn(op) => query
                .native(|| word(&op.offset_width), |_| {}, |out| out.push(op.target))
                .memory(Memory::ReadWrite)
                .exit_if(true),
            Self::X86FastSystemTransfer(op) => query
                .native(
                    || true,
                    |out| {
                        if op.kind == crate::ir::ops::X86FastSystemTransferKind::Sysexit {
                            out.extend([op.return_stack_pointer, op.return_target]);
                        }
                    },
                    |out| out.extend([op.target, op.stack_pointer]),
                )
                .observable(),
            Self::X86Lmsw(op) => query
                .native(
                    || match &op.source {
                        X86LmswSource::Register { .. } => true,
                        X86LmswSource::Memory { addr, .. } => address(addr),
                    },
                    |out| match op {
                        X86LmswOp {
                            source: X86LmswSource::Register { src },
                            ..
                        } => out.push(*src),
                        X86LmswOp {
                            source: X86LmswSource::Memory { addr },
                            ..
                        } => out.extend(addr.registers()),
                    },
                    |_| {},
                )
                .memory(Memory::from_access(
                    matches!(op.source, X86LmswSource::Memory { .. }),
                    false,
                ))
                .observable()
                .exit_if(true),
            Self::X86DescriptorTableStore(op) => query
                .native(
                    || address(&op.addr),
                    |out| out.extend(op.addr.registers()),
                    |_| {},
                )
                .memory(Memory::Write)
                .exit_if(true),
            Self::X86DescriptorTableLoad(op) => query
                .native(
                    || address(&op.addr),
                    |out| out.extend(op.addr.registers()),
                    |_| {},
                )
                .memory(Memory::Read)
                .exit_if(true),
            Self::X86Invlpg(op) => query
                .native(
                    || address(&op.addr),
                    |out| out.extend(op.addr.registers()),
                    |_| {},
                )
                .observable(),
            Self::X86Invpcid(op) => query
                .native(
                    || address(&op.addr),
                    |out| {
                        out.push(op.invpcid_type);
                        out.extend(op.addr.registers());
                    },
                    |_| {},
                )
                .memory(Memory::Read)
                .exit_if(true),
            Self::X86WriteControl { src, .. } | Self::X86WriteDebug { src, .. } => query
                .native(|| true, |out| out.push(*src), |_| {})
                .observable(),
            Self::X86FsGsBase {
                operand,
                base,
                write,
                width,
                ..
            } => query
                .native(
                    || [*operand, *base].into_iter().all(integer) && wide(width),
                    |out| out.push(if *write { *operand } else { *base }),
                    |out| out.push(if *write { *base } else { *operand }),
                )
                .observable(),
            Self::X86SwapGs {
                gs_base,
                kernel_gs_base,
            } => query
                .native(
                    || true,
                    |out| out.extend([*gs_base, *kernel_gs_base]),
                    |out| out.extend([*gs_base, *kernel_gs_base]),
                )
                .observable(),
            Self::X86MonitorMwait(op) => query
                .native(
                    || op.addr.as_ref().is_none_or(address),
                    |out| {
                        out.extend([op.rcx, op.hint]);
                        if let Some(addr) = &op.addr {
                            out.extend(addr.registers());
                        }
                    },
                    |_| {},
                )
                .memory(Memory::from_access(op.addr.is_some(), false))
                .observable()
                .exit_if(true),
            Self::X86WaitPkg(op) => query
                .native(
                    || match op {
                        X86WaitPkgOp::Umonitor { addr, .. } => address(addr),
                        X86WaitPkgOp::Tpause { .. } | X86WaitPkgOp::Umwait { .. } => true,
                    },
                    |out| match op {
                        X86WaitPkgOp::Umonitor { addr, .. } => {
                            out.extend(addr.registers());
                        }
                        X86WaitPkgOp::Umwait {
                            control,
                            deadline_low,
                            deadline_high,
                        }
                        | X86WaitPkgOp::Tpause {
                            control,
                            deadline_low,
                            deadline_high,
                        } => out.extend([*control, *deadline_low, *deadline_high]),
                    },
                    |_| {},
                )
                .memory(Memory::from_access(
                    matches!(op, X86WaitPkgOp::Umonitor { .. }),
                    false,
                ))
                .writes(when(
                    matches!(
                        op,
                        X86WaitPkgOp::Umwait { .. } | X86WaitPkgOp::Tpause { .. }
                    ),
                    FlagSet::ALL_X86,
                ))
                .observable()
                .exit_if(true),
            Self::X86Pkru {
                eax,
                ecx,
                edx,
                pkru,
                write,
            } => query
                .native(
                    || true,
                    |out| {
                        if *write {
                            out.extend([*eax, *ecx, *edx]);
                        } else {
                            out.extend([*ecx, *pkru]);
                        }
                    },
                    |out| {
                        if *write {
                            out.push(*pkru)
                        } else {
                            out.extend([*eax, *edx])
                        }
                    },
                )
                .observable(),
            Self::TestCondition { dst, cond } => query
                .native(|| true, |_| {}, |out| out.push(*dst))
                .reads(FlagState::required_flags(*cond)),
            Self::SetCC { dst, cond, width } => query
                .native(
                    || integer(*dst) && scalar(width),
                    |_| {},
                    |out| out.push(*dst),
                )
                .reads(FlagState::required_flags(*cond))
                .width(OpWidth::W8),
            Self::Syscall { num, args } => query
                .portable(
                    || true,
                    |out| {
                        out.push(*num);
                        out.extend(args.iter().copied());
                    },
                    |_| {},
                )
                .observable(),
            Self::Swi { .. } | Self::Breakpoint => {
                query.portable(|| true, |_| {}, |_| {}).observable()
            }
            Self::ReadSysReg { dst, .. } => {
                query.portable(|| integer(*dst), |_| {}, |out| out.push(*dst))
            }
            Self::WriteSysReg { src, .. } => query
                .portable(|| integer(*src), |out| out.push(*src), |_| {})
                .observable(),
            Self::X86ReadTsc(op) => query
                .native(
                    || true,
                    |_| {},
                    |out| {
                        out.extend([op.dst_lo, op.dst_hi]);
                        out.extend(op.dst_aux);
                    },
                )
                .observable(),
            Self::X86ReadPmc(op) => query
                .native(
                    || true,
                    |out| out.push(op.selector),
                    |out| out.extend([op.dst_lo, op.dst_hi]),
                )
                .observable(),
            Self::X86Cpuid {
                dst_eax,
                dst_ebx,
                dst_ecx,
                dst_edx,
                leaf,
                subleaf,
            } => query
                .native(
                    || true,
                    |out| out.extend([*leaf, *subleaf]),
                    |out| out.extend([*dst_eax, *dst_ebx, *dst_ecx, *dst_edx]),
                )
                .observable(),
            Self::Nop => query.native(|| true, |_| {}, |_| {}),
            Self::Undefined { .. } => query.portable(|| true, |_| {}, |_| {}).exit_if(true),
            _ => unreachable!("incorrect system family dispatch for {self:?}"),
        }
    }
}

impl Contract {
    fn x87_flags(self, kind: X86X87DataKind) -> Self {
        if matches!(kind, X86X87DataKind::Compare { eflags: true, .. }) {
            self.defines(
                FlagSet::ALL_X86,
                FlagSet::OF.union(FlagSet::SF).union(FlagSet::AF),
            )
        } else {
            self
        }
    }
}

fn x87_observable(kind: X86X87ControlKind) -> bool {
    use X86X87ControlKind::*;
    matches!(
        kind,
        Init | ClearExceptions
            | EnterMmx
            | EmptyMmx
            | StoreControlWord
            | StoreStatusWord
            | StoreEnvironment(_)
            | SaveState(_)
            | Wait
            | NoOperation { .. }
    )
}

fn x87_control_access(kind: X86X87ControlKind, addressed: bool) -> Memory {
    use X86X87ControlKind::*;
    if !addressed {
        return Memory::None;
    }
    match kind {
        LoadControlWord | LoadEnvironment(_) | RestoreState(_) => Memory::Read,
        StoreControlWord | StoreStatusWord | StoreEnvironment(_) | SaveState(_) => Memory::Write,
        _ => Memory::None,
    }
}

fn x87_data_access(kind: X86X87DataKind, addressed: bool) -> Memory {
    use X86X87ArithmeticSource as A;
    use X86X87CompareSource as C;
    use X86X87DataKind::*;
    if !addressed {
        return Memory::None;
    }
    match kind {
        LoadExtended
        | LoadSingle
        | LoadDouble
        | LoadInt16
        | LoadInt32
        | LoadInt64
        | LoadBcd
        | Compare {
            source: C::Single | C::Double | C::Int16 | C::Int32,
            ..
        }
        | Multiply {
            source: A::Single | A::Double | A::Int16 | A::Int32,
            ..
        }
        | AddSubtract {
            source: A::Single | A::Double | A::Int16 | A::Int32,
            ..
        }
        | Divide {
            source: A::Single | A::Double | A::Int16 | A::Int32,
            ..
        } => Memory::Read,
        StorePopExtended | StoreInteger { .. } | StoreFloat { .. } | StoreBcd => Memory::Write,
        _ => Memory::None,
    }
}
