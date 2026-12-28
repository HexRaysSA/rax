//! Operand and effect rules for memory operations.

use super::*;

impl OpKind {
    pub(super) fn memory_contract(&self, query: Query<'_>) -> Contract {
        match self {
            Self::Load {
                dst, addr, width, ..
            } => query
                .portable(
                    || address(addr) && width.bytes() <= 8,
                    |out| out.extend(addr.registers()),
                    |out| out.push(*dst),
                )
                .memory(Memory::Read),
            Self::LoadExclusive {
                dst, addr, width, ..
            } => query
                .portable(
                    || address(addr) && width.bytes() <= 8,
                    |out| out.extend(addr.registers()),
                    |out| out.push(*dst),
                )
                .memory(Memory::Read)
                .exit_if(true),
            Self::Store { src, addr, width } => query
                .portable(
                    || address(addr) && width.bytes() <= 8,
                    |out| {
                        out.push(*src);
                        out.extend(addr.registers());
                    },
                    |_| {},
                )
                .memory(Memory::Write),
            Self::PredLoad {
                dst,
                cond,
                addr,
                width,
                ..
            } => query
                .portable(
                    || address(addr) && width.bytes() <= 8,
                    |out| {
                        out.push(*cond);
                        out.extend(addr.registers());
                    },
                    |out| out.push(*dst),
                )
                .memory(Memory::Read)
                .conditional(),
            Self::PredStore {
                src,
                cond,
                addr,
                width,
            } => query
                .portable(
                    || source(src) && address(addr) && width.bytes() <= 8,
                    |out| {
                        out.push(*cond);
                        out.extend(src.register());
                        out.extend(addr.registers());
                    },
                    |_| {},
                )
                .memory(Memory::Write),
            Self::RepStos {
                dst,
                src,
                count,
                width,
            } => query
                .portable(
                    || width.bytes() <= 8,
                    |out| {
                        out.push(*dst);
                        out.push(*src);
                        out.push(*count);
                    },
                    |out| out.extend([*dst, *count]),
                )
                .memory(Memory::Write),
            Self::RepMovs {
                dst,
                src,
                count,
                width,
            } => query
                .portable(
                    || width.bytes() <= 8,
                    |out| {
                        out.push(*dst);
                        out.push(*src);
                        out.push(*count);
                    },
                    |out| out.extend([*dst, *src, *count]),
                )
                .memory(Memory::ReadWrite),
            Self::X86String {
                kind,
                rep,
                accumulator,
                src_index,
                dst_index,
                count,
                src_segment,
                width,
                address_width,
            } => query
                .portable(
                    || width.bytes() <= 8 && word(address_width),
                    |out| {
                        match kind {
                            X86StringKind::Movs => out.extend([*src_index, *dst_index]),
                            X86StringKind::Stos => out.extend([*accumulator, *dst_index]),
                            X86StringKind::Lods => out.extend([*accumulator, *src_index]),
                            X86StringKind::Scas => out.extend([*accumulator, *dst_index]),
                            X86StringKind::Cmps => out.extend([*src_index, *dst_index]),
                        }
                        if *rep != X86RepMode::None {
                            out.push(*count);
                        }
                        if let Some(segment) = src_segment {
                            out.push(*segment);
                        }
                    },
                    |out| {
                        match kind {
                            X86StringKind::Movs => out.extend([*src_index, *dst_index]),
                            X86StringKind::Stos => out.push(*dst_index),
                            X86StringKind::Lods => out.extend([*accumulator, *src_index]),
                            X86StringKind::Scas => out.push(*dst_index),
                            X86StringKind::Cmps => out.extend([*src_index, *dst_index]),
                        };
                        if *rep != X86RepMode::None {
                            out.push(*count);
                        }
                    },
                )
                .memory(Memory::from_access(
                    true,
                    matches!(kind, X86StringKind::Movs | X86StringKind::Stos),
                ))
                .string_flags(*kind, *rep)
                .observable(),
            Self::LoadPair {
                dst1,
                dst2,
                addr,
                width,
            } => query
                .portable(
                    || {
                        address(addr)
                            && match (dst1, dst2) {
                                (
                                    VReg::Arch(ArchReg::Arm(ArmReg::V(_))),
                                    VReg::Arch(ArchReg::Arm(ArmReg::V(_))),
                                ) => matches!(width, MemWidth::B4 | MemWidth::B8 | MemWidth::B16),
                                _ => width.bytes() <= 8,
                            }
                    },
                    |out| out.extend(addr.registers()),
                    |out| out.extend([*dst1, *dst2]),
                )
                .memory(Memory::Read),
            Self::StorePair {
                src1,
                src2,
                addr,
                width,
            } => query
                .portable(
                    || {
                        address(addr)
                            && match (src1, src2) {
                                (
                                    VReg::Arch(ArchReg::Arm(ArmReg::V(_))),
                                    VReg::Arch(ArchReg::Arm(ArmReg::V(_))),
                                ) => matches!(width, MemWidth::B4 | MemWidth::B8 | MemWidth::B16),
                                _ => width.bytes() <= 8,
                            }
                    },
                    |out| {
                        out.push(*src1);
                        out.push(*src2);
                        out.extend(addr.registers());
                    },
                    |_| {},
                )
                .memory(Memory::Write),
            Self::AtomicLoad {
                dst,
                addr,
                width,
                order,
            } => query
                .portable(
                    || {
                        integer(*dst)
                            && address(addr)
                            && width.bytes() <= 8
                            && !matches!(order, MemoryOrder::Release | MemoryOrder::AcqRel)
                    },
                    |out| out.extend(addr.registers()),
                    |out| out.push(*dst),
                )
                .memory(Memory::Read)
                .exit_if(true),
            Self::AtomicStore {
                src,
                addr,
                width,
                order,
            } => query
                .portable(
                    || {
                        integer(*src)
                            && address(addr)
                            && width.bytes() <= 8
                            && !matches!(order, MemoryOrder::Acquire | MemoryOrder::AcqRel)
                    },
                    |out| {
                        out.push(*src);
                        out.extend(addr.registers());
                    },
                    |_| {},
                )
                .memory(Memory::Write)
                .exit_if(true),
            Self::AtomicRmw {
                dst,
                addr,
                src,
                width,
                ..
            } => query
                .portable(
                    || address(addr) && width.bytes() <= 8,
                    |out| {
                        out.extend(addr.registers());
                        out.push(*src);
                    },
                    |out| out.push(*dst),
                )
                .memory(Memory::ReadWrite)
                .exit_if(true),
            Self::Cas {
                dst,
                success,
                addr,
                expected,
                new_val,
                width,
                ..
            } => query
                .portable(
                    || address(addr) && width.bytes() <= 8,
                    |out| {
                        out.extend(addr.registers());
                        out.push(*expected);
                        out.push(*new_val);
                    },
                    |out| out.extend([*dst, *success]),
                )
                .memory(Memory::ReadWrite)
                .exit_if(true),
            Self::CasPair {
                dst_lo,
                dst_hi,
                success,
                addr,
                expected_lo,
                expected_hi,
                new_lo,
                new_hi,
                failure_order,
                ..
            } => query
                .portable(
                    || {
                        address(addr)
                            && !matches!(failure_order, MemoryOrder::Release | MemoryOrder::AcqRel)
                    },
                    |out| {
                        out.extend(addr.registers());
                        out.extend([*expected_lo, *expected_hi, *new_lo, *new_hi]);
                    },
                    |out| out.extend([*dst_lo, *dst_hi, *success]),
                )
                .memory(Memory::ReadWrite)
                .exit_if(true),
            Self::AtomicCmpXadd {
                dst_old,
                addr,
                cmp,
                add,
                width,
                ..
            } => query
                .portable(
                    || address(addr) && matches!(width, MemWidth::B4 | MemWidth::B8),
                    |out| {
                        out.extend(addr.registers());
                        out.push(*cmp);
                        out.push(*add);
                    },
                    |out| out.push(*dst_old),
                )
                .memory(Memory::ReadWrite)
                .writes(FlagSet::ALL_X86)
                .exit_if(true),
            Self::StoreExclusive {
                status,
                src,
                addr,
                width,
                ..
            } => query
                .portable(
                    || address(addr) && width.bytes() <= 8,
                    |out| {
                        out.push(*src);
                        out.extend(addr.registers());
                    },
                    |out| out.push(*status),
                )
                .memory(Memory::Write)
                .exit_if(true),
            Self::ClearExclusive => query
                .portable(|| true, |_| {}, |_| {})
                .observable()
                .exit_if(false),
            Self::SpinHint => { query.native(|| true, |_| {}, |_| {}).observable() }.exit_if(false),
            Self::Fence { .. } => query.native(|| true, |_| {}, |_| {}).observable(),
            Self::Prefetch { addr, .. } => query.portable(|| address(addr), |_| {}, |_| {}),
            Self::CheckMemoryAlignment { addr, cond, .. } => query
                .portable(
                    || address(addr),
                    |out| {
                        out.extend(addr.registers());
                        out.extend(*cond);
                    },
                    |_| {},
                )
                .observable(),
            Self::X86CacheControl { addr, kind } => query
                .portable(|| address(addr), |out| out.extend(addr.registers()), |_| {})
                .memory(Memory::from_access(
                    matches!(
                        kind,
                        X86CacheControlKind::Clflush
                            | X86CacheControlKind::Clflushopt
                            | X86CacheControlKind::Clwb
                    ),
                    false,
                ))
                .observable()
                .exit_if(true),
            Self::X86CheckAlignment { addr, alignment } => query
                .portable(
                    || address(addr) && alignment.is_power_of_two(),
                    |out| out.extend(addr.registers()),
                    |_| {},
                )
                .observable(),
            Self::X86CheckAlignmentAc {
                addr,
                access_size,
                alignment,
                ..
            } => query
                .portable(
                    || address(addr) && alignment.is_power_of_two() && *access_size != 0,
                    |out| out.extend(addr.registers()),
                    |_| {},
                )
                .observable(),
            Self::X86CheckStore { addr, bytes } => query
                .portable(
                    || address(addr) && *bytes > 0 && *bytes <= 64,
                    |out| out.extend(addr.registers()),
                    |_| {},
                )
                .observable(),
            _ => unreachable!("incorrect memory family dispatch for {self:?}"),
        }
    }
}

impl Contract {
    // A repeat count of zero preserves the incoming status flags.
    fn string_flags(self, kind: X86StringKind, rep: X86RepMode) -> Self {
        if matches!(kind, X86StringKind::Scas | X86StringKind::Cmps) {
            self.defines(
                FlagSet::ALL_X86,
                when(rep == X86RepMode::None, FlagSet::ALL_X86),
            )
        } else {
            self
        }
    }
}
