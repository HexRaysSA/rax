//! Operand and effect rules for scalar operations.

use super::*;

impl OpKind {
    pub(super) fn alu_contract(&self, query: Query<'_>) -> Contract {
        match self {
            Self::Add {
                dst,
                src1,
                src2,
                width,
                flags,
            }
            | Self::Sub {
                dst,
                src1,
                src2,
                width,
                flags,
            }
            | Self::And {
                dst,
                src1,
                src2,
                width,
                flags,
            }
            | Self::Or {
                dst,
                src1,
                src2,
                width,
                flags,
            }
            | Self::Xor {
                dst,
                src1,
                src2,
                width,
                flags,
            } => query
                .native(
                    || {
                        [*dst, *src1].into_iter().all(integer)
                            && scalar_source(src2)
                            && scalar(width)
                    },
                    |out| {
                        out.push(*src1);
                        out.extend(src2.register());
                    },
                    |out| out.push(*dst),
                )
                .writes(flags.as_set())
                .width(*width),
            Self::Adc {
                dst,
                src1,
                src2,
                width,
                flags,
            }
            | Self::Sbb {
                dst,
                src1,
                src2,
                width,
                flags,
            } => query
                .native(
                    || {
                        [*dst, *src1].into_iter().all(integer)
                            && scalar_source(src2)
                            && scalar(width)
                    },
                    |out| {
                        out.push(*src1);
                        out.extend(src2.register());
                    },
                    |out| out.push(*dst),
                )
                .reads(FlagSet::CF)
                .writes(flags.as_set())
                .width(*width),
            Self::Neg {
                dst,
                src,
                width,
                flags,
            } => query
                .native(
                    || [*dst, *src].into_iter().all(integer) && scalar(width),
                    |out| out.push(*src),
                    |out| out.push(*dst),
                )
                .writes(flags.as_set())
                .width(*width),
            Self::Inc {
                dst,
                src,
                width,
                flags,
            }
            | Self::Dec {
                dst,
                src,
                width,
                flags,
            } => query
                .native(
                    || [*dst, *src].into_iter().all(integer) && scalar(width),
                    |out| out.push(*src),
                    |out| out.push(*dst),
                )
                .writes(flags.as_set().difference(FlagSet::CF))
                .width(*width),
            Self::Cmp { src1, src2, width } | Self::Test { src1, src2, width } => query
                .native(
                    || integer(*src1) && scalar_source(src2) && scalar(width),
                    |out| {
                        out.push(*src1);
                        out.extend(src2.register());
                    },
                    |_| {},
                )
                .writes(FlagSet::ALL_X86),
            Self::Cmn { src1, src2, width } => query
                .portable(
                    || integer(*src1) && scalar_source(src2) && scalar(width),
                    |out| {
                        out.push(*src1);
                        out.extend(src2.register());
                    },
                    |_| {},
                )
                .writes(FlagSet::ALL_X86),
            Self::MulU {
                dst_lo,
                dst_hi,
                src1,
                src2,
                width,
                flags,
            }
            | Self::MulS {
                dst_lo,
                dst_hi,
                src1,
                src2,
                width,
                flags,
            } => query
                .native(
                    || {
                        dst_hi.is_none_or(integer)
                            && [*dst_lo, *src1].into_iter().all(integer)
                            && scalar_source(src2)
                            && scalar(width)
                    },
                    |out| {
                        out.push(*src1);
                        out.extend(src2.register());
                    },
                    |out| {
                        out.push(*dst_lo);
                        out.extend(*dst_hi);
                    },
                )
                .may_write(flags.as_set())
                .width(*width),
            Self::MulAdd {
                dst,
                acc,
                src1,
                src2,
                width,
            }
            | Self::MulSub {
                dst,
                acc,
                src1,
                src2,
                width,
            } => query.portable(
                || [*dst, *acc, *src1, *src2].into_iter().all(integer) && scalar(width),
                |out| {
                    out.push(*acc);
                    out.push(*src1);
                    out.push(*src2);
                },
                |out| out.push(*dst),
            ),
            Self::DivU {
                quot,
                rem,
                src1,
                src2,
                width,
                ..
            }
            | Self::DivS {
                quot,
                rem,
                src1,
                src2,
                width,
                ..
            } => query
                .portable(
                    || {
                        rem.is_none_or(integer)
                            && [*quot, *src1].into_iter().all(integer)
                            && scalar_source(src2)
                            && scalar(width)
                    },
                    |out| {
                        out.push(*src1);
                        let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
                        let rdx = VReg::Arch(ArchReg::X86(X86Reg::Rdx));
                        if *quot == rax
                            && *rem == Some(rdx)
                            && *src1 == rax
                            && matches!(width, OpWidth::W16 | OpWidth::W32 | OpWidth::W64)
                        {
                            out.push(rdx);
                        }
                        out.extend(src2.register());
                    },
                    |out| {
                        out.push(*quot);
                        out.extend(*rem);
                    },
                )
                .observable()
                .width(*width)
                .exit_if(division_exits(*quot, *src1)),
            Self::Not { dst, src, width }
            | Self::Clz { dst, src, width }
            | Self::Ctz { dst, src, width }
            | Self::Popcnt { dst, src, width }
            | Self::Bswap { dst, src, width }
            | Self::Cwd { dst, src, width } => query
                .native(
                    || [*dst, *src].into_iter().all(integer) && scalar(width),
                    |out| out.push(*src),
                    |out| out.push(*dst),
                )
                .width(*width),
            Self::AndNot {
                dst,
                src1,
                src2,
                width,
                flags,
            } => query
                .portable(
                    || {
                        [*dst, *src1].into_iter().all(integer)
                            && scalar_source(src2)
                            && scalar(width)
                    },
                    |out| {
                        out.push(*src1);
                        out.extend(src2.register());
                    },
                    |out| out.push(*dst),
                )
                .writes(flags.as_set())
                .width(*width),
            Self::Shl {
                dst,
                src,
                amount,
                width,
                flags,
            }
            | Self::Shr {
                dst,
                src,
                amount,
                width,
                flags,
            }
            | Self::Sar {
                dst,
                src,
                amount,
                width,
                flags,
            } => query
                .native(
                    || {
                        [*dst, *src].into_iter().all(integer)
                            && scalar_source(amount)
                            && scalar(width)
                    },
                    |out| {
                        out.push(*src);
                        out.extend(amount.register());
                    },
                    |out| out.push(*dst),
                )
                .may_write(flags.as_set())
                .width(*width),
            Self::Shld {
                dst,
                src,
                amount,
                width,
                flags,
            }
            | Self::Shrd {
                dst,
                src,
                amount,
                width,
                flags,
            } => query
                .native(
                    || {
                        [*dst, *src].into_iter().all(integer)
                            && scalar_source(amount)
                            && word(width)
                    },
                    |out| {
                        out.push(*dst);
                        out.push(*src);
                        out.extend(amount.register());
                    },
                    |out| out.push(*dst),
                )
                .may_write(flags.as_set())
                .width(*width),
            Self::X86NddDoubleShift {
                dst,
                base,
                fill,
                amount,
                width,
                flags,
                ..
            } => query
                .native(
                    || {
                        [*dst, *base, *fill].into_iter().all(integer)
                            && scalar_source(amount)
                            && word(width)
                    },
                    |out| {
                        out.push(*base);
                        out.push(*fill);
                        out.extend(amount.register());
                    },
                    |out| out.push(*dst),
                )
                .may_write(flags.as_set())
                .width(*width),
            Self::Rol {
                dst,
                src,
                amount,
                width,
                flags,
            }
            | Self::Ror {
                dst,
                src,
                amount,
                width,
                flags,
            } => query
                .native(
                    || {
                        [*dst, *src].into_iter().all(integer)
                            && scalar_source(amount)
                            && scalar(width)
                    },
                    |out| {
                        out.push(*src);
                        out.extend(amount.register());
                    },
                    |out| out.push(*dst),
                )
                .may_write(flags.as_set().intersection(FlagSet::CF.union(FlagSet::OF)))
                .width(*width),
            Self::Rcl {
                dst,
                src,
                amount,
                width,
                flags,
            }
            | Self::Rcr {
                dst,
                src,
                amount,
                width,
                flags,
            } => query
                .native(
                    || {
                        [*dst, *src].into_iter().all(integer)
                            && scalar_source(amount)
                            && scalar(width)
                    },
                    |out| {
                        out.push(*src);
                        out.extend(amount.register());
                    },
                    |out| out.push(*dst),
                )
                .reads(FlagSet::CF)
                .may_write(flags.as_set().intersection(FlagSet::CF.union(FlagSet::OF)))
                .width(*width),
            Self::BidirShift {
                dst,
                src,
                amount,
                kind,
                width,
            } => query.portable(
                || {
                    integer(*dst)
                        && source(src)
                        && scalar_source(amount)
                        && *kind < 4
                        && wide(width)
                },
                |out| {
                    out.extend(src.register());
                    out.extend(amount.register());
                },
                |out| out.push(*dst),
            ),
            Self::SatN {
                dst,
                src,
                sat_bits,
                set_ovf,
                width,
                ..
            } => query
                .portable(
                    || integer(*dst) && source(src) && scalar(width) && (1..=64).contains(sat_bits),
                    |out| out.extend(src.register()),
                    |out| out.push(*dst),
                )
                .observable_if(*set_ovf)
                .exit_if(false),
            Self::ClMul {
                dst,
                dst_hi,
                src1,
                src2,
                elem_bits,
                lanes,
                acc,
            } => query.portable(
                || {
                    source(src1)
                        && scalar_source(src2)
                        && matches!((*elem_bits, *lanes), (16, 2) | (32, 1) | (64, 1))
                },
                |out| {
                    out.extend(src1.register());
                    out.extend(src2.register());
                    if *acc {
                        out.push(*dst);
                        if let Some(hi) = dst_hi {
                            out.push(*hi);
                        }
                    }
                },
                |out| {
                    out.push(*dst);
                    out.extend(*dst_hi);
                },
            ),
            Self::Crc32C {
                dst,
                crc,
                data,
                data_width,
            } => query
                .native(
                    || [*dst, *crc, *data].into_iter().all(integer) && scalar(data_width),
                    |out| {
                        out.push(*crc);
                        out.push(*data);
                    },
                    |out| out.push(*dst),
                )
                .width(OpWidth::W64),
            Self::CmpyW128Sat {
                dst,
                rss_lo,
                rss_hi,
                rtt_lo,
                rtt_hi,
                w0,
                w1,
                w2,
                w3,
                ..
            } => query.portable(
                || [*w0, *w1, *w2, *w3].into_iter().all(|index| index < 2),
                |out| {
                    out.push(*rss_lo);
                    out.push(*rss_hi);
                    out.push(*rtt_lo);
                    out.push(*rtt_hi);
                },
                |out| out.push(*dst),
            ),
            Self::SatOrigShl {
                dst,
                src,
                amount,
                width,
                ..
            } => query.portable(
                || integer(*dst) && source(src) && scalar_source(amount) && scalar(width),
                |out| {
                    out.extend(src.register());
                    out.extend(amount.register());
                },
                |out| out.push(*dst),
            ),
            Self::Bt { src, index, width } => query
                .native(
                    || integer(*src) && source(index) && scalar(width),
                    |out| {
                        out.push(*src);
                        out.extend(index.register());
                    },
                    |_| {},
                )
                .writes(FlagSet::CF)
                .width(*width),
            Self::Bts {
                dst,
                src,
                index,
                width,
            }
            | Self::Btr {
                dst,
                src,
                index,
                width,
            }
            | Self::Btc {
                dst,
                src,
                index,
                width,
            } => query
                .native(
                    || [*dst, *src].into_iter().all(integer) && source(index) && scalar(width),
                    |out| {
                        out.push(*src);
                        out.extend(index.register());
                    },
                    |out| out.push(*dst),
                )
                .writes(FlagSet::CF)
                .width(*width),
            Self::Bsf {
                dst,
                src,
                width,
                flags,
            }
            | Self::Bsr {
                dst,
                src,
                width,
                flags,
            } => query
                .native(
                    || [*dst, *src].into_iter().all(integer) && scalar(width),
                    |out| {
                        out.push(*dst);
                        out.push(*src);
                    },
                    |out| out.push(*dst),
                )
                .may_write(flags.as_set())
                .conditional(),
            Self::Bextr {
                dst,
                src,
                control,
                width,
                flags,
            } => query
                .native(
                    || [*dst, *src, *control].into_iter().all(integer) && scalar(width),
                    |out| {
                        out.push(*src);
                        out.push(*control);
                    },
                    |out| out.push(*dst),
                )
                .writes(flags.as_set()),
            Self::Bzhi {
                dst,
                src,
                index,
                width,
                flags,
            } => query
                .native(
                    || [*dst, *src, *index].into_iter().all(integer) && scalar(width),
                    |out| {
                        out.push(*src);
                        out.push(*index);
                    },
                    |out| out.push(*dst),
                )
                .writes(flags.as_set()),
            Self::X86Bls {
                dst,
                src,
                width,
                flags,
                ..
            }
            | Self::X86Tbm {
                dst,
                src,
                width,
                flags,
                ..
            } => query
                .portable(
                    || [*dst, *src].into_iter().all(integer) && wide(width),
                    |out| out.push(*src),
                    |out| out.push(*dst),
                )
                .writes(flags.as_set())
                .width(*width),
            Self::X86Adx {
                dst,
                src1,
                src2,
                width,
                kind,
                flags,
            } => query
                .portable(
                    || [*dst, *src1, *src2].into_iter().all(integer) && wide(width),
                    |out| {
                        out.push(*src1);
                        out.push(*src2);
                    },
                    |out| out.push(*dst),
                )
                .reads(match kind {
                    X86AdxKind::Adcx => FlagSet::CF,
                    X86AdxKind::Adox => FlagSet::OF,
                })
                .writes(flags.as_set())
                .width(*width),
            Self::Pdep {
                dst,
                src,
                mask,
                width,
            }
            | Self::Pext {
                dst,
                src,
                mask,
                width,
            } => query.native(
                || [*dst, *src, *mask].into_iter().all(integer) && scalar(width),
                |out| {
                    out.push(*src);
                    out.push(*mask);
                },
                |out| out.push(*dst),
            ),
            Self::X86Count {
                dst,
                src,
                width,
                flags,
                ..
            } => query
                .native(
                    || [*dst, *src].into_iter().all(integer) && word(width),
                    |out| out.push(*src),
                    |out| out.push(*dst),
                )
                .writes(flags.as_set())
                .width(*width),
            Self::Rbit { dst, src, width } => query.portable(
                || [*dst, *src].into_iter().all(integer) && scalar(width),
                |out| out.push(*src),
                |out| out.push(*dst),
            ),
            Self::Bfx {
                dst,
                src,
                lsb,
                width_bits,
                op_width,
                ..
            } => query.portable(
                || {
                    scalar(op_width)
                        && *width_bits != 0
                        && u32::from(*lsb) + u32::from(*width_bits) <= op_width.bits()
                },
                |out| out.push(*src),
                |out| out.push(*dst),
            ),
            Self::Bfi {
                dst,
                dst_in,
                src,
                lsb,
                width_bits,
                op_width,
            } => query.portable(
                || {
                    scalar(op_width)
                        && *width_bits != 0
                        && u32::from(*lsb) + u32::from(*width_bits) <= op_width.bits()
                },
                |out| {
                    out.push(*src);
                    out.push(*dst_in);
                },
                |out| out.push(*dst),
            ),
            Self::Mov { dst, src, width } => query
                .native(
                    || integer(*dst) && scalar_source(src) && scalar(width),
                    |out| out.extend(src.register()),
                    |out| out.push(*dst),
                )
                .reads(when(
                    matches!(src, SrcOperand::Reg(VReg::Arch(ArchReg::Arm(ArmReg::Nzcv)))),
                    FlagSet::NZCV,
                ))
                .writes(when(
                    matches!(dst, VReg::Arch(ArchReg::Arm(ArmReg::Nzcv))),
                    FlagSet::NZCV,
                ))
                .width(*width),
            Self::CMove {
                dst,
                src,
                cond,
                width,
            } => query
                .native(
                    || integer(*dst) && integer(*src) && scalar(width),
                    |out| {
                        out.push(*dst);
                        out.push(*src);
                    },
                    |out| out.push(*dst),
                )
                .reads(FlagState::required_flags(*cond))
                .conditional(),
            Self::Select {
                dst,
                cond,
                src_true,
                src_false,
                width,
            } => query.portable(
                || {
                    [*dst, *cond, *src_true, *src_false]
                        .into_iter()
                        .all(integer)
                        && scalar(width)
                },
                |out| {
                    out.push(*cond);
                    out.push(*src_true);
                    out.push(*src_false);
                },
                |out| out.push(*dst),
            ),
            Self::ZeroExtend {
                dst,
                src,
                from_width,
                to_width,
            }
            | Self::SignExtend {
                dst,
                src,
                from_width,
                to_width,
            } => query
                .native(
                    || from_width.bits() <= to_width.bits() && scalar(to_width),
                    |out| out.push(*src),
                    |out| out.push(*dst),
                )
                .width(*to_width),
            Self::Truncate {
                dst,
                src,
                from_width,
                to_width,
            } => query.portable(
                || from_width.bits() >= to_width.bits() && scalar(from_width),
                |out| out.push(*src),
                |out| out.push(*dst),
            ),
            Self::Lea { dst, addr } => query
                .native(
                    || integer(*dst) && address(addr),
                    |out| out.extend(addr.registers()),
                    |out| out.push(*dst),
                )
                .width(OpWidth::W64),
            Self::X86Lea { dst, addr, width } => query
                .native(
                    || integer(*dst) && address(addr) && word(width),
                    |out| out.extend(addr.registers()),
                    |out| out.push(*dst),
                )
                .width(*width),
            Self::Xchg { reg1, reg2, width } => query.native(
                || [*reg1, *reg2].into_iter().all(integer) && scalar(width),
                |out| {
                    out.push(*reg1);
                    out.push(*reg2);
                },
                |out| out.extend([*reg1, *reg2]),
            ),
            Self::X86Xadd(op) => query
                .portable(
                    || op.is_valid(),
                    |out| {
                        out.push(op.dst.vreg());
                        out.push(op.src.vreg());
                    },
                    |out| out.extend([op.dst.vreg(), op.src.vreg()]),
                )
                .writes(op.flags.as_set())
                .width(op.width),
            Self::X86Cmpxchg(op) => query
                .portable(
                    || op.is_valid(),
                    |out| {
                        out.push(op.dst.vreg());
                        out.push(op.src.vreg());
                        out.push(VReg::Arch(ArchReg::X86(X86Reg::Rax)));
                    },
                    |out| out.extend([op.dst.vreg(), VReg::Arch(ArchReg::X86(X86Reg::Rax))]),
                )
                .writes(op.flags.as_set()),
            Self::ReadFlags { dst } => query
                .portable(|| integer(*dst), |_| {}, |out| out.push(*dst))
                .reads(FlagSet::ALL_X86),
            Self::WriteFlags { src } => query
                .portable(|| integer(*src), |out| out.push(*src), |_| {})
                .writes(FlagSet::ALL_X86)
                .observable()
                .exit_if(false),
            Self::SetCF { .. } => query
                .portable(|| true, |_| {}, |_| {})
                .writes(FlagSet::CF)
                .observable()
                .exit_if(false),
            Self::SetDF { .. } | Self::MaterializeFlags => {
                { query.portable(|| true, |_| {}, |_| {}).observable() }.exit_if(false)
            }
            Self::CmcCF => query
                .portable(|| true, |_| {}, |_| {})
                .reads(FlagSet::CF)
                .writes(FlagSet::CF)
                .observable()
                .exit_if(false),
            _ => unreachable!("incorrect alu family dispatch for {self:?}"),
        }
    }
}

// x86 and SBPF divisions can fault. Arm and RISC-V define results for
// division by zero and overflow.
fn division_exits(quot: VReg, dividend: VReg) -> bool {
    !matches!(
        (quot, dividend),
        (VReg::Arch(ArchReg::Arm(_) | ArchReg::RiscV(_)), _)
            | (_, VReg::Arch(ArchReg::Arm(_) | ArchReg::RiscV(_)))
    )
}
