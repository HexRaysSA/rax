//! Operand and effect rules for guest-specific operations.

use super::*;
use rax_model_hexagon::clocks::Profile;

impl OpKind {
    pub(super) fn guest_contract(&self, query: Query<'_>) -> Contract {
        match self {
            Self::ArmInstructionBegin { .. } | Self::ArmInstructionCommit { .. } => query
                .portable(
                    || true,
                    |out| out.extend(arm_boundary_state()),
                    |out| out.extend(arm_boundary_state()),
                )
                .reads(FlagSet::NZCV)
                .observable()
                .exit_if(true),
            Self::ArmPauth(op) => query
                .portable(
                    || op.valid(),
                    |out| out.extend(arm_boundary_state()),
                    |out| out.extend(op.destinations()),
                )
                .memory(Memory::from_access(
                    matches!(op.instruction, PauthInstruction::Load { .. }),
                    false,
                ))
                .reads(FlagSet::NZCV)
                .may_write(when(
                    matches!(op.instruction, PauthInstruction::ExceptionReturn { .. }),
                    FlagSet::NZCV,
                ))
                .observable()
                .exit_if(true),
            Self::ArmHost(op) => query
                .portable(
                    || op.valid(),
                    |out| out.extend(op.sources()),
                    |out| out.extend(op.destinations()),
                )
                .reads(when(op.reads_flags(), FlagSet::NZCV))
                .defines(
                    when(op.writes_flags(), FlagSet::NZCV),
                    when(op.writes_flags() && op.replaces_flags(), FlagSet::NZCV),
                )
                .fp(true),
            Self::ArmHostAccess(op) => query
                .portable(
                    || {
                        op.bytes().is_some()
                            && address(&op.address)
                            && op.writeback.as_ref().is_none_or(|wb| source(&wb.amount))
                    },
                    |out| out.extend(op.sources()),
                    |out| out.extend(op.destinations()),
                )
                .memory(Memory::from_access(op.reads(), op.writes()))
                .observable(),
            Self::ArmRuntime(op) => query
                .portable(
                    || op.valid(),
                    |out| out.extend(op.sources()),
                    |out| out.extend(op.destinations()),
                )
                .memory(Memory::from_access(op.reads_memory(), op.writes_memory()))
                .reads(when(op.uses_flags(), FlagSet::NZCV))
                .may_write(when(op.uses_flags(), FlagSet::NZCV))
                .observable(),
            Self::EbpfInstruction { size, .. } => query
                .portable(|| matches!(size, 8 | 16), |_| {}, |_| {})
                .observable()
                .exit_if(true),
            Self::ArmRegShift {
                dst,
                src,
                amount,
                width,
                flags,
                ..
            } => query
                .portable(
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
                .reads(flags.as_set().intersection(FlagSet::CF))
                .writes(flags.as_set())
                .width(*width),
            Self::ArmDpRegShift {
                kind,
                dst,
                rn,
                rm,
                rs,
                flags,
                ..
            } => query
                .portable(
                    || kind.uses_rn() == rn.is_some() && kind.writes_result() == dst.is_some(),
                    |out| {
                        if let Some(rn) = rn {
                            out.push(*rn);
                        }
                        out.push(*rm);
                        out.push(*rs);
                    },
                    |out| out.extend(dst.iter().copied()),
                )
                .reads(when(
                    kind.reads_carry()
                        || (kind.is_logical() && flags.as_set().contains(FlagSet::CF)),
                    FlagSet::CF,
                ))
                .writes(flags.as_set())
                .width(OpWidth::W32),
            Self::HexagonLoadBytes { dst, addr, width } => query
                .portable(
                    || address(addr) && matches!(width, MemWidth::B2 | MemWidth::B4),
                    |out| out.extend(addr.registers()),
                    |out| out.push(*dst),
                )
                .memory(Memory::Read)
                .packet(),
            Self::HexagonZeroLine { addr } => query
                .portable(|| address(addr), |out| out.extend(addr.registers()), |_| {})
                .memory(Memory::Write)
                .packet(),
            Self::HexagonPacketBegin => query
                .portable(
                    || true,
                    |out| out.extend(hexagon_packets::boundary_sources()),
                    |_| {},
                )
                .packet(),
            Self::HexagonPacketCommit => query.commit(Profile::CycleAndTimer),
            Self::HexagonEncodedCommit { isa, .. } => query.commit(Profile::for_isa(*isa)),
            Self::HexagonCyclePacketCommit => query.commit(Profile::Cycle),
            Self::HexagonLegacyPacketCommit => query.commit(Profile::None),
            Self::HexagonWritePacketCount { src, .. } => query
                .portable(|| true, |out| out.push(*src), |_| {})
                .packet(),
            Self::HexagonBreak => query.portable(|| true, |_| {}, |_| {}).packet(),
            Self::HexagonTrace(op) => query
                .portable(
                    || true,
                    |out| {
                        out.extend(
                            op.registers()
                                .map(|n| VReg::Arch(ArchReg::Hexagon(HexagonReg::R(n)))),
                        )
                    },
                    |_| {},
                )
                .packet(),
            Self::HexagonCheckFrame { sp, limit } => query
                .portable(|| true, |out| out.extend([*sp, *limit]), |_| {})
                .packet(),
            Self::HexagonSupervisor(op) => query
                .portable(
                    || op.valid(),
                    |out| out.extend(op.source()),
                    |out| out.extend(op.destination().into_iter()),
                )
                .packet(),
            Self::HexagonSystem(op) => query
                .portable(
                    || op.valid(),
                    |out| out.extend(op.sources()),
                    |out| out.extend(op.destinations()),
                )
                .memory(system_access(op))
                .packet(),
            Self::HexagonGuestRead { dst, index } => query
                .portable(|| *index < 32, |_| {}, |out| out.push(*dst))
                .packet(),
            Self::HexagonGuestWrite { index, src } => query
                .portable(|| *index < 32, |out| out.push(*src), |_| {})
                .packet(),
            Self::HexagonCheckGprWrites { mask, cond, .. } => query
                .portable(|| *mask != 0, |out| out.extend(*cond), |_| {})
                .packet(),
            Self::HexagonCheckVectorWrites(op) => query
                .portable(|| op.valid(), |out| out.extend(op.condition()), |_| {})
                .packet(),
            Self::HvxArithmetic(op) => query.portable(
                || {
                    let (dst, partner) = op.outputs();
                    vector(dst) && partner.is_none_or(vector) && op.inputs().into_iter().all(vector)
                },
                |out| {
                    out.extend(op.inputs());
                    if op.accumulates() {
                        let (lo, hi) = op.outputs();
                        out.push(lo);
                        out.extend(hi);
                    }
                },
                |out| {
                    let (dst, partner) = op.outputs();
                    out.push(dst);
                    out.extend(partner);
                },
            ),
            Self::HvxConvert(op) => query.portable(
                || {
                    let (src, second) = op.inputs();
                    let (dst, partner) = op.outputs();
                    vector(src)
                        && second.is_none_or(vector)
                        && vector(dst)
                        && partner.is_none_or(vector)
                },
                |out| {
                    let (first, second) = op.inputs();
                    out.push(first);
                    out.extend(second);
                },
                |out| {
                    let (dst, partner) = op.outputs();
                    out.push(dst);
                    out.extend(partner);
                },
            ),
            Self::ArmSimdLong(op) => query
                .portable(
                    || op.shape_valid(),
                    |out| out.extend(op.sources()),
                    |out| out.extend(op.destinations()),
                )
                .fp(!op.shape_valid() || op.updates_qc()),
            Self::ArmSimdNarrow(op) => query
                .portable(
                    || op.shape_valid(),
                    |out| out.extend(op.sources()),
                    |out| out.extend(op.destinations()),
                )
                .fp(!op.shape_valid() || op.updates_qc()),
            Self::ArmSimdSaturating(op) => query
                .portable(
                    || op.shape_valid(),
                    |out| out.extend(op.sources()),
                    |out| out.extend(op.destinations()),
                )
                .fp(true),
            Self::HvxMemory(op) => query
                .portable(
                    || hvx_memory(op),
                    |out| out.extend(op.sources()),
                    |out| out.extend(op.dests()),
                )
                .memory(if op.is_load() {
                    Memory::Read
                } else {
                    Memory::Write
                })
                .observable(),
            Self::HvxIndexed(op) => query
                .portable(
                    || hvx_indexed(op),
                    |out| out.extend(op.sources()),
                    |out| out.extend(op.dests()),
                )
                .memory(Memory::from_access(op.reads_memory(), op.writes_memory()))
                .observable(),

            Self::HexFp {
                dst,
                src1,
                src2,
                op,
            } => query.hex_fp(
                *dst,
                None,
                &[*src1, *src2],
                !matches!(op, HexFpOp::SfClass | HexFpOp::DfClass),
            ),
            Self::HexFp3 {
                dst,
                src1,
                src2,
                src3,
                lib,
                ..
            } => query.hex_fp(*dst, None, &[*src1, *src2, *src3], !*lib),
            Self::HexFpRecip {
                dst,
                pred,
                src1,
                src2,
                ..
            } => query.hex_fp(*dst, *pred, &[*src1, *src2], true),
            Self::HexFpDf {
                dst,
                src1,
                src2,
                src3,
                op,
            } => {
                let inputs = [*src1, *src2, *src3];
                // DfMpyFix encodes a third operand but does not read it.
                let reads = if *op == HexDfOp::DfMpyFix { 2 } else { 3 };
                query.hex_fp_operands(*dst, None, &inputs, reads, *op == HexDfOp::DfMpyHh)
            }
            Self::HexFpScFma {
                dst,
                src1,
                src2,
                src3,
                scale,
            } => query.hex_fp(*dst, None, &[*src1, *src2, *src3, *scale], true),
            Self::HexCabacDecBin {
                dst,
                pred,
                src1,
                src2,
            } => query.portable(
                || [*dst, *src1, *src2, *pred].into_iter().all(integer),
                |out| {
                    out.push(*src1);
                    out.push(*src2);
                },
                |out| out.extend([*dst, *pred]),
            ),
            Self::HexTlbMatch { dst, src1, src2 } => query.portable(
                || [*dst, *src1, *src2].into_iter().all(integer),
                |out| {
                    out.push(*src1);
                    out.push(*src2);
                },
                |out| out.push(*dst),
            ),
            Self::RvFp {
                dst,
                fcsr_dst,
                src1,
                src2,
                src3,
                fcsr_src,
                rm_field,
                xlen,
                ..
            } => query
                .portable(
                    || matches!(xlen, 32 | 64) && *rm_field < 8,
                    |out| {
                        out.push(*src1);
                        out.push(*src2);
                        out.push(*src3);
                        out.push(*fcsr_src);
                    },
                    |out| out.extend([*dst, *fcsr_dst]),
                )
                .exit_if(*rm_field >= 5),
            Self::RvIntCrypto {
                dst,
                src1,
                src2,
                xlen,
                ..
            } => query.portable(
                || matches!(xlen, 32 | 64),
                |out| {
                    out.push(*src1);
                    out.push(*src2);
                },
                |out| out.push(*dst),
            ),
            Self::RvVector {
                xlen,
                rs1,
                rs2,
                state,
                ..
            } => query
                .portable(
                    || matches!(xlen, 32 | 64),
                    |out| {
                        out.push(*rs1);
                        out.push(*rs2);
                        out.extend(state.x_srcs.iter().copied().filter(|r| !r.is_imm()));
                        out.extend(state.f_srcs.iter().copied().filter(|r| !r.is_imm()));
                        out.extend(
                            [
                                state.fcsr_src,
                                state.vl_src,
                                state.vtype_src,
                                state.vstart_src,
                                state.vcsr_src,
                            ]
                            .into_iter()
                            .filter(|r| !r.is_imm()),
                        );
                    },
                    |out| {
                        out.extend(state.x_dsts.iter().copied().filter(|r| !r.is_imm()));
                        out.extend(state.f_dsts.iter().copied().filter(|r| !r.is_imm()));
                        out.extend(
                            [
                                state.fcsr_dst,
                                state.vl_dst,
                                state.vtype_dst,
                                state.vstart_dst,
                                state.vcsr_dst,
                            ]
                            .into_iter()
                            .filter(|r| !r.is_imm()),
                        );
                    },
                )
                .memory(Memory::ReadWrite),
            _ => unreachable!("incorrect guest family dispatch for {self:?}"),
        }
    }
}

fn system_access(op: &rax_model_hexagon::decode::SystemOperation<VReg>) -> Memory {
    use rax_model_hexagon::decode::{DmaCommand::*, SystemOperation};
    match op {
        SystemOperation::Dma(op)
            if matches!(
                op.command,
                Start | Link | Resume | Wait | Poll | Pause | Sync
            ) =>
        {
            Memory::ReadWrite
        }
        SystemOperation::PhysicalLoad { .. } => Memory::Read,
        SystemOperation::MemoryCopy { .. } => Memory::ReadWrite,
        _ => Memory::None,
    }
}

// Staged half-writes publish at commit, even in a packet without a C19:18 transfer.
fn clock_destinations(out: &mut Registers<'_>, profile: Profile) {
    use HexagonReg::*;
    let regs: &[HexagonReg] = match profile {
        Profile::None => &[],
        Profile::Cycle => &[UpCycleLo, UpCycleHi],
        Profile::CycleAndTimer => &[
            PktCountLo, PktCountHi, UpCycleLo, UpCycleHi, UTimerLo, UTimerHi,
        ],
    };
    out.extend(regs.iter().map(|&r| VReg::Arch(ArchReg::Hexagon(r))));
}

impl Query<'_> {
    fn hex_fp(self, dst: VReg, pred: Option<VReg>, inputs: &[VReg], sticky: bool) -> Contract {
        self.hex_fp_operands(dst, pred, inputs, inputs.len(), sticky)
    }

    // Even non-sticky forms can trap on USR at packet entry.
    fn hex_fp_operands(
        self,
        dst: VReg,
        pred: Option<VReg>,
        inputs: &[VReg],
        reads: usize,
        sticky: bool,
    ) -> Contract {
        let usr = VReg::Arch(ArchReg::Hexagon(HexagonReg::Usr));
        self.portable(
            || integer(dst) && pred.is_none_or(integer) && inputs.iter().copied().all(integer),
            |out| {
                out.extend(inputs[..reads].iter().copied());
                out.push(usr);
            },
            |out| {
                out.push(dst);
                out.extend(pred);
                if sticky {
                    out.push(usr);
                }
            },
        )
        .hexagon_fp()
    }

    fn commit(self, profile: Profile) -> Contract {
        let mut rule = self
            .portable(
                || true,
                |out| out.extend(hexagon_packets::boundary_sources()),
                |out| clock_destinations(out, profile),
            )
            .memory(Memory::Write)
            .packet();
        rule.clocks = Some(profile);
        rule
    }
}
