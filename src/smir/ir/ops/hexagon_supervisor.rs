//! One 32-bit half of a slot-3 supervisor register transfer. S has a
//! seven-bit index. Even an unused read must perform the privilege check.
//! A swap stages the old GPR before reading the old supervisor register.
use crate::smir::ir::types::VReg;

#[derive(Clone, Copy, Debug)]
pub enum HexagonSupervisorOp {
    /// RTE reads the packet-entry ELR and releases exception state at commit.
    Return {
        dst: VReg,
    },
    Read {
        index: u8,
        dst: VReg,
    },
    Write {
        index: u8,
        src: VReg,
    },
    /// A fixed hardware-thread projection of IMASK (S10) or the
    /// STID.PRIO field (S2). Absent threads read zero and ignore writes.
    ReadThread {
        index: u8,
        thread: u8,
        dst: VReg,
    },
    WriteThread {
        index: u8,
        thread: u8,
        src: VReg,
    },
    /// SWI/CSWI target IPEND. SIAD/CIAD target IAD. Ordinary S writes cannot alter either.
    WriteInterrupt {
        auto_disable: bool,
        src: VReg,
    },
}

impl HexagonSupervisorOp {
    pub(crate) fn valid(self) -> bool {
        match self {
            Self::ReadThread { index, thread, .. } | Self::WriteThread { index, thread, .. } => {
                matches!(index, 2 | 10)
                    && usize::from(thread) < crate::isa::hexagon::hardware::MAX_THREADS
            }
            _ => self.index() < 128,
        }
    }

    pub(crate) fn index(self) -> u8 {
        match self {
            Self::Return { .. } => 3,
            Self::Read { index, .. }
            | Self::Write { index, .. }
            | Self::ReadThread { index, .. }
            | Self::WriteThread { index, .. } => index,
            Self::WriteInterrupt { auto_disable, .. } => {
                if auto_disable {
                    102
                } else {
                    101
                }
            }
        }
    }

    pub(crate) fn source(self) -> Option<VReg> {
        match self {
            Self::Read { .. } | Self::ReadThread { .. } | Self::Return { .. } => None,
            Self::Write { src, .. }
            | Self::WriteThread { src, .. }
            | Self::WriteInterrupt { src, .. } => Some(src),
        }
    }

    pub(crate) fn destination(self) -> Option<VReg> {
        match self {
            Self::Read { dst, .. } | Self::ReadThread { dst, .. } | Self::Return { dst } => {
                Some(dst)
            }
            Self::Write { .. } | Self::WriteThread { .. } | Self::WriteInterrupt { .. } => None,
        }
    }
}

impl crate::isa::hexagon::decode::SystemOperation<VReg> {
    /// SYSTEM uses GPR inputs and GPR or late predicate results. Reject synthetic operands
    /// before entering a packet or touching the physical address space.
    pub(crate) fn valid(self) -> bool {
        use crate::isa::hexagon::decode::{SystemOperation, TlbCommand};
        use crate::smir::ir::types::{ArchReg, HexagonReg};
        if let SystemOperation::MemoryCopy {
            destination,
            source,
            modifier,
        } = self
        {
            let gpr = |r| matches!(r, VReg::Arch(ArchReg::Hexagon(HexagonReg::R(0..=31))));
            return gpr(destination)
                && gpr(source)
                && matches!(modifier, VReg::Arch(ArchReg::Hexagon(HexagonReg::M(0..=1))));
        }
        if let SystemOperation::L2Address { base, predicate } = self {
            return matches!(base, VReg::Arch(ArchReg::Hexagon(HexagonReg::R(0..=31))))
                && matches!(
                    predicate,
                    None | Some(VReg::Arch(ArchReg::Hexagon(HexagonReg::P(0..=3))))
                );
        }
        if let SystemOperation::Dma(op) = self
            && op.command.registers() != (op.first.is_some(), op.second.is_some(), op.dst.is_some())
        {
            return false;
        }
        if let SystemOperation::Thread { command, mask } = self
            && command.uses_mask() != mask.is_some()
        {
            return false;
        }
        if let SystemOperation::CacheTag(op) = self
            && (op.command.has_input() != op.value.is_some()
                || op.command.reads_array() != op.dst.is_some())
        {
            return false;
        }
        if let SystemOperation::InstructionCache(op) = self
            && (op.command.has_input() != op.value.is_some()
                || op.command.reads_array() != op.dst.is_some())
        {
            return false;
        }
        fn pair([lo, hi]: [VReg; 2]) -> bool {
            matches!((lo,hi),
                    (VReg::Arch(ArchReg::Hexagon(HexagonReg::R(n))), VReg::Arch(ArchReg::Hexagon(HexagonReg::R(m))))
                    if n < 32 && n&1==0 && m==n+1)
        }
        if let SystemOperation::L2Global {
            command,
            pages: Some(regs),
        } = self
            && (command == crate::isa::hexagon::decode::L2GlobalCommand::Unlock || !pair(regs))
        {
            return false;
        }
        if let SystemOperation::Tlb(op) = self {
            if op.command.has_pair() != op.entry.is_some()
                || op.command.has_argument() != op.argument.is_some()
                || op.command.has_result() != op.result.is_some()
                || (op.command == TlbCommand::Read) != op.upper.is_some()
                || op.entry.is_some_and(|regs| !pair(regs))
                || op
                    .result
                    .zip(op.upper)
                    .is_some_and(|(lo, hi)| !pair([lo, hi]))
            {
                return false;
            }
        }
        self.sources()
            .chain(self.destinations())
            .all(|reg| matches!(reg, VReg::Arch(ArchReg::Hexagon(HexagonReg::R(0..=31)))))
    }
}

impl crate::isa::hexagon::decode::SystemOperation<VReg> {
    /// A handwritten solo boundary does not authorize an arbitrary
    /// companion. Check the original packet with the ISA issue rules
    /// and require its final operation to match the supplied operands.
    pub(crate) fn valid_alu_group(self, ops: &[super::SmirOp], index: usize) -> bool {
        use super::OpKind as K;
        use crate::isa::hexagon::decode::{DecodedInsn, PacketRules, packet_word};
        use crate::smir::ir::types::{ArchReg, HexagonReg};
        if !self.permits_alu() || !self.valid() {
            return false;
        }
        let Some(start) = ops[..index]
            .iter()
            .rposition(|op| matches!(op.kind, K::HexagonPacketBegin))
        else {
            return false;
        };
        let Some(end) = ops[index + 1..]
            .iter()
            .find(|op| op.kind.hexagon_clock_profile().is_some())
        else {
            return false;
        };
        let K::HexagonEncodedCommit { isa, words } = end.kind else {
            return false;
        };
        let span = (end.guest_pc as u32).wrapping_sub(ops[start].guest_pc as u32);
        if !matches!(span, 4 | 8 | 12) || ops[index].guest_pc != end.guest_pc {
            return false;
        }
        let last = span as usize / 4;
        if words[last + 1..].iter().any(|&w| w != 0) {
            return false;
        }
        // No other packet service, memory effect or trap can be smuggled
        // into a lifted ALU group. Register claims are bookkeeping.
        for (i, peer) in ops.iter().enumerate().skip(start + 1) {
            if peer.kind.hexagon_clock_profile().is_some() {
                break;
            }
            if i != index
                && peer.kind.has_side_effects()
                && !matches!(peer.kind, K::HexagonCheckGprWrites { .. })
            {
                return false;
            }
        }
        let mut rules = PacketRules::default();
        let mut extension = None;
        for (i, &word) in words[..=last].iter().enumerate() {
            let parse = word >> 14 & 3;
            if parse == 0 || (parse == 3) != (i == last) || !rules.word(word) {
                return false;
            }
            let Ok((decoded, _)) = packet_word(word, extension.take(), isa) else {
                return false;
            };
            if !rules.accept(&decoded.insn, decoded.opcode, isa) {
                return false;
            }
            if let DecodedInsn::ImmExt { value } = decoded.insn {
                extension = Some(value);
            }
        }
        rules.predicate_error().is_none()
            && rules.machine.is_some_and(|command| {
                command.map(
                    |r| VReg::Arch(ArchReg::Hexagon(HexagonReg::R(r))),
                    |p| VReg::Arch(ArchReg::Hexagon(HexagonReg::P(p))),
                    |m| VReg::Arch(ArchReg::Hexagon(HexagonReg::M(m))),
                ) == self
            })
    }
}
