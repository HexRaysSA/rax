//! Checked packet transfers. The leaf before the access materializes
//! the alignment guard and request. The next leaf consumes the reply.
//! No host pointer or continuation address is present in guest state.
use super::*;
use crate::error::MemoryAccessKind::{self, Read, Write};
use crate::smir::ir::types::{Address, MemWidth, SignExtend};

#[derive(Default)]
pub(super) struct Transfers {
    guard: Option<(MemWidth, MemoryAccessKind, bool)>,
    boundaries: Vec<memory::Boundary>,
    modify_write: Option<MemWidth>,
    frame_store: bool,
}

impl Transfers {
    pub(super) fn locked(&self) -> bool {
        matches!(
            self.boundaries.last().map(|b| b.kind),
            Some(TransferKind::LoadLocked(_) | TransferKind::StoreConditional(_))
        )
    }

    fn accepts(&self, next: TransferKind) -> bool {
        use Action::*;
        use TransferKind::{Indexed, Scalar, Vector};
        match self.boundaries.as_slice() {
            [] => true,
            [first] => match first.kind {
                Indexed(plan) => plan.gather().is_some_and(
                    |(result, mask)| matches!(next, Vector(line) if line.consumes(result, mask)),
                ),
                _ if matches!(next, Indexed(_)) => {
                    matches!(next, Indexed(plan) if plan.gather().is_none())
                        && (matches!(first.kind, Scalar(Load | LoadBytes | Store, _))
                            || matches!(first.kind, Vector(line) if line.aligned() && line.is_load()))
                }
                Scalar(Load | LoadBytes, _) => {
                    matches!(next, Scalar(Load | LoadBytes | Store | ModifyRead, _))
                        || matches!(next, Vector(line) if line.aligned())
                }
                Scalar(Store, _) => {
                    matches!(next, Scalar(Load | LoadBytes | Store, _))
                        || matches!(next, Vector(line) if line.aligned() && !line.is_load())
                }
                // The decoder checks revision and issue slot. VMEMU occupies
                // both memory ports, regardless of scalar predication.
                Vector(line) if line.aligned() && line.is_load() => {
                    matches!(next, Scalar(Load | LoadBytes | Store | ModifyRead, _))
                        || matches!(next, Vector(store) if store.aligned() && !store.is_load())
                }
                _ => false,
            },
            _ => false,
        }
    }

    fn pending_gather(&self) -> bool {
        matches!(self.boundaries.last().map(|b| b.kind),
            Some(TransferKind::Indexed(plan)) if plan.gather().is_some())
    }

    pub(super) fn vector(&mut self, kind: TransferKind, resume: usize) -> Option<()> {
        if self.guard.is_some() || self.modify_write.is_some() || !self.accepts(kind) {
            return None;
        }
        self.frame_store = false;
        self.boundaries.push(memory::Boundary { kind, resume });
        Some(())
    }

    pub(super) fn finish(self, body: &[SmirOp]) -> Option<Vec<memory::Boundary>> {
        if self.guard.is_some()
            || self.modify_write.is_some()
            || self.pending_gather()
            || (self.boundaries.len() == 2 && !independent_request(body))
        {
            return None;
        }
        Some(self.boundaries)
    }
}

/// A scalar load may forward store data (V69 §5.6). HVX loads may also
/// supply scatter offsets. Only the base address and enable take part
/// in the preview, and both must be independent of the first reply.
fn independent_request(body: &[SmirOp]) -> bool {
    use OpKind as K;
    let mut dependent = std::collections::HashSet::new();
    let mut reading = false;
    let mut flags = false;
    for op in body {
        if !reading {
            match op.kind {
                K::Store { .. } | K::PredStore { .. } => return true,
                K::HvxIndexed(op) => {
                    dependent.extend(op.dests());
                    reading = true;
                }
                K::HvxMemory(op) => {
                    if !op.is_load() {
                        return true;
                    }
                    dependent.extend(op.dests());
                    reading = true;
                }
                K::Load { dst, .. } | K::PredLoad { dst, .. } | K::HexagonLoadBytes { dst, .. } => {
                    dependent.insert(dst);
                    reading = true;
                }
                _ => {}
            }
            continue;
        }
        let uses_reply = |reg: &VReg| dependent.contains(reg);
        match &op.kind {
            // A current or temporary line may supply scatter offsets and
            // data. A scatter never hands off to an external device. Only
            // its region (base, M) participates in the preview.
            K::HvxIndexed(op) => return !uses_reply(&op.base) && !uses_reply(&op.modifier),
            K::HvxMemory(op) => {
                return !uses_reply(&op.base) && !op.pred.is_some_and(|(p, _)| uses_reply(&p));
            }
            K::Store { addr, .. } => return !addr.regs().iter().any(uses_reply),
            K::PredStore { addr, cond, .. } => {
                return !uses_reply(cond) && !addr.regs().iter().any(uses_reply);
            }
            K::Load { .. } | K::PredLoad { .. } | K::HexagonLoadBytes { .. } => {
                return !op.kind.source_vregs().iter().any(uses_reply);
            }
            _ => {}
        }
        let from_load = op.kind.source_vregs().iter().any(uses_reply)
            || (matches!(op.kind, K::SetCC { .. }) && flags);
        if matches!(op.kind, K::Cmp { .. }) {
            flags = from_load;
        }
        if from_load
            && matches!(
                op.kind,
                K::CheckMemoryAlignment { .. } | K::HexagonCheckGprWrites { .. }
            )
        {
            return false;
        }
        for dst in op.kind.dests() {
            if from_load {
                dependent.insert(dst);
            } else {
                dependent.remove(&dst);
            }
        }
    }
    false
}

impl<H: Host> Compiler<'_, H> {
    fn address(&mut self, addr: &Address) -> Option<()> {
        match *addr {
            Address::Direct(base) => self.read(A, base)?,
            Address::BaseOffset { base, offset, .. } => {
                self.read(A, base)?;
                self.constant(Add, offset as u64);
            }
            Address::BaseIndexScale {
                base,
                index,
                scale: scale @ (1 | 2 | 4 | 8),
                disp,
                ..
            } => {
                self.read(A, index)?;
                if scale != 1 {
                    self.constant(Shl, u64::from(scale.trailing_zeros()));
                }
                if let Some(base) = base {
                    self.read(B, base)?;
                    self.host.binary(Add, W64);
                }
                self.constant(Add, disp as i64 as u64);
            }
            Address::Absolute(value) => self.host.immediate(A, value),
            Address::GpRel { offset } => {
                self.read(A, VReg::Arch(ArchReg::Hexagon(HexagonReg::Gp)))?;
                self.constant(Add, offset as i64 as u64);
            }
            _ => return None,
        }
        Some(())
    }

    fn request(
        &mut self,
        addr: &Address,
        cond: Option<VReg>,
        address: usize,
        enabled: usize,
    ) -> Option<()> {
        self.address(addr)?;
        self.host.store(address, A);
        if let Some(cond) = cond {
            self.read(A, cond)?;
            self.constant(And, 1);
        } else {
            self.host.immediate(A, 1);
        }
        self.host.store(enabled, A);
        Some(())
    }

    fn boundary(
        &mut self,
        addr: &Address,
        cond: Option<VReg>,
        width: MemWidth,
        action: Action,
    ) -> Option<()> {
        let kind = TransferKind::Scalar(action, memory::width(width)?);
        self.checked_transfer(addr, cond, width, action.access(), kind)
    }

    fn checked_transfer(
        &mut self,
        addr: &Address,
        cond: Option<VReg>,
        width: MemWidth,
        access: MemoryAccessKind,
        kind: TransferKind,
    ) -> Option<()> {
        let guard = self.transfers.guard.take()?;
        if guard != (width, access, cond.is_some()) || !self.transfers.accepts(kind) {
            return None;
        }
        self.transfers.frame_store = false;
        self.request(addr, cond, memory::ADDRESS, memory::ENABLED)?;
        self.transfers.boundaries.push(memory::Boundary {
            resume: self.host.finish(),
            kind,
        });
        Some(())
    }

    pub(super) fn instruction_invalidate(&mut self, base: VReg) -> Option<()> {
        if self.transfers.guard.is_some() || !self.transfers.boundaries.is_empty() {
            return None;
        }
        self.read(A, base)?;
        self.host.store(memory::ADDRESS, A);
        self.transfers.boundaries.push(memory::Boundary {
            resume: self.host.finish(),
            kind: TransferKind::InstructionInvalidate,
        });
        Some(())
    }

    pub(super) fn register_request(
        &mut self,
        index: VReg,
        value: Option<VReg>,
        dst: Option<VReg>,
        kind: TransferKind,
    ) -> Option<()> {
        if self.transfers.guard.is_some() || !self.transfers.boundaries.is_empty() {
            return None;
        }
        self.read(A, index)?;
        self.host.store(memory::ADDRESS, A);
        if let Some(value) = value {
            self.read(A, value)?;
            self.host.store(memory::VALUE, A);
        }
        self.transfers.boundaries.push(memory::Boundary {
            resume: self.host.finish(),
            kind,
        });
        if let Some(dst) = dst {
            self.host.load(A, memory::VALUE);
            self.write(dst, W32)?;
        }
        Some(())
    }

    pub(super) fn global_range(
        &mut self,
        command: crate::isa::hexagon::decode::L2GlobalCommand,
        [mask, compare]: [VReg; 2],
    ) -> Option<()> {
        if self.transfers.guard.is_some() || !self.transfers.boundaries.is_empty() {
            return None;
        }
        // Physical page number fields, not virtual addresses. Keep match
        // bits outside the supplied mask so an impossible match stays so.
        for (reg, cell) in [(mask, memory::ADDRESS), (compare, memory::VALUE)] {
            self.read(A, reg)?;
            self.constant(And, 0x00ff_ffff);
            self.host.store(cell, A);
        }
        self.transfers.boundaries.push(memory::Boundary {
            resume: self.host.finish(),
            kind: TransferKind::GlobalRange(command),
        });
        Some(())
    }

    pub(super) fn copy_request(
        &mut self,
        destination: VReg,
        source: VReg,
        modifier: VReg,
    ) -> Option<()> {
        if self.transfers.guard.is_some() || !self.transfers.boundaries.is_empty() {
            return None;
        }
        // Marshal three 32-bit operands at the sole memory boundary.
        // VM translation and the packet store log are owned by the CPU.
        self.read(A, destination)?;
        self.host.store(memory::ADDRESS, A);
        self.read(A, modifier)?;
        self.constant(Shl, 32);
        self.read(B, source)?;
        self.host.binary(Or, W64);
        self.host.store(memory::VALUE, A);
        self.transfers.boundaries.push(memory::Boundary {
            resume: self.host.finish(),
            kind: TransferKind::MemoryCopy,
        });
        Some(())
    }

    pub(super) fn tlb_request(
        &mut self,
        op: crate::isa::hexagon::decode::TlbOperation<VReg>,
    ) -> Option<()> {
        if self.transfers.guard.is_some() || !self.transfers.boundaries.is_empty() {
            return None;
        }
        // Keep the 32-bit key and 64-bit entry independent. The VM owns
        // the associative table. Generated code owns both register pairs.
        self.read(A, op.argument.unwrap_or(VReg::imm(0)))?;
        self.host.store(memory::ADDRESS, A);
        if let Some([low, high]) = op.entry {
            self.read(A, high)?;
            self.constant(Shl, 32);
            self.read(B, low)?;
            self.host.binary(Or, W64);
        } else {
            self.host.immediate(A, 0);
        }
        self.host.store(memory::VALUE, A);
        self.transfers.boundaries.push(memory::Boundary {
            resume: self.host.finish(),
            kind: TransferKind::Tlb(op.command),
        });
        if let Some(dst) = op.result {
            self.host.load(A, memory::VALUE);
            self.write(dst, W32)?;
        }
        if let Some(dst) = op.upper {
            self.host.load(A, memory::VALUE);
            self.constant(Shr, 32);
            self.write(dst, W32)?;
        }
        Some(())
    }

    pub(super) fn physical_load(&mut self, dst: VReg, low: VReg, high: VReg) -> Option<()> {
        if self.transfers.guard.is_some() || !self.transfers.boundaries.is_empty() {
            return None;
        }
        // Keep all 36 bits in VALUE. The ordinary ADDRESS cell is for
        // virtual reads only. Materialize both inputs before writing Rd.
        self.read(A, high)?;
        self.constant(And, 0x01ff_ffff);
        self.constant(Shl, 11);
        self.host.store(memory::VALUE, A);
        self.read(A, low)?;
        self.constant(And, 0x7fc);
        self.host.load(B, memory::VALUE);
        self.host.binary(Or, W64);
        self.host.store(memory::VALUE, A);
        self.transfers.boundaries.push(memory::Boundary {
            resume: self.host.finish(),
            kind: TransferKind::Physical,
        });
        self.host.load(A, memory::VALUE);
        self.write(dst, W32)
    }

    pub(super) fn transfer(&mut self, op: &OpKind) -> Option<()> {
        use OpKind as K;
        match *op {
            K::Lea { dst, ref addr } => {
                self.address(addr)?;
                self.write(dst, W64)
            }
            K::CheckMemoryAlignment {
                ref addr,
                width,
                access: access @ (Read | Write),
                cond,
            } => {
                if self.transfers.guard.is_some()
                    || self.transfers.boundaries.len() >= 2
                    || self.transfers.modify_write.is_some()
                {
                    return None;
                }
                if (width, access, cond) != (MemWidth::B32, Write, None) {
                    memory::width(width)?;
                }
                self.request(addr, cond, memory::GUARD_ADDRESS, memory::GUARD_ENABLED)?;
                self.transfers.guard = Some((width, access, cond.is_some()));
                Some(())
            }
            K::Load {
                dst,
                ref addr,
                width,
                sign,
            }
            | K::PredLoad {
                dst,
                ref addr,
                width,
                signed: sign,
                ..
            } => {
                let cond = if let K::PredLoad { cond, .. } = *op {
                    Some(cond)
                } else {
                    None
                };
                if !matches!(
                    dst,
                    VReg::Virtual(_) | VReg::Arch(ArchReg::Hexagon(HexagonReg::R(0..=31)))
                ) {
                    return None;
                }
                // V69 §11.6. A MEMOP has one write-alignment check, an
                // unsigned read and a same-width store. Its ordinary SMIR
                // arithmetic is emitted in the second leaf.
                let action = if self.transfers.guard == Some((width, Write, false)) {
                    if cond.is_some()
                        || !matches!(width, MemWidth::B1 | MemWidth::B2 | MemWidth::B4)
                        || !matches!(dst, VReg::Virtual(_))
                        || sign != SignExtend::Zero
                    {
                        return None;
                    }
                    self.transfers.modify_write = Some(width);
                    Action::ModifyRead
                } else {
                    Action::Load
                };
                self.boundary(addr, cond, width, action)?;
                self.host.load(A, memory::VALUE);
                if sign == SignExtend::Sign {
                    self.extract(0, width.bytes() * 8, true)?;
                }
                if cond.is_some() {
                    // A fresh predicated pair temporary has a zero entry
                    // value. Its two consumers are themselves guarded.
                    if matches!(dst, VReg::Virtual(id) if !self.defined.get(id.0 as usize).copied().unwrap_or(false))
                    {
                        self.host.immediate(B, 0);
                    } else {
                        self.read(B, dst)?;
                    }
                    self.host.load(C, memory::ENABLED);
                    self.host.select();
                }
                self.write(dst, W64)
            }
            K::LoadExclusive {
                dst,
                ref addr,
                width: width @ (MemWidth::B4 | MemWidth::B8),
                ..
            } if matches!(dst, VReg::Virtual(_))
                || (width == MemWidth::B4
                    && matches!(dst, VReg::Arch(ArchReg::Hexagon(HexagonReg::R(0..=31))))) =>
            {
                self.checked_transfer(
                    addr,
                    None,
                    width,
                    Read,
                    TransferKind::LoadLocked(memory::width(width)?),
                )?;
                self.host.load(A, memory::VALUE);
                self.write(dst, W64)
            }
            K::StoreExclusive {
                status: status @ VReg::Virtual(_),
                src,
                ref addr,
                width: width @ (MemWidth::B4 | MemWidth::B8),
                ..
            } => {
                // A failed SC is a predicate result, even if the address
                // would fault on a normal store. The reservation service
                // determines whether there is an access to check at all.
                if self.transfers.guard.is_some() || !self.transfers.boundaries.is_empty() {
                    return None;
                }
                self.read(A, src)?;
                self.host.store(memory::VALUE, A);
                self.request(addr, None, memory::ADDRESS, memory::ENABLED)?;
                self.transfers.boundaries.push(memory::Boundary {
                    resume: self.host.finish(),
                    kind: TransferKind::StoreConditional(memory::width(width)?),
                });
                self.host.load(A, memory::VALUE);
                self.write(status, W32)
            }
            K::HexagonCheckFrame {
                sp: sp @ VReg::Virtual(_),
                limit: limit @ VReg::Arch(ArchReg::Hexagon(HexagonReg::FrameLimit)),
            } => {
                // Check once, after the saved pair has been staged. The
                // packet transaction drops that store if this check fails.
                if !std::mem::take(&mut self.transfers.frame_store) {
                    return None;
                }
                self.read(A, sp)?;
                self.read(B, limit)?;
                self.host.compare(Condition::Ult, W32)?;
                self.host.store(FRAME_FAULT, A);
                Some(())
            }
            K::HexagonZeroLine { ref addr } => {
                self.checked_transfer(addr, None, MemWidth::B32, Write, TransferKind::ZeroLine)
            }
            K::HexagonLoadBytes {
                dst: dst @ VReg::Virtual(_),
                ref addr,
                width: width @ (MemWidth::B2 | MemWidth::B4),
            } => {
                self.boundary(addr, None, width, Action::LoadBytes)?;
                self.host.load(A, memory::VALUE);
                self.write(dst, W32)
            }
            K::AtomicStore {
                src,
                ref addr,
                width: width @ (MemWidth::B4 | MemWidth::B8),
                order: crate::smir::ir::types::MemoryOrder::Release,
            } => {
                self.read(A, src)?;
                self.host.store(memory::VALUE, A);
                self.boundary(addr, None, width, Action::Release)
            }
            K::Store {
                src,
                ref addr,
                width,
            } => {
                self.read(A, src)?;
                self.host.store(memory::VALUE, A);
                if let Some(expected) = self.transfers.modify_write.take() {
                    if width != expected {
                        return None;
                    }
                    self.address(addr)?;
                    self.host.store(memory::ADDRESS, A);
                    Some(())
                } else {
                    self.boundary(addr, None, width, Action::Store)?;
                    self.transfers.frame_store = width == MemWidth::B8;
                    Some(())
                }
            }
            K::PredStore {
                ref src,
                cond,
                ref addr,
                width,
            } => {
                self.operand(A, src)?;
                self.host.store(memory::VALUE, A);
                self.boundary(addr, Some(cond), width, Action::Store)
            }
            _ => None,
        }
    }
}
