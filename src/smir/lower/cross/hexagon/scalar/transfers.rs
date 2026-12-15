//! Checked scalar transfers. The leaf before the access materializes
//! the alignment guard and request. The next leaf consumes the reply.
//! No host pointer or continuation address is present in guest state.
use super::*;
use crate::error::MemoryAccessKind::{self, Read, Write};
use crate::smir::ir::types::{Address, MemWidth, SignExtend};

#[derive(Default)]
pub(super) struct Transfers {
    guard: Option<(MemWidth, MemoryAccessKind, bool)>,
    boundary: Option<memory::Boundary>,
    modify_write: Option<MemWidth>,
    frame_store: bool,
}

impl Transfers {
    pub(super) fn locked(&self) -> bool {
        matches!(
            self.boundary.as_ref().map(|b| b.kind),
            Some(TransferKind::LoadLocked(_) | TransferKind::StoreConditional(_))
        )
    }

    pub(super) fn finish(self) -> Option<Option<memory::Boundary>> {
        (self.guard.is_none() && self.modify_write.is_none()).then_some(self.boundary)
    }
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
        if guard != (width, access, cond.is_some()) || self.transfers.boundary.is_some() {
            return None;
        }
        self.request(addr, cond, memory::ADDRESS, memory::ENABLED)?;
        self.transfers.boundary = Some(memory::Boundary {
            resume: self.host.finish(),
            kind,
        });
        Some(())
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
                if self.transfers.guard.is_some() || self.transfers.boundary.is_some() {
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
            } => {
                // A failed SC is a predicate result, even if the address
                // would fault on a normal store. The reservation service
                // determines whether there is an access to check at all.
                if self.transfers.guard.is_some() || self.transfers.boundary.is_some() {
                    return None;
                }
                self.read(A, src)?;
                self.host.store(memory::VALUE, A);
                self.request(addr, None, memory::ADDRESS, memory::ENABLED)?;
                self.transfers.boundary = Some(memory::Boundary {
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
