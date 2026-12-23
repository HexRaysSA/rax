//! Reuse normal translation and the packet's buffered store log.
//! Resolve both active slots before either can require external MMIO.
use crate::cpu::HexagonVcpu;
use crate::decode::{MemSign, MemWidth};
use crate::hardware::icache::Change as CacheAction;
use crate::memory_access::width_bytes;
use rax_core::error::{Error, Result};
use rax_smir::lower::cross::hexagon::{Access, Action, Transfer, TransferKind, VectorIo};

/// A checked MEMOP mapping lives for this one call to NativePacket::compute.
/// It never enters the executable cache or the guest register image.
struct Update {
    address: u32,
    width: MemWidth,
    logical: u64,
}

#[derive(Default)]
pub(super) struct Service {
    update: Option<Update>,
    // A gather consumes both vector memory slots. Its only possible
    // following store is the Vtmp.new destination in the same packet.
    gather: bool,
    pub(super) scatter_adds: u8,
    pub(super) dma: Option<crate::HexagonDma>,
    pub(super) cache: Option<CacheAction>,
    pub(super) tlb: Option<crate::hardware::tlb::Change>,
    following: Option<(Access, Result<u64>)>,
}

fn check_alignment(
    pc: u32,
    address: u32,
    width: MemWidth,
    access: rax_core::error::MemoryAccessKind,
) -> Result<u32> {
    let alignment = width_bytes(width);
    if address % alignment != 0 {
        return Err(Error::AlignmentFault {
            pc: u64::from(pc),
            address: u64::from(address),
            alignment,
            access,
        });
    }
    Ok(alignment)
}

impl HexagonVcpu {
    fn map_transfer(&self, pc: u32, key: Access) -> Result<u64> {
        let TransferKind::Scalar(action, width) = key.kind else {
            return Err(Error::Emulator("unexpected paired Hexagon transfer".into()));
        };
        let access = action.access();
        check_alignment(pc, key.address, width, access)?;
        match action {
            Action::ModifyRead => self.memop_address(key.address, width),
            Action::ModifyWrite => Err(Error::Emulator(
                "unexpected native Hexagon writeback".into(),
            )),
            Action::Release | Action::LoadBytes => self.logical_address(key.address, access),
            Action::Store | Action::Load => self.scalar_address(key.address, access, width),
        }
    }

    // A map walk reads ordinary page-table RAM, never the target. An
    // external scalar device needs direct execution before either data
    // access. Save a later error for its own slot (V69 §8.10). Vector
    // lines use the checked multi-span path and never request an MMIO exit.
    fn prepare_following(&self, pc: u32, next: Option<Access>, service: &mut Service) -> bool {
        if let Some(
            key @ Access {
                kind: TransferKind::Scalar(..),
                ..
            },
        ) = next
        {
            let mapped = self.map_transfer(pc, key);
            if mapped.as_ref().is_ok_and(|&logical| Self::is_mmio(logical)) {
                return false;
            }
            service.following = Some((key, mapped));
        }
        true
    }

    fn transfer_vector(
        &self,
        address: u32,
        vector: VectorIo<'_>,
        service: &mut Service,
    ) -> Result<()> {
        // HVX byte lanes are independent of scalar byte order.
        let mut bytes = [0; 128];
        match vector {
            VectorIo::Indexed(io) => {
                use rax_smir::lower::cross::hexagon::IndexOp;
                service.gather = matches!(io.operation, IndexOp::Gather(_));
                self.transfer_indexed(io, &mut service.scatter_adds)
            }
            VectorIo::Load(cells) => {
                self.read_virtual(address, &mut bytes, true)?;
                for (cell, chunk) in cells.iter_mut().zip(bytes.chunks_exact(8)) {
                    *cell = u64::from_le_bytes(chunk.try_into().unwrap());
                }
                Ok(())
            }
            VectorIo::Store(cells, mask) => {
                for (chunk, cell) in bytes.chunks_exact_mut(8).zip(cells) {
                    chunk.copy_from_slice(&cell.to_le_bytes());
                }
                self.write_vector(address, &bytes, mask, service.gather)
            }
        }
    }

    pub(super) fn native_transfer(
        &self,
        pc: u32,
        request: Transfer<'_>,
        service: &mut Service,
    ) -> Result<Option<u64>> {
        let Transfer {
            address,
            kind,
            value,
            following,
            vector,
        } = request;
        let (action, width) = match kind {
            TransferKind::Vector(_) | TransferKind::Indexed(_) => {
                if !self.prepare_following(pc, following, service) {
                    return Ok(None);
                }
                self.transfer_vector(
                    address,
                    vector
                        .ok_or_else(|| Error::Emulator("missing native Hexagon vector".into()))?,
                    service,
                )?;
                return Ok(Some(0));
            }
            TransferKind::MemoryCopy => {
                if following.is_some() {
                    return Ok(None);
                }
                self.memory_copy(address, value as u32, (value >> 32) as u32)?;
                return Ok(Some(0));
            }
            TransferKind::Dma(command) => {
                if following.is_some()
                    || (command.monitor_only() && !self.hardware().is_some_and(|hw| hw.monitor()))
                    || self.hardware().is_some_and(|hw| hw.read(29) & 255 < 0x68)
                {
                    return Ok(None);
                }
                let (result, change) = self.issue_dma(command, address, value as u32)?;
                if command.synchronizes() {
                    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                }
                service.dma = change;
                return Ok(Some(u64::from(result)));
            }
            TransferKind::L2Address { lock } => {
                if following.is_some() || !self.hardware().is_some_and(|hw| hw.monitor()) {
                    return Ok(None);
                }
                let (result, change) = self.l2_by_address(address, lock)?;
                service.cache = change;
                return Ok(Some(u64::from(result)));
            }
            TransferKind::GlobalRange(command) => {
                if following.is_some() || !self.hardware().is_some_and(|hw| hw.monitor()) {
                    return Ok(None);
                }
                service.cache = Some(CacheAction::global(command, [address, value as u32]));
                return Ok(Some(0));
            }
            TransferKind::CacheTag(command) => {
                let Some(hw) = self.hardware().filter(|hw| hw.monitor()) else {
                    return Ok(None);
                };
                if following.is_some() {
                    return Ok(None);
                }
                let (result, change) = hw.request_tag(command, address, value as u32);
                service.cache = change;
                return Ok(Some(u64::from(result)));
            }
            TransferKind::InstructionIndex(command) => {
                let Some(hw) = self
                    .hardware()
                    .filter(|hw| hw.monitor() && hw.supports_icache(command))
                else {
                    return Ok(None);
                };
                if following.is_some() {
                    return Ok(None);
                }
                let (result, change) = hw.request_icache(command, address, value as u32);
                service.cache = change;
                return Ok(Some(u64::from(result)));
            }
            TransferKind::InstructionInvalidate => {
                if following.is_some() {
                    return Ok(None);
                }
                service.cache = self.instruction_invalidation(address)?;
                return Ok(Some(0));
            }
            TransferKind::Tlb(command) => {
                let Some(hw) = self
                    .hardware()
                    .filter(|hw| hw.monitor() && !hw.lock_busy(command))
                else {
                    return Ok(None);
                };
                if following.is_some() {
                    return Ok(None);
                }
                let reply = hw.request_tlb(command, address, value);
                service.tlb = reply.change;
                return Ok(Some(reply.value));
            }
            TransferKind::Physical => {
                if following.is_some() || value >= (1 << 36) || value & 3 != 0 {
                    return Ok(None);
                }
                return self
                    .read_physical_word(value)
                    .map(|word| Some(u64::from(word)));
            }
            TransferKind::ZeroLine => {
                self.zero_cache_line(pc, address)?;
                return Ok(Some(0));
            }
            TransferKind::LoadLocked(width) => {
                check_alignment(pc, address, width, rax_core::error::MemoryAccessKind::Read)?;
                return self.load_locked_value(address, width).map(Some);
            }
            TransferKind::StoreConditional(width) => {
                // SMIR exclusive status is zero on success. The second
                // leaf turns it into a full Hexagon predicate byte.
                let success = self.store_conditional_value(address, width, value)?;
                return Ok(Some(u64::from(!success)));
            }
            TransferKind::Scalar(action, width) => (action, width),
        };
        let key = Access { address, kind };
        let logical = if matches!(action, Action::ModifyWrite) {
            let Some(target) = service
                .update
                .take()
                .filter(|u| u.address == address && u.width == width)
            else {
                return Err(Error::Emulator(
                    "unmatched native Hexagon MEMOP write".into(),
                ));
            };
            target.logical
        } else if let Some((expected, mapped)) = service.following.take() {
            if key != expected {
                return Err(Error::Emulator(
                    "native Hexagon transfer differs from mapping".into(),
                ));
            }
            mapped?
        } else {
            self.map_transfer(pc, key)?
        };
        if Self::is_mmio(logical) || !self.prepare_following(pc, following, service) {
            return Ok(None);
        }
        if matches!(action, Action::ModifyRead) {
            service.update = Some(Update {
                address,
                width,
                logical,
            });
        }
        let reply = match action {
            Action::LoadBytes => u64::from(self.read_unpack_bytes(logical, width_bytes(width))?),
            Action::Load if width == MemWidth::Double => self.read_u64(logical)?,
            Action::Load | Action::ModifyRead => {
                u64::from(self.load_mem(logical, width, MemSign::Unsigned)?)
            }
            Action::Store | Action::Release | Action::ModifyWrite => {
                if width == MemWidth::Double {
                    self.write_u64(logical, value)?;
                } else {
                    self.store_mem(logical, width, value as u32)?;
                }
                0
            }
        };
        Ok(Some(reply))
    }
}
