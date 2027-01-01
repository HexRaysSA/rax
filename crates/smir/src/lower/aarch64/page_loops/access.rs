//! Accesses with a translation from the guard of their loop.

use crate::ir::types::{Address, OpWidth, VReg};
use crate::lower::LowerError;

use super::super::Aarch64Lowerer;
use super::super::fast_tlb::FastTlbProbe;
use super::pin_slot;

/// The translation that an access uses.
struct PageAccess {
    pin: usize,
    register: Option<u8>,
    /// The base register that the pin contains.
    base: Option<u8>,
}

/// The immediate of a load or store for a distance of `offset` bytes, for one or
/// two elements of `unit` bytes.
fn immediate(offset: i64, unit: u32, elements: u32) -> Option<u32> {
    let unit = i64::from(unit);
    if offset == 0 {
        return Some(0);
    }
    if offset % unit != 0 {
        return None;
    }
    let scaled = offset / unit;
    match elements {
        1 if (0..=0xfff).contains(&scaled) => Some(scaled as u32),
        2 if (-64..=63).contains(&scaled) => Some(scaled as u32 & 0x7f),
        _ => None,
    }
}

impl Aarch64Lowerer {
    /// The host register that a pin contains, given the register that no
    /// instruction of the loop writes and that is the base of every access.
    pub(super) fn pinned_base(&self, base: Option<VReg>) -> Option<u8> {
        self.host_register(base?)
    }

    /// The translation of the access of `bytes` bytes at `guest_pc` in the current
    /// block.
    fn page_access(&self, guest_pc: u64, bytes: u32) -> Option<PageAccess> {
        let linked = &self.linked.as_ref()?.pages;
        let pages = linked.pages.as_ref()?;
        let block = linked.block?;
        let &(pin, size) = linked.accesses.get(&(block, guest_pc))?;
        if size != bytes {
            return None;
        }
        let original = pages.original(block)?;
        let found = pages
            .loops
            .iter()
            .find(|found| found.fast_copy(original) == Some(block))?;
        Some(PageAccess {
            pin,
            register: linked.pins[pin],
            base: self.pinned_base(found.streams[pin].base),
        })
    }

    /// The host address of an access in the fast copy of a loop, or `None` if it
    /// has to translate its address. The access transfers `bytes` bytes in
    /// `elements` elements.
    pub(in super::super) fn try_emit_page_probe(
        &mut self,
        guest_pc: u64,
        addr: &Address,
        operands: &[VReg],
        bytes: u32,
        elements: u32,
    ) -> Result<Option<FastTlbProbe>, LowerError> {
        let Some(access) = self.page_access(guest_pc, bytes) else {
            return Ok(None);
        };
        let avoid = self.access_registers(addr, operands);
        let scratches = self.take_scratches(&avoid, 3, true)?;
        let [own, held_pin, spare] = [0, 1, 2].map(|index| scratches.registers[index]);
        let stack_bytes = scratches.stack_bytes();
        let pin = match access.register {
            Some(register) => register,
            None => {
                self.emit_state_access(held_pin, pin_slot(access.pin), true);
                held_pin
            }
        };

        // The host address is that of `host_addr`, plus `index` or `offset`.
        let mut host_addr = pin;
        let mut index = None;
        let mut offset = 0;
        let mut index_is_scaled = false;
        if access.base.is_some() {
            offset = match *addr {
                Address::BaseOffset { offset, .. } => offset,
                Address::BaseIndexScale { disp, .. } => disp.into(),
                _ => 0,
            };
            if let Address::BaseIndexScale {
                index: register,
                scale,
                ..
            } = *addr
            {
                let register = match self.host_register(register) {
                    Some(register) => register,
                    None => {
                        self.emit_fetch_stored(own, register, stack_bytes)?;
                        own
                    }
                };
                let scale = u32::from(scale);
                let is_encodable = scale == 1 || scale == bytes;
                if elements == 1 && offset == 0 && is_encodable {
                    index = Some(register);
                    index_is_scaled = scale != 1;
                } else {
                    let shift = scale.trailing_zeros();
                    self.emit_addsub_shifted(
                        own,
                        pin,
                        register,
                        false,
                        false,
                        0,
                        shift,
                        OpWidth::W64,
                    )?;
                    host_addr = own;
                }
            }
        } else {
            let mut address = self.held_address_register(addr);
            if address.is_none()
                && let Address::BaseOffset {
                    base,
                    offset: distance,
                    ..
                } = *addr
                && immediate(distance, bytes / elements, elements).is_some()
            {
                address = self.host_register(base);
                offset = if address.is_some() { distance } else { 0 };
            }
            let address = match address {
                Some(address) => address,
                None => {
                    self.emit_fast_tlb_addr(addr, own, spare, stack_bytes)?;
                    own
                }
            };
            if elements == 1 && offset == 0 {
                index = Some(address);
            } else {
                self.emit_addsub_reg(own, address, pin, false, false, OpWidth::W64)?;
                host_addr = own;
            }
        }
        let offset = match immediate(offset, bytes / elements, elements) {
            Some(offset) => offset,
            None => {
                if Self::signed_addsub_imm_fits(offset) {
                    self.emit_add_signed_imm(own, host_addr, offset, OpWidth::W64)?;
                } else {
                    self.emit_mov_imm(spare, offset, OpWidth::W64)?;
                    self.emit_addsub_reg(own, host_addr, spare, false, false, OpWidth::W64)?;
                }
                host_addr = own;
                0
            }
        };

        let is_free = |register: &u8| *register != host_addr && Some(*register) != index;
        let mut free = [spare, held_pin, own].into_iter().filter(is_free);
        // An access with an index transfers one register only.
        let first = free.next().unwrap_or(spare);
        let free = [first, free.next().unwrap_or(first)];
        Ok(Some(FastTlbProbe {
            scratches,
            host_addr,
            index,
            index_is_scaled,
            offset,
            free,
            branch_sites: Vec::new(),
            shared: None,
            recent: None,
            lookup: None,
        }))
    }
}
