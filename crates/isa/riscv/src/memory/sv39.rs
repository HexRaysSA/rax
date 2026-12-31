//! Uncached supervisor virtual-address translation for the RV64 virt profile.

use rax_core::attempt::{PAGE_BITS, Reach, Tables};
use rax_memory::log::AccessLog;
use rax_model_riscv::{Memory, Priv, Trap, cause};

pub(crate) const SATP_MODE_SHIFT: u32 = 60;
pub(crate) const SATP_MODE_SV39: u64 = 8;
const MSTATUS_SUM: u64 = 1 << 18;
const MSTATUS_MXR: u64 = 1 << 19;
/// Bits of `mstatus` that select the pages which a mode may access.
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub(crate) const ACCESS_RULES: u64 = MSTATUS_SUM | MSTATUS_MXR;
pub(super) const PAGE_SIZE: u64 = 1 << 12;
const PPN_MASK: u64 = (1 << 44) - 1;
const VPN_MASK: u64 = (1 << 9) - 1;
const PTE_VALID: u64 = 1;
const PTE_READ: u64 = 1 << 1;
const PTE_WRITE: u64 = 1 << 2;
const PTE_EXECUTE: u64 = 1 << 3;
const PTE_USER: u64 = 1 << 4;
const PTE_GLOBAL: u64 = 1 << 5;
const PTE_ACCESSED: u64 = 1 << 6;
const PTE_DIRTY: u64 = 1 << 7;
const PTE_RESERVED: u64 = !((1 << 54) - 1);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Access {
    Fetch,
    Load,
    Store,
    CacheManagement,
}

impl Access {
    pub(crate) fn access_fault(self, address: u64) -> Trap {
        Trap {
            cause: match self {
                Self::Fetch => cause::INSTR_ACCESS_FAULT,
                Self::Load => cause::LOAD_ACCESS_FAULT,
                Self::Store | Self::CacheManagement => cause::STORE_ACCESS_FAULT,
            },
            tval: address,
        }
    }

    fn page_fault(self, address: u64) -> Trap {
        Trap {
            cause: match self {
                Self::Fetch => cause::INSTR_PAGE_FAULT,
                Self::Load => cause::LOAD_PAGE_FAULT,
                Self::Store | Self::CacheManagement => cause::STORE_PAGE_FAULT,
            },
            tval: address,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Sv39 {
    pub(super) satp: u64,
    pub(super) privilege: Priv,
    pub(super) sum: bool,
    pub(super) mxr: bool,
}

struct Leaf {
    pte_address: u64,
    pte: u64,
    mapped: Mapped,
}

/// Result of a translation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Mapped {
    pub physical: u64,
    /// Binary logarithm of the number of bytes that the page table entry maps.
    pub size_log2: u32,
    /// Whether every address space has this mapping, because the entry or one
    /// that leads to it says so.
    pub is_global: bool,
}

impl Mapped {
    /// An address of a hart that does not translate.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    pub(crate) fn untranslated(address: u64) -> Self {
        Self {
            physical: address,
            size_log2: PAGE_SIZE.trailing_zeros(),
            is_global: false,
        }
    }
}

impl Sv39 {
    #[cfg(all(
        test,
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    pub(crate) fn for_test(satp: u64, privilege: Priv) -> Self {
        Self {
            satp,
            privilege,
            sum: false,
            mxr: false,
        }
    }

    /// The state in which `privilege` uses `satp` with the access rules in
    /// `status`, a value of `mstatus`. `None` if there is no translation.
    pub(crate) fn new(satp: u64, privilege: Priv, status: u64) -> Option<Self> {
        let translates = satp >> SATP_MODE_SHIFT == SATP_MODE_SV39 && privilege != Priv::Machine;
        translates.then_some(Self {
            satp,
            privilege,
            // User mode does not need the permission.
            sum: privilege == Priv::Supervisor && status & MSTATUS_SUM != 0,
            mxr: status & MSTATUS_MXR != 0,
        })
    }

    /// The state after a change of SUM alone.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    pub(crate) fn with_other_sum(self) -> Self {
        Self {
            sum: self.privilege == Priv::Supervisor && !self.sum,
            ..self
        }
    }

    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    pub(crate) fn satp(self) -> u64 {
        self.satp
    }

    /// A number that no other state has. It is not 0.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    pub(crate) fn key(self) -> u64 {
        // The mode in bits 63:60 of `satp` is 8.
        self.satp
            | u64::from(self.privilege == Priv::User) << 60
            | u64::from(self.sum) << 61
            | u64::from(self.mxr) << 62
    }

    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    pub(crate) fn privilege(self) -> Priv {
        self.privilege
    }

    /// The state that selects instruction translations. SUM and MXR affect data
    /// accesses only.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    pub(crate) fn fetch_identity(self) -> Self {
        Self {
            sum: false,
            mxr: false,
            ..self
        }
    }

    /// Resolve an instruction address that execution has reached before. A page
    /// whose A bit is clear is not reported, so looking ahead of the PC never
    /// changes the page tables.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    pub(crate) fn inspect_accessed(self, memory: &dyn Memory, address: u64) -> Option<Mapped> {
        let leaf = self.walk(memory, address, Access::Fetch).ok()?;
        (leaf.pte & PTE_ACCESSED != 0).then_some(leaf.mapped)
    }

    pub(crate) fn asid(self) -> u16 {
        (self.satp >> 44) as u16
    }

    /// The page tables, for an owner that observes execution.
    pub(crate) fn tables(self) -> Tables {
        Tables {
            root: (self.satp & PPN_MASK) << 12,
            upper: 0,
            tag: self.asid().into(),
        }
    }

    /// Resolve an architectural access and atomically publish any A/D update,
    /// also to `log`.
    pub(crate) fn translate(
        self,
        memory: &mut dyn Memory,
        log: &mut AccessLog,
        address: u64,
        access: Access,
    ) -> Result<u64, Trap> {
        self.map(memory, log, address, access)
            .map(|mapped| mapped.physical)
    }

    /// [`translate`](Self::translate) with the size of the page.
    pub(crate) fn map(
        self,
        memory: &mut dyn Memory,
        log: &mut AccessLog,
        address: u64,
        access: Access,
    ) -> Result<Mapped, Trap> {
        let required = PTE_ACCESSED
            | if access == Access::Store {
                PTE_DIRTY
            } else {
                0
            };
        loop {
            let leaf = self.walk(memory, address, access)?;
            let updated = leaf.pte | required;
            if updated == leaf.pte {
                return Ok(leaf.mapped);
            }
            if memory
                .compare_exchange_page_table_entry(leaf.pte_address, leaf.pte, updated)
                .map_err(|_| access.access_fault(address))?
            {
                log.table_entry(leaf.pte_address, 8, updated);
                return Ok(leaf.mapped);
            }
        }
    }

    /// The number of the page frame behind a data address, and which tables map
    /// it, regardless of the rights of the hart. The page tables do not change.
    pub(super) fn locate(self, memory: &dyn Memory, address: u64) -> Option<(u64, Reach)> {
        let leaf = self.find_leaf(memory, address, Access::Load).ok()?;
        let reach = if leaf.mapped.is_global {
            Reach::Everywhere
        } else {
            Reach::Root
        };
        Some((leaf.mapped.physical >> PAGE_BITS, reach))
    }

    /// Resolve diagnostic instruction fetch without changing the page tables.
    pub(super) fn inspect_fetch(self, memory: &dyn Memory, address: u64) -> Result<u64, Trap> {
        self.walk(memory, address, Access::Fetch)
            .map(|leaf| leaf.mapped.physical)
    }

    fn walk(self, memory: &dyn Memory, address: u64, access: Access) -> Result<Leaf, Trap> {
        debug_assert!(self.privilege != Priv::Machine);
        let leaf = self.find_leaf(memory, address, access)?;
        if self.permits(leaf.pte, access) {
            Ok(leaf)
        } else {
            Err(access.page_fault(address))
        }
    }

    /// The entry that maps `address`. `access` only selects the fault if there
    /// is none.
    #[inline(always)]
    fn find_leaf(self, memory: &dyn Memory, address: u64, access: Access) -> Result<Leaf, Trap> {
        let page_fault = access.page_fault(address);
        if (((address << 25) as i64) >> 25) as u64 != address {
            return Err(page_fault);
        }

        let mut table = (self.satp & PPN_MASK) << 12;
        let mut is_global = false;
        for level in (0..3).rev() {
            let lower_bits = 9 * level;
            let vpn = (address >> (12 + lower_bits)) & VPN_MASK;
            let pte_address = table + vpn * 8;
            let pte = memory
                .read_page_table_entry(pte_address)
                .map_err(|_| access.access_fault(address))?;
            if pte & PTE_VALID == 0
                || pte & (PTE_READ | PTE_WRITE) == PTE_WRITE
                || pte & PTE_RESERVED != 0
            {
                return Err(page_fault);
            }

            is_global |= pte & PTE_GLOBAL != 0;
            let ppn = (pte >> 10) & PPN_MASK;
            if pte & (PTE_READ | PTE_EXECUTE) == 0 {
                if pte & (PTE_USER | PTE_ACCESSED | PTE_DIRTY) != 0 {
                    return Err(page_fault);
                }
                table = ppn << 12;
                continue;
            }

            let lower_ppn_mask = (1 << lower_bits) - 1;
            if ppn & lower_ppn_mask != 0 {
                return Err(page_fault);
            }
            let size_log2 = 12 + lower_bits;
            let lower_address_mask = (1 << size_log2) - 1;
            return Ok(Leaf {
                pte_address,
                pte,
                mapped: Mapped {
                    physical: (ppn << 12) | (address & lower_address_mask),
                    size_log2,
                    is_global,
                },
            });
        }
        Err(page_fault)
    }

    fn permits(self, pte: u64, access: Access) -> bool {
        let user_page = pte & PTE_USER != 0;
        let privilege_ok = match self.privilege {
            Priv::User => user_page,
            Priv::Supervisor => !user_page || (self.sum && access != Access::Fetch),
            Priv::Machine => false,
        };
        let operation_ok = match access {
            Access::Fetch => pte & PTE_EXECUTE != 0,
            Access::Load | Access::CacheManagement => {
                pte & PTE_READ != 0 || (self.mxr && pte & PTE_EXECUTE != 0)
            }
            Access::Store => pte & PTE_WRITE != 0,
        };
        privilege_ok && operation_ok
    }
}
