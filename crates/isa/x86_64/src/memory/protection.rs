//! Dynamic x86 data-access state and protection predicates (SDM Vol.3A 5.6/5.7).
use super::{
    AccessType, Error, MemoryAccessKind, Mmu, Result, SystemRegisters, TlbEntry, cr0, privilege,
};

#[derive(Default)]
pub(super) struct ProtectionState {
    alignment_check: bool,
    pkru: u32,
    implicit: bool,
}

impl ProtectionState {
    #[inline(always)]
    pub(super) fn is_implicit(&self) -> bool {
        self.implicit
    }
}

impl Mmu {
    /// Supply current RFLAGS.AC and PKRU for subsequent guest linear accesses.
    /// Changing these controls takes effect on TLB hits without invalidation.
    /// CPU adapters refresh this derived context at each execution boundary.
    pub fn set_data_access_state(&mut self, rflags: u64, pkru: u32) {
        self.protection.alignment_check = rflags & (1 << 18) != 0;
        self.protection.pkru = pkru;
    }

    /// Run an implicit system-structure access with supervisor privilege.
    /// Guest access faults return through the closure before context restoration.
    pub(super) fn implicit_system_access<T>(&mut self, access: impl FnOnce(&mut Self) -> T) -> T {
        let original = self.protection.implicit;
        self.protection.implicit = true;
        let result = access(self);
        self.protection.implicit = original;
        result
    }

    /// Raise #AC for a data access whose `address` is no multiple of `alignment`,
    /// a power of two, if alignment checks are enabled (Intel SDM 086 Vol. 3A,
    /// Table 7-7). The caller of an operand with more than 8 bytes does not ask:
    /// no such operand raises #AC.
    ///
    /// The SDM leaves the order of #AC and #PF open (Vol. 3A, 7.9). Here #AC is
    /// first, so that nothing has to be translated for it.
    #[inline(always)]
    pub(crate) fn check_alignment(
        &self,
        address: u64,
        alignment: u64,
        access: MemoryAccessKind,
        sregs: &SystemRegisters,
    ) -> Result<()> {
        if address & (alignment - 1) == 0 || !self.protection.alignment_check {
            return Ok(());
        }
        self.check_unaligned(address, alignment, access, sregs)
    }

    /// [`Self::check_alignment`] for an address without the alignment, with
    /// EFLAGS.AC set. Kernels with SMAP set the flag at CPL 0 as well.
    #[cold]
    fn check_unaligned(
        &self,
        address: u64,
        alignment: u64,
        access: MemoryAccessKind,
        sregs: &SystemRegisters,
    ) -> Result<()> {
        if self.protection.implicit || !privilege::checks_alignment(sregs) {
            return Ok(());
        }
        Err(Error::AlignmentFault {
            pc: self.current_rip,
            address,
            alignment: alignment as u32,
            access,
        })
    }

    #[inline(always)]
    pub(super) fn protection_error_flags(
        &self,
        access: AccessType,
        sregs: &SystemRegisters,
        mapping: &TlbEntry,
    ) -> u64 {
        let user = privilege::is_user(sregs);
        let execute = matches!(access, AccessType::Execute);
        let smep = execute && !user && mapping.user && sregs.cr4 & (1 << 20) != 0;
        let smap = !execute
            && !user
            && mapping.user
            && sregs.cr4 & (1 << 21) != 0
            && (!self.protection.alignment_check || self.protection.implicit);
        // Protection keys classify the page, not the current CPL. AD always
        // denies data access; supervisor WD is bypassed only when CR0.WP=0.
        let rights = (self.protection.pkru >> (2 * u32::from(mapping.protection_key))) & 3;
        let key = !execute
            && self.long_mode(sregs)
            && mapping.user
            && sregs.cr4 & (1 << 22) != 0
            && (rights & 1 != 0
                || (rights & 2 != 0
                    && matches!(access, AccessType::Write)
                    && (user || sregs.cr0 & cr0::WP != 0)));
        u64::from(smep || smap || key) | (u64::from(key) << 5)
    }
}
