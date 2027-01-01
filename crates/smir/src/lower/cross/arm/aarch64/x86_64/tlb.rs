//! Inline lookup of guest addresses in the fast TLB.
//!
//! The runtime fills [`A64FastTlbEntry`] tables with the pages of ordinary RAM
//! that a load or store may access without a check. An access that finds its page
//! there uses host memory directly. Any other access takes a cold path to its
//! callback, which translates the address and fills the entry.
//!
//! With [`Aarch64X86_64Lowerer::set_recent_pages`], an ordinary access first
//! tries the last page that was accessed through the same base register. The
//! lookup in the whole table then is out of line, and makes its page the last
//! one. It also counts such changes, so that the runtime can find the accesses
//! for [`Aarch64X86_64Lowerer::set_scattered_accesses`]. In a memory with allocation
//! tags, an access whose page is not in the whole table looks at one with the tags of
//! pages instead, see `tagged_pages`.
//!
//! [`A64FastTlbEntry`]: crate::abi::aarch64::A64FastTlbEntry

use crate::abi::aarch64::recent_pages::{A64FastTlbTable, A64RecentPages};
use crate::abi::aarch64::{A64_FAST_TLB_MASK, A64FastTlbEntry, Aarch64GuestRegs};
use crate::ir::ops::{ArmHostAccess, ArmRuntimeOp, OpKind, X86AluEncoding};
use crate::ir::types::{DispSize, OpWidth};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;
use crate::lower::x86_64::X86Cond;

use super::asm::{Mem, X5};
use super::homes::StateWord;
use super::{ACC, Aarch64X86_64Lowerer, RHS, STATE};

/// Opcode of the 8-bit form of ADD.
pub(super) const ADD_OPCODE: u8 = 0x00;
/// Opcode of the 8-bit form of AND.
pub(super) const AND_OPCODE: u8 = 0x20;
/// Opcode of the 8-bit form of SUB.
const SUB_OPCODE: u8 = 0x28;
/// Opcode of the 8-bit form of XOR.
pub(super) const XOR_OPCODE: u8 = 0x30;
/// Opcode of the 8-bit form of CMP.
pub(super) const CMP_OPCODE: u8 = 0x38;
/// SUB in the ModRM byte of the forms with an immediate operand.
const SUB_DIGIT: u8 = 5;

/// The tables of the runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TlbTable {
    Read,
    Write,
    /// Pages that EL0 may read, for unprivileged loads.
    UserRead,
    UserWrite,
}

impl TlbTable {
    pub(super) const ALL: [Self; 4] = [Self::Read, Self::Write, Self::UserRead, Self::UserWrite];

    pub(super) const fn new(write: bool, unprivileged: bool) -> Self {
        match (write, unprivileged) {
            (false, false) => Self::Read,
            (true, false) => Self::Write,
            (false, true) => Self::UserRead,
            (true, true) => Self::UserWrite,
        }
    }

    /// The table that `access` uses.
    pub(super) fn of(access: &ArmHostAccess) -> Self {
        Self::new(access.stores(), access.unprivileged)
    }

    /// Offset of the pointer to the table in the guest state.
    pub(super) const fn pointer(self) -> i32 {
        match self {
            Self::Read => Aarch64GuestRegs::READ_TLB_PTR_OFFSET,
            Self::Write => Aarch64GuestRegs::WRITE_TLB_PTR_OFFSET,
            Self::UserRead => Aarch64GuestRegs::USER_READ_TLB_PTR_OFFSET,
            Self::UserWrite => Aarch64GuestRegs::USER_WRITE_TLB_PTR_OFFSET,
        }
    }

    /// Whether the inline code of `kind` uses the table.
    pub(super) fn used_by(self, kind: &OpKind) -> bool {
        match kind {
            OpKind::ArmHostAccess(access) => Self::of(access) == self,
            OpKind::ArmRuntime(ArmRuntimeOp::Sequence(sequence)) => sequence
                .stores_to_memory()
                .is_some_and(|stores| Self::new(stores, false) == self),
            // The runtime makes every access of these instructions.
            OpKind::ArmRuntime(_) => false,
            kind => match self {
                Self::Read => kind.reads_memory(),
                Self::Write => kind.writes_memory(),
                Self::UserRead | Self::UserWrite => false,
            },
        }
    }
}

/// The guest memory of an access.
#[derive(Clone, Copy, Debug)]
pub(super) struct GuestRange {
    pub(super) guest_pc: u64,
    pub(super) address: PhysReg,
    /// Size in bytes, 1 to 256.
    pub(super) size: i64,
    pub(super) table: TlbTable,
    /// The address is a multiple of `size`.
    pub(super) aligned: bool,
}

/// An access whose page is not the last one of its base register.
#[derive(Clone, Copy, Debug)]
pub(super) struct RecentMiss {
    address: PhysReg,
    size: i64,
    table: TlbTable,
    /// Offset of the last page of the base register in the table.
    page: i32,
    /// Position of the code that uses the operand in `ACC`.
    resume: usize,
    /// Guest PC of the access, or of the first one of a run.
    guest_pc: u64,
}

impl Aarch64X86_64Lowerer {
    /// The register that points to `table`, if one does.
    fn table_register(&self, table: TlbTable) -> Option<PhysReg> {
        match table {
            TlbTable::Read => self.homes.word(StateWord::ReadTable),
            TlbTable::Write => self.homes.word(StateWord::WriteTable),
            TlbTable::UserRead | TlbTable::UserWrite => None,
        }
    }

    /// A register that points to `table`, which is `scratch` if none does yet.
    fn table_base(&mut self, table: TlbTable, scratch: PhysReg) -> PhysReg {
        if let Some(host) = self.table_register(table) {
            return host;
        }
        let pointer = self.table_pointer(table);
        self.asm()
            .emit_mov_rm(scratch, pointer.base, pointer.disp, OpWidth::W64);
        scratch
    }

    /// Where the pointer to `table` is in memory.
    fn table_pointer(&self, table: TlbTable) -> Mem {
        if self.linked.is_some() {
            Mem::at(STATE, table.pointer())
        } else {
            let slot = self.pointers.tlbs[table as usize]
                .expect("the function reserves a slot for each table that it uses");
            Self::frame_mem(slot)
        }
    }

    /// Add the address of `table` to `register`.
    pub(super) fn emit_add_table(&mut self, register: PhysReg, table: TlbTable) {
        if let Some(host) = self.table_register(table) {
            self.asm().emit_add_rr(register, host, OpWidth::W64);
        } else {
            let pointer = self.table_pointer(table);
            self.emit_alu_operand(ADD_OPCODE, register, pointer);
        }
    }

    /// `register = register op [mem]` for the ALU operation with the 8-bit
    /// opcode `opcode`.
    pub(super) fn emit_alu_operand(&mut self, opcode: u8, register: PhysReg, mem: Mem) {
        debug_assert!(mem.index.is_none());
        self.asm().emit_alu_mem_disp(
            opcode,
            register,
            mem.base,
            mem.disp,
            DispSize::Auto,
            OpWidth::W64,
            X86AluEncoding::RegRm,
        );
    }

    /// Set `ACC` to the offset of the entry for `address` in its table.
    pub(super) fn emit_entry_offset(&mut self, address: PhysReg) {
        // The table has an entry of 16 bytes for each page of 4 KiB.
        const ENTRY_MASK: i64 = (A64_FAST_TLB_MASK as i64) << 4;
        const { assert!(A64FastTlbEntry::SIZE == 16) };
        let adds_fields = self.recent_pages;
        let mut e = self.asm();
        e.emit_mov_rr(ACC, address, OpWidth::W32);
        if adds_fields {
            // As in `A64FastTlbTable`: bits 10 to 19 of the product are the sum
            // of these bits of the page number and its low 10 bits.
            e.emit_shr_ri(ACC, 12, OpWidth::W32);
            e.emit_imul_rri(ACC, ACC, 1 << 10 | 1, OpWidth::W32);
            e.emit_shr_ri(ACC, 10 - 4, OpWidth::W32);
        } else {
            e.emit_shr_ri(ACC, 12 - 4, OpWidth::W32);
        }
        e.emit_and_ri(ACC, ENTRY_MASK, OpWidth::W32);
    }

    /// Set `register` to the address of the page with the last of the `size`
    /// bytes at `address`.
    ///
    /// The tag of an entry is compared with this page, while the first byte
    /// selects the entry. The entry of one page never has the tag of the next,
    /// so an access that crosses pages misses.
    fn emit_last_page(&mut self, register: PhysReg, address: PhysReg, size: i64) {
        let mut e = self.asm();
        if size == 1 {
            e.emit_mov_rr(register, address, OpWidth::W64);
        } else {
            e.emit_lea_disp(register, address, size as i32 - 1, DispSize::Auto);
        }
        e.emit_and_ri(register, -4096, OpWidth::W64);
    }

    /// Look up `size` bytes at `address` for the access at `guest_pc`. Returns the
    /// host memory operand and the jump of a miss. Uses `ACC`, which is the base of
    /// the operand, and `RHS`, which is free after the lookup.
    pub(super) fn emit_tlb_lookup(
        &mut self,
        guest_pc: u64,
        address: PhysReg,
        size: i64,
        write: bool,
    ) -> Result<(Mem, usize), LowerError> {
        self.emit_range_lookup(GuestRange {
            guest_pc,
            address,
            size,
            table: TlbTable::new(write, false),
            aligned: false,
        })
    }

    /// [`Self::emit_tlb_lookup`] in any of the tables.
    pub(super) fn emit_range_lookup(
        &mut self,
        range: GuestRange,
    ) -> Result<(Mem, usize), LowerError> {
        let GuestRange { address, size, .. } = range;
        self.emit_entry_offset(address);
        self.emit_add_table(ACC, range.table);
        self.emit_last_page(RHS, address, size);
        self.emit_alu_operand(CMP_OPCODE, RHS, Mem::at(ACC, 0));
        let addend = A64FastTlbEntry::HOST_ADDEND_OFFSET;
        if self.tagged_memory.is_none() {
            let miss = self.emit_jcc_placeholder(X86Cond::Ne);
            self.asm().emit_mov_rm(ACC, ACC, addend, OpWidth::W64);
            return Ok((Self::host_operand(address), miss));
        }

        let found = self.emit_jcc_placeholder(X86Cond::E);
        let mut misses = Vec::new();
        self.emit_tagged_lookup(range, &mut misses)?;
        let done = self.emit_jmp_placeholder();
        for miss in misses {
            self.patch_rel32_to_current(miss)?;
        }
        let miss = self.emit_jmp_placeholder();
        self.patch_rel32_to_current(found)?;
        self.asm().emit_mov_rm(ACC, ACC, addend, OpWidth::W64);
        self.patch_rel32_to_current(done)?;
        Ok((Self::host_operand(address), miss))
    }

    /// The memory at the guest address in `address` if `ACC` has its distance from the
    /// host address.
    pub(super) fn host_operand(address: PhysReg) -> Mem {
        Mem {
            base: ACC,
            index: Some(address),
            disp: 0,
        }
    }

    /// [`Self::emit_tlb_lookup`] for the access at `guest_pc` through the base
    /// register `register`, or through none that is known.
    pub(super) fn emit_based_lookup(
        &mut self,
        guest_pc: u64,
        address: PhysReg,
        size: i64,
        write: bool,
        register: Option<u8>,
    ) -> Result<(Mem, usize), LowerError> {
        let compares = self.recent_pages
            && !self.emitting_cold_path
            && size <= i64::from(A64RecentPages::LONGEST)
            && self.tagged_memory.is_none()
            && !self.scattered_accesses.contains(&guest_pc);
        let Some(register) = register.filter(|_| compares) else {
            return self.emit_tlb_lookup(guest_pc, address, size, write);
        };
        let table = TlbTable::new(write, false);
        let recent = A64FastTlbTable::RECENT_OFFSET;
        let page = recent + A64RecentPages::page_offset(register);
        let limit = recent + A64RecentPages::limit_offset(size as u32);
        let base = self.table_base(table, RHS);
        self.asm().emit_mov_rr(ACC, address, OpWidth::W64);
        self.emit_alu_operand(SUB_OPCODE, ACC, Mem::at(base, page));
        self.emit_alu_operand(CMP_OPCODE, ACC, Mem::at(base, limit));
        let miss = self.emit_jcc_placeholder(X86Cond::Ae);
        let addend = page + A64FastTlbEntry::HOST_ADDEND_OFFSET;
        self.asm().emit_mov_rm(ACC, base, addend, OpWidth::W64);
        let entry = RecentMiss {
            address,
            size,
            table,
            page,
            resume: self.code.position(),
            guest_pc,
        };
        self.recent_misses.insert(miss, entry);
        Ok((Self::host_operand(address), miss))
    }

    /// Look up an access in the whole table. Its register or `RHS` still points
    /// to it. Returns the jump of a miss.
    pub(super) fn emit_recent_miss(&mut self, miss: RecentMiss) -> Result<usize, LowerError> {
        let RecentMiss {
            address,
            size,
            table,
            page,
            resume,
            guest_pc,
        } = miss;
        self.emit_entry_offset(address);
        let base = self.table_register(table).unwrap_or(RHS);
        self.asm().emit_lea_sib(RHS, Some(base), ACC, 1, 0);
        self.emit_last_page(ACC, address, size);
        self.emit_alu_operand(CMP_OPCODE, ACC, Mem::at(RHS, 0));
        let absent = self.emit_jcc_placeholder(X86Cond::Ne);
        let addend = A64FastTlbEntry::HOST_ADDEND_OFFSET;
        self.load_vector128(X5, Mem::at(RHS, 0));
        self.asm().emit_mov_rm(ACC, RHS, addend, OpWidth::W64);
        let base = self.table_base(table, RHS);
        self.store_vector128(Mem::at(base, page), X5);

        // Count the change of the page. The access that reaches 0 leaves its PC.
        self.asm().emit_alu_mi_disp(
            SUB_DIGIT,
            STATE,
            Aarch64GuestRegs::PAGE_CHANGES_LEFT_OFFSET,
            DispSize::Auto,
            1,
            OpWidth::W64,
        );
        let continues = self.emit_jcc_placeholder(X86Cond::Ne);
        self.patch_rel32(continues, resume)?;
        self.emit_mov_imm(RHS, guest_pc as i64, OpWidth::W64);
        let pc = Aarch64GuestRegs::PAGE_CHANGE_PC_OFFSET;
        self.asm().emit_mov_mr(STATE, pc, RHS, OpWidth::W64);
        self.emit_jump_to(resume)?;
        Ok(absent)
    }

    /// Jump if `address` is not a multiple of `size`.
    pub(super) fn emit_alignment_test(&mut self, address: PhysReg, size: i64) -> Option<usize> {
        (size > 1).then(|| {
            self.asm().emit_test_ri(address, size - 1, OpWidth::W32);
            self.emit_jcc_placeholder(X86Cond::Ne)
        })
    }

    /// Look up an access that must be aligned to its size. Misses if it is not,
    /// and leaves the host address in `result` otherwise. Uses `ACC` and `RHS`.
    pub(super) fn emit_aligned_tlb_lookup(
        &mut self,
        guest_pc: u64,
        address: PhysReg,
        size: i64,
        write: bool,
        result: PhysReg,
    ) -> Result<Vec<usize>, LowerError> {
        let mut misses = Vec::with_capacity(2);
        misses.extend(self.emit_alignment_test(address, size));
        let (mem, miss) = self.emit_range_lookup(GuestRange {
            guest_pc,
            address,
            size,
            table: TlbTable::new(write, false),
            aligned: true,
        })?;
        misses.push(miss);
        self.asm()
            .emit_lea_sib(result, Some(mem.base), address, 1, 0);
        Ok(misses)
    }
}
