use super::*;

impl X86_64Vcpu {
    pub(crate) fn get_sreg(&self, sreg: u8) -> u16 {
        match sreg {
            0 => self.sregs.es.selector,
            1 => self.sregs.cs.selector,
            2 => self.sregs.ss.selector,
            3 => self.sregs.ds.selector,
            4 => self.sregs.fs.selector,
            5 => self.sregs.gs.selector,
            _ => 0,
        }
    }

    pub(super) fn descriptor_addr(&self, selector: u16) -> Result<Option<u64>> {
        if selector & 0xFFFC == 0 {
            return Ok(None);
        }

        let ti = (selector & 0x4) != 0;
        let index = (selector >> 3) as u64;
        let (table_base, table_limit) = if ti {
            (self.sregs.ldt.base, self.sregs.ldt.limit as u64)
        } else {
            (self.sregs.gdt.base, self.sregs.gdt.limit as u64)
        };

        let offset = index * 8;
        if offset + 7 > table_limit {
            return Err(Error::Emulator(format!(
                "descriptor selector {:#x} outside descriptor table limit (#GP)",
                selector
            )));
        }

        Ok(Some(table_base + offset))
    }

    pub(super) fn mark_descriptor_accessed(&mut self, selector: u16) -> Result<()> {
        let Some(addr) = self.descriptor_addr(selector)? else {
            return Ok(());
        };
        let raw = self.mmu.read_u64_supervisor(addr, &self.sregs)?;
        let present = (raw >> 47) & 1 != 0;
        let code_or_data = (raw >> 44) & 1 != 0;
        if present && code_or_data && raw & (1u64 << 40) == 0 {
            self.mmu
                .write_u64_supervisor(addr, raw | (1u64 << 40), &self.sregs)?;
        }
        Ok(())
    }

    /// Read the raw 8-byte segment descriptor selected by `selector` from the
    /// active descriptor table (GDT, or LDT when the TI bit is set).
    ///
    /// Returns `Ok(None)` for a null selector (selector index 0, TI=0). Returns
    /// `Err` (#GP-style) if the selector lies outside the table limit. Otherwise
    /// returns the raw little-endian descriptor qword.
    pub(crate) fn read_descriptor(&mut self, selector: u16) -> Result<Option<u64>> {
        let Some(addr) = self.descriptor_addr(selector)? else {
            return Ok(None);
        };
        let raw = self.mmu.read_u64_supervisor(addr, &self.sregs)?;
        Ok(Some(raw))
    }

    /// Decode a raw descriptor qword into the architectural fields of a code
    /// segment, validating presence and type. On success the CS register's
    /// base/limit/l/db/dpl/type/s/g are populated from the descriptor and the
    /// selector is written with the supplied RPL/CPL bits preserved.
    ///
    /// `selector` carries the RPL the caller wants recorded in CS.selector.
    pub(super) fn apply_code_descriptor(&mut self, selector: u16, raw: u64) -> Result<()> {
        // Field extraction (legacy 8-byte descriptor layout).
        let limit_lo = (raw & 0xFFFF) as u32;
        let limit_hi = ((raw >> 48) & 0xF) as u32;
        let mut limit = (limit_hi << 16) | limit_lo;

        let base_lo = ((raw >> 16) & 0xFFFF) as u64;
        let base_mid = ((raw >> 32) & 0xFF) as u64;
        let base_hi = ((raw >> 56) & 0xFF) as u64;
        let base = base_lo | (base_mid << 16) | (base_hi << 24);

        let access = ((raw >> 40) & 0xFF) as u8;
        let present = (access & 0x80) != 0;
        let dpl = (access >> 5) & 0x3;
        let s = (access & 0x10) != 0; // 1 = code/data, 0 = system
        let type_ = access & 0x0F;

        let flags = ((raw >> 52) & 0xF) as u8;
        let avl = (flags & 0x1) != 0;
        let l = (flags & 0x2) != 0; // 64-bit code segment
        let db = (flags & 0x4) != 0; // default operand/address size
        let g = (flags & 0x8) != 0; // granularity

        // Present check: a not-present code segment raises #NP.
        if !present {
            return Err(Error::Emulator(format!(
                "load_code_segment: selector {:#x} not present (#NP)",
                selector
            )));
        }

        // Type check: must be a code segment (S=1 and type bit 3 set => executable).
        if !s || (type_ & 0x08) == 0 {
            return Err(Error::Emulator(format!(
                "load_code_segment: selector {:#x} is not a code segment (#GP)",
                selector
            )));
        }
        self.mark_descriptor_accessed(selector)?;

        // Apply granularity scaling: G=1 means limit is in 4 KiB units, so the
        // byte limit is (limit << 12) | 0xFFF.
        if g {
            limit = (limit << 12) | 0xFFF;
        }

        self.sregs.cs.selector = selector;
        self.sregs.cs.base = base;
        self.sregs.cs.limit = limit;
        self.sregs.cs.type_ = type_ | 1;
        self.sregs.cs.present = true;
        self.sregs.cs.dpl = dpl;
        self.sregs.cs.s = true;
        self.sregs.cs.avl = avl;
        self.sregs.cs.g = g;
        // In a 64-bit code segment L=1 forces D=0; otherwise honor the D bit.
        if l {
            self.sregs.cs.l = true;
            self.sregs.cs.db = false;
        } else {
            self.sregs.cs.l = false;
            self.sregs.cs.db = db;
        }
        self.sregs.cs.unusable = false;
        Ok(())
    }

    /// Load CS from its GDT or LDT descriptor without a control transfer, for
    /// tests of the descriptor checks.
    ///
    /// For a non-null selector this reads the 8-byte descriptor, validates that
    /// it is present (#NP otherwise) and a code segment (#GP otherwise), and
    /// populates CS.base/limit (with G granularity scaling), CS.l (64-bit),
    /// CS.db (D bit), CS.dpl and CS.selector. A null selector is rejected (#GP)
    /// because CS may never be loaded with a null selector.
    pub fn load_code_segment_strict(&mut self, selector: u16) -> Result<()> {
        match self.read_descriptor(selector)? {
            None => Err(Error::Emulator(
                "load_code_segment: null CS selector (#GP)".to_string(),
            )),
            Some(raw) => self.apply_code_descriptor(selector, raw),
        }
    }
}
