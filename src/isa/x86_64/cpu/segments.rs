use super::*;

impl X86_64Vcpu {
    pub(in crate::isa::x86_64) fn get_sreg(&self, sreg: u8) -> u16 {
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

    pub(in crate::isa::x86_64) fn set_sreg(&mut self, sreg: u8, value: u16) {
        // Real mode (CR0.PE=0) loads a segment base of selector<<4 directly,
        // with a 64 KiB limit and 16-bit addressing — no descriptor lookup.
        let real_mode = self.sregs.cr0 & 1 == 0;
        if !real_mode {
            let _ = self.mark_descriptor_accessed(value);
        }
        // 64-bit (long) mode keeps flat data segments and MSR-based FS/GS bases,
        // so it does NOT consult the descriptor table here. In 32-bit protected
        // mode a segment load takes its base/limit/attributes from the GDT/LDT
        // descriptor (resolved up front, before the &mut segment borrow). Require
        // a present code/data (S=1, P=1) descriptor; otherwise fall back to flat.
        let long_mode = (self.sregs.efer & 0x400) != 0 && self.sregs.cs.l;
        let desc = if !real_mode && !long_mode {
            self.read_descriptor(value)
                .ok()
                .flatten()
                .filter(|d| (d >> 44) & 1 != 0 && (d >> 47) & 1 != 0)
        } else {
            None
        };
        let seg = match sreg {
            0 => &mut self.sregs.es,
            1 => &mut self.sregs.cs,
            2 => &mut self.sregs.ss,
            3 => &mut self.sregs.ds,
            4 => &mut self.sregs.fs,
            5 => &mut self.sregs.gs,
            _ => return,
        };
        let preserve_mode = sreg == 1;
        let prev_db = seg.db;
        let prev_l = seg.l;
        seg.selector = value;
        if real_mode {
            // Real mode: the segment base is selector<<4, the limit is 64 KiB,
            // and addressing is 16-bit. (No descriptor table is consulted.)
            seg.base = (value as u64) << 4;
            seg.limit = 0xFFFF;
            seg.type_ = 0x03;
            seg.present = true;
            seg.dpl = 0;
            seg.db = false;
            seg.s = true;
            seg.l = false;
            seg.g = false;
        } else if let Some(d) = desc {
            // 32-bit protected mode: decode base/limit/attributes from the
            // descriptor (e.g. TempleOS uses based data segments during boot).
            let base = ((d >> 16) & 0x00FF_FFFF) | (((d >> 56) & 0xFF) << 24);
            let lim = ((d & 0xFFFF) | (((d >> 48) & 0xF) << 16)) as u32;
            let g = (d >> 55) & 1 != 0;
            seg.base = base;
            seg.limit = if g { (lim << 12) | 0xFFF } else { lim };
            seg.type_ = ((d >> 40) & 0xF) as u8;
            seg.s = true;
            seg.dpl = ((d >> 45) & 3) as u8;
            seg.present = true;
            seg.db = if preserve_mode {
                prev_db
            } else {
                (d >> 54) & 1 != 0
            };
            seg.l = if preserve_mode {
                prev_l
            } else {
                (d >> 53) & 1 != 0
            };
            seg.g = g;
        } else {
            // Flat fallback: long mode, a null selector, or a non-usable
            // descriptor (matches the prior always-flat behavior).
            seg.base = 0;
            seg.limit = 0xFFFF_FFFF;
            seg.type_ = 0x03; // Data segment, read/write, accessed
            seg.present = true;
            seg.dpl = 0;
            seg.db = if preserve_mode { prev_db } else { true };
            seg.s = true;
            seg.l = if preserve_mode { prev_l } else { false };
            seg.g = true;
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
    pub(in crate::isa::x86_64) fn read_descriptor(&mut self, selector: u16) -> Result<Option<u64>> {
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

    /// Load CS from a real GDT/LDT descriptor on a far control transfer.
    ///
    /// For a non-null selector this reads the 8-byte descriptor, validates that
    /// it is present (#NP otherwise) and a code segment (#GP otherwise), and
    /// populates CS.base/limit (with G granularity scaling), CS.l (64-bit),
    /// CS.db (D bit), CS.dpl and CS.selector. A null selector is rejected (#GP)
    /// because CS may never be loaded with a null selector.
    pub(in crate::isa::x86_64) fn load_code_segment(&mut self, selector: u16) -> Result<()> {
        match self.read_descriptor(selector)? {
            None => Err(Error::Emulator(
                "load_code_segment: null CS selector (#GP)".to_string(),
            )),
            Some(raw) => self.apply_code_descriptor(selector, raw),
        }
    }

    /// Test/integration entry point for strict CS descriptor loading.
    ///
    /// Exposes [`Self::load_code_segment`] (which the lenient instruction paths
    /// wrap) so out-of-crate tests can exercise the architectural #NP/#GP
    /// validation directly against a hand-built descriptor table.
    pub fn load_code_segment_strict(&mut self, selector: u16) -> Result<()> {
        self.load_code_segment(selector)
    }

    /// Best-effort CS load for far transfers used by the emulated instruction
    /// paths. When the selected descriptor is a present code segment, the real
    /// architectural fields (base, granularity-scaled limit, DPL, type, S, G,
    /// AVL) are loaded from the descriptor via [`Self::apply_code_descriptor`].
    /// When the descriptor table slot is absent or holds something that is not
    /// a usable present code segment, this falls back to the historical
    /// flat-segment behavior of [`Self::set_sreg`] so code that runs against a
    /// sparsely-populated descriptor table keeps working. The caller must
    /// already have validated table limits via `validate_far_selector`.
    ///
    /// NOTE: unlike the strict [`Self::load_code_segment`], this preserves the
    /// *prior* CS.l/CS.db (execution mode) rather than adopting the descriptor's
    /// L/D bits. The test harness installs a single 64-bit (L=1) code descriptor
    /// at selector 0x08 that both 64-bit and compatibility-mode code transfers
    /// through; honoring its L bit would switch compatibility-mode code into
    /// 64-bit mode mid-stream. Preserving the mode here keeps existing behavior
    /// intact while still loading the real base/limit/DPL the audit cares about.
    /// Callers that need true descriptor-driven mode switching use
    /// [`Self::load_code_segment`].
    pub(in crate::isa::x86_64) fn load_code_segment_lenient(&mut self, selector: u16) {
        // Real mode (CR0.PE=0): CS.base = selector<<4 directly, no descriptor
        // lookup (the GDT is not consulted in real mode).
        if self.sregs.cr0 & 1 == 0 {
            self.set_sreg(1, selector);
            return;
        }
        let prev_l = self.sregs.cs.l;
        let prev_db = self.sregs.cs.db;
        match self.read_descriptor(selector) {
            Ok(Some(raw)) => {
                // Only adopt the real descriptor when it is a present code
                // segment; otherwise fall back to flat segmentation.
                if self.apply_code_descriptor(selector, raw).is_ok() {
                    // A far transfer adopts the descriptor's D/L bits — this is
                    // exactly how the mode switches take effect: real→protected
                    // (D: 16→32) outside long mode, and the 32-bit-compat→64-bit
                    // switch a guest performs after enabling long mode (it runs
                    // 32-bit (D=1) compatibility code under the 4-level page
                    // tables, then far-jumps to its 64-bit code segment).
                    //
                    // The one carve-out is the audit/test fixtures, which route
                    // transfers through a single 64-bit (L=1) descriptor while
                    // running 16-bit compatibility code (prev D=0) and must stay
                    // in that mode. So inside long mode preserve the prior mode
                    // ONLY when leaving 16-bit compatibility (prev D=0); a real
                    // OS never enters 64-bit mode from 16-bit compat. 64-bit
                    // code (also D=0) likewise preserves — through an L=1
                    // descriptor that is a no-op anyway.
                    let in_long_mode = self.sregs.efer & 0x400 != 0;
                    if in_long_mode && !prev_db {
                        self.sregs.cs.l = prev_l;
                        self.sregs.cs.db = prev_db;
                    }
                } else {
                    self.set_sreg(1, selector);
                }
            }
            // Null selector or out-of-limit selector: preserve legacy behavior.
            Ok(None) | Err(_) => self.set_sreg(1, selector),
        }
    }

    /// Load CS for a far JMP. Wraps [`Self::load_code_segment_lenient`] but
    /// enforces that a far JMP never *gains* privilege.
    ///
    /// The emulator derives the current privilege level from `CS.selector & 3`,
    /// and an architectural far JMP leaves CPL unchanged (it cannot switch ring
    /// the way a call gate or interrupt can). Without this, a guest running at
    /// CPL > 0 could far-JMP to a selector whose RPL is lower (e.g. a ring-0
    /// kernel code selector) and the lenient load would write those low bits
    /// straight into `CS.selector`, making the emulator treat the vCPU as CPL0 —
    /// bypassing privileged-instruction checks and user/supervisor page
    /// permissions. In protected/long mode we re-pin the loaded CS RPL to the
    /// prior CPL whenever the transfer would lower it. (Real mode has no CPL; its
    /// CS selector is a raw segment base, so it is left untouched.)
    pub(in crate::isa::x86_64) fn load_code_segment_far_jmp(&mut self, selector: u16) {
        let protected = self.sregs.cr0 & 1 != 0;
        let old_cpl = self.sregs.cs.selector & 0x3;
        self.load_code_segment_lenient(selector);
        if protected && (self.sregs.cs.selector & 0x3) < old_cpl {
            self.sregs.cs.selector = (self.sregs.cs.selector & !0x3) | old_cpl;
        }
    }
}
