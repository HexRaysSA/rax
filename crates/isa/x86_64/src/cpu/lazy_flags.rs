use super::*;

impl X86_64Vcpu {
    /// Materialize lazy flags into rflags.
    /// Call this before any instruction that reads flags (Jcc, CMOVcc, SETcc, ADC, SBB, PUSHF, LAHF).
    #[inline]
    pub(crate) fn materialize_flags(&mut self) {
        let lf = self.lazy_flags;
        if lf.op == LazyFlagOp::None {
            return; // Flags already materialized
        }

        let result = lf.result;
        let a = lf.src;
        let b = lf.dst;
        let size = lf.size;

        let mask = match size {
            1 => 0xFFu64,
            2 => 0xFFFFu64,
            4 => 0xFFFF_FFFFu64,
            _ => u64::MAX,
        };
        let result_m = result & mask;
        let a_m = a & mask;
        let b_m = b & mask;

        let sign_bit = match size {
            1 => 0x80u64,
            2 => 0x8000u64,
            4 => 0x8000_0000u64,
            _ => 0x8000_0000_0000_0000u64,
        };

        // Common flags for all operations
        let zf = result_m == 0;
        let sf = (result_m & sign_bit) != 0;
        let pf = (result as u8).count_ones() % 2 == 0;

        // Clear status flags (preserve CF for Inc/Dec)
        let cf_mask = if lf.op == LazyFlagOp::Inc || lf.op == LazyFlagOp::Dec {
            0 // Don't clear CF for INC/DEC
        } else {
            flags::bits::CF
        };
        self.regs.rflags &= !(cf_mask
            | flags::bits::ZF
            | flags::bits::SF
            | flags::bits::PF
            | flags::bits::OF
            | flags::bits::AF);

        // Set common flags
        if zf {
            self.regs.rflags |= flags::bits::ZF;
        }
        if sf {
            self.regs.rflags |= flags::bits::SF;
        }
        if pf {
            self.regs.rflags |= flags::bits::PF;
        }

        // Operation-specific flags
        match lf.op {
            LazyFlagOp::Add | LazyFlagOp::Inc => {
                let cf = result_m < a_m;
                let of = ((a_m ^ result_m) & (b_m ^ result_m) & sign_bit) != 0;
                let af = ((a_m ^ b_m ^ result_m) & 0x10) != 0;
                if lf.op == LazyFlagOp::Add && cf {
                    self.regs.rflags |= flags::bits::CF;
                }
                if of {
                    self.regs.rflags |= flags::bits::OF;
                }
                if af {
                    self.regs.rflags |= flags::bits::AF;
                }
            }
            LazyFlagOp::Sub | LazyFlagOp::Dec => {
                let cf = a_m < b_m;
                let of = ((a_m ^ b_m) & (a_m ^ result_m) & sign_bit) != 0;
                let af = ((a_m ^ b_m ^ result_m) & 0x10) != 0;
                if lf.op == LazyFlagOp::Sub && cf {
                    self.regs.rflags |= flags::bits::CF;
                }
                if of {
                    self.regs.rflags |= flags::bits::OF;
                }
                if af {
                    self.regs.rflags |= flags::bits::AF;
                }
            }
            LazyFlagOp::Logic => {
                // CF=0, OF=0 already cleared above; AF is undefined
            }
            LazyFlagOp::None => {}
        }

        // Mark flags as materialized
        self.lazy_flags = LazyFlags {
            op: LazyFlagOp::None,
            ..lf
        };
    }

    /// Compute what rflags would be if lazy flags were materialized (without modifying self).
    /// Used by get_state() to return accurate flags via &self.
    #[inline]
    pub(crate) fn compute_materialized_rflags(&self) -> u64 {
        let lf = self.lazy_flags;
        if lf.op == LazyFlagOp::None {
            return self.regs.rflags; // Already materialized
        }

        let result = lf.result;
        let a = lf.src;
        let b = lf.dst;
        let size = lf.size;

        let mask = match size {
            1 => 0xFFu64,
            2 => 0xFFFFu64,
            4 => 0xFFFF_FFFFu64,
            _ => u64::MAX,
        };
        let result_m = result & mask;
        let a_m = a & mask;
        let b_m = b & mask;

        let sign_bit = match size {
            1 => 0x80u64,
            2 => 0x8000u64,
            4 => 0x8000_0000u64,
            _ => 0x8000_0000_0000_0000u64,
        };

        // Common flags for all operations
        let zf = result_m == 0;
        let sf = (result_m & sign_bit) != 0;
        let pf = (result as u8).count_ones() % 2 == 0;

        // Start with current rflags, clear status flags (preserve CF for Inc/Dec)
        let cf_mask = if lf.op == LazyFlagOp::Inc || lf.op == LazyFlagOp::Dec {
            0 // Don't clear CF for INC/DEC
        } else {
            flags::bits::CF
        };
        let mut rflags = self.regs.rflags
            & !(cf_mask
                | flags::bits::ZF
                | flags::bits::SF
                | flags::bits::PF
                | flags::bits::OF
                | flags::bits::AF);

        // Set common flags
        if zf {
            rflags |= flags::bits::ZF;
        }
        if sf {
            rflags |= flags::bits::SF;
        }
        if pf {
            rflags |= flags::bits::PF;
        }

        // Operation-specific flags
        match lf.op {
            LazyFlagOp::Add | LazyFlagOp::Inc => {
                let cf = result_m < a_m;
                let of = ((a_m ^ result_m) & (b_m ^ result_m) & sign_bit) != 0;
                let af = ((a_m ^ b_m ^ result_m) & 0x10) != 0;
                if lf.op == LazyFlagOp::Add && cf {
                    rflags |= flags::bits::CF;
                }
                if of {
                    rflags |= flags::bits::OF;
                }
                if af {
                    rflags |= flags::bits::AF;
                }
            }
            LazyFlagOp::Sub | LazyFlagOp::Dec => {
                let cf = a_m < b_m;
                let of = ((a_m ^ b_m) & (a_m ^ result_m) & sign_bit) != 0;
                let af = ((a_m ^ b_m ^ result_m) & 0x10) != 0;
                if lf.op == LazyFlagOp::Sub && cf {
                    rflags |= flags::bits::CF;
                }
                if of {
                    rflags |= flags::bits::OF;
                }
                if af {
                    rflags |= flags::bits::AF;
                }
            }
            LazyFlagOp::Logic => {
                // CF=0, OF=0 already cleared above; AF is undefined
            }
            LazyFlagOp::None => {}
        }

        rflags
    }

    /// Set lazy flags for an Add operation
    #[inline(always)]
    pub(crate) fn set_lazy_add(&mut self, a: u64, b: u64, result: u64, size: u8) {
        self.lazy_flags = LazyFlags {
            op: LazyFlagOp::Add,
            result,
            src: a,
            dst: b,
            size,
        };
    }

    /// Set lazy flags for a Sub/CMP operation
    #[inline(always)]
    pub(crate) fn set_lazy_sub(&mut self, a: u64, b: u64, result: u64, size: u8) {
        self.lazy_flags = LazyFlags {
            op: LazyFlagOp::Sub,
            result,
            src: a,
            dst: b,
            size,
        };
    }

    /// Set lazy flags for a Logic operation (AND/OR/XOR/TEST)
    #[inline(always)]
    pub(crate) fn set_lazy_logic(&mut self, result: u64, size: u8) {
        self.lazy_flags = LazyFlags {
            op: LazyFlagOp::Logic,
            result,
            src: 0,
            dst: 0,
            size,
        };
    }

    /// Set lazy flags for an Inc operation (CF preserved)
    #[inline(always)]
    pub(crate) fn set_lazy_inc(&mut self, a: u64, result: u64, size: u8) {
        self.lazy_flags = LazyFlags {
            op: LazyFlagOp::Inc,
            result,
            src: a,
            dst: 1,
            size,
        };
    }

    /// Set lazy flags for a Dec operation (CF preserved)
    #[inline(always)]
    pub(crate) fn set_lazy_dec(&mut self, a: u64, result: u64, size: u8) {
        self.lazy_flags = LazyFlags {
            op: LazyFlagOp::Dec,
            result,
            src: a,
            dst: 1,
            size,
        };
    }

    /// Write CF and OF of a multiplication, which leaves the other flags as
    /// the previous instruction has set them.
    #[inline]
    pub(crate) fn write_cf_of(&mut self, overflow: bool) {
        self.materialize_flags();
        flags::set_cf_of(&mut self.regs.rflags, overflow, overflow);
    }

    /// Clear lazy flags state (call after directly writing to rflags)
    #[inline(always)]
    pub(crate) fn clear_lazy_flags(&mut self) {
        let lf = self.lazy_flags;
        self.lazy_flags = LazyFlags {
            op: LazyFlagOp::None,
            ..lf
        };
    }

    /// Resolve ONLY the CF bit of any pending lazy op into `regs.rflags`, leaving
    /// the lazy op intact for later full materialization. Used by INC/DEC, which
    /// preserve CF: before switching the lazy state to Inc/Dec we must lock in the
    /// CF that the pending op would have produced, without paying for a full
    /// 6-flag computation. Inc/Dec/None already have valid CF in `rflags`, so
    /// those are no-ops; Logic forces CF=0; Add/Sub compute the single carry bit.
    #[inline(always)]
    pub(crate) fn resolve_lazy_cf(&mut self) {
        let lf = self.lazy_flags;
        match lf.op {
            LazyFlagOp::None | LazyFlagOp::Inc | LazyFlagOp::Dec => {
                // CF in rflags is already authoritative for these.
            }
            LazyFlagOp::Logic => {
                self.regs.rflags &= !flags::bits::CF;
            }
            LazyFlagOp::Add => {
                let mask = Self::size_mask(lf.size);
                let cf = (lf.result & mask) < (lf.src & mask);
                if cf {
                    self.regs.rflags |= flags::bits::CF;
                } else {
                    self.regs.rflags &= !flags::bits::CF;
                }
            }
            LazyFlagOp::Sub => {
                let mask = Self::size_mask(lf.size);
                let cf = (lf.src & mask) < (lf.dst & mask);
                if cf {
                    self.regs.rflags |= flags::bits::CF;
                } else {
                    self.regs.rflags &= !flags::bits::CF;
                }
            }
        }
    }

    /// Operand-size mask shared by the lazy-flag paths.
    #[inline(always)]
    pub(super) fn size_mask(size: u8) -> u64 {
        match size {
            1 => 0xFFu64,
            2 => 0xFFFFu64,
            4 => 0xFFFF_FFFFu64,
            _ => u64::MAX,
        }
    }

    pub(crate) fn check_condition(&mut self, cc: u8) -> bool {
        // Evaluate the predicate without materializing RFLAGS (a conditional
        // branch doesn't modify flags, so the lazy op is left intact). ZF/SF are
        // cheap and computed eagerly; CF/OF/PF are closures so a condition only
        // pays for the flags it actually reads — e.g. JZ/JNZ touch ZF alone and
        // skip the PF popcount + OF/CF work entirely. Results are identical to
        // materialize-then-read; this just avoids computing unused flags + the
        // RFLAGS round-trip on every Jcc/SETcc/CMOVcc.
        let lf = self.lazy_flags;
        let materialized = lf.op == LazyFlagOp::None;
        let rflags = self.regs.rflags;

        // Geometry of the pending lazy op (ignored when already materialized).
        let (mask, sign_bit) = match lf.size {
            1 => (0xFFu64, 0x80u64),
            2 => (0xFFFFu64, 0x8000u64),
            4 => (0xFFFF_FFFFu64, 0x8000_0000u64),
            _ => (u64::MAX, 0x8000_0000_0000_0000u64),
        };
        let result_m = lf.result & mask;
        let a_m = lf.src & mask;
        let b_m = lf.dst & mask;

        let zf = if materialized {
            rflags & flags::bits::ZF != 0
        } else {
            result_m == 0
        };
        let sf = if materialized {
            rflags & flags::bits::SF != 0
        } else {
            (result_m & sign_bit) != 0
        };
        let cf = || {
            if materialized {
                rflags & flags::bits::CF != 0
            } else {
                match lf.op {
                    LazyFlagOp::Add => result_m < a_m,
                    LazyFlagOp::Sub => a_m < b_m,
                    // INC/DEC preserve CF (its prior value lives in RFLAGS).
                    LazyFlagOp::Inc | LazyFlagOp::Dec => rflags & flags::bits::CF != 0,
                    _ => false, // Logic
                }
            }
        };
        let of = || {
            if materialized {
                rflags & flags::bits::OF != 0
            } else {
                match lf.op {
                    LazyFlagOp::Add | LazyFlagOp::Inc => {
                        ((a_m ^ result_m) & (b_m ^ result_m) & sign_bit) != 0
                    }
                    LazyFlagOp::Sub | LazyFlagOp::Dec => {
                        ((a_m ^ b_m) & (a_m ^ result_m) & sign_bit) != 0
                    }
                    _ => false, // Logic
                }
            }
        };
        let pf = || {
            if materialized {
                rflags & flags::bits::PF != 0
            } else {
                (lf.result as u8).count_ones() & 1 == 0
            }
        };

        match cc {
            0x0 => of(),                // O
            0x1 => !of(),               // NO
            0x2 => cf(),                // B/NAE/C
            0x3 => !cf(),               // NB/AE/NC
            0x4 => zf,                  // E/Z
            0x5 => !zf,                 // NE/NZ
            0x6 => cf() || zf,          // BE/NA
            0x7 => !cf() && !zf,        // NBE/A
            0x8 => sf,                  // S
            0x9 => !sf,                 // NS
            0xA => pf(),                // P/PE
            0xB => !pf(),               // NP/PO
            0xC => sf != of(),          // L/NGE
            0xD => sf == of(),          // NL/GE
            0xE => zf || (sf != of()),  // LE/NG
            0xF => !zf && (sf == of()), // NLE/G
            _ => false,
        }
    }
}
