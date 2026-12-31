use super::fetch::Window;
use super::*;

impl X86_64Vcpu {
    /// Compute decode cache index from RIP
    #[inline(always)]
    pub(crate) fn decode_cache_index(rip: u64) -> usize {
        let page = (rip >> 12) as usize;
        let bank = (page ^ (page >> 7)) & (DECODE_CACHE_SIZE / DECODE_PAGE_BANK_SIZE - 1);
        bank * DECODE_PAGE_BANK_SIZE + (rip as usize & (DECODE_PAGE_BANK_SIZE - 1))
    }

    /// CPU-mode discriminator for decode-cache entries. Address spaces share
    /// entries, because a hit has to match the bytes that the CPU fetches.
    #[inline(always)]
    pub(crate) fn decode_mode_tag(&self) -> u64 {
        let real_mode_cs_base = if self.sregs.cr0 & 1 == 0 {
            self.sregs.cs.base
        } else {
            0
        };
        (self.sregs.cs.l as u64) | ((self.sregs.cs.db as u64) << 1) | real_mode_cs_base
    }

    /// A key match is not enough for a safe cache hit: the current MMU fetch
    /// must still succeed and return the same byte window that was decoded.
    #[inline(always)]
    pub(crate) fn decode_cache_bytes_current(
        cached: &DecodeCacheEntry,
        bytes: &[u8; MAX_INSN_LEN],
        bytes_len: usize,
        boundary_gp: bool,
    ) -> bool {
        // The window is complete except next to an unmapped page. A comparison of
        // constant length needs no call.
        !boundary_gp
            && cached.bytes_len == bytes_len
            && if bytes_len == MAX_INSN_LEN {
                cached.bytes == *bytes
            } else {
                cached.bytes[..bytes_len] == bytes[..bytes_len]
            }
    }

    #[inline]
    pub(super) fn step_inner(&mut self) -> Result<Option<VcpuExit>> {
        self.begin_instruction();
        self.begin_attempt();

        // Start profiling timer
        #[cfg(feature = "profiling")]
        let prof_start = profiling::begin_instruction();

        let rip = self.regs.rip;

        let cache_idx = Self::decode_cache_index(rip);
        // Key on address space (CR3) + CPU mode so a hit can never dispatch stale
        // bytes/decode across a context or mode switch. In real mode there is no
        // paging (cr3 unused) and the fetch linear address is CS.base + RIP, so
        // CS.base must be part of the key — otherwise the same offset under
        // different segments (common in real-mode relocators) would alias to one
        // cached decode. CS.base is 0 in long mode, so this is a no-op there.
        let mode_tag = self.decode_mode_tag();

        // Check decode cache for a hit (copy to avoid borrow issues). A filled
        // entry always has bytes_len >= 1; default/invalidated entries have
        // bytes_len == 0. This guard matters in real mode, where the empty
        // sentinel (rip==0, mode_tag==0) would otherwise collide with a guest
        // legitimately executing at offset 0 of a segment.
        let cached = self.decode_cache[cache_idx];
        let mut fetched_miss = None;
        if cached.bytes_len != 0 && cached.rip == rip && cached.mode_tag == mode_tag {
            // Validate the hit against the current MMU state. This preserves
            // instruction-fetch faults and catches remaps or permission changes
            // that are not represented in the cache key.
            let (bytes, bytes_len, boundary_gp, boundary_fault) = self.fetch()?;
            self.attempts.fetched(&bytes[..bytes_len]);
            if boundary_fault.is_none()
                && Self::decode_cache_bytes_current(&cached, &bytes, bytes_len, boundary_gp)
            {
                // Cache hit! Record for profiling only after validation, so a
                // stale entry that falls through to full decode counts as a miss.
                #[cfg(feature = "profiling")]
                profiling::record_cache_hit();

                // The entry has the same bytes. Boundary-truncated instructions are
                // never cached (see the fill path below), so a cache hit always has
                // the full instruction.
                let result = self.execute_decoded(&cached);

                // End profiling for this instruction
                #[cfg(feature = "profiling")]
                {
                    // Use precise opcode key if set by dispatch, otherwise fall back to simple key
                    let key = profiling::take_current_opcode_key()
                        .unwrap_or_else(|| profiling::build_simple_opcode_key(cached.opcode));
                    profiling::end_instruction(key, prof_start);
                }

                return result;
            }

            // Fetched bytes no longer match the cached decode, or the fetch is
            // now boundary-truncated. Drop the stale entry and fall through to a
            // full decode using the fresh fetch.
            self.decode_cache[cache_idx] = DecodeCacheEntry::default();
            fetched_miss = Some((bytes, bytes_len, boundary_gp, boundary_fault));
        }

        // Cache miss - do full decode
        #[cfg(feature = "profiling")]
        profiling::record_cache_miss();

        let window = match fetched_miss {
            Some(fetched) => fetched,
            None => self.fetch()?,
        };
        self.attempts.fetched(&window.0[..window.1]);
        let is_complete = !window.2 && window.3.is_none();
        let (mut ctx, decoded) = self.decode_window(rip, window)?;
        let (opcode, has_lock) = (decoded.opcode, decoded.has_lock);

        // Cache the decoded instruction and the byte window it was decoded from.
        // Never cache a boundary-truncated fetch: its byte window is short, so a
        // later cache hit would re-run the handler and hit "instruction too short"
        // without the boundary_gp flag, turning the architectural #GP back into a
        // fatal error. A fresh decode re-derives boundary_gp every time instead.
        if is_complete {
            self.decode_cache[cache_idx] = decoded;
        }

        if self.reject_invalid_rex2_prefix_order(&ctx)? {
            return Ok(None);
        }

        if self.reject_reserved_rex2_opcode(&ctx, opcode)? {
            return Ok(None);
        }

        if self.reject_disabled_apx(&ctx)? {
            return Ok(None);
        }

        // Enforce LOCK-prefix legality (#UD on illegal use) before dispatch.
        // Only pay the legality check when a LOCK prefix is actually present.
        if has_lock {
            if self.enforce_lock_prefix_cold(&ctx, opcode)? {
                return Ok(None);
            }
        }

        // Execute instruction
        let result = self.trace_and_execute(opcode, &mut ctx, rip);
        self.end_attempt(ctx.cursor, &result);

        // End profiling for this instruction
        #[cfg(feature = "profiling")]
        {
            // Use precise opcode key if set by dispatch, otherwise fall back to simple key
            let key = profiling::take_current_opcode_key()
                .unwrap_or_else(|| profiling::build_simple_opcode_key(opcode));
            profiling::end_instruction(key, prof_start);
        }

        result
    }

    /// Count the instruction at RIP and attribute its memory accesses to it.
    #[inline(always)]
    pub(super) fn begin_instruction(&mut self) {
        self.mmu.set_data_access_state(self.regs.rflags, self.pkru);
        // Retired-instruction counter. Plain add - no atomics on the hot path
        // (published to the global counter at run() yield boundaries).
        self.insn_count = self.insn_count.wrapping_add(1);

        // Crash-diagnostic RIP telemetry (debug builds only - these are atomics).
        #[cfg(feature = "debug")]
        {
            CURRENT_RIP.store(self.regs.rip, Ordering::Relaxed);
            let idx = RIP_IDX.fetch_add(1, Ordering::Relaxed) % 16;
            RIP_HISTORY[idx].store(self.regs.rip, Ordering::Relaxed);
        }
        // Memory-access recording attributes each access to the instruction
        // that made it on this vCPU without racing on process-global statics.
        if self.mmu.mem_rec_on() {
            self.mmu.set_current_rip(self.regs.rip);
        }
    }

    /// Decode the instruction at `rip` up to its opcode, resolve its handler and
    /// describe the result for the decode cache.
    fn decode_window(&self, rip: u64, window: Window) -> Result<(InsnContext, DecodeCacheEntry)> {
        let (bytes, bytes_len, boundary_gp, boundary_fault) = window;
        // Decode prefixes (mode-aware: 0xD5 is REX2 in long mode, AAD otherwise)
        let mut ctx = Decoder::decode_prefixes_with_fault(
            bytes,
            bytes_len,
            boundary_gp,
            self.sregs.cs.l,
            boundary_fault,
        )?;

        // Determine operand size (64-bit mode defaults to 32-bit; compat depends on CS.D).
        ctx.op_size = if self.sregs.cs.l {
            if ctx.any_rex_w() {
                8
            } else if ctx.operand_size_override {
                2
            } else {
                4
            }
        } else {
            let default_16bit = !self.sregs.cs.db;
            let is_16bit = default_16bit ^ ctx.operand_size_override;
            if is_16bit { 2 } else { 4 }
        };

        // Save cursor before consuming opcode (for cache)
        let opcode_cursor = ctx.cursor;

        // Get opcode. REX2.M selects the 0F opcode map without encoding an
        // actual 0x0F byte, so leave the cursor on the map opcode and dispatch
        // through the normal two-byte handler.
        let opcode = if ctx.rex2_m() {
            0x0F
        } else {
            ctx.consume_u8()?
        };
        ctx.opcode = opcode;

        // Resolve the handler once, here on the (cold) miss path, so subsequent
        // hits dispatch via the stored fn-pointer. `None` => opcode unimplemented
        // in `execute`; store a shim that re-enters `execute` to yield the exact
        // same error the match would (keeps the slow path byte-for-byte correct).
        let handler = Self::resolve_handler(opcode).unwrap_or(Self::execute_via_match);

        let has_lock = ctx.has_lock;
        let entry = DecodeCacheEntry {
            rip,
            mode_tag: self.decode_mode_tag(),
            opcode,
            op_size: ctx.op_size,
            cursor: opcode_cursor,
            rex: ctx.rex,
            rex2: ctx.rex2,
            operand_size_override: ctx.operand_size_override,
            address_size_override: ctx.address_size_override,
            rep_prefix: ctx.rep_prefix,
            segment_override: ctx.segment_override,
            bytes: ctx.bytes,
            bytes_len: ctx.bytes_len,
            has_lock,
            handler,
        };
        Ok((ctx, entry))
    }

    /// Execute the instruction at RIP, which `decoded` describes.
    ///
    /// The window of the entry is never truncated, so the instruction is
    /// complete.
    #[inline(always)]
    fn execute_decoded(&mut self, decoded: &DecodeCacheEntry) -> Result<Option<VcpuExit>> {
        let mut ctx = InsnContext {
            bytes: decoded.bytes,
            bytes_len: decoded.bytes_len,
            cursor: if decoded.rex2.map_or(false, |r| r.m) {
                decoded.cursor
            } else {
                decoded.cursor + 1 // Skip past opcode byte
            },
            rex: decoded.rex,
            rex2: decoded.rex2,
            operand_size_override: decoded.operand_size_override,
            address_size_override: decoded.address_size_override,
            rep_prefix: decoded.rep_prefix,
            op_size: decoded.op_size,
            rip_relative_offset: 0,
            segment_override: decoded.segment_override,
            evex: None,
            opcode: decoded.opcode,
            has_lock: decoded.has_lock,
            aligned_operand: false,
            narrow_address: None,
            boundary_gp: false,
            boundary_fault: None,
        };

        if self.reject_invalid_rex2_prefix_order(&ctx)? {
            return Ok(None);
        }

        if self.reject_reserved_rex2_opcode(&ctx, decoded.opcode)? {
            return Ok(None);
        }

        if self.reject_disabled_apx(&ctx)? {
            return Ok(None);
        }

        // Enforce LOCK-prefix legality (#UD on illegal use) before dispatch.
        // The LOCK-present verdict was computed once on the fill path, so the
        // hit path skips the prefix-byte scan and only takes the (cold)
        // legality check when a 0xF0 prefix is actually present.
        if decoded.has_lock {
            if self.enforce_lock_prefix_cold(&ctx, decoded.opcode)? {
                return Ok(None);
            }
        }

        // Function-pointer dispatch: call the handler resolved on the fill
        // path directly, skipping the `execute` opcode match and the
        // two-byte / escape call chain. Equivalent to `trace_and_execute`
        // when tracing is off (the common build); the `trace` build keeps
        // the instrumented path so traces stay complete.
        let result = self.trace_and_execute_cached(decoded.handler, &mut ctx, decoded.rip);
        self.end_attempt(ctx.cursor, &result);
        result
    }

    /// Decode the instruction at `rip` for [`Self::step_decoded`]. `bytes` begins
    /// there. Returns `None` if the decoder needs more bytes or refuses them.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    pub(super) fn decode_ahead(&self, rip: u64, bytes: &[u8]) -> Option<DecodeCacheEntry> {
        let length = bytes.len().min(MAX_INSN_LEN);
        let mut window = [0; MAX_INSN_LEN];
        window[..length].copy_from_slice(&bytes[..length]);
        let decoded = self.decode_window(rip, (window, length, false, None));
        decoded.ok().map(|(_, entry)| entry)
    }

    /// The instruction at RIP for [`Self::step_decoded`], from the decode cache if
    /// that has it. Returns `None` if the CPU cannot fetch a complete window or
    /// refuses the instruction.
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    pub(super) fn decode_cached(&mut self) -> Option<DecodeCacheEntry> {
        let (bytes, length, boundary_gp, boundary_fault) = self.fetch().ok()?;
        if boundary_gp || boundary_fault.is_some() {
            return None;
        }
        let rip = self.regs.rip;
        let index = Self::decode_cache_index(rip);
        let cached = self.decode_cache[index];
        if cached.rip == rip
            && cached.mode_tag == self.decode_mode_tag()
            && Self::decode_cache_bytes_current(&cached, &bytes, length, false)
        {
            return Some(cached);
        }
        let window = (bytes, length, false, None);
        let (_, decoded) = self.decode_window(rip, window).ok()?;
        self.decode_cache[index] = decoded;
        Some(decoded)
    }

    /// Like [`Self::step_inner`] for the instruction at RIP, which `decoded`
    /// describes. The caller knows that its bytes and the mode have not changed.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    pub(super) fn step_decoded_inner(
        &mut self,
        decoded: &DecodeCacheEntry,
    ) -> Result<Option<VcpuExit>> {
        debug_assert_eq!(self.regs.rip, decoded.rip);
        debug_assert_eq!(self.decode_mode_tag(), decoded.mode_tag);
        self.begin_instruction();
        self.execute_decoded(decoded)
    }

    /// Execute instruction with optional tracing (when trace feature is enabled)
    #[cfg(feature = "trace")]
    #[inline]
    pub(super) fn trace_and_execute(
        &mut self,
        opcode: u8,
        ctx: &mut InsnContext,
        rip: u64,
    ) -> Result<Option<VcpuExit>> {
        if trace::is_enabled() {
            // Save pre-execution state for comparison
            let pre_regs = self.regs.clone();
            let pre_xmm = self.regs.xmm.clone();

            // Execute the instruction
            let result = self.execute(opcode, ctx);

            // Format instruction bytes as hex
            let insn_len = ctx.cursor.min(15);
            let mut insn_hex = String::with_capacity(insn_len * 3);
            for i in 0..insn_len {
                if i > 0 {
                    insn_hex.push(' ');
                }
                insn_hex.push_str(&format!("{:02x}", ctx.bytes[i]));
            }

            // Build register change description
            let mut changes = String::new();

            // Check for GPR changes
            if self.regs.rax != pre_regs.rax {
                changes.push_str(&format!("rax = 0x{:x}", self.regs.rax));
            }
            if self.regs.rcx != pre_regs.rcx {
                if !changes.is_empty() {
                    changes.push_str(", ");
                }
                changes.push_str(&format!("rcx = 0x{:x}", self.regs.rcx));
            }
            if self.regs.rdx != pre_regs.rdx {
                if !changes.is_empty() {
                    changes.push_str(", ");
                }
                changes.push_str(&format!("rdx = 0x{:x}", self.regs.rdx));
            }
            if self.regs.rbx != pre_regs.rbx {
                if !changes.is_empty() {
                    changes.push_str(", ");
                }
                changes.push_str(&format!("rbx = 0x{:x}", self.regs.rbx));
            }
            if self.regs.rsp != pre_regs.rsp {
                if !changes.is_empty() {
                    changes.push_str(", ");
                }
                changes.push_str(&format!("rsp = 0x{:x}", self.regs.rsp));
            }
            if self.regs.rbp != pre_regs.rbp {
                if !changes.is_empty() {
                    changes.push_str(", ");
                }
                changes.push_str(&format!("rbp = 0x{:x}", self.regs.rbp));
            }
            if self.regs.rsi != pre_regs.rsi {
                if !changes.is_empty() {
                    changes.push_str(", ");
                }
                changes.push_str(&format!("rsi = 0x{:x}", self.regs.rsi));
            }
            if self.regs.rdi != pre_regs.rdi {
                if !changes.is_empty() {
                    changes.push_str(", ");
                }
                changes.push_str(&format!("rdi = 0x{:x}", self.regs.rdi));
            }
            if self.regs.rflags != pre_regs.rflags {
                if !changes.is_empty() {
                    changes.push_str(", ");
                }
                changes.push_str(&format!("rflags = 0x{:x}", self.regs.rflags));
            }

            // Write instruction trace
            trace::write_insn(rip, &insn_hex, &changes);

            // Check for XMM changes and output them
            for i in 0..16 {
                if self.regs.xmm[i] != pre_xmm[i] {
                    trace::write_xmm(i, self.regs.xmm[i][0], self.regs.xmm[i][1]);
                }
            }

            result
        } else {
            self.execute(opcode, ctx)
        }
    }

    /// Execute instruction (no tracing - default when trace feature is disabled)
    #[cfg(not(feature = "trace"))]
    #[inline(always)]
    pub(super) fn trace_and_execute(
        &mut self,
        opcode: u8,
        ctx: &mut InsnContext,
        _rip: u64,
    ) -> Result<Option<VcpuExit>> {
        self.execute(opcode, ctx)
    }

    /// Uniform-signature wrapper around the `execute` opcode match, used as the
    /// stored handler for opcodes the resolver leaves unmapped (the `_ =>`
    /// unimplemented arm of `execute`). Recovers the opcode from `ctx` so the
    /// stored fn-pointer reproduces the match's behaviour (including its error)
    /// byte-for-byte.
    #[inline(never)]
    #[cold]
    pub(crate) fn execute_via_match(&mut self, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
        let opcode = ctx.opcode;
        self.execute(opcode, ctx)
    }

    #[inline(always)]
    pub(crate) fn inject_undefined_instruction(&mut self) -> Result<Option<VcpuExit>> {
        self.inject_exception(6, None)?;
        Ok(None)
    }

    /// Intel APX requires REX2 to be the final prefix and defines an immediately
    /// preceding legacy REX prefix as #UD. Prefix decoding retains both fields
    /// so the cold and decode-cache-hit paths can enforce the rule identically.
    #[inline(always)]
    pub(crate) fn reject_invalid_rex2_prefix_order(&mut self, ctx: &InsnContext) -> Result<bool> {
        if ctx.rex.is_some() && ctx.rex2.is_some() {
            self.inject_exception(6, None)?;
            return Ok(true);
        }

        Ok(false)
    }

    #[inline(always)]
    pub(crate) fn reject_disabled_apx(&mut self, ctx: &InsnContext) -> Result<bool> {
        if ctx.rex2.is_some() && !self.apx_enabled() {
            self.inject_exception(6, None)?;
            return Ok(true);
        }

        Ok(false)
    }

    /// Dispatch a decode-cache HIT through the pre-resolved handler fn-pointer.
    ///
    /// In the default (non-`trace`) build this is the whole point of the
    /// fn-pointer cache: one indirect call straight into the handler, skipping
    /// the `execute` match and escape chain.
    #[cfg(not(feature = "trace"))]
    #[inline(always)]
    pub(super) fn trace_and_execute_cached(
        &mut self,
        handler: HandlerFn,
        ctx: &mut InsnContext,
        _rip: u64,
    ) -> Result<Option<VcpuExit>> {
        handler(self, ctx)
    }

    /// Tracing build: route the cached hit back through the instrumented
    /// `trace_and_execute` (opcode match) so trace output stays complete and
    /// identical to the pre-fn-pointer behaviour. The resolved handler is
    /// equivalent to the match arm, so correctness is unaffected.
    #[cfg(feature = "trace")]
    #[inline]
    pub(super) fn trace_and_execute_cached(
        &mut self,
        _handler: HandlerFn,
        ctx: &mut InsnContext,
        rip: u64,
    ) -> Result<Option<VcpuExit>> {
        let opcode = ctx.opcode;
        self.trace_and_execute(opcode, ctx, rip)
    }
}
