//! SYSTEM issue restrictions and the USR / floating-point interlock.
//! V69 §§2.2.3 and 3.3.4, Table 10-6, and the instruction-specific notes.
use super::*;
use crate::isa::hexagon::HexagonTraceInstruction as Trace;

/// Debug and supervisor exits omitted by the user-mode opcode table.
pub(super) fn decode_exit(
    word: u32,
    isa: HexagonIsa,
) -> Result<Option<DecodedInsn>, OpcodeRestriction> {
    // V69 p.353. Bits 7:5 distinguish BRKPT from TLB and K0 locks.
    if word & 0xffe0_30e0 == 0x57e0_0000 {
        return Ok(Some(DecodedInsn::Rte));
    }
    // Dash fields are not operands.
    if word & 0xffe0_00e0 == 0x6c20_0000 {
        return Ok(Some(DecodedInsn::Breakpoint));
    }
    // V5x through V66 leave bits 13:0 unused. V67 introduces
    // DIAG0/1 and DIAG in the same opcode space (V69 pp.357,365).
    if word & 0xffe0_0000 == 0x6240_0000 {
        let s = ((word >> 16) & 31) as u8;
        let t = ((word >> 8) & 31) as u8;
        let selector = if isa_at_least(isa, HexagonIsa::V67) {
            (word >> 5) & 7
        } else {
            0
        };
        let trace = match selector {
            0 => Trace::Etm(s),
            1 => Trace::Diag(s),
            2 => Trace::Diag0(s, t),
            3 => Trace::Diag1(s, t),
            _ => return Err(OpcodeRestriction::ReservedTrace),
        };
        if !trace.valid() {
            return Err(OpcodeRestriction::ReservedTrace);
        }
        return Ok(Some(DecodedInsn::Trace(trace)));
    }
    // V68 p.389. Keep the five reserved low bits and bit 13 out of
    // the supervisor call's service number.
    if let Some((reg, imm)) = crate::isa::hexagon::hvm::trap_operands(word) {
        if reg != 0 && !isa_at_least(isa, HexagonIsa::V65) {
            return Err(OpcodeRestriction::RegisterTrap);
        }
        return Ok(Some(DecodedInsn::Trap1 { reg, imm }));
    }
    Ok(None)
}

pub(super) fn trap0(word: u32, op: &DecodedOp) -> Result<DecodedInsn, OpcodeRestriction> {
    // LLVM J2_trap0 fixes all non-immediate bits except the parse field.
    // The generated user-mode table matches only the major opcode.
    if word & 0x003f_20e3 != 0 {
        return Err(OpcodeRestriction::ReservedTrap);
    }
    let imm = field_u8(op, b'i').ok_or(OpcodeRestriction::ReservedTrap)?;
    Ok(DecodedInsn::Trap0 { imm })
}

#[derive(Clone, Copy)]
pub(crate) enum Violation {
    Trap,
    Solo,
    Locked,
    Barrier,
    Prefetch,
    Cache,
    Acquire,
    UsrFp,
    UsrField,
    Trace,
    Counter,
    Interrupt,
}

impl Violation {
    pub(crate) fn warning(self) -> &'static str {
        match self {
            Self::Trap => "illegal_system_trap_packet",
            Self::Solo => "illegal_solo_packet",
            Self::Locked => "illegal_locked_packet",
            Self::Barrier => "illegal_barrier_packet",
            Self::Prefetch => "illegal_prefetch_packet",
            Self::Cache => "illegal_cache_packet",
            Self::Acquire => "illegal_acquire_packet",
            Self::UsrFp => "illegal_usr_fp_packet",
            Self::UsrField => "illegal_usr_field_packet",
            Self::Trace => "illegal_trace_packet",
            Self::Counter => "illegal_packet_counter_group",
            Self::Interrupt => "illegal_interrupt_packet_group",
        }
    }

    pub(crate) fn diagnostic(self) -> &'static str {
        match self {
            Self::Trap => "Hexagon system trap must be the only packet word",
            Self::Solo => "Hexagon system instruction must execute alone",
            Self::Locked => "illegal Hexagon locked packet grouping",
            Self::Barrier => "illegal Hexagon barrier packet grouping",
            Self::Prefetch => "illegal Hexagon L2 prefetch packet grouping",
            Self::Cache => "illegal Hexagon data cache packet grouping",
            Self::Acquire => "illegal Hexagon load-acquire packet grouping",
            Self::UsrFp => "Hexagon USR write grouped with floating-point instruction",
            Self::UsrField => "Hexagon USR write grouped with a USR field writer",
            Self::Trace => "illegal Hexagon trace packet grouping",
            Self::Interrupt => {
                "Hexagon interrupt operation requires slot 3 and ALU32 or non-FP XTYPE companions"
            }
            Self::Counter => "UPCYCLE, UTIMER or PKTCOUNT transfer requires Hexagon slot 3",
        }
    }
}

#[derive(Default)]
pub(super) struct Grouping {
    trace: Option<Trace>,
    counter: bool,
    interrupt: bool,
    saw_usr_write: bool,
    saw_usr_field: bool,
    saw_fp: bool,
    non_ax: bool,
    excludes_cache: bool,
    memory: bool,
    excludes_acquire: bool,
}

impl PacketRules {
    /// A class test alone can trigger an enabled accrued exception.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    pub(crate) fn has_fp_operation(&self) -> bool {
        self.system.saw_fp
    }

    /// Called once per occupied slot, before advancing the slot count.
    /// Extenders count toward packet size but never consume a slot.
    pub(super) fn check_system(
        &mut self,
        insn: &DecodedInsn,
        op: Option<Opcode>,
        isa: HexagonIsa,
        extended: bool,
    ) -> Result<(), Violation> {
        use Opcode::*;
        let state = &mut self.system;
        let fp = op.is_some_and(opcode::is_fp_operation);
        state.saw_fp |= fp;
        state.saw_usr_write |= matches!(
            insn,
            DecodedInsn::TfrRrCr { dst: 8, .. } | DecodedInsn::TfrRrCrPair { dst: 8, .. }
        );
        if state.saw_usr_write && state.saw_fp {
            return Err(Violation::UsrFp);
        }

        // V69 §3.3.5 excludes whole USR writes with another potential
        // status result, independent of the actual arithmetic inputs.
        // Loop0 setup also writes LPCFG, including the ordinary form
        // that clears it. Multiple implicit OVF writes alone are legal.
        state.saw_usr_field |= op.is_some_and(|op| {
            opcode::writes_overflow(op)
                || matches!(
                    op,
                    J2_loop0i
                        | J2_loop0r
                        | J2_ploop1si
                        | J2_ploop1sr
                        | J2_ploop2si
                        | J2_ploop2sr
                        | J2_ploop3si
                        | J2_ploop3sr
                )
        });
        if state.saw_usr_write && state.saw_usr_field {
            return Err(Violation::UsrField);
        }

        let solo = self.words == 1 && self.final_word;
        let slot_zero = self.final_word && !extended;
        let ax = slot_zero && !state.non_ax;
        match op {
            _ if matches!(insn, DecodedInsn::System(cmd) if cmd.permits_alu()) => {
                if !ax {
                    return Err(Violation::Cache);
                }
            }
            _ if matches!(insn, DecodedInsn::Breakpoint | DecodedInsn::System(_)) && !solo => {
                return Err(Violation::Solo);
            }
            _ if matches!(insn, DecodedInsn::Trap0 { .. } | DecodedInsn::Trap1 { .. }) && !solo => {
                return Err(Violation::Trap);
            }
            Some(
                J2_pause | Y2_isync | Y2_icinva | Y2_syncht | R6_release_at_vi | R6_release_st_vi
                | S2_storew_rl_at_vi | S2_storew_rl_st_vi | S4_stored_rl_at_vi | S4_stored_rl_st_vi,
            ) if !solo => return Err(Violation::Solo),
            // From V65 the barrier instruction page explicitly requires
            // solo issue. Earlier cores use slot 0 with ALU/non-FP XTYPE.
            Some(Y2_barrier) if isa_at_least(isa, HexagonIsa::V65) => {
                if !solo {
                    return Err(Violation::Solo);
                }
            }
            Some(Y2_barrier) if !ax => return Err(Violation::Barrier),
            Some(L2_loadw_locked | L4_loadd_locked | S2_storew_locked | S4_stored_locked)
                if !ax =>
            {
                return Err(Violation::Locked);
            }
            Some(Y4_l2fetch | Y5_l2fetch) if !ax => return Err(Violation::Prefetch),
            Some(Y2_dccleana | Y2_dcinva | Y2_dccleaninva | Y2_dczeroa)
                if !slot_zero || state.excludes_cache =>
            {
                return Err(Violation::Cache);
            }
            Some(L2_loadw_aq | L4_loadd_aq) if !slot_zero || state.excludes_acquire => {
                return Err(Violation::Acquire);
            }
            _ => {}
        }

        // Slots are encoded in descending order. An earlier LD/ST needs
        // slot 1 if slot 0 is reserved, leaving no space between them.
        let memory = matches!(self.iclass, 3 | 4 | 9 | 0xa)
            || matches!(
                insn,
                DecodedInsn::VLoad { .. }
                    | DecodedInsn::VStore { .. }
                    | DecodedInsn::VGather { .. }
                    | DecodedInsn::VScatter { .. }
            );
        let alu32 = matches!(self.iclass, 7 | 0xb | 0xf);
        let xtype = matches!(self.iclass, 8 | 0xc..=0xe);
        let upper_slot = self.slots < 2;
        let arithmetic = op.is_some() && (alu32 || (upper_slot && xtype && !fp));
        // V69 pp.317,320–322,338,340 and 343. No memory, branch,
        // floating-point, duplex or second control operation may follow.
        if matches!(insn, DecodedInsn::SupervisorTransfer(access)
            if matches!(access.operation, SupervisorOperation::Interrupt(_)))
        {
            if self.slots != 0 || extended {
                return Err(Violation::Interrupt);
            }
            state.interrupt = true;
        } else if state.interrupt && !arithmetic {
            return Err(Violation::Interrupt);
        }
        // All four control-register transfers use slot 3. A predicate
        // logical instruction in the CR class can still use slot 2.
        if matches!(
            insn,
            DecodedInsn::TfrCrR {
                src: 14 | 15 | 18 | 19 | 30 | 31,
                ..
            } | DecodedInsn::TfrCrRPair {
                src: 14 | 18 | 30,
                ..
            } | DecodedInsn::TfrRrCr {
                dst: 14 | 15 | 18 | 19 | 30 | 31,
                ..
            } | DecodedInsn::TfrRrCrPair {
                dst: 14 | 18 | 30,
                ..
            }
        ) {
            if self.slots != 0 || extended {
                return Err(Violation::Counter);
            }
            state.counter = true;
        } else if state.counter && self.iclass == 6 && slots::allowed(insn, op, isa) == 8 {
            return Err(Violation::Counter);
        }
        // V69 pp.357 and 365 put both ports in slot 3. Only ETM
        // requires all its companions to be arithmetic instructions.
        if let DecodedInsn::Trace(trace) = insn {
            if self.slots != 0 || extended {
                return Err(Violation::Trace);
            }
            state.trace = Some(*trace);
        } else if let Some(trace) = state.trace {
            if self.iclass == 6 || (matches!(trace, Trace::Etm(_)) && !arithmetic) {
                return Err(Violation::Trace);
            }
        }
        state.non_ax |= !arithmetic;
        state.excludes_cache |= memory || (!upper_slot && !alu32);
        state.excludes_acquire |= state.memory || (!upper_slot && xtype);
        state.memory |= memory;
        Ok(())
    }
}
