//! Why the interpreter executed an instruction, for the counters of `RAX_JIT_STATS`.
//!
//! The interpreter gets an instruction in two ways. The dispatcher executes it because
//! no region runs at the PC ([`InterpretCause`]), or native code calls the interpreter in
//! the middle of a region or a burst ([`CalloutCause`]).
//!
//! The dispatcher looks for native code only at the [entries](super::entry), so an
//! instruction elsewhere has the cause of the last entry. Nothing here runs without the
//! counters.

use super::run::a64_jit_globally_enabled;
use super::words::is_access;
use super::*;
use std::sync::atomic::Ordering;

/// Why the dispatcher interpreted an instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum InterpretCause {
    /// The code is not hot yet.
    Cold,
    /// The region accesses memory through SP, which is not aligned.
    StackAlignment,
    /// The instructions that may still execute are fewer than the longest pass of the
    /// region.
    Budget,
    /// Native code left before the instruction, whose access it does not make itself.
    GivenUp,
    /// PSTATE, breakpoints, watched instructions or floating-point traps keep native
    /// code from running.
    State,
    /// The code has no native form.
    Uncompiled,
    /// Native code is off for the CPU, or a recorder listens to it.
    Off,
}

impl InterpretCause {
    /// All causes with their names, in the order of their numbers.
    pub(super) const ALL: [(Self, &'static str); 7] = [
        (Self::Cold, "cold code"),
        (Self::StackAlignment, "stack alignment"),
        (Self::Budget, "budget"),
        (Self::GivenUp, "given up"),
        (Self::State, "state of the CPU"),
        (Self::Uncompiled, "uncompiled"),
        (Self::Off, "native code off"),
    ];

    pub(super) fn name(self) -> &'static str {
        Self::ALL[self as usize].1
    }
}

/// Why native code called the interpreter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum CalloutCause {
    /// The instruction raised an exception, or the embedder has to answer it.
    Exception,
    /// The instruction is not a load or store and has no native form.
    Operation,
    /// The access reached a device, or memory without a host address.
    Device,
    /// The access stored to a page with compiled code.
    CodePage,
    /// The access stored to a page whose stores have to reach the memory system.
    ObservedPage,
    /// The access was the first one to its page since the TLB lost it.
    MissedPage,
    /// Native code makes no such access, for example because of its alignment.
    OtherAccess,
}

impl CalloutCause {
    /// All causes with their names, in the order of their numbers.
    pub(super) const ALL: [(Self, &'static str); 7] = [
        (Self::Exception, "exception"),
        (Self::Operation, "operation"),
        (Self::Device, "device"),
        (Self::CodePage, "code page"),
        (Self::ObservedPage, "observed page"),
        (Self::MissedPage, "missed page"),
        (Self::OtherAccess, "other access"),
    ];

    pub(super) fn name(self) -> &'static str {
        Self::ALL[self as usize].1
    }
}

/// A data access of an instruction that native code left to the interpreter.
#[derive(Clone, Copy, Debug)]
pub(super) struct LeftAccess {
    pub(super) address: u64,
    pub(super) bytes: u64,
    pub(super) is_write: bool,
}

/// What is known about a callout before its instruction executes.
#[derive(Clone, Copy, Debug)]
pub(super) struct Callout {
    pc: u64,
    word: Option<u32>,
    access: Option<LeftAccess>,
    /// Whether the TLB had the page of `access`.
    was_cached: bool,
}

impl AArch64Cpu {
    /// Note why the instructions from here on are interpreted.
    #[inline]
    pub(super) fn jit_count_cause(&mut self, cause: InterpretCause) {
        self.jit_count(|stats| stats.cause = cause);
    }

    /// Note why no region ran at the current PC.
    pub(super) fn jit_count_refusal(&mut self, mode: JitModeTag, budget: u64) {
        let Some(stats) = &self.jit.stats else {
            return;
        };
        let key = (self.pc, mode);
        let cause = if stats.given_up == Some(self.pc) {
            InterpretCause::GivenUp
        } else if let Some(region) = self.jit.multi_cache.get(&key) {
            if !self.jit_stack_allows(region, self.current_sp()) {
                InterpretCause::StackAlignment
            } else if budget < region.max_slice_insns {
                InterpretCause::Budget
            } else {
                InterpretCause::GivenUp
            }
        } else if self.jit.ineligible.contains_key(&key) {
            InterpretCause::Uncompiled
        } else {
            InterpretCause::Cold
        };
        self.jit_count_cause(cause);
    }

    /// Record that the instruction at the current PC is about to be interpreted.
    #[inline]
    pub(in crate::aarch64) fn jit_count_interpreted(&mut self) {
        if self.jit.stats.is_some() {
            let pc = self.pc;
            let word = self.jit_peek_word(pc);
            let is_off = self.native_code_is_off() || !a64_jit_globally_enabled();
            self.jit_count(|stats| {
                if is_off {
                    stats.cause = InterpretCause::Off;
                }
                stats.given_up = None;
                stats.count_interpreted(pc, word);
            });
        }
    }

    /// Tell the counters which access the next callout is about.
    #[inline]
    pub(super) fn jit_count_left_access(&mut self, access: LeftAccess) {
        self.jit_count(|stats| stats.left_access = Some(access));
    }

    /// Start to count a callout for the instruction at the PC.
    #[inline]
    pub(super) fn jit_start_callout(&mut self) -> Option<Callout> {
        let stats = self.jit.stats.as_deref_mut()?;
        stats.fallback_instructions += 1;
        let access = stats.left_access.take();
        let tlb = &self.jit.fast_tlb;
        let was_cached = access.is_some_and(|access| tlb.has_page_of(self.current_el, access));
        // The interpreter notes the misses of this instruction again.
        self.jit.missed_pages.forget_data();
        Some(Callout {
            pc: self.pc,
            word: self.jit_peek_word(self.pc),
            access,
            was_cached,
        })
    }

    /// Finish what [`Self::jit_start_callout`] has started after the instruction ended
    /// with `result`.
    #[inline]
    pub(super) fn jit_end_callout(
        &mut self,
        callout: Option<Callout>,
        result: &Result<CpuExit, ArmError>,
    ) {
        if let Some(callout) = callout {
            let cause = if matches!(result, Ok(CpuExit::Continue)) {
                self.callout_cause(&callout)
            } else {
                CalloutCause::Exception
            };
            self.jit_count(|stats| stats.count_callout(cause, callout.pc, callout.word));
        }
    }

    fn callout_cause(&self, callout: &Callout) -> CalloutCause {
        if self.jit.missed_pages.has_device() {
            return CalloutCause::Device;
        }
        let noted = || {
            let (address, is_write) = self.jit.missed_pages.data()?;
            Some(LeftAccess {
                address,
                bytes: 1,
                is_write,
            })
        };
        let Some(access) = callout.access.or_else(noted) else {
            return match callout.word {
                Some(word) if !is_access(word) => CalloutCause::Operation,
                _ => CalloutCause::OtherAccess,
            };
        };
        // The level belongs to a fault that may still have to be reported.
        let fault_level = self.last_fault_level.load(Ordering::Relaxed);
        let page = self.effective_data_address(access.address, self.current_el) & !0xfff;
        let translation = self.jit_translate_normal_page(page, access.is_write);
        self.last_fault_level.store(fault_level, Ordering::Relaxed);
        let Some(physical) = translation else {
            return CalloutCause::Device;
        };
        let last = access.address.wrapping_add(access.bytes.saturating_sub(1));
        if self.memory.jit_ram_page_host_ptr(physical, false).is_none() {
            CalloutCause::Device
        } else if access.is_write && self.jit_has_code_of(physical) {
            CalloutCause::CodePage
        } else if access.is_write && self.observes_stores(physical) {
            CalloutCause::ObservedPage
        } else if callout.was_cached || (access.address ^ last) >> 12 != 0 {
            CalloutCause::OtherAccess
        } else {
            CalloutCause::MissedPage
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_numbers_of_the_causes_are_their_places_in_the_reports() {
        for (index, (cause, name)) in InterpretCause::ALL.into_iter().enumerate() {
            assert_eq!(cause as usize, index);
            assert_eq!(cause.name(), name);
        }
        for (index, (cause, name)) in CalloutCause::ALL.into_iter().enumerate() {
            assert_eq!(cause as usize, index);
            assert_eq!(cause.name(), name);
        }
    }
}
