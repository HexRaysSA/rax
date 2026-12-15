//! Packet-local JIT. The cache has no guest memory pointers. Lookup follows
//! checked fetch and admission, so permissions and every word are current.
use super::*;
use crate::smir::lower::cross::hexagon::{NativePacket, PacketState};
use crate::smir::optimize::OptLevel;
use std::collections::HashMap;

const HOT: u8 = 8;
const CAPACITY: usize = 2048;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HexagonJitStats {
    /// Successfully compiled complete packets.
    pub compilations: u64,
    /// Native invocations, including a rejected dynamic GPR write.
    pub native_packets: u64,
    /// Successful reuse of already compiled packet code.
    pub cache_hits: u64,
    /// Packets declined before entry (including cached rejections).
    pub fallbacks: u64,
    /// Replacements after changed words, revision or optimization level.
    pub replacements: u64,
}

enum State {
    Cold(u8),
    Native(NativePacket),
    Rejected,
}
struct Entry {
    words: [Option<u32>; 4],
    level: OptLevel,
    isa: HexagonIsa,
    state: State,
}

pub(super) struct Cache {
    enabled: bool,
    request: Option<(OptLevel, u8)>,
    entries: HashMap<u32, Entry>,
    frame: Vec<u64>,
    stats: HexagonJitStats,
}

impl Default for Cache {
    fn default() -> Self {
        Self {
            enabled: std::env::var_os("RAX_NO_JIT").is_none(),
            request: None,
            entries: HashMap::new(),
            frame: Vec::new(),
            stats: HexagonJitStats::default(),
        }
    }
}

impl Cache {
    /// None selects direct issue, Some(false) is a precise conflict.
    pub(super) fn execute(
        &mut self,
        isa: HexagonIsa,
        pc: u32,
        words: &[Option<u32>; 4],
        state: &mut PacketState,
        registers: &mut HexagonRegisters,
    ) -> Option<bool> {
        let (level, threshold) = self.request?;
        if !self.enabled {
            return None;
        }
        if self.entries.len() >= CAPACITY && !self.entries.contains_key(&pc) {
            self.entries.clear();
        }
        let cold = || Entry {
            words: *words,
            level,
            isa,
            state: State::Cold(0),
        };
        let entry = self.entries.entry(pc).or_insert_with(cold);
        if entry.words != *words || entry.level != level || entry.isa != isa {
            *entry = cold();
            self.stats.replacements = self.stats.replacements.wrapping_add(1);
        }
        if let State::Cold(count) = &mut entry.state {
            *count += 1;
            if *count < threshold {
                return None;
            }
            entry.state = match NativePacket::compile(isa, pc, words, level) {
                Some(packet) => {
                    self.stats.compilations = self.stats.compilations.wrapping_add(1);
                    State::Native(packet)
                }
                None => State::Rejected,
            };
        } else if matches!(entry.state, State::Native(_)) {
            self.stats.cache_hits = self.stats.cache_hits.wrapping_add(1);
        }
        if let State::Native(packet) = &entry.state {
            self.stats.native_packets = self.stats.native_packets.wrapping_add(1);
            Some(packet.execute(registers, &mut self.frame, state))
        } else {
            self.stats.fallbacks = self.stats.fallbacks.wrapping_add(1);
            None
        }
    }
}

impl HexagonVcpu {
    pub(super) fn try_native(
        &mut self,
        pc: u32,
        words: &[Option<u32>; 4],
        rules: &crate::isa::hexagon::decode::PacketRules,
    ) -> Option<bool> {
        self.jit.request?;
        // These are dynamic per-thread grants. A cache entry contains
        // neither their values nor state from a previous packet.
        let mut state = PacketState {
            predicates: rules.predicate_writes(),
            inner_end: rules.loop_ends().0,
            upcycle: self.clocks.accessible(self.hvm.as_ref(), false),
            utimer: self.clocks.accessible(self.hvm.as_ref(), true),
            packet_count: crate::isa::hexagon::counters::accessible(
                self.hvm.as_ref(),
                self.user_packet_count_access,
            ),
            ..Default::default()
        };
        let success = self
            .jit
            .execute(self._isa, pc, words, &mut state, &mut self.regs)?;
        if success {
            self.effects.packet_count_write = state.count_write;
            self.effects.isync = state.isync;
        }
        Some(success)
    }

    /// Request native execution immediately for this one packet. If the
    /// host, packet or current continuation is ineligible, the direct CPU
    /// completes the same packet. The ordinary step_insn remains direct.
    pub fn step_jit(&mut self, level: OptLevel) -> Result<Option<VcpuExit>> {
        self.jit.request = Some((level, 1));
        let result = self.step_insn();
        self.jit.request = None;
        result
    }

    pub(super) fn step_hot(&mut self) -> Result<Option<VcpuExit>> {
        self.jit.request = Some((OptLevel::O2, HOT));
        let result = self.step_counted();
        self.jit.request = None;
        result
    }

    pub fn jit_stats(&self) -> HexagonJitStats {
        self.jit.stats
    }

    /// Evict native code and cached rejections without resetting counters.
    pub fn clear_jit_cache(&mut self) {
        self.jit.entries.clear();
    }
}
