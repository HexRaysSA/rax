//! Packet-local JIT. The cache has no guest memory pointers. Lookup follows
//! checked fetch and admission, so permissions and every word are current.
use crate::cpu::HexagonVcpu;
use rax_contracts::{VCpu, VcpuExit};
use rax_core::error::Result;
use rax_core::guest::HexagonIsa;
use rax_smir::abi::hexagon::PacketState;
use rax_smir::lower::cross::hexagon::{NativePacket, Outcome};
use rax_smir::optimize::OptLevel;
use std::collections::HashMap;
use std::sync::Arc;

mod indexed;
mod memory;

const HOT: u8 = 8;
const CAPACITY: usize = 2048;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HexagonJitStats {
    /// Successfully compiled complete packets.
    pub compilations: u64,
    /// Packets completed by native code, including rejected write
    /// claims. A fault or a handoff before a device access is excluded.
    pub native_packets: u64,
    /// Successful reuse of already compiled packet code.
    pub cache_hits: u64,
    /// Packets returned to direct execution before any guest effect.
    pub fallbacks: u64,
    /// Replacements after changed words, revision or optimization level.
    pub replacements: u64,
}

enum State {
    Cold(u8),
    Native(Arc<NativePacket>),
    Rejected,
}
struct Entry {
    words: [Option<u32>; 4],
    level: OptLevel,
    isa: HexagonIsa,
    state: State,
}

pub(crate) struct Cache {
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
    fn lookup(
        &mut self,
        isa: HexagonIsa,
        pc: u32,
        words: &[Option<u32>; 4],
    ) -> Option<Arc<NativePacket>> {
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
                    State::Native(Arc::new(packet))
                }
                None => State::Rejected,
            };
        } else if matches!(entry.state, State::Native(_)) {
            self.stats.cache_hits = self.stats.cache_hits.wrapping_add(1);
        }
        if let State::Native(packet) = &entry.state {
            Some(Arc::clone(packet))
        } else {
            self.stats.fallbacks = self.stats.fallbacks.wrapping_add(1);
            None
        }
    }
}

impl HexagonVcpu {
    pub(crate) fn try_native(
        &mut self,
        pc: u32,
        words: &[Option<u32>; 4],
        rules: &crate::decode::PacketRules,
    ) -> Result<Option<Outcome>> {
        let Some(packet) = self.jit.lookup(self._isa, pc, words) else {
            return Ok(None);
        };
        // These are dynamic per-thread grants. A cache entry contains
        // neither their values nor state from a previous packet.
        let mut state = PacketState {
            return_pc: rules
                .rte
                .then(|| self.hardware().expect("admitted RTE").read(3)),
            guest: rules
                .guest
                .map(|access| (access, self.guest_inputs(access))),
            thread: match rules.machine {
                Some(crate::decode::SystemOperation::Thread { command, mask }) => {
                    Some((command, mask))
                }
                _ => None,
            },
            supervisor: self.effects.supervisor,
            predicates: rules.predicate_writes(),
            inner_end: rules.loop_ends().0,
            upcycle: self.clocks.accessible(self.hvm.as_ref(), false)
                && self.hardware().is_none_or(|hw| hw.cycle_access()),
            utimer: self.clocks.accessible(self.hvm.as_ref(), true),
            packet_count: self.packet_counter().accessible,
            ..Default::default()
        };
        // Keep the frame private across checked accesses. The memory
        // service only sees a typed request and the packet's entry state.
        let mut frame = std::mem::take(&mut self.jit.frame);
        let mut service = memory::Service::default();
        let result = packet.compute(&self.regs, &mut frame, &state, |request| {
            self.native_transfer(pc, request, &mut service)
        });
        self.jit.frame = frame;
        let Some(outcome) = result? else {
            self.jit.stats.fallbacks = self.jit.stats.fallbacks.wrapping_add(1);
            return Ok(None);
        };
        self.jit.stats.native_packets = self.jit.stats.native_packets.wrapping_add(1);
        if outcome == Outcome::Ready {
            packet.publish(&mut self.regs, &self.jit.frame, &mut state);
            self.effects.guest_write = state.guest.filter(|(access, _)| access.to_guest);
            self.effects.supervisor = state.supervisor;
            self.effects.thread = state.selected_thread;
            self.effects.packet_count_write = state.count_write;
            self.effects.isync = state.isync;
            self.effects.scatter_adds = service.scatter_adds;
            if let Some(action) = service.cache {
                self.effects.cache = Some(action);
            }
            self.effects.dma = service.dma;
            self.effects.tlb = service.tlb;
        }
        Ok(Some(outcome))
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

    pub(crate) fn step_hot(&mut self) -> Result<Option<VcpuExit>> {
        self.jit.request = Some((OptLevel::O2, HOT));
        let result = self.step_counted();
        self.jit.request = None;
        result
    }

    pub fn jit_stats(&self) -> HexagonJitStats {
        self.jit.stats
    }

    /// Include packets that begin in the preceding line, even across a
    /// wrapping page boundary.
    pub(crate) fn invalidate_instruction_set(
        &mut self,
        selection: crate::hardware::icache::Selection,
    ) {
        self.jit.entries.retain(|pc, entry| {
            !entry
                .words
                .iter()
                .enumerate()
                .any(|(i, word)| word.is_some() && selection.matches(pc.wrapping_add(4 * i as u32)))
        });
    }

    /// Evict native code and cached rejections without resetting counters.
    pub fn clear_jit_cache(&mut self) {
        self.jit.entries.clear();
    }
}
