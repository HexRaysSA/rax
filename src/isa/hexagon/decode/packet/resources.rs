//! HVX execution resources and scalar/vector memory pairings. Core slots have a fixed
//! order, but the choice of a compute unit is independent of that order.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Violation {
    Slots,
    StoreLoad,
    StoreCompanion,
    Compute,
    Memory,
    Extract,
    Indexed,
    TemporaryAccumulator,
    PredicateWrite,
}

impl Violation {
    pub(crate) fn warning(self) -> &'static str {
        match self {
            Self::Slots => "invalid_hexagon_slot_assignment",
            Self::StoreLoad => "hexagon_store_before_load_requires_v65",
            Self::StoreCompanion => "invalid_hexagon_slot_one_store",
            Self::Compute => "invalid_hvx_resources",
            Self::Memory => "invalid_hvx_memory_pair",
            Self::Extract => "invalid_hvx_extract_packet",
            Self::Indexed => "invalid_hvx_indexed_packet",
            Self::TemporaryAccumulator => "invalid_hvx_temporary_accumulator",
            Self::PredicateWrite => "duplicate_hvx_predicate_write",
        }
    }

    pub(crate) fn diagnostic(self) -> &'static str {
        match self {
            Self::Slots => "invalid Hexagon packet slot assignment",
            Self::StoreLoad => "slot 1 store with slot 0 load requires V65 or newer",
            Self::StoreCompanion => "slot 0 operation excludes a store in slot 1",
            Self::Compute => "conflicting HVX execution resources",
            Self::Memory => "invalid HVX memory slot pairing",
            Self::Extract => "HVX vextract requires a packet of its own",
            Self::Indexed => "invalid HVX scatter/gather packet",
            Self::TemporaryAccumulator => "HVX temporary cannot supply this accumulator",
            Self::PredicateWrite => "duplicate HVX vector predicate destination",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Compute {
    Free,
    Any,
    EitherPair,
    Shift,
    Permute,
    ShiftPermute,
    Multiply,
    BothMultiply,
    All,
}

impl Compute {
    // V69 HVX Table 4-1. Each alternative occupies a subset of four
    // compute units. The two multiply units are interchangeable.
    fn alternatives(self) -> &'static [u8] {
        const S: u8 = 1;
        const P: u8 = 2;
        const M0: u8 = 4;
        const M1: u8 = 8;
        match self {
            Self::Free => &[0],
            Self::Any => &[S, P, M0, M1],
            Self::EitherPair => &[S | P, M0 | M1],
            Self::Shift => &[S],
            Self::Permute => &[P],
            Self::ShiftPermute => &[S | P],
            Self::Multiply => &[M0, M1],
            Self::BothMultiply => &[M0 | M1],
            Self::All => &[S | P | M0 | M1],
        }
    }
}

// Bit i means that occupying exactly the units in mask i is feasible.
// Keep all possibilities so a later fixed operation can displace an
// earlier flexible one. No backtracking or allocation during decode.
pub(super) struct Resources(u16);

impl Default for Resources {
    fn default() -> Self {
        Self(1)
    }
}

impl Resources {
    pub(super) fn claim(&mut self, compute: Compute) -> Result<(), Violation> {
        let mut next = 0u16;
        let mut remaining = self.0;
        while remaining != 0 {
            let used = remaining.trailing_zeros() as u8;
            remaining &= remaining - 1;
            for &choice in compute.alternatives() {
                if used & choice == 0 {
                    next |= 1 << (used | choice);
                }
            }
        }
        if next == 0 {
            return Err(Violation::Compute);
        }
        self.0 = next;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Port {
    None,
    Load,
    Store,
    Unaligned,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Slot {
    #[default]
    Empty,
    Other,
    ScalarLoad,
    ScalarStore,
    VectorLoad,
    VectorStore,
    Gather,
    Scatter,
    Unaligned,
}

impl Slot {
    pub(super) fn classify(insn: &DecodedInsn, port: Port) -> Self {
        use crate::error::MemoryAccessKind;
        use crate::isa::hexagon::memory_access::scalar_memory_access;
        match port {
            Port::Load if matches!(insn, DecodedInsn::VGather { .. }) => Self::Gather,
            Port::Store if matches!(insn, DecodedInsn::VScatter { .. }) => Self::Scatter,
            Port::Load => Self::VectorLoad,
            Port::Store => Self::VectorStore,
            Port::Unaligned => Self::Unaligned,
            Port::None => match scalar_memory_access(insn).map(|a| a.access) {
                Some(MemoryAccessKind::Read) => Self::ScalarLoad,
                Some(MemoryAccessKind::Write) => Self::ScalarStore,
                _ => Self::Other,
            },
        }
    }

    pub(super) fn memory(self) -> bool {
        !matches!(self, Self::Empty | Self::Other)
    }

    /// The packet arrives in descending order. V69 HVX Table 4-5 lists
    /// the later slot 0 in the *first* column. VMEMU occupies both ports
    /// and needs an entirely empty slot 1, even for an ALU companion.
    pub(super) fn check_pair(
        self,
        zero: Self,
        revision: u16,
        gather_source: bool,
    ) -> Result<(), Violation> {
        use Slot::*;
        let legal = match (self, zero) {
            // V62 PRM §5.3 and V65 §5.5. The assembler's :mem_noshuf
            // leaves this order in the binary. No separate flag is encoded.
            (ScalarStore, ScalarLoad) if revision < 65 => return Err(Violation::StoreLoad),
            (Gather, VectorStore) => gather_source,
            (Gather, _) | (_, Gather) => false,
            (Empty, Unaligned) => true,
            (_, Unaligned) | (Unaligned, _) => false,
            (Empty | Other | ScalarLoad, VectorLoad) => true,
            (Empty | Other | ScalarLoad | ScalarStore | VectorLoad, VectorStore | Scatter) => true,
            (VectorLoad, ScalarStore) => true,
            // V62 Table 4-3 and V65/V66 Table 4-5 allow the opposite
            // order only. V68 Table 5-5 adds this order.
            (VectorLoad, ScalarLoad) => revision >= 68,
            (VectorLoad | VectorStore | Scatter, _) | (_, VectorLoad | VectorStore | Scatter) => {
                false
            }
            _ => true,
        };
        if legal {
            Ok(())
        } else if matches!(self, Gather | Scatter) || matches!(zero, Gather | Scatter) {
            Err(Violation::Indexed)
        } else {
            Err(Violation::Memory)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Compute::*;

    // Independent capacity check. First reserve fixed units, then count
    // intact two-unit groups. Flexible single ALUs fit any remainder.
    fn capacity(ops: &[Compute]) -> bool {
        let (mut shift, mut permute, mut multiply, mut pairs, mut singles) = (0, 0, 0, 0, 0);
        for op in ops {
            match op {
                Free => {}
                Any => singles += 1,
                EitherPair => pairs += 1,
                Shift => shift += 1,
                Permute => permute += 1,
                ShiftPermute => {
                    shift += 1;
                    permute += 1;
                }
                Multiply => multiply += 1,
                BothMultiply => multiply += 2,
                All => {
                    shift += 1;
                    permute += 1;
                    multiply += 2;
                }
            }
        }
        let intact = i32::from(shift + permute == 0) + i32::from(multiply == 0);
        shift <= 1
            && permute <= 1
            && multiply <= 2
            && pairs <= intact
            && shift + permute + multiply + 2 * pairs + singles <= 4
    }

    #[test]
    fn all_compute_sequences_fit_exactly_when_enough_units_remain() {
        let kinds = [
            Free,
            Any,
            EitherPair,
            Shift,
            Permute,
            ShiftPermute,
            Multiply,
            BothMultiply,
            All,
        ];
        for len in 1..=4 {
            for mut n in 0..kinds.len().pow(len) {
                let mut packet = [Free; 4];
                let ops = &mut packet[..len as usize];
                for item in ops.iter_mut() {
                    *item = kinds[n % kinds.len()];
                    n /= kinds.len();
                }
                let mut resources = Resources::default();
                let fits = ops.iter().all(|&op| resources.claim(op).is_ok());
                assert_eq!(fits, capacity(ops), "{ops:?}");
            }
        }
    }
}
