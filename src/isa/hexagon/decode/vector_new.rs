//! V69 HVX §4.2 and Store - new. Os counts HVX instructions, including
//! those without a usable result. A scalar or an extender contributes zero.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VectorSource {
    Register(u8),
    Gather,
}

#[derive(Clone, Copy, Default)]
struct Producer {
    results: [Option<VectorSource>; 2],
    guard: Option<(u8, bool)>,
}

#[derive(Default)]
pub(super) struct VectorHistory {
    // At most three preceding operations are addressable. Slot zero is
    // the immediately preceding HVX operation, irrespective of scalar slots.
    recent: [Producer; 3],
    operations: u8,
    histograms: u8,
    single_input: bool,
    memories: u8,
    gather: bool,
    scatter_conflict: bool,
    pub(super) resolved: Option<VectorSource>,
}

fn register(reg: u8) -> Option<VectorSource> {
    Some(VectorSource::Register(reg))
}

impl VectorHistory {
    // V69 Tables 4-1 and 4-2. The histogram occupies every compute
    // resource and needs exactly one temporary vector, never a .cur load.
    pub(super) fn valid_histogram(&self) -> bool {
        self.histograms == 0 || (self.histograms == 1 && self.operations == 2 && self.single_input)
    }

    /// Table 4-5. A scatter occupies slot zero and can only share one
    /// earlier memory slot. A gather consumes both slots with its store.
    pub(super) fn indexed_group(&mut self, insn: &DecodedInsn, final_word: bool) -> bool {
        let valid = match insn {
            DecodedInsn::VGather { .. } => {
                self.gather = true;
                self.memories == 0
            }
            DecodedInsn::VScatter { .. } => {
                final_word && !self.gather && !self.scatter_conflict && self.memories < 2
            }
            DecodedInsn::VStore { new_value, .. } => {
                self.scatter_conflict = true;
                !self.gather || *new_value
            }
            DecodedInsn::VLoad { aligned, .. } => {
                self.scatter_conflict |= !aligned;
                !self.gather
            }
            _ if crate::isa::hexagon::memory_access::scalar_memory_access(insn).is_some() => {
                !self.gather
            }
            _ => return true,
        };
        self.memories += 1;
        valid
    }

    pub(super) fn observe(&mut self, insn: &DecodedInsn, final_word: bool) -> bool {
        let mut guard = None;
        let results = match *insn {
            DecodedInsn::VStore {
                src,
                new_value: true,
                pred,
                ..
            } => {
                self.operations += 1;
                let Some(distance) = usize::from(src >> 1).checked_sub(1) else {
                    return false;
                };
                // The store must never execute when its producer is
                // canceled. Both read packet-entry scalar predicates.
                let consumer = pred.map(|p| (p.pred, p.sense));
                self.resolved = self
                    .recent
                    .get(distance)
                    .filter(|row| final_word && (row.guard.is_none() || row.guard == consumer))
                    .and_then(|row| row.results[usize::from(src & 1)]);
                return self.resolved.is_some();
            }
            // .tmp never writes a vector register, so it cannot produce
            // an architectural V.new value. VGATHER has dedicated scratch.
            DecodedInsn::VTemp { high: None, .. }
            | DecodedInsn::VLoad {
                mode: VLoadMode::Temporary,
                ..
            } => {
                self.single_input = true;
                [None; 2]
            }
            DecodedInsn::VTemp { .. }
            | DecodedInsn::VStore { .. }
            | DecodedInsn::VScatter { .. } => [None; 2],
            DecodedInsn::VLoad { dst, pred, .. } => {
                guard = pred.map(|p| (p.pred, p.sense));
                [register(dst), None]
            }
            DecodedInsn::VGather { .. } => [Some(VectorSource::Gather), None],
            DecodedInsn::Unknown(word) => {
                let Some(op) = opcode::decode_word(word) else {
                    return true;
                };
                if op.class != opcode::EncClass::ExtMmvec {
                    return true;
                }
                if matches!(
                    op.opcode,
                    Opcode::V6_vhist
                        | Opcode::V6_vhistq
                        | Opcode::V6_vwhist128
                        | Opcode::V6_vwhist128m
                        | Opcode::V6_vwhist128q
                        | Opcode::V6_vwhist128qm
                        | Opcode::V6_vwhist256
                        | Opcode::V6_vwhist256_sat
                        | Opcode::V6_vwhist256q
                        | Opcode::V6_vwhist256q_sat
                ) {
                    self.histograms += 1;
                }
                let field = |letter| field_u8(&op, letter);
                let sense = match op.opcode {
                    Opcode::V6_vcmov | Opcode::V6_vccombine => Some(true),
                    Opcode::V6_vncmov | Opcode::V6_vnccombine => Some(false),
                    _ => None,
                };
                if let Some(sense) = sense {
                    let Some(pred) = field(b's') else {
                        return false;
                    };
                    guard = Some((pred, sense));
                }
                match opcode::hvx_result_fields(op.opcode) {
                    [single] => [field(*single).and_then(register), None],
                    [a, b] if a == b => {
                        let base = field(*a);
                        [base.and_then(register), base.and_then(|r| register(r ^ 1))]
                    }
                    // VDEAL and VSHUFF write two independent V registers.
                    [a, b] => [field(*a).and_then(register), field(*b).and_then(register)],
                    _ => [None; 2],
                }
            }
            _ => return true,
        };
        self.operations += 1;
        self.recent.rotate_right(1);
        self.recent[0] = Producer { results, guard };
        true
    }
}
