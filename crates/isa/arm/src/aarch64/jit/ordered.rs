//! Loads and stores that `FEAT_LRCPC3` adds to those with acquire and release
//! semantics.
//!
//! Every host can load and store a general-purpose register with these semantics.
//! `LDAPR` and `STLR` with writeback are such an access. The others are a
//! [sequence](ArmSequence) of one or two of them, which move their value from or
//! to a vector register if they have one. The two accesses of a pair and of a
//! quadword have the order of the interpreter, and native code only makes them if
//! the whole memory is in the inline TLB. If the address is misaligned for an
//! access or if a page is missing, the interpreter executes the instruction.
//!
//! A CPU with `FEAT_LSE2` makes one access to a pair in 16 aligned bytes. If the
//! host can do that too, native code has `LDP` or `STP` with barriers for `LDIAPP`
//! and `STILP`. These have no order of their own between two accesses, so then the
//! pair has to be aligned to its size.

use super::host::{base_offset, base_register, supports_load_acquire_rcpc, supports_single_pair};
use rax_model_arm::common::features::ArmFeatures;
use rax_smir::ir::flags::FlagUpdate;
use rax_smir::ir::ops::{
    ARM_SEQUENCE_ADDRESS, ArmHostAccess, ArmRuntimeOp, ArmSequence, ArmSequenceAccess, ArmStep,
    ArmWriteback, OpKind,
};
use rax_smir::ir::types::{Address, ArchReg, ArmReg, OpWidth, SrcOperand, VReg};

/// The fields of `Rt`, `Rn` and, for `LDP` and `STP`, `Rt2`, which are at the same
/// bits in all words here.
const RT: u32 = 0;
const RN: u32 = 5;
const RT2: u32 = 10;
const ADDRESS: u32 = ARM_SEQUENCE_ADDRESS as u32;

/// The general-purpose register `number`, or zero.
fn register_or_zero(number: u32) -> VReg {
    if number == 31 {
        VReg::Imm(0)
    } else {
        VReg::Arch(ArchReg::Arm(ArmReg::X(number as u8)))
    }
}

/// `LDAPR` of `1 << size` bytes to `W0` or `X0` without a base register, or
/// `LDAR`, which is ordered more strictly.
fn load_acquire(size: u32) -> u32 {
    let load = if supports_load_acquire_rcpc() {
        0x38bf_c000
    } else {
        0x08df_fc00
    };
    size << 30 | load
}

/// `STLR` of `1 << size` bytes from `W0` or `X0` without a base register.
fn store_release(size: u32) -> u32 {
    size << 30 | 0x089f_fc00
}

/// The first of two stores that belong together. On x86-64, every store waits
/// for the earlier loads and stores. Only a later `LDAR` can overtake it, which
/// the second store prevents.
fn first_store_release(size: u32) -> u32 {
    if cfg!(target_arch = "x86_64") {
        size << 30 | 0x3900_0000 // str
    } else {
        store_release(size)
    }
}

/// Which way the value of an instruction goes, and where in memory it is.
struct Transfer {
    raw: u32,
    address: VReg,
    /// The binary logarithm of the size of one access.
    size: u32,
    accesses: u32,
    loads: bool,
    /// Two general-purpose registers are one access.
    single: bool,
    steps: Vec<ArmStep>,
    /// The vector register of the guest, or none.
    vector: u32,
}

impl Transfer {
    fn bytes(&self) -> u32 {
        1 << self.size
    }

    /// The instruction `word`, whose register fields at the bits in `general` have
    /// numbers of temporaries.
    fn instruction(&mut self, word: u32, general: u32) {
        self.steps.push(ArmStep::Instruction { word, general });
    }

    fn fetch(&mut self, general: u8, register: VReg) {
        self.steps.push(ArmStep::Fetch { general, register });
    }

    /// Write a temporary to `register`, unless that is `XZR`.
    fn deliver(&mut self, general: u8, register: VReg) {
        if !matches!(register, VReg::Imm(_)) {
            self.steps.push(ArmStep::Deliver { general, register });
        }
    }

    /// Access the memory with the temporary `general`.
    fn access(&mut self, word: u32, general: u32) {
        self.instruction(word | ADDRESS << RN | general << RT, 1 << RN | 1 << RT);
    }

    /// Move the address to that of the other access.
    fn advance(&mut self, forward: bool) {
        const ADD: u32 = 0x9100_0000;
        const SUB: u32 = 0xd100_0000;
        let opcode = if forward { ADD } else { SUB };
        let word = opcode | self.bytes() << 10 | ADDRESS << RN | ADDRESS << RT;
        self.instruction(word, 1 << RN | 1 << RT);
    }

    /// Load or store the temporaries 0 and 1 at once, with barriers that give the
    /// access the order of `LDAPR` or `STLR`. An x86-64 host needs none before a
    /// store.
    fn access_pair(&mut self) {
        const DMB_ISH: u32 = 0xd503_3bbf;
        const DMB_ISHLD: u32 = 0xd503_39bf;
        const STP: u32 = 0x2900_0000;
        const LOADS: u32 = 1 << 22;
        const DOUBLEWORDS: u32 = 1 << 31;
        let width = if self.size == 3 { DOUBLEWORDS } else { 0 };
        let word = STP | width | ADDRESS << RN | 1 << RT2;
        let general = 1 << RT | 1 << RN | 1 << RT2;
        if self.loads {
            self.instruction(word | LOADS, general);
            return self.instruction(DMB_ISHLD, 0);
        }
        if cfg!(target_arch = "aarch64") {
            self.instruction(DMB_ISH, 0);
        }
        self.instruction(word, general);
        // A later LDAR may not overtake the store.
        self.instruction(DMB_ISH, 0);
    }

    /// Load the temporaries 0 and 1 in this order.
    fn load(&mut self) {
        if self.single {
            return self.access_pair();
        }
        let word = load_acquire(self.size);
        for general in 0..self.accesses {
            if general != 0 {
                self.advance(true);
            }
            self.access(word, general);
        }
    }

    /// Store the temporaries 0 and 1, the one at the higher address first if
    /// `descending`.
    fn store(&mut self, descending: bool) {
        let (first, second) = (first_store_release(self.size), store_release(self.size));
        if self.single {
            self.access_pair();
        } else if self.accesses == 1 {
            self.access(second, 0);
        } else if descending {
            self.advance(true);
            self.access(first, 1);
            self.advance(false);
            self.access(second, 0);
        } else {
            self.access(first, 0);
            self.advance(true);
            self.access(second, 1);
        }
    }

    /// Copy a doubleword of the vector register from or to the temporary with the
    /// same number as in `general`.
    fn move_lane(&mut self, lane: u32, general: u32) {
        const INS: u32 = 0x4e08_1c00; // ins <vector>.d[0], <general>
        const UMOV: u32 = 0x4e08_3c00; // umov <general>, <vector>.d[0]
        const LANE: u32 = 20;
        if self.loads {
            let word = INS | lane << LANE | general << RN | self.vector << RT;
            self.instruction(word, 1 << RN);
        } else {
            let word = UMOV | lane << LANE | self.vector << RN | general << RT;
            self.instruction(word, 1 << RT);
        }
    }

    /// The operation. Its checks find a misaligned address.
    fn sequence(self) -> OpKind {
        const AND: u32 = 0x9240_0000; // and x0, x0, #1
        const LAST_ONE: u32 = 10;
        let is_vector = self.raw >> 26 & 1 != 0;
        // A quadword needs the alignment of all its bytes, unlike a pair of
        // registers (AArch64_UnalignedAccessFaults()). Without it, a pair may be two
        // accesses.
        let is_quadword = is_vector && self.accesses == 2;
        let zero_bits = self.size + u32::from(is_quadword || self.single);
        let mut checks = Vec::new();
        if zero_bits != 0 {
            checks.push(ArmStep::Fetch {
                general: 0,
                register: self.address,
            });
            checks.push(ArmStep::Instruction {
                word: AND | (zero_bits - 1) << LAST_ONE,
                general: 1 << RN | 1 << RT,
            });
        }
        let vectors = u32::from(is_vector) << self.vector;
        let (sources, destinations) = if self.loads {
            (0, vectors)
        } else {
            (vectors, 0)
        };
        let sequence = ArmSequence {
            raw: self.raw,
            requires_zero: (!checks.is_empty()).then_some(0),
            checks,
            access: Some(ArmSequenceAccess {
                address: Address::Direct(self.address),
                bytes: self.accesses * self.bytes(),
                stores: !self.loads,
                tags: false,
            }),
            steps: self.steps,
            elements: None,
            vector_sources: sources,
            vector_destinations: destinations,
            vector_temporaries: 0,
            writes_flags: false,
        };
        OpKind::ArmRuntime(ArmRuntimeOp::Sequence(Box::new(sequence)))
    }
}

fn add(dst: VReg, src: VReg, offset: i64) -> OpKind {
    OpKind::Add {
        dst,
        src1: src,
        src2: SrcOperand::Imm(offset),
        width: OpWidth::W64,
        flags: FlagUpdate::None,
    }
}

/// `LDAPR` and `STLR` with writeback, `LDIAPP` and `STILP`. A pair is one access if
/// `single_pairs`.
fn general_transfer(
    raw: u32,
    single_pairs: bool,
    mut temporary: impl FnMut() -> VReg,
) -> Option<Vec<OpKind>> {
    let loads = raw >> 22 & 1 != 0;
    let pair = raw >> 23 & 1 == 0;
    let writes_back = raw >> 12 & 1 == 0;
    let size = raw >> 30;
    let (rt2, rn, rt) = (raw >> 16 & 31, raw >> 5 & 31, raw & 31);
    let is_transferred = rn != 31 && (rn == rt || pair && rn == rt2);
    if writes_back && is_transferred || loads && pair && rt == rt2 {
        return None;
    }

    let base = base_register(raw);
    let accesses = 1 + u32::from(pair);
    let bytes = i64::from(accesses << size);
    // Loads have their index behind the access, and stores before it.
    let amount = if loads { bytes } else { -bytes };
    if !pair {
        let (host, address) = if loads {
            (load_acquire(size), Address::Direct(base))
        } else {
            (store_release(size), base_offset(base, amount))
        };
        return Some(vec![OpKind::ArmHostAccess(ArmHostAccess {
            host: host | rt,
            address,
            writeback: Some(ArmWriteback {
                register: base,
                amount: SrcOperand::Imm(amount),
            }),
            unprivileged: false,
        })]);
    }

    let mut kinds = Vec::new();
    let moved = writes_back.then(|| {
        let moved = temporary();
        kinds.push(add(moved, base, amount));
        moved
    });
    let mut transfer = Transfer {
        raw,
        address: moved.filter(|_| !loads).unwrap_or(base),
        size,
        accesses,
        loads,
        single: single_pairs,
        steps: Vec::new(),
        vector: 0,
    };
    let [first, second] = [rt, rt2].map(register_or_zero);
    if loads {
        transfer.load();
        transfer.deliver(1, second);
        transfer.deliver(0, first);
    } else {
        transfer.fetch(0, first);
        transfer.fetch(1, second);
        transfer.store(writes_back);
    }
    if let Some(moved) = moved {
        transfer.fetch(0, moved);
        transfer.deliver(0, base);
    }
    kinds.push(transfer.sequence());
    Some(kinds)
}

/// `LDAPUR` and `STLUR` of a vector register, `LDAP1` and `STL1`.
fn vector_transfer(raw: u32, mut temporary: impl FnMut() -> VReg) -> Option<Vec<OpKind>> {
    const DOUBLEWORD: u32 = 3;
    let base = base_register(raw);
    let mut kinds = Vec::new();
    let mut transfer = Transfer {
        raw,
        address: base,
        size: DOUBLEWORD,
        accesses: 1,
        loads: raw >> 22 & 1 != 0,
        single: false,
        steps: Vec::new(),
        vector: raw & 31,
    };
    let is_lane = raw >> 28 & 1 == 0;
    let is_quadword = !is_lane && raw >> 23 & 1 != 0;
    let lane = if is_lane { raw >> 30 & 1 } else { 0 };
    if !is_lane {
        let offset = i64::from((raw << 11) as i32 >> 23);
        if offset != 0 {
            transfer.address = temporary();
            kinds.push(add(transfer.address, base, offset));
        }
        if is_quadword {
            if raw >> 30 != 0 {
                return None;
            }
            transfer.accesses = 2;
        } else {
            transfer.size = raw >> 30;
        }
    }

    if transfer.loads {
        const FMOV: u32 = 0x9e67_0000; // fmov <vector>, <general>
        transfer.load();
        if is_lane {
            transfer.move_lane(lane, 0);
        } else {
            // This clears the upper half.
            transfer.instruction(FMOV | transfer.vector, 1 << RN);
        }
        if is_quadword {
            transfer.move_lane(1, 1);
        }
    } else {
        transfer.move_lane(lane, 0);
        if is_quadword {
            transfer.move_lane(1, 1);
        }
        transfer.store(false);
    }
    kinds.push(transfer.sequence());
    Some(kinds)
}

/// The operations of `raw` if it is an instruction of `FEAT_LRCPC3` in this
/// module. `None` stands for all others and for undefined operands. The CPU has
/// `features`, and `temporary` names a new virtual register.
pub(super) fn ordered_transfer(
    raw: u32,
    features: ArmFeatures,
    temporary: impl FnMut() -> VReg,
) -> Option<Vec<OpKind>> {
    let is_general = raw & 0xbfbf_fc00 == 0x9980_0800 || raw & 0xbfa0_ec00 == 0x9900_0800;
    let is_vector = raw & 0x3f20_0c00 == 0x1d00_0800 || raw & 0xbfbf_fc00 == 0x0d01_8400;
    if is_general {
        let single_pairs = features.contains(ArmFeatures::LSE2) && supports_single_pair(raw >> 30);
        general_transfer(raw, single_pairs, temporary)
    } else if is_vector {
        vector_transfer(raw, temporary)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rax_smir::ir::types::VirtualId;

    /// The operations for a CPU without `FEAT_LSE2`.
    fn operations(raw: u32) -> Option<Vec<OpKind>> {
        operations_with(raw, ArmFeatures::empty())
    }

    fn operations_with(raw: u32, features: ArmFeatures) -> Option<Vec<OpKind>> {
        let mut number = 0;
        ordered_transfer(raw, features, || {
            number += 1;
            VReg::Virtual(VirtualId(number))
        })
    }

    /// The instructions of the sequence at the end of `kinds`.
    fn sequence_words(kinds: &[OpKind], name: &str) -> Vec<u32> {
        let Some(OpKind::ArmRuntime(ArmRuntimeOp::Sequence(sequence))) = kinds.last() else {
            panic!("{name}: {kinds:?}");
        };
        let words = sequence.steps.iter().filter_map(|step| match *step {
            ArmStep::Instruction { word, .. } => Some(word),
            _ => None,
        });
        words.collect()
    }

    #[test]
    fn every_instruction_is_one_access_to_all_its_memory() {
        for (raw, bytes, stores, name) in [
            (0x99c0_0841_u32, 4, false, "ldapr w1, [x2], #4"),
            (0xd9c0_0be1, 8, false, "ldapr x1, [sp], #8"),
            (0x9980_0841, 4, true, "stlr w1, [x2, #-4]!"),
            (0xd980_085f, 8, true, "stlr xzr, [x2, #-8]!"),
            (0x9943_1841, 8, false, "ldiapp w1, w3, [x2]"),
            (0xd943_0841, 16, false, "ldiapp x1, x3, [x2], #16"),
            (0xd95f_1842, 16, false, "ldiapp x2, xzr, [x2]"),
            (0x9903_0841, 8, true, "stilp w1, w3, [x2, #-8]!"),
            (0xd901_1841, 16, true, "stilp x1, x1, [x2]"),
            (0x1d5f_f841, 1, false, "ldapur b1, [x2, #-1]"),
            (0x5d40_0841, 2, false, "ldapur h1, [x2]"),
            (0x9d40_0841, 4, false, "ldapur s1, [x2]"),
            (0xdd40_8841, 8, false, "ldapur d1, [x2, #8]"),
            (0x1dc0_0841, 16, false, "ldapur q1, [x2]"),
            (0x1d9f_0841, 16, true, "stlur q1, [x2, #-16]"),
            (0xdd00_0841, 8, true, "stlur d1, [x2]"),
            (0x0d41_8441, 8, false, "ldap1 {v1.d}[0], [x2]"),
            (0x4d01_8441, 8, true, "stl1 {v1.d}[1], [x2]"),
        ] {
            let kinds = operations(raw).unwrap_or_else(|| panic!("{name}"));
            let accesses: Vec<_> = kinds
                .iter()
                .filter_map(|kind| match kind {
                    OpKind::ArmHostAccess(access) => Some((access.bytes()?, access.stores())),
                    OpKind::ArmRuntime(ArmRuntimeOp::Sequence(sequence)) => {
                        assert!(sequence.valid(), "{name}: {sequence:x?}");
                        let access = sequence.access.as_ref()?;
                        Some((access.bytes, access.stores))
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(accesses, [(bytes, stores)], "{name}");
            // No other access moves to the other side.
            assert!(kinds.iter().any(OpKind::reads_memory), "{name}");
            assert!(kinds.iter().any(OpKind::writes_memory), "{name}");
        }
    }

    /// The memory of an instruction gets its values one after the other.
    #[test]
    fn a_store_with_writeback_starts_at_the_higher_address() {
        const ADD_8: u32 = 0x9100_2042; // add x2, x2, #8
        const SUB_8: u32 = 0xd100_2042; // sub x2, x2, #8
        let first = first_store_release(3) | ADDRESS << RN;
        let second = store_release(3) | ADDRESS << RN;
        let load = load_acquire(3) | ADDRESS << RN;
        for (raw, expected, name) in [
            (
                0xd903_1841,
                vec![first, ADD_8, second | 1],
                "stilp x1, x3, [x2]",
            ),
            (
                0xd903_0841,
                vec![ADD_8, first | 1, SUB_8, second],
                "stilp x1, x3, [x2, #-16]!",
            ),
            (
                0xd943_0841,
                vec![load, ADD_8, load | 1],
                "ldiapp x1, x3, [x2], #16",
            ),
        ] {
            let kinds = operations(raw).unwrap();
            assert_eq!(sequence_words(&kinds, name), expected, "{name}");
        }
    }

    /// `FEAT_LSE2` makes both registers one access if they are aligned to their
    /// size together.
    #[test]
    fn registers_that_are_one_access_have_one_instruction() {
        const DMB_ISH: u32 = 0xd503_3bbf;
        const DMB_ISHLD: u32 = 0xd503_39bf;
        let before: &[u32] = if cfg!(target_arch = "aarch64") {
            &[DMB_ISH]
        } else {
            &[]
        };
        for (raw, access, stores, zero_bits, name) in [
            (0xd903_1841, 0xa900_0440, true, 4, "stilp x1, x3, [x2]"),
            (
                0xd903_0841,
                0xa900_0440,
                true,
                4,
                "stilp x1, x3, [x2, #-16]!",
            ),
            (0x9903_1841, 0x2900_0440, true, 3, "stilp w1, w3, [x2]"),
            (
                0xd943_0841,
                0xa940_0440,
                false,
                4,
                "ldiapp x1, x3, [x2], #16",
            ),
            (0x9943_1841, 0x2940_0440, false, 3, "ldiapp w1, w3, [x2]"),
        ] {
            if !supports_single_pair(raw >> 30) {
                continue;
            }
            let kinds = operations_with(raw, ArmFeatures::LSE2).unwrap();
            let words = sequence_words(&kinds, name);
            if stores {
                assert_eq!(words, [before, &[access, DMB_ISH]].concat(), "{name}");
            } else {
                assert_eq!(words, [access, DMB_ISHLD], "{name}");
            }
            assert!(kinds.iter().any(OpKind::reads_memory), "{name}");
            assert!(kinds.iter().any(OpKind::writes_memory), "{name}");

            let Some(OpKind::ArmRuntime(ArmRuntimeOp::Sequence(sequence))) = kinds.last() else {
                panic!("{name}: {kinds:?}");
            };
            assert!(sequence.valid(), "{name}: {sequence:x?}");
            let mask = 0x9240_0000 | (zero_bits - 1) << 10; // and x0, x0, #mask
            let is_checked = sequence
                .checks
                .iter()
                .any(|step| matches!(*step, ArmStep::Instruction { word, .. } if word == mask));
            assert!(is_checked, "{name}: {:x?}", sequence.checks);
        }
    }

    #[test]
    fn undefined_operands_and_other_instructions_have_no_operations() {
        for (raw, name) in [
            (0xd9c0_0842_u32, "ldapr x2, [x2], #8"),
            (0xd980_0842, "stlr x2, [x2, #-8]!"),
            (0xd942_0841, "ldiapp x1, x2, [x2], #16"),
            (0xd941_1841, "ldiapp x1, x1, [x2]"),
            (0xd902_0841, "stilp x1, x2, [x2, #-16]!"),
            (0x5dc0_0841, "ldapur q1 with a size"),
            (0xd940_0041, "ldapur x1, [x2]"),
            (0xf8bf_c041, "ldapr x1, [x2]"),
            (0x0d40_8441, "ld1 {v1.d}[0], [x2]"),
            (0x3dc0_0041, "ldr q1, [x2]"),
        ] {
            assert!(operations(raw).is_none(), "{name}");
        }
    }
}
