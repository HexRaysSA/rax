//! Instructions of the Memory Tagging Extension.
//!
//! This native code is for memory without allocation tags. A tag that is loaded
//! is zero, and a tag that is stored only has the effects of its instruction on
//! data and on the base register. `LDGM` and `STGM` still need the permission to
//! access their block. The planner leaves [tag accesses](accesses_tags) of other
//! memory to the interpreter. `IRG` picks the lowest tag that its mask permits, or
//! tag zero on a CPU without the extension.

use crate::aarch64::execute::tags::TAG_BLOCK_SIZE;
use rax_smir::ir::flags::FlagUpdate;
use rax_smir::ir::ops::{
    ARM_SEQUENCE_ADDRESS, ArmRuntimeOp, ArmSequence, ArmSequenceAccess, ArmStep, OpKind,
};
use rax_smir::ir::types::{
    Address, ArchReg, ArmReg, DispSize, MemWidth, OpWidth, SrcOperand, VReg,
};

/// Bytes that share an allocation tag.
const GRANULE: i64 = 16;
/// Position of the logical tag in an address.
const TAG_SHIFT: u8 = 56;
const TAG_BITS: u8 = 4;
const WITHOUT_TAG: i64 = !(0xf << TAG_SHIFT);

/// The 64-bit register `number`, or SP if it is 31.
fn register_or_sp(number: u32) -> VReg {
    VReg::Arch(ArchReg::Arm(if number == 31 {
        ArmReg::Sp
    } else {
        ArmReg::X(number as u8)
    }))
}

/// The 64-bit register `number`, or zero if it is 31.
fn register_or_zero(number: u32) -> VReg {
    if number == 31 {
        VReg::Imm(0)
    } else {
        register_or_sp(number)
    }
}

fn constant(dst: VReg, value: i64) -> OpKind {
    OpKind::Mov {
        dst,
        src: SrcOperand::Imm(value),
        width: OpWidth::W64,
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

fn and(dst: VReg, src: VReg, mask: i64) -> OpKind {
    OpKind::And {
        dst,
        src1: src,
        src2: SrcOperand::Imm64(mask),
        width: OpWidth::W64,
        flags: FlagUpdate::None,
    }
}

/// `IRG` with a register that has a one for each tag that it excludes.
fn pick_tag(
    destination: VReg,
    address: VReg,
    excluded: VReg,
    temporary: &mut impl FnMut() -> VReg,
) -> Vec<OpKind> {
    const TAGS: i64 = 0xffff;
    let [permitted, bounded, tag] = [temporary(), temporary(), temporary()];
    vec![
        OpKind::Xor {
            dst: permitted,
            src1: excluded,
            src2: SrcOperand::Imm64(TAGS),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        },
        // Without a permitted tag, the count is 16 and its low bits are zero.
        OpKind::Or {
            dst: bounded,
            src1: permitted,
            src2: SrcOperand::Imm64(TAGS + 1),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        },
        OpKind::Ctz {
            dst: tag,
            src: bounded,
            width: OpWidth::W64,
        },
        OpKind::Bfi {
            dst: destination,
            dst_in: address,
            src: tag,
            lsb: TAG_SHIFT,
            width_bits: TAG_BITS,
            op_width: OpWidth::W64,
        },
    ]
}

/// `SUBP`, `SUBPS`, `IRG` and `GMI`.
fn data_processing(
    raw: u32,
    has_mte: bool,
    temporary: &mut impl FnMut() -> VReg,
) -> Option<Vec<OpKind>> {
    let (rm, rn, rd) = (raw >> 16 & 31, raw >> 5 & 31, raw & 31);
    let first = register_or_sp(rn);
    let sets_flags = raw >> 29 & 1 != 0;
    // A result in XZR is lost.
    let mut result = || {
        if rd == 31 {
            temporary()
        } else {
            register_or_sp(rd)
        }
    };
    match (raw & 0xdfe0_fc00, sets_flags) {
        (0x9ac0_0000, _) => {
            let difference = result();
            let [left, right] = [temporary(), temporary()];
            let address = |dst, src| OpKind::Bfx {
                dst,
                src,
                lsb: 0,
                width_bits: TAG_SHIFT,
                sign_extend: true,
                op_width: OpWidth::W64,
            };
            Some(vec![
                address(left, first),
                address(right, register_or_sp(rm)),
                OpKind::Sub {
                    dst: difference,
                    src1: left,
                    src2: SrcOperand::Reg(right),
                    width: OpWidth::W64,
                    flags: if sets_flags {
                        FlagUpdate::All
                    } else {
                        FlagUpdate::None
                    },
                },
            ])
        }
        (0x9ac0_1000, false) => {
            let destination = register_or_sp(rd);
            Some(if has_mte && rm != 31 {
                pick_tag(destination, first, register_or_sp(rm), temporary)
            } else {
                vec![and(destination, first, WITHOUT_TAG)]
            })
        }
        (0x9ac0_1400, false) => {
            let mask = result();
            let [tag, one, bit] = [temporary(), temporary(), temporary()];
            Some(vec![
                constant(one, 1),
                OpKind::Bfx {
                    dst: tag,
                    src: first,
                    lsb: TAG_SHIFT,
                    width_bits: TAG_BITS,
                    sign_extend: false,
                    op_width: OpWidth::W64,
                },
                OpKind::Shl {
                    dst: bit,
                    src: one,
                    amount: SrcOperand::Reg(tag),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                },
                OpKind::Or {
                    dst: mask,
                    src1: bit,
                    src2: SrcOperand::Reg(register_or_zero(rm)),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                },
            ])
        }
        _ => None,
    }
}

/// Which address a store uses, and what it writes to its base register.
#[derive(Clone, Copy)]
struct Indexing {
    base: VReg,
    /// Bytes from the base to the address.
    offset: i64,
    /// Bytes that the base moves by afterwards.
    writeback: i64,
}

impl Indexing {
    /// `mode` is 1 for the form with an index behind the access, 2 for an offset
    /// and 3 for an index before it.
    fn new(rn: u32, mode: u32, offset: i64) -> Self {
        Self {
            base: register_or_sp(rn),
            offset: if mode == 1 { 0 } else { offset },
            writeback: if mode == 2 { 0 } else { offset },
        }
    }

    fn write_back(self) -> Option<OpKind> {
        (self.writeback != 0).then(|| add(self.base, self.base, self.writeback))
    }
}

/// `kinds`, or an operation without effect if there are none.
fn kinds_or_nop(kinds: Vec<OpKind>) -> Vec<OpKind> {
    if kinds.is_empty() {
        vec![OpKind::Nop]
    } else {
        kinds
    }
}

/// An access to granules, which faults like one of data.
struct GranuleAccess {
    raw: u32,
    /// The address of the first granule.
    address: VReg,
    granules: u32,
    stores: bool,
    /// Whether the access stores zeros. Otherwise it leaves the data alone.
    zeroes_data: bool,
    /// A register and its new value.
    delivers: Option<(VReg, VReg)>,
}

impl GranuleAccess {
    /// The granules can be in two pages. One lookup is for both of them, so that
    /// nothing changes if native code cannot access the second one. The runtime
    /// then executes the whole instruction, with its writeback.
    fn operation(self) -> OpKind {
        const ZERO: u8 = 31;
        const STR_Q31: u32 = 0x3d80_001f; // str q31, [<general>]
        const STP_Q31_Q31: u32 = 0xad00_7c1f; // stp q31, q31, [<general>]
        const BASE_FIELD: u32 = 5;
        let mut steps = Vec::new();
        if self.zeroes_data {
            let store = if self.granules == 1 {
                STR_Q31
            } else {
                STP_Q31_Q31
            };
            steps.push(ArmStep::Constant {
                vector: ZERO,
                value: 0,
            });
            steps.push(ArmStep::Instruction {
                word: store | u32::from(ARM_SEQUENCE_ADDRESS) << BASE_FIELD,
                general: 1 << BASE_FIELD,
            });
        }
        if let Some((destination, value)) = self.delivers {
            let general = 0;
            steps.push(ArmStep::Fetch {
                general,
                register: value,
            });
            steps.push(ArmStep::Deliver {
                general,
                register: destination,
            });
        }
        let sequence = ArmSequence {
            raw: self.raw,
            checks: Vec::new(),
            requires_zero: None,
            steps,
            access: Some(ArmSequenceAccess {
                address: Address::Direct(self.address),
                bytes: self.granules * GRANULE as u32,
                stores: self.stores,
            }),
            elements: None,
            vector_sources: 0,
            vector_destinations: 0,
            vector_temporaries: u32::from(self.zeroes_data) << ZERO,
            writes_flags: false,
        };
        OpKind::ArmRuntime(ArmRuntimeOp::Sequence(Box::new(sequence)))
    }
}

/// `LDG`, `LDGM` and `STGM`.
fn tag_load_or_block(raw: u32, temporary: &mut impl FnMut() -> VReg) -> Option<Vec<OpKind>> {
    const LDG: u32 = 0b01;
    const STGM: u32 = 0b10;
    const LDGM: u32 = 0b11;
    const BLOCK: i64 = 4 << TAG_BLOCK_SIZE;
    let (rn, rt) = (raw >> 5 & 31, raw & 31);
    let destination = (rt != 31).then(|| register_or_sp(rt));
    let operation = raw >> 22 & 3;
    if operation == LDG {
        let load = destination.map(|register| and(register, register, WITHOUT_TAG));
        return Some(kinds_or_nop(load.into_iter().collect()));
    }
    let field = raw >> 12 & 0x1ff;
    if !matches!(operation, STGM | LDGM) || field != 0 {
        return None;
    }
    // The granules of a block are in one page, so the first one stands for all.
    let address = temporary();
    let access = GranuleAccess {
        raw,
        address,
        granules: 1,
        stores: operation == STGM,
        zeroes_data: false,
        delivers: destination
            .filter(|_| operation == LDGM)
            .map(|register| (register, VReg::Imm(0))),
    };
    Some(vec![
        and(address, register_or_sp(rn), -BLOCK),
        access.operation(),
    ])
}

/// `STG`, `STZG`, `ST2G` and `STZ2G`.
fn tag_store(raw: u32, mode: u32, temporary: &mut impl FnMut() -> VReg) -> Vec<OpKind> {
    let operation = raw >> 22 & 3;
    let offset = i64::from((raw << 11) as i32 >> 23) * GRANULE;
    let indexing = Indexing::new(raw >> 5 & 31, mode, offset);
    let zeroes_data = operation & 1 != 0;
    if !zeroes_data {
        return kinds_or_nop(indexing.write_back().into_iter().collect());
    }
    let [sum, address] = [temporary(), temporary()];
    let mut kinds = vec![
        add(sum, indexing.base, indexing.offset),
        and(address, sum, -GRANULE),
    ];
    let delivers = (indexing.writeback != 0).then(|| {
        let moved = temporary();
        kinds.push(add(moved, indexing.base, indexing.writeback));
        (indexing.base, moved)
    });
    let access = GranuleAccess {
        raw,
        address,
        granules: 1 + (operation >> 1),
        stores: true,
        zeroes_data,
        delivers,
    };
    kinds.push(access.operation());
    kinds
}

/// `STGP`.
fn store_pair(raw: u32) -> Vec<OpKind> {
    let mode = raw >> 23 & 3;
    let offset = i64::from((raw << 10) as i32 >> 25) * GRANULE;
    let indexing = Indexing::new(raw >> 5 & 31, mode, offset);
    let store = OpKind::StorePair {
        src1: register_or_zero(raw & 31),
        src2: register_or_zero(raw >> 10 & 31),
        addr: Address::BaseOffset {
            base: indexing.base,
            offset: indexing.offset,
            disp_size: DispSize::Auto,
        },
        width: MemWidth::B8,
    };
    let mut kinds = vec![store];
    kinds.extend(indexing.write_back());
    kinds
}

fn is_store_pair(raw: u32) -> bool {
    raw & 0xfe40_0000 == 0x6800_0000 && raw >> 23 & 3 != 0
}

fn is_tag_access(raw: u32) -> bool {
    raw & 0xff20_0000 == 0xd920_0000
}

/// Whether `raw` loads or stores allocation tags.
pub(super) fn accesses_tags(raw: u32) -> bool {
    is_tag_access(raw) || is_store_pair(raw)
}

/// Whether `raw` is `LDGM`, `STGM` or `STZGM`, which are undefined at EL0.
pub(super) fn is_tag_block(raw: u32) -> bool {
    is_tag_access(raw) && raw >> 10 & 3 == 0 && raw >> 22 & 3 != 1
}

/// The register with the address of `raw` if it is `STZGM`. In memory without
/// tags, it has the effect of `DC ZVA`.
pub(super) fn zeroed_tag_block(raw: u32) -> Option<VReg> {
    (raw & 0xffff_fc00 == 0xd920_0000).then(|| register_or_sp(raw >> 5 & 31))
}

/// Native code for `raw`, if it is an instruction that uses tags, for memory
/// without them. `ADDG` and `SUBG` have SMIR of the lifter.
pub(super) fn tag_operations(
    raw: u32,
    has_mte: bool,
    mut temporary: impl FnMut() -> VReg,
) -> Option<Vec<OpKind>> {
    if is_store_pair(raw) {
        return Some(store_pair(raw));
    }
    if !is_tag_access(raw) {
        return data_processing(raw, has_mte, &mut temporary);
    }
    match raw >> 10 & 3 {
        0 => tag_load_or_block(raw, &mut temporary),
        mode => Some(tag_store(raw, mode, &mut temporary)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rax_smir::ir::types::VirtualId;

    fn operations(raw: u32) -> Option<Vec<OpKind>> {
        let mut number = 0;
        tag_operations(raw, true, || {
            number += 1;
            VReg::Virtual(VirtualId(number))
        })
    }

    #[test]
    fn only_tag_instructions_have_operations() {
        // An instruction has one access for all its granules. A block has one as
        // well, although it only has to fault like data.
        for (raw, name, loads, stores) in [
            (0x9ac2_0020, "subp x0, x1, x2", 0, 0),
            (0xbac2_0020, "subps x0, x1, x2", 0, 0),
            (0x9ac2_1020, "irg x0, x1, x2", 0, 0),
            (0x9ac2_1420, "gmi x0, x1, x2", 0, 0),
            (0xd960_0020, "ldg x0, [x1]", 0, 0),
            (0xd920_0820, "stg x0, [x1]", 0, 0),
            (0xd960_0820, "stzg x0, [x1]", 0, 1),
            (0xd9a0_0820, "st2g x0, [x1]", 0, 0),
            (0xd9e0_0c20, "stz2g x0, [x1, #0]!", 0, 1),
            (0xd9e0_1420, "stz2g x0, [x1], #16", 0, 1),
            (0x6900_0820, "stgp x0, x2, [x1]", 0, 1),
            (0xd9e0_0020, "ldgm x0, [x1]", 1, 0),
            (0xd9a0_0020, "stgm x0, [x1]", 0, 1),
        ] {
            let kinds = operations(raw).unwrap_or_else(|| panic!("{name}"));
            let count = |is_access: fn(&OpKind) -> bool| {
                kinds.iter().filter(|&kind| is_access(kind)).count()
            };
            assert_eq!(count(OpKind::reads_memory), loads, "{name}: {kinds:?}");
            assert_eq!(count(OpKind::writes_memory), stores, "{name}: {kinds:?}");
            assert_eq!(accesses_tags(raw), name.contains('['), "{name}");
            assert_eq!(is_tag_block(raw), name.contains("gm "), "{name}");
        }
        let register = |number| Some(register_or_sp(number));
        assert_eq!(zeroed_tag_block(0xd920_0020), register(1)); // stzgm x0, [x1]
        assert_eq!(zeroed_tag_block(0xd920_03e0), register(31)); // stzgm x0, [sp]
        assert_eq!(zeroed_tag_block(0xd920_0420), None); // stg x0, [x1], #0
        assert!(is_tag_block(0xd920_0020));
        for (raw, name) in [
            (0x9ac2_0820, "udiv x0, x1, x2"),
            (0x9ac2_3020, "pacga x0, x1, x2"),
            (0x1ac2_0020, "subp with a 32-bit width"),
            (0xbac2_1020, "irg with flags"),
            (0xd900_0020, "stlur x0, [x1]"),
            (0xd920_0020, "stzgm x0, [x1]"),
            (0xd9e0_1020, "ldgm with an offset"),
            (0x6940_0820, "ldpsw x0, x2, [x1]"),
            (0x6800_0820, "stgp without an index"),
        ] {
            assert!(operations(raw).is_none(), "{name}");
        }
    }
}
