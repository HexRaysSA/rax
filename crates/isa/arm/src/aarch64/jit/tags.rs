//! Instructions of the Memory Tagging Extension.
//!
//! This native code is for memory without allocation tags. A tag that is loaded
//! is zero, and a tag that is stored only has the effects of its instruction on
//! data and on the base register. The planner leaves [tag accesses](accesses_tags)
//! of other memory to the interpreter. `IRG` picks the lowest tag that its mask
//! permits, or tag zero on a CPU without the extension.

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

/// `STG`, `STZG`, `ST2G`, `STZ2G`, `LDG`, `STGM` and `LDGM`.
fn tag_access(raw: u32, temporary: &mut impl FnMut() -> VReg) -> Option<Vec<OpKind>> {
    if raw & 0xff20_0000 != 0xd920_0000 {
        return None;
    }
    let (rn, rt) = (raw >> 5 & 31, raw & 31);
    let (operation, mode) = (raw >> 22 & 3, raw >> 10 & 3);
    let field = raw >> 12 & 0x1ff;
    if mode == 0 {
        // The loads and stores of several tags process one granule.
        let loads = operation & 1 != 0;
        let several = operation & 2 != 0;
        if several && field != 0 || !several && !loads {
            return None;
        }
        let mut kinds = Vec::new();
        if several && !(loads && rn == rt) {
            let base = register_or_sp(rn);
            let granule = temporary();
            kinds.push(and(granule, base, -GRANULE));
            kinds.push(add(base, granule, GRANULE));
        }
        if loads && rt != 31 {
            let register = register_or_sp(rt);
            kinds.push(if several {
                constant(register, 0)
            } else {
                and(register, register, WITHOUT_TAG)
            });
        }
        return Some(kinds_or_nop(kinds));
    }

    let offset = i64::from((field << 23) as i32 >> 23) * GRANULE;
    let indexing = Indexing::new(rn, mode, offset);
    let mut kinds = Vec::new();
    let zeroes_data = operation & 1 != 0;
    if zeroes_data {
        let [sum, address] = [temporary(), temporary()];
        kinds.push(add(sum, indexing.base, indexing.offset));
        kinds.push(and(address, sum, -GRANULE));
        if operation & 2 != 0 {
            kinds.extend(zero_two_granules(raw, address, indexing, temporary));
            return Some(kinds);
        }
        kinds.push(OpKind::StorePair {
            src1: VReg::Imm(0),
            src2: VReg::Imm(0),
            addr: Address::Direct(address),
            width: MemWidth::B8,
        });
    }
    kinds.extend(indexing.write_back());
    Some(kinds_or_nop(kinds))
}

/// `STZ2G` after the computation of its aligned `address`.
///
/// The granules can be in two pages. One lookup is for both of them, so that no
/// data changes if native code cannot store to the second one. The runtime then
/// executes the whole instruction, with its writeback.
fn zero_two_granules(
    raw: u32,
    address: VReg,
    indexing: Indexing,
    temporary: &mut impl FnMut() -> VReg,
) -> Vec<OpKind> {
    const ZERO: u8 = 31;
    const STP_Q31_Q31: u32 = 0xad00_7c1f; // stp q31, q31, [<general>]
    const BASE_FIELD: u32 = 5;
    let store = ArmStep::Instruction {
        word: STP_Q31_Q31 | u32::from(ARM_SEQUENCE_ADDRESS) << BASE_FIELD,
        general: 1 << BASE_FIELD,
    };
    let clear = ArmStep::Constant {
        vector: ZERO,
        value: 0,
    };
    let mut kinds = Vec::new();
    let mut steps = vec![clear, store];
    if indexing.writeback != 0 {
        let moved = temporary();
        kinds.push(add(moved, indexing.base, indexing.writeback));
        let (general, base) = (0, indexing.base);
        steps.push(ArmStep::Fetch {
            general,
            register: moved,
        });
        steps.push(ArmStep::Deliver {
            general,
            register: base,
        });
    }
    let sequence = ArmSequence {
        raw,
        checks: Vec::new(),
        requires_zero: None,
        steps,
        access: Some(ArmSequenceAccess {
            address: Address::Direct(address),
            bytes: 2 * GRANULE as u32,
            stores: true,
        }),
        elements: None,
        vector_sources: 0,
        vector_destinations: 0,
        vector_temporaries: 1 << ZERO,
        writes_flags: false,
    };
    kinds.push(OpKind::ArmRuntime(ArmRuntimeOp::Sequence(Box::new(
        sequence,
    ))));
    kinds
}

/// `kinds`, or an operation without effect if there are none.
fn kinds_or_nop(kinds: Vec<OpKind>) -> Vec<OpKind> {
    if kinds.is_empty() {
        vec![OpKind::Nop]
    } else {
        kinds
    }
}

/// `STGP`.
fn store_pair(raw: u32) -> Option<Vec<OpKind>> {
    let mode = raw >> 23 & 3;
    if raw & 0xfe40_0000 != 0x6800_0000 || mode == 0 {
        return None;
    }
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
    Some(kinds)
}

/// Whether `raw` loads or stores allocation tags.
pub(super) fn accesses_tags(raw: u32) -> bool {
    let store_pair = raw & 0xfe40_0000 == 0x6800_0000 && raw >> 23 & 3 != 0;
    raw & 0xff20_0000 == 0xd920_0000 || store_pair
}

/// Native code for `raw`, if it is an instruction that uses tags, for memory
/// without them. `ADDG` and `SUBG` have SMIR of the lifter.
pub(super) fn tag_operations(
    raw: u32,
    has_mte: bool,
    mut temporary: impl FnMut() -> VReg,
) -> Option<Vec<OpKind>> {
    data_processing(raw, has_mte, &mut temporary)
        .or_else(|| tag_access(raw, &mut temporary))
        .or_else(|| store_pair(raw))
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
        for (raw, name, stores) in [
            (0x9ac2_0020, "subp x0, x1, x2", 0),
            (0xbac2_0020, "subps x0, x1, x2", 0),
            (0x9ac2_1020, "irg x0, x1, x2", 0),
            (0x9ac2_1420, "gmi x0, x1, x2", 0),
            (0xd960_0020, "ldg x0, [x1]", 0),
            (0xd920_0820, "stg x0, [x1]", 0),
            (0xd960_0820, "stzg x0, [x1]", 1),
            // One access for both granules.
            (0xd9e0_0c20, "stz2g x0, [x1, #0]!", 1),
            (0xd9e0_1420, "stz2g x0, [x1], #16", 1),
            (0x6900_0820, "stgp x0, x2, [x1]", 1),
        ] {
            let kinds = operations(raw).unwrap_or_else(|| panic!("{name}"));
            let written = kinds.iter().filter(|kind| kind.writes_memory()).count();
            assert_eq!(written, stores, "{name}: {kinds:?}");
            let is_access = raw >> 25 & 5 == 4;
            assert_eq!(accesses_tags(raw), is_access, "{name}");
        }
        for (raw, name) in [
            (0x9ac2_0820, "udiv x0, x1, x2"),
            (0x9ac2_3020, "pacga x0, x1, x2"),
            (0x1ac2_0020, "subp with a 32-bit width"),
            (0xbac2_1020, "irg with flags"),
            (0xd900_0020, "stlur x0, [x1]"),
            (0xd920_0020, "stzgm x0, [x1]"),
            (0x6940_0820, "ldpsw x0, x2, [x1]"),
            (0x6800_0820, "stgp without an index"),
        ] {
            assert!(operations(raw).is_none(), "{name}");
        }
    }
}
