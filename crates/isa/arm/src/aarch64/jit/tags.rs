//! Instructions of the Memory Tagging Extension.
//!
//! In a memory without allocation tags, a tag that is loaded is zero, and a tag that
//! is stored only has the effects of its instruction on data and on the base
//! register. Both still need the permission to access their granules, and a store
//! needs the address of one. In a memory with tags, native code loads and stores them
//! where [`ArmMemory::jit_tag_page`] says. If it has no such place, the CPU executes
//! the instruction, and so it does [without its
//! decoder](AArch64Cpu::execute_tag_access) for the instructions that have no native
//! code. `IRG` picks the lowest tag that its mask permits, or tag zero on a CPU
//! without the extension.
//!
//! [`ArmMemory::jit_tag_page`]: rax_model_arm::common::memory::ArmMemory::jit_tag_page

use crate::aarch64::cpu::AArch64Cpu;
use crate::aarch64::execute::tags::{
    TAG_BLOCK_SIZE, is_tag_access, is_tag_checked, is_tagged_pair,
};
use rax_model_arm::common::cpu::{ArmError, CpuExit};
use rax_smir::ir::flags::FlagUpdate;
use rax_smir::ir::ops::{
    ARM_SEQUENCE_ADDRESS, ARM_SEQUENCE_TAGS, ARM_ZERO_BLOCK_BYTES, ArmRuntimeOp, ArmSequence,
    ArmSequenceAccess, ArmStep, OpKind,
};
use rax_smir::ir::types::{Address, ArchReg, ArmReg, OpWidth, ShiftOp, SrcOperand, VReg};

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

    /// Operations that compute the address, and the base register with its new
    /// value if it changes.
    fn operations(
        self,
        address: VReg,
        temporary: &mut impl FnMut() -> VReg,
    ) -> (Vec<OpKind>, Option<(VReg, VReg)>) {
        let mut kinds = vec![add(address, self.base, self.offset)];
        let delivers = (self.writeback != 0).then(|| {
            let moved = temporary();
            kinds.push(add(moved, self.base, self.writeback));
            (self.base, moved)
        });
        (kinds, delivers)
    }
}

/// What a store of tags does to the data of its granules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Data {
    /// Nothing, so the access only finds out whether it is permitted.
    Kept,
    Zero,
    /// It stores two registers in one granule.
    Pair([VReg; 2]),
}

/// What an access does to the tags of its granules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tags {
    /// The memory has none.
    Absent,
    /// It adds the tag of its granule to the value that it delivers, which has zeros
    /// there.
    Loaded,
    /// It stores one byte of a register for each granule.
    Stored(VReg),
    /// It delivers the tags of 16 granules.
    LoadedBlock,
    /// It stores the tags of 16 granules from a register.
    StoredBlock(VReg),
}

/// The value in the fields of `word` at the given bits is the number of a
/// general-purpose temporary.
fn instruction<const FIELDS: usize>(word: u32, fields: [u32; FIELDS]) -> ArmStep {
    let general = fields.into_iter().fold(0, |mask, field| mask | 1 << field);
    ArmStep::Instruction { word, general }
}

const RD: u32 = 0;
const RN: u32 = 5;
const RM: u32 = 16;

/// The temporary for values. In the following words, X1 is the temporary with the
/// host address of the first tag, and X2 that with the one of the data.
const VALUE: u8 = 0;

/// Store zeros to `granules` granules. The first one is at X2.
fn zero_steps(granules: u32) -> Vec<ArmStep> {
    const STR_Q31_X2: u32 = 0x3d80_005f; // str q31, [x2]
    const STP_Q31_Q31_X2: u32 = 0xad00_7c5f; // stp q31, q31, [x2]
    const ADD_X2_32: u32 = 0x9100_8042; // add x2, x2, #32
    let mut steps = vec![ArmStep::Constant {
        vector: 31,
        value: 0,
    }];
    if granules == 1 {
        steps.push(instruction(STR_Q31_X2, [RN]));
    }
    for pair in 0..granules / 2 {
        if pair != 0 {
            steps.push(instruction(ADD_X2_32, [RD, RN]));
        }
        steps.push(instruction(STP_Q31_Q31_X2, [RN]));
    }
    steps
}

/// An access to granules, which faults like one of data.
struct GranuleAccess {
    raw: u32,
    /// The address of the first granule.
    address: VReg,
    /// Whether `address` can lie in a granule. The access then faults.
    can_be_misaligned: bool,
    /// 1, 2 or 4.
    granules: u32,
    stores: bool,
    data: Data,
    tags: Tags,
    /// A register and its new value.
    delivers: Option<(VReg, VReg)>,
}

impl GranuleAccess {
    fn fetch(register: VReg) -> ArmStep {
        ArmStep::Fetch {
            general: VALUE,
            register,
        }
    }

    fn data_steps(&self) -> Vec<ArmStep> {
        const STR_X0_X2: u32 = 0xf900_0040; // str x0, [x2]
        const ADD_X2_8: u32 = 0x9100_2042; // add x2, x2, #8
        match self.data {
            Data::Kept => Vec::new(),
            Data::Zero => zero_steps(self.granules),
            Data::Pair([first, second]) => vec![
                Self::fetch(first),
                instruction(STR_X0_X2, [RD, RN]),
                instruction(ADD_X2_8, [RD, RN]),
                Self::fetch(second),
                instruction(STR_X0_X2, [RD, RN]),
            ],
        }
    }

    /// The steps that store tags. A byte in memory has a tag in its low half.
    fn stored_tag_steps(&self) -> Vec<ArmStep> {
        const STRB_W0_X1: u32 = 0x3900_0020; // strb w0, [x1]
        const STRH_W0_X1: u32 = 0x7900_0020; // strh w0, [x1]
        const STR_W0_X1: u32 = 0xb900_0020; // str w0, [x1]
        const FMOV_D31_X0: u32 = 0x9e67_001f; // fmov d31, x0
        const STR_Q31_X1: u32 = 0x3d80_003f; // str q31, [x1]
        match self.tags {
            Tags::Absent | Tags::Loaded | Tags::LoadedBlock => Vec::new(),
            Tags::Stored(tags) => {
                let store = match self.granules {
                    1 => STRB_W0_X1,
                    2 => STRH_W0_X1,
                    _ => STR_W0_X1,
                };
                vec![Self::fetch(tags), instruction(store, [RD, RN])]
            }
            // Each byte of the register has two tags.
            Tags::StoredBlock(tags) => vec![
                Self::fetch(tags),
                instruction(FMOV_D31_X0, [RN]),
                instruction(0x2f08_a7ff, []), // ushll v31.8h, v31.8b, #0
                instruction(0x4f14_57fe, []), // shl v30.8h, v31.8h, #4
                instruction(0x4ebe_1fff, []), // orr v31.16b, v31.16b, v30.16b
                instruction(0x6f07_961f, []), // bic v31.8h, #0xf0
                instruction(STR_Q31_X1, [RN]),
            ],
        }
    }

    /// The steps that put the new value of a register in [`VALUE`].
    fn value_steps(&self, value: VReg) -> Vec<ArmStep> {
        const LDRB_W1_X1: u32 = 0x3940_0021; // ldrb w1, [x1]
        const ORR_X0_X0_X1_LSL_56: u32 = 0xaa01_e000; // orr x0, x0, x1, lsl #56
        const LDR_Q31_X1: u32 = 0x3dc0_003f; // ldr q31, [x1]
        const FMOV_X0_D31: u32 = 0x9e66_03e0; // fmov x0, d31
        match self.tags {
            Tags::Loaded => vec![
                instruction(LDRB_W1_X1, [RD, RN]),
                Self::fetch(value),
                instruction(ORR_X0_X0_X1_LSL_56, [RD, RN, RM]),
            ],
            Tags::LoadedBlock => vec![
                instruction(LDR_Q31_X1, [RN]),
                instruction(0x6f1c_07fe, []), // ushr v30.8h, v31.8h, #4
                instruction(0x4ebe_1fff, []), // orr v31.16b, v31.16b, v30.16b
                instruction(0x0e21_2bff, []), // xtn v31.8b, v31.8h
                instruction(FMOV_X0_D31, [RD]),
            ],
            Tags::Absent | Tags::Stored(_) | Tags::StoredBlock(_) => vec![Self::fetch(value)],
        }
    }

    /// The granules can be in two pages. One lookup is for both of them, so that
    /// nothing changes if native code cannot access the second one. The runtime
    /// then executes the whole instruction, with its writeback. It also does so
    /// for a misaligned address.
    fn operation(self) -> OpKind {
        const AND_X0_X0_15: u32 = 0x9240_0c00; // and x0, x0, #15
        const V30_AND_V31: u32 = 0b11 << 30;
        const V31: u32 = 1 << 31;
        const { assert!(ARM_SEQUENCE_ADDRESS == 2 && ARM_SEQUENCE_TAGS == 1) };

        let mut steps = self.data_steps();
        steps.extend(self.stored_tag_steps());
        if let Some((destination, value)) = self.delivers {
            steps.extend(self.value_steps(value));
            steps.push(ArmStep::Deliver {
                general: VALUE,
                register: destination,
            });
        }
        let checks = if self.can_be_misaligned {
            vec![
                Self::fetch(self.address),
                instruction(AND_X0_X0_15, [RD, RN]),
            ]
        } else {
            Vec::new()
        };
        let vector_temporaries = match (self.tags, self.data) {
            (Tags::LoadedBlock | Tags::StoredBlock(_), _) => V30_AND_V31,
            (_, Data::Zero) => V31,
            _ => 0,
        };
        let sequence = ArmSequence {
            raw: self.raw,
            requires_zero: self.can_be_misaligned.then_some(VALUE),
            checks,
            steps,
            access: Some(ArmSequenceAccess {
                address: Address::Direct(self.address),
                bytes: self.granules * GRANULE as u32,
                stores: self.stores,
                tags: self.tags != Tags::Absent,
            }),
            elements: None,
            vector_sources: 0,
            vector_destinations: 0,
            vector_temporaries,
            writes_flags: false,
        };
        OpKind::ArmRuntime(ArmRuntimeOp::Sequence(Box::new(sequence)))
    }
}

/// Put the tag at bit `lsb` of `source` in as many bytes of the returned register as
/// there are `granules`. Each has zeros above it.
fn copied_tag(
    source: VReg,
    lsb: u8,
    granules: u32,
    kinds: &mut Vec<OpKind>,
    temporary: &mut impl FnMut() -> VReg,
) -> VReg {
    if matches!(source, VReg::Imm(_)) {
        // Only XZR has no register.
        return VReg::Imm(0);
    }
    let mut tags = temporary();
    kinds.push(OpKind::Bfx {
        dst: tags,
        src: source,
        lsb,
        width_bits: TAG_BITS,
        sign_extend: false,
        op_width: OpWidth::W64,
    });
    let mut copies = 1;
    while copies < granules {
        let more = temporary();
        kinds.push(OpKind::Or {
            dst: more,
            src1: tags,
            src2: SrcOperand::Shifted {
                reg: tags,
                shift: ShiftOp::Lsl,
                amount: 8 * copies as u8,
            },
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        });
        tags = more;
        copies *= 2;
    }
    tags
}

/// `LDG`, `LDGM` and `STGM`. In a memory with tags, also `STZGM`, whose block has the
/// size of [`ARM_ZERO_BLOCK_BYTES`].
fn tag_load_or_block(
    raw: u32,
    has_tags: bool,
    temporary: &mut impl FnMut() -> VReg,
) -> Option<Vec<OpKind>> {
    const LDG: u32 = 0b01;
    const STGM: u32 = 0b10;
    const LDGM: u32 = 0b11;
    const BLOCK: i64 = 4 << TAG_BLOCK_SIZE;
    let base = register_or_sp(raw >> 5 & 31);
    if has_tags && zeroed_tag_block(raw).is_some() {
        let source = register_or_zero(raw & 31);
        return Some(tag_block(raw, base, (source, 0), Data::Zero, temporary));
    }
    let destination = (raw & 31 != 31).then(|| register_or_sp(raw & 31));
    let operation = raw >> 22 & 3;
    let address = temporary();
    let (mut kinds, delivers) = if operation == LDG {
        let sum = temporary();
        let mut kinds = vec![
            add(sum, base, granule_offset(raw)),
            and(address, sum, -GRANULE),
        ];
        let delivers = destination.map(|register| {
            let untagged = temporary();
            kinds.push(and(untagged, register, WITHOUT_TAG));
            (register, untagged)
        });
        (kinds, delivers)
    } else {
        let field = raw >> 12 & 0x1ff;
        if !matches!(operation, STGM | LDGM) || field != 0 {
            return None;
        }
        // The granules of a block are in one page, so the first one stands for all.
        let delivers = destination
            .filter(|_| operation == LDGM)
            .map(|register| (register, VReg::Imm(0)));
        (vec![and(address, base, -BLOCK)], delivers)
    };
    let access = GranuleAccess {
        raw,
        address,
        can_be_misaligned: false,
        granules: 1,
        stores: operation == STGM,
        data: Data::Kept,
        tags: match operation {
            _ if !has_tags => Tags::Absent,
            LDG => Tags::Loaded,
            LDGM => Tags::LoadedBlock,
            _ => Tags::StoredBlock(register_or_zero(raw & 31)),
        },
        delivers,
    };
    kinds.push(access.operation());
    Some(kinds)
}

/// The offset in bytes of `LDG`, `STG`, `STZG`, `ST2G` and `STZ2G`.
fn granule_offset(raw: u32) -> i64 {
    i64::from((raw << 11) as i32 >> 23) * GRANULE
}

/// `STG`, `STZG`, `ST2G` and `STZ2G`.
fn tag_store(
    raw: u32,
    mode: u32,
    has_tags: bool,
    temporary: &mut impl FnMut() -> VReg,
) -> Vec<OpKind> {
    let operation = raw >> 22 & 3;
    let indexing = Indexing::new(raw >> 5 & 31, mode, granule_offset(raw));
    let address = temporary();
    let (mut kinds, delivers) = indexing.operations(address, temporary);
    let granules = 1 + (operation >> 1);
    let mut tags = Tags::Absent;
    if has_tags {
        let source = register_or_sp(raw & 31);
        let copies = copied_tag(source, TAG_SHIFT, granules, &mut kinds, temporary);
        tags = Tags::Stored(copies);
    }
    let access = GranuleAccess {
        raw,
        address,
        can_be_misaligned: true,
        granules,
        stores: true,
        tags,
        data: if operation & 1 != 0 {
            Data::Zero
        } else {
            Data::Kept
        },
        delivers,
    };
    kinds.push(access.operation());
    kinds
}

/// `STGP`.
fn store_pair(raw: u32, has_tags: bool, temporary: &mut impl FnMut() -> VReg) -> Vec<OpKind> {
    let mode = raw >> 23 & 3;
    let offset = i64::from((raw << 10) as i32 >> 25) * GRANULE;
    let indexing = Indexing::new(raw >> 5 & 31, mode, offset);
    let address = temporary();
    let (mut kinds, delivers) = indexing.operations(address, temporary);
    let mut tags = Tags::Absent;
    if has_tags {
        tags = Tags::Stored(copied_tag(address, TAG_SHIFT, 1, &mut kinds, temporary));
    }
    let access = GranuleAccess {
        raw,
        address,
        can_be_misaligned: true,
        granules: 1,
        stores: true,
        tags,
        data: Data::Pair([raw & 31, raw >> 10 & 31].map(register_or_zero)),
        delivers,
    };
    kinds.push(access.operation());
    kinds
}

/// Store the tag at the given bit of a register for each granule of the block of
/// [`ARM_ZERO_BLOCK_BYTES`] bytes with the address in `register`.
fn tag_block(
    raw: u32,
    register: VReg,
    (source, lsb): (VReg, u8),
    data: Data,
    temporary: &mut impl FnMut() -> VReg,
) -> Vec<OpKind> {
    const GRANULES: u32 = ARM_ZERO_BLOCK_BYTES / GRANULE as u32;
    let address = temporary();
    let mut kinds = vec![and(address, register, -i64::from(ARM_ZERO_BLOCK_BYTES))];
    let tags = copied_tag(source, lsb, GRANULES, &mut kinds, temporary);
    let access = GranuleAccess {
        raw,
        address,
        can_be_misaligned: false,
        granules: GRANULES,
        stores: true,
        data,
        tags: Tags::Stored(tags),
        delivers: None,
    };
    kinds.push(access.operation());
    kinds
}

/// `DC GVA` for the address in `register` in a memory without tags. It finds out
/// whether a store to its block is permitted, which is a part of one page.
pub(super) fn untagged_block_store(
    raw: u32,
    register: VReg,
    mut temporary: impl FnMut() -> VReg,
) -> Vec<OpKind> {
    let address = temporary();
    let access = GranuleAccess {
        raw,
        address,
        can_be_misaligned: false,
        granules: 1,
        stores: true,
        data: Data::Kept,
        tags: Tags::Absent,
        delivers: None,
    };
    vec![and(address, register, -GRANULE), access.operation()]
}

/// `DC GVA`, or `DC GZVA` if it `zeroes_data`, for the address in `register` in a
/// memory with tags. The block of the CPU has [`ARM_ZERO_BLOCK_BYTES`] bytes.
pub(super) fn tagged_block_store(
    raw: u32,
    register: VReg,
    zeroes_data: bool,
    mut temporary: impl FnMut() -> VReg,
) -> Vec<OpKind> {
    let data = if zeroes_data { Data::Zero } else { Data::Kept };
    let tag = (register, TAG_SHIFT);
    tag_block(raw, register, tag, data, &mut temporary)
}

/// Whether `raw` loads or stores allocation tags.
pub(super) fn accesses_tags(raw: u32) -> bool {
    is_tag_access(raw) || is_tagged_pair(raw)
}

/// Whether the accesses of `raw` compare the tag of their address with those of a
/// memory that has some. `DC ZVA` is the only system instruction that does it.
pub(super) fn compares_tags(raw: u32) -> bool {
    const SYSTEM: u32 = 0b11_0101_0100;
    const DC_ZVA: u32 = 0xd50b_7420;
    if raw >> 22 == SYSTEM {
        raw & !31 == DC_ZVA
    } else {
        is_tag_checked(raw)
    }
}

impl AArch64Cpu {
    /// Execute `raw`, for which [`accesses_tags`] is true, with the general-purpose
    /// registers alone.
    pub(super) fn execute_tag_access(&mut self, raw: u32) -> Result<CpuExit, ArmError> {
        if is_tag_access(raw) {
            self.exec_tag_access(raw)
        } else {
            self.exec_tagged_pair(raw)
        }
    }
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

/// Native code for `raw`, if it is an instruction that uses tags. `has_tags` tells
/// whether the memory has some. Without them, `STZGM` is left to the caller. `ADDG`
/// and `SUBG` have SMIR of the lifter.
pub(super) fn tag_operations(
    raw: u32,
    has_mte: bool,
    has_tags: bool,
    mut temporary: impl FnMut() -> VReg,
) -> Option<Vec<OpKind>> {
    if is_tagged_pair(raw) {
        return Some(store_pair(raw, has_tags, &mut temporary));
    }
    if !is_tag_access(raw) {
        return data_processing(raw, has_mte, &mut temporary);
    }
    match raw >> 10 & 3 {
        0 => tag_load_or_block(raw, has_tags, &mut temporary),
        mode => Some(tag_store(raw, mode, has_tags, &mut temporary)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rax_smir::ir::types::VirtualId;

    fn operations(raw: u32, has_tags: bool) -> Option<Vec<OpKind>> {
        let mut number = 0;
        tag_operations(raw, true, has_tags, || {
            number += 1;
            VReg::Virtual(VirtualId(number))
        })
    }

    #[test]
    fn only_tag_instructions_have_operations() {
        [false, true].map(check_operations);
    }

    fn check_operations(has_tags: bool) {
        // An instruction has one access for all its granules, even if that only has
        // to fault like one of data.
        for (raw, name, loads, stores) in [
            (0x9ac2_0020, "subp x0, x1, x2", 0, 0),
            (0xbac2_0020, "subps x0, x1, x2", 0, 0),
            (0x9ac2_1020, "irg x0, x1, x2", 0, 0),
            (0x9ac2_1420, "gmi x0, x1, x2", 0, 0),
            (0xd960_0020, "ldg x0, [x1]", 1, 0),
            (0xd920_0820, "stg x0, [x1]", 0, 1),
            (0xd960_0820, "stzg x0, [x1]", 0, 1),
            (0xd9a0_0820, "st2g x0, [x1]", 0, 1),
            (0xd9e0_0c20, "stz2g x0, [x1, #0]!", 0, 1),
            (0xd9e0_1420, "stz2g x0, [x1], #16", 0, 1),
            (0x6900_0820, "stgp x0, x2, [x1]", 0, 1),
            (0xd9e0_0020, "ldgm x0, [x1]", 1, 0),
            (0xd9a0_0020, "stgm x0, [x1]", 0, 1),
        ] {
            let kinds = operations(raw, has_tags).unwrap_or_else(|| panic!("{name}"));
            let count = |is_access: fn(&OpKind) -> bool| {
                kinds.iter().filter(|&kind| is_access(kind)).count()
            };
            assert_eq!(count(OpKind::reads_memory), loads, "{name}: {kinds:?}");
            assert_eq!(count(OpKind::writes_memory), stores, "{name}: {kinds:?}");
            assert_eq!(accesses_tags(raw), name.contains('['), "{name}");
            assert_eq!(is_tag_block(raw), name.contains("gm "), "{name}");
            for kind in kinds {
                let OpKind::ArmRuntime(ArmRuntimeOp::Sequence(sequence)) = kind else {
                    continue;
                };
                assert!(sequence.valid(), "{name}: {sequence:?}");
                let access = sequence.access.expect("an access");
                assert_eq!(access.tags, has_tags, "{name}");
            }
        }
        let register = |number| Some(register_or_sp(number));
        assert_eq!(zeroed_tag_block(0xd920_0020), register(1)); // stzgm x0, [x1]
        assert_eq!(zeroed_tag_block(0xd920_03e0), register(31)); // stzgm x0, [sp]
        assert_eq!(zeroed_tag_block(0xd920_0420), None); // stg x0, [x1], #0
        assert!(is_tag_block(0xd920_0020));
        // STZGM stores tags only if there are some.
        assert_eq!(operations(0xd920_0020, has_tags).is_some(), has_tags);
        for (raw, name) in [
            (0x9ac2_0820, "udiv x0, x1, x2"),
            (0x9ac2_3020, "pacga x0, x1, x2"),
            (0x1ac2_0020, "subp with a 32-bit width"),
            (0xbac2_1020, "irg with flags"),
            (0xd900_0020, "stlur x0, [x1]"),
            (0xd9e0_1020, "ldgm with an offset"),
            (0x6940_0820, "ldpsw x0, x2, [x1]"),
            (0x6800_0820, "stgp without an index"),
        ] {
            assert!(operations(raw, has_tags).is_none(), "{name}");
        }
    }
}
