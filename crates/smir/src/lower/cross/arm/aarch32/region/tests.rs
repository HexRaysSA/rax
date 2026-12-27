//! Tests of decoding and region layout. Execution is tested against the
//! interpreter in `rax-isa-arm`, which owns both.

use super::op::{
    AluKind, CalloutFlow, Dest, Exclusive, Insn, ItState, Op, Operand2, PcWrite, ShiftKind, Value,
    flags,
};
use super::{Block, Class, Region, RegionConfig, ServiceKind, compile, decode};
use rax_model_arm::aarch32::profile::Aarch32CoreProfile;
use rax_model_arm::decoder::{Condition, Decoder};

pub(super) fn config(profile: Aarch32CoreProfile) -> RegionConfig {
    RegionConfig {
        profile,
        strict_alignment: false,
        legacy_load_pc: false,
        unaligned_fixup: false,
        big_endian: false,
        user_or_system: true,
        privileged: false,
        hypervisor: false,
        banks_stack: false,
        saved_status: None,
        plain_status: true,
        shared: false,
        foreign_code_changes: false,
        jazelle: false,
        baseline_host: false,
        fp: super::FpConfig::default(),
    }
}

fn a32(word: u32, pc: u32) -> Insn {
    a32_under(&config(Aarch32CoreProfile::cortex_a32_v8a32()), word, pc)
}

fn a32_under(config: &RegionConfig, word: u32, pc: u32) -> Insn {
    let decoded = Decoder::new_arm()
        .decode(&word.to_le_bytes())
        .expect("the word decodes");
    decode::decode(&decoded, pc, ItState::default(), config)
}

#[test]
fn pc_operands_become_constants() {
    // add r0, pc, #4
    let insn = a32(0xe28f_0004, 0x8000);
    assert_eq!(
        insn.op,
        Op::Alu {
            kind: AluKind::Add,
            dest: Dest::Reg(0),
            rn: Value::Const(0x8008),
            operand2: Operand2::Const {
                value: 4,
                carry: None
            },
            flags: false,
        }
    );
    // movs pc, lr is an exception return, which the runtime executes.
    assert_eq!(a32(0xe1b0_f00e, 0x8000).op, Op::System(CalloutFlow::Ends));
    // mov pc, lr interworks from ARMv7.
    let insn = a32(0xe1a0_f00e, 0x8000);
    assert!(matches!(
        insn.op,
        Op::Alu {
            dest: Dest::Pc(PcWrite::Interwork),
            ..
        }
    ));
    assert!(insn.op.is_control());
}

/// An effect outside the CPU and its RAM has a time, so the interpreter has to
/// run the instruction in a step of its own.
#[test]
fn only_effects_with_a_time_need_the_interpreter() {
    use CalloutFlow::{Ends, Falls};
    let v5 = Aarch32CoreProfile::arm926ejs(false);
    let v7 = Aarch32CoreProfile::cortex_a32_v8a32();
    let privileged = |profile| RegionConfig {
        privileged: true,
        user_or_system: false,
        ..config(profile)
    };
    let cases = [
        (0xef00_0000, Op::System(Ends)),  // svc #0
        (0xe120_0070, Op::System(Ends)),  // bkpt #0
        (0xf8b0_0a00, Op::System(Ends)),  // rfeia r0!
        (0xf8ed_0513, Op::System(Falls)), // srsia sp!, #19
        (0xe8dd_8001, Op::System(Ends)),  // ldm sp, {r0, pc}^
        (0xe8d0_6000, Op::System(Falls)), // ldm r0, {sp, lr}^
        (0xe8c0_6000, Op::System(Falls)), // stm r0, {sp, lr}^
        (0xee03_0f10, Op::System(Falls)), // mcr p15, 0, r0, c3, c0, 0
        (0xee15_0f10, Op::System(Falls)), // mrc p15, 0, r0, c5, c0, 0
        (0xeef8_0a10, Op::System(Falls)), // vmrs r0, fpexc
        (0xeef2_0e10, Op::System(Falls)), // mrc p14, 7, r0, c2, c0, 0
        (0xec51_0f1e, Op::System(Falls)), // mrrc p15, 1, r0, r1, c14
        // UNPREDICTABLE operands: mul pc, r1, r2; add r0, r1, r2, lsl pc
        (0xe00f_0291, Op::System(Falls)),
        (0xe081_0f12, Op::System(Falls)),
        // Of loads and stores: ldr r0, [r1, pc]; ldrb pc, [r1]; ldm r0, {};
        // swp r0, pc, [r1]; strex pc, r0, [r1]
        (0xe791_000f, Op::System(Falls)),
        (0xe5d1_f000, Op::System(Falls)),
        (0xe890_0000, Op::System(Falls)),
        (0xe101_009f, Op::System(Falls)),
        (0xe181_ff90, Op::System(Falls)),
        (0xee07_0f90, Op::Callout(Ends)), // mcr p15, 0, r0, c7, c0, 4: wfi
    ];
    for profile in [v5, v7] {
        for (word, op) in &cases {
            let insn = a32_under(&privileged(profile), *word, 0x8000);
            assert_eq!(insn.op, *op, "{word:#010x}");
            // The condition is part of what is served.
            let conditional = word & 0x0fff_ffff;
            if word >> 28 == 0xe && conditional >> 20 != 0x012 {
                let insn = a32_under(&privileged(profile), conditional, 0x8000);
                assert_eq!(insn.op, *op, "{conditional:#010x}");
                assert_eq!(insn.condition, Some(Condition::EQ));
            }
        }
    }
    for word in [0xe320_f002, 0xe320_f003, 0xe160_0070] {
        // wfe; wfi; smc #0
        let insn = a32_under(&privileged(v7), word, 0x8000);
        assert_eq!(insn.op, Op::Callout(Ends), "{word:#010x}");
    }
    // The debug communications channel, which only the ARM926 has here:
    // mrc p14, 0, r0, c0, c0, 0; mcr p14, 0, r0, c1, c0, 0
    for word in [0xee10_0e10, 0xee01_0e10] {
        let of = |profile| a32_under(&privileged(profile), word, 0x8000).op;
        assert_eq!(of(v5), Op::Callout(Falls), "{word:#010x}");
        assert_eq!(of(v7), Op::System(Falls), "{word:#010x}");
    }
}

/// BXJ enters the Jazelle state only while JMCR.JE is one.
#[test]
fn bxj_is_a_branch_while_jazelle_is_disabled() {
    let bxj = 0xe12f_ff20;
    for jazelle in [false, true] {
        let config = RegionConfig {
            jazelle,
            ..config(Aarch32CoreProfile::arm926ejs(false))
        };
        let op = a32_under(&config, bxj, 0x8000).op;
        let is_branch = op
            == Op::BranchRegister {
                target: Value::Reg(0),
                link: None,
                write: PcWrite::Interwork,
            };
        assert_eq!(is_branch, !jazelle);
    }
}

/// New code of a device or another CPU runs after an ISB, or after the
/// invalidation of the instruction cache on cores that have none.
#[test]
fn foreign_code_changes_reach_the_runtime_at_synchronization() {
    let is_native = |profile, foreign_code_changes, word| {
        let config = RegionConfig {
            foreign_code_changes,
            ..config(profile)
        };
        !a32_under(&config, word, 0x8000).op.is_served()
    };
    let v7 = Aarch32CoreProfile::cortex_a32_v8a32();
    let v5 = Aarch32CoreProfile::arm926ejs(false);
    let isb = 0xf57f_f06f;
    let cp15_isb = 0xee07_0f95;
    let invalidate_all = 0xee07_0f15;
    let invalidate_line = 0xee07_0f35;
    let invalidate_both_caches = 0xee07_0f17;
    let clean_data_line = 0xee07_0f3a;
    for (profile, synchronizing, others) in [
        (v7, vec![isb, cp15_isb], vec![invalidate_all]),
        (
            v5,
            vec![invalidate_all, invalidate_line, invalidate_both_caches],
            vec![clean_data_line],
        ),
    ] {
        for word in synchronizing {
            assert!(is_native(profile, false, word), "{word:#x}");
            assert!(!is_native(profile, true, word), "{word:#x}");
        }
        for word in others {
            assert!(is_native(profile, true, word), "{word:#x}");
        }
    }
}

#[test]
fn a_shift_amount_of_zero_means_what_it_encodes() {
    let shift = |word| match a32(word, 0).op {
        Op::Alu { operand2, .. } => operand2,
        op => panic!("{op:?} is not a data-processing operation"),
    };
    // movs r0, r1, lsr #32
    let shifted = Operand2::Shift {
        rm: 1,
        kind: ShiftKind::Lsr,
        amount: 32,
    };
    assert_eq!(shift(0xe1b0_0021), shifted);
    // movs r0, r1, rrx
    assert_eq!(shift(0xe1b0_0061), Operand2::Rrx { rm: 1 });
    // movs r0, r1
    assert_eq!(shift(0xe1b0_0001), Operand2::Reg(1));
}

#[test]
fn it_state_advances_through_a_block() {
    // ITTE EQ: firstcond 0000, mask 0110.
    let mut state = ItState::begin(0xbf06);
    let mut conditions = Vec::new();
    while state.is_active() {
        conditions.push(state.condition());
        state = state.advance();
    }
    assert_eq!(conditions, [Condition::EQ, Condition::EQ, Condition::NE]);
    assert_eq!(state, ItState::default());
}

#[test]
fn flag_masks_follow_the_shifter_carry() {
    // movs r0, #1 leaves C; movs r0, #0x80000000 sets it.
    assert_eq!(a32(0xe3b0_0001, 0).op.flags_written(), flags::N | flags::Z);
    assert_eq!(
        a32(0xe3b0_0102, 0).op.flags_written(),
        flags::N | flags::Z | flags::C
    );
    // adcs r0, r0, r1 reads C and writes all.
    let adcs = a32(0xe0b0_0001, 0).op;
    assert_eq!(adcs.flags_read(), flags::C);
    assert_eq!(adcs.flags_written(), flags::ALL);
}

#[test]
fn synchronization_registers_follow_the_instruction_set() {
    let t32 = |first: u16, second: u16| {
        let word = u32::from(second) << 16 | u32::from(first);
        let decoded = Decoder::new_thumb()
            .decode(&word.to_le_bytes())
            .expect("the word decodes");
        let config = config(Aarch32CoreProfile::cortex_a32_v8a32());
        decode::decode(&decoded, 0, ItState::default(), &config).op
    };
    let access = |rt, rt2, size, rn, offset, ordered| Exclusive {
        rt,
        rt2,
        size,
        rn,
        offset,
        ordered,
    };
    // ldrex r1, [r2]; ldaexd r4, r5, [r6]
    assert_eq!(
        a32(0xe192_1f9f, 0).op,
        Op::LoadExclusive(access(1, None, 4, 2, 0, false))
    );
    assert_eq!(
        a32(0xe1b6_4e9f, 0).op,
        Op::LoadExclusive(access(4, Some(5), 8, 6, 0, true))
    );
    // strexd r0, r4, r5, [r6]; stlexb r0, r1, [r2]
    assert_eq!(
        a32(0xe1a6_0f94, 0).op,
        Op::StoreExclusive {
            rd: 0,
            access: access(4, Some(5), 8, 6, 0, false)
        }
    );
    assert_eq!(
        a32(0xe1c2_0e91, 0).op,
        Op::StoreExclusive {
            rd: 0,
            access: access(1, None, 1, 2, 0, true)
        }
    );
    // An odd first register is undefined.
    assert!(matches!(a32(0xe1b6_5f9f, 0).op, Op::System(_)));

    // ldrex r1, [r2, #1020]; strex r0, r1, [r2, #4]
    assert_eq!(
        t32(0xe852, 0x1fff),
        Op::LoadExclusive(access(1, None, 4, 2, 1020, false))
    );
    assert_eq!(
        t32(0xe842, 0x1001),
        Op::StoreExclusive {
            rd: 0,
            access: access(1, None, 4, 2, 4, false)
        }
    );
    // ldrexd r1, r7, [r2]; strexh r3, r1, [r2]
    assert_eq!(
        t32(0xe8d2, 0x177f),
        Op::LoadExclusive(access(1, Some(7), 8, 2, 0, false))
    );
    assert_eq!(
        t32(0xe8c2, 0x1f53),
        Op::StoreExclusive {
            rd: 3,
            access: access(1, None, 2, 2, 0, false)
        }
    );
    // lda r1, [r2]; stlb r1, [r2]; swpb r0, r1, [r2]; clrex
    assert_eq!(
        t32(0xe8d2, 0x1faf),
        Op::LoadAcquire {
            rt: 1,
            rn: 2,
            size: 4
        }
    );
    assert_eq!(
        t32(0xe8c2, 0x1f8f),
        Op::StoreRelease {
            rt: 1,
            rn: 2,
            size: 1
        }
    );
    assert_eq!(
        a32(0xe142_0091, 0).op,
        Op::Swap {
            rt: 0,
            rm: 1,
            rn: 2,
            size: 1
        }
    );
    assert_eq!(a32(0xf57f_f01f, 0).op, Op::ClearExclusive);
    assert_eq!(t32(0xf3bf, 0x8f2f), Op::ClearExclusive);
}

pub(super) fn a32_block(config: &RegionConfig, pc: u32, words: &[u32]) -> Block {
    let insns = (pc..)
        .step_by(4)
        .zip(words)
        .map(|(pc, &word)| a32_under(config, word, pc))
        .collect();
    Block {
        pc,
        thumb: false,
        insns,
    }
}

/// The store of a pair in a later block has a second copy that belongs to the
/// load, and the block of the load needs the budget of all copied blocks.
#[test]
fn an_exclusive_pair_can_span_blocks() {
    let mut config = config(Aarch32CoreProfile::cortex_a32_v8a32());
    let block = |pc, words: &[u32]| a32_block(&config, pc, words);
    let region = Region {
        blocks: vec![
            // ldrex r0, [r8]; teq r0, r1; bne 0x8018
            block(0x8000, &[0xe198_0f9f, 0xe130_0001, 0x1a00_0002]),
            // strex r2, r3, [r8]; teq r2, #0; bne 0x8000
            block(0x800c, &[0xe188_2f93, 0xe332_0000, 0x1aff_fff9]),
            // ldrex r0, [r8]; strex r2, r3, [r8]; strex r2, r3, [r8]; b .
            block(
                0x8018,
                &[0xe198_0f9f, 0xe188_2f93, 0xe188_2f93, 0xeaff_fffe],
            ),
        ],
    };
    let alone = compile(&region, &config, 0);
    assert_eq!(alone.classes, [Class::Native; 10]);
    assert_eq!(alone.budgets, [3, 3, 4]);

    config.shared = true;
    let shared = compile(&region, &config, 0);
    assert_eq!(shared.budgets, [6, 3, 4]);
    let helpers: Vec<_> = (0..10)
        .filter(|&index| shared.classes[index] != Class::Native)
        .map(|index| (index, shared.classes[index]))
        .collect();
    // The original store of the first pair and the store without a load.
    assert_eq!(helpers, [(3, Class::Helper), (8, Class::Helper)]);
    let sites: Vec<_> = shared
        .sites
        .iter()
        .map(|site| (site.pc, site.unretired, site.kind))
        .collect();
    let load = ServiceKind::PairedLoad { size: 4 };
    let access = Exclusive {
        rt: 3,
        rt2: None,
        size: 4,
        rn: 8,
        offset: 0,
        ordered: false,
    };
    let store = ServiceKind::PairedStore { rd: 2, access };
    assert_eq!(
        sites,
        [
            (0x8000, 3, load),
            (0x800c, 3, store),
            (0x800c, 3, ServiceKind::UnpairedStore),
            (0x8018, 4, load),
            (0x801c, 3, store),
            (0x8020, 2, ServiceKind::UnpairedStore),
        ]
    );
}

/// A write of FPCR takes longer than the rest of a short vector loop.
#[cfg(target_arch = "aarch64")]
#[test]
fn a_vector_loop_does_not_switch_the_control_bits_in_each_round() {
    let mut config = config(Aarch32CoreProfile::for_isa(
        rax_core::guest::Aarch32Isa::V7A,
    ));
    config.fp = super::FpConfig {
        enabled: true,
        double_bank: true,
        simd: true,
        scalar: true,
        ..Default::default()
    };
    let block = |pc, words: &[u32]| a32_block(&config, pc, words);
    let region = Region {
        blocks: vec![
            // mov r1, #5
            block(0x8000, &[0xe3a0_1005]),
            // vadd.f32 q4, q4, q5; subs r1, r1, #1; bne 0x8004
            block(0x8004, &[0xf208_8d4a, 0xe251_1001, 0x1aff_fffc]),
            // vadd.f32 s0, s2, s4; b 0x9000
            block(0x8010, &[0xee31_0a02, 0xea00_03fa]),
        ],
    };
    let compiled = compile(&region, &config, 0);
    assert_eq!(compiled.classes, [Class::Native; 6]);
    let writes: Vec<_> = compiled
        .code
        .chunks_exact(4)
        .enumerate()
        .filter(|(_, bytes)| {
            let word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            word & !0x1f == 0xd51b_4400
        })
        .map(|(index, _)| index * 4)
        .collect();
    // One between the end of the loop and the scalar block, and one for each
    // of the other blocks, which start under the vector control bits, on the
    // way in from outside.
    let [after_loop, first_entry, loop_entry] = writes[..] else {
        panic!("FPCR is written at {writes:?}");
    };
    let [first, vector_loop, scalar] = compiled.blocks[..] else {
        panic!("{} blocks", compiled.blocks.len());
    };
    assert!(after_loop < scalar && scalar < first);
    assert!(first < first_entry && first_entry < vector_loop && vector_loop < loop_entry);
}

#[test]
fn every_instruction_has_a_class_and_a_service_site_if_it_needs_one() {
    let words = [
        0xe591_0000, // ldr r0, [r1]
        0xe080_0002, // add r0, r0, r2
        0xe581_0000, // str r0, [r1]
        0xef00_0000, // svc #0
        0xeaff_fffa, // b 0x8000
    ];
    let config = config(Aarch32CoreProfile::cortex_a32_v8a32());
    let region = Region {
        blocks: vec![a32_block(&config, 0x8000, &words)],
    };
    let compiled = compile(&region, &config, 0x500);
    assert_eq!(
        compiled.classes,
        [
            Class::Native,
            Class::Native,
            Class::Native,
            Class::Helper,
            Class::Native
        ]
    );
    let kinds: Vec<_> = compiled
        .sites
        .iter()
        .map(|site| (site.pc, site.unretired, site.kind))
        .collect();
    // The accesses share a translation. Their sites are in the copy of the
    // code that runs when it is missing.
    assert_eq!(
        kinds,
        [
            (0x800c, 2, ServiceKind::System),
            (
                0x8000,
                5,
                ServiceKind::Access {
                    size: 4,
                    write: false
                }
            ),
            (
                0x8008,
                3,
                ServiceKind::Access {
                    size: 4,
                    write: true
                }
            ),
        ]
    );
    assert_eq!(compiled.blocks.len(), 1);
}
