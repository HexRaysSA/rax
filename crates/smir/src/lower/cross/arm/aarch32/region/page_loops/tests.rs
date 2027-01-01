//! Tests of the search for loops. Execution is tested against the interpreter in
//! `rax-isa-arm`.

use super::super::emit::successors;
use super::super::tests::{a32_block, config};
use super::super::{Block, Region, RegionConfig};
use super::*;
use rax_model_arm::aarch32::profile::Aarch32CoreProfile;

const START: u32 = 0x8000;

/// The blocks of `words`, which start at the first word, at each of the `cuts` and
/// after them.
fn region(cuts: &[usize], words: &[u32]) -> Region {
    let config = RegionConfig {
        fp: crate::lower::cross::arm::aarch32::region::FpConfig {
            enabled: true,
            simd: true,
            scalar: true,
            ..Default::default()
        },
        ..config(Aarch32CoreProfile::cortex_a32_v8a32())
    };
    let ends = cuts.iter().copied().chain([words.len()]);
    let mut first = 0;
    let mut blocks: Vec<Block> = Vec::new();
    for end in ends {
        let pc = START + 4 * first as u32;
        blocks.push(a32_block(&config, pc, &words[first..end]));
        first = end;
    }
    Region { blocks }
}

/// `costs` are the last sum and the step.
fn loops_with(region: &Region, (last_sum, step): (u32, u32)) -> Vec<PageLoop> {
    let successors: Vec<_> = (0..region.blocks.len())
        .map(|index| successors(region, index))
        .collect();
    let is_plain = |op: &Op| !matches!(op, Op::Callout(_) | Op::System(_));
    let costs = AddressCosts { last_sum, step };
    find(region, &successors, is_plain, costs)
}

fn loops(region: &Region) -> Vec<PageLoop> {
    loops_with(region, (0, 1))
}

fn only_loop(region: &Region) -> PageLoop {
    let mut loops = loops(region);
    assert_eq!(loops.len(), 1);
    loops.remove(0)
}

/// The instructions of the shortest and the longest iteration and of the first
/// block.
fn lengths(found: &PageLoop) -> (u32, u32, u32) {
    (found.shortest, found.longest, found.head_length)
}

/// Whether the start of an iteration charges all of it, what it charges, and the
/// iterations that the fast copy has.
fn rounds(found: &PageLoop) -> (bool, u32, u32) {
    (found.is_even(), found.charge(), found.rounds)
}

/// The registers of a stream with their factors.
fn terms(stream: &Stream) -> Vec<(u8, u32)> {
    stream.terms().collect()
}

const COUNT_DOWN: u32 = 0xe25c_c001; // subs r12, r12, #1

#[test]
fn accesses_with_one_base_are_a_stream() {
    let region = region(
        &[],
        &[
            0xe598_1008, // loop: ldr r1, [r8, #8]
            0xe1c8_20d0, // ldrd r2, r3, [r8]
            0xe488_1010, // str r1, [r8], #16
            0xe458_4001, // ldrb r4, [r8], #-1
            0xe288_8001, // add r8, r8, #1
            COUNT_DOWN,
            0x1aff_fff8, // bne loop
        ],
    );
    let found = only_loop(&region);
    assert_eq!(found.blocks, [0]);
    assert_eq!(lengths(&found), (7, 7, 7));
    let [stream] = &found.streams[..] else {
        panic!("{found:?}");
    };
    assert_eq!(terms(stream), [(8, 1)]);
    // From the pair to the byte after the step.
    assert_eq!((stream.low, stream.span), (0, 17));
    assert_eq!(stream.step, Step::Up { log2: 4 });
    assert!(stream.is_store);
    assert_eq!(stream.slot, A32_WINDOWS - 1);
    // Three accesses need sums, and the host address one for its step.
    assert_eq!(stream.host_step, Some(16));
    let slot = stream.slot;
    let at = |offset| Some(Pin::Address(WindowUse { slot, offset }));
    let pins: Vec<_> = (0..7).map(|at| found.pin((0, at))).collect();
    assert_eq!(pins, [at(8), at(0), at(0), at(16), None, None, None]);
    assert_eq!(found.free_slots(), A32_WINDOWS - 1);
}

#[test]
fn the_slot_has_the_address_if_that_saves_sums() {
    // `words` followed by a step of R8, and the end of the loop.
    let host_steps = |words: &[u32], costs| -> Vec<_> {
        let words = [words, &[0xe288_8008, COUNT_DOWN]].concat();
        let back = 0x1aff_fffe_u32.wrapping_sub(words.len() as u32);
        let region = region(&[], &[&words[..], &[back]].concat());
        let streams = loops_with(&region, costs).remove(0).streams;
        streams.iter().map(|stream| stream.host_step).collect()
    };
    let at_base = 0xe598_1000; // ldr r1, [r8]
    let behind = 0xe598_2004; // ldr r2, [r8, #4]
    assert_eq!(host_steps(&[at_base], (0, 1)), [None]);
    assert_eq!(host_steps(&[behind], (0, 1)), [None]);
    assert_eq!(host_steps(&[behind, behind], (0, 1)), [Some(8)]);
    assert_eq!(host_steps(&[behind, behind], (0, 2)), [None]);
    // A host without an addressing mode for the sum needs one more.
    assert_eq!(host_steps(&[at_base], (1, 1)), [None]);
    assert_eq!(host_steps(&[at_base, at_base], (1, 1)), [Some(8)]);
    // ldr r2, [r9, #4]: R9 does not move.
    assert_eq!(host_steps(&[0xe599_2004], (0, 8)), [Some(0)]);
    // ldrb r3, [r9]; ldrb r2, [r9, r3]; ldr r2, [r9, #4]: a table has no constant
    // distance.
    let table = [0xe5d9_3000, 0xe7d9_2003, 0xe599_2004];
    assert_eq!(host_steps(&table, (0, 1)), [None]);
    // addne r8, r8, #4: the step is 8 or 12 bytes.
    let uneven = [behind, behind, 0x1288_8004];
    assert_eq!(host_steps(&uneven, (0, 1)), [None]);
    // ldr r1, [r8, r4]!; str r1, [r8, #4]; sub r8, r8, r4: only the first one
    // needs its guest address.
    let by_register = [0xe7b8_1004, 0xe588_1004, 0xe048_8004];
    assert_eq!(host_steps(&by_register, (0, 1)), [None]);
}

#[test]
fn an_index_with_a_scale_moves_an_address() {
    let region = region(
        &[],
        &[
            0xe798_1106, // loop: ldr r1, [r8, r6, lsl #2]
            0xe739_1106, // ldr r1, [r9, -r6, lsl #2]!
            0xe246_6003, // sub r6, r6, #3
            COUNT_DOWN,
            0x1aff_fffa, // bne loop
        ],
    );
    let found = only_loop(&region);
    // The base of the second access changes by a changing number.
    let [stream] = &found.streams[..] else {
        panic!("{found:?}");
    };
    assert_eq!(terms(stream), [(6, 4), (8, 1)]);
    assert_eq!(stream.step, Step::Down { log2: 4 });
    assert_eq!((stream.low, stream.span), (0, 4));
}

#[test]
fn a_table_has_the_range_of_its_offset() {
    let region = region(
        &[],
        &[
            0xe4d8_1001, // loop: ldrb r1, [r8], #1
            0xe79a_2101, // ldr r2, [r10, r1, lsl #2]
            0xe203_301f, // and r3, r3, #31
            0xe7d9_3003, // ldrb r3, [r9, r3]
            COUNT_DOWN,
            0x1aff_fff9, // bne loop
        ],
    );
    let found = only_loop(&region);
    let tables: Vec<_> = found
        .streams
        .iter()
        .filter(|stream| stream.step == Step::None)
        .map(|stream| (terms(stream), stream.span, stream.can_be_split()))
        .collect();
    let word_table = (vec![(10, 1)], 1024, true);
    let byte_table = (vec![(9, 1)], 32, false);
    assert_eq!(tables, [word_table, byte_table]);
    let refusals: Vec<_> = found.refusals().collect();
    assert_eq!(refusals, [Refusal::Now, Refusal::Unused, Refusal::Always]);
}

/// The guard looks at the first and the last page of a table, so that no page can
/// be between them. A stream that moves has to stay in its page for a while.
#[test]
fn a_stream_has_a_largest_size() {
    let span = |mask: u32, load: u32, step: u32| -> Option<u32> {
        let words = [
            mask, // loop: the offset in r1
            load,
            step,
            COUNT_DOWN,
            0x1aff_fffa, // bne loop
        ];
        let loops = loops(&region(&[], &words));
        Some(loops.first()?.streams[0].span)
    };
    let twelve_bits = 0xe7eb_1051; // ubfx r1, r1, #0, #12
    let eleven_bits = 0xe7ea_1051; // ubfx r1, r1, #0, #11
    let nine_bits = 0xe7e8_1051; // ubfx r1, r1, #0, #9
    let byte = 0xe7d8_1001; // ldrb r1, [r8, r1]
    let halfword = 0xe198_10b1; // ldrh r1, [r8, r1]
    let stays = 0xe320_f000; // nop
    let ascends = 0xe288_8004; // add r8, r8, #4
    let descends = 0xe248_8004; // sub r8, r8, #4
    assert_eq!(span(twelve_bits, byte, stays), Some(4096));
    assert_eq!(span(twelve_bits, halfword, stays), None);
    assert_eq!(span(eleven_bits, halfword, stays), Some(2049));
    for moves in [ascends, descends] {
        assert_eq!(span(nine_bits, byte, moves), Some(512));
        assert_eq!(span(eleven_bits, byte, moves), None);
        assert_eq!(span(twelve_bits, halfword, moves), None);
    }
}

#[test]
fn a_loop_can_branch_and_end_early() {
    let region = region(
        &[2, 5],
        &[
            0xe498_1004, // loop: ldr r1, [r8], #4
            0x4a00_0002, // bmi other
            0xe489_1004, // str r1, [r9], #4
            0xe58a_1000, // str r1, [r10]
            0x0a00_0010, // beq out
            COUNT_DOWN,  // other:
            0x1aff_fff8, // bne loop
        ],
    );
    let found = only_loop(&region);
    assert_eq!(found.blocks, [0, 1, 2]);
    assert_eq!(lengths(&found), (4, 7, 2));
    // R9 moves by zero or four bytes, and the store to it does not always run.
    assert_eq!(found.streams.len(), 1);
    assert_eq!(terms(&found.streams[0]), [(8, 1)]);
    assert_eq!(found.pin((1, 0)), None);
    // The iterations have different lengths, so each block counts for itself.
    assert_eq!(rounds(&found), (false, 2, 1));
    assert_eq!(found.taken_behind(0, 0), 0);
}

#[test]
fn the_fast_copy_has_several_short_iterations() {
    let region = region(
        &[2, 3],
        &[
            0xe4d8_1001, // loop: ldrb r1, [r8], #1
            0xe351_0000, // cmp r1, #0
            0x0a00_0010, // beq out, in a block of its own
            COUNT_DOWN,
            0x1aff_fffa, // bne loop
        ],
    );
    let found = only_loop(&region);
    assert_eq!(found.blocks, [0, 1, 2]);
    assert_eq!(rounds(&found), (true, 5, 4));
    let behind = |round| [0, 1, 2].map(|block| found.taken_behind(block, round));
    assert_eq!(behind(0), [18, 17, 15]);
    assert_eq!(behind(3), [3, 2, 0]);

    // The code of a long iteration is there once.
    let rounds_with = |nops: usize| {
        let mut words = vec![0xe320_f000; nops];
        words.extend([0xe498_1004, COUNT_DOWN]); // ldr r1, [r8], #4
        let back = 0x1aff_fffe_u32.wrapping_sub(words.len() as u32);
        let region = self::region(&[], &[&words[..], &[back]].concat());
        rounds(&only_loop(&region))
    };
    assert_eq!(rounds_with(0), (true, 3, 4));
    assert_eq!(rounds_with(13), (true, 16, 3));
    assert_eq!(rounds_with(21), (true, 24, 2));
    assert_eq!(rounds_with(22), (true, 25, 1));
}

#[test]
fn loops_without_a_gain_have_one_copy() {
    // Only registers.
    assert!(loops(&region(&[], &[COUNT_DOWN, 0x1aff_fffd])).is_empty());
    // A list of nodes: ldr r8, [r8]; cmp r8, #0; bne loop
    let list = [0xe598_8000, 0xe358_0000, 0x1aff_fffc];
    assert!(loops(&region(&[], &list)).is_empty());
    // The runtime changes a system register: ldr; mcr p15, 0, r0, c13, c0, 1
    let system = [0xe498_1004, 0xee0d_0f30, COUNT_DOWN, 0x1aff_fffb];
    assert!(loops(&region(&[], &system)).is_empty());
}

#[test]
fn only_the_innermost_loop_has_two_copies() {
    let region = region(
        &[1, 4],
        &[
            0xe489_1004, // outer: str r1, [r9], #4
            0xe498_1004, // inner: ldr r1, [r8], #4
            COUNT_DOWN,
            0x1aff_fffc, // bne inner
            0xe25b_b001, // subs r11, r11, #1
            0x1aff_fff9, // bne outer
        ],
    );
    assert_eq!(only_loop(&region).blocks, [1]);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn no_round_of_the_fast_copy_stores_the_flags_of_its_branch() {
    use super::super::budget::BudgetPlan;
    use super::super::emit::HostEmitter;
    use super::super::flag_facts::FlagFacts;
    use super::super::host::Emitter;
    use super::super::layout::{Layout, Role};
    use super::super::op::flags;

    // loop: ldr r2, [r0], #4; cmp r0, r1; bne loop
    let region = region(&[], &[0xe490_2004, 0xe150_0001, 0x1aff_fffc]);
    let found = only_loop(&region);
    let rounds = found.rounds;
    assert_eq!(rounds, 4);
    let mut layout = Layout::new(&region, vec![found]);
    let emitter = Emitter::new(&config(Aarch32CoreProfile::cortex_a32_v8a32()));
    let plan = FlagFacts {
        region: &region,
        successors: &[successors(&region, 0)],
        budget: &BudgetPlan::new(&region, &layout, &[]),
        pairs: &[],
        emitter: &emitter,
    }
    .plan(&mut layout);
    for round in 0..rounds {
        let piece = layout.piece(0, Role::Fast(0, round));
        assert_eq!(plan.sources(piece, 3).missing(), flags::ALL, "{round}");
    }
}

#[test]
fn an_access_that_can_become_misaligned_keeps_its_check() {
    // ldm r8, {r0, r1} needs a word address, and r8 moves by two bytes.
    let moves = |step: u32| [0xe898_0003, 0xe288_8000 | step, COUNT_DOWN, 0x1aff_fffb];
    assert!(loops(&region(&[], &moves(2))).is_empty());
    let found = only_loop(&region(&[], &moves(4)));
    assert_eq!(found.streams[0].align_mask, 3);
    let refusals: Vec<_> = found.refusals().collect();
    assert_eq!(refusals, [Refusal::Now, Refusal::Always]);
}
