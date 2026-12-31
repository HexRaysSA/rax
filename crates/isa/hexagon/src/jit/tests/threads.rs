//! Hardware threads of one core. They change the same memory, translation
//! buffer, instruction cache and vector contexts.
use super::runs::{Engine, Machine};
use super::stores::jump;
use super::*;
use crate::HexagonCore;

const EVENTS_AT: u32 = 0x1800;
const SHARED: u32 = 0x2_0000;
/// Number of iterations of each thread.
const ITERATIONS_AT: u32 = SHARED + 64;
/// Address of `done` in [`THREADS`].
const DONE: u32 = CODE + 0x154;

/// Thread 0 maps RAM, the devices and one page at 4 MiB, starts the timer and
/// then its peers. Each thread adds one to a word with locked accesses, and
/// takes a lock in memory. Behind the lock it changes two plain words, a word
/// of the mapped page and a register of the vector context that it shares
/// with another thread. Every 16th owner of the lock maps the other one of
/// two pages and changes the immediate of the packet at `patch`.
///
/// ```text
/// { r0 = ##0x1800 }
/// { evb = r0 }
/// { r1:0 = combine(##0xc0000000,#0) ; r2 = #0 }
/// { r0 = ##0xf7000020 }
/// { tlbw(r1:0,r2) }                               // 4 MiB of RAM at 0
/// { r1 = ##0xc00fc900 ; r2 = #1 }
/// { r0 = ##0x641f9210 }
/// { tlbw(r1:0,r2) }                               // devices at 0xfc900000
/// { r1 = ##0xc0000400 ; r2 = #2 }
/// { r0 = ##0xf7000061 }
/// { tlbw(r1:0,r2) }                               // 0x30000 at 0x400000
/// { r0 = #0x57 }
/// { syscfg = r0 }
/// { isync }
/// { r4 = ##0xfc910200 ; r5 = #4 }
/// { memw(r4+#0) = r5 }                            // interrupt 2 of the L2VIC
/// { r4 = ##0xfc921028 ; r5 = #29 }
/// { memw(r4+#0) = r5 ; r5 = #1 }
/// { memw(r4+#4) = r5 }                            // timer after 29 ticks
/// { r0 = #0x3e }
/// { start(r0) }
/// main:
/// { r24 = htid }
/// { r0 = lsr(r24,#1) ; r1 = ##0xa0840000 }
/// { r1 |= asl(r0,#27) ; r22 = asl(r24,#8) }
/// { ssr = r1 }                                    // one context for two threads
/// { isync }
/// { r20 = ##0x20000 ; r0 = #1 }
/// { r21 = ##0x400000 ; r22 = add(r22,r20) }
/// { v1 = vsplat(r0) ; r25 = memw(r20+#64) }
/// loop:
/// { r2 = memw_locked(r20) }
/// { r2 = add(r2,#1) }
/// { memw_locked(r20,p0) = r2 }
/// { if (!p0) jump:nt loop ; r3 = add(r20,#8) }
/// lock:
/// { r2 = memw_locked(r3) }
/// { p0 = cmp.eq(r2,#0) ; r4 = add(r24,#1) }
/// { if (!p0) jump:nt lock }
/// { memw_locked(r3,p0) = r4 }
/// { if (!p0) jump:nt lock }
/// { r7:6 = memd(r20+#16) ; r8 = memw(r21+#0) }
/// { r6 = add(r6,#1) ; r7 = add(r7,r24) ; r8 = add(r8,#1) }
/// { memd(r20+#16) = r7:6 ; memw(r21+#0) = r8 }
/// { v0.w = vadd(v0.w,v1.w) ; p1 = bitsclr(r6,#15) }
/// { if (!p1) jump:t patch ; r0 = #2 }
/// { r11:10 = tlbr(r0) }
/// { r10 = togglebit(r10,#1) }
/// { tlbw(r11:10,r0) }
/// { isync }
/// { r12 = ##0x1138 }
/// { r13 = memw(r12+#0) }
/// { r13 = togglebit(r13,#5) }
/// { memw(r12+#0) = r13 }
/// { icinva(r12) }
/// { isync }
/// patch:
/// { r15 = add(r15,#3) }
/// { r16 = memw(r20+#0) ; memw(r20+#8) = #0 }
/// { r17 = add(r17,r16) ; memw(r22+#128) = r25 }
/// { r25 = add(r25,#-1) }
/// { p0 = cmp.eq(r25,#0) ; if (!p0.new) jump:t loop }
/// done:
/// { jump done }
/// ```
const THREADS: &[u32] = &[
    0x00004060, 0x7800c000, 0x6700c010, 0x0c004000, 0x7c004000, 0x7800c002, 0x0f704000, 0x7800c400,
    0x6c00c200, 0x0c007f24, 0x28012812, 0x06417e48, 0x7800c200, 0x6c00c200, 0x0c004010, 0x28012822,
    0x0f704001, 0x7800c420, 0x6c00c200, 0x7800cae0, 0x6700c012, 0x57c0c002, 0x0fc94408, 0x28042845,
    0xa184c500, 0x0fc94840, 0x2a8429d5, 0x68150045, 0xa184c501, 0x7800c7c0, 0x6460c020, 0x6e88c018,
    0x8c184120, 0x0a085000, 0x7800c001, 0x8e405bc1, 0x8c18c856, 0x6701c006, 0x57c0c002, 0x00004800,
    0x280c2810, 0x00044000, 0x280d38ce, 0x19a04021, 0x9194c219, 0x9214c002, 0xb002c022, 0xa0b4c200,
    0x5cff60fa, 0xb014c103, 0x9203c002, 0x75024000, 0xb018c024, 0x5cffe0fa, 0xa0a3c400, 0x5cffe0f6,
    0x91d44046, 0x9195c008, 0xb0064026, 0xf3075807, 0xb008c028, 0xa1d44602, 0xa195c800, 0x85864f01,
    0x1c41c000, 0x5c20511a, 0x7800c040, 0x6c40c00a, 0x8ccac14a, 0x6c0ac000, 0x57c0c002, 0x00004044,
    0x7800c70c, 0x918cc00d, 0x8ccdc54d, 0xa18ccd00, 0x56ccc000, 0x57c0c002, 0xb00fc06f, 0xc0c810c2,
    0xf3115011, 0xa196d920, 0xbff9fff9, 0x75194000, 0x5cfff8b4, 0x5800c000,
];

/// Event vectors for [`THREADS`]. The timer interrupt starts the timer again.
///
/// ```text
/// .org 0x0
/// { jump main }
/// .org 0x48
/// { jump tick }
/// tick:
/// { r26 = ##0xfc921028 ; r27 = #29 }
/// { memw(r26+#0) = r27 ; r19 = add(r19,#1) }
/// { r27 = #4 }
/// { ciad(r27) }
/// { rte }
/// ```
const EVENTS: &[u32] = &[
    0x59fffc3e, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x5800c002, 0x0fc94840, 0x7800451a, 0x7800c3bb, 0xb0134033, 0xa19adb00,
    0x7800c09b, 0x641bc060, 0x57e0c000,
];

/// Thread 0 maps RAM and starts its peers. Each thread changes a word behind
/// each of the two locks of the hardware, raises an interrupt, and masks the
/// line of itself or of the next thread.
///
/// ```text
/// { r0 = ##0x1800 }
/// { evb = r0 }
/// { r1:0 = combine(##0xc0000000,#0) ; r2 = #0 }
/// { r0 = ##0xf7000020 }
/// { tlbw(r1:0,r2) }                               // 4 MiB of RAM at 0
/// { r0 = #0x57 }
/// { syscfg = r0 }
/// { isync }
/// { r0 = #0x3e }
/// { start(r0) }
/// main:
/// { r24 = htid ; r20 = ##0x20000 }
/// { r28 = #0x100 ; r0 = ##0x00840000 }            // SSR.{CE,IE}
/// { r28 = asl(r28,r24) ; r21 = #0 }
/// { ssr = r0 }
/// { isync }
/// loop:
/// { k0lock }
/// { r2 = memw(r20+#0) }
/// { r2 = add(r2,#1) }
/// { memw(r20+#0) = r2 }
/// { k0unlock }
/// { swi(r28) }
/// { r15 = add(r15,#3) }
/// { tlblock }
/// { r3 = memw(r20+#8) }
/// { r3 = add(r3,r24) }
/// { memw(r20+#8) = r3 }
/// { tlbunlock }
/// { r4 = getimask(r24) ; r21 = add(r21,#1) }
/// { r5 = add(r24,#1) ; p0 = r24 }
/// { r6 = and(r21,#1) }
/// { r6 = asl(r28,r6) }
/// { setimask(p0,r6) }
/// { r7 = add(r7,r4) }
/// { imask = r23 }
/// { jump loop }
/// ```
const LOCKS: &[u32] = &[
    0x00004060, 0x7800c000, 0x6700c010, 0x0c004000, 0x7c004000, 0x7800c002, 0x0f704000, 0x7800c400,
    0x6c00c200, 0x7800cae0, 0x6700c012, 0x57c0c002, 0x7800c7c0, 0x6460c020, 0x6e884018, 0x00004800,
    0x7800c014, 0x7800601c, 0x00085000, 0x7800c000, 0xc65c589c, 0x7800c015, 0x6700c006, 0x57c0c002,
    0x6c20c060, 0x9194c002, 0xb002c022, 0xa194c200, 0x6c20c080, 0x641cc000, 0xb00fc06f, 0x6c20c020,
    0x9194c043, 0xf303d803, 0xa194c302, 0x6c20c040, 0x66184004, 0xb015c035, 0x85584000, 0xb018c025,
    0x7615c026, 0xc65cc686, 0x6486c000, 0xf307c407, 0x6717c00a, 0x59ffffd6,
];

/// Event vectors for [`LOCKS`]. The interrupts of all threads have one
/// handler.
///
/// ```text
/// .org 0x0
/// { jump main }
/// .org 0x60
/// { jump tick }  { jump tick }  { jump tick }  { jump tick }
/// tick:
/// { r26 = ssr ; r19 = add(r19,#1) }
/// { r26 = and(r26,#31) ; r27 = #1 }
/// { r27 = asl(r27,r26) }
/// { ciad(r27) }
/// { rte }
/// ```
const LINES: &[u32] = &[
    0x59fffc1c, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x5800c008, 0x5800c006, 0x5800c004, 0x5800c002, 0x6e86401a, 0xb013c033, 0x761a43fa, 0x7800c03b,
    0xc65bda9b, 0x641bc060, 0x57e0c000,
];

/// All threads of a core, with this program and its event vectors in their
/// memory.
fn start(
    core: &HexagonCore,
    engine: Engine,
    [code, events]: [&[u32]; 2],
    iterations: u32,
) -> Vec<Machine> {
    let ram = memory();
    load(&ram, CODE, code);
    load(&ram, EVENTS_AT, events);
    load(&ram, ITERATIONS_AT, &[iterations]);
    let thread = |id| {
        let mut cpu = core.vcpu(id, Arc::clone(&ram), Endianness::Little).unwrap();
        cpu.jit.enabled = engine != Engine::Interpreter;
        cpu.jit.verify = engine == Engine::Verified;
        cpu.jit.region_threshold = 2;
        let mut regs = HexagonRegisters::default();
        regs.set_pc(CODE);
        cpu.set_state(&CpuState::hexagon(regs)).unwrap();
        Machine {
            ram: Arc::clone(&ram),
            cpu,
            events: Vec::new(),
        }
    };
    (0..core.thread_count().into()).map(thread).collect()
}

fn share(threads: &[Machine]) -> u64 {
    let packets: u64 = (threads.iter())
        .map(|thread| thread.cpu.instruction_count())
        .sum();
    let native: u64 = (threads.iter())
        .map(|thread| thread.cpu.jit_stats().region_packets)
        .sum();
    native * 100 / packets
}

/// The threads of a core for each engine, after the host has run one thread at
/// a time, in the same order for all engines. The threads of the last core keep
/// their first slice.
fn take_turns(isa: HexagonIsa, count: u8, program: [&[u32]; 2]) -> [Vec<Machine>; 4] {
    const TURNS: usize = 400;
    const ENGINES: [Engine; 4] = [
        Engine::Interpreter,
        Engine::Regions,
        Engine::Verified,
        Engine::Regions,
    ];
    let mut cores = ENGINES.map(|engine| {
        let core = HexagonCore::new(isa, count).unwrap();
        start(&core, engine, program, u32::MAX)
    });
    let mut random = Random(0x2f6b_90c5_11d7_a3e9);
    for turn in 0..TURNS {
        let packets = 1 + random.below([20, 200, 2000][turn % 3]);
        // Peers have nothing to do before thread 0 starts them.
        let id = match turn {
            0 => 0,
            _ => random.below(count.into()) as usize,
        };
        for (index, threads) in cores.iter_mut().enumerate() {
            let completed = match index {
                3 => threads[id].go_on(packets),
                _ => threads[id].advance(packets),
            };
            assert!(completed, "{:?}", threads[id].events);
        }
        let [expected, others @ ..] = &cores;
        let names = ["regions", "verified regions", "regions in one slice"];
        for (threads, engine) in others.iter().zip(names) {
            let label = format!("{engine} on {isa:?}, turn {turn} of {packets}");
            assert_eq!(threads[id].events, expected[id].events, "{label}");
            assert_eq!(threads[id].state(), expected[id].state(), "{label}");
            assert!(
                threads[id].cpu.hardware() == expected[id].cpu.hardware(),
                "Monitor state of {label}"
            );
            assert!(
                threads[id].memory(0x4_0000) == expected[id].memory(0x4_0000),
                "memory of {label}"
            );
        }
    }
    let [_, regions, verified, in_one_slice] = &cores;
    for threads in [regions, in_one_slice] {
        assert!(share(threads) > 60, "{}", share(threads));
    }
    for thread in verified {
        let stats = thread.cpu.jit_stats();
        assert_ne!(stats.verified_packets, 0, "{stats:?}");
        assert_ne!(stats.verified_callouts, 0, "{stats:?}");
    }
    cores
}

#[test]
fn threads_that_take_turns_equal_the_interpreter() {
    for (isa, count) in [
        // The first revision with the timer.
        (HexagonIsa::V66, 2),
        (HexagonIsa::V68, 4),
        (HexagonIsa::V69, 6),
    ] {
        let [interpreter, ..] = take_turns(isa, count, [THREADS, EVENTS]);
        for thread in interpreter {
            let r = &thread.cpu.regs.r;
            assert!(r[17] != 0 && r[19] > 10, "{r:?}");
        }
    }
}

/// A thread often stops while it owns a lock or while another one waits. The
/// hardware gives a lock to the next thread that waits, so most turns have
/// one iteration.
#[test]
fn threads_with_the_locks_of_the_hardware_equal_the_interpreter() {
    for (isa, count) in [(HexagonIsa::V68, 2), (HexagonIsa::V69, 4)] {
        let [interpreter, ..] = take_turns(isa, count, [LOCKS, LINES]);
        for thread in interpreter {
            let r = &thread.cpu.regs.r;
            assert!(r[21] > 10 && r[19] > 10, "{r:?}");
        }
    }
}

/// Without the instruction cache, an `isync` is enough to fetch what a peer has
/// stored. Only the reader has code in its page, and both threads have many
/// turns in one run.
///
/// ```text
/// { memw(r1+#0) = r2 }                            // at `patch`
/// { r2 = xor(r2,r4) }
/// { r3 = add(r3,#1) }
/// { jump CODE }
/// .org 0x2000
/// { isync }
/// patch:
/// { r5 = add(r5,#1) }                             // or #2
/// { r6 = add(r6,#1) }
/// { jump 0x2000 }
/// ```
#[test]
fn a_store_changes_the_uncached_code_of_a_peer() {
    const READER: u32 = 0x2000;
    const ONE: u32 = 0xb005_c025;
    const TWO: u32 = 0xb005_c045;
    let writer = [0xa181_c200, 0xf162_c402, 0xb003_c023, jump(-3)];
    let reader = [0x57c0_c002, ONE, 0xb006_c026, jump(-3)];
    let mut cores = [Engine::Interpreter, Engine::Regions, Engine::Verified].map(|engine| {
        let core = HexagonCore::new(HexagonIsa::V68, 2).unwrap();
        let mut threads = start(&core, engine, [THREADS, EVENTS], 0);
        load(&threads[0].ram, CODE, &writer);
        load(&threads[0].ram, READER, &reader);
        let r = &mut threads[0].cpu.regs.r;
        (r[1], r[2], r[4]) = (READER + 4, TWO, ONE ^ TWO);
        assert!(threads[1].cpu.start_hardware_thread());
        threads[1].cpu.regs.set_pc(READER);
        for thread in &mut threads {
            thread.cpu.begin_regions();
        }
        threads
    });
    let mut random = Random(0x4cf5_ad43_2745_937f);
    for turn in 0..300 {
        let packets = 1 + random.below([12, 90][turn % 2]);
        let id = random.below(2) as usize;
        for threads in &mut cores {
            let mut left = packets;
            while left != 0 {
                let (steps, exit) = threads[id].cpu.step_regions(left).unwrap();
                assert!(exit.is_none(), "{exit:?}");
                left -= steps;
            }
        }
        let [expected, others @ ..] = &cores;
        for (threads, engine) in others.iter().zip(["regions", "verified regions"]) {
            let label = format!("thread {id} with {engine}, turn {turn} of {packets}");
            assert_eq!(threads[id].state(), expected[id].state(), "{label}");
        }
    }
    let r = &cores[0][1].cpu.regs.r;
    assert!(r[5] > r[6] + 100 && r[5] < 2 * r[6] - 100, "{r:?}");
    let [writer, reader] = [0, 1].map(|id| cores[1][id].cpu.jit_stats());
    assert_ne!(writer.marked_stores, 0, "{writer:?}");
    assert_ne!(reader.region_packets, 0, "{reader:?}");
}

/// Every thread has a host thread of its own.
#[test]
fn threads_that_run_at_the_same_time_keep_their_invariants() {
    const COUNT: u8 = 4;
    const ITERATIONS: u32 = 800;
    const TOTAL: u32 = COUNT as u32 * ITERATIONS;
    for engine in [Engine::Regions, Engine::Verified] {
        let core = HexagonCore::new(HexagonIsa::V68, COUNT).unwrap();
        let mut threads = start(&core, engine, [THREADS, EVENTS], ITERATIONS);
        std::thread::scope(|scope| {
            for thread in &mut threads {
                scope.spawn(move || {
                    while thread.cpu.regs.pc() != DONE {
                        let run = thread.cpu.run_retirement_budget(10_000).unwrap();
                        // A thread that has not started returns at once.
                        if run.retired == 0 {
                            std::thread::yield_now();
                        }
                        let packets = thread.cpu.instruction_count();
                        assert!(packets < 100_000_000, "a thread does not advance");
                    }
                });
            }
        });
        let word = |address: u32| -> u32 {
            let word: u32 = threads[0]
                .ram
                .read_obj(GuestAddress(address.into()))
                .unwrap();
            u32::from_le(word)
        };
        assert_eq!(word(SHARED), TOTAL, "locked additions");
        assert_eq!(word(SHARED + 16), TOTAL, "additions behind the lock");
        assert_eq!(word(SHARED + 20), 6 * ITERATIONS, "thread numbers");
        assert_eq!(word(0x3_0000) + word(0x3_1000), TOTAL, "mapped pages");
        let shared = core.hardware(0).unwrap();
        for context in 0..2 {
            let value = shared.vectors(context).v[0];
            assert_eq!(value, [2 * ITERATIONS; 32], "vector context {context}");
        }
        if engine == Engine::Regions {
            assert!(share(&threads) > 60, "{}", share(&threads));
        }
    }
}
