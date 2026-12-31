//! Reads of registers that change with every packet, or by themselves. The
//! programs mix all values that they read into a few registers, so one wrong
//! value changes the final state.
use super::programs::SAVED_TICK;
use super::runs::{Machine, Mode, Program, compare_with, share};
use super::*;
use crate::hvm::mmu::AddressSpace;
use rax_smir::lower::cross::hexagon::region::MAX_RUN;

/// Reads of UPCYCLE and PKTCOUNT at different places of a loop with a branch,
/// and in a function.
///
/// ```text
/// { r7 = usr }  { r7 = setbit(r7,#10) }           // USR.PCUME
/// { usr = r7 }
/// { r2 = ##0x20000 }
/// outer:
/// { loop0(inner,#21) ; r20 = add(r20,#1) }
/// inner:
/// { r5:4 = c15:14 ; r3 = add(r3,#1) }
/// { r17:16 = xor(r17:16,r5:4) }
/// { r7:6 = c19:18 ; memw(r2+#0) = r4 }
/// { r17:16 = add(r17:16,r7:6) ; p0 = tstbit(r3,#2) }
/// { if (p0) jump:nt skip }
/// { r8 = c14 }
/// { r17 = xor(r17,r8) ; r9 = c18 }
/// { r18 = add(r18,r9) }
/// skip:
/// { r19 = xor(r19,r16) ; r8 = c15 }
/// { r19 = add(r19,r8) ; r9 = c19 }
/// { r18 = xor(r18,r9) ; nop }:endloop0
/// { call leaf }
/// { jump outer }
/// leaf:
/// { r5:4 = c15:14 }
/// { r17:16 = xor(r17:16,r5:4) ; jumpr r31 }
/// ```
pub(super) const COUNTED: &[u32] = &[
    0x6a08c007, 0x8cc7ca07, 0x6227c008, 0x00004800, 0x7800c002, 0x690040b1, 0xb014c034, 0x680e4004,
    0xb003c023, 0xd3f0c490, 0x68124006, 0xa182c400, 0xd31046f0, 0x8503c200, 0x5c00c00a, 0x6a0ec008,
    0x6a124009, 0xf171c811, 0xf312c912, 0x6a0f4008, 0xf173d013, 0x6a134009, 0xf313c813, 0xf1728912,
    0x7f00c000, 0x5a00c004, 0x59ffffd6, 0x680ec004, 0xd3f04490, 0x529fc000,
];

/// Word of [`COUNTED`] that sets USR.PCUME.
const COUNT_PACKETS: usize = 1;

/// Reads of the time of a virtual machine, with a periodic timer interrupt.
///
/// ```text
/// { r0 = ##0x1800 }  { trap1(#2) }                // vmsetvec
/// { r0 = #3 ; r1 = #3 ; r2 = #0 }  { trap1(#5) }  // vmintop(locen, 3)
/// { r4 = ##0xab000000 ; r5 = #2 }
/// { r6 = #3 }
/// { memw(r4+#0) = r5 }
/// { memw(r4+#8) = r6 }
/// { r0 = #1 }  { trap1(#3) }                      // vmsetie
/// loop:
/// { r12 = add(r12,#1) }
/// { trap1(#14) }                                  // vmgettime
/// { r17:16 = xor(r17:16,r1:0) }
/// { r5:4 = c15:14 }
/// { r17:16 = add(r17:16,r5:4) ; r14 = r0 }
/// { p0 = tstbit(r0,#4) ; if (p0.new) jump:nt odd }
/// { trap1(#14) }
/// { r18 = add(r18,r0) ; r15 = r0 }
/// { r15 = sub(r15,r14) }
/// odd:
/// { r19 = xor(r19,r1) ; jump loop }
/// ```
pub(super) const TIMED: &[u32] = &[
    0x00004060, 0x7800c000, 0x5480c008, 0x78004061, 0x28302802, 0x5480c014, 0x0ab04000, 0x28042825,
    0x7800c066, 0xa184c500, 0xa184c602, 0x7800c020, 0x5480c00c, 0xb00cc02c, 0x5480c118, 0xd3f0c090,
    0x680ec004, 0xd31044f0, 0x7060c00e, 0x85004400, 0x5c00c80c, 0x5480c118, 0xf3124012, 0x7060c00f,
    0xf32ecf0f, 0xf1734113, 0x59ffffe8,
];

/// A Monitor that polls a masked timer interrupt and starts the timer again.
/// It reads PCYCLE under both of its names.
///
/// ```text
/// { r1:0 = combine(##0xc0000000,#0) ; r2 = #0 }
/// { r0 = ##0xf7000020 }
/// { tlbw(r1:0,r2) }                               // 4 MiB of RAM at 0
/// { r1 = ##0xc00fc900 ; r2 = #1 }
/// { r0 = ##0x641f9210 }
/// { tlbw(r1:0,r2) }                               // devices at 0xfc900000
/// { r0 = #0x57 }
/// { syscfg = r0 }
/// { isync }
/// { r23 = ##0xfc910200 ; r5 = #4 }
/// { memw(r23+#0) = r5 }                           // interrupt 2 of the L2VIC
/// { r26 = ##0xfc921028 ; r27 = #29 }
/// { memw(r26+#0) = r27 ; r5 = #1 }
/// { memw(r26+#4) = r5 ; r27 = #4 }                // timer after 29 ticks
/// { r6 = ssr }
/// { r6 = setbit(r6,#23) }                         // SSR.CE
/// { ssr = r6 }
/// loop:
/// { r12 = add(r12,#1) }
/// { r8 = s20 }                                    // IPENDAD
/// { r19 = xor(r19,r8) ; r21 = add(r21,r8) }
/// { r7:6 = s31:30 }
/// { r17:16 = xor(r17:16,r7:6) ; r9 = pcyclelo }
/// { r18 = add(r18,r9) ; r5:4 = c15:14 }
/// { r17:16 = add(r17:16,r5:4) ; r9 = pcyclehi }
/// { r18 = xor(r18,r9) ; p0 = cmp.eq(r8,#0) ; if (p0.new) jump:t loop }
/// { r22 = add(r22,#1) ; r5 = #29 }
/// { memw(r26+#0) = r5 }
/// { cswi(r27) }                                   // no longer pending
/// { memw(r23+#512) = r27 }                        // or active in the L2VIC
/// { jump loop }
/// ```
pub(super) const POLLED: &[u32] = &[
    0x0c004000, 0x7c004000, 0x7800c002, 0x0f704000, 0x7800c400, 0x6c00c200, 0x0c007f24, 0x28012812,
    0x06417e48, 0x7800c200, 0x6c00c200, 0x7800cae0, 0x6700c012, 0x57c0c002, 0x0fc94408, 0x280f2845,
    0xa197c500, 0x0fc94840, 0x7800451a, 0x7800c3bb, 0x78004025, 0xa19adb00, 0x7800409b, 0xa19ac501,
    0x6e86c006, 0x8cc6d706, 0x6706c006, 0xb00cc02c, 0x6e94c008, 0xf1734813, 0xf315c815, 0x6f1ec006,
    0x6e9e4009, 0xd3f0c690, 0x680e4004, 0xf312c912, 0x6e9f4009, 0xd310c4f0, 0xf1724912, 0x75084000,
    0x5cdff8ea, 0x29d531ee, 0xa19ac500, 0x641bc020, 0xa197db80, 0x59ffffdc,
];

/// Word of [`POLLED`] that sets SSR.CE.
const SHOW_CYCLES: usize = 25;

/// Let the counters cross 32 bits soon.
fn seed(machine: &mut Machine) {
    let c = &mut machine.cpu.regs.c;
    (c[14], c[15]) = (0xffff_e003, 0x1234);
    (c[18], c[19]) = (0xffff_f805, 0x5678);
    if let Some(vm) = &mut machine.cpu.hvm {
        // vmsettime
        let mut r = [0; 32];
        (r[0], r[1]) = (0xffff_f111, 0x9a);
        assert!(vm.service(0, 15, &mut r, |_, _| false).is_ok());
    }
    if let Some(hw) = machine.cpu.hardware.as_deref_mut() {
        hw.write(30, 0xffff_e003);
        hw.write(31, 0x1234);
    }
}

#[test]
fn counters_of_a_program_are_read_in_regions() {
    let mut still = COUNTED.to_vec();
    still[COUNT_PACKETS] = 0x7f00_c000; // { nop }
    for (isa, code, counts) in [
        (HexagonIsa::V62, COUNTED, true),
        (HexagonIsa::V68, COUNTED, true),
        (HexagonIsa::V68, &still, false),
    ] {
        for packets in [64, 3] {
            let program = Program::new(isa, code);
            let (interpreter, regions) = compare_with(&program, 40, |slice, machine| {
                machine.cpu.jit.region_options.packets = packets;
                if slice == 0 {
                    seed(machine);
                }
            });
            assert_eq!(interpreter.events, [""; 0]);
            let registers = interpreter.registers();
            assert_eq!(registers.c[19], 0x5678 + u32::from(counts), "{isa:?}");
            let stats = regions.cpu.jit_stats();
            assert!(share(&regions) > 98, "{isa:?}, {stats:?}");
        }
    }
}

/// Reads of UTIMER, alone and beside other instructions.
///
/// ```text
/// loop:
/// { r5:4 = c31:30 ; r12 = add(r12,#1) }
/// { r8 = c30 ; r17:16 = xor(r17:16,r5:4) }
/// { r18 = add(r18,r8) }
/// { r9 = c31 }
/// { r18 = xor(r18,r9) ; jump loop }
/// ```
pub(super) const TICKS: &[u32] = &[
    0x681e4004, 0xb00cc02c, 0x6a1e4008, 0xd3f0c490, 0xf312c812, 0x6a1fc009, 0xf1724912, 0x59fffff4,
];

/// The timer advances by a fraction of a tick per packet. The packets that
/// read it stay in the middle of a run.
#[test]
fn ticks_of_the_timer_are_read_in_regions() {
    for mode in [
        Mode::User,
        Mode::Virtual(&[], AddressSpace::Bootstrap),
        Mode::Monitor(&[]),
    ] {
        for (packets, visible) in [(64, true), (2, true), (64, false)] {
            let program = Program {
                mode,
                ..Program::new(HexagonIsa::V68, TICKS)
            };
            let (interpreter, regions) = compare_with(&program, 40, |slice, machine| {
                machine.cpu.jit.region_options.packets = packets;
                if slice == 0 {
                    let c = &mut machine.cpu.regs.c;
                    (c[14], c[15]) = (0xffff_e003, 0x1234);
                    (c[30], c[31]) = (0xffff_fff0, 7);
                    let grant = visible.then_some(true);
                    let grant = grant.or(Some(false));
                    machine.cpu.set_user_clock_access(None, grant).unwrap();
                }
            });
            assert_eq!(interpreter.events, [""; 0]);
            let r = interpreter.registers().r;
            // The guest mode of a virtual processor does not need the grant.
            let hidden = !visible && !matches!(mode, Mode::Virtual(..));
            assert_eq!(r[18] == 0, hidden, "{mode:?}, {r:?}");
            let stats = regions.cpu.jit_stats();
            assert!(share(&regions) > 98, "{stats:?}");
            // Three of five packets read it.
            assert!(
                stats.region_entries < stats.region_packets / 50,
                "{stats:?}"
            );
        }
    }
}

/// The guest of a Monitor board selects the frequency of the timer, which has
/// 56 bits. The host can set the others, and the next packet clears them.
#[test]
fn every_frequency_of_the_timer_gives_its_ticks() {
    const FREQUENCY: u64 = rax_devices_hexagon::subsystem::BASE;
    let program = Program {
        mode: Mode::Monitor(&[]),
        ..Program::new(HexagonIsa::V68, TICKS)
    };
    let frequencies = [
        19_200_000,
        1,
        199_999_999,
        200_000_000,
        200_000_001,
        u32::MAX,
    ];
    let (interpreter, regions) = compare_with(&program, 72, |slice, machine| {
        if slice % 6 == 0 {
            let hw = machine.cpu.hardware.as_deref_mut().expect("Monitor");
            hw.write_device(FREQUENCY, frequencies[slice / 6 % frequencies.len()]);
            let high = [0x00ff_ffff, 0x0100_0003][slice / 6 % 2];
            let c = &mut machine.cpu.regs.c;
            (c[30], c[31]) = (0xffff_ff00, high);
            hw.seed_clocks(c);
        }
    });
    assert_eq!(interpreter.events, [""; 0]);
    let stats = regions.cpu.jit_stats();
    assert!(share(&regions) > 98, "{stats:?}");
    assert!(
        stats.region_entries < stats.region_packets / 50,
        "{stats:?}"
    );
}

/// Regions know the fraction of a tick exactly for a limited number of
/// packets. The slices are longer, and UPCYCLE wraps in one of them.
#[test]
fn long_runs_read_the_exact_ticks_of_the_timer() {
    for mode in [
        Mode::User,
        Mode::Virtual(&[], AddressSpace::Bootstrap),
        Mode::Monitor(&[]),
    ] {
        let program = Program {
            mode,
            longest: 80_000,
            ..Program::new(HexagonIsa::V69, TICKS)
        };
        let (interpreter, regions) = compare_with(&program, 4, |slice, machine| {
            if slice == 0 {
                let c = &mut machine.cpu.regs.c;
                (c[14], c[15]) = (0xffff_0003, u32::MAX);
            }
        });
        assert_eq!(interpreter.events, [""; 0]);
        // The clock of a Monitor stands still until SYSCFG starts it.
        if !matches!(mode, Mode::Monitor(_)) {
            assert_eq!(interpreter.registers().c[15], 0, "{mode:?}");
        }
        // The first two slices have at most 309, so one of the others needs
        // several runs.
        assert!(interpreter.cpu.instruction_count() > 2 * u64::from(MAX_RUN) + 309);
        let stats = regions.cpu.jit_stats();
        assert!(share(&regions) > 98, "{mode:?}: {stats:?}");
    }
}

/// A user program without the grants reads zero, and the counters go on.
#[test]
fn hidden_counters_read_as_zero_in_regions() {
    let program = Program::new(HexagonIsa::V68, COUNTED);
    let (interpreter, regions) = compare_with(&program, 24, |slice, machine| {
        if slice == 0 {
            seed(machine);
            let cpu = &mut machine.cpu;
            cpu.set_user_packet_count_access(Some(false)).unwrap();
            cpu.set_user_clock_access(Some(false), None).unwrap();
        }
    });
    let registers = interpreter.registers();
    assert_eq!(registers.r[16..20], [0; 4]);
    assert_ne!(registers.c[14], 0);
    assert!(share(&regions) > 98, "{:?}", regions.cpu.jit_stats());
}

/// Writes of all counters, of which only PKTCOUNT can change.
///
/// ```text
/// loop:
/// { r7 = add(r7,#1) }
/// { c18 = r7 }
/// { r9 = c18 }
/// { r18 = add(r18,r9) }
/// { c19 = r9 }
/// { r11:10 = c19:18 }
/// { r17:16 = add(r17:16,r11:10) }
/// { c19:18 = r5:4 }
/// { c14 = r7 }
/// { c15:14 = r5:4 }
/// { c31 = r9 }
/// { c31:30 = r5:4 }
/// { r8 = c14 }
/// { r19 = xor(r19,r8) ; jump loop }
/// ```
const WRITTEN: &[u32] = &[
    0xb007c027, 0x6227c012, 0x6a12c009, 0xf312c912, 0x6229c013, 0x6812c00a, 0xd310caf0, 0x6324c012,
    0x6227c00e, 0x6324c00e, 0x6229c01f, 0x6324c01e, 0x6a0ec008, 0xf1734813, 0x59ffffe6,
];

/// The same writes beside other instructions, and with a memory access that
/// can need the vCPU.
///
/// ```text
/// loop:
/// { c18 = r7 ; r7 = add(r7,#1) }
/// { r9 = c18 }
/// { c19 = r9 ; r18 = add(r18,r9) }
/// { r11:10 = c19:18 ; p0 = tstbit(r7,#2) }
/// { c19:18 = r5:4 ; r17:16 = add(r17:16,r11:10) ; memw(r2+#0) = r10 }
/// { c14 = r7 ; if (!p0) jump:nt skip }
/// { c18 = r7 ; r5 = memw(r2+#0) }
/// skip:
/// { c15:14 = r5:4 ; r12 = add(r12,#3) }
/// { c31 = r9 ; r5:4 = add(r5:4,r17:16) }
/// { c31:30 = r5:4 ; r13 = xor(r13,r5) }
/// { r8 = c19 ; r10 = and(r10,#255) }
/// { c19 = r8 ; r19 = xor(r19,r8) ; jump loop }
/// ```
const WRITTEN_BESIDE: &[u32] = &[
    0x62274012, 0xb007c027, 0x6a12c009, 0x62294013, 0xf312c912, 0x6812400a, 0x8507c200, 0x63244012,
    0xd3104af0, 0xa182ca00, 0x6227400e, 0x5c20c008, 0x62274012, 0x9182c005, 0x6324400e, 0xb00cc06c,
    0x6229401f, 0xd304d0e4, 0x6324401e, 0xf16dc50d, 0x6a134008, 0x760adfea, 0x62284013, 0xf1734813,
    0x59ffffd4,
];

/// The programs of earlier revisions cannot name PKTCOUNT.
#[test]
fn writes_of_counters_stay_in_regions() {
    let modes = [
        Mode::User,
        Mode::Virtual(&[], AddressSpace::Bootstrap),
        Mode::Monitor(&[]),
    ];
    for (isa, packets) in [
        (HexagonIsa::V62, 64),
        (HexagonIsa::V66, 3),
        (HexagonIsa::V69, 64),
        (HexagonIsa::V69, 1),
    ] {
        for (mode, code) in modes
            .into_iter()
            .flat_map(|mode| [(mode, WRITTEN), (mode, WRITTEN_BESIDE)])
        {
            let program = Program {
                mode,
                ..Program::new(isa, code)
            };
            let (interpreter, regions) = compare_with(&program, 40, |slice, machine| {
                machine.cpu.jit.region_options.packets = packets;
                if slice == 0 {
                    seed(machine);
                }
                // The packets with an access to the page of the code run alone.
                machine.cpu.regs.r[2] = [DATA, CODE + 0x800][slice / 4 % 2];
                if slice % 8 == 0 {
                    // USR.{PCUME,PCGME,PCMME}, and the permission of a user.
                    machine.cpu.regs.c[8] = [0, 7 << 10][slice / 8 % 2];
                    let grant = Some(slice / 16 % 2 == 0);
                    machine.cpu.set_user_packet_count_access(grant).unwrap();
                }
            });
            let stats = regions.cpu.jit_stats();
            let label = format!("{isa:?} in {mode:?} by {packets}: {stats:?}");
            assert_eq!(interpreter.events, [""; 0], "{label}");
            assert!(share(&regions) > 98, "{label}");
            if packets == 1 {
                assert_eq!(stats.region_callouts, 0, "{label}");
            }
            let alone = code == WRITTEN_BESIDE;
            assert_eq!(stats.served_accesses > 100, alone, "{label}");
        }
    }
}

/// A run ends at an access, also at the one beside a write.
///
/// ```text
/// loop:
/// { c19:18 = r7:6 ; r0 = add(r0,#1) }
/// { r9:8 = c19:18 ; r1 = memw(r2++#4) }
/// { c18 = r8 ; jump loop ; memw(r3++#4) = r9 }
/// ```
#[test]
fn a_fault_beside_a_write_of_the_packet_count_leaves_it() {
    let code = [
        0x6326_4012,
        0xb000_c020,
        0x6812_4008,
        0x9b82_c021,
        0x6228_4012,
        0x59ff_7ff8,
        0xab83_c908,
    ];
    // Bytes in front of the end of the memory.
    for (load, store) in [(240, 0x1000), (0x1000, 240), (200, 200)] {
        for counts in [0, 7 << 10] {
            let program = Program::new(HexagonIsa::V68, &code);
            let (interpreter, regions) = compare_with(&program, 12, |slice, machine| {
                if slice != 0 {
                    return;
                }
                let regs = &mut machine.cpu.regs;
                regs.c[8] = counts;
                (regs.r[6], regs.r[7]) = (u32::MAX, 5);
                (regs.r[2], regs.r[3]) = (RAM as u32 - load, RAM as u32 - store);
            });
            assert_eq!(interpreter.events.len(), 1);
            let registers = interpreter.registers();
            let next = u64::from(registers.c[18]) | u64::from(registers.c[19]) << 32;
            let first: u64 = 0x5_ffff_ffff;
            // The packet with the load retires in front of a fault of the store.
            let expected = first + u64::from(load > store && counts != 0);
            assert_eq!(next, expected, "{load} {store} {counts}");
            let stats = regions.cpu.jit_stats();
            assert!(stats.region_packets > 100, "{stats:?}");
        }
    }
}

#[test]
fn the_time_of_a_virtual_machine_is_read_in_regions() {
    for packets in [64, 2] {
        let program = Program {
            mode: Mode::Virtual(SAVED_TICK, AddressSpace::Bootstrap),
            ..Program::new(HexagonIsa::V68, TIMED)
        };
        let (interpreter, regions) = compare_with(&program, 160, |slice, machine| {
            machine.cpu.jit.region_options.packets = packets;
            if slice == 0 {
                seed(machine);
            }
        });
        assert_eq!(interpreter.events, [""; 0]);
        let r = interpreter.registers().r;
        assert!(r[20] > 10, "{} timer interrupts", r[20]);
        // Five packets between the two calls.
        assert_eq!(r[15], 30, "{r:?}");
        assert!(share(&regions) > 95, "{:?}", regions.cpu.jit_stats());
    }
}

#[test]
fn a_monitor_polls_interrupts_and_cycles_in_regions() {
    let mut hidden = POLLED.to_vec();
    hidden[SHOW_CYCLES] = 0x7f00_c000; // { nop }
    for code in [POLLED, &hidden] {
        for packets in [64, 2] {
            let program = Program {
                mode: Mode::Monitor(&[]),
                ..Program::new(HexagonIsa::V68, code)
            };
            let (interpreter, regions) = compare_with(&program, 80, |slice, machine| {
                machine.cpu.jit.region_options.packets = packets;
                if slice == 0 {
                    seed(machine);
                }
            });
            assert_eq!(interpreter.events, [""; 0]);
            let r = interpreter.registers().r;
            assert!(r[22] > 10, "{} timer interrupts in {r:?}", r[22]);
            assert_eq!(r[21], 4 * r[22]);
            assert!(share(&regions) > 95, "{:?}", regions.cpu.jit_stats());
        }
    }
}
