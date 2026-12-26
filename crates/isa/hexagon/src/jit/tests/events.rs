//! Work that happens between the packets of a program: transfers of the DMA
//! engine and traps at floating-point exceptions.
use super::runs::{Machine, Mode, Program, compare, compare_with, share};
use super::*;
use crate::hvm::mmu::AddressSpace;

const LEAF: u32 = 0x3_5000;
const LEAF_SOURCE: u32 = 0x2_1000;

/// A loop that reads what a chain of two descriptors writes, changes what
/// they still have to read, and calls a function that they replace. The first
/// one copies 48 KiB, and the second one 64 rows of 65 bytes.
///
/// ```text
/// { r1 = ##0x11000 ; r2 = ##0x11020 }
/// { r4 = ##0x11020 ; r5 = ##0x2000c000 }
/// { r6 = ##0x20000 ; r7 = ##0x34000 }
/// { r8 = #0 ; r9 = ##0x51000000 }
/// { r10 = ##0x21001 ; r11 = ##0x40000 }
/// { r12 = #0 ; r13 = ##0x00400041 }
/// { r14 = ##0x00800060 ; r15 = #0 }
/// { r23 = ##0x28000 ; r25 = ##0x21000 }
/// { r26 = ##0x35000 ; r27 = ##0x3bf00 }
/// outer:
/// { r3 = memw(r25+#0) }
/// { r3 = togglebit(r3,#5) }
/// { memw(r25+#0) = r3 }
/// { memw(r1+#0) = r4 ; memw(r1+#4) = r5 }
/// { memw(r1+#8) = r6 ; memw(r1+#12) = r7 }
/// { memw(r2+#0) = r8 ; memw(r2+#4) = r9 }
/// { memw(r2+#8) = r10 ; memw(r2+#12) = r11 }
/// { memw(r2+#16) = r12 ; memw(r2+#20) = r13 }
/// { memw(r2+#24) = r14 ; memw(r2+#28) = r15 }
/// { dmstart(r1) }
/// work:
/// { r16 = memw(r2+#4) ; r20 = add(r20,#1) }
/// { r17 = memw(r27+#0) ; memw(r23+#0) = r20 }
/// { callr r26 }
/// { r19 = add(r19,r17) ; r18 = memw(r7+#0) }
/// { r19 = xor(r19,r18) }
/// { p0 = cmp.gt(r16,#-1) ; if (p0.new) jump:t work }
/// { r0 = dmwait }
/// { r21 = add(r21,#1) ; r22 = add(r22,r0) }
/// { jump outer }
/// ```
pub(super) const TRANSFER: &[u32] = &[
    0x00004440, 0x78004001, 0x00004440, 0x7800c402, 0x00004440, 0x78004404, 0x02004300, 0x7800c005,
    0x00004800, 0x78004006, 0x00004d00, 0x7800c007, 0x78004008, 0x05104000, 0x7800c009, 0x00004840,
    0x7800402a, 0x00005000, 0x7800c00b, 0x7800400c, 0x00044001, 0x7800c02d, 0x00084001, 0x7800440e,
    0x7800c00f, 0x00004a00, 0x78004017, 0x00004840, 0x7800c019, 0x00004d40, 0x7800401a, 0x00004efc,
    0x7800c01b, 0x9199c003, 0x8cc3c543, 0xa199c300, 0xa0140115, 0xa2160317, 0xa1824800, 0xa182c901,
    0xa1824a02, 0xa182cb03, 0xa1824c04, 0xa182cd05, 0xa1824e06, 0xa182cf07, 0xa601c020, 0x51cc0128,
    0x919b4011, 0xa197d400, 0x50bac000, 0x589b007a, 0xf173d213, 0x11b8e1f4, 0xa800c020, 0x31dd380e,
    0x59ffffd2,
];

/// The function that [`TRANSFER`] calls and replaces.
const LEAF_WORDS: [u32; 2] = [
    0xb018_c038, // { r24 = add(r24,#1) }
    0x529f_c000, // { jumpr r31 }
];

pub(super) fn load_leaf(ram: &GuestMemoryMmap, endian: Endianness) {
    for address in [LEAF, LEAF_SOURCE] {
        load_as(ram, address, &LEAF_WORDS, endian);
    }
}

#[test]
fn a_program_stays_in_regions_while_the_dma_engine_works() {
    for (isa, endian) in [
        (HexagonIsa::V68, Endianness::Little),
        (HexagonIsa::V69, Endianness::Little),
        (HexagonIsa::V68, Endianness::Big),
    ] {
        let program = Program {
            endian,
            ..Program::new(isa, TRANSFER)
        };
        let (interpreter, regions) = compare_with(&program, 60, |slice, machine| {
            if slice == 0 {
                load_leaf(&machine.ram, endian);
            }
        });
        assert_eq!(interpreter.events, [""; 0]);
        let r = interpreter.registers().r;
        assert!(r[21] > 10 && r[22] == 0, "{endian:?} {isa:?} {r:x?}");
        // The transferred code adds 1 or 0 in turn.
        assert!(r[24].abs_diff(r[20] / 2) < r[20] / 4, "{r:?}");
        assert!(share(&regions) > 85, "{:?}", regions.cpu.jit_stats());
    }
}

/// The engine tries again and again to read the page that is missing, which is
/// the first one of the transfer or a later one.
#[test]
fn a_blocked_transfer_leaves_the_program_in_regions() {
    let program = Program {
        mode: Mode::Virtual(&[], AddressSpace::Table(0x8000)),
        ..Program::new(HexagonIsa::V68, TRANSFER)
    };
    for missing in [0x20, 0x25] {
        let entry = 0x9000 + 4 * missing;
        let (interpreter, regions) = compare_with(&program, 30, |slice, machine: &mut Machine| {
            if slice == 0 {
                // Pages of 4 KiB, of which this one comes later.
                let pages: Vec<u32> = (0..1024).map(|page| (page << 12) | 0xfe0).collect();
                load(&machine.ram, 0x8000, &[0x9000]);
                load(&machine.ram, 0x9000, &pages);
                load(&machine.ram, entry, &[0x7]);
                load_leaf(&machine.ram, Endianness::Little);
            }
            if slice == 15 {
                load(&machine.ram, entry, &[missing << 12 | 0xfe0]);
            }
        });
        assert_eq!(interpreter.events, [""; 0]);
        let r = interpreter.registers().r;
        assert!(r[21] > 4, "{} chains", r[21]);
        let stats = regions.cpu.jit_stats();
        assert!(share(&regions) > 85, "{missing:#x} {stats:?}");
    }
}

/// Single-precision arithmetic with an inexact result in every 32nd
/// iteration. The trap for it is enabled and disabled in turn, and each
/// change waits 256 iterations for its `isync`. While it is enabled, the next
/// FP packet traps as well, because the sticky flag is still set.
///
/// ```text
/// { r5 = ##0x3fc00000 ; r8 = ##0x30000000 }
/// { r10 = ##0x20000 ; r13 = ##511 }
/// loop:
/// { r2 = add(r2,#1) }
/// { r3 = convert_uw2sf(r2) }
/// { r4 = sfmpy(r3,r5) ; p0 = bitsclr(r2,#31) }
/// { r6 = sfadd(r4,r3) ; memw(r10+#0) = r4 }
/// { if (!p0) jump:t skip ; r19 = add(r19,r6) }
/// { r7 = sfadd(r3,r8) ; memw(r10+#4) = r2 }
/// { r15 = sfadd(r3,r3) ; r20 = add(r20,#1) }
/// { r9 = usr }
/// { r11 = and(r9,#-64) }
/// { usr = r11 }
/// skip:
/// { p0 = bitsclr(r2,r13) ; if (!p0.new) jump:t next }
/// { r9 = usr }
/// { r9 = togglebit(r9,#29) }
/// { usr = r9 }
/// next:
/// { r12 = add(r2,#256) }
/// { p0 = bitsclr(r12,r13) ; if (!p0.new) jump:t loop }
/// { isync }
/// { jump loop }
/// ```
pub(super) const TRAPS: &[u32] = &[
    0x03fc4000, 0x78004005, 0x03004000, 0x7800c008, 0x00004800, 0x7800400a, 0x00004007, 0x7800c7ed,
    0xb002c022, 0x8b22c003, 0xeb434504, 0x8582df00, 0xeb044306, 0xa18ac400, 0x5c205012, 0xf313c613,
    0xeb034807, 0xa18ac201, 0xeb03430f, 0xb014c034, 0x6a08c009, 0x7629f80b, 0x622bc008, 0xc7824d00,
    0x5c20d80a, 0x6a08c009, 0x8cc9dd49, 0x6229c008, 0xb002e00c, 0xc78c4d00, 0x5cfff8d6, 0x57c0c002,
    0x59ffffd0,
];

#[test]
fn enabled_fp_traps_stop_at_their_packets_only() {
    for isa in [HexagonIsa::V5, HexagonIsa::V68] {
        let (interpreter, regions) = compare(&Program::new(isa, TRAPS), 80);
        let traps = interpreter.events.len() as u32;
        let r = interpreter.registers().r;
        let events = &interpreter.events;
        assert!(events.iter().all(|exit| exit == "Exception(191)"));
        // Two packets of every inexact iteration trap, about half of the time.
        assert!(traps.abs_diff(r[20]) < 40 && traps > 100, "{traps}, {r:?}");
        assert!(share(&regions) > 95, "{:?}", regions.cpu.jit_stats());
    }
}

/// The host enables a trap whose sticky flag is already set.
#[test]
fn an_fp_packet_traps_for_the_flags_of_earlier_packets() {
    let program = Program::new(HexagonIsa::V68, TRAPS);
    let (interpreter, regions) = compare_with(&program, 12, |slice, machine| {
        let mut regs = machine.registers();
        regs.c[8] ^= 1 << 25 | u32::from(slice % 3 == 0) << 1;
        machine.cpu.update_state(&CpuState::hexagon(regs)).unwrap();
    });
    assert!(interpreter.events.len() > 20);
    assert!(regions.cpu.jit_stats().region_packets != 0);
}
