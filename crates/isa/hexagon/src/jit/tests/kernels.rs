//! Instructions of an operating system on a processor with a Monitor: system
//! calls, critical sections and interrupts.
use super::runs::{Mode, Program, compare_with, share};
use super::*;

/// A user program that calls its Monitor.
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
/// { r0 = ##0x30000 }
/// { sgp0 = r0 }
/// { r13 = ##0x20000 }
/// { r0 = ##0x00870000 ; r1 = add(pc,#24) }        // SSR.{CE,IE,EX,UM}
/// { ssr = r0 }
/// { elr = r1 }
/// { rte }
/// user:
/// { r10 = add(r10,#3) ; r0 = add(r0,#1) }
/// { r11 = add(r11,r10) ; r1 = xor(r1,r0) }
/// { r12 = memw(r13+#0) }
/// { r12 = add(r12,r11) }
/// { memw(r13+#0) = r12 ; r11 = xor(r11,r12) }
/// { r14 = asl(r11,#3) ; r15 = lsr(r12,#5) }
/// { r14 = add(r14,r15) }
/// { memw(r13+#4) = r14 }
/// { trap0(#1) }
/// { r9 = add(r9,r2) ; jump user }
/// ```
pub(super) const CALLER: &[u32] = &[
    0x00004060, 0x7800c000, 0x6700c010, 0x0c004000, 0x7c004000, 0x7800c002, 0x0f704000, 0x7800c400,
    0x6c00c200, 0x7800cae0, 0x6700c012, 0x57c0c002, 0x00004c00, 0x7800c000, 0x6700c000, 0x00004800,
    0x7800c00d, 0x6a494c01, 0x00085c00, 0x7800c000, 0x6700c006, 0x6701c003, 0x57e0c000, 0xb00a406a,
    0xb000c020, 0xf30b4a0b, 0xf161c001, 0x918dc00c, 0xf30ccb0c, 0xf16b4c0b, 0xa18dcc00, 0x8c0b434e,
    0x8c0cc52f, 0xf30ecf0e, 0xa18dce01, 0x5400c004, 0xf3094209, 0x59ffffe6,
];

/// Event vectors for [`CALLER`], at 0x1800. The handler lets other exceptions
/// happen while it works.
///
/// ```text
/// .org 0x20
/// { crswap(r29,sgp0) }
/// { r16 = ssr }
/// { r17 = elr ; memw(r29+#0) = r16 }
/// { r18 = clrbit(r16,#16) ; r3 = memw(r29+#4) }   // SSR.UM
/// { r18 = clrbit(r18,#17) }                       // SSR.EX
/// { ssr = r18 }
/// { r2 = add(r2,r0) ; r3 = add(r3,#1) }
/// { memw(r29+#4) = r3 }
/// { ssr = r16 }
/// { elr = r17 }
/// { crswap(r29,sgp0) }
/// { rte }
/// ```
pub(super) const CALL_EVENTS: &[u32] = &[
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x651dc000, 0x6e86c010, 0x6e834011, 0xa19dd000, 0x8cd05032, 0x919dc023, 0x8cd2d132, 0x6712c006,
    0x31333802, 0xa19dc301, 0x6710c006, 0x6711c003, 0x651dc000, 0x57e0c000,
];

/// Critical sections of a Monitor, with the interrupt mask, the locks of the
/// hardware and SSR.IE.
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
/// { r13 = ##0x20000 }
/// { r14 = ##0x80012345 }                          // no translation
/// { r0 = ##0x00840000 }                           // SSR.{CE,IE}
/// { ssr = r0 }
/// loop:
/// { r20 = #0 ; r12 = add(r12,#1) }
/// { r4 = getimask(r20) ; r10 = xor(r10,r12) }
/// { r5 = setbit(r4,#9) ; p0 = r20 }
/// { setimask(p0,r5) }
/// { r6 = ##0x200 }
/// { swi(r6) }
/// { r7 = s20 }                                    // IPENDAD
/// { r11 = add(r11,r7) }
/// { cswi(r6) }
/// { k0lock }
/// { r8 = memw(r13+#0) }
/// { r8 = add(r8,#1) }
/// { memw(r13+#0) = r8 }
/// { k0unlock }
/// { setimask(p0,r4) }
/// { tlblock }
/// { r9 = tlbp(r14) }
/// { r11 = add(r11,r9) }
/// { tlbunlock }
/// { r15 = ssr }
/// { r16 = clrbit(r15,#18) }
/// { ssr = r16 }
/// { r17 = add(r17,#1) }
/// { ssr = r15 }
/// { ciad(r6) ; r18 = add(r18,#1) }
/// { imask = r4 }
/// { jump loop }
/// ```
pub(super) const SECTIONS: &[u32] = &[
    0x00004060, 0x7800c000, 0x6700c010, 0x0c004000, 0x7c004000, 0x7800c002, 0x0f704000, 0x7800c400,
    0x6c00c200, 0x7800cae0, 0x6700c012, 0x57c0c002, 0x00004800, 0x7800c00d, 0x0800448d, 0x7800c0ae,
    0x00085000, 0x7800c000, 0x6700c006, 0x78004014, 0xb00cc02c, 0x66144004, 0xf16acc0a, 0x8cc44905,
    0x8554c000, 0x6485c000, 0x00004008, 0x7800c006, 0x6406c000, 0x6e94c007, 0xf30bc70b, 0x6406c020,
    0x6c20c060, 0x918dc008, 0xb008c028, 0xa18dc800, 0x6c20c080, 0x6484c000, 0x6c20c020, 0x6c8ec009,
    0xf30bc90b, 0x6c20c040, 0x6e86c00f, 0x8ccfd230, 0x6710c006, 0xb011c031, 0x670fc006, 0x64064060,
    0xb012c032, 0x6704c00a, 0x59ffffc2,
];

#[test]
fn a_user_program_calls_its_monitor() {
    for isa in [HexagonIsa::V60, HexagonIsa::V68] {
        for packets in [64, 2] {
            let program = Program {
                mode: Mode::Monitor(CALL_EVENTS),
                ..Program::new(isa, CALLER)
            };
            let (interpreter, regions) = compare_with(&program, 40, |_, machine| {
                machine.cpu.jit.region_options.packets = packets;
            });
            assert_eq!(interpreter.events, [""; 0]);
            assert!(interpreter.registers().r[3] > 500, "calls");
            let stats = regions.cpu.jit_stats();
            // With small regions, a trap or a return is the first packet of one.
            assert!(share(&regions) > 90, "{isa:?}, {stats:?}");
            let transactions = stats.region_callouts - stats.short_callouts;
            assert!(transactions < 10, "{isa:?}, {stats:?}");
        }
    }
}

#[test]
fn critical_sections_of_a_monitor_equal_the_interpreter() {
    for isa in [HexagonIsa::V60, HexagonIsa::V68] {
        for packets in [64, 2] {
            let program = Program {
                mode: Mode::Monitor(CALL_EVENTS),
                ..Program::new(isa, SECTIONS)
            };
            let (interpreter, regions) = compare_with(&program, 40, |_, machine| {
                machine.cpu.jit.region_options.packets = packets;
            });
            assert_eq!(interpreter.events, [""; 0]);
            let r = interpreter.registers().r;
            assert!(r[12] > 500, "{} sections", r[12]);
            let stats = regions.cpu.jit_stats();
            assert!(share(&regions) > 95, "{isa:?}, {stats:?}");
        }
    }
}
