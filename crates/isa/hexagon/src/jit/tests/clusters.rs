//! CPUs that share a memory without a lock around their packets. These are the
//! virtual processors of one virtual machine, and flat CPUs of one memory.
use super::programs::{CALLS, DOT_PRODUCT, VECTOR_FILTER};
use super::runs::{Engine, Machine, share};
use super::*;
use crate::hvm::cluster::HvmCluster;
use crate::hvm::mmu::AddressSpace;

const EVENTS_AT: u32 = 0x1800;
const TABLES_AT: u32 = 0x8000;
const SHARED: u32 = 0x2_0000;
/// Number of iterations of each CPU.
const ITERATIONS_AT: u32 = SHARED + 64;

/// A mutex for two CPUs from plain loads and stores (Peterson). It needs the
/// order of the packets, also between a store and a later load. The owner
/// changes scalars, a vector, and the same vector through a gather and a
/// scatter. R24 is the number of the CPU, and R25 the number of iterations.
///
/// ```text
/// { r20 = ##0x20000 ; r0 = #1 }
/// { r1 = togglebit(r24,#0) ; v1 = vsplat(r0) }
/// { r21 = add(r20,#256) ; r3 = #127 }
/// { r22 = add(r20,#512) ; m0 = r3 }
/// { r16 = addasl(r20,r24,#7) ; r17 = addasl(r20,r1,#7) }
/// { v3 = vmem(r20+#6) ; r23 = add(r16,##1024) }
/// loop:
/// { memw(r16+#0) = #1 }
/// { memw(r21+#0) = r1 }
/// wait:
/// { r4 = memw(r17+#0) }
/// { r5 = memw(r21+#0) ; p0 = cmp.eq(r4,#0) ; if (p0.new) jump:t enter }
/// { p0 = cmp.eq(r5,r24) ; if (!p0.new) jump:t wait }
/// enter:
/// { r7:6 = memd(r21+#8) ; r8 = memub(r21+#16) }
/// { r6 = add(r6,#1) ; r7 = add(r7,r24) ; r8 = add(r8,#1) }
/// { memd(r21+#8) = r7:6 ; memb(r21+#16) = r8 }
/// { v5 = vmem(r22+#0) }
/// { v5.w = vadd(v5.w,v1.w) }
/// { vmem(r22+#0) = v5 }
/// { vtmp.w = vgather(r22,m0,v3.w).w ; vmem(r23+#0) = vtmp.new }
/// { v6 = vmem(r23+#0) }
/// { v6.w = vadd(v6.w,v1.w) }
/// { vscatter(r22,m0,v3.w).w = v6 }
/// { memw(r16+#0) = #0 }
/// { r25 = add(r25,#-1) }
/// { p0 = cmp.eq(r25,#0) ; if (!p0.new) jump:t loop }
/// done:
/// { jump done }
/// ```
const PAIR: &[u32] = &[
    0x00004800, 0x280c2810, 0x8cd84041, 0x19a0c021, 0xb0146015, 0x7800cfe3, 0x62234006, 0xb034c016,
    0xc41854f0, 0xc401d4f1, 0x00004010, 0xb0104017, 0x2814c603, 0x3c50c001, 0xa195c100, 0x9191c004,
    0x10046008, 0x9195c005, 0xf2055800, 0x5cfff8fa, 0x91d54026, 0x9135c208, 0xb0064026, 0xf3075807,
    0xb008c028, 0xa1d54601, 0xa115c810, 0x2816c005, 0x1c41c505, 0x2836c005, 0x2f164003, 0x2837c022,
    0x2817c006, 0x1c41c606, 0x2f36c306, 0x3c50c000, 0xbff9fff9, 0x75194000, 0x5cfff8d0, 0x5800c000,
];
const PAIR_DONE: u32 = CODE + 0x9c;
/// Offsets of the gathers and the scatters.
const OFFSETS_AT: u32 = SHARED + 0x300;

/// Every CPU adds to the same words and halfwords. All odd halfwords of the
/// second scatter go to its first element.
///
/// ```text
/// { r20 = ##0x20000 ; r0 = #1 }
/// { r3 = #127 ; v1 = vsplat(r0) ; r2 = ##0x10001 }
/// { r22 = add(r20,#512) ; m0 = r3 ; v2 = vsplat(r2) }
/// { v3 = vmem(r20+#6) ; r23 = add(r22,#128) }
/// loop:
/// { vscatter(r22,m0,v3.w).w += v1 }
/// { vscatter(r23,m0,v3.h).h += v2 }
/// { r25 = add(r25,#-1) }
/// { p0 = cmp.eq(r25,#0) ; if (!p0.new) jump:t loop }
/// done:
/// { jump done }
/// ```
const SUMS: &[u32] = &[
    0x00004800, 0x280c2810, 0x19a04021, 0x78004fe3, 0x00004400, 0x7800c022, 0x62234006, 0x19a24022,
    0xb034c016, 0xb0165017, 0x2814c603, 0x2f36c381, 0x2f37c3a2, 0xbff9fff9, 0x75194000, 0x5cfff8fa,
    0x5800c000,
];
const SUMS_DONE: u32 = CODE + 0x40;

/// Processor 0 starts the others. Each one adds to a word with locked
/// accesses and takes a lock that it releases with a plain store. Behind the
/// lock it adds to plain words and to a word of the page at 4 MiB, and
/// compares the first word of that page and the result of `patch` with what
/// the last owner left. R23 counts the differences. Every 16th owner maps
/// another page there and changes `patch`. Behind the lock, a processor posts
/// an interrupt to the next one if that has counted the last one.
///
/// ```text
/// main:
/// { r0 = ##0x1800 }  { trap1(#2) }                // vmsetvec
/// { trap1(#20) }                                  // vmvpid
/// { r24 = r0 ; p0 = cmp.eq(r0,#0) ; if (!p0.new) jump:nt body }
/// start:
/// { r0 = ##main ; r1 = ##0x3c000 }  { trap1(#18) } // vmstart
/// { p0 = cmp.gt(r0,#-1) ; if (p0.new) jump:t start }
/// body:
/// { r20 = ##0x20000 ; r21 = ##0x400000 }
/// { r16 = ##0x20800 ; r17 = ##0x20800 }
/// { r1 = add(r24,#1) ; r25 = memw(r20+#64) }
/// { r19 = and(r1,#3) ; r16 += asl(r24,#7) }
/// { r17 += asl(r19,#7) ; r18 = #0 }
/// { r0 = #5 ; r1 = add(r24,#8) ; r2 = r24 }
/// { trap1(#5) }                                   // vmintop(affinity)
/// { r0 = #1 }  { trap1(#3) }                      // vmsetie
/// loop:
/// { r2 = memw_locked(r20) }
/// { r2 = add(r2,#1) }
/// { memw_locked(r20,p0) = r2 }
/// { if (!p0) jump:nt loop ; r3 = add(r20,#8) }
/// lock:
/// { r2 = memw(r3+#0) }
/// { p0 = cmp.eq(r2,#0) ; if (!p0.new) jump:nt lock }
/// { r2 = memw_locked(r3) }
/// { p0 = cmp.eq(r2,#0) ; r4 = add(r24,#1) }
/// { if (!p0) jump:nt lock }
/// { memw_locked(r3,p0) = r4 }
/// { if (!p0) jump:nt lock }
/// { r7:6 = memd(r20+#16) ; r8 = memw(r21+#4) }
/// { r6 = add(r6,#1) ; r7 = add(r7,r24) ; r8 = add(r8,#1) }
/// { memd(r20+#16) = r7:6 ; memw(r21+#4) = r8 }
/// { r4 = memw(r21+#0) ; r5 = memw(r20+#24) }
/// { call patch ; p0 = cmp.eq(r4,r5) ; if (!p0.new) r23 = add(r23,#1) }
/// { r5 = memw(r20+#28) ; p1 = bitsclr(r6,#15) }
/// { p0 = cmp.eq(r15,r5) ; if (!p0.new) r23 = add(r23,#1)
///   if (!p1) jump:t unlock }
/// { r12 = ##0xa000 ; r4 = memw(r20+#24) }
/// { r13 = memw(r12+#0) ; r4 = togglebit(r4,#4) }
/// { r13 = togglebit(r13,#12) ; memw(r20+#24) = r4 }
/// { memw(r12+#0) = r13 }
/// { r0 = r21 ; r1 = ##4096 }  { trap1(#10) }      // vmclrmap
/// { r12 = ##patch ; r5 = togglebit(r5,#3) }
/// { r13 = memw(r12+#0) ; memw(r20+#28) = r5 }
/// { r13 = togglebit(r13,#8) }
/// { memw(r12+#0) = r13 }
/// { icinva(r12) }
/// { isync }
/// unlock:
/// { memw(r20+#8) = #0 }
/// { r4 = memw(r17+#0) }
/// { p0 = cmp.eq(r4,r18) ; if (!p0.new) jump:nt next }
/// { r18 = add(r18,#1) ; r0 = #9 ; r1 = add(r19,#8) }
/// { trap1(#5) }                                   // vmintop(post)
/// next:
/// { r25 = add(r25,#-1) }
/// { p0 = cmp.eq(r25,#0) ; if (!p0.new) jump:t loop }
/// done:
/// { jump done }
/// .balign 64
/// patch:
/// { r15 = #0 }
/// { jumpr r31 }
/// ```
const CLUSTER: &[u32] = &[
    0x00004060, 0x7800c000, 0x5480c008, 0x5480c210, 0x70604018, 0x1040c010, 0x00004040, 0x78004000,
    0x00004f00, 0x7800c001, 0x5480c208, 0x11b0e1f6, 0x00004800, 0x78004014, 0x00044000, 0x7800c015,
    0x00004820, 0x78004010, 0x00004820, 0x7800c011, 0xb0184021, 0x9194c219, 0x8e1847d0, 0x7601c073,
    0x8e1347d1, 0x7800c012, 0x780040a0, 0xb0184101, 0x7078c002, 0x5480c014, 0x7800c020, 0x5480c00c,
    0x9214c002, 0xb002c022, 0xa0b4c200, 0x5cff60fa, 0xb014c103, 0x9183c002, 0x1072c0fe, 0x9203c002,
    0x75024000, 0xb018c024, 0x5cffe0f6, 0xa0a3c400, 0x5cffe0f2, 0x91d44046, 0x9195c028, 0xb0064026,
    0xf3075807, 0xb008c028, 0xa1d44602, 0xa195c801, 0x00d406c5, 0x5a004056, 0xf2044500, 0x7497e037,
    0x85864f01, 0x9194c0e5, 0xf20f4500, 0x74976037, 0x5c20d12e, 0x00004280, 0x7800400c, 0x9194c0c4,
    0x8cc44444, 0x918cc00d, 0x8ccd4c4d, 0xa194c406, 0xa18ccd00, 0x00004040, 0x280130d0, 0x5480c108,
    0x8cc54345, 0x00004046, 0x7800c00c, 0x918c400d, 0xa194c507, 0x8ccdc84d, 0xa18ccd00, 0x56ccc000,
    0x57c0c002, 0x3c54c100, 0x9191c004, 0x1444ca08, 0xb0134101, 0x289031aa, 0x5480c014, 0xbff9fff9,
    0x75194000, 0x5cfff890, 0x5800c000, 0x7f00c000, 0x7f004000, 0x7f004000, 0x7f004000, 0x7f00c000,
    0x7800c00f, 0x529fc000,
];
const CLUSTER_DONE: u32 = CODE + 0x168;

/// The interrupt vector of [`CLUSTER`] and its handler.
///
/// ```text
/// .org 0x1c
/// { jump interrupt }
/// interrupt:
/// { r27:26 = combine(r1,r0) ; r28 = r2 }
/// { r10 = memw(r16+#0) ; r0 = #1 ; r1 = add(r24,#8) }
/// { r10 = add(r10,#1) }
/// { memw(r16+#0) = r10 }
/// { trap1(#5) }                                   // vmintop(globen)
/// { r1:0 = combine(r27,r26) ; r2 = r28 }
/// { trap1(#1) }                                   // vmrte
/// ```
const EVENTS: &[u32] = &[
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x5800c002,
    0xf501401a, 0x7062c01c, 0x78004020, 0xb0184101, 0x9190c00a, 0xb00ac02a, 0xa190ca00, 0x5480c014,
    0xf51b5a00, 0x707cc002, 0x5480c004,
];

/// Processor 0 starts processor 1 again and again, each time with the next
/// number as the stack pointer. That one stores the number to a few words and
/// then to the word at 0x20000, and stops. R22 collects the differences.
///
/// ```text
/// { r20 = ##0x20000 ; r21 = #0 }
/// { r25 = memw(r20+#64) ; r22 = #0 }
/// again:
/// { r0 = ##worker ; r1 = r21 }  { trap1(#18) }    // vmstart
/// { p0 = cmp.gt(r0,#-1) ; if (!p0.new) jump:nt again }
/// { r21 = add(r21,#1) }
/// wait:
/// { r2 = memw(r20+#0) }
/// { p0 = cmp.eq(r2,r21) ; if (!p0.new) jump:nt wait }
/// { r5:4 = memd(r20+#128) ; r6 = memw(r20+#256) }
/// { r4 = xor(r4,r21) ; r5 = xor(r5,r21) ; r6 = xor(r6,r21) }
/// { r22 |= or(r4,r5) }
/// { r22 = or(r22,r6) }
/// { p0 = cmp.eq(r21,r25) ; if (!p0.new) jump:t again }
/// { memw(r20+#4) = r22 }
/// done:
/// { jump done }
/// worker:
/// { r20 = ##0x20000 ; r0 = add(r29,#1) }
/// { r1 = r0 ; r2 = #200 }
/// 1:
/// { r2 = add(r2,#-1) ; memw(r20+#256) = r2 }
/// { p0 = cmp.eq(r2,#0) ; if (!p0.new) jump:t 1b }
/// { memd(r20+#128) = r1:0 ; memw(r20+#256) = r0 }
/// { memw(r20+#0) = r0 }
/// { trap1(#19) }                                  // vmstop
/// { memw(r20+#0) = #0 }
/// ```
const POWER: &[u32] = &[
    0x00004800, 0x280c280d, 0x78004016, 0x9194c219, 0x00004041, 0x298030d1, 0x5480c208, 0x11f0c1fa,
    0xb015c035, 0x9194c002, 0x1472cdfe, 0x91d44204, 0x9194c806, 0xf1645504, 0xf1655505, 0xf166d506,
    0xefc4c516, 0xf136c616, 0xf2155900, 0x5cfff8e4, 0xa194d601, 0x5800c000, 0x00004800, 0x78004014,
    0xb01dc020, 0x70604001, 0x7800d902, 0xbfe27fe2, 0xa194c240, 0x1072e0fc, 0xa1d44010, 0xa194c040,
    0xa194c000, 0x5480c20c, 0x3c54c000,
];
const POWER_DONE: u32 = CODE + 0x54;

/// Processor 0 maps another page at 4 MiB or changes `patch`, ends the use of
/// the old one, and then increments the word at 0x20000. Processor 1 waits for
/// that and compares what it finds in the page and in `patch` with words that
/// processor 0 stored. R22 and R23 count its differences. It only uses plain
/// loads and stores, so it can stay in regions.
///
/// ```text
/// { r20 = ##0x20000 ; r21 = ##0x400000 }
/// { r18 = #0 ; r25 = memw(r20+#64) }
/// { p0 = cmp.eq(r24,#0) ; if (!p0.new) jump:nt reader }
/// { r12 = ##0xa000 ; r11 = ##patch }
/// writer:
/// { r18 = add(r18,#1) ; r9 = memw(r20+#28) }
/// { r2 = and(r18,#3) ; r4 = memw(r20+#24) }
/// { r13 = memw(r12+#0) ; r4 = togglebit(r4,#4) }
/// { p0 = cmp.gt(r2,#1) ; if (p0.new) jump:nt code }
/// { r13 = togglebit(r13,#12) ; memw(r20+#24) = r4 }
/// { memw(r12+#0) = r13 }
/// { r0 = r21 ; r1 = ##4096 }  { trap1(#10) }      // vmclrmap
/// { jump publish }
/// code:
/// { r13 = memw(r11+#0) ; r9 = togglebit(r9,#3) }
/// { r13 = togglebit(r13,#8) ; memw(r20+#28) = r9 }
/// { memw(r11+#0) = r13 ; p0 = cmp.eq(r2,#2) }
/// { if (!p0) jump:nt cache ; r0 = #0 }
/// { icinva(r11) }
/// { jump publish }
/// cache:
/// { trap1(#13) }                                  // vmcache(ickill)
/// publish:
/// { memw(r20+#0) = r18 }
/// 1:
/// { r2 = memw(r20+#128) }
/// { p0 = cmp.eq(r2,r18) ; if (!p0.new) jump:nt 1b }
/// { p0 = cmp.eq(r18,r25) ; if (!p0.new) jump:t writer }
/// { jump done }
/// reader:
/// { r2 = memw(r20+#0) }
/// { p0 = cmp.eq(r2,r18) ; if (p0.new) jump:nt reader }
/// { call patch ; r18 = r2 }
/// { r6 = memw(r20+#28) }
/// { p0 = cmp.eq(r15,r6) ; if (!p0.new) r23 = add(r23,#1) }
/// { p0 = cmp.gt(r18,#100) ; if (!p0.new) jump:nt acknowledge }
/// { r4 = memw(r21+#0) ; r5 = memw(r20+#24) }
/// { p0 = cmp.eq(r4,r5) ; if (!p0.new) r22 = add(r22,#1) }
/// acknowledge:
/// { memw(r20+#128) = r18 }
/// { p0 = cmp.eq(r18,r25) ; if (!p0.new) jump:t reader }
/// done:
/// { jump done }
/// .org 0x2000
/// patch:                                          // PURGED
/// { r15 = #0 }
/// { jumpr r31 }
/// ```
const PURGE: &[u32] = &[
    0x00004800, 0x78004014, 0x00044000, 0x7800c015, 0x78004012, 0x9194c219, 0x75184000, 0x5c20c84a,
    0x00004280, 0x7800400c, 0x00004080, 0x7800c00b, 0xb0124032, 0x9194c0e9, 0x76124062, 0x9194c0c4,
    0x8cc44444, 0x918cc00d, 0x1082c110, 0x8ccd4c4d, 0xa194c406, 0xa18ccd00, 0x00004040, 0x280130d0,
    0x5480c108, 0x5800c018, 0x8cc94349, 0x918bc00d, 0x8ccd484d, 0xa194c907, 0x75024040, 0xa18bcd00,
    0x5c204008, 0x7800c000, 0x56cbc000, 0x5800c004, 0x5480c114, 0xa194d200, 0x9194c402, 0x1472cafe,
    0xf2125900, 0x5cfff8c8, 0x5800c020, 0x9194c002, 0x1432cafe, 0x5a0047a6, 0x7062c012, 0x9194c0e6,
    0xf20f4600, 0x7497e037, 0x75524c80, 0x5c20c80a, 0x00d406c5, 0xf2044500, 0x7496e036, 0xa194d220,
    0xf2125900, 0x5cfff8e6, 0x5800c000,
];
const PURGED: &[u32] = &[0x7800c00f, 0x529fc000];
const PURGED_AT: u32 = 0x2000;
const PURGE_DONE: u32 = CODE + 0xe8;

/// Processor 0 stores one number after the other to the word at 0x20000 and
/// counts in R22 how often it finds another one there. Processor 1 loads and
/// stores the word with locked accesses. It must not store a number that
/// processor 0 has replaced in the meantime. R23 counts its stores, and
/// processor 0 goes on until there are more than 100.
///
/// ```text
/// { r20 = ##0x20000 ; r21 = ##0x21000 }
/// { p0 = cmp.eq(r24,#0) ; if (!p0.new) jump:nt other ; r18 = #0 }
/// { memw(r21+#4) = r18 ; memw(r21+#8) = r18 }
/// owner:
/// { r18 = add(r18,#1) ; loop0(1f,#40) }
/// { memw(r20+#0) = r18 }
/// 1:
/// { r2 = memw(r20+#0) }
/// { p0 = cmp.eq(r2,r18) ; if (!p0.new) r22 = add(r22,#1) }:endloop0
/// { r3 = memw(r21+#4) }
/// { p0 = cmp.gtu(r3,#100) ; if (!p0.new) jump:nt owner }
/// { p0 = cmp.gtu(r25,r18) ; if (p0.new) jump:t owner }
/// { memw(r21+#8) = #1 }
/// { jump done }
/// other:
/// { r2 = memw_locked(r20) }
/// { memw_locked(r20,p0) = r2 }
/// { if (p0) r23 = add(r23,#1) ; r3 = memw(r21+#8) }
/// { memw(r21+#4) = r23 }
/// { p0 = cmp.eq(r3,#1) ; if (!p0.new) jump:t other }
/// done:
/// { jump done }
/// ```
const EXCHANGE: &[u32] = &[
    0x00004800, 0x78004014, 0x00004840, 0x7800c015, 0x75184000, 0x5c204822, 0x7800c012, 0xa1da02da,
    0x69014058, 0xb012c032, 0xa194d200, 0x9194c002, 0xf2029200, 0x7496e036, 0x9195c023, 0x75834c80,
    0x5cffe8f2, 0xf2795200, 0x5cdff8ee, 0x3c55c101, 0x5800c00e, 0x9214c002, 0xa0b4c200, 0x74174037,
    0x9195c043, 0xa195d701, 0x1073e1f6, 0x5800c000,
];
const EXCHANGE_DONE: u32 = CODE + 0x6c;

/// Memory with a program and [`EVENTS`]. The first page at 4 MiB is the one at
/// 0x30000 or at 0x31000, and the other addresses are mapped to themselves.
fn load_program(code: &[u32], iterations: u32) -> Arc<GuestMemoryMmap> {
    let ram = memory();
    let page = |page: u32| page << 12 | 0xfe0;
    let pages: Vec<u32> = (0..1024).map(page).collect();
    let offsets: Vec<u32> = (0..32).map(|lane| 4 * lane).collect();
    for (address, words) in [
        (CODE, code),
        (EVENTS_AT, EVENTS),
        (PURGED_AT, PURGED),
        (TABLES_AT, &[0x9000, 0xa000]),
        (0x9000, &pages),
        (0xa000, &[page(0x30)]),
        (0x3_0000, &[0x10]),
        (SHARED + 24, &[0x10]),
        (ITERATIONS_AT, &[iterations]),
        (OFFSETS_AT, &offsets),
    ] {
        load(&ram, address, words);
    }
    ram
}

/// A CPU at the start of the program with its number in R24.
fn machine(mut cpu: HexagonVcpu, ram: &Arc<GuestMemoryMmap>, engine: Engine) -> Machine {
    cpu.jit.enabled = engine != Engine::Interpreter;
    cpu.jit.verify = engine == Engine::Verified;
    cpu.jit.region_threshold = 2;
    let mut regs = HexagonRegisters::default();
    regs.set_pc(CODE);
    regs.r[24] = cpu.id();
    regs.r[25] = word(ram, ITERATIONS_AT);
    regs.r[29] = DATA + 0x1_0000;
    cpu.set_state(&CpuState::hexagon(regs)).unwrap();
    Machine {
        ram: Arc::clone(ram),
        cpu,
        events: Vec::new(),
    }
}

/// Virtual processors of one machine, of which the first one is online.
fn virtual_processors(ram: &Arc<GuestMemoryMmap>, engines: &[Engine]) -> Vec<Machine> {
    processors_of(&HvmCluster::new(engines.len()), ram, engines)
}

/// The same with all processors at the start of the program.
fn started_processors(ram: &Arc<GuestMemoryMmap>, engines: &[Engine]) -> Vec<Machine> {
    let cluster = HvmCluster::new(engines.len());
    for id in 1..engines.len() as u32 {
        assert_eq!(cluster.start_vp(CODE, 0), id);
        assert!(cluster.take_start_request(id).is_some());
    }
    processors_of(&cluster, ram, engines)
}

fn processors_of(
    cluster: &Arc<HvmCluster>,
    ram: &Arc<GuestMemoryMmap>,
    engines: &[Engine],
) -> Vec<Machine> {
    (0..)
        .zip(engines)
        .map(|(id, &engine)| {
            let (isa, endian) = (HexagonIsa::V68, Endianness::Little);
            let mut cpu = HexagonVcpu::new_hvm(id, Arc::clone(ram), isa, endian);
            cpu.hvm.as_mut().expect("virtual processor").map = AddressSpace::Table(TABLES_AT);
            cpu.attach_hvm_cluster(Arc::clone(cluster));
            machine(cpu, ram, engine)
        })
        .collect()
}

fn flat_processors(ram: &Arc<GuestMemoryMmap>, engines: &[Engine]) -> Vec<Machine> {
    (0..)
        .zip(engines)
        .map(|(id, &engine)| {
            let (isa, endian) = (HexagonIsa::V68, Endianness::Little);
            let cpu = HexagonVcpu::new(id, Arc::clone(ram), isa, endian);
            machine(cpu, ram, engine)
        })
        .collect()
}

fn word(ram: &GuestMemoryMmap, address: u32) -> u32 {
    let word: u32 = ram.read_obj(GuestAddress(address.into())).unwrap();
    u32::from_le(word)
}

/// Give every CPU a host thread until `ended` finds the end of its program.
fn run_at_the_same_time(machines: &mut [Machine], ended: impl Fn(&Machine) -> bool + Sync) {
    std::thread::scope(|scope| {
        for machine in machines {
            let ended = &ended;
            scope.spawn(move || {
                while !ended(machine) {
                    machine.cpu.run_retirement_budget(10_000).unwrap();
                    // The CPU that this one waits for may need the host core.
                    std::thread::yield_now();
                    // A loop that waits for another CPU executes several
                    // hundred million packets per second.
                    let packets = machine.cpu.instruction_count();
                    let r = &machine.cpu.regs.r;
                    assert!(packets < 1 << 36, "a CPU does not advance: {r:x?}");
                }
            });
        }
    });
}

/// The host runs one processor at a time, in the same order for all engines.
/// The processors of the last cluster keep their first slice.
#[test]
fn processors_that_take_turns_equal_the_interpreter() {
    const TURNS: usize = 900;
    const COUNT: usize = 4;
    let engines = [Engine::Interpreter, Engine::Regions, Engine::Regions];
    let mut machines = engines.map(|engine| {
        let ram = load_program(CLUSTER, u32::MAX);
        virtual_processors(&ram, &[engine; COUNT])
    });
    let mut random = Random(0x71c9_3d05_8be2_46af);
    for turn in 0..TURNS {
        let packets = 1 + random.below([20, 200, 2000][turn % 3]);
        // The others are offline before processor 0 starts them.
        let id = match turn {
            0..4 => 0,
            _ => random.below(COUNT as u64) as usize,
        };
        for (index, processors) in machines.iter_mut().enumerate() {
            match index {
                2 => processors[id].go_on(packets),
                _ => processors[id].advance(packets),
            };
            // The event is that of a processor without anything to do.
            processors[id].events.clear();
        }
        let [expected, others @ ..] = &machines;
        for (processors, engine) in others.iter().zip(["regions", "regions in one slice"]) {
            let (actual, expected) = (&processors[id], &expected[id]);
            let label = format!("processor {id} with {engine}, turn {turn} of {packets}");
            assert_eq!(actual.state(), expected.state(), "{label}");
            assert!(
                actual.memory(0x4_0000) == expected.memory(0x4_0000),
                "memory of {label}"
            );
        }
    }
    for processor in machines[1..].iter().flatten() {
        let r = &processor.cpu.regs.r;
        assert!(r[18] > 10 && r[23] == 0, "{r:?}");
        assert!(share(processor) > 70, "{:?}", processor.cpu.jit_stats());
    }
}

#[test]
fn processors_that_run_at_the_same_time_keep_their_invariants() {
    const COUNT: u32 = 4;
    const ITERATIONS: u32 = 1200;
    const TOTAL: u32 = COUNT * ITERATIONS;
    let ram = load_program(CLUSTER, ITERATIONS);
    let mut processors = virtual_processors(&ram, &[Engine::Regions; COUNT as usize]);
    run_at_the_same_time(&mut processors, |machine| {
        machine.cpu.regs.pc() == CLUSTER_DONE
    });
    // Let everyone take the last interrupt.
    for processor in &mut processors {
        assert!(processor.advance(100));
    }
    assert_eq!(word(&ram, SHARED), TOTAL, "locked additions");
    assert_eq!(word(&ram, SHARED + 16), TOTAL, "additions behind the lock");
    assert_eq!(word(&ram, SHARED + 20), 6 * ITERATIONS, "processor numbers");
    let mapped = [0x3_0004, 0x3_1004].map(|address| word(&ram, address));
    assert_eq!(mapped[0] + mapped[1], TOTAL, "{mapped:?}");
    assert!(mapped.iter().all(|&part| part > TOTAL / 4), "{mapped:?}");
    for (id, processor) in processors.iter().enumerate() {
        let r = &processor.cpu.regs.r;
        assert_eq!(r[23], 0, "old code or an old page in processor {id}");
        let counted = word(&ram, 0x2_0800 + 0x80 * r[19]);
        assert_eq!(counted, r[18], "interrupts from processor {id}");
        assert!(counted > 10, "{counted}");
        let stats = processor.cpu.jit_stats();
        assert!(stats.region_packets != 0, "{stats:?}");
    }
}

/// Plain loads and stores are enough for a mutex, so nothing leaves the
/// regions.
#[test]
fn packets_of_two_processors_have_one_order() {
    const ITERATIONS: u32 = 100_000;
    for engines in [
        [Engine::Regions; 2],
        [Engine::Regions, Engine::Interpreter],
        [Engine::Verified, Engine::Regions],
    ] {
        for processors in [started_processors, flat_processors] {
            let iterations = match engines.contains(&Engine::Interpreter) {
                true => ITERATIONS / 20,
                false => ITERATIONS,
            };
            let ram = load_program(PAIR, iterations);
            let mut machines = processors(&ram, &engines);
            run_at_the_same_time(&mut machines, |machine| machine.cpu.regs.pc() == PAIR_DONE);
            let label = format!("{engines:?}");
            assert_eq!(word(&ram, SHARED + 0x108), 2 * iterations, "{label}");
            assert_eq!(word(&ram, SHARED + 0x10c), iterations, "{label}");
            assert_eq!(word(&ram, SHARED + 0x110), 2 * iterations & 0xff);
            for lane in 0..32 {
                let value = word(&ram, SHARED + 0x200 + 4 * lane);
                assert_eq!(value, 4 * iterations, "lane {lane} of {label}");
            }
            for (machine, engine) in machines.iter().zip(engines) {
                if engine != Engine::Interpreter {
                    assert!(share(machine) > 98, "{:?}", machine.cpu.jit_stats());
                }
            }
        }
    }
}

#[test]
fn scatters_of_several_processors_add_atomically() {
    const ITERATIONS: u32 = 20_000;
    for engines in [
        [Engine::Regions; 3],
        [Engine::Regions, Engine::Interpreter, Engine::Regions],
    ] {
        let iterations = match engines.contains(&Engine::Interpreter) {
            true => ITERATIONS / 20,
            false => ITERATIONS,
        };
        let ram = load_program(SUMS, iterations);
        let mut machines = flat_processors(&ram, &engines);
        run_at_the_same_time(&mut machines, |machine| machine.cpu.regs.pc() == SUMS_DONE);
        let total = 3 * iterations;
        let label = format!("{engines:?}");
        for lane in 0..32 {
            let sum = word(&ram, SHARED + 0x200 + 4 * lane);
            assert_eq!(sum, total, "word {lane} of {label}");
            let sum = word(&ram, SHARED + 0x280 + 4 * lane);
            let additions = if lane == 0 { 33 } else { 1 };
            let expected = additions * total & 0xffff;
            assert_eq!(sum, expected, "halfword {lane} of {label}");
        }
        for (machine, engine) in machines.iter().zip(engines) {
            if engine != Engine::Interpreter {
                assert!(share(machine) > 98, "{:?}", machine.cpu.jit_stats());
            }
        }
    }
}

/// A processor in a region does not go on with an old page or old code after
/// another one has ended their use.
#[test]
fn a_purge_reaches_the_regions_of_other_processors() {
    const ITERATIONS: u32 = 3000;
    let ram = load_program(PURGE, ITERATIONS);
    let mut processors = started_processors(&ram, &[Engine::Regions; 2]);
    run_at_the_same_time(&mut processors, |machine| {
        machine.cpu.regs.pc() == PURGE_DONE
    });
    let reader = &processors[1];
    assert_eq!(reader.cpu.regs.r[18], ITERATIONS);
    assert_eq!(reader.cpu.regs.r[22], 0, "accesses to the old page");
    assert_eq!(reader.cpu.regs.r[23], 0, "executions of the old code");
    assert!(share(reader) > 90, "{:?}", reader.cpu.jit_stats());
}

/// Stores of a region end the reservations of other CPUs.
#[test]
fn a_locked_store_does_not_undo_a_plain_one() {
    const ITERATIONS: u32 = 50_000;
    for processors in [started_processors, flat_processors] {
        let ram = load_program(EXCHANGE, ITERATIONS);
        let mut machines = processors(&ram, &[Engine::Regions; 2]);
        run_at_the_same_time(&mut machines, |machine| {
            machine.cpu.regs.pc() == EXCHANGE_DONE
        });
        let [lost, stored] = [machines[0].cpu.regs.r[22], machines[1].cpu.regs.r[23]];
        assert_eq!(lost, 0, "old numbers after {stored} locked stores");
        let stats = machines[0].cpu.jit_stats();
        assert!(share(&machines[0]) > 90, "{stats:?}");
    }
}

#[test]
fn a_processor_starts_again_after_it_stopped() {
    const ITERATIONS: u32 = 1000;
    let ram = load_program(POWER, ITERATIONS);
    let mut processors = virtual_processors(&ram, &[Engine::Regions; 2]);
    let done = || word(&ram, SHARED) == ITERATIONS;
    run_at_the_same_time(&mut processors, |machine| match machine.cpu.id() {
        0 => machine.cpu.regs.pc() == POWER_DONE,
        _ => done() && machine.cpu.hvm.as_ref().is_some_and(|vm| vm.events.stopped),
    });
    let differences = processors[0].cpu.regs.r[22];
    assert_eq!(differences, 0, "stores behind the last one");
    assert!(share(&processors[1]) > 90);
}

/// The processors have code and data in common, and the results of each are
/// those of a processor that is alone.
#[test]
fn programs_of_processors_with_one_memory_stay_in_regions() {
    const PACKETS: u64 = 400_000;
    for code in [DOT_PRODUCT, CALLS, VECTOR_FILTER] {
        let alone = load_program(code, 0);
        let [mut expected] = <[_; 1]>::try_from(flat_processors(&alone, &[Engine::Interpreter]))
            .unwrap_or_else(|_| unreachable!("one processor"));
        expected.advance(PACKETS);
        let ram = load_program(code, 0);
        let mut processors = flat_processors(&ram, &[Engine::Regions; 2]);
        std::thread::scope(|scope| {
            for processor in &mut processors {
                scope.spawn(|| processor.advance(PACKETS));
            }
        });
        for processor in &processors {
            let (mut actual, mut wanted) = (processor.state(), expected.state());
            // R24 is the number of the processor.
            actual.0[24] = 0;
            wanted.0[24] = 0;
            assert_eq!(actual, wanted);
            let stats = processor.cpu.jit_stats();
            assert!(share(processor) > 95, "{stats:?}");
            assert!(
                stats.region_packets > 100 * stats.region_entries,
                "{stats:?}"
            );
        }
    }
}
