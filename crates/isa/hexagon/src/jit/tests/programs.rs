//! Guest programs, assembled by LLVM 23 `llvm-mc -triple=hexagon
//! -mcpu=hexagonv68 -mattr=+hvx-length128b`. They only use addresses below
//! 4 MiB unless they say so, and all of them run forever.

/// ```text
/// { r10 = #0 ; r6 = #0 }  { r7 = #0 ; r9 = #0 }
/// outer:
/// { r2 = ##0x20000 ; r3 = ##0x21000 }
/// { r8 = ##0x22000 ; loop0(inner,#256) }
/// inner:
/// { r4 = memw(r2++#4) ; r5 = memw(r3++#4) }
/// { r6 += mpyi(r4,r5) ; r7 = xor(r7,r4) }
/// { p0 = cmp.gt(r4,#0) ; if (p0.new) r9 = add(r9,#1) ; memw(r8++#4) = r6 }:endloop0
/// { call leaf ; r0 = r6 }
/// { r10 = add(r10,#1) ; jump outer }
/// leaf:
/// { allocframe(#8) }
/// { memd(r29+#0) = r17:16 }
/// { r17:16 = combine(r0,r7) }
/// { r0 = add(r16,r17) }
/// { r17:16 = memd(r29+#0) }
/// { dealloc_return }
/// ```
pub(super) const DOT_PRODUCT: &[u32] = &[
    0x7800400a, 0x7800c006, 0x78004007, 0x7800c009, 0x00004800, 0x78004002, 0x00004840, 0x7800c003,
    0x69084018, 0x00004880, 0x7800c008, 0x9b824024, 0x9b83c025, 0xef044506, 0xf167c407, 0x75448000,
    0x74096029, 0xab88c608, 0x5a004008, 0x7066c000, 0xb00a402a, 0x59ffffe0, 0xa09dc001, 0xa1ddd000,
    0xf500c710, 0xf310d100, 0x91ddc010, 0x961ec01e,
];

/// ```text
/// { r4 = #5 ; r5 = ##0x01030105 }
/// outer:
/// { r2 = ##0x20000 ; r3 = ##0x21000 }
/// { r8 = ##0x22000 ; loop0(inner,#32) }
/// inner:
/// { v0 = vmem(r2++#1) }
/// { v1 = vmem(r3++#1) ; v3:2.w = vmpy(v0.h,r5.h) }
/// { v4.h = vadd(v0.h,v1.h):sat ; v6 = valign(v1,v0,#2) }
/// { v7.h = vasr(v3.w,v2.w,r4):sat }
/// { q0 = vcmp.gt(v7.h,v4.h) ; v10.w = vadd(v10.w,v6.w) }
/// { v9 = vmux(q0,v7,v4) }
/// { vmem(r8++#1) = v9 }:endloop0
/// { jump outer }
/// ```
pub(super) const VECTOR_FILTER: &[u32] = &[
    0x00104c04, 0x28552854, 0x00004800, 0x78004002, 0x00004840, 0x7800c003, 0x69014018, 0x00004880,
    0x7800c008, 0x2902c100, 0x19454002, 0x2903c101, 0x1e206146, 0x1c41c064, 0x1b14c367, 0x1f844714,
    0x1c46ca0a, 0x1ee4e709, 0x7f008000, 0x2928c109, 0x59ffffdc,
];

/// QFloat arithmetic of both widths and of IEEE numbers.
///
/// ```text
/// outer:
/// { r2 = ##0x20000 ; r3 = ##0x21000 }
/// { r8 = ##0x22000 ; r6 = ##0x3f1d3f1d }
/// { v8 = vsplat(r6) ; r9 = add(r9,#1) }
/// { loop0(inner,#32) ; v9 = vsplat(r9) }
/// inner:
/// { v0 = vmem(r2++#1) }
/// { v1 = vmem(r3++#1) ; v2.qf32 = vmpy(v0.sf,v8.sf) }
/// { v3.qf32 = vadd(v2.qf32,v1.sf) ; v5:4.qf32 = vmpy(v0.hf,v8.hf) }
/// { v6.qf16 = vsub(v0.hf,v1.hf) }
/// { v10.qf32 = vsub(v3.qf32,v4.qf32) }
/// { v7.sf = v10.qf32 ; v11.qf16 = vmpy(v6.qf16,v9.hf) }
/// { v12.hf = v11.qf16 ; v13 = vxor(v7,v5) }
/// { vmem(r8++#1) = v13 ; v14 = vxor(v14,v12) }:endloop0
/// { jump outer }
/// ```
pub(super) const QFLOAT_FILTER: &[u32] = &[
    0x00004800, 0x78004002, 0x00004840, 0x7800c003, 0x00004880, 0x78004008, 0x03f174fc, 0x7800c3a6,
    0x19a64028, 0xb009c029, 0x69014010, 0x19a9c029, 0x2902c100, 0x1fe86022, 0x2903c101, 0x1fe860e4,
    0x1fa1e243, 0x1f61e0c6, 0x1fa4e36a, 0x1fe966ab, 0x1e04ea07, 0x1e046b6c, 0x1c25c7ed, 0x1c2c8eee,
    0x2928c10d, 0x59ffffce,
];

/// Gathers and scatters of all element sizes. The table moves by one byte per
/// iteration, and a part of the offsets is behind its end.
///
/// ```text
/// outer:
/// { r2 = ##0x20000 ; r3 = ##0x28000 }
/// { r5 = ##0x1fff1fff ; r4 = #0x17fe ; r6 = #0x1fff }
/// { m0 = r4 ; r7 = ##0x2c000 }
/// { v8 = vsplat(r5) ; v9 = vsplat(r6) }
/// { r8 = ##0x24000 ; loop0(inner,#48) }
/// inner:
/// { v0 = vmem(r2++#1) ; r3 = add(r3,#1) }
/// { v1 = vand(v0,v8) ; v2 = vand(v0,v9) }
/// { vtmp.h = vgather(r3,m0,v1.h).h ; vmem(r8+#0) = vtmp.new }
/// { v3 = vmem(r8+#0) ; q1 = vcmp.gt(v0.h,v1.h) }
/// { if (q1) vscatter(r7,m0,v1.h).h = v3 }
/// { v5:4 = vcombine(v2,v2) ; v6.w = vadd(v6.w,v3.w) }
/// { vscatter(r7,m0,v2.w).w += v3 }
/// { vtmp.w = vgather(r7,m0,v2.w).w ; vmem(r8+#1) = vtmp.new }
/// { q2 = vcmp.gt(v2.w,v0.w) ; v7 = vmem(r8+#1) }
/// { if (q2) vtmp.h = vgather(r7,m0,v5:4.w).h ; vmem(r8+#2) = vtmp.new }
/// { vscatter(r7,m0,v5:4.w).h += v7 }
/// { v6 = vxor(v6,v7) ; r8 = add(r8,#128) }:endloop0
/// { jump outer }
/// ```
pub(super) const TABLES: &[u32] = &[
    0x00004800, 0x78004002, 0x00004a00, 0x7800c003, 0x01ff7c7f, 0x780047e5, 0x780b7fc4, 0x780fffe6,
    0x62244006, 0x00004b00, 0x7800c007, 0x19a54028, 0x19a6c029, 0x69014098, 0x00004900, 0x7800c008,
    0xb0034023, 0x2902c100, 0x1c2840a1, 0x1c29c0a2, 0x2f034101, 0x2828c022, 0x1f814015, 0x2808c003,
    0x2f87c1a3, 0x1f4242e4, 0x1c43c606, 0x2f27c283, 0x2f074002, 0x2828c122, 0x1f80421a, 0x2808c107,
    0x2f074644, 0x2828c222, 0x2f27c4c7, 0xb0089008, 0x1c27c6e6, 0x59ffffb6,
];

/// [`TABLES`] with `q1 = vcmp.gt(v0.b,v1.b)` for its first scatter, which then
/// changes only one byte of many elements.
pub(super) fn tables_with_byte_masks() -> Vec<u32> {
    let mut code = TABLES.to_vec();
    assert_eq!(code[22], 0x1f81_4015);
    code[22] = 0x1f81_4011;
    code
}

/// Prologue of a Monitor for [`TABLES`], which maps its data to VTCM and
/// copies the initial values there.
///
/// ```text
/// { r0 = ##0x1800 ; r2 = #0 }
/// { r5 = ##0xc0000000 ; r4 = ##0xf7000004 }
/// { tlbw(r5:4,r2) }                               // 64 KiB of RAM at 0
/// { r5 = ##0xc0000020 ; r4 = ##0xf61b0804 }
/// { r2 = #1 }
/// { tlbw(r5:4,r2) }                               // VTCM at 0x20000
/// { r5 = ##0xc0000030 ; r4 = ##0xf7000044 }
/// { r2 = #2 }
/// { tlbw(r5:4,r2) }                               // RAM of 0x20000 at 0x30000
/// { evb = r0 }
/// { r0 = #0x57 ; r1 = ##0x80000000 }
/// { syscfg = r0 }
/// { ssr = r1 }
/// { isync }
/// { r2 = ##0x20000 ; r3 = ##0x30000 }
/// { loop0(copy,#512) }
/// copy:
/// { v0 = vmem(r3++#1) }
/// { nop ; vmem(r2++#1) = v0 }:endloop0
/// ```
pub(super) const LOCAL_MEMORY: &[u32] = &[
    0x00004060, 0x28002802, 0x0c004000, 0x78004005, 0x0f704000, 0x7800c084, 0x6c04c200, 0x0c004000,
    0x78004405, 0x0f616c20, 0x7800c084, 0x7800c022, 0x6c04c200, 0x0c004000, 0x78004605, 0x0f704001,
    0x7800c084, 0x7800c042, 0x6c04c200, 0x6700c010, 0x78004ae0, 0x08004000, 0x7800c001, 0x6700c012,
    0x6701c006, 0x57c0c002, 0x00004800, 0x78004002, 0x00004c00, 0x7800c003, 0x6910c008, 0x2903c100,
    0x7f008000, 0x2922c100,
];

/// Scatters over four pages at 4 MiB. The regions of the second half of the
/// addresses in a page would reach into the next page, which is a fault. The
/// event handler is [`SKIP`].
///
/// ```text
/// { r0 = ##0x1800 }  { trap1(#2) }                // vmsetvec
/// { r12 = ##0x20000 ; r13 = ##0x400000 }
/// { r5 = ##0x07ff07ff ; r6 = #0x7fe }
/// { m0 = r6 ; v8 = vsplat(r5) ; r4 = #0 }
/// loop:
/// { v0 = vmem(r12+#0) ; r4 = add(r4,#0x35) }
/// { r7 = extractu(r4,#14,#0) ; v1 = vand(v0,v8) }
/// { r7 = add(r7,r13) ; r8 = add(r8,#1) }
/// { vscatter(r7,m0,v1.h).h = v0 }
/// { vscatter(r7,m0,v1.h).h += v0 }
/// { jump loop }
/// ```
pub(super) const TWO_PAGES: &[u32] = &[
    0x00004060, 0x7800c000, 0x5480c008, 0x00004800, 0x7800400c, 0x00044000, 0x7800c00d, 0x007f7c1f,
    0x780047e5, 0x7803ffc6, 0x62264006, 0x19a54028, 0x7800c004, 0xb00446a4, 0x280cc000, 0x8d044e07,
    0x1c28c0a1, 0xf3074d07, 0xb008c028, 0x2f27c120, 0x2f27c1a0, 0x59fffff0,
];

/// Transfers of guest registers, and of supervisor registers in a function.
///
/// ```text
/// loop:
/// { r1 = add(r1,#0x35) ; r9 = add(r9,#1) }
/// { g1:0 = r1:0 }
/// { r3:2 = g1:0 ; r0 = add(r0,r3) }
/// { g3 = r3 }
/// { r4 = g3 ; r5 = xor(r5,r2) }
/// { r6 = add(r6,r4) ; p0 = tstbit(r9,#2) }
/// { if (!p0) jump:t loop }
/// { call system }
/// { jump loop }
/// system:
/// { elr = r1 ; r8 = add(r8,#1) }
/// { r2 = elr }
/// { r6 = add(r6,r2) }
/// { crswap(r6,sgp0) }
/// { crswap(r5,sgp1) }
/// { crswap(r5:4,sgp1:0) }
/// { r11:10 = s1:0 }
/// { r12 = ssr }
/// { r7 = add(r7,r12) ; r5 = xor(r5,r10) }
/// { sgp0 = r11 }
/// { jumpr r31 }
/// ```
pub(super) const TRANSFERS: &[u32] = &[
    0xb00146a1, 0xb009c029, 0x6300c000, 0x68204002, 0xf300c300, 0x6203c003, 0x6a234004, 0xf165c205,
    0x85094200, 0xf306c406, 0x5cfff0ec, 0x5a00c004, 0x59ffffe8, 0x67014003, 0xb008c028, 0x6e83c002,
    0xf306c206, 0x6506c000, 0x6525c000, 0x6d84c000, 0x6f00c00a, 0x6e86c00c, 0xf3074c07, 0xf165ca05,
    0x670bc000, 0x529fc000,
];
/// Word of [`TRANSFERS`] with the call.
pub(super) const SYSTEM_CALL: usize = 11;

/// Nested loops with a common end, a pipelined loop, two jumps in a packet,
/// new-value jumps and stores, and stores that a later load overlaps.
///
/// ```text
/// start:
/// { r0 = #0 ; r1 = #1 ; r2 = ##0x20000 }
/// { r3 = #0 ; r4 = #0 ; r12 = #0 }
/// { loop1(outer,#5) }
/// outer:
/// { r5 = memw(r2+#0) ; loop0(inner,#7) }
/// inner:
/// { r3 = add(r3,r5) ; r5 = memw(r2+#4) }
/// { r4 = xor(r4,r3) ; memw(r2+#4) = r3 }:endloop01
/// { p3 = sp2loop0(pipe,#8) }
/// pipe:
/// { r6 = memh(r2++#2) ; if (p3) r7 = add(r7,r6) }
/// { r8 = add(r8,#3) ; if (p3) memh(r2+#64) = r7 }:endloop0
/// { p0 = cmp.gt(r4,#0) ; p1 = cmp.eq(r8,r3) }
/// { if (p0) jump:t one ; if (p1) jump:nt two }
/// { r0 = add(r0,#1) }
/// one:
/// { r9 = lsr(r3,#3) ; if (cmp.gtu(r9.new,#5)) jump:t two }
/// { r0 = add(r0,#2) }
/// two:
/// { memw(r2+#8) = r9 ; memw(r2+#12) = r0 }
/// { r10 = memw(r2+#8) ; r11 = memub(r2+#13) }
/// { memw(r2+#8) += r10 }
/// { memb(r2+#9) = setbit(#3) }
/// { r13:12 = memd(r2+#8) }
/// { r12 += add(r10,r11) ; memd(r2+#16) = r13:12 }
/// { r14 = memw(r2+#20) ; memw(r2+#20) = r14.new }
/// { jump start }
/// ```
pub(super) const FLOW: &[u32] = &[
    0x78004021, 0x00004800, 0x28022800, 0x7800400c, 0x28032804, 0x6920c029, 0x69004033, 0x9182c005,
    0x58530125, 0xf1648304, 0x7f008000, 0xa182c301, 0x69c0c048, 0xfb074667, 0x9b42c026, 0xb0088068,
    0x4042e703, 0x75444000, 0xf208c301, 0x5c005006, 0x5c00c10c, 0xb000c020, 0x8c034329, 0x2502e506,
    0xb000c040, 0xa1824902, 0xa182c003, 0x9182404a, 0x9122c1ab, 0x3e42c10a, 0x3f02c4e3, 0x91c2c02c,
    0xef0a4b2c, 0xa1c2cc02, 0x918240ae, 0xa1a2d205, 0x59ffffb8,
];

/// Predicated loads and stores in a hardware loop. Most of them only run in
/// some of its iterations.
///
/// ```text
/// start:
/// { r2 = ##0x10000 ; r1:0 = combine(#0,#1) }
/// { r7:6 = combine(#3,#5) ; memd(r2+#0) = r1:0 }
/// { loop0(body,#200) ; memw(r2+#8) = ##0x12345678 }
/// { r5:4 = combine(#0,#0) }
/// body:
/// { p0 = tstbit(r0,#0) ; r3 = and(r0,#12) }
/// { r8 = add(r0,r3) ; if (p0) r4 = memw(r2+r3<<#0) }
/// { r6 = add(r6,r4) ; if (!p0) r5 = memub(r2+#9) }
/// { p1 = cmp.gtu(r6,r8) ; r0 = add(r0,#3) ; if (p1.new) r7 = memw(r2+#4) }
/// { r9 = xor(r9,r5) ; if (!p1) memw(r2+#4) = r6 }
/// { r0 = add(r0,r7) ; if (p1) r9 = add(r9,#1) }:endloop0
/// { jump start }
/// ```
pub(super) const CONDITIONAL: &[u32] = &[
    0x00004400, 0x28023c20, 0x7c026066, 0xa1c2c000, 0x69064140, 0x01235159, 0x3c42c138, 0x7c00c004,
    0x85004000, 0x7600c183, 0xf3004308, 0x3082c304, 0xf3064406, 0x4522c125, 0xf2664801, 0xb0004060,
    0x4382c827, 0xf1694509, 0x4482c609, 0xf3008700, 0x7429c029, 0x59ffffd6,
];

/// Packets that write one register with opposite predicates.
///
/// ```text
/// start:
/// { r0 = ##0x20000 ; r5 = #0x4000 }
/// { loop0(body,#1000) ; r2 = #0 }
/// body:
/// { r4 = memw(r0++#4) }
/// { p0 = cmp.gt(r4,r5) ; if (p0.new) r2 = add(r2,#1) ; if (!p0.new) r2 = add(r2,#-1) }
/// { p1 = cmp.gt(r4,#0) ; if (p1.new) r3 = add(r4,#1) ; if (!p1.new) r3 = add(r4,#7) }
/// { p2 = cmp.gtu(r4,r2) ; if (!p2.new) r6 = add(r3,r6) ; if (p2.new) r6 = xor(r3,r6) }
/// { r7 = add(r7,r3) ; nop }:endloop0
/// { jump start }
/// ```
pub(super) const CHOICES: &[u32] = &[
    0x00004800, 0x78004000, 0x7840c005, 0x691f4050, 0x7800c002, 0x9b80c024, 0xf2444500, 0x74026022,
    0x7482ffe2, 0x75444001, 0x74246023, 0x74a4e0e3, 0xf2644202, 0xfb0366c6, 0xf963e646, 0xf3078307,
    0x7f00c000, 0x59ffffde,
];

/// Recursive calls, indirect calls and returns.
///
/// ```text
/// start:
/// { r29 = ##0x30000 ; r0 = #6 }
/// { call fact }
/// { r16 = add(r16,r0) ; r1 = add(pc,#0) }
/// { r17 = add(r17,#1) }
/// { r2 = and(r17,#3) }
/// { r3 = add(pc,#16) }
/// { r3 = addasl(r3,r2,#3) }
/// { callr r3 }
/// { jump start }
/// { r18 = add(r18,#1) }   { jumpr r31 }
/// { r18 = add(r18,#10) }  { jumpr r31 }
/// { r18 = add(r18,#20) }  { jumpr r31 }
/// { r18 = add(r18,#30) }  { jumpr r31 }
/// fact:
/// { allocframe(#8) }
/// { memw(r29+#0) = r0 ; p0 = cmp.gt(r0,#1) }
/// { if (!p0) jump:nt done ; r1 = r0 }
/// { r0 = add(r0,#-1) ; call fact }
/// { r1 = memw(r29+#0) }
/// { r0 = mpyi(r0,r1) }
/// done:
/// { dealloc_return }
/// ```
pub(super) const CALLS: &[u32] = &[
    0x00004c00, 0x7800401d, 0x7800c0c0, 0x5a00c022, 0x6a494001, 0xf310c010, 0xb011c031, 0x7611c062,
    0x6a49c803, 0xc402c363, 0x50a3c000, 0x59ffffea, 0xb012c032, 0x529fc000, 0xb012c152, 0x529fc000,
    0xb012c292, 0x529fc000, 0xb012c3d2, 0x529fc000, 0xa09dc001, 0x75404020, 0xa19dc000, 0x5c20400c,
    0x7060c001, 0x5bff7ff6, 0xbfe0ffe0, 0x919dc001, 0xed00c100, 0x961ec01e,
];

/// Scalar floating point with values that stay normal. Every pass rounds
/// some of them.
///
/// ```text
/// start:
/// { r16 = ##0x10000 ; r17 = ##0x3f000000 }
/// { r18 = ##0x3f8ccccd ; r5:4 = combine(#0,#0) }
/// { r7 = ##0x3dcccccd ; r6 = #0 }
/// { r9 = ##0x3fb99999 ; r8 = ##0x9999999a }
/// { r11 = ##0x3ff00000 ; r10 = #0 }
/// { r19 = #0 ; loop0(inner,#1000) }
/// inner:
/// { r2 = convert_w2sf(r19) ; r19 = add(r19,#3) }
/// { r3 = sfmpy(r2,r7) ; r5 = sfadd(r4,r18) }
/// { r4 = sfmpy(r5,r17) ; r12 = r4 }
/// { r4 += sfmpy(r3,r7) ; r13 = sfsub(r3,r12) }
/// { p0 = sfcmp.gt(r13,r4) ; r14 = convert_sf2w(r13):chop }
/// { if (p0) r6 = add(r6,r14) ; r11:10 = dfadd(r11:10,r9:8) }
/// { r4 -= sfmpy(r13,r7) ; r15 = sfmax(r13,r18) }
/// { r19 = and(r19,#0xff) ; r4 = sfmpy(r4,r17) }:endloop0
/// { jump start }
/// ```
pub(super) const FLOATS: &[u32] = &[
    0x00004400, 0x78004010, 0x03f04000, 0x7800c011, 0x03f87333, 0x28da3c02, 0x03dc7333, 0x28d72806,
    0x03fb6666, 0x78004329, 0x09996666, 0x7800c348, 0x03ff4000, 0x7800400b, 0x7800c00a, 0x691f4050,
    0x7800c013, 0x8b534002, 0xb013c073, 0xeb424703, 0xeb04d205, 0xeb455104, 0x7064c00c, 0xef034784,
    0xeb03cc2d, 0xc7ed4480, 0x8b8dc02e, 0xe80a486a, 0xfb06ce06, 0xeb8d520f, 0xef0dc7a4, 0xeb449104,
    0x7613dff3, 0x59ffffbe,
];

/// Changes the immediate of the packet behind the store, and stores to a
/// word beside the code.
///
/// ```text
/// { r1 = add(pc,#28) ; r5 = #0 }
/// loop:
/// { r4 = memw(r1+#0) ; r6 = #0 }
/// { r4 = togglebit(r4,#5) ; r7 = add(r7,#1) }
/// { memw(r1+#0) = r4 ; r8 = and(r7,#15) }
/// patch:
/// { r0 = #1 ; r9 = add(r9,r7) }
/// { r5 = add(r5,r0) ; if (cmp.gtu(r8.new,#4)) jump:nt loop ; r8 = r8 }
/// { icinva(r1) }
/// { isync }
/// { memw(r1+#44) = r5 ; r10 = r5 }
/// { r11 = memw(r1+#44) }
/// { jump loop }
/// ```
pub(super) const PATCH: &[u32] = &[
    0x6a494e01, 0x7800c005, 0x48060014, 0x8cc44544, 0xb007c027, 0x760741e8, 0xa181c400, 0x78004020,
    0xf309c709, 0xf3054005, 0x70684008, 0x2532c4f2, 0x56c1c000, 0x57c0c002, 0x7065400a, 0xa181c50b,
    0x9181c16b, 0x59ffffe2, 0x00000000,
];

/// Load-locked and store-conditional pairs with other stores between them.
///
/// ```text
/// start:
/// { r2 = ##0x20000 ; r5 = #0 }
/// { r3 = ##0x20008 ; loop0(loop,#50) }
/// loop:
/// { r1 = memw_locked(r2) }
/// { r1 = add(r1,#1) ; r6 = add(r6,#1) }
/// { memw_locked(r2,p0) = r1 }
/// { if (!p0) jump loop ; memw(r2+#16) = r6 }
/// { r9:8 = memd_locked(r3) }
/// { r7 = memw(r2+#4) }
/// { memw(r2+#4) = r6 }
/// { memw(r3+#0) = r7 }
/// { r8 = add(r8,r7) ; memb(r2+#24) = r6 }
/// { memd_locked(r3,p1) = r9:8 }
/// { if (p1) r5 = add(r5,#1) ; memh(r2+#28) = r5 }:endloop0
/// { jump start }
/// ```
pub(super) const LOCKED: &[u32] = &[
    0x00004800, 0x28022805, 0x6901409a, 0x00004800, 0x7800c103, 0x9202c001, 0x31113166, 0xa0a2c100,
    0x5cff60fa, 0xa182c604, 0x9203d008, 0x9182c027, 0xa182c601, 0xa183c700, 0xf3084708, 0xa102c618,
    0xa0e3c801, 0x74258025, 0xa142c50e, 0x59ffffda,
];

/// An atomic addition, and a compare and exchange that every second pair of
/// iterations gives up behind its load-locked.
///
/// ```text
/// start:
/// { r2 = ##0x20000 ; r3 = ##0x20108 }
/// { r4 = add(r4,#1) ; r13:12 = memd(r3+#0) }
/// add:
/// { r5 = memw_locked(r2) }
/// { r5 = add(r5,r4) ; memw(r3+#16) = r5 }
/// { memw_locked(r2,p0) = r5 }
/// { if (!p0) jump:nt add }
/// exchange:
/// { r7:6 = memd_locked(r3) }
/// { p1 = cmp.eq(r7:6,r13:12) ; r9:8 = combine(r5,r4) }
/// { if (!p1.new) jump:nt other ; p1 = tstbit(r4,#1) }
/// { memd_locked(r3,p2) = r9:8 }
/// { if (!p2) jump:nt exchange ; r10 = add(r10,#1) }
/// other:
/// { r11 = memw(r2+#0) ; memw(r2+#64) = r10 }
/// { r14 = add(r14,r11) ; r15 = xor(r15,r6) }
/// { jump start }
/// ```
pub(super) const ATOMICS: &[u32] = &[
    0x00004800, 0x78004002, 0x00004804, 0x7800c103, 0xb0044024, 0x91c3c00c, 0x9202c005, 0x78450435,
    0xa0a2c500, 0x5cffe0fa, 0x9203d006, 0xd2864c01, 0xf505c408, 0x85044101, 0x5c20c90a, 0xa0e3c802,
    0x5cff62f4, 0xb00ac02a, 0x9182400b, 0xa182ca10, 0xf30e4b0e, 0xf16fc60f, 0x59ffffd4,
];

/// Locked accesses through the pages at 4 MiB and 4 MiB + 4 KiB. The program
/// expects the same memory at both.
///
/// ```text
/// { r2 = ##0x400010 ; r3 = ##0x401010 }
/// loop:
/// { r4 = memw_locked(r2) }
/// { r4 = add(r4,#1) ; r5 = add(r5,#1) }
/// { p0 = bitsclr(r5,#7) }
/// { if (p0) memb(r3+#3) = r5 }
/// { memw_locked(r2,p1) = r4 }
/// { if (p1) r6 = add(r6,#1) ; memw(r3+#8) = r4 }
/// { r7 = memw_locked(r3) }
/// { memw_locked(r2,p2) = r7 }
/// { if (p2) r8 = add(r8,#1) ; r9 = memw(r3+#0) }
/// { r10 = memw_locked(r2) ; r11 = add(r11,r9) }
/// { jump loop }
/// ```
pub(super) const ALIASES: &[u32] = &[
    0x00044000, 0x78004202, 0x00044040, 0x7800c203, 0x9202c004, 0x31443155, 0x8585c700, 0x4003c518,
    0xa0a2c401, 0x74264026, 0xa183c402, 0x9203c007, 0xa0a2c702, 0x74484028, 0x9183c009, 0xf30b490b,
    0x9202c00a, 0x59ffffe6,
];

/// Writes of USR that select a rounding mode and clear the inexact flag. One
/// of 64 also lets the user packet counter run or stop.
///
/// ```text
/// start:
/// { r0 = usr ; r1 = #3 }
/// { r2 = ##0x3f800001 ; r3 = ##0x33800001 }
/// { r4 = and(r5,#3) ; r5 = add(r5,#1) }
/// { r0 = insert(r4,#2,#22) }
/// { usr = r0 ; r6 = r7 }
/// { r7 = sfadd(r2,r3) ; r8 = add(r8,r6) }
/// { r9 = usr ; r10 = add(r10,r7) }
/// { r0 = clrbit(r9,#5) ; r11 = and(r5,#63) }
/// { p0 = cmp.eq(r11,#0) ; usr = r0 }
/// { if (!p0) jump:t start ; r12 = add(r12,r9) }
/// { r0 = togglebit(r9,#10) }
/// { usr = r0 }
/// { jump start }
/// ```
pub(super) const STATUS: &[u32] = &[
    0x6a084000, 0x7800c061, 0x03f84000, 0x78004022, 0x03384000, 0x7800c023, 0x76054064, 0xb005c025,
    0x8f44c2c0, 0x62204008, 0x7067c006, 0xeb024307, 0xf308c608, 0x6a084009, 0xf30ac70a, 0x8cc94520,
    0x7605c7eb, 0x62204008, 0x750bc000, 0x5cff70da, 0xf30cc90c, 0x8cc9ca40, 0x6220c008, 0x59ffffd2,
];

/// Accesses to the serial port at 0xf000_0000 between plain ones.
///
/// ```text
/// start:
/// { r2 = ##0x20000 ; loop0(loop,#40) }
/// { r3 = ##0xf0000000 ; r4 = ##0x20002 }
/// loop:
/// { r5 = memw(r2++#4) ; r6 = add(r6,#1) }
/// { r7 = and(r6,#7) ; r8 = add(r8,r5) }
/// { p0 = cmp.eq(r7,#3) ; p1 = cmp.eq(r7,#5) }
/// { if (p0) r9 = memw(r3+#4) ; r10 = r6 }
/// { r11 = add(r9,r10) ; if (p1) memw(r3+#0) = r8 }
/// { if (p1) memb(r3+#5) = r8 ; memw(r2+#256) = r11 }
/// { if (p0) r12 = memb(r3+#1) ; r13 = memw(r2+#252) }:endloop0
/// { jump start }
/// ```
pub(super) const DEVICE: &[u32] = &[
    0x69014158, 0x00004800, 0x7800c002, 0x0f004000, 0x78004003, 0x00004800, 0x7800c044, 0xb0064026,
    0x9b82c025, 0x760640e7, 0xf308c508, 0x75074060, 0x7507c0a1, 0x7066400a, 0x4183c029, 0xf3094a0b,
    0x4083c801, 0x40034829, 0xa182cb40, 0x4103802c, 0x9182c7ed, 0x59ffffd6,
];

/// Two stores in a packet, of which the second reaches the end of a RAM of
/// 2 MiB after 255 iterations.
///
/// ```text
/// { r2 = ##0x1ffc00 ; r1 = ##2000 }
/// { loop0(loop,r1) }
/// loop:
/// { r3 = memw(r2+#0) ; r4 = add(r4,#1) }
/// { memw(r2+#0) = r4 ; r5 = add(r5,r3) }
/// { r2 = add(r2,#4) ; memd(r2+#-1024) = r5:4 ; memw(r2+#4) = r5 }:endloop0
/// { r6 = #1 }
/// ```
pub(super) const END_OF_RAM: &[u32] = &[
    0x00017ff0, 0x78004002, 0x0000401f, 0x7800c201, 0x6001c008, 0x51440023, 0x78350024, 0xb0028082,
    0xa7c26480, 0xa182c501, 0x7800c026,
];

/// Every class of vector instructions, with forwarded and predicated stores.
///
/// ```text
/// start:
/// { r2 = ##0x20000 ; r3 = ##0x23000 ; r4 = #3 }
/// { r5 = ##0x01030105 ; r6 = ##0x22010 }
/// { loop0(loop,#24) ; q3 = vsetq(r5) }
/// loop:
/// { v0 = vmem(r2++#1) ; v16.w = vadd(v16.w,v17.w) }
/// { v1.cur = vmem(r2+#0) ; v3:2.h = vsub(v1.ub,v0.ub) }
/// { v5:4 = vshuff(v1,v0,r4) ; q0 = vcmp.gt(v1.b,v0.b) }
/// { v7:6 = vdeal(v3,v2,r5) ; q1 = or(q0,q3) }
/// { v8.b = vlut32(v0.b,v1.b,r4) ; if (q1) v9.b += v4.b }
/// { v11:10.w = vmpy(v0.h,v1.h) ; v12 = vror(v5,r4) }
/// { v13.h = vmpy(v0.h,r5.h):<<1:rnd:sat ; v14.uw = vlsr(v11.uw,r4) }
/// { v15.w = vinsert(r5) }
/// { r7 = vextract(v14,r4) }
/// { if (q0) vmem(r3+#1) = v8 ; r5 = add(r5,r7) }
/// { vmemu(r6++#1) = v6 }
/// { v17 = vmemu(r6+#-1) }
/// { v18.h = vpacke(v13.w,v12.w) }
/// { v19.w = vabs(v18.w) ; vmem(r3++#2) = v19.new }
/// { v20 = vdelta(v19,v16) ; v21.uh = vabsdiff(v19.h,v16.h) }
/// { v22.w = vmpyie(v20.w,v21.uh) ; r5 = togglebit(r5,#9) }
/// { q3 = vand(v22,r5) ; v17 = v22 }:endloop0
/// { jump start }
/// ```
pub(super) const VECTORS: &[u32] = &[
    0x000048c0, 0x78004003, 0x00004800, 0x28022834, 0x00104c04, 0x780040a5, 0x00004880, 0x7800c206,
    0x690040d0, 0x19a5c047, 0x1c515010, 0x2902c100, 0x1ca041a2, 0x2802c021, 0x1b046164, 0x1f80c110,
    0x1b156386, 0x1ec3c005, 0x1b0c6028, 0x1e41e409, 0x1c0140ea, 0x1964c52c, 0x1945404d, 0x1984cb2e,
    0x19a5e02f, 0x9204ce27, 0xf3054705, 0x2883c108, 0x2926c1e6, 0x2806e7f1, 0x1fcccd72, 0x1e005253,
    0x2923c222, 0x1cd05335, 0x1f30d334, 0x8cc54945, 0x1fd5d416, 0x19a5964b, 0x1e03f6f1, 0x59ffffb2,
];

/// A user program of the virtual machine that touches 64 pages in turn.
///
/// ```text
/// { r0 = ##0x1800 }  { trap1(#2) }                // vmsetvec
/// { r0 = add(pc,#24) ; r1 = ##0x80000000 }
/// { r2 = #0 ; r3 = #0 }
/// { trap1(#21) }  { trap1(#1) }                   // vmsetregs, vmrte
/// { r10 = ##0x400000 ; r12 = #0 }
/// loop:
/// { r11 = memw(r10+#0) ; r12 = add(r12,#1) }
/// { r11 = add(r11,r12) ; memw(r10+#4) = r11 }
/// { r14 = add(r14,r11) ; memh(r10+#12) = r12 ; memw(r10+#8) = r14 }
/// { r10 = add(r10,##0x804) }
/// { r13 = and(r12,#127) ; r15 = xor(r15,r14) }
/// { p0 = cmp.eq(r13,#0) ; if (p0.new) r10 = ##0x400000 }
/// { jump loop }
/// ```
pub(super) const PAGED_USER: &[u32] = &[
    0x00004060, 0x7800c000, 0x5480c008, 0x6a494c00, 0x08004000, 0x7800c001, 0x28022803, 0x5480c214,
    0x5480c004, 0x00044000, 0x7800400a, 0x7800c00c, 0xb00c402c, 0x918ac00b, 0xf30b4c0b, 0xa18acb01,
    0xf30e4b0e, 0xa14a4c06, 0xa18ace02, 0x00004020, 0xb00ac08a, 0x760c4fed, 0xf16fce0f, 0x750d4000,
    0x00044000, 0x7e00e00a, 0x59ffffe4,
];

/// Event vectors for [`PAGED_USER`], at 0x1800. The handler maps the page
/// of the fault through the table at 0x9000 and unmaps another one.
///
/// ```text
/// .org 8
/// { jump fault }
/// fault:
/// { trap1(#22) }                                  // vmgetregs
/// { r4 = ##0x9000 ; r5 = extractu(r3,#10,#12) }
/// { r6 = asl(r5,#12) ; r20 = add(r20,#1) }
/// { r6 = or(r6,##0x100fe0) ; r21 = add(r21,r0) }
/// { memw(r4+r5<<#2) = r6 }
/// { r7 = add(r5,#57) ; r6 = #0 }
/// { r7 = and(r7,#63) ; r8 = r3 }
/// { memw(r4+r7<<#2) = r6 }
/// { trap1(#1) }
/// ```
pub(super) const PAGER: &[u32] = &[
    0x5480c004, 0x5480c004, 0x5800c002, 0x5480c218, 0x8d234a85, 0x00004240, 0x7800c004, 0x8c054c46,
    0xb014c034, 0x0001403f, 0x76864406, 0xf315c015, 0x3b84e506, 0xb0054727, 0x7800c006, 0x760747e7,
    0x7063c008, 0x3b84e706, 0x5480c004,
];

/// A user program over 16 pages at 4 MiB, which passes a sum to its kernel in
/// every iteration.
///
/// ```text
/// { r0 = ##0x1800 }  { trap1(#2) }                // vmsetvec
/// { r0 = add(pc,#24) ; r1 = ##0x80000000 }
/// { r2 = #0 ; r3 = #0 }
/// { trap1(#21) }  { trap1(#1) }                   // vmsetregs, vmrte
/// { r10 = ##0x400000 ; r12 = #0 }
/// outer:
/// { r9 = r10 ; loop0(inner,#16) }
/// inner:
/// { r11 = memw(r9+#0) ; r12 = add(r12,#1) }
/// { r11 = add(r11,r12) ; memw(r9+#4) = r11 }
/// { r9 = add(r9,##0x1004) ; r13 = xor(r13,r11) }:endloop0
/// { r0 = r13 ; r1 = r12 }
/// { trap0(#1) }
/// { r14 = add(r14,r0) ; jump outer }
/// ```
pub(super) const SYSTEM_CALLS: &[u32] = &[
    0x00004060, 0x7800c000, 0x5480c008, 0x6a494c00, 0x08004000, 0x7800c001, 0x28022803, 0x5480c214,
    0x5480c004, 0x00044000, 0x7800400a, 0x7800c00c, 0x69004090, 0x706ac009, 0xb00c402c, 0x9189c00b,
    0xf30b4c0b, 0xa189cb01, 0x00008040, 0xb0094089, 0xf16dcb0d, 0x706d4000, 0x706cc001, 0x5400c004,
    0xf30e400e, 0x59ffffe8,
];

/// Event vectors for [`SYSTEM_CALLS`], at 0x1800. The kernel works on 16
/// pages of its own at 2 MiB.
///
/// ```text
/// .org 0x14
/// { jump service }
/// service:
/// { r20 = ##0x200000 ; r21 = add(r21,#1) }
/// { r22 = r0 ; loop0(entry,#16) }
/// entry:
/// { r23 = memw(r20+#0) ; r24 = memw(r20+#8) }
/// { r22 = add(r22,r23) ; r24 = xor(r24,r1) }
/// { memw(r20+#4) = r22 ; memw(r20+#8) = r24 }
/// { r20 = add(r20,##0x1004) }:endloop0
/// { r0 = xor(r22,r24) }
/// { trap1(#1) }
/// ```
pub(super) const SERVICE: &[u32] = &[
    0x5480c004, 0x5480c004, 0x5480c004, 0x5480c004, 0x5480c004, 0x5800c002, 0x00024000, 0x280c31dd,
    0x69004090, 0x7060c016, 0x91944017, 0x9194c058, 0xf3165716, 0xf178c118, 0xa1945601, 0xa194d802,
    0x00008040, 0xb014c094, 0xf176d800, 0x5480c004,
];

/// Start of the first of two user programs, and the programs themselves in 12
/// words each. Both run at 0x410000 over 16 pages at 4 MiB. They only differ
/// in the addition, which is a subtraction in the second one.
///
/// ```text
/// { r0 = ##0x1800 }  { trap1(#2) }                // vmsetvec
/// { r0 = ##0x410000 ; r1 = ##0x80000000 }
/// { r2 = #0 ; r3 = #0 }  { trap1(#21) }           // vmsetregs
/// { r20 = ##0x8000 }  { trap1(#1) }               // vmrte
/// start:
/// { r9 = ##0x400000 ; loop0(inner,#16) }
/// inner:
/// { r11 = memw(r9+#0) ; r12 = add(r12,#1) }
/// { r11 = add(r11,r12) ; memw(r9+#4) = r11 }
/// { r9 = add(r9,##0x1004) ; r13 = xor(r13,r11) }:endloop0
/// { trap0(#1) }
/// { jump start }
/// ```
pub(super) const PROCESSES: &[u32] = &[
    0x00004060, 0x7800c000, 0x5480c008, 0x00044400, 0x78004000, 0x08004000, 0x7800c001, 0x28022803,
    0x5480c214, 0x00004200, 0x7800c014, 0x5480c004, 0x69004098, 0x00044000, 0x7800c009, 0xb00c402c,
    0x9189c00b, 0xf30b4c0b, 0xa189cb01, 0x00008040, 0xb0094089, 0xf16dcb0d, 0x5400c004, 0x59ffffea,
    0x69004098, 0x00044000, 0x7800c009, 0xb00c402c, 0x9189c00b, 0xf32c4b0b, 0xa189cb01, 0x00008040,
    0xb0094089, 0xf16dcb0d, 0x5400c004, 0x59ffffea,
];

/// Event vectors for [`PROCESSES`], at 0x1800. The kernel continues with the
/// other program, and moves one of the first program's pages in every eighth
/// call.
///
/// ```text
/// .org 0x14
/// { jump service }
/// service:
/// { r20 = togglebit(r20,#13) ; r21 = add(r21,#1) }
/// { r0 = r20 ; r1 = #1 }  { trap1(#11) }          // vmnewmap
/// { r2 = and(r21,#7) }
/// { p0 = cmp.eq(r2,#0) ; if (!p0.new) jump:t done ; r3 = ##0x900c }
/// { r4 = memw(r3+#0) }
/// { r4 = togglebit(r4,#17) }
/// { memw(r3+#0) = r4 }
/// done:
/// { trap1(#1) }
/// ```
pub(super) const SCHEDULER: &[u32] = &[
    0x5480c004, 0x5480c004, 0x5480c004, 0x5480c004, 0x5480c004, 0x5800c002, 0x8cd44d54, 0xb015c035,
    0x281130c0, 0x5480c10c, 0x7615c0e2, 0x1042600c, 0x00004240, 0x7800c183, 0x9183c004, 0x8cc4d144,
    0xa183c400, 0x5480c004,
];

/// Stores and a memory operation at 4 MiB, on a page that only permits
/// stores.
///
/// ```text
/// { r0 = ##0x1800 }  { trap1(#2) }                // vmsetvec
/// { r10 = ##0x400000 ; r12 = #0 }
/// loop:
/// { memw(r10+#4) = r12 ; r12 = add(r12,#1) }
/// { memw(r10+#8) += r12 }
/// { r13 = add(r13,#1) ; memw(r10+#12) = r13 }
/// { jump loop }
/// ```
pub(super) const WRITE_ONLY: &[u32] = &[
    0x00004060, 0x7800c000, 0x5480c008, 0x00044000, 0x7800400a, 0x7800c00c, 0xb00c402c, 0xa18acc01,
    0x3e4ac10c, 0xb00d402d, 0xa18acd03, 0x59fffff6,
];

/// Event vectors for [`WRITE_ONLY`], at 0x1800. The handler skips the packet
/// of one word that faults, and adds up the addresses.
///
/// ```text
/// { jump fault }  { jump fault }  { jump fault }
/// fault:
/// { trap1(#22) }                                  // vmgetregs
/// { r20 = add(r20,#1) ; r21 = add(r21,r3) }
/// { r0 = add(r0,#4) }
/// { trap1(#21) }  { trap1(#1) }                   // vmsetregs, vmrte
/// ```
pub(super) const SKIP: &[u32] = &[
    0x5800c006, 0x5800c004, 0x5800c002, 0x5480c218, 0x31cc383d, 0xb000c080, 0x5480c214, 0x5480c004,
];

/// A loop with a periodic timer interrupt, on the bootstrap map.
///
/// ```text
/// { r0 = ##0x1800 }  { trap1(#2) }                // vmsetvec
/// { r0 = #3 ; r1 = #3 ; r2 = #0 }  { trap1(#5) }  // vmintop(locen, 3)
/// { r4 = ##0xab000000 ; r5 = #2 }
/// { r6 = #3 }
/// { memw(r4+#0) = r5 }
/// { memw(r4+#8) = r6 }
/// { r0 = #1 }  { trap1(#3) }                      // vmsetie
/// { r13 = ##0x20000 }
/// loop:
/// { r10 = add(r10,#1) ; r11 = memw(r13+#0) }
/// { r12 = xor(r12,r11) ; r14 = and(r10,#1023) }
/// { memw(r13+#0) = r10 }
/// { if (cmp.eq(r14.new,#0)) jump:nt extra ; r14 = and(r10,#511) }
/// { jump loop }
/// extra:
/// { r15 = add(r15,#1) }
/// { jump loop }
/// ```
pub(super) const INTERRUPTED: &[u32] = &[
    0x00004060, 0x7800c000, 0x5480c008, 0x78004061, 0x28302802, 0x5480c014, 0x0ab04000, 0x28042825,
    0x7800c066, 0xa184c500, 0xa184c602, 0x7800c020, 0x5480c00c, 0x00004800, 0x7800c00d, 0xb00a402a,
    0x918dc00b, 0xf16c4b0c, 0x0000400f, 0x760ac7ee, 0xa18dca00, 0x760a7fee, 0x2402c006, 0x59fffff0,
    0xb00fc02f, 0x59ffffec,
];

/// Event vectors for [`INTERRUPTED`], at 0x1800. The handler adds up the
/// interrupted addresses and the time stamps.
///
/// ```text
/// .org 0x1c
/// { jump tick }
/// tick:
/// { trap1(#22) }                                  // vmgetregs
/// { r20 = add(r20,#1) ; r21 = add(r21,r0) }
/// { r0 = #1 ; r1 = #3 ; r2 = #0 }  { trap1(#5) }  // vmintop(globen, 3)
/// { trap1(#14) }                                  // vmgettime
/// { r23:22 = add(r23:22,r1:0) }
/// { trap1(#1) }
/// ```
pub(super) const TICK: &[u32] = &[
    0x5480c004, 0x5480c004, 0x5480c004, 0x5480c004, 0x5480c004, 0x5480c004, 0x5480c004, 0x5800c002,
    0x5480c218, 0x31cc380d, 0x78004061, 0x28102802, 0x5480c014, 0x5480c118, 0xd316c0f6, 0x5480c004,
];

/// Sections without interrupts that save and restore the interrupt enable and
/// use the event registers, with a periodic timer interrupt. PKTCOUNT counts
/// the packets.
///
/// ```text
/// { r0 = ##0x1800 }  { trap1(#2) }                // vmsetvec
/// { r0 = #3 ; r1 = #3 ; r2 = #0 }  { trap1(#5) }  // vmintop(locen, 3)
/// { r4 = ##0xab000000 ; r5 = #2 }
/// { r6 = #3 }
/// { memw(r4+#0) = r5 }
/// { memw(r4+#8) = r6 }
/// { r7 = usr }
/// { r7 = setbit(r7,#11) }                         // USR.PCGME
/// { usr = r7 }
/// { r0 = #1 }  { trap1(#3) }                      // vmsetie
/// { r13 = ##0x20000 }
/// loop:
/// { r0 = #0 ; r12 = add(r12,#1) }
/// { trap1(#3) }
/// { r4 = r0 ; r5 = memw(r13+#0) }
/// { r5 = add(r5,#1) ; r19 = add(r19,r4) }
/// { memw(r13+#0) = r5
///   r1:0 = combine(r4,r5) ; r3:2 = combine(r13,r12) }
/// { trap1(#21) }                                  // vmsetregs
/// { r1:0 = #0 ; r3:2 = #0 }
/// { trap1(#22) }                                  // vmgetregs
/// { r18 = add(r18,r0) ; r17 = add(r17,r3) ; r10 = xor(r10,r2) }
/// { trap1(#4) }                                   // vmgetie
/// { r16 = add(r16,r0) ; r0 = r4 }
/// { trap1(#3) }
/// { r14 = add(r14,r0) }
/// { jump loop }
/// ```
pub(super) const CRITICAL: &[u32] = &[
    0x00004060, 0x7800c000, 0x5480c008, 0x78004061, 0x28302802, 0x5480c014, 0x0ab04000, 0x28042825,
    0x7800c066, 0xa184c500, 0xa184c602, 0x6a08c007, 0x8cc7cb07, 0x6227c008, 0x7800c020, 0x5480c00c,
    0x00004800, 0x7800c00d, 0x78004000, 0xb00cc02c, 0x5480c00c, 0x70604004, 0x918dc005, 0x3155384b,
    0xf5044500, 0xf50d4c02, 0xa18dc500, 0x5480c214, 0x3c003c01, 0x5480c218, 0xf16a420a, 0x380a3839,
    0x5480c010, 0x30403808, 0x5480c00c, 0xf30ec00e, 0x59ffffdc,
];
/// Word of [`CRITICAL`] that sets USR.PCGME.
pub(super) const COUNT_GUEST: usize = 12;

/// Event vectors for [`CRITICAL`], at 0x1800. The handler preserves the
/// registers of the program.
///
/// ```text
/// .org 0x1c
/// { jump tick }
/// tick:
/// { r25:24 = combine(r1,r0) ; r27:26 = combine(r3,r2) }
/// { trap1(#22) }                                  // vmgetregs
/// { r20 = add(r20,#1) ; r21 = add(r21,r0) ; r22 = add(r22,r1) }
/// { r0 = #1 ; r1 = #3 ; r2 = #0 }  { trap1(#5) }  // vmintop(globen, 3)
/// { r1:0 = combine(r25,r24) ; r3:2 = combine(r27,r26) }
/// { trap1(#1) }                                   // vmrte
/// ```
pub(super) const SAVED_TICK: &[u32] = &[
    0x7f00c000, 0x7f00c000, 0x7f00c000, 0x7f00c000, 0x7f00c000, 0x7f00c000, 0x7f00c000, 0x5800c002,
    0xf5014018, 0xf503c21a, 0x5480c218, 0xf3154015, 0x31cc381e, 0x78004061, 0x28102802, 0x5480c014,
    0xf5195800, 0xf51bda02, 0x5480c004,
];

/// A Monitor that maps itself and the timer, and a user program over 32 KiB
/// at 4 MiB. Its pages have no translation at first. The program changes one
/// of its instructions now and then, and makes the change visible later.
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
/// { r0 = #0x57 }
/// { syscfg = r0 }
/// { isync }
/// { r4 = ##0xfc910200 ; r5 = #4 }
/// { memw(r4+#0) = r5 }                            // interrupt 2 of the L2VIC
/// { r4 = ##0xfc921028 ; r5 = #29 }
/// { memw(r4+#0) = r5 ; r5 = #1 }
/// { memw(r4+#4) = r5 }                            // timer after 29 ticks
/// { r0 = ##0xa0870000 ; r1 = add(pc,#24) }
/// { ssr = r0 }
/// { elr = r1 }
/// { rte }
/// { r10 = ##0x400000 }
/// { r11 = ##0x20000 ; r12 = #0 }
/// outer:
/// { loop0(inner,#24) ; r13 = r10 }
/// inner:
/// { r14 = memw(r13+#0) ; r15 = add(r15,#1) }
/// { r14 = add(r14,r15) ; memw(r13+#4) = r14 }
/// { r16 = xor(r16,r14) ; r13 = add(r13,#0x2a0) }:endloop0
/// { v0 = vmem(r11+#0) ; r12 = add(r12,#1) }
/// { v1.w = vadd(v0.w,v1.w) }
/// { vmem(r11+#1) = v1 ; r17 = upcyclelo }
/// patch:
/// { r16 = add(r16,#3) }
/// { p0 = bitsclr(r12,#7) }
/// { if (!p0) jump:t skip }
/// { r0 = add(pc,#-12) }
/// { r1 = memw(r0+#0) }
/// { r1 = togglebit(r1,#5) }
/// { memw(r0+#0) = r1 }
/// { p0 = bitsclr(r12,#15) }
/// { if (!p0) jump:t skip }
/// { icinva(r0) }
/// { isync }
/// { trap0(#1) }
/// skip:
/// { r10 = togglebit(r10,#14) }
/// { jump outer }
/// ```
pub(super) const MONITOR: &[u32] = &[
    0x00004060, 0x7800c000, 0x6700c010, 0x0c004000, 0x7c004000, 0x7800c002, 0x0f704000, 0x7800c400,
    0x6c00c200, 0x0c007f24, 0x28012812, 0x06417e48, 0x7800c200, 0x6c00c200, 0x7800cae0, 0x6700c012,
    0x57c0c002, 0x0fc94408, 0x28042845, 0xa184c500, 0x0fc94840, 0x2a8429d5, 0x68150045, 0xa184c501,
    0x6a494c01, 0x0a085c00, 0x7800c000, 0x6700c006, 0x6701c003, 0x57e0c000, 0x00044000, 0x7800c00a,
    0x00004800, 0x7800400b, 0x7800c00c, 0x690040d0, 0x706ac00d, 0xb00f402f, 0x918dc00e, 0xf30e4f0e,
    0xa18dce01, 0xf1708e10, 0xb02dd40d, 0xb00c402c, 0x280bc000, 0x1c41c001, 0x6a0e4011, 0x282bc101,
    0xb010c070, 0x858cc700, 0x5c20d016, 0x0fff7fff, 0x6a49da00, 0x9180c001, 0x8cc1c541, 0xa180c100,
    0x858ccf00, 0x5c20d008, 0x56c0c000, 0x57c0c002, 0x5400c004, 0x8ccace4a, 0x59ffffca,
];

/// Event vectors for [`MONITOR`], at 0x1800. A miss replaces one of eight
/// TLB entries, a trap changes the address space and the vector context, and
/// the timer interrupt adds up the interrupted addresses.
///
/// ```text
/// .org 0x18
/// { jump miss }
/// .org 0x20
/// { jump trap }
/// .org 0x48
/// { jump tick }
/// miss:
/// { r20 = badva ; r22 = add(r22,#1) }
/// { r21 = lsr(r20,#12) ; r24 = and(r22,#7) }
/// { r25 = ssr }
/// { r23 = and(r21,#15) ; r25 = extractu(r25,#7,#8) }
/// { r21 |= asl(r25,#20) }
/// { r21 = setbit(r21,#31) ; r23 = asl(r23,#1) }
/// { r20 = add(r23,##0x77000061) ; r24 = add(r24,#8) }
/// { tlbw(r21:20,r24) }
/// { rte }
/// trap:
/// { r25 = ssr ; r18 = add(r18,#1) }
/// { r25 = togglebit(r25,#8) }                     // address space
/// { r25 = togglebit(r25,#27) }                    // vector context
/// { ssr = r25 }
/// { rte }
/// tick:
/// { r26 = ##0xfc921028 ; r27 = #29 }
/// { memw(r26+#0) = r27 ; r19 = add(r19,#1) }
/// { r26 = pcyclelo }
/// { r9 = xor(r9,r26) ; r27 = #4 }
/// { r26 = elr }
/// { r8 = add(r8,r26) }
/// { ciad(r27) }
/// { rte }
/// ```
pub(super) const MONITOR_EVENTS: &[u32] = &[
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x5800c01a, 0x00000000,
    0x5800c034, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x5800c02c, 0x6e894014, 0xb016c036, 0x8c144c35, 0x7616c0f8, 0x6e86c019,
    0x8d394719, 0x7615c1f7, 0x8e59d4d5, 0x8cd55f15, 0x8c17c157, 0x07704001, 0xb0174434, 0xb018c118,
    0x6c14d800, 0x57e0c000, 0x6e864019, 0xb012c032, 0x8cd9c859, 0x8cd9db59, 0x6719c006, 0x57e0c000,
    0x0fc94840, 0x7800451a, 0x7800c3bb, 0xb0134033, 0xa19adb00, 0x6e9ec01a, 0xf1695a09, 0x7800c09b,
    0x6e83c01a, 0xf308da08, 0x641bc060, 0x57e0c000,
];
