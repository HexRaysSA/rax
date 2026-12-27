//! A Monitor that moves windows of its address space with one entry of the
//! translation buffer.
use super::runs::{Machine, Mode, Program, compare_with, share};
use super::streams::configure;
use super::*;

/// R0 counts the moves of a window with data, which R10 points to, and R13
/// depends on the code in the window at R16. That one moves when R0 has no
/// bits in common with R15.
///
/// ```text
/// outer:
/// { r0 = add(r0,#1) }
/// { p0 = bitsclr(r0,r15) }
/// { if (!p0) jump:t data }
/// { r1 = extractu(r0,#1,#3) ; r7 = r14 }
/// { r1 = add(r1,#10) ; r2 = #6 }
/// { r6 = addasl(r8,r1,#1) }
/// { tlbw(r7:6,r2) }
/// data:
/// { r1 = extractu(r0,#4,#0) ; r7 = r9 }
/// { r1 = add(r1,#0x20) ; r2 = #5 }
/// { r6 = addasl(r8,r1,#1) }
/// { tlbw(r7:6,r2) }
/// { loop0(inner,#16) ; r3 = r10 }
/// inner:
/// { r4 = memw(r3+#0) ; r11 = add(r11,r4) }
/// { memw(r3++#4) = r11 ; r12 = xor(r12,r11) }:endloop0
/// { callr r16 }
/// { jump outer }
/// ```
pub(super) const WINDOWS: &[u32] = &[
    0xb000_c020,
    0xc780_cf00,
    0x5c20_d00c,
    0x8d00_4161,
    0x706e_c007,
    0x20a1_2862,
    0xc401_c826,
    0x6c06_c200,
    0x8d00_4401,
    0x7069_c007,
    0x2201_2852,
    0xc401_c826,
    0x6c06_c200,
    0x6900_4090,
    0x706a_c003,
    0xf30b_440b,
    0x9183_c004,
    0xf16c_8b0c,
    0xab83_cb08,
    0x50b0_c000,
    0x59ff_ffd8,
];

/// `{ r13 = add(r13,#1) ; jumpr r31 }`, and the same with 3.
const FUNCTIONS: [[u32; 2]; 2] = [[0xb00d_402d, 0x529f_c000], [0xb00d_406d, 0x529f_c000]];

/// Map the RAM and both windows, and set SYSCFG.
pub(super) fn open_windows(machine: &mut Machine, code_moves: bool, config: u32) {
    const VALID_AND_GLOBAL: u32 = 0xc000_0000;
    // All permissions and cached memory in 4 KiB pages from address 0 on.
    const PAGES: u32 = 0xf700_0001;
    const RAM_AT_ZERO: u64 = 0xc000_0000_f700_0020;
    let (data, code) = (0x50_0000, 0x60_0000);
    for (page, function) in (10..).zip(FUNCTIONS) {
        load(&machine.ram, page * 0x1000, &function);
    }
    let [data_key, code_key] = [data, code].map(|address| VALID_AND_GLOBAL | address >> 12);
    let mut entries = [0; 7];
    entries[0] = RAM_AT_ZERO;
    entries[6] = u64::from(code_key) << 32 | u64::from(PAGES + (10 << 1));
    let hw = machine.cpu.hardware.as_deref_mut().expect("Monitor");
    configure(hw, &entries, config);
    hw.write(6, 1 << 31); // SSR.XE
    let r = &mut machine.cpu.regs.r;
    r[8] = PAGES;
    r[9] = data_key;
    r[10] = data;
    r[14] = code_key;
    r[15] = if code_moves { 7 } else { u32::MAX };
    r[16] = code;
}

#[test]
fn a_changed_translation_only_drops_what_depends_on_it() {
    const SLICES: usize = 60;
    let program = Program {
        mode: Mode::Monitor(&[]),
        ..Program::new(HexagonIsa::V68, WINDOWS)
    };
    // SYSCFG with the MMU, without and with the instruction cache.
    for (code_moves, config) in [(false, 1), (false, 3), (true, 1), (true, 3)] {
        let (interpreter, regions) = compare_with(&program, SLICES, |slice, machine| {
            if slice == 0 {
                open_windows(machine, code_moves, config);
            }
        });
        let label = format!("moves of code: {code_moves}, SYSCFG {config}");
        assert_eq!(interpreter.events, [""; 0], "{label}");
        let r = interpreter.registers().r;
        let calls = if code_moves { 2 * r[0] } else { r[0] };
        assert!(r[0] > 500 && r[13].abs_diff(calls) < 20, "{label}, {r:?}");
        let stats = regions.cpu.jit_stats();
        assert!(share(&regions) > 90, "{label}, {stats:?}");
        // A move of data takes back no links. A move of code takes back those
        // of its address space, which are less than ten, and the comparison
        // of the code in a new slice can take back one or two.
        let moves = if code_moves { u64::from(r[0]) / 8 } else { 0 };
        let expected = 2 * SLICES as u64 + 10 * moves;
        assert!(stats.region_links < expected, "{label}, {stats:?}");
        assert!(stats.regions < 16, "{label}, {stats:?}");
    }
}
