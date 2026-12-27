//! Stores between a load-locked and a store-conditional instruction.
use super::runs::{Machine, Mode, Program, compare_with, share};
use super::stores::jump;
use super::*;
use crate::hvm::mmu::AddressSpace;

const SLICES: usize = 16;
/// The reserved word. R1 is the start of its vector.
const WORD: u32 = DATA + 0x184;

/// `{ r4 = memw_locked(r0) }`
const RESERVE: u32 = 0x9200_c004;
/// `{ memw_locked(r0,p1) = r7 }`
const EXCHANGE: u32 = 0xa0a0_c701;
/// `{ if (p1) r5 = add(r5,#1) ; r6 = add(r6,#1) }`
const COUNT: [u32; 2] = [0x7425_4025, 0xb006_c026];

/// How many of the store-conditional instructions behind a packet succeed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Success {
    Never,
    Half,
    Always,
}

fn start(machine: &mut Machine) {
    let regs = &mut machine.cpu.regs;
    [regs.r[0], regs.r[1]] = [WORD, WORD & !0x7f];
    regs.q[0] = [0x0f0f_0f0f; 4];
}

fn check(interpreter: &Machine, success: Success, name: &str) {
    assert_eq!(interpreter.events, [""; 0], "{name}");
    let [count, iterations] = [5, 6].map(|index| interpreter.registers().r[index]);
    assert!(iterations > 1000, "{name}: {iterations}");
    let expected = match success {
        Success::Never => 0,
        Success::Half => iterations / 2,
        Success::Always => iterations,
    };
    assert!(
        expected.abs_diff(count) < 3,
        "{name}: {count} of {iterations}"
    );
}

#[test]
fn stores_between_locked_accesses_stay_in_regions() {
    use Success::*;
    let cases: [(&str, &[u32], Success); 11] = [
        ("{ r7 = add(r7,#1) }", &[RESERVE, 0xb007_c027], Always),
        ("{ memw(r0+#0) = r7 }", &[RESERVE, 0xa180_c700], Never),
        ("{ memb(r0+#3) = r7 }", &[RESERVE, 0xa100_c703], Never),
        ("{ memw(r0+#4) = r7 }", &[RESERVE, 0xa180_c701], Always),
        ("{ memd(r1+#0) = r9:8 }", &[RESERVE, 0xa1c1_c800], Never),
        ("{ vmem(r1+#0) = v1 }", &[RESERVE, 0x2821_c001], Never),
        ("{ dczeroa(r1) }", &[RESERVE, 0xa0c1_c000], Never),
        (
            "{ if (p0) memw(r0+#0) = r7 ; p0 = not(p0) }",
            &[RESERVE, 0x6bc0_4000, 0x4080_c700],
            Half,
        ),
        ("no load-locked", &[0xb007_c027], Never),
        ("another store-conditional", &[RESERVE, EXCHANGE], Never),
        (
            "{ memw(r0+#0) = r7 } and a second load-locked",
            &[RESERVE, 0xa180_c700, RESERVE],
            Always,
        ),
    ];
    for (name, body, success) in cases {
        let mut code = body.to_vec();
        code.push(EXCHANGE);
        code.extend(COUNT);
        code.push(jump(-(code.len() as i32)));
        for isa in [HexagonIsa::V68, HexagonIsa::V69] {
            let program = Program::new(isa, &code);
            let (interpreter, regions) = compare_with(&program, SLICES, |slice, machine| {
                if slice == 0 {
                    start(machine);
                }
            });
            check(&interpreter, success, name);
            let stats = regions.cpu.jit_stats();
            assert!(share(&regions) > 98, "{name}: {stats:?}");
        }
    }
}

/// The word is in a page that the virtual processor cannot access. A
/// store-conditional instruction without a reservation does not look at it.
#[test]
fn a_failing_exchange_needs_no_translation() {
    let mut code = vec![0xb007_c027, EXCHANGE];
    code.extend(COUNT);
    code.push(jump(-(code.len() as i32)));
    let program = Program {
        mode: Mode::Virtual(&[], AddressSpace::Table(0x8000)),
        ..Program::new(HexagonIsa::V68, &code)
    };
    let (interpreter, regions) = compare_with(&program, SLICES, |slice, machine| {
        if slice == 0 {
            start(machine);
            // A page of 4 KiB with the code, and none with the word.
            load(&machine.ram, 0x8000, &[0x9000]);
            load(&machine.ram, 0x9000, &[0, 0x1fe0]);
        }
    });
    check(&interpreter, Success::Never, "no page");
    let stats = regions.cpu.jit_stats();
    assert!(share(&regions) > 98, "{stats:?}");
}

/// The three parts of the loop are regions of their own, and only the second
/// one stores. It knows nothing about a reservation of the first one.
///
/// ```text
/// { r4 = memw_locked(r0) }
/// { jumpr r10 }
/// 0x1040:
/// { if (p0) memw(r0+#0) = r7 ; p0 = not(p0) }
/// { jumpr r11 }
/// 0x1080:
/// { memw_locked(r0,p1) = r7 }
/// { if (p1) r5 = add(r5,#1) ; r6 = add(r6,#1) }
/// { jumpr r12 }
/// ```
#[test]
fn a_store_in_another_region_ends_a_reservation() {
    let mut code = [0x7f00_c000; 0x24];
    code[..2].copy_from_slice(&[RESERVE, 0x528a_c000]);
    code[0x10..0x13].copy_from_slice(&[0x6bc0_4000, 0x4080_c700, 0x528b_c000]);
    code[0x20..].copy_from_slice(&[EXCHANGE, COUNT[0], COUNT[1], 0x528c_c000]);
    let program = Program::new(HexagonIsa::V68, &code);
    let (interpreter, regions) = compare_with(&program, SLICES, |slice, machine| {
        if slice == 0 {
            start(machine);
            machine.cpu.regs.r[10..13].copy_from_slice(&[CODE + 0x40, CODE + 0x80, CODE]);
        }
    });
    check(&interpreter, Success::Half, "three regions");
    let stats = regions.cpu.jit_stats();
    assert!(share(&regions) > 50, "{stats:?}");
}
