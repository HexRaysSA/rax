//! Direct Guest entry on QEMU's V68N_1024 DSP. Exercise the same ELF
//! against both EVB and GEVB. The handler returns the saved register
//! image through the simulator's console.
use super::*;

const GEVB: u32 = 0x1200;
const FIELDS_GUEST: usize = 13;

fn frame(cpu: &HexagonVcpu, pc: u32) -> Option<[u32; FIELDS_GUEST]> {
    let code = pc.checked_sub(EVB).filter(|offset| *offset < 192)? / 4;
    let hw = cpu.hardware().unwrap();
    Some([
        code,
        hw.read(6),
        hw.read(3),
        hw.read(7),
        packet::regs(cpu).r[7],
        hw.read_guest(0),
        hw.read_guest(1),
        hw.read_guest(2),
        hw.read_guest(3),
        hw.read(9),
        hw.read(4),
        hw.read(5),
        hw.read(10),
    ])
}

fn program(ins: &str, ccr: u32, gsr: u32, ssr: u32, value: u32) -> String {
    let mut code = format!(
        ".text\n.global _start\n_start:\n jump body\n .org 0x20\n rte\n .org {START}\nbody:
        r0=#0\n ssr=r0\n isync
        r0=##{EVB}\n evb=r0
        r0=##{GEVB}\n .word 0x6700c00b
        r0=##0x4455\n elr=r0
        r0=##where\n gelr=r0
        r0=##{gsr:#x}\n gsr=r0
        r0=##0x89abcdef\n gosp=r0
        r0=##0xaabbccdd\n gbadva=r0
        r0=##{ccr:#x}\n ccr=r0
        r7=##{value:#x}\n r0=##{ssr:#x}\n ssr=r0\n isync
        {ins}\n trap1(r7,#232)\n where:\n trap1(r7,#175)\n"
    );
    writeln!(code, " .org {EVB}").unwrap();
    for n in 0..48 {
        writeln!(code, "jump seen{n}").unwrap();
    }
    // A Guest handler cannot read S registers. Each GEVB slot enters the
    // Monitor with a distinct marker. SSR.CAUSE and ELR independently
    // identify that slot, while the G file retains the original event.
    writeln!(code, " .org {GEVB}").unwrap();
    for n in 0..48 {
        writeln!(code, "trap1(r7,#{})", 128 + n).unwrap();
    }
    for n in 0..48 {
        writeln!(code, "seen{n}:\n r3=#{n}\n jump capture").unwrap();
    }
    code.push_str(
        "capture:\n r4=ssr\n r5=elr\n r6=ccr
        r8=gelr\n r9=gsr\n r11=gosp\n r13=gbadva\n r14=badva\n r16=badva0\n r17=badva1\n r18=imask
        r0=#0\n ccr=r0\n evb=r0\n ssr=r0\n isync\n",
    );
    for r in [3, 4, 5, 6, 7, 8, 9, 11, 13, 14, 16, 17, 18] {
        writeln!(code, " r1=##{DATA}\n memw(r1)=r{r}").unwrap();
        for _ in 0..4 {
            code.push_str(" r0=#3\n trap0(#0)\n r1=add(r1,#1)\n");
        }
    }
    code.push_str(" r0=#24\n r1=#0\n trap0(#0)\n jump .\n");
    code
}

#[test]
fn direct_guest_vectors_and_trap1_virtual_instructions() {
    // The following two trap1 markers distinguish fall-through, a return
    // through GELR, and a real trap to the Monitor.
    const G: u32 = 0x9_1200;
    const U: u32 = 0x1_1200;
    const S: u32 = 0xc000_1234;
    const R: u32 = 0x1234_5679;
    let cases = [
        ("trap1(r7,#1)", 8, S, G, R),
        ("trap1(r7,#1)", 8, 0, G, R),
        ("trap1(r7,#3)", 8, S, G, R),
        ("trap1(r7,#3)", 9, S, G, 2),
        ("trap1(r7,#4)", 8, S, G, R),
        ("trap1(r7,#4)", 9, S, G, R),
        ("trap1(r7,#6)", 8, S, G, R),
        ("trap1(r7,#6)", 8, 0, G, R),
        ("trap1(r7,#7)", 8, S, G, R),
        ("trap1(r7,#4)", 8, S, U, R),
        ("trap1(r7,#4)", 8, S, 0, R),
        ("trap1(r7,#4)", 1, S, G, R),
        ("trap0(#123)", 11, S, G, R),
        ("trap0(#123)", 8, S, G, R),
        ("trap0(#123)", 11, S, U, R),
        ("trap1(r7,#116)", 15, S, G, R),
        ("trap0(#92)", 2, S, G, R),
        ("trap0(#92)", 2, S, 0, R),
        ("trap0(#32)", 4, S, U, R),
        ("trap1(r7,#1)", 8, 0x80000000, G, R),
        ("r7=memw(r7)", 5, S, U, R),
        ("memw(r7)=r6", 4, S, U, R),
        ("r7=memw(r7)", 13, S, G, R),
        ("memw(r7)=r6", 5, S, G, R),
        ("r7=memw(r7)", 8, S, G, R),
        ("r7=modectl", 5, S, G, R),
        ("r7=gosp", 5, S, U, R),
        ("trap0(#191)", 5, S, G, R),
        ("trap1(r7,#1)", 15, S, U, R),
        ("trap1(r7,#1)", 8, 0xa0001234, G, R),
        ("trap1(r7,#1)", 8, 0x20001234, G, R),
        ("trap1(r7,#3)", 9, S, G, 0xffff_fffe),
    ];
    for (ins, flags, gsr, ssr, r7) in cases {
        let name = format!("{ins} ccr={flags:x} gsr={gsr:x} ssr={ssr:x}");
        let source = program(ins, flags << 24, gsr, ssr, r7);
        let Some((image, data)) = system_oracle(&source, FIELDS_GUEST, System::Upstream) else {
            return;
        };
        let expected: Vec<_> = data
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
            .collect();
        for level in [
            None,
            Some(OptLevel::O0),
            Some(OptLevel::O1),
            Some(OptLevel::O2),
        ] {
            check_frame(&name, &image, &expected, level, frame);
        }
    }
    eprintln!(
        "Hexagon V68 monitor: {} Guest frame fields checked",
        cases.len() * FIELDS_GUEST
    );
}
