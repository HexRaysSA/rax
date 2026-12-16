//! Direct Guest entry on QEMU's V68N_1024 DSP. Exercise the same ELF
//! against both EVB and GEVB. The handler returns the saved register
//! image through the simulator's console.
use super::*;

const GEVB: u32 = 0x1200;
const FIELDS_GUEST: usize = 16;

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
        hw.read(20),
        hw.read(21),
        hw.read(22),
    ])
}

fn program(setup: &str, ins: &str, ccr: u32, gsr: u32, ssr: u32, value: u32) -> String {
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
        {setup}
        r7=##{value:#x}\n r0=##{ssr:#x}\n ssr=r0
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
        .word 0x6e94c013\n .word 0x6e95c014\n .word 0x6e96c015
        r0=#0\n ccr=r0\n evb=r0\n ssr=r0\n isync\n",
    );
    for r in [3, 4, 5, 6, 7, 8, 9, 11, 13, 14, 16, 17, 18, 19, 20, 21] {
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
        let source = program("", &format!("isync\n {ins}"), flags << 24, gsr, ssr, r7);
        if !verify_guest(&name, &source) {
            return;
        }
    }
    eprintln!(
        "Hexagon V68 monitor: {} Guest frame fields checked",
        cases.len() * FIELDS_GUEST
    );
}

fn verify_guest(name: &str, source: &str) -> bool {
    let Some((image, data)) = system_oracle(source, FIELDS_GUEST, System::Upstream) else {
        return false;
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
        check_frame(name, &image, &expected, level, frame);
    }
    true
}

// The first packet after changing SSR must be the one under test. An
// intervening ISYNC would itself be stepped.
#[test]
fn single_step_uses_the_retired_packet_pc_and_the_entry_mode() {
    const SS: u32 = 1 << 30;
    const G: u32 = SS | 0x9_1200;
    const U: u32 = SS | 0x1_1200;
    let probes = [
        ("nop", G),
        ("r7=add(r7,#1)", G),
        ("jump where", G),
        ("if (p0) jump:nt where", G),
        ("{p0=cmp.eq(r7,r7)\n if(p0.new) jump:t where}", G),
        ("r7=gosp", G),
        ("r7=modectl", G),
        ("r7=memw(r7)", G),
        ("trap0(#123)", G),
        ("trap1(r7,#63)", G),
        ("trap1(r7,#4)", G),
        ("trap1(r7,#1)", G),
        ("r7=add(r7,#1)", U),
        ("r7=add(r7,#1)", SS | 0x1200),
    ];
    for (ins, ssr) in probes {
        for flags in [8, 15] {
            let name = format!("single-step {ins} ccr={flags:x} ssr={ssr:x}");
            let source = program("", ins, flags << 24, 0x80000000, ssr, 0x1234_5679);
            if !verify_guest(&name, &source) {
                return;
            }
        }
    }
    // The enabled FP trap is already pending when the operation
    // completes. The debug step would fire after that exception check.
    let setup = "r1=##0x20c00000\n usr=r1\n isync\n r1=##0x3f800000\n r2=##0x33800000";
    let fp_packets = [
        "r0=sfadd(r1,r2)",
        "{r0=sfadd(r1,r2); r7=add(r7,#1)}",
        "{r0=sfadd(r1,r2); jump where}",
        "{r0=sfadd(r1,r2); r7=add(r7,#1); jump where}",
        "{r0=sfadd(r1,r2); r7=##0x11112222; r6=add(r6,#5)}",
        "{r0=sfadd(r1,r2); r7=add(r7,#1); r6=add(r6,#5)}",
    ];
    for ins in fp_packets {
        for flags in [8, 15] {
            let source = program(setup, ins, flags << 24, 0, U, 0x1234_5679);
            if !verify_guest(
                &format!("single-step and enabled inexact FP trap {ins}"),
                &source,
            ) {
                return;
            }
        }
    }
    eprintln!(
        "Hexagon V68 monitor: {} single-step fields checked",
        (probes.len() + fp_packets.len()) * 2 * FIELDS_GUEST
    );
}

// The Monitor lowers its exception bit only after VID, CCR and the SWI
// request are installed. Delivery must precede the R7 write, even if SS
// is active. The Guest marker re-enters the Monitor to read IPENDAD.
#[test]
fn direct_interrupt_uses_the_selected_vid_half_and_the_common_guest_vector() {
    let mut replies = 0;
    for line in 2u32..=6 {
        let cases = [
            (0xe100_0000, 0x000d_1200, 0x0213_0212, 0x0215_0214),
            (0xe100_0000, 0x0005_1200, 0xffff_ffffu32, 0xffff_ffffu32),
            (0xe100_0000, 0x0004_1200, 0x0213_0212, 0x0215_0214),
            (0xe100_0000, 0x4005_1200, 0x0213_0212, 0x0215_0214),
            (0xe000_0000, 0x000d_1200, 0x0213_0212, 0x0215_0214),
            (0x0100_0000, 0x000d_1200, 0x0213_0212, 0x0215_0214),
            (0x2100_0000, 0x000d_1200, 0x0213_0212, 0x0215_0214),
            (0x4100_0000, 0x000d_1200, 0x0213_0212, 0x0215_0214),
            (0x8100_0000, 0x000d_1200, 0x0213_0212, 0x0215_0214),
            (0xe100_0000, 0x000d_1200, 0, 0),
        ];
        for (ccr, ssr, vid0, vid1) in cases {
            let setup = format!(
                "r0=##{vid0:#x}\n .word 0x6700c015\n r0=##{vid1:#x}\n .word 0x6700c016
                 r0=#16\n syscfg=r0\n isync\n r0=##{}\n swi(r0)",
                1u32 << line
            );
            let name =
                format!("software IRQ{line} CCR={ccr:#x} SSR={ssr:#x} VID={vid1:#x}:{vid0:#x}");
            let source = program(&setup, "r7=#12", ccr, 0xc000_1234, ssr, 0x1234_5679);
            if !verify_guest(&name, &source) {
                return;
            }
            replies += FIELDS_GUEST;
        }
    }
    eprintln!("Hexagon V68 monitor: {replies} direct interrupt fields checked");
}
