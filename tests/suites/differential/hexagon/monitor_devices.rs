//! The upstream V68N profile attaches three QTimer frames and an L2VIC.
//! Compare stable register observations. The counter itself advances on a
//! different time base in QEMU and is tested with a deterministic clock.
use super::*;

const CSR: u32 = 0xfc90_0000;
const FRAME: u32 = 0xfc92_1000;
const VIC: u32 = 0xfc91_0000;
const FAST: u32 = 0xd81e_0000;
type Cases = Vec<(String, String)>;

fn read(addr: u32) -> String {
    format!("r8=##{addr:#x}\n r2=memw(r8)")
}
fn write(addr: u32, value: u32) -> String {
    format!("r8=##{addr:#x}\n r7=##{value:#x}\n memw(r8)=r7\n")
}
fn verify(cases: Cases) {
    let Some((image, data)) = system_oracle(&firmware(&cases), cases.len(), System::Upstream)
    else {
        return;
    };
    check_board(&cases, &image, &data, true);
    eprintln!(
        "Hexagon upstream: {} Monitor device observations checked",
        cases.len()
    );
}

#[test]
fn vtcm_configuration_reports_the_physical_window() {
    verify(
        [0x38, 0x3c, 0xb0]
            .into_iter()
            .map(|offset| {
                (
                    format!("VTCM config {offset:#x}"),
                    format!("r0=#{offset}\n r1=cfgbase\n r1=asl(r1,#5)\n r2=memw_phys(r0,r1)"),
                )
            })
            .collect(),
    );
}

#[test]
fn timer_control_and_compare_fields_on_all_three_frames() {
    let mut cases = vec![];
    for offset in [0x08, 0x28] {
        cases.push((
            format!("config {offset:#x}"),
            format!("r0=#{offset}\n r1=cfgbase\n r1=asl(r1,#5)\n r2=memw_phys(r0,r1)"),
        ));
    }
    for offset in [0, 4, 8, 0x40, 0x44, 0x48, 0x4c, 0x108, 0xfd0] {
        cases.push((format!("timer access {offset:#x}"), read(CSR + offset)));
    }
    for i in 0..3 {
        let base = FRAME + i * 0x1000;
        for offset in [0x10, 0x14, 0x20, 0x24, 0x2c, 0xfd0] {
            cases.push((format!("frame {i} reset {offset:#x}"), read(base + offset)));
        }
        for (offset, value) in [
            (0x20, 0x7654_3210 + i),
            (0x24, 0xff12_3456 + i),
            (0x2c, 6),
            (0x14, u32::MAX - i),
        ] {
            cases.push((
                format!("frame {i} write {offset:#x}"),
                write(base + offset, value) + &read(base + offset),
            ));
        }
        // The disabled comparator has no status bit even after a past deadline.
        cases.push((
            format!("frame {i} status after TVAL"),
            write(base + 0x28, u32::MAX) + &read(base + 0x2c),
        ));
    }
    for (offset, value) in [
        (0x40, 0x3e),
        (0x44, 0x37),
        (0x48, 0x1f),
        (4, 0x15),
        (4, 256),
        (0, 0),
        (0, 24_000_000),
    ] {
        cases.push((
            format!("AC {offset:#x} write {value:#x}"),
            write(CSR + offset, value) + &read(CSR + offset),
        ));
    }
    for i in 0..3 {
        cases.push((
            format!("frame {i} frequency alias"),
            read(FRAME + i * 0x1000 + 0x10),
        ));
    }
    verify(cases);
}

#[test]
fn l2vic_edge_enable_priority_groups_and_fast_port() {
    let mut cases = vec![];
    for offset in [0, 4, 8, 12, 0x100, 0x280, 0x380, 0x500, 0x600] {
        cases.push((format!("L2VIC reset {offset:#x}"), read(VIC + offset)));
    }
    // Set and clear the first and last bit in every enable word through
    // both programming interfaces. Keep the CPU interrupt mask unchanged.
    for i in 0..32 {
        let offset = i * 4;
        let enable = VIC + 0x100 + offset;
        let irq = i * 32;
        for (addr, value) in [
            (enable, 0x8000_0001),
            (VIC + 0x180 + offset, 1),
            (VIC + 0x200 + offset, 0x42),
            (FAST, 0x1_0000 + irq + 31),
            (FAST, irq),
            (enable, 0),
        ] {
            cases.push((
                format!("word {i} {addr:#x} <- {value:#x}"),
                write(addr, value) + &read(enable),
            ));
        }
    }
    // The vendor diagnostic labels this readback a skip when zero.
    // Reproduce its level-mode software post and require an oracle result,
    // then repeat as a disabled edge to force a nonzero pending bit.
    for (offset, value) in [
        (0x200, 128),
        (0x480, 128),
        (0x180, 128),
        (0x280, 128),
        (0x480, 128),
        (0x500, 0),
    ] {
        cases.push((
            format!("source 7 pending after {offset:#x}"),
            write(VIC + offset, value) + &read(VIC + 0x500),
        ));
    }
    // Two simultaneous requests in different groups. The lower interrupt
    // number wins. Clearing it exposes the second request.
    for (addr, value, observe) in [
        (0x280, 0x0001_0002, 0x280),
        (0x600, 0x90, 0x600),        // line 1 uses group 1
        (0x700, 0xb, 0x700),         // line 16 uses group 3
        (0x480, 0x0001_0003, 0x500), // line 0 is level-triggered
        (0x200, 0x0001_0002, 0x100),
    ] {
        cases.push((
            format!("write {addr:#x} observe {observe:#x}"),
            write(VIC + addr, value) + &read(VIC + observe),
        ));
    }
    for bit in [2, 0x10000] {
        for offset in [0, 4, 8, 12, 0x100, 0x380, 0x500] {
            cases.push((
                format!("active bit {bit:#x} register {offset:#x}"),
                read(VIC + offset),
            ));
        }
        for index in [21, 22] {
            cases.push((
                format!("active bit {bit:#x} S{index}"),
                format!(".word {:#x}", 0x6e80_c002u32 | (index << 16)),
            ));
        }
        cases.push((
            format!("clear {bit:#x}"),
            write(VIC + 0x400, bit) + &read(VIC + 0x380),
        ));
    }
    cases.push((
        "fast software interrupt".into(),
        write(FAST, 0x2_0010) + &read(VIC + 0x500),
    ));
    cases.push(("fast enable".into(), write(FAST, 16) + &read(VIC + 0x380)));
    verify(cases);
}
