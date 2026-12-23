//! Run one firmware image with the Qualcomm system emulator and every
//! RAX execution path. The trap handler and character transport belong
//! to the oracle. Compare the complete result area before the first trap.
use super::*;
use rax::isa::hexagon::HexagonHardware;
use rax::smir::ir::{context::ArchRegState, memory::SmirMemory};
use rax::smir::optimize::OptLevel;
use rax::smir::{BlockResult, ExitReason, FlatMemory, SmirInterpreter};

#[path = "monitor_devices.rs"]
mod devices;
#[path = "monitor_events.rs"]
mod events;
#[path = "monitor_hvx.rs"]
mod hvx;
#[path = "../../../support/hexagon_memory.rs"]
mod packet;

const START: usize = 0x100;
const DATA: usize = 0x8000;
const ISA: HexagonIsa = HexagonIsa::V68;

struct Files(PathBuf);
impl Drop for Files {
    fn drop(&mut self) {
        for name in ["probe.s", "probe.o", "probe.elf", "probe.bin"] {
            let _ = std::fs::remove_file(self.0.join(name));
        }
        let _ = std::fs::remove_dir(&self.0);
    }
}

fn oracle(source: &str, count: usize) -> Option<(Vec<u8>, Vec<u8>)> {
    system_oracle(source, count, System::Qualcomm)
}

enum System {
    Qualcomm,
    Upstream,
    UpstreamCoordinator,
}

fn system_oracle(source: &str, count: usize, system: System) -> Option<(Vec<u8>, Vec<u8>)> {
    let (variable, machine) = match system {
        System::Qualcomm => ("RAX_HEXAGON_QCOM_SYSTEM", &["-M", "sim"][..]),
        System::Upstream | System::UpstreamCoordinator => (
            "RAX_HEXAGON_UPSTREAM_SYSTEM",
            &[
                "-M",
                "V68N_1024",
                "-smp",
                if matches!(system, System::UpstreamCoordinator) {
                    "2"
                } else {
                    "1"
                },
            ][..],
        ),
    };
    let Some(qemu) = std::env::var_os(variable) else {
        oracle_wire::unavailable(&format!("set {variable} to the pinned qemu-system-hexagon"));
        return None;
    };
    for tool in ["llvm-mc", "ld.lld", "llvm-objcopy", "timeout"] {
        if oracle_wire::which(tool).is_none() {
            oracle_wire::unavailable(&format!("monitor oracle requires {tool}"));
            return None;
        }
    }
    let dir = std::env::temp_dir().join(format!(
        "rax-monitor-{}-{}",
        std::process::id(),
        COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    std::fs::create_dir(&dir).unwrap();
    let files = Files(dir);
    std::fs::write(files.0.join("probe.s"), source).unwrap();
    for (program, args) in [
        (
            "llvm-mc",
            &[
                "-triple=hexagon",
                "-mcpu=hexagonv68",
                "-filetype=obj",
                "probe.s",
                "-o",
                "probe.o",
            ][..],
        ),
        (
            "ld.lld",
            &[
                "--entry=_start",
                "--image-base=0",
                "-Ttext=0",
                "probe.o",
                "-o",
                "probe.elf",
            ],
        ),
        (
            "llvm-objcopy",
            &["-j", ".text", "-O", "binary", "probe.elf", "probe.bin"],
        ),
    ] {
        let result = Command::new(program)
            .current_dir(&files.0)
            .args(args)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{program}: {}",
            String::from_utf8_lossy(&result.stderr)
        );
    }
    let image = std::fs::read(files.0.join("probe.bin")).unwrap();
    assert!(image.len() <= DATA && image.len() % 4 == 0);
    let response = Command::new("timeout")
        .arg("15")
        .arg(qemu)
        .args(machine)
        .args([
            "-cpu",
            "v68",
            "-nographic",
            "-monitor",
            "none",
            "-serial",
            "stdio",
            "-kernel",
        ])
        .arg(files.0.join("probe.elf"))
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(
        response.status.success(),
        "{:?} {}",
        response.status,
        String::from_utf8_lossy(&response.stderr)
    );
    // SYS_WRITEC uses the semihosting console. Accept only one stream
    // and exactly four octets per recorded observation.
    assert!(response.stdout.is_empty() || response.stderr.is_empty());
    let data = if response.stdout.is_empty() {
        response.stderr
    } else {
        response.stdout
    };
    assert_eq!(
        data.len(),
        4 * count,
        "invalid monitor reply: {:?}",
        &data[..data.len().min(64)]
    );
    Some((image, data))
}

fn firmware(cases: &[(String, String)]) -> String {
    use std::fmt::Write as _;
    let mut source = format!(
        ".text\n.global _start\n_start:\n jump body\n .org 0x20\n rte\n .org {START}\nbody:\n r10=ssr\n r0=#0\n ssr=r0\n isync\n r12=##{DATA}\n"
    );
    for (_, code) in cases {
        writeln!(source, "{code}\n memw(r12++#4)=r2").unwrap();
    }
    // A real EVB entry at 8*4 returns from each character call. Clear
    // R2 after emitting the data. Upstream returns it as the process status.
    writeln!(source," r1=##{DATA}\n r6=##{}\nloop:\n r0=#3\n trap0(#0)\n r1=add(r1,#1)\n r6=add(r6,#-1)\n {{p0=cmp.gt(r6,#0)\n if(p0.new) jump:t loop}}\n r0=#24\n r1=#0\n r2=#0\n trap0(#0)\n jump .",cases.len()*4).unwrap();
    source
}

fn compare(cases: &[(String, String)], path: &str, expected: &[u8], actual: &[u8]) {
    assert_eq!(expected.len(), actual.len());
    for (((name, _), a), b) in cases
        .iter()
        .zip(expected.chunks_exact(4))
        .zip(actual.chunks_exact(4))
    {
        assert_eq!(
            u32::from_le_bytes(a.try_into().unwrap()),
            u32::from_le_bytes(b.try_into().unwrap()),
            "{path} {name}"
        );
    }
}

fn check(cases: &[(String, String)], image: &[u8], expected: &[u8]) {
    check_board(cases, image, expected, false)
}

fn check_board(cases: &[(String, String)], image: &[u8], expected: &[u8], attached: bool) {
    use rax::isa::hexagon::HexagonCore;
    let size = DATA + expected.len() + 4096;
    let host = |level: Option<OptLevel>| {
        let ram = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), size)]).unwrap());
        ram.write_slice(&image, GuestAddress(0)).unwrap();
        let mut cpu = if attached {
            HexagonCore::new(ISA, 1)
                .unwrap()
                .vcpu(0, ram.clone(), Endianness::Little)
                .unwrap()
        } else {
            HexagonVcpu::new_hardware(0, ram.clone(), ISA, Endianness::Little)
        };
        let mut initial = HexagonRegisters::default();
        initial.set_pc(START as u32);
        let mut ctx = packet::context(&initial);
        cpu.set_state(&CpuState::hexagon(initial)).unwrap();
        let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
            unreachable!()
        };
        h.hardware = if attached {
            Some(HexagonCore::new(ISA, 1).unwrap().hardware(0).unwrap())
        } else {
            Some(Box::new(HexagonHardware::new(ISA)))
        };
        let mut mem = FlatMemory::new(size);
        mem.load(0, &image);
        let mut start = START;
        let mut reached = false;
        for (i, word) in image.chunks_exact(4).enumerate().skip(START / 4) {
            let raw = u32::from_le_bytes(word.try_into().unwrap());
            if raw == 0x5400_c000 {
                reached = true;
                break;
            }
            if !matches!(raw >> 14 & 3, 0 | 3) {
                continue;
            }
            let pc = start as u64;
            let end = (i + 1) * 4;
            let words: Vec<_> = image[start..end]
                .chunks_exact(4)
                .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
                .collect();
            let step = match level {
                #[cfg(all(
                    feature = "smir-jit",
                    any(target_arch = "x86_64", target_arch = "aarch64")
                ))]
                Some(level) => {
                    let before = cpu.jit_stats().native_packets;
                    let step = cpu.step_jit(level);
                    if std::env::var_os("RAX_NO_JIT").is_none() {
                        assert_eq!(
                            cpu.jit_stats().native_packets,
                            before + 1,
                            "{level:?} fallback at {pc:x} {words:x?} {step:?}"
                        );
                    }
                    step
                }
                _ => cpu.step_insn(),
            };
            assert!(matches!(step, Ok(None)), "{pc:x} {words:x?} {step:?}");
            assert_eq!(cpu.current_pc(), end as u64);
            if let Some(level) = level {
                let f = packet::function_at(&words, level, ISA, pc);
                let result = SmirInterpreter::new().execute_block(
                    &mut ctx,
                    &mut mem,
                    f.entry_block().unwrap(),
                );
                assert!(
                    matches!(result, BlockResult::Exit(ExitReason::Halt)),
                    "{pc:x} {words:x?} {result:?}"
                );
                let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                    unreachable!()
                };
                assert_eq!(h.hardware.as_deref(), cpu.hardware(), "{pc:x} {level:?}");
                assert_eq!(&h.dma, cpu.dma(), "{pc:x} {level:?}");
                assert_eq!(h.r, packet::regs(&cpu).r, "{pc:x} {level:?}");
            }
            start = end;
        }
        assert!(reached);
        let mut actual = vec![0; expected.len()];
        ram.read_slice(&mut actual, GuestAddress(DATA as u64))
            .unwrap();
        compare(cases, &format!("CPU {level:?}"), &expected, &actual);
        if level.is_some() {
            mem.read(DATA as u64, &mut actual).unwrap();
            compare(cases, &format!("SMIR {level:?}"), &expected, &actual);
        }
    };
    host(None);
    for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
        host(Some(level));
    }
    eprintln!(
        "Hexagon V68 monitor: {} register observations checked",
        cases.len()
    );
}

#[test]
fn system_register_masks_and_exchange() {
    let mut cases = vec![("reset SSR".into(), "r2=r10".into())];
    // Single-word masks cover controls with read-only fields, SGP,
    // aliases, PCYCLE, timer and the vendor's high-numbered registers.
    for index in [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 16, 17, 18, 20, 21, 22, 23, 24, 25, 26, 27, 28,
        29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 48, 52, 53, 54, 55, 56, 57,
        58, 77, 78, 79, 80, 101, 102, 103, 104, 105,
    ] {
        let read = 0x6e80_c000u32 | (index << 16);
        let write = 0x6700_c000u32 | index;
        cases.push((format!("S{index} reset"), format!(".word {:#x}", read | 2)));
        for pattern in [u32::MAX, 0xa5a5_5a5a, 0x55aa_f00f] {
            let value = match index {
                6 => pattern & 0x81f4_ffff, // Stay in Monitor.
                // The older sim writes all 32 bits through S10. Check the
                // high half separately against both models below.
                10 => pattern & 0xffff,
                18 => pattern & 0x7fff_ffbe, // MMU and PCYCLE remain disabled.
                _ => pattern,
            };
            cases.push((
                format!("S{index} <- {value:08x}"),
                format!(
                    ".word {:#x}\n r5=##{value:#x}\n .word {:#x}\n .word {:#x}\n .word {:#x}",
                    read | 7,
                    write | (5 << 16),
                    read | 2,
                    write | (7 << 16)
                ),
            ));
        }
    }
    for (name, code) in [
        (
            "SGP pair low",
            "r5:4=combine(#97,#12)\n .word 0x6d04c000\n .word 0x6f00c002",
        ),
        ("SGP pair high", "r2=r3"),
        ("SGP0 swap", "r2=#42\n .word 0x6502c000"),
        ("SGP1 swap", "r2=#99\n .word 0x6522c000"),
        (
            "SGP pair swap",
            "r3:2=combine(#31,#18)\n .word 0x6502c000\n .word 0x6523c000",
        ),
        ("swapped high", "r2=r3"),
        ("new low", "r2=sgp0"),
        ("new high", "r2=sgp1"),
        // Three cycles per enabled packet on the sim DSP. Save both
        // samples before emitting any stores to the result area.
        (
            "PCYCLE initial",
            "r2=#64\n r5=#0\n r4=#-3\n .word 0x6d04c01e\n syscfg=r2\n .word 0x6f1ec006\n syscfg=r0\n .word 0x6f1ec008\n r15:14=upcycle\n r2=##0x800000\n ssr=r2\n r17:16=upcycle\n r2=r6",
        ),
        ("PCYCLE initial high", "r2=r7"),
        ("PCYCLE stopped", "r2=r8"),
        ("PCYCLE stopped high", "r2=r9"),
        ("UPCYCLE disabled", "r2=r14"),
        ("UPCYCLE disabled high", "r2=r15"),
        ("UPCYCLE enabled", "r2=r16"),
        ("UPCYCLE enabled high", "r2=r17"),
    ] {
        cases.push((name.into(), code.into()));
    }
    let Some((mut image, expected)) = oracle(&firmware(&cases), cases.len()) else {
        return;
    };
    check(&cases, &image, &expected);

    // The pinned Qualcomm system translator explicitly aborts on
    // Y4_crswap10. Compare that one pair against the two independent
    // exchanges from the same input state. Keep the two packet boundaries.
    let split = 0x6523_c000_6502_c000u64.to_le_bytes();
    let offsets: Vec<_> = image
        .windows(8)
        .enumerate()
        .filter(|(i, w)| i % 4 == 0 && *w == split)
        .map(|(i, _)| i)
        .collect();
    assert_eq!(offsets.len(), 1);
    let at = offsets[0];
    image[at..at + 8].copy_from_slice(&0x7f00_c000_6d82_c000u64.to_le_bytes());
    check(&cases, &image, &expected);
}

#[test]
fn cache_reset_and_physical_load() {
    let mut cases = vec![(
        "RAM after cache reset".into(),
        "dckill\n ickill\n l2kill\n r0=#0\n r1=#14\n r3=##0xabcde123\n r4=##0x7000\n memw(r4)=r3\n r2=memw_phys(r0,r1)".into(),
    )];
    for offset in [0x2c, 0x40, 0x44, 0x50, 0x6c] {
        cases.push((
            format!("CFGBASE+{offset:#x}"),
            format!("r0=#{offset}\n r1=cfgbase\n r1=asl(r1,#5)\n r2=memw_phys(r0,r1)"),
        ));
    }
    let Some((image, expected)) = oracle(&firmware(&cases), cases.len()) else {
        return;
    };
    check(&cases, &image, &expected);
}

#[test]
fn tlb_management_and_hardware_locks() {
    let mut cases = Vec::new();
    for (name, code) in [
        ("TLB lock", "tlblock"),
        ("Lock both", "k0lock"),
        ("Read-only lock bits", "r7=#0\n syscfg=r7"),
        ("Release TLB", "tlbunlock"),
        ("Release K0", "k0unlock"),
    ] {
        cases.push((name.to_owned(), format!("{code}\n r2=syscfg")));
    }
    // Both endpoints and both adjacent pages. Keep the candidate's
    // low six PPD bits nonzero for the conditional and overlap cases.
    for ordinal in 0..=5 {
        let pages = 1u32 << (2 * ordinal);
        let marker = 1u32 << ordinal;
        let key = 0x07f8_0000u32;
        let slot = if ordinal == 0 { 0 } else { 127 };
        cases.push((
            format!("write {pages} pages"),
            format!(
                "r4=##{:#x}\n r5=##{:#x}\n r6=#{slot}\n tlbw(r5:4,r6)\n r3:2=tlbr(r6)",
                0xf480_0000 | marker,
                0xa000_0000 | key
            ),
        ));
        cases.push((
            "read wrapped index".into(),
            format!("r7=#{}\n r3:2=tlbr(r7)\n r2=r3", slot + 128),
        ));
        for offset in [key - 1, key, key + pages - 1, key + pages, key ^ (1 << 20)] {
            cases.push((
                format!("{pages} pages probe {offset:#x}"),
                format!("r7=##{offset:#x}\n r2=tlbp(r7)"),
            ));
        }
        cases.push((
            "overlap same VPN, V clear".into(),
            format!("r5=##{key:#x}\n r2=tlboc(r5:4)"),
        ));
        cases.push(("overlap write denied".into(), "r2=ctlbw(r5:4,r6)".into()));
        cases.push((
            "invalidate ASID".into(),
            format!("r7=##{key:#x}\n tlbinvasid(r7)\n r2=tlbp(r7)"),
        ));
        cases.push(("preserve entry bits".into(), "r3:2=tlbr(r6)\n r2=r3".into()));
        cases.push((
            "conditional write".into(),
            "r5=setbit(r5,#31)\n r2=ctlbw(r5:4,r6)".into(),
        ));
        cases.push((
            "read back then clear".into(),
            "r3:2=tlbr(r6)\n tlbinvasid(r7)".into(),
        ));
    }
    for (name, code) in [
        (
            "local",
            "r4=#1\n r5=##0x81240000\n r6=#7\n tlbw(r5:4,r6)\n r2=tlboc(r5:4)",
        ),
        ("G ignored on query", "r5=##0x41340000\n r2=tlboc(r5:4)"),
        (
            "global",
            "r5=##0xc2340001\n r6=#15\n tlbw(r5:4,r6)\n r5=##0x41340000\n r4=#4\n r2=tlboc(r5:4)",
        ),
        ("two overlaps", "r5=##0x01240000\n r2=tlboc(r5:4)"),
        ("two overlaps, reject write", "r2=ctlbw(r5:4,r6)"),
        (
            "retain global",
            "r7=##0x02340001\n tlbinvasid(r7)\n r2=tlbp(r7)",
        ),
        ("read alias", "r7:6=tlbr(r6)\n r2=r7"),
    ] {
        cases.push((name.into(), code.into()));
    }
    let Some((image, expected)) = oracle(&firmware(&cases), cases.len()) else {
        return;
    };
    check(&cases, &image, &expected);
}

#[test]
fn jtlb_virtual_and_physical_aliases() {
    // Code, the 0x7000 scratch page and the result area are in an
    // identity-mapped 1 MiB page. A private 4 KiB page aliases scratch.
    let setup = "r4=##0xf7000010\n r5=##0xc0000000\n r6=#0\n tlbw(r5:4,r6)
        r4=##0xf700000f\n r5=##0x81240000\n r6=#31\n tlbw(r5:4,r6)
        r7=##0x7000\n r8=##0x40000000\n r9=##0x1234fedc\n memw(r7)=r9
        r9=##0x1200\n ssr=r9\n r9=#1\n syscfg=r9\n isync";
    let cases: Vec<_> = [
        ("read alias", "r2=memw(r8)"),
        ("write alias", "r2=##0xdeadbeef\n memw(r8)=r2\n r2=memw(r7)"),
        ("physical bypass", "r9=#0\n r11=#14\n r2=memw_phys(r9,r11)"),
        (
            "last byte",
            "r9=#-1\n r11=add(r7,#4095)\n memb(r11)=r9\n r2=memub(r8+##4095)",
        ),
    ]
    .into_iter()
    .map(|(name, body)| {
        (
            name.to_owned(),
            format!("{setup}\n {body}\n r9=#0\n syscfg=r9\n isync"),
        )
    })
    .collect();
    let Some((image, expected)) = oracle(&firmware(&cases), cases.len()) else {
        return;
    };
    check(&cases, &image, &expected);
}

#[test]
fn software_interrupt_bitmaps() {
    let mut cases: Vec<(String, String)> = Vec::new();
    for (op, mask) in [
        ("swi", 0x81ff_5cacu32),
        ("siad", 0xff15_402a),
        ("cswi", 0x8010_0804),
        ("ciad", 0x8005_002a),
        ("cswi", u32::MAX),
        ("ciad", u32::MAX),
    ] {
        cases.push((
            format!("{op} IPEND"),
            format!("r4=##{mask:#x}\n {op}(r4)\n .word 0x6ee5c002"),
        ));
        cases.push((format!("{op} IAD"), ".word 0x6ee6c002".to_owned()));
        cases.push((format!("{op} IPENDAD"), ".word 0x6e94c002".to_owned()));
    }
    // The pinned simulator truncates GET/SETIMASK to 16 bits and the
    // IASSIGNW index to four bits. Check the upper half against the PRM
    // in the machine tests, and exercise every IASSIGNR index here.
    cases.push((
        "setimask".into(),
        "r5=#0\n p2=cmp.gt(r5,#0)\n r4=##0xa7fa\n setimask(p2,r4)\n r2=getimask(r5)".into(),
    ));
    for line in 0..32 {
        if line < 16 {
            cases.push((
                format!("assign {line}"),
                format!(
                    "r4=##{:#x}\n iassignw(r4)\n r2=imask",
                    (line << 16) | (line & 1)
                ),
            ));
        }
        cases.push((
            format!("read assignment {line}"),
            format!(
                "r4=##0x4b83\n imask=r4\n r4=##{:#x}\n r2=iassignr(r4)",
                line << 16
            ),
        ));
    }
    let Some((image, expected)) = oracle(&firmware(&cases), cases.len()) else {
        return;
    };
    check(&cases, &image, &expected);
}

#[test]
fn guest_register_file_and_cycle_permissions() {
    // All single indices and both halves of all aligned pairs. Raw
    // encodings let LLVM assemble the unassigned register numbers.
    let mut cases = Vec::new();
    for index in 0..32u32 {
        let w = 0x6202_c000 | index;
        let r = 0x6a20_c002 | (index << 16);
        // G17 is the output mailbox on V68, but the vendor simulator
        // maps it to a newer read-only PMU extension. Compare reset
        // reads here. hardware::guest checks both mailbox write paths.
        if index == 17 {
            cases.push(("G17 reset".into(), format!(".word {r:#x}")));
            continue;
        }
        cases.push((
            format!("G{index}"),
            format!("r2=##0xaabbddef\n.word {w:#x}\n.word {r:#x}"),
        ));
    }
    for index in (0..32u32).step_by(2) {
        let w = 0x6302_c000 | index;
        let r = 0x6820_c004 | (index << 16);
        for half in 0..2 {
            if index == 16 {
                cases.push((
                    format!("G17:16 reset +{half}"),
                    format!(".word {r:#x}\n r2=r{}", 4 + half),
                ));
                continue;
            }
            cases.push((
                format!("pair G{index}+{half}"),
                format!(
                    "r2=##0x9abcdef7\n r3=##0x1234abcd\n.word {w:#x}\n.word {r:#x}\n r2=r{}",
                    4 + half
                ),
            ));
        }
    }
    // Seed once. The simulator's hexagon_set_sys_pcycle_count_low
    // ORs the old high half into a subsequent low write.
    cases.push((
        "PCYCLE seed".into(),
        "r4=##0xa5a51002\n r5=##0x11223344\n .word 0x6d04c01e\n .word 0x6d04c030
         r4=##0x3456789a\n r5=##0x01234567\n .word 0x6d04c032\n .word 0x6e9ec002"
            .into(),
    ));
    for grants in [0u32, 1 << 23, 1 << 24, 3 << 23] {
        let init = format!("r8=##{grants:#x}\n ssr=r8\n isync");
        for index in 24..=29u32 {
            let r = 0x6a20_c002 | (index << 16);
            cases.push((
                format!("flags {grants:x} G{index}"),
                format!("{init}\n.word {r:#x}"),
            ));
        }
    }
    // Return to an unprivileged saved Guest context. No S accesses
    // follow. The final trap transfers to the default Monitor vector.
    cases.push(("Guest pair".into(),"r8=##0x90000\n ssr=r8\n isync\n r4=##0xcc775533\n r5=##0x5a5a55aa\n.word 0x6304c002\n.word 0x6822c002".into()));
    cases.push(("Guest high half".into(), "r2=r3".into()));
    let Some((image, data)) = oracle(&firmware(&cases), cases.len()) else {
        return;
    };
    check(&cases, &image, &data);
}

/// Both system emulators return zero even after nonzero array writes.
/// Compare only their independently observable reset and register
/// behavior here. The PRM tests cover written contents and invalidation.
#[test]
fn instruction_cache_reset_selectors_and_nonclobbering_writes() {
    let mut cases = Vec::new();
    for index in [0u32, 1, 2, 3, 0x1ffc, 0x3fff, u32::MAX] {
        for insn in [
            "r2=ictagr(r4)",
            "r2=icdatar(r4)",
            "ictagw(r4,r6)",
            "icdataw(r4,r6)",
            "icinvidx(r4)",
        ] {
            cases.push((
                format!("{insn} {index:#x}"),
                format!("r2=##0x12456789\n r4=##{index}\n r6=#0\n {insn}"),
            ));
        }
    }
    let Some((image, expected)) = oracle(&firmware(&cases), cases.len()) else {
        return;
    };
    check(&cases, &image, &expected);
}

#[test]
fn thread_priority_and_software_id() {
    // All four Pt encodings name thread zero. Out-of-range selectors
    // are undefined and must not reach either system simulator.
    let mut cases = Vec::new();
    for p in 0..4 {
        for value in [0u32, 1, 0x7f, 0x80, 0xff, 0xdead_beef, 0xffff_ff00] {
            cases.push((
                format!("P{p} STID.PRIO={value:#x}"),
                format!("r5=##0x230012\n stid=r5\n r5=#0\n p{p}=r5\n r4=##{value:#x}\n setprio(p{p},r4)\n r2=stid"),
            ));
        }
    }
    let source = firmware(&cases);
    for system in [System::Qualcomm, System::Upstream] {
        let Some((image, expected)) = system_oracle(&source, cases.len(), system) else {
            return;
        };
        check(&cases, &image, &expected);
    }
}

#[test]
fn thread_masks_and_resume_of_running_thread() {
    let cases: Vec<_> = [
        ("start", 0u32),
        ("nmi", 0),
        ("resume", 0),
        ("resume", 1),
        ("resume", u32::MAX),
    ]
    .into_iter()
    .map(|(op, mask)| {
        (
            format!("{op} thread mask {mask:#x}"),
            format!("r4=##{mask:#x}\n {op}(r4)\n r2=modectl"),
        )
    })
    .collect();
    let source = firmware(&cases);
    for system in [System::Qualcomm, System::Upstream] {
        let Some((image, expected)) = system_oracle(&source, cases.len(), system) else {
            return;
        };
        check(&cases, &image, &expected);
    }
}

/// Run the complete two-thread firmware through all engines. Also
/// isolate the worker by projecting each observed MODECTL onto bit zero.
#[test]
fn wait_resume_and_stop_observed_by_an_independent_thread() {
    use rax::vm::vcpu::VcpuExit;
    const WORKER: usize = 0x300;
    for ignored in [0i32, -1] {
        let mut source = format!(
            ".text\n.global _start\n_start:\n jump body
         .org 0x20\n rte\n .org {START}\nbody:
         r0=#0\n ssr=r0\n isync
         r8=##{DATA}\n r4=#{ignored}\n r10=htid\n r10=and(r10,#15)
         p0=cmp.eq(r10,#0)\n if (!p0) jump worker
         r4=#2\n start(r4)
        watch:\n r6=modectl\n p0=tstbit(r6,#17)\n if (!p0) jump watch
         resume(r4)
        finish:\n r7=modectl\n p0=tstbit(r7,#1)\n if (p0) jump finish
         r5=memw(r8)\n jump report\n .org 0x200\nreport:\n"
        );
        for reg in [6, 5, 7] {
            source.push_str(&format!(" r1=##{DATA}\n memw(r1)=r{reg}\n"));
            for _ in 0..4 {
                source.push_str(" r0=#3\n trap0(#0)\n r1=add(r1,#1)\n");
            }
        }
        source.push_str(&format!(
            " r0=#24\n r1=#0\n r2=#0\n trap0(#0)\n jump .
         .org {WORKER}\nworker:\n wait(r4)\n r5=modectl\n memw(r8)=r5\n stop(r4)\n jump .\n"
        ));
        let Some((image, data)) = system_oracle(&source, 3, System::UpstreamCoordinator) else {
            return;
        };
        let observed: Vec<_> = data
            .chunks_exact(4)
            .map(|w| {
                let mode = u32::from_le_bytes(w.try_into().unwrap());
                assert_eq!(mode & !0x20002, 1, "coordinator must remain running");
                (mode >> 1) & 0x10001
            })
            .collect();
        assert_eq!(observed, [0x10001, 1, 0]);
        check_coordinator(&image, &data, 0x310);
        for level in [
            None,
            Some(OptLevel::O0),
            Some(OptLevel::O1),
            Some(OptLevel::O2),
        ] {
            let size = DATA + 4096;
            let ram = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), size)]).unwrap());
            ram.write_slice(&image, GuestAddress(0)).unwrap();
            let mut cpu = HexagonVcpu::new_hardware(0, ram.clone(), ISA, Endianness::Little);
            let mut r = HexagonRegisters::default();
            r.set_pc(WORKER as u32);
            r.r[8] = DATA as u32;
            r.r[4] = ignored as u32;
            let mut ctx = packet::context(&r);
            cpu.set_state(&CpuState::hexagon(r)).unwrap();
            let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
                unreachable!()
            };
            h.hardware = Some(Box::new(HexagonHardware::new(ISA)));
            let mut mem = FlatMemory::new(size);
            mem.load(0, &image);
            for k in 0..4 {
                let pc = WORKER + 4 * k;
                assert_eq!(cpu.current_pc(), pc as u64);
                let step = match level {
                    #[cfg(all(
                        feature = "smir-jit",
                        any(target_arch = "x86_64", target_arch = "aarch64")
                    ))]
                    Some(level) => {
                        let step = cpu.step_jit(level).unwrap();
                        if std::env::var_os("RAX_NO_JIT").is_none() {
                            assert_eq!(cpu.jit_stats().native_packets, k as u64 + 1);
                        }
                        step
                    }
                    _ => cpu.step_insn().unwrap(),
                };
                if k == 0 || k == 3 {
                    assert!(matches!(step, Some(VcpuExit::Hlt)));
                } else {
                    assert!(step.is_none());
                }
                let mode = cpu.hardware().unwrap().read(17);
                assert_eq!(mode, observed[[0, 1, 1, 2][k]]);
                if let Some(level) = level {
                    let word = u32::from_le_bytes(image[pc..pc + 4].try_into().unwrap());
                    let f = packet::function_at(&[word], level, ISA, pc as u64);
                    let result = SmirInterpreter::new().execute_block(
                        &mut ctx,
                        &mut mem,
                        f.entry_block().unwrap(),
                    );
                    assert!(matches!(result, BlockResult::Exit(ExitReason::Halt)));
                    assert_eq!(ctx.pc, cpu.current_pc());
                    let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
                        unreachable!()
                    };
                    assert_eq!(h.hardware.as_deref(), cpu.hardware());
                    if k == 0 {
                        assert!(h.hardware.as_deref_mut().unwrap().resume_thread());
                    }
                }
                if k == 0 {
                    cpu.wake();
                }
            }
            let mut bytes = [0u8; 4];
            ram.read_slice(&mut bytes, GuestAddress(DATA as u64))
                .unwrap();
            assert_eq!(u32::from_le_bytes(bytes), observed[1]);
            if level.is_some() {
                mem.read(DATA as u64, &mut bytes).unwrap();
                assert_eq!(u32::from_le_bytes(bytes), observed[1]);
            }
        }
    }
    eprintln!("Hexagon upstream: 6 cross-thread MODECTL observations checked");
}

#[test]
fn data_and_unified_tag_reset_and_maintenance() {
    // Both simulators stub explicit writes. Compare zero reset and
    // preservation through each maintenance operation and through a
    // zero-valued write. Nonzero tags have separate PRM expectations.
    let mut cases = Vec::new();
    for (level, selectors) in [
        ("dc", [0u32, 1, 0x20, 0x7e3]),
        ("l2", [0, 1, 0x100, 0x3ff07]),
    ] {
        for index in selectors {
            for op in ["read", "zero", "cleanidx", "invidx", "cleaninvidx", "kill"] {
                let action = match op {
                    "read" => String::new(),
                    "zero" => format!("{level}tagw(r4,r6)"),
                    "kill" => format!("{level}kill"),
                    _ => format!("{level}{op}(r4)"),
                };
                cases.push((
                    format!("{level} {op} index={index:#x}"),
                    format!(
                        "r2=##0x51ec7777\n r4=##{index:#x}\n r6=#0\n {action}\n r2={level}tagr(r4)"
                    ),
                ));
            }
        }
        // Slot 0 uses the old selector even when its peer writes Rs.
        cases.push((
            format!("{level} ALU companion"),
            format!("r4=#1\n {{ r4=#2\n r2={level}tagr(r4) }}\n r2=add(r4,r2)"),
        ));
    }
    for system in [System::Qualcomm, System::Upstream] {
        let Some((image, expected)) = system_oracle(&firmware(&cases), cases.len(), system) else {
            return;
        };
        check(&cases, &image, &expected);
    }
}

#[test]
fn global_l2_completion_and_physical_range_inputs() {
    // The pinned system emulators do no cache work. They can still
    // verify decode, pair preservation, and status after a drain.
    let mut cases = Vec::new();
    for action in [
        "l2kill",
        "l2gclean",
        "l2gcleaninv",
        "l2gunlock",
        "l2gclean(r7:6)",
        "l2gcleaninv(r7:6)",
    ] {
        for result in ["r6", "r7", "syscfg", "l2tagr(r4)"] {
            cases.push((format!("{action} {result}"),
                format!("r6=##0xa5800001\n r7=##0xf5800000\n r4=##0x3ff07\n {action}\n isync\n r2={result}")));
        }
    }
    for system in [System::Qualcomm, System::Upstream] {
        let Some((image, expected)) = system_oracle(&firmware(&cases), cases.len(), system) else {
            return;
        };
        check(&cases, &image, &expected);
    }
}

#[test]
fn l2_address_lock_predicates_and_old_arithmetic_peers() {
    // The pinned emulators always report success. Use a single live
    // line, and compare the full predicate, input and ALU peer effects.
    let mut cases = Vec::new();
    for p in 0..4 {
        for address in [0u32, 0x1ff, 0xffff_ff81] {
            cases.push((format!("lock P{p} at {address:#x}"),format!(
                "r4=##{address:#x}\n p{p}=cmp.eq(r4,#1)\n {{r4=add(r4,#1)\n p{p}=l2locka(r4)}}\n r2=p{p}"
            )));
            cases.push((
                format!("unlock peer {p}"),
                format!("r4=##{address:#x}\n {{r4=add(r4,#1)\n l2unlocka(r4)}}\n r2=r4"),
            ));
        }
    }
    for system in [System::Qualcomm, System::Upstream] {
        let Some((image, expected)) = system_oracle(&firmware(&cases), cases.len(), system) else {
            return;
        };
        check(&cases, &image, &expected);
    }
}

#[test]
fn dma_idle_sync_and_defined_zero_config_ports() {
    // The pinned translators implement no data engine. Compare only
    // values independently known to be zero in the idle state.
    let mut cases = Vec::new();
    for index in [0u32, 1, 4] {
        for write in [false, true] {
            let action = if write { ".word 0xa801c2c0" } else { "" };
            cases.push((
                format!("idle DM{index} write={write}"),
                format!("r1=#{index}\n r2=#0\n {action}\n r2=#-1\n .word 0xa801c0a2"),
            ));
        }
    }
    for (name, action) in [
        ("start null and poll", "r1=#0\n dmstart(r1)\n r2=dmpoll"),
        ("wait idle", "r2=dmwait"),
        ("pause idle", "r2=dmpause"),
        ("resume idle and wait", "r1=#0\n dmresume(r1)\n r2=dmwait"),
    ] {
        cases.push((name.into(), format!("r2=#-1\n {action}")));
    }
    for (name, word) in [("dmsyncht", 0xa800_c0e2u32), ("dmtlbsynch", 0xa800_c1e2)] {
        cases.push((name.into(), format!("r2=#-1\n .word {word:#x}")));
    }
    for system in [System::Qualcomm, System::Upstream] {
        let Some((image, expected)) = system_oracle(&firmware(&cases), cases.len(), system) else {
            return;
        };
        check(&cases, &image, &expected);
    }
}

#[test]
fn discovered_dma_version_matches_v68n_configuration_table() {
    // The older "sim" board lacks this field. The pinned V68N_1024
    // profile advertises version 1 even though its commands are stubs.
    let cases = [(
        "DMA version".into(),
        "r0=#104\n r1=cfgbase\n r1=asl(r1,#5)\n r2=memw_phys(r0,r1)".into(),
    )];
    let Some((image, expected)) = system_oracle(&firmware(&cases), cases.len(), System::Upstream)
    else {
        return;
    };
    assert_eq!(&expected[..], &1u32.to_le_bytes());
    check(&cases, &image, &expected);
}

/// Independent cores for architectural execution and SMIR. Keep the two
/// schedulers in lockstep and stop before the reporting code reuses DATA.
fn check_coordinator(image: &[u8], expected: &[u8], stop_pc: u64) {
    use rax::isa::hexagon::HexagonCore;
    use rax::vm::vcpu::VcpuExit;
    for level in [
        None,
        Some(OptLevel::O0),
        Some(OptLevel::O1),
        Some(OptLevel::O2),
    ] {
        let size = DATA + 4096;
        let ram = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), size)]).unwrap());
        ram.write_slice(image, GuestAddress(0)).unwrap();
        let core = HexagonCore::new(ISA, 2).unwrap();
        let mut cpus = [0, 1].map(|id| core.vcpu(id, ram.clone(), Endianness::Little).unwrap());
        let shared = HexagonCore::new(ISA, 2).unwrap();
        let mut contexts = [0, 1].map(|id| {
            let mut ctx = packet::context(&HexagonRegisters::default());
            let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
                unreachable!()
            };
            h.hardware = Some(shared.hardware(id).unwrap());
            h.core = Some(shared.clone().into());
            ctx
        });
        let mut mem = FlatMemory::new(size);
        mem.load(0, image);
        for tick in 0..256 {
            if cpus[0].current_pc() == 0x200 {
                break;
            }
            let id = tick % 2;
            let cpu = &mut cpus[id];
            let pc = cpu.current_pc();
            let step = match level {
                #[cfg(all(
                    feature = "smir-jit",
                    any(target_arch = "x86_64", target_arch = "aarch64")
                ))]
                Some(level) => {
                    let step = cpu.step_jit(level).unwrap();
                    if std::env::var_os("RAX_NO_JIT").is_none() {
                        assert_eq!(cpu.jit_stats().fallbacks, 0, "thread {id} PC {pc:#x}");
                        assert_eq!(cpu.jit_stats().native_packets, cpu.instruction_count());
                    }
                    step
                }
                _ => cpu.step_insn().unwrap(),
            };
            assert!(
                matches!(step, None | Some(VcpuExit::Hlt)),
                "{id} {pc:x} {step:?}"
            );
            if let Some(level) = level {
                let ctx = &mut contexts[id];
                let mut words = vec![];
                for word in image[pc as usize..].chunks_exact(4).take(4) {
                    let w = u32::from_le_bytes(word.try_into().unwrap());
                    words.push(w);
                    if matches!(w >> 14 & 3, 0 | 3) {
                        break;
                    }
                }
                let f = packet::control_function_at(&words, level, ISA, pc);
                let result =
                    SmirInterpreter::new().execute_block(ctx, &mut mem, f.entry_block().unwrap());
                assert!(
                    matches!(
                        result,
                        BlockResult::Exit(ExitReason::Halt) | BlockResult::Continue(_)
                    ),
                    "{id} {pc:x} {result:?}"
                );
                assert_eq!(
                    (ctx.pc, ctx.insn_count),
                    (cpu.current_pc(), cpu.instruction_count()),
                    "{id} {pc:x} {level:?}"
                );
                let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                    unreachable!()
                };
                assert_eq!(
                    h.hardware.as_deref(),
                    cpu.hardware(),
                    "{id} {pc:x} {level:?}"
                );
                assert_eq!(h.r, packet::regs(cpu).r);
            }
        }
        assert_eq!(
            (cpus[0].current_pc(), cpus[1].current_pc()),
            (0x200, stop_pc)
        );
        let r = packet::regs(&cpus[0]).r;
        let result = [r[6], r[5], r[7]].map(u32::to_le_bytes);
        assert_eq!(result.as_flattened(), expected, "dual thread {level:?}");
        let mut bytes = [0; 4];
        ram.read_slice(&mut bytes, GuestAddress(DATA as u64))
            .unwrap();
        assert_eq!(bytes, expected[4..8]);
        if level.is_some() {
            mem.read(DATA as u64, &mut bytes).unwrap();
            assert_eq!(bytes, expected[4..8]);
        }
    }
}

/// A nonzero thread writes its own STID and suspends. The coordinator
/// sets the worker's priority and routes interrupt 31 to neither thread.
/// After wakeup the worker observes STID, then changes its local IMASK.
#[test]
fn peer_mask_assignment_and_priority_are_visible_across_wait() {
    let mut source = format!(
        ".text\n.global _start\n_start:\n jump body
         .org 0x20\n rte\n .org {START}\nbody:
         r0=#0\n ssr=r0\n isync
         r8=##{DATA}\n r4=#2\n r10=htid\n r10=and(r10,#15)
         p0=cmp.eq(r10,#0)\n if (!p0) jump worker
         start(r4)
        watch:\n r6=modectl\n p0=tstbit(r6,#17)\n if (!p0) jump watch
         r9=#1\n p2=r9\n r3=##0xa7fa\n setimask(p2,r3)
         r3=getimask(r9)\n r2=##0x1f0003\n iassignw(r2)\n r6=iassignr(r2)
         r3=asl(r3,#8)\n r6=or(r3,r6)\n r2=#123\n setprio(p2,r2)\n resume(r4)
        finish:\n r7=modectl\n p0=tstbit(r7,#1)\n if (p0) jump finish
         r5=memw(r8)\n r7=getimask(r9)\n jump report\n .org 0x200\nreport:\n"
    );
    for reg in [6, 5, 7] {
        source.push_str(&format!(" r1=##{DATA}\n memw(r1)=r{reg}\n"));
        for _ in 0..4 {
            source.push_str(" r0=#3\n trap0(#0)\n r1=add(r1,#1)\n");
        }
    }
    source.push_str(
        " r0=#24\n r1=#0\n r2=#0\n trap0(#0)\n jump .
         .org 0x300\nworker:\n r5=#62\n stid=r5\n wait(r4)\n r5=stid\n memw(r8)=r5
         r5=#0x5a17\n imask=r5\n stop(r4)\n jump .\n",
    );
    let Some((image, data)) = system_oracle(&source, 3, System::UpstreamCoordinator) else {
        return;
    };
    let expected = [0x00a7_fa03u32, 0x007b_003e, 0x8000_5a17].map(u32::to_le_bytes);
    assert_eq!(data, expected.as_flattened());
    check_coordinator(&image, &data, 0x320);
    eprintln!(
        "Hexagon upstream: 3 cross-thread assignment, priority and IMASK observations checked"
    );
}

/// A pre-V81 S10 transfer preserves the high half. SETIMASK instead
/// writes all 32 bits. Pin the older vendor simulator's two conflicting
/// results explicitly so neither model can silently change the comparison.
#[test]
fn ordinary_imask_writes_preserve_high_lines_and_assignment_reaches_all_32() {
    let split = [
        (
            "direct".into(),
            "r4=##0xaaaa5a17\n imask=r4\n r2=imask".into(),
        ),
        (
            "selected".into(),
            "r5=#0\n p2=r5\n r4=##0xc5c5a741\n setimask(p2,r4)\n r2=getimask(r5)".into(),
        ),
        (
            "preserve".into(),
            "r4=##0x8282beef\n imask=r4\n r2=imask".into(),
        ),
    ];
    let Some((_, vendor)) = oracle(&firmware(&split), split.len()) else {
        return;
    };
    let legacy = [0xaaaa_5a17u32, 0x0000_a741, 0x8282_beef].map(u32::to_le_bytes);
    assert_eq!(
        vendor,
        legacy.as_flattened(),
        "Qualcomm simulator IMASK behavior changed"
    );
    let mut cases = split.to_vec();
    for line in 0..32u32 {
        for set in 0..=1 {
            let init = if set == 0 { u32::MAX } else { 0 };
            cases.push((format!("assignment {line} <- {set}"), format!(
                "r4=##{init:#x}\n setimask(p2,r4)\n r4=##{:#x}\n iassignw(r4)\n r2=getimask(r5)",
                line << 16 | set
            )));
            cases.push((format!("read assignment {line}"), "r2=iassignr(r4)".into()));
        }
    }
    let Some((image, data)) = system_oracle(&firmware(&cases), cases.len(), System::Upstream)
    else {
        return;
    };
    let expected = [0x0000_5a17u32, 0xc5c5_a741, 0xc5c5_beef].map(u32::to_le_bytes);
    assert_eq!(&data[..12], expected.as_flattened());
    for (line, row) in data[12..].chunks_exact(16).enumerate() {
        let bit = 1u32 << line;
        assert_eq!(row, [!bit, 0, bit, 1].map(u32::to_le_bytes).as_flattened());
    }
    check(&cases, &image, &data);
}

/// With SCHEDCFG.EN, each line goes to the eligible thread with the
/// largest numeric STID.PRIO. The winner stores HTID+1 from the handler.
#[test]
fn scheduled_interrupt_steering_uses_priority_enable_and_per_line_mask() {
    for (a, b, ie, masked, winner) in [
        (200, 10, true, false, 1u32),
        (10, 200, true, false, 2),
        (0, 255, false, false, 1),
        (0, 255, true, true, 1),
    ] {
        let mut source = format!(
            ".text\n.global _start\n_start:\n jump body
             .org 0x20\n rte\n .org 0x5c\n jump irq\n .org 0x80\nirq:
             r14=htid\n r14=and(r14,#15)\n r14=add(r14,#1)\n memw(r8)=r14\n rte
             .org {START}\nbody:
             r0=#0\n ssr=r0\n isync
             r8=##{DATA}\n r4=#2\n r10=htid\n r10=and(r10,#15)
             p0=cmp.eq(r10,#0)\n if (!p0) jump worker
             r3=#16\n syscfg=r3\n r3=#0x107\n .word 0x6703c019
             r3=##{prio0}\n stid=r3\n r3=##0x40000\n ssr=r3\n isync
             start(r4)
            watch:\n r6=modectl\n p0=tstbit(r6,#17)\n if (!p0) jump watch
             r3=##0x70000\n r6=iassignr(r3)\n r3=#128\n swi(r3)
            poll:\n r5=memw(r8)\n p0=cmp.eq(r5,#0)\n if (p0) jump poll
             resume(r4)
            finish:\n r7=modectl\n p0=tstbit(r7,#1)\n if (p0) jump finish
             jump report\n .org 0x200\nreport:\n",
            prio0 = a << 16
        );
        for reg in [6, 5, 7] {
            source.push_str(&format!(" r1=##{DATA}\n memw(r1)=r{reg}\n"));
            for _ in 0..4 {
                source.push_str(" r0=#3\n trap0(#0)\n r1=add(r1,#1)\n");
            }
        }
        source.push_str(&format!(
            " r0=#24\n r1=#0\n r2=#0\n trap0(#0)\n jump .
             .org 0x300\nworker:\n r3=##{prio1}\n stid=r3\n r3=#{mask}\n imask=r3
             r3=##{status}\n ssr=r3\n isync\n wait(r4)\n jump done
             .org 0x340\ndone:\n stop(r4)\n jump .\n",
            prio1 = b << 16,
            mask = u32::from(masked) << 7,
            status = u32::from(ie) << 18
        ));
        let Some((image, data)) = system_oracle(&source, 3, System::UpstreamCoordinator) else {
            return;
        };
        let expected = [u32::from(masked) << 1, winner, 1].map(u32::to_le_bytes);
        assert_eq!(
            data,
            expected.as_flattened(),
            "priorities {a} {b}, IE={ie}, mask={masked}"
        );
        check_coordinator(&image, &data, 0x344);
    }
    eprintln!("Hexagon upstream: 12 cross-thread interrupt steering observations checked");
}

/// PPD[9:0] encodes page size. Preserve the entire entry, and probe
/// the first, last and both neighboring pages for each size. A zero
/// size field must not borrow a set bit from the physical page number.
#[test]
fn jtlb_size_field_ends_before_physical_bit_ten() {
    let mut cases = Vec::new();
    let mut expected = Vec::new();
    let key = 0x07f8_0000u32;
    let markers = (0..10).map(|n| (0x0180_0000 | (1u32 << n), 1u32 << (2 * n)));
    let zero = [
        0x0100_0000,
        0x0100_0400,
        0x0100_0800,
        0x0180_0000,
        0xf7ff_fc00,
    ]
    .map(|lo| (lo, 1));
    for (lo, pages) in markers.chain(zero) {
        cases.push((
            format!("PPD readback {lo:#x}"),
            format!(
                "r4=##{lo:#x}\n r5=##{:#x}\n r6=#60\n tlbw(r5:4,r6)\n isync\n r3:2=tlbr(r6)",
                0x8000_0000 | key
            ),
        ));
        expected.push(lo);
        for (page, result) in [
            (key - 1, 0x8000_0000),
            (key, 60),
            (key + pages - 1, 60),
            (key + pages, 0x8000_0000),
        ] {
            cases.push((
                format!("PPD {lo:#x} page {page:#x}"),
                format!("r7=##{page:#x}\n r2=tlbp(r7)"),
            ));
            expected.push(result);
        }
    }
    let source = firmware(&cases);
    let Some((image, data)) = system_oracle(&source, cases.len(), System::Upstream) else {
        return;
    };
    let bytes: Vec<_> = expected.iter().flat_map(|x| x.to_le_bytes()).collect();
    compare(&cases, "upstream PPD field", &bytes, &data);
    let Some((_, legacy)) = oracle(&source, cases.len()) else {
        return;
    };
    // The older model scans the entire PPD and admits the adjacent
    // addresses too. Pin both differences for each of the last four rows.
    for row in expected
        .chunks_exact_mut(5)
        .filter(|r| r[0] & 0x3ff == 0 && r[0] & 0xff_fc00 != 0)
    {
        row[1] = 60;
        row[4] = 60;
    }
    let bytes: Vec<_> = expected.iter().flat_map(|x| x.to_le_bytes()).collect();
    compare(&cases, "legacy simulator PPD field", &bytes, &legacy);
    check(&cases, &image, &data);
}
