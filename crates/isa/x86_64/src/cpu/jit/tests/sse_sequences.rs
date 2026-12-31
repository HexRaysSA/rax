//! Instructions that only a host without AVX2 runs as a sequence of others, and
//! the time of such sequences.

use rax_smir_x86_64::host::has_avx512;
use rax_smir_x86_64::lower::X86_64Lowerer;

use super::super::profile::InsnClass;
use super::census::differential::check_from;
use super::census::machine::{Machine, Mode};
use super::host::{HostLevel, REDUCED};
use super::random_operands::{host_name, on_level};
use super::split_blocks::{on_every_level, randomize};

/// The lengths of `PCMPESTRM` and `PCMPESTRI` are signed and saturate, and W
/// selects their size. The legacy and the VEX form have the same result.
#[test]
fn explicit_string_lengths_match_the_interpreter() {
    const LENGTHS: [u64; 10] = [
        0,
        1,
        7,
        16,
        17,
        u64::MAX,
        -9i64 as u64,
        i32::MIN as u32 as u64,
        0xFFFF_FFFF_0000_0003,
        1 << 32,
    ];

    on_every_level(|| {
        let mut native = Machine::new(Mode::Long);
        let mut direct = Machine::new(Mode::Long);
        for opcode in [0x60, 0x61] {
            // The operands are XMM1 and XMM2.
            let insns: [&[u8]; 4] = [
                &[0x66, 0x0F, 0x3A, opcode, 0xCA, 0x18],
                &[0x66, 0x48, 0x0F, 0x3A, opcode, 0xCA, 0x18],
                &[0xC4, 0xE3, 0x79, opcode, 0xCA, 0x18],
                &[0xC4, 0xE3, 0xF9, opcode, 0xCA, 0x18],
            ];
            for (insn, first) in insns.iter().flat_map(|&insn| LENGTHS.map(|n| (insn, n))) {
                for second in LENGTHS {
                    let adjust = |machine: &mut Machine, seed| {
                        randomize(machine, seed);
                        machine.cpu.regs.rax = first;
                        machine.cpu.regs.rdx = second;
                    };
                    let found = check_from(&mut native, &mut direct, insn, &adjust);
                    let found = found.expect("the instruction has a region");
                    let what = format!("{insn:02x?} {first:#x} {second:#x}");
                    assert!(found.is_empty(), "{what}: {}", found[0]);
                }
            }
        }
    });
}

/// `VZEROUPPER` and `VZEROALL` clear the first 16 registers above XMM or
/// completely, up to bit 511. Outside 64-bit mode, they change only eight.
#[test]
fn vector_zero_instructions_change_the_registers_of_their_mode() {
    on_every_level(|| {
        for (mode, count) in [(Mode::Long, 16), (Mode::Protected32, 8)] {
            for (clears_all, insn) in [(false, [0xC5, 0xF8, 0x77]), (true, [0xC5, 0xFC, 0x77])] {
                compare_vector_zero(mode, count, clears_all, &insn);
            }
        }
    });
}

fn compare_vector_zero(mode: Mode, count: usize, clears_all: bool, insn: &[u8]) {
    let mut machine = Machine::new(mode);
    let pc = machine.load(&[insn, &[0xF4]].concat());
    let region = machine.cpu.jit_compile_region().unwrap().unwrap();
    let class = region.profile.class_at(pc);
    assert_eq!(class, Some(InsnClass::Native), "{mode:?} {insn:02x?}");
    for is_native in [false, true] {
        let what = format!("{mode:?} {insn:02x?} native {is_native}");
        machine.reset_cpu();
        machine.cpu.regs.rip = pc;
        randomize(&mut machine, 0);
        let mut expected = machine.cpu.regs.clone();
        for register in 0..count {
            if clears_all {
                expected.xmm[register] = [0; 2];
            }
            expected.ymm_high[register] = [0; 2];
            expected.zmm_high[register] = [0; 4];
        }
        if is_native {
            machine.cpu.jit_run_region(&region);
        } else {
            machine.cpu.step().unwrap();
        }
        let regs = &machine.cpu.regs;
        assert_eq!(regs.rip, pc + insn.len() as u64, "{what}");
        assert_eq!(regs.rflags, expected.rflags, "{what}");
        assert_eq!(regs.xmm, expected.xmm, "{what}");
        assert_eq!(regs.ymm_high, expected.ymm_high, "{what}");
        assert_eq!(regs.zmm_high, expected.zmm_high, "{what}");
        assert_eq!(regs.zmm_ext, expected.zmm_ext, "{what}");
    }
}

/// Instructions with the operands XMM1, XMM2 and XMM3, or `[RBX]`.
const TIMED: [(&str, &[u8]); 16] = [
    ("vpaddd xmm", &[0xC5, 0xE9, 0xFE, 0xCB]),
    ("vpaddd ymm", &[0xC5, 0xED, 0xFE, 0xCB]),
    ("vpaddd zmm{k1}", &[0x62, 0xF1, 0x6D, 0x49, 0xFE, 0xCB]),
    ("vaddps ymm", &[0xC5, 0xEC, 0x58, 0xCB]),
    ("vfmadd213sd xmm", &[0xC4, 0xE2, 0xE9, 0xA9, 0xCB]),
    ("vfmadd213ps ymm", &[0xC4, 0xE2, 0x6D, 0xA8, 0xCB]),
    ("vfmadd213pd ymm", &[0xC4, 0xE2, 0xED, 0xA8, 0xCB]),
    ("vcvtph2ps ymm", &[0xC4, 0xE2, 0x7D, 0x13, 0xCB]),
    ("vcvtps2ph ymm", &[0xC4, 0xE3, 0x7D, 0x1D, 0xCB, 0]),
    ("vpsllvd ymm", &[0xC4, 0xE2, 0x6D, 0x47, 0xCB]),
    ("vpermd ymm", &[0xC4, 0xE2, 0x6D, 0x36, 0xCB]),
    (
        "vpternlogd zmm",
        &[0x62, 0xF3, 0x6D, 0x48, 0x25, 0xCB, 0x96],
    ),
    ("vptest ymm", &[0xC4, 0xE2, 0x7D, 0x17, 0xCB]),
    ("vpcmpistri xmm", &[0xC4, 0xE3, 0x79, 0x63, 0xCB, 0x1A]),
    ("vmovups ymm, [rbx]", &[0xC5, 0xFC, 0x10, 0x0B]),
    ("vmaskmovps [rbx], ymm", &[0xC4, 0xE2, 0x6D, 0x2E, 0x0B]),
];

/// `RAX_JIT_HOST_BASELINE` selects this code. A process reads the variable once,
/// so the test runs again in another one.
#[test]
fn the_environment_can_select_the_sequences() {
    const VARIABLE: &str = "RAX_JIT_HOST_BASELINE";
    const NAME: &str = "cpu::jit::tests::sse_sequences::the_environment_can_select_the_sequences";

    if std::env::var_os(VARIABLE).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", NAME])
            .env(VARIABLE, "sse4.2")
            .output()
            .unwrap();
        let report = String::from_utf8_lossy(&output.stdout);
        assert!(output.status.success(), "{report}");
        assert!(report.contains("test result: ok. 1 passed"), "{report}");
        return;
    }
    assert!(!has_avx512() && !X86_64Lowerer::split_blocks_use_ymm());
    let mut native = Machine::new(Mode::Long);
    let mut direct = Machine::new(Mode::Long);
    for (name, insn) in TIMED {
        let found = check_from(&mut native, &mut direct, insn, &randomize);
        let found = found.expect("the instruction has a region");
        assert!(found.is_empty(), "{name}: {}", found[0]);
    }
}

/// Copies of an instruction in the loop of [`time`].
const COPIES: usize = 7;

/// Nanoseconds per instruction of a loop with [`COPIES`] of `insn` in native code
/// for `level`, or in the interpreter.
fn time(level: Option<Option<HostLevel>>, insn: &[u8]) -> f64 {
    const MEASUREMENTS: usize = 9;
    let passes: u64 = if level.is_some() { 20_000 } else { 1_000 };

    let mut code = insn.repeat(COPIES);
    // DEC ESI; JNZ; HLT
    let distance = -(code.len() as i64 + 4);
    code.extend([0xFF, 0xCE, 0x75, distance as u8, 0xF4]);
    let mut machine = Machine::new(Mode::Long);
    let pc = machine.load(&code);
    let region = level.map(|level| {
        let compile = || machine.cpu.jit_compile_region().unwrap().unwrap();
        on_level(level, compile)
    });
    let mut run = || {
        machine.reset_cpu();
        machine.cpu.regs.rip = pc;
        machine.cpu.regs.rsi = passes;
        // Elements between 1 and 2 in binary64, binary32 and binary16.
        let value = |index: u64| 0x3FF8_3C00_3FC0_3C00 + index * 0x0000_0010_0000_0010;
        let regs = &mut machine.cpu.regs;
        for register in 1..4 {
            let index = register as u64;
            regs.xmm[register] = [value(index), value(index + 7)];
            regs.ymm_high[register] = [value(index + 3), value(index + 1)];
        }
        regs.k[1] = 0x7777;
        let start = std::time::Instant::now();
        match &region {
            Some(region) => {
                machine.cpu.jit_run_region_with_budget(region, u64::MAX);
            }
            None => {
                for _ in 0..passes * (COPIES as u64 + 2) {
                    machine.cpu.step().unwrap();
                }
            }
        }
        let elapsed = start.elapsed().as_nanos() as f64;
        assert_eq!(machine.cpu.regs.rsi, 0, "{insn:02x?}");
        elapsed / (passes * COPIES as u64) as f64
    };
    (0..MEASUREMENTS)
        .map(|_| run())
        .fold(f64::INFINITY, f64::min)
}

#[test]
#[ignore = "measurement"]
fn measure_sequences_of_sse_instructions() {
    for (name, insn) in TIMED {
        let reduced = Some(REDUCED);
        println!(
            "[sse-sequences] {name:22} host={}: {:7.2} ns per instruction, host={}: {:7.2}, interpreter: {:7.2}",
            host_name(None),
            time(Some(None), insn),
            host_name(reduced),
            time(Some(reduced), insn),
            time(None, insn),
        );
    }
}
