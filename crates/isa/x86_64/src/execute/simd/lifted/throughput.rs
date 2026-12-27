//! Execution time of vector instructions in the interpreter, for comparisons
//! between its implementations. Run it with an optimized test profile:
//!
//! ```text
//! CARGO_PROFILE_DEV_OPT_LEVEL=3 CARGO_PROFILE_TEST_OPT_LEVEL=3 \
//!     cargo test -p rax-isa-x86_64 --lib -- --ignored --nocapture measure_vector_throughput
//! ```
//!
//! `RAX_THROUGHPUT_CASE` limits it to cases with this text in their names and
//! runs each of them 100 times as long, for example to profile one instruction.

use super::tests::{DATA, cpu};
use super::{evaluations, with_handlers, with_operations};
use std::hint::black_box;
use std::time::Instant;
use vm_memory::{Bytes, GuestAddress};

const CASES: [(&str, &[u8]); 61] = [
    ("addps xmm", &[0x0F, 0x58, 0xCA]),
    ("mulsd", &[0xF2, 0x0F, 0x59, 0xCA]),
    ("vaddps ymm", &[0xC5, 0xEC, 0x58, 0xCB]),
    ("vmulpd ymm", &[0xC5, 0xED, 0x59, 0xCB]),
    ("vaddps ymm, m", &[0xC5, 0xEC, 0x58, 0x0B]),
    ("vaddss", &[0xC5, 0xEA, 0x58, 0xCB]),
    ("vdivpd ymm", &[0xC5, 0xED, 0x5E, 0xCB]),
    ("vsqrtps ymm", &[0xC5, 0xFC, 0x51, 0xCA]),
    ("vminps ymm", &[0xC5, 0xEC, 0x5D, 0xCB]),
    ("vfmadd213ps ymm", &[0xC4, 0xE2, 0x6D, 0xA8, 0xCB]),
    ("vfmadd231sd", &[0xC4, 0xE2, 0xE9, 0xB9, 0xCB]),
    ("vcmpltps ymm", &[0xC5, 0xEC, 0xC2, 0xCB, 0x01]),
    // The result is zero, and not a NaN, in the next instruction.
    ("cmpnltps xmm", &[0x0F, 0xC2, 0xCA, 0x05]),
    ("ucomisd", &[0x66, 0x0F, 0x2E, 0xCA]),
    ("vucomiss", &[0xC5, 0xF8, 0x2E, 0xCA]),
    ("cvttsd2si", &[0xF2, 0x0F, 0x2C, 0xC2]),
    ("cvtsi2sd", &[0xF2, 0x0F, 0x2A, 0xC8]),
    ("cvtss2sd", &[0xF3, 0x0F, 0x5A, 0xCA]),
    ("cvtdq2ps xmm", &[0x0F, 0x5B, 0xCA]),
    ("cvttps2dq xmm", &[0xF3, 0x0F, 0x5B, 0xCA]),
    ("vcvtdq2ps ymm", &[0xC5, 0xFC, 0x5B, 0xCA]),
    ("vcvttps2dq ymm", &[0xC5, 0xFE, 0x5B, 0xCA]),
    ("vcvtps2pd ymm", &[0xC5, 0xFC, 0x5A, 0xCA]),
    ("vcvtpd2ps xmm", &[0xC5, 0xFD, 0x5A, 0xCA]),
    ("vhaddps ymm", &[0xC5, 0xEF, 0x7C, 0xCB]),
    ("haddps xmm", &[0xF2, 0x0F, 0x7C, 0xCA]),
    ("roundps xmm", &[0x66, 0x0F, 0x3A, 0x08, 0xCA, 0x01]),
    ("vroundpd ymm", &[0xC4, 0xE3, 0x7D, 0x09, 0xCA, 0x01]),
    ("dpps xmm", &[0x66, 0x0F, 0x3A, 0x40, 0xCA, 0xFF]),
    ("vaddps zmm", &[0x62, 0xF1, 0x6C, 0x48, 0x58, 0xCB]),
    ("vaddpd zmm{k}", &[0x62, 0xF1, 0xED, 0x49, 0x58, 0xCB]),
    ("vmulps zmm{k}{z}, m", &[0x62, 0xF1, 0x6C, 0xC9, 0x59, 0x0B]),
    ("vfmadd231ps zmm", &[0x62, 0xF2, 0x6D, 0x48, 0xB8, 0xCB]),
    (
        "vcmpltps k, zmm",
        &[0x62, 0xF1, 0x6C, 0x48, 0xC2, 0xD3, 0x01],
    ),
    ("vcvtdq2ps zmm", &[0x62, 0xF1, 0x7C, 0x48, 0x5B, 0xCA]),
    ("vmovdqu32 zmm{k}, m", &[0x62, 0xF1, 0x7E, 0x49, 0x6F, 0x0B]),
    ("vmovdqu32 m{k}, zmm", &[0x62, 0xF1, 0x7E, 0x49, 0x7F, 0x0B]),
    ("vpaddd zmm{k}, m", &[0x62, 0xF1, 0x6D, 0x49, 0xFE, 0x0B]),
    ("vaddph zmm", &[0x62, 0xF5, 0x6C, 0x48, 0x58, 0xCB]),
    ("vmulph xmm", &[0x62, 0xF5, 0x6C, 0x08, 0x59, 0xCB]),
    ("vaddsh", &[0x62, 0xF5, 0x6E, 0x08, 0x58, 0xCB]),
    ("vfmadd231ph zmm", &[0x62, 0xF6, 0x6D, 0x48, 0xB8, 0xCB]),
    ("vfmulcph zmm", &[0x62, 0xF6, 0x6E, 0x48, 0xD6, 0xCB]),
    ("vfmaddcph zmm", &[0x62, 0xF6, 0x6E, 0x48, 0x56, 0xCB]),
    ("vfmulcsh", &[0x62, 0xF6, 0x6E, 0x08, 0xD7, 0xCB]),
    ("vcvtph2ps ymm", &[0xC4, 0xE2, 0x7D, 0x13, 0xCA]),
    ("vcvtph2psx zmm", &[0x62, 0xF6, 0x7D, 0x48, 0x13, 0xCA]),
    ("vcvtps2phx ymm", &[0x62, 0xF5, 0x7D, 0x48, 0x1D, 0xCA]),
    ("vcvtph2pd zmm", &[0x62, 0xF5, 0x7C, 0x48, 0x5A, 0xCA]),
    ("vcvtpd2ph xmm", &[0x62, 0xF5, 0xFD, 0x48, 0x5A, 0xCA]),
    ("vcvtdq2ph ymm", &[0x62, 0xF5, 0x7C, 0x48, 0x5B, 0xCA]),
    ("vcvtph2w zmm", &[0x62, 0xF5, 0x7D, 0x48, 0x7D, 0xCA]),
    ("vcvtsi2sh", &[0x62, 0xF5, 0x66, 0x08, 0x2A, 0xC8]),
    ("vcvttsh2si", &[0x62, 0xF5, 0x7E, 0x08, 0x2C, 0xC2]),
    ("movups xmm, m", &[0x0F, 0x10, 0x0B]),
    ("movups m, xmm", &[0x0F, 0x11, 0x0B]),
    ("vmovups m, ymm", &[0xC5, 0xFC, 0x11, 0x0B]),
    ("vmovdqu8 zmm, m", &[0x62, 0xF1, 0x7F, 0x48, 0x6F, 0x0B]),
    ("vmovdqu8 m, zmm", &[0x62, 0xF1, 0x7F, 0x48, 0x7F, 0x0B]),
    ("vmovdqu8 zmm{k}, m", &[0x62, 0xF1, 0x7F, 0x49, 0x6F, 0x0B]),
    ("vmovdqu8 m{k}, zmm", &[0x62, 0xF1, 0x7F, 0x49, 0x7F, 0x0B]),
];

/// Instructions of loops as compilers emit them.
const LOOPS: [(&str, &[&[u8]]); 2] = [
    (
        "scalar loop",
        &[
            &[0xF2, 0x0F, 0x10, 0x0B],       // MOVSD XMM1, [RBX]
            &[0xF2, 0x0F, 0x59, 0xCA],       // MULSD XMM1, XMM2
            &[0xF2, 0x0F, 0x58, 0xD9],       // ADDSD XMM3, XMM1
            &[0xF2, 0x0F, 0x2C, 0xC3],       // CVTTSD2SI EAX, XMM3
            &[0xF2, 0x0F, 0x2A, 0xE0],       // CVTSI2SD XMM4, EAX
            &[0x66, 0x0F, 0x2E, 0xE3],       // UCOMISD XMM4, XMM3
            &[0xF2, 0x0F, 0x11, 0x5B, 0x40], // MOVSD [RBX + 0x40], XMM3
        ],
    ),
    (
        "packed loop",
        &[
            &[0x0F, 0x10, 0x0B],       // MOVUPS XMM1, [RBX]
            &[0x0F, 0x59, 0xCA],       // MULPS XMM1, XMM2
            &[0x0F, 0x58, 0xD9],       // ADDPS XMM3, XMM1
            &[0xF3, 0x0F, 0x5B, 0xE3], // CVTTPS2DQ XMM4, XMM3
            &[0x0F, 0x5B, 0xEC],       // CVTDQ2PS XMM5, XMM4
            &[0x0F, 0xC2, 0xEB, 0x01], // CMPLTPS XMM5, XMM3
            &[0x0F, 0x11, 0x5B, 0x40], // MOVUPS [RBX + 0x40], XMM3
        ],
    ),
];

/// Copies of the instructions in front of a branch to the first one.
const COPIES: usize = 16;
const ROUNDS: usize = 800;
/// The shortest of this many measurements counts.
const MEASUREMENTS: usize = 15;

/// Nanoseconds for each instruction of `body`, and the number of instructions
/// that `simd::ordinary` has completed. The result of a destructive form is an
/// operand of the next copy; all rounds begin with the same registers.
fn time(body: &[&[u8]], measurements: usize) -> (f64, u64) {
    let instructions = body.len() * COPIES;
    let mut code = body.concat().repeat(COPIES);
    let distance = -(code.len() as i32 + 5);
    code.push(0xE9);
    code.extend(distance.to_le_bytes());
    let (mut cpu, memory) = cpu(&code);
    // Elements between 1 and 2 in binary64, binary32 and binary16.
    let value = |index: u64| 0x3FF8_3C00_3FC0_3C00 + index * 0x0000_0010_0000_0010;
    for register in 0..16 {
        let index = register as u64;
        cpu.regs.xmm[register] = [value(index), value(index + 7)];
        cpu.regs.ymm_high[register] = [value(index + 3), value(index + 1)];
        cpu.regs.zmm_high[register] = [value(index); 4];
    }
    for offset in 0..8 {
        memory
            .write_obj(value(offset), GuestAddress(DATA + offset * 8))
            .unwrap();
    }
    cpu.regs.k[1] = 0x7777_7777_7777_7777;
    let start = cpu.regs.clone();
    let mut run = |rounds: usize| {
        for _ in 0..rounds {
            for _ in 0..=instructions {
                black_box(cpu.step().unwrap());
            }
            cpu.regs.xmm = start.xmm;
            cpu.regs.ymm_high = start.ymm_high;
        }
    };
    run(ROUNDS / 10);
    let best = (0..measurements)
        .map(|_| {
            let start = Instant::now();
            run(ROUNDS);
            start.elapsed().as_secs_f64()
        })
        .fold(f64::INFINITY, f64::min);
    let time = best * 1e9 / (ROUNDS * instructions) as f64;
    (time, cpu.ordinary_executions)
}

#[test]
#[ignore = "measures time"]
fn measure_vector_throughput() {
    println!(
        "{:20} {:>8} {:>8} {:>8}",
        "ns/instruction", "default", "exact", "handler"
    );
    let selection = std::env::var("RAX_THROUGHPUT_CASE").unwrap_or_default();
    let measurements = if selection.is_empty() {
        MEASUREMENTS
    } else {
        100 * MEASUREMENTS
    };
    for (name, insn) in CASES {
        if name.contains(&selection) {
            report(name, &[insn], measurements);
        }
    }
    for (name, body) in LOOPS {
        if name.contains(&selection) {
            report(name, body, measurements);
        }
    }
}

/// Print the time that each implementation needs for `body`.
fn report(name: &str, body: &[&[u8]], measurements: usize) {
    let before = evaluations();
    let (default, ordinary) = time(body, measurements);
    let lifted = evaluations() - before;
    let (exact, _) = with_operations(|| time(body, measurements));
    let (handler, _) = with_handlers(|| time(body, measurements));
    println!(
        "{name:20} {default:8.1} {exact:8.1} {handler:8.1}  ordinary={ordinary} lifted={lifted}"
    );
}
