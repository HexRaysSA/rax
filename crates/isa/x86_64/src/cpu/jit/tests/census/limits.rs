//! Limits for the census of x86 guests on x86-64 hosts.

use super::encodings::Map;
use super::machine::Mode;
use super::{Census, Class, classify, selected_maps, take};
use rax_smir_x86_64::host::{HostLevel, has_avx512, with_host_level};
use rax_smir_x86_64::lower::X86_64Lowerer;

/// Largest number of encodings that native code hands to the interpreter on a
/// host with AVX2. They load segment and descriptor table registers. In 16-bit
/// code, MASKMOVQ and UMONITOR are among them.
fn callout_limit(mode: Mode) -> usize {
    match mode {
        Mode::Long => 0,
        Mode::Protected32 => 172,
        Mode::Real16 => 302,
        Mode::Virtual8086 => 292,
    }
}

/// Whether the EVEX instruction `insn` calls a helper on such a host. All other
/// ones consist of VEX instructions there, or are instructions of the host.
fn may_call_helper(insn: &[u8]) -> bool {
    match (insn[1] & 7, insn[2] & 3, insn[4]) {
        // Gathers and scatters, and CMPccXADD.
        (2, 1, 0x90..=0x93 | 0xA0..=0xA3 | 0xE0..=0xEF) => true,
        // VEXP2, VRCP28 and VRSQRT28.
        (2, 1, 0xC8 | 0xCA..=0xCD) => true,
        // Four iterations of a product, and VP2INTERSECT.
        (2, 3, 0x52 | 0x53 | 0x9A | 0x9B | 0xAA | 0xAB | 0x68) => true,
        // PUSH2 and POP2 of APX.
        (4, 0, 0x8F | 0xFF) => true,
        _ => false,
    }
}

/// `insn` without legacy prefixes and REX or REX2, and whether its opcode is in
/// the two-byte map.
fn opcode(mode: Mode, insn: &[u8]) -> (bool, &[u8]) {
    let start = insn
        .iter()
        .position(|byte| !matches!(byte, 0x26 | 0x2E | 0x36 | 0x3E | 0x64..=0x67 | 0xF2 | 0xF3))
        .unwrap_or(insn.len());
    match &insn[start..] {
        [0xD5, payload, rest @ ..] if mode == Mode::Long => (payload & 0x80 != 0, rest),
        [0x40..=0x4F, 0x0F, rest @ ..] if mode == Mode::Long => (true, rest),
        [0x40..=0x4F, rest @ ..] if mode == Mode::Long => (false, rest),
        [0x0F, rest @ ..] => (true, rest),
        rest => (false, rest),
    }
}

/// Whether `insn` leaves the instruction stream by itself.
pub(super) fn must_exit(mode: Mode, insn: &[u8]) -> bool {
    match opcode(mode, insn) {
        // HLT stops the CPU until an interrupt arrives.
        (false, [0xF4]) => true,
        // INS and OUTS hand every element to the VMM.
        (false, [0x6C..=0x6F]) => true,
        // SYSCALL and SYSRET change the privilege level and the code segment.
        (true, [0x05 | 0x07]) => mode == Mode::Long,
        // Far transfers and IRET load the code segment. Native code has helpers
        // for them in 64-bit mode only.
        (false, [0x9A | 0xEA | 0xCA | 0xCB | 0xCF, ..]) => mode != Mode::Long,
        (false, [0xFF, modrm, ..]) => mode != Mode::Long && matches!(modrm >> 3 & 7, 3 | 5),
        _ => false,
    }
}

/// Every encoding that the interpreter executes has to be part of a region, and
/// only instructions that leave the instruction stream may end one.
fn assert_reachable(census: &Census) {
    let rejected = census.list(Class::Reject);
    assert!(
        rejected.is_empty(),
        "{} {} rejects {rejected:?}",
        census.host,
        census.mode.name()
    );
    let exits: Vec<_> = census
        .instructions(Class::Exit)
        .filter(|insn| !must_exit(census.mode, insn))
        .collect();
    assert!(
        exits.is_empty(),
        "{} {} exits at {exits:02x?}",
        census.host,
        census.mode.name()
    );
}

fn assert_callouts(census: &Census, limit: usize) {
    let callouts = census.instructions(Class::Callout).count();
    assert!(
        callouts <= limit,
        "{} {} hands {callouts} encodings to the interpreter",
        census.host,
        census.mode.name()
    );
}

pub(super) fn assert_limits(census: &Census) {
    assert_reachable(census);
    if has_avx512() || X86_64Lowerer::host_splits_evex() {
        assert_callouts(census, callout_limit(census.mode));
        // Outside 64-bit code, 62h can also be BOUND.
        let helpers: Vec<_> = census
            .instructions(Class::Helper)
            .filter(|insn| census.mode == Mode::Long && insn[0] == 0x62)
            .filter(|insn| !may_call_helper(insn))
            .collect();
        assert!(helpers.is_empty(), "helpers for {helpers:02x?}");
    }
}

/// Compile the vector maps for another processor. Its code does not run here.
fn examine_level(level: HostLevel, host: &'static str, mode: Mode, limit: usize) {
    let maps = selected_maps()
        .into_iter()
        .filter(|map| {
            matches!(
                map,
                Map::TwoByte | Map::ThreeByte38 | Map::ThreeByte3A | Map::Vex | Map::Evex
            )
        })
        .collect();
    let census = take(mode, maps, host, |machine, insn| {
        with_host_level(level, || classify(machine, insn))
    });
    census.report();
    assert_reachable(&census);
    assert_callouts(&census, limit);
}

/// Almost every VEX and EVEX instruction needs the interpreter on such a host.
#[test]
fn vector_instruction_classes_without_avx() {
    examine_level(HostLevel::Sse42, "x86_64-sse4.2", Mode::Long, 34_997);
}

/// The code for AVX2 replaces the extensions that such a host lacks, for example
/// AVX10.2 and AVX512ER.
#[test]
fn vector_instruction_classes_with_avx512() {
    examine_level(HostLevel::Avx512, "x86_64-avx512", Mode::Long, 0);
}
