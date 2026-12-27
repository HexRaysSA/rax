//! Limits for the census of x86 guests on x86-64 hosts.

use super::encodings::Map;
use super::machine::Mode;
use super::{Census, Class, classify, selected_maps, take};
use rax_smir_x86_64::host::{HostLevel, has_avx512, with_host_level};
use rax_smir_x86_64::lower::X86_64Lowerer;

/// Largest number of encodings on a host with AVX2 whose handler in the
/// interpreter runs for native code. They are INS, OUTS, SYSCALL and SYSRET.
/// Outside of 64-bit code, far transfers and loads of segment and descriptor
/// table registers join them, and in 16-bit code also MASKMOVQ and UMONITOR.
fn handler_limit(mode: Mode) -> usize {
    match mode {
        Mode::Long => 108,
        Mode::Protected32 => 452,
        Mode::Real16 => 582,
        Mode::Virtual8086 => 572,
    }
}

/// Whether the EVEX instruction `insn` calls a helper on such a host. All other
/// ones consist of other instructions there, or are instructions of the host.
fn may_call_helper(insn: &[u8]) -> bool {
    // VEXP2, VRCP28 and VRSQRT28.
    matches!(
        (insn[1] & 7, insn[2] & 3, insn[4]),
        (2, 1, 0xC8 | 0xCA..=0xCD)
    )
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

/// Whether `insn` is HLT, which stops the CPU until an interrupt arrives.
fn is_halt(mode: Mode, insn: &[u8]) -> bool {
    matches!(opcode(mode, insn), (false, [0xF4]))
}

/// Whether a region ends in front of `insn`.
pub(super) fn ends_region(mode: Mode, insn: &[u8]) -> bool {
    match opcode(mode, insn) {
        _ if is_halt(mode, insn) => true,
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

/// Every encoding that the interpreter executes has to run in native code or in
/// a function of the runtime, except for HLT.
fn assert_reachable(census: &Census) {
    for class in [Class::Reject, Class::Callout, Class::Exit] {
        let encodings: Vec<_> = census
            .instructions(class)
            .filter(|insn| class != Class::Exit || !is_halt(census.mode, insn))
            .collect();
        let examples = &encodings[..encodings.len().min(40)];
        assert!(
            encodings.is_empty(),
            "{} {} {} {class:?}: {examples:02x?}",
            census.host,
            census.mode.name(),
            encodings.len()
        );
    }
}

fn assert_handlers(census: &Census, limit: usize) {
    let handlers = census.handlers();
    assert!(
        handlers <= limit,
        "{} {} runs the handlers of {handlers} encodings",
        census.host,
        census.mode.name()
    );
}

pub(super) fn assert_limits(census: &Census) {
    assert_reachable(census);
    if has_avx512() || X86_64Lowerer::host_splits_evex() {
        assert_handlers(census, handler_limit(census.mode));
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
    assert_handlers(&census, limit);
}

/// Almost every VEX and EVEX instruction needs its handler in the interpreter on
/// such a host.
#[test]
fn vector_instruction_classes_without_avx() {
    examine_level(HostLevel::Sse42, "x86_64-sse4.2", Mode::Long, 35_017);
}

/// The code for AVX2 replaces the extensions that such a host lacks, for example
/// AVX10.2 and AVX512ER.
#[test]
fn vector_instruction_classes_with_avx512() {
    examine_level(HostLevel::Avx512, "x86_64-avx512", Mode::Long, 20);
}
