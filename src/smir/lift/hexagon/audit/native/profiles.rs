//! Match actual guest CPU entry, by encoding and profile, against the
//! pinned LLVM inventory. Totals alone can hide a regression when one
//! newly accepted instruction compensates for another falling back.
use super::*;
use crate::config::HexagonIsa::{self, *};
use crate::isa::hexagon::decode::decode_duplex;
use crate::isa::hexagon::opcode::{Encoding, Opcode};
use std::collections::BTreeMap;

const PROFILES: [(HexagonIsa, u16, usize); 10] = [
    (V4, 4, 1520),
    (V5, 5, 1587),
    (V55, 55, 1588),
    (V60, 60, 1600),
    (V62, 62, 1606),
    (V65, 65, 1607),
    (V66, 66, 1611),
    (V67, 67, 1637),
    (V68, 68, 1645),
    (V69, 69, 1645),
];

fn versions(source: &'static str) -> BTreeMap<&'static str, u16> {
    let mut result = BTreeMap::new();
    for line in source.lines() {
        let mut fields = line.split('#').next().unwrap().split_whitespace();
        let Some(first) = fields.next() else { continue };
        let version = first.parse().unwrap();
        for name in fields {
            assert!(
                result.insert(name, version).is_none(),
                "repeated opcode {name}"
            );
        }
    }
    result
}

fn minimum(opcode: Opcode, since: u16) -> Option<u16> {
    match opcode {
        // A trap leaves the native packet to dispatch the guest exit.
        Opcode::J2_trap0 => None,
        // On older chips the hint bit is ignored. The same bytes encode
        // an ordinary old-predicate branch (V5x pp.239 and 248).
        Opcode::J2_jumpfpt | Opcode::J2_jumptpt | Opcode::J2_jumprfpt | Opcode::J2_jumprtpt => {
            Some(4)
        }
        _ => Some(since),
    }
}

fn duplex(class: u32, enc: &Encoding) -> Vec<u32> {
    // V68 Table 10-5. Slot 1 is R5=#5, Slot 0 is the subinstruction
    // under test. Keep R5 disjoint from the zero-field destinations.
    let word = ((class >> 1) << 29) | ((class & 1) << 13) | (0x0855 << 16) | enc.value;
    let (a, b) = decode_duplex(word, V69).unwrap();
    assert_eq!(a.opcode, Some(Opcode::SA1_seti));
    assert_eq!(b.opcode, Some(enc.opcode));
    use Opcode::*;
    match enc.opcode {
        SA1_clrfnew | SA1_clrtnew | SL2_jumpr31_fnew | SL2_jumpr31_tnew | SL2_return_fnew
        | SL2_return_tnew => vec![0xf201_4200, word], // P0=cmp.eq(R1,R2)
        _ => vec![word],
    }
}

fn samples() -> Vec<(Opcode, Vec<u32>)> {
    let mut samples = Vec::new();
    for enc in encodings() {
        let mut words = packet(enc, V69).unwrap();
        if memory::single_access(enc, &words) {
            memory::operands(&mut words);
        }
        samples.push((enc.opcode, words));
    }
    assert_eq!(samples.len(), 1596);
    for (class, group) in [
        (3, opcode::SUBINSN_A),
        (4, opcode::SUBINSN_L1),
        (5, opcode::SUBINSN_L2),
        (6, opcode::SUBINSN_S1),
        (7, opcode::SUBINSN_S2),
    ] {
        for enc in group {
            samples.push((enc.opcode, duplex(class, enc)));
        }
    }
    samples
}

#[test]
fn scalar_and_duplex_admission_matches_every_public_revision() {
    let source = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tools/generators/hexagon/scalar_versions.txt"
    ));
    audit(
        Family::Scalar,
        samples(),
        source,
        PROFILES.map(|(_, _, count)| count),
        memory::input,
    );
}

#[test]
fn hvx_admission_matches_every_public_revision() {
    use opcode::{ENCODINGS_BY_ICLASS, ENCODINGS_MISC, EncClass};
    let source = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tools/generators/hexagon/hvx_versions.txt"
    ));
    let samples: Vec<_> = ENCODINGS_BY_ICLASS
        .into_iter()
        .flatten()
        .chain(ENCODINGS_MISC)
        .filter(|enc| enc.class == EncClass::ExtMmvec)
        .map(|enc| (enc.opcode, vmem::profile_packet(enc)))
        .collect();
    assert_eq!(samples.len(), 597);
    audit(
        Family::Hvx,
        samples,
        source,
        [0, 0, 0, 380, 471, 513, 519, 519, 590, 597],
        vmem::input,
    );
}

#[derive(Clone, Copy, Debug)]
enum Family {
    Scalar,
    Hvx,
}

fn audit(
    family: Family,
    samples: Vec<(Opcode, Vec<u32>)>,
    source: &'static str,
    totals: [usize; 10],
    input: fn(u32, &str) -> CpuState,
) {
    const SIZE: usize = 0x20000;
    let enabled = std::env::var_os("RAX_NO_JIT").is_none();
    let mut spec = versions(source);
    let total = samples.len();
    assert_eq!(spec.len(), total);
    let ram = || Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), SIZE)]).unwrap());
    let left = ram();
    let right = ram();
    let mut bytes: Vec<_> = (0..SIZE as u32)
        .map(|i| (i.wrapping_mul(0x9e37_79b9) >> 24) as u8)
        .collect();
    let mut a = vec![0; SIZE];
    let mut b = vec![0; SIZE];
    let mut counts = [[0usize; 3]; 10];
    for (opcode, words) in samples {
        let name = opcode::opcode_name(opcode);
        let minimum = minimum(
            opcode,
            spec.remove(name)
                .unwrap_or_else(|| panic!("unexpected {name}")),
        );
        for (i, &word) in words.iter().enumerate() {
            let at = 0x1000 + i * 4;
            bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
        for (i, (isa, version, _)) in PROFILES.into_iter().enumerate() {
            let expected = enabled && minimum.is_some_and(|first| version >= first);
            let mut reference = HexagonVcpu::new(0, left.clone(), isa, Endianness::Little);
            let state = input((i & 3) as u32, name);
            left.write_slice(&bytes, GuestAddress(0)).unwrap();
            reference.set_state(&state).unwrap();
            let before = registers(&reference);
            let direct = reference.step_insn();
            let x = registers(&reference);
            left.read_slice(&mut a, GuestAddress(0)).unwrap();
            if matches!(family, Family::Hvx) {
                let label = || format!("{isa:?} {name} {words:08x?} {direct:?}");
                if version >= minimum.expect("every HVX form has a first revision") {
                    assert!(matches!(direct, Ok(None)), "{}", label());
                    assert_eq!(reference.instruction_count(), 1, "{}", label());
                } else {
                    // A companion may be the first unavailable word. A
                    // downstream memory fault must never satisfy this test.
                    assert!(
                        matches!(&direct, Err(error) if error.to_string().contains("requires V")),
                        "{}",
                        label()
                    );
                    assert_eq!(reference.instruction_count(), 0, "{}", label());
                    assert_eq!(before.r, x.r, "{}", label());
                    assert_eq!(before.p, x.p, "{}", label());
                    assert_eq!(before.c, x.c, "{}", label());
                    assert_eq!(before.v, x.v, "{}", label());
                    assert_eq!(before.q, x.q, "{}", label());
                    assert!(a == bytes, "{} changed RAM", label());
                }
            }
            for (j, level) in [OptLevel::O0, OptLevel::O1, OptLevel::O2]
                .into_iter()
                .enumerate()
            {
                let label = || format!("{isa:?} {name} {words:08x?} {level:?}");
                let mut candidate = HexagonVcpu::new(0, right.clone(), isa, Endianness::Little);
                right.write_slice(&bytes, GuestAddress(0)).unwrap();
                candidate.set_state(&state).unwrap();
                let result = candidate.step_jit(level);
                let actual = candidate.jit_stats().native_packets;
                assert_eq!(actual, u64::from(expected), "{} {result:?}", label());
                counts[i][j] += actual as usize;
                assert_eq!(format!("{result:?}"), format!("{direct:?}"), "{}", label());
                let y = registers(&candidate);
                assert_eq!(x.r, y.r, "{}", label());
                assert_eq!(x.p, y.p, "{}", label());
                assert_eq!(x.c, y.c, "{}", label());
                assert_eq!(x.v, y.v, "{}", label());
                assert_eq!(x.q, y.q, "{}", label());
                assert_eq!(
                    reference.instruction_count(),
                    candidate.instruction_count(),
                    "{}",
                    label()
                );
                right.read_slice(&mut b, GuestAddress(0)).unwrap();
                assert!(a == b, "{} RAM", label());
            }
        }
    }
    assert!(spec.is_empty(), "missing encodings {spec:?}");
    for (i, (isa, _, _)) in PROFILES.into_iter().enumerate() {
        let expected = if enabled { totals[i] } else { 0 };
        assert_eq!(counts[i], [expected; 3], "{isa:?}");
    }
    eprintln!(
        "[audit] all {total} {family:?} encodings by revision, native entries O0/O1/O2 {counts:?}"
    );
}

/// A revision error precedes the coprocessor guard. Exercise real packet
/// admission for every encoding, including forwards, indexed memory, and
/// instructions with no live result. No disabled packet may enter native code.
#[test]
fn monitor_hvx_admission_checks_revision_before_xe_for_every_encoding() {
    use opcode::{ENCODINGS_BY_ICLASS, ENCODINGS_MISC, EncClass};
    let versions = versions(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tools/generators/hexagon/hvx_versions.txt"
    )));
    let ram = Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x20000)]).unwrap());
    ram.write_obj(0x6700_c006u32.to_le(), GuestAddress(0xffc))
        .unwrap(); // SSR=R0
    let mut counts = [[0; 2]; 10];
    for enc in ENCODINGS_BY_ICLASS
        .into_iter()
        .flatten()
        .chain(ENCODINGS_MISC)
        .filter(|enc| enc.class == EncClass::ExtMmvec)
    {
        let name = opcode::opcode_name(enc.opcode);
        let words = vmem::profile_packet(enc);
        for (i, word) in words.iter().enumerate() {
            ram.write_obj(word.to_le(), GuestAddress(0x1000 + i as u64 * 4))
                .unwrap();
        }
        for (index, (isa, version, _)) in PROFILES.into_iter().enumerate() {
            let legal = version >= versions[name];
            let mut cpu = HexagonVcpu::new_hardware(0, ram.clone(), isa, Endianness::Little);
            let mut entry = HexagonRegisters::default();
            entry.set_pc(0xffc);
            cpu.set_state(&CpuState::hexagon(entry)).unwrap();
            assert!(cpu.step_insn().unwrap().is_none());
            assert_eq!(cpu.hardware().unwrap().read(6), 0, "{isa:?} {name}");
            let state = vmem::input(index as u32 & 3, name);
            cpu.set_state(&state).unwrap();
            let before = registers(&cpu);
            let result = cpu.step_jit(OptLevel::O2);
            let label = || format!("{isa:?} {name} {words:08x?} {result:?}");
            assert!(matches!(result, Ok(None)), "{}", label());
            let hw = cpu.hardware().unwrap();
            assert_eq!(
                hw.read(6) & 255,
                if legal { 0x16 } else { 0x15 },
                "{}",
                label()
            );
            assert_eq!((hw.read(3), cpu.current_pc()), (0x1000, 8), "{}", label());
            assert_eq!(cpu.instruction_count(), 1, "{}", label());
            assert_eq!(cpu.jit_stats().native_packets, 0, "{}", label());
            assert_eq!(cpu.jit_stats().fallbacks, 0, "{}", label());
            let after = registers(&cpu);
            assert_eq!(before.r, after.r, "{}", label());
            assert_eq!(before.p, after.p, "{}", label());
            assert_eq!(before.v, after.v, "{}", label());
            assert_eq!(before.q, after.q, "{}", label());
            counts[index][usize::from(legal)] += 1;
        }
    }
    assert_eq!(counts.map(|[a, b]| a + b), [597; 10]);
    assert_eq!(
        counts.map(|[_, b]| b),
        [0, 0, 0, 380, 471, 513, 519, 519, 590, 597]
    );
    eprintln!("[audit] disabled Monitor HVX encodings by revision [invalid, XE fault] {counts:?}");
}

/// The public decoder must recognize the same packets without asking
/// SMIR to infer an opcode or repair a missing control-flow classification.
#[test]
fn decode_only_oracle_names_the_admitted_operation_in_every_profile() {
    use crate::oracle::{OracleOptions, decode_to_json};
    use opcode::{ENCODINGS_BY_ICLASS, ENCODINGS_MISC, EncClass};
    let mut minimum = versions(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tools/generators/hexagon/scalar_versions.txt"
    )));
    minimum.extend(versions(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tools/generators/hexagon/hvx_versions.txt"
    ))));
    let vectors = ENCODINGS_BY_ICLASS
        .into_iter()
        .flatten()
        .chain(ENCODINGS_MISC)
        .filter(|enc| enc.class == EncClass::ExtMmvec)
        .map(|enc| (enc.opcode, vmem::profile_packet(enc)));
    let mut admitted = [0usize; 10];
    let mut rejected = [0usize; 10];
    for (code, words) in samples().into_iter().chain(vectors) {
        let name = opcode::opcode_name(code);
        let since = minimum.remove(name).unwrap();
        let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        for (i, (isa, version, _)) in PROFILES.into_iter().enumerate() {
            let opts = OracleOptions {
                hexagon_isa: isa,
                include_smir: false,
                ..Default::default()
            };
            let result = decode_to_json(&bytes, &opts).unwrap();
            let ops = result["decoded_ops"].as_array().unwrap();
            let label = || format!("{isa:?} {name} {words:08x?} {ops:?}");
            // Old-predicate branch bit 12 is ignored on V4/5/55.
            let expected = match (code, version) {
                (Opcode::J2_jumptpt, 4 | 5 | 55) => "J2_jumpt",
                (Opcode::J2_jumpfpt, 4 | 5 | 55) => "J2_jumpf",
                (Opcode::J2_jumprtpt, 4 | 5 | 55) => "J2_jumprt",
                (Opcode::J2_jumprfpt, 4 | 5 | 55) => "J2_jumprf",
                _ => name,
            };
            let known = ops.iter().any(|op| op["opcode"] == expected);
            if version < since && expected == name {
                assert!(!known, "{}", label());
                assert!(
                    result["packet_flags"]["warnings"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|w| w == "unsupported_hexagon_revision"),
                    "{}",
                    label()
                );
                rejected[i] += 1;
                continue;
            }
            assert!(known, "{}", label());
            for op in ops {
                assert!(
                    !op["op"].as_str().unwrap().starts_with("Unknown("),
                    "{}",
                    label()
                );
                assert_ne!(op["control_flow"]["kind"], "unknown", "{}", label());
            }
            admitted[i] += 1;
        }
    }
    assert!(minimum.is_empty());
    assert_eq!(
        std::array::from_fn::<_, 10, _>(|i| admitted[i] + rejected[i]),
        [2245; 10]
    );
    eprintln!("[audit] decode-only profile names {admitted:?}, revision rejections {rejected:?}");
}
