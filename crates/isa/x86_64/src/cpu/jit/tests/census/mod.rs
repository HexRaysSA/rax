//! Coverage census of x86 guest instructions on the build host.
//!
//! The census generates every opcode of the decoder's maps with a register and
//! a memory operand, asks the interpreter which encodings exist, and compiles a
//! loop around each of them. The class of the instruction inside its region is
//! recorded: native, helper, callout, exit or reject.
//!
//! `RAX_CENSUS_LIST=exit,reject,callout` prints the instructions of the named
//! classes, grouped by prefix, map and opcode. The name `missing` prints the
//! encodings that stop the interpreter with an error, and `unchained` those with
//! which a region on an x86-64 host cannot follow others. `RAX_CENSUS_OPS` adds
//! the names of the SMIR operations.

mod alignment;
mod decode_cache;
pub(super) mod differential;
pub(super) mod encodings;
#[cfg(target_arch = "x86_64")]
mod limits;
pub(super) mod machine;
mod natural_alignment;
mod undefined;
mod wrapping;

use super::super::profile::InsnClass;
use encodings::Map;
use machine::{Direct, Machine, Mode};
use rax_smir::ir::X86LiftMode;
use rax_smir::ir::types::SourceArch;
use rax_smir::lift::x86_64::X86_64Lifter;
use rax_smir::lift::{LiftContext, SmirLifter};
use std::collections::BTreeMap;

/// Result for one encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Class {
    Native,
    Helper,
    Callout,
    Exit,
    Reject,
}

impl Class {
    const ALL: [Self; 5] = [
        Self::Native,
        Self::Helper,
        Self::Callout,
        Self::Exit,
        Self::Reject,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::Helper => "helper",
            Self::Callout => "callout",
            Self::Exit => "exit",
            Self::Reject => "reject",
        }
    }
}

/// Remark for a helper that is the handler of the interpreter. Native code or, on
/// an x86-64 host, the chain of regions gives it the decoded instruction.
const HANDLER: &str = " (handler of the interpreter)";

/// Remark for an instruction whose region cannot follow others without the run
/// loop.
#[cfg(target_arch = "x86_64")]
const UNCHAINED: &str = " (outside of chains)";

/// CLC, so that every region contains native work around the instruction.
pub(super) const LEAD: &[u8] = &[0xF8];
const THREADS: usize = 4;

fn lift_mode(mode: Mode) -> X86LiftMode {
    match mode {
        Mode::Long => X86LiftMode::Mode64,
        Mode::Protected32 => X86LiftMode::Mode32,
        Mode::Real16 | Mode::Virtual8086 => X86LiftMode::Mode16,
    }
}

/// Length of an instruction that the interpreter executed.
pub(super) fn length(mode: Mode, bytes: &[u8], outcome: &Direct) -> usize {
    let mut lifter = X86_64Lifter::strict();
    lifter.set_mode(lift_mode(mode));
    let mut context = LiftContext::new(SourceArch::X86_64);
    if let Ok(lifted) = lifter.lift_insn(0x1000, bytes, &mut context) {
        return lifted.bytes_consumed.min(bytes.len());
    }
    match outcome {
        Direct::Retired(distance @ 1..=15) => (*distance as usize).min(bytes.len()),
        _ => bytes.len(),
    }
}

/// Lead instruction, the tested instruction, a sled and a backward jump.
fn frame(lead: &[u8], insn: &[u8]) -> Vec<u8> {
    let mut code = [lead, insn].concat();
    code.extend_from_slice(&[0x90; 6]);
    let displacement = -(code.len() as i8 + 2);
    code.extend_from_slice(&[0xEB, displacement as u8]);
    code
}

/// Class of `insn` and the gate that keeps it from being native code.
pub(super) fn classify(machine: &mut Machine, insn: &[u8]) -> (Class, String) {
    let pc = machine.load(&frame(LEAD, insn));
    let region = machine
        .cpu
        .jit_compile_region_with_options(true, true, None)
        .expect("compilation reads only mapped code");
    let Some(region) = region else {
        return (Class::Reject, String::new());
    };
    let class = match region.profile.class_at(pc + 1) {
        Some(InsnClass::Native) => Class::Native,
        Some(InsnClass::Helper) => Class::Helper,
        Some(InsnClass::Callout) => Class::Callout,
        Some(InsnClass::Exit) => Class::Exit,
        None => Class::Reject,
    };
    let mut refusal = region
        .profile
        .refusal_at(pc + 1)
        .unwrap_or_default()
        .to_string();
    if region.runs_handler_at(pc + 1) {
        refusal.push_str(HANDLER);
    }
    #[cfg(target_arch = "x86_64")]
    if !region.fast_chainable {
        refusal.push_str(UNCHAINED);
    }
    if std::env::var_os("RAX_CENSUS_OPS").is_some() {
        refusal.push_str(&operation_names(machine.mode, insn));
    }
    (class, refusal)
}

/// Names of the SMIR operations that `insn` lifts to.
fn operation_names(mode: Mode, insn: &[u8]) -> String {
    let mut lifter = X86_64Lifter::strict();
    lifter.set_mode(lift_mode(mode));
    let mut context = LiftContext::new(SourceArch::X86_64);
    match lifter.lift_insn(0x1000, insn, &mut context) {
        Ok(lifted) => lifted
            .ops
            .iter()
            .map(|op| {
                let text = format!("{:?}", op.kind);
                let end = text.find([' ', '(']).unwrap_or(text.len());
                format!(" {}", &text[..end])
            })
            .collect(),
        Err(error) => format!(" {error:?}"),
    }
}

/// Classes of all existing encodings, keyed by the exact instruction bytes.
pub(super) struct Census {
    pub(super) mode: Mode,
    host: &'static str,
    maps: Vec<Map>,
    classes: BTreeMap<(Map, Vec<u8>), (Class, String)>,
    missing: BTreeMap<(Map, Vec<u8>), String>,
}

/// Maps to examine. `RAX_CENSUS_MAPS=vex,evex` restricts a run that prints
/// lists; the checks need all of them.
fn selected_maps() -> Vec<Map> {
    let wanted = std::env::var("RAX_CENSUS_MAPS").ok();
    Map::ALL
        .into_iter()
        .filter(|map| {
            wanted
                .as_ref()
                .is_none_or(|names| names.split(',').any(|name| name == map.name()))
        })
        .collect()
}

/// Byte sequences in the environment variable `name`, such as `660f58,98`. One
/// empty sequence if it is not set.
fn byte_sequences(name: &str) -> Vec<Vec<u8>> {
    std::env::var(name)
        .unwrap_or_default()
        .split(',')
        .map(|text| {
            (0..text.len() / 2)
                .map(|index| u8::from_str_radix(&text[2 * index..2 * index + 2], 16).unwrap())
                .collect()
        })
        .collect()
}

/// Encodings of the selected maps. `RAX_CENSUS_BYTES=660f58,98` restricts a run
/// to the encodings that begin with one of these byte sequences.
/// `RAX_CENSUS_PREFIX=64` puts these bytes in front of every encoding.
fn selected_encodings(mode: Mode) -> Vec<(Map, Vec<u8>)> {
    encodings_of(mode, &selected_maps())
}

fn encodings_of(mode: Mode, maps: &[Map]) -> Vec<(Map, Vec<u8>)> {
    let prefixes = byte_sequences("RAX_CENSUS_BYTES");
    let lead = byte_sequences("RAX_CENSUS_PREFIX").concat();
    maps.iter()
        .flat_map(|&map| {
            encodings::generate(map, mode)
                .into_iter()
                .map(move |bytes| (map, bytes))
        })
        .filter(|(_, bytes)| prefixes.iter().any(|prefix| bytes.starts_with(prefix)))
        .map(|(map, bytes)| (map, [lead.clone(), bytes].concat()))
        .collect()
}

/// Classify all encodings of `maps`. `class_of` is [`classify`], possibly for
/// another processor than the build host, which `host` names.
fn take(
    mode: Mode,
    maps: Vec<Map>,
    host: &'static str,
    class_of: impl Fn(&mut Machine, &[u8]) -> (Class, String) + Sync,
) -> Census {
    let work = encodings_of(mode, &maps);
    let class_of = &class_of;
    let mut census = Census {
        mode,
        host,
        maps,
        classes: BTreeMap::new(),
        missing: BTreeMap::new(),
    };
    std::thread::scope(|scope| {
        let workers: Vec<_> = work
            .chunks(work.len().div_ceil(THREADS))
            .map(|chunk| {
                scope.spawn(move || {
                    let mut machine = Machine::new(mode);
                    let mut classes = BTreeMap::new();
                    let mut missing = BTreeMap::new();
                    for (map, bytes) in chunk {
                        let outcome = machine.step(bytes);
                        if outcome == Direct::Undefined {
                            continue;
                        }
                        let len = length(mode, bytes, &outcome);
                        let key = (*map, bytes[..len].to_vec());
                        if let Direct::Missing(text) = outcome {
                            missing.insert(key, text);
                        } else if !classes.contains_key(&key) {
                            let class = class_of(&mut machine, &key.1);
                            classes.insert(key, class);
                        }
                    }
                    (classes, missing)
                })
            })
            .collect();
        for worker in workers {
            let (classes, missing) = worker.join().unwrap();
            census.classes.extend(classes);
            census.missing.extend(missing);
        }
    });
    census
}

/// Prefix, map and opcode of an encoding, with `/m` or `/r` for its operand.
pub(super) fn group(map: Map, bytes: &[u8]) -> String {
    let hex = |bytes: &[u8]| {
        bytes
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<Vec<_>>()
            .join(" ")
    };
    if let [lead @ (0x64 | 0x65 | 0x67), rest @ ..] = bytes {
        return format!("{lead:02x} {}", group(map, rest));
    }
    let head = match map {
        Map::Vex | Map::Xop => 4,
        Map::Evex | Map::ApxMap4 => 5,
        Map::X87 => 2,
        Map::ThreeDNow => 4,
        Map::Locked => encodings::locked_modrm(bytes),
        Map::Rex2 => bytes.iter().position(|&byte| byte == 0xD5).unwrap_or(0) + 3,
        Map::OneByte | Map::TwoByte | Map::ThreeByte38 | Map::ThreeByte3A => {
            let prefixes = bytes
                .iter()
                .take_while(|byte| matches!(byte, 0x66 | 0xF2 | 0xF3 | 0x48))
                .count();
            prefixes
                + match map {
                    Map::OneByte => 1,
                    Map::TwoByte => 2,
                    _ => 3,
                }
        }
    }
    .min(bytes.len());
    let form = bytes.get(head).map_or(String::new(), |modrm| {
        let operand = if modrm >> 6 == 3 { "r" } else { "m" };
        format!(" /{operand}")
    });
    format!("{}{form}", hex(&bytes[..head]))
}

impl Census {
    fn count(&self, map: Option<Map>, class: Class) -> usize {
        self.classes
            .iter()
            .filter(|((entry, _), (value, _))| {
                *value == class && map.is_none_or(|expected| expected == *entry)
            })
            .count()
    }

    fn line(&self, map: Option<Map>) -> String {
        let counts = Class::ALL.map(|class| self.count(map, class));
        let guest = match map {
            Some(map) => format!("x86/{}/{}", self.mode.name(), map.name()),
            None => format!("x86/{}", self.mode.name()),
        };
        let mut line = format!(
            "[census] guest={guest} host={} total={}",
            self.host,
            counts.iter().sum::<usize>()
        );
        for (class, count) in Class::ALL.into_iter().zip(counts) {
            line.push_str(&format!(" {}={count}", class.name()));
        }
        line
    }

    /// Number of helpers that are handlers of the interpreter.
    pub(super) fn handlers(&self) -> usize {
        self.classes
            .values()
            .filter(|(class, remark)| *class == Class::Helper && remark.contains(HANDLER))
            .count()
    }

    /// Encodings with one of which a region cannot follow others.
    #[cfg(target_arch = "x86_64")]
    pub(super) fn unchained(&self) -> impl Iterator<Item = (Map, &[u8], &str)> {
        self.classes
            .iter()
            .filter(|(_, (_, remark))| remark.contains(UNCHAINED))
            .map(|((map, bytes), (_, remark))| (*map, bytes.as_slice(), remark.as_str()))
    }

    /// Encodings of one class.
    pub(super) fn instructions(&self, class: Class) -> impl Iterator<Item = &[u8]> {
        self.classes
            .iter()
            .filter(move |(_, (value, _))| *value == class)
            .map(|((_, bytes), _)| bytes.as_slice())
    }

    /// Encodings of one class, grouped by opcode and refusal.
    pub(super) fn list(&self, class: Class) -> Vec<String> {
        let mut groups: BTreeMap<(String, &str), usize> = BTreeMap::new();
        for ((map, bytes), (value, refusal)) in &self.classes {
            if *value == class {
                *groups.entry((group(*map, bytes), refusal)).or_default() += 1;
            }
        }
        groups
            .into_iter()
            .map(|((name, refusal), count)| format!("{name} x{count} {refusal}"))
            .collect()
    }

    fn report(&self) {
        for &map in &self.maps {
            if map.exists_in(self.mode) {
                println!("{}", self.line(Some(map)));
            }
        }
        println!("{}", self.line(None));
        println!(
            "[census] guest=x86/{} host={} helpers that are handlers of the interpreter: {}",
            self.mode.name(),
            self.host,
            self.handlers()
        );
        #[cfg(target_arch = "x86_64")]
        println!(
            "[census] guest=x86/{} host={} instructions outside of chains: {}",
            self.mode.name(),
            self.host,
            self.unchained().count()
        );
        if !self.missing.is_empty() {
            println!(
                "[census] guest=x86/{} not counted, because their faults cannot be delivered: {}",
                self.mode.name(),
                self.missing.len()
            );
        }
        let Some(wanted) = std::env::var_os("RAX_CENSUS_LIST") else {
            return;
        };
        let wanted = wanted.to_string_lossy().into_owned();
        #[cfg(target_arch = "x86_64")]
        if wanted.split(',').any(|name| name == "unchained") {
            let mut groups: BTreeMap<_, usize> = BTreeMap::new();
            for (map, bytes, remark) in self.unchained() {
                *groups.entry((group(map, bytes), remark)).or_default() += 1;
            }
            for ((name, remark), count) in groups {
                println!("{} unchained {name} x{count} {remark}", self.mode.name());
            }
        }
        if wanted.split(',').any(|name| name == "missing") {
            let mut groups = BTreeMap::new();
            for ((map, bytes), text) in &self.missing {
                groups.entry(group(*map, bytes)).or_insert(text);
            }
            for (entry, text) in groups {
                println!("{} missing {entry} {text}", self.mode.name());
            }
        }
        for class in Class::ALL {
            if wanted.split(',').any(|name| name == class.name()) {
                for entry in self.list(class) {
                    println!("{} {} {entry}", self.mode.name(), class.name());
                }
            }
        }
    }
}

fn examine(mode: Mode) {
    let census = take(mode, selected_maps(), std::env::consts::ARCH, classify);
    census.report();
    #[cfg(target_arch = "aarch64")]
    super::aarch64::census::assert_limits(&census);
    #[cfg(target_arch = "x86_64")]
    limits::assert_limits(&census);
}

#[test]
fn mode64_instruction_classes() {
    examine(Mode::Long);
}

#[test]
fn mode32_instruction_classes() {
    examine(Mode::Protected32);
}

#[test]
fn mode16_instruction_classes() {
    examine(Mode::Real16);
}

#[test]
fn virtual_8086_instruction_classes() {
    examine(Mode::Virtual8086);
}
