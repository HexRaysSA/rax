//! Regions of the Linux fixture programs, compiled with and without the SMIR
//! optimizer.

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::time::Instant;

use super::super::host::compile_region;
use super::{Machine, Mode};
use crate::cpu::jit::JitRegion;
use rax_smir::ir::types::SourceArch;
use rax_smir::lift::x86_64::X86_64Lifter;
use rax_smir::lift::{LiftContext, SmirLifter};
use vm_memory::{Bytes, GuestAddress};

const PROGRAMS: [&str; 5] = ["events", "aio", "admin", "epoll", "exec"];
/// Address of the executable segment in guest memory.
const TEXT: u64 = 0x10_0000;

/// Executable segment of the fixture `name`.
fn text(name: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../tests/fixtures/user/linux/bin/x86_64")
        .join(name);
    let image = std::fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    let field = |offset: usize, size: usize| {
        let bytes = image[offset..offset + size].iter().rev();
        bytes.fold(0usize, |value, &byte| value << 8 | usize::from(byte))
    };
    let (headers, header_size) = (field(0x20, 8), field(0x36, 2));
    let header = (0..field(0x38, 2))
        .map(|index| headers + index * header_size)
        .find(|&header| field(header, 4) == 1 && field(header + 4, 4) & 1 != 0)
        .unwrap_or_else(|| panic!("{}: no executable segment", path.display()));
    let offset = field(header + 8, 8);
    image[offset..offset + field(header + 0x20, 8)].to_vec()
}

/// Targets of the backward branches that a linear sweep finds.
fn loop_heads(text: &[u8]) -> BTreeSet<u64> {
    let mut lifter = X86_64Lifter::strict();
    let mut context = LiftContext::new(SourceArch::X86_64);
    let mut heads = BTreeSet::new();
    let mut offset = 0;
    while offset < text.len() {
        let pc = TEXT + offset as u64;
        let Ok(lifted) = lifter.lift_insn(pc, &text[offset..], &mut context) else {
            offset += 1;
            continue;
        };
        let targets = lifted.control_flow.direct_targets().into_iter();
        heads.extend(targets.filter(|target| (TEXT..=pc).contains(target)));
        offset += lifted.bytes_consumed.max(1);
    }
    heads
}

/// Code in the mapping of `region`, without the padding at its end.
pub(super) fn code(region: &JitRegion) -> &[u8] {
    let (start, length) = region.exec.mapping_bounds();
    // SAFETY: `region` owns the readable mapping of `length` initialized bytes,
    // and nothing writes to it.
    without_padding(unsafe { std::slice::from_raw_parts(start, length) })
}

/// `mapping` up to its last byte of code. The rest of a slot has INT3 on x86-64
/// Linux hosts and zeros on the others.
fn without_padding(mapping: &[u8]) -> &[u8] {
    const INT3: u8 = 0xCC;
    let Some(&filler @ (0 | INT3)) = mapping.last() else {
        return mapping;
    };
    let padding = mapping.iter().rev().take_while(|&&byte| byte == filler);
    &mapping[..mapping.len() - padding.count()]
}

#[test]
fn the_size_of_code_does_not_contain_the_padding_of_any_host() {
    for filler in [0, 0xCC] {
        let mut mapping = vec![0x90, 0xC3];
        mapping.resize(256, filler);
        assert_eq!(without_padding(&mapping), [0x90, 0xC3]);
    }
    // MOV EAX, 0 and RET have zeros in front of the last byte.
    let full = [0xB8, 0, 0, 0, 0, 0xC3];
    assert_eq!(without_padding(&full), full);
}

/// Prints the size of the native code of every region and the time to compile
/// them all. `RAX_JIT_NO_OPT` turns the optimizer off, and
/// `RAX_FIXTURE_HOT=1` compiles as the run loop does. `RAX_FIXTURE_DUMP` names
/// a directory that receives the native code of every region.
#[test]
#[ignore = "measurement; run with --ignored --nocapture"]
fn measure_regions_of_the_fixtures() {
    let is_hot = std::env::var_os("RAX_FIXTURE_HOT").is_some();
    let dump = std::env::var_os("RAX_FIXTURE_DUMP").map(PathBuf::from);
    let (mut regions, mut refused, mut bytes) = (0, 0, 0);
    let mut instructions = 0;
    let mut nanoseconds = 0;
    for name in PROGRAMS {
        let text = text(name);
        let mut machine = Machine::new(Mode::Long);
        machine
            .memory
            .write_slice(&text, GuestAddress(TEXT))
            .expect("the text fits into memory");
        for head in loop_heads(&text) {
            machine.reset_cpu();
            let cpu = &mut machine.cpu;
            cpu.regs.rip = head;
            let start = Instant::now();
            let region = compile_region(cpu, true, !is_hot);
            nanoseconds += start.elapsed().as_nanos();
            match region {
                Some(region) => {
                    let code = code(&region);
                    let size = code.len();
                    // Every block contains one guest instruction.
                    let blocks = region.native_block_pcs.len();
                    println!("[fixture] {name} {head:#x} {size} blocks={blocks}");
                    if let Some(directory) = &dump {
                        let path = directory.join(format!("{name}-{head:x}.bin"));
                        std::fs::write(path, code).expect("the directory is writable");
                    }
                    regions += 1;
                    instructions += blocks;
                    bytes += size;
                }
                None => refused += 1,
            }
        }
    }
    println!(
        "[fixtures] regions={regions} refused={refused} bytes={bytes} \
         instructions={instructions} bytes/instruction={:.1} milliseconds={}",
        bytes as f64 / instructions as f64,
        nanoseconds / 1_000_000
    );
    assert!(regions > 100, "{regions} regions");
}
