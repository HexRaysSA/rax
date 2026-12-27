//! Encodings that raise #UD must not retire in native code.
//!
//! The lifter knows instructions of optional extensions and some encodings that
//! the CPU refuses, so native code has to end or ask the interpreter in front of
//! each of them.
//!
//! The tests check every [`DEFAULT_STRIDE`]th encoding. `RAX_UNDEFINED_STRIDE=1`
//! checks all of them.

use super::super::census::encodings::{Map, generate};
use super::super::census::group;
use super::super::census::machine::{Machine, Mode};
use crate::cpu::X86_64Vcpu;
use rax_core::error::Error;
use std::collections::BTreeMap;

const CLC: u8 = 0xF8;
const THREADS: usize = 4;
/// Operand forms repeat with even distances, so an odd stride meets each group.
const DEFAULT_STRIDE: usize = 13;

fn stride() -> usize {
    std::env::var("RAX_UNDEFINED_STRIDE").map_or(DEFAULT_STRIDE, |text| {
        text.parse().expect("the stride is a decimal number")
    })
}

/// Turn off every extension that a CPU can lack.
fn disable_extensions(cpu: &mut X86_64Vcpu) {
    cpu.set_xeon_phi_avx512_enabled(false);
    cpu.set_vp2intersect_enabled(false);
    cpu.set_sse4a_enabled(false);
    cpu.set_tbm_enabled(false);
    cpu.set_xop_enabled(false);
    cpu.set_avx10_media_enabled(false);
    cpu.set_avx10_vminmax_enabled(false);
    cpu.set_avx10_sat_convert_enabled(false);
    cpu.set_apx_enabled(false);
}

/// Whether the interpreter raises #UD for `insn`.
fn is_undefined(machine: &mut Machine, insn: &[u8], configure: fn(&mut X86_64Vcpu)) -> bool {
    machine.load(insn);
    configure(&mut machine.cpu);
    let result = machine.cpu.step();
    machine.cpu.drain_smc();
    matches!(result, Err(Error::InvalidInstruction { .. }))
}

/// How native code departs from an exact stop in front of `insn`.
fn violation(machine: &mut Machine, insn: &[u8], configure: fn(&mut X86_64Vcpu)) -> Option<String> {
    // The endless loop behind the instruction keeps the region small.
    let mut code = vec![CLC];
    code.extend_from_slice(insn);
    code.extend_from_slice(&[0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0xEB, 0xFE]);
    let pc = machine.load(&code);
    configure(&mut machine.cpu);
    let region = machine
        .cpu
        .jit_compile_region_with_options(true, true, None)
        .expect("compilation reads only mapped code")?;
    let before = machine.cpu.regs.clone();
    let retired = machine.cpu.insn_count;
    machine.cpu.jit_run_region_native(&region);
    let after = &machine.cpu.regs;
    if after.rip != pc + 1 || machine.cpu.insn_count != retired + 1 {
        return Some(format!(
            "retired {} instructions to {:#x}",
            machine.cpu.insn_count - retired,
            after.rip.wrapping_sub(pc)
        ));
    }
    let general = |cpu: &rax_state::snapshot::Registers| {
        (
            cpu.rax, cpu.rcx, cpu.rdx, cpu.rbx, cpu.rsp, cpu.rbp, cpu.rsi, cpu.rdi, cpu.rflags,
        )
    };
    let vector = |cpu: &rax_state::snapshot::Registers| {
        (
            cpu.xmm,
            cpu.ymm_high,
            cpu.zmm_high,
            cpu.zmm_ext,
            cpu.k,
            cpu.mm,
        )
    };
    (general(after) != general(&before) || vector(after) != vector(&before))
        .then(|| "changed registers".to_string())
}

/// Violations by opcode group.
type Violations = BTreeMap<String, Vec<String>>;

/// Number of undefined encodings in `map`, and those that native code retires.
fn sweep(mode: Mode, map: Map, configure: fn(&mut X86_64Vcpu)) -> (usize, Violations) {
    let encodings: Vec<_> = generate(map, mode).into_iter().step_by(stride()).collect();
    if encodings.is_empty() {
        return Default::default();
    }
    std::thread::scope(|scope| {
        let workers: Vec<_> = encodings
            .chunks(encodings.len().div_ceil(THREADS))
            .map(|chunk| {
                scope.spawn(move || {
                    let mut direct = Machine::new(mode);
                    let mut native = Machine::new(mode);
                    let mut undefined = 0;
                    let mut found = Violations::new();
                    for insn in chunk {
                        if !is_undefined(&mut direct, insn, configure) {
                            continue;
                        }
                        undefined += 1;
                        if let Some(text) = violation(&mut native, insn, configure) {
                            let name = group(map, insn);
                            found
                                .entry(name)
                                .or_default()
                                .push(format!("{insn:02x?}: {text}"));
                        }
                    }
                    (undefined, found)
                })
            })
            .collect();
        let mut undefined = 0;
        let mut all = Violations::new();
        for worker in workers {
            let (count, found) = worker.join().unwrap();
            undefined += count;
            for (name, mut examples) in found {
                all.entry(name).or_default().append(&mut examples);
            }
        }
        (undefined, all)
    })
}

fn assert_undefined_encodings_stop(mode: Mode, configure: fn(&mut X86_64Vcpu)) {
    let mut violations = Vec::new();
    let mut checked = 0;
    for map in Map::ALL {
        let (count, found) = sweep(mode, map, configure);
        checked += count;
        for (name, examples) in found {
            violations.push(format!(
                "{} {} {name} x{}: {}",
                mode.name(),
                map.name(),
                examples.len(),
                examples[0]
            ));
        }
    }
    assert!(checked > 0);
    assert!(violations.is_empty(), "{}", violations.join("\n"));
}

#[test]
fn undefined_encodings_stop_native_code() {
    for mode in [
        Mode::Long,
        Mode::Protected32,
        Mode::Real16,
        Mode::Virtual8086,
    ] {
        assert_undefined_encodings_stop(mode, |_| {});
    }
}

#[test]
fn absent_extensions_stop_native_code() {
    for mode in [Mode::Long, Mode::Protected32] {
        assert_undefined_encodings_stop(mode, disable_extensions);
    }
}
