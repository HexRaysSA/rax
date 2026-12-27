//! Regions that load and store the vector registers that they name.
//!
//! Such a region has no other vector register and no other opmask of the guest
//! in the host. The names come from the operations, so an operation has to name
//! every register that its instruction reads or changes, also one that only
//! keeps a part of its old value.

use std::sync::Arc;
use std::thread;

use rax_smir::abi::x86_64::X86_VECTOR_STATE_INACTIVE;
use rax_smir::ir::ops::{OpKind, SmirOp};
use rax_smir::ir::types::{ArchReg, SourceArch, VReg, X86Reg};
use rax_smir::lift::x86_64::X86_64Lifter;
use rax_smir::lift::{LiftContext, SmirLifter};

use super::census::differential::{differences, prepare};
use super::census::encodings::{Map, generate};
use super::census::machine::{Direct, Machine, Mode};
use super::chain::{CODE, FUNCTIONS, calls_with, install, run_chain, state};
use super::host::{HostLevel, with_host_level};
use super::*;
use crate::cpu::jit::state::{is_computation, is_kernel_control, is_system_query};

const THREADS: usize = 4;

/// Vector registers and opmasks, one bit for each.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Named {
    vectors: u32,
    opmasks: u8,
}

/// The registers in the operations of `insn`, or `None` if no region with a frame
/// has such an operation, or if its result is another one each time.
fn named_registers(insn: &[u8]) -> Option<Named> {
    let mut lifter = X86_64Lifter::strict();
    let mut context = LiftContext::new(SourceArch::X86_64);
    let lifted = lifter.lift_insn(0x1000, insn, &mut context).ok()?;
    let is_repeatable = |op: &SmirOp| match &op.kind {
        OpKind::X86ReadTsc(..) | OpKind::X86ReadPmc(..) | OpKind::X86Random { .. } => false,
        kind => is_computation(kind) || is_kernel_control(kind) || is_system_query(kind),
    };
    if !lifted.ops.iter().all(is_repeatable) {
        return None;
    }
    let mut named = Named::default();
    for op in &lifted.ops {
        for register in op.kind.dests().into_iter().chain(op.kind.source_vregs()) {
            match register {
                VReg::Arch(ArchReg::X86(
                    X86Reg::Xmm(index) | X86Reg::Ymm(index) | X86Reg::Zmm(index),
                )) => named.vectors |= 1 << index,
                VReg::Arch(ArchReg::X86(X86Reg::K(index))) => named.opmasks |= 1 << index,
                _ => {}
            }
        }
    }
    Some(named)
}

/// All 512 bits of a vector register.
fn vector(cpu: &X86_64Vcpu, index: usize) -> [u64; 8] {
    let regs = &cpu.regs;
    if index >= 16 {
        return regs.zmm_ext[index - 16];
    }
    let mut value = [0; 8];
    value[..2].copy_from_slice(&regs.xmm[index]);
    value[2..4].copy_from_slice(&regs.ymm_high[index]);
    value[4..].copy_from_slice(&regs.zmm_high[index]);
    value
}

fn set_vector(cpu: &mut X86_64Vcpu, index: usize, value: [u64; 8]) {
    let regs = &mut cpu.regs;
    if index >= 16 {
        regs.zmm_ext[index - 16] = value;
        return;
    }
    regs.xmm[index].copy_from_slice(&value[..2]);
    regs.ymm_high[index].copy_from_slice(&value[2..4]);
    regs.zmm_high[index].copy_from_slice(&value[4..]);
}

/// Replace every register that is not in `named` by its complement.
fn complement_others(cpu: &mut X86_64Vcpu, named: Named) {
    for index in 0..32 {
        if named.vectors >> index & 1 == 0 {
            let value = vector(cpu, index).map(|word| !word);
            set_vector(cpu, index, value);
        }
    }
    for index in 0..8 {
        if named.opmasks >> index & 1 == 0 {
            cpu.regs.k[index] = !cpu.regs.k[index];
        }
    }
}

/// Run `insn` with two values in each register that it does not name.
/// `None` if it raises #UD or no frame can have its registers.
fn influence_of_others(machines: &mut [Machine; 2], insn: &[u8]) -> Option<Vec<String>> {
    let named = named_registers(insn)?;
    let mut found = Vec::new();
    for state in 0..2 {
        let outcomes: [Direct; 2] = std::array::from_fn(|which| {
            let machine = &mut machines[which];
            let pc = machine.load(insn);
            prepare(machine, pc, state);
            if which == 1 {
                complement_others(&mut machine.cpu, named);
            }
            machine.step_at(pc)
        });
        if outcomes[0] == Direct::Undefined && outcomes[1] == Direct::Undefined {
            return None;
        }
        if outcomes[0] != outcomes[1] {
            found.push(format!("{outcomes:?}"));
        }
        // An unchanged register has its first value again.
        complement_others(&mut machines[1].cpu, named);
        let window = [(Mode::Long.data(), 0xA00)];
        found.extend(differences(&machines[1], &machines[0], 0, &window));
    }
    Some(found)
}

#[test]
fn operations_name_every_vector_register_of_their_instruction() {
    let maps = [
        Map::TwoByte,
        Map::ThreeByte38,
        Map::ThreeByte3A,
        Map::Vex,
        Map::Evex,
    ];
    let encodings: Vec<_> = maps
        .into_iter()
        .flat_map(|map| generate(map, Mode::Long))
        .collect();
    let mut compared = 0;
    let mut found = Vec::new();
    thread::scope(|scope| {
        let workers: Vec<_> = encodings
            .chunks(encodings.len().div_ceil(THREADS))
            .map(|chunk| {
                scope.spawn(move || {
                    let mut machines = [Machine::new(Mode::Long), Machine::new(Mode::Long)];
                    let results = chunk.iter().filter_map(|insn| {
                        influence_of_others(&mut machines, insn).map(|text| (insn, text))
                    });
                    results.collect::<Vec<_>>()
                })
            })
            .collect();
        for worker in workers {
            for (insn, differences) in worker.join().expect("a worker") {
                compared += 1;
                if let Some(first) = differences.first() {
                    found.push(format!("{insn:02x?}: {first}"));
                }
            }
        }
    });
    println!("[vector-frames] compared={compared}");
    assert!(compared > 40_000, "{compared}");
    let examples = &found[..found.len().min(40)];
    assert!(found.is_empty(), "{}: {examples:#?}", found.len());
}

/// Instructions of a pass of [`masked_calls`].
const PASS: u64 = 13;
/// VPADDQ ZMM17{K1}, ZMM17, ZMM18; KNOTW K1, K1; VADDSD XMM2, XMM2, XMM3; RET
const MASKED: &[u8] = &[
    0x62, 0xA1, 0xF5, 0x41, 0xD4, 0xCA, 0xC5, 0xF8, 0x44, 0xC9, 0xC5, 0xEB, 0x58, 0xD3, 0xC3,
];
/// [`MASKED`] with VMINMAXPD ZMM17{K1}, ZMM17, ZMM18, 1 in place of the packed
/// addition. That instruction of AVX10.2 is a helper on most hosts.
const WITH_HELPER: &[u8] = &[
    0x62, 0xA3, 0xF5, 0x41, 0x52, 0xCA, 0x01, 0xC5, 0xF8, 0x44, 0xC9, 0xC5, 0xEB, 0x58, 0xD3, 0xC3,
];

/// A loop whose first function is `code`. Its region has the ZMM registers of the
/// host also with an instruction that the host lacks.
fn masked_calls(code: &[u8]) -> Machine {
    let mut machine = calls_with(1_000_000, code);
    machine.cpu.set_jit_strict_host(true);
    let regs = &mut machine.cpu.regs;
    regs.k = std::array::from_fn(|index| 0x1111_1111_1111_1111 * index as u64);
    regs.k[1] = 0x5555;
    regs.zmm_ext[1] = std::array::from_fn(|lane| 1 << (8 * lane));
    regs.zmm_ext[2] = std::array::from_fn(|lane| lane as u64 + 1);
    (regs.xmm[2], regs.xmm[3]) = ([0, 5], [f64::to_bits(1.0), 7]);
    machine
}

fn callee(cpu: &X86_64Vcpu) -> Arc<JitRegion> {
    let region = cpu.jit_cache.get(&cpu.jit_cache_key(FUNCTIONS[0]));
    region.cloned().flatten().expect("the first function")
}

/// The code for a host with AVX-512, on every host.
#[test]
fn a_region_with_zmm_registers_has_a_frame() {
    with_host_level(HostLevel::Avx512, || {
        for (code, needs_helper) in [(MASKED, false), (WITH_HELPER, true)] {
            let mut machine = masked_calls(code);
            // `install` checks that this region can follow others.
            install(&mut machine.cpu, &[FUNCTIONS[0]]);
            let region = callee(&machine.cpu);
            assert!(region.uses_vector);
            assert!(!region.avx_ymm16_vector_state && !region.sse_xmm16_vector_state);
            let has_frame = cfg!(not(windows)) && !needs_helper;
            assert_eq!(region.has_vector_frame, has_frame);
            let vector_state = region.vector_state();
            assert_eq!(vector_state == X86_VECTOR_STATE_INACTIVE, has_frame);
            let entry = region.exec.chain_entry(FUNCTIONS[0], 0, vector_state);
            assert!(entry.is_some());
        }
    });
}

/// Time of a pass with and without the chain. Without it, the trampoline loads
/// and stores all vector registers and opmasks for each region that has one.
#[test]
#[ignore = "measurement"]
fn measure_regions_with_zmm_registers() {
    const PASSES: u64 = 20_000;
    for chained in [false, true] {
        let mut machine = masked_calls(MASKED);
        let cpu = &mut machine.cpu;
        cpu.set_jit_chained_calls(chained);
        cpu.step_insns(1000 * PASS, None, &mut 0).unwrap();
        let start = std::time::Instant::now();
        cpu.step_insns(PASSES * PASS, None, &mut 0).unwrap();
        let nanoseconds = start.elapsed().as_nanos() as f64 / PASSES as f64;
        println!("[vector-frames] chained={chained}: {nanoseconds:.1} ns per pass");
    }
}

/// Pass through the loop in the chain and in the interpreter.
#[test]
fn regions_with_zmm_registers_are_part_of_the_chain() {
    if !rax_smir_x86_64::host::has_avx512() {
        return;
    }
    for code in [MASKED, WITH_HELPER] {
        let mut machine = masked_calls(code);
        let cpu = &mut machine.cpu;
        install(cpu, &[CODE, FUNCTIONS[0], FUNCTIONS[1], FUNCTIONS[2]]);
        run_chain(cpu, 128, 2 * PASS);
        assert_eq!(cpu.jit_chain.len(), 7);
        while cpu.regs.rip != FUNCTIONS[1] {
            run_chain(cpu, 1, 1);
        }
        let retired = run_chain(cpu, 1, 30 * PASS);
        assert!((30 * PASS..32 * PASS).contains(&retired), "{retired}");

        let mut direct = masked_calls(code);
        while direct.cpu.insn_count != cpu.insn_count {
            direct.cpu.step().unwrap();
        }
        direct.cpu.materialize_flags();
        assert_eq!(state(cpu), state(&direct.cpu));
        let found = differences(&machine, &direct, 0, &[]);
        assert!(found.is_empty(), "{code:02x?}: {found:#x?}");
    }
}
