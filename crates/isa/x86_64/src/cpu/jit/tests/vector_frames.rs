//! Regions that load and store the vector registers that they name.
//!
//! Such a region has no other vector register and no other opmask of the guest
//! in the host. The names come from the operations, so an operation has to name
//! every register that its instruction reads or changes, also one that only
//! keeps a part of its old value. The region also knows from the operations
//! whether an instruction depends on MXCSR.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::thread;

use rax_smir::abi::x86_64::X86_VECTOR_STATE_INACTIVE;
use rax_smir::ir::ops::{OpKind, SmirOp};
use rax_smir::ir::types::{ArchReg, FunctionId, SourceArch, VReg, X86Reg};
use rax_smir::ir::{FunctionBuilder, Terminator};
use rax_smir::lift::x86_64::X86_64Lifter;
use rax_smir::lift::{LiftContext, SmirLifter};
use rax_smir_x86_64::host::has_avx512;
use rax_smir_x86_64::lower::X86VectorFrame;
use vm_memory::{Bytes, GuestAddress};

use super::census::differential::{differences, prepare};
use super::census::encodings::{Map, generate};
use super::census::machine::{Direct, Machine, Mode};
use super::chain::{CODE, FUNCTIONS, calls_with, install, run_chain, state};
use super::host::{HostLevel, with_host_level};
use super::*;
use crate::cpu::jit::state::{
    is_computation, is_independent_of_vectors, is_kernel_control, is_system_query,
};

const THREADS: usize = 4;

/// Vector registers and opmasks, one bit for each.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Named {
    vectors: u32,
    opmasks: u8,
    /// Whether the region needs the guest MXCSR.
    mxcsr: bool,
}

/// Whether a region with these operations needs the guest MXCSR.
fn uses_mxcsr(ops: &[SmirOp]) -> bool {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
    let split_blocks = HashSet::from([builder.current_block()]);
    for op in ops {
        builder.push_op(0x1000, op.kind.clone());
    }
    builder.set_terminator(Terminator::Return { values: vec![] });
    let function = builder.finish();
    let is_scalar = is_independent_of_vectors;
    // A region with a split block has a frame with every register, except on
    // Windows.
    let exits = HashMap::new();
    let frame = X86VectorFrame::of(&function, &exits, &split_blocks, is_scalar, false);
    frame.is_none_or(|frame| frame.uses_mxcsr())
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
    let mut named = Named {
        mxcsr: uses_mxcsr(&lifted.ops),
        ..Named::default()
    };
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

/// Rounding toward zero with FTZ and DAZ, all exceptions masked, and no status
/// flag.
const OTHER_MXCSR: u32 = 0xFFC0;

/// Run `insn` with two values in each register that it does not name, and with
/// two values of MXCSR if its region does not need the one of the guest. `None`
/// if it raises #UD or no frame can have its registers.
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
                if !named.mxcsr {
                    machine.cpu.mxcsr = OTHER_MXCSR;
                }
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
        if !named.mxcsr {
            let changed = machines[1].cpu.mxcsr;
            if changed != OTHER_MXCSR {
                found.push(format!("MXCSR becomes {changed:#x}"));
            }
            machines[1].cpu.mxcsr = machines[0].cpu.mxcsr;
        }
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
            assert_eq!(region.linked_entry.is_some(), has_frame);
            let entry = region.exec.chain_entry(FUNCTIONS[0], 0, None, vector_state);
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

/// Pass through the loop of `machine` in the chain, and through the one of
/// `direct` in the interpreter. A pass has `pass` instructions.
fn compare_chain(mut machine: Machine, mut direct: Machine, pass: u64) {
    let cpu = &mut machine.cpu;
    install(cpu, &[CODE, FUNCTIONS[0], FUNCTIONS[1], FUNCTIONS[2]]);
    run_chain(cpu, 128, 2 * pass);
    assert_eq!(cpu.jit_chain.len(), 7);
    while cpu.regs.rip != FUNCTIONS[1] {
        run_chain(cpu, 1, 1);
    }
    let retired = run_chain(cpu, 1, 30 * pass);
    assert!((30 * pass..32 * pass).contains(&retired), "{retired}");

    while direct.cpu.insn_count != cpu.insn_count {
        direct.cpu.step().unwrap();
    }
    direct.cpu.materialize_flags();
    assert_eq!(state(cpu), state(&direct.cpu));
    let found = differences(&machine, &direct, 0, &[(DATA, 0x200)]);
    assert!(found.is_empty(), "{found:#x?}");
}

#[test]
fn regions_with_zmm_registers_are_part_of_the_chain() {
    if !has_avx512() {
        return;
    }
    for code in [MASKED, WITH_HELPER] {
        compare_chain(masked_calls(code), masked_calls(code), PASS);
    }
}

/// Operand of [`IN_MEMORY`].
const DATA: u64 = 0x21_0000;
/// VPADDQ ZMM1, ZMM17, [RSI]{1to8}; VMOVDQU64 ZMM16, [RSI+40h];
/// VPADDD YMM2{K1}{z}, YMM1, YMM18; VMOVDQU64 [RSI+80h], ZMM1;
/// VPSUBD YMM16, YMM2, [RSI+C0h]; VMOVDQA32 [RSI+C0h]{K1}, YMM16; RET
const IN_MEMORY: &[&[u8]] = &[
    &[0x62, 0xF1, 0xF5, 0x50, 0xD4, 0x0E],
    &[0x62, 0xE1, 0xFE, 0x48, 0x6F, 0x46, 0x01],
    &[0x62, 0xB1, 0x75, 0xA9, 0xFE, 0xD2],
    &[0x62, 0xF1, 0xFE, 0x48, 0x7F, 0x4E, 0x02],
    &[0x62, 0xE1, 0x6D, 0x28, 0xFA, 0x46, 0x06],
    &[0x62, 0xE1, 0x7D, 0x29, 0x7F, 0x46, 0x06],
    &[0xC3],
];

/// VPADDD YMMn, YMMn, YMMn+1 for all 16 registers, and a masked instruction that
/// needs temporaries: VPTERNLOGD ZMM17{K1}, ZMM1, ZMM18, 96h. RET
fn every_low_register() -> Vec<Vec<u8>> {
    let add = |register: u8| {
        let next = (register + 1) & 15;
        let prefix = 0x41 | u8::from(register < 8) << 7 | u8::from(next < 8) << 5;
        let modrm = 0xC0 | (register & 7) << 3 | (next & 7);
        vec![0xC4, prefix, (!register & 15) << 3 | 5, 0xFE, modrm]
    };
    let mut code: Vec<_> = (0..16).map(add).collect();
    code.push(vec![0x62, 0xA3, 0x75, 0x49, 0x25, 0xCA, 0x96]);
    code.push(vec![0xC3]);
    code
}

/// SHA256MSG1 XMM4, XMM5; SHA256RNDS2 XMM6, XMM7, XMM0; RET
const HASHES: &[&[u8]] = &[
    &[0x0F, 0x38, 0xCC, 0xE5],
    &[0x0F, 0x38, 0xCB, 0xF7],
    &[0xC3],
];

/// [`masked_calls`] with values in every vector register and in memory.
fn split_calls(code: &[u8]) -> Machine {
    let mut machine = masked_calls(code);
    machine.cpu.set_jit_strict_host(false);
    machine.cpu.regs.rsi = DATA;
    let mut value = 0x0123_4567_89AB_CDEFu64;
    let mut next = || {
        value = value.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(1);
        value
    };
    for index in 0..32 {
        // XMM2 and XMM3 are the operands of a floating-point instruction.
        if !(2..4).contains(&index) {
            let vector = std::array::from_fn(|_| next());
            set_vector(&mut machine.cpu, index, vector);
        }
    }
    let data: Vec<u8> = (0..64).flat_map(|_| next().to_le_bytes()).collect();
    let address = GuestAddress(DATA);
    machine.memory.write_slice(&data, address).unwrap();
    machine
}

/// Split blocks work on YMM0 to YMM15 in the host and take everything else from
/// the state. Their temporaries are host registers that the region does not
/// name, if there is one.
#[test]
fn regions_with_split_blocks_have_a_frame() {
    let concat = |code: &[&[u8]]| (code.len() as u64, code.concat());
    let full = every_low_register();
    let programs = [
        (PASS - 9, MASKED.to_vec()),
        concat(IN_MEMORY),
        (full.len() as u64, full.concat()),
        concat(HASHES),
    ];
    let mut levels = vec![HostLevel::Sse42];
    if std::arch::is_x86_feature_detected!("avx2") {
        levels.push(HostLevel::Avx2);
    }
    for level in levels {
        for (instructions, code) in &programs {
            with_host_level(level, || {
                let mut machine = split_calls(code);
                install(&mut machine.cpu, &[FUNCTIONS[0]]);
                let region = callee(&machine.cpu);
                assert!(region.uses_vector, "{level:?} {code:02x?}");
                assert_eq!(region.has_vector_frame, cfg!(not(windows)));
                let pass = 9 + instructions;
                compare_chain(split_calls(code), split_calls(code), pass);
            });
        }
    }
}
