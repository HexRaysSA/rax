//! Chains of regions with and without R16 to R31.

use vm_memory::{Bytes, GuestAddress};

use super::census::encodings::{Map, generate};
use super::census::machine::{Direct, Machine, Mode};
use super::census::{group, length};
use super::chain::{CODE, FUNCTIONS, install, run, run_batch, run_chain};
use super::random_operands::setting;
use super::*;

/// Instructions of one pass through [`calls`].
const PASS: u64 = 12;
/// Address of the HLT behind the loop.
const END: u64 = CODE + 19;

/// A loop that calls a function with R16, one without extended registers and one
/// that stores its result into R31, `passes` times.
fn calls(passes: u64) -> Machine {
    let mut machine = Machine::new(Mode::Long);
    let mut code = Vec::new();
    for function in FUNCTIONS {
        code.push(0xE8); // CALL
        let next = CODE + code.len() as u64 + 4;
        code.extend_from_slice(&((function - next) as u32).to_le_bytes());
    }
    // DEC EDI; JNZ to the start; HLT
    code.extend_from_slice(&[0xFF, 0xCF, 0x75, 0xED, 0xF4]);
    let functions: [&[u8]; 3] = [
        // ADD R16, 3; RET
        &[0xD5, 0x18, 0x83, 0xC0, 3, 0xC3],
        // ADD EDX, 100; RET
        &[0x83, 0xC2, 100, 0xC3],
        // ADD R31, R16, RDX; XCHG [RBX], R31; RET
        &[
            0x62, 0xFC, 0x84, 0x10, 0x01, 0xD0, 0xD5, 0x4C, 0x87, 0x3B, 0xC3,
        ],
    ];
    let memory = &machine.memory;
    memory.write_slice(&code, GuestAddress(CODE)).unwrap();
    for (function, code) in FUNCTIONS.into_iter().zip(functions) {
        memory.write_slice(code, GuestAddress(function)).unwrap();
    }
    machine.reset_cpu();
    machine.cpu.set_jit_chained_calls(true);
    let regs = &mut machine.cpu.regs;
    (regs.rip, regs.rdx, regs.rdi) = (CODE, 0, passes);
    for (index, register) in (16..32).enumerate() {
        machine.cpu.set_reg(register, 0x1111 * index as u64, 8);
    }
    machine
}

/// All general registers, RIP, the status flags and the instruction count.
fn state(cpu: &mut X86_64Vcpu) -> [u64; 35] {
    cpu.materialize_flags();
    std::array::from_fn(|index| match index {
        32 => cpu.regs.rip,
        33 => cpu.regs.rflags & 0x8D5,
        34 => cpu.insn_count,
        register => cpu.get_reg(register as u8, 8),
    })
}

#[test]
fn a_chain_keeps_the_extended_registers() {
    let mut machine = calls(1000);
    let cpu = &mut machine.cpu;
    install(cpu, &[CODE, FUNCTIONS[0], FUNCTIONS[1], FUNCTIONS[2]]);
    run_chain(cpu, 128, 2 * PASS);
    // Rust enters a single region.
    let retired = run_chain(cpu, 1, 100 * PASS);
    assert!((100 * PASS..102 * PASS).contains(&retired), "{retired}");
    run_chain(cpu, 1, u64::MAX);
    assert_eq!(cpu.regs.rip, END);

    let mut direct = calls(1000);
    while direct.cpu.regs.rip != END {
        direct.cpu.step().unwrap();
    }
    assert_eq!(cpu.regs.r16, 3000);
    assert_eq!(state(cpu), state(&mut direct.cpu));
}

/// Every end of a chain stores all registers, and every start loads them.
#[test]
fn a_batch_keeps_the_extended_registers() {
    let (mut machine, mut direct) = (calls(1_000_000), calls(1_000_000));
    let (cpu, direct) = (&mut machine.cpu, &mut direct.cpu);
    run_batch(cpu, direct, 20_000, None);
    for count in (2..5 * PASS).chain([1000, 4099]) {
        cpu.regs.r16 ^= count;
        direct.regs.r16 ^= count;
        cpu.jit_start_counting();
        run_batch(cpu, direct, count, None);
        let interpreted = cpu.jit_interpreted();
        assert!(interpreted < 6, "{count}: {interpreted}");
        assert_eq!(state(cpu), state(direct), "{count}");
    }
}

/// Whether the instruction is in the two-byte map, whose MMX and system
/// instructions return to the run loop, with a REX2 prefix or without one.
fn is_two_byte_opcode(map: Map, insn: &[u8]) -> bool {
    let payload = insn.iter().skip_while(|&&byte| byte != 0xD5).nth(1);
    map == Map::Rex2 && payload.is_some_and(|payload| payload & 0x80 != 0)
}

/// `RAX_APX_STRIDE` sets the distance between the encodings.
#[test]
fn regions_with_apx_follow_one_another() {
    let stride = setting("RAX_APX_STRIDE", 13) as usize;
    let mut machine = Machine::new(Mode::Long);
    let mut single = std::collections::BTreeSet::new();
    let mut chained = 0;
    for map in [Map::Rex2, Map::ApxMap4] {
        for insn in generate(map, Mode::Long).into_iter().step_by(stride) {
            let outcome = machine.step(&insn);
            if is_two_byte_opcode(map, &insn) || !matches!(outcome, Direct::Retired(_)) {
                continue;
            }
            let insn = &insn[..length(Mode::Long, &insn, &outcome)];
            // The padding is for conditional branches, and the JMP makes a loop.
            let mut code = [insn, &[0x90; 4]].concat();
            code.extend([0xEB, (code.len() as u8 + 2).wrapping_neg()]);
            machine.load(&code);
            let region = machine.cpu.jit_compile_region_with_edge_exits(true);
            if region.unwrap().is_some_and(|region| region.fast_chainable) {
                chained += 1;
            } else {
                single.insert(group(map, insn));
            }
        }
    }
    println!("[apx] stride={stride} chained={chained}");
    assert!(chained > 10_000 / stride, "{chained}");
    assert!(single.is_empty(), "{single:?}");
}

/// Time of a pass with APX and without it.
#[test]
#[ignore = "measurement"]
fn measure_extended_registers() {
    const PASSES: u64 = 5_000_000;
    let mut machine = calls(PASSES);
    let start = std::time::Instant::now();
    run(&mut machine);
    let picoseconds = start.elapsed().as_nanos() * 1000 / u128::from(PASSES);
    println!("[apx] calls with extended registers: {picoseconds} ps per pass");
}
