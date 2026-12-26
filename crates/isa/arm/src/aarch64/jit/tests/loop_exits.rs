//! Registers and flags where a region stops because its budget is used up.

use super::*;

const ENTRY: u64 = 0x100;

fn cpu(program: &[u32]) -> AArch64Cpu {
    let mut cpu = AArch64Cpu::new(
        AArch64Config::default(),
        Box::new(FlatMemory::new(0, 0x1000)),
    );
    let bytes: Vec<_> = program.iter().flat_map(|word| word.to_le_bytes()).collect();
    cpu.write_memory(ENTRY, &bytes).unwrap();
    cpu.set_pc(ENTRY);
    cpu
}

/// Runs `program` natively for at most `budget` instructions and compares the
/// result with the same number of interpreted ones. Returns their number.
#[track_caller]
fn compare_stop(program: &[u32], budget: u64) -> u64 {
    let mut native = cpu(program);
    let retired = native.jit_try_multi_block(budget);
    let mut direct = cpu(program);
    direct.execution.disabled = true;
    for _ in 0..retired {
        direct.step().unwrap();
    }
    assert_eq!(native.get_pc(), direct.get_pc(), "budget {budget}: PC");
    for index in 0..31 {
        assert_eq!(
            native.get_x(index),
            direct.get_x(index),
            "budget {budget}: X{index} after {retired} instructions"
        );
    }
    assert_eq!(native.nzcv, direct.nzcv, "budget {budget}: NZCV");
    retired
}

/// The head of the loop overwrites a register and the flags that the end of the
/// loop wrote. Code that runs where the region stopped can still read them.
#[test]
fn a_spent_budget_leaves_the_values_of_the_loop_end() {
    let program = [
        0xd280_0041, // mov x1, #2
        0xeb01_005f, // cmp x2, x1
        0x9100_0400, // add x0, x0, #1
        0xd280_0061, // mov x1, #3
        0xeb01_003f, // cmp x1, x1
        0x17ff_fffb, // b entry
    ];
    for budget in [6, 7, 12, 60, 100] {
        let retired = compare_stop(&program, budget);
        assert!(
            retired >= 6,
            "budget {budget}: {retired} native instructions"
        );
    }
}
