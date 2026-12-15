//! V69 HVX §2.1.1. LLVM encodes each reversed pair. Keep QEMU's packet
//! aligned and apply the same register permutation to both its entry and
//! exit files. This is a bijection even for accumulators. QEMU 11.0.3 reads
//! reversed pairs correctly but writes an odd destination's second half to
//! base+1 instead of the partner named in the assembly.
use super::*;
use rax::smir::ir::context::ArchRegState;
use rax::smir::optimize::OptLevel;
use rax::smir::{BlockResult, ExitReason, FlatMemory, SmirInterpreter};

#[path = "../../../support/hexagon_memory.rs"]
mod packet_memory;

fn permute(file: &mut [[u32; VWORDS]; VREGS], mask: u32) {
    for lo in (0..VREGS).step_by(2) {
        if mask & (1 << lo) != 0 {
            file.swap(lo, lo + 1);
        }
    }
}

pub(super) fn compare_smir(words: &[u32], input: &Case, expected: &Out, label: &str) {
    compare_smir_isa(words, input, expected, label, HexagonIsa::V69);
}

pub(super) fn compare_smir_isa(
    words: &[u32],
    input: &Case,
    expected: &Out,
    label: &str,
    isa: HexagonIsa,
) {
    let mut before = HexagonRegisters::default();
    before.set_pc(CODE_ADDR);
    before.r.copy_from_slice(&input.st[..NREG]);
    before.p = input.st[I_PRED].to_le_bytes();
    before.c[8] = input.st[I_USR];
    before.v = input.v;
    let mut after = before.clone();
    after.v = expected.v;
    let ArchRegState::Hexagon(reference) = packet_memory::context(&after).arch_regs else {
        unreachable!()
    };
    for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
        let f = packet_memory::function_for_isa(words, level, isa);
        let mut state = packet_memory::context(&before);
        let result = SmirInterpreter::new().execute_block(
            &mut state,
            &mut FlatMemory::new(0x4000),
            f.entry_block().unwrap(),
        );
        assert!(
            matches!(result, BlockResult::Exit(ExitReason::Halt)),
            "{label} {level:?}: {result:?}"
        );
        let ArchRegState::Hexagon(actual) = state.arch_regs else {
            unreachable!()
        };
        for i in 0..VREGS {
            assert_eq!(actual.v[i], reference.v[i], "{label} {level:?} V{i}");
        }
        assert_eq!(&actual.r, &expected.st[..NREG], "{label} {level:?} GPRs");
        assert_eq!(
            u32::from_le_bytes(actual.p),
            expected.st[I_PRED],
            "{label} {level:?} P3:0"
        );
        assert_eq!(actual.usr, expected.st[I_USR], "{label} {level:?} USR");
    }
}

/// Each pair in the corpus is disjoint from its single-vector operands.
/// Follow the LLVM spelling, independent of the emulator's opcode tables.
pub(super) fn reversed(
    name: &str,
    cases: &[(&str, &str)],
    n: usize,
    inputs: &[Case],
    results: &[Out],
) {
    let mut variants = Vec::new();
    let mut source = Vec::new();
    for (index, (_, asm)) in cases.iter().enumerate() {
        let mut fields = 0u32;
        for lo in (0..VREGS).step_by(2) {
            if asm.contains(&format!("v{}:{lo}", lo + 1)) {
                fields |= 1 << lo;
            }
        }
        let mut mask = fields;
        while mask != 0 {
            let mut variant = asm.to_string();
            for lo in (0..VREGS).step_by(2) {
                if mask & (1 << lo) != 0 {
                    variant =
                        variant.replace(&format!("v{}:{lo}", lo + 1), &format!("v{lo}:{}", lo + 1));
                }
            }
            variants.push(variant);
            source.push((index, mask));
            mask = (mask - 1) & fields;
        }
    }
    if variants.is_empty() {
        return;
    }
    let words = assemble(&variants).expect("assemble V69 reversed HVX pairs");
    assert_eq!(words.len(), variants.len());
    let mut coverage = hvx_native::Coverage::default();
    for ((label, words), (index, mask)) in variants.iter().zip(words).zip(source) {
        for sample in 0..n {
            let i = index * n + sample;
            assert_ne!(
                words, inputs[i].words,
                "LLVM dropped the pair order: {label}"
            );
            let mut input = inputs[i].clone();
            let mut expected = results[i].clone();
            permute(&mut input.v, mask);
            permute(&mut expected.v, mask);
            let actual = run_rax(&words, &input).unwrap_or_else(|| panic!("rejected {label}"));
            for r in 0..VREGS {
                assert_eq!(actual.v[r], expected.v[r], "{label} direct V{r}");
            }
            assert_eq!(&actual.st[..NREG], &expected.st[..NREG], "{label} GPRs");
            assert_eq!(actual.st[I_PRED], expected.st[I_PRED], "{label} P3:0");
            assert_eq!(actual.st[I_USR], expected.st[I_USR], "{label} USR");
            compare_smir(&words, &input, &expected, label);
            coverage.check(name, cases[index].0, &words, &input, &expected);
        }
    }
    coverage.report(name, true);
    eprintln!("[hvx-pairs] {name}: {} reversed cases", variants.len() * n);
}
