//! Census of the A64 encoding space for native code on an x86-64 host.
//!
//! The bit patterns come from the `__opcode` lines of Arm's ASL. Every encoding
//! is sampled with fixed-seed operands. The class of an encoding is the worst
//! class among its allocated words:
//! - `native`: the ordinary path is inline code. A cold path may call a helper.
//! - `helper`: the ordinary path calls a runtime helper.
//! - `callout`: the instruction has no lowering, so the region runtime executes
//!   it through `insn_fallback_fn` and the region continues.
//! - `exit`: the instruction leaves the instruction stream or changes state that
//!   the region was compiled for.
//! - `reject`: the lowerer refuses an instruction that the gate admits.

use std::collections::{BTreeMap, HashMap, HashSet};

use rax_model_arm::decoder::Mnemonic;
use rax_model_arm::decoder::aarch64::Aarch64Decoder;

use super::Aarch64X86_64Lowerer;
use super::host_features::HostFeatures;
use crate::ir::types::{ArchReg, ArmReg, BlockId, FunctionId, SourceArch, VReg};
use crate::ir::{SmirBlock, SmirFunction, Terminator};
use crate::lift::arm::aarch64::Aarch64Lifter;
use crate::lift::{ControlFlow, LiftContext, SmirLifter};
use crate::lower::SmirLowerer;
use crate::runtime::admission::is_aarch64_x86_64_native_safe_with_fallbacks;

const ASL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../docs/architecture/arm/asl/arm_instrs.asl"
);
const WORDS_PER_ENCODING: usize = 24;
const PC: u64 = 0x4_0000;

/// SplitMix64, so that a seed gives the same words everywhere.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }
}

struct Encoding {
    name: String,
    mask: u32,
    value: u32,
}

fn a64_encodings() -> Vec<Encoding> {
    let source = std::fs::read_to_string(ASL).unwrap();
    let mut encodings = Vec::new();
    let mut name = "";
    let mut a64 = false;
    for line in source.lines().map(str::trim) {
        if let Some(value) = line.strip_prefix("__encoding ") {
            name = value;
        } else if let Some(value) = line.strip_prefix("__instruction_set ") {
            a64 = value == "A64";
        } else if let Some(pattern) = line.strip_prefix("__opcode ")
            && a64
        {
            let (mut mask, mut value) = (0, 0);
            for bit in pattern.bytes().filter(|bit| b"01x".contains(bit)) {
                mask = mask << 1 | u32::from(bit != b'x');
                value = value << 1 | u32::from(bit == b'1');
            }
            encodings.push(Encoding {
                name: name.to_string(),
                mask,
                value,
            });
        }
    }
    encodings
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Class {
    Native,
    Helper,
    Callout(String),
    Exit,
    Reject(String),
}

/// Exception generation and return, and the system instructions that the region
/// runtime always gives to the interpreter.
fn leaves_the_instruction_stream(raw: u32) -> bool {
    raw & 0xff00_0000 == 0xd400_0000
        || raw & 0xffff_f3e0 == 0xd69f_03e0
        || raw == 0xd6bf_03e0
        || raw & 0xffff_0000 == 0
}

fn is_system(raw: u32) -> bool {
    raw & 0xffc0_0000 == 0xd500_0000 && raw & 0xffff_f01f != 0xd503_301f && raw != 0xd503_201f
}

fn terminator(control: &ControlFlow, next: BlockId) -> Option<Terminator> {
    Some(match control {
        ControlFlow::NextInsn
        | ControlFlow::Fallthrough
        | ControlFlow::Branch { .. }
        | ControlFlow::DirectBranch(_) => Terminator::Branch { target: next },
        ControlFlow::CondBranch { .. } => Terminator::CondBranch {
            cond: VReg::Imm(1),
            true_target: next,
            false_target: next,
        },
        ControlFlow::CondBranchReg { cond, .. } => Terminator::CondBranch {
            cond: *cond,
            true_target: next,
            false_target: next,
        },
        ControlFlow::Call { target } => Terminator::Call {
            target: target.clone(),
            args: Vec::new(),
            continuation: next,
        },
        ControlFlow::IndirectBranch { target } => Terminator::IndirectBranch {
            target: *target,
            possible_targets: Vec::new(),
        },
        ControlFlow::Return | ControlFlow::ReturnTo(_) => Terminator::IndirectBranch {
            target: VReg::Arch(ArchReg::Arm(ArmReg::X(30))),
            possible_targets: Vec::new(),
        },
        _ => return None,
    })
}

/// Classify `raw`, or return `None` if the decoder does not allocate it.
fn classify(raw: u32, host: HostFeatures) -> Option<Class> {
    let decoded = Aarch64Decoder::decode(raw).ok()?;
    if matches!(decoded.mnemonic, Mnemonic::UNDEFINED | Mnemonic::UNKNOWN) {
        return None;
    }
    if leaves_the_instruction_stream(raw) || is_system(raw) {
        return Some(Class::Exit);
    }
    let mut context = LiftContext::new(SourceArch::Aarch64);
    let lifted = match Aarch64Lifter::new().lift_insn(PC, &raw.to_le_bytes(), &mut context) {
        Ok(lifted) => lifted,
        Err(_) => return Some(Class::Callout(format!("no lift: {:?}", decoded.mnemonic))),
    };
    let next = BlockId(1);
    // The lifter ends a block with a trap where it has no semantics to offer.
    let Some(terminator) = terminator(&lifted.control_flow, next) else {
        return Some(Class::Callout(format!("no lift: {:?}", decoded.mnemonic)));
    };
    let mut function = SmirFunction::new(FunctionId(0), BlockId(0), PC);
    let mut block = SmirBlock::new(BlockId(0), PC);
    let names: Vec<_> = lifted.ops.iter().map(|op| op_name(&op.kind)).collect();
    block.ops = lifted.ops;
    block.terminator = terminator;
    function.add_block(block);
    let mut exit = SmirBlock::new(next, PC + 4);
    exit.terminator = Terminator::Return { values: Vec::new() };
    function.add_block(exit);
    let exits = HashMap::from([(next, PC + 4)]);
    let calls = HashSet::new();
    if !is_aarch64_x86_64_native_safe_with_fallbacks(&function, &exits, true, true, &calls) {
        return Some(Class::Callout(format!("gate: {}", names.join("+"))));
    }
    let mut lowerer = Aarch64X86_64Lowerer::new();
    lowerer.set_host_features(host);
    lowerer.set_fast_tlb(true);
    lowerer.set_atomic_helpers(true);
    lowerer.set_atomic_pair_helpers(true);
    lowerer.set_native_exits(exits);
    Some(match lowerer.lower_function(&function) {
        Err(error) => Class::Reject(format!("{error:?}")),
        Ok(_) if lowerer.hot_helper_calls() != 0 => Class::Helper,
        Ok(_) => Class::Native,
    })
}

fn op_name(kind: &crate::ir::ops::OpKind) -> String {
    let text = format!("{kind:?}");
    let end = text.find([' ', '(', '{']).unwrap_or(text.len());
    text[..end].to_string()
}

#[test]
fn every_a64_encoding_has_an_admissible_class() {
    let mut random = Random(0);
    let host = HostFeatures::all();
    let mut counts = [0usize; 5];
    let mut details = BTreeMap::<String, Vec<String>>::new();
    for encoding in &a64_encodings() {
        let mut worst: Option<Class> = None;
        for _ in 0..WORDS_PER_ENCODING {
            let word = random.next() as u32 & !encoding.mask | encoding.value;
            worst = worst.max(classify(word, host));
        }
        let Some(class) = worst else {
            details
                .entry("not decoded".into())
                .or_default()
                .push(encoding.name.clone());
            continue;
        };
        let index = match &class {
            Class::Native => 0,
            Class::Helper => 1,
            Class::Callout(_) => 2,
            Class::Exit => 3,
            Class::Reject(_) => 4,
        };
        counts[index] += 1;
        if class != Class::Native {
            details
                .entry(format!("{class:?}"))
                .or_default()
                .push(encoding.name.clone());
        }
    }
    for (class, names) in &details {
        println!("{class}: {}", names.join(" "));
    }
    let [native, helper, callout, exit, reject] = counts;
    println!(
        "[census] guest=aarch64 host=x86_64 total={} native={native} helper={helper} \
         callout={callout} exit={exit} reject={reject}",
        counts.iter().sum::<usize>()
    );
    assert_eq!(reject, 0, "the gate admits what the lowerer refuses");
}
