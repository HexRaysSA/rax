//! Replayed vector instructions with a stack operand after optimization.

use super::*;
use crate::smir::ir::X86InstructionBytes;
use crate::smir::ir::types::SourceArch;
use crate::smir::lift::x86_64::X86_64Lifter;
use crate::smir::lift::{LiftContext, SmirLifter};
use crate::smir::lower::SmirLowerer;
use crate::smir::lower::runtime::is_native_clobber_safe_excluding;
use crate::smir::lower::x86_64::X86_64Lowerer;
use std::collections::HashMap;

const PC: u64 = 0x1000;

#[test]
fn existing_evex_rotate_stack_memory_admits_and_lowers_at_all_optimizer_levels() {
    // VPRORD xmm1,[rsp],7 and VPRORD xmm1,[rbp],7.
    for bytes in [
        &[0x62, 0xF1, 0x75, 0x08, 0x72, 0x04, 0x24, 0x07][..],
        &[0x62, 0xF1, 0x75, 0x08, 0x72, 0x45, 0x00, 0x07][..],
    ] {
        let mut lifter = X86_64Lifter::strict();
        let mut context = LiftContext::new(SourceArch::X86_64);
        let lifted = lifter.lift_insn(PC, bytes, &mut context).unwrap();
        assert_eq!(lifted.bytes_consumed, bytes.len());
        let mut block = SmirBlock::new(BlockId(0), PC);
        block.ops = lifted.ops;
        block.set_terminator(Terminator::Return { values: vec![] });
        let mut base = SmirFunction::new(FunctionId(0), block.id, PC);
        base.add_block(block);
        base.x86_instruction_bytes
            .insert((BlockId(0), PC), X86InstructionBytes::new(bytes).unwrap());
        for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
            let mut function = base.clone();
            optimize_function(&mut function, level);
            assert!(
                is_native_clobber_safe_excluding(&function, &HashMap::new(), true),
                "{bytes:02X?} {level:?}: {:#?}",
                function.blocks[0].ops
            );
            let mut lowerer = X86_64Lowerer::new();
            lowerer.set_mem_helpers(true);
            lowerer.set_preserve_vector_mem_helpers(true);
            lowerer.set_jit_fault_deopt_guards(true);
            lowerer.lower_function(&function).unwrap();
            let code = lowerer.finalize().unwrap();
            assert!(!code.is_empty(), "{bytes:02X?} {level:?}");
        }
    }
}
