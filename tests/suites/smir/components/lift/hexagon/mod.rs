//! Cross-check lifted Hexagon packets against the execution engine.

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod native;

use crate::smir::interpret::{BlockResult, SmirInterpreter};
use crate::smir::ir::context::{ExitReason, SmirContext};
use crate::smir::ir::memory::FlatMemory;
use crate::smir::ir::types::{ArchReg, BlockId, HexagonReg, SourceArch};
use crate::smir::ir::{SmirBlock, Terminator, TrapKind};
use crate::smir::lift::{ControlFlow, LiftContext};
use rax_model_hexagon::decode::{AddrMode, DecodedInsn, MemSign, MemWidth};
use rax_smir::lift::hexagon::audit::lift_decoded_slot;

#[test]
fn faulting_postinc_imm_load_does_not_commit_base_update() {
    let load = DecodedInsn::Load {
        dst: 0,
        addr: AddrMode::PostIncImm { base: 0, offset: 4 },
        width: MemWidth::Word,
        sign: MemSign::Unsigned,
        pred: None,
    };
    let mut lift = LiftContext::new(SourceArch::Hexagon);
    let (ops, flow) = lift_decoded_slot(&load, 0x1000, &mut lift).unwrap();
    assert!(matches!(flow, ControlFlow::Fallthrough));

    let block = SmirBlock {
        id: BlockId(0),
        guest_pc: 0x1000,
        phis: vec![],
        ops,
        terminator: Terminator::Trap {
            kind: TrapKind::Halt,
        },
        extent: None,
        exec_count: 0,
    };

    let base = ArchReg::Hexagon(HexagonReg::R(0));
    let mut ctx = SmirContext::new_hexagon();
    ctx.write_arch_reg(base, 0x2000);

    let mut memory = FlatMemory::new(0x1000);
    let exit = SmirInterpreter::new().execute_block(&mut ctx, &mut memory, &block);

    assert!(
        matches!(
            exit,
            BlockResult::Exit(ExitReason::MemoryFault {
                addr: 0x2000,
                write: false,
            })
        ),
        "expected a read fault at 0x2000, got {exit:?}"
    );
    assert_eq!(ctx.read_arch_reg(base), 0x2000);
}
