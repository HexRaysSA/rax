//! Near transfers use operand size independently of address size.

use super::*;
use crate::smir::interpret::{BlockResult, SmirInterpreter};
use crate::smir::ir::context::{ArchRegState, ExitReason, SmirContext};
use crate::smir::ir::memory::{FlatMemory, SmirMemory};
use crate::smir::optimize::{OptLevel, optimize_function};

#[test]
fn indirect_near_transfers_preserve_zero_and_fault_at_the_instruction() {
    const PC: u64 = 0x1200;
    let ax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let bx = VReg::Arch(ArchReg::X86(X86Reg::Rbx));
    let sp = VReg::Arch(ArchReg::X86(X86Reg::Rsp));
    let interpreter = SmirInterpreter::new();
    for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
        for (code, full_ax, destination) in [
            (&[0xff, 0xe0][..], 0xffff_1234_0000, 0), // jmp ax
            (&[0x66, 0xff, 0xd0], 0xffff_1234_0000, 0x1234_0000), // call eax
            (&[0xff, 0x27], 0, 0x4567),               // jmp word [bx]
            (&[0xff, 0x17], 0, 0x4567),               // call word [bx]
        ] {
            let mut lifter = X86_64Lifter::strict();
            lifter.set_mode(X86LiftMode::Mode16);
            lifter.set_stack_width_16(true);
            lifter.set_segmented_addressing(true);
            let mut lift = LiftContext::new(SourceArch::X86_64);
            let mut function = lifter
                .lift_function_from_slice(PC, code, &mut lift)
                .unwrap();
            optimize_function(&mut function, level);
            let block = function.entry_block().unwrap();

            let mut ctx = SmirContext::new_x86_64();
            let ArchRegState::X86_64(x86) = &mut ctx.arch_regs else {
                unreachable!()
            };
            x86.cs_l = false;
            ctx.pc = PC;
            ctx.write_vreg(ax, full_ax);
            ctx.write_vreg(bx, 0xaaaa_001e);
            ctx.write_vreg(sp, 0x100);
            ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::DsBase)), 0x100);
            if code == [0xff, 0x27] || code == [0xff, 0x17] {
                // DS.base + BX is 0x11e. A one-byte mapping must fault
                // before changing SP or the return-address slot.
                let mut short = FlatMemory::new(0x11f);
                let result = interpreter.execute_block(&mut ctx, &mut short, block);
                assert!(
                    matches!(
                        result,
                        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
                    ),
                    "{result:?}"
                );
                assert_eq!((ctx.pc, ctx.read_vreg(sp)), (PC, 0x100));
                let mut slot = [0; 2];
                short.read(0xfe, &mut slot).unwrap();
                assert_eq!(slot, [0; 2]);
            }
            let mut memory = FlatMemory::new(0x120);
            memory.write(0x11e, &0x4567u16.to_le_bytes()).unwrap();
            let result = interpreter.execute_block(&mut ctx, &mut memory, block);
            assert!(
                matches!(result,BlockResult::Continue(pc) if pc==destination),
                "{code:x?} at {level:?}: {result:?}"
            );
            if code == [0xff, 0x17] {
                assert_eq!(ctx.read_vreg(sp), 0xfe);
                let mut slot = [0; 2];
                memory.read(0xfe, &mut slot).unwrap();
                assert_eq!(u16::from_le_bytes(slot), 0x1202);
            }
        }
    }
}
