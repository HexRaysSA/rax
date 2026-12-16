//! Flat-memory scalar Hexagon execution fixtures shared by packet contracts.
use rax::config::{Endianness, HexagonIsa};
use rax::error::{Error, MemoryAccessKind};
use rax::isa::hexagon::HexagonVcpu;
use rax::vm::vcpu::{CpuState, HexagonRegisters, VCpu};
use std::sync::Arc;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

pub(crate) const LOW_MEMORY: [u8; 8] = [0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32, 0x10];

pub(crate) fn assert_alignment(
    error: Error,
    pc: u64,
    address: u64,
    alignment: u32,
    access: MemoryAccessKind,
) {
    assert!(
        matches!(error, Error::AlignmentFault { pc:p, address:a, alignment:n, access:k }
        if p == pc && a == address && n == alignment && k == access),
        "{error:?}"
    );
}
pub(crate) fn machine(
    word: u32,
    address: u32,
    pc: u32,
    endian: Endianness,
) -> (HexagonVcpu, Arc<GuestMemoryMmap>, HexagonRegisters) {
    let memory = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x4000)]).unwrap());
    let code = match endian {
        Endianness::Little => word.to_le_bytes(),
        Endianness::Big => word.to_be_bytes(),
    };
    memory.write_slice(&code, GuestAddress(pc as u64)).unwrap();
    memory
        .write_slice(&[0xa5; 32], GuestAddress(0x2000))
        .unwrap();
    memory.write_slice(&LOW_MEMORY, GuestAddress(0x10)).unwrap();
    let mut regs = HexagonRegisters::default();
    regs.set_pc(pc);
    regs.r[1] = address;
    regs.r[2] = 0x11223344;
    regs.r[3] = 0x55667788;
    let mut cpu = HexagonVcpu::new(0, memory.clone(), HexagonIsa::V68, endian);
    cpu.set_state(&CpuState::hexagon(regs.clone())).unwrap();
    (cpu, memory, regs)
}
pub(crate) fn regs(cpu: &HexagonVcpu) -> HexagonRegisters {
    let CpuState::Hexagon(state) = cpu.get_state().unwrap() else {
        unreachable!()
    };
    state.regs
}
pub(crate) fn function(
    words: &[u32],
    level: rax::smir::optimize::OptLevel,
) -> rax::smir::ir::SmirFunction {
    function_for_isa(words, level, HexagonIsa::V68)
}

pub(crate) fn function_for_isa(
    words: &[u32],
    level: rax::smir::optimize::OptLevel,
    isa: HexagonIsa,
) -> rax::smir::ir::SmirFunction {
    function_at(words, level, isa, 0x1000)
}

pub(crate) fn function_at(
    words: &[u32],
    level: rax::smir::optimize::OptLevel,
    isa: rax::config::HexagonIsa,
    pc: u64,
) -> rax::smir::ir::SmirFunction {
    use rax::smir::ir::types::{FunctionId, SourceArch};
    use rax::smir::ir::{FunctionBuilder, Terminator, TrapKind};
    use rax::smir::{HexagonLifter, LiftContext, SmirLifter};
    let mut lifter = HexagonLifter::new(isa);
    let mut context = LiftContext::new(SourceArch::Hexagon);
    let mut builder = FunctionBuilder::new(FunctionId(0), pc);
    for (index, word) in words.iter().enumerate() {
        let lifted = lifter
            .lift_insn(pc + index as u64 * 4, &word.to_le_bytes(), &mut context)
            .unwrap();
        for op in lifted.ops {
            builder.push_op(op.guest_pc, op.kind);
        }
    }
    builder.set_terminator(Terminator::Trap {
        kind: TrapKind::Halt,
    });
    let mut function = builder.finish();
    rax::smir::optimize::optimize_function(&mut function, level);
    function
}

// Preserve the real indirect terminator for indirect transfers and RTE.
// Straight-line fixtures terminate the block with a synthetic halt.
pub(crate) fn control_function_at(
    words: &[u32],
    level: rax::smir::optimize::OptLevel,
    isa: HexagonIsa,
    pc: u64,
) -> rax::smir::ir::SmirFunction {
    use rax::smir::ir::types::{BlockId, FunctionId, SourceArch};
    use rax::smir::ir::{FunctionBuilder, Terminator, TrapKind};
    use rax::smir::lift::ControlFlow;
    use rax::smir::{HexagonLifter, LiftContext, SmirLifter};
    let mut lifter = HexagonLifter::new(isa);
    let mut context = LiftContext::new(SourceArch::Hexagon);
    let mut builder = FunctionBuilder::new(FunctionId(0), pc);
    let mut end = Terminator::Trap {
        kind: TrapKind::Halt,
    };
    for (index, word) in words.iter().enumerate() {
        let lifted = lifter
            .lift_insn(pc + 4 * index as u64, &word.to_le_bytes(), &mut context)
            .unwrap();
        for op in lifted.ops {
            builder.push_op(op.guest_pc, op.kind);
        }
        match lifted.control_flow {
            // Standalone block execution uses guest addresses as block IDs.
            ControlFlow::Branch { target } | ControlFlow::DirectBranch(target) => {
                end = Terminator::Branch {
                    target: BlockId(target as u32),
                };
            }
            ControlFlow::CondBranchReg {
                cond,
                taken,
                not_taken,
            } => {
                end = Terminator::CondBranch {
                    cond,
                    true_target: BlockId(taken as u32),
                    false_target: BlockId(not_taken as u32),
                };
            }
            ControlFlow::IndirectBranch { target } => {
                end = Terminator::IndirectBranch {
                    target,
                    possible_targets: vec![],
                }
            }
            ControlFlow::Syscall => {
                end = Terminator::Trap {
                    kind: TrapKind::SystemCall,
                }
            }
            ControlFlow::Fallthrough | ControlFlow::NextInsn => {}
            other => panic!("unexpected event probe transfer {other:?}"),
        }
    }
    builder.set_terminator(end);
    let mut function = builder.finish();
    rax::smir::optimize::optimize_function(&mut function, level);
    function
}

pub(crate) fn context(registers: &HexagonRegisters) -> rax::smir::SmirContext {
    use rax::smir::ir::types::{ArchReg, HexagonReg};
    let mut state = rax::smir::SmirContext::new_hexagon();
    state.pc = u64::from(registers.pc());
    state.arch_regs.set_pc(state.pc);
    for n in 0..32 {
        state.write_arch_reg(
            ArchReg::Hexagon(HexagonReg::R(n)),
            registers.r[n as usize] as u64,
        );
    }
    for n in 0..4 {
        state.write_arch_reg(
            ArchReg::Hexagon(HexagonReg::P(n)),
            registers.p[n as usize] as u64,
        );
    }
    let rax::smir::ir::context::ArchRegState::Hexagon(hexagon) = &mut state.arch_regs else {
        unreachable!();
    };
    hexagon.c5 = registers.c[5];
    hexagon.frame_limit = registers.c[16];
    hexagon.frame_key = registers.c[17];
    hexagon.upcycle = u64::from(registers.c[14]) | (u64::from(registers.c[15]) << 32);
    hexagon.utimer = u64::from(registers.c[30]) | (u64::from(registers.c[31]) << 32);
    hexagon.packet_count = u64::from(registers.c[18]) | (u64::from(registers.c[19]) << 32);
    hexagon.ugp = registers.c[10];
    hexagon.gp = registers.c[11];
    hexagon.usr = registers.c[8];
    hexagon.sa = [registers.c[0], registers.c[2]];
    hexagon.lc = [registers.c[1], registers.c[3]];
    hexagon.m = [registers.c[6], registers.c[7]];
    hexagon.cs = [registers.c[12], registers.c[13]];
    for (destination, source) in hexagon.v.iter_mut().zip(&registers.v) {
        for (value, pair) in destination.iter_mut().zip(source.chunks_exact(2)) {
            *value = u64::from(pair[0]) | (u64::from(pair[1]) << 32);
        }
    }
    for (destination, source) in hexagon.q.iter_mut().zip(&registers.q) {
        for (value, pair) in destination.iter_mut().zip(source.chunks_exact(2)) {
            *value = u64::from(pair[0]) | (u64::from(pair[1]) << 32);
        }
    }
    state
}

pub(crate) fn lifted(
    words: &[u32],
    registers: &HexagonRegisters,
    level: rax::smir::optimize::OptLevel,
) -> (
    rax::smir::SmirContext,
    rax::smir::FlatMemory,
    rax::smir::BlockResult,
) {
    use rax::smir::ir::memory::SmirMemory;
    let function = function(words, level);
    let mut state = context(registers);
    let mut memory = rax::smir::FlatMemory::new(0x4000);
    memory.write(0x2000, &[0xa5; 32]).unwrap();
    memory.write(0x10, &LOW_MEMORY).unwrap();
    let result = rax::smir::SmirInterpreter::new().execute_block(
        &mut state,
        &mut memory,
        function.entry_block().unwrap(),
    );
    (state, memory, result)
}
