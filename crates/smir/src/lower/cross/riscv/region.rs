//! How a compiled RISC-V region runs single instructions in the runtime,
//! bounds its retirement and continues in other regions.

use std::collections::HashMap;

use crate::ir::types::BlockId;

/// One guest instruction that `RiscVGuestRegs::insn_fallback_fn` executes.
///
/// The instruction occupies a block of its own without operations, so
/// `retired_count` is exact when the callback runs. The block's terminator is
/// taken only after [`crate::abi::riscv::RV_CALLOUT_NEXT`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RiscVCallout {
    pub guest_pc: u64,
    /// Opaque value passed to the callback.
    pub token: u64,
}

/// Offsets of the status and interrupt registers in the hart to which
/// `RiscVGuestRegs::hart` points. `external_seip` is a `bool`, the others are
/// 64-bit values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RiscVHartLayout {
    pub mstatus: i32,
    pub mie: i32,
    pub mip: i32,
    /// Level of the external supervisor interrupt, which `mip` does not have.
    pub external_seip: i32,
    pub mideleg: i32,
    pub time: i32,
    /// Interrupts that `mideleg` can delegate.
    pub supervisor_interrupts: u64,
}

/// A counter that `RiscVGuestRegs::readable_counters` admits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RiscVCounter {
    Cycle,
    Time,
    Instret,
}

/// Storage of a privileged CSR in the hart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RiscVHartRegister {
    /// A 64-bit value at `offset` that native code does not depend on. Reads
    /// and writes apply `mask`.
    Value { offset: i32, mask: u64 },
    /// `mstatus` or its view `sstatus`. Bit `summary` is SD, which no write
    /// changes.
    Status {
        readable: u64,
        writable: u64,
        summary: u64,
    },
    /// `mie`, or `sie` if `delegated`.
    InterruptEnables { delegated: bool },
    /// `mip`, or `sip` if `delegated`. Only the supervisor interrupts change,
    /// and only the software interrupt through `sip`.
    PendingInterrupts { delegated: bool },
    /// `mideleg`, whose value selects the mode that takes an interrupt. Reads and
    /// writes apply `mask`.
    Delegation { mask: u64 },
    /// Address of a trap handler at `offset`. The low two bits of a new value
    /// are the mode: 1 remains, and every other one becomes 0. `mask` has the
    /// bits of the register except bit 1.
    TrapVector { offset: i32, mask: u64 },
    /// A register without storage. It has the same value for every access and
    /// ignores writes.
    Constant { value: u64 },
    /// A counter shifted right by `shift` bits, of which `mask` remains. The
    /// access does not change it.
    Counter {
        counter: RiscVCounter,
        shift: u8,
        mask: u64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RiscVCsrOperation {
    Swap,
    Set,
    Clear,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RiscVCsrOperand {
    /// Integer register.
    Register(u8),
    Immediate(u8),
}

/// New value of a CSR.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RiscVCsrChange {
    pub operation: RiscVCsrOperation,
    pub operand: RiscVCsrOperand,
}

/// CSR instruction that native code executes in the hart itself while
/// `RiscVGuestRegs::csr_privilege` is at least `privilege`, a nonzero value, or
/// while `RiscVGuestRegs::readable_counters` contains the counter it reads.
///
/// The callout of the same block executes the instruction in all other cases:
/// when it changes a bit of `mstatus` that affects a translation or when an
/// interrupt can become deliverable. It must write no register but `rd`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RiscVCsrAccess {
    pub register: RiscVHartRegister,
    pub change: Option<RiscVCsrChange>,
    /// Integer register for the old value, or 0.
    pub rd: u8,
    pub privilege: u8,
}

/// Region-level behavior that both host lowerers implement.
#[derive(Clone, Debug, Default)]
pub struct RiscVRegionExits {
    /// Blocks that stand for one instruction executed by the runtime.
    pub callouts: HashMap<BlockId, RiscVCallout>,
    /// Members of `callouts` that native code usually executes.
    pub csr_accesses: HashMap<BlockId, RiscVCsrAccess>,
    pub hart: RiscVHartLayout,
    /// Blocks that end with an indirect jump whose targets the runtime wants to
    /// know, and the PC of the jump. A jump that leaves the region stores the PC
    /// and the target in `RiscVGuestRegs::jump_pc` and `jump_target`.
    pub observed_jumps: HashMap<BlockId, u64>,
    /// Check at every block entry that the block's instructions fit in
    /// `retirement_budget`, and exit with `EXIT_BUDGET` at the block's PC when
    /// they do not. `loop_budget` is then unused.
    pub exact_budget: bool,
    /// Search `chain_table_ptr` on exits to a guest PC, and ask `resolve_fn` for
    /// an address that it does not have, before returning.
    pub chained: bool,
}

#[cfg(all(
    test,
    feature = "jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod tests {
    use super::*;
    use crate::abi::riscv::registers::RiscVGuestRegs;
    use crate::abi::riscv::{
        RV_CALLOUT_CHAIN, RV_CALLOUT_LEAVE, RV_CALLOUT_NEXT, RV_CHAIN_ENTRIES, RV_CHAIN_SIZE,
        RvChainEntry,
    };
    use crate::ir::flags::FlagUpdate;
    use crate::ir::ops::OpKind;
    use crate::ir::types::{
        ArchReg, BlockId, Condition, FunctionId, OpWidth, RiscVReg, SrcOperand, VReg,
    };
    use crate::ir::{FunctionBuilder, SmirFunction, Terminator};
    use crate::lower::SmirLowerer;
    #[cfg(target_arch = "aarch64")]
    use crate::lower::cross::riscv::aarch64::RiscVAarch64Lowerer as HostLowerer;
    #[cfg(target_arch = "x86_64")]
    use crate::lower::cross::riscv::x86_64::RiscVX86_64Lowerer as HostLowerer;
    use crate::runtime::executable_memory::ExecutableMemory;
    use std::sync::atomic::AtomicU32;

    const EXIT_RETURN: u64 = 0;
    const EXIT_TRAP: u64 = 1;
    const EXIT_BUDGET: u64 = 4;

    fn x(index: u8) -> VReg {
        VReg::Arch(ArchReg::RiscV(RiscVReg::X(index)))
    }

    fn increment(index: u8) -> OpKind {
        OpKind::Add {
            dst: x(index),
            src1: x(index),
            src2: SrcOperand::Imm(1),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        }
    }

    struct Region {
        memory: ExecutableMemory,
        entry: usize,
    }

    impl Region {
        fn compile(function: &SmirFunction, configure: impl FnOnce(&mut HostLowerer)) -> Self {
            let mut lowerer = HostLowerer::new();
            configure(&mut lowerer);
            let entry = lowerer.lower_function(function).unwrap().entry_offset;
            let code = lowerer.finalize().unwrap();
            Self {
                memory: ExecutableMemory::new(&code).unwrap(),
                entry,
            }
        }

        /// Where a chained exit continues.
        fn code_address(&self) -> u64 {
            self.memory.as_ptr() as u64
        }

        fn run(&self, state: &mut RiscVGuestRegs) {
            // SAFETY: The lowerer above emitted the entry for this ABI, and
            // every callback pointer a test region uses is set in `state`.
            unsafe { self.memory.run_riscv(self.entry, state) };
        }
    }

    macro_rules! host_fn {
        ($($item:tt)*) => {
            #[cfg(target_arch = "aarch64")]
            unsafe extern "C" $($item)*
            #[cfg(target_arch = "x86_64")]
            unsafe extern "sysv64" $($item)*
        };
    }

    host_fn! {
        fn callout(state: *mut RiscVGuestRegs, guest_pc: u64, token: u64) -> u64 {
            // SAFETY: Native code passes the exclusive state of the caller.
            let state = unsafe { &mut *state };
            state.x[10] = guest_pc;
            state.x[11] = token;
            state.x[12] = state.retired_count;
            match state.x[13] {
                RV_CALLOUT_LEAVE => {
                    state.pc = guest_pc;
                    state.exit_reason = EXIT_TRAP;
                }
                RV_CALLOUT_CHAIN => {
                    state.pc = 0x9000;
                    state.exit_reason = EXIT_RETURN;
                    state.retired_count += 1;
                }
                _ => {}
            }
            state.x[13]
        }
    }

    fn state() -> RiscVGuestRegs {
        RiscVGuestRegs {
            retirement_budget: u64::MAX,
            insn_fallback_fn: callout as *const () as u64,
            exit_reason: u64::MAX,
            ..RiscVGuestRegs::default()
        }
    }

    #[test]
    fn callout_blocks_leave_continue_or_chain() {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
        let entry = builder.current_block();
        let called = builder.create_block(0x1004);
        let last = builder.create_block(0x1008);
        builder.push_op(0x1000, increment(1));
        builder.set_terminator(Terminator::Branch { target: called });
        builder.switch_to_block(called);
        builder.set_terminator(Terminator::Branch { target: last });
        builder.switch_to_block(last);
        builder.push_op(0x1008, increment(1));
        builder.set_terminator(Terminator::Return { values: vec![] });
        let region = Region::compile(&builder.finish(), |lowerer| {
            lowerer.set_block_insn_counts([entry, called, last].map(|id| (id, 1)).into());
            lowerer.set_region_exits(RiscVRegionExits {
                callouts: [(
                    called,
                    RiscVCallout {
                        guest_pc: 0x1004,
                        token: 0xfeed_face_cafe_beef,
                    },
                )]
                .into(),
                exact_budget: true,
                ..RiscVRegionExits::default()
            });
        });

        for (status, x1, retired, pc, reason) in [
            (RV_CALLOUT_LEAVE, 1, 1, 0x1004, EXIT_TRAP),
            (RV_CALLOUT_NEXT, 2, 3, 0x100c, EXIT_RETURN),
            (RV_CALLOUT_CHAIN, 1, 2, 0x9000, EXIT_RETURN),
        ] {
            let mut state = state();
            state.x[13] = status;
            region.run(&mut state);
            assert_eq!(state.x[1], x1, "status {status}");
            assert_eq!(state.x[10..13], [0x1004, 0xfeed_face_cafe_beef, 1]);
            assert_eq!(state.retired_count, retired, "status {status}");
            assert_eq!(state.pc, pc, "status {status}");
            assert_eq!(state.exit_reason, reason, "status {status}");
        }
    }

    #[test]
    fn exact_budget_stops_before_the_block_that_does_not_fit() {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
        let entry = builder.current_block();
        builder.push_op(0x1000, increment(1));
        builder.push_op(0x1004, increment(2));
        builder.set_terminator(Terminator::Branch { target: entry });
        let region = Region::compile(&builder.finish(), |lowerer| {
            lowerer.set_block_insn_counts([(entry, 3)].into());
            lowerer.set_backedges([((entry, entry), 0x1000)].into());
            lowerer.set_region_exits(RiscVRegionExits {
                exact_budget: true,
                ..RiscVRegionExits::default()
            });
        });
        for (budget, loops) in [(0, 0), (2, 0), (3, 1), (5, 1), (6, 2), (3000, 1000)] {
            let mut state = state();
            state.retirement_budget = budget;
            region.run(&mut state);
            assert_eq!(state.x[1..3], [loops, loops], "budget {budget}");
            assert_eq!(state.retired_count, loops * 3, "budget {budget}");
            assert_eq!(state.pc, 0x1000);
            assert_eq!(state.exit_reason, EXIT_BUDGET);
        }

        // A pending exit request stops the loop after one iteration.
        let request = AtomicU32::new(1);
        let mut state = state();
        state.exit_request_ptr = &raw const request as u64;
        region.run(&mut state);
        assert_eq!(state.x[1], 1);
        assert_eq!(state.exit_reason, EXIT_BUDGET);
    }

    #[test]
    fn a_dead_selection_does_not_decide_the_branch_after_it() {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
        let taken = builder.create_block(0x2000);
        let other = builder.create_block(0x3000);
        let [equal, selected] = std::array::from_fn(|_| builder.alloc_vreg());
        for kind in [
            OpKind::Cmp {
                src1: x(2),
                src2: SrcOperand::Reg(x(3)),
                width: OpWidth::W64,
            },
            OpKind::SetCC {
                dst: equal,
                cond: Condition::Eq,
                width: OpWidth::W64,
            },
            OpKind::Select {
                dst: selected,
                cond: equal,
                src_true: x(4),
                src_false: x(5),
                width: OpWidth::W64,
            },
        ] {
            builder.push_op(0x1000, kind);
        }
        builder.set_terminator(Terminator::CondBranch {
            cond: x(1),
            true_target: taken,
            false_target: other,
        });
        for (block, pc, register) in [(taken, 0x2000, 6), (other, 0x3000, 7)] {
            builder.switch_to_block(block);
            builder.push_op(pc, increment(register));
            builder.set_terminator(Terminator::Return { values: vec![] });
        }
        let region = Region::compile(&builder.finish(), |_| {});
        for (condition, right) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            let mut state = state();
            state.x[1] = condition;
            state.x[3] = right;
            region.run(&mut state);
            assert_eq!(state.x[6..8], [condition, 1 - condition], "x3 = {right}");
        }
    }

    /// The host has fewer SIMD registers than the guest, so some moves read a
    /// floating-point register from the state.
    #[test]
    fn a_boxed_value_can_be_moved_from_a_register_without_a_host_register() {
        const BOX: u64 = 0xffff_ffff_0000_0000;
        let f = |index| VReg::Arch(ArchReg::RiscV(RiscVReg::F(index)));
        let mov = |dst, src| OpKind::Mov {
            dst,
            src: SrcOperand::Reg(src),
            width: OpWidth::W64,
        };
        let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
        let next = builder.create_block(0x1004);
        for index in (1..32).chain(1..32).chain(1..32) {
            builder.push_op(0x1000, mov(x(index), f(index)));
        }
        builder.push_op(
            0x1000,
            OpKind::Or {
                dst: f(0),
                src1: x(1),
                src2: SrcOperand::Imm(BOX as i64),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        builder.push_op(0x1000, mov(f(31), f(0)));
        builder.set_terminator(Terminator::Branch { target: next });
        builder.switch_to_block(next);
        builder.push_op(0x1004, mov(x(2), f(31)));
        builder.set_terminator(Terminator::Return { values: vec![] });
        let region = Region::compile(&builder.finish(), |_| {});
        let mut state = state();
        state.f = std::array::from_fn(|index| 0x3f80_0000 + index as u64);
        region.run(&mut state);
        assert_eq!(state.x[2], BOX | 0x3f80_0001);
        assert_eq!([state.f[0], state.f[31]], [BOX | 0x3f80_0001; 2]);
    }

    /// A far call computes its target from the PC before it jumps through a
    /// register.
    #[test]
    fn a_jump_to_a_known_block_compares_nothing() {
        const TARGET: u64 = 0x2_0000;
        let code = |jump: &dyn Fn(VReg, BlockId) -> Terminator| {
            let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
            let address = builder.alloc_vreg();
            let target = builder.create_block(TARGET);
            builder.push_op(
                0x1000,
                OpKind::Mov {
                    dst: address,
                    src: SrcOperand::Imm(TARGET as i64),
                    width: OpWidth::W64,
                },
            );
            builder.set_terminator(jump(address, target));
            builder.switch_to_block(target);
            builder.push_op(TARGET, increment(1));
            builder.set_terminator(Terminator::Return { values: vec![] });
            let mut lowerer = HostLowerer::new();
            lowerer.lower_function(&builder.finish()).unwrap();
            lowerer.finalize().unwrap()
        };
        let direct = code(&|_, target| Terminator::Branch { target });
        let computed = code(&|address, target| Terminator::IndirectBranch {
            target: address,
            possible_targets: vec![target],
        });
        assert_eq!(computed, direct);
    }

    #[test]
    fn a_jump_that_leaves_the_region_is_recorded() {
        const JUMP: u64 = 0x1_2345_6004;
        const INSIDE: u64 = 0x1_2345_6008;
        let mut builder = FunctionBuilder::new(FunctionId(0), JUMP - 4);
        let entry = builder.current_block();
        let inside = builder.create_block(INSIDE);
        builder.push_op(JUMP - 4, increment(1));
        builder.set_terminator(Terminator::IndirectBranch {
            target: x(5),
            possible_targets: vec![inside],
        });
        builder.switch_to_block(inside);
        builder.push_op(INSIDE, increment(1));
        builder.set_terminator(Terminator::Return { values: vec![] });
        let function = builder.finish();
        let region = |observed: bool| {
            Region::compile(&function, |lowerer| {
                lowerer.set_region_exits(RiscVRegionExits {
                    observed_jumps: observed.then_some((entry, JUMP)).into_iter().collect(),
                    ..RiscVRegionExits::default()
                });
            })
        };
        const NONE: (u64, u64) = (RiscVGuestRegs::NO_JUMP, 0);
        for (observed, target, x1, recorded) in [
            (true, INSIDE, 2, NONE),
            (true, INSIDE + 4, 1, (JUMP, INSIDE + 4)),
            (
                true,
                0x8000_0000_0000_0002,
                1,
                (JUMP, 0x8000_0000_0000_0002),
            ),
            (false, INSIDE + 4, 1, NONE),
        ] {
            let mut state = state();
            state.x[5] = target;
            region(observed).run(&mut state);
            assert_eq!(state.x[1], x1, "{target:#x}");
            assert_eq!((state.jump_pc, state.jump_target), recorded, "{target:#x}");
            if x1 == 1 {
                assert_eq!(state.pc, target);
            }
        }
    }

    #[test]
    fn chained_exit_enters_only_a_region_of_the_same_context() {
        const TARGET: u64 = 0x2_0006;
        let chained = |function: &SmirFunction| {
            Region::compile(function, |lowerer| {
                lowerer.set_region_exits(RiscVRegionExits {
                    chained: true,
                    ..RiscVRegionExits::default()
                });
            })
        };
        let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
        builder.push_op(0x1000, increment(1));
        builder.set_terminator(Terminator::IndirectBranch {
            target: x(5),
            possible_targets: vec![],
        });
        let first = chained(&builder.finish());

        // A frame of its own checks that the first region's frame is gone.
        let mut builder = FunctionBuilder::new(FunctionId(1), TARGET);
        let temporary = builder.alloc_vreg();
        builder.push_op(
            TARGET,
            OpKind::Add {
                dst: temporary,
                src1: x(1),
                src2: SrcOperand::Imm(0x40),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        builder.push_op(
            TARGET,
            OpKind::Mov {
                dst: x(2),
                src: SrcOperand::Reg(temporary),
                width: OpWidth::W64,
            },
        );
        builder.set_terminator(Terminator::Return { values: vec![] });
        let second = chained(&builder.finish());

        let same_slot = TARGET + (RV_CHAIN_SIZE as u64) * 2;
        let entry = RvChainEntry {
            pc: TARGET,
            context: 7,
            code: second.code_address(),
            region: 0x55,
        };
        let mut table = vec![RvChainEntry::INVALID; RV_CHAIN_ENTRIES];
        table[RvChainEntry::index(TARGET)] = entry;
        // Another region has displaced it to the next entry.
        let mut shared = vec![RvChainEntry::INVALID; RV_CHAIN_ENTRIES];
        shared[RvChainEntry::index(TARGET)] = RvChainEntry {
            pc: same_slot,
            code: 0,
            ..entry
        };
        shared[RvChainEntry::index(TARGET) + 1] = entry;

        let request = AtomicU32::new(0);
        let start = |context: u64, target: u64| RiscVGuestRegs {
            chain_table_ptr: table.as_ptr() as u64,
            chain_context: context,
            region_token: 0x44,
            exit_request_ptr: &raw const request as u64,
            ..{
                let mut state = state();
                state.x[5] = target;
                state
            }
        };

        for table in [&table, &shared] {
            let mut state = start(7, TARGET);
            state.chain_table_ptr = table.as_ptr() as u64;
            first.run(&mut state);
            assert_eq!(state.x[1..3], [1, 0x41]);
            assert_eq!((state.pc, state.region_token), (TARGET + 4, 0x55));
            assert_eq!(state.exit_reason, EXIT_RETURN);
        }

        let mut no_table = start(7, TARGET);
        no_table.chain_table_ptr = 0;
        let mut displaced = start(8, TARGET);
        displaced.chain_table_ptr = shared.as_ptr() as u64;
        for mut state in [start(8, TARGET), start(7, same_slot), no_table, displaced] {
            first.run(&mut state);
            assert_eq!(state.x[1..3], [1, 0]);
            assert_eq!((state.pc, state.region_token), (state.x[5], 0x44));
            assert_eq!(state.exit_reason, EXIT_RETURN);
        }

        // The runtime can know a region that the table does not have.
        let elsewhere = RvChainEntry {
            region: 0x66,
            ..entry
        };
        let resolving = |context: u64, target: u64, result: u64| RiscVGuestRegs {
            resolve_fn: resolve_to_context as *const () as usize as u64,
            ctx: result,
            ..start(context, target)
        };
        let known = &raw const elsewhere as u64;
        for (context, target) in [(8, TARGET), (7, same_slot)] {
            let mut state = resolving(context, target, known);
            first.run(&mut state);
            assert_eq!(state.x[1..3], [1, 0x41]);
            assert_eq!((state.pc, state.region_token), (TARGET + 4, 0x66));

            let mut state = resolving(context, target, 0);
            first.run(&mut state);
            assert_eq!((state.pc, state.region_token), (target, 0x44));
        }

        request.store(2, std::sync::atomic::Ordering::Relaxed);
        for mut state in [start(7, TARGET), resolving(8, TARGET, known)] {
            first.run(&mut state);
            assert_eq!((state.pc, state.region_token), (TARGET, 0x44));
        }
    }

    /// `resolve_fn` that returns the entry in `ctx` once. The entered region
    /// asks again when it ends.
    #[cfg(target_arch = "x86_64")]
    unsafe extern "sysv64" fn resolve_to_context(state: *mut RiscVGuestRegs) -> u64 {
        // SAFETY: Generated code passes its register file.
        std::mem::take(unsafe { &mut (*state).ctx })
    }

    #[cfg(target_arch = "aarch64")]
    unsafe extern "C" fn resolve_to_context(state: *mut RiscVGuestRegs) -> u64 {
        // SAFETY: Generated code passes its register file.
        std::mem::take(unsafe { &mut (*state).ctx })
    }
}
