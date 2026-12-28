//! Packet-boundary and all-or-nothing backend publication contracts.
use super::packet_memory::{context, function, machine};
use rax::config::Endianness;
use rax::smir::ir::memory::{MemoryError, PacketCommitError, PacketWrite, SmirMemory};
use rax::smir::ir::types::*;
use rax::smir::ir::{SmirBlock, Terminator, TrapKind};
use rax::smir::optimize::OptLevel;
use rax::smir::{
    BlockResult, ExitReason, FlatMemory, OpKind, SmirContext, SmirInterpreter, SmirOp,
};

struct NoPacketMemory {
    memory: FlatMemory,
    writes: usize,
    reads: Vec<(GuestAddr, usize)>,
}

impl SmirMemory for NoPacketMemory {
    fn read(&mut self, addr: GuestAddr, data: &mut [u8]) -> Result<(), MemoryError> {
        self.reads.push((addr, data.len()));
        self.memory.read(addr, data)
    }
    fn write(&mut self, addr: GuestAddr, data: &[u8]) -> Result<(), MemoryError> {
        self.writes += 1;
        self.memory.write(addr, data)
    }
    fn probe(&self, addr: GuestAddr, size: usize, write: bool) -> Result<(), MemoryError> {
        self.memory.probe(addr, size, write)
    }
    fn atomic_load(
        &mut self,
        addr: GuestAddr,
        size: MemWidth,
        order: MemoryOrder,
    ) -> Result<u64, MemoryError> {
        self.memory.atomic_load(addr, size, order)
    }
    fn atomic_store(
        &mut self,
        addr: GuestAddr,
        value: u64,
        size: MemWidth,
        order: MemoryOrder,
    ) -> Result<(), MemoryError> {
        self.memory.atomic_store(addr, value, size, order)
    }
    fn compare_and_swap(
        &mut self,
        addr: GuestAddr,
        expected: u64,
        new: u64,
        size: MemWidth,
        success: MemoryOrder,
        failure: MemoryOrder,
    ) -> Result<(u64, bool), MemoryError> {
        self.memory
            .compare_and_swap(addr, expected, new, size, success, failure)
    }
    fn atomic_rmw(
        &mut self,
        addr: GuestAddr,
        op: AtomicOp,
        value: u64,
        size: MemWidth,
        order: MemoryOrder,
    ) -> Result<u64, MemoryError> {
        self.memory.atomic_rmw(addr, op, value, size, order)
    }
    fn load_exclusive(&mut self, addr: GuestAddr, size: MemWidth) -> Result<u64, MemoryError> {
        self.memory.load_exclusive(addr, size)
    }
    fn store_exclusive(
        &mut self,
        addr: GuestAddr,
        value: u64,
        size: MemWidth,
    ) -> Result<bool, MemoryError> {
        self.memory.store_exclusive(addr, value, size)
    }
    fn clear_exclusive(&mut self) {
        self.memory.clear_exclusive();
    }
    fn fence(&mut self, kind: FenceKind) {
        self.memory.fence(kind);
    }
}

#[test]
fn a_backend_without_packet_publication_reports_unsupported_before_any_write() {
    let (_, _, mut before) = machine(0x78004038, 0x2000, 0x1000, Endianness::Little);
    before.r[24] = 0x99;
    for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
        for word in [0xa181_c200, 0xa0c1_c000] {
            // memw(R1)=R2 and dczeroa(R1)
            let function = function(&[0x78004038, word], level);
            let mut state = context(&before);
            let mut memory = NoPacketMemory {
                memory: FlatMemory::new(0x4000),
                writes: 0,
                reads: Vec::new(),
            };
            memory.memory.write(0x2000, &[0xa5; 32]).unwrap();
            let result = SmirInterpreter::new().execute_block(
                &mut state,
                &mut memory,
                function.entry_block().unwrap(),
            );
            assert!(
                matches!(
                    result,
                    BlockResult::Exit(ExitReason::Unsupported { addr: 0x1000, .. })
                ),
                "{result:?}"
            );
            assert_eq!(memory.writes, 0);
            assert_eq!(
                state.read_arch_reg(ArchReg::Hexagon(HexagonReg::R(24))),
                0x99
            );
            assert_eq!(state.insn_count, 0);
            let mut bytes = [0; 32];
            memory.memory.read(0x2000, &mut bytes).unwrap();
            assert_eq!(bytes, [0xa5; 32]);
            assert!(memory.reads.is_empty());
        }
    }
}

#[test]
fn read_only_packets_do_not_require_a_batch_write_backend() {
    let (_, _, before) = machine(0x9181c018, 0x2000, 0x1000, Endianness::Little);
    let function = function(&[0x9181c018], OptLevel::O2);
    let mut state = context(&before);
    let mut memory = NoPacketMemory {
        memory: FlatMemory::new(0x4000),
        writes: 0,
        reads: Vec::new(),
    };
    memory
        .memory
        .write(0x2000, &0x88776655_u32.to_le_bytes())
        .unwrap();
    let result = SmirInterpreter::new().execute_block(
        &mut state,
        &mut memory,
        function.entry_block().unwrap(),
    );
    assert!(matches!(result, BlockResult::Exit(ExitReason::Halt)));
    assert_eq!(
        state.read_arch_reg(ArchReg::Hexagon(HexagonReg::R(24))),
        0x88776655
    );
    assert_eq!(memory.writes, 0);
    assert_eq!(state.insn_count, 1);
}

#[test]
fn flat_batch_failure_preserves_bytes_and_an_existing_reservation() {
    let mut memory = FlatMemory::new(16);
    memory.write(0, &[0xa5; 16]).unwrap();
    memory.load_exclusive(0, MemWidth::B4).unwrap();
    let result = memory.write_packet(&[
        PacketWrite {
            addr: 0,
            data: vec![1; 4],
        },
        PacketWrite {
            addr: 16,
            data: vec![2; 4],
        },
    ]);
    assert!(matches!(result, Err(PacketCommitError::Memory(_))));
    let mut bytes = [0; 16];
    memory.read(0, &mut bytes).unwrap();
    assert_eq!(bytes, [0xa5; 16]);
    assert!(memory.store_exclusive(0, 0x11223344, MemWidth::B4).unwrap());
}

#[test]
fn flat_batch_keeps_program_order_for_overlapping_writes() {
    let mut memory = FlatMemory::new(8);
    memory
        .write_packet(&[
            PacketWrite {
                addr: 0,
                data: vec![1, 2, 3, 4],
            },
            PacketWrite {
                addr: 2,
                data: vec![5, 6, 7, 8],
            },
        ])
        .unwrap();
    let mut bytes = [0; 8];
    memory.read(0, &mut bytes).unwrap();
    assert_eq!(bytes, [1, 2, 5, 6, 7, 8, 0, 0]);
}

fn block(operations: Vec<OpKind>) -> SmirBlock {
    SmirBlock {
        id: BlockId(0),
        guest_pc: 0x1000,
        phis: vec![],
        ops: operations
            .into_iter()
            .enumerate()
            .map(|(index, kind)| SmirOp::new(OpId(index as u16), 0x1000, kind))
            .collect(),
        terminator: Terminator::Trap {
            kind: TrapKind::Halt,
        },
        extent: None,
        exec_count: 0,
    }
}

#[test]
fn malformed_packet_boundaries_reject_before_any_operation() {
    use rax::isa::hexagon::HexagonTraceInstruction as Trace;
    use rax::smir::ir::ops::HexagonSupervisorOp;
    let bytes = |dst, width| OpKind::HexagonLoadBytes {
        dst,
        addr: Address::Absolute(0),
        width,
    };
    let tmp = VReg::Virtual(VirtualId(0));
    for operations in [
        vec![bytes(tmp, MemWidth::B2)],
        vec![OpKind::HexagonSupervisor(HexagonSupervisorOp::Read {
            index: 18,
            dst: tmp,
        })],
        vec![
            OpKind::HexagonPacketBegin,
            OpKind::HexagonSupervisor(HexagonSupervisorOp::Write {
                index: 128,
                src: tmp,
            }),
            OpKind::HexagonPacketCommit,
        ],
        vec![
            OpKind::HexagonPacketBegin,
            OpKind::HexagonSupervisor(HexagonSupervisorOp::ReadThread {
                index: 10,
                thread: 6,
                dst: tmp,
            }),
            OpKind::HexagonPacketCommit,
        ],
        vec![
            OpKind::HexagonPacketBegin,
            OpKind::HexagonSupervisor(HexagonSupervisorOp::WriteThread {
                index: 6,
                thread: 1,
                src: tmp,
            }),
            OpKind::HexagonPacketCommit,
        ],
        vec![OpKind::HexagonZeroLine {
            addr: Address::Absolute(0),
        }],
        vec![
            OpKind::HexagonPacketBegin,
            bytes(tmp, MemWidth::B8),
            OpKind::HexagonPacketCommit,
        ],
        vec![
            OpKind::HexagonPacketBegin,
            bytes(VReg::imm(0), MemWidth::B4),
            OpKind::HexagonPacketCommit,
        ],
        vec![OpKind::HexagonCheckFrame {
            sp: VReg::imm(0),
            limit: VReg::imm(1),
        }],
        vec![OpKind::HexagonWritePacketCount {
            high: false,
            src: VReg::imm(7),
        }],
        vec![OpKind::HexagonLegacyPacketCommit],
        vec![OpKind::HexagonCyclePacketCommit],
        vec![
            OpKind::HexagonPacketBegin,
            OpKind::HexagonWritePacketCount {
                high: true,
                src: VReg::imm(2),
            },
            OpKind::HexagonLegacyPacketCommit,
        ],
        vec![
            OpKind::HexagonPacketBegin,
            OpKind::HexagonWritePacketCount {
                high: false,
                src: VReg::imm(2),
            },
            OpKind::HexagonWritePacketCount {
                high: false,
                src: VReg::imm(2),
            },
            OpKind::HexagonPacketCommit,
        ],
        vec![OpKind::HexagonTrace(Trace::Etm(2))],
        vec![
            OpKind::HexagonPacketBegin,
            OpKind::HexagonTrace(Trace::Diag0(31, 2)),
            OpKind::HexagonPacketCommit,
        ],
        vec![
            OpKind::HexagonPacketBegin,
            OpKind::HexagonTrace(Trace::Diag(2)),
            OpKind::HexagonTrace(Trace::Etm(2)),
            OpKind::HexagonPacketCommit,
        ],
        vec![OpKind::HexagonPacketBegin],
        vec![OpKind::HexagonPacketCommit],
        vec![OpKind::HexagonBreak],
        vec![
            OpKind::HexagonPacketBegin,
            OpKind::Nop,
            OpKind::HexagonBreak,
            OpKind::HexagonPacketCommit,
        ],
        vec![
            OpKind::HexagonPacketBegin,
            OpKind::HexagonBreak,
            OpKind::Nop,
            OpKind::HexagonPacketCommit,
        ],
        vec![OpKind::HexagonCheckGprWrites {
            mask: 1,
            cond: None,
            sense: true,
        }],
        vec![
            OpKind::HexagonPacketBegin,
            OpKind::HexagonCheckGprWrites {
                mask: 0,
                cond: None,
                sense: true,
            },
            OpKind::HexagonPacketCommit,
        ],
        vec![
            OpKind::HexagonPacketBegin,
            OpKind::HexagonPacketBegin,
            OpKind::HexagonPacketCommit,
        ],
    ] {
        let mut state = SmirContext::new_hexagon();
        let mut memory = FlatMemory::new(16);
        let result =
            SmirInterpreter::new().execute_block(&mut state, &mut memory, &block(operations));
        assert!(matches!(
            result,
            BlockResult::Exit(ExitReason::Unsupported { .. })
        ));
        assert_eq!(state.pc, 0);
        assert_eq!(state.insn_count, 0);
    }
}

#[test]
fn packet_boundaries_are_observable_optimization_and_native_admission_barriers() {
    let src = VReg::Arch(ArchReg::Hexagon(HexagonReg::R(8)));
    use rax::smir::ir::ops::HexagonSupervisorOp;
    let read = OpKind::HexagonSupervisor(HexagonSupervisorOp::Read {
        index: 18,
        dst: src,
    });
    let store = OpKind::HexagonSupervisor(HexagonSupervisorOp::Write { index: 6, src });
    assert_eq!(read.dests(), vec![src]);
    assert!(read.source_vregs().is_empty());
    assert_eq!(store.source_vregs(), vec![src]);
    assert!(store.dests().is_empty());
    let peer_read = OpKind::HexagonSupervisor(HexagonSupervisorOp::ReadThread {
        index: 2,
        thread: 5,
        dst: src,
    });
    let peer_write = OpKind::HexagonSupervisor(HexagonSupervisorOp::WriteThread {
        index: 10,
        thread: 0,
        src,
    });
    assert_eq!(peer_read.dests(), vec![src]);
    assert!(peer_read.source_vregs().is_empty());
    assert_eq!(peer_write.source_vregs(), vec![src]);
    assert!(peer_write.dests().is_empty());
    for op in [read, store, peer_read, peer_write] {
        assert!(op.has_side_effects());
        assert!(!op.reads_memory() && !op.writes_memory());
        assert!(!op.is_jit_safe());
        assert!(!SmirOp::new(OpId(0), 0x1000, op).is_jit_safe());
    }
    let write = OpKind::HexagonWritePacketCount { high: true, src };
    assert!(write.has_side_effects());
    assert_eq!(write.source_vregs(), vec![src]);
    assert!(!write.is_jit_safe());
    assert!(!SmirOp::new(OpId(0), 0x1000, write).is_jit_safe());
    use rax::config::HexagonIsa;
    let encoded = |isa| OpKind::HexagonEncodedCommit {
        isa,
        words: [0x7f00_c000, 0, 0, 0],
    };
    for boundary in [
        encoded(HexagonIsa::V4),
        encoded(HexagonIsa::V55),
        encoded(HexagonIsa::V69),
        OpKind::HexagonPacketBegin,
        OpKind::HexagonPacketCommit,
        OpKind::HexagonLegacyPacketCommit,
        OpKind::HexagonCyclePacketCommit,
    ] {
        assert!(boundary.has_side_effects());
        let count_registers = [
            HexagonReg::PktCountLo,
            HexagonReg::PktCountHi,
            HexagonReg::UpCycleLo,
            HexagonReg::UpCycleHi,
            HexagonReg::UTimerLo,
            HexagonReg::UTimerHi,
        ]
        .map(|reg| VReg::Arch(ArchReg::Hexagon(reg)));
        assert_eq!(
            boundary.dests(),
            if matches!(
                boundary,
                OpKind::HexagonPacketCommit
                    | OpKind::HexagonEncodedCommit {
                        isa: HexagonIsa::V69,
                        ..
                    }
            ) {
                count_registers.to_vec()
            } else if matches!(
                boundary,
                OpKind::HexagonCyclePacketCommit
                    | OpKind::HexagonEncodedCommit {
                        isa: HexagonIsa::V55,
                        ..
                    }
            ) {
                count_registers[2..4].to_vec()
            } else {
                vec![]
            }
        );
        assert_eq!(
            boundary.writes_memory(),
            matches!(
                boundary,
                OpKind::HexagonEncodedCommit { .. }
                    | OpKind::HexagonPacketCommit
                    | OpKind::HexagonCyclePacketCommit
                    | OpKind::HexagonLegacyPacketCommit
            )
        );
        assert!(!boundary.is_jit_safe());
        let sources = boundary.source_vregs();
        for register in [
            HexagonReg::R(24),
            HexagonReg::P(0),
            HexagonReg::Usr,
            HexagonReg::Gp,
            HexagonReg::Ugp,
            HexagonReg::C5,
            HexagonReg::PktCountLo,
            HexagonReg::PktCountHi,
            HexagonReg::UpCycleLo,
            HexagonReg::UpCycleHi,
            HexagonReg::UTimerLo,
            HexagonReg::UTimerHi,
            HexagonReg::V(31),
            HexagonReg::Q(3),
        ] {
            assert!(sources.contains(&VReg::Arch(ArchReg::Hexagon(register))));
        }
    }
}

#[test]
fn a_packet_budget_resumes_at_a_cached_packet_boundary() {
    let (_, _, before) = machine(0x7800c038, 0x2000, 0x1000, Endianness::Little);
    let function = function(&[0x7800c038, 0x7800c058], OptLevel::O2);
    let mut state = context(&before);
    let mut memory = FlatMemory::new(0x4000);
    let mut interpreter = SmirInterpreter::new();
    interpreter.add_block(0x1000, function.entry_block().unwrap().clone());
    interpreter.set_max_insns(1);
    assert!(matches!(
        interpreter.run(&mut state, &mut memory),
        ExitReason::InsnLimit
    ));
    assert_eq!(state.read_arch_reg(ArchReg::Hexagon(HexagonReg::R(24))), 1);
    assert_eq!(state.pc, 0x1004);
    assert_eq!(state.insn_count, 1);
    assert!(matches!(
        interpreter.run(&mut state, &mut memory),
        ExitReason::Halt
    ));
    assert_eq!(state.read_arch_reg(ArchReg::Hexagon(HexagonReg::R(24))), 2);
    assert_eq!(state.pc, 0x1008);
    assert_eq!(state.insn_count, 2);
}

#[test]
fn debugger_single_step_stops_after_one_complete_packet() {
    let (_, _, before) = machine(0x7800c038, 0x2000, 0x1000, Endianness::Little);
    let function = function(&[0x7800c038, 0x7800c058], OptLevel::O2);
    let mut state = context(&before);
    state.debug.single_step = true;
    let mut memory = FlatMemory::new(0x4000);
    let mut interpreter = SmirInterpreter::new();
    interpreter.add_block(0x1000, function.entry_block().unwrap().clone());
    assert!(matches!(
        interpreter.run(&mut state, &mut memory),
        ExitReason::SingleStep
    ));
    assert_eq!(state.read_arch_reg(ArchReg::Hexagon(HexagonReg::R(24))), 1);
    assert_eq!(state.pc, 0x1004);
    assert_eq!(state.insn_count, 1);
}

#[test]
fn hardware_loop_transfers_only_after_the_packet_body() {
    use rax::smir::{ControlFlow, HexagonLifter, LiftContext, SmirLifter};
    let mut lifter = HexagonLifter::default_isa();
    let mut lift = LiftContext::new(SourceArch::Hexagon);
    let head = lifter
        .lift_insn(0x1000, &0x7f008000_u32.to_le_bytes(), &mut lift)
        .unwrap();
    assert!(!head.control_flow.ends_block());
    assert!(!head.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::HexagonPacketCommit | OpKind::HexagonEncodedCommit { .. }
    )));
    let tail = lifter
        .lift_insn(0x1004, &0x7f00c000_u32.to_le_bytes(), &mut lift)
        .unwrap();
    assert!(matches!(
        tail.control_flow,
        ControlFlow::IndirectBranch { .. }
    ));
    assert_eq!(tail.branch_targets, [0x1008]);
    assert!(matches!(
        tail.ops.last().unwrap().kind,
        OpKind::HexagonEncodedCommit {
            words: [0x7f00_8000, 0x7f00_c000, 0, 0],
            ..
        }
    ));
    let next = lifter
        .lift_insn(0x1008, &0x7f00c000_u32.to_le_bytes(), &mut lift)
        .unwrap();
    assert!(!next.control_flow.ends_block());
    assert!(matches!(
        next.ops.last().unwrap().kind,
        OpKind::HexagonEncodedCommit {
            words: [0x7f00_c000, 0, 0, 0],
            ..
        }
    ));
}

#[test]
fn enabled_destination_guards_are_precise_and_never_admitted_to_native_code() {
    let predicate = VReg::Arch(ArchReg::Hexagon(HexagonReg::P(0)));
    let check = OpKind::HexagonCheckGprWrites {
        mask: 1 << 31,
        cond: Some(predicate),
        sense: true,
    };
    assert!(check.has_side_effects());
    assert!(check.dests().is_empty());
    assert!(!check.reads_memory() && !check.writes_memory());
    assert_eq!(check.source_vregs(), [predicate]);
    assert!(!check.is_jit_safe());
    let function = block(vec![
        OpKind::HexagonPacketBegin,
        OpKind::HexagonCheckGprWrites {
            mask: 3 << 30,
            cond: None,
            sense: true,
        },
        check,
        OpKind::HexagonPacketCommit,
    ]);
    assert!(!function.ops[2].is_jit_safe());
    for pred in [0, 1, 0xfe, 0xff] {
        let mut state = SmirContext::new_hexagon();
        state.write_arch_reg(ArchReg::Hexagon(HexagonReg::P(0)), pred);
        let result =
            SmirInterpreter::new().execute_block(&mut state, &mut FlatMemory::new(16), &function);
        if pred & 1 == 0 {
            assert!(matches!(result, BlockResult::Exit(ExitReason::Halt)));
            assert_eq!(state.insn_count, 1);
            assert_eq!(state.pc, 0x1004);
        } else {
            assert!(matches!(
                result,
                BlockResult::Exit(ExitReason::Interrupt { vector: 0x1d })
            ));
            assert_eq!(state.insn_count, 0);
            assert_eq!(state.pc, 0x1000);
        }
    }
}

#[test]
fn memory_without_shared_reservations_cannot_execute_an_isolated_ll() {
    let (_, _, mut before) = machine(0x9201_c004, 0x2000, 0x1000, Endianness::Little);
    before.r[4] = 123;
    for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
        let function = function(&[0x7800_4038, 0x9201_c004], level);
        let mut state = context(&before);
        let mut memory = NoPacketMemory {
            memory: FlatMemory::new(0x4000),
            writes: 0,
            reads: Vec::new(),
        };
        let result = SmirInterpreter::new().execute_block(
            &mut state,
            &mut memory,
            function.entry_block().unwrap(),
        );
        assert!(matches!(
            result,
            BlockResult::Exit(ExitReason::Unsupported { addr: 0x1000, .. })
        ));
        assert_eq!(state.insn_count, 0);
        assert!(state.exclusive_monitor.addr.is_none());
        assert_eq!(state.read_arch_reg(ArchReg::Hexagon(HexagonReg::R(24))), 0);
        assert_eq!(state.read_arch_reg(ArchReg::Hexagon(HexagonReg::R(4))), 123);
    }
}

#[test]
fn vector_packet_reads_a_forwarded_load_once_or_zero_times_on_cancellation() {
    // { v2.w = vadd(v0.w,v1.w); if (p0) v0.cur = vmem(r1++#1) }.
    for (load, enabled) in [
        (0x2901_c140u32, true),
        (0x2981_c180, true),
        (0x2981_c180, false),
    ] {
        let words = [0x1c41_4002, load];
        let (_, _, mut before) = machine(
            words[0],
            if enabled { 0x207f } else { 0x5000 },
            0x1000,
            Endianness::Little,
        );
        before.p[0] = if enabled { 1 } else { 0xfe };
        before.v[0].fill(5);
        before.v[1].fill(9);
        for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
            let f = function(&words, level);
            let mut state = context(&before);
            let mut memory = NoPacketMemory {
                memory: FlatMemory::with_base(0x2000, 128),
                reads: Vec::new(),
                writes: 0,
            };
            memory.memory.load(0, &[0x33; 128]);
            let result = SmirInterpreter::new().execute_block(
                &mut state,
                &mut memory,
                f.entry_block().unwrap(),
            );
            assert!(
                matches!(result, BlockResult::Exit(ExitReason::Halt)),
                "{result:?}"
            );
            assert_eq!(
                memory.reads,
                if enabled { vec![(0x2000, 128)] } else { vec![] }
            );
            assert_eq!(memory.writes, 0);
            let r1 = state.read_arch_reg(ArchReg::Hexagon(HexagonReg::R(1)));
            assert_eq!(r1, if enabled { 0x20ff } else { 0x5000 });
            let v2 = state.read_arch_reg(ArchReg::Hexagon(HexagonReg::V(2)));
            assert_eq!(
                v2,
                if enabled {
                    0x3333_333c_3333_333c
                } else {
                    0x0000_000e_0000_000e
                }
            );
        }
    }
}

#[test]
fn vector_memory_guards_and_faults_are_observable_to_optimization_and_jit() {
    for (word, load) in [(0x2981_c180, true), (0x2981_c102, false)] {
        for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
            let f = function(&[word], level);
            let operations: Vec<_> = f
                .entry_block()
                .unwrap()
                .ops
                .iter()
                .filter(|op| matches!(op.kind, OpKind::HvxMemory(..)))
                .collect();
            assert_eq!(operations.len(), 1);
            let op = operations[0];
            assert_eq!(op.kind.reads_memory(), load);
            assert_eq!(op.kind.writes_memory(), !load);
            assert!(op.kind.has_side_effects());
            assert!(!op.is_jit_safe() && !op.kind.is_jit_safe());
            let sources = op.kind.source_vregs();
            for reg in [
                HexagonReg::R(1),
                if load {
                    HexagonReg::P(0)
                } else {
                    HexagonReg::Q(0)
                },
                if load {
                    HexagonReg::V(0)
                } else {
                    HexagonReg::V(2)
                },
            ] {
                assert!(
                    sources.contains(&VReg::Arch(ArchReg::Hexagon(reg))),
                    "{sources:?}"
                );
            }
            assert_eq!(op.kind.dests().len(), usize::from(load));
        }
    }
}

#[test]
fn masked_off_vector_store_neither_reads_nor_publishes_any_byte() {
    let (_, _, before) = machine(0x2981_c102, 0x2000, 0x1000, Endianness::Little);
    for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
        let f = function(&[0x2981_c102], level);
        let mut state = context(&before);
        let mut memory = NoPacketMemory {
            memory: FlatMemory::with_base(0x2000, 128),
            reads: Vec::new(),
            writes: 0,
        };
        let result =
            SmirInterpreter::new().execute_block(&mut state, &mut memory, f.entry_block().unwrap());
        assert!(
            matches!(result, BlockResult::Exit(ExitReason::Halt)),
            "{result:?}"
        );
        assert!(memory.reads.is_empty());
        assert_eq!(memory.writes, 0);
        assert_eq!(
            state.read_arch_reg(ArchReg::Hexagon(HexagonReg::R(1))),
            0x2080
        );
    }
}

#[test]
fn indexed_gather_reads_only_enabled_bytes_once_and_scatter_add_requires_exclusion() {
    // All word offsets except the first one are outside M0=3. Q0 enables
    // disjoint bytes 0 and 2, so the load must never see bytes 1 and 3.
    for (words, want_reads, load, store) in [
        (
            &[0x2f04_4401u32, 0x2826_c022][..],
            vec![(0x2000, 1), (0x2002, 1)],
            true,
            false,
        ),
        (&[0x2f24_c182], vec![], true, true),
        (&[0x2f84_c102], vec![], false, true),
    ] {
        let (_, _, mut before) = machine(words[0], 0, 0x1000, Endianness::Little);
        before.r[4] = 0x2000;
        before.r[6] = 0x2100;
        before.c[6] = 3;
        before.q[0] = [5, 0, 0, 0];
        before.v[1].fill(4);
        before.v[1][0] = 0;
        for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
            let f = function(words, level);
            let block = f.entry_block().unwrap();
            let indexed: Vec<_> = block
                .ops
                .iter()
                .filter(|op| matches!(op.kind, OpKind::HvxIndexed(_)))
                .collect();
            assert_eq!(indexed.len(), 1);
            let op = indexed[0];
            assert_eq!(op.kind.reads_memory(), load);
            assert_eq!(op.kind.writes_memory(), store);
            assert_eq!(op.kind.dests().len(), if store { 0 } else { 2 });
            assert!(op.kind.has_side_effects());
            assert!(!op.kind.is_jit_safe() && !op.is_jit_safe());
            let mut state = context(&before);
            let mut memory = NoPacketMemory {
                memory: FlatMemory::with_base(0x2000, 512),
                reads: Vec::new(),
                writes: 0,
            };
            let result = SmirInterpreter::new().execute_block(&mut state, &mut memory, block);
            assert!(
                matches!(
                    result,
                    BlockResult::Exit(ExitReason::Unsupported { addr: 0x1000, .. })
                ),
                "{result:?}"
            );
            assert_eq!(memory.reads, want_reads, "{words:x?} {level:?}");
            assert_eq!(memory.writes, 0);
            assert_eq!((state.insn_count, state.pc), (0, 0x1000));
        }
    }
}

#[test]
fn unpack_load_uses_one_contiguous_read_even_when_the_offset_wraps() {
    // V69 PRM p.254. Each byte of tmpV becomes one halfword.
    for (words, size, lo, hi) in [
        (&[0x9026_c008][..], 2, 0x007f_ff80, 0xdead_beef),
        (&[0x9066_c008][..], 2, 0x007f_0080, 0xdead_beef),
        (&[0x90e6_c008][..], 4, 0x007f_ff80, 0x0001_ffff),
        (&[0x90a6_c008][..], 4, 0x007f_0080, 0x0001_00ff),
        // r9:8 = memubh(r12 << #0 + ##0x7ffffffe)
        (&[0x07ff_7fff, 0x9cac_df48][..], 4, 0x007f_0080, 0x0001_00ff),
    ] {
        let (_, _, mut before) = machine(words[0], 0x2000, 0x1000, Endianness::Little);
        before.r[6] = 0x2000;
        before.r[9] = 0xdead_beef;
        before.r[12] = 0x8000_2002;
        for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
            let code = function(words, level);
            let mut state = context(&before);
            let mut memory = NoPacketMemory {
                memory: FlatMemory::new(0x4000),
                writes: 0,
                reads: Vec::new(),
            };
            memory.memory.load(0x2000, &[0x80, 0x7f, 0xff, 1]);
            let result = SmirInterpreter::new().execute_block(
                &mut state,
                &mut memory,
                code.entry_block().unwrap(),
            );
            assert!(
                matches!(result, BlockResult::Exit(ExitReason::Halt)),
                "{result:?}"
            );
            assert_eq!(memory.reads, [(0x2000, size)], "{words:08x?} {level:?}");
            assert_eq!(memory.writes, 0);
            assert_eq!(state.insn_count, 1);
            assert_eq!(state.read_arch_reg(ArchReg::Hexagon(HexagonReg::R(8))), lo);
            assert_eq!(state.read_arch_reg(ArchReg::Hexagon(HexagonReg::R(9))), hi);
        }
    }
}
