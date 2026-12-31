//! Operation selection and the interface of the generated code. Execution is
//! tested where the runtime lives, in `rax-isa-ebpf`.

use rax_model_ebpf::decode::{EbpfDialect, SbpfVersion};

use super::plan::{
    Access, Address, Binary, Callee, Compare, Edge, End, Operation, Place, Plan, Relation, Shift,
    Value, Width, plan_program,
};
use super::*;
use crate::ir::memory::MemoryError;
use crate::ir::ops::OpKind;
use crate::ir::types::{ArchReg, EbpfReg, Endian, OpWidth, SourceArch, VReg};
use crate::lift::ebpf::EbpfLifter;
use crate::lift::{LiftContext, MemoryReader};

struct Program(Vec<u8>);

impl MemoryReader for Program {
    fn read(&self, addr: u64, size: usize) -> Result<Vec<u8>, MemoryError> {
        let start = addr as usize;
        self.0
            .get(start..start + size)
            .map(<[u8]>::to_vec)
            .ok_or(MemoryError::OutOfBounds { addr })
    }
}

/// One instruction slot: opcode, destination, source, offset, immediate.
type Slot = (u8, u8, u8, i16, i32);

const EXIT: Slot = (0x95, 0, 0, 0, 0);

fn lift(config: &EbpfConfig, slots: &[Slot]) -> Vec<SmirFunction> {
    let mut bytes = Vec::new();
    for &(opcode, dst, src, offset, imm) in slots {
        bytes.push(opcode);
        match config.endian {
            Endian::Little => {
                bytes.push(src << 4 | dst);
                bytes.extend(offset.to_le_bytes());
                bytes.extend(imm.to_le_bytes());
            }
            Endian::Big => {
                bytes.push(dst << 4 | src);
                bytes.extend(offset.to_be_bytes());
                bytes.extend(imm.to_be_bytes());
            }
        }
    }
    let mut lifter = EbpfLifter::new(config.dialect, config.endian);
    let mut context = LiftContext::new(SourceArch::Ebpf);
    lifter
        .lift_program(0, &Program(bytes), &mut context)
        .unwrap()
}

fn config(dialect: EbpfDialect, endian: Endian) -> EbpfConfig {
    EbpfConfig {
        dialect,
        endian,
        ..EbpfConfig::default()
    }
}

fn plan(dialect: EbpfDialect, endian: Endian, slots: &[Slot]) -> Plan {
    let config = config(dialect, endian);
    plan_program(&lift(&config, slots), &config).unwrap()
}

/// Operations of the entry block.
fn operations(dialect: EbpfDialect, endian: Endian, slots: &[Slot]) -> Vec<Operation> {
    plan(dialect, endian, slots).functions[0].blocks[0]
        .operations
        .clone()
}

/// `RAX_JIT_DUMP` lists these places.
#[test]
fn a_block_knows_where_its_instructions_start() {
    let slots = [
        // r2 = r1 + 8 in one operation, and two loads behind one check
        (0xbf, 2, 1, 0, 0),
        (0x07, 2, 0, 0, 8),
        (0x79, 3, 2, 0, 0),
        (0x79, 4, 2, 8, 0),
        EXIT,
    ];
    let mut plan = plan(EbpfDialect::Rfc9669, Endian::Little, &slots);
    let starts = |plan: &Plan| plan.functions[0].blocks[0].starts.clone();
    assert_eq!(starts(&plan), [(0, 0), (1, 8), (1, 16), (2, 24), (3, 32)]);
    plan.share_checks(None, 2);
    assert_eq!(starts(&plan), [(0, 0), (1, 8), (1, 16), (3, 24), (4, 32)]);
}

#[test]
fn comparisons_join_the_branch() {
    let slots = [
        (0x07, 1, 0, 0, -1),
        (0x25, 1, 0, 1, 7),
        (0xb7, 0, 0, 0, 3),
        EXIT,
    ];
    let plan = plan(EbpfDialect::Rfc9669, Endian::Little, &slots);
    let block = &plan.functions[0].blocks[0];
    assert_eq!(block.instructions, 2);
    assert_eq!(
        block.operations,
        [Operation::Binary {
            op: Binary::Add,
            dst: Place::Register(1),
            a: Value::Register(1),
            b: Value::Constant(u64::MAX),
            width: Width::W64,
        }]
    );
    let End::Branch {
        compare,
        taken,
        otherwise,
        ..
    } = block.end
    else {
        panic!("{:?}", block.end);
    };
    assert_eq!(
        compare,
        Compare {
            left: Value::Register(1),
            right: Value::Constant(7),
            width: Width::W64,
            mask: false,
            relation: Relation::Above,
        }
    );
    assert_eq!((taken, otherwise), (Edge::Block(2), Edge::Block(1)));
}

#[test]
fn big_endian_loads_swap_in_the_access() {
    let slots = [(0x69, 2, 1, 6, 0), EXIT];
    let load = operations(EbpfDialect::Rfc9669, Endian::Big, &slots);
    assert_eq!(
        load,
        [Operation::Load {
            dst: Place::Register(2),
            address: Address::new(Value::Register(1), 6),
            access: Access {
                bytes: 2,
                swap: true,
                signed: false,
            },
            site: 1,
        }]
    );
}

#[test]
fn a_byte_swap_knows_what_a_load_has_cleared() {
    const LOAD: [u8; 4] = [0x71, 0x69, 0x61, 0x79];
    let is_extended = |load: Slot, swapped: u8, bits: i32| {
        let slots = [load, (0xdc, swapped, 0, 0, bits), EXIT];
        let operations = operations(EbpfDialect::Rfc9669, Endian::Little, &slots);
        let Some(Operation::ByteSwap { is_extended, .. }) = operations.last() else {
            panic!("{operations:?}");
        };
        *is_extended
    };
    for (index, opcode) in LOAD.into_iter().enumerate() {
        for bits in [16, 32, 64] {
            let load = (opcode, 3, 1, 0, 0);
            assert_eq!(is_extended(load, 3, bits), 8 << index <= bits);
            assert!(!is_extended(load, 4, bits));
        }
    }
    // A signed load of two bytes.
    assert!(!is_extended((0x89, 3, 1, 0, 0), 3, 32));
}

#[test]
fn guarded_divisions_become_one_operation() {
    for (offset, signed) in [(0, false), (1, true)] {
        for (opcode, remainder, width) in [
            (0x3f, false, Width::W64),
            (0x9f, true, Width::W64),
            (0x3c, false, Width::W32),
            (0x9c, true, Width::W32),
        ] {
            let slots = [(opcode, 1, 2, offset, 0), EXIT];
            assert_eq!(
                operations(EbpfDialect::Rfc9669, Endian::Little, &slots),
                [Operation::Divide {
                    signed,
                    remainder,
                    dst: Place::Register(1),
                    a: Value::Register(1),
                    b: Value::Register(2),
                    width,
                    trap: None,
                }]
            );
        }
    }
}

#[test]
fn unsigned_divisions_by_powers_of_two_need_no_division() {
    let v0 = EbpfDialect::Solana(SbpfVersion::V0);
    for dialect in [EbpfDialect::Rfc9669, v0] {
        let slots = [(0x37, 1, 0, 0, 64), (0x97, 2, 0, 0, 64), EXIT];
        assert_eq!(
            operations(dialect, Endian::Little, &slots),
            [
                Operation::Shift {
                    op: Shift::RightLogical,
                    dst: Place::Register(1),
                    a: Value::Register(1),
                    amount: Value::Constant(6),
                    width: Width::W64,
                },
                Operation::Binary {
                    op: Binary::And,
                    dst: Place::Register(2),
                    a: Value::Register(2),
                    b: Value::Constant(63),
                    width: Width::W64,
                },
            ]
        );
    }
}

#[test]
fn trapping_divisions_name_their_site() {
    let v2 = EbpfDialect::Solana(SbpfVersion::V2);
    let slots = [(0xb7, 0, 0, 0, 1), (0xce, 1, 2, 0, 0), EXIT];
    let plan = plan(v2, Endian::Little, &slots);
    let block = &plan.functions[0].blocks[0];
    let Some(Operation::Divide {
        signed: true,
        trap: Some(site),
        ..
    }) = block.operations.last()
    else {
        panic!("{:?}", block.operations);
    };
    let site = plan.sites[*site as usize];
    assert_eq!((site.pc, site.next_pc, site.charged), (8, 16, 2));
    assert_eq!(site.action, EbpfSiteAction::Divide);
}

#[test]
fn calls_name_their_function_and_continuation() {
    let slots = [(0x85, 0, 1, 0, 1), EXIT, EXIT];
    let plan = plan(EbpfDialect::Rfc9669, Endian::Little, &slots);
    assert_eq!(plan.functions.len(), 2);
    assert_eq!(plan.functions[1].pc, 16);
    let End::Call { callee, next, site } = plan.functions[0].blocks[0].end else {
        panic!("{:?}", plan.functions[0]);
    };
    assert_eq!((callee, next), (Callee::Function(1), 1));
    let EbpfSiteAction::Call(call) = plan.sites[site as usize].action else {
        panic!("{:?}", plan.sites);
    };
    assert_eq!(call.target, EbpfCallTargetSource::Direct(16));
}

/// A store, a load, a helper call, a loop, a remainder and an atomic.
const MIXED: [Slot; 9] = [
    (0x7b, 10, 6, -8, 0),
    (0x79, 2, 1, 16, 0),
    (0x85, 0, 0, 0, 5),
    (0x0f, 0, 2, 0, 0),
    (0x17, 6, 0, 0, 1),
    (0x55, 6, 0, -6, 0),
    (0x9f, 0, 2, 0, 0),
    (0xdb, 1, 2, 24, 0x01),
    EXIT,
];

type Lower = fn(&[SmirFunction], &EbpfLowerOptions<'_>) -> Result<EbpfNativeCode, LowerError>;

const HOSTS: [(&str, Lower); 2] = [("aarch64", lower_for_aarch64), ("x86_64", lower_for_x86_64)];

#[test]
fn both_hosts_lower_every_memory_model() {
    let config = config(EbpfDialect::Rfc9669, Endian::Little);
    let functions = lift(&config, &MIXED);
    let window = EbpfFrameWindow {
        bytes: 512,
        host_step: -512,
    };
    for memory in [
        EbpfMemoryModel::Opaque,
        EbpfMemoryModel::Flat { from_zero: true },
        EbpfMemoryModel::Flat { from_zero: false },
        EbpfMemoryModel::Segmented { stack_gap: None },
        EbpfMemoryModel::Segmented {
            stack_gap: Some(12),
        },
    ] {
        for window in [None, Some(window)] {
            for (host, lower) in HOSTS {
                let options = EbpfLowerOptions {
                    config: &config,
                    memory,
                    window,
                    first_site: 100,
                    large_system_extensions: false,
                };
                let native = lower(&functions, &options).unwrap();
                let case = format!("{host} {memory:?} {window:?}");
                let pcs: Vec<u64> = native.blocks.iter().map(|&(pc, _)| pc).collect();
                assert_eq!(pcs, [0, 24, 48], "{case}");
                let end = native.code.len() as u32;
                assert!(native.blocks.iter().all(|&(_, at)| at < end), "{case}");
                assert_eq!(native.functions.len(), 1, "{case}");
                assert_eq!(native.functions[0].0, 0, "{case}");
                assert_eq!(native.instruction_ranges, [(0, 72)], "{case}");
                assert!(native.sites.iter().all(|site| site.pc < 72), "{case}");
            }
        }
    }
}

#[test]
fn foreign_operations_are_rejected() {
    let config = config(EbpfDialect::Rfc9669, Endian::Little);
    let mut functions = lift(&config, &[(0xb7, 0, 0, 0, 1), EXIT]);
    let block = &mut functions[0].blocks[0];
    let mut foreign = block.ops[0].clone();
    let register = VReg::Arch(ArchReg::Ebpf(EbpfReg::R(0)));
    foreign.kind = OpKind::Popcnt {
        dst: register,
        src: register,
        width: OpWidth::W64,
    };
    block.ops.insert(1, foreign);
    let options = EbpfLowerOptions {
        config: &config,
        memory: EbpfMemoryModel::Opaque,
        window: None,
        first_site: 0,
        large_system_extensions: true,
    };
    for (host, lower) in HOSTS {
        let result = lower(&functions, &options);
        assert!(
            matches!(result, Err(LowerError::UnsupportedOp { .. })),
            "{host}"
        );
    }
}
