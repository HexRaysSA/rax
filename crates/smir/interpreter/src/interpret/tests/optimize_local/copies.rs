//! Copy propagation into operands other than plain source registers.

use rax_smir::ir::flags::FlagUpdate;
use rax_smir::ir::memory::{FlatMemory, SmirMemory};
use rax_smir::ir::ops::OpKind;
use rax_smir::ir::types::{
    Address, ArchReg, ArmReg, DispSize, ExtendOp, MemWidth, OpWidth, ShiftOp, SignExtend,
    SrcOperand, VReg,
};
use rax_smir::optimize::{RegionContract, run_passes};

use super::{BOUNDARIES, Guest, WORD_WIDTHS, function};
use crate::context::ExitReason;
use crate::interpret::{BlockResult, SmirInterpreter};

/// Address of the data that the accesses use.
const DATA: u64 = 0x40;

/// `kind` behind a copy of register 1 to register 3, with every read of
/// register 3 expected to become a read of register 1.
fn check(guest: Guest, kind: impl Fn(VReg) -> OpKind) {
    let r = |index| guest.register(index);
    let copy = OpKind::Mov {
        dst: r(3),
        src: SrcOperand::Reg(r(1)),
        width: OpWidth::W64,
    };
    let original = function(&[copy.clone(), kind(r(3))]);
    let mut optimized = original.clone();
    run_passes(
        &mut optimized,
        &["copy-propagation"],
        &RegionContract::default(),
    )
    .expect("the pass is registered");
    let result = format!("{:?}", optimized.blocks[0].ops[1].kind);
    assert_eq!(result, format!("{:?}", kind(r(1))), "{guest:?}");
    for &first in &BOUNDARIES {
        for second in BOUNDARIES.into_iter().chain([DATA, DATA + 8]) {
            let run = |block| {
                let mut context = guest.context();
                context.write_vreg(r(0), first);
                context.write_vreg(r(1), second);
                context.write_vreg(r(2), DATA);
                let mut memory = FlatMemory::new(0x100);
                let data: Vec<u8> = (0..=0xff).collect();
                memory.load(0, &data);
                let exit = SmirInterpreter::new().execute_block(&mut context, &mut memory, &block);
                assert!(
                    matches!(
                        exit,
                        BlockResult::Exit(
                            ExitReason::Halt
                                | ExitReason::MemoryFault { .. }
                                | ExitReason::EbpfTrap(_)
                        )
                    ),
                    "{exit:?}"
                );
                let mut contents = vec![0; 0x100];
                memory
                    .read(0, &mut contents)
                    .expect("the memory is readable");
                context.flags.materialize_all();
                let registers: Vec<u64> = (0..8).map(|index| context.read_vreg(r(index))).collect();
                let flags = context.flags.materialized.to_rflags();
                (registers, flags, contents, format!("{exit:?}"))
            };
            assert_eq!(
                run(optimized.blocks[0].clone()),
                run(original.blocks[0].clone()),
                "{guest:?} {first:#x} {second:#x}\n{result}"
            );
        }
    }
}

#[test]
fn a_copy_reaches_shifted_and_extended_operands() {
    let guest = Guest::Arm;
    let (dst, src1) = (guest.register(4), guest.register(0));
    for width in WORD_WIDTHS {
        for amount in [0, 1, 4] {
            check(guest, |reg| OpKind::Add {
                dst,
                src1,
                src2: SrcOperand::Shifted {
                    reg,
                    shift: ShiftOp::Lsl,
                    amount,
                },
                width,
                flags: FlagUpdate::All,
            });
            check(guest, |reg| OpKind::Cmp {
                src1,
                src2: SrcOperand::Extended {
                    reg,
                    extend: ExtendOp::Sxtw,
                    shift: amount,
                },
                width,
            });
        }
    }
}

#[test]
fn a_copy_reaches_products_and_fields() {
    let guest = Guest::Arm;
    let (dst, other) = (guest.register(4), guest.register(0));
    for width in WORD_WIDTHS {
        check(guest, |copy| OpKind::MulAdd {
            dst,
            acc: copy,
            src1: other,
            src2: copy,
            width,
        });
        check(guest, |copy| OpKind::MulSub {
            dst,
            acc: other,
            src1: copy,
            src2: other,
            width,
        });
        check(guest, |copy| OpKind::Bfx {
            dst,
            src: copy,
            lsb: 5,
            width_bits: 9,
            sign_extend: true,
            op_width: width,
        });
        check(guest, |copy| OpKind::Bfi {
            dst,
            dst_in: dst,
            src: copy,
            lsb: 5,
            width_bits: 9,
            op_width: width,
        });
    }
}

#[test]
fn a_copy_reaches_addresses_and_stored_values() {
    for guest in [Guest::Arm, Guest::RiscV, Guest::Ebpf] {
        let (dst, base) = (guest.register(4), guest.register(2));
        let width = MemWidth::B8;
        let offset = |base| Address::BaseOffset {
            base,
            offset: 8,
            disp_size: DispSize::Auto,
        };
        check(guest, |copy| OpKind::Load {
            dst,
            addr: Address::Direct(copy),
            width,
            sign: SignExtend::Zero,
        });
        check(guest, |copy| OpKind::Load {
            dst,
            addr: Address::BaseIndexScale {
                base: Some(base),
                index: copy,
                scale: 2,
                disp: -8,
                disp_size: DispSize::Auto,
            },
            width,
            sign: SignExtend::Sign,
        });
        check(guest, |copy| OpKind::Store {
            src: copy,
            addr: offset(base),
            width,
        });
        check(guest, |copy| OpKind::Store {
            src: base,
            addr: offset(copy),
            width,
        });
    }
    let guest = Guest::Arm;
    check(guest, |copy| OpKind::StorePair {
        src1: copy,
        src2: guest.register(0),
        addr: Address::Direct(guest.register(2)),
        width: MemWidth::B8,
    });
}

/// Operations that keep the copy.
#[test]
fn fixed_registers_stay() {
    let keeps = |copy_from: VReg, copy_to: VReg, build: &dyn Fn(VReg) -> OpKind| {
        let copy = OpKind::Mov {
            dst: copy_to,
            src: SrcOperand::Reg(copy_from),
            width: OpWidth::W64,
        };
        let mut optimized = function(&[copy, build(copy_to)]);
        let changes = run_passes(
            &mut optimized,
            &["copy-propagation"],
            &RegionContract::default(),
        );
        assert_eq!(changes, Some(0), "{optimized:?}");
    };
    let load = |guest: Guest| {
        move |base: VReg| OpKind::Load {
            dst: guest.register(4),
            addr: Address::Direct(base),
            width: MemWidth::B8,
            sign: SignExtend::Zero,
        }
    };
    let x86 = Guest::X86;
    keeps(x86.register(1), x86.register(3), &load(x86));
    let sp = VReg::Arch(ArchReg::Arm(ArmReg::Sp));
    keeps(sp, Guest::Arm.register(3), &load(Guest::Arm));
    keeps(VReg::virt(0), Guest::Arm.register(3), &load(Guest::Arm));
}
