//! Operations on guest registers of the state block without a register snapshot.

use super::*;
use crate::lower::*;

/// Guest registers that live in host registers, among them the two that the
/// code prefers as scratch registers, and guest registers of the state block.
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
const REGISTERS: [u8; 8] = [0, 1, 3, 13, 4, 5, 16, 31];

fn gpr(index: u8) -> VReg {
    VReg::Arch(ArchReg::X86(X86Reg::gpr(index)))
}

fn single(kind: OpKind) -> SmirFunction {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
    builder.push_op(0x1000, kind);
    builder.set_terminator(Terminator::Return { values: vec![] });
    builder.finish()
}

/// Code of the operation without the frame of the region.
fn body(kind: OpKind) -> Vec<u8> {
    // push rbp; mov rbp, rsp; lea rsp, [rsp+disp32]
    const PROLOGUE: usize = 1 + 3 + 8;
    // lea rsp, [rsp+disp32]; pop rbp; ret
    const EPILOGUE: usize = 8 + 1 + 1;
    let code = lower_single_op(kind);
    code[PROLOGUE..code.len() - EPILOGUE].to_vec()
}

#[test]
fn an_operation_loads_and_stores_only_what_it_uses() {
    let rsp = gpr(4);
    let rax = gpr(0);
    let state = X86_STATE_PTR_AT_RBP as u8;

    // `mov rbx, rsp` loads the state pointer to its own destination.
    assert_eq!(
        body(OpKind::Mov {
            dst: gpr(3),
            src: SrcOperand::Reg(rsp),
            width: OpWidth::W64,
        }),
        [0x48, 0x8B, 0x5D, state, 0x48, 0x8B, 0x5B, 0x20]
    );
    // `add rsp, 8` is one instruction on the word of the state.
    let add = |flags| OpKind::Add {
        dst: rsp,
        src1: rsp,
        src2: SrcOperand::Imm(8),
        width: OpWidth::W64,
        flags,
    };
    assert_eq!(
        body(add(FlagUpdate::All)),
        [
            0x50, // push rax
            0x48, 0x8B, 0x45, state, // mov rax, [rbp+state]
            0x48, 0x83, 0x40, 0x20, 0x08, // add qword [rax+20h], 8
            0x58, // pop rax
        ]
    );
    // Without flags it is an LEA, and there is no PUSHFQ.
    assert_eq!(
        body(add(FlagUpdate::None)),
        [
            0x50, 0x51, // push rax; push rcx
            0x48, 0x8B, 0x45, state, // mov rax, [rbp+state]
            0x48, 0x8B, 0x48, 0x20, // mov rcx, [rax+20h]
            0x48, 0x8D, 0x49, 0x08, // lea rcx, [rcx+8]
            0x48, 0x89, 0x48, 0x20, // mov [rax+20h], rcx
            0x59, 0x58, // pop rcx; pop rax
        ]
    );
    // `cmp rax, rsp` keeps RAX, so another register holds the state pointer.
    assert_eq!(
        body(OpKind::Cmp {
            src1: rax,
            src2: SrcOperand::Reg(rsp),
            width: OpWidth::W64,
        }),
        [
            0x51, // push rcx
            0x48, 0x8B, 0x4D, state, // mov rcx, [rbp+state]
            0x48, 0x3B, 0x41, 0x20, // cmp rax, [rcx+20h]
            0x59, // pop rcx
        ]
    );
    // `lea rdx, [rsp+rax*4+10h]`
    assert_eq!(
        body(OpKind::X86Lea {
            dst: gpr(2),
            addr: Address::BaseIndexScale {
                base: Some(rsp),
                index: rax,
                scale: 4,
                disp: 0x10,
                disp_size: DispSize::Auto,
            },
            width: OpWidth::W64,
        }),
        [
            0x48, 0x8B, 0x55, state, // mov rdx, [rbp+state]
            0x48, 0x8B, 0x52, 0x20, // mov rdx, [rdx+20h]
            0x48, 0x8D, 0x54, 0x82, 0x10, // lea rdx, [rdx+rax*4+10h]
        ]
    );
}

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
mod native {
    use super::*;
    use crate::admission::{ExecMem, GuestRegs};

    const CF: u64 = 1 << 0;
    const PF: u64 = 1 << 2;
    const AF: u64 = 1 << 4;
    const ZF: u64 = 1 << 6;
    const SF: u64 = 1 << 7;
    const OF: u64 = 1 << 11;
    const STATUS: u64 = CF | PF | AF | ZF | SF | OF;

    /// Result of one operation by the instruction reference.
    struct Expected {
        name: String,
        gpr: [u64; 32],
        flags: u64,
        /// Status flags with a defined value.
        defined: u64,
    }

    /// Operations with one mapping, because each of them is small.
    #[derive(Default)]
    struct Cases {
        code: Vec<u8>,
        cases: Vec<(usize, u64, Expected)>,
    }

    impl Cases {
        fn add(&mut self, kind: OpKind, flags: u64, expected: Expected) {
            let mut lowerer = X86_64Lowerer::new();
            let lowered = lowerer
                .lower_function(&single(kind))
                .unwrap_or_else(|error| panic!("{}: {error:?}", expected.name));
            assert!(lowered.relocations.is_empty(), "{}", expected.name);
            let entry = self.code.len() + lowered.entry_offset;
            self.code.extend(lowerer.finalize().expect("finalize"));
            self.cases.push((entry, flags, expected));
        }

        fn run(self) -> usize {
            let exec = ExecMem::new(&self.code).expect("executable memory");
            for (entry, flags, expected) in &self.cases {
                let mut state = GuestRegs::default();
                state.gpr = registers();
                state.rflags = 2 | flags;
                exec.run(*entry, &mut state);
                assert_eq!(state.gpr, expected.gpr, "{}", expected.name);
                assert_eq!(
                    state.rflags & expected.defined,
                    expected.flags & expected.defined,
                    "{}: flags",
                    expected.name
                );
            }
            self.cases.len()
        }
    }

    /// Values with a carry out of bit 31, out of bit 63 and out of neither.
    fn registers() -> [u64; 32] {
        std::array::from_fn(|index| match index {
            0 => 0x0000_0000_FFFF_FFF8,
            1 => 0x8000_0000_8000_0000,
            4 => 0x7FFF_FFFF_7FFF_FFF0,
            5 => 0xFFFF_FFFF_8000_0010,
            16 => 0x0000_0001_0000_0000,
            index => 0x1357_0000_9000_2468u64
                .wrapping_add((index as u64).wrapping_mul(0x0011_2233_4455_6677)),
        })
    }

    fn mask(width: OpWidth) -> u64 {
        match width {
            OpWidth::W32 => u64::from(u32::MAX),
            _ => u64::MAX,
        }
    }

    #[test]
    fn moves_match_the_reference_for_every_pair_of_registers() {
        let mut cases = Cases::default();
        let immediates = [0, -5, 0x7FFF_FFFF, 0x8765_4321, 0x1234_5678_9ABC_DEF0];
        for width in [OpWidth::W32, OpWidth::W64] {
            for destination in REGISTERS {
                let sources = REGISTERS
                    .map(|index| (SrcOperand::Reg(gpr(index)), registers()[usize::from(index)]))
                    .into_iter()
                    .chain(immediates.map(|value| (SrcOperand::Imm(value), value as u64)));
                for (src, value) in sources {
                    let mut gpr_file = registers();
                    gpr_file[usize::from(destination)] = value & mask(width);
                    cases.add(
                        OpKind::Mov {
                            dst: gpr(destination),
                            src: src.clone(),
                            width,
                        },
                        STATUS,
                        Expected {
                            name: format!("mov r{destination}, {src:?} {width:?}"),
                            gpr: gpr_file,
                            flags: STATUS,
                            defined: STATUS,
                        },
                    );
                }
            }
        }
        assert_eq!(cases.run(), 2 * 8 * (8 + 5));
    }

    /// Sum with the status flags of the instruction reference.
    fn sum(first: u64, second: u64, carry: u64, width: OpWidth) -> (u64, u64) {
        let (mask, sign) = (mask(width), mask(width) ^ (mask(width) >> 1));
        let (first, second) = (first & mask, second & mask);
        let wide = u128::from(first) + u128::from(second) + u128::from(carry);
        let result = wide as u64 & mask;
        let mut flags = common_flags(result, sign);
        if wide > u128::from(mask) {
            flags |= CF;
        }
        if (first ^ second ^ result) & 0x10 != 0 {
            flags |= AF;
        }
        if (first ^ result) & (second ^ result) & sign != 0 {
            flags |= OF;
        }
        (result, flags)
    }

    fn difference(first: u64, second: u64, borrow: u64, width: OpWidth) -> (u64, u64) {
        let (mask, sign) = (mask(width), mask(width) ^ (mask(width) >> 1));
        let (first, second) = (first & mask, second & mask);
        let result = first.wrapping_sub(second).wrapping_sub(borrow) & mask;
        let mut flags = common_flags(result, sign);
        if u128::from(first) < u128::from(second) + u128::from(borrow) {
            flags |= CF;
        }
        if (first ^ second ^ result) & 0x10 != 0 {
            flags |= AF;
        }
        if (first ^ second) & (first ^ result) & sign != 0 {
            flags |= OF;
        }
        (result, flags)
    }

    fn common_flags(result: u64, sign: u64) -> u64 {
        let mut flags = 0;
        if result == 0 {
            flags |= ZF;
        }
        if result & sign != 0 {
            flags |= SF;
        }
        if (result as u8).count_ones() % 2 == 0 {
            flags |= PF;
        }
        flags
    }

    /// Name, operation and reference of a two-operand instruction. The
    /// reference returns the result, the flags and the defined flags.
    type Operation = (
        &'static str,
        fn(VReg, VReg, SrcOperand, OpWidth, FlagUpdate) -> OpKind,
        fn(u64, u64, u64, OpWidth) -> (u64, u64, u64),
    );

    fn logic(result: u64, width: OpWidth) -> (u64, u64, u64) {
        let result = result & mask(width);
        let sign = mask(width) ^ (mask(width) >> 1);
        (result, common_flags(result, sign), STATUS & !AF)
    }

    const OPERATIONS: [Operation; 7] = [
        (
            "add",
            |dst, src1, src2, width, flags| OpKind::Add {
                dst,
                src1,
                src2,
                width,
                flags,
            },
            |first, second, _, width| {
                let (result, flags) = sum(first, second, 0, width);
                (result, flags, STATUS)
            },
        ),
        (
            "sub",
            |dst, src1, src2, width, flags| OpKind::Sub {
                dst,
                src1,
                src2,
                width,
                flags,
            },
            |first, second, _, width| {
                let (result, flags) = difference(first, second, 0, width);
                (result, flags, STATUS)
            },
        ),
        (
            "adc",
            |dst, src1, src2, width, flags| OpKind::Adc {
                dst,
                src1,
                src2,
                width,
                flags,
            },
            |first, second, carry, width| {
                let (result, flags) = sum(first, second, carry, width);
                (result, flags, STATUS)
            },
        ),
        (
            "sbb",
            |dst, src1, src2, width, flags| OpKind::Sbb {
                dst,
                src1,
                src2,
                width,
                flags,
            },
            |first, second, carry, width| {
                let (result, flags) = difference(first, second, carry, width);
                (result, flags, STATUS)
            },
        ),
        (
            "and",
            |dst, src1, src2, width, flags| OpKind::And {
                dst,
                src1,
                src2,
                width,
                flags,
            },
            |first, second, _, width| logic(first & second, width),
        ),
        (
            "or",
            |dst, src1, src2, width, flags| OpKind::Or {
                dst,
                src1,
                src2,
                width,
                flags,
            },
            |first, second, _, width| logic(first | second, width),
        ),
        (
            "xor",
            |dst, src1, src2, width, flags| OpKind::Xor {
                dst,
                src1,
                src2,
                width,
                flags,
            },
            |first, second, _, width| logic(first ^ second, width),
        ),
    ];

    fn second_operands() -> impl Iterator<Item = (SrcOperand, u64)> {
        REGISTERS
            .map(|index| (SrcOperand::Reg(gpr(index)), registers()[usize::from(index)]))
            .into_iter()
            .chain([8, -0x1234_5678].map(|value| (SrcOperand::Imm(value), value as u64)))
    }

    #[test]
    fn arithmetic_matches_the_reference_for_every_combination_of_operands() {
        let mut cases = Cases::default();
        for (name, operation, reference) in OPERATIONS {
            // APX has no form of ADC and SBB that keeps the flags.
            let updates: &[FlagUpdate] = match name {
                "adc" | "sbb" => &[FlagUpdate::All],
                _ => &[FlagUpdate::All, FlagUpdate::None],
            };
            for width in [OpWidth::W32, OpWidth::W64] {
                for destination in REGISTERS {
                    for first in REGISTERS {
                        for (second, value) in second_operands() {
                            for &update in updates {
                                // The carry comes in set, and in the flags that
                                // an operation must not change.
                                let before = CF | OF | ZF;
                                let (result, flags, defined) =
                                    reference(registers()[usize::from(first)], value, 1, width);
                                let mut gpr_file = registers();
                                gpr_file[usize::from(destination)] = result;
                                let expected = Expected {
                                    name: format!(
                                        "{name} r{destination}, r{first}, {second:?} {width:?} \
                                         {update:?}"
                                    ),
                                    gpr: gpr_file,
                                    flags: if update.updates_any() { flags } else { before },
                                    defined: if update.updates_any() {
                                        defined
                                    } else {
                                        STATUS
                                    },
                                };
                                let kind = operation(
                                    gpr(destination),
                                    gpr(first),
                                    second.clone(),
                                    width,
                                    update,
                                );
                                cases.add(kind, before, expected);
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(cases.run(), (5 * 2 + 2) * 2 * 8 * 8 * 10);
    }

    #[test]
    fn comparisons_match_the_reference_and_write_no_register() {
        let mut cases = Cases::default();
        for width in [OpWidth::W32, OpWidth::W64] {
            for first in REGISTERS {
                for (second, value) in second_operands() {
                    let left = registers()[usize::from(first)];
                    let (_, flags) = difference(left, value, 0, width);
                    cases.add(
                        OpKind::Cmp {
                            src1: gpr(first),
                            src2: second.clone(),
                            width,
                        },
                        CF,
                        Expected {
                            name: format!("cmp r{first}, {second:?} {width:?}"),
                            gpr: registers(),
                            flags,
                            defined: STATUS,
                        },
                    );
                    let (_, flags, defined) = logic(left & value, width);
                    cases.add(
                        OpKind::Test {
                            src1: gpr(first),
                            src2: second.clone(),
                            width,
                        },
                        CF,
                        Expected {
                            name: format!("test r{first}, {second:?} {width:?}"),
                            gpr: registers(),
                            flags,
                            defined,
                        },
                    );
                }
            }
        }
        assert_eq!(cases.run(), 2 * 8 * 10 * 2);
    }

    #[test]
    fn addresses_match_the_reference_for_every_combination_of_operands() {
        let mut cases = Cases::default();
        let bases = REGISTERS.map(Some).into_iter().chain([None]);
        for (width, base) in [OpWidth::W32, OpWidth::W64]
            .into_iter()
            .flat_map(|width| bases.clone().map(move |base| (width, base)))
        {
            let indexes = REGISTERS.map(Some).into_iter().chain([None]);
            for index in indexes.filter(|index| base.is_some() || index.is_some()) {
                for destination in REGISTERS {
                    for (scale, displacement) in [(1, 0), (4, 0x10), (8, -0x1234_5678)] {
                        let value = |operand: Option<u8>| {
                            operand.map_or(0, |index| registers()[usize::from(index)])
                        };
                        let address = match (base, index) {
                            (Some(base), None) => Address::BaseOffset {
                                base: gpr(base),
                                offset: displacement,
                                disp_size: DispSize::Auto,
                            },
                            (base, Some(index)) => Address::BaseIndexScale {
                                base: base.map(gpr),
                                index: gpr(index),
                                scale,
                                disp: displacement as i32,
                                disp_size: DispSize::Auto,
                            },
                            (None, None) => unreachable!("filtered"),
                        };
                        let result = value(base)
                            .wrapping_add(value(index).wrapping_mul(u64::from(scale)))
                            .wrapping_add(displacement as u64);
                        let mut gpr_file = registers();
                        gpr_file[usize::from(destination)] = result & mask(width);
                        cases.add(
                            OpKind::X86Lea {
                                dst: gpr(destination),
                                addr: address,
                                width,
                            },
                            STATUS,
                            Expected {
                                name: format!(
                                    "lea r{destination}, [{base:?}+{index:?}*{scale}\
                                     +{displacement:#x}] {width:?}"
                                ),
                                gpr: gpr_file,
                                flags: STATUS,
                                defined: STATUS,
                            },
                        );
                    }
                }
            }
        }
        assert_eq!(cases.run(), 2 * (9 * 9 - 1) * 8 * 3);
    }
}
