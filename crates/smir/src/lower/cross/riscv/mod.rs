//! RISC-V guest lowering for the state-backed native ABI.

pub mod aarch64;
mod engine;
#[cfg(all(
    test,
    feature = "jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod flag_tests;
pub mod lowerer;
pub mod region;
#[cfg(all(
    test,
    feature = "jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod slice_tests;
pub mod x86_64;

#[cfg(test)]
mod tests {
    use super::aarch64::RiscVAarch64Lowerer;
    use super::x86_64::RiscVX86_64Lowerer;
    use crate::ir::flags::FlagUpdate;
    use crate::ir::ops::OpKind;
    use crate::ir::types::{
        Address, ArchReg, AtomicOp, FunctionId, MemWidth, MemoryOrder, OpWidth, RiscVReg,
        SourceArch, SrcOperand, VReg,
    };
    use crate::ir::{FunctionBuilder, SmirFunction, Terminator, TrapKind};
    use crate::lift::riscv::RiscVLifter;
    use crate::lift::{LiftContext, SmirLifter};
    use crate::lower::SmirLowerer;

    fn lower_breakpoint(mut lowerer: impl SmirLowerer) -> Vec<u8> {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
        builder.set_terminator(Terminator::Trap {
            kind: TrapKind::Breakpoint,
        });

        lowerer.lower_function(&builder.finish()).unwrap();
        lowerer.finalize().unwrap()
    }

    fn contains(code: &[u8], bytes: &[u8]) -> bool {
        code.windows(bytes.len()).any(|window| window == bytes)
    }

    /// `amoadd.w.aqrl x12, x11, (x10)`.
    fn atomic_add() -> SmirFunction {
        let x = |n| VReg::Arch(ArchReg::RiscV(RiscVReg::X(n)));
        let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
        builder.push_op(
            0x1000,
            OpKind::AtomicRmw {
                dst: x(12),
                addr: Address::Direct(x(10)),
                src: x(11),
                op: AtomicOp::Add,
                width: MemWidth::B4,
                order: MemoryOrder::AcqRel,
            },
        );
        builder.set_terminator(Terminator::Trap {
            kind: TrapKind::Breakpoint,
        });
        builder.finish()
    }

    #[test]
    fn atomic_operations_use_host_atomics_only_through_the_write_tlb() {
        for (fast_tlb, inline, expected) in [
            (true, true, true),
            (true, false, false),
            (false, true, false),
        ] {
            let mut lowerer = RiscVX86_64Lowerer::new();
            lowerer.set_fast_tlb(fast_tlb);
            lowerer.set_inline_atomics(inline);
            lowerer.lower_function(&atomic_add()).unwrap();
            let code = lowerer.finalize().unwrap();
            // LOCK, a REX prefix and the two opcode bytes of XADD.
            let locked = code
                .windows(4)
                .any(|bytes| matches!(bytes, [0xf0, 0x40..=0x4f, 0x0f, 0xc1]));
            assert_eq!(locked, expected, "TLB {fast_tlb}, inline {inline}");

            #[cfg(target_arch = "aarch64")]
            {
                use rax_core::extensions::aarch64::{Extensions, host, without};

                // LDADDAL Ws, Wt, [Xn] and LDXR Wt, [Xn].
                let atomic = |code: &[u8], mask: u32, value: u32| {
                    let words = code.as_chunks().0.iter();
                    words
                        .map(|word| u32::from_le_bytes(*word))
                        .any(|word| word & mask == value)
                };
                let compile = || {
                    let mut lowerer = RiscVAarch64Lowerer::new();
                    lowerer.set_fast_tlb(fast_tlb);
                    lowerer.set_inline_atomics(inline);
                    lowerer.lower_function(&atomic_add()).unwrap();
                    lowerer.finalize().unwrap()
                };
                if host().contains(Extensions::LSE) {
                    let locked = atomic(&compile(), 0xffe0_fc00, 0xb8e0_0000);
                    assert_eq!(locked, expected, "TLB {fast_tlb}, inline {inline}");
                }
                let code = without(Extensions::LSE, compile);
                let locked = atomic(&code, 0xffff_fc00, 0x885f_7c00);
                assert_eq!(locked, expected, "TLB {fast_tlb}, inline {inline}");
            }
        }
    }

    /// Add the operations of consecutive instructions.
    fn push_instructions(builder: &mut FunctionBuilder, instructions: &[u32]) {
        let mut context = LiftContext::new(SourceArch::RiscV64);
        for (pc, instruction) in (0x1000..).step_by(4).zip(instructions) {
            let lifted = RiscVLifter::rv64gc()
                .lift_insn(pc, &instruction.to_le_bytes(), &mut context)
                .unwrap();
            for op in lifted.ops {
                builder.push_op(pc, op.kind);
            }
        }
    }

    /// The code of a loop does not know whether its registers contain
    /// single-precision values when it starts, so it sets their upper halves at
    /// the end of each iteration. They stay in their registers meanwhile.
    #[test]
    fn values_get_their_upper_halves_in_place() {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
        // fadd.s fa0, fa0, fa1; fadd.s fa2, fa2, fa1
        push_instructions(&mut builder, &[0x00B5_7553, 0x00B6_7653]);
        let head = builder.current_block();
        let end = builder.create_block(0x100C);
        builder.set_terminator(Terminator::CondBranch {
            cond: VReg::Arch(ArchReg::RiscV(RiscVReg::X(5))),
            true_target: head,
            false_target: end,
        });
        builder.switch_to_block(end);
        builder.set_terminator(Terminator::Trap {
            kind: TrapKind::Breakpoint,
        });
        let function = builder.finish();

        let mut lowerer = RiscVAarch64Lowerer::new();
        lowerer.set_unknown_floats(true);
        lowerer.lower_function(&function).unwrap();
        let code = lowerer.finalize().unwrap();
        let words = code.as_chunks().0.iter().copied().map(u32::from_le_bytes);
        // INS Vd.S[1], Wn
        let insertions = words.filter(|word| word & 0xFFFF_FC00 == 0x4E0C_1C00);
        assert_eq!(insertions.count(), 2);

        // VPINSRD xmm, xmm, r32, 1 needs AVX.
        #[cfg(target_arch = "x86_64")]
        if rax_core::extensions::x86_64::host()
            .contains(rax_core::extensions::x86_64::Extensions::AVX2)
        {
            let mut lowerer = RiscVX86_64Lowerer::new();
            lowerer.set_unknown_floats(true);
            lowerer.lower_function(&function).unwrap();
            let code = lowerer.finalize().unwrap();
            let insertions = code
                .windows(6)
                .filter(|bytes| matches!(bytes, [0xC4, _, _, 0x22, _, 1]));
            assert_eq!(insertions.count(), 2);
        }
    }

    /// The barriers in the code of both hosts for consecutive instructions:
    /// words for AArch64 and the number of locked instructions for x86-64.
    fn barriers(instructions: &[u32]) -> (Vec<u32>, usize) {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
        push_instructions(&mut builder, instructions);
        builder.set_terminator(Terminator::Trap {
            kind: TrapKind::Breakpoint,
        });
        let function = builder.finish();

        let mut lowerer = RiscVAarch64Lowerer::new();
        lowerer.lower_function(&function).unwrap();
        let code = lowerer.finalize().unwrap();
        let words = code.as_chunks().0.iter().copied().map(u32::from_le_bytes);
        // Any DMB.
        let words = words.filter(|word| word & 0xffff_f0ff == 0xd503_30bf);

        let mut lowerer = RiscVX86_64Lowerer::new();
        lowerer.lower_function(&function).unwrap();
        let code = lowerer.finalize().unwrap();
        // LOCK OR DWORD PTR [RSP], 0
        let locked = [0xf0, 0x83, 0x0c, 0x24, 0x00];
        let locked = code.windows(locked.len()).filter(|bytes| *bytes == locked);
        (words.collect(), locked.count())
    }

    #[test]
    fn fences_use_the_weakest_barrier_with_their_ordering() {
        const FULL: u32 = 0xd503_3bbf;
        const LOADS: u32 = 0xd503_39bf;
        const STORES: u32 = 0xd503_3abf;
        let cases: [(u32, &[u32], usize); 14] = [
            (0x0ff0_000f, &[FULL], 1),   // fence iorw, iorw
            (0x0330_000f, &[FULL], 1),   // fence rw, rw
            (0x0120_000f, &[FULL], 1),   // fence w, r
            (0x0180_000f, &[FULL], 1),   // fence w, i
            (0x8310_000f, &[FULL], 0),   // fence rw, w with a reserved fm
            (0x0310_000f, &[FULL], 0),   // fence rw, w
            (0x8330_000f, &[FULL], 0),   // fence.tso
            (0x0230_000f, &[LOADS], 0),  // fence r, rw
            (0x0220_000f, &[LOADS], 0),  // fence r, r
            (0x0210_000f, &[LOADS], 0),  // fence r, w
            (0x0110_000f, &[STORES], 0), // fence w, w
            (0x0140_000f, &[STORES], 0), // fence w, o
            (0x0100_000f, &[], 0),       // pause
            (0x0030_000f, &[], 0),       // a hint without predecessors
        ];
        for (instruction, arm, x86) in cases {
            let expected = (arm.to_vec(), x86);
            assert_eq!(barriers(&[instruction]), expected, "{instruction:#010x}");
        }
        // Neighbors keep their own barriers.
        let pair = barriers(&[0x0230_000f, 0x0330_000f]);
        assert_eq!(pair, (vec![LOADS, FULL], 1));
    }

    #[test]
    fn inversions_become_part_of_the_logical_operation() {
        let x = |n| VReg::Arch(ArchReg::RiscV(RiscVReg::X(n)));
        let width = OpWidth::W64;
        let flags = FlagUpdate::None;
        type Pair = fn([VReg; 4], OpWidth, FlagUpdate) -> [OpKind; 2];
        // ORN, BIC and EON with the shifted-register operand unshifted.
        let cases: [(u32, Pair); 3] = [
            (0xaa20_0000, |[dst, a, b, between], width, flags| {
                [
                    OpKind::Not {
                        dst: between,
                        src: b,
                        width,
                    },
                    OpKind::Or {
                        dst,
                        src1: a,
                        src2: SrcOperand::Reg(between),
                        width,
                        flags,
                    },
                ]
            }),
            (0x8a20_0000, |[dst, a, b, between], width, flags| {
                [
                    OpKind::Not {
                        dst: between,
                        src: b,
                        width,
                    },
                    OpKind::And {
                        dst,
                        src1: between,
                        src2: SrcOperand::Reg(a),
                        width,
                        flags,
                    },
                ]
            }),
            (0xca20_0000, |[dst, a, b, between], width, flags| {
                [
                    OpKind::Xor {
                        dst: between,
                        src1: a,
                        src2: SrcOperand::Reg(b),
                        width,
                        flags,
                    },
                    OpKind::Not {
                        dst,
                        src: between,
                        width,
                    },
                ]
            }),
        ];
        for (opcode, pair) in cases {
            let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
            let between = builder.alloc_vreg();
            for kind in pair([x(12), x(10), x(11), between], width, flags) {
                builder.push_op(0x1000, kind);
            }
            builder.set_terminator(Terminator::Trap {
                kind: TrapKind::Breakpoint,
            });
            let mut lowerer = RiscVAarch64Lowerer::new();
            lowerer.lower_function(&builder.finish()).unwrap();
            let code = lowerer.finalize().unwrap();
            let words = code.as_chunks().0.iter().copied().map(u32::from_le_bytes);
            // MVN is ORN with the zero register as first operand.
            let logical = words
                .filter(|word| word & 0xffe0_fc00 == opcode || word & 0xffe0_ffe0 == 0xaa20_03e0);
            assert_eq!(logical.count(), 1, "{opcode:#x}");
        }
    }

    /// A block that keeps `count` values live at the same time.
    fn many_live_values(count: i64) -> SmirFunction {
        let x = |n| VReg::Arch(ArchReg::RiscV(RiscVReg::X(n)));
        let add = |dst, src1, src2| OpKind::Add {
            dst,
            src1,
            src2,
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        };
        let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
        let values: Vec<_> = (0..count).map(|_| builder.alloc_vreg()).collect();
        for (index, &value) in values.iter().enumerate() {
            builder.push_op(0x1000, add(value, x(10), SrcOperand::Imm(index as i64)));
        }
        for &value in &values {
            builder.push_op(0x1000, add(x(11), x(11), SrcOperand::Reg(value)));
        }
        builder.set_terminator(Terminator::Trap {
            kind: TrapKind::Breakpoint,
        });
        builder.finish()
    }

    #[test]
    fn a_large_frame_touches_every_page() {
        fn probes(mut lowerer: impl SmirLowerer, function: &SmirFunction, probe: &[u8]) -> usize {
            lowerer.lower_function(function).unwrap();
            let code = lowerer.finalize().unwrap();
            code.windows(probe.len())
                .filter(|window| *window == probe)
                .count()
        }

        for (count, pages) in [(8, 0), (700, 1), (1200, 2)] {
            let function = many_live_values(count);
            // STR XZR, [SP] and MOV [RSP], RDI.
            let arm = probes(
                RiscVAarch64Lowerer::new(),
                &function,
                &[0xff, 0x03, 0x00, 0xf9],
            );
            let x86 = probes(
                RiscVX86_64Lowerer::new(),
                &function,
                &[0x48, 0x89, 0x3c, 0x24],
            );
            assert_eq!((arm, x86), (pages, pages), "{count} values");
        }
    }

    #[test]
    fn both_hosts_store_pc_and_exit_reason_at_the_guest_abi_offsets() {
        // llvm-mc -show-encoding for the two stores at a native exit.
        let x86 = lower_breakpoint(RiscVX86_64Lowerer::new());
        let x86_stores: [&[u8]; 2] = [
            &[0x49, 0x89, 0x87, 0x00, 0x02, 0x00, 0x00], // movq %rax, 512(%r15)
            &[0x49, 0x89, 0x97, 0x10, 0x02, 0x00, 0x00], // movq %rdx, 528(%r15)
        ];
        for store in x86_stores {
            assert!(contains(&x86, store), "{store:02x?} in {x86:02x?}");
        }

        let arm = lower_breakpoint(RiscVAarch64Lowerer::new());
        let arm_stores: [&[u8]; 2] = [
            &[0x60, 0x02, 0x01, 0xf9], // str x0, [x19, #512]
            &[0x61, 0x0a, 0x01, 0xf9], // str x1, [x19, #528]
        ];
        for store in arm_stores {
            assert!(contains(&arm, store), "{store:02x?} in {arm:02x?}");
        }
    }
}
