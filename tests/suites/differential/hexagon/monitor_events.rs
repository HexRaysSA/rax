//! Observe event entry in genuine exception handlers on the sim DSP.
//! RAX is checked at the same architectural boundary, before handler code.
use super::*;
use std::fmt::Write as _;

#[path = "monitor_guest.rs"]
mod guest;

const EVB: u32 = 0x1000;
const FIELDS: usize = 11;

fn firmware_for(instruction: &str, ssr: u32, pte: Option<u32>, duplicate: bool) -> String {
    let mut source = format!(
        ".text\n.global _start\n_start:\n jump body\n .org 0x20\n rte\n .org {START}\nbody:
        r0=#0\n ssr=r0\n isync
        r0=##{EVB}\n evb=r0
        r0=##0x12345678\n badva0=r0
        r0=##0x23456780\n badva1=r0
        r4=##0xf7000010\n r5=##0xc0000000\n r6=#0\n tlbw(r5:4,r6)\n"
    );
    if let Some(pte) = pte {
        writeln!(
            source,
            "r4=##{pte:#x}\n r5=##0xc0040000\n r6=#31\n tlbw(r5:4,r6)"
        )
        .unwrap();
        if duplicate {
            source.push_str(" r6=#32\n tlbw(r5:4,r6)\n");
        }
    }
    writeln!(
        source,
        "r8=##0x40000000\n r7=##0x34567890
        r9=#1\n syscfg=r9\n isync\n r9=##{ssr:#x}\n ssr=r9\n {instruction}
        jump missing\n .org {EVB}"
    )
    .unwrap();
    for i in 0..48 {
        writeln!(source, " jump entry{i}").unwrap();
    }
    for i in 0..48 {
        writeln!(source, "entry{i}:\n r3=#{i}\n jump capture").unwrap();
    }
    source.push_str(
        "missing:\n r3=#-1\ncapture:\n r4=ssr\n r5=elr\n r6=badva0\n r10=badva1\n r11=badva
        .word 0x6ee5c00e\n .word 0x6ee6c00f\n r16=imask\n .word 0x6e94c011
        r13=#0\n syscfg=r13\n evb=r13\n ssr=r13\n isync\n",
    );
    // Write the raw values in little-endian order via SYS_WRITEC.
    for register in [3, 4, 5, 6, 10, 11, 7, 14, 15, 16, 17] {
        writeln!(source, " r1=##{DATA}\n memw(r1)=r{register}").unwrap();
        for _ in 0..4 {
            source.push_str(" r0=#3\n trap0(#0)\n r1=add(r1,#1)\n");
        }
    }
    source.push_str(" r0=#24\n r1=#0\n trap0(#0)\n jump .\n");
    source
}

// Preserve the real indirect terminator for an execute-fault probe.
// Straight-line fixtures terminate the block with a synthetic halt.
fn event_packet(words: &[u32], level: OptLevel, pc: u64) -> rax::smir::ir::SmirFunction {
    use rax::smir::ir::types::{BlockId, FunctionId, SourceArch};
    use rax::smir::ir::{FunctionBuilder, Terminator, TrapKind};
    use rax::smir::lift::ControlFlow;
    use rax::smir::{HexagonLifter, LiftContext, SmirLifter};
    let mut lifter = HexagonLifter::new(ISA);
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

fn check_frame<const N: usize>(
    name: &str,
    image: &[u8],
    expected: &[u32],
    level: Option<OptLevel>,
    observe: fn(&HexagonVcpu, u32) -> Option<[u32; N]>,
) {
    let size = DATA + 4096;
    let ram = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), size)]).unwrap());
    ram.write_slice(image, GuestAddress(0)).unwrap();
    let mut cpu = HexagonVcpu::new_hardware(0, ram, ISA, Endianness::Little);
    let mut initial = HexagonRegisters::default();
    initial.set_pc(START as u32);
    let mut ctx = packet::context(&initial);
    cpu.set_state(&CpuState::hexagon(initial)).unwrap();
    let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
        unreachable!()
    };
    h.hardware = Some(Box::new(HexagonHardware::new(ISA)));
    let mut mem = FlatMemory::new(size);
    mem.load(0, image);
    for _ in 0..64 {
        let pc = cpu.current_pc() as u32;
        if let Some(fields) = observe(&cpu, pc) {
            assert_eq!(fields, expected, "{name} {level:?}");
            return;
        }
        let mut words = Vec::new();
        if pc >= 0x4000_0000 {
            // An inaccessible execute page cannot supply any opcode.
            // Supply a NOP to the lifter to test its independent fetch check.
            words.push(0x7f00_c000);
        } else {
            for word in image[pc as usize..].chunks_exact(4).take(4) {
                let w = u32::from_le_bytes(word.try_into().unwrap());
                words.push(w);
                if matches!((w >> 14) & 3, 0 | 3) {
                    break;
                }
            }
        }
        let step = match level {
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            Some(level) => {
                let fallback = cpu.jit_stats().fallbacks;
                let step = cpu.step_jit(level);
                if std::env::var_os("RAX_NO_JIT").is_none() {
                    // TRAP0/1 end native execution at the exact VM exit.
                    let exits = u64::from(words[0] >> 24 == 0x54);
                    assert_eq!(cpu.jit_stats().fallbacks, fallback + exits, "{name} {pc:x}");
                }
                step
            }
            _ => cpu.step_insn(),
        };
        assert!(matches!(step, Ok(None)), "{name} {pc:x} {step:?}");
        if let Some(level) = level {
            let f = event_packet(&words, level, pc.into());
            let result =
                SmirInterpreter::new().execute_block(&mut ctx, &mut mem, f.entry_block().unwrap());
            assert!(
                matches!(
                    result,
                    BlockResult::Exit(ExitReason::Halt) | BlockResult::Continue(_)
                ),
                "{name} {pc:x} {result:?}"
            );
            assert_eq!(ctx.insn_count, cpu.instruction_count(), "{name} {pc:x}");
            assert_eq!(ctx.pc, cpu.current_pc(), "{name} {pc:x} {level:?}");
            let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                unreachable!()
            };
            assert_eq!(
                h.hardware.as_deref(),
                cpu.hardware(),
                "{name} {pc:x} {level:?}"
            );
            assert_eq!(h.r, packet::regs(&cpu).r, "{name} {pc:x} {level:?}");
        }
    }
    panic!("{name} did not reach the event table");
}

fn verify(name: &str, source: &str) -> bool {
    verify_system(name, source, System::Qualcomm)
}

fn verify_system(name: &str, source: &str, system: System) -> bool {
    let Some((image, data)) = system_oracle(source, FIELDS, system) else {
        return false;
    };
    let expected: Vec<_> = data
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect();
    assert!(expected[0] < 48, "{name} oracle missed event");
    for level in [
        None,
        Some(OptLevel::O0),
        Some(OptLevel::O1),
        Some(OptLevel::O2),
    ] {
        check_frame(name, &image, &expected, level, |cpu, pc| {
            let offset = pc.checked_sub(EVB).filter(|offset| *offset < 192)?;
            let hw = cpu.hardware().unwrap();
            Some([
                offset / 4,
                hw.read(6),
                hw.read(3),
                hw.read(4),
                hw.read(5),
                hw.read(9),
                packet::regs(cpu).r[7],
                hw.read(101),
                hw.read(102),
                hw.read(10),
                hw.read(20),
            ])
        });
    }
    true
}

#[test]
fn jtlb_event_frames() {
    // The JTLB permission tests isolate each failed permission. PRM
    // priority when both flags are clear is checked by the packet suite.
    let mut cases = vec![
        ("miss read", "r7=memw(r8)", 0, None, false),
        ("miss write", "memw(r8)=r7", 0, None, false),
        ("miss execute", "r8=add(r8,#4)\n jumpr r8", 0, None, false),
        ("multiple", "r7=memw(r8)", 0, Some(0xf700_000f), true),
    ];
    for (name, op) in [
        ("read", "r7=memw(r8)"),
        ("write", "memw(r8)=r7"),
        ("execute", "jumpr r8"),
    ] {
        for (mode, entry) in [
            (0x1_0000, 0x1700_000f),
            (0x9_0000, 0x0700_000f),
            (0x1_0000, 0xe700_000f),
        ] {
            cases.push((name, op, mode, Some(entry), false));
        }
    }
    for &(name, op, mode, entry, duplicate) in &cases {
        if !verify(name, &firmware_for(op, mode, entry, duplicate)) {
            return;
        }
    }
    eprintln!(
        "Hexagon V68 monitor: {} event frame fields checked",
        cases.len() * FIELDS
    );
}

#[test]
fn software_interrupt_entry_frames() {
    // Includes priority arbitration, each mask independently blocking
    // a lower-numbered line, high bits, and preservation of old SSR fields.
    let cases = [
        (1u32, 0, 0, 0x4_0000),
        (0x8000_0000, 0, 0, 0x4_0000),
        (0x8000_0088, 0, 0, 0x4_0000),
        (0x8000_0088, 8, 0, 0x4_0000),
        (0x8000_0088, 8, 128, 0x4_0000),
        (0x8000_0088, 0, 8, 0xf4_0055),
    ];
    for (pending, mask, disabled, ssr) in cases {
        let op = format!(
            "r0=##{mask:#x}\n imask=r0\n r0=##{disabled:#x}\n siad(r0)
            r0=#17\n syscfg=r0\n isync\n r0=##{pending:#x}\n swi(r0)\n r7=#12"
        );
        if !verify("software interrupt", &firmware_for(&op, ssr, None, false)) {
            return;
        }
    }
    eprintln!(
        "Hexagon V68 monitor: {} interrupt frame fields checked",
        cases.len() * FIELDS
    );
}

#[test]
fn software_traps_and_precise_exception_frames() {
    let cases = [
        ("trap0 user", "trap0(#123)", 0x1_1200),
        ("trap1 guest", "trap1(r7,#255)", 0x9_1200),
        ("trap0 with FP number", "trap0(#191)", 0x1200),
        ("nested trap", "trap1(r7,#99)", 0x2_12ef),
        ("unaligned read", "r8=add(r8,#1)\n r7=memw(r8)", 0),
        ("unaligned write", "r8=add(r8,#2)\n memw(r8)=r7", 0),
    ];
    for (name, op, ssr) in cases {
        if !verify(name, &firmware_for(op, ssr, Some(0xf700_000f), false)) {
            return;
        }
    }
    eprintln!(
        "Hexagon V68 monitor: {} trap and fault fields checked",
        cases.len() * FIELDS
    );
}

#[test]
fn return_reads_entry_state_and_commits_peer_effects() {
    // Capture the return privilege and target with a second trap. The
    // unexpected paths use a distinct trap number and return address.
    let cases = [
        "rte",
        "{ r7=ssr\n rte }",
        "{ elr=r4\n rte }",
        "{ ssr=r4\n rte }",
        "{ r7=memw(r5)\n rte }",
        "{ r7=#42\n rte }",
    ];
    for op in cases {
        let code = format!(
            "r4=##wrong\n r5=##0x7000\n r6=##0xdeadbeef\n memw(r5)=r6
            r6=##resume\n elr=r6\n {op}\n wrong:\n trap0(#11)\n resume:\n trap0(#98)"
        );
        if !verify(op, &firmware_for(&code, 0x3_1200, None, false)) {
            return;
        }
    }
    eprintln!(
        "Hexagon V68 monitor: {} RTE frame fields checked",
        cases.len() * FIELDS
    );
}

#[test]
fn nonmaskable_interrupt_and_nested_fault_frames() {
    // The September simulator ignores self-NMI. Upstream delivers it as
    // an imprecise event. Keep the interrupted PC stable until delivery.
    for ssr in [0, 0x41102, 0x212ef] {
        let program = firmware_for("r4=#1\n nmi(r4)\nhere: jump here", ssr, None, false);
        if !verify_system("NMI", &program, System::Upstream) {
            return;
        }
    }
    eprintln!("Hexagon V68 monitor: {} NMI fields checked", 3 * FIELDS);
}

#[test]
fn l2_address_privilege_precedes_any_translation() {
    // The earlier vendor target bypasses privilege for these opcodes.
    // The upstream V68N target raises the documented privilege exception.
    for instruction in ["p2=l2locka(r8)", "l2unlocka(r8)"] {
        for mode in [0x10000, 0x90000] {
            if !verify_system(
                &format!("privilege {instruction} {mode:x}"),
                &firmware_for(instruction, mode, None, false),
                System::Upstream,
            ) {
                return;
            }
        }
    }
}

#[test]
fn dma_configuration_requires_monitor_privilege() {
    // The LLVM assembler does not provide spellings for these ports.
    for command in [0xa801_c0a0u32, 0xa801_c2c0, 0xa800_c0e0, 0xa800_c1e0] {
        for mode in [0x10000, 0x90000] {
            if !verify_system(
                &format!("DMA configuration {command:x} {mode:x}"),
                &firmware_for(&format!(".word {command:#x}"), mode, None, false),
                System::Upstream,
            ) {
                return;
            }
        }
    }
}
