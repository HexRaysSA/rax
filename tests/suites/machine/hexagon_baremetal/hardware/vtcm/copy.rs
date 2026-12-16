//! LLVM 22 L6_memcpy, V67 PRM Memory Copy and V69 PRM p. 236.
use super::*;
use rax::isa::hexagon::decode::{DecodedInsn, decode};
use rax::oracle::{OracleOptions, decode_to_json};

const M0: u32 = 0x920c_c340; // memcpy(R12,R3,M0)
const M1: u32 = 0x920c_e340; // memcpy(R12,R3,M1)
const VA: u32 = 0x4000_0000;
const CODE: [u32; 6] = [
    0x6c04_c000, // TLBW(R5:4,R0)
    0x6c06_c800, // TLBW(R7:6,R8)
    0x6c0a_c900, // TLBW(R11:10,R9)
    0x670e_c010, // EVB=R14
    0x670f_c012, // SYSCFG=R15
    0x6701_c006, // SSR=R1
];

#[test]
fn memory_copy_is_v66_solo_without_an_extender_and_has_two_gpr_and_one_modifier_inputs() {
    use HexagonIsa::*;
    for (isa, admitted) in [
        (V4, false),
        (V5, false),
        (V55, false),
        (V60, false),
        (V62, false),
        (V65, false),
        (V66, true),
        (V67, true),
        (V68, true),
        (V69, true),
    ] {
        for (word, modifier) in [(M0, 0), (M1, 1)] {
            let options = OracleOptions {
                hexagon_isa: isa,
                ..Default::default()
            };
            let report = decode_to_json(&word.to_le_bytes(), &options).unwrap();
            let op = &report["decoded_ops"][0];
            assert!(matches!(
                decode(word, Some(0), isa).insn,
                DecodedInsn::Unknown(_)
            ));
            if !admitted {
                assert!(op["opcode"].is_null());
                assert!(
                    report["packet_flags"]["warnings"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|w| w == "unsupported_hexagon_revision"),
                    "{isa:?} {report}"
                );
                continue;
            }
            assert_eq!(op["opcode"], "L6_memcpy");
            assert_eq!(op["control_flow"]["kind"], "fallthrough");
            for (field, expected) in [("s", 12), ("t", 3), ("u", modifier)] {
                assert!(
                    op["fields"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|f| f["letter"] == field && f["value"] == expected),
                    "{op}"
                );
            }
            let copy = report["smir"]["ops"]
                .as_array()
                .unwrap()
                .iter()
                .find(|v| v["opcode"] == "hexagon_memory_copy")
                .unwrap();
            assert_eq!(copy["kind"]["destination"]["name"], "r12");
            assert_eq!(copy["kind"]["source"]["name"], "r3");
            assert_eq!(
                copy["kind"]["length_minus_one"]["name"],
                format!("m{modifier}")
            );
            assert_eq!(copy["kind"]["alignment_bytes"], 128);
            assert_eq!(copy["memory"]["reads"], true);
            assert_eq!(copy["memory"]["writes"], true);
            assert_eq!(copy["side_effects"], true);
            let big = decode_to_json(
                &word.to_be_bytes(),
                &OracleOptions {
                    hexagon_isa: isa,
                    hexagon_endian: Endianness::Big,
                    ..Default::default()
                },
            )
            .unwrap();
            for key in ["decoded_ops", "packet_flags", "control_flow", "smir"] {
                assert_eq!(big[key], report[key], "{isa:?} {key}");
            }
            let pair: Vec<u8> = [0x7f00_4000, word]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect();
            let invalid = decode_to_json(&pair, &options).unwrap();
            assert!(invalid["smir"].get("ops").is_none(), "{invalid}");
        }
    }
}

fn request(isa: HexagonIsa, base: u32, bytes: u32) -> HexagonRegisters {
    let source = if matches!(isa, HexagonIsa::V66 | HexagonIsa::V67) {
        base
    } else {
        base - 0x2000
    };
    let page = |pa: u32| 0xf600_0001 | (pa >> 11);
    let mut r = HexagonRegisters::default();
    r.r[3] = VA;
    r.r[4] = page(base - 0x1000);
    r.r[5] = 0xc000_0000;
    r.r[6] = page(source);
    r.r[7] = 0xc004_0000;
    r.r[8] = 1;
    r.r[9] = 2;
    r.r[10] = page(base + 4096);
    r.r[11] = 0xc004_0001;
    r.r[12] = VA + 4096;
    r.r[14] = 0x800;
    r.r[15] = 1;
    r.c[6] = bytes - 1;
    r.c[7] = 127;
    r
}

fn run(
    profile: (HexagonIsa, u32, u32, u32),
    word: u32,
    initial: HexagonRegisters,
    expected: Result<usize, (u32, u32)>,
) {
    for endian in [Endianness::Little, Endianness::Big] {
        run_endian(profile, word, &initial, expected, endian);
    }
}

fn run_endian(
    profile: (HexagonIsa, u32, u32, u32),
    word: u32,
    initial: &HexagonRegisters,
    expected: Result<usize, (u32, u32)>,
    endian: Endianness,
) {
    let (isa, base, size, _) = profile;
    let low = base - 0x2000;
    let code: Vec<_> = CODE.into_iter().chain([word]).collect();
    let mut image = vec![0xb7; 0x4000];
    let pattern: Vec<_> = (0..4096u32)
        .map(|i| (i.wrapping_mul(13) ^ (i >> 4)) as u8)
        .collect();
    let from = if matches!(isa, HexagonIsa::V66 | HexagonIsa::V67) {
        0x2000
    } else {
        0
    };
    image[from..from + 4096].copy_from_slice(&pattern);
    let mut want = image.clone();
    if let Ok(n) = expected {
        want[0x3000..0x3000 + n].copy_from_slice(&pattern[..n]);
    }
    for level in [
        None,
        Some(OptLevel::O0),
        Some(OptLevel::O1),
        Some(OptLevel::O2),
    ] {
        let ram = Arc::new(
            GuestMemoryMmap::from_ranges(&[
                (GuestAddress(0), 0x1000),
                (GuestAddress(low.into()), 0x2000),
                (GuestAddress(base.into()), size as usize),
            ])
            .unwrap(),
        );
        let bytes: Vec<_> = code
            .iter()
            .flat_map(|w| match endian {
                Endianness::Little => w.to_le_bytes(),
                Endianness::Big => w.to_be_bytes(),
            })
            .collect();
        ram.write_slice(&bytes, GuestAddress(0)).unwrap();
        image[4096..4096 + bytes.len()].copy_from_slice(&bytes);
        want[4096..4096 + bytes.len()].copy_from_slice(&bytes);
        ram.write_slice(&image, GuestAddress(low.into())).unwrap();
        let mut cpu = HexagonCore::new(isa, 1)
            .unwrap()
            .vcpu(0, ram.clone(), endian)
            .unwrap();
        cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
        let mut ctx = context(initial);
        let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
            unreachable!()
        };
        h.hardware = cpu.hardware().cloned().map(Box::new);
        let mut mem = FlatMemory::with_base(low.into(), image.len());
        mem.load(0, &image);
        for (i, &packet) in code.iter().enumerate() {
            let pc = 4 * i as u64;
            assert_eq!(cpu.current_pc(), pc);
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "aarch64", target_arch = "x86_64")
            ))]
            if let Some(level) = level {
                let before = cpu.jit_stats();
                assert!(cpu.step_jit(level).unwrap().is_none());
                if std::env::var_os("RAX_NO_JIT").is_none() {
                    let after = cpu.jit_stats();
                    assert_eq!(after.fallbacks, before.fallbacks);
                    if expected.is_ok() {
                        assert_eq!(after.native_packets, before.native_packets + 1);
                    }
                }
            } else {
                assert!(cpu.step_insn().unwrap().is_none());
            }
            #[cfg(not(all(
                feature = "smir-jit",
                any(target_arch = "aarch64", target_arch = "x86_64")
            )))]
            assert!(cpu.step_insn().unwrap().is_none());
            if let Some(level) = level {
                let f = function_at(&[packet], level, isa, pc);
                let block = f.entry_block().unwrap();
                if i == 6 {
                    let op = block
                        .ops
                        .iter()
                        .find(|op| matches!(op.kind, rax::smir::ir::ops::OpKind::HexagonSystem(_)))
                        .unwrap();
                    assert!(
                        op.kind.reads_memory()
                            && op.kind.writes_memory()
                            && op.kind.has_side_effects()
                    );
                }
                let result = SmirInterpreter::new().execute_block(&mut ctx, &mut mem, block);
                assert!(
                    matches!(
                        result,
                        BlockResult::Exit(ExitReason::Halt) | BlockResult::Continue(_)
                    ),
                    "{pc:#x} {word:#010x} {level:?} {result:?}"
                );
                let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                    unreachable!()
                };
                assert_eq!(
                    (ctx.pc, ctx.insn_count),
                    (cpu.current_pc(), cpu.instruction_count())
                );
                assert_eq!(h.hardware.as_deref(), cpu.hardware());
                assert_eq!(h.r, regs(&cpu).r);
            }
        }
        let hw = cpu.hardware().unwrap();
        match expected {
            Ok(_) => assert_eq!(
                (cpu.current_pc(), cpu.instruction_count()),
                (28, 7),
                "{isa:?} {level:?} SSR={:#x}",
                hw.read(6)
            ),
            Err((cause, addr)) => {
                assert_eq!(
                    (hw.read(6) & 255, hw.read(3), hw.read(4)),
                    (cause, 24, addr)
                );
                let handler = if matches!(cause, 0x70 | 0x71) {
                    0x818
                } else {
                    0x808
                };
                assert_eq!((cpu.current_pc(), cpu.instruction_count()), (handler, 6));
            }
        }
        assert_eq!(regs(&cpu).r, initial.r);
        let mut got = vec![0; image.len()];
        ram.read_slice(&mut got, GuestAddress(low.into())).unwrap();
        assert!(
            got == want,
            "{isa:?} {level:?} RAM mismatch at {:?}",
            got.iter().zip(&want).position(|(a, b)| a != b)
        );
        if level.is_some() {
            mem.read(low.into(), &mut got).unwrap();
            assert!(got == want, "{isa:?} {level:?} SMIR RAM mismatch");
        }
    }
}

#[test]
fn two_modifier_registers_select_independent_lengths_through_a_whole_page() {
    for profile @ (isa, base, _, _) in PROFILES {
        for len in [128, 256, 4096] {
            let r = request(isa, base, len);
            run(profile, M0, r.clone(), Ok(len as usize));
            run(profile, M1, r, Ok(128));
        }
    }
}

#[test]
fn memory_kind_ranges_alignment_and_user_permissions_are_checked_before_writes() {
    for profile @ (isa, base, _, _) in PROFILES {
        let initial = request(isa, base, 256);
        for (index, offset) in [(3, 0), (12, 4096)] {
            for delta in [1, 3968] {
                let mut r = initial.clone();
                r.r[index] += delta;
                run(profile, M0, r, Err((0x26, VA + offset + delta)));
            }
        }
        let mut r = initial.clone();
        r.r[6] = 0xf600_0001
            | (if matches!(isa, HexagonIsa::V66 | HexagonIsa::V67) {
                base - 0x2000
            } else {
                base
            } >> 11);
        run(profile, M0, r, Err((0x26, VA)));
        let mut r = initial.clone();
        r.r[10] = 0xf600_0001 | ((base - 0x2000) >> 11);
        run(profile, M0, r, Err((0x26, VA + 4096)));
        for m in [0, 126, 128, u32::MAX] {
            let mut r = initial.clone();
            r.c[6] = m;
            run(profile, M0, r, Err((0x26, VA)));
        }
        let mut r = initial.clone();
        r.r[15] = 0;
        run(profile, M0, r, Err((0x26, VA)));
        for (index, cause) in [(3, 0x70), (12, 0x71)] {
            let mut r = initial.clone();
            r.r[index] = VA + 8192;
            run(profile, M0, r, Err((cause, VA + 8192)));
        }
        let mut user = initial;
        user.r[1] = 1 << 16;
        run(profile, M0, user.clone(), Ok(256));
        for (index, bit, cause, addr) in [
            (6, 29, 0x22, VA),
            (10, 30, 0x23, VA + 4096),
            (6, 28, 0x24, VA),
            (10, 28, 0x25, VA + 4096),
        ] {
            let mut r = user.clone();
            r.r[index] &= !(1 << bit);
            run(profile, M0, r, Err((cause, addr)));
        }
    }
}

#[test]
fn no_local_bank_traps_before_translation_in_flat_comet_and_standalone_monitor() {
    use rax::isa::hexagon::HexagonHvm;
    let endian = Endianness::Little;
    for (isa, base, _, _) in PROFILES {
        let initial = request(isa, base, 128);
        for guest in [false, true] {
            for level in LEVELS {
                let ram = image(&[M0], endian);
                let mut cpu = if guest {
                    HexagonVcpu::new_hvm(0, ram, isa, endian)
                } else {
                    HexagonVcpu::new(0, ram, isa, endian)
                };
                cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
                assert!(matches!(
                    cpu.step_insn().unwrap(),
                    Some(VcpuExit::Exception(0x15))
                ));
                assert_eq!((cpu.current_pc(), cpu.instruction_count()), (0, 0));
                assert_eq!(regs(&cpu).r, initial.r);
                let mut ctx = context(&initial);
                let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
                    unreachable!()
                };
                h.hvm = guest.then(|| HexagonHvm::new(endian));
                let f = function_at(&[M0], level, isa, 0);
                let result = SmirInterpreter::new().execute_block(
                    &mut ctx,
                    &mut FlatMemory::new(4096),
                    f.entry_block().unwrap(),
                );
                assert!(
                    matches!(
                        result,
                        BlockResult::Exit(ExitReason::Interrupt { vector: 0x15 })
                    ),
                    "{result:?}"
                );
                assert_eq!((ctx.pc, ctx.insn_count), (0, 0));
            }
        }
        for (start, cause) in [(0, 3), (4, 0x15)] {
            for level in LEVELS {
                // At reset EX is set. In that case DIAG records the original
                // cause and the handler receives a double exception.
                let words = if start == 0 {
                    &[M0][..]
                } else {
                    &[CODE[5], M0][..]
                };
                let mut cpu = HexagonVcpu::new_hardware(0, image(words, endian), isa, endian);
                cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
                if start != 0 {
                    assert!(cpu.step_insn().unwrap().is_none());
                }
                let mut ctx = context(&regs(&cpu));
                let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
                    unreachable!()
                };
                h.hardware = cpu.hardware().cloned().map(Box::new);
                #[cfg(all(
                    feature = "smir-jit",
                    any(target_arch = "aarch64", target_arch = "x86_64")
                ))]
                {
                    assert!(cpu.step_jit(level).unwrap().is_none());
                    assert_eq!(cpu.jit_stats().native_packets, 0);
                }
                #[cfg(not(all(
                    feature = "smir-jit",
                    any(target_arch = "aarch64", target_arch = "x86_64")
                )))]
                assert!(cpu.step_insn().unwrap().is_none());
                let hw = cpu.hardware().unwrap();
                assert_eq!(
                    (cpu.current_pc(), hw.read(6) & 255, hw.read(3)),
                    (8, cause, start)
                );
                if start == 0 {
                    assert_eq!(hw.read(28), 0x15);
                }
                assert_eq!(regs(&cpu).r, initial.r);
                let f = function_at(&[M0], level, isa, u64::from(start));
                let result = SmirInterpreter::new().execute_block(
                    &mut ctx,
                    &mut FlatMemory::new(4096),
                    f.entry_block().unwrap(),
                );
                assert!(matches!(result, BlockResult::Continue(8)), "{result:?}");
                let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                    unreachable!()
                };
                assert_eq!(h.hardware.as_deref(), Some(hw));
            }
        }
    }
}
