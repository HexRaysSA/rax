//! Arm DDI0597 AES, SHA-1, SHA-256 and 64-bit polynomial multiply.
use super::*;
use rax::isa::arm::decoder::ThumbDecoder;

const AES: u32 = 1 << 4;
const PMULL: u32 = 2 << 4;
const SHA1: u32 = 1 << 8;
const SHA256: u32 = 1 << 12;
const ALL: u32 = PMULL | SHA1 | SHA256;
const ISAR5: u32 = 0xee10_0fb2; // MRC P15,0,R0,C0,C2,5.
const AESE: u32 = 0xf3b0_0302;

fn encoding(raw: u32, thumb: bool) -> u32 {
    if thumb && matches!(raw >> 24, 0xf2 | 0xf3) {
        (raw & 0x00ff_ffff) | 0xef00_0000 | ((raw & (1 << 24)) << 4)
    } else {
        raw
    }
}

fn execute(cpu: &mut Armv7Cpu, raw: u32) -> ExecResult {
    let insn = if cpu.cpsr.t {
        ThumbDecoder::decode_32bit(encoding(raw, true))
    } else {
        Aarch32Decoder::decode(raw)
    }
    .unwrap();
    Executor::new(cpu, &mut Memory32::new(4096, 0)).execute(&insn)
}

#[test]
fn crypto_selected_profile_retires_and_advertises_each_family() {
    for thumb in [false, true] {
        for (raw, feature) in [
            (AESE, AES),
            (0xf2e3_2ea4, PMULL),  // VMULL.P64 Q9,D19,D20.
            (0xf202_0c44, SHA1),   // SHA1C Q0,Q1,Q2.
            (0xf302_0c44, SHA256), // SHA256H Q0,Q1,Q2.
        ] {
            let mut cpu = Armv7Cpu::new();
            cpu.cpsr.t = thumb;
            cpu.cp15.id_isar[5] = feature;
            let exit = execute(&mut cpu, raw);
            assert!(
                matches!(exit, ExecResult::Continue),
                "{raw:08x} Thumb={thumb}: {exit:?}"
            );
            assert!(matches!(execute(&mut cpu, ISAR5), ExecResult::Continue));
            assert_eq!(cpu.regs[0] & 0xfff0, feature);
        }
    }
}

#[test]
fn crypto_arm_and_thumb_match_qemu() {
    const FPSCR: u32 = 0x0800_0011;
    let mut count = 0;
    for line in include_str!("crypto-qemu.tsv").lines() {
        if line.starts_with('#') {
            continue;
        }
        let mut fields = line.split('\t');
        let raw = u32::from_str_radix(fields.next().unwrap(), 16).unwrap();
        let thumb = fields.next().unwrap() == "1";
        let seed = fields.next().unwrap().parse::<u64>().unwrap();
        let dest = fields.next().unwrap().parse::<usize>().unwrap();
        let outcome = fields.next().unwrap();
        let low = u64::from_str_radix(fields.next().unwrap(), 16).unwrap();
        let high = u64::from_str_radix(fields.next().unwrap(), 16).unwrap();
        assert!(fields.next().is_none());
        let mut cpu = Armv7Cpu::new();
        cpu.cpsr.t = thumb;
        cpu.cp15.id_isar[5] = ALL;
        cpu.vfp.fpscr = rax::isa::arm::aarch32::vfp::Fpscr::from_bits(FPSCR);
        cpu.vfp.dregs = std::array::from_fn(|index| {
            0x9e37_79b9_7f4a_7c15u64.wrapping_mul(index as u64 + 1)
                ^ 0xd1b5_4a32_d192_ed03u64.wrapping_mul(seed)
        });
        let mut expected = cpu.vfp.dregs;
        let result = execute(&mut cpu, raw);
        assert!(
            match outcome {
                "L" => matches!(result, ExecResult::Continue),
                "U" => matches!(result, ExecResult::Undefined),
                _ => false,
            },
            "{line}: {result:?}"
        );
        if outcome == "L" {
            expected[dest..=dest + 1].copy_from_slice(&[low, high]);
        }
        assert_eq!(cpu.vfp.dregs, expected, "{line}");
        assert_eq!(cpu.vfp.fpscr.bits(), FPSCR, "{line}");
        count += 1;
    }
    assert_eq!(count, 268);
}

#[test]
fn mixed_width_crypto_id_and_execution_share_the_imported_profile() {
    let isar5 = Aarch64SysRegEncoding::new(3, 0, 0, 2, 5);
    let cptr = Aarch64SysRegEncoding::new(3, 4, 1, 1, 2);
    let mvfr1 = Aarch64SysRegEncoding::new(3, 0, 0, 3, 1);
    let pmull = 0xf2a2_0e04; // VMULL.P64 Q0,D2,D4.

    for thumb in [false, true] {
        for (selected, a64, simd, trap, expected) in [
            (0, ALL, true, false, 0),
            (ALL, ALL, false, true, 0),
            (ALL, AES | SHA1 | (2 << 12), true, true, AES | SHA1 | SHA256),
            (ALL, ALL, true, true, ALL),
            (ALL, ALL, true, false, ALL),
            (0xfff0, ALL, true, false, 0),
        ] {
            let mut cpu = mixed(ISAR5, thumb, 0, false, true);
            let mut state = cpu.export_sregs();
            let sys = &mut state.execution.as_mut().unwrap().sysregs;
            sys.id_aa64isar0_el1 = (sys.id_aa64isar0_el1 & !0xfff0) | u64::from(a64);
            sys.impl_defined.insert(isar5.encode(), u64::from(selected));
            if !simd {
                sys.impl_defined.insert(mvfr1.encode(), 0x1321_0111);
            }
            if trap {
                sys.impl_defined.insert(cptr.encode(), 1 << 10);
            }
            cpu.import_sregs(&state).unwrap();
            let restored = cpu.export_sregs();
            let sys = &restored.execution.as_ref().unwrap().sysregs;
            assert_eq!(sys.read(isar5, 1).unwrap() & 0xfff0, u64::from(expected));
            assert_eq!(cpu.step().unwrap(), CpuExit::Continue);
            assert_eq!(cpu.get_x(0) & 0xfff0, u64::from(expected));
            let word = encoding(pmull, thumb);
            let bytes = if thumb { word.rotate_left(16) } else { word }.to_le_bytes();
            cpu.write_memory(0x104, &bytes).unwrap();
            let destination = u128::MAX;
            cpu.set_simd(0, destination);
            cpu.set_simd(1, 0x8000_0000_0000_0001);
            cpu.set_simd(2, 3);

            let result = cpu.step();
            let detail = (thumb, selected, a64, simd, trap);
            if expected & 0xf0 != PMULL {
                assert!(
                    matches!(result, Err(ArmError::UndefinedInstruction(raw)) if raw == word),
                    "{detail:?}: {result:?}"
                );
            } else if trap {
                assert!(
                    matches!(
                        result,
                        Err(ArmError::ArchitecturalException {
                            ec: 7,
                            iss: 0x1e0_0000,
                            target_el: Some(2)
                        })
                    ),
                    "{detail:?}: {result:?}"
                );
            } else {
                assert_eq!(result.unwrap(), CpuExit::Continue, "{detail:?}");
                assert_eq!(cpu.get_simd(0), 0x1_8000_0000_0000_0003, "{detail:?}");
                assert_eq!((cpu.get_pc(), cpu.instruction_count()), (0x108, 2));
                continue;
            }
            assert_eq!(cpu.get_simd(0), destination, "{detail:?}");
            assert_eq!((cpu.get_pc(), cpu.instruction_count()), (0x104, 1));
        }
    }
}

#[test]
fn crypto_availability_and_thumb_it_precede_access_traps() {
    for (raw, selector, family_mask) in [
        (AESE, AES, 0xf0),
        (0xf2e3_2ea4, PMULL, 0xf0),
        (0xf202_0c44, SHA1, 0xf00),
        (0xf302_0c44, SHA256, 0xf000),
    ] {
        for thumb in [false, true] {
            for ids in [0, selector, family_mask, AES, PMULL] {
                for has_d32 in [false, true] {
                    let mut cpu = hyp();
                    cpu.cpsr.t = thumb;
                    cpu.cp15.id_isar[5] = ids;
                    cpu.cp15.hcptr = 1 << 15; // TASE, without TCP10.
                    if !has_d32 {
                        cpu.vfp.mvfr0 = (cpu.vfp.mvfr0 & !15) | 1;
                    }
                    let field = ids & family_mask;
                    let enabled =
                        has_d32 && (field == selector || selector == AES && field == PMULL);
                    let before = cpu.vfp.dregs;
                    let exit = execute(&mut cpu, raw);
                    if enabled {
                        assert!(
                            matches!(
                                exit,
                                ExecResult::FpAccessTrap {
                                    target_el: 2,
                                    syndrome: 0x1fe0_0020,
                                    ..
                                }
                            ),
                            "{raw:08x} Thumb={thumb} ID={ids:#x}: {exit:?}"
                        );
                    } else {
                        assert!(
                            matches!(exit, ExecResult::Undefined),
                            "{raw:08x} ID={ids:#x}: {exit:?}"
                        );
                    }
                    assert_eq!(cpu.vfp.dregs, before);
                }
            }
        }
        for passes in [false, true] {
            let mut cpu = hyp();
            cpu.cp15.id_isar[5] = selector;
            cpu.cp15.hcptr = 1 << 15;
            cpu.cpsr.t = true;
            cpu.cpsr.z = passes;
            cpu.cpsr.set_it_state(0, 8); // IT EQ.
            let before = cpu.vfp.dregs;
            let exit = execute(&mut cpu, raw);
            assert!(
                if passes {
                    matches!(exit, ExecResult::Undefined)
                } else {
                    matches!(exit, ExecResult::Continue)
                },
                "{raw:08x} Z={passes}: {exit:?}"
            );
            assert_eq!(cpu.vfp.dregs, before);
        }
    }
}
