//! V69 Tables 8-15, pp.312 and 346–347. HVM Table 7-1 gives
//! privilege violation 0x1b in both unprivileged execution profiles.
use super::super::{issue_slots, packet_memory::machine};
use super::*;
use HexagonIsa::*;

const PROFILES: [HexagonIsa; 10] = [V4, V5, V55, V60, V62, V65, V66, V67, V68, V69];
const TRANSFERS: [u32; 7] = [
    0x6e92_c001, // R1 = SYSCFG
    0x6702_c006, // SSR = R2
    0x6f00_c002, // R3:2 = SGP1:0
    0x6d04_c000, // SGP1:0 = R5:4
    0x6500_c000, // crswap(R0,SGP0)
    0x653f_c000, // crswap(R31,SGP1)
    0x6d9e_c000, // crswap(R31:30,SGP1:0)
];

#[test]
fn supervisor_transfers_deliver_precise_guest_and_user_exceptions() {
    for level in LEVELS {
        for word in TRANSFERS {
            // A companion register write must not retire either.
            let words = [word & !0x8000, 0x7800_c6e8]; // R8=#55
            let mut guest = Guest::new(
                level,
                &[
                    (0x1000, &[SETVEC, words[0], words[1]]),
                    (0x1808, &[GETREGS]),
                ],
                0,
            );
            let before = guest.step(0x1004, true);
            guest.restore_cpu();
            let after = guest.step(0x1808, false);
            assert_eq!(after.r, before.r);
            assert_eq!(&guest.step(0x180c, true).r[..2], &[0x1004, 0x1b]);
            let mut user = Guest::enter_user(level, &words, &[GETREGS], &[]);
            let before = regs(&user.cpu);
            let after = user.step(0x1808, false);
            assert_eq!(&after.r[..29], &before.r[..29]);
            assert_eq!(&after.r[30..], &before.r[30..]);
            assert_eq!(after.r[29], 0x4000);
            let record = user.step(0x180c, true);
            assert_eq!(&record.r[..3], &[0x1400, ENABLED_USER | 0x1b, 0x5000]);
        }
    }
}

#[test]
fn privilege_precedes_register_claims_and_device_access_in_every_profile() {
    let extra: &[&[u32]] = &[
        &[0x6e92_4001, 0xa1a3_d200], // memw(R3)=R1.new
        &[0x6500_4000, 0xa1a3_d200], // memw(R3)=R0.new
        &[0x6f00_4002, 0x9183_c004], // R4=memw(R3), UART
        &[0x6e92_4001, 0x7800_c001], // also claims R1
    ];
    for isa in PROFILES {
        for words in TRANSFERS
            .iter()
            .map(std::slice::from_ref)
            .chain(extra.iter().copied())
        {
            for endian in [Endianness::Little, Endianness::Big] {
                let (_, ram, mut before) = machine(words[0], 0x2000, 0x1000, endian);
                before.r[3] = 0xf000_0000;
                for (i, w) in words.iter().enumerate().skip(1) {
                    let bytes = match endian {
                        Endianness::Little => w.to_le_bytes(),
                        Endianness::Big => w.to_be_bytes(),
                    };
                    ram.write_slice(&bytes, GuestAddress(0x1000 + 4 * i as u64))
                        .unwrap();
                }
                let mut cpu = HexagonVcpu::new(0, ram, isa, endian);
                cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
                let result = cpu.step_insn();
                assert!(
                    matches!(result, Ok(Some(VcpuExit::Exception(0x1b)))),
                    "{isa:?} {words:08x?} {result:?}"
                );
                assert_eq!(regs(&cpu).r, before.r);
                assert_eq!(regs(&cpu).c, before.c);
                assert_eq!(cpu.instruction_count(), 0);
                assert_eq!(cpu.current_pc(), 0x1000);
                for level in LEVELS {
                    #[cfg(all(
                        feature = "smir-jit",
                        any(target_arch = "x86_64", target_arch = "aarch64")
                    ))]
                    {
                        let result = cpu.step_jit(level);
                        assert!(matches!(result, Ok(Some(VcpuExit::Exception(0x1b)))));
                        assert_eq!(cpu.jit_stats().native_packets, 0);
                        assert_eq!(cpu.instruction_count(), 0);
                        assert_eq!(regs(&cpu).r, before.r);
                    }
                    let f = function_at(words, level, isa, 0x1000);
                    let mut ctx = context(&before);
                    let result = SmirInterpreter::new().execute_block(
                        &mut ctx,
                        &mut FlatMemory::new(0),
                        f.entry_block().unwrap(),
                    );
                    assert!(
                        matches!(
                            result,
                            BlockResult::Exit(ExitReason::Interrupt { vector: 0x1b })
                        ),
                        "{isa:?} {level:?} {words:08x?} {result:?}"
                    );
                    assert_eq!((ctx.pc, ctx.insn_count), (0x1000, 0));
                    let ArchRegState::Hexagon(after) = &ctx.arch_regs else {
                        unreachable!()
                    };
                    assert_eq!(after.r, before.r);
                }
            }
        }
    }
}

#[test]
fn malformed_supervisor_packets_are_rejected_before_privilege_checks() {
    for isa in PROFILES {
        for word in [
            0x6f01_c002,
            0x6f00_c003,
            0x6d04_c001,
            0x6d05_c000,
            0x6d9f_c000,
        ] {
            use rax::isa::hexagon::decode::{DecodedInsn, decode};
            assert!(matches!(
                decode(word, None, isa).insn,
                DecodedInsn::Unknown(_)
            ));
            let (_, ram, before) = machine(word, 0, 0x1000, Endianness::Little);
            let mut cpu = HexagonVcpu::new(0, ram, isa, Endianness::Little);
            cpu.set_state(&CpuState::hexagon(before)).unwrap();
            let err = cpu.step_insn().unwrap_err();
            assert!(
                err.to_string().contains("odd supervisor register pair"),
                "{err}"
            );
            assert_eq!(cpu.current_pc(), 0x1000);
        }
        for words in [
            &[0x7f00_4000, 0x6e92_c001][..], // slot 3 already occupied
            &[0x6e92_4001, 0x6d9e_c000],
            &[0x0000_4000, 0x6500_c000], // not extendable
        ] {
            issue_slots::check(isa, words, false);
        }
    }
}
