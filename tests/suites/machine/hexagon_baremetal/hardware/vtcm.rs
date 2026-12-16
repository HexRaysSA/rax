//! Physical geometry from QEMU's V66G_1024 and V68N_1024 board tables.
//! Use the raw configuration page and real LSU instructions as the interface.
use super::*;
use rax::isa::hexagon::HexagonCore;
use rax::smir::ir::memory::SmirMemory;

const LOAD: u32 = 0x9188_c002; // r2=memw(r8)
const STORE: u32 = 0xa188_c700; // memw(r8)=r7
const WORD: u32 = 0xcafe_1234;
const PROFILES: [(HexagonIsa, u32, u32, u32); 4] = [
    (HexagonIsa::V66, 0xd820_0000, 0x40000, 0),
    (HexagonIsa::V67, 0xd820_0000, 0x40000, 0),
    (HexagonIsa::V68, 0xd840_0000, 0x400000, 0x1f1f_1f1f),
    (HexagonIsa::V69, 0xd840_0000, 0x400000, 0x1f1f_1f1f),
];

fn step(cpu: &mut HexagonVcpu, level: Option<OptLevel>) {
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    if let Some(level) = level {
        let before = cpu.jit_stats().native_packets;
        assert!(cpu.step_jit(level).unwrap().is_none());
        if std::env::var_os("RAX_NO_JIT").is_none() {
            assert_eq!(cpu.jit_stats().native_packets, before + 1);
        }
        return;
    }
    assert!(cpu.step_insn().unwrap().is_none());
}

#[test]
fn board_identifies_the_window_in_64k_units_and_kibibytes() {
    for (isa, base, size, width) in PROFILES.into_iter().chain([
        (HexagonIsa::V60, 0, 0, 0),
        (HexagonIsa::V62, 0, 0, 0),
        (HexagonIsa::V65, 0, 0, 0),
    ]) {
        for (offset, expected) in [(0x38, base >> 16), (0x3c, size >> 10), (0xb0, width)] {
            let mut initial = HexagonRegisters::default();
            initial.r[0] = offset;
            initial.r[1] = 0xde00_0000 >> 11;
            for endian in [Endianness::Little, Endianness::Big] {
                let mut cpu = HexagonCore::new(isa, 1)
                    .unwrap()
                    .vcpu(0, image(&[LOAD_PHYS], endian), endian)
                    .unwrap();
                cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
                step(&mut cpu, None);
                assert_eq!(regs(&cpu).r[2], expected, "{isa:?} {offset:#x}");
            }
        }
    }
}

#[test]
fn board_boundaries_are_shared_by_ordinary_and_physical_loads() {
    let code = [STORE, LOAD, LOAD_PHYS + 1]; // physical result in r3
    for (isa, base, size, _) in PROFILES {
        let addresses = [
            base,
            base + 4,
            base + 0xffc,
            base + 0x1000,
            base + size / 2,
            base + size - 8,
            base + size - 4,
        ];
        for (index, address) in addresses.into_iter().enumerate() {
            let word = WORD ^ index as u32;
            let mut initial = HexagonRegisters::default();
            initial.r[0] = address & 0x7ff;
            initial.r[1] = address >> 11;
            initial.r[7] = word;
            initial.r[8] = address;
            for endian in [Endianness::Little, Endianness::Big] {
                for level in [
                    None,
                    Some(OptLevel::O0),
                    Some(OptLevel::O1),
                    Some(OptLevel::O2),
                ] {
                    let mut cpu = HexagonCore::new(isa, 1)
                        .unwrap()
                        .vcpu(0, image(&code, endian), endian)
                        .unwrap();
                    cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
                    for i in 0..code.len() {
                        step(&mut cpu, level);
                        assert_eq!(cpu.current_pc(), 4 * (i as u64 + 1), "{isa:?} {address:#x}");
                    }
                    assert_eq!(&regs(&cpu).r[2..4], &[word; 2]);
                }
            }
            for level in LEVELS {
                let mut ctx = context(&initial);
                let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
                    unreachable!()
                };
                let hw = HexagonCore::new(isa, 1).unwrap().hardware(0).unwrap();
                assert_eq!(
                    hw.vtcm_range(),
                    Some(u64::from(base)..u64::from(base + size))
                );
                h.hardware = Some(hw);
                let mut mem = FlatMemory::with_base(address.into(), 4);
                for (i, &word) in code.iter().enumerate() {
                    let f = function_at(&[word], level, isa, i as u64 * 4);
                    let result = SmirInterpreter::new().execute_block(
                        &mut ctx,
                        &mut mem,
                        f.entry_block().unwrap(),
                    );
                    assert!(
                        matches!(result, BlockResult::Exit(ExitReason::Halt)),
                        "{result:?}"
                    );
                }
                let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                    unreachable!()
                };
                assert_eq!(&h.r[2..4], &[word; 2]);
                let mut observed = [0; 4];
                mem.read(address.into(), &mut observed).unwrap();
                assert_eq!(observed, word.to_le_bytes());
            }
        }
    }
}

#[test]
fn supplying_a_complete_bank_preserves_its_contents_and_partial_overlap_is_rejected() {
    for (isa, base, size, _) in PROFILES {
        let memory = |len| {
            Arc::new(
                GuestMemoryMmap::from_ranges(&[
                    (GuestAddress(0), 0x1000),
                    (GuestAddress(base.into()), len),
                ])
                .unwrap(),
            )
        };
        let core = HexagonCore::new(isa, 1).unwrap();
        assert!(core.vcpu(0, memory(4096), Endianness::Little).is_err());
        let ram = memory(size as usize);
        ram.write_slice(&LOAD.to_le_bytes(), GuestAddress(0))
            .unwrap();
        ram.write_slice(&WORD.to_le_bytes(), GuestAddress(base.into()))
            .unwrap();
        let mut initial = HexagonRegisters::default();
        initial.r[8] = base;
        let mut cpu = core.vcpu(0, ram, Endianness::Little).unwrap();
        cpu.set_state(&CpuState::hexagon(initial)).unwrap();
        step(&mut cpu, None);
        assert_eq!(regs(&cpu).r[2], WORD);
    }
}

#[test]
fn the_core_shares_one_sparse_bank_across_threads_without_replacing_low_ram() {
    const EVB: u32 = 0x6701_c010; // evb=r1
    const START: u32 = 0x6464_c020; // start(r4)
    for (isa, base, size, _) in PROFILES {
        for level in [
            None,
            Some(OptLevel::O0),
            Some(OptLevel::O1),
            Some(OptLevel::O2),
        ] {
            let code = [EVB, STORE, START, LOAD];
            let ram = image(&code, Endianness::Little);
            ram.write_slice(&LOAD.to_le_bytes(), GuestAddress(0x100))
                .unwrap();
            ram.write_slice(&STORE.to_le_bytes(), GuestAddress(0x104))
                .unwrap();
            let core = HexagonCore::new(isa, 2).unwrap();
            let mut a = core.vcpu(0, ram.clone(), Endianness::Little).unwrap();
            let mut b = core.vcpu(1, ram.clone(), Endianness::Little).unwrap();
            let mut initial = HexagonRegisters::default();
            initial.r[1] = 0x100;
            initial.r[4] = 2;
            initial.r[7] = WORD;
            initial.r[8] = base + size - 4;
            a.set_state(&CpuState::hexagon(initial.clone())).unwrap();
            initial.r[7] = !WORD;
            b.set_state(&CpuState::hexagon(initial)).unwrap();
            for _ in 0..3 {
                step(&mut a, level);
            }
            step(&mut b, level);
            assert_eq!(regs(&b).r[2], WORD);
            step(&mut b, level);
            step(&mut a, level);
            assert_eq!(regs(&a).r[2], !WORD);
            assert_eq!(ram.read_obj::<u32>(GuestAddress(0)).unwrap().to_le(), EVB);
        }
    }
}

mod access;
mod copy;
