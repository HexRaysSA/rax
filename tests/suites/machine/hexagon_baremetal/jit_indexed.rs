//! V69 HVX §§3.3, 3.8, 4.3. Test fault priority, cancellation and
//! aliases on the public CPU path with the actual native cache enabled.
use super::*;

const GATHER: u32 = 0x2f04_4001; // Vtmp.w=vgather(R4,M0,V1.w).w
const STORE: u32 = 0x2826_c022; // VMEM(R6+#0)=Vtmp.new
const SCATTER: u32 = 0x2f24_c102; // vscatter(R4,M0,V1.w).w=V2
const ADD: u32 = 0x2f24_c182; // vscatter(R4,M0,V1.w).w+=V2

#[test]
fn indexed_region_fault_cancels_the_packet_and_unpaired_gather_ignores_it() {
    for level in [O0, O1, O2] {
        for words in [
            &[0x7800_4038, GATHER, STORE][..], // R24=#1, gather and store
            &[0xa181_4200, SCATTER],           // memw(R1)=R2, scatter
            &[0xa181_4200, ADD],
            &[0x7800_4038, 0x2f84_c102], // Q0-masked scatter, no active byte
            &[GATHER | 0x8000],
        ] {
            let (mut cpu, ram, mut entry) = machine(words[0], 0x2000, 0x1000, Endianness::Little);
            for (i, &word) in words.iter().enumerate() {
                put(&ram, 0x1000 + i as u64 * 4, word, Endianness::Little);
            }
            entry.r[24] = 0x1122_3344;
            entry.r[6] = 0x2000;
            entry.q[0] = [0; 4];
            for (i, (base, modifier)) in
                [(0x2000, 0x8000_0000), (0xffff_fffd, 7), (0x2000, u32::MAX)]
                    .into_iter()
                    .enumerate()
            {
                entry.r[4] = base;
                entry.c[6] = modifier;
                cpu.set_state(&CpuState::hexagon(entry.clone())).unwrap();
                let exit = cpu.step_jit(level).unwrap();
                if words.len() == 1 {
                    assert!(exit.is_none());
                    assert_eq!(cpu.current_pc(), 0x1004);
                } else {
                    assert!(
                        matches!(exit, Some(VcpuExit::Exception(0x26))),
                        "{words:08x?} {exit:?}"
                    );
                    same(&entry, &regs(&cpu));
                    assert_eq!(cpu.instruction_count(), 0);
                }
                assert_eq!(
                    ram.read_obj::<u32>(GuestAddress(0x2000)).unwrap(),
                    0xa5a5_a5a5
                );
                native(&cpu, i as u64 + 1);
            }
        }
        // Slot 1 is misaligned and must fault before the invalid region in slot 0.
        let (mut cpu, ram, mut entry) = machine(0xa181_4200, 0x2001, 0x1000, Endianness::Little);
        put(&ram, 0x1004, SCATTER, Endianness::Little);
        entry.c[6] = u32::MAX;
        cpu.set_state(&CpuState::hexagon(entry.clone())).unwrap();
        assert!(matches!(
            cpu.step_jit(level),
            Err(Error::AlignmentFault {
                address: 0x2001,
                ..
            })
        ));
        same(&entry, &regs(&cpu));
        native(&cpu, 0);
    }
}

#[test]
fn indexed_fault_discards_earlier_lanes_and_a_retry_uses_the_new_offsets() {
    for endian in [Endianness::Little, Endianness::Big] {
        for level in [O0, O1, O2] {
            for word in [SCATTER, ADD] {
                let (mut cpu, ram, mut entry) = machine(0x7800_4038, 0, 0x1000, endian);
                put(&ram, 0x1004, word, endian);
                entry.r[4] = 0x3ffc;
                entry.r[24] = 0x77;
                entry.c[6] = 7;
                entry.v[1].fill(u32::MAX);
                entry.v[1][0] = 0;
                entry.v[1][31] = 4;
                entry.v[2][0] = 0x1020_3040;
                let addr = GuestAddress(0x3ffc);
                ram.write_obj(0xffff_ffffu32, addr).unwrap();
                cpu.set_state(&CpuState::hexagon(entry.clone())).unwrap();
                assert!(cpu.step_jit(level).is_err());
                assert_eq!(ram.read_obj::<u32>(addr).unwrap(), u32::MAX);
                same(&regs(&cpu), &entry);
                assert_eq!(cpu.instruction_count(), 0);
                entry.v[1][31] = 8; // Outside region, dropped without an access
                cpu.set_state(&CpuState::hexagon(entry)).unwrap();
                assert!(cpu.step_jit(level).unwrap().is_none());
                let expected = 0x1020_3040u32 - u32::from(word == ADD);
                assert_eq!(u32::from_le(ram.read_obj::<u32>(addr).unwrap()), expected);
                assert_eq!(regs(&cpu).r[24], 1);
                assert_eq!(cpu.instruction_count(), 1);
                native(&cpu, 1);
                if std::env::var_os("RAX_NO_JIT").is_none() {
                    let stats = cpu.jit_stats();
                    assert_eq!(
                        (stats.compilations, stats.cache_hits, stats.fallbacks),
                        (1, 1, 0)
                    );
                }
            }
        }
    }
}

#[test]
fn scatter_add_commits_against_live_shared_memory_on_both_hosts() {
    // All halfword or word lanes contend for the same location. The low
    // offset bits must be cleared before testing the end of the region.
    const VISITS: u32 = 20;
    for (word, width) in [(ADD, 4u32), (0x2f24_c1a2, 2)] {
        for level in [O0, O1, O2] {
            let (mut a, ram, mut entry) = machine(word, 0, 0x1000, Endianness::Big);
            let mut b = HexagonVcpu::new(1, ram.clone(), V68, Endianness::Big);
            let address = GuestAddress(0x2000);
            ram.write_slice(&[0xff; 8], address).unwrap();
            entry.r[4] = 0x2001;
            entry.c[6] = width - 1;
            entry.v[1].fill(if width == 4 { 3 } else { 0x0001_0001 });
            entry.v[2].fill(if width == 4 { 1 } else { 0x0001_0001 });
            let gate = std::sync::Barrier::new(2);
            std::thread::scope(|scope| {
                for cpu in [&mut a, &mut b] {
                    let state = CpuState::hexagon(entry.clone());
                    let gate = &gate;
                    scope.spawn(move || {
                        gate.wait();
                        for _ in 0..VISITS {
                            cpu.set_state(&state).unwrap();
                            assert!(cpu.step_jit(level).unwrap().is_none());
                        }
                        native(cpu, VISITS.into());
                    });
                }
            });
            let expected = 2 * VISITS * (128 / width) - 1;
            let mut data = [0; 8];
            ram.read_slice(&mut data, address).unwrap();
            assert_eq!(
                data[..width as usize],
                expected.to_le_bytes()[..width as usize]
            );
            assert_eq!(data[width as usize..], [0xff; 8][width as usize..]);
        }
    }
}
