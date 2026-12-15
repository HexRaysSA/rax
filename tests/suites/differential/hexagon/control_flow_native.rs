//! Compare each packet boundary within the reconverging oracle fragments.
//! The appended trap0 is a harness sentinel, outside the tested fragment.
use super::*;
use rax::smir::optimize::OptLevel;

fn regs(cpu: &HexagonVcpu) -> HexagonRegisters {
    let CpuState::Hexagon(state) = cpu.get_state().unwrap() else {
        unreachable!()
    };
    state.regs
}

pub(super) fn check(
    name: &str,
    blobs: &[Vec<u32>],
    batch: &[(String, String, Vec<u32>, HexState)],
    n_inputs: usize,
) {
    let levels = [OptLevel::O0, OptLevel::O1, OptLevel::O2];
    let enabled = std::env::var_os("RAX_NO_JIT").is_none();
    let mut total = 0u64;
    let mut counts = [0u64; 3];
    for (words, cases) in blobs.iter().zip(batch.chunks_exact(n_inputs)) {
        let ram = Arc::new(
            GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(u64::from(CODE_ADDR)), 4096)])
                .unwrap(),
        );
        for (i, w) in words.iter().enumerate() {
            ram.write_obj(w.to_le(), GuestAddress(u64::from(CODE_ADDR) + 4 * i as u64))
                .unwrap();
        }
        let end = CODE_ADDR + 4 * words.len() as u32;
        let make = || HexagonVcpu::new(0, ram.clone(), HexagonIsa::V68, Endianness::Little);
        let mut direct = make();
        let mut native = levels.map(|_| make());
        for (label, _, _, state) in cases {
            let before = CpuState::hexagon(rax_regs_from_state(state));
            direct.set_state(&before).unwrap();
            for cpu in &mut native {
                cpu.set_state(&before).unwrap();
            }
            let mut visits = 0;
            while direct.current_pc() != u64::from(end) {
                let pc = direct.current_pc();
                assert!(
                    (u64::from(CODE_ADDR)..u64::from(end)).contains(&pc),
                    "{name}/{label} pc={pc:#x}"
                );
                visits += 1;
                assert!(visits <= 100_000, "{name}/{label} pc={pc:#x}");
                assert!(direct.step_insn().unwrap().is_none());
                let expected = regs(&direct);
                total += 1;
                for (level, cpu) in levels.into_iter().zip(&mut native) {
                    let detail = || format!("{name}/{label} {level:?} pc={pc:#x} {words:08x?}");
                    let issued = cpu.jit_stats().native_packets;
                    assert!(cpu.step_jit(level).unwrap().is_none(), "{}", detail());
                    assert_eq!(
                        cpu.jit_stats().native_packets - issued,
                        u64::from(enabled),
                        "{}",
                        detail()
                    );
                    let actual = regs(cpu);
                    assert_eq!(actual.c, expected.c, "{}", detail());
                    assert_eq!(actual.r, expected.r, "{}", detail());
                    assert_eq!(actual.p, expected.p, "{}", detail());
                    assert_eq!(
                        cpu.instruction_count(),
                        direct.instruction_count(),
                        "{}",
                        detail()
                    );
                }
            }
        }
        for (n, cpu) in counts.iter_mut().zip(native) {
            *n += cpu.jit_stats().native_packets;
        }
    }
    assert!(total > 0);
    assert_eq!(counts, [if enabled { total } else { 0 }; 3]);
    eprintln!("Hexagon native control flow {name}: {counts:?} of {total} packets per level");
}
