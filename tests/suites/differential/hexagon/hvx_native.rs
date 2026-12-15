//! Execute the exact words used by the HVX register oracle. Count a
//! fragment as native only if every one of its packets was executed there.
use super::*;

#[derive(Default)]
pub(super) struct Coverage {
    total: u64,
    native: [u64; 3],
}

fn required(group: &str, label: &str) -> bool {
    matches!(
        group,
        "hvx_addsub"
            | "hvx_logical"
            | "hvx_sat"
            | "hvx_bitcount"
            | "hvx_minmax"
            | "hvx_lane_widths"
            | "hvx_conditional"
    ) || matches!(
        label,
        "vmpyih"
            | "vmpyih_acc"
            | "vaddclbh"
            | "vaddclbw"
            | "vsubuwsat"
            | "vassign"
            | "vcombine"
            | "vnot"
            | "vcmov"
            | "vncmov"
            | "vccombine"
            | "vnccombine"
    ) || (group == "hvx_addsub_dv" && label.ends_with("_dv"))
}

impl Coverage {
    pub(super) fn check(
        &mut self,
        group: &str,
        label: &str,
        words: &[u32],
        input: &Case,
        expected: &Out,
    ) {
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        {
            use rax::smir::optimize::OptLevel;
            let enabled = std::env::var_os("RAX_NO_JIT").is_none();
            let ram = Arc::new(
                GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(CODE_ADDR.into()), 4096)])
                    .unwrap(),
            );
            for (i, word) in words.iter().enumerate() {
                ram.write_obj(
                    word.to_le(),
                    GuestAddress(u64::from(CODE_ADDR) + 4 * i as u64),
                )
                .unwrap();
            }
            let mut initial = HexagonRegisters::default();
            initial.set_pc(CODE_ADDR);
            initial.r.copy_from_slice(&input.st[..NREG]);
            initial.p = input.st[I_PRED].to_le_bytes();
            initial.c[8] = input.st[I_USR];
            initial.v = input.v;
            let state = CpuState::hexagon(initial);
            self.total += 1;
            for (i, level) in [OptLevel::O0, OptLevel::O1, OptLevel::O2]
                .into_iter()
                .enumerate()
            {
                let detail = || format!("{group}/{label} {level:?} {words:08x?}");
                let mut cpu = HexagonVcpu::new(0, ram.clone(), HexagonIsa::V69, Endianness::Little);
                cpu.set_state(&state).unwrap();
                let end = u64::from(CODE_ADDR) + 4 * words.len() as u64;
                let mut steps = 0;
                while cpu.current_pc() != end {
                    let pc = cpu.current_pc();
                    assert!((u64::from(CODE_ADDR)..end).contains(&pc), "{}", detail());
                    assert!(cpu.step_jit(level).unwrap().is_none(), "{}", detail());
                    assert!(cpu.current_pc() > pc, "{}", detail());
                    steps += 1;
                }
                assert!(steps > 0);
                let actual = cpu.jit_stats().native_packets;
                if !enabled || required(group, label) {
                    assert_eq!(actual, if enabled { steps } else { 0 }, "{}", detail());
                }
                self.native[i] += u64::from(actual == steps);
                let CpuState::Hexagon(after) = cpu.get_state().unwrap() else {
                    unreachable!()
                };
                let regs = &after.regs;
                for v in 0..VREGS {
                    assert_eq!(regs.v[v], expected.v[v], "{} V{v}", detail());
                }
                assert_eq!(&regs.r, &expected.st[..NREG], "{} GPRs", detail());
                assert_eq!(
                    u32::from_le_bytes(regs.p),
                    expected.st[I_PRED],
                    "{} P3:0",
                    detail()
                );
                assert_eq!(regs.usr(), expected.st[I_USR], "{} USR", detail());
            }
        }
    }

    pub(super) fn report(&self, name: &str, reversed: bool) {
        if self.total != 0 {
            eprintln!(
                "Hexagon native HVX {name} reversed={reversed}: {:?} of {} fragments per level",
                self.native, self.total
            );
        }
    }
}

/// Widths and rounding forms absent from the original mixed-family sets.
/// Use nonzero destinations and alias the first source on selected forms.
#[test]
fn diff_hvx_lane_widths_and_rounding() {
    run_family(
        "hvx_lane_widths",
        &[
            ("lvsplatw", "{ v31 = vsplat(r5) }"),
            ("lvsplatb", "{ v29.b = vsplat(r3) }"),
            ("lvsplath", "{ v27.h = vsplat(r4) }"),
            ("vabsb", "{ v7.b = vabs(v7.b) }"),
            ("vabsb_sat", "{ v7.b = vabs(v9.b):sat }"),
            ("vabsdiffuh", "{ v7.uh = vabsdiff(v3.uh,v7.uh) }"),
            ("vabsdiffw", "{ v7.uw = vabsdiff(v3.w,v8.w) }"),
            ("vabsh_sat", "{ v7.h = vabs(v3.h):sat }"),
            ("vabsw", "{ v7.w = vabs(v7.w) }"),
            ("vadduwsat", "{ v7.uw = vadd(v3.uw,v9.uw):sat }"),
            ("vavgb", "{ v7.b = vavg(v7.b,v9.b) }"),
            ("vavgbrnd", "{ v7.b = vavg(v3.b,v9.b):rnd }"),
            ("vavgubrnd", "{ v7.ub = vavg(v3.ub,v9.ub):rnd }"),
            ("vavguh", "{ v7.uh = vavg(v3.uh,v9.uh) }"),
            ("vavguhrnd", "{ v7.uh = vavg(v3.uh,v9.uh):rnd }"),
            ("vavguw", "{ v7.uw = vavg(v3.uw,v9.uw) }"),
            ("vavguwrnd", "{ v7.uw = vavg(v3.uw,v7.uw):rnd }"),
            ("vavgw", "{ v7.w = vavg(v3.w,v9.w) }"),
            ("vavgwrnd", "{ v7.w = vavg(v3.w,v9.w):rnd }"),
            ("vmaxb", "{ v7.b = vmax(v3.b,v9.b) }"),
            ("vmaxuh", "{ v7.uh = vmax(v3.uh,v9.uh) }"),
            ("vmaxw", "{ v7.w = vmax(v3.w,v9.w) }"),
            ("vminb", "{ v7.b = vmin(v3.b,v9.b) }"),
            ("vminh", "{ v7.h = vmin(v3.h,v9.h) }"),
            ("vminub", "{ v7.ub = vmin(v3.ub,v9.ub) }"),
            ("vminuh", "{ v7.uh = vmin(v3.uh,v9.uh) }"),
            ("vnavgb", "{ v7.b = vnavg(v3.b,v9.b) }"),
            ("vnavgub", "{ v7.b = vnavg(v3.ub,v9.ub) }"),
            ("vnavgw", "{ v7.w = vnavg(v3.w,v9.w) }"),
            ("vsubuhsat", "{ v7.uh = vsub(v3.uh,v9.uh):sat }"),
            ("vsubwsat", "{ v7.w = vsub(v3.w,v9.w):sat }"),
        ],
        16,
        0x71a1,
    );
}
