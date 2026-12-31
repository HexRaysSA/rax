//! Native execution of every instruction compared with the interpreter.

use rax_model_riscv::{Insn, Op, Priv, RiscVExit, Xlen};
use rax_smir::optimize::OptLevel;

use super::walker::{
    CODE, DATA, Random, Sample, State, WINDOW, WINDOW_LEN, hart, instructions, place, seed_or,
};
use crate::cpu::RiscVCpu;
use crate::cpu::checkpoint::CoreContext;

const SEED: u64 = 0x5eed_0001;
const STATES: u64 = 6;

/// A native and an interpreting hart with the same memory.
struct Pair {
    native: RiscVCpu,
    direct: RiscVCpu,
    initial: CoreContext,
}

impl Pair {
    fn new(sample: &Sample) -> Self {
        let native = hart(sample.config, SEED);
        Self {
            initial: native.checkpoint_state(),
            direct: hart(sample.config, SEED),
            native,
        }
    }

    /// Write the instruction and drop the translations of earlier ones.
    fn place(&mut self, insn: &Insn) {
        place(&mut self.native, insn);
        place(&mut self.direct, insn);
    }

    fn prepare(&mut self, state: &State, privilege: Priv) {
        for cpu in [&mut self.native, &mut self.direct] {
            self.initial.clone().install_architectural(cpu);
            state.install(cpu);
            cpu.set_privilege(privilege);
            cpu.mepc = CODE + 0x40;
            cpu.sepc = CODE + 0x80;
            cpu.jvt = DATA;
            cpu.set_pc(CODE);
        }
    }

    fn window(cpu: &RiscVCpu) -> Vec<u8> {
        let mut bytes = vec![0; WINDOW_LEN];
        cpu.read_memory(WINDOW, &mut bytes).unwrap();
        bytes
    }

    /// Execute one step on both harts and describe the first difference.
    fn compare(&mut self, level: OptLevel) -> Result<RiscVExit, String> {
        let native_exit = self.native.run_jit(1, level);
        let direct_exit = self.direct.step();
        let native = self.native.checkpoint_state();
        let direct = self.direct.checkpoint_state();
        let (native_memory, direct_memory) =
            (Self::window(&self.native), Self::window(&self.direct));
        if native_memory != direct_memory {
            let offset = (0..WINDOW_LEN)
                .find(|&offset| native_memory[offset] != direct_memory[offset])
                .unwrap_or_default();
            // Later comparisons start from equal memory again.
            self.native.write_memory(WINDOW, &direct_memory).unwrap();
            return Err(format!(
                "memory at {:#x}: native {:#04x}, direct {:#04x}",
                WINDOW + offset as u64,
                native_memory[offset],
                direct_memory[offset]
            ));
        }
        if native_exit != direct_exit {
            return Err(format!(
                "exit: native {native_exit:x?}, direct {direct_exit:x?}"
            ));
        }
        if native != direct {
            let (native, direct) = (format!("{native:#x?}"), format!("{direct:#x?}"));
            let lines: Vec<_> = native
                .lines()
                .zip(direct.lines())
                .enumerate()
                .filter(|(_, (native, direct))| native != direct)
                .map(|(line, (native, direct))| format!("{line}: {native} / {direct}"))
                .collect();
            return Err(format!("state: {}", lines.join("; ")));
        }
        Ok(native_exit)
    }
}

fn compare_all(xlen: Xlen, level: OptLevel) {
    let seed = seed_or(SEED);
    let mut random = Random::new(seed);
    let mut retired = 0u64;
    let mut trapped = 0u64;
    let mut failures = Vec::new();
    let mut pairs: Vec<(Sample, Pair)> = Vec::new();
    for (name, samples) in instructions(xlen) {
        let mut failure = None;
        for sample in samples {
            let known = pairs
                .iter()
                .position(|(known, _)| known.config == sample.config);
            let index = known.unwrap_or_else(|| {
                pairs.push((*sample, Pair::new(sample)));
                pairs.len() - 1
            });
            let pair = &mut pairs[index].1;
            for case in 0..STATES {
                let wild = case % 2 == 1;
                let mut state = State::random(&mut random, wild);
                if case < 4 {
                    state = state.with_base(&mut random, &sample.insn);
                }
                let privilege = if case == 5 && sample.insn.op != Op::Wfi {
                    Priv::User
                } else {
                    Priv::Machine
                };
                pair.place(&sample.insn);
                // The second execution finds the translations of the first.
                for run in ["first", "second"] {
                    pair.prepare(&state, privilege);
                    match pair.compare(level) {
                        Ok(RiscVExit::Trap(_)) => trapped += 1,
                        Ok(_) => retired += 1,
                        Err(difference) => {
                            failure.get_or_insert_with(|| {
                                format!(
                                    "{name} {:#010x} {:?} case {case} {privilege:?} {run} run\n  \
                                     {difference}\n  rd={:#x} rs1={:#x} rs2={:#x} fcsr={:#x} \
                                     vl={} vtype={:#x} vstart={} vcsr={}",
                                    sample.insn.raw,
                                    sample.insn,
                                    state.x[usize::from(sample.insn.rd & 31)],
                                    state.x[usize::from(sample.insn.rs1 & 31)],
                                    state.x[usize::from(sample.insn.rs2 & 31)],
                                    state.fcsr,
                                    state.vl,
                                    state.vtype,
                                    state.vstart,
                                    state.vcsr,
                                )
                            });
                        }
                    }
                }
            }
        }
        failures.extend(failure);
    }
    println!("{xlen:?} {level:?} seed {seed:#x}:{retired} retired, {trapped} trapped");
    assert!(
        failures.is_empty(),
        "{} instructions differ on {xlen:?} at {level:?}, seed {seed:#x}:\n{}",
        failures.len(),
        failures.join("\n")
    );
    assert!(retired > trapped, "{retired} retired, {trapped} trapped");
}

#[test]
fn every_rv64_instruction_matches_direct_execution() {
    compare_all(Xlen::Rv64, OptLevel::O2);
}

#[test]
fn every_rv32_instruction_matches_direct_execution() {
    compare_all(Xlen::Rv32, OptLevel::O2);
}

#[test]
fn unoptimized_regions_match_direct_execution() {
    compare_all(Xlen::Rv64, OptLevel::O0);
    compare_all(Xlen::Rv32, OptLevel::O0);
}
