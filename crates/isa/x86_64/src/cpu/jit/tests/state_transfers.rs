//! Loops with XSAVES and XRSTORS, which a kernel executes at each change of the
//! process. Most programs use few of the components.

use vm_memory::{Bytes, GuestAddress};

use super::census::machine::Machine;
use super::mode_changes::{PROGRAM, assert_same, kernel_machine, restart, run_to_halt, write};
use super::*;

/// Places of the area: in one page, with its registers in the next page, and with
/// its header in the next page.
const AREAS: [u64; 3] = [0x21_0000, 0x21_0D40, 0x21_0E00];
/// Offset of the bitmap of the stored components.
const HEADER: u64 = 512;
const PASSES: u64 = 1000;
/// Components that a kernel with AVX-512 saves.
const COMPONENTS: u32 = 0x2E7;

/// XSAVES [RBX]
const SAVE: &[u8] = &[0x0F, 0xC7, 0x2B];
/// XRSTORS [RBX]
const RESTORE: &[u8] = &[0x0F, 0xC7, 0x1B];
/// XRSTORS [RBX]; PADDD XMM0, XMM1; XSAVES [RBX]
const SWITCH: &[u8] = &[0x0F, 0xC7, 0x1B, 0x66, 0x0F, 0xFE, 0xC1, 0x0F, 0xC7, 0x2B];

/// Registers that a program uses.
#[derive(Clone, Copy, Debug)]
enum Used {
    Nothing,
    Xmm,
    Ymm,
    /// The x87 registers and all vector and mask registers.
    Everything,
}

const STATES: [Used; 4] = [Used::Nothing, Used::Xmm, Used::Ymm, Used::Everything];

impl Used {
    /// Components whose state is not the initial one.
    fn components(self) -> u64 {
        match self {
            Self::Nothing => 0,
            Self::Xmm => 1 << 1,
            Self::Ymm => 1 << 1 | 1 << 2,
            Self::Everything => 0xE7,
        }
    }

    fn write_registers(self, cpu: &mut X86_64Vcpu) {
        let has = |component: u32| self.components() >> component & 1 != 0;
        let regs = &mut cpu.regs;
        let lanes: [(u32, &mut [u64]); 5] = [
            (1, regs.xmm.as_flattened_mut()),
            (2, regs.ymm_high.as_flattened_mut()),
            (5, &mut regs.k),
            (6, regs.zmm_high.as_flattened_mut()),
            (7, regs.zmm_ext.as_flattened_mut()),
        ];
        for (component, lanes) in lanes {
            for (index, lane) in (1..).zip(lanes) {
                *lane = if has(component) {
                    0x0102_0304_0506_0708 * index
                } else {
                    0
                };
            }
        }
        cpu.fpu.init();
        if has(0) {
            cpu.fpu.push(1.5);
        }
        cpu.pkru = 0;
    }
}

/// A loop with `body` at the area `area`, which already has the state.
fn machine(body: &[u8], used: Used, area: u64) -> Machine {
    let mut machine = kernel_machine();
    let distance = -(body.len() as i8) - 4;
    // DEC EDI; JNZ; HLT
    let end = [0xFF, 0xCF, 0x75, distance as u8, 0xF4];
    write(&machine, PROGRAM, &[SAVE, body, &end].concat());
    let cpu = &mut machine.cpu;
    (cpu.regs.rip, cpu.regs.rbx, cpu.regs.rdi) = (PROGRAM, area, PASSES);
    (cpu.regs.rax, cpu.regs.rdx) = (COMPONENTS.into(), 0);
    cpu.xcr0 = COMPONENTS.into();
    used.write_registers(cpu);
    machine
}

fn area_of(machine: &Machine, address: u64) -> Vec<u8> {
    let mut area = vec![0; 0x1000];
    let address = GuestAddress(address);
    machine.memory.read_slice(&mut area, address).unwrap();
    area
}

#[test]
fn loops_with_state_transfers_have_the_results_of_single_steps() {
    for used in STATES {
        for area in AREAS {
            let name = format!("{used:?} at {area:#x}");
            let mut native = machine(SWITCH, used, area);
            let mut direct = machine(SWITCH, used, area);
            run_to_halt(&name, &mut native);
            while !direct.cpu.halted {
                direct.cpu.step().unwrap();
            }
            direct.cpu.materialize_flags();
            assert_same(&name, &native, &direct);
            assert_eq!(native.cpu.insn_count, direct.cpu.insn_count, "{name}");
            assert_eq!(native.cpu.regs.xmm, direct.cpu.regs.xmm, "{name}");
            assert_eq!(native.cpu.regs.zmm_ext, direct.cpu.regs.zmm_ext, "{name}");
            assert_eq!(area_of(&native, area), area_of(&direct, area), "{name}");
            let [low, ..] = area_of(&native, area + HEADER)[..] else {
                unreachable!("the header has a first byte");
            };
            assert_eq!(u64::from(low), used.components(), "{name}");
        }
    }
}

/// Time of one instruction in the fastest of several runs.
#[test]
#[ignore = "measurement"]
fn measure_state_transfers() {
    const RUNS: usize = 20;
    const COUNT: u64 = 200_000;
    for (instruction, body) in [("XSAVES", SAVE), ("XRSTORS", RESTORE)] {
        for used in STATES {
            for area in AREAS {
                let name = format!("{instruction} with {used:?} at {area:#x}");
                let build = move || machine(body, used, area);
                let mut machine = build();
                run_to_halt(&name, &mut machine);
                let times = (0..RUNS).map(|_| {
                    restart(&mut machine, &build);
                    machine.cpu.regs.rdi = COUNT;
                    let start = std::time::Instant::now();
                    run_to_halt(&name, &mut machine);
                    start.elapsed().as_nanos() as f64 / COUNT as f64
                });
                let nanoseconds = times.fold(f64::INFINITY, f64::min);
                println!("[transfer] {name}: {nanoseconds:.1} ns per pass");
            }
        }
    }
}
