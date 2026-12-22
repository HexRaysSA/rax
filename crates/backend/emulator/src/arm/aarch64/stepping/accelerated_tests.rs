//! The wall-clock vCPU loop, which runs native code for a whole budget.
use super::*;
use rax_contracts::{RetirementStop, VCpu};
use rax_memory::access::MemAccess;
use vm_memory::Bytes;

const ENTRY: u64 = 0x100;
const DATA: u64 = 0x2000;

fn machine(program: &[u32]) -> Aarch64Vcpu {
    let memory = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x4000)]).unwrap());
    let bytes: Vec<_> = program.iter().flat_map(|word| word.to_le_bytes()).collect();
    memory.write_slice(&bytes, GuestAddress(ENTRY)).unwrap();
    let mut cpu = Aarch64Vcpu::new(0, memory);
    let CpuState::Aarch64(mut state) = cpu.get_state().unwrap() else {
        panic!("not an AArch64 state");
    };
    state.regs.pc = ENTRY;
    state.regs.pstate = 5 | (15 << 6);
    state.regs.x[1] = DATA;
    cpu.set_state(&CpuState::Aarch64(state)).unwrap();
    cpu
}

#[track_caller]
fn run(cpu: &mut Aarch64Vcpu, budget: u64) {
    let result = cpu.run_retirement_budget(budget).unwrap();
    assert!(
        matches!(result.stop, RetirementStop::BudgetExhausted),
        "budget {budget}: {result:?}"
    );
    assert_eq!(result.retired, budget);
}

#[test]
fn every_budget_ends_at_its_exact_instruction() {
    // The loop has one instruction that only the interpreter can run.
    let mut cpu = machine(&[
        0x9100_0400, // add x0, x0, #1
        0xd538_4108, // mrs x8, sp_el0
        0x9100_0400, // add x0, x0, #1
        0x17ff_fffd, // b .-12
    ]);
    let mut total = 0;
    for budget in [1, 2, 3, 5, 64, 1000, 4095, 4096, 4097, 32_768] {
        for _ in 0..5 {
            run(&mut cpu, budget);
            total += budget;
            assert_eq!(cpu.instruction_count(), total, "budget {budget}");
            assert_eq!(cpu.current_pc(), ENTRY + 4 * (total % 4), "after {total}");
            let sum = total / 4 * 2 + [0, 1, 1, 2][(total % 4) as usize];
            assert_eq!(cpu.cpu.get_gpr(0), sum, "after {total}");
        }
    }
    assert!(cpu.cpu.bounded_native_runs() > 0, "native code ran");
}

#[test]
fn recording_sees_a_store_to_a_cached_page() {
    let mut cpu = machine(&[
        0xf900_0020, // str x0, [x1]
        0x9100_0400, // add x0, x0, #1
        0x17ff_fffe, // b .-8
    ]);
    run(&mut cpu, 3000);
    assert!(cpu.cpu.bounded_native_runs() > 0, "native code ran");
    cpu.set_mem_recording(true);
    run(&mut cpu, 3);
    let mut records = Vec::new();
    cpu.drain_mem_records(&mut records);
    let accesses: Vec<_> = records
        .iter()
        .map(|record| (record.access, record.addr, record.value))
        .collect();
    // Records of instruction fetches have no value.
    assert_eq!(
        accesses,
        [
            (MemAccess::Exec, ENTRY, 0),
            (MemAccess::Write, DATA, 1000),
            (MemAccess::Exec, ENTRY + 4, 0),
            (MemAccess::Exec, ENTRY + 8, 0),
        ]
    );
}
