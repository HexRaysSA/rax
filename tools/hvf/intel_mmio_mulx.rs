//! Two-register MULX retirement after one Intel HVF device read.
use super::*;

const FLAGS: u64 = 0x8d7;
const SEED: u64 = 0x1234_5678_9abc_def0;

fn observation(cpu: &dyn VCpu) -> [u64; 6] {
    let regs = state(cpu).regs;
    [regs.rax, regs.rcx, regs.rdx, regs.rdi, regs.r8, regs.r9]
}

fn trial(code: &[u8], source: &[u8], factor: u64, expected: [u64; 6], restore: bool) -> [u64; 6] {
    let (mut vm, mut cpu) = machine(&guest_memory(code));
    let mut initial = state(cpu.as_ref());
    initial.regs.rax = SEED;
    initial.regs.rcx = SEED;
    initial.regs.rdx = factor;
    initial.regs.r8 = SEED;
    initial.regs.r9 = SEED;
    initial.regs.rflags = FLAGS;
    cpu.set_state(&CpuState::X86_64(initial)).unwrap();
    let check_pending = |cpu: &mut dyn VCpu| {
        let exit = event(cpu);
        assert!(
            matches!(exit, VcpuExit::MmioRead { addr: MMIO, size }
                if usize::from(size) == source.len()),
            "unexpected MULX exit: {exit:?}"
        );
        assert!(cpu.io_completion_result().is_err());
    };
    check_pending(cpu.as_mut());
    if restore {
        let boundary = vm.checkpoint_boundary().unwrap();
        let (saved, private) = cpu.capture_checkpoint_record(&boundary, None).unwrap();
        assert_eq!(saved.state.pc(), CODE);
        drop(boundary);
        drop(cpu);
        drop(vm);
        (vm, cpu) = machine(&guest_memory(code));
        cpu.restore_checkpoint_context(&saved.state, &saved.emulator, private.as_ref())
            .unwrap();
    }
    check_pending(cpu.as_mut());
    cpu.complete_io_in(source);
    cpu.io_completion_result().unwrap();
    let retired = state(cpu.as_ref()).regs;
    assert_eq!(retired.rip, CODE + code.len() as u64);
    assert_eq!(retired.rflags, FLAGS);
    let result = observation(cpu.as_ref());
    assert_eq!(result, expected);
    assert!(matches!(event(cpu.as_mut()), VcpuExit::Hlt));
    assert_eq!(observation(cpu.as_ref()), result);
    assert_eq!(state(cpu.as_ref()).regs.rflags, FLAGS);
    drop(cpu);
    drop(vm);
    result
}

pub(super) fn run(output: &Path) {
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(output)
        .unwrap();
    let mut case = 0;
    for width in [4, 8] {
        let mask = u64::MAX >> (64 - 8 * width);
        let source = (mask - 1).to_le_bytes();
        let factor = u64::MAX;
        for (name, vex, pp, modrm, high, low) in [
            ("separate", 0xe2, 0x73, 0x07, 0, 1),
            ("aliased-destinations", 0xe2, 0x7b, 0x07, 0, 0),
            ("low-overwrites-factor", 0xe2, 0x6b, 0x07, 0, 2),
            ("high-overwrites-factor", 0xe2, 0x73, 0x17, 2, 1),
            ("high-overwrites-address", 0xe2, 0x73, 0x3f, 3, 1),
            ("extended-destinations", 0x62, 0x33, 0x07, 4, 5),
        ] {
            let vex_w = if width == 8 { 0x80 } else { 0 };
            let code = [0xc4, vex, pp | vex_w, 0xf6, modrm];
            let mut expected = [SEED, SEED, factor, MMIO, SEED, SEED];
            expected[low] = 2;
            expected[high] = mask - 2;
            for restored in [false, true] {
                let values = trial(&code, &source[..width], factor, expected, restored);
                writeln!(file, "{{\"case\":{case},\"name\":\"{name}\",\"width\":{width},\"restored\":{restored},\"registers\":{values:?},\"flags\":{FLAGS},\"passed\":true}}").unwrap();
                case += 1;
            }
        }
    }
    assert_eq!(case, 24);
    println!("{{\"cases\":{case},\"failed\":0,\"guest_execution_performed\":true}}");
}
