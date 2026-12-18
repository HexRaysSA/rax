//! Run MXCSR transfers against guest RAM and an Intel HVF MMIO exit.
use super::*;

const DATA: u64 = 0xa000;
const OUTPUT: u64 = 0xa010;
const HANDLER: u64 = 0xb000;
const IDT: u64 = 0xc000;
const TRANSFER: u64 = CODE + 3; // After the initial LDMXCSR [RSI].
const INITIAL: u32 = 0x3f80;
const VALID: u32 = 0x5f80;
const RESERVED: u32 = 0x8000_1f80;
const GUARD: u64 = 0xabcd_1234_0000_0000;

#[derive(Clone, Copy, Debug)]
enum Restore {
    None,
    TransferPending,
    FaultQueued,
}

#[derive(Debug, PartialEq, Eq)]
struct Observation {
    mxcsr: u32,
    written: Option<u32>,
    fault_rip: u64,
    error_code: u64,
}

fn recreate(
    memory: &GuestMemoryWrapper,
    vm: Box<dyn Vm>,
    cpu: Box<dyn VCpu>,
) -> (Box<dyn Vm>, Box<dyn VCpu>) {
    let boundary = vm.checkpoint_boundary().unwrap();
    let (saved, private) = cpu.capture_checkpoint_record(&boundary, None).unwrap();
    assert_eq!(saved.state.pc(), TRANSFER);
    let private = private.expect("private MXCSR frontier");
    drop(boundary);
    drop(cpu);
    drop(vm);
    let (vm, mut cpu) = machine(memory);
    cpu.restore_checkpoint_context(&saved.state, &saved.emulator, Some(&private))
        .unwrap();
    (vm, cpu)
}

fn observe(
    transfer: &[u8],
    vex: bool,
    store: bool,
    value: u32,
    device: bool,
    restore: Restore,
) -> Observation {
    let code = [&[0x0f, 0xae, 0x16][..], transfer, &[0x0f, 0xae, 0x1e]].concat();
    let memory = guest_memory(&code);
    word(&memory, DATA, GUARD | u64::from(value));
    word(&memory, OUTPUT, GUARD | u64::from(INITIAL));
    for (vector, handler, code) in [
        (1, HANDLER + 16, &[0xf4][..]),               // Unexpected #DB.
        (13, HANDLER, &[0x0f, 0xae, 0x1e, 0xf4][..]), // STMXCSR [RSI]; HLT.
    ] {
        word(
            &memory,
            IDT + vector * 16,
            handler | (8 << 16) | (0x8e << 40),
        );
        word(&memory, IDT + vector * 16 + 8, 0);
        memory
            .memory()
            .write_slice(code, GuestAddress(handler))
            .unwrap();
    }
    let (mut vm, mut cpu) = machine(&memory);
    if vex {
        xmm::enable_guest_avx(&memory, cpu.as_mut());
    }
    let fault = !store && value == RESERVED;
    let address = if device { MMIO } else { DATA };
    let mut before = state(cpu.as_ref());
    before.regs.rip = CODE;
    before.regs.rsi = OUTPUT;
    before.regs.rdi = address;
    before.regs.rflags = 0x202;
    before.sregs.idt.base = IDT;
    before.sregs.idt.limit = 14 * 16 - 1;
    if fault {
        before.sregs.dr0 = address;
        before.sregs.dr7 = 0x30401; // Local read/write watch, one byte.
    }
    before.regs.xmm[0] = [0x1122_3344_5566_7788, 0x0123_4567_89ab_cdef];
    if vex {
        before.regs.ymm_high[0] = [0x89ab_cdef_0123_4567, 0x8877_6655_4433_2211];
    }
    cpu.set_state(&CpuState::X86_64(before.clone())).unwrap();

    let mut written = None;
    if device {
        let transfer_exit = |vm: &dyn Vm, cpu: &mut dyn VCpu| {
            let exit = event(cpu);
            if store {
                assert!(
                    matches!(exit, VcpuExit::MmioWrite { addr: MMIO, ref data }
                    if data == &INITIAL.to_le_bytes()),
                    "{exit:?}"
                );
            } else {
                assert!(
                    matches!(
                        exit,
                        VcpuExit::MmioRead {
                            addr: MMIO,
                            size: 4
                        }
                    ),
                    "{exit:?}"
                );
            }
            // Live public-state reads are fenced while the transfer is pending.
            let boundary = vm.checkpoint_boundary().unwrap();
            let (saved, _) = cpu.capture_checkpoint_record(&boundary, None).unwrap();
            assert_eq!(saved.state.pc(), TRANSFER);
        };
        transfer_exit(vm.as_ref(), cpu.as_mut());
        if matches!(restore, Restore::TransferPending) {
            (vm, cpu) = recreate(&memory, vm, cpu);
            transfer_exit(vm.as_ref(), cpu.as_mut());
        }
        if store {
            written = Some(INITIAL);
            cpu.complete_io_out().unwrap();
        } else {
            cpu.complete_io_in(&value.to_le_bytes());
        }
        cpu.io_completion_result().unwrap();
        if fault {
            assert_eq!(state(cpu.as_ref()).regs.rip, TRANSFER);
            if matches!(restore, Restore::FaultQueued) {
                (vm, cpu) = recreate(&memory, vm, cpu);
            }
            assert!(!cpu.inject_interrupt(0x31).unwrap());
            assert!(!cpu.inject_nmi().unwrap());
        }
    }
    let exit = event(cpu.as_mut());
    assert!(matches!(exit, VcpuExit::Hlt), "{exit:?}");
    let after = state(cpu.as_ref());
    let cell = read_word(&memory, OUTPUT);
    assert_eq!(cell >> 32, GUARD >> 32);
    assert_eq!(after.regs.xmm[0], before.regs.xmm[0]);
    assert_eq!(after.regs.ymm_high[0], before.regs.ymm_high[0]);
    if !device && store {
        let data = read_word(&memory, DATA);
        assert_eq!(data >> 32, GUARD >> 32);
        written = Some(data as u32);
    }
    let (error_code, fault_rip) = if fault {
        assert_eq!(after.regs.rip, HANDLER + 4);
        assert_eq!(after.regs.r10, 0);
        (
            read_word(&memory, after.regs.rsp),
            read_word(&memory, after.regs.rsp + 8),
        )
    } else {
        assert_eq!(after.regs.r10, MARKER);
        (0, 0)
    };
    Observation {
        mxcsr: cell as u32,
        written,
        fault_rip,
        error_code,
    }
}

pub(super) fn run(output: &Path) {
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(output)
        .unwrap();
    let mut case = 0;
    for vex in [false, true] {
        for (kind, store, value) in [
            ("load", false, VALID),
            ("reserved", false, RESERVED),
            ("store", true, 0x1234),
        ] {
            let tail = [0xae, if store { 0x1f } else { 0x17 }];
            let prefix = if vex { &[0xc5, 0xf8][..] } else { &[0x0f] };
            let transfer = [prefix, &tail].concat();
            let reference = observe(&transfer, vex, store, value, false, Restore::None);
            let expected = Observation {
                mxcsr: if kind == "load" { VALID } else { INITIAL },
                written: store.then_some(INITIAL),
                fault_rip: if kind == "reserved" { TRANSFER } else { 0 },
                error_code: 0,
            };
            assert_eq!(reference, expected);
            let phases = [
                Restore::None,
                Restore::TransferPending,
                Restore::FaultQueued,
            ];
            for &restore in &phases[..if kind == "reserved" { 3 } else { 2 }] {
                let observed = observe(&transfer, vex, store, value, true, restore);
                assert_eq!(observed, reference, "{kind} {vex} {restore:?}");
                writeln!(file,
                    "{{\"case\":{case},\"name\":\"mxcsr\",\"kind\":\"{kind}\",\"vex\":{vex},\"restore\":\"{restore:?}\",\"mxcsr\":{},\"fault_rip\":{},\"error_code\":{},\"passed\":true}}",
                    observed.mxcsr, observed.fault_rip, observed.error_code,
                ).unwrap();
                case += 1;
            }
        }
    }
    assert_eq!(case, 14);
    println!("{{\"cases\":{case},\"failed\":0,\"guest_execution_performed\":true}}");
}
