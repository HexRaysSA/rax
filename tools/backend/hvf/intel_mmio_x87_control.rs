//! Compare x87 control transfers through Intel HVF with the same RAM instructions.
use super::*;

const DATA: u64 = 0xa000;
const CONTROL: u64 = 0xa010;
const OUTPUT: u64 = 0xa020;
const HANDLER: u64 = 0xb000;
const IDT: u64 = 0xc000;
const GUARD: u64 = 0xabcd_9876_beef_0000;
const FWAIT: u8 = 0x9b;

#[derive(Clone, Copy, Debug)]
enum Operation {
    LoadControl,
    StoreControl,
    StoreStatus,
}

struct Case<'a> {
    name: &'static str,
    operation: Operation,
    operand: u16,
    setup: &'a [u8],
    control: u16,
    status: u16,
    pending_exception: bool,
}

#[derive(Debug, PartialEq, Eq)]
struct Observation {
    control: u16,
    status: u16,
    written: Option<u16>,
    fault_rip: u64,
    tags: u16,
    top: u8,
    stack: [[u8; 10]; 8],
}

fn observe(case: &Case<'_>, device: bool, restore: bool) -> Observation {
    let transfer = match case.operation {
        Operation::LoadControl => [0xd9, 0x2f],  // FLDCW [RDI].
        Operation::StoreControl => [0xd9, 0x3f], // FNSTCW [RDI].
        Operation::StoreStatus => [0xdd, 0x3f],  // FNSTSW [RDI].
    };
    let store = match case.operation {
        Operation::LoadControl => None,
        Operation::StoreControl => Some(case.control),
        Operation::StoreStatus => Some(case.status),
    };
    // FNSTCW [RDX]; FNSTSW [RDX+2]. These do not wait for an unmasked exception.
    let report = [0xd9, 0x3a, 0xdd, 0x7a, 0x02];
    let mut code = [case.setup, &transfer, &report].concat();
    let wait_rip = CODE + code.len() as u64;
    if case.pending_exception {
        code.push(FWAIT);
    }
    let transfer_rip = CODE + case.setup.len() as u64;
    let memory = guest_memory(&code);
    word(&memory, DATA, GUARD | u64::from(case.operand));
    let initial = if matches!(case.operation, Operation::StoreStatus) {
        0x0b7e
    } else {
        0x0b7f
    };
    word(&memory, CONTROL, GUARD | initial);
    word(&memory, OUTPUT, GUARD);
    word(&memory, IDT + 16 * 16, HANDLER | (8 << 16) | (0x8e << 40));
    word(&memory, IDT + 16 * 16 + 8, 0);
    memory
        .memory()
        .write_slice(&[0xf4], GuestAddress(HANDLER))
        .unwrap();

    let (mut vm, mut cpu) = machine(&memory);
    let mut before = state(cpu.as_ref());
    before.regs.rdi = if device { MMIO } else { DATA };
    before.regs.rsi = CONTROL;
    before.regs.rdx = OUTPUT;
    before.regs.xmm[0] = [0x1122_3344_5566_7788, 0x8877_6655_4433_2211];
    before.sregs.idt.base = IDT;
    before.sregs.idt.limit = 17 * 16 - 1;
    cpu.set_state(&CpuState::X86_64(before.clone())).unwrap();

    if device {
        let check_transfer = |vm: &dyn Vm, cpu: &mut dyn VCpu| {
            let exit = event(cpu);
            match (exit, store) {
                (
                    VcpuExit::MmioRead {
                        addr: MMIO,
                        size: 2,
                    },
                    None,
                ) => (),
                (VcpuExit::MmioWrite { addr: MMIO, data }, Some(word)) => {
                    assert_eq!(data, word.to_le_bytes());
                }
                (exit, _) => panic!("{}: unexpected exit {exit:?}", case.name),
            }
            let boundary = vm.checkpoint_boundary().unwrap();
            let (saved, _) = cpu.capture_checkpoint_record(&boundary, None).unwrap();
            assert_eq!(saved.state.pc(), transfer_rip);
        };
        check_transfer(vm.as_ref(), cpu.as_mut());
        if restore {
            let boundary = vm.checkpoint_boundary().unwrap();
            let (saved, private) = cpu.capture_checkpoint_record(&boundary, None).unwrap();
            let private = private.expect("x87 transfer must have a private native frontier");
            drop(boundary);
            drop(cpu);
            drop(vm);
            memory
                .memory()
                .write_slice(&[0x0f, 0x0b], GuestAddress(transfer_rip))
                .unwrap();
            (vm, cpu) = machine(&memory);
            cpu.restore_checkpoint_context(&saved.state, &saved.emulator, Some(&private))
                .unwrap();
            check_transfer(vm.as_ref(), cpu.as_mut());
        }
        if store.is_some() {
            cpu.complete_io_out().unwrap();
        } else {
            cpu.complete_io_in(&case.operand.to_le_bytes());
        }
        cpu.io_completion_result().unwrap();
    }

    let exit = event(cpu.as_mut());
    assert!(matches!(exit, VcpuExit::Hlt), "{}: {exit:?}", case.name);
    let after = state(cpu.as_ref());
    assert_eq!(after.regs.xmm[0], before.regs.xmm[0]);
    let fault_rip = if case.pending_exception {
        assert_eq!(after.regs.rip, HANDLER + 1);
        assert_eq!(after.regs.r10, 0);
        let rip = read_word(&memory, after.regs.rsp);
        assert_eq!(rip, wait_rip);
        rip
    } else {
        assert_eq!(after.regs.r10, MARKER);
        0
    };
    let data = read_word(&memory, DATA);
    assert_eq!(data & !0xffff, GUARD);
    let report = read_word(&memory, OUTPUT);
    assert_eq!(report >> 32, GUARD >> 32);
    let control = report as u16;
    let status = (report >> 16) as u16;
    assert_eq!(
        (control, status),
        (case.control, case.status),
        "{}",
        case.name
    );
    let boundary = vm.checkpoint_boundary().unwrap();
    let (saved, _) = cpu.capture_checkpoint_record(&boundary, None).unwrap();
    let fp = saved.emulator.fpu;
    assert_eq!((fp.control_word, fp.status_word), (control, status));
    Observation {
        control,
        status,
        written: store.map(|word| if device { word } else { data as u16 }),
        fault_rip,
        tags: fp.tag_word,
        top: fp.top,
        stack: fp.st,
    }
}

pub(super) fn run(output: &Path) {
    const ACTIVE: &[u8] = &[0xdb, 0xe3, 0xd9, 0xe8, 0xd9, 0xeb]; // FNINIT; FLD1; FLDPI.
    const STICKY_INVALID: &[u8] = &[0xdb, 0xe3, 0xd9, 0xee, 0xd9, 0xee, 0xde, 0xf9];
    let setup_cw = [ACTIVE, &[0xd9, 0x2e]].concat(); // FLDCW [RSI].
    let setup_unmask = [STICKY_INVALID, &[0xd9, 0x2e]].concat();
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(output)
        .unwrap();
    let mut index = 0;
    for case in [
        Case {
            name: "load-control",
            operation: Operation::LoadControl,
            operand: 0xebbf,
            setup: ACTIVE,
            control: 0x0b7f,
            status: 0x3000,
            pending_exception: false,
        },
        Case {
            name: "load-and-unmask",
            operation: Operation::LoadControl,
            operand: 0x037e,
            setup: STICKY_INVALID,
            control: 0x037e,
            status: 0xb881,
            pending_exception: true,
        },
        Case {
            name: "store-control",
            operation: Operation::StoreControl,
            operand: 0x1234,
            setup: &setup_cw,
            control: 0x0b7f,
            status: 0x3000,
            pending_exception: false,
        },
        Case {
            name: "store-pending-status",
            operation: Operation::StoreStatus,
            operand: 0x1234,
            setup: &setup_unmask,
            control: 0x0b7e,
            status: 0xb881,
            pending_exception: true,
        },
    ] {
        let reference = observe(&case, false, false);
        for restore in [false, true] {
            let observed = observe(&case, true, restore);
            assert_eq!(observed, reference, "{} restore={restore}", case.name);
            writeln!(file,
                "{{\"case\":{index},\"name\":\"x87-control\",\"kind\":\"{}\",\"restored\":{restore},\"control\":{},\"status\":{},\"fault_rip\":{},\"passed\":true}}",
                case.name, observed.control, observed.status, observed.fault_rip).unwrap();
            index += 1;
        }
    }
    assert_eq!(index, 8);
    println!("{{\"cases\":{index},\"failed\":0,\"guest_execution_performed\":true}}");
}
