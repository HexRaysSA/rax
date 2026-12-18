//! Compare F16C device operands and cold continuation against native guest RAM.
use super::*;

const DATA: u64 = 0xa003;
const MXCSR: u64 = 0xa020;
const HANDLER: u64 = 0xb000;
const IDT: u64 = 0xc000;
const TRANSFER: u64 = CODE + 3;

#[derive(Debug, PartialEq, Eq)]
struct Observation {
    mxcsr: u32,
    xmm: [u64; 2],
    ymm_high: [u64; 2],
    written: Option<Vec<u8>>,
    fault_rip: Option<u64>,
}

fn observe(wide: bool, store: bool, fault: Option<u8>, device: bool, cold: bool) -> Observation {
    let l = if wide { 0x7d } else { 0x79 };
    let transfer: &[u8] = if store {
        &[0xc4, 0xe3, l, 0x1d, 0x07, 4] // VCVTPS2PH [RDI], XMM0/YMM0, MXCSR.RC.
    } else {
        &[0xc4, 0xe2, l, 0x13, 0x07] // VCVTPH2PS XMM0/YMM0, [RDI].
    };
    let code = [&[0x0f, 0xae, 0x16][..], transfer, &[0x0f, 0xae, 0x1e]].concat();
    let memory = guest_memory(&code);
    let half = [
        0x7c01u16, 0x0001, 0x8000, 0x3c00, 0x7e17, 0xbc00, 0x7c00, 0xfc00,
    ];
    let size = if wide { 16 } else { 8 };
    let data: Vec<u8> = half.iter().flat_map(|word| word.to_le_bytes()).collect();
    let mut initial = [0xd5; 18];
    if !store {
        initial[1..17].copy_from_slice(&data);
    }
    memory
        .memory()
        .write_slice(&initial, GuestAddress(DATA - 1))
        .unwrap();
    let control = if fault.is_some() { 0x5f00u64 } else { 0x5f80 };
    word(&memory, MXCSR, 0x7531_2468_0000_0000 | control);
    for vector in [6, 19] {
        let handler = HANDLER + vector * 8;
        word(
            &memory,
            IDT + vector * 16,
            handler | (8 << 16) | (0x8e << 40),
        );
        word(&memory, IDT + vector * 16 + 8, 0);
        memory
            .memory()
            .write_slice(&[0x0f, 0xae, 0x1e, 0xf4], GuestAddress(handler))
            .unwrap();
    }
    let (mut vm, mut cpu) = machine(&memory);
    xmm::enable_guest_avx(&memory, cpu.as_mut());
    let mut before = state(cpu.as_ref());
    before.regs.rip = CODE;
    before.regs.rflags = 2;
    before.regs.rsi = MXCSR;
    before.regs.rdi = if device { MMIO + 3 } else { DATA };
    before.sregs.idt.base = IDT;
    before.sregs.idt.limit = 20 * 16 - 1;
    if fault != Some(6) {
        before.sregs.cr4 |= 1 << 10;
    }
    // Signaling NaN and a rounding tie in the first half. Use exact values
    // for other lanes when testing unmasked invalid in isolation.
    before.regs.xmm[0] = [
        if fault.is_some() {
            0x3f80_0000_7f80_2000
        } else {
            0x3f80_1000_7f80_2000
        },
        0x3380_0000_8000_0000,
    ];
    before.regs.ymm_high[0] = [0x4000_0000_7f80_0000, 0xbf80_0000_ff80_0000];
    cpu.set_state(&CpuState::X86_64(before)).unwrap();

    let mut written = None;
    let mut exit = event(cpu.as_mut());
    if device && !(store && fault.is_some()) {
        if cold {
            let boundary = vm.checkpoint_boundary().unwrap();
            let (saved, private) = cpu.capture_checkpoint_record(&boundary, None).unwrap();
            assert_eq!(saved.state.pc(), TRANSFER);
            drop(boundary);
            drop(cpu);
            drop(vm);
            (vm, cpu) = machine(&memory);
            cpu.restore_checkpoint_context(&saved.state, &saved.emulator, private.as_ref())
                .unwrap();
            let restored = event(cpu.as_mut());
            assert_eq!(format!("{restored:?}"), format!("{exit:?}"));
            exit = restored;
        }
        match exit {
            VcpuExit::MmioWrite { addr, data } if store => {
                assert_eq!(addr, MMIO + 3);
                assert_eq!(data.len(), size);
                written = Some(data);
                cpu.complete_io_out().unwrap();
            }
            VcpuExit::MmioRead { addr, size: width } if !store => {
                assert_eq!((addr, usize::from(width)), (MMIO + 3, size));
                cpu.complete_io_in(&data[..size]);
            }
            other => panic!("unexpected F16C device exit {other:?}"),
        }
        cpu.io_completion_result().unwrap();
        exit = event(cpu.as_mut());
    }
    assert!(matches!(exit, VcpuExit::Hlt), "{exit:?}");
    let after = state(cpu.as_ref());
    let fault_rip = fault.map(|vector| {
        assert_eq!(after.regs.rip, HANDLER + u64::from(vector) * 8 + 4);
        assert_eq!(after.regs.r10, 0);
        let rip = read_word(&memory, after.regs.rsp);
        assert_eq!(rip, TRANSFER);
        rip
    });
    if fault.is_none() {
        assert_eq!(after.regs.r10, MARKER);
    }
    let mut cell = [0; 18];
    memory
        .memory()
        .read_slice(&mut cell, GuestAddress(DATA - 1))
        .unwrap();
    if store && !device && fault.is_none() {
        assert_eq!(cell[0], initial[0]);
        assert_eq!(cell[1 + size..], initial[1 + size..]);
        written = Some(cell[1..1 + size].to_vec());
    } else {
        assert_eq!(cell, initial);
    }
    let status = read_word(&memory, MXCSR);
    assert_eq!(status >> 32, 0x7531_2468);
    drop(cpu);
    drop(vm);
    Observation {
        mxcsr: status as u32,
        xmm: after.regs.xmm[0],
        ymm_high: after.regs.ymm_high[0],
        written,
        fault_rip,
    }
}

pub(super) fn run(output: &Path) {
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(output)
        .unwrap();
    let mut case = 0;
    for wide in [false, true] {
        for store in [false, true] {
            for fault in [None, Some(19), Some(6)] {
                let reference = observe(wide, store, fault, false, false);
                for cold in [false, true]
                    .into_iter()
                    .filter(|cold| !cold || !store || fault.is_none())
                {
                    let actual = observe(wide, store, fault, true, cold);
                    assert_eq!(
                        actual, reference,
                        "wide={wide} store={store} {fault:?} cold={cold}"
                    );
                    let vector = fault.unwrap_or(0);
                    writeln!(file, "{{\"case\":{case},\"name\":\"f16c\",\"wide\":{wide},\"store\":{store},\"fault_vector\":{vector},\"cold\":{cold},\"mxcsr\":{},\"passed\":true}}", actual.mxcsr).unwrap();
                    case += 1;
                }
            }
        }
    }
    assert_eq!(case, 20);
    println!("{{\"cases\":{case},\"failed\":0,\"guest_execution_performed\":true}}");
}
