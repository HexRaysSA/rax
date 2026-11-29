//! Native exact-width XMM element and YMM lane insertions and extractions.
use super::*;

const DATA: [u8; 16] = [
    0xa1, 0x29, 0xf3, 0x41, 0x52, 0xc6, 0xa7, 0x38, 0x12, 0xfe, 0x40, 0x80, 0xf1, 0xe7, 0xd5, 0xc3,
];
const FORMS: [(&str, &[u8], usize, bool); 24] = [
    (
        "pinsrb",
        &[0x66, 0x44, 0x0f, 0x3a, 0x20, 0x3f, 0xff],
        1,
        true,
    ),
    ("pinsrw", &[0x66, 0x44, 0x0f, 0xc4, 0x3f, 0xff], 2, true),
    (
        "pinsrd",
        &[0x66, 0x44, 0x0f, 0x3a, 0x22, 0x3f, 0xff],
        4,
        true,
    ),
    (
        "pinsrq",
        &[0x66, 0x4c, 0x0f, 0x3a, 0x22, 0x3f, 0xff],
        8,
        true,
    ),
    (
        "insertps",
        &[0x66, 0x44, 0x0f, 0x3a, 0x21, 0x3f, 0xd3],
        4,
        true,
    ),
    ("vpinsrb", &[0xc4, 0x63, 0x11, 0x20, 0x3f, 0xff], 1, true),
    ("vpinsrw", &[0xc5, 0x11, 0xc4, 0x3f, 0xff], 2, true),
    ("vpinsrd", &[0xc4, 0x63, 0x11, 0x22, 0x3f, 0xff], 4, true),
    ("vpinsrq", &[0xc4, 0x63, 0x91, 0x22, 0x3f, 0xff], 8, true),
    ("vinsertps", &[0xc4, 0x63, 0x11, 0x21, 0x3f, 0xd3], 4, true),
    (
        "pextrb",
        &[0x66, 0x44, 0x0f, 0x3a, 0x14, 0x3f, 0xff],
        1,
        false,
    ),
    (
        "pextrw",
        &[0x66, 0x44, 0x0f, 0x3a, 0x15, 0x3f, 0xff],
        2,
        false,
    ),
    (
        "pextrd",
        &[0x66, 0x44, 0x0f, 0x3a, 0x16, 0x3f, 0xff],
        4,
        false,
    ),
    (
        "pextrq",
        &[0x66, 0x4c, 0x0f, 0x3a, 0x16, 0x3f, 0xff],
        8,
        false,
    ),
    (
        "extractps",
        &[0x66, 0x44, 0x0f, 0x3a, 0x17, 0x3f, 0xff],
        4,
        false,
    ),
    ("vpextrb", &[0xc4, 0x63, 0x79, 0x14, 0x3f, 0xff], 1, false),
    ("vpextrw", &[0xc4, 0x63, 0x79, 0x15, 0x3f, 0xff], 2, false),
    ("vpextrd", &[0xc4, 0x63, 0x79, 0x16, 0x3f, 0xff], 4, false),
    ("vpextrq", &[0xc4, 0x63, 0xf9, 0x16, 0x3f, 0xff], 8, false),
    (
        "vextractps",
        &[0xc4, 0x63, 0x79, 0x17, 0x3f, 0xff],
        4,
        false,
    ),
    (
        "vinsertf128",
        &[0xc4, 0x63, 0x15, 0x18, 0x3f, 0xff],
        16,
        true,
    ),
    (
        "vinserti128",
        &[0xc4, 0x63, 0x15, 0x38, 0x3f, 0xff],
        16,
        true,
    ),
    (
        "vextractf128",
        &[0xc4, 0x63, 0x7d, 0x19, 0x3f, 0xff],
        16,
        false,
    ),
    (
        "vextracti128",
        &[0xc4, 0x63, 0x7d, 0x39, 0x3f, 0xff],
        16,
        false,
    ),
];

pub(super) fn run(path: &Path) {
    assert!(!path.exists(), "observations must be new");
    let mut case = 0;
    for (mnemonic, instruction, width, read) in FORMS {
        let vex = mnemonic.starts_with('v');
        let single = matches!(mnemonic, "insertps" | "vinsertps");
        let wide = width == 16;
        let controls = if wide {
            [0, 1, 0xfe, 0xff, 0x83]
        } else {
            [0, 0xff, 0xd3, 0xe3, 0x23]
        };
        for control in controls {
            let modrm = instruction.len() - 2;
            let mut code = instruction[..modrm].to_vec();
            code.extend([0x7f, 3, control]); // Unaligned [RDI + 3], imm8.
            let lane = if wide {
                usize::from(control & 1)
            } else if single {
                usize::from((control >> 4) & 3)
            } else {
                usize::from(control) % (16 / width)
            };
            for (restore, phase) in [(false, "direct"), (true, "restored")] {
                let (vector, data) = element_case(&code, width, lane, read, vex, single, restore);
                let mut file = OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)
                    .unwrap();
                let vector = vector
                    .iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect::<String>();
                let data = data
                    .iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect::<String>();
                writeln!(file, "{{\"case\":{case},\"name\":\"{mnemonic}-{control:02x}-{phase}\",\"width\":{width},\"vector\":\"{vector}\",\"data\":\"{data}\",\"passed\":true}}").unwrap();
                case += 1;
            }
        }
    }
    println!("{{\"cases\":{case},\"failed\":0,\"guest_execution_performed\":true}}");
}

fn words(bytes: &[u8]) -> [u64; 2] {
    [
        u64::from_le_bytes(bytes[..8].try_into().unwrap()),
        u64::from_le_bytes(bytes[8..16].try_into().unwrap()),
    ]
}

fn element_case(
    code: &[u8],
    width: usize,
    lane: usize,
    read: bool,
    vex: bool,
    single: bool,
    restore: bool,
) -> ([u8; 32], Vec<u8>) {
    const FLAGS: u64 = 0x8d7;
    let memory = guest_memory(code);
    let (mut vm, mut cpu) = machine(&memory);
    super::xmm::enable_guest_avx(&memory, cpu.as_mut());
    let mut initial = state(cpu.as_ref());
    initial.regs.rip = CODE;
    initial.regs.rdi = MMIO;
    initial.regs.rax = SEED;
    initial.regs.rflags = FLAGS;
    let vector: [u8; 32] = std::array::from_fn(|index| 0x10 + index as u8);
    let merge: [u8; 32] = std::array::from_fn(|index| 0x60 + index as u8);
    initial.regs.xmm = [[SEED, MARKER]; 16];
    initial.regs.ymm_high = [[!SEED, !MARKER]; 16];
    initial.regs.xmm[13] = words(&merge);
    initial.regs.ymm_high[13] = words(&merge[16..]);
    initial.regs.xmm[15] = words(&vector[..16]);
    initial.regs.ymm_high[15] = words(&vector[16..]);
    let mut xmm = initial.regs.xmm;
    let mut upper = initial.regs.ymm_high;
    cpu.set_state(&CpuState::X86_64(initial)).unwrap();

    const ADDRESS: u64 = MMIO + 3;
    let start = lane * width;
    let output = &vector[start..start + width];
    let pending = |cpu: &mut dyn VCpu| -> Vec<u8> {
        let exit = event(cpu);
        assert!(cpu.io_completion_result().is_err());
        match exit {
            VcpuExit::MmioRead {
                addr: ADDRESS,
                size,
            } if read && usize::from(size) == width => DATA[..width].to_vec(),
            VcpuExit::MmioWrite {
                addr: ADDRESS,
                data,
            } if !read && data == output => data,
            _ => panic!("unexpected XMM element exit for {code:02x?}: {exit:?}"),
        }
    };
    let data = pending(cpu.as_mut());
    if restore {
        let boundary = vm.checkpoint_boundary().unwrap();
        let (saved, private) = cpu.capture_checkpoint_record(&boundary, None).unwrap();
        assert_eq!(saved.state.pc(), CODE);
        drop(boundary);
        drop(cpu);
        drop(vm);
        drop(memory);
        let memory = guest_memory(code);
        memory
            .memory()
            .write_slice(&[0x0f, 0x0b], GuestAddress(CODE))
            .unwrap();
        (vm, cpu) = machine(&memory);
        cpu.restore_checkpoint_context(&saved.state, &saved.emulator, private.as_ref())
            .unwrap();
        assert_eq!(pending(cpu.as_mut()), data);
    }
    if read {
        cpu.complete_io_in(&data);
        let mut expected = if vex { merge } else { vector };
        expected[start..start + width].copy_from_slice(&data);
        if single {
            for (lane, bytes) in expected.chunks_exact_mut(4).enumerate() {
                if code[code.len() - 1] & (1 << lane) != 0 {
                    bytes.fill(0);
                }
            }
        }
        xmm[15] = words(&expected);
        if width == 16 {
            upper[15] = words(&expected[16..]);
        } else if vex {
            upper[15] = [0; 2];
        }
    } else {
        cpu.complete_io_out().unwrap();
    }
    cpu.io_completion_result().unwrap();
    let retired = state(cpu.as_ref()).regs;
    assert_eq!(retired.rip, CODE + code.len() as u64);
    assert_eq!(retired.xmm, xmm);
    assert_eq!(retired.ymm_high, upper);
    halted_with_flags(cpu.as_mut(), code.len(), SEED, FLAGS);
    let final_state = state(cpu.as_ref()).regs;
    assert_eq!(final_state.xmm, xmm);
    assert_eq!(final_state.ymm_high, upper);
    let bytes: Vec<_> = retired.xmm[15]
        .into_iter()
        .chain(retired.ymm_high[15])
        .flat_map(u64::to_le_bytes)
        .collect();
    (bytes.try_into().unwrap(), data)
}
