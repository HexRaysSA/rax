//! Partial-frontier validation without executing any host vector instruction.

use crate::cpu::X86_64Vcpu;
use crate::cpu::jit::state::JitRegion;
use rax_smir::ir::X86InstructionBytes;
use rax_smir::runtime::ExecMem;
use std::sync::Arc;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

const BYTES: [u8; 7] = [0x62, 0xF2, 0x7D, 0x0B, 0x90, 0x0C, 0x10];

fn fixture() -> (X86_64Vcpu, JitRegion, Arc<GuestMemoryMmap>) {
    let memory = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x3000)]).unwrap());
    memory.write_slice(&BYTES, GuestAddress(0)).unwrap();
    memory
        .write_obj(0x1122_3344u32, GuestAddress(0x2000))
        .unwrap();
    let mut cpu = X86_64Vcpu::new(0, memory.clone());
    cpu.sregs.cr0 = 1;
    cpu.sregs.efer = 1 << 10;
    cpu.sregs.cs.l = true;
    cpu.regs.rip = 0;
    cpu.regs.rax = 0;
    cpu.regs.rflags = 0xCD7;
    cpu.regs.k[3] = 0xF000_0000_0000_0003;
    cpu.regs.xmm[1] = [u64::MAX; 2];
    cpu.regs.ymm_high[1] = [u64::MAX; 2];
    cpu.regs.zmm_high[1] = [u64::MAX; 4];
    cpu.regs.xmm[2][0] = 0x0000_4000_0000_2000;
    cpu.jit_mem_trace = Some(Vec::new());
    let region = JitRegion {
        exec: ExecMem::new(&[0xC3]).unwrap(),
        entry_offset: 0,
        source_pages: vec![0],
        end_rip: BYTES.len() as u64,
        code_limit: u64::from(u32::MAX),
        max_slice_insns: Some(1),
        native_block_pcs: vec![0],
        continuation_entries: Vec::new(),
        has_linked_entries: false,
        _decoded_calls: Vec::new(),
        uses_vector: true,
        uses_xmm_state: false,
        uses_mxcsr_state: false,
        sse_xmm16_vector_state: false,
        avx_ymm16_vector_state: false,
        has_vector_frame: false,
        narrow_vector_opmasks: true,
        uses_mmx: false,
        uses_x87_tag_state: false,
        uses_x87_environment_state: false,
        uses_timestamp: false,
        uses_io: false,
        yielded_backward_exit_pcs: Vec::new(),
        callout_boundaries: Vec::new(),
        has_dynamic_terminal: false,
        uses_system_state: false,
        uses_cr8: false,
        fast_chainable: false,
        scalar_call_chainable: false,
        exec_valid_gen: std::sync::atomic::AtomicU64::new(0),
        exec_valid_cr3: std::sync::atomic::AtomicU64::new(0),
        exec_valid_ctx: std::sync::atomic::AtomicU64::new(0),
        source_frames: Default::default(),
        source: Default::default(),
        serializes: false,
        marked_code_epoch: std::sync::atomic::AtomicU64::new(0),
        vsib_instructions: vec![(0, X86InstructionBytes::new(&BYTES).unwrap())],
        profile: Default::default(),
    };
    (cpu, region, memory)
}

#[test]
fn vsib_frontier_metadata_rejects_invalid_source_mode_lane_and_missing_trace_before_execution() {
    for case in 0..12 {
        let (mut cpu, mut region, memory) = fixture();
        let mut marker = 1;
        let mut trace = Some(&[][..]);
        match case {
            0 => marker = 0,
            1 => marker = 17,
            2 => marker = u64::MAX,
            3 => region.vsib_instructions.clear(),
            4 => region.vsib_instructions[0].1 = X86InstructionBytes::new(&[0x90]).unwrap(),
            5 => memory.write_obj(0x90u8, GuestAddress(0)).unwrap(),
            6 => cpu.regs.k[3] = 0,
            7 => marker = 5, // VL=128, DD has only four lanes.
            8 => cpu.sregs.cs.l = false,
            9 => {
                let mut apx = BYTES;
                apx[1] |= 8; // B4 selects the R16 VSIB base.
                memory.write_slice(&apx, GuestAddress(0)).unwrap();
                region.vsib_instructions[0].1 = X86InstructionBytes::new(&apx).unwrap();
                cpu.set_apx_enabled(false);
            }
            10 => cpu.jit_mem_trace = None,
            11 => trace = None,
            _ => unreachable!(),
        }
        let old = cpu.regs.clone();
        assert!(
            cpu.jit_verify_vsib_frontier(&region, marker, trace)
                .is_err(),
            "case {case}"
        );
        assert_eq!(cpu.regs.rip, old.rip, "case {case}");
        assert_eq!(cpu.regs.rflags, old.rflags, "case {case}");
        assert_eq!(cpu.regs.k, old.k, "case {case}");
        assert_eq!(cpu.regs.xmm, old.xmm, "case {case}");
        assert_eq!(cpu.jit_verify_vsib_stop, None, "case {case}");
        assert!(
            cpu.jit_mem_trace.as_ref().is_none_or(Vec::is_empty),
            "case {case}"
        );
    }
}

#[test]
fn vsib_frontier_replay_stops_before_first_or_later_active_lane_and_checks_prefix_values() {
    let (mut first, first_region, _) = fixture();
    let initial = first.regs.clone();
    first
        .jit_verify_vsib_frontier(&first_region, 1, Some(&[]))
        .unwrap();
    assert_eq!(first.regs.k, initial.k);
    assert_eq!(first.regs.xmm, initial.xmm);
    assert_eq!(first.regs.rip, 0);
    assert_eq!(first.jit_mem_trace, Some(Vec::new()));

    let (mut later, later_region, _) = fixture();
    let native = [(0, 0x2000, 4, 0x1122_3344)];
    later
        .jit_verify_vsib_frontier(&later_region, 2, Some(&native))
        .unwrap();
    assert_eq!(later.regs.xmm[1][0], 0xFFFF_FFFF_1122_3344);
    assert_eq!(later.regs.ymm_high[1], [u64::MAX; 2]);
    assert_eq!(later.regs.zmm_high[1], [u64::MAX; 4]);
    assert_eq!(later.regs.k[3], 0xF000_0000_0000_0002);
    assert_eq!(later.regs.rip, 0);
    assert_eq!(later.jit_mem_trace, Some(native.to_vec()));
    assert_eq!(later.jit_verify_vsib_stop, None);

    let (mut wrong, wrong_region, _) = fixture();
    assert!(
        wrong
            .jit_verify_vsib_frontier(&wrong_region, 2, Some(&[(0, 0x2000, 4, 0x1122_3345)]))
            .is_err()
    );
    assert_eq!(wrong.jit_verify_vsib_stop, None);
}

/// The stores of a native run are undone where it has made them, although the run
/// has changed the translation of their addresses behind them.
#[test]
fn stores_are_undone_in_the_memory_that_they_have_changed() {
    const TOP_TABLES: [u64; 2] = [0x4000, 0x5000];
    const POINTERS: [u64; 2] = [0x6000, 0x7000];
    const DIRECTORIES: [u64; 2] = [0x8000, 0x9000];
    /// Linear address of the page that the program changes. `OTHER` is the memory
    /// that it has afterwards.
    const DATA: u64 = 0x20_0000;
    const OTHER: u64 = 0x40_0000;
    /// Writable and present, and a page of 2 MiB.
    const TABLE: u64 = 3;
    const PAGE: u64 = 0x83;
    const ADDED: u64 = 0x1111_2222_3333_4444;

    // MOV CR3, RBX
    let next_space = &[0x0F, 0x22, 0xDB][..];
    // MOV [RDI], RCX; INVLPG [RSI]
    let next_entry = &[0x48, 0x89, 0x0F, 0x0F, 0x01, 0x3E][..];
    for (name, change) in [("CR3", next_space), ("INVLPG", next_entry)] {
        // The second operand begins in the page in front, which stays.
        for offset in [0x10_i8, -4] {
            // ADD [RSI + offset], RAX
            let store = [0x48, 0x01, 0x46, offset as u8];
            let code = [&store[..], change, &[0xEB, 0x00, 0xF4]].concat();
            let memory =
                Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x60_0000)]).unwrap());
            memory.write_slice(&code, GuestAddress(0x1000)).unwrap();
            let read = |address: u64| -> u64 { memory.read_obj(GuestAddress(address)).unwrap() };
            let write = |address: u64, value: u64| {
                memory.write_obj(value, GuestAddress(address)).unwrap();
            };
            for (space, data) in [DATA, OTHER].into_iter().enumerate() {
                write(TOP_TABLES[space], POINTERS[space] | TABLE);
                write(POINTERS[space], DIRECTORIES[space] | TABLE);
                write(DIRECTORIES[space], PAGE);
                write(DIRECTORIES[space] + 8, data | PAGE);
                for word in 0..8 {
                    write(data + 8 * word, data << 32 | word);
                }
            }
            write(DATA - 8, 0x5A5A_5A5A_A5A5_A5A5);

            let mut cpu = X86_64Vcpu::new(0, memory.clone());
            cpu.sregs.cr0 = 0x8000_0033;
            cpu.sregs.cr3 = TOP_TABLES[0];
            cpu.sregs.cr4 = 1 << 5;
            cpu.sregs.efer = 1 << 8 | 1 << 10;
            cpu.sregs.cs.l = true;
            cpu.sregs.cs.selector = 8;
            cpu.regs.rip = 0x1000;
            cpu.regs.rax = ADDED;
            cpu.regs.rbx = TOP_TABLES[1];
            cpu.regs.rcx = OTHER | PAGE;
            cpu.regs.rsi = DATA;
            cpu.regs.rdi = DIRECTORIES[0] + 8;
            cpu.regs.rsp = 0x2000;
            cpu.regs.rflags = 2;
            let address = DATA.wrapping_add_signed(i64::from(offset));
            let expected = read(address).wrapping_add(ADDED);
            let region = cpu
                .jit_compile_region()
                .expect(name)
                .unwrap_or_else(|| panic!("{name}: no native code"));

            cpu.jit_run_region_verified(&region);

            let end = 0x1000 + (store.len() + change.len()) as u64;
            assert_eq!(cpu.regs.rip, end, "{name}, {offset}");
            assert_eq!(read(address), expected, "{name}, {offset}");
            for word in 0..8 {
                let old = OTHER << 32 | word;
                assert_eq!(read(OTHER + 8 * word), old, "{name}, {offset}, {word}");
            }
        }
    }
}

/// Native code stores the elements of `VMASKMOVPS` one after the other. The ones in
/// front of a fault are no difference: the instruction starts again.
#[test]
fn a_masked_store_can_stop_behind_some_of_its_elements() {
    const MEMORY: u64 = 0x3000;
    const FIRST: u32 = 0x5EED_CAFE;
    // MOV [RBX], EAX; VMASKMOVPS [RBX], YMM2, YMM1; HLT
    let code = [0x89, 0x03, 0xC4, 0xE2, 0x6D, 0x2E, 0x0B, 0xF4];
    for elements in 1..8 {
        let memory =
            Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), MEMORY as usize)]).unwrap());
        memory.write_slice(&code, GuestAddress(0)).unwrap();
        let mut cpu = X86_64Vcpu::new(0, memory.clone());
        cpu.sregs.cr0 = 0x33;
        // PAE, OSFXSR and OSXSAVE
        cpu.sregs.cr4 = 1 << 5 | 1 << 9 | 1 << 18;
        cpu.sregs.efer = 1 << 10;
        cpu.sregs.cs.l = true;
        cpu.sregs.cs.selector = 8;
        cpu.xcr0 = 7;
        cpu.regs.rip = 0;
        cpu.regs.rax = FIRST.into();
        // The elements behind the first ones are not in the memory.
        cpu.regs.rbx = MEMORY - 4 * elements;
        cpu.regs.rsp = 0x2000;
        cpu.regs.rflags = 2;
        (cpu.regs.xmm[1], cpu.regs.ymm_high[1]) = ([0x1111_1111_2222_2222; 2], [0x3333; 2]);
        (cpu.regs.xmm[2], cpu.regs.ymm_high[2]) = ([u64::MAX; 2], [u64::MAX; 2]);
        let region = cpu
            .jit_compile_region()
            .unwrap()
            .expect("no native code for a masked store");

        cpu.jit_run_region_verified(&region);

        assert_eq!((cpu.regs.rip, cpu.insn_count), (2, 1), "{elements}");
        let first: u32 = memory.read_obj(GuestAddress(cpu.regs.rbx)).unwrap();
        assert_eq!(first, FIRST, "{elements}");
        assert!(cpu.step().is_err(), "{elements}");
    }
}

/// Programs that read a register of the CPU, change one of its bits and write
/// it back. The replay reads the changed value if it does not start with the
/// registers that native code started with, and ends the process.
const CHANGED_REGISTERS: &[(&str, &[u8])] = &[
    // XOR ECX, ECX; XGETBV; XOR EAX, 200h; XSETBV
    (
        "XCR0",
        &[
            0x31, 0xC9, 0x0F, 0x01, 0xD0, 0x35, 0, 2, 0, 0, 0x0F, 0x01, 0xD1,
        ],
    ),
    // XOR ECX, ECX; RDPKRU; XOR EAX, 4; WRPKRU
    (
        "PKRU",
        &[
            0x31, 0xC9, 0x0F, 0x01, 0xEE, 0x83, 0xF0, 4, 0x0F, 0x01, 0xEF,
        ],
    ),
    // MOV RAX, CR0; XOR EAX, 8; MOV CR0, RAX, and the same for the others
    ("CR0", &[0x0F, 0x20, 0xC0, 0x83, 0xF0, 8, 0x0F, 0x22, 0xC0]),
    ("CR2", &[0x0F, 0x20, 0xD0, 0x83, 0xF0, 8, 0x0F, 0x22, 0xD0]),
    ("CR3", &[0x0F, 0x20, 0xD8, 0x83, 0xF0, 8, 0x0F, 0x22, 0xD8]),
    ("CR4", &[0x0F, 0x20, 0xE0, 0x83, 0xF0, 4, 0x0F, 0x22, 0xE0]),
    (
        "CR8",
        &[
            0x44, 0x0F, 0x20, 0xC0, 0x83, 0xF0, 1, 0x44, 0x0F, 0x22, 0xC0,
        ],
    ),
    ("DR0", &[0x0F, 0x21, 0xC0, 0x83, 0xF0, 8, 0x0F, 0x23, 0xC0]),
    ("DR3", &[0x0F, 0x21, 0xD8, 0x83, 0xF0, 8, 0x0F, 0x23, 0xD8]),
    ("DR6", &[0x0F, 0x21, 0xF0, 0x83, 0xF0, 8, 0x0F, 0x23, 0xF0]),
    // MOV ECX, C0000080h; RDMSR; XOR EAX, 1; WRMSR, and the same for the others
    (
        "IA32_EFER",
        &[
            0xB9, 0x80, 0, 0, 0xC0, 0x0F, 0x32, 0x83, 0xF0, 1, 0x0F, 0x30,
        ],
    ),
    (
        "IA32_LSTAR",
        &[
            0xB9, 0x82, 0, 0, 0xC0, 0x0F, 0x32, 0x83, 0xF0, 1, 0x0F, 0x30,
        ],
    ),
    (
        "IA32_KERNEL_GS_BASE",
        &[
            0xB9, 0x02, 1, 0, 0xC0, 0x0F, 0x32, 0x83, 0xF0, 1, 0x0F, 0x30,
        ],
    ),
    (
        "IA32_TSC_AUX",
        &[
            0xB9, 0x03, 1, 0, 0xC0, 0x0F, 0x32, 0x83, 0xF0, 1, 0x0F, 0x30,
        ],
    ),
    (
        "IA32_SYSENTER_ESP",
        &[0xB9, 0x75, 1, 0, 0, 0x0F, 0x32, 0x83, 0xF0, 1, 0x0F, 0x30],
    ),
    (
        "IA32_PAT",
        &[0xB9, 0x77, 2, 0, 0, 0x0F, 0x32, 0x83, 0xF0, 1, 0x0F, 0x30],
    ),
];

#[test]
fn a_replay_starts_with_the_control_registers_of_the_native_run() {
    for &(name, program) in CHANGED_REGISTERS {
        // The jump keeps the change out of the block that ends the region.
        let code = [program, &[0xEB, 0x00, 0xF4]].concat();
        let end = code.len() as u64 - 1;
        let new_cpu = || {
            let memory =
                Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x3000)]).unwrap());
            memory.write_slice(&code, GuestAddress(0)).unwrap();
            let mut cpu = X86_64Vcpu::new(0, memory);
            cpu.sregs.cr0 = 0x33;
            // PAE, OSFXSR, OSXSAVE and PKE
            cpu.sregs.cr4 = 1 << 5 | 1 << 9 | 1 << 18 | 1 << 22;
            cpu.sregs.efer = 1 << 10;
            cpu.sregs.cs.l = true;
            cpu.sregs.cs.selector = 8;
            cpu.xcr0 = 7;
            cpu.regs.rip = 0;
            cpu.regs.rsp = 0x2000;
            cpu.regs.rflags = 2;
            cpu
        };
        let registers = |cpu: &X86_64Vcpu| {
            format!(
                "{:?} xcr0={:#x} pkru={:#x} tsc_aux={:#x} pat={:#x} kernel_gs_base={:#x} rax={:#x}",
                cpu.sregs,
                cpu.xcr0,
                cpu.pkru,
                cpu.tsc_aux,
                cpu.pat,
                cpu.kernel_gs_base,
                cpu.regs.rax
            )
        };

        let mut expected = new_cpu();
        let before = registers(&expected);
        while expected.regs.rip != end {
            assert!(expected.step().expect(name).is_none(), "{name}");
        }
        assert_ne!(registers(&expected), before, "{name}: nothing has changed");

        let mut verified = new_cpu();
        while verified.regs.rip != end {
            let position = verified.regs.rip;
            let region = verified
                .jit_compile_region()
                .expect(name)
                .unwrap_or_else(|| panic!("{name}: no native code at {position:#x}"));
            verified.jit_run_region_verified(&region);
            assert_ne!(verified.regs.rip, position, "{name}: no progress");
        }
        assert_eq!(registers(&verified), registers(&expected), "{name}");
        assert_eq!(verified.insn_count, expected.insn_count, "{name}");
    }
}
