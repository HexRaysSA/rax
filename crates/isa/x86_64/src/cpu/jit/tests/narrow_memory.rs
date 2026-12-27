//! Memory operands, register fields, calls and region chains of 32-bit and
//! 16-bit code.

use super::super::profile::InsnClass;
use super::census::differential::{Random, check};
use super::census::machine::{Machine, Mode};
use super::*;
use vm_memory::{Bytes, GuestAddress};

/// End of the mapped guest memory.
const LIMIT: u64 = 0x40_0000;
const SEED: u64 = 0x6e61_7272_6f77;

#[derive(Clone, Copy, Debug)]
enum Register {
    Bx,
    Cx,
    Sp,
    Bp,
    Si,
    Di,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Segment {
    Ds,
    Es,
    Ss,
    Fs,
    Gs,
}

/// Memory operand of a ModR/M form.
struct Operand {
    name: &'static str,
    /// Segment and address size prefixes.
    prefixes: &'static [u8],
    /// ModR/M byte with a zero register field, and the bytes behind it.
    modrm: &'static [u8],
    segment: Segment,
    base: Option<Register>,
    index: Option<(Register, u32)>,
    displacement: u32,
    /// Largest offset that the address size can express.
    mask: u32,
}

const WORD: u32 = 0xFFFF;
const DWORD: u32 = 0xFFFF_FFFF;

/// Operands of 32-bit code. The last two have an address size prefix.
const OPERANDS32: &[Operand] = &[
    Operand {
        name: "[ebx]",
        prefixes: &[],
        modrm: &[0x03],
        segment: Segment::Ds,
        base: Some(Register::Bx),
        index: None,
        displacement: 0,
        mask: DWORD,
    },
    Operand {
        name: "[ebp-4]",
        prefixes: &[],
        modrm: &[0x45, 0xFC],
        segment: Segment::Ss,
        base: Some(Register::Bp),
        index: None,
        displacement: 0xFFFF_FFFC,
        mask: DWORD,
    },
    Operand {
        name: "[esp+8]",
        prefixes: &[],
        modrm: &[0x44, 0x24, 0x08],
        segment: Segment::Ss,
        base: Some(Register::Sp),
        index: None,
        displacement: 8,
        mask: DWORD,
    },
    Operand {
        name: "[ebx+ecx*4+0x10]",
        prefixes: &[],
        modrm: &[0x44, 0x8B, 0x10],
        segment: Segment::Ds,
        base: Some(Register::Bx),
        index: Some((Register::Cx, 4)),
        displacement: 0x10,
        mask: DWORD,
    },
    Operand {
        name: "[ebp+esi*8]",
        prefixes: &[],
        modrm: &[0x44, 0xF5, 0x00],
        segment: Segment::Ss,
        base: Some(Register::Bp),
        index: Some((Register::Si, 8)),
        displacement: 0,
        mask: DWORD,
    },
    Operand {
        name: "[ecx*1+0x89abcdef]",
        prefixes: &[],
        modrm: &[0x04, 0x0D, 0xEF, 0xCD, 0xAB, 0x89],
        segment: Segment::Ds,
        base: Some(Register::Cx),
        index: None,
        displacement: 0x89AB_CDEF,
        mask: DWORD,
    },
    Operand {
        name: "es:[edi-0x80000000]",
        prefixes: &[0x26],
        modrm: &[0x87, 0x00, 0x00, 0x00, 0x80],
        segment: Segment::Es,
        base: Some(Register::Di),
        index: None,
        displacement: 0x8000_0000,
        mask: DWORD,
    },
    Operand {
        name: "fs:[edi]",
        prefixes: &[0x64],
        modrm: &[0x07],
        segment: Segment::Fs,
        base: Some(Register::Di),
        index: None,
        displacement: 0,
        mask: DWORD,
    },
    Operand {
        name: "gs:[bx+si+0x7f]",
        prefixes: &[0x65, 0x67],
        modrm: &[0x40, 0x7F],
        segment: Segment::Gs,
        base: Some(Register::Bx),
        index: Some((Register::Si, 1)),
        displacement: 0x7F,
        mask: WORD,
    },
    Operand {
        name: "[bp+di-0x100]",
        prefixes: &[0x67],
        modrm: &[0x83, 0x00, 0xFF],
        segment: Segment::Ss,
        base: Some(Register::Bp),
        index: Some((Register::Di, 1)),
        displacement: 0xFFFF_FF00,
        mask: WORD,
    },
];

/// Operands of 16-bit code. The last two have an address size prefix.
const OPERANDS16: &[Operand] = &[
    Operand {
        name: "[bx]",
        prefixes: &[],
        modrm: &[0x07],
        segment: Segment::Ds,
        base: Some(Register::Bx),
        index: None,
        displacement: 0,
        mask: WORD,
    },
    Operand {
        name: "[bx+di+0x7f]",
        prefixes: &[],
        modrm: &[0x41, 0x7F],
        segment: Segment::Ds,
        base: Some(Register::Bx),
        index: Some((Register::Di, 1)),
        displacement: 0x7F,
        mask: WORD,
    },
    Operand {
        name: "[bp+si-0x80]",
        prefixes: &[],
        modrm: &[0x42, 0x80],
        segment: Segment::Ss,
        base: Some(Register::Bp),
        index: Some((Register::Si, 1)),
        displacement: 0xFFFF_FF80,
        mask: WORD,
    },
    Operand {
        name: "fs:[si+0x1234]",
        prefixes: &[0x64],
        modrm: &[0x84, 0x34, 0x12],
        segment: Segment::Fs,
        base: Some(Register::Si),
        index: None,
        displacement: 0x1234,
        mask: WORD,
    },
    Operand {
        name: "es:[ebx+ecx*2]",
        prefixes: &[0x26, 0x67],
        modrm: &[0x04, 0x4B],
        segment: Segment::Es,
        base: Some(Register::Bx),
        index: Some((Register::Cx, 2)),
        displacement: 0,
        mask: DWORD,
    },
    Operand {
        name: "[esp+4]",
        prefixes: &[0x67],
        modrm: &[0x44, 0x24, 0x04],
        segment: Segment::Ss,
        base: Some(Register::Sp),
        index: None,
        displacement: 4,
        mask: DWORD,
    },
];

/// Prefixes and opcode, and the register field, which names EDX or an opcode
/// extension.
struct Access {
    name: &'static str,
    opcode: &'static [u8],
    field: u8,
    /// The hot path of the access calls no helper.
    inline: bool,
}

const fn access(name: &'static str, opcode: &'static [u8], field: u8, inline: bool) -> Access {
    Access {
        name,
        opcode,
        field,
        inline,
    }
}

const ACCESSES: &[Access] = &[
    access("mov edx, m", &[0x8B], 2, true),
    access("mov m, edx", &[0x89], 2, true),
    access("mov dl, m", &[0x8A], 2, true),
    access("mov m, dh", &[0x88], 6, true),
    access("mov m, dx or edx", &[0x66, 0x89], 2, true),
    access("movzx edx, m8", &[0x0F, 0xB6], 2, true),
    access("movsx edx, m16", &[0x0F, 0xBF], 2, true),
    access("add edx, m", &[0x03], 2, true),
    access("cmp m, edx", &[0x39], 2, true),
    access("add m, edx", &[0x01], 2, false),
    access("inc m", &[0xFF], 0, false),
    access("push m", &[0xFF], 6, false),
    access("pop m", &[0x8F], 0, false),
    access("xadd m, edx", &[0x0F, 0xC1], 2, false),
    access("cmpxchg m, edx", &[0x0F, 0xB1], 2, false),
    access("bts m, edx", &[0x0F, 0xAB], 2, false),
    access("movups xmm2, m", &[0x0F, 0x10], 2, true),
    access("movups m, xmm2", &[0x0F, 0x11], 2, true),
    access("movsd m, xmm2", &[0xF2, 0x0F, 0x11], 2, true),
    access("paddd xmm2, m", &[0x66, 0x0F, 0xFE], 2, true),
];

fn encode(access: &Access, operand: &Operand) -> Vec<u8> {
    let mut code = operand.prefixes.to_vec();
    code.extend_from_slice(access.opcode);
    code.push(operand.modrm[0] | access.field << 3);
    code.extend_from_slice(&operand.modrm[1..]);
    code.push(0xF4);
    code
}

/// Give every data segment its own base near `base`.
fn set_bases(machine: &mut Machine, base: u64) {
    let sregs = &mut machine.cpu.sregs;
    let step = if base == 0 { 0 } else { 0x10 };
    let segments = [
        &mut sregs.ds,
        &mut sregs.es,
        &mut sregs.ss,
        &mut sregs.fs,
        &mut sregs.gs,
    ];
    for (index, segment) in segments.into_iter().enumerate() {
        segment.base = base + index as u64 * step;
    }
}

fn base_of(machine: &Machine, segment: Segment) -> u64 {
    let sregs = &machine.cpu.sregs;
    match segment {
        Segment::Ds => sregs.ds.base,
        Segment::Es => sregs.es.base,
        Segment::Ss => sregs.ss.base,
        Segment::Fs => sregs.fs.base,
        Segment::Gs => sregs.gs.base,
    }
}

fn set_register(machine: &mut Machine, register: Register, value: u32, mask: u32) {
    let regs = &mut machine.cpu.regs;
    let slot = match register {
        Register::Bx => &mut regs.rbx,
        Register::Cx => &mut regs.rcx,
        Register::Sp => &mut regs.rsp,
        Register::Bp => &mut regs.rbp,
        Register::Si => &mut regs.rsi,
        Register::Di => &mut regs.rdi,
    };
    // Bits above a 16-bit address size do not take part.
    let ignored = 0x5A5A_5A5A & !mask;
    *slot = u64::from(value & mask | ignored);
}

/// Point `operand` at the linear address `target` and fill the memory there.
/// Returns false if the address size cannot reach it.
fn place(
    machine: &mut Machine,
    pc: u64,
    base: u64,
    operand: &Operand,
    target: u64,
    index_value: u32,
) -> bool {
    machine.reset_cpu();
    set_bases(machine, base);
    let offset = (target as u32).wrapping_sub(base_of(machine, operand.segment) as u32);
    if offset & !operand.mask != 0 {
        return false;
    }
    machine.cpu.regs.rip = pc;
    machine.cpu.regs.rflags = 0x202 | 0x8D5;
    machine.cpu.regs.rdx = 0x8765_4321;
    let mut rest = offset.wrapping_sub(operand.displacement);
    if let Some((register, scale)) = operand.index {
        set_register(machine, register, index_value, operand.mask);
        rest = rest.wrapping_sub(index_value.wrapping_mul(scale));
    }
    if let Some(register) = operand.base {
        set_register(machine, register, rest, operand.mask);
    }
    let bytes: Vec<u8> = (0..0x80u32).map(|n| (n * 13 + 5) as u8).collect();
    let start = (target & !0xF).saturating_sub(0x40);
    let len = (LIMIT - start).min(bytes.len() as u64) as usize;
    machine
        .memory
        .write_slice(&bytes[..len], GuestAddress(start))
        .unwrap();
    true
}

/// Registers and memory in which the machines differ.
fn differences(native: &mut Machine, direct: &mut Machine, target: u64) -> Vec<String> {
    let (native, direct) = (state(native, target), state(direct, target));
    native
        .split(", ")
        .zip(direct.split(", "))
        .filter(|(native, direct)| native != direct)
        .map(|(native, direct)| format!("native {native}, interpreter {direct}"))
        .collect()
}

fn state(machine: &mut Machine, target: u64) -> String {
    machine.cpu.materialize_flags();
    let mut text = format!("{:x?}", machine.cpu.regs);
    let start = (target & !0xF).saturating_sub(0x40);
    let stack = machine.cpu.sregs.ss.base + machine.cpu.regs.rsp;
    for (start, len) in [(start, 0x80), ((stack & 0xFFFF_FFFF).saturating_sub(8), 16)] {
        if start < LIMIT {
            let mut bytes = vec![0u8; len.min((LIMIT - start) as usize)];
            machine
                .memory
                .read_slice(&mut bytes, GuestAddress(start))
                .unwrap();
            text.push_str(&format!(" {start:#x}: {bytes:x?}"));
        }
    }
    text
}

fn compare_operands(mode: Mode, operands: &[Operand], bases: &[u64]) {
    println!("seed={SEED:#x}");
    let mut random = Random(SEED);
    let data = mode.data();
    // Aligned, unaligned, the last bytes of a page, a page crossing, the last
    // bytes of RAM and an access that leaves RAM.
    let targets = [
        data,
        data + 1,
        data + 0xFF0,
        data + 0xFFC,
        data + 0xFFD,
        data + 0xFFF,
        LIMIT - 0x10,
        LIMIT - 4,
        LIMIT - 1,
    ];
    let mut native = Machine::new(mode);
    let mut direct = Machine::new(mode);
    let mut runs = 0;
    let mut retired = 0;
    for access in ACCESSES {
        for operand in operands {
            for &base in bases {
                let code = encode(access, operand);
                let what = format!("{} {} base={base:#x}", access.name, operand.name);
                let pc = native.load(&code);
                assert_eq!(direct.load(&code), pc);
                set_bases(&mut native, base);
                let region = native
                    .cpu
                    .jit_compile_region_with_options(true, true, None)
                    .unwrap()
                    .unwrap_or_else(|| panic!("{what}: region"));
                if access.inline {
                    assert_eq!(
                        region.profile.class_at(pc),
                        Some(InsnClass::Native),
                        "{what}: the hot path calls no helper"
                    );
                }
                for target in targets {
                    let index = random.next() as u32;
                    // The first run may miss; the second one hits where the
                    // access stays within a page of RAM.
                    for run in 0..2 {
                        if !place(&mut native, pc, base, operand, target, index) {
                            break;
                        }
                        assert!(place(&mut direct, pc, base, operand, target, index));
                        let before = native.cpu.insn_count;
                        native.cpu.jit_run_region(&region);
                        let count = native.cpu.insn_count - before;
                        for _ in 0..count {
                            assert!(matches!(direct.cpu.step(), Ok(None)), "{what}");
                        }
                        let wrong = differences(&mut native, &mut direct, target);
                        assert!(
                            wrong.is_empty(),
                            "{what} at {target:#x}, index={index:#x}, run {run}: {wrong:#?}"
                        );
                        runs += 1;
                        retired += count;
                    }
                }
            }
        }
    }
    println!("[narrow] {} runs={runs} native={retired}", mode.name());
    // Accesses that leave RAM go back to the interpreter.
    assert!(retired * 10 > runs * 7, "runs={runs} native={retired}");
}

#[test]
fn memory_operands_of_32_bit_code_match_the_interpreter() {
    compare_operands(Mode::Protected32, OPERANDS32, &[0, 0x1F_8000, 0xFFFF_F000]);
}

#[test]
fn memory_operands_of_16_bit_code_match_the_interpreter() {
    compare_operands(
        Mode::Real16,
        OPERANDS16,
        &[0, 0x7650, 0x3F_8000, 0xFFFF_F000],
    );
}

/// 32-bit code has the registers 0 to 7. The fields that extend register
/// numbers in 64-bit mode have no effect.
#[test]
fn register_extension_fields_of_32_bit_code_have_no_effect() {
    let encodings: [&[u8]; 9] = [
        // vpaddd xmm0, xmm1, xmm2 with VEX.B and the highest vvvv bit
        &[0xC4, 0xC1, 0x71, 0xFE, 0xC2],
        &[0xC4, 0xE1, 0x31, 0xFE, 0xC2],
        &[0xC4, 0xC1, 0x31, 0xFE, 0xC2],
        // vpaddd xmm0, xmm1, xmm2 with EVEX.B, EVEX.R' and the highest vvvv bit
        &[0x62, 0xD1, 0x75, 0x08, 0xFE, 0xC2],
        &[0x62, 0xE1, 0x75, 0x08, 0xFE, 0xC2],
        &[0x62, 0xC1, 0x35, 0x08, 0xFE, 0xC2],
        // vblendvps, vblendvpd and vpblendvb xmm0, xmm1, xmm2, xmm3 with bit 7
        &[0xC4, 0xE3, 0x71, 0x4A, 0xC2, 0xB0],
        &[0xC4, 0xE3, 0x71, 0x4B, 0xC2, 0xB0],
        &[0xC4, 0xE3, 0x71, 0x4C, 0xC2, 0xB0],
    ];
    let mut native = Machine::new(Mode::Protected32);
    let mut direct = Machine::new(Mode::Protected32);
    for code in encodings {
        let found = check(&mut native, &mut direct, code);
        let found = found.unwrap_or_else(|| panic!("{code:02x?}: region"));
        assert!(found.is_empty(), "{code:02x?}: {found:#?}");
    }

    // EVEX.V' has to be 1: native code leaves this encoding to the interpreter.
    let pc = native.load(&[0x90, 0x62, 0xF1, 0x75, 0x00, 0xFE, 0xC2, 0xF4]);
    let region = native
        .cpu
        .jit_compile_region_with_options(true, true, None)
        .unwrap();
    if let Some(region) = region {
        native.cpu.jit_run_region(&region);
        assert_eq!(native.cpu.regs.rip, pc + 1);
    }
}

/// `POP [ESP]` uses ESP after the increment, of which a 16-bit stack changes
/// only the lower half.
#[test]
fn pop_to_the_stack_pointer_keeps_the_upper_half_of_esp() {
    // pop word [esp]; hlt
    let code = [0x67, 0x8F, 0x04, 0x24, 0xF4];
    for (esp, incremented) in [(0x2_A000u64, 0x2_A002u64), (0x1_FFFE, 0x1_0000)] {
        let mut machine = Machine::new(Mode::Real16);
        let pc = machine.load(&code);
        let region = machine
            .cpu
            .jit_compile_region_with_options(true, true, None)
            .unwrap()
            .unwrap();
        assert!(region.profile.class_at(pc) >= Some(InsnClass::Helper));
        for native in [false, true] {
            machine.reset_cpu();
            machine.cpu.regs.rip = pc;
            machine.cpu.regs.rsp = esp;
            machine
                .memory
                .write_slice(&[0xCD, 0xAB], GuestAddress(esp & 0xFFFF))
                .unwrap();
            machine
                .memory
                .write_slice(&[0, 0], GuestAddress(incremented))
                .unwrap();
            if native {
                machine.cpu.jit_run_region(&region);
            } else {
                machine.cpu.step().unwrap();
            }
            let what = format!("esp={esp:#x} native={native}");
            assert_eq!(machine.cpu.regs.rip, pc + 4, "{what}");
            assert_eq!(machine.cpu.regs.rsp, incremented, "{what}");
            let mut word = [0; 2];
            machine
                .memory
                .read_slice(&mut word, GuestAddress(incremented))
                .unwrap();
            assert_eq!(word, [0xCD, 0xAB], "{what}");
        }
    }
}

/// The word of a bit string is at a 32-bit linear address, so a base near 4 GiB
/// and a positive bit offset select one at the start of the address space.
#[test]
fn bit_strings_of_32_bit_code_wrap_at_4gib() {
    const BASE: u64 = 0xFFFF_FFF0;
    const BIT: u32 = 2;
    let word = Mode::Protected32.data() + 0x20;
    let old = 0x1122_3344u32;
    // BT, BTS, BTR and BTC [EBX], ECX.
    for (opcode, new) in [
        (0xA3, old),
        (0xAB, old | (1 << BIT)),
        (0xB3, old & !(1 << BIT)),
        (0xBB, old ^ (1 << BIT)),
    ] {
        let mut machine = Machine::new(Mode::Protected32);
        let pc = machine.load(&[0x0F, opcode, 0x0B, 0xF4]);
        let region = machine
            .cpu
            .jit_compile_region_with_options(true, true, None)
            .unwrap()
            .unwrap();
        assert!(region.profile.class_at(pc) >= Some(InsnClass::Helper));
        for native in [false, true] {
            machine.reset_cpu();
            machine.memory.write_obj(old, GuestAddress(word)).unwrap();
            let regs = &mut machine.cpu.regs;
            (regs.rip, regs.rbx) = (pc, BASE);
            regs.rcx = (word + (1 << 32) - BASE) * 8 + u64::from(BIT);
            if native {
                machine.cpu.jit_run_region(&region);
            } else {
                machine.cpu.step().unwrap();
            }
            let what = format!("0f {opcode:02x} native={native}");
            assert_eq!(machine.cpu.regs.rip, pc + 3, "{what}");
            assert_eq!(machine.cpu.regs.rflags & 1, 1, "{what}: CF");
            let result: u32 = machine.memory.read_obj(GuestAddress(word)).unwrap();
            assert_eq!(result, new, "{what}");
        }
    }
}

#[test]
fn the_inline_tables_serve_every_code_size() {
    for mode in [Mode::Long, Mode::Protected32, Mode::Real16] {
        let mut machine = Machine::new(mode);
        let mut state = rax_smir::abi::x86_64::GuestRegs::default();
        machine.cpu.refresh_jit_fast_tlb_ptrs(&mut state, true);
        assert!(state.has_read_tlb(), "{}", mode.name());
        assert!(state.has_write_tlb(), "{}", mode.name());
        machine.cpu.refresh_jit_fast_tlb_ptrs(&mut state, false);
        assert!(!state.has_read_tlb(), "{}", mode.name());
        assert!(!state.has_write_tlb(), "{}", mode.name());
    }
}

/// Run the region at the start of `code`, then the interpreter for the same
/// number of instructions, and compare the machines. Returns the number of
/// instructions and the distance that native code moved EIP.
fn run_with_segments(mode: Mode, code: &[u8], set_up: impl Fn(&mut Machine)) -> (u64, u64) {
    let mut native = Machine::new(mode);
    let mut direct = Machine::new(mode);
    let pc = native.load(code);
    assert_eq!(direct.load(code), pc);
    set_up(&mut native);
    set_up(&mut direct);
    let region = native
        .cpu
        .jit_compile_region_with_options(true, true, None)
        .unwrap()
        .expect("region");
    let before = native.cpu.insn_count;
    native.cpu.jit_run_region(&region);
    let count = native.cpu.insn_count - before;
    for _ in 0..count {
        assert!(matches!(direct.cpu.step(), Ok(None)));
    }
    let wrong = differences(&mut native, &mut direct, mode.data() + 0x20);
    assert!(wrong.is_empty(), "{}: {wrong:#?}", mode.name());
    let segments = |machine: &Machine| {
        let sregs = &machine.cpu.sregs;
        format!(
            "{:?}",
            [&sregs.ds, &sregs.es, &sregs.fs, &sregs.gs, &sregs.ss]
        )
    };
    assert_eq!(segments(&native), segments(&direct), "{}", mode.name());
    (count, native.cpu.regs.rip - pc)
}

/// Code after the load of a segment register uses the new base in the same
/// region.
#[test]
fn a_region_continues_behind_segment_loads() {
    let data = Mode::Real16.data();
    let code = [
        0x8B, 0x2E, 0x10, 0x00, // mov bp, [0x10]
        0x8E, 0xD8, // mov ds, ax
        0x8E, 0xC3, // mov es, bx
        0x8B, 0x0E, 0x10, 0x00, // mov cx, [0x10]
        0x26, 0x89, 0x0E, 0x20, 0x00, // mov es:[0x20], cx
        0x1E, // push ds
        0x07, // pop es
        0x26, 0x01, 0x0E, 0x30, 0x00, // add es:[0x30], cx
        0xC4, 0x36, 0x40, 0x00, // les si, [0x40]
        0x26, 0x8A, 0x14, // mov dl, es:[si]
        0x0F, 0xB2, 0x26, 0x40, 0x00, // lss sp, [0x40]
        0x51, // push cx
        0xF4, // hlt
    ];
    let result = run_with_segments(Mode::Real16, &code, |machine| {
        machine.cpu.regs.rax = data >> 4;
        machine.cpu.regs.rbx = (data >> 4) + 1;
        let pointer = ((data >> 4) << 16 | 0x55) as u32;
        let address = GuestAddress(data + 0x40);
        machine.memory.write_obj(pointer, address).unwrap();
    });
    assert_eq!(result, (12, code.len() as u64 - 1));

    let data = Mode::Protected32.data();
    let table = data + 0x800;
    let code = [
        0x8B, 0x2D, 0x10, 0x00, 0x00, 0x00, // mov ebp, [0x10]
        0x8E, 0xD8, // mov ds, eax
        0x8B, 0x0D, 0x10, 0x00, 0x00, 0x00, // mov ecx, [0x10]
        0x8E, 0xC3, // mov es, ebx
        0x26, 0x89, 0x0D, 0x20, 0x00, 0x00, 0x00, // mov es:[0x20], ecx
        0xF4, // hlt
    ];
    for (base, expected) in [
        // Native code for flat segments does not add their bases.
        (0, (2, 8)),
        (0x1000, (5, code.len() as u64 - 1)),
    ] {
        let result = run_with_segments(Mode::Protected32, &code, |machine| {
            set_bases(machine, base);
            machine.cpu.sregs.gdt.base = table;
            machine.cpu.sregs.gdt.limit = 0xFFFF;
            for (index, base) in [data, data + 0x10].into_iter().enumerate() {
                // Writable data with 4 GiB and 32-bit operands.
                let descriptor = 0x00CF_9300_0000_FFFF | (base & 0xFF_FFFF) << 16;
                let address = GuestAddress(table + 8 * (index as u64 + 1));
                machine.memory.write_obj(descriptor, address).unwrap();
            }
            machine.cpu.regs.rax = 8;
            machine.cpu.regs.rbx = 16;
        });
        assert_eq!(result, expected, "segment bases {base:#x}");
    }
}

/// A loop with a call in its body whose callee calls a leaf.
fn call_tree(mode: Mode) -> Vec<u8> {
    match mode {
        Mode::Real16 | Mode::Virtual8086 => vec![
            0xB9, 0xB8, 0x0B, // mov cx, 3000
            0x51, // 3: push cx
            0xE8, 0x05, 0x00, // call 12
            0x59, // pop cx
            0x49, // dec cx
            0x75, 0xF8, // jnz 3
            0xF4, // hlt
            0x8B, 0x07, // 12: mov ax, [bx]
            0x01, 0xC8, // add ax, cx
            0x89, 0x07, // mov [bx], ax
            0xE8, 0x05, 0x00, // call 26
            0x83, 0x47, 0x04, 0x05, // add word [bx+4], 5
            0xC3, // ret
            0x31, 0xC2, // 26: xor dx, ax
            0xC3, // ret
        ],
        _ => vec![
            0xB9, 0xB8, 0x0B, 0x00, 0x00, // mov ecx, 3000
            0x51, // 5: push ecx
            0xE8, 0x05, 0x00, 0x00, 0x00, // call 16
            0x59, // pop ecx
            0x49, // dec ecx
            0x75, 0xF6, // jnz 5
            0xF4, // hlt
            0x8B, 0x03, // 16: mov eax, [ebx]
            0x01, 0xC8, // add eax, ecx
            0x89, 0x03, // mov [ebx], eax
            0xE8, 0x05, 0x00, 0x00, 0x00, // call 32
            0x83, 0x43, 0x04, 0x05, // add dword [ebx+4], 5
            0xC3, // ret
            0x31, 0xC2, // 32: xor edx, eax
            0xC3, // ret
        ],
    }
}

#[test]
fn calls_and_chained_regions_of_narrow_code_match_the_interpreter() {
    for mode in [Mode::Protected32, Mode::Real16] {
        for base in [0u64, 0x1000] {
            let code = call_tree(mode);
            let mut native = Machine::new(mode);
            let mut direct = Machine::new(mode);
            for machine in [&mut native, &mut direct] {
                machine.load(&code);
                set_bases(machine, base);
            }
            while !direct.cpu.halted {
                let _ = direct.cpu.step().unwrap();
            }
            while !native.cpu.halted {
                native.cpu.run().unwrap();
            }
            let what = format!("{} base={base:#x}", mode.name());
            assert_eq!(native.cpu.insn_count, direct.cpu.insn_count, "{what}");
            let target = base + mode.data();
            let wrong = differences(&mut native, &mut direct, target);
            assert!(wrong.is_empty(), "{what}: {wrong:#?}");
            assert!(
                native.cpu.jit_cache.values().any(Option::is_some),
                "{what}: native code"
            );
        }
    }
}
