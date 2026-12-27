//! Near transfers to a target that raises #GP: one beyond the limit of CS, or
//! one that is not canonical in 64-bit code. The transfer itself faults, so that
//! native code must not complete any part of it.

use super::batches::repeats_native_code;
use super::census::machine::{Machine, Mode};
use super::*;
use rax_core::error::Error;
use vm_memory::{Bytes, GuestAddress};

const ZF: u64 = 1 << 6;

/// Where a transfer finds its target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Source {
    Ecx,
    /// The operand at (E)BX.
    Memory,
    Stack,
    /// A displacement of 32 bits at the end of the instruction.
    Relative,
}

/// Transfers with an operand size of 32 bits, or 64 bits in 64-bit code.
const TRANSFERS: [(&[u8], Source); 9] = [
    (&[0xC3], Source::Stack),
    (&[0xC2, 0x08, 0x00], Source::Stack),
    (&[0xFF, 0xD1], Source::Ecx),
    (&[0xFF, 0xE1], Source::Ecx),
    (&[0xFF, 0x13], Source::Memory),
    (&[0xFF, 0x23], Source::Memory),
    (&[0xE8], Source::Relative),
    (&[0xE9], Source::Relative),
    (&[0x0F, 0x84], Source::Relative), // je
];

/// The code that contains a transfer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Code {
    Long,
    /// 32-bit code in long mode.
    Compatibility,
    Protected32,
    Real16,
}

impl Code {
    fn machine(self) -> Machine {
        Machine::new(match self {
            Self::Long | Self::Compatibility => Mode::Long,
            Self::Protected32 => Mode::Protected32,
            Self::Real16 => Mode::Real16,
        })
    }

    /// Highest target of a transfer and an address behind it.
    fn boundary(self) -> (u64, u64) {
        match self {
            Self::Long => (0x7FFF_FFFF_FFFF, 0x8000_0000_0000),
            Self::Compatibility | Self::Protected32 => (0x3F_FFFF, 0x40_0000),
            Self::Real16 => (0xFFFF, 0x1_0000),
        }
    }

    /// Put `cpu` into this code, whose segment ends at the boundary.
    fn enter(self, cpu: &mut X86_64Vcpu) {
        if self == Self::Compatibility {
            (cpu.sregs.cs.l, cpu.sregs.cs.db) = (false, true);
            cpu.sregs.ss.db = true;
            cpu.set_apx_enabled(false);
        }
        if self != Self::Long {
            cpu.sregs.cs.limit = self.boundary().0 as u32;
        }
    }
}

fn encode(code: Code, transfer: &[u8], source: Source, pc: u64, target: u64) -> Vec<u8> {
    let is_16_bit = code == Code::Real16;
    let mut code = Vec::new();
    if is_16_bit {
        code.push(0x66);
    }
    code.extend_from_slice(transfer);
    match code.last_mut().unwrap() {
        // The operand at BX with 16-bit addresses.
        modrm @ (0x13 | 0x23) if is_16_bit && source == Source::Memory => *modrm += 4,
        _ => {}
    }
    if source == Source::Relative {
        let next = pc + code.len() as u64 + 4;
        code.extend_from_slice(&(target.wrapping_sub(next) as u32).to_le_bytes());
    }
    code
}

fn prepare(machine: &mut Machine, code: Code, pc: u64, target: u64) {
    machine.reset_cpu();
    let size = if code == Code::Long { 8 } else { 4 };
    let cpu = &mut machine.cpu;
    code.enter(cpu);
    cpu.regs.rip = pc;
    cpu.regs.rcx = target;
    cpu.regs.rflags |= ZF;
    for address in [cpu.regs.rbx, cpu.regs.rsp] {
        machine
            .memory
            .write_slice(&target.to_le_bytes()[..size], GuestAddress(address))
            .unwrap();
    }
}

/// The stack around `pointer`, where a CALL stores its return address.
fn stack(machine: &Machine, pointer: u64) -> [u8; 32] {
    let mut bytes = [0; 32];
    machine
        .memory
        .read_slice(&mut bytes, GuestAddress(pointer - 16))
        .unwrap();
    bytes
}

fn compile(cpu: &mut X86_64Vcpu, allow_call: bool) -> Option<JitRegion> {
    cpu.jit_compile_region_with_options(true, allow_call, None)
        .unwrap()
}

/// Run the prepared transfer in a region. It either ends at `target` or leaves
/// everything as it is for the interpreter, which raises #GP.
fn check_transfer(
    machine: &mut Machine,
    source: Source,
    allow_call: bool,
    target: u64,
    refused: bool,
    what: &str,
) {
    let before = format!("{:x?}", machine.cpu.regs);
    let pointer = machine.cpu.regs.rsp;
    let stack_before = stack(machine, pointer);

    let region = compile(&mut machine.cpu, allow_call);
    // A region needs an operation of its own.
    assert!(region.is_some() || source == Source::Relative, "{what}");
    if let Some(region) = region {
        let retired = machine.cpu.insn_count;
        machine.cpu.jit_run_region_native_with_budget(&region, 1);
        let retired = machine.cpu.insn_count - retired;
        assert_eq!(retired, u64::from(!refused), "{what}: retired");
        if !refused {
            assert_eq!(machine.cpu.regs.rip, target, "{what}");
            return;
        }
    }
    if refused {
        assert_eq!(format!("{:x?}", machine.cpu.regs), before, "{what}");
        assert_eq!(stack(machine, pointer), stack_before, "{what}: stack");
    }
    let result = machine.cpu.step();
    if refused {
        assert!(
            matches!(result, Err(Error::GeneralProtection { error_code: 0 })),
            "{what}: {result:?}"
        );
    }
}

#[test]
fn a_refused_target_leaves_native_code_in_front_of_the_transfer() {
    for mode in [
        Code::Long,
        Code::Compatibility,
        Code::Protected32,
        Code::Real16,
    ] {
        let mut machine = mode.machine();
        for (transfer, source) in TRANSFERS {
            // No displacement of 32 bits leaves the canonical addresses.
            if mode == Code::Long && source == Source::Relative {
                continue;
            }
            for allow_call in [false, true] {
                let (last, beyond) = mode.boundary();
                for (target, refused) in [(last, false), (beyond, true)] {
                    let pc = machine.load(&[0x90]);
                    let mut code = encode(mode, transfer, source, pc, target);
                    let what = format!("{mode:?} {code:02X?} allow_call={allow_call}");
                    // HLT ends the region behind the transfer.
                    code.push(0xF4);
                    machine.memory.write_slice(&code, GuestAddress(pc)).unwrap();
                    prepare(&mut machine, mode, pc, target);
                    check_transfer(&mut machine, source, allow_call, target, refused, &what);
                }
            }
        }
    }
}

/// The same transfers with an operand size of 16 bits, in a code segment that is
/// shorter than the range of their targets.
#[test]
fn a_refused_target_of_16_bits_leaves_native_code_in_front_of_the_transfer() {
    const PC: u64 = 0x2000;
    const LAST: u64 = 0x3FFF;
    for (mode, is_32_bit) in [
        (Mode::Protected32, true),
        (Mode::Protected32, false),
        (Mode::Long, true),
        (Mode::Long, false),
    ] {
        let mut machine = Machine::new(mode);
        for (transfer, source) in TRANSFERS {
            for allow_call in [false, true] {
                for (target, refused) in [(LAST, false), (LAST + 1, true)] {
                    let mut code = Vec::new();
                    if is_32_bit {
                        code.push(0x66);
                    } else if source == Source::Memory {
                        code.push(0x67); // the operand at EBX
                    }
                    code.extend_from_slice(transfer);
                    if source == Source::Relative {
                        let next = PC + code.len() as u64 + 2;
                        let displacement = target.wrapping_sub(next) as u16;
                        code.extend_from_slice(&displacement.to_le_bytes());
                    }
                    let what = format!(
                        "{mode:?} is_32_bit={is_32_bit} {code:02X?} allow_call={allow_call}"
                    );
                    code.push(0xF4); // hlt
                    let base = machine.load(&code) - PC;

                    let cpu = &mut machine.cpu;
                    let cs = &mut cpu.sregs.cs;
                    (cs.l, cs.db, cs.base) = (false, is_32_bit, base);
                    cs.limit = LAST as u32;
                    cpu.sregs.ss.db = true;
                    cpu.set_apx_enabled(false);
                    cpu.regs.rip = PC;
                    cpu.regs.rcx = 0xABCD_0000 | target;
                    cpu.regs.rflags |= ZF;
                    for address in [cpu.regs.rbx, cpu.regs.rsp] {
                        machine
                            .memory
                            .write_slice(&(target as u16).to_le_bytes(), GuestAddress(address))
                            .unwrap();
                    }
                    check_transfer(&mut machine, source, allow_call, target, refused, &what);
                }
            }
        }
    }
}

/// A conditional branch that is not taken checks no target.
#[test]
fn a_branch_to_a_refused_target_that_is_not_taken_continues() {
    for mode in [Code::Compatibility, Code::Protected32, Code::Real16] {
        let mut machine = mode.machine();
        let pc = machine.load(&[0x90]);
        let (_, beyond) = mode.boundary();
        // mov cl, 5 in front of the branch is native in any case.
        let mut program = vec![0xB1, 0x05];
        program.extend_from_slice(&encode(
            mode,
            &[0x0F, 0x84],
            Source::Relative,
            pc + 2,
            beyond,
        ));
        program.push(0xF4); // hlt
        machine
            .memory
            .write_slice(&program, GuestAddress(pc))
            .unwrap();
        for zf in [0, ZF] {
            prepare(&mut machine, mode, pc, beyond);
            machine.cpu.regs.rflags = 0x202 | zf;
            let region = compile(&mut machine.cpu, true).expect("region");
            machine.cpu.jit_run_region_native_with_budget(&region, 1);
            assert_eq!(machine.cpu.regs.rcx as u8, 5, "{mode:?}");
            let result = if machine.cpu.regs.rip == pc + 2 {
                machine.cpu.step().map(|_| ())
            } else {
                Ok(())
            };
            if zf == 0 {
                assert!(result.is_ok(), "{mode:?}: {result:?}");
                assert_eq!(machine.cpu.regs.rip, pc + program.len() as u64 - 1);
            } else {
                assert!(
                    matches!(result, Err(Error::GeneralProtection { error_code: 0 })),
                    "{mode:?}: {result:?}"
                );
            }
        }
    }
}

/// Native code ends in front of the first instruction with a byte behind the limit
/// of CS. Compatibility mode has the same region key for every limit, so that the
/// region table can return one for another limit, which must not be entered.
#[test]
fn native_code_ends_at_the_limit_of_the_code_segment() {
    const PC: u64 = 0x2000;
    // INC EDX; MOV ESI, imm32; INC EDX
    let code = [&[0x42u8; 6][..], &[0xBE, 1, 2, 3, 4], &[0x42; 6], &[0xF4]].concat();
    for mode in [Mode::Protected32, Mode::Long] {
        let mut machine = Machine::new(mode);
        let base = machine.load(&code);
        let limits = |length: u64| (PC + length - 1) as u32;
        for reuses_regions in [false, true] {
            for length in 1..=code.len() as u64 {
                machine.reset_cpu();
                let cpu = &mut machine.cpu;
                let cs = &mut cpu.sregs.cs;
                (cs.l, cs.db, cs.base) = (false, true, base - PC);
                cpu.set_apx_enabled(false);
                cpu.regs.rip = PC;
                cpu.jit_cache.clear();
                // From the segment with all bytes of the code, or from this one.
                cpu.sregs.cs.limit = limits(if reuses_regions {
                    code.len() as u64
                } else {
                    length
                });
                let region = compile(cpu, true).map(Arc::new);
                cpu.jit_cache.insert(cpu.jit_cache_key(PC), region);
                cpu.sregs.cs.limit = limits(length);
                let known = cpu.jit_cache.get(&cpu.jit_cache_key(PC)).cloned();
                let region = known.flatten();
                let region = region.filter(|region| cpu.jit_source_pages_accessible(region));
                let before = cpu.insn_count;
                if let Some(region) = &region {
                    cpu.jit_run_region_native_with_budget(region, 1);
                }
                let complete = match length {
                    0..6 => length,
                    6..11 => 6,
                    _ => length - 4,
                };
                let label = format!("{mode:?} {length} bytes, reuses={reuses_regions}");
                let retired = cpu.insn_count - before;
                assert!(retired <= complete, "{label}: {retired}");
                if reuses_regions && length < code.len() as u64 {
                    assert!(region.is_none(), "{label}");
                } else {
                    // HLT is the last instruction.
                    assert_eq!(retired, complete.min(13), "{label}");
                }
                if length < code.len() as u64 {
                    while cpu.insn_count - before < complete {
                        cpu.step().unwrap();
                    }
                    let result = cpu.step();
                    assert!(
                        matches!(result, Err(Error::GeneralProtection { error_code: 0 })),
                        "{label}: {result:?}"
                    );
                }
            }
        }
    }
}

const LOOP: u64 = 0x10_0000;
const FUNCTION: u64 = 0x10_1000;

/// 32-bit code in long mode that calls a function `passes` times, in a segment
/// that ends at `limit`.
fn calls(passes: u64, limit: u64) -> Machine {
    let mut machine = Code::Compatibility.machine();
    // SUB EDI, 1; JZ to the HLT; CALL; JMP to the start; HLT
    let mut program = vec![0x83, 0xEF, 1, 0x74, 7, 0xE8];
    program.extend(((FUNCTION - LOOP - 10) as u32).to_le_bytes());
    program.extend([0xEB, 0xF4, 0xF4]);
    // ADD ESI, 3; RET
    let function = [0x83, 0xC6, 3, 0xC3];
    let memory = &machine.memory;
    memory.write_slice(&program, GuestAddress(LOOP)).unwrap();
    memory
        .write_slice(&function, GuestAddress(FUNCTION))
        .unwrap();
    start(&mut machine, passes, limit);
    machine
}

fn start(machine: &mut Machine, passes: u64, limit: u64) {
    let cpu = &mut machine.cpu;
    Code::Compatibility.enter(cpu);
    cpu.sregs.cs.limit = limit as u32;
    cpu.halted = false;
    (cpu.regs.rip, cpu.regs.rsi, cpu.regs.rdi) = (LOOP, 0, passes);
}

fn run_to_halt(machine: &mut Machine) {
    while !machine.cpu.halted {
        machine.cpu.run_loop().unwrap();
    }
}

/// Native code contains the direct branches of 32-bit code in long mode, and it
/// is not used for a segment that ends in front of one of their targets.
#[test]
fn native_code_of_a_segment_with_a_limit_contains_its_branches() {
    const PASSES: u64 = 3000;
    const FEW: u64 = 16;
    let calls_of = |passes: u64| (passes - 1) * 3;
    let mut machine = calls(PASSES, 0x1F_FFFF);
    run_to_halt(&mut machine);
    for limit in [0x1F_FFFF, FUNCTION + 3, 0x1F_FFFF] {
        // Another limit needs other regions first.
        for is_warm in [false, true] {
            start(&mut machine, PASSES, limit);
            let interpreted = machine.cpu.interpreted;
            let retired = machine.cpu.insn_count;
            run_to_halt(&mut machine);
            assert_eq!(machine.cpu.regs.rsi, calls_of(PASSES), "{limit:#x}");
            let retired = machine.cpu.insn_count - retired;
            assert_eq!(retired, (PASSES - 1) * 6 + 3, "{limit:#x}");
            let interpreted = machine.cpu.interpreted - interpreted;
            assert!(
                !is_warm || interpreted < FEW || repeats_native_code(),
                "{limit:#x}: {interpreted}"
            );
        }
    }

    // The last byte of the function is behind the limit, and then all of it.
    for (limit, rip, sum) in [(FUNCTION + 2, FUNCTION + 3, 3), (FUNCTION - 1, LOOP + 5, 0)] {
        start(&mut machine, PASSES, limit);
        let error = machine.cpu.run_loop().unwrap_err().to_string();
        assert!(
            error.contains("delivering vector 13"),
            "{limit:#x}: {error}"
        );
        let regs = &machine.cpu.regs;
        assert_eq!((regs.rip, regs.rsi), (rip, sum), "{limit:#x}");
        assert_eq!(regs.rdi, PASSES - 1, "{limit:#x}");
    }
}

/// Time of one pass.
#[test]
#[ignore = "measurement"]
fn measure_calls_of_a_segment_with_a_limit() {
    const PASSES: u64 = 3_000_000;
    for limit in [u64::from(u32::MAX), 0x1F_FFFF] {
        let mut machine = calls(3000, limit);
        run_to_halt(&mut machine);
        start(&mut machine, PASSES, limit);
        let begin = std::time::Instant::now();
        run_to_halt(&mut machine);
        let picoseconds = begin.elapsed().as_nanos() * 1000 / u128::from(PASSES);
        println!("[limit] {limit:#x}: {picoseconds} ps per pass");
    }
}

/// A region contains the limit of its direct branches.
#[test]
fn regions_of_different_limits_have_different_keys() {
    let mut machine = Machine::new(Mode::Protected32);
    let mut keys = JitHashSet::default();
    for limit in [
        u32::MAX,
        0xFFFF,
        0xFFFE,
        0xF_FFFF,
        0x10_0FFF,
        0xFFFF_EFFF,
        0x0FFF_FFFF,
        0,
    ] {
        machine.cpu.sregs.cs.limit = limit;
        assert!(keys.insert(machine.cpu.jit_mode_tag()), "{limit:#x}");
    }
}
