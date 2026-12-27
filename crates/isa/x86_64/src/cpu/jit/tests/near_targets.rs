//! Near transfers to a target that raises #GP: one beyond the limit of CS, or
//! one that is not canonical in 64-bit code. The transfer itself faults, so that
//! native code must not complete any part of it.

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

/// Highest target of a transfer in `mode` and an address behind it.
fn boundary(mode: Mode) -> (u64, u64) {
    match mode {
        Mode::Long => (0x7FFF_FFFF_FFFF, 0x8000_0000_0000),
        Mode::Protected32 => (0x3F_FFFF, 0x40_0000),
        Mode::Real16 | Mode::Virtual8086 => (0xFFFF, 0x1_0000),
    }
}

fn encode(mode: Mode, transfer: &[u8], source: Source, pc: u64, target: u64) -> Vec<u8> {
    let mut code = Vec::new();
    if mode == Mode::Real16 {
        code.push(0x66);
    }
    code.extend_from_slice(transfer);
    match (mode, code.last_mut().unwrap()) {
        // The operand at BX with 16-bit addresses.
        (Mode::Real16, modrm @ (0x13 | 0x23)) if source == Source::Memory => *modrm += 4,
        _ => {}
    }
    if source == Source::Relative {
        let next = pc + code.len() as u64 + 4;
        code.extend_from_slice(&(target.wrapping_sub(next) as u32).to_le_bytes());
    }
    code
}

fn prepare(machine: &mut Machine, pc: u64, target: u64) {
    machine.reset_cpu();
    let mode = machine.mode;
    let size = if mode == Mode::Long { 8 } else { 4 };
    let cpu = &mut machine.cpu;
    if mode == Mode::Protected32 {
        cpu.sregs.cs.limit = boundary(mode).0 as u32;
    }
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

#[test]
fn a_refused_target_leaves_native_code_in_front_of_the_transfer() {
    for mode in [Mode::Long, Mode::Protected32, Mode::Real16] {
        for (transfer, source) in TRANSFERS {
            // No displacement of 32 bits leaves the canonical addresses.
            if mode == Mode::Long && source == Source::Relative {
                continue;
            }
            for allow_call in [false, true] {
                let (last, beyond) = boundary(mode);
                for (target, refused) in [(last, false), (beyond, true)] {
                    let mut machine = Machine::new(mode);
                    let pc = machine.load(&[0x90]);
                    let code = encode(mode, transfer, source, pc, target);
                    let what = format!("{mode:?} {code:02X?} allow_call={allow_call}");
                    machine.memory.write_slice(&code, GuestAddress(pc)).unwrap();
                    prepare(&mut machine, pc, target);
                    let before = format!("{:x?}", machine.cpu.regs);
                    let pointer = machine.cpu.regs.rsp;
                    let stack_before = stack(&machine, pointer);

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
                            continue;
                        }
                    }
                    if refused {
                        assert_eq!(format!("{:x?}", machine.cpu.regs), before, "{what}");
                        assert_eq!(stack(&machine, pointer), stack_before, "{what}: stack");
                    }
                    let result = machine.cpu.step();
                    if refused {
                        assert!(
                            matches!(result, Err(Error::GeneralProtection { error_code: 0 })),
                            "{what}: {result:?}"
                        );
                    }
                }
            }
        }
    }
}

/// A conditional branch that is not taken checks no target.
#[test]
fn a_branch_to_a_refused_target_that_is_not_taken_continues() {
    for mode in [Mode::Protected32, Mode::Real16] {
        let mut machine = Machine::new(mode);
        let pc = machine.load(&[0x90]);
        let (_, beyond) = boundary(mode);
        let code = encode(mode, &[0x0F, 0x84], Source::Relative, pc, beyond);
        // mov cl, 5 in front of the branch is native in any case.
        let mut program = vec![0xB1, 0x05];
        program.extend_from_slice(&encode(
            mode,
            &[0x0F, 0x84],
            Source::Relative,
            pc + 2,
            beyond,
        ));
        assert_eq!(program.len(), code.len() + 2);
        program.push(0xF4); // hlt
        machine
            .memory
            .write_slice(&program, GuestAddress(pc))
            .unwrap();
        for zf in [0, ZF] {
            prepare(&mut machine, pc, beyond);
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
/// of CS. Compatibility mode has the same region key for every limit, so that a
/// region is also entered with another limit than the one at its compilation.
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
                if !reuses_regions {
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
