//! V69 PRM §5.10.5. An unaligned DCZEROA faults before any translation.
//! Even when another slot writes Rs, the zero uses the packet input.
use super::packet_memory::{assert_alignment, context, function_for_isa, machine, regs};
use rax::config::{
    Endianness,
    HexagonIsa::{self, *},
};
use rax::error::MemoryAccessKind::Write;
use rax::isa::hexagon::HexagonVcpu;
use rax::smir::ir::memory::SmirMemory;
use rax::smir::ir::types::{ArchReg, HexagonReg};
use rax::smir::optimize::OptLevel;
use rax::smir::{BlockResult, ExitReason, FlatMemory, SmirInterpreter};
use rax::vm::vcpu::{CpuState, VCpu};
use vm_memory::{Bytes, GuestAddress};

const PROFILES: [HexagonIsa; 10] = [V4, V5, V55, V60, V62, V65, V66, V67, V68, V69];
const LEVELS: [OptLevel; 3] = [OptLevel::O0, OptLevel::O1, OptLevel::O2];
// LLVM 22.1.8: { r1 = #1; dczeroa(r1) }
const CODE: [u32; 2] = [0x7800_4021, 0xa0c1_c000];

fn expected(address: u32) -> [u8; 34] {
    let mut bytes = [0xa5; 34];
    if address == 0x2000 {
        bytes[1..33].fill(0);
    }
    bytes
}

fn check_cpu(level: Option<OptLevel>) {
    for profile in PROFILES {
        for endian in [Endianness::Little, Endianness::Big] {
            let (_, ram, mut initial) = machine(CODE[0], 0x2000, 0x1000, endian);
            let tail = match endian {
                Endianness::Little => CODE[1].to_le_bytes(),
                Endianness::Big => CODE[1].to_be_bytes(),
            };
            ram.write_slice(&tail, GuestAddress(0x1004)).unwrap();
            let mut cpu = HexagonVcpu::new(0, ram.clone(), profile, endian);
            for address in (0x2000..0x2020).chain([u32::MAX, 0x2000]) {
                initial.r[1] = address;
                cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
                ram.write_slice(&[0xa5; 34], GuestAddress(0x1fff)).unwrap();
                let count = cpu.instruction_count();
                let result = match level {
                    #[cfg(all(
                        feature = "smir-jit",
                        any(target_arch = "x86_64", target_arch = "aarch64")
                    ))]
                    Some(level) => cpu.step_jit(level),
                    _ => cpu.step_insn(),
                };
                let after = regs(&cpu);
                if address == 0x2000 {
                    assert!(result.unwrap().is_none());
                    assert_eq!((after.pc(), after.r[1]), (0x1008, 1));
                    assert_eq!(cpu.instruction_count(), count + 1);
                } else {
                    assert_alignment(result.unwrap_err(), 0x1000, address.into(), 32, Write);
                    assert_eq!(after.r, initial.r);
                    assert_eq!(after.pc(), 0x1000);
                    assert_eq!(cpu.instruction_count(), count);
                }
                let mut bytes = [0; 34];
                ram.read_slice(&mut bytes, GuestAddress(0x1fff)).unwrap();
                assert_eq!(
                    bytes,
                    expected(address),
                    "{profile:?} {level:?} {address:#x}"
                );
            }
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            if level.is_some() && std::env::var_os("RAX_NO_JIT").is_none() {
                let stats = cpu.jit_stats();
                assert_eq!(
                    (stats.native_packets, stats.fallbacks),
                    (2, 0),
                    "{profile:?} {level:?}"
                );
            }
        }
    }
}

#[test]
fn direct_checks_every_offset_before_zeroing_a_line() {
    check_cpu(None);
}

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn cached_native_access_rechecks_alignment_on_every_packet() {
    for level in LEVELS {
        check_cpu(Some(level));
    }
}

#[test]
fn lifted_address_is_the_original_input_and_faults_restore_the_packet() {
    let (_, _, mut initial) = machine(CODE[0], 0x2000, 0x1000, Endianness::Little);
    for isa in PROFILES {
        for level in LEVELS {
            let f = function_for_isa(&CODE, level, isa);
            let block = f.entry_block().unwrap();
            for address in (0x2000..0x2020).chain([u32::MAX]) {
                initial.r[1] = address;
                let mut state = context(&initial);
                let mut memory = FlatMemory::new(0x4000);
                memory.write(0x1fff, &[0xa5; 34]).unwrap();
                let exit = SmirInterpreter::new().execute_block(&mut state, &mut memory, block);
                let base = state.read_arch_reg(ArchReg::Hexagon(HexagonReg::R(1)));
                if address == 0x2000 {
                    assert!(
                        matches!(exit, BlockResult::Exit(ExitReason::Halt)),
                        "{exit:?}"
                    );
                    assert_eq!((base, state.insn_count), (1, 1));
                } else {
                    assert!(
                        matches!(exit, BlockResult::Exit(ExitReason::AlignmentFault {
                        pc: 0x1000, address: a, alignment: 32, access: Write
                    }) if a == u64::from(address)),
                        "{isa:?} {level:?} {address:#x} {exit:?}"
                    );
                    assert_eq!(
                        (base, state.insn_count, state.pc),
                        (address.into(), 0, 0x1000)
                    );
                }
                let mut bytes = [0; 34];
                memory.read(0x1fff, &mut bytes).unwrap();
                assert_eq!(bytes, expected(address));
            }
        }
    }
}
