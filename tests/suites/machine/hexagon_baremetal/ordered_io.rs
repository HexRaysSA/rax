//! Device memory preserves transaction order (V69 §§5.5 and 5.10.1).
//! An I/O register may read status unrelated to the data just written.
use super::{machine, regs};
use rax::config::{
    Endianness,
    HexagonIsa::{self, *},
};
use rax::isa::hexagon::HexagonVcpu;
use rax::vm::snapshot::EmulatorState;
use rax::vm::vcpu::{CpuState, VCpu, VcpuExit};
use std::sync::Arc;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

const UART: u32 = 0xf000_0000;
const DEBUG: u32 = rax::devices::map::HEXAGON_DEBUG_MMIO_BASE as u32;

fn cpu_for(
    ram: &Arc<GuestMemoryMmap>,
    isa: HexagonIsa,
    endian: Endianness,
    hvm: bool,
) -> HexagonVcpu {
    if hvm {
        HexagonVcpu::new_hvm(0, ram.clone(), isa, endian)
    } else {
        HexagonVcpu::new(0, ram.clone(), isa, endian)
    }
}

fn checkpoint(cpu: &mut HexagonVcpu, mut restored: HexagonVcpu) {
    let saved = cpu.capture_backend_context().unwrap().unwrap();
    let state = cpu.get_state().unwrap();
    restored
        .restore_checkpoint_context(&state, &EmulatorState::default(), Some(&saved))
        .unwrap();
    *cpu = restored;
}

#[test]
fn ordered_write_read_keeps_one_device_write_across_every_resume_phase() {
    // LLVM 22 for V65, { memb(r1++#1)=r2; r24=memb(r4++#1) }:mem_noshuf
    for isa in [V65, V66, V67, V68, V69] {
        for endian in [Endianness::Little, Endianness::Big] {
            for hvm in [false, true] {
                for (port, input) in [(UART, DEBUG), (DEBUG, UART), (UART, UART)] {
                    let (_, ram, mut before) = machine(0xab01_4208, port, 0x1000, endian);
                    let last = 0x9b04_c038u32;
                    let code = match endian {
                        Endianness::Little => last.to_le_bytes(),
                        Endianness::Big => last.to_be_bytes(),
                    };
                    ram.write_slice(&code, GuestAddress(0x1004)).unwrap();
                    before.r[4] = input;
                    before.r[24] = 0xaa;
                    let fresh = || cpu_for(&ram, isa, endian, hvm);
                    let mut cpu = fresh();
                    cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
                    let suspended = |cpu: &HexagonVcpu| {
                        assert_eq!(regs(cpu).r, before.r);
                        assert_eq!(cpu.current_pc(), 0x1000);
                        assert_eq!(cpu.instruction_count(), 0);
                    };
                    let Some(VcpuExit::MmioWrite { addr, data }) = cpu.step_insn().unwrap() else {
                        panic!("missing store")
                    };
                    assert_eq!((addr, data), (u64::from(port), vec![0x44]));
                    suspended(&cpu);
                    checkpoint(&mut cpu, fresh());
                    // Even a changed packet in RAM must not repeat the store.
                    ram.write_slice(&[0; 8], GuestAddress(0x1000)).unwrap();
                    for reply in [&[][..], &[0x81][..]] {
                        assert!(matches!(cpu.step_insn().unwrap(),
                            Some(VcpuExit::MmioRead{addr,size:1}) if addr==u64::from(input)));
                        suspended(&cpu);
                        checkpoint(&mut cpu, fresh());
                        cpu.complete_io_in(reply);
                        checkpoint(&mut cpu, fresh());
                        suspended(&cpu);
                    }
                    assert!(cpu.step_insn().unwrap().is_none());
                    let result = regs(&cpu);
                    assert_eq!(result.r[1], port + 1);
                    assert_eq!(result.r[4], input + 1);
                    assert_eq!(result.r[24], 0xffff_ff81);
                    assert_eq!((cpu.current_pc(), cpu.instruction_count()), (0x1008, 1));
                }
            }
        }
    }
}

#[test]
fn forwarded_device_store_with_count_write_survives_acknowledgement() {
    // { pktcountlo=r6; r5=#3; memw(r1)=r5.new }
    for hvm in [false, true] {
        let endian = Endianness::Little;
        let (_, ram, mut before) = machine(0x6226_4012, UART, 0x1000, endian);
        ram.write_obj(0x7800_4065u32.to_le(), GuestAddress(0x1004))
            .unwrap();
        ram.write_obj(0xa1a1_d200u32.to_le(), GuestAddress(0x1008))
            .unwrap();
        let fresh = || cpu_for(&ram, V68, endian, hvm);
        let mut cpu = fresh();
        before.r[6] = 0x1234;
        cpu.set_state(&CpuState::hexagon(before)).unwrap();
        assert!(matches!(cpu.step_insn().unwrap(),
            Some(VcpuExit::MmioWrite{addr,data}) if addr==u64::from(UART) && data==3u32.to_le_bytes()));
        checkpoint(&mut cpu, fresh());
        assert_eq!(regs(&cpu).c[18], 0);
        assert!(cpu.step_insn().unwrap().is_none());
        let result = regs(&cpu);
        assert_eq!((result.r[5], result.c[18]), (3, 0x1234));
        assert_eq!((cpu.current_pc(), cpu.instruction_count()), (0x100c, 1));
    }
}

#[test]
fn faulting_or_cancelled_slots_do_not_leak_device_requests() {
    // The disabled slot has a misaligned address. With both enabled,
    // a bad load must cancel the buffered store before its first exit.
    for (store, load, left, right) in [
        (0xa181_4200, 0x9184_c018u32, UART, UART + 1),
        (0xa181_4200, 0x4184_c018, UART, UART + 1),
        (0x4081_4200, 0x9184_c018, UART + 1, UART),
    ] {
        let (mut cpu, ram, mut before) = machine(store, left, 0x1000, Endianness::Little);
        before.r[4] = right;
        before.r[24] = 42;
        cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
        ram.write_obj(load.to_le(), GuestAddress(0x1004)).unwrap();
        let exit = cpu.step_insn();
        assert_eq!(regs(&cpu).r, before.r);
        assert_eq!(cpu.current_pc(), 0x1000);
        assert_eq!(cpu.instruction_count(), 0);
        let expected = if store == 0x4081_4200 {
            assert!(matches!(
                exit,
                Ok(Some(VcpuExit::MmioRead {
                    addr: 0xf000_0000,
                    size: 4
                }))
            ));
            cpu.complete_io_in(&123u32.to_le_bytes());
            123
        } else if load == 0x4184_c018 {
            assert!(matches!(
                exit,
                Ok(Some(VcpuExit::MmioWrite {
                    addr: 0xf000_0000,
                    ..
                }))
            ));
            42
        } else {
            assert!(matches!(
                exit,
                Err(rax::error::Error::AlignmentFault {
                    pc: 0x1000,
                    address: 0xf000_0001,
                    alignment: 4,
                    access: rax::error::MemoryAccessKind::Read
                })
            ));
            continue;
        };
        assert!(cpu.step_insn().unwrap().is_none());
        assert_eq!(regs(&cpu).r[24], expected);
        assert_eq!((cpu.current_pc(), cpu.instruction_count()), (0x1008, 1));
    }
}
