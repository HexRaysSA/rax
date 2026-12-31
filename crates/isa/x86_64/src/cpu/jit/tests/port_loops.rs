//! Loops that transfer a byte through a port in every pass. The owner of the CPU
//! gets each of them, and native code goes on behind its reply.

use rax_contracts::{VCpu, VcpuExit};
use vm_memory::{Bytes, GuestAddress};

use super::X86_64Vcpu;
use super::batches::repeats_native_code;
use super::census::machine::{Machine, Mode};

const CODE: u64 = 0x10_0000;
const BUFFER: u64 = 0x20_0000;
const PORT: u16 = 0x3F8;

/// The transfer of one byte.
const TRANSFERS: [(&str, u8); 4] = [("IN", 0xEC), ("OUT", 0xEE), ("INSB", 0x6C), ("OUTSB", 0x6E)];

fn machine(mode: Mode, transfer: u8) -> Machine {
    let mut machine = Machine::new(mode);
    // The transfer; ADD AL, 3; SUB EBX, 1; JNZ to the start; HLT
    let code = [transfer, 0x04, 3, 0x83, 0xEB, 1, 0x75, 0xF8, 0xF4];
    let bytes: Vec<u8> = (0..0x2000).map(|n| (n * 5 + 1) as u8).collect();
    let memory = &machine.memory;
    memory.write_slice(&code, GuestAddress(CODE)).unwrap();
    memory.write_slice(&bytes, GuestAddress(BUFFER)).unwrap();
    machine.cpu.set_apx_enabled(false);
    machine
}

fn start(machine: &mut Machine, passes: u64) {
    let cpu = &mut machine.cpu;
    cpu.halted = false;
    let regs = &mut cpu.regs;
    (regs.rip, regs.rbx, regs.rdx) = (CODE, passes, PORT.into());
    (regs.rsi, regs.rdi) = (BUFFER, BUFFER);
}

/// Execute the loop with `run`. Returns a sum over the transfers in their order.
fn transfer(
    machine: &mut Machine,
    mut run: impl FnMut(&mut X86_64Vcpu) -> Option<VcpuExit>,
) -> u64 {
    let cpu = &mut machine.cpu;
    let mut sum = 0u64;
    let mut input = 7u8;
    while !cpu.halted {
        let byte = match run(cpu) {
            Some(VcpuExit::IoOut { port: PORT, data }) => {
                cpu.complete_io_out().unwrap();
                data[0]
            }
            Some(VcpuExit::IoIn {
                port: PORT,
                size: 1,
            }) => {
                input = input.wrapping_mul(13).wrapping_add(1);
                cpu.complete_io_in(&[input]);
                input
            }
            // The run loop also returns `Hlt` at the end of a time slice.
            Some(VcpuExit::Hlt) | None => continue,
            exit => panic!("{exit:?}"),
        };
        sum = sum.wrapping_mul(31).wrapping_add(byte.into());
    }
    cpu.materialize_flags();
    sum
}

fn state(machine: &Machine) -> [u64; 8] {
    let (cpu, regs) = (&machine.cpu, &machine.cpu.regs);
    [
        regs.rip,
        regs.rax,
        regs.rbx,
        regs.rsi,
        regs.rdi,
        regs.rflags,
        cpu.insn_count,
        machine.memory.read_obj(GuestAddress(BUFFER + 8)).unwrap(),
    ]
}

#[test]
fn loops_with_ports_stay_in_native_code() {
    const PASSES: u64 = 1000;
    /// At the start and at the end, and a time slice can end everywhere.
    const FEW: u64 = 16;
    for mode in [Mode::Long, Mode::Protected32] {
        for (name, instruction) in TRANSFERS {
            let label = format!("{name} {}", mode.name());
            let mut native = machine(mode, instruction);
            let mut direct = machine(mode, instruction);
            for repetition in 0..2 {
                start(&mut native, PASSES);
                start(&mut direct, PASSES);
                let interpreted = native.cpu.interpreted;
                let sum = transfer(&mut native, |cpu| Some(cpu.run().unwrap()));
                let expected = transfer(&mut direct, |cpu| cpu.step().unwrap());
                assert_eq!(sum, expected, "{label}");
                assert_eq!(state(&native), state(&direct), "{label}");
                let interpreted = native.cpu.interpreted - interpreted;
                assert!(
                    repetition == 0 || interpreted < FEW || repeats_native_code(),
                    "{label}: {interpreted}"
                );
            }
        }
    }
}

/// The function that a region calls ends its run with a port access. The stores in
/// front of it stay behind the comparison.
#[cfg(target_arch = "x86_64")]
#[test]
fn verified_regions_end_with_the_port_access_of_a_function() {
    const STORED: u32 = 0x5EED_CAFE;
    for mode in [Mode::Long, Mode::Protected32] {
        for (name, instruction) in TRANSFERS {
            let label = format!("{name} {}", mode.name());
            // STOSD; CALL of the function behind NOP and HLT, which is STOSD, the
            // transfer and RET
            let code = [0xAB, 0xE8, 2, 0, 0, 0, 0x90, 0xF4, 0xAB, instruction, 0xC3];
            let [mut native, mut direct] = [(); 2].map(|()| {
                let mut machine = Machine::new(mode);
                machine.load(&code);
                let regs = &mut machine.cpu.regs;
                (regs.rax, regs.rdx) = (STORED.into(), PORT.into());
                (regs.rsi, regs.rdi) = (mode.data() + 0x20, mode.data());
                machine
            });
            for _ in 0..3 {
                assert!(direct.cpu.step().unwrap().is_none(), "{label}");
            }
            let expected = direct.cpu.step().unwrap();
            assert!(expected.is_some(), "{label}");

            // The region calls the function instead of ending with the CALL.
            native.cpu.set_jit_chained_calls(false);
            let region = native.cpu.jit_compile_region().unwrap().unwrap();
            // A region that accesses a port itself is not compared.
            assert!(!region.uses_io, "{label}");
            native.cpu.jit_run_region_verified(&region);
            let exit = native.cpu.jit_callout_exit.take();
            assert_eq!(format!("{exit:?}"), format!("{expected:?}"), "{label}");
            assert_eq!(native.data(8), direct.data(8), "{label}");
            assert_eq!(native.data(4), STORED.to_le_bytes(), "{label}");
            for machine in [&mut native, &mut direct] {
                if instruction & 2 == 0 {
                    machine.cpu.complete_io_in(&[0x77]);
                } else {
                    machine.cpu.complete_io_out().unwrap();
                }
                machine.cpu.materialize_flags();
            }
            assert_eq!(native.data(0x40), direct.data(0x40), "{label}");
            let registers = |machine: &Machine| format!("{:?}", machine.cpu.regs);
            assert_eq!(registers(&native), registers(&direct), "{label}");
            assert_eq!(native.cpu.insn_count, direct.cpu.insn_count, "{label}");
        }
    }
}

/// Time of one pass, which contains one exit.
#[test]
#[ignore = "measurement"]
fn measure_loops_with_ports() {
    const PASSES: u64 = 200_000;
    for (name, instruction) in TRANSFERS {
        let mut machine = machine(Mode::Long, instruction);
        start(&mut machine, 1000);
        transfer(&mut machine, |cpu| Some(cpu.run().unwrap()));
        start(&mut machine, PASSES);
        let begin = std::time::Instant::now();
        transfer(&mut machine, |cpu| {
            // Stay within the buffer.
            cpu.regs.rsi &= !0x1000;
            cpu.regs.rdi &= !0x1000;
            Some(cpu.run().unwrap())
        });
        let nanoseconds = begin.elapsed().as_nanos() / u128::from(PASSES);
        println!("[port] {name}: {nanoseconds} ns per pass");
    }
}
