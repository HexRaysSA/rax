use super::{Aarch32Vcpu, exclusive};
use rax_contracts::VCpu;
use rax_memory::reservations::MemoryDomain;
use rax_state::snapshot::CpuState;
use std::sync::{Arc, Barrier};
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

const PRIMARY: u32 = 0x200;
const PEER: u32 = 0x300;
const DATA: u32 = 0x400;
const TTBR: u32 = 0x4000;

fn write(memory: &GuestMemoryMmap, address: u32, value: u32) {
    memory
        .write_slice(&value.to_le_bytes(), GuestAddress(u64::from(address)))
        .unwrap();
}

fn read(memory: &GuestMemoryMmap, address: u32) -> u32 {
    let mut bytes = [0; 4];
    memory
        .read_slice(&mut bytes, GuestAddress(u64::from(address)))
        .unwrap();
    u32::from_le_bytes(bytes)
}

#[test]
fn invalid_transfer_widths_leave_the_reservation_intact() {
    let memory = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 4096)]).unwrap();
    let monitor = MemoryDomain::for_memory(&memory).register();

    for width in [0, 3, 5, 7, 9, u8::MAX] {
        write(&memory, DATA, 42);
        assert_eq!(
            exclusive::load(&monitor, &memory, DATA, 4, false).unwrap(),
            42
        );

        assert!(exclusive::load(&monitor, &memory, DATA, width, false).is_err());
        assert!(exclusive::store(&monitor, &memory, DATA, width, 0, false).is_err());
        assert_eq!(read(&memory, DATA), 42);

        assert!(exclusive::store(&monitor, &memory, DATA, 4, 17, false).unwrap());
        assert_eq!(read(&memory, DATA), 17);
    }
}

fn initialized_cpu(
    memory: &Arc<GuestMemoryMmap>,
    id: u32,
    entry: u32,
    address: u32,
    value: u32,
) -> Aarch32Vcpu {
    let mut vcpu = Aarch32Vcpu::new(id, memory.clone());
    let CpuState::Aarch32(mut state) = vcpu.get_state().unwrap() else {
        panic!()
    };
    state.regs.pc = entry;
    state.regs.cpsr = 0x13;
    state.regs.r[1] = value;
    state.regs.r[2] = address;
    state.regs.r[3] = u32::MAX;
    state.sregs.ttbr0 = TTBR;
    state.sregs.dacr = 1;
    state.sregs.sctlr = (state.sregs.sctlr & !(1 << 28)) | (1 << 23) | 1;
    vcpu.set_state(&CpuState::Aarch32(state)).unwrap();
    vcpu
}

fn run_step(cpu: &mut Aarch32Vcpu) {
    let pc = cpu.current_pc();
    let count = cpu.instruction_count();
    assert!(cpu.step_insn().unwrap().is_none());
    assert_eq!(cpu.current_pc(), pc + 4);
    assert_eq!(cpu.instruction_count(), count + 1);
}

fn reg(cpu: &Aarch32Vcpu, register: usize) -> u32 {
    let CpuState::Aarch32(state) = cpu.get_state().unwrap() else {
        panic!()
    };
    state.regs.r[register]
}

#[derive(Debug, Clone, Copy)]
enum Peer {
    Idle,
    Store(u32),
    LoadExclusive,
    StoreExclusive,
}

#[test]
fn peer_stores_invalidate_a_physical_exclusive_reservation() {
    let mut mismatches = Vec::new();
    for (name, action, address, expected) in [
        ("uncontended", Peer::Idle, DATA, (0, 5)),
        ("changed", Peer::Store(7), DATA, (1, 7)),
        ("same-value", Peer::Store(5), DATA, (1, 5)),
        ("physical-alias", Peer::Store(7), DATA + 0x100000, (1, 7)),
        ("different-granule", Peer::Store(7), DATA + 0x100, (0, 5)),
        ("peer-load", Peer::LoadExclusive, DATA, (0, 5)),
        ("competing-store", Peer::StoreExclusive, DATA, (1, 5)),
    ] {
        let memory = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x8000)]).unwrap());
        // Both 1 MiB short-descriptor sections resolve to PA 0. AP=0b011,
        // S=1, TEX=0, C=B=1 describes shareable Normal write-back RAM.
        write(&memory, TTBR, 0x10c0e);
        write(&memory, TTBR + 4, 0x10c0e);
        write(&memory, DATA, 5);
        write(&memory, PRIMARY, 0xe192_1f9f); // LDREX r1,[r2]
        write(&memory, PRIMARY + 4, 0xe182_3f91); // STREX r3,r1,[r2]
        let peer_instruction = match action {
            Peer::Idle | Peer::Store(_) => 0xe582_1000, // STR r1,[r2]
            Peer::LoadExclusive | Peer::StoreExclusive => 0xe192_1f9f, // LDREX r1,[r2]
        };
        write(&memory, PEER, peer_instruction);
        write(&memory, PEER + 4, 0xe182_3f91); // STREX r3,r1,[r2]
        let mut primary = initialized_cpu(&memory, 0, PRIMARY, DATA, 0);
        let value = match action {
            Peer::Store(value) => value,
            _ => 0,
        };
        let mut peer = initialized_cpu(&memory, 1, PEER, address, value);
        run_step(&mut primary);
        match action {
            Peer::Idle => {}
            Peer::Store(value) => {
                run_step(&mut peer);
                assert_eq!(read(&memory, address % 0x100000), value);
            }
            Peer::LoadExclusive => {
                run_step(&mut peer);
                assert_eq!(reg(&peer, 1), 5);
            }
            Peer::StoreExclusive => {
                run_step(&mut peer);
                assert_eq!(reg(&peer, 1), 5);
                run_step(&mut peer);
                assert_eq!(reg(&peer, 3), 0);
            }
        }
        run_step(&mut primary);
        assert_eq!(reg(&primary, 1), 5);
        let actual = (reg(&primary, 3), read(&memory, DATA));
        println!(
            "{name}: STREX status={} RAM={} (expected status={}, RAM={})",
            actual.0, actual.1, expected.0, expected.1
        );
        if actual != expected {
            mismatches.push(name);
        }
    }
    assert!(
        mismatches.is_empty(),
        "exclusive interleaving mismatches: {mismatches:?}"
    );
}

#[test]
fn a32_checkpoint_preserves_only_live_reservations_on_independent_ram() {
    for peer_store in [false, true] {
        let memory = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x8000)]).unwrap());
        write(&memory, TTBR, 0x10c0e);
        write(&memory, DATA, 5);
        write(&memory, PRIMARY, 0xe192_1f9f);
        write(&memory, PRIMARY + 4, 0xe182_3f91);
        let mut source = initialized_cpu(&memory, 0, PRIMARY, DATA, 0);
        run_step(&mut source);

        if peer_store {
            // A write of identical bytes is still observable by the monitor.
            rax_memory::reservations::write(&memory, u64::from(DATA), &5u32.to_le_bytes()).unwrap();
        }
        let context = source.save_context().unwrap();
        assert_eq!(context.starts_with(b"RAXA3205"), !peer_store);
        let independent =
            Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x8000)]).unwrap());
        let mut ram = vec![0; 0x8000];
        memory.read_slice(&mut ram, GuestAddress(0)).unwrap();
        independent.write_slice(&ram, GuestAddress(0)).unwrap();
        let mut target = Aarch32Vcpu::new(0, independent);
        target.restore_context(&context).unwrap();

        for cpu in [&mut source, &mut target] {
            run_step(cpu);
            assert_eq!(reg(cpu, 3), u32::from(peer_store));
        }
    }
}

#[test]
fn parallel_a32_stores_consume_only_one_exclusive_reservation() {
    let memory = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x8000)]).unwrap());
    write(&memory, TTBR, 0x10c0e);
    write(&memory, TTBR + 4, 0x10c0e);
    write(&memory, DATA, 5);
    write(&memory, PRIMARY, 0xe192_1f9f);
    write(&memory, PRIMARY + 4, 0xe182_3f91);
    for _ in 0..32 {
        let mut first = initialized_cpu(&memory, 0, PRIMARY, DATA, 0);
        let mut second = initialized_cpu(&memory, 1, PRIMARY, DATA + 0x100000, 0);
        run_step(&mut first);
        run_step(&mut second);
        assert_eq!((reg(&first, 1), reg(&second, 1)), (5, 5));
        let start = Barrier::new(2);
        let (first, second) = std::thread::scope(|scope| {
            let child = scope.spawn(|| {
                start.wait();
                run_step(&mut second);
                reg(&second, 3)
            });
            start.wait();
            run_step(&mut first);
            (reg(&first, 3), child.join().unwrap())
        });
        assert!(matches!((first, second), (0, 1) | (1, 0)));
        assert_eq!(read(&memory, DATA), 5);
    }
}

#[test]
fn armv8_return_clears_the_backing_exclusive_reservation() {
    use rax_core::guest::Aarch32Isa;
    use rax_isa_arm::aarch32::cpu::Psr;

    let memory = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x8000)]).unwrap());
    write(&memory, TTBR, 0x10c0e);
    write(&memory, DATA, 5);
    write(&memory, PRIMARY, 0xe192_1f9f); // LDREX r1,[r2]
    write(&memory, PRIMARY + 4, 0xe1b0_f00e); // MOVS pc,lr
    write(&memory, PEER, 0xe182_3f91); // STREX r3,r1,[r2]
    let mut cpu = initialized_cpu(&memory, 0, PRIMARY, DATA, 0);
    cpu.cpu.configure_fp_profile(Aarch32Isa::V8A32);
    cpu.cpu.spsr_svc = Psr::from_u32(0x13);
    cpu.cpu.regs[14] = PEER;

    run_step(&mut cpu);
    assert!(cpu.bridge.exclusive.get().is_some());
    assert!(cpu.save_context().is_ok());
    let count = cpu.instruction_count();
    assert!(cpu.step_insn().unwrap().is_none());
    assert_eq!(cpu.current_pc(), u64::from(PEER));
    assert_eq!(cpu.instruction_count(), count + 1);
    assert!(
        cpu.bridge.exclusive.get().is_none(),
        "return retained the backing reservation"
    );
    assert!(cpu.save_context().is_ok());

    cpu.cpu.regs[1] = 9;
    run_step(&mut cpu);
    assert_eq!(reg(&cpu, 3), 1);
    assert_eq!(read(&memory, DATA), 5);
}
