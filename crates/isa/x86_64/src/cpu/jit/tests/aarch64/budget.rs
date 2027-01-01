//! The budget of guest instructions and requests to leave native code, both of
//! which native code compares with `Aarch64GuestRegs::retirement_limit`.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use rax_core::sync::kick::{VcpuKick, kick_bits};
use rax_devices_core::bus::MmioDevice;
use rax_devices_core::pci::{Bar, ConfigSpace, PciStub};
use rax_smir::abi::aarch64::Aarch64GuestRegs;

use super::super::census::machine::{Machine, Mode};
use super::super::page_loops::{Operand, RAX, RCX, RDI, RSI, counted_loop, insn};
use super::shared_lookups::{CODE, DATA, machines, start};
use super::{Pair, host_code, region_at_rip, run_region};

/// Instructions between two raises of the limit.
const SLICE: u64 = Aarch64GuestRegs::X86_SLICE;

/// A device that sends an interrupt to the CPU whenever it is written.
struct Doorbell {
    writes: Arc<AtomicU32>,
    kick: Arc<VcpuKick>,
}

impl MmioDevice for Doorbell {
    fn read(&mut self, _addr: u64, data: &mut [u8]) {
        data.fill(0);
    }

    fn write(&mut self, _addr: u64, _data: &[u8]) {
        self.writes.fetch_add(1, Ordering::Relaxed);
        self.kick.raise(kick_bits::IRQ);
    }
}

/// Put a [`Doorbell`] at `base` and return its counter.
fn attach_doorbell(machine: &mut Machine, base: u64) -> Arc<AtomicU32> {
    const SIZE: u32 = 0x1000;
    const COMMAND: usize = 4;
    const MEMORY_SPACE: u16 = 2;
    const BAR0: usize = 0x10;
    let writes = Arc::new(AtomicU32::new(0));
    let device = Doorbell {
        writes: Arc::clone(&writes),
        kick: Arc::clone(&machine.cpu.kick),
    };
    let mut space = ConfigSpace::device(1, 1, 0, 0).with_bar(0, Bar::mem32(SIZE));
    space.set_u16(COMMAND, MEMORY_SPACE);
    space.set_u32(BAR0, base as u32);
    let mut bridge = PciStub::new();
    bridge.attach_mmio(0, 1, 0, space, 0, Box::new(device));
    let bridge = Arc::new(Mutex::new(bridge));
    let end = base + u64::from(SIZE);
    machine.cpu.mmu.set_pci_bridge(bridge, base, end);
    writes
}

/// Native code does not read the word with the requests at each edge, but the
/// limit is below the count behind an instruction that makes a request.
#[test]
fn a_request_of_an_instruction_ends_its_region_at_the_next_edge() {
    const DEVICE: u64 = 0x38_0000;
    const PROGRAM: [u8; 6] = [
        0xFF, 0xC1, // inc ecx
        0x89, 0x06, // mov [rsi], eax
        0xEB, 0xFA, // jmp to the start
    ];
    let mut pair = Pair::new(Mode::Long);
    let writes = attach_doorbell(&mut pair.native, DEVICE);
    pair.load(CODE, &PROGRAM);
    let cpu = &mut pair.native.cpu;
    // A verified region ends in front of the store.
    cpu.jit_host.verify = false;
    cpu.regs.rsi = DEVICE;
    let before = cpu.insn_count;
    for passes in 1..=3 {
        assert!(run_region(cpu, 10 * SLICE));
        assert_eq!(cpu.insn_count - before, 3 * passes);
        assert_eq!(u64::from(writes.load(Ordering::Relaxed)), passes);
        assert_eq!(cpu.regs.rip, CODE);
        assert_eq!(cpu.kick.take(kick_bits::IRQ), kick_bits::IRQ);
    }
}

/// Loops with one and with two copies, and a loop with calls.
#[test]
fn a_budget_ends_a_loop_within_its_last_pass() {
    let next = Operand {
        index: Some((RCX, 2)),
        ..Operand::at(RSI, 0)
    };
    let several_pages = [insn(None, false, &[0x03], RAX, next)];
    let one_page = [insn(None, false, &[0x01], RAX, Operand::at(RDI, 8))];
    // call to the RET; jmp over it; ret; nop
    let call = [
        vec![0xE8, 2, 0, 0, 0],
        vec![0xEB, 1],
        vec![0xC3],
        vec![0x90],
    ];
    let loops: [(&str, &[Vec<u8>], u64); 4] = [
        ("registers", &[], 3),
        ("several pages", &several_pages, 4),
        ("one page", &one_page, 4),
        ("calls", &call, 7),
    ];
    for ((name, body, pass), pc) in loops.into_iter().zip((CODE..).step_by(0x100)) {
        let mut pair = machines();
        pair.native.cpu.jit_host.verify = false;
        pair.load(pc, &counted_loop(body, u32::MAX >> 1));
        for budget in [
            100,
            SLICE - 1,
            SLICE,
            SLICE + 1,
            SLICE + pass,
            2 * SLICE + 7,
            5 * SLICE,
        ] {
            pair.both(|machine| start(machine, pc, DATA, 0));
            let cpu = &mut pair.native.cpu;
            let before = cpu.insn_count;
            // The first calls and returns find no region of their target.
            let mut runs = 0;
            while cpu.insn_count - before + 2 * pass <= budget {
                let rest = budget - (cpu.insn_count - before);
                assert!(run_region(cpu, rest), "{name}");
                runs += 1;
            }
            let retired = cpu.insn_count - before;
            assert!(retired <= budget, "{name}: {retired} of {budget}");
            assert!(runs <= 4, "{name}: {runs} runs for {budget}");
        }
        // Only one of the machines has run up to here.
        let mut pair = machines();
        pair.load(pc, &counted_loop(body, u32::MAX >> 1));
        pair.both(|machine| start(machine, pc, DATA, 0));
        let stop = pair.assert_agrees(3 * SLICE + 5, name);
        assert_eq!(stop.reason, "limit", "{name}");
    }
}

/// An edge that closes a loop tests a bit of the register with the rest of the
/// limit and branches. Only the routine that raises the limit looks at the request
/// and at the budget.
#[test]
fn a_loop_edge_reads_neither_the_budget_nor_the_request() {
    let load_of = |offset: i32| 0xF940_0000 | (offset as u32 / 8) << 10 | 28 << 5;
    let mut pair = machines();
    pair.native.cpu.jit_host.verify = false;
    // xor edx, eax
    pair.load(CODE, &counted_loop(&[vec![0x31, 0xC2]], 100));
    pair.both(|machine| start(machine, CODE, DATA, 0));
    let region = region_at_rip(&mut pair.native.cpu).expect("the program has a region");
    let code = host_code(&region);
    for offset in [
        Aarch64GuestRegs::EXIT_REQUEST_PTR_OFFSET,
        Aarch64GuestRegs::RETIREMENT_BUDGET_OFFSET,
    ] {
        let loads = code.iter().filter(|word| **word & !31 == load_of(offset));
        assert_eq!(loads.count(), 1, "offset {offset}");
    }
    // TBZ X27, #63
    let is_end = |word: &u32| *word & 0xFFF8_001F == 0xB6F8_0000 | 27;
    let end = code.iter().position(is_end).expect("an edge");
    let distance = ((code[end] >> 5 & 0x3FFF) | 0xFFFF_C000) as i32;
    // eor; add; cmp; b.eq; sub from the limit; tbz
    assert_eq!(distance, -5);
    assert_eq!(pair.assert_agrees(1000, "edges").reason, "end");
}
