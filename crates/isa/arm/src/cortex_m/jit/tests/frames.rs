//! Exception frames that the processor stores and loads through the addresses
//! of native code.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use rax_model_arm::common::memory::{MemResult, MmioHandler};

use super::*;

/// `svc #0; subs r1, #1; bne; bkpt`
const CALLS: [u16; 4] = [0xDF00, 0x3901, 0xD1FC, BKPT];
/// `bx lr`
const RETURN: u16 = 0x4770;

#[derive(Debug, Default)]
struct Counts {
    accesses: AtomicU32,
    fetches: AtomicU32,
}

/// RAM that counts the data accesses and the fetches made through the memory
/// object.
#[derive(Debug)]
struct Counted {
    ram: FlatMemory,
    counts: Arc<Counts>,
}

impl ArmMemory for Counted {
    fn read(&self, address: u64, bytes: &mut [u8]) -> MemResult<()> {
        self.counts.accesses.fetch_add(1, Ordering::Relaxed);
        self.ram.read(address, bytes)
    }

    fn write(&mut self, address: u64, bytes: &[u8]) -> MemResult<()> {
        self.counts.accesses.fetch_add(1, Ordering::Relaxed);
        self.ram.write(address, bytes)
    }

    fn fetch(&self, address: u64, bytes: &mut [u8]) -> MemResult<()> {
        self.counts.fetches.fetch_add(1, Ordering::Relaxed);
        self.ram.read(address, bytes)
    }

    fn mark_exclusive(&mut self, address: u64, size: u8) {
        self.ram.mark_exclusive(address, size);
    }

    fn check_exclusive(&mut self, address: u64, size: u8) -> bool {
        self.ram.check_exclusive(address, size)
    }

    fn clear_exclusive(&mut self) {
        self.ram.clear_exclusive();
    }

    fn jit_ram_snapshot(&self, address: u64, bytes: &mut [u8]) -> bool {
        self.ram.jit_ram_snapshot(address, bytes)
    }

    fn jit_ram_page_host_ptr(&self, page: u64, write: bool) -> Option<*mut u8> {
        self.ram.jit_ram_page_host_ptr(page, write)
    }

    fn register_mmio(&mut self, _base: u64, _size: u64, _handler: Box<dyn MmioHandler>) {}

    fn unregister_mmio(&mut self, _base: u64) {}
}

/// Lets `cpu` take the exceptions of SVC, whose handler returns at once.
fn take_calls(cpu: &mut CortexMCpu) {
    cpu.takes_calls = true;
    write_code(cpu, HANDLER, &[RETURN]);
}

/// Calls handlers that return with BX and with POP. Neither the frames nor the
/// instructions that enter and leave them go through the memory object.
#[test]
fn calls_do_not_use_the_memory_object() {
    const CALL_COUNT: u32 = 20;
    // push {r4, lr}; pop {r4, pc}
    let handlers: [&[u16]; 2] = [&[RETURN], &[0xB510, 0xBD10]];
    for (handler, is_native) in handlers.into_iter().flat_map(|h| [(h, true), (h, false)]) {
        let counts = Arc::new(Counts::default());
        let memory = Counted {
            ram: FlatMemory::new(0, MEMORY_SIZE),
            counts: Arc::clone(&counts),
        };
        let mut cpu = new_cpu_with(CortexMVariant::CortexM4, memory);
        take_calls(&mut cpu);
        write_code(&mut cpu, HANDLER, handler);
        write_code(&mut cpu, CODE, &CALLS);
        if is_native {
            compile_eagerly(&mut cpu);
        } else {
            cpu.jit = None;
        }
        cpu.set_gpr(1, CALL_COUNT.into());
        cpu.begin_run(None);
        counts.accesses.store(0, Ordering::Relaxed);
        counts.fetches.store(0, Ordering::Relaxed);
        let progress = cpu.execute(u64::MAX, false);
        // Each round has the three instructions of the loop and the handler.
        // BKPT ends the last one.
        let instructions = CALL_COUNT * (3 + handler.len() as u32) + 1;
        assert_eq!(
            (progress.steps, cpu.pc),
            (instructions.into(), CODE + 6),
            "{handler:x?}, native {is_native}"
        );
        assert_eq!(cpu.sp_main, STACK);
        let has_pop = handler.len() == 2;
        let expected = if is_native {
            // The two words of the first POP, before which nothing was loaded
            // from the page. The first SVC, where no region starts, and BKPT.
            (if has_pop { 2 } else { 0 }, 2)
        } else {
            // Eight words stored, a vector, eight words loaded, and those of
            // PUSH and POP.
            let words = 17 + if has_pop { 4 } else { 0 };
            (words * CALL_COUNT, instructions)
        };
        let counted = [&counts.accesses, &counts.fetches].map(|n| n.load(Ordering::Relaxed));
        assert_eq!(
            counted,
            <[u32; 2]>::from(expected),
            "{handler:x?}, native {is_native}"
        );
    }
}

/// The frame of an exception replaces compiled code, in both stacks and at
/// every place relative to the code.
#[test]
fn a_frame_over_code_replaces_it() {
    // adds r0, #1; adds r0, #1; ...; svc #0
    let mut code = [0x3001; 17];
    code[16] = 0xDF00;
    for offset in (0..0x48).step_by(4) {
        for process_stack in [false, true] {
            let mut pair = Pair::m4(&code);
            pair.both(|cpu| {
                take_calls(cpu);
                cpu.control = u8::from(process_stack) << 1;
                let stack = CODE + offset;
                cpu.sp_main = if process_stack { STACK } else { stack };
                cpu.sp_process = stack;
                // As code, these registers count as well.
                cpu.regs[..4].fill(0x3101_3101);
                cpu.regs[12] = 0x3201_3201;
                cpu.lr = 0x3301_3301;
            });
            compile_eagerly(&mut pair.native);
            for _ in 0..3 {
                pair.enter(CODE, 0);
                let context = || format!("offset {offset:#x}, process stack {process_stack}");
                pair.run_described(18, context);
                pair.both(|cpu| {
                    cpu.active = [0; 8];
                    cpu.thread_mode = true;
                    cpu.current_exception = 0;
                    cpu.xpsr = XPSR_T;
                });
            }
        }
    }
}

/// Frames at the ends of a page and of the RAM.
#[test]
fn frames_cross_pages_and_leave_the_ram() {
    let mut pair = Pair::m4(&CALLS);
    pair.both(take_calls);
    let edges = [DATA, DATA + 0x1000, MEMORY_SIZE as u32];
    for edge in edges {
        for distance in (0..0x50).step_by(4) {
            pair.both(|cpu| {
                cpu.sp_main = edge + 0x28 - distance;
                cpu.active = [0; 8];
                cpu.thread_mode = true;
                cpu.current_exception = 0;
                cpu.xpsr = XPSR_T;
                cpu.set_gpr(1, 3);
            });
            pair.enter(CODE, 0);
            pair.run_described(12, || format!("{edge:#x}, distance {distance:#x}"));
        }
    }
}

/// An exception between LDREX and STREX clears the monitor, whoever runs the
/// instructions.
#[test]
fn a_call_ends_the_reservation() {
    // ldrex r0, [r1]; svc #0; strex r2, r3, [r1]; subs r4, #1; bne; bkpt
    let code = [0xE851, 0x0F00, 0xDF00, 0xE841, 0x3200, 0x3C01, 0xD1F8, BKPT];
    for arrivals in [1, 3, 1000] {
        let mut pair = Pair::m4(&code);
        pair.both(|cpu| {
            take_calls(cpu);
            cpu.set_gpr(1, DATA.into());
            cpu.set_gpr(3, 0x1234);
            cpu.set_gpr(4, 8);
        });
        compile_after(&mut pair.native, arrivals);
        for _ in 0..8 {
            pair.enter(CODE, 0);
            pair.run(4);
            assert_eq!(pair.native.regs[2], 1, "the STREX fails");
            pair.set(2, 0);
        }
        pair.enter(CODE, 0);
        pair.run(40);
        assert_eq!(pair.native.regs[2], 1);
    }
}
