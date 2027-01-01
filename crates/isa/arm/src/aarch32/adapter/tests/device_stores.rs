//! Exclusive accesses of the only CPU of a machine while a device on another
//! thread stores to the same memory.

use super::native::{assert_mostly_native, memory, write_words};
use super::*;
use rax_memory::reservations::DeviceMemory;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// The bytes that the CPU reserves.
const RESERVED: u64 = 0x1_0000;
/// The round that the CPU has begun, and the one whose store the device has
/// done. They are in another page than the reservation.
const STARTED: u64 = 0x1_1000;
const ANSWERED: u64 = STARTED + 4;
/// The loaded value and the status of each round.
const RESULTS: u64 = 0x1_2000;
const ROUNDS: u32 = 64;
/// What the CPU stores. No round has this number.
const STORED: u32 = 0x5555_5555;

/// Whether the CPU runs native code. `RAX_JIT_VERIFY` compares it with an
/// earlier run of the interpreter, which a device must not disturb.
fn engines() -> impl Iterator<Item = bool> {
    let is_verified = std::env::var_os("RAX_JIT_VERIFY").is_some();
    [false, true]
        .into_iter()
        .filter(move |native| !native || !is_verified)
}

/// Tells the device that the CPU has ended, also by a panic.
struct Running<'a>(&'a AtomicBool);

impl Drop for Running<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Relaxed);
    }
}

/// The words of an exclusive load to R2 (and R3) and of an exclusive store of
/// R8 (and R9) with its status in R7, both at [R0].
const ACCESSES: [(usize, u32, u32); 4] = [
    (1, 0xe1d0_2f9f, 0xe1c0_7f98),
    (2, 0xe1f0_2f9f, 0xe1e0_7f98),
    (4, 0xe190_2f9f, 0xe180_7f98),
    (8, 0xe1b0_2f9f, 0xe1a0_7f98),
];

/// Loads exclusively, waits for the answer of the device and stores
/// exclusively. `between` runs in front of the store.
fn program(load: u32, store: u32, between: u32) -> [u32; 14] {
    [
        0xe586_a000, // top: str r10, [r6]
        load,
        0xe596_4004, // wait: ldr r4, [r6, #4]
        0xe154_000a, // cmp r4, r10
        0x1aff_fffc, // bne wait
        between,
        store,
        0xe481_2004, // str r2, [r1], #4
        0xe481_7004, // str r7, [r1], #4
        0xe28a_a001, // add r10, r10, #1
        0xe35a_0000 | (ROUNDS + 1),
        0x1aff_fff3, // bne top
        WFI,
        NOP,
    ]
}

/// What the CPU has loaded and the status of its store, for each round. The
/// device stores the number of the round at `target` once the round began.
fn rounds(
    native: bool,
    size: usize,
    program: &[u32],
    target: u64,
) -> (Vec<(u32, u32)>, Arc<GuestMemoryMmap>) {
    let mem = memory(program);
    write_words(&mem, STARTED as u32, &[0; 4]);
    let mut vcpu = Aarch32Vcpu::new(0, mem.clone());
    vcpu.set_jit_enabled(native);
    let mut st = state(&vcpu);
    st.regs.pc = CODE as u32;
    st.regs.r[0] = RESERVED as u32;
    st.regs.r[1] = RESULTS as u32;
    st.regs.r[6] = STARTED as u32;
    st.regs.r[8] = STORED;
    st.regs.r[9] = STORED;
    st.regs.r[10] = 1;
    vcpu.set_state(&CpuState::Aarch32(st)).unwrap();

    let device = DeviceMemory::new(mem.clone());
    let is_running = AtomicBool::new(true);
    std::thread::scope(|scope| {
        let _running = Running(&is_running);
        scope.spawn(|| {
            for round in 1..=ROUNDS {
                let mut started = [0; 4];
                while u32::from_le_bytes(started) != round {
                    if !is_running.load(Ordering::Relaxed) {
                        return;
                    }
                    std::hint::spin_loop();
                    device.read(STARTED, &mut started).unwrap();
                }
                // The exclusive load is the next instruction of the CPU. After a
                // long time the run loop of the native code has handed the
                // reservation to the monitor of the interpreter.
                let delay = Duration::from_nanos(200) * round;
                let start = Instant::now();
                while start.elapsed() < delay {
                    std::hint::spin_loop();
                }
                let value = u64::from(round).to_le_bytes();
                device.write(target, &value[..size]).unwrap();
                device.write(ANSWERED, &round.to_le_bytes()).unwrap();
            }
        });
        vcpu.run().unwrap();
    });
    let pc = state(&vcpu).regs.pc;
    assert!(pc >= CODE as u32 + 12 * 4, "the CPU stopped at {pc:#x}");
    if native {
        assert_mostly_native(&vcpu);
    }
    let word = |address| mem.read_obj::<u32>(GuestAddress(address)).unwrap();
    let results = (0..u64::from(ROUNDS))
        .map(|round| RESULTS + 8 * round)
        .map(|entry| (word(entry), word(entry + 4)))
        .collect();
    (results, mem)
}

#[test]
fn a_store_of_a_device_ends_the_reservation() {
    const STR_R10_R6_8: u32 = 0xe586_a008;
    for (size, load, store) in ACCESSES {
        // The store of the CPU to another page hands the reservation to the
        // monitor of the interpreter.
        for between in [NOP, STR_R10_R6_8] {
            for native in engines() {
                let case = format!("{size} bytes, {between:#x}, native {native}");
                let program = program(load, store, between);
                let (results, mem) = rounds(native, size, &program, RESERVED);
                let mut raced = 0;
                for (&(loaded, status), round) in results.iter().zip(1..) {
                    // The device was faster if the CPU has loaded its value.
                    let is_late = loaded != round;
                    raced += u32::from(is_late);
                    assert_eq!(status, u32::from(is_late), "{case}, round {round}");
                }
                assert_ne!(raced, 0, "{case}: no store behind an exclusive load");
                let (_, last_status) = results[results.len() - 1];
                let expected = if last_status == 0 { STORED } else { ROUNDS };
                let word: u32 = mem.read_obj(GuestAddress(RESERVED)).unwrap();
                let mask = u32::MAX >> (32 - 8 * size.min(4));
                assert_eq!(word & mask, expected & mask, "{case}");
            }
        }
    }
}

#[test]
fn a_store_of_a_device_elsewhere_keeps_the_reservation() {
    for (size, load, store) in ACCESSES {
        for native in engines() {
            let program = program(load, store, NOP);
            let (results, _) = rounds(native, size, &program, RESERVED + 0x40);
            for (&(_, status), round) in results.iter().zip(1..) {
                assert_eq!(status, 0, "{size} bytes, native {native}, round {round}");
            }
        }
    }
}
