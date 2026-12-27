//! Interrupts of its own timer wake a halted CPU of a parallel VM in time.
//!
//! Instruction bytes were produced with LLVM's assembler.
use super::fixture::{BSP, FLAGS, Fixture};
use super::*;
use std::time::{Duration, Instant};
use vm_memory::GuestAddress;

const INTERRUPTS: u32 = 100;
const HANDLER: u64 = 0xa400;

/// Halts for one timer interrupt of 100 us after the other.
fn waiting_program() -> Vec<u8> {
    let mut code = vec![
        0x0f, 0x01, 0x15, 0x00, 0x72, 0x00, 0x00, // lgdt [0x7200]
        0x0f, 0x01, 0x1d, 0x10, 0x72, 0x00, 0x00, // lidt [0x7210]
        0xc7, 0x05, 0xf0, 0x00, 0xe0, 0xfe, // mov dword [spurious vector], 0x1ff
        0xff, 0x01, 0x00, 0x00, //
        0xc7, 0x05, 0xe0, 0x03, 0xe0, 0xfe, // mov dword [timer divisor], 1
        0x0b, 0x00, 0x00, 0x00, //
        0xc7, 0x05, 0x20, 0x03, 0xe0, 0xfe, // mov dword [timer vector], 0x41
        0x41, 0x00, 0x00, 0x00, //
        // again:
        0xc7, 0x05, 0x80, 0x03, 0xe0, 0xfe, // mov dword [timer count], 100000
        0xa0, 0x86, 0x01, 0x00, //
        0xfb, // sti
        0xf4, // hlt
        0xfa, // cli
        0x81, 0x3d, 0x00, 0x70, 0x00, 0x00, // cmp dword [FLAGS], INTERRUPTS
    ];
    code.extend(INTERRUPTS.to_le_bytes());
    code.extend([
        0x72, 0xe7, // jb again
        // Power off.
        0x66, 0xba, 0x04, 0x06, // mov dx, 0x604
        0x66, 0xb8, 0x00, 0x20, // mov ax, 0x2000
        0x66, 0xef, // out dx, ax
        0xf4, // hlt
    ]);
    code
}

fn time_of_interrupts() -> Duration {
    let mut fixture = Fixture::new(2);
    fixture.write(BSP, &waiting_program());
    fixture.write(0x7210, &[0x0f, 0x02, 0x00, 0xa0, 0x00, 0x00]);
    // Vector 41h has an interrupt gate to 8:HANDLER.
    let [low, high, ..] = HANDLER.to_le_bytes();
    fixture.write(
        0xa000 + 8 * 0x41,
        &[low, high, 0x08, 0x00, 0x00, 0x8e, 0x00, 0x00],
    );
    fixture.write(
        HANDLER,
        &[
            0xff, 0x05, 0x00, 0x70, 0x00, 0x00, // inc dword [FLAGS]
            0xc7, 0x05, 0xb0, 0x00, 0xe0, 0xfe, // mov dword [EOI], 0
            0x00, 0x00, 0x00, 0x00, //
            0xcf, // iretd
        ],
    );
    let start = Instant::now();
    fixture.vm.run().unwrap();
    let elapsed = start.elapsed();
    let memory = fixture.vm.guest_mem.memory();
    let count: u32 = memory.read_obj(GuestAddress(FLAGS)).unwrap();
    assert_eq!(count, INTERRUPTS);
    elapsed
}

/// A thread that sleeps for a fixed time of 2 ms needs at least 200 ms. Other
/// processes can delay a run, so the fastest one counts. A virtual machine with
/// macOS ends each wait about 1.2 ms late.
///
/// On Windows, the wait for a condition variable ends with a tick of the system
/// clock, which comes every 15.6 ms by default.
#[cfg_attr(windows, ignore = "waits end with a tick of the system clock")]
#[test]
fn a_halted_cpu_takes_the_interrupts_of_its_timer_in_time() {
    let fixed_sleep = INTERRUPTS * Duration::from_millis(2);
    let mut times = Vec::new();
    while times.len() < 10 {
        times.push(time_of_interrupts());
        if times.last() < Some(&fixed_sleep) {
            println!("{INTERRUPTS} timer interrupts of 100 us: {times:?}");
            return;
        }
    }
    panic!("{INTERRUPTS} timer interrupts of 100 us needed {times:?}");
}
