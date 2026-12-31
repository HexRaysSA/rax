//! Random kernels with address spaces, domains and global mappings, compared
//! with the interpreter.

use rax_core::guest::Aarch32Isa;

use super::super::native_pair::Pair;
use super::super::random_kernel::{HANDLERS, Random};
use super::super::v6_kernel::{Devices, IRQ_VECTOR, NOWHERE, RAM_BASE, RAM_SIZE, check_kernels};
use super::Armv6Vcpu;

const SEED: u64 = 0xa32_0026;
const PROGRAMS: u32 = 24;

const DEVICES: u32 = 0x7f00_0000;
const PWM: u32 = DEVICES + 0x6000;
/// Acknowledges the interrupt of the timer, behind the other [`HANDLERS`].
const IRQ_HANDLER: [u32; 9] = [
    0xe24e_e004, // sub lr, lr, #4
    0xe92d_0003, // push {r0, r1}
    0xe59f_0010, // ldr r0, =PWM
    0xe590_1044, // ldr r1, [r0, #0x44]
    0xe580_1044, // str r1, [r0, #0x44]
    0xe8bd_0003, // pop {r0, r1}
    0xe287_7001, // add r7, r7, #1
    0xe1b0_f00e, // movs pc, lr
    PWM,
];

fn register(random: &mut Random, is_only_read: bool) -> u32 {
    match random.below(3) {
        0 => NOWHERE + random.below(0x400) * 4,
        // The next word is the counter of the timer that runs.
        _ if is_only_read => PWM + 0x3c,
        // The periods of timers that do not run.
        _ => PWM + random.pick(&[0x0c, 0x18]),
    }
}

/// Starts timer 4, which counts instructions, with its interrupt.
fn start_timer(board: &mut Armv6Vcpu, period: u32) {
    let mut inner = board.bridge.inner.borrow_mut();
    inner.pwm.write(0x3c, period); // TCNTB4
    inner.pwm.write(0x08, 1 << 21); // Copy it to the counter.
    inner.pwm.write(0x08, 0b101 << 20); // Start, and reload at the end.
    inner.pwm.write(0x44, 1 << 4); // Enable the interrupt.
    inner.vic0.write(0x10, 1 << 28); // Enable its line.
}

/// Two boards with the handlers and a running timer.
fn boards(random: &mut Random) -> Pair<Armv6Vcpu> {
    let mut pair = Pair::new(RAM_BASE, RAM_SIZE, |memory| {
        let mut board = Armv6Vcpu::new(0, memory);
        board.configure_fp_profile(Aarch32Isa::V6K);
        board
    });
    pair.store_words(RAM_BASE, &HANDLERS);
    let end = 4 * HANDLERS.len() as u32;
    pair.store_words(RAM_BASE + end, &IRQ_HANDLER);
    let branch = 0xea00_0000 | (end - IRQ_VECTOR - 8) / 4;
    pair.store_words(RAM_BASE + IRQ_VECTOR, &[branch]);
    let period = 20 + random.below(1000);
    pair.each(|board| start_timer(board, period));
    pair
}

#[test]
fn random_kernels_match_the_interpreter() {
    let devices = Devices {
        sections: &[DEVICES],
        register,
    };
    check_kernels(SEED, PROGRAMS, devices, boards);
}
