//! Random kernels with address spaces, domains and global mappings, compared
//! with the interpreter.

use super::super::native_pair::Pair;
use super::super::random_kernel::{HANDLERS, Random};
use super::super::v6_kernel::{Devices, IRQ_VECTOR, NOWHERE, RAM_BASE, RAM_SIZE, check_kernels};
use super::native_tests::boards_at;
use super::{ARM_LDR_PC_PC_0X18, S5L8900Vcpu, TIMER1_BASE, TIMER1_IRQ, VIC0_BASE};

const SEED: u64 = 0xa32_8900;
const PROGRAMS: u32 = 24;

/// Words in front of the handlers in [`HANDLERS`].
const VECTORS: usize = 8;
/// Words between the vectors and the handlers. One of them has the address
/// that the vector for interrupts loads.
const LITERALS: usize = 8;
/// Acknowledges the interrupt of the timer, behind the other handlers.
const IRQ_HANDLER: [u32; 8] = [
    0xe24e_e004, // sub lr, lr, #4
    0xe92d_0003, // push {r0, r1}
    0xe59f_000c, // ldr r0, =TIMER1_BASE
    0xe580_00f8, // str r0, [r0, #0xf8]
    0xe8bd_0003, // pop {r0, r1}
    0xe287_7001, // add r7, r7, #1
    0xe1b0_f00e, // movs pc, lr
    TIMER1_BASE,
];

/// The handlers of all exceptions, at the vectors. The board only takes an
/// interrupt if its vector is a certain load.
fn handlers() -> Vec<u32> {
    let mut words = HANDLERS.to_vec();
    // The branches to the handlers of the other exceptions.
    for branch in &mut words[1..=4] {
        *branch += LITERALS as u32;
    }
    words.splice(VECTORS..VECTORS, [0; LITERALS]);
    let literal = (IRQ_VECTOR + 8 + (ARM_LDR_PC_PC_0X18 & 0xfff)) / 4;
    words[literal as usize] = 4 * words.len() as u32;
    words[IRQ_VECTOR as usize / 4] = ARM_LDR_PC_PC_0X18;
    words.extend(IRQ_HANDLER);
    words
}

fn register(random: &mut Random, is_only_read: bool) -> u32 {
    match random.below(3) {
        0 => NOWHERE + random.below(0x400) * 4,
        // The microseconds of the timer.
        _ if is_only_read => TIMER1_BASE + random.pick(&[0x80, 0x84]),
        // Vectors of interrupts that are disabled.
        _ => VIC0_BASE + random.pick(&[0x120, 0x140]),
    }
}

/// Two boards with the handlers and a running timer.
fn boards(random: &mut Random) -> Pair<S5L8900Vcpu> {
    let mut pair = boards_at(RAM_BASE, RAM_SIZE, &handlers());
    // In tenths of a microsecond, each of which is less than an instruction.
    let period = 100 + random.below(3000);
    pair.each(|board| {
        let mut inner = board.bridge.inner.borrow_mut();
        inner.timer.write(0xa8, period);
        inner.timer.write(0xa4, 1); // Start the timer.
        inner.vic0.write(0x10, 1 << TIMER1_IRQ);
    });
    pair
}

#[test]
fn random_kernels_match_the_interpreter() {
    let devices = Devices {
        sections: &[TIMER1_BASE, VIC0_BASE],
        register,
    };
    check_kernels(SEED, PROGRAMS, devices, boards);
}
