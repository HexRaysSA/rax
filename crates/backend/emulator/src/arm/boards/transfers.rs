//! Loads and stores of a board that native code does not have for a device or
//! for an address without memory: those of several registers, of the PC, with a
//! register as offset, of a byte with its exchange, and exclusive ones.
//!
//! The runtime executes them without the interpreter. The tests compare the
//! boards after each run, and check the base register and the fault registers
//! against the architecture.

use rax_isa_arm::aarch32::system::cp15::Cpacr;

use super::native::NativeBoard;
use super::native_pair::Pair;

const ROUNDS: u32 = 40;
/// Where the program has the instruction under test.
const INSTRUCTION: usize = 11;
/// The address of the instruction behind it.
const RETURN: u32 = 4 * (INSTRUCTION as u32 + 1);
/// The end of the RAM, which starts at 0. There is nothing behind it.
const END_OF_RAM: u32 = 0x1_0000;

/// Exception vectors at 0 and R6 rounds with an instruction whose base is R0.
/// It loads R2, R3 or the PC, stores R4 and R5, and has R7 as its offset. The
/// data abort handler counts in R11 and keeps the fault registers in R9 and
/// R10. The handler of undefined instructions counts in the upper half of R11.
const PROGRAM: [u32; 28] = [
    0xea00_0006, // b main
    0xea00_0010, // b undefined
    0xeaff_fffe, // b .
    0xeaff_fffe, // b .
    0xea00_000f, // b dabt
    0xeaff_fffe, // b .
    0xeaff_fffe, // b .
    0xeaff_fffe, // b .
    0xe1a0_0008, // main: mov r0, r8
    0xe1a0_0000, // nop, or str r7, [r0]
    0xe1a0_0000, // nop, or str r7, [r0, #4]
    0xe1a0_0000, // the instruction
    0xe082_c2ec, // add r12, r2, r12, ror #5
    0xe083_c2ec, // add r12, r3, r12, ror #5
    0xe256_6001, // subs r6, r6, #1
    0x1aff_fff7, // bne main
    0xeaff_fffe, // stop: b .
    0xeaff_fffe, // b .
    0xeaff_fffe, // b .
    // undefined:
    0xe28b_b801, // add r11, r11, #0x10000
    0xe1b0_f00e, // movs pc, lr
    // dabt:
    0xe28b_b001, // add r11, r11, #1
    0xee16_9f10, // mrc p15, 0, r9, c6, c0, 0 (DFAR)
    0xee15_af10, // mrc p15, 0, r10, c5, c0, 0 (DFSR)
    0xe25e_f004, // subs pc, lr, #4
    0xeaff_fffe, // b .
    0xeaff_fffe, // b .
    0xeaff_fffe, // b .
];

/// Registers of a board at which transfers run.
#[derive(Clone, Copy)]
pub(super) struct Registers {
    /// Its value changes with the time. The words around it can be read.
    pub(super) counter: u32,
    /// It can be written, like the words behind it.
    pub(super) stored: u32,
    /// It and the next word keep what the program stores, for example the
    /// address of an interrupt handler.
    pub(super) vector: u32,
}

/// The place that R0 points to.
#[derive(Clone, Copy, Debug)]
enum Place {
    Counter,
    Stored,
    /// The program stores [`RETURN`] there before the instruction.
    Vector,
    /// Bytes from [`END_OF_RAM`].
    End(i32),
}

#[derive(Clone, Copy, Debug)]
enum Outcome {
    /// It completes and moves the base by this number of bytes.
    Complete(i32),
    /// The access this number of bytes from the base aborts.
    Aborts(i32),
    /// The address is not aligned.
    Misaligned,
}

use Outcome::{Aborts, Complete, Misaligned};
use Place::{Counter, End, Stored, Vector};

/// Instructions of all boards.
const TRANSFERS: [(&str, u32, Place, Outcome); 33] = [
    ("ldm r0!, {r2, r3}", 0xe8b0_000c, Counter, Complete(8)),
    ("ldmda r0!, {r2, r3}", 0xe830_000c, Counter, Complete(-8)),
    ("ldmib r0, {r0, r3}", 0xe990_0009, Stored, Complete(0)),
    ("ldrd r2, r3, [r0], #8", 0xe0c0_20d8, Stored, Complete(8)),
    (
        "ldr r3, [r0], r7, lsl #1",
        0xe690_3087,
        Counter,
        Complete(0x60),
    ),
    ("ldrh r3, [r0], r7", 0xe090_30b7, Counter, Complete(0x30)),
    ("ldrsb r3, [r0], -r7", 0xe010_30d7, Counter, Complete(-0x30)),
    ("ldr pc, [r0]", 0xe590_f000, Vector, Complete(0)),
    ("ldr pc, [r0], #4", 0xe490_f004, Vector, Complete(4)),
    ("ldm r0!, {r3, pc}", 0xe8b0_8008, Vector, Complete(8)),
    ("stm r0!, {r4, r5}", 0xe8a0_0030, Stored, Complete(8)),
    ("stmib r0, {r4, r5}", 0xe980_0030, Stored, Complete(0)),
    ("stm r0, {r4, pc}", 0xe880_8010, Stored, Complete(0)),
    ("strd r4, r5, [r0, #8]!", 0xe1e0_40f8, Stored, Complete(8)),
    (
        "str r5, [r0], r7, lsl #1",
        0xe680_5087,
        Stored,
        Complete(0x60),
    ),
    ("strh r5, [r0], -r7", 0xe000_50b7, Stored, Complete(-0x30)),
    ("str pc, [r0]", 0xe580_f000, Stored, Complete(0)),
    ("swp r3, r5, [r0]", 0xe100_3095, Stored, Complete(0)),
    ("swpb r3, r5, [r0]", 0xe140_3095, Stored, Complete(0)),
    ("ldm r0!, {r2, r3}", 0xe8b0_000c, End(-4), Aborts(4)),
    ("ldm r0, {r0, r3}", 0xe890_0009, End(-4), Aborts(4)),
    ("ldmda r0!, {r2, r3}", 0xe830_000c, End(4), Aborts(-4)),
    ("ldm r0!, {r3, pc}", 0xe8b0_8008, End(-4), Aborts(4)),
    ("ldrd r2, r3, [r0], #8", 0xe0c0_20d8, End(0), Aborts(0)),
    ("ldr r3, [r0], r7, lsl #1", 0xe690_3087, End(0), Aborts(0)),
    ("ldr pc, [r0], #4", 0xe490_f004, End(0), Aborts(0)),
    ("stm r0!, {r4, r5}", 0xe8a0_0030, End(-4), Aborts(4)),
    ("stmib r0!, {r4, r5}", 0xe9a0_0030, End(-8), Aborts(8)),
    ("strd r4, r5, [r0], #8", 0xe0c0_40f8, End(0), Aborts(0)),
    ("str r5, [r0], r7, lsl #1", 0xe680_5087, End(0), Aborts(0)),
    ("str pc, [r0], #4", 0xe480_f004, End(0), Aborts(0)),
    ("strh r5, [r0], -r7", 0xe000_50b7, End(0), Aborts(0)),
    ("strb r5, [r0], r7", 0xe6c0_5007, End(0), Aborts(0)),
];

/// Instructions that ARMv6 has introduced, or that need the FPU of its boards.
/// Devices do not support exclusive accesses.
const V6_TRANSFERS: [(&str, u32, Place, Outcome); 13] = [
    ("ldrex r3, [r0]", 0xe190_3f9f, Stored, Aborts(0)),
    ("ldrex r3, [r0]", 0xe190_3f9f, End(0), Aborts(0)),
    ("ldrex r3, [r0]", 0xe190_3f9f, End(-6), Misaligned),
    ("strex r3, r5, [r0]", 0xe180_3f95, End(-6), Misaligned),
    ("ldrexd r2, r3, [r0]", 0xe1b0_2f9f, End(-12), Misaligned),
    ("strexd r3, r4, [r0]", 0xe1a0_3f94, End(-12), Misaligned),
    ("ldrexb r3, [r0]", 0xe1d0_3f9f, End(3), Aborts(0)),
    ("ldrexh r3, [r0]", 0xe1f0_3f9f, End(-3), Misaligned),
    ("vldm r0!, {s0, s1}", 0xecb0_0a02, Counter, Complete(8)),
    ("vstm r0!, {s0, s1}", 0xeca0_0a02, Stored, Complete(8)),
    ("vldm r0!, {s0, s1}", 0xecb0_0a02, End(-4), Aborts(4)),
    ("vstm r0!, {s0, s1}", 0xeca0_0a02, End(-4), Aborts(4)),
    ("vldr d0, [r0]", 0xed90_0b00, End(-4), Aborts(4)),
];

/// Whether the instruction is a store, which has a clear L bit. The L bit of
/// LDRD is clear, too.
fn is_store(word: u32) -> bool {
    let is_ldrd = word >> 25 & 7 == 0 && word >> 4 & 0xf == 0xd;
    word >> 20 & 1 == 0 && !is_ldrd
}

/// Runs the transfers on the boards that `build` makes for a program. They
/// have [`END_OF_RAM`] bytes of RAM, which they see at 0, and an MMU that is
/// off or maps the devices. `is_v6` tells whether the CPU is an ARMv6 one.
pub(super) fn check<B: NativeBoard>(
    build: impl Fn(&[u32]) -> Pair<B>,
    registers: Registers,
    is_v6: bool,
) {
    let v6_transfers = if is_v6 { &V6_TRANSFERS[..] } else { &[] };
    for &(name, word, place, outcome) in TRANSFERS.iter().chain(v6_transfers) {
        let mut words = PROGRAM;
        words[INSTRUCTION] = word;
        let base = match place {
            Counter => registers.counter,
            Stored => registers.stored,
            Vector => {
                words[INSTRUCTION - 2] = 0xe580_7000;
                words[INSTRUCTION - 1] = 0xe580_7004;
                registers.vector
            }
            End(offset) => END_OF_RAM.wrapping_add_signed(offset),
        };
        let label = format!("{name} at {base:#x} ({outcome:?})");
        println!("{label}");
        let mut pair = build(&words);
        pair.each(|board| {
            let cpu = board.cpu();
            cpu.regs[2..9].copy_from_slice(&[2, 3, 0x40, 0x50, ROUNDS, RETURN, base]);
            cpu.regs[9..13].fill(0);
            cpu.regs[15] = 0;
            if is_v6 {
                cpu.vfp.fpexc = 1 << 30;
                cpu.cp15.cpacr = Cpacr::from_bits(0xf0_0000);
            }
        });
        // Each exception ends a run.
        for _ in 0..2 * ROUNDS {
            pair.run(1000);
        }
        let cpu = pair.native.cpu();
        assert_eq!(cpu.regs[6], 0, "{label}, at {:#x}", cpu.regs[15]);
        let moved = match outcome {
            Complete(moved) => moved,
            Aborts(_) | Misaligned => 0,
        };
        let is_base_loaded = word == 0xe990_0009;
        if !is_base_loaded {
            assert_eq!(cpu.regs[0], base.wrapping_add_signed(moved), "{label}");
        }
        let faults = if matches!(outcome, Complete(_)) {
            0
        } else {
            ROUNDS
        };
        assert_eq!(cpu.regs[11], faults, "{label}");
        let fault = match outcome {
            Complete(_) => None,
            Aborts(offset) => Some((base.wrapping_add_signed(offset), 0b1000)),
            Misaligned => Some((base, 0b0001)),
        };
        if let Some((address, status)) = fault {
            assert_eq!(cpu.regs[9], address, "{label}");
            if is_v6 {
                let expected = status | u32::from(is_store(word)) << 11;
                assert_eq!(cpu.regs[10], expected, "{label}");
            }
        }
        let stats = pair.native.native().stats();
        if pair.native.native().is_active() && stats.verified_instructions == 0 {
            assert_eq!(stats.callouts, 0, "{label}: {stats:?}");
            // The first rounds can run before there is a region.
            let runs = u64::from(ROUNDS) - 4;
            assert!(stats.accesses >= runs, "{label}: {stats:?}");
        }
    }
}
