//! The time that programs in AArch32 state take for an instruction.
//!
//! `RAX_A64_COMPAT_INSTRUCTIONS` is the number of instructions that each program runs. Without
//! it, the test does nothing. The numbers need a build with optimization:
//!
//! ```text
//! RAX_A64_COMPAT_INSTRUCTIONS=20000000 cargo test --release -p rax-isa-arm \
//!     --features smir-jit,vcpu --lib -- regions::compat::measurements --nocapture
//! ```

use std::time::Instant;

use super::*;

/// A CRC of the page at `USER_DATA`, one bit after the other, without an end.
const CRC_A32: [u32; 11] = [
    0xe7d1_3002, // ldrb r3, [r1, r2]
    0xe282_2001, // add r2, r2, #1
    0xe7eb_2052, // ubfx r2, r2, #0, #12
    0xe020_0003, // eor r0, r0, r3
    0xe3a0_4008, // mov r4, #8
    0xe310_0001, // tst r0, #1
    0xe1a0_00a0, // lsr r0, r0, #1
    0x1020_0005, // eorne r0, r0, r5
    0xe254_4001, // subs r4, r4, #1
    0x1aff_fffa, // bne .-16
    0xeaff_fff4, // b .-40
];
/// The same in T32 instructions.
const CRC_T32: [u16; 12] = [
    0x5c8b, // ldrb r3, [r1, r2]
    0x3201, // adds r2, #1
    0xf3c2, 0x020b, // ubfx r2, r2, #0, #12
    0x4058, // eors r0, r3
    0x2408, // movs r4, #8
    0x0840, // lsrs r0, r0, #1
    0xbf28, // it cs
    0x4068, // eorcs r0, r5
    0x3c01, // subs r4, #1
    0xd1fa, // bne .-8
    0xe7f3, // b .-22
];
/// Calls the kernel without an end.
const CALLS_A32: [u32; 3] = [
    0xe280_0001, // add r0, r0, #1
    0xef00_0000, // svc #0
    0xeaff_fffc, // b .-8
];

#[test]
fn nanoseconds_for_an_instruction() {
    let Ok(count) = std::env::var("RAX_A64_COMPAT_INSTRUCTIONS") else {
        return;
    };
    let count: u64 = count.parse().unwrap();
    let words = |program: &[u32]| program.iter().flat_map(|word| word.to_le_bytes()).collect();
    let halfwords = |program: &[u16]| program.iter().flat_map(|half| half.to_le_bytes()).collect();
    let programs: [(&str, u64, Vec<u8>); 4] = [
        ("crc in A32", A32, words(&CRC_A32)),
        ("crc in T32", T32, halfwords(&CRC_T32)),
        ("copy in A32", A32, words(&COPY_A32)),
        ("a call in A32", A32, words(&CALLS_A32)),
    ];
    for (name, spsr, program) in programs {
        let mut cpu = Setup::at(1).cpu(&[ERET], true);
        write_program(&mut cpu, TARGET, &program);
        // add x19, x19, #1; eret
        write_handler(&mut cpu, FROM_LOWER, &[0x9100_0673, ERET]);
        cpu.sysregs.el1.elr = TARGET;
        cpu.sysregs.el1.spsr = spsr;
        for (register, value) in [
            (0, 0xffff_ffff),
            (1, USER_DATA),
            (2, 0),
            (5, 0xedb8_8320),
            (6, OTHER_DATA),
            (19, 0),
        ] {
            cpu.set_x(register, value);
        }
        // They take the time of every stay in native code.
        cpu.jit.stats = None;
        let started = Instant::now();
        while cpu.instruction_count() < count {
            cpu.step_system_accelerated(4096).0.unwrap();
        }
        let elapsed = started.elapsed().as_nanos() as f64;
        let calls = cpu.get_x(19);
        if calls == 0 {
            assert_eq!(cpu.current_el, 0, "{name}: {:#x}", cpu.get_pc());
            let time = elapsed / cpu.instruction_count() as f64;
            println!("{name}: {time:.2} ns for an instruction");
        } else {
            println!("{name}: {:.2} ns", elapsed / calls as f64);
        }
    }
}
