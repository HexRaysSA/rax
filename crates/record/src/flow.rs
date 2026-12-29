//! How instructions can continue, from their bytes.
//!
//! A recording states this for every instruction, so that a reader can tell
//! calls from jumps without a decoder. The classes describe the encoding. What
//! really happened follows from the next instruction of the recording.

use crate::arch::Isa;
use crate::form::Flow;

/// Mode of x86 code: the default size of operands in bits.
pub const X86_16: u8 = 16;
pub const X86_32: u8 = 32;
pub const X86_64: u8 = 64;
// A32 and A64 code have mode 0. The bytes of code in Jazelle state are not
// recorded.
pub use rax_core::attempt::{AARCH32, JAZELLE, THUMB};

/// The class of the instruction in `bytes`, which contain nothing else.
pub fn classify(isa: Isa, mode: u8, bytes: &[u8]) -> Flow {
    let class = match isa {
        Isa::X86_64 => x86(mode, bytes),
        Isa::Aarch64 if mode & AARCH32 != 0 => {
            return classify(Isa::Aarch32, mode & !AARCH32, bytes);
        }
        Isa::Aarch64 => word(bytes).map(a64),
        Isa::Aarch32 if mode == THUMB => thumb(bytes),
        Isa::Aarch32 => word(bytes).map(a32),
        Isa::CortexM => thumb(bytes),
        Isa::Riscv64 => riscv(bytes),
        Isa::Hexagon | Isa::Ebpf => None,
    };
    class.unwrap_or_default()
}

fn half(bytes: &[u8]) -> Option<u32> {
    Some(u16::from_le_bytes(bytes.get(..2)?.try_into().ok()?).into())
}

fn word(bytes: &[u8]) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(..4)?.try_into().ok()?))
}

fn x86(mode: u8, bytes: &[u8]) -> Option<Flow> {
    let is_prefix = |byte: &u8| {
        matches!(
            byte,
            0x26 | 0x2e | 0x36 | 0x3e | 0x64..=0x67 | 0xf0 | 0xf2 | 0xf3
        )
    };
    let prefixes = bytes.iter().take_while(|byte| is_prefix(byte)).count();
    let mut rest = bytes[prefixes..].iter().copied();
    let mut opcode = rest.next()?;
    let mut is_two_byte = false;
    if mode == X86_64 && opcode & 0xf0 == 0x40 {
        opcode = rest.next()?;
    } else if mode == X86_64 && opcode == 0xd5 {
        // REX2 selects the opcode map with its highest bit.
        is_two_byte = rest.next()? & 0x80 != 0;
        opcode = rest.next()?;
        if opcode == 0xa1 && !is_two_byte {
            // JMPABS
            return Some(Flow::Jump);
        }
    }
    if opcode == 0x0f && !is_two_byte {
        is_two_byte = true;
        opcode = rest.next()?;
    }
    let operand = rest.next();
    Some(if is_two_byte {
        match (opcode, operand) {
            (0x80..=0x8f, _) => Flow::ConditionalJump,
            // SYSRET and SYSEXIT
            (0x07 | 0x35, _) => Flow::Return,
            // SYSCALL, SYSENTER, VMCALL and VMMCALL
            (0x05 | 0x34, _) | (0x01, Some(0xc1 | 0xd9)) => Flow::System,
            _ => Flow::Sequential,
        }
    } else {
        match (opcode, operand.map(|operand| operand >> 3 & 7)) {
            (0x70..=0x7f | 0xe0..=0xe3, _) => Flow::ConditionalJump,
            // XBEGIN
            (0xc7, _) if operand == Some(0xf8) => Flow::ConditionalJump,
            (0xe9 | 0xea | 0xeb, _) => Flow::Jump,
            (0xe8, _) => Flow::Call,
            (0x9a, _) if mode != X86_64 => Flow::Call,
            (0xff, Some(2 | 3)) => Flow::IndirectCall,
            (0xff, Some(4 | 5)) => Flow::IndirectJump,
            (0xc2 | 0xc3 | 0xca | 0xcb | 0xcf, _) => Flow::Return,
            (0xcc | 0xcd | 0xce | 0xf1, _) => Flow::System,
            _ => Flow::Sequential,
        }
    })
}

fn a64(word: u32) -> Flow {
    match word >> 24 {
        0x14..=0x17 => Flow::Jump,
        0x94..=0x97 => Flow::Call,
        0x54 => Flow::ConditionalJump,
        // RETAASPPC and RETABSPPC
        0x55 => Flow::Return,
        // Compare and branch, test and branch
        0x34..=0x37 | 0xb4..=0xb7 | 0x74 | 0x75 | 0xf4 | 0xf5 => Flow::ConditionalJump,
        0xd4 => Flow::System,
        // Bit 24 selects the forms that authenticate the target.
        0xd6 | 0xd7 => match word >> 21 & 7 {
            0 => Flow::IndirectJump,
            1 => Flow::IndirectCall,
            _ => Flow::Return,
        },
        _ => Flow::Sequential,
    }
}

/// A write of the program counter. Values from the link register or the stack
/// are return addresses by convention.
fn write_pc(is_return: bool) -> Flow {
    match is_return {
        true => Flow::Return,
        false => Flow::IndirectJump,
    }
}

const SP: u32 = 13;
const LR: u32 = 14;
const PC: u32 = 15;

fn a32(word: u32) -> Flow {
    let condition = word >> 28;
    let (n, d, m) = (word >> 16 & 15, word >> 12 & 15, word & 15);
    if condition == 15 {
        return match word {
            _ if word & 0xfe00_0000 == 0xfa00_0000 => Flow::Call,
            // RFE
            _ if word & 0xfe50_0000 == 0xf810_0000 => Flow::Return,
            _ => Flow::Sequential,
        };
    }
    match word & 0x0ff0_00f0 {
        // BX, BXJ and BLX
        0x0120_0010 | 0x0120_0020 => return write_pc(m == LR),
        0x0120_0030 => return Flow::IndirectCall,
        // BKPT, HVC and SMC
        0x0120_0070 | 0x0140_0070 | 0x0160_0070 => return Flow::System,
        0x0160_0060 => return Flow::Return,
        _ => {}
    }
    match word >> 25 & 7 {
        5 if word & 1 << 24 != 0 => Flow::Call,
        5 if condition == 14 => Flow::Jump,
        5 => Flow::ConditionalJump,
        7 if word & 1 << 24 != 0 => Flow::System,
        // LDM
        4 if word & 0x0010_8000 == 0x0010_8000 => write_pc(n == SP),
        // LDR. With bits 25 and 4 set, this is a media instruction.
        2 | 3 if d == PC && word & 0x0050_0000 == 0x0010_0000 => match word & 0x0200_0010 {
            0x0200_0010 => Flow::Sequential,
            _ => write_pc(n == SP),
        },
        // Data processing apart from comparisons, multiplications and the
        // remaining loads and stores
        0 | 1 if d == PC && word & 0x0180_0000 != 0x0100_0000 => match word & 0x0200_0090 {
            0x0000_0090 => Flow::Sequential,
            _ => write_pc(word & 0x0fef_ffff == 0x01a0_f00e),
        },
        _ => Flow::Sequential,
    }
}

fn thumb(bytes: &[u8]) -> Option<Flow> {
    let first = half(bytes)?;
    if first >> 11 >= 0b11101 {
        return Some(thumb32(first, half(&bytes[2..])?));
    }
    let m = first >> 3 & 15;
    Some(match first >> 8 {
        0xdf | 0xbe => Flow::System,
        0xd0..=0xdd => Flow::ConditionalJump,
        0xe0..=0xe7 => Flow::Jump,
        // CBZ and CBNZ
        0xb1 | 0xb3 | 0xb9 | 0xbb => Flow::ConditionalJump,
        0x47 if first & 0x80 != 0 => Flow::IndirectCall,
        0x47 => write_pc(m == LR),
        0xbd => Flow::Return,
        // ADD and MOV with any register
        0x44 if first & 0x87 == 0x87 => Flow::IndirectJump,
        0x46 if first & 0x87 == 0x87 => write_pc(m == LR),
        _ => Flow::Sequential,
    })
}

fn thumb32(first: u32, second: u32) -> Flow {
    let n = first & 15;
    if first & 0xf800 == 0xf000 && second & 0x8000 != 0 {
        return match second & 0x5000 {
            0x1000 => Flow::Jump,
            0x5000 => Flow::Call,
            0x4000 if second & 1 == 0 => Flow::Call,
            // The loops of Armv8.1-M: LE and WLS
            0x4000 if second & 0x2000 == 0 => Flow::ConditionalJump,
            0x4000 => Flow::Sequential,
            _ if first & 0x0380 != 0x0380 => Flow::ConditionalJump,
            // Here the condition stands for other instructions.
            _ => match first & 0xfff0 {
                0xf3c0 => Flow::IndirectJump,
                0xf3d0 => Flow::Return,
                // HVC and SMC
                0xf7e0 | 0xf7f0 if second & 0x2000 == 0 => Flow::System,
                _ => Flow::Sequential,
            },
        };
    }
    match first & 0xfff0 {
        // TBB and TBH
        0xe8d0 if second & 0xffe0 == 0xf000 => Flow::IndirectJump,
        // LDM
        0xe890 | 0xe8b0 | 0xe910 | 0xe930 if second & 0x8000 != 0 => write_pc(n == SP),
        // RFE
        0xe810 | 0xe830 | 0xe990 | 0xe9b0 => Flow::Return,
        // LDR
        0xf850 | 0xf8d0 if second >> 12 == PC => write_pc(n == SP),
        _ => Flow::Sequential,
    }
}

fn riscv(bytes: &[u8]) -> Option<Flow> {
    // The calling convention passes return addresses in these registers.
    let is_link = |register: u32| matches!(register, 1 | 5);
    let first = half(bytes)?;
    if first & 3 != 3 {
        let register = first >> 7 & 31;
        return Some(match (first & 3, first >> 13) {
            (1, 5) => Flow::Jump,
            (1, 6 | 7) => Flow::ConditionalJump,
            // C.JR, C.JALR and C.EBREAK have no second register.
            (2, 4) if first >> 2 & 31 == 0 => match (first >> 12 & 1, register) {
                (0, _) => write_pc(is_link(register)),
                (_, 0) => Flow::System,
                _ => Flow::IndirectCall,
            },
            _ => Flow::Sequential,
        });
    }
    let word = word(bytes)?;
    let (d, s) = (word >> 7 & 31, word >> 15 & 31);
    Some(match word & 0x7f {
        0x63 => Flow::ConditionalJump,
        0x6f if is_link(d) => Flow::Call,
        0x6f => Flow::Jump,
        0x67 if is_link(d) => Flow::IndirectCall,
        0x67 => write_pc(is_link(s)),
        0x73 => match word {
            // ECALL and EBREAK
            0x0000_0073 | 0x0010_0073 => Flow::System,
            // SRET, MRET, MNRET and DRET
            0x1020_0073 | 0x3020_0073 | 0x7020_0073 | 0x7b20_0073 => Flow::Return,
            _ => Flow::Sequential,
        },
        _ => Flow::Sequential,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use Flow::*;

    fn check(isa: Isa, mode: u8, cases: &[(Flow, &[u8], &str)]) {
        for (flow, bytes, text) in cases {
            assert_eq!(classify(isa, mode, bytes), *flow, "{text}");
            assert_eq!(classify(isa, mode, &[]), Unknown);
        }
    }

    fn check_words(isa: Isa, cases: &[(Flow, u32, &str)]) {
        for (flow, word, text) in cases {
            assert_eq!(classify(isa, 0, &word.to_le_bytes()), *flow, "{text}");
        }
    }

    #[test]
    fn x86_instructions() {
        let cases: &[(Flow, &[u8], &str)] = &[
            (Sequential, &[0x90], "nop"),
            (Sequential, &[0x48, 0x89, 0xc3], "mov rbx, rax"),
            (Sequential, &[0xff, 0xc0], "inc eax"),
            (Sequential, &[0xff, 0x35, 0, 0, 0, 0], "push [rip]"),
            (ConditionalJump, &[0x74, 0x10], "je"),
            (ConditionalJump, &[0x0f, 0x85, 0, 1, 0, 0], "jne"),
            (ConditionalJump, &[0x2e, 0x0f, 0x85, 0, 1, 0, 0], "jne,pn"),
            (ConditionalJump, &[0xe3, 0xfe], "jrcxz"),
            (ConditionalJump, &[0xc7, 0xf8, 0, 0, 0, 0], "xbegin"),
            (Sequential, &[0xc7, 0xc0, 0, 0, 0, 0], "mov eax, 0"),
            (Jump, &[0xeb, 0xfe], "jmp"),
            (Jump, &[0xe9, 0, 0, 0, 0], "jmp"),
            (Jump, &[0xd5, 0, 0xa1, 0, 0, 0, 0, 0, 0, 0, 0], "jmpabs"),
            (ConditionalJump, &[0xd5, 0x80, 0x85, 0, 0, 0, 0], "jne"),
            (IndirectJump, &[0xff, 0xe0], "jmp rax"),
            (IndirectJump, &[0x41, 0xff, 0xe3], "jmp r11"),
            (IndirectJump, &[0x3e, 0xff, 0xe0], "notrack jmp rax"),
            (IndirectJump, &[0xff, 0x25, 0, 0, 0, 0], "jmp [rip]"),
            (Call, &[0xe8, 0, 0, 0, 0], "call"),
            (IndirectCall, &[0xff, 0xd0], "call rax"),
            (IndirectCall, &[0x41, 0xff, 0x55, 0], "call [r13]"),
            (Return, &[0xc3], "ret"),
            (Return, &[0xf3, 0xc3], "rep ret"),
            (Return, &[0xc2, 8, 0], "ret 8"),
            (Return, &[0x48, 0xcf], "iretq"),
            (Return, &[0x48, 0x0f, 0x07], "sysretq"),
            (System, &[0x0f, 0x05], "syscall"),
            (System, &[0xcd, 0x80], "int 0x80"),
            (System, &[0xcc], "int3"),
            (System, &[0x0f, 0x01, 0xc1], "vmcall"),
            (Sequential, &[0x0f, 0x01, 0xd0], "xgetbv"),
            (Sequential, &[0xf3, 0x0f, 0x1e, 0xfa], "endbr64"),
        ];
        check(Isa::X86_64, X86_64, cases);
        let cases: &[(Flow, &[u8], &str)] = &[
            (Sequential, &[0x40], "inc eax"),
            (Sequential, &[0xd5, 0x0a], "aad"),
            (Call, &[0x9a, 0, 0, 0, 0, 0x33, 0], "call far"),
            (Jump, &[0xea, 0, 0, 0, 0, 0x33, 0], "jmp far"),
        ];
        check(Isa::X86_64, X86_32, cases);
        assert_eq!(classify(Isa::X86_64, X86_64, &[0x0f]), Unknown);
    }

    #[test]
    fn a64_instructions() {
        let cases = [
            (Sequential, 0xd503_201f, "nop"),
            (Sequential, 0x9100_0400, "add x0, x0, #1"),
            (Jump, 0x1400_0001, "b"),
            (Jump, 0x17ff_ffff, "b"),
            (Call, 0x9400_0001, "bl"),
            (ConditionalJump, 0x5400_0020, "b.eq"),
            (ConditionalJump, 0xb400_0040, "cbz x0"),
            (ConditionalJump, 0x3700_0040, "tbnz w0, #0"),
            (IndirectJump, 0xd61f_0200, "br x16"),
            (IndirectJump, 0xd71f_0a11, "braa x16, x17"),
            (IndirectCall, 0xd63f_0100, "blr x8"),
            (IndirectCall, 0xd73f_0909, "blraa x8, x9"),
            (Return, 0xd65f_03c0, "ret"),
            (Return, 0xd65f_0bff, "retaa"),
            (Return, 0xd69f_03e0, "eret"),
            (System, 0xd400_0001, "svc #0"),
            (System, 0xd420_0000, "brk #0"),
        ];
        check_words(Isa::Aarch64, &cases);
    }

    #[test]
    fn a32_instructions() {
        let cases = [
            (Sequential, 0xe1a0_0000, "mov r0, r0"),
            (Sequential, 0xe35f_0000, "cmp pc, #0"),
            (Sequential, 0xe129_f000, "msr cpsr_fc, r0"),
            (Sequential, 0xe300_f123, "movw pc, #0x123"),
            (Sequential, 0xe58d_f000, "str pc, [sp]"),
            (Sequential, 0xe5dd_f000, "ldrb pc, [sp]"),
            (Jump, 0xea00_0000, "b"),
            (ConditionalJump, 0x0a00_0000, "beq"),
            (Call, 0xeb00_0000, "bl"),
            (Call, 0xfa00_0000, "blx"),
            (IndirectCall, 0xe12f_ff33, "blx r3"),
            (IndirectJump, 0xe12f_ff13, "bx r3"),
            (Return, 0xe12f_ff1e, "bx lr"),
            (Return, 0xe1a0_f00e, "mov pc, lr"),
            (IndirectJump, 0xe1a0_f003, "mov pc, r3"),
            (IndirectJump, 0xe08f_f103, "add pc, pc, r3, lsl #2"),
            (Return, 0xe8bd_8010, "pop {r4, pc}"),
            (Return, 0xe49d_f004, "pop {pc}"),
            (IndirectJump, 0xe59f_f000, "ldr pc, [pc]"),
            (IndirectJump, 0xe79f_f103, "ldr pc, [pc, r3, lsl #2]"),
            (Sequential, 0xe713_f211, "sdiv r3, r1, r2"),
            (Return, 0xf8bd_0a00, "rfeia sp!"),
            (Return, 0xe160_006e, "eret"),
            (System, 0xef00_0000, "svc 0"),
            (System, 0xe120_0070, "bkpt"),
        ];
        check_words(Isa::Aarch32, &cases);
    }

    #[test]
    fn thumb_instructions() {
        let cases: &[(Flow, &[u8], &str)] = &[
            (Sequential, &[0x00, 0xbf], "nop"),
            (Sequential, &[0x08, 0xbf], "it eq"),
            (Sequential, &[0x00, 0xde], "udf"),
            (ConditionalJump, &[0x00, 0xd0], "beq"),
            (ConditionalJump, &[0x08, 0xb1], "cbz r0"),
            (Jump, &[0xfe, 0xe7], "b"),
            (IndirectJump, &[0x18, 0x47], "bx r3"),
            (Return, &[0x70, 0x47], "bx lr"),
            (IndirectCall, &[0x98, 0x47], "blx r3"),
            (Return, &[0x10, 0xbd], "pop {r4, pc}"),
            (Return, &[0xf7, 0x46], "mov pc, lr"),
            (IndirectJump, &[0x9f, 0x46], "mov pc, r3"),
            (IndirectJump, &[0x9f, 0x44], "add pc, r3"),
            (System, &[0x00, 0xdf], "svc 0"),
            (System, &[0x00, 0xbe], "bkpt 0"),
            (Call, &[0x00, 0xf0, 0x00, 0xf8], "bl"),
            (Call, &[0x00, 0xf0, 0x00, 0xe8], "blx"),
            (Jump, &[0x00, 0xf0, 0x00, 0xb8], "b.w"),
            (ConditionalJump, &[0x00, 0xf0, 0x00, 0x80], "beq.w"),
            (ConditionalJump, &[0x40, 0xf0, 0x01, 0xc0], "wls lr, r0"),
            (Sequential, &[0x40, 0xf0, 0x01, 0xe0], "dls lr, r0"),
            (Sequential, &[0xef, 0xf3, 0x05, 0x80], "mrs r0, ipsr"),
            (Sequential, &[0xbf, 0xf3, 0x5f, 0x8f], "dmb sy"),
            (Return, &[0xde, 0xf3, 0x00, 0x8f], "eret"),
            (System, &[0xf0, 0xf7, 0x00, 0x80], "smc #0"),
            (Sequential, &[0xf0, 0xf7, 0x00, 0xa0], "udf.w"),
            (IndirectJump, &[0xdf, 0xe8, 0x03, 0xf0], "tbb [pc, r3]"),
            (Return, &[0xbd, 0xe8, 0xf0, 0x81], "pop.w {r4-r8, pc}"),
            (Return, &[0x5d, 0xf8, 0x04, 0xfb], "ldr pc, [sp], #4"),
            (IndirectJump, &[0xdf, 0xf8, 0x00, 0xf0], "ldr.w pc, [pc]"),
        ];
        check(Isa::Aarch32, THUMB, cases);
        check(Isa::CortexM, 0, cases);
        assert_eq!(classify(Isa::CortexM, 0, &[0x00, 0xf0]), Unknown);
    }

    #[test]
    fn riscv_instructions() {
        let cases = [
            (Sequential, 0x0000_0013, "nop"),
            (ConditionalJump, 0x0000_0063, "beqz zero"),
            (Jump, 0x0000_006f, "j"),
            (Call, 0x0000_00ef, "jal ra"),
            (IndirectCall, 0x0007_80e7, "jalr a5"),
            (IndirectJump, 0x0007_8067, "jr a5"),
            (Return, 0x0000_8067, "ret"),
            (System, 0x0000_0073, "ecall"),
            (System, 0x0010_0073, "ebreak"),
            (Return, 0x1020_0073, "sret"),
            (Return, 0x3020_0073, "mret"),
            (Sequential, 0x1050_0073, "wfi"),
            (Sequential, 0xc000_2573, "rdcycle a0"),
        ];
        check_words(Isa::Riscv64, &cases);
        let cases: &[(Flow, &[u8], &str)] = &[
            (Sequential, &[0x01, 0x00], "c.nop"),
            (Sequential, &[0x05, 0x25], "c.addiw a0, 1"),
            (Jump, &[0x01, 0xa0], "c.j"),
            (ConditionalJump, &[0x01, 0xc1], "c.beqz a0"),
            (ConditionalJump, &[0x01, 0xe1], "c.bnez a0"),
            (Return, &[0x82, 0x80], "c.jr ra"),
            (IndirectJump, &[0x82, 0x87], "c.jr a5"),
            (IndirectCall, &[0x82, 0x97], "c.jalr a5"),
            (System, &[0x02, 0x90], "c.ebreak"),
            (Sequential, &[0x3e, 0x85], "c.mv a0, a5"),
        ];
        check(Isa::Riscv64, 0, cases);
    }
}
