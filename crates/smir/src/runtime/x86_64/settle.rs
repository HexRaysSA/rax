//! Status flags of the guest from the operands of an instruction.
//!
//! `rax_smir_chain_settle` replaces the recipe in the word of the flags with the
//! flags (see [`X86FlagRecipe`]). RBP leads to the words of
//! `abi::x86_64::chain_link`. The routine changes only the flags of the host.

use crate::abi::x86_64::{X86_LINK_FLAGS_AT_RBP, X86_LINK_OPERANDS_AT_RBP, X86FlagRecipe};

// RSI and RDX are the operands, and ECX is the lower half of the recipe.
macro_rules! x86_chain_settle {
    ($label:literal) => {
        core::arch::global_asm!(
            ".text",
            ".p2align 4",
            $label,
            "push rax",
            "push rcx",
            "push rdx",
            "push rsi",
            "mov ecx, [rbp + {recipe}]",
            "mov rsi, [rbp + {first}]",
            "mov rdx, [rbp + {second}]",
            "test ch, {immediate}",
            "jz 2f",
            "movsx rdx, word ptr [rbp + {recipe} + {immediate_at}]",
            "2:",
            "test ch, {and}",
            "jz 2f",
            "and rsi, rdx",
            "2:",
            "test ch, {and} + {single}",
            "jz 2f",
            "xor edx, edx",
            "2:",
            // Compute the first operand from the result.
            "test ch, {result}",
            "jz 3f",
            "test ch, {subtracts}",
            "jnz 2f",
            "sub rsi, rdx",
            "jmp 3f",
            "2:",
            "add rsi, rdx",
            "3:",
            // AF and PF depend on the lowest byte. The others are those of the
            // operands at the upper end of a register. ECX has its lowest byte
            // left.
            "test ch, {subtracts}",
            "mov eax, esi",
            "jnz 2f",
            "add al, dl",
            "lahf",
            "mov ch, ah",
            "shl rsi, cl",
            "shl rdx, cl",
            "add rsi, rdx",
            "jmp 3f",
            "2:",
            "sub al, dl",
            "lahf",
            "mov ch, ah",
            "shl rsi, cl",
            "shl rdx, cl",
            "sub rsi, rdx",
            "3:",
            "lahf",
            "seto al",
            "and ch, 0x16", // AF, PF and the bit of a settled word
            "and ah, 0xC1", // SF, ZF and CF
            "or ah, ch",
            "test byte ptr [rbp + {recipe} + 1], {carry}",
            "jz 2f",
            "and ah, 0xFE",
            "or ah, [rbp + {recipe} + {carry_at}]",
            "2:",
            "test byte ptr [rbp + {recipe} + 1], {overflow}",
            "jz 2f",
            "mov al, [rbp + {recipe} + {overflow_at}]",
            "2:",
            "mov [rbp + {recipe}], ax",
            "pop rsi",
            "pop rdx",
            "pop rcx",
            "pop rax",
            "ret",
            recipe = const X86_LINK_FLAGS_AT_RBP,
            first = const X86_LINK_OPERANDS_AT_RBP[0],
            second = const X86_LINK_OPERANDS_AT_RBP[1],
            immediate = const X86FlagRecipe::IMMEDIATE,
            immediate_at = const X86FlagRecipe::IMMEDIATE_AT,
            and = const X86FlagRecipe::AND,
            single = const X86FlagRecipe::SINGLE,
            result = const X86FlagRecipe::RESULT,
            subtracts = const X86FlagRecipe::SUBTRACTS,
            carry = const X86FlagRecipe::CARRY,
            carry_at = const X86FlagRecipe::CARRY_AT,
            overflow = const X86FlagRecipe::OVERFLOW,
            overflow_at = const X86FlagRecipe::OVERFLOW_AT,
        );
    };
}

#[cfg(target_vendor = "apple")]
x86_chain_settle!(".globl _rax_smir_chain_settle\n_rax_smir_chain_settle:");
#[cfg(not(target_vendor = "apple"))]
x86_chain_settle!(".globl rax_smir_chain_settle\nrax_smir_chain_settle:");

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::x86_64::GuestRegs;
    use crate::runtime::executable_memory::ExecutableMemory;
    use std::arch::asm;

    const STATUS: u64 = 0x8D5;
    /// CF, SF, ZF and PF, which every operation defines.
    const RESULT_STATUS: u64 = 0xC5;

    #[derive(Clone, Copy, Debug)]
    enum Operation {
        Add,
        Sub,
        And,
    }

    /// Status flags and result of the host instruction for operands of `width`
    /// bits.
    fn execute(operation: Operation, width: u32, first: u64, second: u64) -> (u64, u64) {
        let (mut value, flags): (u64, u64);
        macro_rules! run {
            ($instruction:literal, $size:literal) => {
                // SAFETY: the instruction changes one register and the flags,
                // which the stack returns.
                unsafe {
                    asm!(
                        concat!($instruction, " {0:", $size, "}, {1:", $size, "}"),
                        "pushfq",
                        "pop {2}",
                        inout(reg_abcd) first => value,
                        in(reg_abcd) second,
                        out(reg) flags,
                    )
                }
            };
        }
        macro_rules! widths {
            ($instruction:literal) => {
                match width {
                    8 => run!($instruction, "l"),
                    16 => run!($instruction, "x"),
                    32 => run!($instruction, "e"),
                    _ => run!($instruction, "r"),
                }
            };
        }
        match operation {
            Operation::Add => widths!("add"),
            Operation::Sub => widths!("sub"),
            Operation::And => widths!("and"),
        }
        if width < 64 {
            value &= (1 << width) - 1;
        }
        (flags & STATUS, value)
    }

    /// Flags of a recipe, whose word has `upper` in its upper half.
    struct Settler(ExecutableMemory);

    impl Settler {
        fn new() -> Self {
            let word = |at: i32| at.to_le_bytes();
            let mut code = vec![0x55, 0x48, 0x89, 0xE5]; // push rbp; mov rbp, rsp
            // mov [rbp + at], reg for R8, R9 and R10
            for (at, modrm) in [
                (X86_LINK_FLAGS_AT_RBP, 0x85),
                (X86_LINK_OPERANDS_AT_RBP[0], 0x8D),
                (X86_LINK_OPERANDS_AT_RBP[1], 0x95),
            ] {
                code.extend([0x4C, 0x89, modrm]);
                code.extend(word(at));
            }
            code.extend([0xFF, 0x95]); // call [rbp + settle]
            code.extend(word(crate::abi::x86_64::X86_LINK_SETTLE_AT_RBP));
            code.extend([0x4C, 0x8B, 0x9D]); // mov r11, [rbp + flags]
            code.extend(word(X86_LINK_FLAGS_AT_RBP));
            code.extend([0x5D, 0xC3]); // pop rbp; ret
            Self(ExecutableMemory::new(&code).expect("map the code"))
        }

        /// Status flags in the word behind the routine.
        fn settle(&self, lower: u32, upper: u32, first: u64, second: u64) -> u64 {
            let mut regs = GuestRegs::default();
            for (index, register) in regs.gpr.iter_mut().enumerate() {
                *register = 0x1111 * index as u64;
            }
            regs.gpr[8] = u64::from(lower) | u64::from(upper) << 32;
            (regs.gpr[9], regs.gpr[10]) = (first, second);
            let before = regs.gpr;
            // SAFETY: the code uses the words of its trampoline and changes R11.
            unsafe { self.0.run_x86_64(0, &mut regs) };
            let word = std::mem::replace(&mut regs.gpr[11], before[11]);
            assert_eq!(regs.gpr, before);
            let (overflow, status) = (word & 0xFF, word >> 8 & 0xFF);
            assert_eq!(status & 0x2A, 2, "a settled word: {word:#x}");
            assert!(overflow <= 1);
            overflow << 11 | status & 0xD5
        }
    }

    const VALUES: [u64; 13] = [
        0,
        1,
        2,
        0xF,
        0x10,
        0x7F,
        0x80,
        0xFF,
        0x7FFF,
        0x8000,
        0x7FFF_FFFF,
        0x8000_0000,
        u64::MAX / 2,
    ];

    fn operands() -> impl Iterator<Item = (u64, u64)> {
        let values = || VALUES.into_iter().flat_map(|value| [value, !value]);
        values().flat_map(move |first| values().map(move |second| (first, second)))
    }

    const WIDTHS: [u32; 4] = [8, 16, 32, 64];

    #[test]
    fn a_recipe_gives_the_flags_of_its_instruction() {
        const RESULT: u8 = X86FlagRecipe::RESULT;
        const SUBTRACTS: u8 = X86FlagRecipe::SUBTRACTS;
        let settler = Settler::new();
        for (first, second) in operands() {
            for width in WIDTHS {
                let settle = |kind, first, second| {
                    settler.settle(X86FlagRecipe::word(kind, width, 0), 0, first, second)
                };
                let context = format!("{first:#x} {second:#x} {width}");
                let (flags, sum) = execute(Operation::Add, width, first, second);
                assert_eq!(settle(0, first, second), flags, "add {context}");
                assert_eq!(settle(RESULT, sum, second), flags, "add {context}");
                let (flags, difference) = execute(Operation::Sub, width, first, second);
                assert_eq!(settle(SUBTRACTS, first, second), flags, "sub {context}");
                let undone = settle(RESULT | SUBTRACTS, difference, second);
                assert_eq!(undone, flags, "sub {context}");
                // AF is undefined.
                let (flags, product) = execute(Operation::And, width, first, second);
                let flags = flags & !0x10;
                assert_eq!(
                    settle(X86FlagRecipe::AND, first, second),
                    flags,
                    "{context}"
                );
                assert_eq!(settle(X86FlagRecipe::SINGLE, product, second), flags);
            }
        }
    }

    #[test]
    fn a_recipe_can_have_an_operand_and_flags() {
        let settler = Settler::new();
        for (first, second) in operands() {
            let immediate = second as i16;
            for width in WIDTHS {
                let kind = X86FlagRecipe::IMMEDIATE | X86FlagRecipe::SUBTRACTS;
                let word = X86FlagRecipe::word(kind, width, immediate);
                let (flags, _) = execute(Operation::Sub, width, first, immediate as u64);
                assert_eq!(settler.settle(word, 0, first, 0x1234), flags);

                let kind = X86FlagRecipe::SINGLE | X86FlagRecipe::CARRY | X86FlagRecipe::OVERFLOW;
                let word = X86FlagRecipe::word(kind, width, 0);
                let (flags, _) = execute(Operation::And, width, first, first);
                for (carry, overflow) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let upper = carry | overflow << 8;
                    let settled = settler.settle(word, upper, first, 0x1234);
                    let expected = flags & RESULT_STATUS | u64::from(carry | overflow << 11);
                    assert_eq!(settled, expected, "{first:#x} {width}");
                }
            }
        }
    }
}
