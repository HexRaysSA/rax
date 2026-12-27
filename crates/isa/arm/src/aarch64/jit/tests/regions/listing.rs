//! Prints the native code of a program, to be read while working on a lowerer:
//!
//! ```text
//! RAX_A64_LIST="f8408422 8b020000 eb03003f 54ffffa1" cargo test -p rax-isa-arm \
//!     --features smir-jit,vcpu --lib -- --ignored --nocapture lists_native_code |
//!     grep '^0x' | llvm-mc -disassemble -triple=aarch64
//! ```

use super::*;

#[test]
#[ignore = "prints native code for a developer"]
fn lists_native_code() {
    let Ok(program) = std::env::var("RAX_A64_LIST") else {
        return;
    };
    let program: Vec<u32> = program
        .split_whitespace()
        .map(|word| u32::from_str_radix(word, 16).unwrap())
        .collect();
    let mut cpu = Setup::at(0).cpu(&program, true);
    cpu.sysregs.el1.cpacr = 3 << 20;
    let region = cpu.jit_compile_multi_block().expect("a region");
    let length = region.bytes - region.source.byte_count();
    // SAFETY: The region owns the mapping, which starts with `length` bytes of
    // native code. Nothing changes them while the region exists.
    let code = unsafe { std::slice::from_raw_parts(region.exec.as_ptr(), length) };
    println!("entry at byte {}", region.entry_offset);
    for line in code.chunks(4) {
        let bytes: Vec<String> = line.iter().map(|byte| format!("{byte:#04x}")).collect();
        println!("{}", bytes.join(","));
    }
}
