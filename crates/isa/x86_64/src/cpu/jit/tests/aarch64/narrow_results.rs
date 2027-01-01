//! Results of 8 and 16 bits in front of an extension of the same register.
//!
//! The native code can write all 32 bits of such a result if nothing observes the
//! others. The programs have every combination of a narrow result, an instruction that
//! may observe the register or the flags, an extension, and what is behind it.

use super::super::census::differential::Random;
use super::super::page_loops::{ABSENT, DATA};
use super::shared_lookups::machines;
use vm_memory::{Bytes, GuestAddress};

const CODE: u64 = 0x10_0000;
/// Distance between two programs.
const SLOT: u64 = 0x20;

/// Instructions with a result in CL, CH or CX.
const RESULTS: &[(&str, &[u8])] = &[
    ("xor cl, al", &[0x30, 0xC1]),
    ("and cl, al", &[0x20, 0xC1]),
    ("or cl, al", &[0x08, 0xC1]),
    ("add cl, al", &[0x00, 0xC1]),
    ("sub cl, al", &[0x28, 0xC1]),
    ("adc cl, al", &[0x10, 0xC1]),
    ("mov cl, al", &[0x88, 0xC1]),
    ("mov cl, 80h", &[0xB1, 0x80]),
    ("not cl", &[0xF6, 0xD1]),
    ("neg cl", &[0xF6, 0xD9]),
    ("add cl, 7Fh", &[0x80, 0xC1, 0x7F]),
    ("xor cl, cl", &[0x30, 0xC9]),
    ("shr cl, 3", &[0xC0, 0xE9, 0x03]),
    ("inc cl", &[0xFE, 0xC1]),
    ("xor cl, ah", &[0x30, 0xE1]),
    ("xor ch, al", &[0x30, 0xC5]),
    ("xor cx, ax", &[0x66, 0x31, 0xC1]),
    ("add cx, ax", &[0x66, 0x01, 0xC1]),
    ("mov cx, ax", &[0x66, 0x89, 0xC1]),
    ("neg cx", &[0x66, 0xF7, 0xD9]),
];

/// RBX points to memory that is absent in half of the runs.
const BETWEEN: &[(&str, &[u8])] = &[
    ("", &[]),
    ("mov edx, ecx", &[0x89, 0xCA]),
    ("mov dl, cl", &[0x88, 0xCA]),
    ("movzx edx, cx", &[0x0F, 0xB7, 0xD1]),
    ("cmp cl, dl", &[0x38, 0xD1]),
    ("mov edx, [rbx]", &[0x8B, 0x13]),
    ("setz dl", &[0x0F, 0x94, 0xC2]),
    ("setc dl", &[0x0F, 0x92, 0xC2]),
    ("setp dl", &[0x0F, 0x9A, 0xC2]),
    ("lahf", &[0x9F]),
    ("js +0", &[0x78, 0x00]),
    ("cpuid", &[0x0F, 0xA2]),
];

const EXTENSIONS: &[(&str, &[u8])] = &[
    ("movzx ecx, cl", &[0x0F, 0xB6, 0xC9]),
    ("movzx rcx, cl", &[0x48, 0x0F, 0xB6, 0xC9]),
    ("movsx ecx, cl", &[0x0F, 0xBE, 0xC9]),
    ("movsx rcx, cl", &[0x48, 0x0F, 0xBE, 0xC9]),
    ("movzx ecx, cx", &[0x0F, 0xB7, 0xC9]),
    ("movsx rcx, cx", &[0x48, 0x0F, 0xBF, 0xC9]),
    ("movzx ecx, ch", &[0x0F, 0xB6, 0xCD]),
    ("movzx cx, cl", &[0x66, 0x0F, 0xB6, 0xC9]),
    ("movzx edx, cl", &[0x0F, 0xB6, 0xD1]),
];

/// The second one replaces all flags.
const ENDS: [(&str, &[u8]); 2] = [("", &[]), ("test eax, eax", &[0x85, 0xC0])];

/// Comparisons of narrow values with zero. RAX has the value, or RBX points to it.
const COMPARISONS: &[(&str, &[u8])] = &[
    ("cmp al, 0", &[0x3C, 0x00]),
    ("cmp ah, 0", &[0x80, 0xFC, 0x00]),
    ("cmp ax, 0", &[0x66, 0x83, 0xF8, 0x00]),
    ("cmp byte [rbx], 0", &[0x80, 0x3B, 0x00]),
    ("cmp word [rbx], 0", &[0x66, 0x83, 0x3B, 0x00]),
];

/// What reads the flags behind it, or replaces the value in front of a reader.
const READERS: &[(&str, &[u8])] = &[
    ("", &[]),
    ("mov eax, edx", &[0x89, 0xD0]),
    ("mov eax, edx; lahf", &[0x89, 0xD0, 0x9F]),
    ("mov edx, [rbx]; setp cl", &[0x8B, 0x13, 0x0F, 0x9A, 0xC1]),
    ("lea edx, [rdx]; setz cl", &[0x8D, 0x12, 0x0F, 0x94, 0xC1]),
    ("adc edx, 0", &[0x83, 0xD2, 0x00]),
    ("inc edx", &[0xFF, 0xC2]),
    ("seto cl", &[0x0F, 0x90, 0xC1]),
    ("js +0", &[0x78, 0x00]),
    ("jbe +0", &[0x76, 0x00]),
    ("jp +0", &[0x7A, 0x00]),
    ("cpuid", &[0x0F, 0xA2]),
];

#[test]
fn results_in_front_of_extensions_agree_with_the_interpreter() {
    const FLAGS: u64 = 0x8D5;
    let mut pair = machines();
    let mut random = Random(0x006E_6172_726F_7731);
    let programs = RESULTS.iter().flat_map(|result| {
        BETWEEN.iter().flat_map(move |between| {
            EXTENSIONS
                .iter()
                .flat_map(move |extension| ENDS.map(|end| [*result, *between, *extension, end]))
        })
    });
    let (mut ends, mut faults) = (0, 0);
    for (program, pc) in programs.zip((CODE..DATA).step_by(SLOT as usize)) {
        let name = program.map(|(name, _)| name).join("; ");
        pair.load(pc, &program.map(|(_, code)| code).concat());
        for base in [DATA, ABSENT] {
            let values = [random.next(), random.next(), random.next()];
            let flags = random.next() & FLAGS | 2;
            pair.both(|machine| {
                machine.reset_cpu();
                let regs = &mut machine.cpu.regs;
                [regs.rax, regs.rcx, regs.rdx] = values;
                (regs.rip, regs.rbx, regs.rflags) = (pc, base, flags);
            });
            let label = format!("{name}: {values:#x?}, flags {flags:#x}, RBX {base:#x}");
            match pair.assert_agrees(20, &label).reason.as_str() {
                "end" => ends += 1,
                _ => faults += 1,
            }
        }
    }
    let loads = RESULTS.len() * EXTENSIONS.len() * ENDS.len();
    let all = 2 * loads * BETWEEN.len();
    assert_eq!((ends, faults), (all - loads, loads));
}

/// Native code derives the flags from the value itself.
#[test]
fn comparisons_with_zero_agree_with_the_interpreter() {
    const VALUES: [u16; 9] = [0, 1, 0x7F, 0x80, 0xFF, 0x100, 0x7F00, 0x8000, 0xFFFF];
    let mut pair = machines();
    let mut random = Random(0x7A65_726F);
    let programs = COMPARISONS.iter().flat_map(|comparison| {
        READERS.iter().flat_map(move |reader| {
            let next: (&str, &[u8]) = ("test edx, edx", &[0x85, 0xD2]);
            [
                [*comparison, *reader, ("", &[])],
                [*comparison, *reader, next],
            ]
        })
    });
    for (program, pc) in programs.zip((CODE..DATA).step_by(SLOT as usize)) {
        let name = program.map(|(name, _)| name).join("; ");
        pair.load(pc, &program.map(|(_, code)| code).concat());
        for value in VALUES {
            let [rax, rdx, flags] = [random.next(), random.next(), random.next()];
            pair.both(|machine| {
                let address = GuestAddress(DATA);
                let bytes = value.to_le_bytes();
                machine.memory.write_slice(&bytes, address).unwrap();
                machine.reset_cpu();
                let regs = &mut machine.cpu.regs;
                (regs.rax, regs.rdx) = (rax & !0xFFFF | u64::from(value), rdx);
                (regs.rip, regs.rbx, regs.rflags) = (pc, DATA, flags & 0x8D5 | 2);
            });
            let label = format!("{name}: {value:#x}");
            let end = pair.assert_agrees(20, &label);
            assert_eq!(end.reason, "end", "{label}");
        }
    }
}
