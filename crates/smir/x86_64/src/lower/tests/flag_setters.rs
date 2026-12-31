//! Status flags across accesses and transfers behind each kind of instruction that
//! sets them, against the flags of the host instruction.

use super::chain_link::{Form, HLT, Region, state_with};
use super::compact::count;
use super::compact::native::{BASE, Memory, STATUS};
use crate::admission::{ExecMem, GuestRegs};
use rax_smir::abi::x86_64::{X86_CHAIN_ENTRIES, X86ChainEntry};
use rax_smir::ir::X86LiftMode;

const PC: u64 = 0x40_1000;
const MODE: X86LiftMode = X86LiftMode::Mode64;
const AF: u64 = 1 << 4;
const CF: u64 = 1;

/// LAHF and SETO AL, which save the flags.
const SAVE: [u8; 4] = [0x9F, 0x0F, 0x90, 0xC0];

/// An instruction with RCX and RDX as its operands. In the other form, a register
/// of the state has the place of RCX.
pub(super) struct Setter {
    pub(super) code: &'static [u8],
    /// The same instruction on RCX for a form on another register.
    pub(super) on_rcx: Option<(&'static [u8], usize)>,
    /// AF is not defined.
    pub(super) is_logical: bool,
}

const fn arithmetic(code: &'static [u8]) -> Setter {
    Setter {
        code,
        on_rcx: None,
        is_logical: false,
    }
}

const fn logical(code: &'static [u8]) -> Setter {
    Setter {
        code,
        on_rcx: None,
        is_logical: true,
    }
}

const fn moved(code: &'static [u8], register: usize, on_rcx: &'static [u8]) -> Setter {
    Setter {
        code,
        on_rcx: Some((on_rcx, register)),
        is_logical: false,
    }
}

/// An instruction with an operand at `[rsi + 0x20]`, which has the value of RDX.
const fn in_memory(code: &'static [u8], on_rcx: &'static [u8], is_logical: bool) -> Setter {
    Setter {
        code,
        on_rcx: Some((on_rcx, 1)),
        is_logical,
    }
}

pub(super) const SETTERS: [Setter; 65] = [
    arithmetic(&[0x48, 0x39, 0xD1]),                // cmp rcx, rdx
    arithmetic(&[0x39, 0xD1]),                      // cmp ecx, edx
    arithmetic(&[0x66, 0x39, 0xD1]),                // cmp cx, dx
    arithmetic(&[0x38, 0xD1]),                      // cmp cl, dl
    arithmetic(&[0x48, 0x83, 0xF9, 0x85]),          // cmp rcx, -123
    arithmetic(&[0x81, 0xF9, 0, 0, 0, 0x80]),       // cmp ecx, 0x80000000
    arithmetic(&[0x48, 0x81, 0xF9, 0, 0, 1, 0x80]), // cmp rcx, -0x7fff0000
    arithmetic(&[0x80, 0xF9, 0x80]),                // cmp cl, 0x80
    logical(&[0x48, 0x85, 0xD1]),                   // test rcx, rdx
    logical(&[0x48, 0x85, 0xC9]),                   // test rcx, rcx
    logical(&[0x85, 0xC9]),                         // test ecx, ecx
    logical(&[0x66, 0x85, 0xD1]),                   // test cx, dx
    logical(&[0x84, 0xC9]),                         // test cl, cl
    logical(&[0xF6, 0xC1, 0x81]),                   // test cl, 0x81
    logical(&[0xF7, 0xC1, 0, 0, 0xFF, 0x80]),       // test ecx, 0x80ff0000
    arithmetic(&[0x48, 0x01, 0xD1]),                // add rcx, rdx
    arithmetic(&[0x01, 0xD1]),                      // add ecx, edx
    arithmetic(&[0x66, 0x01, 0xD1]),                // add cx, dx
    arithmetic(&[0x00, 0xD1]),                      // add cl, dl
    arithmetic(&[0x48, 0x83, 0xC1, 0x08]),          // add rcx, 8
    arithmetic(&[0x48, 0x81, 0xC1, 0, 0, 0, 0x80]), // add rcx, -0x80000000
    arithmetic(&[0x83, 0xC1, 0xFF]),                // add ecx, -1
    arithmetic(&[0x66, 0x83, 0xC1, 0x7F]),          // add cx, 127
    arithmetic(&[0x48, 0x01, 0xC9]),                // add rcx, rcx
    arithmetic(&[0x48, 0x29, 0xD1]),                // sub rcx, rdx
    arithmetic(&[0x29, 0xD1]),                      // sub ecx, edx
    arithmetic(&[0x28, 0xD1]),                      // sub cl, dl
    arithmetic(&[0x48, 0x83, 0xE9, 0x80]),          // sub rcx, -128
    arithmetic(&[0x81, 0xE9, 0, 0, 0, 0x80]),       // sub ecx, 0x80000000
    logical(&[0x48, 0x29, 0xC9]),                   // sub rcx, rcx
    logical(&[0x31, 0xC9]),                         // xor ecx, ecx
    logical(&[0x48, 0x21, 0xD1]),                   // and rcx, rdx
    logical(&[0x66, 0x09, 0xD1]),                   // or cx, dx
    logical(&[0x30, 0xD1]),                         // xor cl, dl
    logical(&[0x48, 0xC1, 0xE1, 0x03]),             // shl rcx, 3
    logical(&[0xD1, 0xE9]),                         // shr ecx, 1
    logical(&[0x66, 0xC1, 0xF9, 0x02]),             // sar cx, 2
    logical(&[0xD0, 0xE1]),                         // shl cl, 1
    arithmetic(&[0x48, 0xFF, 0xC1]),                // inc rcx
    arithmetic(&[0xFF, 0xC9]),                      // dec ecx
    arithmetic(&[0xFE, 0xC1]),                      // inc cl
    arithmetic(&[0x66, 0xFF, 0xC9]),                // dec cx
    arithmetic(&[0x48, 0xF7, 0xD9]),                // neg rcx
    // cmp rbp, rdx; sub rbp, rdx; add rbp, 100; inc rbp; cmp r16, rdx
    moved(&[0x48, 0x39, 0xD5], 5, &[0x48, 0x39, 0xD1]),
    moved(&[0x48, 0x29, 0xD5], 5, &[0x48, 0x29, 0xD1]),
    moved(&[0x48, 0x83, 0xC5, 0x64], 5, &[0x48, 0x83, 0xC1, 0x64]),
    moved(&[0x48, 0xFF, 0xC5], 5, &[0x48, 0xFF, 0xC1]),
    moved(&[0xD5, 0x18, 0x39, 0xD0], 16, &[0x48, 0x39, 0xD1]),
    // cmp rdx, rbp; add rdx, rbp; cmp bpl, dl
    moved(&[0x48, 0x39, 0xEA], 5, &[0x48, 0x39, 0xCA]),
    moved(&[0x48, 0x01, 0xEA], 5, &[0x48, 0x01, 0xCA]),
    moved(&[0x40, 0x38, 0xD5], 5, &[0x38, 0xD1]),
    // add rsp, 8; sub rsp, 16; test rsp, rdx
    moved(&[0x48, 0x83, 0xC4, 0x08], 4, &[0x48, 0x83, 0xC1, 0x08]),
    moved(&[0x48, 0x83, 0xEC, 0x10], 4, &[0x48, 0x83, 0xE9, 0x10]),
    Setter {
        code: &[0x48, 0x85, 0xD4],
        on_rcx: Some((&[0x48, 0x85, 0xD1], 4)),
        is_logical: true,
    },
    // cmp rcx, [rsi + 32]; cmp cx, [rsi + 32]; cmp [rsi + 32], cl
    in_memory(&[0x48, 0x3B, 0x4E, 0x20], &[0x48, 0x39, 0xD1], false),
    in_memory(&[0x66, 0x3B, 0x4E, 0x20], &[0x66, 0x39, 0xD1], false),
    in_memory(&[0x38, 0x4E, 0x20], &[0x38, 0xCA], false),
    // cmp dword [rsi + 32], 8; cmp qword [rsi + 32], -0x7fff0000
    in_memory(&[0x83, 0x7E, 0x20, 0x08], &[0x83, 0xFA, 0x08], false),
    in_memory(
        &[0x48, 0x81, 0x7E, 0x20, 0, 0, 1, 0x80],
        &[0x48, 0x81, 0xFA, 0, 0, 1, 0x80],
        false,
    ),
    // test [rsi + 32], ecx; test byte [rsi + 32], 0x81
    in_memory(&[0x85, 0x4E, 0x20], &[0x85, 0xCA], true),
    in_memory(&[0xF6, 0x46, 0x20, 0x81], &[0xF6, 0xC2, 0x81], true),
    // add rcx, [rsi + 32]; sub ecx, [rsi + 32]; sub cl, [rsi + 32]
    in_memory(&[0x48, 0x03, 0x4E, 0x20], &[0x48, 0x01, 0xD1], false),
    in_memory(&[0x2B, 0x4E, 0x20], &[0x29, 0xD1], false),
    in_memory(&[0x2A, 0x4E, 0x20], &[0x28, 0xD1], false),
    // xor rcx, [rsi + 32]
    in_memory(&[0x48, 0x33, 0x4E, 0x20], &[0x48, 0x31, 0xD1], true),
];

/// Which flags the code behind the instruction ends with.
#[derive(PartialEq, Eq)]
enum Behind {
    Kept,
    /// Its first access is the only one, and the instruction replaces the flags
    /// behind it.
    Replaced,
    /// The way that it takes decides.
    Either,
}

/// Code behind the instruction. RBX is the address of an element.
struct Follower {
    name: &'static str,
    code: &'static [u8],
    flags: Behind,
}

const fn follower(name: &'static str, code: &'static [u8]) -> Follower {
    Follower {
        name,
        code,
        flags: Behind::Kept,
    }
}

const fn replaces(name: &'static str, code: &'static [u8], flags: Behind) -> Follower {
    Follower { name, code, flags }
}

const FOLLOWERS: [Follower; 17] = [
    follower("exit", &[]),
    follower("load", &[0x48, 0x8B, 0x03]),  // mov rax, [rbx]
    follower("store", &[0x48, 0x89, 0x3B]), // mov [rbx], rdi
    // mov rax, [rbx]; mov dil, [rbx + 9]; mov [rbx + 16], eax
    follower(
        "accesses",
        &[0x48, 0x8B, 0x03, 0x40, 0x8A, 0x7B, 0x09, 0x89, 0x43, 0x10],
    ),
    // mov rax, [rbx]; cmovb rdi, rbx; cmovo rsi, rbx; cmovp rdx, rdi
    follower(
        "conditional moves",
        &[
            0x48, 0x8B, 0x03, 0x48, 0x0F, 0x42, 0xFB, 0x48, 0x0F, 0x40, 0xF3, 0x48, 0x0F, 0x4A,
            0xD7,
        ],
    ),
    // mov ecx, [rbx]; mov [rbx + 8], ecx
    follower("load of the operand", &[0x8B, 0x0B, 0x89, 0x4B, 0x08]),
    // mov rbp, [rbx]; mov edx, 5; mov [rbx + 8], rbp
    follower(
        "moves to the operands",
        &[0x48, 0x8B, 0x2B, 0xBA, 5, 0, 0, 0, 0x48, 0x89, 0x6B, 0x08],
    ),
    // lea rcx, [rcx + 3]; mov [rbx], rax
    follower(
        "change of the operand",
        &[0x48, 0x8D, 0x49, 0x03, 0x48, 0x89, 0x03],
    ),
    // mov rax, [rbx]; mov rdi, [rbx + 8]
    follower("loads", &[0x48, 0x8B, 0x03, 0x48, 0x8B, 0x7B, 0x08]),
    // push rdi; push rcx; mov rax, [rbx]
    follower("pushes", &[0x57, 0x51, 0x48, 0x8B, 0x03]),
    // mov rax, [rbx]; pop rcx; pop rsi; ret
    follower("return", &[0x48, 0x8B, 0x03, 0x59, 0x5E, 0xC3]),
    // mov rax, [rbx]; jmp rdi
    follower("jump", &[0x48, 0x8B, 0x03, 0xFF, 0xE7]),
    // mov rax, [rbx]; jb .end; mov [rbx + 8], rax; .end: mov rsi, [rbx + 16]
    follower(
        "branch",
        &[
            0x48, 0x8B, 0x03, 0x72, 0x04, 0x48, 0x89, 0x43, 0x08, 0x48, 0x8B, 0x73, 0x10,
        ],
    ),
    // add [rbx], rdi
    replaces("sum in memory", &[0x48, 0x01, 0x3B], Behind::Replaced),
    // mov rax, [rbx]; mov rsi, rdi; imul rdi, rax
    replaces(
        "product",
        &[0x48, 0x8B, 0x03, 0x48, 0x89, 0xFE, 0x48, 0x0F, 0xAF, 0xF8],
        Behind::Replaced,
    ),
    // jb .next; mov rax, [rbx]; .next: mov rsi, rdi; add rdi, 1; mov [rbx + 8], rdi
    replaces(
        "sum behind a join",
        &[
            0x72, 0x03, 0x48, 0x8B, 0x03, 0x48, 0x89, 0xFE, 0x48, 0x83, 0xC7, 0x01, 0x48, 0x89,
            0x7B, 0x08,
        ],
        Behind::Either,
    ),
    // js .second; mov rax, [rbx]; jmp .end; .second: mov rdi, [rbx + 8];
    // .end: mov [rbx + 16], rdi
    follower(
        "join of accesses",
        &[
            0x78, 0x05, 0x48, 0x8B, 0x03, 0xEB, 0x04, 0x48, 0x8B, 0x7B, 0x08, 0x48, 0x89, 0x7B,
            0x10,
        ],
    ),
];

/// Elements with an entry in the inline table and without.
const HIT: u64 = BASE + 0x100;
const MISS: u64 = BASE + 0x2100;

/// Guest RSP, where both pages have an entry or neither has.
const STACKS: [u64; 2] = [BASE + 0x800, BASE + 0x2800];
/// What the lowest word of the stack has.
const RETURN: u64 = 0x40_2345;

pub(super) const VALUES: [(u64, u64); 10] = [
    (0, 0),
    (1, u64::MAX),
    (u64::MAX, 1),
    (0x7FFF_FFFF_FFFF_FFFF, 1),
    (0x8000_0000_0000_0000, 1),
    (0x7FFF_FFFF, 0xFFFF_FFFF),
    (0x8000_0000, 0x7FFF_8080),
    (0x1234_5678_9ABC_7F80, 0x8F0F_0F0F_7F80_807F),
    (0xFFFF_FFFF_FFFF_FF85, 8),
    (0x10, 0x0F),
];

const NO_REGIONS: [X86ChainEntry; X86_CHAIN_ENTRIES] = [X86ChainEntry::EMPTY; X86_CHAIN_ENTRIES];

/// Status flags behind the instruction on the host.
fn host_flags(exec: &ExecMem, values: (u64, u64), flags: u64) -> u64 {
    let mut state = GuestRegs {
        rflags: 2 | flags,
        ..GuestRegs::default()
    };
    (state.gpr[1], state.gpr[2]) = values;
    exec.run(0, &mut state);
    state.rflags & STATUS
}

/// Three instructions `mov rax, [rsi]`. A region with fewer accesses lends no
/// register to its probes.
const LOADS: [u8; 9] = [0x48, 0x8B, 0x06, 0x48, 0x8B, 0x06, 0x48, 0x8B, 0x06];

fn region(setter: &Setter, follower: &Follower, form: Form) -> Region {
    let mut code = LOADS.to_vec();
    code.extend(setter.code);
    code.extend(follower.code);
    code.push(HLT);
    Region::with_form(PC, &code, MODE, form)
}

/// Every access has its own lookup.
const OWN_LOOKUPS: Form = Form {
    shares: false,
    ..Form::DEFAULT
};

/// Memory with a return address at the places where the followers pop one, and
/// with the operand of the instruction.
fn memory(guest_rsp: u64, operand: u64, refused: usize) -> Memory {
    let mut memory = Memory::new();
    for place in 0..6 {
        memory.write(guest_rsp - 16 + 8 * place, RETURN, 8);
    }
    memory.write(HIT + 0x20, operand, 8);
    memory.refused = refused;
    memory
}

/// Run the region with the inline table of `memory`. Returns the state.
fn run(region: &Region, before: &GuestRegs, memory: &mut Memory) -> GuestRegs {
    let table = memory.table();
    let mut state = before.clone();
    state.jit_read_tlb = table.as_ptr() as u64;
    state.jit_write_tlb = state.jit_read_tlb;
    let entry = region.entry_at(PC).expect("the entry of the region");
    region.run_at(entry, &mut state, memory, &NO_REGIONS, false);
    state
}

#[test]
fn accesses_and_transfers_keep_the_flags_of_each_instruction() {
    for setter in &SETTERS {
        let mut code = setter.on_rcx.map_or(setter.code, |(code, _)| code).to_vec();
        code.push(0xC3);
        let exec = ExecMem::new(&code).expect("map the code");
        let register = setter.on_rcx.map_or(1, |(_, register)| register);
        let compared = if setter.is_logical {
            STATUS & !AF
        } else {
            STATUS
        };
        for follower in &FOLLOWERS {
            // The last region has no registers for its probes, so it saves all
            // flags with LAHF. Its registers and memory are the expected ones.
            let reference = Form {
                lends: false,
                ..OWN_LOOKUPS
            };
            let forms = [Form::DEFAULT, OWN_LOOKUPS, reference];
            let regions = forms.map(|form| region(setter, follower, form));
            for (case, values) in VALUES.into_iter().enumerate() {
                let guest_rsp = STACKS[case % STACKS.len()];
                let values = match register {
                    4 => (guest_rsp, values.1),
                    _ => values,
                };
                for (address, refused) in [(HIT, 0), (MISS, 0), (MISS, 1), (MISS, 2), (HIT, 1)] {
                    let flags = if case % 3 == 0 { CF } else { STATUS & !CF };
                    let expected = host_flags(&exec, values, flags);
                    let mut before = state_with(guest_rsp, flags);
                    before.gpr[register] = values.0;
                    before.gpr[2] = values.1;
                    before.gpr[3] = address;
                    before.gpr[6] = HIT;
                    before.gpr[7] = RETURN;
                    before.apx_enabled = 1;
                    before.retired_count = 100;

                    let results = regions.each_ref().map(|region| {
                        let mut memory = memory(guest_rsp, values.1, refused);
                        (run(region, &before, &mut memory), memory)
                    });
                    let [known @ .., (saved, expected_memory)] = &results;
                    let name = follower.name;
                    let is_refused = refused != 0 && expected_memory.accesses >= refused;
                    let keeps_flags = match follower.flags {
                        Behind::Kept => true,
                        Behind::Replaced => is_refused,
                        Behind::Either => false,
                    };
                    for ((known, memory), form) in known.iter().zip(forms) {
                        let context = format!(
                            "{:02X?} {name} {values:x?} {address:#x} {refused} {form:?}",
                            setter.code
                        );
                        if keeps_flags {
                            let status = known.rflags & compared;
                            assert_eq!(status, expected & compared, "{context}");
                        }
                        let difference = (known.rflags ^ saved.rflags) & (compared | !STATUS);
                        assert_eq!(difference, 0, "{context}");
                        assert_eq!(known.gpr, saved.gpr, "{context}");
                        assert_eq!(known.exit_pc, saved.exit_pc, "{context}");
                        assert_eq!(known.retired_count, saved.retired_count, "{context}");
                        assert_eq!(memory.bytes, expected_memory.bytes, "{context}");
                        assert_eq!(memory.accesses, expected_memory.accesses, "{context}");
                    }
                }
            }
        }
    }
}

/// Native code of a region with a load, `code` and a store of RDI, up to this
/// store. The code for the misses is behind it.
fn hot_code(code: &[u8]) -> Vec<u8> {
    let mut guest = LOADS.to_vec();
    guest.extend(code);
    guest.extend([0x48, 0x89, 0x3B, HLT]); // mov [rbx], rdi
    let mut native = Region::with_form(PC, &guest, MODE, OWN_LOOKUPS).code;
    let store = [0x49, 0x89, 0x38]; // mov [r8], rdi
    let end = native.windows(3).position(|bytes| bytes == store);
    native.truncate(end.expect("the store of the region"));
    native
}

/// IMUL RCX, RDX leaves flags that no recipe describes.
const UNKNOWN: [u8; 4] = [0x48, 0x0F, 0xAF, 0xCA];
/// ADD AL, 127 and SAHF, which return the flags to the host.
const RESTORE: [u8; 3] = [0x04, 0x7F, 0x9E];
const COMPARE: [u8; 3] = [0x48, 0x39, 0xD1]; // cmp rcx, rdx

#[test]
fn a_known_instruction_takes_the_place_of_a_save() {
    // add rcx, rcx has lost its operand, and neg rcx has no recipe.
    const WITHOUT_RECIPE: [&[u8]; 3] = [&UNKNOWN, &[0x48, 0x01, 0xC9], &[0x48, 0xF7, 0xD9]];
    // Shifts lose their operand. INC and DEC need CF.
    const WITH_LOST_VALUE: [&[u8]; 9] = [
        &[0x48, 0xC1, 0xE1, 0x03],
        &[0xD1, 0xE9],
        &[0x66, 0xC1, 0xF9, 0x02],
        &[0xD0, 0xE1],
        &[0x48, 0xFF, 0xC1],
        &[0xFF, 0xC9],
        &[0xFE, 0xC1],
        &[0x66, 0xFF, 0xC9],
        &[0x48, 0xFF, 0xC5],
    ];
    // The entry for other regions saves them once.
    let saves = |code: &[u8]| count(&hot_code(code), &SAVE) - 1;
    for setter in SETTERS
        .iter()
        .map(|setter| setter.code)
        .chain([&UNKNOWN[..]])
    {
        // mov rax, [rbx]; test rdi, rdi: only a miss needs the flags.
        let code = [setter, &[0x48, 0x8B, 0x03, 0x48, 0x85, 0xFF]].concat();
        let expected = WITHOUT_RECIPE.contains(&setter);
        assert_eq!(saves(&code), usize::from(expected), "{setter:02X?}");
        // The exit needs them behind the store.
        let expected = expected || WITH_LOST_VALUE.contains(&setter);
        assert_eq!(saves(setter), usize::from(expected), "{setter:02X?}");
    }
}

#[test]
fn an_instruction_is_repeated_where_the_host_needs_its_flags() {
    let restores = |setter: &[u8]| {
        // mov rax, [rbx]; cmovb edi, ebx
        let code = [setter, &[0x48, 0x8B, 0x03, 0x0F, 0x42, 0xFB]].concat();
        count(&hot_code(&code), &RESTORE)
    };
    assert_eq!(restores(&COMPARE), 0);
    // Behind the load and at the store.
    assert_eq!(restores(&UNKNOWN), 2);
    // INC keeps CF. It needs that of the entry, and the host has lost its own
    // behind the probe.
    assert_eq!(restores(&[0x48, 0xFF, 0xC1]), 1 + 2);
}

#[test]
fn flags_that_no_code_needs_do_not_return() {
    // jb .next; mov rax, [rbx]; .next: mov rsi, rdi
    let joined = [0x72, 0x03, 0x48, 0x8B, 0x03, 0x48, 0x89, 0xFE];
    let restores = |last: &[u8]| {
        let code = [&UNKNOWN[..], &joined, last].concat();
        count(&hot_code(&code), &RESTORE)
    };
    // The store returns those of an instruction that it cannot repeat.
    assert_eq!(restores(&[]), 1 + 1);
    assert_eq!(restores(&[0x48, 0x83, 0xC1, 0x01]), 0); // add rcx, 1
    assert_eq!(restores(&[0x48, 0x0F, 0xAF, 0xCA]), 1); // imul rcx, rdx
    assert_eq!(restores(&[0x48, 0xC1, 0xE1, 0x02]), 1); // shl rcx, 2
    // A shift by 0 changes no flag, and INC keeps one.
    assert_eq!(restores(&[0x48, 0xC1, 0xE1, 0x40]), 1 + 1); // shl rcx, 64
    assert_eq!(restores(&[0x48, 0xFF, 0xC1]), 1 + 1); // inc rcx
}
