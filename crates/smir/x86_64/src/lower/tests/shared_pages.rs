//! Straight paths whose accesses share lookups of the inline TLB, against regions in
//! which each access has its own.

use super::chain_link::{Form, HLT, Region, state_with};
use super::compact::native::{BASE, Memory, STATUS};
use crate::admission::GuestRegs;
use rax_smir::abi::x86_64::{X86_CHAIN_ENTRIES, X86ChainEntry};
use rax_smir::ir::X86LiftMode;

const PC: u64 = 0x40_1000;
const MODE: X86LiftMode = X86LiftMode::Mode64;
const CF: u64 = 1;
/// Address that the paths return and jump to.
const RETURN: u64 = 0x40_2345;
const NO_REGIONS: [X86ChainEntry; X86_CHAIN_ENTRIES] = [X86ChainEntry::EMPTY; X86_CHAIN_ENTRIES];

/// A path from [`PC`]. Its accesses are around RBX and RSP.
struct Path {
    name: &'static str,
    code: &'static [u8],
    /// Lookups that others share.
    leaders: usize,
    /// Addresses that the hot code forms with one of these. Adjacent instructions
    /// can have one address together.
    followers: usize,
}

/// Paths that count in the state.
const RECURSIVE: &str = "function that calls itself";
const LOCKED: &str = "helper between the accesses";
/// The blocks of its last instructions have an operation in front of the access.
const GUARDED: &str = "checks of the extensions";

const PATHS: [Path; 9] = [
    Path {
        // mov rax, [rbx]; cmp rax, rdi; je .end; mov [rbx + 8], rdi;
        // add rcx, [rbx + 24]; jb .end; mov [rbx - 16], cx; mov dl, [rbx + 33]
        // The first store asks for a right that the load in front of the branch
        // does not need.
        name: "fields and exits",
        code: &[
            0x48, 0x8B, 0x03, 0x48, 0x39, 0xF8, 0x74, 0x12, 0x48, 0x89, 0x7B, 0x08, 0x48, 0x03,
            0x4B, 0x18, 0x72, 0x08, 0x66, 0x89, 0x4B, 0xF0, 0x8A, 0x53, 0x21, HLT, HLT,
        ],
        leaders: 1,
        followers: 3,
    },
    Path {
        // push rdi; sub rsp, 32; mov [rsp + 8], rax; mov rcx, [rsp + 32];
        // call .+0xEC
        name: "frame and call",
        code: &[
            0x57, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x89, 0x44, 0x24, 0x08, 0x48, 0x8B, 0x4C, 0x24,
            0x20, 0xE8, 0xEC, 0, 0, 0, HLT,
        ],
        leaders: 1,
        followers: 2,
    },
    Path {
        // mov rax, [rsp]; mov [rsp - 16], rdi; pop rcx; lea rsp, [rsp + 8]; ret
        name: "frame and return",
        code: &[
            0x48, 0x8B, 0x04, 0x24, 0x48, 0x89, 0x7C, 0x24, 0xF0, 0x59, 0x48, 0x8D, 0x64, 0x24,
            0x08, 0xC3, HLT,
        ],
        leaders: 1,
        followers: 1,
    },
    Path {
        // mov rax, [rbx]; mov [rbx + 8], rax; add [rbx + 24], rcx; jmp [rbx + 16]
        name: "fields and jump",
        code: &[
            0x48, 0x8B, 0x03, 0x48, 0x89, 0x43, 0x08, 0x48, 0x01, 0x4B, 0x18, 0xFF, 0x63, 0x10, HLT,
        ],
        leaders: 1,
        followers: 2,
    },
    Path {
        // mov [rbx], rsi; mov [rbx + 16], r9; jne .next; hlt;
        // .next: mov r9b, [rsp + 8]; mov [r16 + 8], rdi; jmp [r16 + 8]
        name: GUARDED,
        code: &[
            0x48, 0x89, 0x33, 0x4C, 0x89, 0x4B, 0x10, 0x75, 0x01, HLT, 0x44, 0x8A, 0x4C, 0x24,
            0x08, 0xD5, 0x18, 0x89, 0x78, 0x08, 0xD5, 0x10, 0xFF, 0x60, 0x08, HLT,
        ],
        leaders: 0,
        followers: 0,
    },
    Path {
        // mov rax, [0x5FF0]; mov [0x5008], rax; add rcx, [0x6010];
        // mov rdx, [0x6FF8]
        name: "constants",
        code: &[
            0x48, 0x8B, 0x04, 0x25, 0xF0, 0x5F, 0, 0, 0x48, 0x89, 0x04, 0x25, 0x08, 0x50, 0, 0,
            0x48, 0x03, 0x0C, 0x25, 0x10, 0x60, 0, 0, 0x48, 0x8B, 0x14, 0x25, 0xF8, 0x6F, 0, 0,
            HLT,
        ],
        leaders: 2,
        followers: 2,
    },
    Path {
        // mov rax, [rbx + rcx * 8]; add rcx, 2; mov [rbx + rcx * 8], rdi;
        // mov rdx, [rbx + rcx * 8 - 8]
        name: "elements",
        code: &[
            0x48, 0x8B, 0x04, 0xCB, 0x48, 0x83, 0xC1, 0x02, 0x48, 0x89, 0x3C, 0xCB, 0x48, 0x8B,
            0x54, 0xCB, 0xF8, HLT,
        ],
        leaders: 1,
        followers: 2,
    },
    Path {
        // .start: push rbx; dec rcx; je .leaf; call .start; .leaf: mov rax, [rsp];
        // pop rbx; ret
        name: RECURSIVE,
        code: &[
            0x53, 0x48, 0xFF, 0xC9, 0x74, 0x05, 0xE8, 0xF5, 0xFF, 0xFF, 0xFF, 0x48, 0x8B, 0x04,
            0x24, 0x5B, 0xC3, HLT,
        ],
        leaders: 2,
        followers: 3,
    },
    Path {
        // mov rax, [rbx]; lock xadd [rbx + 8], rdi; mov rcx, [rbx + 16]
        // The helper of the locked instruction can change the table.
        name: LOCKED,
        code: &[
            0x48, 0x8B, 0x03, 0xF0, 0x48, 0x0F, 0xC1, 0x7B, 0x08, 0x48, 0x8B, 0x4B, 0x10, HLT,
        ],
        leaders: 0,
        followers: 0,
    },
];

/// Every access has its own lookup.
const OWN_LOOKUPS: Form = Form {
    shares: false,
    ..Form::DEFAULT
};

/// The same in a region that keeps all registers for the guest.
const REFERENCE: Form = Form {
    lends: false,
    ..OWN_LOOKUPS
};

fn region(path: &Path, form: Form) -> Region {
    Region::with_form(PC, path.code, MODE, form)
}

/// Number of places in `code` where `pattern` holds for the next `N` bytes.
fn places<const N: usize>(code: &[u8], pattern: impl Fn(&[u8; N]) -> bool) -> usize {
    code.windows(N)
        .filter(|bytes| pattern((*bytes).try_into().expect("N bytes")))
        .count()
}

/// Leaders of the native code and the addresses that use their translations. The
/// lent registers are R8 to R11, and a slot of the frame has a displacement of one
/// byte.
fn roles(code: &[u8]) -> (usize, usize) {
    // mov r10, [r9 + 8]; mov [rbp - x], r10; add r8, r10
    let leads = |bytes: &[u8; 11]| {
        bytes[..7] == [0x4D, 0x8B, 0x51, 0x08, 0x4C, 0x89, 0x55] && bytes[8..] == [0x4D, 0x01, 0xD0]
    };
    // mov r8, [rbp - x]; lea r8, [r8 + ...] or with a REX prefix for an index
    let follows = |bytes: &[u8; 6]| {
        bytes[..3] == [0x4C, 0x8B, 0x45] && bytes[4] & 0xF8 == 0x48 && bytes[5] == 0x8D
    };
    // mov r9, [rbp - x], for an address with a base in the state
    let follows_far =
        |bytes: &[u8; 7]| bytes[..3] == [0x4C, 0x8B, 0x4D] && bytes[4..] == [0x4F, 0x8D, 0x04];
    let followers = places(code, follows) + places(code, follows_far);
    (places(code, leads), followers)
}

#[test]
fn accesses_of_a_path_share_a_lookup() {
    let name = |path: &Path| path.name;
    for path in &PATHS {
        let found = roles(&region(path, Form::DEFAULT).code);
        assert_eq!(found, (path.leaders, path.followers), "{}", name(path));
        let own = roles(&region(path, OWN_LOOKUPS).code);
        assert_eq!(own, (0, 0), "{}", name(path));
    }
}

/// Addresses of both pages of the table and of the page without an entry, near the
/// ends of the pages.
fn addresses() -> impl Iterator<Item = u64> {
    let ends = [BASE + 0x1000, BASE + 0x2000];
    let near = ends
        .into_iter()
        .flat_map(|end| (-0x48..=0x28).map(move |distance| end.wrapping_add_signed(distance)));
    near.chain([BASE + 0x100, BASE + 0x1800, BASE + 0x2800])
}

fn run(region: &Region, before: &GuestRegs, memory: &mut Memory) -> GuestRegs {
    let table = memory.table();
    let mut state = before.clone();
    state.jit_read_tlb = table.as_ptr() as u64;
    state.jit_write_tlb = state.jit_read_tlb;
    let entry = region.entry_at(PC).expect("the entry of the region");
    region.run_at(entry, &mut state, memory, &NO_REGIONS, false);
    state
}

/// Every access has its effect, and an access that a helper refuses ends the
/// region in front of its instruction. The hot code can perform an access that
/// crosses into the second page without a helper.
#[test]
fn shared_lookups_have_the_effects_of_separate_ones() {
    let mut in_hot_code = 0;
    for path in &PATHS {
        let forms = [
            OWN_LOOKUPS,
            Form::DEFAULT,
            Form {
                counts_in_frame: ![RECURSIVE, LOCKED, GUARDED].contains(&path.name),
                ..Form::DEFAULT
            },
            REFERENCE,
        ];
        let regions = forms.map(|form| region(path, form));
        for (case, address) in addresses().enumerate() {
            for is_moved in [false, true] {
                let memory = |refused| {
                    let mut memory = Memory::new();
                    memory.is_moved = is_moved;
                    for place in 0..6 {
                        memory.write(address - 16 + 8 * place, RETURN, 8);
                    }
                    memory.refused = refused;
                    memory
                };
                let mut before = state_with(address, [0, STATUS, CF][case % 3]);
                (before.gpr[1], before.gpr[3], before.gpr[16]) = (3, address, address);
                before.gpr[7] = [RETURN, 7][case % 2];
                before.apx_enabled = 1;
                before.retired_count = 100;
                let mut refused = 0;
                loop {
                    let results = regions.each_ref().map(|region| {
                        let mut memory = memory(refused);
                        (run(region, &before, &mut memory), memory)
                    });
                    let [found @ .., (saved, expected)] = &results;
                    for ((state, memory), form) in found.iter().zip(forms) {
                        let context = format!(
                            "{} {address:#x} moved={is_moved} refused={refused} {form:?}",
                            path.name
                        );
                        assert_eq!(state.gpr, saved.gpr, "{context}");
                        assert_eq!(state.rflags, saved.rflags, "{context}");
                        assert_eq!(state.exit_pc, saved.exit_pc, "{context}");
                        assert_eq!(state.retired_count, saved.retired_count, "{context}");
                        assert_eq!(memory.bytes, expected.bytes, "{context}");
                        assert!(memory.accesses <= expected.accesses, "{context}");
                        // Only an access that crosses has another way.
                        if address % 8 == 0 && path.name != "fields and exits" {
                            assert_eq!(memory.accesses, expected.accesses, "{context}");
                        }
                        in_hot_code += expected.accesses - memory.accesses;
                    }
                    // The numbers of the calls differ if some have no call.
                    let is_equal = found.iter().all(|(_, m)| m.accesses == expected.accesses);
                    refused += 1;
                    if !is_equal || refused > expected.accesses {
                        break;
                    }
                }
            }
        }
    }
    assert!(
        in_hot_code > 100,
        "{in_hot_code} crossings without a helper"
    );
}

/// The lookup of a leader fails for two pages, whose translations are then the
/// same or different. The second copy of a path has the lookups of a region
/// without shared ones.
#[test]
fn a_leader_accepts_two_pages_with_one_distance() {
    // mov rax, [rbx]; cmp rax, rdi; mov rcx, [rbx + 5]; cmp rcx, rdi;
    // mov rdx, [rbx + 16]
    let path = Path {
        name: "loads",
        code: &[
            0x48, 0x8B, 0x03, 0x48, 0x39, 0xF8, 0x48, 0x8B, 0x4B, 0x05, 0x48, 0x39, 0xF9, 0x48,
            0x8B, 0x53, 0x10, HLT,
        ],
        leaders: 1,
        followers: 2,
    };
    let region = region(&path, Form::DEFAULT);
    let calls = |address: u64, is_moved: bool| {
        let mut memory = Memory::new();
        memory.is_moved = is_moved;
        let mut before = state_with(address, 0);
        before.gpr[3] = address;
        let expected = [0, 5, 16].map(|offset| memory.read(address + offset, 8));
        let after = run(&region, &before, &mut memory);
        assert_eq!([0, 1, 2].map(|register| after.gpr[register]), expected);
        memory.accesses
    };
    let end = BASE + 0x1000;
    for is_moved in [false, true] {
        assert_eq!(calls(end - 24, is_moved), 0);
        assert_eq!(calls(end, is_moved), 0);
        // Loads that cross.
        for (below, crossings) in [(23, 1), (12, 1), (8, 1), (7, 2), (16, 0), (13, 0)] {
            let expected = if is_moved { crossings } else { 0 };
            assert_eq!(calls(end - below, is_moved), expected, "{below} {is_moved}");
        }
        // The other page has no entry.
        assert_eq!(calls(BASE + 0x2000 - 16, is_moved), 1);
        assert_eq!(calls(BASE + 0x2000, is_moved), 3);
    }
}
