//! The guest MXCSR stays in the host between two regions that use it.

use super::chain_link::{HLT, Region, state_with};
use super::compact::native::{BASE, Memory, host_mxcsr};
use crate::admission::{ExecMem, GuestRegs, X86_VECTOR_STATE_INACTIVE};
use rax_smir::abi::x86_64::{X86_CHAIN_ENTRIES, X86ChainEntry, x86_chain_slot};
use rax_smir::ir::X86LiftMode;

const PC: u64 = 0x40_1000;
/// Distance of the regions, and bytes of the guest code of each.
const DISTANCE: u64 = 0x40;
const TARGET: u64 = PC + DISTANCE;

/// Round to plus infinity, all exceptions masked, and DE set by something else.
const GUEST_MXCSR: u32 = 0x5F82;
/// Bits of MXCSR that no operation changes.
const CONTROLS: u32 = 0xFFC0;
const INVALID: u32 = 1;
const PRECISION: u32 = 1 << 5;

const ONE: u64 = 0x3FF0_0000_0000_0000;
/// 2^-60
const TINY: u64 = 0x3C30_0000_0000_0000;
const INFINITY: u64 = 0x7FF0_0000_0000_0000;
const DEFAULT_NAN: u64 = 0xFFF8_0000_0000_0000;

/// One instruction of a region. The first two need MXCSR.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Body {
    /// `vaddpd ymm1, ymm2, ymm3`, whose sum depends on the rounding mode.
    Inexact,
    /// `vaddpd ymm4, ymm5, ymm6` with infinities of both signs.
    Invalid,
    /// `vpaddd ymm7, ymm8, ymm9`
    Integers,
    /// Four times `nop`, without a vector register.
    Scalar,
}

use Body::{Inexact, Integers, Invalid, Scalar};

const BODIES: [Body; 4] = [Inexact, Invalid, Integers, Scalar];

impl Body {
    fn code(self) -> &'static [u8] {
        match self {
            Inexact => &[0xC5, 0xED, 0x58, 0xCB],
            Invalid => &[0xC5, 0xD5, 0x58, 0xE6],
            Integers => &[0xC4, 0xC1, 0x3D, 0xFE, 0xF9],
            Scalar => &[0x90, 0x90, 0x90, 0x90],
        }
    }

    /// Number of the instructions.
    fn count(self) -> u64 {
        if self == Scalar { 4 } else { 1 }
    }

    fn apply(self, state: &mut GuestRegs) {
        match self {
            Inexact => {
                state.zmm[1] = [ONE + 1, ONE + 1, ONE + 1, ONE + 1, 0, 0, 0, 0];
                state.mxcsr |= PRECISION;
            }
            Invalid => {
                let nan = DEFAULT_NAN;
                state.zmm[4] = [nan, nan, nan, nan, 0, 0, 0, 0];
                state.mxcsr |= INVALID;
            }
            Integers => {
                let sum = 9 + 10;
                state.zmm[7] = [sum, sum, sum, sum, 0, 0, 0, 0];
            }
            Scalar => {}
        }
    }
}

fn has_avx2() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
}

/// Region of `body` and `transfer` at `guest_pc`.
fn region(guest_pc: u64, body: Body, transfer: &[u8]) -> (Region, u64) {
    let mut code = body.code().to_vec();
    let transfer_pc = guest_pc + code.len() as u64;
    code.extend_from_slice(transfer);
    code.resize(DISTANCE as usize + 1, HLT);
    let region = Region::new(guest_pc, &code, X86LiftMode::Mode64);
    let uses_mxcsr = matches!(body, Inexact | Invalid);
    assert_eq!(region.has_mxcsr_entry(), uses_mxcsr, "{body:?}");
    (region, transfer_pc)
}

/// Transfer of five bytes with a `rel32` behind the code of `body`.
fn relative(opcode: u8, body: Body, distance: u64) -> [u8; 5] {
    let length = body.code().len() + 5;
    let [a, b, c, d] = (distance as i32 - length as i32).to_le_bytes();
    [opcode, a, b, c, d]
}

fn start() -> GuestRegs {
    let mut state = state_with(BASE + 0x100, 0);
    state.mxcsr = GUEST_MXCSR;
    state.gpr[1] = TARGET;
    state.zmm[2].fill(ONE);
    state.zmm[3].fill(TINY);
    state.zmm[5].fill(INFINITY);
    state.zmm[6].fill(INFINITY | 1 << 63);
    state
}

/// A table with each entry in the slot of its guest PC.
fn table(entries: &[X86ChainEntry]) -> Vec<X86ChainEntry> {
    let mut table = vec![X86ChainEntry::EMPTY; X86_CHAIN_ENTRIES];
    for entry in entries {
        table[x86_chain_slot(entry.guest_pc)] = *entry;
    }
    table
}

fn run(
    region: &Region,
    state: &mut GuestRegs,
    memory: &mut Memory,
    table: &[X86ChainEntry],
    stopped: bool,
) {
    let before = host_mxcsr() & CONTROLS;
    let entry = region.entry_at(PC).expect("the start of the region");
    region.run_at(entry, state, memory, table, stopped);
    assert_eq!(host_mxcsr() & CONTROLS, before, "the caller has its MXCSR");
}

/// Every sequence of four regions, with an end behind each number of
/// instructions.
#[test]
fn regions_in_a_row_see_one_mxcsr() {
    if !has_avx2() {
        return;
    }
    const COUNT: usize = 4;
    let regions = std::array::from_fn::<_, COUNT, _>(|place| {
        let guest_pc = PC + place as u64 * DISTANCE;
        BODIES.map(|body| region(guest_pc, body, &relative(0xE9, body, DISTANCE)).0)
    });
    for case in 0..BODIES.len().pow(COUNT as u32) {
        let choice: [usize; COUNT] =
            std::array::from_fn(|place| case / BODIES.len().pow(place as u32) % BODIES.len());
        let bodies = choice.map(|index| BODIES[index]);
        let entries: Vec<_> = (0..COUNT)
            .map(|place| regions[place][choice[place]].chain_entry())
            .collect();
        let table = table(&entries);
        for limit in 0..COUNT as u64 * 5 {
            let mut state = start();
            state.retired_count = 0;
            state.chain_limit = limit;
            let mut expected = state.clone();
            let mut done = 0;
            for (place, body) in bodies.into_iter().enumerate() {
                body.apply(&mut expected);
                expected.retired_count += body.count() + 1;
                done = place + 1;
                if expected.retired_count >= limit {
                    break;
                }
            }
            let mut memory = Memory::new();
            let first = &regions[0][choice[0]];
            run(first, &mut state, &mut memory, &table, false);
            let what = format!("{bodies:?} limit={limit}");
            assert_eq!(state.exit_pc, PC + done as u64 * DISTANCE, "{what}");
            assert_eq!(state.retired_count, expected.retired_count, "{what}");
            assert_eq!(state.mxcsr, expected.mxcsr, "{what}");
            assert_eq!(state.zmm, expected.zmm, "{what}");
            assert_eq!(state.gpr, expected.gpr, "{what}");
            assert_eq!(state.rflags, expected.rflags, "{what}");
        }
    }
}

/// `stmxcsr [rsp - 8]; mov eax, [rsp - 8]; ret`, a region that expects the state of
/// the trampoline.
const READ_MXCSR: [u8; 10] = [0x0F, 0xAE, 0x5C, 0x24, 0xF8, 0x8B, 0x44, 0x24, 0xF8, 0xC3];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Next {
    /// No region.
    Nothing,
    /// A request, or the limit, ends the chain in front of the region.
    Stopped,
    Limited,
    Unlinked,
    Linked(Body),
}

/// The runtime functions of a transfer and code without the convention see the
/// MXCSR of the host.
#[test]
fn others_see_the_mxcsr_of_the_host() {
    if !has_avx2() {
        return;
    }
    let unlinked = ExecMem::new(&READ_MXCSR).expect("map the code");
    let unlinked = unlinked.chain_entry(TARGET, 0, None, X86_VECTOR_STATE_INACTIVE);
    let unlinked = unlinked.expect("no vector registers");
    let transfers = |body| -> [(Vec<u8>, usize, u64); 4] {
        let pushed = 8u64.wrapping_neg();
        [
            (relative(0xE9, body, DISTANCE).to_vec(), 0, 0), // jmp
            (vec![0xFF, 0xE1], 0, 0),                        // jmp rcx
            (relative(0xE8, body, DISTANCE).to_vec(), 1, pushed), // call
            (vec![0xC3], 1, 8),                              // ret
        ]
    };
    let host = host_mxcsr() & CONTROLS;
    for body in BODIES {
        for (transfer, accesses, moved) in transfers(body) {
            let (region, transfer_pc) = region(PC, body, &transfer);
            for next in [
                Next::Nothing,
                Next::Stopped,
                Next::Limited,
                Next::Unlinked,
                Next::Linked(Inexact),
                Next::Linked(Invalid),
                Next::Linked(Integers),
                Next::Linked(Scalar),
            ] {
                let target = match next {
                    Next::Linked(body) => Some(self::region(TARGET, body, &[]).0),
                    Next::Stopped | Next::Limited => Some(self::region(TARGET, Inexact, &[]).0),
                    Next::Nothing | Next::Unlinked => None,
                };
                let entries: Vec<_> = match (&target, next) {
                    (Some(target), _) => vec![target.chain_entry()],
                    (None, Next::Unlinked) => vec![unlinked],
                    _ => Vec::new(),
                };
                let table = table(&entries);
                for refused in 0..=accesses {
                    let what = format!("{body:?} {transfer:02X?} {next:?} {refused}");
                    let mut memory = Memory::new();
                    memory.write(BASE + 0x100, TARGET, 8);
                    memory.refused = refused;
                    let mut state = start();
                    state.retired_count = 100;
                    let completed = 100 + body.count();
                    state.chain_limit = if next == Next::Limited {
                        completed + 1
                    } else {
                        1000
                    };
                    let mut expected = state.clone();
                    run(
                        &region,
                        &mut state,
                        &mut memory,
                        &table,
                        next == Next::Stopped,
                    );

                    assert_eq!(memory.accesses, accesses, "{what}");
                    if accesses != 0 {
                        assert_eq!(memory.mxcsr & CONTROLS, host, "{what}");
                    }
                    body.apply(&mut expected);
                    expected.retired_count = completed;
                    expected.exit_pc = transfer_pc;
                    if refused == 0 {
                        expected.retired_count += 1;
                        expected.exit_pc = TARGET;
                        expected.gpr[4] = expected.gpr[4].wrapping_add(moved);
                        if let Next::Linked(body) = next {
                            body.apply(&mut expected);
                            expected.retired_count += body.count();
                            expected.exit_pc += body.code().len() as u64;
                        }
                    }
                    if refused == 0 && next == Next::Unlinked {
                        // This code sets neither the PC nor anything else.
                        assert_eq!(state.gpr[0] as u32 & CONTROLS, host, "{what}");
                        expected.gpr[0] = state.gpr[0];
                        expected.exit_pc = state.exit_pc;
                    }
                    assert_eq!(state.exit_pc, expected.exit_pc, "{what}");
                    assert_eq!(state.retired_count, expected.retired_count, "{what}");
                    assert_eq!(state.mxcsr, expected.mxcsr, "{what}");
                    assert_eq!(state.zmm, expected.zmm, "{what}");
                    assert_eq!(state.gpr, expected.gpr, "{what}");
                }
            }
        }
    }
}
