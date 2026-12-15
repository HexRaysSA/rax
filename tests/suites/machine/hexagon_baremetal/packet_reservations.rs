//! V68 PRM §5.12, Table 5-15. An LL/SC must be an atomic update
//! of the reserved word or doubleword even when competing data are equal.
use super::packet_memory::{context, function, machine, regs};
use rax::config::{Endianness, HexagonIsa};
use rax::isa::hexagon::HexagonVcpu;
use rax::smir::ir::memory::SmirMemory;
use rax::smir::ir::types::{ArchReg, HexagonReg};
use rax::smir::optimize::OptLevel;
use rax::smir::{BlockResult, ExitReason, FlatMemory, SmirContext, SmirInterpreter};
use rax::vm::vcpu::{CpuState, HexagonRegisters, VCpu};
use std::sync::Arc;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

const LL_W: u32 = 0x9201_c004; // R4=memw_locked(R1)
const LL_D: u32 = 0x9201_d004; // R5:4=memd_locked(R1)
const SC_W: u32 = 0xa0a1_c200; // memw_locked(R1,P0)=R2
const SC_D: u32 = 0xa0e1_c200; // memd_locked(R1,P0)=R3:2
const WORD: u32 = 0xa181_c200;
const RELEASE: u32 = 0xa0a1_c208;
const DATA: u64 = 0x2000;
const A: u64 = 0x8877_6655_4433_2211;
const B: u64 = 0x1122_3344_5566_7788;
const INITIAL: u64 = 0xa5a5_a5a5_a5a5_a5a5;

fn seed(value: u64) -> HexagonRegisters {
    let mut regs = HexagonRegisters::default();
    regs.set_pc(0x1000);
    regs.r[1] = DATA as u32;
    regs.r[2] = value as u32;
    regs.r[3] = (value >> 32) as u32;
    regs.p[0] = 0x80;
    regs
}

fn prepare(
    ll: u32,
    sc: u32,
    other: u64,
    endian: Endianness,
) -> (HexagonVcpu, HexagonVcpu, Arc<GuestMemoryMmap>) {
    let (mut a, memory, _) = machine(ll, DATA as u32, 0x1000, endian);
    let sc = match endian {
        Endianness::Little => sc.to_le_bytes(),
        Endianness::Big => sc.to_be_bytes(),
    };
    memory.write_slice(&sc, GuestAddress(0x1004)).unwrap();
    let mut b = HexagonVcpu::new(1, memory.clone(), HexagonIsa::V68, endian);
    a.set_state(&CpuState::hexagon(seed(A))).unwrap();
    b.set_state(&CpuState::hexagon(seed(other))).unwrap();
    (a, b, memory)
}

fn step(cpu: &mut HexagonVcpu) {
    assert!(cpu.step_insn().unwrap().is_none());
}

fn data(memory: &GuestMemoryMmap, ll: u32, endian: Endianness) -> u64 {
    let mut bytes = [0; 8];
    memory.read_slice(&mut bytes, GuestAddress(DATA)).unwrap();
    match (ll == LL_W, endian) {
        (true, Endianness::Little) => u32::from_le_bytes(bytes[..4].try_into().unwrap()) as u64,
        (true, Endianness::Big) => u32::from_be_bytes(bytes[..4].try_into().unwrap()) as u64,
        (false, Endianness::Little) => u64::from_le_bytes(bytes),
        (false, Endianness::Big) => u64::from_be_bytes(bytes),
    }
}

fn masked(ll: u32, value: u64) -> u64 {
    if ll == LL_W {
        value & 0xffff_ffff
    } else {
        value
    }
}

#[test]
fn competing_store_conditionals_cannot_both_win_even_when_data_match() {
    for endian in [Endianness::Little, Endianness::Big] {
        for (ll, sc) in [(LL_W, SC_W), (LL_D, SC_D)] {
            for other in [B, INITIAL] {
                let (mut a, mut b, memory) = prepare(ll, sc, other, endian);
                step(&mut a);
                step(&mut b);
                step(&mut b);
                step(&mut a);
                assert_eq!(
                    (regs(&b).p[0], regs(&a).p[0]),
                    (0xff, 0),
                    "{ll:#x} {endian:?} {other:#x}"
                );
                assert_eq!(data(&memory, ll, endian), masked(ll, other));
                assert_eq!((a.instruction_count(), b.instruction_count()), (2, 2));
            }
        }
    }
}

#[test]
fn only_an_exact_width_match_can_consume_a_live_reservation() {
    for (ll, sc) in [(LL_W, SC_D), (LL_D, SC_W)] {
        let (mut a, _, memory) = prepare(ll, sc, B, Endianness::Little);
        step(&mut a);
        step(&mut a);
        assert_eq!(regs(&a).p[0], 0);
        assert_eq!(data(&memory, LL_D, Endianness::Little), INITIAL);
        let matching = if ll == LL_W { SC_W } else { SC_D };
        memory
            .write_slice(&matching.to_le_bytes(), GuestAddress(0x1008))
            .unwrap();
        step(&mut a);
        assert_eq!(regs(&a).p[0], 0);
    }
}

fn lifted_step(ctx: &mut SmirContext, memory: &mut FlatMemory, word: u32, level: OptLevel) {
    let f = function(&[word], level);
    let exit = SmirInterpreter::new().execute_block(ctx, memory, f.entry_block().unwrap());
    assert!(
        matches!(exit, BlockResult::Exit(ExitReason::Halt)),
        "{word:#x} {exit:?}"
    );
}

fn p0(ctx: &SmirContext) -> u64 {
    ctx.read_arch_reg(ArchReg::Hexagon(HexagonReg::P(0)))
}

#[test]
fn lifted_reservations_follow_committed_shared_memory_at_all_levels() {
    for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
        for (ll, sc) in [(LL_W, SC_W), (LL_D, SC_D)] {
            for other in [B, INITIAL] {
                let mut memory = FlatMemory::new(0x4000);
                memory.write(DATA, &INITIAL.to_le_bytes()).unwrap();
                let mut a = context(&seed(A));
                let mut b = context(&seed(other));
                lifted_step(&mut a, &mut memory, ll, level);
                lifted_step(&mut b, &mut memory, ll, level);
                lifted_step(&mut b, &mut memory, sc, level);
                lifted_step(&mut a, &mut memory, sc, level);
                assert_eq!((p0(&b), p0(&a)), (0xff, 0), "{ll:#x} {level:?} {other:#x}");
                let mut bytes = [0; 8];
                memory.read(DATA, &mut bytes).unwrap();
                assert_eq!(masked(ll, u64::from_le_bytes(bytes)), masked(ll, other));
            }
        }
    }
}

const OVERLAP: [(u32, usize, usize); 6] = [
    (WORD, 0, 4),
    (RELEASE, 0, 4),
    (0xa101_c203, 3, 1),
    (0xa181_c201, 4, 4),
    (0xa181_c202, 8, 4),
    (0xa1c1_c200, 0, 8),
];

#[test]
fn reservations_follow_byte_ranges_across_same_value_stores_and_release() {
    for (ll, sc, bytes) in [(LL_W, SC_W, 4), (LL_D, SC_D, 8)] {
        for (writer, offset, size) in OVERLAP {
            // B rewrites unchanged bytes. Comparing loaded data at SC is
            // insufficient, even when a write intersects just the final byte.
            let (mut a, mut b, memory) = prepare(ll, sc, INITIAL, Endianness::Little);
            memory
                .write_slice(&writer.to_le_bytes(), GuestAddress(0x1010))
                .unwrap();
            b.set_current_pc(0x1010).unwrap();
            step(&mut a);
            step(&mut b);
            step(&mut a);
            let succeeds = offset >= bytes;
            let expected = if succeeds { A } else { INITIAL };
            let predicate = if succeeds { 0xff } else { 0 };
            assert_eq!(regs(&a).p[0], predicate, "{bytes} vs {size} at +{offset}");
            assert_eq!(data(&memory, ll, Endianness::Little), masked(ll, expected));
            for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
                let mut memory = FlatMemory::new(0x4000);
                memory.write(DATA, &[0xa5; 16]).unwrap();
                let mut a = context(&seed(A));
                let mut b = context(&seed(INITIAL));
                lifted_step(&mut a, &mut memory, ll, level);
                lifted_step(&mut b, &mut memory, writer, level);
                lifted_step(&mut a, &mut memory, sc, level);
                assert_eq!(
                    p0(&a),
                    u64::from(predicate),
                    "{level:?} {bytes} vs {size} at +{offset}"
                );
                let mut bytes = [0; 8];
                memory.read(DATA, &mut bytes).unwrap();
                assert_eq!(masked(ll, u64::from_le_bytes(bytes)), masked(ll, expected));
            }
        }
    }
}

#[test]
fn racing_store_conditionals_publish_exactly_one_complete_value() {
    // All workers finish LL before either SC. Accept either winner.
    for (ll, sc) in [(LL_W, SC_W), (LL_D, SC_D)] {
        for _ in 0..16 {
            let (mut a, mut b, memory) = prepare(ll, sc, B, Endianness::Little);
            step(&mut a);
            step(&mut b);
            let start = std::sync::Barrier::new(2);
            std::thread::scope(|scope| {
                for cpu in [&mut a, &mut b] {
                    let gate = &start;
                    scope.spawn(move || {
                        gate.wait();
                        step(cpu);
                    });
                }
            });
            let expected = match (regs(&a).p[0], regs(&b).p[0]) {
                (0xff, 0) => A,
                (0, 0xff) => B,
                other => panic!("SC results {other:?}"),
            };
            assert_eq!(data(&memory, ll, Endianness::Little), masked(ll, expected));
        }
    }
}

#[test]
fn independent_maps_with_same_guest_address_do_not_invalidate_each_other() {
    for (ll, sc) in [(LL_W, SC_W), (LL_D, SC_D)] {
        let (mut a, _, mem_a) = prepare(ll, sc, A, Endianness::Little);
        let (_, mut b, mem_b) = prepare(ll, sc, B, Endianness::Little);
        step(&mut a);
        step(&mut b);
        step(&mut b);
        step(&mut a);
        assert_eq!((regs(&b).p[0], regs(&a).p[0]), (0xff, 0xff));
        assert_eq!(data(&mem_a, ll, Endianness::Little), masked(ll, A));
        assert_eq!(data(&mem_b, ll, Endianness::Little), masked(ll, B));
    }
}

#[test]
fn legal_alu_companion_executes_and_illegal_locked_groups_have_no_effects() {
    // The immediate transfer occupies a higher slot than SC. Its
    // source register R2 has the old value when the SC reads it.
    for (ll, sc) in [(LL_W, SC_W), (LL_D, SC_D)] {
        let (mut cpu, _, memory) = prepare(ll, 0x7800_40e2, B, Endianness::Little);
        memory
            .write_slice(&sc.to_le_bytes(), GuestAddress(0x1008))
            .unwrap();
        step(&mut cpu);
        step(&mut cpu);
        assert_eq!(regs(&cpu).r[2], 7);
        assert_eq!(regs(&cpu).p[0], 0xff);
        assert_eq!(data(&memory, ll, Endianness::Little), masked(ll, A));
        for (first, last) in [
            (sc & !0x8000, 0x7f00_c000_u32),
            (0x9181_4006, sc),
            (0xeb01_4206, sc),
            (0xa181_4200, sc),
            (ll & !0x8000, sc),
        ] {
            let (mut cpu, _, memory) = prepare(ll, first, B, Endianness::Little);
            memory
                .write_slice(&last.to_le_bytes(), GuestAddress(0x1008))
                .unwrap();
            step(&mut cpu);
            let initial = regs(&cpu);
            assert!(cpu.step_insn().is_err(), "{first:#x} {last:#x}");
            assert_eq!(regs(&cpu).r, initial.r);
            assert_eq!(regs(&cpu).p, initial.p);
            assert_eq!(cpu.current_pc(), 0x1004);
            assert_eq!(cpu.instruction_count(), 1);
            assert_eq!(data(&memory, ll, Endianness::Little), masked(ll, INITIAL));
            // An unissued SC cannot consume the old reservation.
            memory
                .write_slice(&sc.to_le_bytes(), GuestAddress(0x1004))
                .unwrap();
            step(&mut cpu);
            assert_eq!(regs(&cpu).p[0], 0xff);
        }
    }
}

#[test]
fn rejected_earlier_store_and_faulting_replacement_ll_do_not_cancel_rights() {
    for (ll, sc) in [(LL_W, SC_W), (LL_D, SC_D)] {
        for first in [0x9206_c004_u32, 0xa181_4200] {
            let (mut a, _, memory) = prepare(ll, first, B, Endianness::Little);
            let mut r = seed(A);
            r.r[6] = 0x4000;
            a.set_state(&CpuState::hexagon(r.clone())).unwrap();
            memory
                .write_slice(&0xa186_c200u32.to_le_bytes(), GuestAddress(0x1008))
                .unwrap();
            step(&mut a);
            assert!(a.step_insn().is_err());
            memory
                .write_slice(&sc.to_le_bytes(), GuestAddress(0x1004))
                .unwrap();
            step(&mut a);
            assert_eq!(regs(&a).p[0], 0xff);
            assert_eq!(data(&memory, ll, Endianness::Little), masked(ll, A));

            for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
                let mut memory = FlatMemory::new(0x4000);
                memory.write(DATA, &INITIAL.to_le_bytes()).unwrap();
                let mut state = context(&r);
                lifted_step(&mut state, &mut memory, ll, level);
                let words = [first, 0xa186_c200];
                let count = if first == 0x9206_c004 { 1 } else { 2 };
                let f = function(&words[..count], level);
                let result = SmirInterpreter::new().execute_block(
                    &mut state,
                    &mut memory,
                    f.entry_block().unwrap(),
                );
                assert!(
                    matches!(result, BlockResult::Exit(ExitReason::MemoryFault { .. })),
                    "{level:?} {result:?}"
                );
                lifted_step(&mut state, &mut memory, sc, level);
                assert_eq!(p0(&state), 0xff);
            }
        }
    }
}

#[test]
fn lifted_reservations_do_not_transfer_between_backends_or_survive_aba() {
    for (ll, sc) in [(LL_W, SC_W), (LL_D, SC_D)] {
        for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
            for replace in [false, true] {
                let mut memory = FlatMemory::new(0x4000);
                memory.write(DATA, &INITIAL.to_le_bytes()).unwrap();
                let mut a = context(&seed(A));
                lifted_step(&mut a, &mut memory, ll, level);
                if replace {
                    memory = FlatMemory::new(0x4000);
                } else {
                    memory.write(DATA, &A.to_le_bytes()).unwrap();
                }
                memory.load(DATA as usize, &INITIAL.to_le_bytes());
                lifted_step(&mut a, &mut memory, sc, level);
                assert_eq!(p0(&a), 0);
                let mut bytes = [0; 8];
                memory.read(DATA, &mut bytes).unwrap();
                assert_eq!(u64::from_le_bytes(bytes), INITIAL);
            }
        }
    }
}

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[path = "jit_reservations.rs"]
mod native;
