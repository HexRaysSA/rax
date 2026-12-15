//! V69 §§3.3.4, 3.3.6 and 10.3. Exercise whole binary packets, including
//! orders that LLVM's assembler would shuffle or reject.
use super::packet_memory::{context, function_at, machine, regs};
use rax::config::{
    Endianness,
    HexagonIsa::{self, *},
};
use rax::isa::hexagon::HexagonVcpu;
use rax::smir::ir::{context::ArchRegState, types::SourceArch};
use rax::smir::optimize::OptLevel;
use rax::smir::{
    BlockResult, ExitReason, FlatMemory, HexagonLifter, LiftContext, SmirInterpreter, SmirLifter,
};
use rax::vm::vcpu::{CpuState, VCpu};
use vm_memory::{Bytes, GuestAddress};

const PROFILES: [HexagonIsa; 10] = [V4, V5, V55, V60, V62, V65, V66, V67, V68, V69];
const JUMP: [u32; 3] = [0x8c09_4348, 0x8c07_4144, 0x5800_c008];

pub(super) fn check(isa: HexagonIsa, words: &[u32], legal: bool) {
    for endian in [Endianness::Little, Endianness::Big] {
        let (_, ram, mut before) = machine(words[0], 0xf000_0000, 0x1000, endian);
        for (i, w) in words.iter().enumerate() {
            let bytes = match endian {
                Endianness::Little => w.to_le_bytes(),
                Endianness::Big => w.to_be_bytes(),
            };
            ram.write_slice(&bytes, GuestAddress(0x1000 + 4 * i as u64))
                .unwrap();
        }
        let mut cpu = HexagonVcpu::new(0, ram, isa, endian);
        // Any spurious device request or alignment fault would precede
        // the intended diagnostic if admission inspected slots too late.
        if legal {
            before.r[1..4].copy_from_slice(&[0x2000, 0x2100, 0x2200]);
        }
        before.r[4] = 0xf000_0000;
        before.r[5] = 0x2001;
        before.r[9] = 0x8000_0001;
        before.r[7] = 0x8123_4567;
        cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
        let step = cpu.step_insn();
        let after = regs(&cpu);
        if legal {
            assert!(matches!(step, Ok(None)), "{isa:?} {words:08x?} {step:?}");
            assert_eq!(cpu.instruction_count(), 1);
            if words == JUMP {
                assert_eq!(
                    (after.r[8], after.r[4], after.pc()),
                    (8, 0x0246_8ace, 0x1010)
                );
            }
        } else {
            assert!(
                step.as_ref()
                    .is_err_and(|e| e.to_string().contains("invalid Hexagon packet")),
                "{isa:?} {endian:?} {words:08x?} {step:?}"
            );
            assert_eq!(cpu.instruction_count(), 0);
            assert_eq!(after.r, before.r);
            assert_eq!(after.p, before.p);
            assert_eq!(after.c, before.c);
            assert_eq!(after.v, before.v);
            assert_eq!(after.q, before.q);
        }
    }
    let mut lifter = HexagonLifter::new(isa);
    let mut ctx = LiftContext::new(SourceArch::Hexagon);
    let result = words.iter().enumerate().try_for_each(|(n, w)| {
        lifter
            .lift_insn(0x1000 + 4 * n as u64, &w.to_le_bytes(), &mut ctx)
            .map(|_| ())
    });
    assert_eq!(result.is_ok(), legal, "{isa:?} {words:08x?} {result:?}");
}

#[test]
fn lower_slot_direct_jumps_start_at_v62_and_calls_stay_in_upper_slots() {
    // LLVM 22 emits JUMP for { r8=asl(r9,#3); r4=asl(r7,#1); jump 0x10 }
    // on V62+, and rejects the same assembly on V60.
    for isa in PROFILES {
        check(isa, &JUMP, !matches!(isa, V4 | V5 | V55 | V60));
        check(isa, &[JUMP[0], JUMP[1], 0x5a00_c008], false);
        check(isa, &[JUMP[0], JUMP[1], 0x8c02_c446], false);
        check(isa, &[JUMP[0], JUMP[1], 0x2845_2856], true);
    }
    let (_, _, mut before) = machine(JUMP[0], 0, 0x1000, Endianness::Little);
    before.r[7] = 7;
    before.r[9] = 9;
    let mut expected = before.clone();
    expected.r[4] = 14;
    expected.r[8] = 72;
    super::packet_jumps::verify(&JUMP, &before, &expected, 0x1010);
}

#[test]
fn no_reordering_for_late_control_or_memory_and_overfull_slots() {
    for words in [
        &[0x7f00_4000, 0x6a02_c006][..],          // late CR
        &[0x6a08_4004, 0x6a03_c006],              // two slot-3-only transfers
        &[0x7f00_8000, 0x6224_c003],              // parse 10 still occupies a slot
        &[0x7f00_4000, 0x7f00_4000, 0x8c02_c446], // no XTYPE slot left
        &[0x9181_4004, 0xf303_c702],              // lone load before ALU
        &[0xa181_4200, 0x7800_c038],              // lone store before ALU
        &[0x9184_4003, 0x7800_c083],              // illegal before collision handling
        &[0x9184_4003, 0xf505_c602],
        &[0x4184_5803, 0x7e40_c083],
        &[0x9184_4003, 0x7ec0_c083],
        &[0xa184_4200, 0x7800_4083, 0x7800_c0e3],
        &[0x4385_4004, 0xf201_4200, 0xf201_c300], // load before two compares
        &[0xf201_4200, 0x4385_4004, 0xf201_c300],
        &[0x2901_4100, 0x1c41_c002], // VMEM before vector arithmetic
        &[0x2901_4120, 0x1c41_c002],
        &[0x2901_4140, 0x1c41_c002],
        &[0x9181_4004, 0x2845_2856], // duplex needs both lower slots
        &[0x9f40_2034],              // return in duplex slot 1
    ] {
        check(V69, words, false);
    }
}

#[test]
fn slot_one_store_must_have_a_compatible_slot_zero_instruction() {
    // V69 §§3.3.4, 5.4–5.7 and 8.6. For the two NV consumers
    // distance two selects the ALU result across the store in slot 1.
    for isa in PROFILES {
        for store in [0xa181_4200, 0x4081_4200] {
            for packet in [
                &[store, 0x3f42_c001][..],          // memw(R2)+=#1
                &[store, 0x9602_c008],              // dealloc_return
                &[store, 0x9602_d008],              // if (P0) dealloc_return
                &[store, 0x9402_c000],              // dcfetch(R2)
                &[0x7800_4085, store, 0xa1a2_d400], // memw(R2)=R5.new
                &[0xf305_4603, store, 0x2004_c408], // compare R3.new and jump
            ] {
                check(isa, packet, false);
            }
        }
        invalid_store_exception(isa, 0x3f44_c001);
        invalid_store_exception(isa, 0x9604_c008);
        // Replacing the store with a load permits these combinations.
        for packet in [
            &[0x9181_4018, 0x3f42_c001][..],
            &[0x9181_4018, 0x9602_c008],
            &[0x9181_4018, 0x9602_d008],
            &[0x9181_4018, 0x9402_c000],
            &[0x7800_4085, 0x9181_4006, 0xa1a2_d400],
            &[0xf305_4603, 0x9181_4007, 0x2004_c408],
            // A new predicate on an ordinary store still uses class ST.
            &[0xf207_4700, 0xa181_4200, 0x4282_c300],
        ] {
            check(isa, packet, true);
        }
        if matches!(isa, V65 | V66 | V67 | V68 | V69) {
            check(isa, &[0xa181_4200, 0x9002_c008], true); // deallocframe
        }
        if matches!(isa, V68 | V69) {
            check(isa, &[0xa181_4200, 0x9202_c805], true); // memw_aq
        }
    }
}

#[test]
fn load_can_feed_a_slot_zero_new_value_jump() {
    // V69 §8.6. Read zero from data RAM and jump on the forwarded value.
    let (_, _, mut before) = machine(0x9181_4000, 0x3000, 0x1000, Endianness::Little);
    before.r[0] = 1;
    let mut expected = before.clone();
    expected.r[0] = 0;
    super::packet_jumps::verify(&[0x9181_4000, 0x2402_e008], &before, &expected, 0x1010);
}

#[test]
fn predicate_logic_can_use_slot_two_after_a_counter_read() {
    let words = [0x6a0e_4004, 0x6b02_c100]; // R4=UPCYCLELO and P0=and(P1,P2)
    for isa in [V55, V60, V62, V65, V66, V67, V68, V69] {
        let (_, ram, mut before) = machine(words[0], 0, 0x1000, Endianness::Little);
        ram.write_obj(words[1].to_le(), GuestAddress(0x1004))
            .unwrap();
        before.c[14] = 0xffff_fffe;
        before.p = [0, 0xaf, 0x35, 0x55];
        let mut cpu = HexagonVcpu::new(0, ram, isa, Endianness::Little);
        cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
        assert!(cpu.step_insn().unwrap().is_none());
        let after = regs(&cpu);
        assert_eq!(
            (after.r[4], after.p[0], after.c[14]),
            (0xffff_fffe, 0x25, 4)
        );
        for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
            let f = function_at(&words, level, isa, 0x1000);
            let mut ctx = context(&before);
            let result = SmirInterpreter::new().execute_block(
                &mut ctx,
                &mut FlatMemory::new(0x100),
                f.entry_block().unwrap(),
            );
            assert!(
                matches!(result, BlockResult::Exit(ExitReason::Halt)),
                "{result:?}"
            );
            let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                unreachable!()
            };
            assert_eq!(
                (h.r[4], h.p[0], h.upcycle),
                (0xffff_fffe, 0x25, 0x1_0000_0004)
            );
        }
    }
}

#[test]
fn slot_one_store_with_slot_zero_load_requires_v65_before_predication() {
    // V62 §5.3 only permits a store in slot 1 as part of a dual store.
    // Even a disabled store cannot make this encoding available earlier.
    for isa in [V4, V5, V55, V60, V62] {
        for first in [0xa181_4200, 0x4081_4200] {
            check(isa, &[first, 0x9184_c018], false);
        }
        invalid_store_exception(isa, 0x9184_c018);
    }
}

fn invalid_store_exception(isa: HexagonIsa, slot_zero: u32) {
    // SETVEC, offending packet, GETREGS at the exception vector.
    let (_, ram, mut before) = machine(0x5480_c008, 0x2000, 0x1000, Endianness::Little);
    before.r[0] = 0x1800;
    before.r[4] = 0x2000;
    before.r[24] = 42;
    for (addr, word) in [
        (0x1004, 0xa181_4200u32),
        (0x1008, slot_zero),
        (0x1808, 0x5480_c218),
    ] {
        ram.write_obj(word.to_le(), GuestAddress(addr)).unwrap();
    }
    let mut cpu = HexagonVcpu::new_hvm(0, ram.clone(), isa, Endianness::Little);
    cpu.set_state(&CpuState::hexagon(before)).unwrap();
    for pc in [0x1004, 0x1808, 0x180c] {
        assert!(cpu.step_insn().unwrap().is_none());
        assert_eq!(cpu.current_pc(), pc, "{isa:?}");
    }
    let result = regs(&cpu);
    assert_eq!(&result.r[..2], &[0x1004, 0x15]);
    assert_eq!(result.r[24], 42);
    assert_eq!(cpu.instruction_count(), 2);
    assert_eq!(
        ram.read_obj::<u32>(GuestAddress(0x2000)).unwrap(),
        0xa5a5_a5a5
    );
}

#[test]
fn slot_one_store_forwards_only_overlapping_bytes_from_v65() {
    use rax::isa::hexagon::HexagonHvm;
    use rax::smir::ir::memory::SmirMemory;
    // LLVM 22 for V65, { memh(r1)=r2; r24=memw(r4) }:mem_noshuf
    let words = [0xa141_4200u32, 0x9184_c018];
    for isa in [V65, V66, V67, V68, V69] {
        for (endian, expected, bytes) in [
            (Endianness::Little, 0x3344_a5a5, [0xa5, 0xa5, 0x44, 0x33]),
            (Endianness::Big, 0xa5a5_3344, [0xa5, 0xa5, 0x33, 0x44]),
        ] {
            let (_, ram, mut before) = machine(words[0], 0x2002, 0x1000, endian);
            before.r[4] = 0x2000;
            let last = match endian {
                Endianness::Little => words[1].to_le_bytes(),
                Endianness::Big => words[1].to_be_bytes(),
            };
            ram.write_slice(&last, GuestAddress(0x1004)).unwrap();
            let mut cpu = HexagonVcpu::new_hvm(0, ram.clone(), isa, endian);
            cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
            assert!(cpu.step_insn().unwrap().is_none());
            assert_eq!(regs(&cpu).r[24], expected);
            let mut actual = [0; 4];
            ram.read_slice(&mut actual, GuestAddress(0x2000)).unwrap();
            assert_eq!(actual, bytes);
            for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
                let function = function_at(&words, level, isa, 0x1000);
                let mut ctx = context(&before);
                let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
                    unreachable!()
                };
                h.hvm = Some(HexagonHvm::new(endian));
                let mut memory = FlatMemory::new(0x4000);
                memory.load(0x2000, &[0xa5; 4]);
                let result = SmirInterpreter::new().execute_block(
                    &mut ctx,
                    &mut memory,
                    function.entry_block().unwrap(),
                );
                assert!(
                    matches!(result, BlockResult::Exit(ExitReason::Halt)),
                    "{result:?}"
                );
                let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                    unreachable!()
                };
                assert_eq!(h.r[24], expected);
                memory.read(0x2000, &mut actual).unwrap();
                assert_eq!(actual, bytes);
            }
        }
    }
}
