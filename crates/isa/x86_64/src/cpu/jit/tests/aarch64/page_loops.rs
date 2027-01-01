//! The native code of loops that move addresses through several pages.

use rax_smir::abi::aarch64::{A64_FAST_TLB_BITS, Aarch64GuestRegs};

use super::super::page_loops::{
    Operand, RAX, RCX, RDI, RDX, RSI, counted_loop, insn, move_register, registers,
};
use super::shared_lookups::{CODE, DATA, machines, start};
use super::{host_code, region_at_rip};

/// Loads and stores of the slot `number` of `Aarch64GuestRegs::page_loop`.
fn slot_accesses(code: &[u32], number: u32) -> (usize, usize) {
    let slot = (Aarch64GuestRegs::PAGE_LOOP_OFFSET as u32 / 8 + number) << 10 | 28 << 5;
    let count = |word: u32| {
        code.iter()
            .filter(|code| **code & !31 == word | slot)
            .count()
    };
    (count(0xF940_0000), count(0xF900_0000))
}

/// The fast copy of the first loop: the code between the guard, which stores the
/// limit of the iterations, subtracts it from X27 and loads X29 and X22, and the edge
/// back, which is `TBZ X27, #63`.
fn fast_copy(code: &[u32]) -> &[u32] {
    let limit = (Aarch64GuestRegs::PAGE_LOOP_OFFSET as u32 / 8) << 10 | 28 << 5;
    let is_store = |word: &u32| *word & !31 == 0xF900_0000 | limit;
    let is_resident = |word: &&u32| {
        [29, 22].contains(&(**word & 31)) && **word & !(0xFFF << 10 | 31) == 0xF940_0000 | 28 << 5
    };
    let is_end = |word: &u32| *word & 0xFFF8_001F == 0xB6F8_0000 | 27;
    let guard = code.iter().position(is_store).expect("a guard");
    let fast = &code[guard + 2..];
    let residents = fast.iter().take_while(is_resident).count();
    let length = fast.iter().position(is_end).expect("an end");
    &fast[residents..length]
}

/// What an iteration of the fast copy executes in front of its last edge: the
/// guard has checked the alignment and added the base and the displacement, and no
/// instruction records flags for an exit that the fast copy does not have.
#[test]
fn the_fast_copy_has_only_the_work_of_the_guest() {
    let vectors = [
        insn(None, false, &[0x0F, 0x28], 0, Operand::at(RSI, 0x20)), // movaps xmm0, [rsi + 20h]
        // paddd xmm0, [rdi - 40h]
        insn(Some(0x66), false, &[0x0F, 0xFE], 0, Operand::at(RDI, -0x40)),
        // movaps [rdi - 40h], xmm0
        insn(None, false, &[0x0F, 0x29], 0, Operand::at(RDI, -0x40)),
        move_register(RSI, 16),
        move_register(RDI, 16),
    ];
    let index = Operand {
        index: Some((RCX, 0)),
        ..Operand::at(RSI, 0)
    };
    let bytes = [
        insn(None, false, &[0x0F, 0xB6], RAX, index), // movzx eax, byte [rsi + rcx]
        registers(false, &[0x31], RAX, RDX),          // xor edx, eax
    ];
    let mut comparison = insn(None, false, &[0x80], 7, index);
    comparison.push(0);
    let string = [
        comparison,                                // cmp byte [rsi + rcx], 0
        registers(false, &[0x0F, 0x44], RAX, RDX), // cmovz eax, edx
    ];
    // A load of an addend, INC, CMP, B.EQ and the count. The fast copy loads neither
    // its pins nor the limit of the iterations. The comparison has a load.
    let programs = [
        ("vectors", &vectors[..], 1 + vectors.len() + 4),
        ("bytes", &bytes, bytes.len() + 4),
        ("string", &string, 1 + string.len() + 4),
    ];
    for ((name, body, most), pc) in programs.into_iter().zip((CODE..).step_by(0x100)) {
        let mut pair = machines();
        pair.native.cpu.jit_host.verify = false;
        pair.load(pc, &counted_loop(body, 100));
        pair.both(|machine| start(machine, pc, DATA, 0));
        let region = region_at_rip(&mut pair.native.cpu).expect("the program has a region");
        let code = host_code(&region);
        let fast = fast_copy(&code);
        assert!(fast.len() <= most, "{name}: {fast:08x?}");
        assert_eq!(pair.assert_agrees(1000, name).reason, "end", "{name}");
    }
}

/// A load of what the access in front of it has stored is a copy between registers.
/// Behind another access, another processor could have replaced the value.
#[test]
fn a_load_behind_its_store_reads_no_memory() {
    let slot = Operand::at(RDI, 0x20);
    let vector = |opcode, reg, operand| insn(None, false, &[0x0F, opcode], reg, operand);
    let store = vector(0x29, 1, slot); // movaps [rdi + 20h], xmm1
    let load = vector(0x28, 2, slot); // movaps xmm2, [rdi + 20h]
    let xor = |reg| registers(false, &[0x0F, 0x57], reg, 2); // xorps reg, xmm2
    let bodies = [
        (
            "next to each other",
            vec![store.clone(), load.clone(), xor(0)],
            0,
        ),
        (
            "another register",
            vec![store.clone(), xor(0), load.clone()],
            0,
        ),
        (
            "the stored register",
            vec![store.clone(), xor(1), load.clone()],
            1,
        ),
        (
            "another place",
            vec![store.clone(), vector(0x28, 2, Operand::at(RDI, 0x30))],
            1,
        ),
        (
            "another load",
            vec![
                store.clone(),
                vector(0x10, 3, Operand::at(RSI, 0)),
                load.clone(),
            ],
            2,
        ),
        (
            "another store",
            vec![store, vector(0x11, 3, Operand::at(RDI, 0x24)), load],
            1,
        ),
    ];
    for ((name, body, loads), pc) in bodies.into_iter().zip((CODE..).step_by(0x100)) {
        let mut pair = machines();
        pair.native.cpu.jit_host.verify = false;
        pair.load(pc, &counted_loop(&body, 100));
        pair.both(|machine| start(machine, pc, DATA, 0));
        let region = region_at_rip(&mut pair.native.cpu).expect("the program has a region");
        // LDR of a Q register with an immediate or a register as the offset.
        let is_load =
            |word: &&u32| *word >> 22 == 0x3DC0_0000 >> 22 || *word >> 21 == 0x3CE0_0000 >> 21;
        let code = host_code(&region);
        assert_eq!(
            fast_copy(&code).iter().filter(is_load).count(),
            loads,
            "{name}"
        );
        assert_eq!(pair.assert_agrees(1000, name).reason, "end", "{name}");
    }
}

/// The guard looks up each stream of addresses. The two with the most accesses have a
/// register in the fast copy. The others load the result, or find it in X30 behind an
/// access to the same stream.
#[test]
fn accesses_of_the_fast_copy_have_no_lookup() {
    let indexed = |base: u8, displacement: i32| Operand {
        index: Some((RCX, 3)),
        ..Operand::at(base, displacement)
    };
    let table = Operand {
        base: None,
        index: Some((RDX, 2)),
        displacement: DATA as i32 + 0x4100,
    };
    let copy = [
        insn(None, true, &[0x8B], RAX, indexed(RSI, 0)), // mov rax, [rsi + rcx * 8]
        insn(None, true, &[0x03], RAX, indexed(RSI, 8)), // add rax, [rsi + rcx * 8 + 8]
        insn(None, true, &[0x89], RAX, indexed(RDI, 0)), // mov [rdi + rcx * 8], rax
    ];
    let checksum = [
        // movzx edx, byte [rsi + rcx * 8]
        insn(None, false, &[0x0F, 0xB6], RDX, indexed(RSI, 0)),
        insn(None, false, &[0x33], RAX, table), // xor eax, [table + rdx * 4]
    ];
    let vectors = [
        insn(None, false, &[0x0F, 0x10], 0, indexed(RSI, 0)), // movups xmm0, [rsi + rcx * 8]
        insn(None, false, &[0x0F, 0x11], 0, indexed(RDI, 0)), // movups [rdi + rcx * 8], xmm0
    ];
    let three = [
        insn(None, true, &[0x03], RAX, indexed(RDI, 0x2000)), // add rax, [rdi + rcx * 8 + 0x2000]
        insn(None, true, &[0x8B], RAX, indexed(RSI, 0)),      // mov rax, [rsi + rcx * 8]
        insn(None, true, &[0x03], RAX, indexed(RSI, 8)),      // add rax, [rsi + rcx * 8 + 8]
        insn(None, true, &[0x89], RAX, indexed(RDI, 0)),      // mov [rdi + rcx * 8], rax
        insn(None, true, &[0x89], RAX, indexed(RDI, 8)),      // mov [rdi + rcx * 8 + 8], rax
    ];
    // These need one or both registers of the pins for temporary values.
    let add_with_carry = [
        insn(None, true, &[0x8B], RAX, indexed(RSI, 0)), // mov rax, [rsi + rcx * 8]
        insn(None, false, &[0x10], RAX, indexed(RDI, 0)), // adc [rdi + rcx * 8], al
    ];
    let rotate_through_carry = [
        insn(None, true, &[0x8B], RAX, indexed(RSI, 0)), // mov rax, [rsi + rcx * 8]
        insn(None, true, &[0xD3], 2, indexed(RDI, 0)),   // rcl qword [rdi + rcx * 8], cl
    ];
    let x87 = [
        insn(None, true, &[0x8B], RAX, indexed(RSI, 0)), // mov rax, [rsi + rcx * 8]
        vec![0xD9, 0xE8],                                // fld1
        vec![0xDD, 0xD8],                                // fstp st0
        insn(None, true, &[0x89], RAX, indexed(RDI, 0)), // mov [rdi + rcx * 8], rax
    ];
    // The loads of each pin in the fast copy.
    let programs = [
        ("copy", &copy[..], &[0, 0][..]),
        ("checksum", &checksum, &[0, 0]),
        ("vectors", &vectors, &[0, 0]),
        ("three streams", &three, &[1, 0, 0]),
        ("add with carry", &add_with_carry, &[0, 1]),
        ("rotate through carry", &rotate_through_carry, &[1, 1]),
        ("x87", &x87, &[1, 1]),
    ];
    let is_lookup =
        |word: &&u32| **word & !0x3FF == 0xD340_0000 | 12 << 16 | (11 + A64_FAST_TLB_BITS) << 10;
    for ((name, body, loads), pc) in programs.into_iter().zip((CODE..).step_by(0x100)) {
        let mut pair = machines();
        pair.native.cpu.jit_host.verify = false;
        pair.load(pc, &counted_loop(body, 100));
        pair.both(|machine| start(machine, pc, DATA, 0));
        let region = region_at_rip(&mut pair.native.cpu).expect("the program has a region");
        let code = host_code(&region);
        let fast = fast_copy(&code);
        for (pin, loads) in (1..).zip(loads) {
            let (_, stores) = slot_accesses(&code, pin);
            assert_eq!(stores, 1, "{name}: stores of pin {pin}");
            let in_loop = slot_accesses(fast, pin);
            assert_eq!(in_loop, (*loads, 0), "{name}: pin {pin} in the fast copy");
        }
        assert_eq!(fast.iter().filter(is_lookup).count(), 0, "{name}");
        let stop = pair.assert_agrees(1000, name);
        assert_eq!(stop.reason, "end", "{name}");
    }
}
