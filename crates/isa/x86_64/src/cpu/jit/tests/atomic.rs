//! LOCK instructions on the guest RAM that the inline TLB names.

use std::sync::Barrier;

use rax_contracts::{VCpu, VcpuExit};
use vm_memory::{Bytes, GuestAddress};

use super::super::profile::InsnClass;
use super::census::machine::{Machine, Mode};
use super::vector_memory_inline::assert_accesses_match;
use super::*;

const HLT: u8 = 0xF4;

const ACCESSES: &[(&str, &[u8])] = &[
    ("lock add [rbx], ecx", &[0xF0, 0x01, 0x0B]),
    ("lock add [rbx], ah", &[0xF0, 0x00, 0x23]),
    ("lock or [rbx], cx", &[0xF0, 0x66, 0x09, 0x0B]),
    ("lock adc [rbx], rcx", &[0xF0, 0x48, 0x11, 0x0B]),
    ("lock sbb [rbx], cl", &[0xF0, 0x18, 0x0B]),
    ("lock and [rbx], ebp", &[0xF0, 0x21, 0x2B]),
    ("lock sub [rbx], r9", &[0xF0, 0x4C, 0x29, 0x0B]),
    ("lock xor [rbx], bl", &[0xF0, 0x30, 0x1B]),
    ("lock inc [rbx]", &[0xF0, 0xFF, 0x03]),
    ("lock dec [rbx]", &[0xF0, 0x48, 0xFF, 0x0B]),
    ("lock not [rbx]", &[0xF0, 0xF6, 0x13]),
    ("lock neg [rbx]", &[0xF0, 0xF7, 0x1B]),
    ("xchg [rbx], ecx", &[0x87, 0x0B]),
    ("lock xadd [rbx], cx", &[0xF0, 0x66, 0x0F, 0xC1, 0x0B]),
    ("lock xadd [rbx], ch", &[0xF0, 0x0F, 0xC0, 0x2B]),
    ("lock cmpxchg [rbx], ecx", &[0xF0, 0x0F, 0xB1, 0x0B]),
    ("lock cmpxchg [rbx], cx", &[0xF0, 0x66, 0x0F, 0xB1, 0x0B]),
    ("lock cmpxchg [rbx], ah", &[0xF0, 0x0F, 0xB0, 0x23]),
    ("lock bts [rbx], ecx", &[0xF0, 0x0F, 0xAB, 0x0B]),
    ("lock btr [rbx], 9", &[0xF0, 0x0F, 0xBA, 0x33, 0x09]),
    ("lock btc [rbx], rcx", &[0xF0, 0x48, 0x0F, 0xBB, 0x0B]),
    ("lock cmpxchg8b [rbx]", &[0xF0, 0x0F, 0xC7, 0x0B]),
    ("cmpexadd [rbx], ecx, edx", &[0xC4, 0xE2, 0x69, 0xE4, 0x0B]),
    ("cmpnbxadd [rbx], rcx, rdx", &[0xC4, 0xE2, 0xE9, 0xE3, 0x0B]),
    ("cmpbxadd [rbx], rcx, rcx", &[0xC4, 0xE2, 0xF1, 0xE2, 0x0B]),
    ("cmplxadd [rbx], eax, esi", &[0xC4, 0xE2, 0x49, 0xEC, 0x03]),
    ("cmpnlxadd [rbx], rdi, rbp", &[0xC4, 0xE2, 0xD1, 0xED, 0x3B]),
];

#[test]
fn locked_accesses_match_the_interpreter_at_page_and_ram_boundaries() {
    assert_accesses_match(ACCESSES, |what, region, pc| {
        assert_eq!(
            region.profile.class_at(pc),
            Some(InsnClass::Native),
            "{what}: the hot path calls no helper"
        );
    });
}

/// Rosetta reports a 16-bit `LOCK CMPXCHG` across a 16-byte boundary as done
/// without the store if a bit above AX is set.
#[test]
fn locked_accesses_match_the_interpreter_at_every_offset_of_a_cache_line() {
    let data = Mode::Long.data();
    // An OR with CX changes both bytes of every word.
    let bytes: Vec<u8> = (0..0x1000u32).map(|n| (n * 8) as u8).collect();
    let mut native = Machine::new(Mode::Long);
    let mut direct = Machine::new(Mode::Long);
    let mut wrong = Vec::new();
    for (what, access) in ACCESSES {
        // The store puts the page into the inline TLB: mov [rdi], r11b.
        let mut code = vec![0x44, 0x88, 0x1F];
        code.extend_from_slice(access);
        code.push(HLT);
        let pc = native.load(&code);
        assert_eq!(direct.load(&code), pc);
        let region = native
            .cpu
            .jit_compile_region_with_options(true, true, None)
            .unwrap()
            .unwrap();
        for offset in 0x7C0..=0x800usize {
            let old = u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap());
            for machine in [&mut native, &mut direct] {
                machine
                    .memory
                    .write_slice(&bytes, GuestAddress(data))
                    .unwrap();
                machine.reset_cpu();
                let regs = &mut machine.cpu.regs;
                (regs.rip, regs.rdi) = (pc, data);
                (regs.rbx, regs.rcx) = (data + offset as u64, 0x0503);
                // An exchange finds the value that it compares.
                (regs.rax, regs.rdx) = (old, old >> 32);
            }
            let before = native.cpu.insn_count;
            native.cpu.jit_run_region(&region);
            assert_eq!(native.cpu.insn_count - before, 2, "{what} at {offset:#x}");
            for _ in 0..2 {
                assert!(matches!(direct.cpu.step(), Ok(None)), "{what}");
            }
            let [found, expected] = [&mut native, &mut direct].map(|machine| {
                machine.cpu.materialize_flags();
                (format!("{:x?}", machine.cpu.regs), machine.data(0x1000))
            });
            if found != expected {
                wrong.push(format!("{what} at {offset:#x}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}

/// A lock can be in a page that no plain store reaches.
#[test]
fn a_locked_access_puts_its_page_into_the_inline_tlb() {
    let data = Mode::Long.data();
    let pair: (&str, &[u8]) = ("lock cmpxchg16b [rbx]", &[0xF0, 0x48, 0x0F, 0xC7, 0x0B]);
    for (what, access) in ACCESSES.iter().copied().chain([pair]) {
        let mut machine = Machine::new(Mode::Long);
        let mut code = access.to_vec();
        code.push(HLT);
        machine.load(&code);
        let region = machine.cpu.jit_compile_region().unwrap().unwrap();
        // The store answers whether the write table has the page.
        let has_page = |machine: &Machine| {
            let mmu = &machine.cpu.mmu;
            mmu.jit_fast_tlb_push(data + 0x800, 0, true)
        };
        assert!(!has_page(&machine), "{what}: before the access");
        machine.cpu.jit_run_region(&region);
        assert!(has_page(&machine), "{what}: behind the access");
    }
}

/// `CMPXCHG16B` with a misaligned operand raises `#GP(0)`, also when the page is
/// in the inline TLB (Intel SDM Vol. 2A, CMPXCHG8B/CMPXCHG16B).
#[test]
fn a_misaligned_pair_exchange_goes_back_to_the_interpreter() {
    let data = Mode::Long.data();
    // lock cmpxchg16b [rdi]; hlt
    let code = [0xF0, 0x48, 0x0F, 0xC7, 0x0F, HLT];
    let mut machine = Machine::new(Mode::Long);
    let pc = machine.load(&code);
    let region = machine
        .cpu
        .jit_compile_region_with_options(true, true, None)
        .unwrap()
        .unwrap();
    assert_eq!(region.profile.class_at(pc), Some(InsnClass::Native));
    for offset in [0, 8, 0xFF0, 0xFF8, 1] {
        let old = [0x1122_3344_5566_7788u64, 0x99AA_BBCC_DDEE_FF00];
        let address = GuestAddress(data + offset);
        machine.memory.write_obj(old, address).unwrap();
        machine.reset_cpu();
        let regs = &mut machine.cpu.regs;
        (regs.rip, regs.rdi) = (pc, data + offset);
        [regs.rax, regs.rdx] = old;
        (regs.rbx, regs.rcx) = (5, 6);
        machine.cpu.jit_run_region(&region);

        let aligned = offset % 16 == 0;
        let (next, value) = if aligned { (pc + 5, [5, 6]) } else { (pc, old) };
        assert_eq!(machine.cpu.regs.rip, next, "+{offset:#x}");
        let stored: [u64; 2] = machine.memory.read_obj(address).unwrap();
        assert_eq!(stored, value, "+{offset:#x}");
    }
}

/// Every pass changes eight values of the data page, which another processor
/// changes at the same time.
const CONTENTION: [u8; 92] = [
    0xF0, 0xFF, 0x07, // LOCK INC DWORD [RDI]
    0xBA, 0x01, 0x00, 0x00, 0x00, // MOV EDX, 1
    0xF0, 0x48, 0x0F, 0xC1, 0x57, 0x08, // LOCK XADD [RDI+8], RDX
    0xF0, 0x80, 0x77, 0x10, 0x01, // LOCK XOR BYTE [RDI+10h], 1
    0xF9, // STC
    0xF0, 0x83, 0x57, 0x14, 0x00, // LOCK ADC DWORD [RDI+14h], 0
    0x48, 0x8B, 0x47, 0x18, // MOV RAX, [RDI+18h]
    0x48, 0x8D, 0x50, 0x01, // LEA RDX, [RAX+1]
    0xF0, 0x48, 0x0F, 0xB1, 0x57, 0x18, // LOCK CMPXCHG [RDI+18h], RDX
    0x75, 0xF4, // JNE to the LEA
    0x48, 0x8B, 0x47, 0x20, // MOV RAX, [RDI+20h]
    0x48, 0x8B, 0x57, 0x28, // MOV RDX, [RDI+28h]
    0x48, 0x8D, 0x58, 0x01, // LEA RBX, [RAX+1]
    0x48, 0x8D, 0x4A, 0x01, // LEA RCX, [RDX+1]
    0xF0, 0x48, 0x0F, 0xC7, 0x4F, 0x20, // LOCK CMPXCHG16B [RDI+20h]
    0x75, 0xF0, // JNE to the first LEA of the pair
    0xF0, 0xFF, 0x4F, 0x30, // LOCK DEC DWORD [RDI+30h]
    0x48, 0xC7, 0xC0, 0xFF, 0xFF, 0xFF, 0xFF, // MOV RAX, -1
    0xBA, 0x01, 0x00, 0x00, 0x00, // MOV EDX, 1
    0xC4, 0xE2, 0xE9, 0xE2, 0x47, 0x38, // CMPBXADD [RDI+38h], RAX, RDX
    0xFF, 0xCE, // DEC ESI
    0x75, 0xA5, // JNZ to the first instruction
    HLT,
];

/// Offsets of the atomic instructions of [`CONTENTION`]. The last one has a VEX
/// prefix, and all other ones have LOCK.
const LOCKED: [usize; 8] = [0, 8, 14, 20, 33, 57, 65, 81];

#[test]
fn processors_do_not_lose_updates_of_each_other() {
    change_at_the_same_time([(true, 30_000), (true, 30_001)]);
}

#[test]
fn native_code_and_the_interpreter_do_not_lose_updates_of_each_other() {
    // Native code runs a pass in a fraction of the time.
    change_at_the_same_time([(true, 300_000), (false, 20_001)]);
}

/// Run [`CONTENTION`] on two processors. For each of them, `processors` has
/// whether it runs native code and its number of passes.
fn change_at_the_same_time(processors: [(bool, u64); 2]) {
    let data = Mode::Long.data();
    let mut machine = Machine::new(Mode::Long);
    let memory = Arc::clone(&machine.memory);
    let pc = machine.load(&[HLT]);
    // The program is longer than a slot of the machine.
    memory.write_slice(&CONTENTION, GuestAddress(pc)).unwrap();
    memory.write_slice(&[0; 0x40], GuestAddress(data)).unwrap();
    let start = Barrier::new(processors.len());
    std::thread::scope(|scope| {
        for (id, (is_native, passes)) in processors.into_iter().enumerate() {
            let (memory, start) = (&memory, &start);
            scope.spawn(move || {
                let mut machine = Machine::new(Mode::Long);
                machine.cpu = X86_64Vcpu::new(id as u32, Arc::clone(memory));
                machine.reset_cpu();
                let regs = &mut machine.cpu.regs;
                (regs.rip, regs.rdi, regs.rsi) = (pc, data, passes);
                machine.cpu.set_jit_enabled(is_native);
                if is_native {
                    let region = machine.cpu.jit_compile_region().unwrap().unwrap();
                    for offset in LOCKED {
                        assert!(matches!(CONTENTION[offset], 0xF0 | 0xC4));
                        let class = region.profile.class_at(pc + offset as u64);
                        assert_eq!(class, Some(InsnClass::Native), "+{offset:#x}");
                    }
                    let key = (pc, machine.cpu.jit_mode_tag());
                    machine.cpu.jit_cache.insert(key, Some(Arc::new(region)));
                }
                start.wait();
                while !machine.cpu.halted {
                    let exit = machine.cpu.run().unwrap();
                    assert!(matches!(exit, VcpuExit::Hlt), "{exit:?}");
                }
                assert_eq!(machine.cpu.regs.rsi, 0);
                assert_eq!(machine.cpu.jit_region_count() != 0, is_native);
            });
        }
    });
    let total: u64 = processors.iter().map(|(_, passes)| passes).sum();
    let word = |offset| -> u64 { memory.read_obj(GuestAddress(data + offset)).unwrap() };
    let double = |offset| -> u32 { memory.read_obj(GuestAddress(data + offset)).unwrap() };
    assert_eq!(u64::from(double(0)), total, "INC");
    assert_eq!(word(8), total, "XADD");
    assert_eq!(double(0x10), total as u32 & 1, "XOR");
    assert_eq!(u64::from(double(0x14)), total, "ADC");
    assert_eq!(word(0x18), total, "CMPXCHG");
    assert_eq!([word(0x20), word(0x28)], [total; 2], "CMPXCHG16B");
    assert_eq!(double(0x30), (total as u32).wrapping_neg(), "DEC");
    assert_eq!(word(0x38), total, "CMPBXADD");
}

/// Every pass changes three misaligned values, one of them across the end of a
/// cache line.
const MISALIGNED: [u8; 39] = [
    0xF0, 0xFF, 0x47, 0x01, // LOCK INC DWORD [RDI+1]
    0xBA, 0x01, 0x00, 0x00, 0x00, // MOV EDX, 1
    0xF0, 0x48, 0x0F, 0xC1, 0x57, 0x3D, // LOCK XADD [RDI+3Dh], RDX
    0x8B, 0x47, 0x11, // MOV EAX, [RDI+11h]
    0x8B, 0x57, 0x15, // MOV EDX, [RDI+15h]
    0x8D, 0x58, 0x01, // LEA EBX, [RAX+1]
    0x8D, 0x4A, 0x01, // LEA ECX, [RDX+1]
    0xF0, 0x0F, 0xC7, 0x4F, 0x11, // LOCK CMPXCHG8B [RDI+11h]
    0x75, 0xF3, // JNE to the first LEA
    0xFF, 0xCE, // DEC ESI
    0x75, 0xDA, // JNZ to the first instruction
    HLT,
];

/// The interpreter changes a misaligned value under a lock of the emulator.
/// Native code of another processor has to use the same lock.
#[test]
fn misaligned_locks_exclude_the_interpreter_of_another_processor() {
    // Native code runs a pass in a fraction of the time.
    const PASSES: [(bool, u64); 2] = [(true, 400_000), (false, 20_000)];
    let data = Mode::Long.data();
    let mut machine = Machine::new(Mode::Long);
    let memory = Arc::clone(&machine.memory);
    let pc = machine.load(&MISALIGNED);
    memory.write_slice(&[0; 0x80], GuestAddress(data)).unwrap();
    let start = Barrier::new(PASSES.len());
    std::thread::scope(|scope| {
        for (native, passes) in PASSES {
            let (memory, start) = (&memory, &start);
            scope.spawn(move || {
                let mut machine = Machine::new(Mode::Long);
                machine.cpu = X86_64Vcpu::new(u32::from(native), Arc::clone(memory));
                machine.reset_cpu();
                let regs = &mut machine.cpu.regs;
                (regs.rip, regs.rdi, regs.rsi) = (pc, data, passes);
                machine.cpu.set_jit_enabled(native);
                if native {
                    let region = machine.cpu.jit_compile_region().unwrap().unwrap();
                    let key = (pc, machine.cpu.jit_mode_tag());
                    machine.cpu.jit_cache.insert(key, Some(Arc::new(region)));
                }
                start.wait();
                while !machine.cpu.halted {
                    let exit = machine.cpu.run().unwrap();
                    assert!(matches!(exit, VcpuExit::Hlt), "{exit:?}");
                }
                assert_eq!(machine.cpu.regs.rsi, 0);
                assert_eq!(machine.cpu.jit_region_count() != 0, native);
            });
        }
    });
    let total: u64 = PASSES.iter().map(|(_, passes)| passes).sum();
    let word = |offset| -> u64 { memory.read_obj(GuestAddress(data + offset)).unwrap() };
    let double = |offset| -> u32 { memory.read_obj(GuestAddress(data + offset)).unwrap() };
    assert_eq!(u64::from(double(1)), total, "INC");
    assert_eq!(word(0x3D), total, "XADD");
    assert_eq!(word(0x11), total << 32 | total, "CMPXCHG8B");
}
