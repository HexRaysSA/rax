//! `RAX_JIT_VERIFY` for native regions.

use vm_memory::{Bytes, GuestAddress};

use super::super::census::machine::{Machine, Mode};
use super::{Pair, execute, programs};

/// MOV [RBX], EAX; ADD EAX, 5; ADD [RBX], EAX; and a jump to itself.
const PROGRAM: [u8; 9] = [0x89, 0x03, 0x83, 0xC0, 0x05, 0x01, 0x03, 0xEB, 0xFE];

fn machine() -> Machine {
    let mut machine = Machine::new(Mode::Long);
    machine.cpu.jit_host.verify = true;
    machine
}

/// Run what native code makes of `compiled` in memory that holds `PROGRAM`.
fn run_other_code(compiled: &[u8]) {
    let mut machine = machine();
    machine.load(&PROGRAM);
    let region = machine
        .cpu
        .jit_compile_region_with_options(true, true, Some(compiled))
        .expect("the snapshot needs no memory")
        .expect("the program has a region");
    machine.cpu.jit_run_region_native(&region);
}

#[test]
fn equal_results_pass_and_keep_the_result_of_the_interpreter() {
    let mut machine = machine();
    let data = machine.mode.data();
    machine.load(&PROGRAM);
    machine.cpu.regs.rax = 0x10;
    let stop = execute(&mut machine, 100, true);
    assert_eq!((stop.reason.as_str(), stop.retired), ("limit", 100));
    let value: u32 = machine.memory.read_obj(GuestAddress(data)).unwrap();
    assert_eq!(value, 0x25);
    assert_eq!(machine.cpu.regs.rax, 0x15);
}

#[test]
#[should_panic(expected = "native rax: 0x118, interpreter rax: 0x117")]
fn a_different_register_panics() {
    let mut other = PROGRAM;
    other[4] = 6;
    run_other_code(&other);
}

#[test]
#[should_panic(expected = "memory at 0x200000")]
fn a_different_store_panics() {
    let mut other = PROGRAM;
    // MOV [RBX], EBX instead of MOV [RBX], EAX changes only memory.
    other[1] = 0x1B;
    run_other_code(&other);
}

#[test]
fn verified_programs_agree_in_all_modes() {
    for mode in [Mode::Long, Mode::Protected32, Mode::Real16] {
        programs::compare_scalar(mode, 300, |cpu| cpu.jit_host.verify = true);
    }
}

/// Native code stores no element of a scatter that faults, and the interpreter
/// stores those in front of the fault.
#[test]
fn faulting_scatters_store_their_first_elements_once() {
    // NOP; VPSCATTERDD [RBX+XMM1*4]{K1}, XMM2
    const CODE: [u8; 8] = [0x90, 0x62, 0xF2, 0x7D, 0x09, 0xA0, 0x14, 0x8B];
    let mut pair = Pair::new(Mode::Long);
    let end = pair.native.mode.data() * 2;
    pair.load(0x10_0000, &CODE);
    pair.native.cpu.jit_host.verify = true;
    pair.both(|machine| {
        let regs = &mut machine.cpu.regs;
        regs.rbx = end - 2 * 4;
        regs.xmm[1] = [1 << 32, 3 << 32 | 2];
        regs.xmm[2] = [0x1111_1111_2222_2222, 0x3333_3333_4444_4444];
        regs.k[1] = 0xF;
    });
    let stop = pair.assert_agrees(100, "scatter across the end of memory");
    assert!(stop.reason.contains("PageFault"), "{stop:?}");
    let stored: u64 = pair
        .native
        .memory
        .read_obj(GuestAddress(end - 2 * 4))
        .unwrap();
    assert_eq!(stored, 0x1111_1111_2222_2222);
}

/// An x87 store has written nothing if a page behind its first bytes faults.
#[test]
fn x87_stores_that_fault_leave_memory_unchanged() {
    // FSTP m80, FBSTP, FNSTENV and FNSAVE [RBX] with the size of the operand.
    const STORES: [([u8; 2], u64); 4] = [
        ([0xDB, 0x3B], 10),
        ([0xDF, 0x33], 10),
        ([0xD9, 0x33], 28),
        ([0xDD, 0x33], 108),
    ];
    for ([opcode, modrm], size) in STORES {
        let mut pair = Pair::new(Mode::Long);
        let end = pair.native.mode.data() * 2;
        // FLD1 and the store.
        pair.load(0x10_0000, &[0xD9, 0xE8, opcode, modrm]);
        for accessible in [9, size - 1] {
            pair.both(|machine| {
                machine.cpu.regs.rip = 0x10_0000;
                machine.cpu.regs.rbx = end - accessible;
                machine.cpu.fpu.init();
            });
            let stop = pair.assert_agrees(100, "x87 store across the end of memory");
            assert!(stop.reason.contains("PageFault"), "{stop:?}");
            let mut stored = vec![0; accessible as usize];
            let address = GuestAddress(end - accessible);
            pair.native.memory.read_slice(&mut stored, address).unwrap();
            assert!(
                stored.iter().all(|byte| *byte == 0),
                "{opcode:02x} {modrm:02x}: {stored:02x?}"
            );
        }
    }
}

/// The opmask excludes the elements behind the end of memory, so neither native
/// code nor the interpreter reads them.
#[test]
fn verification_accepts_an_operand_that_the_opmask_shortens() {
    // MOV [RDI], EAX; VADDPS YMM2{K4}{Z}, YMM0, [RBX]; INC EAX; HLT
    const CODE: [u8; 11] = [
        0x89, 0x07, 0x62, 0xF1, 0x7C, 0xAC, 0x58, 0x13, 0xFF, 0xC0, 0xF4,
    ];
    /// Two single-precision ones.
    const ONES: u64 = 0x3F80_0000_3F80_0000;
    let mut machine = machine();
    let data = machine.mode.data();
    machine.load(&CODE);
    let regs = &mut machine.cpu.regs;
    (regs.rax, regs.rdi, regs.rbx) = (7, data, 2 * data - 8);
    regs.xmm[0] = [ONES, ONES];
    regs.xmm[2] = [5, 6];
    regs.k[4] = 0b11;
    let stop = execute(&mut machine, 100, true);
    assert_eq!((stop.reason.as_str(), stop.retired), ("end", 3));
    let regs = &machine.cpu.regs;
    assert_eq!((regs.rax, regs.xmm[2]), (8, [ONES, 0]));
    let stored: u32 = machine.memory.read_obj(GuestAddress(data)).unwrap();
    assert_eq!(stored, 7);
}

/// PUSHA has the longest operand that the interpreter stores in the middle of a
/// verified run. The page of its last bytes has its old contents again when the
/// interpreter repeats the run.
#[test]
fn verification_restores_both_pages_of_a_long_operand() {
    // ADD EAX, [EBP]; PUSHA
    const CODE: [u8; 4] = [0x03, 0x45, 0x00, 0x60];
    let mut pair = Pair::new(Mode::Protected32);
    let page = pair.native.mode.data() + 0x1000;
    pair.load(0x5000, &CODE);
    pair.native.cpu.jit_host.verify = true;
    pair.both(|machine| {
        machine
            .memory
            .write_obj(0x100u32, GuestAddress(page))
            .unwrap();
        let regs = &mut machine.cpu.regs;
        (regs.rax, regs.rbx, regs.rbp) = (1, 0x2000, page);
        // EBX goes to the first bytes of the page.
        regs.rsp = page + 0x10;
    });
    pair.assert_agrees(2, "PUSHA across the end of a page");
    let stored: u32 = pair.native.memory.read_obj(GuestAddress(page)).unwrap();
    assert_eq!((pair.native.cpu.regs.rax, stored), (0x101, 0x2000));
}

/// The interpreter stores the frame pointer before it finds that ENTER cannot
/// write below the new stack. The comparison excludes this store, because the
/// instruction has not retired.
#[test]
fn verification_undoes_an_instruction_that_faults_after_a_store() {
    // INC EAX; ENTER 200h, 0
    const CODE: [u8; 6] = [0xFF, 0xC0, 0xC8, 0x00, 0x02, 0x00];
    let mut pair = Pair::new(Mode::Long);
    pair.load(0x10_0000, &CODE);
    pair.native.cpu.jit_host.verify = true;
    pair.both(|machine| {
        let regs = &mut machine.cpu.regs;
        // The new stack pointer is -100h.
        (regs.rax, regs.rsp, regs.rbp) = (1, 0x108, 0x1234);
    });
    let stop = pair.assert_agrees(100, "ENTER below address 0");
    assert!(stop.reason.contains("PageFault"), "{stop:?}");
    assert_eq!(pair.native.cpu.regs.rax, 2);
    assert_eq!(pair.native.cpu.regs.rsp, 0x108);
}

/// Native code can leave a string instruction between two elements. The next
/// run starts there, and the comparison has to account for the elements.
#[test]
fn partial_string_instructions_compare_their_elements() {
    // REP MOVSQ; NOP. The destination ends at the end of memory.
    const CODE: [u8; 4] = [0xF3, 0x48, 0xA5, 0x90];
    let mut pair = Pair::new(Mode::Long);
    let end = pair.native.mode.data() * 2;
    pair.load(0x10_0000, &CODE);
    pair.native.cpu.jit_host.verify = true;
    pair.both(|machine| {
        machine.cpu.regs.rcx = 20;
        machine.cpu.regs.rdi = end - 5 * 8;
    });
    let stop = pair.assert_agrees(100, "string at the end of memory");
    assert!(stop.reason.contains("PageFault"), "{stop:?}");
    assert_eq!(pair.native.cpu.regs.rcx, 15);
}
