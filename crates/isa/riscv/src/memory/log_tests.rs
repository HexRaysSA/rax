//! What the log has of single instructions.

use crate::cpu::RiscVCpu;
use rax_core::attempt::{Flush, Reach};
use rax_memory::log::{Contents, Part};
use rax_model_riscv::csr::SATP;
use rax_model_riscv::{Csr, FlatMemory, MemResult, Memory, Priv, RiscVConfig, RiscVExit};

const MEMORY: usize = 0x10000;
const CODE: u64 = 0x4000;
const DATA: u64 = 0x9100;
const STACK: u64 = 0xf000;
const VALUE: u64 = 0x8877_6655_4433_2211;
/// Values that a comparison finds.
const FOUND: (u64, u64) = (0x0706_0504_0302_0100, 0x0f0e_0d0c_0b0a_0908);

/// The three levels of page tables.
const ROOT: u64 = 0x1000;
const MIDDLE: u64 = 0x2000;
const TABLE: u64 = 0x3000;
const SV39: u64 = 8 << 60 | ROOT >> 12;
/// Pages, and where they are.
const PAGES: u64 = 0x4000_0000;
const FIRST_FRAME: u64 = 0x5000;
const SECOND_FRAME: u64 = 0x8000;
const CODE_PAGE: u64 = PAGES + 0x2000;

const MPRV: u64 = 1 << 17;

/// An access: whether it writes, its address and its bytes.
type Access = (bool, u64, Vec<u8>);

/// Memory of a machine with page tables.
#[derive(Debug)]
struct Ram(FlatMemory);

impl Memory for Ram {
    fn supports_sv39(&self) -> bool {
        true
    }

    fn read(&self, address: u64, bytes: &mut [u8]) -> MemResult<()> {
        self.0.read(address, bytes)
    }

    fn write(&mut self, address: u64, bytes: &[u8]) -> MemResult<()> {
        self.0.write(address, bytes)
    }
}

fn accesses(cpu: &mut RiscVCpu) -> Vec<Access> {
    for part in [Part::Before, Part::After] {
        assert_eq!(cpu.access_log().accesses(part).count(), 0);
    }
    let accesses = cpu.access_log().accesses(Part::Instruction);
    let accesses = accesses.map(|access| {
        let bytes = match access.contents {
            Contents::Word { size, value } => value.to_le_bytes()[..usize::from(size)].to_vec(),
            Contents::Bytes(bytes) => bytes.to_vec(),
        };
        (access.is_write, access.address, bytes)
    });
    accesses.collect()
}

/// The page table entries that the hart has changed, and their contents.
fn entries(cpu: &mut RiscVCpu) -> Vec<(u64, u64)> {
    let entries = cpu.access_log().table_entries(Part::Instruction);
    let entries = entries.map(|entry| match entry.contents {
        Contents::Word { size: 8, value } => (entry.address, value),
        contents => panic!("an entry has {contents:?}"),
    });
    entries.collect()
}

fn memory(cpu: &RiscVCpu) -> Vec<u8> {
    let mut bytes = vec![0; MEMORY];
    cpu.read_memory(0, &mut bytes).unwrap();
    bytes
}

fn write(cpu: &mut RiscVCpu, address: u64, value: u64) {
    cpu.memory_mut().write_u64(address, value).unwrap();
}

/// A hart in front of `code` whose log is on.
fn observed(code: &[u32]) -> RiscVCpu {
    let memory = Ram(FlatMemory::new(0, MEMORY));
    let mut cpu = RiscVCpu::new(RiscVConfig::rv64gc(), Box::new(memory));
    for (index, word) in code.iter().enumerate() {
        let address = CODE + 4 * index as u64;
        cpu.write_memory(address, &word.to_le_bytes()).unwrap();
    }
    let pattern: Vec<u8> = (0..=255).collect();
    cpu.write_memory(DATA, &pattern).unwrap();
    cpu.write_memory(STACK, &pattern).unwrap();
    // The floating-point and vector units are on.
    cpu.csr_write(Csr::Mstatus as u16, 0b11 << 13 | 0b11 << 9)
        .unwrap();
    cpu.set_pc(CODE);
    for (register, value) in [
        (2, STACK),
        (10, DATA),
        (11, VALUE),
        (12, 0x1020_3040_5060_7080),
        (13, 12),
        (14, FOUND.0),
        (15, FOUND.1),
    ] {
        cpu.set_x(register, value);
    }
    cpu.set_f(1, 0x0123_4567_89ab_cdef);
    for register in 0..32 {
        // As a mask, the first byte selects some elements.
        let bytes = std::array::from_fn(|index| index as u8 * 6 + 0x35 + register / 13);
        cpu.set_vreg(register, &bytes);
    }
    // Eight elements of 16 bits.
    cpu.set_vl_vtype(8, 0xc8);
    cpu.access_log().set(true);
    cpu
}

/// [`observed`] in supervisor mode with translated addresses.
fn translated(code: &[u32]) -> RiscVCpu {
    let mut cpu = observed(code);
    write(&mut cpu, ROOT + 8, MIDDLE >> 2 | 1);
    write(&mut cpu, MIDDLE, TABLE >> 2 | 1);
    // Valid, readable and either writable or executable.
    write(&mut cpu, TABLE, FIRST_FRAME >> 2 | 7);
    write(&mut cpu, TABLE + 16, CODE >> 2 | 11);
    cpu.csr_write(SATP, SV39).unwrap();
    cpu.set_privilege(Priv::Supervisor);
    cpu.set_pc(CODE_PAGE);
    cpu
}

#[test]
fn logged_accesses_reproduce_memory() {
    let instructions = [
        ("lb x5, 3(x10)", 0x0035_0283),
        ("lhu x5, 6(x10)", 0x0065_5283),
        ("lw x5, 1(x10)", 0x0015_2283),
        ("ld x5, 8(x10)", 0x0085_3283),
        ("flw f5, 4(x10)", 0x0045_2287),
        ("fld f5, 8(x10)", 0x0085_3287),
        ("flh f5, 2(x10)", 0x0025_1287),
        ("c.lw x12, 4(x10)", 0x4150),
        ("c.ldsp x5, 16(x2)", 0x62c2),
        ("c.sb x11, 3(x10)", 0x896c),
        ("sh x11, 5(x10)", 0x00b5_12a3),
        ("c.sw x11, 0(x10)", 0xc10c),
        ("sd x11, 1(x10)", 0x00b5_30a3),
        ("fsw f1, 4(x10)", 0x0015_2227),
        ("fsd f1, 8(x10)", 0x0015_3427),
        ("c.sdsp x11, 24(x2)", 0xec2e),
        ("lr.w x5, (x10)", 0x1005_22af),
        ("lr.d x5, (x10)", 0x1005_32af),
        ("sc.d x5, x11, (x10)", 0x18b5_32af),
        ("amoadd.w x5, x11, (x10)", 0x00b5_22af),
        ("amoswap.d x5, x11, (x10)", 0x08b5_32af),
        ("amomaxu.w.aqrl x5, x11, (x10)", 0xe6b5_22af),
        ("amomin.d x5, x11, (x10)", 0x80b5_32af),
        ("amocas.w x14, x11, (x10)", 0x28b5_272f),
        ("amocas.d x14, x11, (x10)", 0x28b5_372f),
        ("amocas.d x16, x11, (x10)", 0x28b5_382f),
        ("amocas.q x14, x12, (x10)", 0x28c5_472f),
        ("amocas.q x16, x12, (x10)", 0x28c5_482f),
        ("cbo.zero (x10)", 0x0045_200f),
        ("cbo.flush (x10)", 0x0025_200f),
        ("prefetch.w 0(x10)", 0x0035_6013),
        ("hlv.wu x5, (x10)", 0x6815_42f3),
        ("hsv.d x11, (x10)", 0x6eb5_4073),
        ("vle16.v v4, (x10)", 0x0205_5207),
        ("vse16.v v8, (x10)", 0x0205_5427),
        ("vse16.v v8, (x10), v0.t", 0x0005_5427),
        ("vlse32.v v4, (x10), x13", 0x0ad5_6207),
        ("vsse16.v v8, (x10), x13", 0x0ad5_5427),
        ("vluxei8.v v4, (x10), v12", 0x06c5_0207),
        ("vsoxei8.v v8, (x10), v12", 0x0ec5_0427),
        ("vle8ff.v v4, (x10)", 0x0305_0207),
        ("vlseg3e8.v v4, (x10)", 0x4205_0207),
        ("vsseg2e16.v v8, (x10)", 0x2205_5427),
        ("vl2re8.v v4, (x10)", 0x2285_0207),
        ("vs4r.v v8, (x10)", 0x6285_0427),
        ("vlm.v v4, (x10)", 0x02b5_0207),
        ("vsm.v v8, (x10)", 0x02b5_0427),
    ];
    let without_accesses = [
        "sc.d x5, x11, (x10)",
        "cbo.flush (x10)",
        "prefetch.w 0(x10)",
    ];
    let without_stores = ["amocas.d x16, x11, (x10)", "amocas.q x16, x12, (x10)"];
    let exchanges = |name: &str| name.starts_with("amo") && !without_stores.contains(&name);
    for (name, instruction) in instructions {
        let mut cpu = observed(&[instruction]);
        let mut shadow = memory(&cpu);
        assert_eq!(cpu.step(), RiscVExit::Continue, "{name}");
        let length = if instruction & 3 == 3 { 4 } else { 2 };
        assert_eq!(cpu.pc(), CODE + length, "{name}");
        assert!(cpu.access_log().flushes().is_empty(), "{name}");
        let accesses = accesses(&mut cpu);
        assert_eq!(
            accesses.is_empty(),
            without_accesses.contains(&name),
            "{name}"
        );
        let has_stored = accesses.iter().any(|access| access.0);
        let has_loaded = accesses.iter().any(|access| !access.0);
        assert_eq!(has_stored && has_loaded, exchanges(name), "{name}");
        for (is_write, address, bytes) in accesses {
            let range = address as usize..address as usize + bytes.len();
            match is_write {
                true => shadow[range].copy_from_slice(&bytes),
                false => assert_eq!(shadow[range], bytes, "{name} reads {address:#x}"),
            }
        }
        let memory = memory(&cpu);
        let differs = (0..MEMORY).find(|&index| shadow[index] != memory[index]);
        assert_eq!(differs, None, "{name}");
    }
}

#[test]
fn a_reserved_store_is_logged_when_it_happens() {
    // lr.d x5, (x10); sc.d x5, x11, (x10); sc.d x5, x11, (x10)
    let mut cpu = observed(&[0x1005_32af, 0x18b5_32af, 0x18b5_32af]);
    let old: Vec<u8> = (0..8).collect();
    let new = VALUE.to_le_bytes().to_vec();
    for (result, expected) in [
        (FOUND.0, vec![(false, DATA, old)]),
        (0, vec![(true, DATA, new)]),
        (1, vec![]),
    ] {
        cpu.access_log().clear();
        assert_eq!(cpu.step(), RiscVExit::Continue);
        assert_eq!(cpu.x(5), result);
        assert_eq!(accesses(&mut cpu), expected);
    }
}

#[test]
fn a_store_that_fails_has_the_bytes_of_its_first_page() {
    // c.sd x11, 0(x10)
    let mut cpu = translated(&[0xe10c]);
    let address = PAGES + 0xffc;
    cpu.set_x(10, address);
    let bytes = VALUE.to_le_bytes();
    assert!(matches!(cpu.step(), RiscVExit::Trap(_)));
    assert_eq!(accesses(&mut cpu), [(true, address, bytes[..4].to_vec())]);
    // The fetch comes first.
    let expected = [
        (TABLE + 16, CODE >> 2 | 0x4b),
        (TABLE, FIRST_FRAME >> 2 | 0xc7),
    ];
    assert_eq!(entries(&mut cpu), expected);

    write(&mut cpu, TABLE + 8, SECOND_FRAME >> 2 | 7);
    cpu.set_privilege(Priv::Supervisor);
    cpu.set_pc(CODE_PAGE);
    cpu.access_log().clear();
    assert_eq!(cpu.step(), RiscVExit::Continue);
    assert_eq!(accesses(&mut cpu), [(true, address, bytes.to_vec())]);
    assert_eq!(entries(&mut cpu), [(TABLE + 8, SECOND_FRAME >> 2 | 0xc7)]);
    for (address, value) in entries(&mut cpu) {
        assert_eq!(cpu.mem_read_u64(address), Ok(value));
    }
    let memory = memory(&cpu);
    assert_eq!(memory[FIRST_FRAME as usize + 0xffc..][..4], bytes[..4]);
    assert_eq!(memory[SECOND_FRAME as usize..][..4], bytes[4..]);
}

#[test]
fn a_zeroed_block_has_its_virtual_address() {
    // cbo.zero (x10)
    let mut cpu = translated(&[0x0045_200f]);
    write(&mut cpu, FIRST_FRAME + 0x7f8, VALUE);
    cpu.set_x(10, PAGES + 0x7f3);
    assert_eq!(cpu.step(), RiscVExit::Continue);
    assert_eq!(accesses(&mut cpu), [(true, PAGES + 0x7c0, vec![0; 64])]);
    assert_eq!(cpu.mem_read_u64(FIRST_FRAME + 0x7f8), Ok(0));
}

#[test]
fn a_frame_is_where_an_access_goes() {
    let frame = |cpu: &RiscVCpu, address| {
        let frame = cpu.find_frame(address)?;
        assert!(!frame.is_device);
        Some((frame.number, frame.reach))
    };
    let mut cpu = observed(&[]);
    // Machine mode does not translate addresses.
    assert_eq!(frame(&cpu, DATA), Some((DATA >> 12, Reach::Root)));
    cpu = translated(&[]);
    const GLOBAL: u64 = 1 << 5;
    const UPPER: u64 = 0xffff_ffc0_0000_0000;
    for (address, entry) in [
        // Pages of a user, without any rights but execution, and invalid ones.
        (TABLE + 8, SECOND_FRAME >> 2 | 0x17),
        (TABLE + 24, SECOND_FRAME >> 2 | 9),
        (TABLE + 32, SECOND_FRAME >> 2 | 6),
        // Pages of 2 MiB and of 1 GiB, and an entry in the wrong place.
        (MIDDLE + 8, 0x40_0000 >> 2 | 3),
        (MIDDLE + 16, 0x40_1000 >> 2 | 3),
        (ROOT + 16, 0x8000_0000 >> 2 | 3),
        // All below this entry is global.
        (ROOT + 256 * 8, MIDDLE >> 2 | GLOBAL | 1),
        (MIDDLE + 24, 0x60_0000 >> 2 | GLOBAL | 3),
    ] {
        write(&mut cpu, address, entry);
    }
    let before = memory(&cpu);
    cpu.access_log().clear();
    for (address, expected) in [
        (PAGES + 0x123, Some((FIRST_FRAME, Reach::Root))),
        (PAGES + 0x1ff8, Some((SECOND_FRAME, Reach::Root))),
        (PAGES + 0x3000, Some((SECOND_FRAME, Reach::Root))),
        (PAGES + 0x4000, None),
        (PAGES + 0x5000, None),
        (PAGES + 0x21_2345, Some((0x41_2000, Reach::Root))),
        (PAGES + 0x40_0000, None),
        (PAGES + 0x60_1000, Some((0x60_1000, Reach::Everywhere))),
        (0x8123_4567, Some((0x8123_4000, Reach::Root))),
        (0xc000_0000, None),
        (UPPER + 0x1000, Some((SECOND_FRAME, Reach::Everywhere))),
        (UPPER ^ 1 << 63, None),
    ] {
        let expected = expected.map(|(frame, reach)| (frame >> 12, reach));
        assert_eq!(frame(&cpu, address), expected, "{address:#x}");
    }
    assert_eq!(memory(&cpu), before);
    assert!(cpu.access_log().is_empty());
}

#[test]
fn the_log_tells_which_translations_go() {
    let page = Flush::Page(DATA);
    for (name, instruction, flush) in [
        ("sfence.vma", 0x1200_0073, Flush::All),
        ("sfence.vma x10", 0x1205_0073, page),
        ("sfence.vma x0, x11", 0x12b0_0073, Flush::Private),
        ("sfence.vma x10, x11", 0x12b5_0073, page),
        ("sinval.vma x10, x11", 0x16b5_0073, page),
        ("hfence.gvma x10, x11", 0x62b5_0073, Flush::All),
    ] {
        let mut cpu = observed(&[instruction]);
        assert_eq!(cpu.step(), RiscVExit::Continue, "{name}");
        assert_eq!(cpu.access_log().flushes(), [flush], "{name}");
        assert!(accesses(&mut cpu).is_empty(), "{name}");
    }
}

/// Machine mode can use the page tables for its data without a fence.
#[test]
fn the_log_tells_when_data_has_other_tables() {
    let all = [Flush::All].as_slice();
    let code = [
        ("csrs mstatus, x7", 0x3003_a073, all),
        ("ld x5, 0(x6)", 0x0003_3283, &[]),
        ("csrc mstatus, x7", 0x3003_b073, all),
        ("csrs mstatus, x7", 0x3003_a073, all),
        ("csrw satp, x0", 0x1800_1073, all),
        ("csrc mstatus, x7", 0x3003_b073, &[]),
    ];
    let mut cpu = translated(&code.map(|instruction| instruction.1));
    cpu.set_privilege(Priv::Machine);
    cpu.set_pc(CODE);
    // MPP selects supervisor mode.
    cpu.csr_write(Csr::Mstatus as u16, 1 << 11).unwrap();
    cpu.set_x(6, PAGES + 8);
    cpu.set_x(7, MPRV);
    write(&mut cpu, FIRST_FRAME + 8, VALUE);
    for (name, _, flushes) in code {
        cpu.access_log().clear();
        assert_eq!(cpu.step(), RiscVExit::Continue, "{name}");
        assert_eq!(cpu.access_log().flushes(), flushes, "{name}");
        assert_eq!(cpu.domain().tables, None);
        let is_translated =
            cpu.csr_read(Csr::Mstatus as u16).unwrap() & MPRV != 0 && cpu.csr_read(SATP) != Ok(0);
        let frame = cpu.find_frame(PAGES + 8).unwrap().number;
        let expected = if is_translated { FIRST_FRAME } else { PAGES };
        assert_eq!(frame, expected >> 12, "{name}");
    }
    assert_eq!(cpu.x(5), VALUE);
}
