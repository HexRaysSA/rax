//! User-mode programs access the regions of their engine through host pointers.
//! Each change of the regions between two runs has to reach the next one.
use super::*;
use crate::arch::RAX_MODE_THUMB;
use rax_engine::vm::memory::FlatTranslation;
use rax_engine::vm::memory::vm::{Bytes, GuestAddress, GuestMemory, GuestMemoryMmap};
use std::sync::Arc;

/// The first and the last page of the accessed region.
const DATA: u64 = 0x5_0000;
const LAST: u64 = DATA + 0x1000;
const END: u64 = DATA + 0x2000;
const ROUNDS: u64 = 5_000;
/// Instructions of a round, of which the first loads and the third stores.
const LENGTH: u64 = 5;

/// A loop that increments a 32-bit counter in memory.
struct Counter {
    arch: RaxArch,
    mode: u32,
    /// The registers with the address and with the remaining rounds.
    address: i32,
    rounds: i32,
    program: &'static [u8],
    /// Position of the store in the program.
    store: u64,
}

const COUNTERS: &[Counter] = &[
    Counter {
        arch: RaxArch::X86,
        mode: RAX_MODE_64,
        address: 0x0103,
        rounds: 0x0102,
        // loop: mov eax, [rbx]; add eax, 1; mov [rbx], eax; sub edx, 1;
        // jne loop
        program: &[
            0x8b, 0x03, 0x83, 0xc0, 0x01, 0x89, 0x03, 0x83, 0xea, 0x01, 0x75, 0xf4,
        ],
        store: 5,
    },
    Counter {
        arch: RaxArch::Arm,
        mode: 0,
        address: 0x0101,
        rounds: 0x0102,
        // loop: ldr r0, [r1]; add r0, r0, #1; str r0, [r1];
        // subs r2, r2, #1; bne loop
        program: &[
            0x00, 0x00, 0x91, 0xe5, 0x01, 0x00, 0x80, 0xe2, 0x00, 0x00, 0x81, 0xe5, 0x01, 0x20,
            0x52, 0xe2, 0xfa, 0xff, 0xff, 0x1a,
        ],
        store: 8,
    },
    Counter {
        arch: RaxArch::Arm,
        mode: RAX_MODE_THUMB,
        address: 0x0101,
        rounds: 0x0102,
        // loop: ldr r0, [r1]; adds r0, #1; str r0, [r1]; subs r2, #1; bne loop
        program: &[0x08, 0x68, 0x01, 0x30, 0x08, 0x60, 0x01, 0x3a, 0xfa, 0xd1],
        store: 4,
    },
    Counter {
        arch: RaxArch::Arm64,
        mode: 0,
        address: 0x0101,
        rounds: 0x0102,
        // loop: ldr w0, [x1]; add w0, w0, #1; str w0, [x1]; subs x2, x2, #1;
        // b.ne loop
        program: &[
            0x20, 0x00, 0x40, 0xb9, 0x00, 0x04, 0x00, 0x11, 0x20, 0x00, 0x00, 0xb9, 0x42, 0x04,
            0x00, 0xf1, 0x81, 0xff, 0xff, 0x54,
        ],
        store: 8,
    },
    Counter {
        arch: RaxArch::Riscv64,
        mode: 0,
        address: 0x010b,
        rounds: 0x010c,
        // loop: lw a0, 0(a1); addi a0, a0, 1; sw a0, 0(a1); addi a2, a2, -1;
        // bnez a2, loop
        program: &[
            0x03, 0xa5, 0x05, 0x00, 0x13, 0x05, 0x15, 0x00, 0x23, 0xa0, 0xa5, 0x00, 0x13, 0x06,
            0xf6, 0xff, 0xe3, 0x18, 0x06, 0xfe,
        ],
        store: 8,
    },
];

impl Counter {
    fn open(&self) -> User {
        let user = User::open(self.arch, self.mode);
        user.code(self.program);
        map(&user);
        user
    }

    /// Run `ROUNDS` rounds with the counter at `address`.
    fn run(&self, user: &User, address: u64) -> RaxStatus {
        user.set(self.address, address);
        user.set(self.rounds, ROUNDS);
        rax_emu_start(user.0, BASE, BASE + self.program.len() as u64, 0, 0)
    }

    fn complete(&self, user: &User, address: u64) {
        assert_eq!(self.run(user, address), RaxStatus::Ok, "{self:?}");
        let exit = user.exit();
        assert_eq!(
            (exit.reason, exit.value),
            (RAX_STOP_UNTIL, LENGTH * ROUNDS),
            "{self:?}"
        );
    }

    /// Run into a fault in the first round.
    fn fail(&self, user: &User, address: u64, kind: u32, access: u32, fault: u64) {
        assert_eq!(self.run(user, address), RaxStatus::Fault, "{self:?}");
        let record = user.fault();
        assert_eq!(
            (record.kind, record.access, record.address),
            (kind, access, fault),
            "{self:?}"
        );
        let position = match access {
            RAX_FAULT_ACCESS_READ => 0,
            _ => self.store,
        };
        assert_eq!(user.pc(), BASE + position, "{self:?}");
        assert_eq!(user.reg(self.rounds), ROUNDS, "{self:?}");
    }
}

impl std::fmt::Debug for Counter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?} mode {:#x}", self.arch, self.mode)
    }
}

fn map(user: &User) {
    let permissions = RAX_PROT_READ | RAX_PROT_WRITE;
    let status = rax_mem_map(user.0, DATA, END - DATA, permissions);
    assert_eq!(status, RaxStatus::Ok);
}

fn counter(user: &User, address: u64) -> u64 {
    let mut bytes = [0; 4];
    let status = rax_mem_read(user.0, address, bytes.as_mut_ptr(), 4);
    assert_eq!(status, RaxStatus::Ok);
    u64::from(u32::from_le_bytes(bytes))
}

#[test]
fn a_changed_permission_applies_to_the_next_access() {
    for program in COUNTERS {
        let user = program.open();
        let protect = |address, permissions| {
            let status = rax_mem_protect(user.0, address, 0x1000, permissions);
            assert_eq!(status, RaxStatus::Ok);
        };
        let address = DATA + 0x20;
        program.complete(&user, address);
        for round in 1..4 {
            assert_eq!(counter(&user, address), round * ROUNDS, "{program:?}");
            protect(DATA, RAX_PROT_READ);
            let kind = RAX_FAULT_PERMISSION;
            program.fail(&user, address, kind, RAX_FAULT_ACCESS_WRITE, address);
            // The other page of the former region keeps its permission.
            program.complete(&user, LAST + 0x20);
            protect(DATA, RAX_PROT_WRITE);
            program.fail(&user, address, kind, RAX_FAULT_ACCESS_READ, address);
            protect(DATA, RAX_PROT_READ | RAX_PROT_WRITE);
            assert_eq!(counter(&user, address), round * ROUNDS, "{program:?}");
            program.complete(&user, address);
        }
        assert_eq!(counter(&user, LAST + 0x20), 3 * ROUNDS, "{program:?}");
    }
}

#[test]
fn a_replaced_region_is_used_at_once() {
    for program in COUNTERS {
        let user = program.open();
        let address = LAST + 0x40;
        for _ in 0..3 {
            program.complete(&user, address);
            assert_eq!(counter(&user, address), ROUNDS, "{program:?}");
            let status = rax_mem_unmap(user.0, DATA, END - DATA);
            assert_eq!(status, RaxStatus::Ok);
            let kind = RAX_FAULT_UNMAPPED;
            program.fail(&user, address, kind, RAX_FAULT_ACCESS_READ, address);
            map(&user);
            assert_eq!(counter(&user, address), 0, "{program:?}");
        }
    }
}

#[test]
fn an_access_across_the_end_of_a_region_faults_behind_it() {
    for program in COUNTERS {
        let user = program.open();
        // The pages of the region are contiguous.
        program.complete(&user, LAST - 2);
        program.complete(&user, END - 4);
        assert_eq!(counter(&user, LAST - 2), ROUNDS, "{program:?}");
        let kind = RAX_FAULT_UNMAPPED;
        program.fail(&user, END - 2, kind, RAX_FAULT_ACCESS_READ, END);
        assert_eq!(counter(&user, END - 4), ROUNDS, "{program:?}");
    }
}

#[test]
fn a_host_pointer_needs_permission_for_a_whole_page() {
    let memory = |byte: u8| {
        let ranges = [(GuestAddress(0x1000), 0x6000)];
        let memory = Arc::new(GuestMemoryMmap::from_ranges(&ranges).unwrap());
        memory
            .write_slice(&[byte; 0x6000], GuestAddress(0x1000))
            .unwrap();
        memory
    };
    let first = memory(1);
    let regions = vec![
        (0x5000, 0x800, RAX_PROT_ALL),
        (0x1000, 0x1000, RAX_PROT_ALL),
        (0x2000, 0x2000, RAX_PROT_READ),
        (0x4000, 0x1000, RAX_PROT_WRITE),
    ];
    let translation = RegionTranslation::new(regions, first.clone());
    for (page, loads, stores) in [
        (0x0000, false, false),
        (0x1000, true, true),
        (0x1800, false, false),
        (0x2000, true, false),
        (0x3000, true, false),
        (0x4000, false, false),
        (0x5000, false, false),
        (0x6000, false, false),
    ] {
        for (write, expected) in [(false, loads), (true, stores)] {
            let expected = expected.then(|| {
                let host = first.get_host_address(GuestAddress(page));
                host.unwrap()
            });
            let pointer = translation.jit_ram_page_host_ptr(page, write);
            assert_eq!(pointer, expected, "{page:#x} write={write}");
        }
    }
    let second = memory(2);
    translation.set(vec![(0x1000, 0x6000, RAX_PROT_ALL)], second);
    let host = translation.jit_ram_page_host_ptr(0x6000, true).unwrap();
    // SAFETY: the pointer is to a page of `second`, which the translation keeps.
    assert_eq!(unsafe { host.read() }, 2);
}
