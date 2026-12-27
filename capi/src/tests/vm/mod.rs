//! Programs on several vCPUs of one `rax_vm`, for the cores of every
//! architecture.
use super::*;
use crate::vm::{
    RAX_THREADING_DETERMINISTIC, RAX_THREADING_PARALLEL, RaxVm, RaxVmConfig, rax_vm_close,
    rax_vm_mem_read, rax_vm_mem_write, rax_vm_open, rax_vm_run, rax_vm_vcpu_last_exit,
    rax_vm_vcpu_reg_read_u64, rax_vm_vcpu_reg_write_u64,
};

mod arm;
mod arm64;
mod cortex_m;
mod exceptions;
mod hexagon;
mod host_writes;
mod loops;
mod mixed_stores;
mod riscv;
mod x86;

/// The program counter of Arm and RISC-V vCPUs. `Guest::pc` knows all.
const PC: i32 = 0x0011;

const CODE: u64 = 0x1000;
const COUNTER: u64 = 0x4000;
/// Holds an increment for each vCPU, followed by its last sum.
const PRIVATE: u64 = 0x5000;
const MEMORY: u64 = 0x2_0000;
const VCPUS: u32 = 3;
/// Microseconds after which a program that hangs fails its test. Without native
/// code and optimization, some programs take more than a minute on a busy host.
const TIMEOUT: u64 = 600_000_000;

/// The mode of the vCPUs, and how its programs end.
#[derive(Debug)]
struct Guest {
    arch: RaxArch,
    mode: u32,
    /// The instruction that ends a program.
    end: u32,
    /// The `RAX_STOP_*` reason of that instruction.
    reason: i32,
}

impl Guest {
    fn pc(&self) -> i32 {
        match self.arch {
            RaxArch::X86 => RIP,
            RaxArch::Hexagon => 0x0309,
            _ => PC,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Setup {
    guest: &'static Guest,
    threading_mode: u32,
}

impl Setup {
    /// Each guest with vCPUs that take turns and that run in parallel.
    fn all(guests: &'static [Guest]) -> impl Iterator<Item = Self> {
        guests.iter().flat_map(|guest| {
            [RAX_THREADING_DETERMINISTIC, RAX_THREADING_PARALLEL].map(|threading_mode| Self {
                guest,
                threading_mode,
            })
        })
    }
}

struct Vm {
    handle: *mut RaxVm,
    setup: Setup,
}

impl Drop for Vm {
    fn drop(&mut self) {
        rax_vm_close(self.handle);
    }
}

impl Vm {
    fn open(setup: Setup) -> Self {
        let config = RaxVmConfig {
            size: core::mem::size_of::<RaxVmConfig>() as u32,
            arch: setup.guest.arch as i32,
            mode: setup.guest.mode,
            vcpu_count: VCPUS,
            mem_base: 0,
            mem_size: MEMORY,
            mem_perms: RAX_PROT_ALL,
            flags: 0,
            threading_mode: setup.threading_mode,
            _reserved: 0,
            riscv_ext: 0,
        };
        let mut handle = ptr::null_mut();
        assert_eq!(rax_vm_open(&config, &mut handle), RaxStatus::Ok);
        Self { handle, setup }
    }

    /// Writes `program` and an instruction that ends it.
    fn load(&self, address: u64, program: &[u32]) {
        self.write(address, program);
        self.write(address + 4 * program.len() as u64, &[self.setup.guest.end]);
    }

    /// Runs every vCPU to the end of its program.
    fn finish(&self) {
        let setup = self.setup;
        assert_eq!(rax_vm_run(self.handle, 0, TIMEOUT), RaxStatus::Ok);
        for id in 0..VCPUS {
            let exit = self.exit(id);
            assert_eq!(exit.reason, setup.guest.reason, "{setup:?} vCPU {id}");
        }
    }

    /// Runs every vCPU for `count` instructions.
    fn advance(&self, count: u64) {
        assert_eq!(rax_vm_run(self.handle, count, TIMEOUT), RaxStatus::Ok);
        for id in 0..VCPUS {
            let exit = self.exit(id);
            assert_eq!(
                (exit.reason, exit.value, exit.address),
                (
                    RAX_STOP_COUNT,
                    count,
                    self.register(id, self.setup.guest.pc())
                ),
                "{:?} vCPU {id}",
                self.setup
            );
        }
    }

    fn set(&self, id: u32, registers: &[(i32, u64)]) {
        for &(register, value) in registers {
            let status = rax_vm_vcpu_reg_write_u64(self.handle, id, register, value);
            assert_eq!(status, RaxStatus::Ok);
        }
    }

    fn write(&self, address: u64, words: &[u32]) {
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        assert_eq!(
            rax_vm_mem_write(self.handle, address, bytes.as_ptr().cast(), bytes.len()),
            RaxStatus::Ok
        );
    }

    fn word(&self, address: u64) -> u32 {
        let mut bytes = [0; 4];
        assert_eq!(
            rax_vm_mem_read(self.handle, address, bytes.as_mut_ptr().cast(), 4),
            RaxStatus::Ok
        );
        u32::from_le_bytes(bytes)
    }

    fn register(&self, id: u32, register: i32) -> u64 {
        let mut value = 0;
        assert_eq!(
            rax_vm_vcpu_reg_read_u64(self.handle, id, register, &mut value),
            RaxStatus::Ok
        );
        value
    }

    fn exit(&self, id: u32) -> ExitInfo {
        let mut exit = ExitInfo::none();
        let status = rax_vm_vcpu_last_exit(self.handle, id, &mut exit);
        assert_eq!(status, RaxStatus::Ok);
        exit
    }
}

/// A program in which every vCPU adds one to the shared counter and its own
/// increment to a private sum in each round.
struct Counting {
    program: &'static [u32],
    /// Instructions of a round whose exclusive store succeeds at once.
    round: u64,
    /// Instructions that a failed exclusive store repeats.
    retry: u64,
}

impl Counting {
    /// Checks the counters and that every instruction was counted. `prepare`
    /// sets the registers of a vCPU for the number of rounds, given the
    /// address of its increment.
    fn check(&self, setup: Setup, prepare: impl Fn(&Vm, u32, u64, u32)) {
        const ROUNDS: u32 = 2_000;
        const PART: u64 = 1_003;
        const PARTS: u64 = 3;
        let vm = Vm::open(setup);
        vm.load(CODE, self.program);
        let private = |id: u32| PRIVATE + 8 * u64::from(id);
        for id in 0..VCPUS {
            vm.write(private(id), &[id + 1]);
            prepare(&vm, id, private(id), ROUNDS);
            vm.set(id, &[(setup.guest.pc(), CODE)]);
        }
        // Each part ends inside a round and inside a slice.
        for _ in 0..PARTS {
            vm.advance(PART);
        }
        vm.finish();
        for id in 0..VCPUS {
            let total = vm.exit(id).value + PARTS * PART;
            let least = u64::from(ROUNDS) * self.round + 1;
            assert!(total >= least, "{setup:?} vCPU {id}: {total}");
            let repeated = total - least;
            assert_eq!(repeated % self.retry, 0, "{setup:?} vCPU {id}: {total}");
            let sum = vm.word(private(id) + 4);
            assert_eq!(sum, (id + 1) * ROUNDS, "{setup:?} vCPU {id}");
        }
        assert_eq!(vm.word(COUNTER), VCPUS * ROUNDS, "{setup:?}");
    }
}

/// One vCPU replaces an instruction and announces the new version. Another
/// waits for the announcement in a loop that never leaves native code. After
/// its instruction barrier it has to execute the new instruction, although it
/// has compiled the old one.
struct Patching {
    /// Waits for each version and calls the function 64 times.
    reader: &'static [u32],
    /// Writes each version and waits until the reader is done with it.
    writer: &'static [u32],
    /// Returns its version. The first instruction is replaced.
    function: [u32; 2],
}

impl Patching {
    const VERSIONS: u32 = 200;
    const FUNCTION_CODE: u64 = CODE + 0x1000;

    /// `prepare` sets the registers of a vCPU. The reader counts its calls of
    /// an old version in `errors`.
    fn check(&self, setup: Setup, errors: i32, prepare: impl Fn(&Vm, u32)) {
        const WRITER_CODE: u64 = CODE + 0x100;
        const IDLE_CODE: u64 = CODE + 0x200;
        let vm = Vm::open(setup);
        vm.load(CODE, self.reader);
        vm.load(WRITER_CODE, self.writer);
        vm.load(IDLE_CODE, &[]);
        vm.write(Self::FUNCTION_CODE, &self.function);
        for (id, entry) in (0..VCPUS).zip([CODE, WRITER_CODE, IDLE_CODE]) {
            prepare(&vm, id);
            vm.set(id, &[(setup.guest.pc(), entry)]);
        }
        vm.finish();
        assert_eq!(vm.word(COUNTER), Self::VERSIONS - 1, "{setup:?}");
        assert_eq!(vm.word(COUNTER + 4), Self::VERSIONS - 1, "{setup:?}");
        assert_eq!(vm.register(0, errors), 0, "{setup:?}");
    }
}
