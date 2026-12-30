//! Comparison of native regions with the interpreter on a board.

use std::collections::BTreeMap;
use std::sync::Arc;

use rax_contracts::{RetirementRun, StopRanges, budget};
use rax_core::Result;
use rax_memory::reservations;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap, GuestRegionMmap, MmapRegion};

use super::native::NativeBoard;

/// Exception vectors at 0 and a loop of accesses that cross a page. The last
/// one reaches a page that is not mapped.
pub(super) const ACROSS_PAGES: [u32; 18] = [
    0xeaff_fffe, // stop: b stop
    0xeaff_fffd, // b stop
    0xeaff_fffc, // b stop
    0xeaff_fffb, // b stop
    0xee16_cf10, // dabt: mrc p15, 0, r12, c6, c0, 0 (DFAR)
    0xeaff_fff9, // b stop
    0xeaff_fff8, // b stop
    0xeaff_fff7, // b stop
    0xe598_1000, // main: ldr r1, [r8]
    0xe081_90e9, // add r9, r1, r9, ror #1
    0xe58a_9000, // str r9, [r10]
    0xe1db_10b0, // ldrh r1, [r11]
    0xe081_90e9, // add r9, r1, r9, ror #1
    0xe257_7001, // subs r7, r7, #1
    0x1aff_fff8, // bne main
    0xe288_8a01, // add r8, r8, #0x1000
    0xe598_1000, // ldr r1, [r8]
    0xeaff_ffed, // b stop
];

/// A board with native code and one without, in the same state.
///
/// [`run`](Self::run) compares the results and the whole machine state after
/// each budget. The state includes the timers and the interrupt controllers,
/// so an instruction at the wrong device time shows up as a difference.
pub(super) struct Pair<B> {
    pub(super) native: B,
    pub(super) interpreted: B,
    memories: [Arc<GuestMemoryMmap>; 2],
    ram_base: u64,
    ram_size: usize,
    /// Clears the diagnostic records of a board before a comparison.
    clear_records: fn(&mut B),
}

fn memory(base: u64, size: usize) -> Arc<GuestMemoryMmap> {
    let mapping = MmapRegion::new(size).unwrap();
    let region = GuestRegionMmap::new(mapping, GuestAddress(base)).unwrap();
    Arc::new(GuestMemoryMmap::from_regions(vec![region]).unwrap())
}

/// The checkpoint of a board without the size of the last instruction that the
/// interpreter ran, which each of its instructions sets before its use.
fn context<B: NativeBoard>(board: &mut B) -> Vec<u8> {
    board.cpu().instruction_size = 4;
    board.capture_backend_context().unwrap().unwrap().data
}

impl<B: NativeBoard> Pair<B> {
    /// Builds both boards around `ram_size` bytes of RAM at `ram_base`.
    pub(super) fn new(
        ram_base: u32,
        ram_size: usize,
        build: impl Fn(Arc<GuestMemoryMmap>) -> B,
    ) -> Self {
        let ram_base = u64::from(ram_base);
        let memories = [memory(ram_base, ram_size), memory(ram_base, ram_size)];
        let mut native = build(memories[0].clone());
        native.native().force();
        let mut interpreted = build(memories[1].clone());
        interpreted.native().set_allowed(false);
        Pair {
            native,
            interpreted,
            memories,
            ram_base,
            ram_size,
            clear_records: |_| {},
        }
    }

    /// Calls `clear_records` for both boards before each comparison. It
    /// clears what the interpreter records for diagnostics only.
    pub(super) fn ignoring_records(mut self, clear_records: fn(&mut B)) -> Self {
        self.clear_records = clear_records;
        self
    }

    pub(super) fn each(&mut self, mut action: impl FnMut(&mut B)) {
        action(&mut self.native);
        action(&mut self.interpreted);
    }

    /// Stores to RAM as a device does.
    pub(super) fn store(&self, address: u32, bytes: &[u8]) {
        for memory in &self.memories {
            reservations::write(memory, u64::from(address), bytes).unwrap();
        }
    }

    pub(super) fn store_words(&self, address: u32, words: &[u32]) {
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        self.store(address, &bytes);
    }

    /// Stores to RAM without a report, as the restoration of a snapshot does.
    pub(super) fn store_silently(&self, address: u32, bytes: &[u8]) {
        for memory in &self.memories {
            memory
                .write_slice(bytes, GuestAddress(u64::from(address)))
                .unwrap();
        }
    }

    fn ram(&self, memory: usize) -> Vec<u8> {
        let mut bytes = vec![0; self.ram_size];
        self.memories[memory]
            .read_slice(&mut bytes, GuestAddress(self.ram_base))
            .unwrap();
        bytes
    }

    /// Runs `budget` on both boards, compares them and returns the number of
    /// retired instructions and the reason why the run stopped.
    pub(super) fn run(&mut self, budget: u64) -> (u64, String) {
        self.run_with(|board| board.run_retirement_budget(budget))
    }

    /// Does what [`run`](Self::run) does with a run of the caller.
    pub(super) fn run_with(
        &mut self,
        run: impl Fn(&mut B) -> Result<RetirementRun>,
    ) -> (u64, String) {
        let native = run(&mut self.native).unwrap();
        let interpreted = run(&mut self.interpreted).unwrap();
        self.compare(native, interpreted)
    }

    /// Compares the results of a run on both boards, and the boards.
    fn compare(&mut self, native: RetirementRun, interpreted: RetirementRun) -> (u64, String) {
        let result = (native.retired, format!("{:?}", native.stop));
        assert_eq!(
            result,
            (interpreted.retired, format!("{:?}", interpreted.stop))
        );
        let native = self.native.cpu();
        let interpreted = self.interpreted.cpu();
        assert_eq!(native.regs, interpreted.regs);
        assert_eq!(native.cpsr.to_u32(), interpreted.cpsr.to_u32());
        assert_eq!(
            self.native.instruction_count(),
            self.interpreted.instruction_count()
        );
        self.each(self.clear_records);
        assert!(context(&mut self.native) == context(&mut self.interpreted));
        assert!(self.ram(0) == self.ram(1));
        result
    }

    /// Runs `total` instructions in budgets of `quantum`.
    pub(super) fn run_total(&mut self, total: u64, quantum: u64) {
        let mut retired = 0;
        while retired < total {
            retired += self.run(quantum.min(total - retired)).0;
        }
    }

    /// Runs a program that is at address 0 and has an interrupt handler, a loop
    /// and an SVC behind the loop. Runs end in front of the first two
    /// instructions of the handler and of the SVC, and in front of one in the
    /// loop if `is_in_loop`. The other board runs each instruction on its own.
    pub(super) fn check_stops(&mut self, program: &[u32], quantum: u64, is_in_loop: bool) {
        const TOTAL: u64 = 90_000;
        let at = |word: u32| {
            let index = program.iter().position(|&other| other == word);
            4 * index.unwrap() as u64
        };
        let handler = at(0xe24e_e004); // sub lr, lr, #4
        let behind_loop = at(0xef00_0000); // svc #0
        let in_loop = at(0xe92d_0228); // push {r3, r5, r9}
        let mut ranges = vec![(handler, handler + 4), (behind_loop, behind_loop)];
        ranges.extend(is_in_loop.then_some((in_loop, in_loop)));
        let stops = Arc::new(StopRanges::new(ranges));
        let mut retired = 0;
        let mut reached = BTreeMap::new();
        while retired < TOTAL {
            let budget = quantum.min(TOTAL - retired);
            let native = self.native.run_retirement_budget_until(budget, &stops);
            let interpreted = budget::run_until(&mut self.interpreted, budget, &stops);
            retired += self.compare(native.unwrap(), interpreted.unwrap()).0;
            *reached.entry(self.native.code_address()).or_insert(0u32) += 1;
        }
        let count = |address| reached.get(&address).copied().unwrap_or(0);
        assert!(count(handler) > 30, "{} interrupts", count(handler));
        assert_eq!(count(handler), count(handler + 4));
        assert!(count(behind_loop) > 0);
        assert_eq!(count(in_loop) > 1000, is_in_loop, "{}", count(in_loop));
    }

    pub(super) fn native_instructions(&mut self) -> u64 {
        assert_eq!(self.interpreted.native().native_instructions(), 0);
        self.native.native().native_instructions()
    }

    pub(super) fn assert_ran_natively(&mut self) {
        assert!(self.native_instructions() > 0);
    }

    pub(super) fn assert_mostly_native(&mut self) {
        self.assert_native_share(50);
    }

    /// Runs [`ACROSS_PAGES`] on boards that have it at the start of RAM and
    /// translate address 0 to it with the first-level table at `table`. The
    /// two pages of its data are apart in RAM, and a third one is not mapped.
    pub(super) fn check_accesses_across_pages(&mut self, table: u32) {
        const ROUNDS: usize = 200;
        const PAGES: u32 = 0x0010_0000;
        /// A small page that all modes may read and write.
        const SMALL_PAGE: u32 = 0x32;
        let ram = self.ram_base as u32;
        let page_table = ram + 0x8000;
        let physical = [ram + 0xa000, ram + 0xc000];
        self.store_words(table + (PAGES >> 20) * 4, &[page_table | 1]);
        self.store_words(page_table, &physical.map(|page| page | SMALL_PAGE));
        // What the end of the first page and the start of the second one have,
        // and other bytes behind the first one.
        let mut bytes: Vec<u8> = (1..=8).map(|byte| 0x1f * byte).collect();
        self.store(physical[0] + 0xffc, &bytes[..4]);
        self.store(physical[1], &bytes[4..]);
        self.store(physical[0] + 0x1000, &[0x55; 4]);
        self.each(|board| {
            let cpu = board.cpu();
            cpu.regs[7] = ROUNDS as u32;
            cpu.regs[8] = PAGES + 0xffe;
            cpu.regs[9] = 0;
            cpu.regs[10] = PAGES + 0xffd;
            cpu.regs[11] = PAGES + 0xfff;
            cpu.regs[15] = 0x20;
        });
        self.run_total(ROUNDS as u64 * 8 + 10, 1000);

        let mut mix = 0u32;
        for _ in 0..ROUNDS {
            let word = u32::from_le_bytes(bytes[2..6].try_into().unwrap());
            mix = mix.rotate_right(1).wrapping_add(word);
            bytes[1..5].copy_from_slice(&mix.to_le_bytes());
            let halfword = u16::from_le_bytes(bytes[3..5].try_into().unwrap());
            mix = mix.rotate_right(1).wrapping_add(halfword.into());
        }
        let cpu = self.native.cpu();
        assert_eq!(cpu.regs[9], mix);
        // The address in the page that faults, and a translation fault.
        assert_eq!(cpu.regs[12], PAGES + 0x2000);
        assert_eq!(cpu.cp15.dfsr & 0xf, 7);
        let stats = self.native.native().stats();
        if stats.verified_instructions != 0 {
            // The interpreter runs these accesses while it is compared.
            return;
        }
        assert!(stats.system > ROUNDS as u64, "{stats:?}");
        // The last access faults.
        assert!(stats.callouts <= 1, "{stats:?}");
        self.assert_native_share(90);
    }

    /// Checks that more than `percent` of the instructions ran natively.
    pub(super) fn assert_native_share(&mut self, percent: u64) {
        let native = self.native_instructions();
        let total = self.native.instruction_count();
        assert!(
            native * 100 > total * percent,
            "{native} of {total} ran natively"
        );
    }
}
