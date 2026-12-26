//! Comparison of native regions with the interpreter on a board.

use std::sync::Arc;

use rax_contracts::RetirementRun;
use rax_core::Result;
use rax_memory::reservations;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap, GuestRegionMmap, MmapRegion};

use super::native::NativeBoard;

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
