//! CPUs that share a memory with allocation tags. Native code loads, stores and
//! compares the tags itself, so that all CPUs see the same ones in the order that the
//! barriers and ordered accesses of the guest ask for.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use super::tags::{
    GRANULE, Route, TAG_SHIFT, TOP_BYTE_IGNORED, TagStore, share_tags, tagging_setup,
};
use super::*;
use rax_model_arm::common::memory::{MemResult, MmioHandler};

/// The granule that both CPUs access.
const DATA: u64 = USER_DATA + 0x140;
const LDR_X9: u32 = 0xf940_0029; // ldr x9, [x1]
const STR_X10: u32 = 0xf900_002a; // str x10, [x1]
const STG_X1: u32 = 0xd920_0821; // stg x1, [x1]
const LDXR_X9: u32 = 0xc85f_7c29; // ldxr x9, [x1]
const STXR_X12: u32 = 0xc80b_7c2c; // stxr w11, x12, [x1]
const DMB_ISH: u32 = 0xd503_3bbf;
const DMB_ISHLD: u32 = 0xd503_39bf;

#[derive(Debug)]
#[repr(align(4096))]
struct Page([AtomicU64; 512]);

/// The RAM of a cluster, as one of its CPUs accesses it.
#[derive(Clone, Debug)]
struct SharedRam {
    pages: Arc<[Page]>,
    /// The granule that each CPU has loaded exclusively.
    reservations: Arc<Mutex<[Option<u64>; 2]>>,
    cpu: usize,
}

impl SharedRam {
    fn copy_of(memory: &dyn ArmMemory) -> Self {
        let word = |address| AtomicU64::new(memory.read_u64(address).unwrap());
        let page = |page: u64| Page(std::array::from_fn(|index| word(page + 8 * index as u64)));
        Self {
            pages: (0..RAM_BYTES as u64).step_by(4096).map(page).collect(),
            reservations: Arc::default(),
            cpu: 0,
        }
    }

    fn word(&self, address: u64) -> &AtomicU64 {
        &self.pages[(address >> 12) as usize].0[(address & 0xfff) as usize / 8]
    }
}

impl ArmMemory for SharedRam {
    fn read(&self, address: u64, bytes: &mut [u8]) -> MemResult<()> {
        if bytes.len() == 8 && address % 8 == 0 {
            let word = self.word(address).load(Ordering::SeqCst);
            bytes.copy_from_slice(&word.to_le_bytes());
            return Ok(());
        }
        for (address, byte) in (address..).zip(bytes) {
            let word = self.word(address).load(Ordering::SeqCst);
            *byte = word.to_le_bytes()[address as usize % 8];
        }
        Ok(())
    }

    fn write(&mut self, address: u64, bytes: &[u8]) -> MemResult<()> {
        for reservation in self.reservations.lock().unwrap().iter_mut() {
            reservation.take_if(|granule| *granule == address / GRANULE);
        }
        if let Ok(word) = bytes.try_into()
            && address % 8 == 0
        {
            let word = u64::from_le_bytes(word);
            self.word(address).store(word, Ordering::SeqCst);
            return Ok(());
        }
        for (address, &byte) in (address..).zip(bytes) {
            let replace = |word: u64| {
                let mut word = word.to_le_bytes();
                word[address as usize % 8] = byte;
                Some(u64::from_le_bytes(word))
            };
            self.word(address)
                .fetch_update(Ordering::SeqCst, Ordering::SeqCst, replace)
                .unwrap();
        }
        Ok(())
    }

    fn mark_exclusive(&mut self, address: u64, _size: u8) {
        self.reservations.lock().unwrap()[self.cpu] = Some(address / GRANULE);
    }

    fn check_exclusive(&mut self, address: u64, _size: u8) -> bool {
        let reservation = self.reservations.lock().unwrap()[self.cpu].take();
        reservation == Some(address / GRANULE)
    }

    fn clear_exclusive(&mut self) {
        self.reservations.lock().unwrap()[self.cpu] = None;
    }

    fn requires_alignment(&self) -> bool {
        false
    }

    fn jit_ram_snapshot(&self, address: u64, bytes: &mut [u8]) -> bool {
        self.read(address, bytes).is_ok()
    }

    fn jit_ram_page_host_ptr(&self, page: u64, _write: bool) -> Option<*mut u8> {
        Some(self.pages[(page >> 12) as usize].0.as_ptr() as *mut u8)
    }

    fn register_mmio(&mut self, _base: u64, _size: u64, _handler: Box<dyn MmioHandler>) {}

    fn unregister_mmio(&mut self, _base: u64) {}
}

/// Two CPUs of a cluster at EL1 for the parts of `program` at the indices `starts`,
/// which share their RAM and its tags. All accesses need the right tag.
fn sharing_cpus(program: &[u32], starts: [usize; 2]) -> ([AArch64Cpu; 2], Arc<TagStore>) {
    let tags = TagStore::new(BTreeMap::new());
    let coherency = Arc::new(Aarch64ClusterCoherency::new(2));
    let mut ram = None;
    let cpus = [0, 1].map(|id| {
        let start = starts[id];
        let mut cpu = tagging_setup().cpu(program, true);
        cpu.gic_cpu_id = id;
        cpu.bind_cluster_coherency(Arc::clone(&coherency));
        let ram = ram.get_or_insert_with(|| SharedRam::copy_of(cpu.memory.as_ref()));
        cpu.memory = Box::new(SharedRam {
            cpu: id,
            ..ram.clone()
        });
        share_tags(&mut cpu, &tags, true, Route::Inline);
        cpu.sysregs.el1.tcr |= TOP_BYTE_IGNORED;
        cpu.update_mmu_config();
        cpu.set_pc(CODE + 4 * start as u64);
        cpu
    });
    (cpus, tags)
}

/// One CPU gives a granule another tag and data and then sets a flag. The other one
/// waits for the flag and must find both.
#[test]
fn a_flag_publishes_the_tags_that_were_stored_before_it() {
    const ROUNDS: u64 = 500;
    const FLAG: u64 = OTHER_DATA + 0x80;
    const ANSWER: u64 = OTHER_DATA + 0x400;
    /// `add x10, x10, #1; addg x1, x1, #0, #1; cmp x10, x11; b.ne <start>` with the
    /// distance to the start of the loop.
    fn next_round(length: u32) -> [u32; 4] {
        let distance = (length + 3).wrapping_neg() & 0x7_ffff;
        let branch = 0x5400_0001 | distance << 5;
        [0x9100_054a, 0x9180_0421, 0xeb0b_015f, branch]
    }
    let stores = [
        [STG_X1, STR_X10],
        [0xd9a0_0821, STR_X10], // st2g x1, [x1]
        [0x6900_282a, NOP],     // stgp x10, x10, [x1]
    ];
    let flags = [
        // stlr x10, [x2] and ldar x5, [x2]
        ([0xc89f_fc4a, NOP], [0xc8df_fc45, NOP]),
        // str x10, [x2] and ldr x5, [x2]
        ([DMB_ISH, 0xf900_004a], [0xf940_0045, DMB_ISHLD]),
    ];
    for (store, (store_flag, load_flag)) in stores
        .into_iter()
        .flat_map(|store| flags.map(|flag| (store, flag)))
    {
        let context = format!("{store:08x?}, {store_flag:08x?}, {load_flag:08x?}");
        let mut program = [store, store_flag].concat();
        program.extend([
            0xc8df_fc85, // ldar x5, [x4]
            0xeb0a_00bf, // cmp x5, x10
            0x54ff_ffc1, // b.ne <the load of the answer>
        ]);
        program.extend(next_round(program.len() as u32));
        let writer_end = program.len();
        program.push(UDF);
        let reader = program.len();
        program.extend(load_flag);
        program.extend([
            0xeb0a_00bf, // cmp x5, x10
            0x54ff_ffa1, // b.ne <the load of the flag>
            LDR_X9,
            0xd960_006c, // ldg x12, [x3]
            0xeb0a_013f, // cmp x9, x10
            0x9a8d_05ad, // cinc x13, x13, ne
            0xeb01_019f, // cmp x12, x1
            0x9a8e_05ce, // cinc x14, x14, ne
            0xc89f_fc8a, // stlr x10, [x4]
        ]);
        program.extend(next_round((program.len() - reader) as u32));
        let ends = [writer_end, program.len()].map(|end| CODE + 4 * end as u64);

        let (mut cpus, tags) = sharing_cpus(&program, [0, reader]);
        for cpu in &mut cpus {
            cpu.set_x(1, DATA | 1 << TAG_SHIFT);
            cpu.set_x(2, FLAG);
            cpu.set_x(3, DATA);
            cpu.set_x(4, ANSWER);
            cpu.set_x(10, 1);
            cpu.set_x(11, ROUNDS + 1);
            // LDG only replaces the tag.
            cpu.set_x(12, DATA);
            cpu.set_x(13, 0);
            cpu.set_x(14, 0);
            cpu.memory.write_u64(PHYSICAL + FLAG, 0).unwrap();
            cpu.memory.write_u64(PHYSICAL + ANSWER, 0).unwrap();
        }
        let has_failed = AtomicBool::new(false);
        std::thread::scope(|scope| {
            for (cpu, end) in cpus.iter_mut().zip(ends) {
                let has_failed = &has_failed;
                scope.spawn(move || {
                    // Each CPU waits longer than one run of `run_until`.
                    while cpu.get_pc() != end && !has_failed.load(Ordering::Relaxed) {
                        compile_here(cpu);
                        cpu.jit.next_entry = NextEntry::At(cpu.get_pc());
                        cpu.step_system_accelerated(1 << 16).0.unwrap();
                        has_failed.fetch_or(took_exception(cpu), Ordering::Relaxed);
                    }
                });
            }
        });
        let [writer, reader] = &cpus;
        for (cpu, name) in [(writer, "writer"), (reader, "reader")] {
            let (far, round) = (cpu.sysregs.el1.far, cpu.get_x(10));
            let failed = took_exception(cpu);
            assert!(!failed, "{context}: {name}, round {round}, {far:#x}");
        }
        assert_eq!(reader.get_x(13), 0, "{context}: old data");
        assert_eq!(reader.get_x(14), 0, "{context}: old tags");
        // Each CPU starts with accesses that fill its TLB.
        let calls = tags.calls();
        assert!(calls < ROUNDS / 4, "{context}: {calls} calls for tags");
    }
}

/// A CPU keeps the page of a tag, but not the tag.
#[test]
fn a_cpu_compares_the_tag_that_another_one_has_stored() {
    const STORE_TAG: usize = 4;
    let program = [LDR_X9, UDF, STR_X10, UDF, STG_X1];
    for access in [0, 2] {
        let (mut cpus, tags) = sharing_cpus(&program, [access, STORE_TAG]);
        let run = |cpu: &mut AArch64Cpu, start: usize, tag: u64| {
            let start = CODE + 4 * start as u64;
            cpu.set_pc(start);
            cpu.set_x(1, DATA | tag << TAG_SHIFT);
            let calls = tags.calls();
            run_until(cpu, start + 4, "one instruction");
            (took_exception(cpu), tags.calls() - calls)
        };
        let [user, owner] = &mut cpus;
        // The code of each CPU removes the pages for stores from the TLB of the other.
        for _ in 0..2 {
            run(owner, STORE_TAG, 0);
            run(user, access, 0);
        }
        for tag in [0, 5, 6, 0xf] {
            let stored = run(owner, STORE_TAG, tag);
            assert_eq!(stored, (false, 0), "store of tag {tag}");
            assert_eq!(tags.tag(DATA), tag);
            assert_eq!(run(user, access, tag), (false, 0), "{access}: tag {tag}");
            let (failed, _) = run(user, access, tag ^ 1);
            assert!(failed, "{access}: tag {} is not {tag}", tag ^ 1);
        }
    }
}

/// A store through an address with a tag ends the reservation of another CPU like one
/// without a tag.
#[test]
fn a_store_with_a_tag_ends_the_reservation_of_another_cpu() {
    const STORE_EXCLUSIVE: usize = 2;
    const STORE: usize = 4;
    let program = [LDXR_X9, UDF, STXR_X12, UDF, STR_X10];
    let (mut cpus, tags) = sharing_cpus(&program, [0, STORE]);
    for cpu in &mut cpus {
        cpu.set_x(1, DATA | 7 << TAG_SHIFT);
    }
    tags.set_tag(DATA, 7);
    let [own, other] = &mut cpus;
    let run = |cpu: &mut AArch64Cpu, start: usize| {
        let start = CODE + 4 * start as u64;
        cpu.set_pc(start);
        run_until(cpu, start + 4, "one instruction");
        assert!(!took_exception(cpu), "{start:#x}");
    };
    // The other CPU has a cached translation for its stores before the reservation.
    for _ in 0..3 {
        run(other, STORE);
    }
    for (stores, value) in [(false, 1), (true, 2), (false, 3), (true, 2)] {
        own.set_x(12, 100 + value);
        other.set_x(10, value);
        let mut store_exclusively = || {
            run(own, 0);
            if stores {
                run(other, STORE);
            }
            run(own, STORE_EXCLUSIVE);
            own.get_x(11) == 0
        };
        // The host may clear its monitor at any time.
        let has_stored = (0..50).any(|_| store_exclusively());
        assert_eq!(has_stored, !stores, "value {value}");
        let expected = if stores { value } else { 100 + value };
        assert_eq!(own.memory.read_u64(PHYSICAL + DATA).unwrap(), expected);
    }
}
