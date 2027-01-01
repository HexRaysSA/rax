//! Switches between processes, and what each `TLBI` takes from them.

use super::exceptions::DEVICE_MEMORY;
use super::*;
use crate::aarch64::cpu::CoreCheckpoint;
use crate::aarch64::jit::interpreted::CalloutCause;
use crate::aarch64::jit::tests::walker::Random;

const LOAD_X9: u32 = 0xf940_0029; // ldr x9, [x1]
const LDTR_X9: u32 = 0xf840_0829; // ldtr x9, [x1]
const LDTR_X10: u32 = 0xf840_082a; // ldtr x10, [x1]
const WRITE_TTBR0_X2: u32 = 0xd518_2002; // msr ttbr0_el1, x2
const WRITE_TTBR0_X3: u32 = 0xd518_2003; // msr ttbr0_el1, x3
const WRITE_TTBR1_X4: u32 = 0xd518_2024; // msr ttbr1_el1, x4
const WRITE_TTBR1_X5: u32 = 0xd518_2025; // msr ttbr1_el1, x5
const ISB: u32 = 0xd503_3fdf;

const TLBI_VMALLE1: u32 = 0xd508_871f;
const TLBI_VAE1_X8: u32 = 0xd508_8728;
const TLBI_VAAE1_X8: u32 = 0xd508_8768;
const TLBI_ASIDE1_X8: u32 = 0xd508_8748;

const TCR_A1: u64 = 1 << 22;
const TCR_AS: u64 = 1 << 36;

/// The same pages in the half of `TTBR1`, which uses the first tables here.
pub(super) const KERNEL: u64 = 0xffff_0000_0000_0000;

/// Roots of the tables of three processes. Each has a level 3 table of its own.
pub(super) const FIRST: u64 = 0x1_0000;
pub(super) const SECOND: u64 = 0x6_0000;
const THIRD: u64 = 0x6_4000;
pub(super) const ASID: u32 = 48;

/// What `OTHER_DATA` maps to in the tables at `root`.
fn target_of(root: u64) -> u64 {
    match root {
        FIRST => OTHER_DATA,
        SECOND => USER_DATA,
        _ => STACK,
    }
}

fn level3(root: u64) -> u64 {
    if root == FIRST {
        LEVEL3_TABLE
    } else {
        root + 0x3000
    }
}

fn map_other_data(cpu: &mut AArch64Cpu, root: u64, target: u64) {
    let descriptor = (PHYSICAL + target) | PAGE | READ_WRITE | NOT_GLOBAL;
    cpu.memory
        .write_u64(level3(root) + (OTHER_DATA >> 12) * 8, descriptor)
        .unwrap();
}

/// Give the CPU three address spaces that differ in `OTHER_DATA`, whose pages all
/// belong to an ASID of 16 bits.
pub(super) fn add_processes(cpu: &mut AArch64Cpu) {
    for root in [SECOND, THIRD] {
        let tables = [0, 1, 2, 3].map(|level| root + 0x1000 * level);
        for pair in tables.windows(2) {
            cpu.memory.write_u64(pair[0], pair[1] | 0b11).unwrap();
        }
    }
    for entry in (0..0x1000).step_by(8) {
        let descriptor = cpu.memory.read_u64(LEVEL3_TABLE + entry).unwrap();
        if descriptor & 1 == 0 {
            continue;
        }
        for root in [FIRST, SECOND, THIRD] {
            cpu.memory
                .write_u64(level3(root) + entry, descriptor | NOT_GLOBAL)
                .unwrap();
        }
    }
    for root in [FIRST, SECOND, THIRD] {
        map_other_data(cpu, root, target_of(root));
    }
    cpu.sysregs.el1.tcr |= TCR_AS;
    cpu.sysregs.el1.ttbr1 = FIRST;
    cpu.update_mmu_config();
    cpu.invalidate_cached_translations();
}

/// Run the process whose tables are at `root` next, as a kernel does.
fn switch_to(cpu: &mut AArch64Cpu, asid: u64, root: u64) {
    cpu.sysregs.el1.ttbr0 = asid << ASID | root;
    cpu.update_mmu_config();
}

/// The doubleword at the start of the physical page of `page`.
fn word_in(cpu: &AArch64Cpu, page: u64) -> u64 {
    cpu.memory.read_u64(PHYSICAL + page).unwrap()
}

/// Load from `OTHER_DATA` in native code of EL0.
#[track_caller]
fn load(cpu: &mut AArch64Cpu) -> u64 {
    cpu.set_pc(CODE);
    cpu.set_x(1, OTHER_DATA);
    run_until(cpu, CODE + 4, "load");
    cpu.get_x(9)
}

fn is_cached(cpu: &AArch64Cpu) -> bool {
    cpu.jit.fast_tlb.lookup_read(0, OTHER_DATA).is_some()
}

/// Execute the `TLBI` instruction `word` at EL1 with `operand` in X8.
fn tlbi(cpu: &mut AArch64Cpu, word: u32, operand: u64) {
    let (el, x8) = (cpu.current_el, cpu.get_x(8));
    cpu.current_el = 1;
    cpu.set_x(8, operand);
    cpu.exec_exception_system(word).unwrap();
    cpu.current_el = el;
    cpu.set_x(8, x8);
}

fn process(program: &[u32]) -> AArch64Cpu {
    let mut cpu = Setup::at(0).cpu(program, true);
    add_processes(&mut cpu);
    cpu
}

#[test]
fn a_process_finds_its_translations_after_a_switch() {
    let mut cpu = process(&[LOAD_X9]);
    let processes = [(1, FIRST), (2, SECOND), (3, THIRD)];
    let mut generations = Vec::new();
    for (asid, root) in processes {
        switch_to(&mut cpu, asid, root);
        assert!(!is_cached(&cpu), "{root:#x}: an entry of another process");
        // The first load is interpreted, because its page is unknown.
        for _ in 0..3 {
            assert_eq!(load(&mut cpu), word_in(&cpu, target_of(root)), "{root:#x}");
        }
        assert!(is_cached(&cpu), "{root:#x}");
        generations.push(cpu.jit.mapping_generation(CODE));
    }
    // The third one is current.
    assert_eq!(cpu.jit.address_spaces_set_aside(), 2);
    let fills = cpu.jit.stats.as_ref().unwrap().tlb_fills;
    for round in 0..3 {
        for ((asid, root), &generation) in processes.into_iter().zip(&generations) {
            switch_to(&mut cpu, asid, root);
            let context = format!("round {round}, {root:#x}");
            assert!(is_cached(&cpu), "{context}");
            assert_eq!(cpu.jit.mapping_generation(CODE), generation, "{context}");
            assert_eq!(load(&mut cpu), word_in(&cpu, target_of(root)), "{context}");
        }
    }
    let stats = cpu.jit.stats.as_ref().unwrap();
    assert_eq!(stats.tlb_fills, fills, "no page was translated again");
    assert_eq!(stats.resumed_spaces, 9);
}

/// The CPU was prepared with the tables of another process. That one runs next.
#[test]
fn a_restored_cpu_starts_in_the_address_space_of_the_checkpoint() {
    let mut cpu = process(&[LOAD_X9]);
    switch_to(&mut cpu, 1, FIRST);
    let checkpoint = CoreCheckpoint::capture(&cpu).unwrap();
    let mut restored = process(&[LOAD_X9]);
    switch_to(&mut restored, 2, SECOND);
    checkpoint.install_in_prepared(&mut restored).unwrap();
    for (asid, root) in [(1, FIRST), (2, SECOND), (1, FIRST)] {
        switch_to(&mut restored, asid, root);
        for _ in 0..3 {
            let expected = word_in(&restored, target_of(root));
            assert_eq!(load(&mut restored), expected, "{root:#x}");
        }
        assert!(is_cached(&restored), "{root:#x}");
    }
}

#[test]
fn an_address_space_without_a_page_is_not_set_aside() {
    let mut cpu = process(&[LOAD_X9]);
    switch_to(&mut cpu, 1, FIRST);
    load(&mut cpu);
    for round in 0..20 {
        // Linux selects an empty table before it changes the ASID.
        switch_to(&mut cpu, 0, UNMAPPED + 0x1000 * round);
        switch_to(&mut cpu, round, UNMAPPED);
    }
    // The first two were the one of the setup and that of the first process.
    assert!(cpu.jit.address_spaces_set_aside() <= 2);
    switch_to(&mut cpu, 1, FIRST);
    assert!(is_cached(&cpu));
}

#[test]
fn the_least_recent_address_space_makes_room() {
    let mut cpu = process(&[LOAD_X9]);
    for asid in 1..=12 {
        switch_to(&mut cpu, asid, FIRST);
        load(&mut cpu);
        switch_to(&mut cpu, 0x100, SECOND);
        load(&mut cpu);
    }
    assert_eq!(cpu.jit.address_spaces_set_aside(), 8);
    for (asid, root, kept) in [
        (0x100, SECOND, true),
        (12, FIRST, true),
        (6, FIRST, true),
        (1, FIRST, false),
    ] {
        switch_to(&mut cpu, asid, root);
        assert_eq!(is_cached(&cpu), kept, "ASID {asid:#x}");
        assert_eq!(load(&mut cpu), word_in(&cpu, target_of(root)));
    }
}

#[test]
fn a_tlbi_reaches_the_processes_that_it_names() {
    let page = OTHER_DATA >> 12;
    // Whether the operation names the page in the processes with the ASIDs 1
    // and 2.
    let cases = [
        ("vmalle1", TLBI_VMALLE1, 0, [true, true]),
        ("aside1, 1", TLBI_ASIDE1_X8, 1 << ASID, [true, false]),
        ("aside1, 2", TLBI_ASIDE1_X8, 2 << ASID, [false, true]),
        ("aside1, 0x101", TLBI_ASIDE1_X8, 0x101 << ASID, [false; 2]),
        ("vae1, 1", TLBI_VAE1_X8, 1 << ASID | page, [true, false]),
        ("vae1, 2", TLBI_VAE1_X8, 2 << ASID | page, [false, true]),
        ("vae1, 3", TLBI_VAE1_X8, 3 << ASID | page, [false; 2]),
        ("vaae1", TLBI_VAAE1_X8, page, [true, true]),
        ("vaae1, next", TLBI_VAAE1_X8, page + 1, [false; 2]),
        ("vaae1, alias", TLBI_VAAE1_X8, page + 0x400, [false; 2]),
    ];
    let processes = [(1, FIRST), (2, SECOND)];
    for (name, word, operand, named) in cases {
        for current in [0, 1] {
            let mut cpu = process(&[LOAD_X9]);
            // The current process runs last.
            for index in [1 - current, current] {
                let (asid, root) = processes[index];
                switch_to(&mut cpu, asid, root);
                load(&mut cpu);
            }
            for (index, (_, root)) in processes.into_iter().enumerate() {
                if named[index] {
                    map_other_data(&mut cpu, root, KERNEL_DATA);
                }
            }
            tlbi(&mut cpu, word, operand);
            for index in [current, 1 - current] {
                let (asid, root) = processes[index];
                switch_to(&mut cpu, asid, root);
                let context = format!("{name}: process {index}, {current} was current");
                assert_eq!(is_cached(&cpu), !named[index], "{context}");
                let target = if named[index] {
                    KERNEL_DATA
                } else {
                    target_of(root)
                };
                assert_eq!(load(&mut cpu), word_in(&cpu, target), "{context}");
            }
        }
    }
}

#[test]
fn a_tlbi_reaches_a_page_that_became_recent_after_another_tlbi() {
    let load_from = |cpu: &mut AArch64Cpu, address: u64| {
        cpu.set_pc(CODE);
        cpu.set_x(1, address);
        run_until(cpu, CODE + 4, "load");
        cpu.get_x(9)
    };
    for (name, word) in [("vmalle1", TLBI_VMALLE1), ("vaae1", TLBI_VAAE1_X8)] {
        let mut cpu = process(&[LOAD_X9]);
        switch_to(&mut cpu, 1, FIRST);
        // Native code has only used the first page, which it loses then.
        for page in [USER_DATA, OTHER_DATA] {
            assert_eq!(load_from(&mut cpu, page), word_in(&cpu, page), "{name}");
        }
        tlbi(&mut cpu, TLBI_VAAE1_X8, USER_DATA >> 12);
        assert!(is_cached(&cpu), "{name}");
        let before = load_from(&mut cpu, OTHER_DATA);
        assert_eq!(before, word_in(&cpu, OTHER_DATA), "{name}");

        map_other_data(&mut cpu, FIRST, KERNEL_DATA);
        tlbi(&mut cpu, word, OTHER_DATA >> 12);
        let after = load_from(&mut cpu, OTHER_DATA);
        assert_eq!(after, word_in(&cpu, KERNEL_DATA), "{name}");
    }
}

/// Accesses with X0 as their base register.
const ACCESSES: [u32; 10] = [
    0xf940_0009, // ldr x9, [x0]
    0xf900_000a, // str x10, [x0]
    0x3940_0009, // ldrb w9, [x0]
    0xa940_2c09, // ldp x9, x11, [x0]
    0xa900_2c0a, // stp x10, x11, [x0]
    0x3dc0_0001, // ldr q1, [x0]
    0x3d80_0001, // str q1, [x0]
    0xf840_0809, // ldtr x9, [x0]
    0xf800_080a, // sttr x10, [x0]
    0xf82a_0009, // ldadd x10, x9, [x0]
];

/// An operation that names `page` in the address space `asid`, and its operand.
/// `is_global` tells whether the page belongs to every ASID.
fn tlbi_for(random: &mut Random, page: u64, asid: u64, is_global: bool) -> (u32, u64) {
    const BROADCAST: u32 = 4 << 8;
    const ANY_ASID: [u32; 3] = [TLBI_VMALLE1, TLBI_VAAE1_X8, 0xd508_87e8]; // vaale1, x8
    const ONE_ASID: [u32; 2] = [TLBI_VAE1_X8, 0xd508_87a8]; // vale1, x8
    let word = match random.below(16) {
        0 => TLBI_VMALLE1,
        1 if !is_global => TLBI_ASIDE1_X8,
        2..=8 => random.pick(&ANY_ASID),
        _ => random.pick(&ONE_ASID),
    };
    let word = random.pick(&[word, word & !BROADCAST]);
    (word, asid << ASID | page << 8 >> 20)
}

/// Pages that [`ChangingTables`] uses in each half, and the frames it maps there.
const PAGES: [u64; 5] = [USER_DATA, KERNEL_DATA, USER_READ_ONLY, STACK, OTHER_DATA];
const PROCESSES: [(u64, u64); 2] = [(1, FIRST), (2, SECOND)];
/// Tables of the upper half in every process.
const KERNEL_TABLES: u64 = THIRD;

/// A CPU with native code and one without, whose tables change between accesses
/// through X1 to X4. Every change comes with a `TLBI` that names it.
struct ChangingTables {
    cpus: [AArch64Cpu; 2],
    bases: [u64; 4],
    el: u8,
    random: Random,
}

impl ChangingTables {
    fn new(seed: u64) -> Self {
        let program: Vec<u32> = (1..=4)
            .flat_map(|base| ACCESSES.map(|word| word | base << 5))
            .collect();
        let setup = Setup {
            features: AArch64Config::v8_2().features,
            ..Setup::at(0)
        };
        let cpus = [true, false].map(|jit| {
            let mut cpu = setup.cpu(&program, jit);
            add_processes(&mut cpu);
            // MAIR_EL1.Attr1 is zero, which is Device-nGnRnE.
            cpu.sysregs.el1.mair = 0x00ff;
            cpu.sysregs.el1.ttbr1 = KERNEL_TABLES;
            switch_to(&mut cpu, PROCESSES[0].0, PROCESSES[0].1);
            cpu
        });
        Self {
            cpus,
            bases: [USER_DATA; 4],
            el: 0,
            random: Random(seed),
        }
    }

    /// Map a page of a process or of the kernel to another frame, with other
    /// permissions or another memory type, or not at all.
    fn change_a_page(&mut self) {
        let random = &mut self.random;
        let page = random.pick(&PAGES);
        let in_kernel = random.below(4) == 0;
        let (asid, root) = random.pick(&PROCESSES);
        let (address, root) = if in_kernel {
            (KERNEL | page, KERNEL_TABLES)
        } else {
            (page, root)
        };
        let attributes = random.pick(&[
            PAGE | READ_WRITE,
            PAGE | READ_WRITE,
            PAGE | READ_WRITE,
            PAGE | READ_ONLY,
            PAGE | KERNEL_READ_WRITE,
            PAGE | READ_WRITE | DEVICE_MEMORY,
            PAGE | READ_ONLY | DEVICE_MEMORY,
            PAGE | KERNEL_READ_WRITE | DEVICE_MEMORY,
            0,
        ]);
        let is_global = in_kernel && random.below(2) == 0;
        let scope = if is_global { 0 } else { NOT_GLOBAL };
        let descriptor = (PHYSICAL + random.pick(&PAGES)) | attributes | scope;
        let entry = level3(root) + (page >> 12) * 8;
        let before = self.cpus[0].memory.read_u64(entry).unwrap();
        let was_global = before & NOT_GLOBAL == 0;
        let (word, operand) = if in_kernel && !was_global {
            // Every process has used the page with an ASID of its own.
            (TLBI_VAAE1_X8, address << 8 >> 20)
        } else {
            tlbi_for(random, address, asid, was_global)
        };
        for cpu in &mut self.cpus {
            cpu.memory.write_u64(entry, descriptor).unwrap();
            tlbi(cpu, word, operand);
        }
    }

    fn switch_the_process(&mut self) {
        let (asid, root) = self.random.pick(&PROCESSES);
        for cpu in &mut self.cpus {
            switch_to(cpu, asid, root);
        }
    }

    fn invalidate_an_unchanged_page(&mut self) {
        let page = self.random.pick(&PAGES) | self.random.pick(&[0, KERNEL]);
        let asid = self.random.below(3);
        let (word, operand) = tlbi_for(&mut self.random, page, asid, false);
        for cpu in &mut self.cpus {
            tlbi(cpu, word, operand);
        }
    }

    /// Run some of the accesses natively and in the interpreter.
    fn access(&mut self, context: &str) {
        let random = &mut self.random;
        if random.below(8) == 0 {
            self.el = random.below(2) as u8;
        }
        if random.below(2) == 0 {
            let half = random.pick(&[0, 0, 0, KERNEL]);
            let offset = match random.below(16) {
                0 => 0xfe0 + random.below(0x20),
                _ => 16 * random.below(0xff),
            };
            self.bases[random.below(4) as usize] = (half | random.pick(&PAGES)) + offset;
        }
        let start = CODE + 4 * random.below(4 * ACCESSES.len() as u64);
        // No region runs with a budget below its longest path.
        let budgets = [(); 3].map(|()| random.pick(&[3, 20, 64, 64]));
        let stored = random.next();
        for cpu in &mut self.cpus {
            cpu.current_el = self.el;
            cpu.sp_sel = self.el != 0;
            // An exception has set it.
            cpu.pan = false;
            cpu.set_pc(start);
            for (register, base) in (1..).zip(self.bases) {
                cpu.set_x(register, base);
            }
            cpu.set_x(10, stored);
        }
        let [native, direct] = &mut self.cpus;
        // Native code leaves at the first access to an unknown page.
        for budget in budgets {
            let pc = native.get_pc();
            if took_exception(native) {
                break;
            }
            compile_here(native);
            native.jit.next_entry = NextEntry::At(pc);
            let (outcome, attempts) = native.step_system_accelerated(budget);
            outcome.unwrap();
            for _ in 0..attempts {
                direct.step_system().unwrap();
            }
            let context = format!(
                "{context}: {attempts} instructions from {pc:#x} at EL{} with {:#x?}",
                self.el, self.bases
            );
            assert_same_state(native, direct, &context);
        }
    }
}

/// Every page changes its frame, its permissions and its memory type while native code
/// uses it through several registers, in each of the processes and in the kernel.
#[test]
fn native_code_sees_every_change_of_the_tables() {
    const STEPS: u64 = 10_000;
    for seed in 0x7ab1e5..0x7ab1e9 {
        let mut tables = ChangingTables::new(seed);
        for step in 0..STEPS {
            match tables.random.below(32) {
                0 => tables.change_a_page(),
                1 => tables.switch_the_process(),
                2 => tables.invalidate_an_unchanged_page(),
                _ => tables.access(&format!("seed {seed:#x}, step {step}")),
            }
        }
        let native = native_instructions(&tables.cpus[0]);
        assert!(native > STEPS, "seed {seed:#x}: only {native} native");
        let stats = tables.cpus[0].jit.stats.as_ref().unwrap();
        let devices = stats.callouts(CalloutCause::Device);
        assert!(devices > STEPS / 10, "seed {seed:#x}: only {devices}");
    }
}

#[test]
fn only_a_tlbi_for_code_checks_the_regions_again() {
    for (page, is_code) in [(CODE, true), (OTHER_DATA, false), (USER_DATA, false)] {
        for set_aside in [false, true] {
            let mut cpu = process(&[LOAD_X9]);
            switch_to(&mut cpu, 1, FIRST);
            load(&mut cpu);
            let before = cpu.jit.mapping_generation(CODE);
            if set_aside {
                switch_to(&mut cpu, 2, SECOND);
            }
            tlbi(&mut cpu, TLBI_VAAE1_X8, page >> 12);
            switch_to(&mut cpu, 1, FIRST);
            let checks = cpu.jit.mapping_generation(CODE) != before;
            assert_eq!(checks, is_code, "{page:#x}, set aside: {set_aside}");
        }
    }
}

#[test]
fn a_tlbi_covers_the_block_of_its_address() {
    const BLOCK: u64 = 0x20_0000;
    for memory_type in [0, DEVICE_MEMORY] {
        let mut cpu = process(&[LOAD_X9]);
        // MAIR_EL1.Attr1 is zero, which is Device-nGnRnE.
        cpu.sysregs.el1.mair = 0x00ff;
        // The second process maps a block of 2 MiB at `BLOCK`.
        let block = (1 << 10) | (3 << 8) | READ_WRITE | NOT_GLOBAL | memory_type | 0b01;
        cpu.memory.write_u64(SECOND + 0x2008, block).unwrap();
        switch_to(&mut cpu, 2, SECOND);
        let address = BLOCK + PHYSICAL + USER_DATA;
        let load = |cpu: &mut AArch64Cpu| {
            cpu.set_pc(CODE);
            cpu.set_x(1, address);
            run_until(cpu, CODE + 4, "load");
            cpu.get_x(9)
        };
        let is_known = |cpu: &AArch64Cpu| {
            let tlb = &cpu.jit.fast_tlb;
            match memory_type {
                0 => tlb.lookup_read(0, address).is_some(),
                _ => tlb.lookup_device(0, address, false).is_some(),
            }
        };
        assert_eq!(load(&mut cpu), word_in(&cpu, USER_DATA));
        assert!(is_known(&cpu), "type {memory_type}");
        // Any address of a block names all of it.
        let operand = 2 << ASID | (BLOCK + 0x1f_f000) >> 12;
        tlbi(&mut cpu, TLBI_VAE1_X8, operand);
        assert!(!is_known(&cpu), "type {memory_type}");
    }
}

#[test]
fn a_global_page_belongs_to_every_asid() {
    let mut cpu = process(&[LOAD_X9]);
    let descriptor = (PHYSICAL + OTHER_DATA) | PAGE | READ_WRITE;
    map_page(cpu.memory.as_mut(), OTHER_DATA, descriptor);
    switch_to(&mut cpu, 1, FIRST);
    load(&mut cpu);
    assert!(is_cached(&cpu));
    tlbi(&mut cpu, TLBI_VAE1_X8, 7 << ASID | OTHER_DATA >> 12);
    assert!(!is_cached(&cpu));
}

#[test]
fn a_store_to_code_unlinks_it_in_every_address_space() {
    // bl TARGET; nop: the program ends after a hop to another region and back.
    let program = [0x9400_0000 | (TARGET >> 2) as u32, NOP];
    let mut cpu = process(&program);
    let run = |cpu: &mut AArch64Cpu| {
        cpu.set_pc(CODE);
        cpu.set_x(0, 0);
        run_until(cpu, CODE + 8, "call");
        cpu.get_x(0)
    };
    for (asid, root) in [(1, FIRST), (2, SECOND)] {
        switch_to(&mut cpu, asid, root);
        for _ in 0..4 {
            assert_eq!(run(&mut cpu), 1);
        }
    }
    // The second process changes the code that both share.
    let add_x0_16 = u64::from(ADD_X0_16) | u64::from(RET) << 32;
    cpu.mem_write_u64(ALIAS, add_x0_16).unwrap();
    for (asid, root) in [(1, FIRST), (2, SECOND)] {
        switch_to(&mut cpu, asid, root);
        for _ in 0..4 {
            assert_eq!(run(&mut cpu), 16, "{root:#x}");
        }
    }
}

/// A CPU at EL1 that runs `program` in the upper half.
fn kernel(program: &[u32], jit: bool, asid_in_ttbr1: bool, upper_attributes: u64) -> AArch64Cpu {
    let mut cpu = Setup::at(1).cpu(program, jit);
    add_processes(&mut cpu);
    if asid_in_ttbr1 {
        cpu.sysregs.el1.tcr |= TCR_A1;
    }
    // The upper half gets tables of its own.
    let descriptor = (PHYSICAL + CODE) | PAGE | READ_ONLY | upper_attributes;
    cpu.memory.write_u64(level3(THIRD), descriptor).unwrap();
    cpu.sysregs.el1.ttbr1 = THIRD;
    cpu.update_mmu_config();
    cpu.invalidate_cached_translations();
    cpu.set_pc(KERNEL | CODE);
    cpu
}

#[test]
fn a_kernel_that_switches_processes_stays_native() {
    const ROUNDS: u64 = 40;
    for asid_in_ttbr1 in [false, true] {
        // As Linux: the ASID, then the table. Both loads are unprivileged.
        let program = [
            WRITE_TTBR1_X4,
            WRITE_TTBR0_X2,
            ISB,
            LDTR_X9,
            WRITE_TTBR1_X5,
            WRITE_TTBR0_X3,
            ISB,
            LDTR_X10,
            0xca0a_012b, // eor x11, x9, x10
            0x8b0b_0000, // add x0, x0, x11
            0xd100_058c, // sub x12, x12, #1
            0xb5ff_feac, // cbnz x12, start
        ];
        let stop = (KERNEL | CODE) + 4 * program.len() as u64;
        let [native, direct] = [true, false].map(|jit| {
            let mut cpu = kernel(&program, jit, asid_in_ttbr1, 0);
            cpu.set_x(1, OTHER_DATA);
            cpu.set_x(2, 1 << ASID | FIRST);
            cpu.set_x(3, 2 << ASID | SECOND);
            cpu.set_x(4, 1 << ASID | THIRD);
            cpu.set_x(5, 2 << ASID | THIRD);
            cpu.set_x(12, ROUNDS);
            run_until(&mut cpu, stop, "switches");
            cpu
        });
        let context = format!("ASID in TTBR1: {asid_in_ttbr1}");
        assert_same_state(&native, &direct, &context);
        assert_ne!(native.get_x(9), native.get_x(10), "{context}: other pages");
        let stats = native.jit.stats.as_ref().unwrap();
        // The first loads of the two processes are interpreted.
        assert!(stats.bursts <= 4, "{context}: {} bursts", stats.bursts);
        assert!(stats.tlb_fills <= 4, "{context}: {}", stats.tlb_fills);
        assert!(stats.resumed_spaces >= 2 * ROUNDS - 2, "{context}");
    }
}

#[test]
fn the_kernel_keeps_its_translations_unless_they_belong_to_an_asid() {
    for asid_in_ttbr1 in [false, true] {
        for (attributes, is_global) in [(0, true), (NOT_GLOBAL, false)] {
            for asid_changes in [false, true] {
                let mut cpu = kernel(&[NOP], true, asid_in_ttbr1, attributes);
                compile_here(&mut cpu);
                assert_eq!(cpu.jit.multi_cache.len(), 1);
                let before = cpu.jit.mapping_generation(KERNEL | CODE);
                let asid = u64::from(asid_changes) << ASID;
                if asid_in_ttbr1 {
                    cpu.sysregs.el1.ttbr1 = asid | THIRD;
                    cpu.sysregs.el1.ttbr0 = SECOND;
                } else {
                    cpu.sysregs.el1.ttbr0 = asid | SECOND;
                }
                cpu.update_mmu_config();
                let kept = cpu.jit.mapping_generation(KERNEL | CODE) == before;
                assert_eq!(
                    kept,
                    is_global || !asid_changes,
                    "ASID in TTBR1: {asid_in_ttbr1}, global: {is_global}, \
                     changed: {asid_changes}"
                );
            }
        }
    }
}

#[test]
fn other_tables_for_the_upper_half_drop_everything() {
    let mut cpu = kernel(&[NOP], true, false, 0);
    compile_here(&mut cpu);
    let before = cpu.jit.mapping_generation(KERNEL | CODE);
    cpu.sysregs.el1.ttbr1 = FIRST;
    cpu.update_mmu_config();
    assert_ne!(cpu.jit.mapping_generation(KERNEL | CODE), before);
}

#[test]
fn a_cpu_applies_the_operations_of_its_peers() {
    let page = |asid| TlbInvalidation::Page {
        address: OTHER_DATA,
        asid,
    };
    let other_page = TlbInvalidation::Page {
        address: USER_DATA,
        asid: None,
    };
    for (operations, named) in [
        (vec![page(Some(1))], true),
        (vec![page(None)], true),
        (vec![TlbInvalidation::AddressSpace(1)], true),
        (vec![TlbInvalidation::All], true),
        (vec![page(Some(2)), other_page], false),
        (vec![TlbInvalidation::AddressSpace(2)], false),
        (vec![TlbInvalidation::Stores], false),
        // The operation that matters is not the last one.
        ([vec![page(Some(1))], vec![other_page; 63]].concat(), true),
        // It is no longer known.
        ([vec![page(Some(1))], vec![other_page; 64]].concat(), true),
        (vec![other_page; 64], false),
        (vec![other_page; 65], true),
    ] {
        let context = format!("{:?} and {} more", operations[0], operations.len() - 1);
        let mut cpu = process(&[LOAD_X9]);
        let coherency = Arc::new(Aarch64ClusterCoherency::new(2));
        cpu.bind_cluster_coherency(Arc::clone(&coherency));
        switch_to(&mut cpu, 1, FIRST);
        load(&mut cpu);
        assert!(is_cached(&cpu), "{context}");
        if named {
            map_other_data(&mut cpu, FIRST, KERNEL_DATA);
        }
        for operation in operations {
            coherency.broadcast_tlbi(&Default::default(), operation);
        }
        cpu.sync_cluster_coherency();
        assert_eq!(is_cached(&cpu), !named, "{context}");
        let target = if named { KERNEL_DATA } else { OTHER_DATA };
        assert_eq!(load(&mut cpu), word_in(&cpu, target), "{context}");
    }
}

#[test]
fn only_operations_for_other_cpus_are_broadcast() {
    for (word, broadcast) in [
        (TLBI_VMALLE1, false),
        (0xd508_831f, true), // tlbi vmalle1is
        (TLBI_VAAE1_X8, false),
        (0xd508_8368, true), // tlbi vaae1is, x8
    ] {
        let mut cpu = process(&[NOP]);
        let coherency = Arc::new(Aarch64ClusterCoherency::new(2));
        cpu.bind_cluster_coherency(Arc::clone(&coherency));
        let before = coherency.tlbi_epoch();
        tlbi(&mut cpu, word, 0);
        let epochs = coherency.tlbi_epoch() - before;
        assert_eq!(epochs, u64::from(broadcast), "word {word:#010x}");
    }
}
