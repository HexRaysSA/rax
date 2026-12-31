//! Random kernels that change their address translation.
//!
//! A program accesses and calls pages from every mode while the operations of
//! a board map them in other ways, with the TLB maintenance that the
//! architecture asks for. Many accesses and calls fault. The interpreter has
//! no TLB, so each translation or jump target that native code keeps for too
//! long shows up as a difference. The same instructions reach memory, devices
//! and addresses without either, and others are undefined or depend on the
//! mode. Loads of a running timer show whether an access has the right time.

/// Function pages, and data pages that programs access.
pub(super) const PAGES: u32 = 8;

// Registers with a fixed role. R0 to R3 are scratch registers, R4 to R7 hold
// results.
const RETURN: u32 = 2;
const TARGET: u32 = 3;
/// A pointer that only loads use.
const READ_POINTER: u32 = 11;

const SVC: u32 = 0xef00_0000;
const CLREX: u32 = 0xf57f_f01f;
/// `mcr p15, 0, r0, c7, c10, 4`.
pub(super) const DSB: u32 = 0xee07_0f9a;
/// `mcr p15, 0, r0, c7, c5, 0`.
pub(super) const ICIALLU: u32 = 0xee07_0f15;
/// `str r1, [r0]`.
pub(super) const STORE: u32 = 0xe580_1000;

/// Offsets of the functions in each function page, with the T bit.
const FUNCTIONS: [u32; 6] = [0, 0x40, 0x81, 0xc0, 0x100, 0xff8];

pub(super) struct Random(pub(super) u64);

impl Random {
    pub(super) fn below(&mut self, bound: u32) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 32) % u64::from(bound)) as u32
    }

    pub(super) fn pick<T: Copy>(&mut self, choices: &[T]) -> T {
        choices[self.below(choices.len() as u32) as usize]
    }

    pub(super) fn one_in(&mut self, bound: u32) -> bool {
        self.below(bound) == 0
    }

    /// The generator of another program.
    pub(super) fn fork(&mut self) -> Self {
        let halves = [self.below(u32::MAX), self.below(u32::MAX)];
        Random(u64::from(halves[0]) << 32 | u64::from(halves[1]) | 1)
    }
}

pub(super) fn mcr(rt: u32, crn: u32, crm: u32, op2: u32) -> u32 {
    0xee00_0f10 | crn << 16 | rt << 12 | op2 << 5 | crm
}

/// The handlers of all exceptions, at the vectors.
pub(super) const HANDLERS: [u32; 21] = [
    0xeaff_fffe, // reset: b .
    0xea00_0005, // undefined: b to index 8
    0xea00_0005, // svc: b to index 9
    0xea00_0005, // prefetch abort: b to index 10
    0xea00_000a, // data abort: b to index 16
    0xeaff_fffe,
    0xeaff_fffe,
    0xeaff_fffe,
    // Goes on after the undefined instruction.
    0xe1b0_f00e, // movs pc, lr
    // Stays in Supervisor mode.
    0xe12f_ff1e, // bx lr
    // Goes on after the call, in A32 state.
    0xe286_6001, // add r6, r6, #1
    0xe14f_0000, // mrs r0, spsr
    0xe3c0_0020, // bic r0, r0, #0x20
    0xe161_f000, // msr spsr_c, r0
    0xe1a0_e000 | RETURN,
    0xe1b0_f00e, // movs pc, lr
    // Notes the fault and goes on after the instruction.
    0xee15_0f10, // mrc p15, 0, r0, c5, c0, 0
    0xe027_71e0, // eor r7, r7, r0, ror #3
    0xee16_0f10, // mrc p15, 0, r0, c6, c0, 0
    0xe087_72e0, // add r7, r7, r0, ror #5
    0xe25e_f004, // subs pc, lr, #4
];

/// The words of function page `number`.
pub(super) fn function_page(number: u32) -> Vec<u32> {
    let mut page = vec![0xe12f_ff1e; 0x400];
    let mut place = |offset: usize, words: &[u32]| {
        page[offset / 4..][..words.len()].copy_from_slice(words);
    };
    place(
        0,
        &[
            0xe225_5000 | number, // eor r5, r5, #number
            0xe085_51e5,          // add r5, r5, r5, ror #3
            0xe12f_ff1e,          // bx lr
        ],
    );
    place(
        0x40,
        &[
            0xe59f_1018, // ldr r1, [pc, #0x18]
            0xe085_5001, // add r5, r5, r1
            0xe12f_ff1e, // bx lr
        ],
    );
    place(0x60, &[0x1234_0000 | number]);
    // adds r5, #number; bx lr
    place(0x80, &[0x4770_3500 | number]);
    place(
        0xc0,
        &[
            0xe59b_1000,               // ldr r1, [r11]
            0xe025_52e1,               // eor r5, r5, r1, ror #5
            0xe285_5000 | number << 4, // add r5, r5, #number << 4
            0xe12f_ff1e,               // bx lr
        ],
    );
    place(
        0x100,
        &[
            0xe3a0_1005, // mov r1, #5
            0xe251_1001, // loop: subs r1, r1, #1
            0x179b_3101, // ldrne r3, [r11, r1, lsl #2]
            0x1085_5003, // addne r5, r5, r3
            0x1aff_fffb, // bne loop
            0xe12f_ff1e, // bx lr
        ],
    );
    // The last function goes on at the start of the next page.
    place(0xff8, &[0xe286_6000 | number, 0xe026_63e5]);
    page
}

/// A place in a function page with a new word for it, which is an
/// instruction or a constant.
pub(super) fn change_of_function(random: &mut Random) -> (u32, u32) {
    let number = random.below(0x100);
    random.pick(&[
        (0, 0xe225_5000 | number),
        (0x60, 0x4321_0000 | number),
        (0xffc, 0xe286_6000 | number),
    ])
}

/// The words of a program under construction.
pub(super) struct Program {
    pub(super) words: Vec<u32>,
    pub(super) random: Random,
    /// Whether the program can use CPS and exclusive accesses.
    pub(super) is_v6: bool,
    /// Returns the address of data that programs may change, or an unmapped
    /// one. Accesses can go on at the next page.
    pub(super) data_page: fn(&mut Random) -> u32,
    /// Returns the address of a page that has functions if it is mapped.
    pub(super) function_page: fn(&mut Random) -> u32,
    /// Returns the address of a device or one behind which there is nothing.
    /// Programs only load from it if the argument is set. Otherwise they also
    /// store to the 20 bytes from there.
    pub(super) device: fn(&mut Random, bool) -> u32,
    /// Instructions that access the system or are undefined, at least in some
    /// modes. They can change R1.
    pub(super) special: &'static [u32],
}

impl Program {
    /// Appends `mov` and `orr` instructions that set `rd` to `value`.
    pub(super) fn set(&mut self, rd: u32, value: u32) {
        let byte = |number: u32| value >> (8 * number) & 0xff;
        let orr = 0xe380_0000 | rd << 16 | rd << 12;
        self.words.extend([
            0xe3a0_0000 | rd << 12 | byte(0),
            orr | 12 << 8 | byte(1),
            orr | 8 << 8 | byte(2),
            orr | 4 << 8 | byte(3),
        ]);
    }

    pub(super) fn set_pointer(&mut self) {
        let register = 8 + self.random.below(4);
        let reads_code = register == READ_POINTER && self.random.one_in(3);
        let address = if reads_code {
            (self.function_page)(&mut self.random) + self.random.below(0x40) * 4
        } else if self.random.one_in(5) {
            (self.device)(&mut self.random, register == READ_POINTER)
        } else {
            let offset = match self.random.below(8) {
                0 => 0xff8 + self.random.below(8),
                1 => self.random.below(0x1000),
                2 => self.random.below(4) * 0x400 + self.random.below(8) * 4,
                _ => self.random.below(0x20) * 4,
            };
            (self.data_page)(&mut self.random) + offset
        };
        self.set(register, address);
    }

    /// The condition field of the next instruction. A part of them runs or
    /// not, depending on a bit of R4.
    fn condition(&mut self) -> u32 {
        const ALWAYS: u32 = 0xe000_0000;
        if !self.random.one_in(5) {
            return ALWAYS;
        }
        // tst r4, #bit
        let bit = 1 << self.random.below(8);
        self.words.push(0xe314_0000 | bit);
        // EQ or NE.
        self.random.below(2) << 28
    }

    fn load(&mut self) {
        let base = (8 + self.random.below(4)) << 16;
        let offset = self.random.pick(&[0, 0, 4, 12]);
        let word = match self.random.below(9) {
            0..=2 => 0x0590_1000 | offset,
            3 => 0x05d0_1000 | offset,
            4 => 0x01d0_10b0 | offset,
            5 => 0x01d0_10f0 | offset,
            6 => 0x0890_000b, // ldm {r0, r1, r3}
            7 => 0x01c0_00d0 | offset,
            _ => 0x04b0_1000, // ldrt
        };
        let (rd, rotation) = (4 + self.random.below(3), 1 + self.random.below(31));
        let condition = self.condition();
        self.words.push(condition | word | base);
        // eor rd, rd, r1, ror #rotation
        self.words
            .push(0xe020_0061 | rd << 16 | rd << 12 | rotation << 7);
    }

    fn store(&mut self) {
        let base = (8 + self.random.below(3)) << 16;
        let rt = (4 + self.random.below(4)) << 12;
        let offset = self.random.pick(&[0, 0, 4, 12]);
        let word = match self.random.below(8) {
            0..=2 => 0x0580_0000 | rt | offset,
            3 => 0x05c0_0000 | rt | offset,
            4 => 0x01c0_00b0 | rt | offset,
            5 => 0x0880_00f0, // stm {r4-r7}
            6 => 0x01c0_40f0 | offset,
            _ => 0x04a0_0000 | rt, // strt
        };
        let condition = self.condition();
        self.words.push(condition | word | base);
    }

    /// An access with the permissions of User mode. It moves a copy of its
    /// pointer up or down, by a constant or by R6.
    fn unprivileged(&mut self) {
        let pointer = 8 + self.random.below(4);
        let is_load = pointer == READ_POINTER || self.random.one_in(2);
        let register = if is_load { 1 } else { 4 + self.random.below(4) };
        let offset = if self.random.one_in(3) {
            1 << 25 | self.random.below(32) << 7 | 6
        } else {
            self.random.below(0x1000)
        };
        let is_up = self.random.below(2) << 23;
        let is_byte = self.random.below(2) << 22;
        self.words.push(0xe1a0_0000 | pointer); // mov r0, pointer
        let condition = self.condition();
        self.words.extend([
            condition
                | 0x0420_0000 // strt or ldrt, with the base R0
                | u32::from(is_load) << 20
                | is_up
                | is_byte
                | register << 12
                | offset,
            0xe024_44e0, // eor r4, r4, r0, ror #9
            0xe085_51e1, // add r5, r5, r1, ror #3
        ]);
    }

    /// A transfer through a copy of a pointer in R0 that moves the copy, loads
    /// it, has several registers or uses R6 as its offset.
    fn transfer(&mut self) {
        let pointer = 8 + self.random.below(4);
        let is_load = pointer == READ_POINTER || self.random.one_in(2);
        let shift = (1 + self.random.below(31)) << 7;
        let word = if is_load {
            self.random.pick(&[
                0x08b0_000a,         // ldm r0!, {r1, r3}
                0x0930_000a,         // ldmdb r0!, {r1, r3}
                0x0990_000b,         // ldmib r0, {r0, r1, r3}
                0x0810_0003,         // ldmda r0, {r0, r1}
                0x0690_1026 | shift, // ldr r1, [r0], r6, lsr #shift
                0x0730_1026 | shift, // ldr r1, [r0, -r6, lsr #shift]!
                0x0090_10b6,         // ldrh r1, [r0], r6
                0x01c0_00d8,         // ldrd r0, r1, [r0, #8]
            ])
        } else {
            // Devices expect stores to their first words only.
            self.random.pick(&[
                0x08a0_0070,         // stm r0!, {r4, r5, r6}
                0x0980_0070,         // stmib r0, {r4, r5, r6}
                0x0680_5026 | shift, // str r5, [r0], r6, lsr #shift
                0x00c0_40f8,         // strd r4, r5, [r0], #8
                0x0080_50b6,         // strh r5, [r0], r6
            ])
        };
        self.words.push(0xe1a0_0000 | pointer); // mov r0, pointer
        let condition = self.condition();
        self.words.extend([
            condition | word,
            0xe024_44e0, // eor r4, r4, r0, ror #9
            0xe085_51e1, // add r5, r5, r1, ror #3
            0xe026_6663, // eor r6, r6, r3, ror #12
        ]);
    }

    fn special(&mut self) {
        let word = self.random.pick(self.special);
        let condition = self.condition();
        // The instruction, and eor r4, r4, r1, ror #7.
        self.words
            .extend([condition | word & 0x0fff_ffff, 0xe024_43e1]);
    }

    /// An exclusive pair, or a part of one, with an access in between.
    fn exclusive(&mut self) {
        let base = (8 + self.random.below(3)) << 16;
        if !self.random.one_in(4) {
            self.words.push(0xe190_1f9f | base);
        }
        match self.random.below(6) {
            0 => self.store(),
            1 => self.load(),
            2 => self.words.push(CLREX),
            _ => {}
        }
        // strex r1, r5, [base]; eor r4, r4, r1, ror #7
        self.words.extend([0xe180_1f95 | base, 0xe024_43e1]);
    }

    fn swap(&mut self) {
        let base = (8 + self.random.below(3)) << 16;
        let byte = self.random.below(2) << 22;
        // swp r1, r5, [base]; eor r4, r4, r1, ror #7
        self.words.extend([0xe100_1095 | base | byte, 0xe024_43e1]);
    }

    pub(super) fn call(&mut self) {
        let function = self.random.pick(&FUNCTIONS);
        let page = (self.function_page)(&mut self.random);
        self.set(TARGET, page + function);
        // mov r2, pc; blx r3
        self.words
            .extend([0xe1a0_000f | RETURN << 12, 0xe12f_ff30 | TARGET]);
    }

    pub(super) fn accesses(&mut self) {
        for _ in 0..1 + self.random.below(5) {
            match self.random.below(12) {
                0..=2 => self.load(),
                3 | 4 => self.store(),
                5 if self.is_v6 => self.exclusive(),
                5 => self.swap(),
                6 => self.set_pointer(),
                7 => self.unprivileged(),
                8 => self.special(),
                9 | 10 => self.transfer(),
                _ => self.call(),
            }
        }
    }

    /// Accesses in another mode.
    pub(super) fn other_mode(&mut self) {
        // CPS, or MSR of CPSR_c with the interrupts masked.
        let change = if self.is_v6 { 0xf102_0000 } else { 0xe321_f0c0 };
        let mode = self.random.pick(&[16, 16, 16, 31, 17, 18, 23, 27]);
        self.words.push(change | mode);
        self.accesses();
        self.words.push(if mode == 16 { SVC } else { change | 19 });
    }

    /// Adds `operation`s and accesses, and makes an endless loop of them.
    pub(super) fn fill(&mut self, operation: impl Fn(&mut Self)) {
        for _ in 0..3 {
            self.set_pointer();
        }
        let length = 100 + self.random.below(500) as usize;
        while self.words.len() < length {
            operation(self);
            self.accesses();
        }
        let distance = -(self.words.len() as i32) - 2;
        self.words.push(0xea00_0000 | distance as u32 & 0x00ff_ffff);
    }
}

/// The random numbers of a test and the number of its programs.
/// `RAX_A32_JIT_SEED` and `RAX_A32_JIT_PROGRAMS` replace `seed` and `programs`.
pub(super) fn settings(seed: u64, programs: u32) -> (Random, u32) {
    let setting = |name: &str, default: u64| {
        std::env::var(name).map_or(default, |value| value.parse().expect("a decimal number"))
    };
    let seed = setting("RAX_A32_JIT_SEED", seed);
    let programs = setting("RAX_A32_JIT_PROGRAMS", programs.into()) as u32;
    println!("seed {seed}, {programs} programs");
    // Near seeds have different numbers from the start.
    let random = Random(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    (random, programs)
}

/// Budgets of one instruction up to several rounds of a loop.
pub(super) fn budget(random: &mut Random) -> u64 {
    let budget = match random.below(3) {
        0 => 1 + random.below(8),
        1 => 1 + random.below(100),
        _ => 1000 + random.below(2000),
    };
    budget.into()
}
