//! Data accesses, faults and changed code.

use std::sync::{Arc, Mutex};

use rax_model_arm::common::cpu::AccessType;
use rax_model_arm::common::memory::{MemResult, MmioHandler, StandardMemory};

use super::*;
use crate::cortex_m::execute::Fault;

/// The first address after memory.
const END: u32 = MEMORY_SIZE as u32;

/// A 32-bit load or store with an 8-bit offset, which it adds before the
/// access (`P`) and keeps in the base register (`W`).
fn indexed(opcode: u32, offset: i32, before: bool, writeback: bool) -> [u16; 2] {
    let mode =
        0x800 | u32::from(before) << 10 | u32::from(offset >= 0) << 9 | u32::from(writeback) << 8;
    // Rt is r0 and Rn is r1.
    wide(opcode << 16 | 1 << 16 | mode | offset.unsigned_abs())
}

const LOADS_AND_STORES: [u32; 8] = [
    0xF800, // strb
    0xF810, // ldrb
    0xF820, // strh
    0xF830, // ldrh
    0xF840, // str
    0xF850, // ldr
    0xF910, // ldrsb
    0xF930, // ldrsh
];

/// Accesses around the end of memory, across pages and before address 0. A
/// fault keeps the base register.
#[test]
fn single_accesses_fault_precisely() {
    let addresses = [
        0,
        1,
        2,
        DATA,
        DATA + 1,
        DATA + 0xFFD,
        DATA + 0xFFE,
        DATA + 0xFFF,
        END - 5,
        END - 4,
        END - 3,
        END - 2,
        END - 1,
        END,
        END + 1,
        0x8000_0000,
        0xFFFF_FFFC,
        0xFFFF_FFFF,
    ];
    let mut random = Random::new(0x10AD);
    let mut pair = Pair::new(CortexMVariant::CortexM4);
    for opcode in LOADS_AND_STORES {
        for (offset, before, writeback) in [
            (0, true, true),
            (4, true, true),
            (-4, true, true),
            (255, true, true),
            (1, false, true),
            (-255, false, true),
            (-1, true, false),
        ] {
            let access = indexed(opcode, offset, before, writeback);
            let code = [0x3201, access[0], access[1], 0x3201, BKPT];
            pair.prepare(&mut random, &code);
            for address in addresses {
                for aligned in [false, true] {
                    pair.randomize(&mut random);
                    pair.enter(CODE, 0);
                    let base = if before {
                        address.wrapping_sub(offset as u32)
                    } else {
                        address
                    };
                    pair.both(|cpu| {
                        cpu.regs[1] = base;
                        set_traps(cpu, aligned, false);
                    });
                    pair.run_described(10, || format!("{access:x?} at {address:#x} {aligned}"));
                }
            }
        }
    }
}

/// A list that faults in the middle has loaded nothing.
#[test]
fn register_lists_fault_precisely() {
    let mut random = Random::new(0x1157);
    let mut pair = Pair::new(CortexMVariant::CortexM4);
    let forms = [
        0xE8B1, // ldmia.w r1!
        0xE891, // ldmia.w r1
        0xE931, // ldmdb r1!
        0xE911, // ldmdb r1
        0xE8A1, // stmia.w r1!
        0xE881, // stmia.w r1
        0xE921, // stmdb r1!
        0xE901, // stmdb r1
    ];
    for form in forms {
        let load = form & 0x10 != 0;
        for _ in 0..24 {
            // At least two registers, without the base and not SP.
            let list = (random.next() & 0x5FFD) as u16 | 0x44;
            let list = if load && random.below(3) == 0 {
                list & 0xBFFF | 0x8000
            } else {
                list
            };
            pair.prepare(&mut random, &[0x3001, form, list, 0x3001, BKPT]);
            for address in [
                DATA + 0x80,
                DATA + 0x1000,
                DATA + 0xFF4,
                DATA + 0x101,
                DATA + 0x102,
                END - 16,
                END - 4,
                END + 4,
                END + 16,
                4,
                0xFFFF_FFF8,
            ] {
                pair.randomize(&mut random);
                pair.enter(CODE, 0);
                pair.set(1, address);
                pair.run_described(10, || format!("{form:x} {list:x} at {address:#x}"));
            }
        }
    }
}

/// The longest lists, which save and restore all registers.
#[test]
fn stack_lists_fault_precisely() {
    let lists: [&[u16]; 4] = [
        // push.w {r0-r12, lr}; pop.w {r0-r12, lr}
        &[0xE92D, 0x5FFF, 0xE8BD, 0x5FFF],
        // push.w {r1-r12, lr}; pop.w {r2-r12, lr}
        &[0xE92D, 0x5FFE, 0xE8BD, 0x5FFC],
        // stmia.w r0, {r0-r12, lr}; ldmia.w r0, {r0-r12, lr}
        &[0xE880, 0x5FFF, 0xE890, 0x5FFF],
        // push.w {r0-r12, lr}; mov.w lr, #0; pop.w {r0-r12, pc}, which leaves
        // Thumb state for even values of LR
        &[0xE92D, 0x5FFF, 0xF04F, 0x0E00, 0xE8BD, 0x9FFF],
    ];
    let mut random = Random::new(0x14_1157);
    let mut pair = Pair::new(CortexMVariant::CortexM4);
    for list in lists {
        let mut code = vec![0x3001];
        code.extend(list);
        code.extend([0x3001, BKPT]);
        pair.prepare(&mut random, &code);
        for address in [
            DATA + 0x100,
            DATA + 0x1000,
            DATA + 0x1010,
            DATA + 0x1034,
            END - 0x38,
            END - 0x34,
            END,
            END + 4,
            END + 0x38,
            CODE + 0x38,
            0,
            8,
        ] {
            pair.randomize(&mut random);
            pair.enter(CODE, 0);
            pair.set(0, address.wrapping_sub(1));
            pair.set(14, CODE + 0x101);
            pair.both(|cpu| {
                cpu.sp_main = address;
                cpu.sp_process = address;
            });
            pair.run_described(10, || format!("{list:x?} at {address:#x}"));
            pair.both(|cpu| cpu.xpsr |= XPSR_T);
        }
        assert_eq!(stats(&pair.native).failed, 0, "{list:x?}");
    }
}

/// LDRD and STRD require word alignment in every mode.
#[test]
fn dual_accesses_fault_precisely() {
    let mut random = Random::new(0xD0A1);
    let mut pair = Pair::new(CortexMVariant::CortexM4);
    // ldrd/strd r2, r3 with the base r1: [r1, #8]!, [r1], #-8, [r1, #-8]
    for form in [0xE9F1, 0xE9E1, 0xE871, 0xE861, 0xE951, 0xE941] {
        pair.prepare(&mut random, &[0x3001, form, 0x2302, 0x3001, BKPT]);
        for base in [
            DATA,
            DATA + 2,
            DATA + 0xFFC,
            DATA + 0x1004,
            END - 8,
            END - 4,
            END,
            END + 8,
            0xFFFF_FFFC,
        ] {
            pair.randomize(&mut random);
            pair.enter(CODE, 0);
            pair.set(1, base);
            pair.run_described(10, || format!("{form:x} at {base:#x}"));
        }
    }
}

#[test]
fn faults_report_the_access() {
    // ldr r0, [r1]; str r0, [r1]
    for (code, access) in [(0x6808, AccessType::Read), (0x6008, AccessType::Write)] {
        let mut pair = Pair::m4(&[0x3201, 0x3201, code, 0x3201, BKPT]);
        pair.set(1, END + 0x20);
        let progress = pair.run(100);
        let stop = progress.stop.unwrap();
        assert_eq!(progress.steps, 3);
        assert_eq!(stop.pc, CODE + 4);
        assert_eq!(
            stop.result,
            Err(Fault::Bus {
                address: END + 0x20,
                access,
            })
        );
        assert_eq!(pair.native.regs[2], 2);
        assert_eq!(pair.native.insn_count, 2);
    }
}

#[test]
fn divisions_by_zero_trap_when_enabled() {
    for trap in [false, true] {
        for signed in [false, true] {
            let opcode = if signed { 0xFB90 } else { 0xFBB0 };
            let mut pair = Pair::m4(&[0x3001, opcode, 0xF3F1, 0x3001, BKPT]);
            pair.both(|cpu| set_traps(cpu, false, trap));
            for divisor in [0, 1, u32::MAX] {
                pair.both(|cpu| {
                    cpu.set_pc(CODE.into());
                    cpu.regs[0] = 0x7FFF_FFFF;
                    cpu.regs[1] = divisor;
                });
                let stop = pair.run(100).stop.unwrap();
                assert_eq!(
                    stop.result == Err(Fault::DivideByZero),
                    trap && divisor == 0
                );
            }
        }
    }
}

/// Atomic additions, with other accesses between the exclusives.
#[test]
fn exclusives_use_the_monitor() {
    let mut random = Random::new(0xE8C);
    let add = [
        0xE851, 0x0F01, // retry: ldrex r0, [r1, #4]
        0x3003, // adds r0, #3
        0xE841, 0x0201, // strex r2, r0, [r1, #4]
        0x2A00, // cmp r2, #0
        0xD1F7, // bne retry
        0x3C01, // subs r4, #1
        0xD1F5, // bne retry
        BKPT,
    ];
    let mut pair = Pair::m4(&add);
    pair.set(1, DATA);
    pair.set(4, 100);
    pair.run(10_000);
    assert_eq!(
        pair.native.memory().read_u32(u64::from(DATA) + 4).unwrap(),
        300
    );

    let between: [&[u16]; 6] = [
        &[],
        &[0x6048],         // str r0, [r1, #4]
        &[0x6808],         // ldr r0, [r1]
        &[0xF3BF, 0x8F2F], // clrex
        &[0xE841, 0x3200], // strex r2, r3, [r1]
        &[0xE8D1, 0x5F4F], // ldrexb r5, [r1]
    ];
    for access in between {
        for (load, store) in [
            ([0xE851, 0x0F01], [0xE841, 0x0201]),
            ([0xE8D1, 0x0F4F], [0xE8C1, 0x0F42]),
            ([0xE8D1, 0x0F5F], [0xE8C1, 0x0F52]),
        ] {
            let mut code = load.to_vec();
            code.extend(access);
            code.extend(store);
            // str r0, [r1, #8]; the reservation is gone.
            code.extend([0x6088, store[0], store[1], BKPT]);
            let mut pair = Pair::new(CortexMVariant::CortexM4);
            for offset in [0, 1, 2, 0xFFC, 0xFFF] {
                pair.prepare(&mut random, &code);
                pair.enter(CODE, 0);
                pair.set(1, DATA + offset);
                pair.run_described(100, || format!("{code:x?} at {offset}"));
            }
        }
    }
}

/// The region changes an instruction behind the store, in front of it, and
/// one it has already executed.
#[test]
fn stores_change_running_code() {
    // The replaced instruction, as an offset from CODE.
    for target in [2, 10, 12, 0x200] {
        let mut pair = Pair::m4(&[
            0x3101, // loop: adds r1, #1
            0x3202, // adds r2, #2
            0x8033, // strh r3, [r6]
            0x3801, // subs r0, #1
            0xBF00, // nop
            0x3401, // adds r4, #1
            0x3501, // adds r5, #1
            0x2800, // cmp r0, #0
            0xD1F6, // bne loop
            BKPT,
        ]);
        pair.set(0, 40);
        // adds r7, #1
        pair.set(3, 0x3701);
        pair.set(6, CODE + target);
        pair.run(1000);
        assert_eq!(pair.native.regs[0], 0);
        assert_eq!(pair.native.regs[7] != 0, target != 0x200);
    }
}

/// Code that writes itself again and again stays correct, whichever engine
/// executes it.
#[test]
fn generated_code_is_compiled_again() {
    let mut pair = Pair::m4(&[
        0x8031, // loop: strh r1, [r6]
        0x47B8, // blx r7
        0x3101, // adds r1, #1
        0x3801, // subs r0, #1
        0xD1FA, // bne loop
        BKPT,
    ]);
    // adds r2, #n; bx lr
    pair.code(CODE + 0x800, &[0x3200, 0x4770]);
    pair.set(0, 200);
    pair.set(1, 0x3200);
    pair.set(6, CODE + 0x800);
    pair.set(7, CODE + 0x801);
    pair.run(100_000);
    assert_eq!(pair.native.regs[2], (0..200).sum::<u32>());
}

/// Data in the page of the code, which native code writes without leaving
/// the region unless it holds instructions.
#[test]
fn data_beside_code_is_written_natively() {
    let mut pair = Pair::m4(&[
        0x6030, // loop: str r0, [r6]
        0x6872, // ldr r2, [r6, #4]
        0x1812, // adds r2, r2, r0
        0x6072, // str r2, [r6, #4]
        0x3801, // subs r0, #1
        0xD1F9, // bne loop
        BKPT,
    ]);
    pair.set(0, 100);
    pair.set(6, CODE + 0x400);
    pair.run(100_000);
    assert_eq!(pair.native.regs[2], 5050);
    assert_eq!(stats(&pair.native).entries, 1);
}

/// Register lists of all lengths at the end of a block, where the flags of an
/// earlier instruction have to be complete.
#[test]
fn long_lists_end_blocks() {
    let mut random = Random::new(0x115_7E4D);
    for list in (0..=12).map(|high| ((1u32 << (high + 1)) - 1) & !0x90) {
        if list.count_ones() < 2 {
            continue;
        }
        for form in [0xE894_0000, 0xE884_0000] {
            let [first, second] = wide(form | list);
            let mut pair = Pair::new(CortexMVariant::CortexM4);
            pair.prepare(
                &mut random,
                &[
                    0x277F, // movs r7, #127, which does not change C
                    first, second, // ldm.w or stm.w r4, {...}
                    0xD9FF, // back: bls .+2
                    0x3F05, // subs r7, #5
                    0xD5FC, // bpl back
                ],
            );
            pair.set(4, DATA);
            pair.enter(CODE, 0);
            pair.run(1000);
            assert_eq!(stats(&pair.native).failed, 0, "{list:#x}");
        }
    }
}

/// A device that keeps what is written to it.
#[derive(Debug)]
struct Recorder(Arc<Mutex<Vec<(u64, u64)>>>);

impl MmioHandler for Recorder {
    fn read(&mut self, _offset: u64, _size: usize) -> MemResult<u64> {
        Ok(0)
    }

    fn write(&mut self, offset: u64, _size: usize, value: u64) -> MemResult<()> {
        self.0.lock().unwrap().push((offset, value));
        Ok(())
    }

    fn name(&self) -> &str {
        "recorder"
    }
}

/// [`StandardMemory`] with a device behind its RAM. Native code writes the
/// device exactly once for every store.
#[test]
fn standard_memory_runs_natively() {
    for verify in [false, true] {
        let logs = [Arc::default(), Arc::default()];
        let [native, interpreted] = logs.each_ref().map(|log| {
            let mut memory = StandardMemory::with_ram(0, MEMORY_SIZE);
            let device = Recorder(Arc::clone(log));
            memory.register_mmio(END.into(), 0x100, Box::new(device));
            new_cpu_with(CortexMVariant::CortexM4, memory)
        });
        let mut pair = Pair::of(native, interpreted);
        pair.native.jit.as_mut().unwrap().verify = verify;
        pair.code(
            CODE,
            &[
                0x6030, // loop: str r0, [r6]
                0x686A, // ldr r2, [r5, #4]
                0x1812, // adds r2, r2, r0
                0x606A, // str r2, [r5, #4]
                0x3801, // subs r0, #1
                0xD1F9, // bne loop
                0x6831, // ldr r1, [r6], which the device refuses
                BKPT,
            ],
        );
        pair.set(0, 100);
        pair.set(5, DATA);
        pair.set(6, END + 4);
        let progress = pair.run(100_000);
        assert_eq!(
            progress.stop.unwrap().result,
            Err(Fault::Bus {
                address: END + 4,
                access: AccessType::Read,
            })
        );
        let [native, interpreted] = logs.map(|log| log.lock().unwrap().clone());
        assert_eq!(native, interpreted);
        assert_eq!(native.len(), 400);
        // The interpreter executes the stores to the device for the comparison.
        let least = if verify { 400 } else { 590 };
        assert!(stats(&pair.native).native >= least);
    }
}

/// The host replaces code between two runs.
#[test]
fn the_host_changes_code() {
    let mut pair = Pair::m4(&[0x3001, 0x3001, BKPT]);
    pair.run(100);
    assert_eq!(pair.native.regs[0], 2);
    pair.code(CODE + 2, &[0x3005]);
    pair.both(|cpu| cpu.set_pc(CODE.into()));
    pair.run(100);
    assert_eq!(pair.native.regs[0], 8);
}

/// Literal loads and their alignment.
#[test]
fn literals_are_read_from_memory() {
    for start in [CODE, CODE + 2] {
        let mut pair = Pair::m4(&[]);
        let code = [
            0x4902, // ldr r1, [pc, #8]
            0xF8DF, 0x2006, // ldr.w r2, [pc, #6]
            0xF85F, 0x3006, // ldr.w r3, [pc, #-6]
            0xA401, // adr r4, .+8
            0xE9DF, 0x5601, // ldrd r5, r6, [pc, #4]
            BKPT, 0x1234, 0x5678, 0x9ABC, 0xDEF0,
        ];
        pair.code(start, &code);
        for trap in [false, true] {
            pair.both(|cpu| {
                cpu.set_pc(start.into());
                set_traps(cpu, trap, false);
            });
            pair.run(100);
        }
    }
}
