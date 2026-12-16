//! HVM Tables 7-1 and 9-2..4, and the Linux v6.12 Comet boot ABI.
//! The instruction at VA 0x1004 must be fetched through the newly installed
//! map. Its old physical location holds an invalid word. No host mapping is
//! involved in constructing the page tables or forming the expected bytes.
#[path = "hvx_devices.rs"]
mod hvx_devices;
#[path = "hvx_regions.rs"]
mod hvx_regions;

use super::packet_memory::{context, function_at, regs};
use rax::config::{Endianness, HexagonIsa};
use rax::error::Error;
use rax::isa::hexagon::{HexagonHvm, HexagonHvmFault, HexagonVcpu};
use rax::smir::ir::context::ArchRegState;
use rax::smir::ir::memory::SmirMemory;
use rax::smir::optimize::OptLevel;
use rax::smir::{BlockResult, ExitReason, FlatMemory, SmirContext, SmirInterpreter};
use rax::vm::snapshot::EmulatorState;
use rax::vm::vcpu::{CpuState, HexagonRegisters, VCpu, VcpuExit};
use std::sync::Arc;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

const LEVELS: [OptLevel; 3] = [OptLevel::O0, OptLevel::O1, OptLevel::O2];
const NEW: u32 = 0x5480_c10c; // trap1(#11)
const CLEAR: u32 = 0x5480_c108; // trap1(#10)
const LOAD: u32 = 0x9184_c003; // R3 = memw(R4)
const STORE: u32 = 0xa185_c600; // memw(R5) = R6
const LL: u32 = 0x9204_c003; // R3 = memw_locked(R4)
const SC: u32 = 0xa0a5_c600; // memw_locked(R5,P0) = R6
const DATA: u32 = 0x0123_4567;
const VALUE: u32 = 0xfedc_ba98;
const RAM: usize = 0xa000;

fn put(image: &mut [u8], at: usize, value: u32) {
    image[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn fixture(words: &[u32]) -> (Vec<u8>, HexagonRegisters) {
    let mut image = vec![0; RAM];
    put(&mut image, 0x1000, NEW);
    put(&mut image, 0x2000, 0x3000);
    put(&mut image, 0x3004, 0x4800); // execute-only code
    put(&mut image, 0x3010, 0x6600); // VA 0x4000 and 0x5000 alias
    put(&mut image, 0x3014, 0x6600);
    put(&mut image, 0x3018, 0x8600); // next virtual page is discontiguous
    put(&mut image, 0x6000, DATA);
    for (index, word) in words.iter().enumerate() {
        put(&mut image, 0x4004 + 4 * index, *word);
    }
    let mut before = HexagonRegisters::default();
    before.set_pc(0x1000);
    before.r[0] = 0x2000;
    before.r[1] = 1;
    before.r[4] = 0x4000;
    before.r[5] = 0x5000;
    before.r[6] = VALUE;
    before.r[8] = 0x8888_8888;
    (image, before)
}

fn direct(image: &[u8], before: &HexagonRegisters) -> (HexagonVcpu, Arc<GuestMemoryMmap>) {
    let mem = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), image.len())]).unwrap());
    mem.write_slice(image, GuestAddress(0)).unwrap();
    let mut cpu = HexagonVcpu::new_hvm(0, mem.clone(), HexagonIsa::V68, Endianness::Little);
    cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
    assert!(cpu.step_insn().unwrap().is_none());
    assert_eq!(cpu.current_pc(), 0x1004);
    assert_eq!(regs(&cpu).r[0], 0);
    (cpu, mem)
}

fn run(ctx: &mut SmirContext, mem: &mut FlatMemory, words: &[u32], level: OptLevel) -> BlockResult {
    let f = function_at(words, level, HexagonIsa::V68, ctx.pc);
    SmirInterpreter::new().execute_block(ctx, mem, f.entry_block().unwrap())
}

fn lifted(image: &[u8], before: &HexagonRegisters, level: OptLevel) -> (SmirContext, FlatMemory) {
    let mut mem = FlatMemory::new(image.len());
    mem.load(0, image);
    let mut ctx = context(before);
    let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
        unreachable!()
    };
    h.hvm = Some(HexagonHvm::default());
    let result = run(&mut ctx, &mut mem, &[NEW], level);
    assert!(
        matches!(result, BlockResult::Continue(0x1004)),
        "{result:?}"
    );
    assert_eq!(ctx.insn_count, 1);
    let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
        unreachable!()
    };
    assert_eq!(h.r[0], 0);
    (ctx, mem)
}

fn step(ctx: &mut SmirContext, mem: &mut FlatMemory, words: &[u32], level: OptLevel) {
    let result = run(ctx, mem, words, level);
    assert!(
        matches!(result, BlockResult::Exit(ExitReason::Halt)),
        "{result:?}"
    );
}

#[test]
fn same_packet_forwarding_and_locked_pairs_follow_physical_aliases() {
    // LLVM 22: { memw(R5)=R6; R3=memw(R4) }:mem_noshuf
    for (words, packets) in [([0xa185_4600, LOAD], 1), ([LL, SC], 2)] {
        let (image, before) = fixture(&words);
        let (mut cpu, mem) = direct(&image, &before);
        for _ in 0..packets {
            assert!(cpu.step_insn().unwrap().is_none());
        }
        let expected = if packets == 1 { VALUE } else { DATA };
        assert_eq!(regs(&cpu).r[3], expected);
        assert_eq!(regs(&cpu).p[0], if packets == 1 { 0 } else { 0xff });
        assert_eq!(
            mem.read_obj::<[u8; 4]>(GuestAddress(0x6000)).unwrap(),
            VALUE.to_le_bytes()
        );
        for level in LEVELS {
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            {
                let (mut native, ram) = direct(&image, &before);
                for _ in 0..packets {
                    assert!(native.step_jit(level).unwrap().is_none());
                }
                let actual = regs(&native);
                assert_eq!(
                    (actual.r[3], actual.p[0]),
                    (expected, if packets == 1 { 0 } else { 0xff })
                );
                assert_eq!(
                    ram.read_obj::<[u8; 4]>(GuestAddress(0x6000)).unwrap(),
                    VALUE.to_le_bytes()
                );
                let expected_native = if std::env::var_os("RAX_NO_JIT").is_none() {
                    packets
                } else {
                    0
                };
                assert_eq!(native.jit_stats().native_packets, expected_native);
            }
            let (mut ctx, mut mem) = lifted(&image, &before, level);
            step(&mut ctx, &mut mem, &words, level);
            assert_eq!(ctx.insn_count, 1 + packets);
            let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                unreachable!()
            };
            assert_eq!(
                (h.r[3], h.p[0]),
                (expected, if packets == 1 { 0 } else { 0xff })
            );
            let mut stored = [0; 4];
            mem.read(0x6000, &mut stored).unwrap();
            assert_eq!(stored, VALUE.to_le_bytes());
        }
    }
}

#[test]
fn changed_table_entries_and_failed_map_replacement_preserve_the_active_map() {
    for number in [NEW, CLEAR] {
        let (mut image, before) = fixture(&[LOAD, number, LOAD]);
        put(&mut image, 0x8000, VALUE);
        let (mut cpu, mem) = direct(&image, &before);
        assert!(cpu.step_insn().unwrap().is_none());
        assert_eq!(regs(&cpu).r[3], DATA);
        let mut input = regs(&cpu);
        input.r[0] = 0x4000;
        input.r[1] = 0x1000; // valid flush length, unsupported map type
        cpu.update_state(&CpuState::hexagon(input)).unwrap();
        mem.write_slice(&0x8200u32.to_le_bytes(), GuestAddress(0x3010))
            .unwrap();
        assert!(cpu.step_insn().unwrap().is_none());
        let status = if number == CLEAR { 0 } else { u32::MAX };
        assert_eq!(regs(&cpu).r[0], status);
        assert!(cpu.step_insn().unwrap().is_none());
        assert_eq!(regs(&cpu).r[3], VALUE);
        for level in LEVELS {
            let (mut ctx, mut mem) = lifted(&image, &before, level);
            step(&mut ctx, &mut mem, &[LOAD], level);
            let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
                unreachable!()
            };
            assert_eq!(h.r[3], DATA);
            h.r[0] = 0x4000;
            h.r[1] = 0x1000;
            mem.load(0x3010, &0x8200u32.to_le_bytes());
            assert!(matches!(
                run(&mut ctx, &mut mem, &[number], level),
                BlockResult::Continue(0x100c)
            ));
            step(&mut ctx, &mut mem, &[LOAD], level);
            let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                unreachable!()
            };
            assert_eq!((h.r[0], h.r[3]), (status, VALUE));
        }
    }
}

#[test]
fn split_vector_access_uses_both_pages_and_rolls_back_the_whole_packet() {
    // { R8=#55; vmemu(R5)=V0 } spans VA 0x5fc0..0x603f inclusive.
    let words = [0x7800_46e8, 0x2825_c0e0];
    for writable in [false, true] {
        let (mut image, mut before) = fixture(&words);
        before.r[5] = 0x5fc0;
        before.v[0] = std::array::from_fn(|i| 0x0302_0100 + 0x0404_0404 * i as u32);
        if !writable {
            put(&mut image, 0x3018, 0x8200);
        }
        let (mut cpu, mem) = direct(&image, &before);
        let first = regs(&cpu);
        let result = cpu.step_insn();
        let mut expected = image.clone();
        if writable {
            assert!(result.unwrap().is_none());
            assert_eq!(regs(&cpu).r[8], 55);
            for i in 0..64 {
                expected[0x6fc0 + i] = i as u8;
                expected[0x8000 + i] = (64 + i) as u8;
            }
        } else {
            assert!(
                matches!(
                    result,
                    Err(Error::PageFault {
                        vaddr: 0x6000,
                        error_code: 0x23
                    })
                ),
                "{result:?}"
            );
            assert_eq!(regs(&cpu).r, first.r);
            assert_eq!(cpu.current_pc(), 0x1004);
            assert_eq!(cpu.instruction_count(), 1);
        }
        let mut bytes = vec![0; RAM];
        mem.read_slice(&mut bytes, GuestAddress(0)).unwrap();
        assert!(bytes == expected, "direct split vector store");
        for level in LEVELS {
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            {
                let (mut native, ram) = direct(&image, &before);
                let result = native.step_jit(level);
                if writable {
                    assert!(result.unwrap().is_none());
                } else {
                    assert!(
                        matches!(
                            result,
                            Err(Error::PageFault {
                                vaddr: 0x6000,
                                error_code: 0x23
                            })
                        ),
                        "{level:?} {result:?}"
                    );
                }
                let stats = native.jit_stats();
                if std::env::var_os("RAX_NO_JIT").is_none() {
                    assert_eq!(
                        (stats.compilations, stats.fallbacks, stats.native_packets),
                        (1, 0, u64::from(writable))
                    );
                }
                assert_eq!(native.instruction_count(), cpu.instruction_count());
                assert_eq!(regs(&native).r, regs(&cpu).r);
                ram.read_slice(&mut bytes, GuestAddress(0)).unwrap();
                assert!(bytes == expected, "{level:?} native split vector store");
            }
            let (mut ctx, mut mem) = lifted(&image, &before, level);
            let result = run(&mut ctx, &mut mem, &words, level);
            let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                unreachable!()
            };
            if writable {
                assert!(
                    matches!(result, BlockResult::Exit(ExitReason::Halt)),
                    "{result:?}"
                );
                assert_eq!(h.r[8], 55);
            } else {
                assert!(
                    matches!(
                        result,
                        BlockResult::Exit(ExitReason::HexagonHvmFault {
                            pc: 0x1004,
                            fault: HexagonHvmFault::Access {
                                address: 0x6000,
                                cause: 0x23
                            }
                        })
                    ),
                    "{result:?}"
                );
                assert_eq!((ctx.pc, ctx.insn_count), (0x1004, 1));
                assert_eq!(h.r, first.r);
            }
            mem.read(0, &mut bytes).unwrap();
            assert!(bytes == expected, "{level:?} split vector store");
        }
    }
}

#[test]
fn load_reads_a_discontiguous_line_in_virtual_byte_order() {
    let (mut image, mut before) = fixture(&[0x2804_c0e0]); // V0=vmemu(R4)
    before.r[4] = 0x5fc0;
    image[0x6fc0..0x7000].fill(0x15);
    image[0x7000..0x7040].fill(0x77);
    image[0x8000..0x8040].fill(0xa6);
    let (mut cpu, _) = direct(&image, &before);
    assert!(cpu.step_insn().unwrap().is_none());
    let expected = regs(&cpu);
    assert_eq!(expected.v[0][..16], [0x1515_1515; 16]);
    assert_eq!(expected.v[0][16..], [0xa6a6_a6a6; 16]);
    let ArchRegState::Hexagon(reference) = context(&expected).arch_regs else {
        unreachable!()
    };
    for level in LEVELS {
        let (mut ctx, mut mem) = lifted(&image, &before, level);
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        {
            let (mut native, _) = direct(&image, &before);
            assert!(native.step_jit(level).unwrap().is_none());
            assert_eq!(regs(&native).v, expected.v);
            assert_eq!(
                native.jit_stats().native_packets,
                u64::from(std::env::var_os("RAX_NO_JIT").is_none())
            );
        }
        step(&mut ctx, &mut mem, &[0x2804_c0e0], level);
        let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
            unreachable!()
        };
        assert_eq!(h.v, reference.v);
    }
}

#[test]
fn forbidden_scalar_access_and_masked_store_are_precise() {
    for (words, slot, pte, address, cause) in [
        (
            &[0x7800_46e8, 0x9b84_c023][..],
            0x3010,
            0x6400,
            0x4000,
            0x22,
        ),
        (&[STORE][..], 0x3014, 0x6200, 0x5000, 0x23),
        // memw(R4)+=R5 needs both read and write permission.
        (&[0x3e44_c005][..], 0x3010, 0x6400, 0x4000, 0x22),
        (&[0x3e44_c005][..], 0x3010, 0x6200, 0x4000, 0x23),
        // if (Q0) vmem(R5)=V0 with every byte masked off, V69 HVX §3.6.
        (&[0x2885_c000][..], 0x3014, 0x6200, 0x5000, 0x23),
        // Device pages still undergo the permission check first.
        (&[0x2804_c000][..], 0x3010, 0x6500, 0x4000, 0x22),
        (&[0x2885_c000][..], 0x3014, 0x6300, 0x5000, 0x23),
        // Scatter-add requires write permission before its internal read.
        (&[0x2f24_c182][..], 0x3010, 0x6300, 0x4000, 0x23),
        (&[0x2f24_c182][..], 0x3010, 0x6000, 0x4000, 0x23),
        (&[LOAD][..], 0x3010, 0xe200, 0x4000, 0x22), // absent logical page
    ] {
        let (mut image, mut before) = fixture(words);
        before.c[6] = 3;
        put(&mut image, slot, pte);
        let (mut cpu, mem) = direct(&image, &before);
        let entry = regs(&cpu);
        let result = cpu.step_insn();
        assert!(
            matches!(result, Err(Error::PageFault { vaddr, error_code }) if vaddr == u64::from(address) && error_code == u64::from(cause)),
            "{result:?}"
        );
        assert_eq!(cpu.current_pc(), 0x1004);
        assert_eq!(regs(&cpu).r, entry.r);
        assert_eq!(
            mem.read_obj::<[u8; 4]>(GuestAddress(0x6000)).unwrap(),
            DATA.to_le_bytes()
        );
        for level in LEVELS {
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            {
                let (mut native, ram) = direct(&image, &before);
                let result = native.step_jit(level);
                assert!(
                    matches!(result, Err(Error::PageFault { vaddr, error_code })
                        if vaddr == u64::from(address) && error_code == u64::from(cause)),
                    "{level:?} {result:?}"
                );
                if std::env::var_os("RAX_NO_JIT").is_none() {
                    let stats = native.jit_stats();
                    assert_eq!(
                        (stats.compilations, stats.fallbacks, stats.native_packets),
                        (1, 0, 0)
                    );
                }
                assert_eq!(native.instruction_count(), 1);
                assert_eq!(regs(&native).r, entry.r);
                let mut bytes = vec![0; RAM];
                ram.read_slice(&mut bytes, GuestAddress(0)).unwrap();
                assert!(bytes == image, "{level:?} store leaked on access fault");
            }
            let (mut ctx, mut mem) = lifted(&image, &before, level);
            let result = run(&mut ctx, &mut mem, words, level);
            assert!(
                matches!(result, BlockResult::Exit(ExitReason::HexagonHvmFault {
                pc: 0x1004, fault: HexagonHvmFault::Access { address: a, cause: c }
            }) if (a, c) == (address, cause)),
                "{level:?} {result:?}"
            );
            let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                unreachable!()
            };
            assert_eq!(h.r, entry.r);
            assert_eq!((ctx.pc, ctx.insn_count), (0x1004, 1));
        }
    }
}

#[test]
fn fetch_permissions_and_bad_tables_are_distinct_from_cancelled_loads() {
    let (mut image, before) = fixture(&[0x9b84_e023]); // if (P0) R3 = memw(R4++#4)
    put(&mut image, 0x3010, 0);
    let (mut cpu, _) = direct(&image, &before);
    assert!(cpu.step_insn().unwrap().is_none());
    assert_eq!(regs(&cpu).r[4], 0x4000);
    for level in LEVELS {
        let (mut ctx, mut mem) = lifted(&image, &before, level);
        step(&mut ctx, &mut mem, &[0x9b84_e023], level);
        let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
            unreachable!()
        };
        assert_eq!(h.r[4], 0x4000);
    }
    put(&mut image, 0x3004, 0x4600);
    let (mut cpu, _) = direct(&image, &before);
    assert!(matches!(
        cpu.step_insn(),
        Err(Error::PageFault {
            vaddr: 0x1004,
            error_code: 0x11
        })
    ));
    for level in LEVELS {
        let (mut ctx, mut mem) = lifted(&image, &before, level);
        let result = run(&mut ctx, &mut mem, &[0x9b84_e023], level);
        assert!(
            matches!(
                result,
                BlockResult::Exit(ExitReason::HexagonHvmFault {
                    pc: 0x1004,
                    fault: HexagonHvmFault::Access {
                        address: 0x1004,
                        cause: 0x11
                    }
                })
            ),
            "{result:?}"
        );
    }
    put(&mut image, 0x2000, 0x10000);
    let (mut cpu, _) = direct(&image, &before);
    assert!(matches!(
        cpu.step_insn(),
        Err(Error::HexagonMachineCheck {
            cause: 3,
            address: 0x10004
        })
    ));
    for level in LEVELS {
        let (mut ctx, mut mem) = lifted(&image, &before, level);
        let result = run(&mut ctx, &mut mem, &[0x9b84_e023], level);
        assert!(
            matches!(
                result,
                BlockResult::Exit(ExitReason::HexagonHvmFault {
                    pc: 0x1004,
                    fault: HexagonHvmFault::InvalidMap {
                        descriptor: 0x10004
                    }
                })
            ),
            "{result:?}"
        );
    }
}

#[test]
fn mapped_mmio_and_checkpoints_keep_logical_targets_and_guest_addresses() {
    let (mut image, before) = fixture(&[0x9b84_c023, STORE]); // R3=memw(R4++#4), store
    put(&mut image, 0x3010, 0xf000_0200);
    put(&mut image, 0x3014, 0xf000_0400);
    let (mut source, mem) = direct(&image, &before);
    assert!(matches!(
        source.step_insn().unwrap(),
        Some(VcpuExit::MmioRead {
            addr: 0xf000_0000,
            size: 4
        })
    ));
    let raw = source.capture_backend_context().unwrap().unwrap();
    assert_eq!(&raw.data[..8], b"RAXHM005");
    let state = source.get_state().unwrap();
    let mut target = HexagonVcpu::new_hvm(0, mem.clone(), HexagonIsa::V68, Endianness::Little);
    let mut flat = HexagonVcpu::new(0, mem.clone(), HexagonIsa::V68, Endianness::Little);
    let emulator = EmulatorState::default();
    let bare = flat.capture_backend_context().unwrap().unwrap();
    assert!(
        flat.restore_checkpoint_context(&state, &emulator, Some(&raw))
            .is_err()
    );
    assert!(
        target
            .restore_checkpoint_context(&state, &emulator, Some(&bare))
            .is_err()
    );
    assert!(
        target
            .restore_checkpoint_context(&state, &emulator, None)
            .is_err()
    );
    target
        .restore_checkpoint_context(&state, &emulator, Some(&raw))
        .unwrap();
    target.complete_io_in(&DATA.to_le_bytes());
    assert!(target.step_insn().unwrap().is_none());
    assert_eq!((regs(&target).r[3], regs(&target).r[4]), (DATA, 0x4004));
    assert!(
        matches!(target.step_insn().unwrap(), Some(VcpuExit::MmioWrite {
        addr: 0xf000_0000, data
    }) if data == VALUE.to_le_bytes())
    );
    put(&mut image, 0x3014, 0x6600);
    mem.write_slice(&image[0x3014..0x3018], GuestAddress(0x3014))
        .unwrap();
    assert!(target.step_insn().unwrap().is_none());
    assert_eq!(target.current_pc(), 0x100c);
    assert_eq!(
        mem.read_obj::<[u8; 4]>(GuestAddress(0x6000)).unwrap(),
        DATA.to_le_bytes()
    );
}

#[test]
fn big_endian_descriptors_and_scalars_preserve_register_pair_order() {
    // The guest byte order applies to each scalar as a whole. The even
    // register is still the low half for a 64-bit load, including an LL.
    for (load, store, size, low, high) in [
        (0x9144_c003, 0xa145_c600, 2, 0, 0xffff_8123),
        (LOAD, STORE, 4, 0, 0x8123_4567),
        (LL, SC, 4, 0, 0x8123_4567),
        (0x91c4_c002, 0xa1c5_c600, 8, 0x89ab_cdef, 0x8123_4567),
        (0x9204_d002, 0xa0e5_c600, 8, 0x89ab_cdef, 0x8123_4567),
    ] {
        let (mut image, mut before) = fixture(&[load, store]);
        before.r[7] = 0x7654_3210;
        for at in [
            0x1000, 0x2000, 0x3004, 0x3010, 0x3014, 0x3018, 0x4004, 0x4008,
        ] {
            image[at..at + 4].reverse();
        }
        image[0x6000..0x6008].copy_from_slice(&0x8123_4567_89ab_cdefu64.to_be_bytes());
        let value = 0x7654_3210_fedc_ba98u64.to_be_bytes();
        let mem = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), RAM)]).unwrap());
        mem.write_slice(&image, GuestAddress(0)).unwrap();
        let mut cpu = HexagonVcpu::new_hvm(0, mem.clone(), HexagonIsa::V68, Endianness::Big);
        cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
        for _ in 0..3 {
            assert!(cpu.step_insn().unwrap().is_none());
        }
        let mut bytes = vec![0; size];
        mem.read_slice(&mut bytes, GuestAddress(0x6000)).unwrap();
        assert_eq!(regs(&cpu).r[2..4], [low, high]);
        assert_eq!(bytes, &value[8 - size..]);
        for level in LEVELS {
            let mut ctx = context(&before);
            let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
                unreachable!()
            };
            h.hvm = Some(HexagonHvm::new(Endianness::Big));
            let mut mem = FlatMemory::new(RAM);
            mem.load(0, &image);
            assert!(matches!(
                run(&mut ctx, &mut mem, &[NEW], level),
                BlockResult::Continue(0x1004)
            ));
            // The lifter takes canonical instruction bytes for either guest.
            step(&mut ctx, &mut mem, &[load, store], level);
            let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                unreachable!()
            };
            assert_eq!(h.r[2..4], [low, high], "load {load:08x}, {level:?}");
            mem.read(0x6000, &mut bytes).unwrap();
            assert_eq!(bytes, &value[8 - size..], "store {store:08x}, {level:?}");
        }
    }
}

#[test]
fn malformed_trap_group_never_installs_a_map_or_writes_a_register() {
    for words in [
        [0x7800_46e8, NEW],
        [NEW & !0x8000, 0x7800_c6e8],
        [0x0000_4000, NEW],
    ] {
        let (mut image, before) = fixture(&[]);
        put(&mut image, 0x1000, words[0]);
        put(&mut image, 0x1004, words[1]);
        let mem = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), RAM)]).unwrap());
        mem.write_slice(&image, GuestAddress(0)).unwrap();
        let mut cpu = HexagonVcpu::new_hvm(0, mem, HexagonIsa::V68, Endianness::Little);
        cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
        assert!(matches!(
            cpu.step_insn(),
            Err(Error::InvalidInstruction { pc: 0x1000, .. })
        ));
        assert_eq!(regs(&cpu).r, before.r);
        assert_eq!(cpu.current_pc(), 0x1000);
        assert_eq!(cpu.instruction_count(), 0);
        // HVM §5.2 terminates execution before a vector has been registered.
        assert!(matches!(cpu.step_insn(), Ok(Some(VcpuExit::Shutdown))));
    }
}

#[test]
fn timer_aliases_translate_before_forwarding_and_keep_virtual_fault_addresses() {
    // Comet Linux maps the physical timer page with PTE 0xab000701.
    let packet = [STORE & !0x8000, LOAD];
    for valid in [true, false] {
        let (mut image, before) = fixture(&packet);
        put(&mut image, 0x3010, 0xab00_0701);
        put(
            &mut image,
            0x3014,
            if valid { 0xab00_0701 } else { 0xab00_0301 },
        );
        let (mut cpu, _) = direct(&image, &before);
        let result = cpu.step_insn();
        if valid {
            assert!(result.unwrap().is_none());
            assert_eq!(regs(&cpu).r[3], VALUE);
        } else {
            assert!(matches!(
                result,
                Err(Error::PageFault {
                    vaddr: 0x5000,
                    error_code: 0x23
                })
            ));
        }
        for level in LEVELS {
            let (mut ctx, mut mem) = lifted(&image, &before, level);
            let result = run(&mut ctx, &mut mem, &packet, level);
            if valid {
                assert!(matches!(result, BlockResult::Exit(ExitReason::Halt)));
                let ArchRegState::Hexagon(r) = &ctx.arch_regs else {
                    unreachable!()
                };
                assert_eq!(r.r[3], VALUE);
            } else {
                assert!(
                    matches!(
                        result,
                        BlockResult::Exit(ExitReason::HexagonHvmFault {
                            pc: 0x1004,
                            fault: HexagonHvmFault::Access {
                                address: 0x5000,
                                cause: 0x23
                            },
                        })
                    ),
                    "{result:?}"
                );
            }
        }
    }
}

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn cached_memory_update_rechecks_both_permissions_before_reusing_a_translation() {
    // R5=#9 and memw(R4)+=R5. Use the same code and VA for every attempt.
    let (mut image, before) = fixture(&[
        0x780c_c000, // R0=#0x1800
        0x5480_c008, // vmsetvec
        0x7800_4125,
        0x3e44_c005,
    ]);
    // The exception handler reads GELR, GSR, GOSP and GBADVA, then
    // returns to the failed packet without changing the saved PC.
    put(&mut image, 0x4808, 0x5480_c218); // vmgetregs
    put(&mut image, 0x480c, 0x5480_c004); // vmrte
    for level in LEVELS {
        let (mut cpu, mem) = direct(&image, &before);
        for _ in 0..2 {
            assert!(cpu.step_insn().unwrap().is_none());
        }
        for (pte, cause) in [(0x6000u32, 0x22), (0x6400, 0x22), (0x6200, 0x23)] {
            mem.write_obj(pte.to_le(), GuestAddress(0x3010)).unwrap();
            assert_eq!(cpu.current_pc(), 0x100c);
            let count = cpu.instruction_count();
            assert!(cpu.step_jit(level).unwrap().is_none());
            assert_eq!(cpu.current_pc(), 0x1808);
            assert_eq!(cpu.instruction_count(), count);
            assert!(cpu.step_insn().unwrap().is_none());
            assert_eq!(&regs(&cpu).r[..4], &[0x100c, cause, 0, 0x4000]);
            assert!(cpu.step_insn().unwrap().is_none());
            assert_eq!(cpu.current_pc(), 0x100c);
            assert_eq!(regs(&cpu).r[5], 0x5000);
            assert_eq!(
                mem.read_obj::<[u8; 4]>(GuestAddress(0x6000)).unwrap(),
                DATA.to_le_bytes()
            );
        }
        // On the fourth visit translate to a fresh read/write page.
        mem.write_obj(0x8600u32.to_le(), GuestAddress(0x3010))
            .unwrap();
        mem.write_obj(0xffff_f800u32.to_le(), GuestAddress(0x8000))
            .unwrap();
        assert!(cpu.step_jit(level).unwrap().is_none());
        assert_eq!(regs(&cpu).r[5], 9);
        assert_eq!(cpu.current_pc(), 0x1014);
        assert_eq!(cpu.instruction_count(), 10);
        assert_eq!(
            mem.read_obj::<[u8; 4]>(GuestAddress(0x6000)).unwrap(),
            DATA.to_le_bytes()
        );
        assert_eq!(
            mem.read_obj::<[u8; 4]>(GuestAddress(0x8000)).unwrap(),
            0x4800u32.to_le_bytes()
        );
        if std::env::var_os("RAX_NO_JIT").is_none() {
            let stats = cpu.jit_stats();
            assert_eq!(
                (
                    stats.compilations,
                    stats.cache_hits,
                    stats.native_packets,
                    stats.fallbacks
                ),
                (1, 3, 1, 0)
            );
        }
    }
}

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn paired_native_transfers_recheck_aliases_and_prioritize_the_slot_one_fault() {
    // All iterations hit the same packet. The two virtual pages can share
    // normal RAM, the Comet timer, or refer to different physical pages.
    let packet = [STORE & !0x8000, LOAD];
    for level in LEVELS {
        for first_denied in [false, true] {
            let (image, before) = fixture(&packet);
            let (mut cpu, ram) = direct(&image, &before);
            let mut input = regs(&cpu);
            for (load, store, expected) in [
                (0x6600u32, 0x6600u32, VALUE),
                (0xab00_0701, 0xab00_0701, VALUE),
                (0x8600, 0x6600, DATA),
            ] {
                ram.write_obj(load.to_le(), GuestAddress(0x3010)).unwrap();
                ram.write_obj(store.to_le(), GuestAddress(0x3014)).unwrap();
                ram.write_obj(DATA.to_le(), GuestAddress(0x8000)).unwrap();
                cpu.update_state(&CpuState::hexagon(input.clone())).unwrap();
                assert!(cpu.step_jit(level).unwrap().is_none());
                assert_eq!(regs(&cpu).r[3], expected);
            }
            // If slot 1 is denied, its translation failure has priority
            // over the later load's alignment failure (V69 §8.10).
            // If it is allowed, a slot 0 permission fault rolls back RAM.
            ram.write_obj(DATA.to_le(), GuestAddress(0x6000)).unwrap();
            ram.write_obj(0x6400u32.to_le(), GuestAddress(0x3010))
                .unwrap();
            let (vaddr, code) = if first_denied {
                ram.write_obj(0x6200u32.to_le(), GuestAddress(0x3014))
                    .unwrap();
                input.r[4] += 1;
                (0x5000, 0x23)
            } else {
                (0x4000, 0x22)
            };
            cpu.update_state(&CpuState::hexagon(input.clone())).unwrap();
            let fault = cpu.step_jit(level);
            assert!(
                matches!(fault, Err(Error::PageFault{vaddr:va,error_code:c}) if va==vaddr && c==code),
                "{fault:?}"
            );
            assert_eq!(regs(&cpu).r, input.r);
            assert_eq!(cpu.current_pc(), 0x1004);
            assert_eq!(
                u32::from_le(ram.read_obj(GuestAddress(0x6000)).unwrap()),
                DATA
            );
            if std::env::var_os("RAX_NO_JIT").is_none() {
                let stats = cpu.jit_stats();
                assert_eq!(
                    (
                        stats.compilations,
                        stats.cache_hits,
                        stats.native_packets,
                        stats.fallbacks
                    ),
                    (1, 3, 3, 0)
                );
            }
        }
    }
}

#[test]
fn icinva_hvm_execute_denial_is_silent_but_a_broken_directory_is_not() {
    const IC: u32 = 0x56c4_c000; // ICINVA(R4)
    for (address, page, invalid) in [
        (0x4001, 0x6600, false),
        (0x4fff, 0x6800, false),
        (0x400000, 0, true),
    ] {
        let (mut bytes, mut initial) = fixture(&[IC]);
        initial.r[4] = address;
        put(&mut bytes, 0x3010, page);
        // Keep the code mapping valid. Only an attempted translation of
        // the ICINVA operand can observe this malformed directory entry.
        put(&mut bytes, 0x2004, 0x10000);
        for level in LEVELS {
            let (mut ctx, mut mem) = lifted(&bytes, &initial, level);
            let result = run(&mut ctx, &mut mem, &[IC], level);
            if invalid {
                assert!(
                    matches!(
                        result,
                        BlockResult::Exit(ExitReason::HexagonHvmFault {
                            pc: 0x1004,
                            fault: HexagonHvmFault::InvalidMap {
                                descriptor: 0x10000
                            }
                        })
                    ),
                    "{result:?}"
                );
            } else {
                assert!(
                    matches!(result, BlockResult::Exit(ExitReason::Halt)),
                    "{result:?}"
                );
            }
            for native in [
                false,
                #[cfg(all(
                    feature = "smir-jit",
                    any(target_arch = "x86_64", target_arch = "aarch64")
                ))]
                true,
            ] {
                let (mut cpu, _) = direct(&bytes, &initial);
                #[cfg(all(
                    feature = "smir-jit",
                    any(target_arch = "x86_64", target_arch = "aarch64")
                ))]
                let result = if native {
                    let before = cpu.jit_stats().fallbacks;
                    let result = cpu.step_jit(level);
                    if std::env::var_os("RAX_NO_JIT").is_none() {
                        assert_eq!(cpu.jit_stats().fallbacks, before);
                    }
                    result
                } else {
                    cpu.step_insn()
                };
                #[cfg(not(all(
                    feature = "smir-jit",
                    any(target_arch = "x86_64", target_arch = "aarch64")
                )))]
                let result = cpu.step_insn();
                if invalid {
                    assert!(
                        matches!(
                            result,
                            Err(Error::HexagonMachineCheck {
                                cause: 3,
                                address: 0x10000
                            })
                        ),
                        "{result:?}"
                    );
                } else {
                    assert!(result.unwrap().is_none());
                }
                assert_eq!(cpu.current_pc(), if invalid { 0x1004 } else { 0x1008 });
                assert_eq!(
                    (ctx.pc, ctx.insn_count),
                    (cpu.current_pc(), cpu.instruction_count())
                );
                assert_eq!(regs(&cpu).r[4], address);
            }
        }
    }
}
