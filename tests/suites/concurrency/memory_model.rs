//! Concurrency Memory-Model Litmus Tests, Dekker LL/SC Coherence, Cross-ISA
//! Parallel Atomics, and Adaptive TSO Codegen Audits.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};

use rax::backend::emulator::aarch64::Aarch64Vcpu;
use rax::backend::emulator::riscv::RiscVVcpu;
use rax::isa::riscv::RiscVConfig;
use rax::isa::x86_64::X86_64Vcpu;
use rax::smir::lower::aarch64::tso::{
    A64_DMB_ISHLD, A64_DMB_ISHST, ResolvedTsoStrategy, TsoPolicy, resolve_tso_strategy,
};
use rax::smir::lower::aarch64::Aarch64Lowerer;
use rax::smir::lower::SmirLowerer;
use rax::vm::memory::atomic_ram::{
    atomic_load_le_ptr, atomic_store_le_ptr, contiguous_host_ptr, read_u64_le_relaxed_ptr,
    write_u64_le_relaxed_ptr,
};
use rax::vm::memory::reservations::MemoryDomain;
use rax::vm::memory::vm::{Bytes, GuestAddress, GuestMemoryMmap};
use rax::vm::vcpu::{CpuState, VCpu, VcpuExit};

fn alloc_shared_ram(size: usize) -> Arc<GuestMemoryMmap> {
    Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), size)]).unwrap())
}

#[derive(Clone, Copy)]
struct SendPtr(*mut u8);
impl SendPtr {
    #[inline]
    fn ptr(self) -> *mut u8 {
        self.0
    }
}
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

// ---------------------------------------------------------------------------
// 1. Classic Memory-Model Litmus Tests over AtomicRam (SB, MP, LB, IRIW)
// ---------------------------------------------------------------------------

#[test]
fn sb_store_buffering_seqcst_never_violates_sc() {
    let mem = alloc_shared_ram(0x1000);
    let base = SendPtr(contiguous_host_ptr(&mem, 0, 256).unwrap());
    let start_bar = Arc::new(Barrier::new(2));
    let end_bar = Arc::new(Barrier::new(2));
    let violations = Arc::new(AtomicUsize::new(0));
    let r0_out = Arc::new(AtomicUsize::new(0));
    let r1_out = Arc::new(AtomicUsize::new(0));

    const ITERS: usize = 20_000;
    std::thread::scope(|s| {
        let sb = start_bar.clone();
        let eb = end_bar.clone();
        let r0 = r0_out.clone();
        s.spawn(move || {
            let x = base.ptr();
            let y = unsafe { base.ptr().add(64) };
            for _ in 0..ITERS {
                sb.wait();
                unsafe {
                    atomic_store_le_ptr(x, 8, 1, Ordering::SeqCst);
                    let v = atomic_load_le_ptr(y, 8, Ordering::SeqCst);
                    r0.store(v as usize, Ordering::Relaxed);
                }
                eb.wait();
            }
        });

        let sb = start_bar.clone();
        let eb = end_bar.clone();
        let r0 = r0_out.clone();
        let r1 = r1_out.clone();
        let viol = violations.clone();
        s.spawn(move || {
            let x = base.ptr();
            let y = unsafe { base.ptr().add(64) };
            for _ in 0..ITERS {
                unsafe {
                    atomic_store_le_ptr(x, 8, 0, Ordering::Relaxed);
                    atomic_store_le_ptr(y, 8, 0, Ordering::Relaxed);
                }
                sb.wait();
                unsafe {
                    atomic_store_le_ptr(y, 8, 1, Ordering::SeqCst);
                    let v = atomic_load_le_ptr(x, 8, Ordering::SeqCst);
                    r1.store(v as usize, Ordering::Relaxed);
                }
                eb.wait();
                if r0.load(Ordering::Relaxed) == 0 && r1.load(Ordering::Relaxed) == 0 {
                    viol.fetch_add(1, Ordering::Relaxed);
                }
            }
        });
    });

    assert_eq!(
        violations.load(Ordering::Relaxed),
        0,
        "SB SeqCst violation: both threads observed 0"
    );
}

#[test]
fn mp_message_passing_release_acquire_never_sees_stale_payload() {
    let mem = alloc_shared_ram(0x1000);
    let base = SendPtr(contiguous_host_ptr(&mem, 0, 256).unwrap());
    let start_bar = Arc::new(Barrier::new(2));
    let end_bar = Arc::new(Barrier::new(2));
    let violations = Arc::new(AtomicUsize::new(0));

    const ITERS: usize = 25_000;
    std::thread::scope(|s| {
        let sb = start_bar.clone();
        let eb = end_bar.clone();
        s.spawn(move || {
            let data = base.ptr();
            let flag = unsafe { base.ptr().add(64) };
            for i in 1..=ITERS as u64 {
                sb.wait();
                unsafe {
                    write_u64_le_relaxed_ptr(data, i);
                    atomic_store_le_ptr(flag, 8, i, Ordering::Release);
                }
                eb.wait();
            }
        });

        let sb = start_bar.clone();
        let eb = end_bar.clone();
        let viol = violations.clone();
        s.spawn(move || {
            let data = base.ptr();
            let flag = unsafe { base.ptr().add(64) };
            for i in 1..=ITERS as u64 {
                unsafe {
                    write_u64_le_relaxed_ptr(data, 0);
                    atomic_store_le_ptr(flag, 8, 0, Ordering::Relaxed);
                }
                sb.wait();
                loop {
                    let f = unsafe { atomic_load_le_ptr(flag, 8, Ordering::Acquire) };
                    if f == i {
                        let d = unsafe { read_u64_le_relaxed_ptr(data) };
                        if d != i {
                            viol.fetch_add(1, Ordering::Relaxed);
                        }
                        break;
                    }
                    std::hint::spin_loop();
                }
                eb.wait();
            }
        });
    });

    assert_eq!(
        violations.load(Ordering::Relaxed),
        0,
        "MP Release/Acquire violation: consumer saw stale payload"
    );
}

#[test]
fn lb_load_buffering_acquire_release_forbids_out_of_thin_air() {
    let mem = alloc_shared_ram(0x1000);
    let base = SendPtr(contiguous_host_ptr(&mem, 0, 256).unwrap());
    let start_bar = Arc::new(Barrier::new(2));
    let end_bar = Arc::new(Barrier::new(2));
    let violations = Arc::new(AtomicUsize::new(0));
    let r0_out = Arc::new(AtomicUsize::new(0));
    let r1_out = Arc::new(AtomicUsize::new(0));

    const ITERS: usize = 20_000;
    std::thread::scope(|s| {
        let sb = start_bar.clone();
        let eb = end_bar.clone();
        let r0 = r0_out.clone();
        s.spawn(move || {
            let x = base.ptr();
            let y = unsafe { base.ptr().add(64) };
            for _ in 0..ITERS {
                sb.wait();
                unsafe {
                    let v = atomic_load_le_ptr(x, 8, Ordering::Acquire);
                    atomic_store_le_ptr(y, 8, 1, Ordering::Release);
                    r0.store(v as usize, Ordering::Relaxed);
                }
                eb.wait();
            }
        });

        let sb = start_bar.clone();
        let eb = end_bar.clone();
        let r0 = r0_out.clone();
        let r1 = r1_out.clone();
        let viol = violations.clone();
        s.spawn(move || {
            let x = base.ptr();
            let y = unsafe { base.ptr().add(64) };
            for _ in 0..ITERS {
                unsafe {
                    atomic_store_le_ptr(x, 8, 0, Ordering::Relaxed);
                    atomic_store_le_ptr(y, 8, 0, Ordering::Relaxed);
                }
                sb.wait();
                unsafe {
                    let v = atomic_load_le_ptr(y, 8, Ordering::Acquire);
                    atomic_store_le_ptr(x, 8, 1, Ordering::Release);
                    r1.store(v as usize, Ordering::Relaxed);
                }
                eb.wait();
                if r0.load(Ordering::Relaxed) == 1 && r1.load(Ordering::Relaxed) == 1 {
                    viol.fetch_add(1, Ordering::Relaxed);
                }
            }
        });
    });

    assert_eq!(
        violations.load(Ordering::Relaxed),
        0,
        "LB Acquire/Release violation: out-of-thin-air (1, 1) observed"
    );
}

#[test]
fn iriw_independent_readers_independent_writers_seqcst() {
    let mem = alloc_shared_ram(0x1000);
    let base = SendPtr(contiguous_host_ptr(&mem, 0, 256).unwrap());
    let start_bar = Arc::new(Barrier::new(4));
    let end_bar = Arc::new(Barrier::new(4));
    let violations = Arc::new(AtomicUsize::new(0));
    let obs_a = Arc::new((AtomicUsize::new(0), AtomicUsize::new(0)));
    let obs_b = Arc::new((AtomicUsize::new(0), AtomicUsize::new(0)));

    const ITERS: usize = 10_000;
    std::thread::scope(|s| {
        // Writer 0: X = 1
        let sb = start_bar.clone();
        let eb = end_bar.clone();
        s.spawn(move || {
            let x = base.ptr();
            for _ in 0..ITERS {
                sb.wait();
                unsafe { atomic_store_le_ptr(x, 8, 1, Ordering::SeqCst) };
                eb.wait();
            }
        });
        // Writer 1: Y = 1
        let sb = start_bar.clone();
        let eb = end_bar.clone();
        s.spawn(move || {
            let y = unsafe { base.ptr().add(64) };
            for _ in 0..ITERS {
                sb.wait();
                unsafe { atomic_store_le_ptr(y, 8, 1, Ordering::SeqCst) };
                eb.wait();
            }
        });
        // Reader 0: reads X then Y
        let sb = start_bar.clone();
        let eb = end_bar.clone();
        let oa = obs_a.clone();
        s.spawn(move || {
            let x = base.ptr();
            let y = unsafe { base.ptr().add(64) };
            for _ in 0..ITERS {
                sb.wait();
                let rx = unsafe { atomic_load_le_ptr(x, 8, Ordering::SeqCst) } as usize;
                let ry = unsafe { atomic_load_le_ptr(y, 8, Ordering::SeqCst) } as usize;
                oa.0.store(rx, Ordering::Relaxed);
                oa.1.store(ry, Ordering::Relaxed);
                eb.wait();
            }
        });
        // Reader 1: reads Y then X, and verifies + resets
        let sb = start_bar.clone();
        let eb = end_bar.clone();
        let oa = obs_a.clone();
        let ob = obs_b.clone();
        let viol = violations.clone();
        s.spawn(move || {
            let x = base.ptr();
            let y = unsafe { base.ptr().add(64) };
            for _ in 0..ITERS {
                unsafe {
                    atomic_store_le_ptr(x, 8, 0, Ordering::Relaxed);
                    atomic_store_le_ptr(y, 8, 0, Ordering::Relaxed);
                }
                sb.wait();
                let ry = unsafe { atomic_load_le_ptr(y, 8, Ordering::SeqCst) } as usize;
                let rx = unsafe { atomic_load_le_ptr(x, 8, Ordering::SeqCst) } as usize;
                ob.0.store(ry, Ordering::Relaxed);
                ob.1.store(rx, Ordering::Relaxed);
                eb.wait();
                if oa.0.load(Ordering::Relaxed) == 1
                    && oa.1.load(Ordering::Relaxed) == 0
                    && ob.0.load(Ordering::Relaxed) == 1
                    && ob.1.load(Ordering::Relaxed) == 0
                {
                    viol.fetch_add(1, Ordering::Relaxed);
                }
            }
        });
    });

    assert_eq!(
        violations.load(Ordering::Relaxed),
        0,
        "IRIW SeqCst violation: readers observed contradictory global store orders"
    );
}

// ---------------------------------------------------------------------------
// 2. Dekker Linearizability: LL/SC Monitors vs Concurrent Plain Stores
// ---------------------------------------------------------------------------

#[test]
fn dekker_llsc_vs_concurrent_plain_store_linearizable() {
    let mem = alloc_shared_ram(0x2000);
    let domain = MemoryDomain::for_memory(&mem);
    let ptr = SendPtr(contiguous_host_ptr(&mem, 0x100, 4).unwrap());
    mem.write_slice(&0u32.to_le_bytes(), GuestAddress(0x100)).unwrap();

    // 4 threads acquire/release a spinlock via LL/SC (simulating musl a_swap)
    // and release it via coherent plain store 0 (simulating musl a_store).
    // If any plain store races with an in-flight write_exclusive, the unlock
    // gets overwritten back to 1 and the test deadlocks or loses increments.
    let shared_counter = Arc::new(AtomicUsize::new(0));
    const LOCK_ITERS: usize = 500;
    std::thread::scope(|s| {
        for _ in 0..4 {
            let mem = mem.clone();
            let domain = domain.clone();
            let counter = shared_counter.clone();
            s.spawn(move || {
                let monitor = domain.register();
                for _ in 0..LOCK_ITERS {
                    // Acquire: LL/SC CAS(0 -> 1)
                    loop {
                        let cur = monitor.read_exclusive(&mem, 0x100, 4).unwrap();
                        let v = u32::from_le_bytes(cur[..4].try_into().unwrap());
                        if v == 0
                            && monitor
                                .write_exclusive(&mem, 0x100, &1u32.to_le_bytes())
                                .unwrap()
                        {
                            break;
                        }
                        std::hint::spin_loop();
                    }
                    counter.fetch_add(1, Ordering::Relaxed);
                    // Track the actual host page. A guest offset would always
                    // miss the allocation and force the locked fallback.
                    domain.with_coherent_host_write(ptr.ptr() as usize, 4, || unsafe {
                        // SAFETY: the scoped workers retain the initialized,
                        // aligned RAM word and access it atomically at width 4.
                        atomic_store_le_ptr(ptr.ptr(), 4, 0, Ordering::Release);
                    });
                }
            });
        }
    });

    assert_eq!(shared_counter.load(Ordering::Relaxed), 4 * LOCK_ITERS);
    let mut lock_bytes = [0u8; 4];
    mem.read_slice(&mut lock_bytes, GuestAddress(0x100)).unwrap();
    assert_eq!(u32::from_le_bytes(lock_bytes), 0);
}

#[test]
fn exclusive_pending_bit_cannot_resurrect_a_released_lock() {
    // Linux queued_spin_lock_slowpath sets pending with a word LL/SC
    // while the owner releases the low byte. Force the load before release,
    // then vary the overlap between the two stores.
    const LOCK: u64 = 0x100;
    const ROUNDS: usize = 4096;
    let mem = alloc_shared_ram(0x2000);
    let domain = MemoryDomain::for_memory(&mem);
    let monitor = domain.register();
    let start = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            for round in 1..=ROUNDS {
                while start.load(Ordering::Acquire) != round {
                    std::hint::spin_loop();
                }
                for _ in 0..round % 64 {
                    std::hint::spin_loop();
                }
                domain.write(&mem, LOCK, &[0]).unwrap();
                done.store(round, Ordering::Release);
            }
        });
        let mut violations = 0;
        for round in 1..=ROUNDS {
            domain.write(&mem, LOCK, &1u32.to_le_bytes()).unwrap();
            let old = monitor.read_exclusive(&mem, LOCK, 4).unwrap();
            start.store(round, Ordering::Release);
            let committed = monitor
                .write_exclusive(&mem, LOCK, &0x101u32.to_le_bytes())
                .unwrap();
            while done.load(Ordering::Acquire) != round {
                std::hint::spin_loop();
            }
            let mut word = [0; 4];
            mem.read_slice(&mut word, GuestAddress(LOCK)).unwrap();
            // Release first invalidates the reservation. Release last
            // preserves pending but must clear locked in either ordering.
            let expected = if committed { 0x100 } else { 0 };
            if old != 1u32.to_le_bytes() || u32::from_le_bytes(word) != expected {
                violations += 1;
            }
        }
        assert_eq!(violations, 0, "nonlinearizable unlocks in {ROUNDS} rounds");
    });
}

// ---------------------------------------------------------------------------
// 3. Cross-ISA Parallel Multi-vCPU Atomics (x86-64, AArch64, RISC-V 64)
// ---------------------------------------------------------------------------

#[test]
fn x86_64_parallel_lock_cmpxchg_and_cmpxchg16b_shared_ram() {
    let mem = alloc_shared_ram(0x10000);

    // 64-bit LOCK CMPXCHG loop (200 iterations at 0x1000 -> counter at 0x4000)
    let code64: &[u8] = &[
        0x48, 0xc7, 0xc1, 0xc8, 0x00, 0x00, 0x00, // mov rcx, 200
        0x48, 0xc7, 0xc3, 0x00, 0x40, 0x00, 0x00, // mov rbx, 0x4000
        0x48, 0x8b, 0x03,                         // loop_top: mov rax, [rbx]
        0x48, 0x8d, 0x50, 0x01,                   // retry: lea rdx, [rax + 1]
        0xf0, 0x48, 0x0f, 0xb1, 0x13,             // lock cmpxchg [rbx], rdx
        0x75, 0xf5,                               // jnz retry
        0x48, 0xff, 0xc9,                         // dec rcx
        0x75, 0xed,                               // jnz loop_top
        0xf4,                                     // hlt
    ];
    // 128-bit LOCK CMPXCHG16B loop (100 iterations at 0x2000 -> 16B pair at 0x4100)
    let code128: &[u8] = &[
        0x49, 0xc7, 0xc0, 0x64, 0x00, 0x00, 0x00, // mov r8, 100
        0x48, 0xc7, 0xc6, 0x00, 0x41, 0x00, 0x00, // mov rsi, 0x4100
        0x48, 0x8b, 0x06,                         // top: mov rax, [rsi]
        0x48, 0x8b, 0x56, 0x08,                   // mov rdx, [rsi + 8]
        0x48, 0x8d, 0x58, 0x01,                   // retry: lea rbx, [rax + 1]
        0x48, 0x8d, 0x4a, 0x01,                   // lea rcx, [rdx + 1]
        0xf0, 0x48, 0x0f, 0xc7, 0x0e,             // lock cmpxchg16b [rsi]
        0x75, 0xf1,                               // jnz retry
        0x49, 0xff, 0xc8,                         // dec r8
        0x75, 0xe5,                               // jnz top
        0xf4,                                     // hlt
    ];
    mem.write_slice(code64, GuestAddress(0x1000)).unwrap();
    mem.write_slice(code128, GuestAddress(0x2000)).unwrap();

    for (entry, target_addr, expected, check_pair) in [
        (0x1000u64, 0x4000u64, 800u64, false),
        (0x2000u64, 0x4100u64, 400u64, true),
    ] {
        mem.write_slice(&[0u8; 16], GuestAddress(target_addr)).unwrap();
        let barrier = Arc::new(Barrier::new(4));
        std::thread::scope(|s| {
            for id in 0..4u32 {
                let mem = mem.clone();
                let bar = barrier.clone();
                s.spawn(move || {
                    let mut vcpu = X86_64Vcpu::new(id, mem);
                    let mut sregs = vcpu.get_sregs().unwrap();
                    sregs.cr0 = 0x21;
                    sregs.cr4 = 0x20;
                    sregs.efer = 0x0500;
                    sregs.cs.base = 0;
                    sregs.cs.limit = 0xFFFF_FFFF;
                    sregs.cs.l = true;
                    sregs.cs.present = true;
                    sregs.cs.type_ = 0xB;
                    sregs.cs.s = true;
                    sregs.cs.g = true;
                    sregs.ds.base = 0;
                    sregs.ds.limit = 0xFFFF_FFFF;
                    sregs.ds.present = true;
                    sregs.ds.type_ = 0x3;
                    sregs.ds.s = true;
                    sregs.ds.g = true;
                    sregs.ss = sregs.ds.clone();
                    vcpu.set_sregs(&sregs).unwrap();
                    let mut regs = vcpu.get_regs().unwrap();
                    regs.rip = entry;
                    regs.rsp = 0x8000 + u64::from(id) * 0x400;
                    vcpu.set_regs(&regs).unwrap();
                    bar.wait();
                    loop {
                        match vcpu.step_insn().unwrap() {
                            Some(VcpuExit::Hlt) => break,
                            Some(other) => panic!("unexpected x86 exit: {other:?}"),
                            None => {}
                        }
                    }
                });
            }
        });
        let mut buf = [0u8; 16];
        mem.read_slice(&mut buf, GuestAddress(target_addr)).unwrap();
        let lo = u64::from_le_bytes(buf[0..8].try_into().unwrap());
        let hi = u64::from_le_bytes(buf[8..16].try_into().unwrap());
        assert_eq!(lo, expected);
        if check_pair {
            assert_eq!(hi, expected, "128-bit CMPXCHG16B tear detected");
        }
    }
}

#[test]
fn aarch64_parallel_lse_and_ldxr_stxr_shared_ram() {
    let mem = alloc_shared_ram(0x10000);

    // Program 1 (0x1000): LSE LDADDAL x3, xzr, [x1] x 200
    let lse_words: &[u32] = &[
        0xd288_0001, // movz x1, #0x4000
        0xd280_1902, // movz x2, #200
        0xd280_0023, // movz x3, #1
        0xf8e3_003f, // ldaddal x3, xzr, [x1]
        0xf100_0442, // subs x2, x2, #1
        0x54ff_ffc1, // b.ne -8
        0xd503_207f, // wfi
    ];
    // Program 2 (0x2000): LDAXR / STLXR loop x 100
    let llsc_words: &[u32] = &[
        0xd288_0201, // movz x1, #0x4010
        0xd280_0c82, // movz x2, #100
        0xc85f_fc24, // ldaxr x4, [x1]
        0x9100_0484, // add x4, x4, #1
        0xc805_fc24, // stlxr w5, x4, [x1]
        0x35ff_ffa5, // cbnz w5, -12
        0xf100_0442, // subs x2, x2, #1
        0x54ff_ff61, // b.ne -20
        0xd503_207f, // wfi
    ];
    for (i, w) in lse_words.iter().enumerate() {
        mem.write_slice(&w.to_le_bytes(), GuestAddress(0x1000 + (i as u64) * 4))
            .unwrap();
    }
    for (i, w) in llsc_words.iter().enumerate() {
        mem.write_slice(&w.to_le_bytes(), GuestAddress(0x2000 + (i as u64) * 4))
            .unwrap();
    }

    for (entry, target_addr, expected) in [(0x1000u64, 0x4000u64, 800u64), (0x2000, 0x4010, 400)] {
        mem.write_slice(&0u64.to_le_bytes(), GuestAddress(target_addr))
            .unwrap();
        let barrier = Arc::new(Barrier::new(4));
        std::thread::scope(|s| {
            for id in 0..4u32 {
                let mem = mem.clone();
                let bar = barrier.clone();
                s.spawn(move || {
                    let mut vcpu = Aarch64Vcpu::new_micro(id, mem);
                    let mut state = vcpu.get_state().unwrap();
                    if let CpuState::Aarch64(ref mut a64) = state {
                        a64.regs.pc = entry;
                        a64.regs.sp = 0x9000 + u64::from(id) * 0x400;
                    }
                    vcpu.set_state(&state).unwrap();
                    bar.wait();
                    loop {
                        match vcpu.step_insn().unwrap() {
                            Some(VcpuExit::Hlt) => break,
                            Some(other) => panic!("unexpected aarch64 exit: {other:?}"),
                            None => {}
                        }
                    }
                });
            }
        });
        let mut buf = [0u8; 8];
        mem.read_slice(&mut buf, GuestAddress(target_addr)).unwrap();
        assert_eq!(u64::from_le_bytes(buf), expected);
    }
}

#[test]
fn riscv64_parallel_amo_and_lr_sc_shared_ram() {
    let mem = alloc_shared_ram(0x10000);

    // Program 1 (0x1000): AMOADD.D.AQRL x0, x12, (x10) x 200
    let amo_words: &[u32] = &[
        0x06c5_302f, // amoadd.d.aqrl x0, x12, (x10)
        0xfff5_8593, // addi x11, x11, -1
        0xfe05_9ce3, // bne x11, x0, -8
        0x0010_0073, // ebreak
    ];
    // Program 2 (0x2000): LR.D.AQ / SC.D.RL x 100
    let lrsc_words: &[u32] = &[
        0x1405_32af, // lr.d.aq x5, (x10)
        0x0012_8293, // addi x5, x5, 1
        0x1a55_332f, // sc.d.rl x6, x5, (x10)
        0xfe03_1ae3, // bne x6, x0, -12
        0xfff5_8593, // addi x11, x11, -1
        0xfe05_96e3, // bne x11, x0, -20
        0x0010_0073, // ebreak
    ];
    for (i, w) in amo_words.iter().enumerate() {
        mem.write_slice(&w.to_le_bytes(), GuestAddress(0x1000 + (i as u64) * 4))
            .unwrap();
    }
    for (i, w) in lrsc_words.iter().enumerate() {
        mem.write_slice(&w.to_le_bytes(), GuestAddress(0x2000 + (i as u64) * 4))
            .unwrap();
    }

    for (entry, target_addr, count, expected) in [
        (0x1000u64, 0x4000u64, 200u64, 800u64),
        (0x2000, 0x4010, 100, 400),
    ] {
        mem.write_slice(&0u64.to_le_bytes(), GuestAddress(target_addr))
            .unwrap();
        let barrier = Arc::new(Barrier::new(4));
        std::thread::scope(|s| {
            for id in 0..4u32 {
                let mem = mem.clone();
                let bar = barrier.clone();
                s.spawn(move || {
                    let mut vcpu = RiscVVcpu::new_embedded(id, mem, RiscVConfig::rv64gc());
                    let mut state = vcpu.get_state().unwrap();
                    if let CpuState::RiscV(ref mut rv) = state {
                        rv.regs.pc = entry;
                        rv.regs.x[10] = target_addr;
                        rv.regs.x[11] = count;
                        rv.regs.x[12] = 1;
                    }
                    vcpu.set_state(&state).unwrap();
                    bar.wait();
                    loop {
                        match vcpu.step_insn().unwrap() {
                            Some(VcpuExit::Debug) | Some(VcpuExit::Hlt) | Some(VcpuExit::Exception(_)) => {
                                break;
                            }
                            Some(other) => panic!("unexpected riscv exit: {other:?}"),
                            None => {}
                        }
                    }
                });
            }
        });
        let mut buf = [0u8; 8];
        mem.read_slice(&mut buf, GuestAddress(target_addr)).unwrap();
        assert_eq!(u64::from_le_bytes(buf), expected);
    }
}

// ---------------------------------------------------------------------------
// 4. Adaptive TSO Policy & AArch64 Cross-Lowerer Barrier Audit
// ---------------------------------------------------------------------------

#[test]
fn adaptive_tso_policy_and_aarch64_cross_lowerer_audit() {
    // Relaxed always disables barriers; Auto is relaxed when single-threaded;
    // Strict always requires software TSO (LDAPR or DMB).
    assert_eq!(
        resolve_tso_strategy(TsoPolicy::Relaxed, true),
        ResolvedTsoStrategy::Relaxed
    );
    assert_eq!(
        resolve_tso_strategy(TsoPolicy::Auto, false),
        ResolvedTsoStrategy::Relaxed
    );
    assert!(matches!(
        resolve_tso_strategy(TsoPolicy::Strict, false),
        ResolvedTsoStrategy::SoftwareLrcpc | ResolvedTsoStrategy::SoftwareDmb
    ));
    let auto_mt = resolve_tso_strategy(TsoPolicy::Auto, true);
    assert_ne!(auto_mt, ResolvedTsoStrategy::Relaxed);

    // Verify AArch64Lowerer stores and switches TSO strategy cleanly.
    let mut lowerer = Aarch64Lowerer::new();
    assert_eq!(lowerer.tso_strategy(), ResolvedTsoStrategy::Relaxed);
    lowerer.set_tso_strategy(ResolvedTsoStrategy::SoftwareDmb);
    assert_eq!(lowerer.tso_strategy(), ResolvedTsoStrategy::SoftwareDmb);
    let _ = lowerer.finalize().unwrap();
    assert_eq!(A64_DMB_ISHLD, 0xd503_39bf);
    assert_eq!(A64_DMB_ISHST, 0xd503_3abf);
}
