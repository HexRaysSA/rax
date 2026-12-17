//! SMP VMM, PSCI/SBI/Hexagon HVM Multi-VP, x86 LAPIC/x2APIC IPI Storms,
//! Cross-vCPU SMC Invalidation, QuiesceBarrier Checkpoints, and AsyncIoPool DMA.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::time::Duration;

use rax::backend::Vm;
use rax::backend::emulator::EmulatorVm;
use rax::config::ArchKind;
use rax::devices::bus::MmioDevice;
use rax::devices::io_pool::AsyncIoPool;
use rax::devices::lapic::{IpiRequest, LAPIC_BASE, LapicDevice, LocalApic};
use rax::isa::hexagon::HexagonHvmCluster as HvmCluster;
use rax::vm::memory::code_pages::CodePageDirectory;
use rax::vm::memory::vm::{Bytes, GuestAddress, GuestMemoryMmap};
use rax::vm::sync::{QuiesceBarrier, VcpuKick, kick_bits};
use rax::vm::vcpu::{CpuPowerRequest, CpuState, VCpu, VcpuExit};

fn alloc_ram(size: usize) -> Arc<GuestMemoryMmap> {
    Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), size)]).unwrap())
}

#[test]
fn aarch64_smp_psci_and_parallel_execution() {
    let vm = EmulatorVm::new(
        ArchKind::Aarch64,
        Default::default(),
        Default::default(),
        None,
    );
    vm.configure_cpu_topology(4, 0x10000).unwrap();
    let mem = alloc_ram(0x10000);
    let mut cpus: Vec<Box<dyn VCpu>> = (0..4)
        .map(|id| vm.create_vcpu(id, mem.clone()).unwrap())
        .collect();

    // Secondary entry at 0x2000: LDADDAL x3, xzr, [x1] x 100 then WFI.
    // x1 = 0x4000, x2 = 100, x3 = 1.
    let worker_words: &[u32] = &[
        0xd288_0001, // movz x1, #0x4000
        0xd280_0c82, // movz x2, #100
        0xd280_0023, // movz x3, #1
        0xf8e3_003f, // ldaddal x3, xzr, [x1]
        0xf100_0442, // subs x2, x2, #1
        0x54ff_ffc1, // b.ne -8
        0xd503_207f, // wfi
    ];
    for (i, w) in worker_words.iter().enumerate() {
        mem.write_slice(&w.to_le_bytes(), GuestAddress(0x2000 + (i as u64) * 4))
            .unwrap();
    }
    // Primary CPU issues PSCI CPU_ON (0xc400_0003) via HVC #0 at 0x1000 for PEs 1..4.
    const HVC: u32 = 0xd400_0002;
    const PSCI_CPU_ON_64: u64 = 0xc400_0003;
    mem.write_slice(&HVC.to_le_bytes(), GuestAddress(0x1000))
        .unwrap();

    for target_mpidr in 1..4u64 {
        let CpuState::Aarch64(mut st) = cpus[0].get_state().unwrap() else {
            panic!("expected Aarch64 state");
        };
        st.regs.pc = 0x1000;
        st.regs.x[0] = PSCI_CPU_ON_64;
        st.regs.x[1] = target_mpidr;
        st.regs.x[2] = 0x2000;
        st.regs.x[3] = target_mpidr;
        cpus[0].update_state(&CpuState::Aarch64(st)).unwrap();
        let _ = cpus[0].run_retirement_budget(1).unwrap();
    }

    let requests = vm.take_cpu_power_requests().unwrap();
    assert_eq!(requests.len(), 3, "expected 3 PSCI CPU_ON requests");
    for req in requests {
        if let CpuPowerRequest::Start {
            cpu_id,
            entry,
            context,
            pstate,
        } = req
        {
            cpus[cpu_id as usize]
                .start_aarch64_cpu(entry, context, pstate)
                .unwrap();
        } else {
            panic!("unexpected power request: {req:?}");
        }
    }

    // Point PE 0 at the same worker loop and run all 4 PEs concurrently on 4 OS threads.
    {
        let CpuState::Aarch64(mut st) = cpus[0].get_state().unwrap() else {
            panic!();
        };
        st.regs.pc = 0x2000;
        cpus[0].update_state(&CpuState::Aarch64(st)).unwrap();
    }
    mem.write_slice(&0u64.to_le_bytes(), GuestAddress(0x4000))
        .unwrap();

    let bar = Arc::new(Barrier::new(4));
    std::thread::scope(|s| {
        for cpu in &mut cpus {
            let b = bar.clone();
            s.spawn(move || {
                b.wait();
                loop {
                    match cpu.step_insn().unwrap() {
                        Some(VcpuExit::Hlt) => break,
                        Some(other) => panic!("unexpected AArch64 SMP exit: {other:?}"),
                        None => {}
                    }
                }
            });
        }
    });

    let mut val = [0u8; 8];
    mem.read_slice(&mut val, GuestAddress(0x4000)).unwrap();
    assert_eq!(u64::from_le_bytes(val), 400);
}

#[test]
fn riscv64_smp_sbi_v2_hsm_ipi_rfence_cluster() {
    let vm = EmulatorVm::new(
        ArchKind::Riscv64,
        Default::default(),
        Default::default(),
        None,
    );
    vm.configure_cpu_topology(4, 0x10000).unwrap();
    let mem = alloc_ram(0x10000);
    let mut harts: Vec<Box<dyn VCpu>> = (0..4)
        .map(|id| vm.create_vcpu(id, mem.clone()).unwrap())
        .collect();

    // Put S-mode ecall at 0x1000.
    const ECALL: u32 = 0x0000_0073;
    mem.write_slice(&ECALL.to_le_bytes(), GuestAddress(0x1000))
        .unwrap();

    let mut run_sbi =
        |hart: &mut Box<dyn VCpu>, eid: u64, fid: u64, a0: u64, a1: u64, a2: u64| -> (i64, u64) {
            let CpuState::RiscV(mut st) = hart.get_state().unwrap() else {
                panic!();
            };
            st.regs.pc = 0x1000;
            st.regs.privilege = Some(1); // S-mode so ECALL routes to SBI v2.0 handler
            st.regs.x[17] = eid;
            st.regs.x[16] = fid;
            st.regs.x[10] = a0;
            st.regs.x[11] = a1;
            st.regs.x[12] = a2;
            hart.update_state(&CpuState::RiscV(st)).unwrap();
            let _ = hart.step_insn().unwrap();
            let CpuState::RiscV(after) = hart.get_state().unwrap() else {
                panic!();
            };
            (after.regs.x[10] as i64, after.regs.x[11])
        };

    // 1. SBI Base: probe spec version >= 2.0 (EID=0x10, FID=0)
    let (err, ver) = run_sbi(&mut harts[0], 0x10, 0, 0, 0, 0);
    assert_eq!(err, 0);
    assert!(ver >= (2 << 24), "expected SBI >= 2.0, got {ver:#x}");

    // 2. SBI HSM: stop secondary harts 1..4 (FID=1), verify STOPPED (FID=2), then restart via hart_start (FID=0)
    for target in 1..4usize {
        let (err, _) = run_sbi(&mut harts[target], 0x0048_534D, 1, 0, 0, 0);
        assert_eq!(err, 0, "SBI HSM hart_stop failed for hart {target}");
        let (err, status) = run_sbi(&mut harts[0], 0x0048_534D, 2, target as u64, 0, 0);
        assert_eq!(err, 0);
        assert_eq!(
            status, 1,
            "expected HsmState::Stopped (1) for hart {target}"
        );
        let (err, _) = run_sbi(
            &mut harts[0],
            0x0048_534D,
            0,
            target as u64,
            0x2000,
            (target as u64) * 0x10,
        );
        assert_eq!(err, 0, "SBI HSM hart_start failed for hart {target}");
    }
    // 3. SBI sPI: broadcast IPI to harts 1..4 (mask=0b1110, base=0)
    let (err, _) = run_sbi(&mut harts[0], 0x0073_5049, 0, 0b1110, 0, 0);
    assert_eq!(err, 0);
    // 4. SBI RFENCE: remote_fence_i + remote_sfence_vma to all 4 harts
    let (err, _) = run_sbi(&mut harts[0], 0x5246_4E43, 0, 0b1111, 0, 0);
    assert_eq!(err, 0);
    let (err, _) = run_sbi(&mut harts[0], 0x5246_4E43, 1, 0b1111, 0, 0);
    assert_eq!(err, 0);
}

#[test]
fn hexagon_hvm_multi_vp_cluster_parallel_stress() {
    let cluster = HvmCluster::new(4);
    assert_eq!(cluster.vp_count(), 4);
    assert!(cluster.is_online(0));
    for vp in 1..4 {
        assert!(!cluster.is_online(vp));
    }

    // Spawn 3 secondary VPs concurrently from VP 0, drain start requests on
    // worker threads, signal interrupts via `intop`, and stop cleanly.
    let started = Arc::new(AtomicUsize::new(0));
    std::thread::scope(|s| {
        for i in 1..4u32 {
            let id = cluster.start_vp(0x1000 + i * 0x100, 0x8000 + i * 0x400);
            assert_eq!(id, i);
        }
        for vp in 1..4u32 {
            let c = cluster.clone();
            let st = started.clone();
            s.spawn(move || {
                let req = c.take_start_request(vp).expect("start request present");
                assert_eq!(req.pc, 0x1000 + vp * 0x100);
                assert!(c.is_online(vp));
                let _ = c.intop(vp, 1, 0, 1 << 0);
                st.fetch_add(1, Ordering::Relaxed);
                c.stop_vp(vp);
                assert!(!c.is_online(vp));
            });
        }
    });
    assert_eq!(started.load(Ordering::Relaxed), 3);
}

#[test]
fn x86_64_lapic_ipi_storm_and_kicks() {
    let apics: Vec<Arc<Mutex<LocalApic>>> = (0..4)
        .map(|id| Arc::new(Mutex::new(LocalApic::new(id))))
        .collect();
    let kicks: Vec<Arc<VcpuKick>> = (0..4).map(|_| Arc::new(VcpuKick::new())).collect();

    // Enable all LAPICs via Spurious Interrupt Vector Register (LAPIC_BASE + 0xF0 = 0x1FF)
    for apic in &apics {
        let mut dev = LapicDevice::new(apic.clone());
        dev.write(LAPIC_BASE + 0xF0, &0x1FFu32.to_le_bytes());
    }

    const ROUNDS: usize = 250;
    let total_ipis = Arc::new(AtomicUsize::new(0));
    std::thread::scope(|s| {
        for src in 0..4usize {
            let apics = apics.clone();
            let kicks = kicks.clone();
            let total = total_ipis.clone();
            s.spawn(move || {
                let mut dev = LapicDevice::new(apics[src].clone());
                for r in 0..ROUNDS {
                    let dst = (src + 1 + (r % 3)) % 4;
                    let vector = 0x40 + ((src * 16 + (r % 16)) as u32);
                    // ICR High (LAPIC_BASE + 0x310): destination APIC ID in bits 31:24
                    dev.write(LAPIC_BASE + 0x310, &((dst as u32) << 24).to_le_bytes());
                    // ICR Low (LAPIC_BASE + 0x300): Fixed delivery (000) | vector
                    dev.write(LAPIC_BASE + 0x300, &vector.to_le_bytes());
                    if let Some(IpiRequest::Fixed { .. }) =
                        apics[src].lock().unwrap().take_pending_ipi()
                    {
                        total.fetch_add(1, Ordering::Relaxed);
                        kicks[dst].raise(kick_bits::IRQ);
                    }
                    let _ = kicks[src].take(kick_bits::IRQ);
                }
            });
        }
    });

    assert_eq!(total_ipis.load(Ordering::Relaxed), 4 * ROUNDS);
}

#[test]
fn smc_cross_vcpu_code_page_directory_invalidation() {
    let mem = alloc_ram(0x4000);
    let dir = CodePageDirectory::for_memory(&mem);
    let kicks: Vec<Arc<VcpuKick>> = (0..4).map(|_| Arc::new(VcpuKick::new())).collect();
    for k in &kicks {
        dir.register_kick(k);
    }

    let code_addr =
        rax::vm::memory::atomic_ram::contiguous_host_ptr(&mem, 0x1000, 64).unwrap() as usize;
    let data_addr =
        rax::vm::memory::atomic_ram::contiguous_host_ptr(&mem, 0x2000, 64).unwrap() as usize;

    let epoch0 = dir.smc_epoch();
    dir.mark_code_page(code_addr, Some(&kicks[0]));
    assert!(dir.is_code_page(code_addr));
    assert!(!dir.is_code_page(data_addr));

    // Writing a non-code data page must NOT bump smc_epoch or raise SMC.
    for k in &kicks {
        k.take(kick_bits::TLB | kick_bits::SMC);
    }
    dir.notify_write_host(data_addr, 8, Some(&kicks[0]));
    assert_eq!(dir.smc_epoch(), epoch0);
    for k in &kicks {
        assert_eq!(k.take(kick_bits::SMC), 0);
    }

    // Writing a compiled code page MUST bump smc_epoch and notify every peer!
    dir.notify_write_host(code_addr + 16, 4, Some(&kicks[0]));
    assert!(dir.smc_epoch() > epoch0);
    for (idx, k) in kicks.iter().enumerate() {
        let bits = k.take(kick_bits::SMC);
        if idx != 0 {
            assert_ne!(bits & kick_bits::SMC, 0, "peer {idx} missed SMC kick");
        }
    }
    dir.unmark_code_page(code_addr);
    assert!(!dir.is_code_page(code_addr));
}

#[test]
fn quiesce_barrier_checkpoint_safety_under_contention() {
    let barrier = Arc::new(QuiesceBarrier::new());
    let done = Arc::new(AtomicBool::new(false));
    let active_in_cs = Arc::new(AtomicUsize::new(0));
    let violations = Arc::new(AtomicUsize::new(0));

    std::thread::scope(|s| {
        for _ in 0..4 {
            let bar = barrier.clone();
            let done = done.clone();
            let active = active_in_cs.clone();
            s.spawn(move || {
                let kick = Arc::new(VcpuKick::new());
                let mut part = bar.register(kick);
                while !done.load(Ordering::Acquire) {
                    active.fetch_add(1, Ordering::AcqRel);
                    // Simulate short guest quantum
                    for _ in 0..32 {
                        std::hint::spin_loop();
                    }
                    active.fetch_sub(1, Ordering::AcqRel);
                    if bar.is_stop_requested() {
                        part.enter_inactive();
                        std::thread::yield_now();
                        part.leave_inactive();
                    }
                }
                part.enter_inactive();
            });
        }

        // Coordinator takes 50 stop-the-world checkpoints while workers churn.
        for _ in 0..50 {
            std::thread::sleep(Duration::from_micros(200));
            let _guard = barrier.enter_stop_the_world();
            if active_in_cs.load(Ordering::Acquire) != 0 {
                violations.fetch_add(1, Ordering::Relaxed);
            }
        }
        done.store(true, Ordering::Release);
    });

    assert_eq!(
        violations.load(Ordering::Relaxed),
        0,
        "worker remained active while QuiesceGuard was held"
    );
}

#[test]
fn async_io_pool_concurrent_dma_and_deterministic_flush() {
    const BLOCKS: usize = 256;
    const BLOCK_SIZE: usize = 256;
    let total_bytes = BLOCKS * BLOCK_SIZE;

    let mem_sync = alloc_ram(total_bytes);
    let mem_async = alloc_ram(total_bytes);

    let sync_pool = AsyncIoPool::sync();
    let async_pool = AsyncIoPool::new(4).expect("spawn 4 async I/O workers");
    assert!(!sync_pool.is_parallel());
    assert!(async_pool.is_parallel());

    let sync_h = sync_pool.handle();
    let async_h = async_pool.handle();

    for blk in 0..BLOCKS {
        let addr = (blk * BLOCK_SIZE) as u64;
        let payload: Vec<u8> = (0..BLOCK_SIZE)
            .map(|j| ((blk * 31 + j * 17) & 0xFF) as u8)
            .collect();
        let ms = mem_sync.clone();
        let ps = payload.clone();
        sync_h.submit(move || {
            ms.write_slice(&ps, GuestAddress(addr)).unwrap();
        });
        let ma = mem_async.clone();
        async_h.submit(move || {
            ma.write_slice(&payload, GuestAddress(addr)).unwrap();
        });
    }

    sync_pool.flush();
    async_pool.flush();
    assert_eq!(async_pool.inflight(), 0);

    let mut buf_sync = vec![0u8; total_bytes];
    let mut buf_async = vec![0u8; total_bytes];
    mem_sync.read_slice(&mut buf_sync, GuestAddress(0)).unwrap();
    mem_async
        .read_slice(&mut buf_async, GuestAddress(0))
        .unwrap();
    assert_eq!(buf_sync, buf_async);
}
