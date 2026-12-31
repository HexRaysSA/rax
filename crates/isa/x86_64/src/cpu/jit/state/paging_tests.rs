//! Cached native regions must obey current instruction-fetch permissions.

use super::{JitRegion, X86_64Vcpu};
use rax_contracts::{VCpu, VcpuExit};
use rax_core::error::Error;
use rax_state::snapshot::SystemRegisters;
use std::sync::Arc;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

const ENTRY: u64 = 0x8000;
const LEAF: u64 = 0x4000 + (ENTRY >> 12) * 8;

fn cached_cpu() -> (X86_64Vcpu, Arc<GuestMemoryMmap>) {
    let memory = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x40000)]).unwrap());
    for (address, value) in [(0x1000, 0x2007u64), (0x2000, 0x3007), (0x3000, 0x4007)] {
        memory
            .write_obj(value.to_le(), GuestAddress(address))
            .unwrap();
    }
    for page in 0..64u64 {
        memory
            .write_obj((page * 0x1000 | 3).to_le(), GuestAddress(0x4000 + page * 8))
            .unwrap();
    }
    // MOV EAX,2; JNZ ENTRY (untaken with seeded ZF); HLT frontier.
    memory
        .write_slice(&[0xb8, 2, 0, 0, 0, 0x75, 0xf9, 0xf4], GuestAddress(ENTRY))
        .unwrap();
    let mut cpu = X86_64Vcpu::new(0, memory.clone());
    cpu.sregs = SystemRegisters::default();
    cpu.sregs.cr0 = (1 << 31) | (1 << 16) | 1;
    cpu.sregs.cr3 = 0x1000;
    cpu.sregs.cr4 = 1 << 5;
    cpu.sregs.efer = (1 << 8) | (1 << 10) | (1 << 11);
    cpu.sregs.cs.l = true;
    cpu.sregs.cs.selector = 8;
    cpu.sregs.cs.type_ = 11;
    cpu.sregs.cs.s = true;
    cpu.sregs.cs.present = true;
    cpu.sregs.ss.selector = 16;
    cpu.sregs.ss.type_ = 3;
    cpu.sregs.ss.s = true;
    cpu.sregs.ss.present = true;
    cpu.regs.rip = ENTRY;
    cpu.regs.rsp = 0x30000;
    cpu.regs.rflags = 0x42;
    let region = cpu
        .jit_compile_region()
        .unwrap()
        .expect("native scalar loop");
    cpu.jit_cache
        .insert((ENTRY, cpu.jit_mode_tag()), Some(Arc::new(region)));
    (cpu, memory)
}

#[test]
fn cached_native_region_cannot_execute_after_its_source_becomes_nx() {
    let (mut cpu, memory) = cached_cpu();
    memory
        .write_obj((ENTRY | 3 | (1u64 << 63)).to_le(), GuestAddress(LEAF))
        .unwrap();
    cpu.mmu.flush_tlb();
    // No exception handler is installed. The run loop must attempt #PF delivery,
    // rather than execute the previously cached MOV and reach HLT.
    let result = cpu.run();
    assert!(
        matches!(result, Err(Error::FaultDelivery { .. })),
        "{result:?}"
    );
    assert_eq!(cpu.regs.rax, 0);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn warm_instruction_window_observes_writes_privilege_and_translation_changes() {
    let (mut cpu, memory) = cached_cpu();
    assert_eq!(cpu.fetch().unwrap().0[1], 2);
    memory.write_obj(3u8, GuestAddress(ENTRY + 1)).unwrap();
    assert_eq!(cpu.fetch().unwrap().0[1], 3);
    // Supervisor-only source is inaccessible at CPL3 even without a flush.
    cpu.sregs.cs.selector |= 3;
    assert!(matches!(
        cpu.fetch(),
        Err(Error::PageFault { vaddr: ENTRY, .. })
    ));
    cpu.sregs.cs.selector &= !3;
    assert_eq!(cpu.fetch().unwrap().0[1], 3);
    memory
        .write_obj(0x9003u64.to_le(), GuestAddress(LEAF))
        .unwrap();
    memory.write_obj(0x90u8, GuestAddress(0x9000)).unwrap();
    cpu.mmu.flush_tlb();
    assert_eq!(cpu.fetch().unwrap().0[0], 0x90);
    memory
        .write_obj((0x9003u64 | (1 << 63)).to_le(), GuestAddress(LEAF))
        .unwrap();
    cpu.mmu.flush_tlb();
    assert!(matches!(
        cpu.fetch(),
        Err(Error::PageFault { vaddr: ENTRY, .. })
    ));
}

#[cfg(target_arch = "x86_64")]
#[test]
fn hot_plain_ram_translation_matches_direct_execution() {
    let (mut native, _) = cached_cpu();
    let (mut direct, _) = cached_cpu();
    let key = native.jit_cache_key(ENTRY);
    let region = native.jit_compile_hot_translation(key, true).unwrap();
    native.jit_run_region_with_budget(&region, 1);
    for _ in 0..2 {
        assert!(direct.step().unwrap().is_none());
    }
    direct.materialize_flags();
    assert_eq!(native.regs.rip, ENTRY + 7);
    assert_eq!(native.regs.rip, direct.regs.rip);
    assert_eq!(native.regs.rax, direct.regs.rax);
    assert_eq!(native.regs.rflags, direct.regs.rflags);
    assert_eq!(native.insn_count, direct.insn_count);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn dormant_translation_rechecks_source_policy_bytes_and_execute_permission() {
    let (mut cpu, memory) = cached_cpu();
    let key = cpu.jit_cache_key(ENTRY);
    let original = cpu.jit_compile_hot_translation(key, true).unwrap();
    // A different PML4 pointing to the same lower-level tables.
    memory
        .write_obj(0x2007u64.to_le(), GuestAddress(0x30000))
        .unwrap();
    cpu.sregs.cr3 = 0x30000;
    cpu.mmu.flush_tlb();
    let key = cpu.jit_cache_key(ENTRY);
    let reused = cpu.jit_match_translation(key, true).unwrap();
    assert!(Arc::ptr_eq(&original, &reused));
    assert!(cpu.jit_match_translation(key, false).is_none());
    memory.write_obj(3u8, GuestAddress(ENTRY + 1)).unwrap();
    assert!(cpu.jit_match_translation(key, true).is_none());
    memory.write_obj(2u8, GuestAddress(ENTRY + 1)).unwrap();
    memory
        .write_obj((ENTRY | 3 | (1u64 << 63)).to_le(), GuestAddress(LEAF))
        .unwrap();
    cpu.mmu.flush_tlb();
    assert!(cpu.jit_match_translation(key, true).is_none());
}

/// Run up to the next HLT, which ends the previous wait for an interrupt.
fn run_from(cpu: &mut X86_64Vcpu, rip: u64) {
    cpu.halted = false;
    cpu.regs.rip = rip;
    cpu.regs.rflags = 0x42;
    let before = cpu.insn_count;
    assert!(matches!(cpu.run().unwrap(), VcpuExit::Hlt));
    assert_ne!(cpu.insn_count, before);
}

/// Another page appears at the address of the code. Only the TLB flush of a
/// CR3 reload tells the CPU.
#[test]
fn cached_native_region_follows_a_remap_of_its_source() {
    let (mut cpu, memory) = cached_cpu();
    // MOV EAX,3; HLT
    memory
        .write_slice(&[0xb8, 3, 0, 0, 0, 0xf4], GuestAddress(0x9000))
        .unwrap();
    for (frame, value) in [(ENTRY, 2), (0x9000, 3), (ENTRY, 2)] {
        memory
            .write_obj((frame | 3).to_le(), GuestAddress(LEAF))
            .unwrap();
        cpu.mmu.flush_tlb();
        run_from(&mut cpu, ENTRY);
        assert_eq!(cpu.regs.rax, value);
    }
}

/// Devices and the host store to RAM without the CPU. Nothing counts these
/// stores, so a compiled region returns only if the code is still the same.
#[test]
fn native_regions_do_not_return_after_a_store_from_outside_the_cpu() {
    const LOOP: u64 = 0x10000;
    let (mut cpu, memory) = cached_cpu();
    for value in [2u8, 3, 4] {
        // MOV ECX,1000; next: MOV EAX,value; DEC ECX; JNZ next; HLT
        let code = [
            0xb9, 0xe8, 0x03, 0, 0, 0xb8, value, 0, 0, 0, 0xff, 0xc9, 0x75, 0xf7, 0xf4,
        ];
        memory.write_slice(&code, GuestAddress(LOOP)).unwrap();
        cpu.invalidate_translation_dependent_caches();
        run_from(&mut cpu, LOOP);
        assert_eq!(cpu.regs.rax, u64::from(value));
        let key = (LOOP + 5, cpu.jit_mode_tag());
        assert!(matches!(cpu.jit_cache.get(&key), Some(Some(_))));
    }
}

/// The instruction behind MOV CR3 comes from the new address space, although the
/// region was compiled in the old one.
#[test]
fn a_native_cr3_load_continues_with_the_code_of_the_new_address_space() {
    const CODE: u64 = 0x10000;
    const OTHER_CODE: u64 = 0x11000;
    const OTHER_PML4: u64 = 0x30000;
    let (mut cpu, memory) = cached_cpu();
    // MOV CR3,RBX; MOV EAX,value; JNZ CODE (not taken); HLT
    for (address, value) in [(CODE, 2), (OTHER_CODE, 3)] {
        let code = [0x0f, 0x22, 0xdb, 0xb8, value, 0, 0, 0, 0x75, 0xf6, 0xf4];
        memory.write_slice(&code, GuestAddress(address)).unwrap();
    }
    let tables = OTHER_PML4..OTHER_PML4 + 0x3000;
    for table in tables.step_by(0x1000) {
        memory
            .write_obj((table + 0x1007).to_le(), GuestAddress(table))
            .unwrap();
    }
    for page in 0..64u64 {
        let frame = match page << 12 {
            CODE => OTHER_CODE,
            address => address,
        };
        memory
            .write_obj(
                (frame | 3).to_le(),
                GuestAddress(OTHER_PML4 + 0x3000 + page * 8),
            )
            .unwrap();
    }
    cpu.regs.rip = CODE;
    cpu.regs.rbx = OTHER_PML4;
    let region = cpu.jit_compile_region().unwrap().expect("native CR3 load");
    cpu.jit_cache
        .insert((CODE, cpu.jit_mode_tag()), Some(Arc::new(region)));
    // Native code performs the load and leaves the region behind it.
    cpu.regs.rflags = 0x42;
    let retired = cpu.insn_count;
    assert!(cpu.jit_try_block().unwrap());
    assert_eq!((cpu.regs.rip, cpu.insn_count), (CODE + 3, retired + 1));
    assert_eq!(cpu.sregs.cr3, OTHER_PML4);
    run_from(&mut cpu, CODE + 3);
    assert_eq!(cpu.regs.rax, 3);
}

/// A function that a region calls maps another page at the address of the
/// caller. The value of CR3 stays the same, so that only the TLB flush tells
/// that the code behind the CALL is different.
#[test]
fn a_native_caller_follows_a_remap_by_its_callee() {
    const CALLER: u64 = 0x10000;
    const OTHER_CALLER: u64 = 0x11000;
    const CALLEE: u64 = 0x12000;
    const RETURN: u64 = CALLER + 5;
    // MOV [RDI],RBX stores the new page table entry of the caller.
    let store = [0x48, 0x89, 0x1f];
    let flushes: [(&str, &[u8]); 3] = [
        // MOV RAX,CR3; MOV CR3,RAX
        ("CR3", &[0x0f, 0x20, 0xd8, 0x0f, 0x22, 0xd8]),
        // INVLPG [RSI]
        ("INVLPG", &[0x0f, 0x01, 0x3e]),
        // XOR EAX,EAX; INVPCID RAX,[RSI]
        ("INVPCID", &[0x31, 0xc0, 0x66, 0x0f, 0x38, 0x82, 0x06]),
    ];
    for (name, flush) in flushes {
        for native_callee in [false, true] {
            let (mut cpu, memory) = cached_cpu();
            for (address, value) in [(CALLER, 2), (OTHER_CALLER, 3)] {
                // CALL CALLEE; MOV EAX,value; HLT
                let code = [0xe8, 0xfb, 0x1f, 0, 0, 0xb8, value, 0, 0, 0, 0xf4];
                memory.write_slice(&code, GuestAddress(address)).unwrap();
            }
            let callee = [&store[..], flush, &[0xc3]].concat();
            memory.write_slice(&callee, GuestAddress(CALLEE)).unwrap();
            // An INVPCID descriptor with PCID 0 and the address of the caller.
            let descriptor = if name == "INVPCID" { 0x20000 } else { CALLER };
            if name == "INVPCID" {
                memory.write_obj(0u64, GuestAddress(descriptor)).unwrap();
                memory
                    .write_obj(CALLER.to_le(), GuestAddress(descriptor + 8))
                    .unwrap();
            }
            cpu.regs.rdi = 0x4000 + (CALLER >> 12) * 8;
            cpu.regs.rbx = OTHER_CALLER | 3;
            cpu.regs.rsi = descriptor;
            if native_callee {
                cpu.regs.rip = CALLEE;
                let region = cpu
                    .jit_compile_region_with_edge_exits(true)
                    .unwrap()
                    .expect("native callee");
                cpu.jit_cache
                    .insert((CALLEE, cpu.jit_mode_tag()), Some(Arc::new(region)));
            }
            cpu.regs.rip = CALLER;
            let region = cpu.jit_compile_region().unwrap().expect("native caller");
            assert!(region.native_block_pcs.binary_search(&RETURN).is_ok());
            cpu.jit_cache
                .insert((CALLER, cpu.jit_mode_tag()), Some(Arc::new(region)));
            run_from(&mut cpu, CALLER);
            assert_eq!(cpu.regs.rax, 3, "{name}, native callee {native_callee}");
        }
    }
}

#[test]
fn stores_through_another_mapping_drop_cached_native_regions() {
    const WRITER: u64 = 0x10000;
    const ALIAS: u64 = 0x20000;
    let (mut cpu, memory) = cached_cpu();
    memory
        .write_obj(
            (ENTRY | 3).to_le(),
            GuestAddress(0x4000 + (ALIAS >> 12) * 8),
        )
        .unwrap();
    // MOV [RBX],AL; HLT
    memory
        .write_slice(&[0x88, 0x03, 0xf4], GuestAddress(WRITER))
        .unwrap();
    for value in [2, 5, 7] {
        cpu.regs.rip = WRITER;
        cpu.regs.rax = value;
        // The immediate operand of the MOV at ENTRY.
        cpu.regs.rbx = ALIAS + 1;
        // The region stops in front of a store that it cannot perform.
        assert!(cpu.jit_try_block().unwrap());
        let rip = cpu.regs.rip;
        run_from(&mut cpu, rip);
        cpu.regs.rax = 0;
        run_from(&mut cpu, ENTRY);
        assert_eq!(cpu.regs.rax, value);
    }
}

#[test]
fn read_only_source_pages_remain_executable_by_cached_native_regions() {
    let (mut cpu, memory) = cached_cpu();
    memory
        .write_obj((ENTRY | 1).to_le(), GuestAddress(LEAF))
        .unwrap();
    cpu.mmu.flush_tlb();
    assert!(matches!(cpu.run().unwrap(), VcpuExit::Hlt));
    assert_eq!(cpu.regs.rax, 2);
}

#[test]
fn protected_paging_admits_cached_and_new_regions_with_live_smap_stac_clac() {
    const USER_PAGE: u64 = 0x10000;
    const USER_PTE: u64 = 0x4000 + (USER_PAGE >> 12) * 8;

    // 1) Cached and newly compiled regions remain eligible under CR4.SMAP / CR4.PKE.
    for control in [1_u64 << 21, 1 << 22, (1 << 21) | (1 << 22)] {
        let (mut cpu, _) = cached_cpu();
        let key = (ENTRY, cpu.jit_mode_tag());
        let region = cpu.jit_cache.get(&key).unwrap().as_ref().unwrap().clone();
        cpu.sregs.cr4 |= control;
        assert!(cpu.jit_source_pages_accessible(&region));
        assert!(cpu.jit_compile_region().unwrap().is_some());
        assert!(cpu.jit_try_block().unwrap());
        assert_eq!(cpu.regs.rax, 2);
    }

    // 2) Live STAC -> user load/store -> CLAC executes natively and matches direct.
    let (mut cpu, memory) = cached_cpu();
    memory
        .write_obj((USER_PAGE | 7).to_le(), GuestAddress(USER_PTE))
        .unwrap();
    memory
        .write_obj(0x1122_3344u32.to_le(), GuestAddress(USER_PAGE))
        .unwrap();
    // stac; mov eax, [rbx]; add eax, 1; mov [rbx], eax; clac; hlt
    let code = [
        0x0f, 0x01, 0xcb, // stac
        0x8b, 0x03, // mov eax, [rbx]
        0x83, 0xc0, 0x01, // add eax, 1
        0x89, 0x03, // mov [rbx], eax
        0x0f, 0x01, 0xca, // clac
        0xf4, // hlt
    ];
    memory.write_slice(&code, GuestAddress(ENTRY)).unwrap();
    cpu.sregs.cr4 |= 1 << 21; // CR4.SMAP
    cpu.regs.rbx = USER_PAGE;
    cpu.regs.rflags = 0x2; // AC=0
    cpu.mmu.flush_tlb();
    let region = cpu
        .jit_compile_region()
        .unwrap()
        .expect("SMAP STAC/CLAC region must compile");
    cpu.jit_run_region_verified(&region);
    assert_eq!(cpu.regs.rax, 0x1122_3345);
    assert_eq!(cpu.regs.rflags & (1 << 18), 0, "CLAC must leave AC=0");
    assert_eq!(
        u32::from_le(memory.read_obj::<u32>(GuestAddress(USER_PAGE)).unwrap()),
        0x1122_3345
    );

    // 3) Live CLAC mid-region enforces SMAP #PF on a subsequent user load.
    let (mut cpu, memory) = cached_cpu();
    memory
        .write_obj((USER_PAGE | 7).to_le(), GuestAddress(USER_PTE))
        .unwrap();
    memory
        .write_obj(0xdead_beefu32.to_le(), GuestAddress(USER_PAGE))
        .unwrap();
    // stac; mov eax, [rbx]; clac; mov ecx, [rbx]; hlt
    let fault_code = [
        0x0f, 0x01, 0xcb, // stac (3)
        0x8b, 0x03, // mov eax, [rbx] (2)
        0x0f, 0x01, 0xca, // clac (3)
        0x8b, 0x0b, // mov ecx, [rbx] (2) -> SMAP #PF at ENTRY+8
        0xf4, // hlt
    ];
    memory
        .write_slice(&fault_code, GuestAddress(ENTRY))
        .unwrap();
    cpu.sregs.cr4 |= 1 << 21; // CR4.SMAP
    cpu.regs.rbx = USER_PAGE;
    cpu.regs.rcx = 0x1234;
    cpu.regs.rflags = 0x2; // AC=0
    cpu.mmu.flush_tlb();
    let region = cpu
        .jit_compile_region()
        .unwrap()
        .expect("SMAP fault region must compile");
    cpu.jit_run_region_native(&region);
    assert_eq!(cpu.regs.rax, 0xdead_beef, "pre-CLAC load committed");
    assert_eq!(cpu.regs.rcx, 0x1234, "post-CLAC load must not commit");
    assert_eq!(cpu.regs.rip, ENTRY + 8, "deopt precisely at faulting load");
    assert_eq!(cpu.regs.rflags & (1 << 18), 0);
    let err = cpu.step().unwrap_err();
    assert!(
        matches!(err, Error::PageFault { vaddr, error_code } if vaddr == USER_PAGE && error_code & 1 != 0),
        "expected SMAP #PF, got {err:?}"
    );
}

/// Run the region that ends behind WRPKRU at `end`, and then the next one with `run`.
fn run_across_wrpkru(cpu: &mut X86_64Vcpu, end: u64, run: fn(&mut X86_64Vcpu, &JitRegion)) {
    let region = cpu
        .jit_compile_region()
        .unwrap()
        .expect("WRPKRU region must compile");
    run(cpu, &region);
    assert_eq!(cpu.regs.rip, end, "WRPKRU ends the region");
    let region = cpu
        .jit_compile_region()
        .unwrap()
        .expect("the region behind WRPKRU must compile");
    run(cpu, &region);
}

#[test]
fn protected_paging_enforces_live_wrpkru_pke_ad_and_wd_rights() {
    const USER_PAGE: u64 = 0x10000;
    const USER_PTE: u64 = 0x4000 + (USER_PAGE >> 12) * 8;
    const PKEY: u64 = 3;
    let pte_with_pkey = USER_PAGE | 7 | (PKEY << 59);

    // 1) Starting with AD+WD set in PKRU, live WRPKRU(0) unlocks read+write natively.
    let (mut cpu, memory) = cached_cpu();
    memory
        .write_obj(pte_with_pkey.to_le(), GuestAddress(USER_PTE))
        .unwrap();
    memory
        .write_obj(0x5566_7788u32.to_le(), GuestAddress(USER_PAGE))
        .unwrap();
    // xor ecx,ecx; xor edx,edx; xor eax,eax; wrpkru; mov esi,[rbx]; add esi,1; mov [rbx],esi; hlt
    let unlock_code = [
        0x31, 0xc9, // xor ecx, ecx
        0x31, 0xd2, // xor edx, edx
        0x31, 0xc0, // xor eax, eax
        0x0f, 0x01, 0xef, // wrpkru
        0x8b, 0x33, // mov esi, [rbx]
        0x83, 0xc6, 0x01, // add esi, 1
        0x89, 0x33, // mov [rbx], esi
        0xf4, // hlt
    ];
    memory
        .write_slice(&unlock_code, GuestAddress(ENTRY))
        .unwrap();
    cpu.sregs.cr4 |= 1 << 22; // CR4.PKE
    cpu.pkru = 0b11 << (2 * PKEY); // AD=1, WD=1 initially
    cpu.regs.rbx = USER_PAGE;
    cpu.mmu.flush_tlb();
    run_across_wrpkru(&mut cpu, ENTRY + 9, |cpu, region| {
        cpu.jit_run_region_verified(region);
    });
    assert_eq!(cpu.pkru, 0);
    assert_eq!(cpu.regs.rsi, 0x5566_7789);
    assert_eq!(
        u32::from_le(memory.read_obj::<u32>(GuestAddress(USER_PAGE)).unwrap()),
        0x5566_7789
    );

    // 2) Live WRPKRU sets WD=1 for key 3: read succeeds natively, write faults with PK=1.
    let (mut cpu, memory) = cached_cpu();
    memory
        .write_obj(pte_with_pkey.to_le(), GuestAddress(USER_PTE))
        .unwrap();
    memory
        .write_obj(0x1357_9bdfu32.to_le(), GuestAddress(USER_PAGE))
        .unwrap();
    // xor ecx,ecx; xor edx,edx; mov eax,0x80; wrpkru; mov esi,[rbx]; mov [rbx],esi; hlt
    let wd_code = [
        0x31, 0xc9, // 2
        0x31, 0xd2, // 2
        0xb8, 0x80, 0x00, 0x00, 0x00, // 5 (WD=1 for key 3)
        0x0f, 0x01, 0xef, // 3 (wrpkru)
        0x8b, 0x33, // 2 (mov esi, [rbx] -> succeeds)
        0x89, 0x33, // 2 (mov [rbx], esi -> PKE #PF at ENTRY+14)
        0xf4,
    ];
    memory.write_slice(&wd_code, GuestAddress(ENTRY)).unwrap();
    cpu.sregs.cr4 |= 1 << 22; // CR4.PKE (CR0.WP already 1)
    cpu.pkru = 0;
    cpu.regs.rbx = USER_PAGE;
    cpu.mmu.flush_tlb();
    run_across_wrpkru(&mut cpu, ENTRY + 12, |cpu, region| {
        cpu.jit_run_region_native(region);
    });
    assert_eq!(cpu.pkru, 0x80);
    assert_eq!(cpu.regs.rsi, 0x1357_9bdf, "read under WD=1 committed");
    assert_eq!(
        cpu.regs.rip,
        ENTRY + 14,
        "deopt precisely at faulting store"
    );
    let err = cpu.step().unwrap_err();
    assert!(
        matches!(err, Error::PageFault { vaddr, error_code } if vaddr == USER_PAGE && (error_code & (1 << 5)) != 0),
        "expected PKE WD #PF with PK=1, got {err:?}"
    );

    // 3) Live WRPKRU sets AD=1 for key 3: read faults with PK=1.
    let (mut cpu, memory) = cached_cpu();
    memory
        .write_obj(pte_with_pkey.to_le(), GuestAddress(USER_PTE))
        .unwrap();
    memory
        .write_obj(0x2468_ace0u32.to_le(), GuestAddress(USER_PAGE))
        .unwrap();
    // xor ecx,ecx; xor edx,edx; mov eax,0x40; wrpkru; mov esi,[rbx]; hlt
    let ad_code = [
        0x31, 0xc9, // 2
        0x31, 0xd2, // 2
        0xb8, 0x40, 0x00, 0x00, 0x00, // 5 (AD=1 for key 3)
        0x0f, 0x01, 0xef, // 3 (wrpkru)
        0x8b, 0x33, // 2 (mov esi, [rbx] -> PKE #PF at ENTRY+12)
        0xf4,
    ];
    memory.write_slice(&ad_code, GuestAddress(ENTRY)).unwrap();
    cpu.sregs.cr4 |= 1 << 22;
    cpu.pkru = 0;
    cpu.regs.rbx = USER_PAGE;
    cpu.regs.rsi = 0x9999;
    cpu.mmu.flush_tlb();
    run_across_wrpkru(&mut cpu, ENTRY + 12, |cpu, region| {
        cpu.jit_run_region_native(region);
    });
    assert_eq!(cpu.pkru, 0x40);
    assert_eq!(cpu.regs.rsi, 0x9999, "read under AD=1 must not commit");
    assert_eq!(cpu.regs.rip, ENTRY + 12, "deopt precisely at faulting load");
    let err = cpu.step().unwrap_err();
    assert!(
        matches!(err, Error::PageFault { vaddr, error_code } if vaddr == USER_PAGE && (error_code & (1 << 5)) != 0),
        "expected PKE AD #PF with PK=1, got {err:?}"
    );
}

/// XRSTOR loads PKRU. A page that the region read before must not stay readable
/// through the inline TLB.
#[cfg(target_arch = "x86_64")]
#[test]
fn xrstor_of_pkru_revokes_pages_that_the_region_already_accessed() {
    const USER_PAGE: u64 = 0x10000;
    const USER_PTE: u64 = 0x4000 + (USER_PAGE >> 12) * 8;
    const AREA: u64 = 0x20000;
    const PKEY: u64 = 3;
    const PKRU_COMPONENT: u64 = 1 << 9;
    const PKRU_OFFSET: u64 = 2688;

    let (mut cpu, memory) = cached_cpu();
    memory
        .write_obj(
            (USER_PAGE | 7 | (PKEY << 59)).to_le(),
            GuestAddress(USER_PTE),
        )
        .unwrap();
    memory
        .write_obj(0x2468_ace0u32.to_le(), GuestAddress(USER_PAGE))
        .unwrap();
    // The header follows the 512 bytes of the legacy region.
    memory
        .write_obj(PKRU_COMPONENT.to_le(), GuestAddress(AREA + 512))
        .unwrap();
    let access_disabled = 1u32 << (2 * PKEY);
    memory
        .write_obj(access_disabled.to_le(), GuestAddress(AREA + PKRU_OFFSET))
        .unwrap();
    let code = [
        0x8b, 0x33, // mov esi,[rbx]
        0x8b, 0x6b, 0x04, // mov ebp,[rbx+4]
        0x31, 0xd2, // xor edx,edx
        0xb8, 0x00, 0x02, 0x00, 0x00, // mov eax,0x200
        0x0f, 0xae, 0x2f, // xrstor [rdi]
        0x8b, 0x0b, // mov ecx,[rbx] -> #PF at ENTRY+15
        0xf4,
    ];
    memory.write_slice(&code, GuestAddress(ENTRY)).unwrap();
    cpu.sregs.cr4 |= (1 << 22) | (1 << 18) | (1 << 9); // PKE, OSXSAVE, OSFXSR
    cpu.xcr0 = PKRU_COMPONENT | 7;
    cpu.pkru = 0;
    cpu.regs.rbx = USER_PAGE;
    cpu.regs.rdi = AREA;
    cpu.regs.rcx = 0x9999;
    cpu.mmu.flush_tlb();
    let region = cpu
        .jit_compile_region()
        .unwrap()
        .expect("the XRSTOR region compiles");
    cpu.jit_run_region_native(&region);
    assert_eq!(cpu.regs.rsi, 0x2468_ace0);
    assert_eq!(cpu.pkru, access_disabled, "XRSTOR runs in native code");
    assert_eq!(cpu.regs.rcx, 0x9999, "the load after XRSTOR committed");
    assert_eq!(cpu.regs.rip, ENTRY + 15);
    let err = cpu.step().unwrap_err();
    assert!(
        matches!(err, Error::PageFault { vaddr, error_code } if vaddr == USER_PAGE && (error_code & (1 << 5)) != 0),
        "expected #PF with PK=1, got {err:?}"
    );
}

#[test]
fn inline_fast_tlb_hits_without_helpers_and_preserves_partial_regs_aliases_and_flags() {
    const DATA_PAGE: u64 = 0x12000;
    const GS_PAGE: u64 = 0x13000;
    const STACK_PAGE: u64 = 0x14000;

    let (mut cpu, memory) = cached_cpu();
    memory
        .write_obj(0x1122_3344_5566_7788u64.to_le(), GuestAddress(DATA_PAGE))
        .unwrap();
    memory
        .write_obj(
            0xAABB_CCDD_EEFF_99AAu64.to_le(),
            GuestAddress(DATA_PAGE + 8),
        )
        .unwrap();
    memory
        .write_obj(
            0xCAFE_BABE_DEAD_BEEFu64.to_le(),
            GuestAddress(GS_PAGE + 0x10),
        )
        .unwrap();
    memory
        .write_obj(
            0x0102_0304_0506_0708u64.to_le(),
            GuestAddress(STACK_PAGE + 8),
        )
        .unwrap();

    // Exercise:
    // - partial B1/B2 loads into RAX, RSI, RDI, RBX, R8 (must preserve upper bits!)
    // - signed B1/B2/B4 loads (movsx / movsxd)
    // - RBP load syncing saved RBP slot (`mov rbp, [rbp+8]`)
    // - GS-relative load (`mov r10, gs:[0x10]`)
    // - self-aliasing stores (`mov [rsi], rsi`, `mov [rax+8], rax`, `mov [rsp], r10`)
    // - RFLAGS preservation across loads/stores (seeded CF=1, ZF=1, SF=1, OF=1)
    let code: &[u8] = &[
        0x8A, 0x07, // mov al, byte [rdi]        (partial B1 -> RAX; upper 56 preserved)
        0x66, 0x8B, 0x36, // mov si, word [rsi]        (partial B2 -> RSI; upper 48 preserved)
        0x8A, 0x1A, // mov bl, byte [rdx]        (partial B1 -> RBX; upper 56 preserved)
        0x66, 0x44, 0x8B,
        0x02, // mov r8w, word [rdx]       (partial B2 -> R8;  upper 48 preserved)
        0x48, 0x0F, 0xBE, 0x4A, 0x08, // movsx rcx, byte [rdx+8]   (signed B1: 0xAA -> -86)
        0x4C, 0x63, 0x4A,
        0x08, // movsxd r9, dword [rdx+8]  (signed B4: 0xEEFF99AA -> sign-ext)
        0x65, 0x4C, 0x8B, 0x14, 0x25, 0x10, 0x00, 0x00, 0x00, // mov r10, gs:[0x10]
        0x48, 0x8B, 0x6D, 0x08, // mov rbp, [rbp+8]          (state-backed RBP destination)
        0x48, 0x89, 0x14, 0x24, // mov [rsp], rdx            (state-backed RSP base store)
        0x4C, 0x89, 0x52, 0x18, // mov [rdx+0x18], r10       (B8 store)
        0x88, 0x5A, 0x20, // mov [rdx+0x20], bl        (B1 store)
        0x66, 0x89, 0x72, 0x22, // mov [rdx+0x22], si        (B2 store)
        0x89, 0x4A, 0x24, // mov [rdx+0x24], ecx       (B4 store)
        0xF4, // hlt
    ];
    memory.write_slice(code, GuestAddress(ENTRY)).unwrap();

    let seed_state = |c: &mut X86_64Vcpu| {
        c.regs.rip = ENTRY;
        c.regs.rax = 0xF0F0_F0F0_F0F0_F000;
        c.regs.rsi = DATA_PAGE; // low 16 bits = 0x2000; will become 0x7788 while upper 48 stay 0x0000_0000_0001
        c.regs.rdi = DATA_PAGE;
        c.regs.rdx = DATA_PAGE;
        c.regs.rbx = 0xAAAA_BBBB_CCCC_DD00;
        c.regs.r8 = 0x1111_2222_3333_0000;
        c.regs.rbp = STACK_PAGE;
        c.regs.rsp = STACK_PAGE + 0x100;
        c.sregs.gs.base = GS_PAGE;
        c.regs.rflags = 0x8C3; // CF | PF | ZF | SF | OF | reserved bit 1
    };

    // Run direct interpreter reference.
    let (mut direct, direct_mem) = cached_cpu();
    direct_mem.write_slice(code, GuestAddress(ENTRY)).unwrap();
    direct_mem
        .write_obj(0x1122_3344_5566_7788u64.to_le(), GuestAddress(DATA_PAGE))
        .unwrap();
    direct_mem
        .write_obj(
            0xAABB_CCDD_EEFF_99AAu64.to_le(),
            GuestAddress(DATA_PAGE + 8),
        )
        .unwrap();
    direct_mem
        .write_obj(
            0xCAFE_BABE_DEAD_BEEFu64.to_le(),
            GuestAddress(GS_PAGE + 0x10),
        )
        .unwrap();
    direct_mem
        .write_obj(
            0x0102_0304_0506_0708u64.to_le(),
            GuestAddress(STACK_PAGE + 8),
        )
        .unwrap();
    seed_state(&mut direct);
    loop {
        if let Some(exit) = direct.step().unwrap() {
            assert!(matches!(exit, VcpuExit::Hlt));
            break;
        }
    }
    direct.materialize_flags();

    // Compile and run native once to warm both jit_read_tlb and jit_write_tlb.
    seed_state(&mut cpu);
    let region = cpu
        .jit_compile_region()
        .unwrap()
        .expect("fast-TLB test region must compile");
    cpu.jit_run_region_native(&region);
    assert_eq!(cpu.regs.rax, direct.regs.rax);
    assert_eq!(cpu.regs.rsi, direct.regs.rsi);
    assert_eq!(cpu.regs.rbx, direct.regs.rbx);
    assert_eq!(cpu.regs.rcx, direct.regs.rcx);
    assert_eq!(cpu.regs.r8, direct.regs.r8);
    assert_eq!(cpu.regs.r9, direct.regs.r9);
    assert_eq!(cpu.regs.r10, direct.regs.r10);
    assert_eq!(cpu.regs.rbp, direct.regs.rbp);
    assert_eq!(cpu.regs.rflags, direct.regs.rflags);

    // Now prove the warm second run executes 100% through the inline fast-TLB
    // WITHOUT calling load_fn or store_fn (setting both helper pointers to 0
    // would SIGSEGV if any access missed the inline fast-TLB!).
    memory
        .write_obj(0u64.to_le(), GuestAddress(DATA_PAGE + 0x18))
        .unwrap();
    memory
        .write_obj(0u64.to_le(), GuestAddress(DATA_PAGE + 0x20))
        .unwrap();
    memory
        .write_obj(0u64.to_le(), GuestAddress(STACK_PAGE + 0x100))
        .unwrap();
    seed_state(&mut cpu);
    let mut gr = rax_smir::abi::x86_64::GuestRegs::default();
    gr.gpr[0] = cpu.regs.rax;
    gr.gpr[2] = cpu.regs.rdx;
    gr.gpr[3] = cpu.regs.rbx;
    gr.gpr[4] = cpu.regs.rsp;
    gr.gpr[5] = cpu.regs.rbp;
    gr.gpr[6] = cpu.regs.rsi;
    gr.gpr[7] = cpu.regs.rdi;
    gr.gpr[8] = cpu.regs.r8;
    gr.gs_base = cpu.sregs.gs.base;
    gr.rflags = cpu.regs.rflags;
    gr.exit_pc = ENTRY;
    gr.load_fn = 0; // MUST NOT BE CALLED
    gr.store_fn = 0; // MUST NOT BE CALLED
    cpu.refresh_jit_fast_tlb_ptrs(&mut gr, true);
    assert!(gr.has_read_tlb());
    assert!(gr.has_write_tlb());
    // SAFETY: warm fast-TLB covers every accessed page; `gr` is live.
    unsafe {
        region.exec.run_ptr(region.entry_offset, &mut gr);
    }
    assert_eq!(gr.exit_pc, ENTRY + (code.len() as u64 - 1));
    assert_eq!(gr.gpr[0], direct.regs.rax, "RAX partial-B1 fast-TLB hit");
    assert_eq!(gr.gpr[1], direct.regs.rcx, "RCX signed-B1 fast-TLB hit");
    assert_eq!(gr.gpr[3], direct.regs.rbx, "RBX partial-B1 fast-TLB hit");
    assert_eq!(gr.gpr[5], direct.regs.rbp, "RBP state-backed fast-TLB hit");
    assert_eq!(gr.gpr[6], direct.regs.rsi, "RSI partial-B2 fast-TLB hit");
    assert_eq!(gr.gpr[8], direct.regs.r8, "R8 partial-B2 fast-TLB hit");
    assert_eq!(gr.gpr[9], direct.regs.r9, "R9 signed-B4 fast-TLB hit");
    assert_eq!(gr.gpr[10], direct.regs.r10, "R10 gs-rel fast-TLB hit");
    assert_eq!(gr.rflags & 0x8D5, direct.regs.rflags & 0x8D5);
    assert_eq!(
        u64::from_le(
            memory
                .read_obj::<u64>(GuestAddress(DATA_PAGE + 0x18))
                .unwrap()
        ),
        0xCAFE_BABE_DEAD_BEEF
    );
    assert_eq!(
        u64::from_le(
            memory
                .read_obj::<u64>(GuestAddress(STACK_PAGE + 0x100))
                .unwrap()
        ),
        DATA_PAGE
    );
    assert_eq!(
        memory
            .read_obj::<u8>(GuestAddress(DATA_PAGE + 0x20))
            .unwrap(),
        0x88
    );
    assert_eq!(
        u16::from_le(
            memory
                .read_obj::<u16>(GuestAddress(DATA_PAGE + 0x22))
                .unwrap()
        ),
        0x7788
    );
    assert_eq!(
        u32::from_le(
            memory
                .read_obj::<u32>(GuestAddress(DATA_PAGE + 0x24))
                .unwrap()
        ),
        0xFFFF_FFAA
    );
}

#[test]
fn inline_fast_tlb_enforces_smc_eviction_page_crossing_smap_and_mmio_exclusion() {
    const TARGET_PAGE: u64 = 0x15000;
    const USER_PAGE: u64 = 0x16000;
    const USER_PTE: u64 = 0x4000 + (USER_PAGE >> 12) * 8;
    const LAPIC_VADDR: u64 = 0x17000;
    const LAPIC_PTE: u64 = 0x4000 + (LAPIC_VADDR >> 12) * 8;

    // 1) SMC eviction: warming jit_write_tlb on TARGET_PAGE then marking it
    //    as a code page must evict the write-TLB entry so a subsequent store
    //    deopts before writing.
    let (mut cpu, memory) = cached_cpu();
    let store_code = [0x48, 0x89, 0x07, 0xF4]; // mov [rdi], rax; hlt
    memory
        .write_slice(&store_code, GuestAddress(ENTRY))
        .unwrap();
    cpu.regs.rip = ENTRY;
    cpu.regs.rdi = TARGET_PAGE;
    cpu.regs.rax = 0x1111_2222_3333_4444;
    let region = cpu.jit_compile_region().unwrap().expect("store region");
    cpu.jit_run_region_native(&region);
    assert_eq!(
        u64::from_le(memory.read_obj::<u64>(GuestAddress(TARGET_PAGE)).unwrap()),
        0x1111_2222_3333_4444
    );
    // Now mark TARGET_PAGE as a code page and re-run the same native region.
    cpu.mmu.mark_code_page(TARGET_PAGE);
    cpu.regs.rip = ENTRY;
    cpu.regs.rax = 0x9999_8888_7777_6666;
    cpu.jit_run_region_native(&region);
    assert_eq!(
        cpu.regs.rip, ENTRY,
        "store to newly-marked code page must miss fast-TLB and deopt at ENTRY"
    );
    assert_eq!(
        u64::from_le(memory.read_obj::<u64>(GuestAddress(TARGET_PAGE)).unwrap()),
        0x1111_2222_3333_4444,
        "deopted SMC store must not modify RAM"
    );

    // 2) Cross-page access and non-canonical address miss fast-TLB cleanly.
    let (mut cpu, memory) = cached_cpu();
    memory
        .write_obj(0x1122_3344u32.to_le(), GuestAddress(TARGET_PAGE + 0xFFC))
        .unwrap();
    memory
        .write_obj(0x5566_7788u32.to_le(), GuestAddress(TARGET_PAGE + 0x1000))
        .unwrap();
    let load_code = [0x48, 0x8B, 0x07, 0xF4]; // mov rax, [rdi]; hlt
    memory.write_slice(&load_code, GuestAddress(ENTRY)).unwrap();
    cpu.regs.rip = ENTRY;
    cpu.regs.rdi = TARGET_PAGE; // warm page first
    let load_region = cpu.jit_compile_region().unwrap().expect("load region");
    cpu.jit_run_region_native(&load_region);
    // Cross-page qword load straddling TARGET_PAGE+0xFFC..TARGET_PAGE+0x1004:
    cpu.regs.rip = ENTRY;
    cpu.regs.rdi = TARGET_PAGE + 0xFFC;
    cpu.jit_run_region_native(&load_region);
    assert_eq!(cpu.regs.rax, 0x5566_7788_1122_3344);
    // Non-canonical address must miss fast-TLB and deopt at ENTRY:
    cpu.regs.rip = ENTRY;
    cpu.regs.rdi = 0x1234_5678_9ABC_D000;
    cpu.regs.rax = 0xBEEF;
    cpu.jit_run_region_native(&load_region);
    assert_eq!(cpu.regs.rip, ENTRY);
    assert_eq!(cpu.regs.rax, 0xBEEF);

    // 3) SMAP STAC/CLAC non-pollution: a region containing STAC..CLAC fills the
    //    inline TLB for AC=1 with a user page, and a subsequent AC=0 region
    //    still faults with SMAP #PF.
    let (mut cpu, memory) = cached_cpu();
    memory
        .write_obj((USER_PAGE | 7).to_le(), GuestAddress(USER_PTE))
        .unwrap();
    memory
        .write_obj(0x4242_4242u32.to_le(), GuestAddress(USER_PAGE))
        .unwrap();
    // R1 at ENTRY: stac; mov eax, [rbx]; clac; hlt
    let r1_code = [0x0F, 0x01, 0xCB, 0x8B, 0x03, 0x0F, 0x01, 0xCA, 0xF4];
    // R2 at ENTRY+0x20: mov eax, [rbx]; hlt
    let r2_code = [0x8B, 0x03, 0xF4];
    memory.write_slice(&r1_code, GuestAddress(ENTRY)).unwrap();
    memory
        .write_slice(&r2_code, GuestAddress(ENTRY + 0x20))
        .unwrap();
    cpu.sregs.cr4 |= 1 << 21; // CR4.SMAP
    cpu.regs.rbx = USER_PAGE;
    cpu.regs.rflags = 0x2; // AC=0
    cpu.mmu.flush_tlb();
    cpu.regs.rip = ENTRY;
    let r1 = cpu.jit_compile_region().unwrap().expect("R1");
    assert!(r1.fast_chainable);
    for _ in 0..2 {
        cpu.regs.rip = ENTRY;
        cpu.regs.rax = 0;
        cpu.jit_run_region_native(&r1);
        assert_eq!(cpu.regs.rip, ENTRY + 8);
        assert_eq!(cpu.regs.rax, 0x4242_4242);
    }
    cpu.regs.rip = ENTRY + 0x20;
    let r2 = cpu.jit_compile_region().unwrap().expect("R2");
    cpu.regs.rax = 0xDEAD;
    cpu.jit_run_region_native(&r2);
    assert_eq!(cpu.regs.rip, ENTRY + 0x20, "R2 must deopt for SMAP #PF");
    assert_eq!(
        cpu.regs.rax, 0xDEAD,
        "R2 must not read user page via stale fast-TLB"
    );
    assert!(matches!(cpu.step(), Err(Error::PageFault { vaddr, .. }) if vaddr == USER_PAGE));

    // 4) MMIO exclusion: LAPIC MMIO mapped at LAPIC_VADDR must miss fast-TLB
    //    and deopt cleanly (never populating jit_read_tlb).
    let (mut cpu, memory) = cached_cpu();
    memory
        .write_obj((0xFEE0_0000u64 | 3).to_le(), GuestAddress(LAPIC_PTE))
        .unwrap();
    let mmio_load = [0x8B, 0x07, 0xF4]; // mov eax, [rdi]; hlt
    memory.write_slice(&mmio_load, GuestAddress(ENTRY)).unwrap();
    cpu.regs.rip = ENTRY;
    cpu.regs.rdi = LAPIC_VADDR + 0x20; // LAPIC ID register
    cpu.mmu.flush_tlb();
    let mmio_region = cpu.jit_compile_region().unwrap().expect("mmio load region");
    cpu.jit_run_region_native(&mmio_region);
    assert_eq!(cpu.regs.rip, ENTRY, "MMIO read must deopt to interpreter");
}

#[test]
fn scalar_call_chainable_executes_nested_call_tree_in_place_and_detects_outer_smc() {
    const CALLER_A: u64 = 0x10000;
    const CALLEE_B: u64 = 0x11000;
    const LEAF_C: u64 = 0x12000;
    const STACK_TOP: u64 = 0x15F00;
    const DATA_ADDR: u64 = 0x16000;

    // 1) Normal nested 3-level call tree A -> B -> C with scalar_call_chainable:
    //    A (0x10000): mov rax, 10; call B (rel32 = 0xFF4); add rax, 1000; hlt
    //    B (0x11000): add rax, 20; call C (rel32 = 0xFF7); add rax, 200; ret
    //    C (0x12000): add rax, [rdi]; mov [rdi+8], rax; ret
    let rel_ab = (CALLEE_B as i64 - (CALLER_A as i64 + 12)) as i32;
    let mut code_a = vec![0x48, 0xC7, 0xC0, 10, 0, 0, 0, 0xE8]; // mov rax, 10; call rel32
    code_a.extend_from_slice(&rel_ab.to_le_bytes());
    code_a.extend_from_slice(&[0x48, 0x05, 0xE8, 0x03, 0x00, 0x00, 0xF4]); // add rax, 1000; hlt

    let rel_bc = (LEAF_C as i64 - (CALLEE_B as i64 + 9)) as i32;
    let mut code_b = vec![0x48, 0x83, 0xC0, 20, 0xE8]; // add rax, 20; call rel32
    code_b.extend_from_slice(&rel_bc.to_le_bytes());
    code_b.extend_from_slice(&[0x48, 0x05, 200, 0, 0, 0, 0xC3]); // add rax, 200; ret

    // C: add rax, [rdi]; mov [rdi+8], rax; ret
    let code_c = [0x48, 0x03, 0x07, 0x48, 0x89, 0x47, 0x08, 0xC3];

    let setup = || {
        let (mut cpu, memory) = cached_cpu();
        cpu.set_jit_call(true);
        cpu.set_jit_chained_calls(false);
        memory.write_slice(&code_a, GuestAddress(CALLER_A)).unwrap();
        memory.write_slice(&code_b, GuestAddress(CALLEE_B)).unwrap();
        memory.write_slice(&code_c, GuestAddress(LEAF_C)).unwrap();
        memory
            .write_obj(300u64.to_le(), GuestAddress(DATA_ADDR))
            .unwrap();
        cpu.regs.rsp = STACK_TOP;
        cpu.regs.rdi = DATA_ADDR;
        cpu.regs.rflags = 0x2;
        (cpu, memory)
    };

    // Direct interpreter reference.
    let (mut direct, direct_mem) = setup();
    direct.regs.rip = CALLER_A;
    while direct.regs.rip != CALLER_A + code_a.len() as u64 - 1 {
        direct.step().unwrap();
    }

    // Native nested call tree with A, B, C all cached and stack page warmed in jit_write_tlb.
    let (mut jit, jit_mem) = setup();
    // Warm stack page in jit_write_tlb so `jit_fast_tlb_write_u64` fires on CALL A->B and B->C.
    jit.mmu
        .sync_jit_fast_tlb_context(&jit.sregs, jit.regs.rflags, jit.pkru);
    jit.mmu.populate_jit_write_tlb(STACK_TOP - 8, STACK_TOP - 8);

    jit.regs.rip = LEAF_C;
    let reg_c = jit.jit_compile_region().unwrap().expect("C region");
    assert!(reg_c.fast_chainable && reg_c.scalar_call_chainable);
    let key_c = jit.jit_cache_key(LEAF_C);
    jit.jit_cache.insert(key_c, Some(Arc::new(reg_c)));

    jit.regs.rip = CALLEE_B;
    let reg_b = jit.jit_compile_region().unwrap().expect("B region");
    assert!(!reg_b.fast_chainable && reg_b.scalar_call_chainable);
    let key_b = jit.jit_cache_key(CALLEE_B);
    jit.jit_cache.insert(key_b, Some(Arc::new(reg_b)));

    jit.regs.rip = CALLER_A;
    let reg_a = jit.jit_compile_region().unwrap().expect("A region");
    assert!(!reg_a.fast_chainable && reg_a.scalar_call_chainable);
    jit.jit_run_region_native(&reg_a);

    assert_eq!(jit.regs.rip, direct.regs.rip);
    assert_eq!(jit.regs.rax, direct.regs.rax);
    assert_eq!(jit.regs.rax, 10 + 20 + 300 + 200 + 1000);
    assert_eq!(jit.regs.rsp, STACK_TOP);
    assert_eq!(jit.insn_count, direct.insn_count);
    assert_eq!(
        u64::from_le(
            jit_mem
                .read_obj::<u64>(GuestAddress(DATA_ADDR + 8))
                .unwrap()
        ),
        u64::from_le(
            direct_mem
                .read_obj::<u64>(GuestAddress(DATA_ADDR + 8))
                .unwrap()
        )
    );

    // 2) Inner leaf C patches outer caller A's post-call instruction (`add rax, 1000`
    //    -> `add rax, 5`): A's continuation MUST deopt as stale and execute the new byte.
    let (mut smc_cpu, smc_mem) = cached_cpu();
    smc_cpu.set_jit_call(true);
    smc_cpu.set_jit_chained_calls(false);
    let mut smc_a = vec![0x48, 0xC7, 0xC0, 10, 0, 0, 0, 0xE8];
    smc_a.extend_from_slice(&rel_ab.to_le_bytes());
    let patch_offset = smc_a.len(); // points at `add rax, imm32` (48 05 E8 03 00 00)
    smc_a.extend_from_slice(&[0x48, 0x05, 0xE8, 0x03, 0x00, 0x00, 0xF4]);
    // C_smc: mov dword ptr [rdi], 5; ret  (overwrites imm32 at CALLER_A + patch_offset + 2)
    let smc_c = [0xC7, 0x07, 0x05, 0x00, 0x00, 0x00, 0xC3];
    smc_mem.write_slice(&smc_a, GuestAddress(CALLER_A)).unwrap();
    smc_mem
        .write_slice(&code_b, GuestAddress(CALLEE_B))
        .unwrap();
    smc_mem.write_slice(&smc_c, GuestAddress(LEAF_C)).unwrap();
    smc_cpu.regs.rsp = STACK_TOP;
    smc_cpu.regs.rdi = CALLER_A + patch_offset as u64 + 2;
    smc_cpu.regs.rflags = 0x2;

    smc_cpu.regs.rip = LEAF_C;
    let reg_c_smc = smc_cpu.jit_compile_region().unwrap().expect("C smc region");
    let kc = smc_cpu.jit_cache_key(LEAF_C);
    smc_cpu.jit_cache.insert(kc, Some(Arc::new(reg_c_smc)));

    smc_cpu.regs.rip = CALLEE_B;
    let reg_b_smc = smc_cpu.jit_compile_region().unwrap().expect("B smc region");
    let kb = smc_cpu.jit_cache_key(CALLEE_B);
    smc_cpu.jit_cache.insert(kb, Some(Arc::new(reg_b_smc)));

    smc_cpu.regs.rip = CALLER_A;
    let reg_a_smc = smc_cpu.jit_compile_region().unwrap().expect("A smc region");
    // Warm stack page in jit_write_tlb so `A -> B -> C` takes the in-place
    // `scalar_call_chainable` path inside `rax_jit_call`.
    smc_cpu
        .mmu
        .sync_jit_fast_tlb_context(&smc_cpu.sregs, smc_cpu.regs.rflags, smc_cpu.pkru);
    smc_cpu
        .mmu
        .populate_jit_write_tlb(STACK_TOP - 8, STACK_TOP - 8);
    smc_cpu.jit_run_region_native(&reg_a_smc);

    // Outer caller A MUST deopt before executing its stale `add rax, 1000`
    // continuation (either immediately when `B` leaves its frame at `RET` or at
    // `CALLER_A + patch_offset`).
    let a_hlt = CALLER_A + smc_a.len() as u64 - 1;
    assert_ne!(
        smc_cpu.regs.rip, a_hlt,
        "outer caller A must not run its stale native continuation after inner leaf C patches A's code page"
    );
    assert_eq!(smc_cpu.regs.rax, 10 + 20 + 200);
    // Stepping the remaining architectural instructions executes B's RET (if not
    // yet retired) and A's newly-patched `add rax, 5`.
    while smc_cpu.regs.rip != a_hlt {
        smc_cpu.step().unwrap();
    }
    assert_eq!(smc_cpu.regs.rax, 10 + 20 + 200 + 5);
    assert_eq!(smc_cpu.regs.rsp, STACK_TOP);
}

#[test]
fn fast_tlb_out_of_line_slow_path_handles_u64_wrap_and_live_reg_partial_loads() {
    const DATA_PAGE: u64 = 0x15000;
    let (mut cpu, memory) = cached_cpu();
    // Write test pattern to DATA_PAGE.
    memory
        .write_obj(0xFEDC_BA98_7654_3210u64.to_le(), GuestAddress(DATA_PAGE))
        .unwrap();
    // Code using live host-resident registers (rcx, r9, r12) for B1/B2/B4/B8 loads + stores:
    //   mov cl,  byte [rbx + 0]     ; 8A 0B        (preserves upper 56 bits of rcx)
    //   mov r9w, word [rbx + 2]     ; 66 44 8B 4B 02 (preserves upper 48 bits of r9)
    //   mov r12d, dword [rbx + 4]   ; 44 8B 63 04  (zero-extends into r12)
    //   mov [rbx + 0x10], cl        ; 88 4B 10
    //   mov [rbx + 0x12], r9w       ; 66 44 89 4B 12
    //   mov [rbx + 0x14], r12d      ; 44 89 63 14
    //   mov rdx, [rdi]              ; 48 8B 17     (tested with wraparound address below)
    //   hlt                         ; F4
    let code = [
        0x8A, 0x0B, 0x66, 0x44, 0x8B, 0x4B, 0x02, 0x44, 0x8B, 0x63, 0x04, 0x88, 0x4B, 0x10, 0x66,
        0x44, 0x89, 0x4B, 0x12, 0x44, 0x89, 0x63, 0x14, 0x48, 0x8B, 0x17, 0xF4,
    ];
    memory.write_slice(&code, GuestAddress(ENTRY)).unwrap();
    cpu.regs.rip = ENTRY;
    cpu.regs.rbx = DATA_PAGE;
    cpu.regs.rdi = DATA_PAGE;
    cpu.regs.rcx = 0xAA00_0000_0000_00FF;
    cpu.regs.r9 = 0xBB00_0000_0000_FFFF;
    cpu.regs.r12 = 0xCC00_0000_DEAD_BEEF;
    cpu.regs.rflags = 0x2;

    let region = cpu.jit_compile_region().unwrap().expect("live reg region");
    // Run #1: cold miss -> exercises out-of-line slow paths and warms fast-TLB.
    cpu.jit_run_region_native(&region);
    assert_eq!(cpu.regs.rcx, 0xAA00_0000_0000_0010);
    assert_eq!(cpu.regs.r9, 0xBB00_0000_0000_7654);
    assert_eq!(cpu.regs.r12, 0x0000_0000_FEDC_BA98);
    assert_eq!(cpu.regs.rdx, 0xFEDC_BA98_7654_3210);
    assert_eq!(
        memory
            .read_obj::<u8>(GuestAddress(DATA_PAGE + 0x10))
            .unwrap(),
        0x10
    );
    assert_eq!(
        u16::from_le(
            memory
                .read_obj::<u16>(GuestAddress(DATA_PAGE + 0x12))
                .unwrap()
        ),
        0x7654
    );
    assert_eq!(
        u32::from_le(
            memory
                .read_obj::<u32>(GuestAddress(DATA_PAGE + 0x14))
                .unwrap()
        ),
        0xFEDC_BA98
    );

    // Run #2: warm fast-TLB hit on live regs, THEN u64::MAX wraparound on `mov rdx, [rdi]`:
    cpu.regs.rip = ENTRY;
    cpu.regs.rcx = 0x1100_0000_0000_00AA;
    cpu.regs.r9 = 0x2200_0000_0000_AAAA;
    cpu.regs.r12 = 0x3300_0000_AAAA_AAAA;
    cpu.regs.rdx = 0x5555_5555_5555_5555;
    cpu.regs.rdi = u64::MAX - 3; // 8-byte read wraps past u64::MAX!
    cpu.jit_run_region_native(&region);
    // Prior live-reg fast-TLB ops completed, and wraparound load deopted cleanly at `mov rdx, [rdi]`.
    assert_eq!(cpu.regs.rcx, 0x1100_0000_0000_0010);
    assert_eq!(cpu.regs.r9, 0x2200_0000_0000_7654);
    assert_eq!(cpu.regs.r12, 0x0000_0000_FEDC_BA98);
    assert_eq!(cpu.regs.rdx, 0x5555_5555_5555_5555);
    assert_eq!(cpu.regs.rip, ENTRY + (code.len() - 4) as u64);
}
