//! Cached native regions must obey current instruction-fetch permissions.

use super::X86_64Vcpu;
use crate::error::Error;
use crate::vm::vcpu::{SystemRegisters, VCpu, VcpuExit};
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
    let region = cpu
        .jit_compile_region()
        .unwrap()
        .expect("PKE unlock region must compile");
    cpu.jit_run_region_verified(&region);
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
    let region = cpu
        .jit_compile_region()
        .unwrap()
        .expect("PKE WD region must compile");
    cpu.jit_run_region_native(&region);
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
    let region = cpu
        .jit_compile_region()
        .unwrap()
        .expect("PKE AD region must compile");
    cpu.jit_run_region_native(&region);
    assert_eq!(cpu.pkru, 0x40);
    assert_eq!(cpu.regs.rsi, 0x9999, "read under AD=1 must not commit");
    assert_eq!(cpu.regs.rip, ENTRY + 12, "deopt precisely at faulting load");
    let err = cpu.step().unwrap_err();
    assert!(
        matches!(err, Error::PageFault { vaddr, error_code } if vaddr == USER_PAGE && (error_code & (1 << 5)) != 0),
        "expected PKE AD #PF with PK=1, got {err:?}"
    );
}
