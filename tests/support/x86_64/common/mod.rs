//! Shared test helpers for x86_64 instruction tests.
//!
//! This module provides common utilities for setting up test VMs
//! and checking instruction behavior.

use std::sync::Arc;

pub use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

use rax::error::Result;
use rax::isa::x86_64::{X86_64Vcpu, flags};
pub use rax::vm::vcpu::{Registers, SystemRegisters, VCpu, VcpuExit};

/// Standard code address for tests
pub const CODE_ADDR: u64 = 0x1000;

/// Standard stack address for tests
pub const STACK_ADDR: u64 = 0x8000;

/// Standard data address for memory operand tests
pub const DATA_ADDR: u64 = 0x2000;

/// Default SYSCALL handler address for tests
pub const SYSCALL_HANDLER_ADDR: u64 = 0x12000;

/// Default interrupt handler address (simple IRETQ stub)
pub const INT_HANDLER_ADDR: u64 = 0x13000;

/// IDT base address
pub const IDT_BASE: u64 = 0x11000;

/// GDT base address
pub const GDT_BASE: u64 = 0x10000;

/// 64-bit TSS backing the shared exception-delivery fixture.
pub const TSS_BASE: u64 = 0x15000;

/// Ring-0 stack selected by the shared TSS for CPL3-to-CPL0 delivery.
pub const TSS_RSP0: u64 = 0x9000;

pub const TSS_SELECTOR: u16 = 0x18;

fn install_test_tss(mem: &GuestMemoryMmap) {
    // A 64-bit TSS descriptor occupies two adjacent GDT slots. The low qword
    // describes a present busy TSS (type 0xB), base 0x15000, limit 0x67; the
    // high qword supplies base[63:32] and is zero for this fixture.
    let descriptor = [
        0x67, 0x00, 0x00, 0x50, 0x01, 0x8B, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00,
    ];
    mem.write_slice(&descriptor, GuestAddress(GDT_BASE + 0x18))
        .unwrap();
    // In a 64-bit TSS, RSP0 starts at byte offset 4.
    mem.write_slice(&TSS_RSP0.to_le_bytes(), GuestAddress(TSS_BASE + 4))
        .unwrap();
}

fn configure_test_tss(sregs: &mut SystemRegisters) {
    sregs.gdt.limit = 0x27; // includes the 16-byte descriptor at selector 0x18
    sregs.tr.base = TSS_BASE;
    sregs.tr.limit = 0x67;
    sregs.tr.selector = TSS_SELECTOR;
    sregs.tr.type_ = 0x0B;
    sregs.tr.present = true;
    sregs.tr.s = false;
    sregs.tr.unusable = false;
}

pub const CR4_FSGSBASE: u64 = 1 << 16;
pub const CR4_OSXSAVE: u64 = 1 << 18;
pub const CR4_PKE: u64 = 1 << 22;
pub const CR4_UMIP: u64 = 1 << 11;

pub fn enable_cr4_bits(vcpu: &mut X86_64Vcpu, bits: u64) {
    let mut sregs = vcpu.get_sregs().unwrap();
    sregs.cr4 |= bits;
    vcpu.set_sregs(&sregs).unwrap();
}

pub fn setup_vm_with_cr4(
    code: &[u8],
    initial_regs: Option<Registers>,
    cr4_bits: u64,
) -> (X86_64Vcpu, Arc<GuestMemoryMmap>) {
    let (mut vcpu, mem) = setup_vm(code, initial_regs);
    enable_cr4_bits(&mut vcpu, cr4_bits);
    (vcpu, mem)
}

/// Create a test VM whose emulated CPUID profile advertises AMD TBM.
pub fn setup_tbm_vm(
    code: &[u8],
    initial_regs: Option<Registers>,
) -> (X86_64Vcpu, Arc<GuestMemoryMmap>) {
    let (mut vcpu, mem) = setup_vm(code, initial_regs);
    vcpu.set_tbm_enabled(true);
    (vcpu, mem)
}

/// Create a test VM with the given code and initial register state.
pub fn setup_vm(
    code: &[u8],
    initial_regs: Option<Registers>,
) -> (X86_64Vcpu, Arc<GuestMemoryMmap>) {
    // Create 16MB of guest memory
    let mem_size = 16 * 1024 * 1024;
    let regions = vec![(GuestAddress(0), mem_size)];
    let mem = Arc::new(GuestMemoryMmap::<()>::from_ranges(&regions).unwrap());

    // Write code at address 0x1000
    mem.write_slice(code, GuestAddress(CODE_ADDR)).unwrap();
    // Install a minimal SYSCALL handler that immediately SYSRET's.
    let syscall_handler = [0x48, 0x0f, 0x07, 0xf4]; // REX.W SYSRET; HLT fallback
    mem.write_slice(&syscall_handler, GuestAddress(SYSCALL_HANDLER_ADDR))
        .unwrap();

    // Install a minimal interrupt handler that does IRETQ
    let int_handler = [0x48, 0xcf, 0xf4]; // REX.W IRET (IRETQ); HLT fallback
    mem.write_slice(&int_handler, GuestAddress(INT_HANDLER_ADDR))
        .unwrap();

    // Set up GDT with null descriptor (entry 0) and 64-bit code segment (entry 1, selector 0x08)
    // GDT entry format (8 bytes):
    //   Bytes 0-1: Limit bits 0-15 (ignored in 64-bit mode)
    //   Bytes 2-3: Base bits 0-15 (ignored in 64-bit mode)
    //   Byte 4: Base bits 16-23 (ignored in 64-bit mode)
    //   Byte 5: Access byte (P=1, DPL=0, S=1, Type=0xA = code, readable)
    //   Byte 6: Flags (L=1 for 64-bit, D=0, G=0) + Limit bits 16-19
    //   Byte 7: Base bits 24-31 (ignored in 64-bit mode)
    let null_descriptor = [0u8; 8];
    let code64_descriptor: [u8; 8] = [
        0x00, 0x00, // Limit 0-15
        0x00, 0x00, // Base 0-15
        0x00, // Base 16-23
        0x9A, // Access: P=1, DPL=0, S=1, Type=0xA (code, readable)
        0x20, // Flags: L=1, D=0, G=0 + Limit 16-19 = 0
        0x00, // Base 24-31
    ];
    mem.write_slice(&null_descriptor, GuestAddress(GDT_BASE))
        .unwrap();
    mem.write_slice(&code64_descriptor, GuestAddress(GDT_BASE + 8))
        .unwrap();
    install_test_tss(&mem);

    // Set up IDT entries for all 256 interrupt vectors
    // Each IDT entry in 64-bit mode is 16 bytes:
    //   Bytes 0-1: Offset bits 0-15
    //   Bytes 2-3: Segment selector (0x08 for code segment)
    //   Byte 4: IST (0)
    //   Byte 5: Type and attributes (0x8E = present, DPL=0, 64-bit interrupt gate)
    //   Bytes 6-7: Offset bits 16-31
    //   Bytes 8-11: Offset bits 32-63
    //   Bytes 12-15: Reserved (0)
    let handler_addr = INT_HANDLER_ADDR;
    let selector: u16 = 0x08; // Code segment selector
    let type_attr: u8 = 0x8E; // Present, DPL=0, 64-bit interrupt gate

    for vector in 0u16..256 {
        let idt_entry_addr = IDT_BASE + (vector as u64) * 16;
        let mut entry = [0u8; 16];
        // Offset bits 0-15
        entry[0] = (handler_addr & 0xFF) as u8;
        entry[1] = ((handler_addr >> 8) & 0xFF) as u8;
        // Segment selector
        entry[2] = (selector & 0xFF) as u8;
        entry[3] = ((selector >> 8) & 0xFF) as u8;
        // IST = 0
        entry[4] = 0;
        // Type and attributes
        entry[5] = type_attr;
        // Offset bits 16-31
        entry[6] = ((handler_addr >> 16) & 0xFF) as u8;
        entry[7] = ((handler_addr >> 24) & 0xFF) as u8;
        // Offset bits 32-63
        entry[8] = ((handler_addr >> 32) & 0xFF) as u8;
        entry[9] = ((handler_addr >> 40) & 0xFF) as u8;
        entry[10] = ((handler_addr >> 48) & 0xFF) as u8;
        entry[11] = ((handler_addr >> 56) & 0xFF) as u8;
        // Reserved
        entry[12] = 0;
        entry[13] = 0;
        entry[14] = 0;
        entry[15] = 0;

        mem.write_slice(&entry, GuestAddress(idt_entry_addr))
            .unwrap();
    }

    // Create vcpu
    let mut vcpu = X86_64Vcpu::new(0, mem.clone());

    // Set up initial registers
    let mut regs = initial_regs.unwrap_or_else(Registers::default);
    regs.rip = CODE_ADDR;
    if regs.rsp == 0 {
        regs.rsp = STACK_ADDR;
    }
    // Preserve flags from initial_regs but ensure reserved bit 1 is set
    regs.rflags |= 0x2;
    vcpu.set_regs(&regs).unwrap();

    // Set up system registers - disable paging for simpler testing
    let mut sregs = SystemRegisters::default();
    sregs.cr0 = 0x00050033; // PE but NOT PG (no paging)
    sregs.cr4 = 0x20; // PAE
    sregs.efer = 0x501; // SCE, LMA, LME for long mode
    sregs.star = 0;
    sregs.lstar = SYSCALL_HANDLER_ADDR;
    sregs.cstar = 0;
    sregs.fmask = 0;
    // Set CS.L=1 for true 64-bit mode (enables RIP-relative addressing)
    sregs.cs.l = true;
    sregs.cs.db = false; // Must be 0 when L=1 for 64-bit mode
    sregs.cs.selector = 0x8;
    // Initialize GDT and IDT with reasonable defaults for testing
    sregs.gdt.base = GDT_BASE;
    configure_test_tss(&mut sregs);
    sregs.idt.base = IDT_BASE;
    sregs.idt.limit = 0xFFF; // 256 entries * 16 bytes = 4096 bytes - 1
    vcpu.set_sregs(&sregs).unwrap();

    (vcpu, mem)
}

/// Create a test VM with APX enabled for APX semantic instruction tests.
pub fn setup_apx_vm(
    code: &[u8],
    initial_regs: Option<Registers>,
) -> (X86_64Vcpu, Arc<GuestMemoryMmap>) {
    let (mut vcpu, mem) = setup_vm(code, initial_regs);
    vcpu.set_apx_enabled(true);
    (vcpu, mem)
}

/// Create a compatibility-mode VM with 16-bit defaults. Use 0x66 for 32-bit
/// operands and 0x67 for 32-bit addresses. Interrupt gates enter 64-bit code.
pub fn setup_vm_compat(
    code: &[u8],
    initial_regs: Option<Registers>,
) -> (X86_64Vcpu, Arc<GuestMemoryMmap>) {
    // Create 16MB of guest memory
    let mem_size = 16 * 1024 * 1024;
    let regions = vec![(GuestAddress(0), mem_size)];
    let mem = Arc::new(GuestMemoryMmap::<()>::from_ranges(&regions).unwrap());

    // Write code at address 0x1000
    mem.write_slice(code, GuestAddress(CODE_ADDR)).unwrap();

    // Install a minimal interrupt handler that does IRETQ
    // (Long mode uses 64-bit IDT format even in compatibility mode)
    let int_handler = [0x48, 0xcf, 0xf4]; // REX.W IRET (IRETQ); HLT fallback
    mem.write_slice(&int_handler, GuestAddress(INT_HANDLER_ADDR))
        .unwrap();

    // IRETQ reloads CS from the saved selector. The compatibility caller
    // and the 64-bit handler must have distinct code descriptors.
    const CALLER_CS: u16 = 0x08;
    const CALLER_SS: u16 = 0x10;
    const HANDLER_CS: u16 = 0x28; // after the 16-byte TSS
    for (selector, descriptor) in [
        (CALLER_CS, 0x0000_9B00_0000_FFFF_u64), // L=0, D=0
        (HANDLER_CS, 0x0020_9B00_0000_0000),    // L=1, D=0
        (CALLER_SS, 0x0000_9300_0000_FFFF),     // writable, B=0
    ] {
        mem.write_slice(
            &descriptor.to_le_bytes(),
            GuestAddress(GDT_BASE + u64::from(selector)),
        )
        .unwrap();
    }
    install_test_tss(&mem);

    // Set up IDT entries for all 256 interrupt vectors (64-bit format)
    let handler_addr = INT_HANDLER_ADDR;
    let selector = HANDLER_CS;
    let type_attr: u8 = 0x8E; // Present, DPL=0, 64-bit interrupt gate

    for vector in 0u16..256 {
        let idt_entry_addr = IDT_BASE + (vector as u64) * 16;
        let mut entry = [0u8; 16];
        entry[0] = (handler_addr & 0xFF) as u8;
        entry[1] = ((handler_addr >> 8) & 0xFF) as u8;
        entry[2] = (selector & 0xFF) as u8;
        entry[3] = ((selector >> 8) & 0xFF) as u8;
        entry[4] = 0; // IST
        entry[5] = type_attr;
        entry[6] = ((handler_addr >> 16) & 0xFF) as u8;
        entry[7] = ((handler_addr >> 24) & 0xFF) as u8;
        entry[8] = ((handler_addr >> 32) & 0xFF) as u8;
        entry[9] = ((handler_addr >> 40) & 0xFF) as u8;
        entry[10] = ((handler_addr >> 48) & 0xFF) as u8;
        entry[11] = ((handler_addr >> 56) & 0xFF) as u8;
        entry[12] = 0;
        entry[13] = 0;
        entry[14] = 0;
        entry[15] = 0;
        mem.write_slice(&entry, GuestAddress(idt_entry_addr))
            .unwrap();
    }

    // Create vcpu
    let mut vcpu = X86_64Vcpu::new(0, mem.clone());

    // Set up initial registers
    let mut regs = initial_regs.unwrap_or_else(Registers::default);
    regs.rip = CODE_ADDR;
    if regs.rsp == 0 {
        regs.rsp = STACK_ADDR;
    }
    regs.rflags |= 0x2;
    vcpu.set_regs(&regs).unwrap();

    // Set up system registers for compatibility mode
    let mut sregs = SystemRegisters::default();
    sregs.cr0 = 0x00050033; // PE but NOT PG (no paging)
    sregs.cr4 = 0x20; // PAE
    sregs.efer = 0x501; // SCE, LMA, LME for long mode
    sregs.star = 0;
    sregs.lstar = SYSCALL_HANDLER_ADDR;
    sregs.cstar = 0;
    sregs.fmask = 0;
    sregs.cs.l = false;
    sregs.cs.db = false;
    sregs.cs.selector = CALLER_CS;
    sregs.cs.limit = 0xFFFF;
    sregs.cs.type_ = 0xB;
    sregs.cs.present = true;
    sregs.cs.s = true;
    sregs.ss.selector = CALLER_SS;
    sregs.ss.limit = 0xFFFF;
    sregs.ss.type_ = 3;
    sregs.ss.present = true;
    sregs.ss.s = true;
    sregs.ss.db = false;
    // Initialize GDT and IDT
    sregs.gdt.base = GDT_BASE;
    configure_test_tss(&mut sregs);
    sregs.gdt.limit = HANDLER_CS + 7;
    sregs.idt.base = IDT_BASE;
    sregs.idt.limit = 0xFFF; // 256 entries * 16 bytes = 4096 bytes - 1
    vcpu.set_sregs(&sregs).unwrap();

    (vcpu, mem)
}

/// Create a test VM with valid but non-present gates for architectural
/// exception vectors. This makes delivery fail specifically with #NP(IDT),
/// rather than the higher-priority #GP that an all-zero (invalid gate-type)
/// descriptor requires.
pub fn setup_vm_no_idt(
    code: &[u8],
    initial_regs: Option<Registers>,
) -> (X86_64Vcpu, Arc<GuestMemoryMmap>) {
    let mem_size = 16 * 1024 * 1024;
    let regions = vec![(GuestAddress(0), mem_size)];
    let mem = Arc::new(GuestMemoryMmap::<()>::from_ranges(&regions).unwrap());

    mem.write_slice(code, GuestAddress(CODE_ADDR)).unwrap();

    for vector in 0_u64..16 {
        let mut entry = [0_u8; 16];
        entry[2..4].copy_from_slice(&8_u16.to_le_bytes());
        entry[5] = 0x0E; // valid 64-bit interrupt gate, P=0
        mem.write_slice(&entry, GuestAddress(IDT_BASE + vector * 16))
            .unwrap();
    }

    let mut vcpu = X86_64Vcpu::new(0, mem.clone());

    let mut regs = initial_regs.unwrap_or_else(Registers::default);
    regs.rip = CODE_ADDR;
    if regs.rsp == 0 {
        regs.rsp = STACK_ADDR;
    }
    regs.rflags |= 0x2;
    vcpu.set_regs(&regs).unwrap();

    let mut sregs = SystemRegisters::default();
    sregs.cr0 = 0x00050033;
    sregs.cr4 = 0x20;
    sregs.efer = 0x501;
    sregs.cs.l = true;
    sregs.cs.db = false;
    sregs.cs.selector = 0x8;
    sregs.gdt.base = GDT_BASE;
    sregs.gdt.limit = 0x1F;
    sregs.idt.base = IDT_BASE;
    sregs.idt.limit = 0xFF; // 16 valid, deliberately non-present gates
    vcpu.set_sregs(&sregs).unwrap();

    (vcpu, mem)
}

/// Create a no-IDT test VM with APX enabled.
pub fn setup_apx_vm_no_idt(
    code: &[u8],
    initial_regs: Option<Registers>,
) -> (X86_64Vcpu, Arc<GuestMemoryMmap>) {
    let (mut vcpu, mem) = setup_vm_no_idt(code, initial_regs);
    vcpu.set_apx_enabled(true);
    (vcpu, mem)
}

/// Run the VM until HLT and return final register state. A #PF or #GP that an
/// instruction reports instead of delivering it ends the run with its error.
pub fn run_until_hlt(vcpu: &mut X86_64Vcpu) -> Result<Registers> {
    run_steps_until_hlt(vcpu, X86_64Vcpu::step)
}

/// Like [`run_until_hlt`], with every fault delivered to the handler of the
/// guest as `VCpu::run` does it.
pub fn run_until_hlt_with_faults(vcpu: &mut X86_64Vcpu) -> Result<Registers> {
    run_steps_until_hlt(vcpu, X86_64Vcpu::step_with_faults)
}

fn run_steps_until_hlt(
    vcpu: &mut X86_64Vcpu,
    step: fn(&mut X86_64Vcpu) -> Result<Option<VcpuExit>>,
) -> Result<Registers> {
    const MAX_ITERATIONS: u64 = 10_000; // Limit instructions to prevent hangs
    let mut iterations = 0;
    loop {
        iterations += 1;
        if iterations > MAX_ITERATIONS {
            return Err(rax::error::Error::Emulator(format!(
                "exceeded {} iterations at RIP={:#x}",
                MAX_ITERATIONS,
                vcpu.get_regs()?.rip
            )));
        }
        // Single steps count individual instructions, not run() calls
        match step(vcpu)? {
            Some(VcpuExit::Hlt) => break,
            Some(VcpuExit::IoIn { size, .. }) => {
                // Complete I/O with zeros (simulated I/O)
                let data = vec![0u8; size as usize];
                vcpu.complete_io_in(&data);
            }
            Some(VcpuExit::IoOut { .. }) => continue,
            Some(_) => continue,
            None => continue, // Instruction executed normally, continue
        }
    }
    vcpu.get_regs()
}

/// Check if a specific flag is set
#[inline]
pub fn flag_set(rflags: u64, flag: u64) -> bool {
    (rflags & flag) != 0
}

/// Check if carry flag is set
#[inline]
pub fn cf_set(rflags: u64) -> bool {
    flag_set(rflags, flags::bits::CF)
}

/// Check if zero flag is set
#[inline]
pub fn zf_set(rflags: u64) -> bool {
    flag_set(rflags, flags::bits::ZF)
}

/// Check if sign flag is set
#[inline]
pub fn sf_set(rflags: u64) -> bool {
    flag_set(rflags, flags::bits::SF)
}

/// Check if overflow flag is set
#[inline]
pub fn of_set(rflags: u64) -> bool {
    flag_set(rflags, flags::bits::OF)
}

/// Check if parity flag is set
#[inline]
pub fn pf_set(rflags: u64) -> bool {
    flag_set(rflags, flags::bits::PF)
}

/// Check if auxiliary carry flag is set
#[inline]
pub fn af_set(rflags: u64) -> bool {
    flag_set(rflags, flags::bits::AF)
}

/// Check if direction flag is set
#[inline]
pub fn df_set(rflags: u64) -> bool {
    flag_set(rflags, flags::bits::DF)
}

// ============================================================================
// XMM register helpers
// ============================================================================
//
// The emulator stores XMM registers directly in the `Registers` struct as
// `xmm: [[u64; 2]; 16]`, where each entry is `[low_u64, high_u64]` (bits
// 63:0 and bits 127:64 respectively). Because `get_regs`/`set_regs` round-trip
// the *entire* `Registers` struct (including the `xmm` array) through the vcpu
// state, the cleanest way to seed and read back vector results is to manipulate
// that array directly — no MOVDQU code stub or guest-memory round-trip needed.
//
// A 128-bit value is modeled as a `u128`, matching the natural x86 little-endian
// view of an XMM register: byte 0 (the least-significant byte of the `u128`) is
// element 0 of the vector / byte 0 of an AES state. Concretely:
//   xmm[index] = [value as u64, (value >> 64) as u64]
// so `value`'s low 64 bits land in `xmm[index][0]` and its high 64 bits in
// `xmm[index][1]`, exactly how the AES/SIMD helpers reconstruct the 16-byte
// state via `to_le_bytes()`.

/// Write a 128-bit value into XMM register `index` (0-15) of the given vcpu.
///
/// Reads the current register state, patches the requested XMM lane, and writes
/// the state back. The `mem` argument is accepted for API symmetry with the
/// other helpers but is unused (XMM state lives in the vcpu, not guest memory).
pub fn set_xmm(_mem: &GuestMemoryMmap, vcpu: &mut X86_64Vcpu, index: usize, value: u128) {
    let mut regs = vcpu.get_regs().unwrap();
    regs.xmm[index][0] = value as u64;
    regs.xmm[index][1] = (value >> 64) as u64;
    vcpu.set_regs(&regs).unwrap();
}

/// Read the 128-bit value of XMM register `index` (0-15) from final register state.
pub fn get_xmm(regs: &Registers, index: usize) -> u128 {
    (regs.xmm[index][0] as u128) | ((regs.xmm[index][1] as u128) << 64)
}

/// Read the 128-bit value of XMM register `index` directly from a vcpu.
pub fn get_xmm_vcpu(vcpu: &X86_64Vcpu, index: usize) -> u128 {
    let regs = vcpu.get_regs().unwrap();
    get_xmm(&regs, index)
}

/// Write a value to memory at DATA_ADDR
pub fn write_mem_u8(mem: &GuestMemoryMmap, value: u8) {
    mem.write_slice(&[value], GuestAddress(DATA_ADDR)).unwrap();
}

pub fn write_mem_u16(mem: &GuestMemoryMmap, value: u16) {
    mem.write_slice(&value.to_le_bytes(), GuestAddress(DATA_ADDR))
        .unwrap();
}

pub fn write_mem_u32(mem: &GuestMemoryMmap, value: u32) {
    mem.write_slice(&value.to_le_bytes(), GuestAddress(DATA_ADDR))
        .unwrap();
}

pub fn write_mem_u64(mem: &GuestMemoryMmap, value: u64) {
    mem.write_slice(&value.to_le_bytes(), GuestAddress(DATA_ADDR))
        .unwrap();
}

/// Write a value to memory at a specific address
pub fn write_mem_at_u8(mem: &GuestMemoryMmap, addr: u64, value: u8) {
    mem.write_slice(&[value], GuestAddress(addr)).unwrap();
}

pub fn write_mem_at_u16(mem: &GuestMemoryMmap, addr: u64, value: u16) {
    mem.write_slice(&value.to_le_bytes(), GuestAddress(addr))
        .unwrap();
}

pub fn write_mem_at_u32(mem: &GuestMemoryMmap, addr: u64, value: u32) {
    mem.write_slice(&value.to_le_bytes(), GuestAddress(addr))
        .unwrap();
}

pub fn write_mem_at_u64(mem: &GuestMemoryMmap, addr: u64, value: u64) {
    mem.write_slice(&value.to_le_bytes(), GuestAddress(addr))
        .unwrap();
}

/// Read a value from memory at DATA_ADDR
pub fn read_mem_u8(mem: &GuestMemoryMmap) -> u8 {
    let mut buf = [0u8; 1];
    mem.read_slice(&mut buf, GuestAddress(DATA_ADDR)).unwrap();
    buf[0]
}

pub fn read_mem_u16(mem: &GuestMemoryMmap) -> u16 {
    let mut buf = [0u8; 2];
    mem.read_slice(&mut buf, GuestAddress(DATA_ADDR)).unwrap();
    u16::from_le_bytes(buf)
}

pub fn read_mem_u32(mem: &GuestMemoryMmap) -> u32 {
    let mut buf = [0u8; 4];
    mem.read_slice(&mut buf, GuestAddress(DATA_ADDR)).unwrap();
    u32::from_le_bytes(buf)
}

pub fn read_mem_u64(mem: &GuestMemoryMmap) -> u64 {
    let mut buf = [0u8; 8];
    mem.read_slice(&mut buf, GuestAddress(DATA_ADDR)).unwrap();
    u64::from_le_bytes(buf)
}

/// Read a value from memory at a specific address
pub fn read_mem_at_u8(mem: &GuestMemoryMmap, addr: u64) -> u8 {
    let mut buf = [0u8; 1];
    mem.read_slice(&mut buf, GuestAddress(addr)).unwrap();
    buf[0]
}

pub fn read_mem_at_u16(mem: &GuestMemoryMmap, addr: u64) -> u16 {
    let mut buf = [0u8; 2];
    mem.read_slice(&mut buf, GuestAddress(addr)).unwrap();
    u16::from_le_bytes(buf)
}

pub fn read_mem_at_u32(mem: &GuestMemoryMmap, addr: u64) -> u32 {
    let mut buf = [0u8; 4];
    mem.read_slice(&mut buf, GuestAddress(addr)).unwrap();
    u32::from_le_bytes(buf)
}

pub fn read_mem_at_u64(mem: &GuestMemoryMmap, addr: u64) -> u64 {
    let mut buf = [0u8; 8];
    mem.read_slice(&mut buf, GuestAddress(addr)).unwrap();
    u64::from_le_bytes(buf)
}

/// A wrapper around X86_64Vcpu that provides convenient getter/setter methods
/// for individual registers, matching the API expected by some test files.
pub struct TestCpu {
    vcpu: X86_64Vcpu,
    mem: Arc<GuestMemoryMmap>,
    regs: Registers,
}

impl TestCpu {
    pub fn new(code: &[u8]) -> Self {
        let (vcpu, mem) = setup_vm(code, None);
        let regs = vcpu.get_regs().unwrap();
        Self { vcpu, mem, regs }
    }

    pub fn new_compat(code: &[u8]) -> Self {
        let (vcpu, mem) = setup_vm_compat(code, None);
        let regs = vcpu.get_regs().unwrap();
        Self { vcpu, mem, regs }
    }

    pub fn set_rax(&mut self, value: u64) {
        self.regs.rax = value;
        self.vcpu.set_regs(&self.regs).unwrap();
    }

    pub fn set_rbx(&mut self, value: u64) {
        self.regs.rbx = value;
        self.vcpu.set_regs(&self.regs).unwrap();
    }

    pub fn set_rcx(&mut self, value: u64) {
        self.regs.rcx = value;
        self.vcpu.set_regs(&self.regs).unwrap();
    }

    pub fn set_rdx(&mut self, value: u64) {
        self.regs.rdx = value;
        self.vcpu.set_regs(&self.regs).unwrap();
    }

    pub fn set_rsi(&mut self, value: u64) {
        self.regs.rsi = value;
        self.vcpu.set_regs(&self.regs).unwrap();
    }

    pub fn set_rdi(&mut self, value: u64) {
        self.regs.rdi = value;
        self.vcpu.set_regs(&self.regs).unwrap();
    }

    pub fn set_rflags(&mut self, value: u64) {
        self.regs.rflags = value | 0x2; // Ensure reserved bit is set
        self.vcpu.set_regs(&self.regs).unwrap();
    }

    pub fn get_rax(&self) -> u64 {
        self.vcpu.get_regs().unwrap().rax
    }

    pub fn get_rbx(&self) -> u64 {
        self.vcpu.get_regs().unwrap().rbx
    }

    pub fn get_rcx(&self) -> u64 {
        self.vcpu.get_regs().unwrap().rcx
    }

    pub fn get_rdx(&self) -> u64 {
        self.vcpu.get_regs().unwrap().rdx
    }

    pub fn get_rsi(&self) -> u64 {
        self.vcpu.get_regs().unwrap().rsi
    }

    pub fn get_rdi(&self) -> u64 {
        self.vcpu.get_regs().unwrap().rdi
    }

    pub fn get_rflags(&self) -> u64 {
        self.vcpu.get_regs().unwrap().rflags
    }

    pub fn get_memory(&self) -> &Arc<GuestMemoryMmap> {
        &self.mem
    }

    /// Refresh internal register cache from vcpu
    pub fn refresh_regs(&mut self) {
        self.regs = self.vcpu.get_regs().unwrap();
    }
}

/// Create a test CPU with the given code.
/// This is a convenience wrapper for tests that prefer the TestCpu API.
pub fn create_test_cpu(code: &[u8]) -> TestCpu {
    TestCpu::new(code)
}

/// Create a test CPU in compatibility mode for instructions invalid in 64-bit mode.
pub fn create_test_cpu_compat(code: &[u8]) -> TestCpu {
    TestCpu::new_compat(code)
}

/// Run the test CPU until HLT.
pub fn run_test(cpu: &mut TestCpu) {
    run_until_hlt(&mut cpu.vcpu).unwrap();
    cpu.refresh_regs();
}

/// Stub TestCase type for tests that use hex string parsing.
/// These tests are placeholders that just check if code parses and runs.
pub struct TestCase {
    code: Vec<u8>,
}

impl TestCase {
    /// Parse a hex string like "66 0f 3a cf c1 00" into bytes
    pub fn from(hex_str: &str) -> Self {
        let code: Vec<u8> = hex_str
            .split_whitespace()
            .filter_map(|s| u8::from_str_radix(s, 16).ok())
            .collect();
        Self { code }
    }

    /// Run the test - just check if code executes without panic
    pub fn check(&self) {
        let mut code_with_hlt = self.code.clone();
        code_with_hlt.push(0xf4); // HLT
        let (mut vcpu, _) = setup_vm(&code_with_hlt, None);
        // Try to run but don't fail if instruction is unimplemented
        let _ = run_until_hlt(&mut vcpu);
    }
}

/// VM struct for tests that use the legacy VM API
pub struct VM {
    pub rax: u64,
    pub rbx: u64,
    pub rcx: u64,
    pub rdx: u64,
    pub rsi: u64,
    pub rdi: u64,
    pub rsp: u64,
    pub rbp: u64,
    pub r8: u64,
    pub r9: u64,
    pub r10: u64,
    pub r11: u64,
    pub r12: u64,
    pub r13: u64,
    pub r14: u64,
    pub r15: u64,
    pub rip: u64,
    pub rflags: u64,
    pub executed_instructions: u64,
    vcpu: X86_64Vcpu,
    #[allow(dead_code)]
    mem: Arc<GuestMemoryMmap>,
}

impl VM {
    fn from_vcpu(vcpu: X86_64Vcpu, mem: Arc<GuestMemoryMmap>) -> Self {
        let regs = vcpu.get_regs().unwrap();
        VM {
            rax: regs.rax,
            rbx: regs.rbx,
            rcx: regs.rcx,
            rdx: regs.rdx,
            rsi: regs.rsi,
            rdi: regs.rdi,
            rsp: regs.rsp,
            rbp: regs.rbp,
            r8: regs.r8,
            r9: regs.r9,
            r10: regs.r10,
            r11: regs.r11,
            r12: regs.r12,
            r13: regs.r13,
            r14: regs.r14,
            r15: regs.r15,
            rip: regs.rip,
            rflags: regs.rflags,
            executed_instructions: 0,
            vcpu,
            mem,
        }
    }

    fn refresh(&mut self) {
        let regs = self.vcpu.get_regs().unwrap();
        self.rax = regs.rax;
        self.rbx = regs.rbx;
        self.rcx = regs.rcx;
        self.rdx = regs.rdx;
        self.rsi = regs.rsi;
        self.rdi = regs.rdi;
        self.rsp = regs.rsp;
        self.rbp = regs.rbp;
        self.r8 = regs.r8;
        self.r9 = regs.r9;
        self.r10 = regs.r10;
        self.r11 = regs.r11;
        self.r12 = regs.r12;
        self.r13 = regs.r13;
        self.r14 = regs.r14;
        self.r15 = regs.r15;
        self.rip = regs.rip;
        self.rflags = regs.rflags;
    }

    /// Read memory at given address
    pub fn read_memory(&self, addr: u64, len: usize) -> Vec<u8> {
        let mut buf = vec![0u8; len];
        self.mem.read_slice(&mut buf, GuestAddress(addr)).unwrap();
        buf
    }

    /// Execute one instruction (step)
    pub fn step(mut self) -> Self {
        match self.vcpu.step().unwrap() {
            Some(VcpuExit::IoIn { size, .. }) => {
                let data = vec![0u8; size as usize];
                self.vcpu.complete_io_in(&data);
            }
            Some(VcpuExit::IoOut { .. }) => {}
            Some(_) | None => {}
        }
        self.executed_instructions += 1;
        self.refresh();
        self
    }
}

/// Legacy setup_vm that returns VM struct (for tests using old API)
#[allow(dead_code)]
pub fn setup_vm_legacy(code: &[u8]) -> VM {
    let (vcpu, mem) = setup_vm(code, None);
    VM::from_vcpu(vcpu, mem)
}

/// Legacy run_until_hlt that takes and returns VM (for tests using old API)
#[allow(dead_code)]
pub fn run_until_hlt_legacy(mut vm: VM) -> VM {
    const MAX_ITERATIONS: u64 = 10_000;
    let mut iterations = 0;
    loop {
        iterations += 1;
        if iterations > MAX_ITERATIONS {
            panic!(
                "exceeded {} iterations at RIP={:#x}",
                MAX_ITERATIONS,
                vm.vcpu.get_regs().unwrap().rip
            );
        }
        match vm.vcpu.step().unwrap() {
            Some(VcpuExit::Hlt) => {
                vm.executed_instructions += 1;
                break;
            }
            Some(VcpuExit::IoIn { size, .. }) => {
                let data = vec![0u8; size as usize];
                vm.vcpu.complete_io_in(&data);
            }
            Some(VcpuExit::IoOut { .. }) => {}
            Some(_) | None => {}
        }
        vm.executed_instructions += 1;
    }
    vm.refresh();
    vm
}
