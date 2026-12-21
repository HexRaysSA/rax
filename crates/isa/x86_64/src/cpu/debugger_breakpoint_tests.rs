use super::*;
use std::sync::Arc;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

fn test_vcpu_with_mem(code: &[u8]) -> (X86_64Vcpu, Arc<GuestMemoryMmap>) {
    let mem = Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x10000)]).unwrap());
    mem.write_slice(code, GuestAddress(0)).unwrap();
    (X86_64Vcpu::new(0, mem.clone()), mem)
}

#[test]
fn debug_breakpoint_stops_without_patching_guest_memory() {
    let code = [
        0xb8, 0x34, 0x12, 0x00, 0x00, // MOV EAX, 0x1234
        0xf4, // HLT
    ];
    let (mut vcpu, mem) = test_vcpu_with_mem(&code);

    vcpu.set_debug_breakpoint(0).unwrap();

    let exit = vcpu.run().unwrap();
    assert!(matches!(exit, VcpuExit::GdbBreakpoint { addr: 0 }));
    assert_eq!(vcpu.regs.rip, 0, "breakpoint stop must not advance RIP");
    assert_eq!(vcpu.regs.rax, 0, "breakpoint stop must not execute code");

    let mut first_byte = [0u8; 1];
    mem.read_slice(&mut first_byte, GuestAddress(0)).unwrap();
    assert_eq!(
        first_byte[0], code[0],
        "debugger breakpoints must not patch guest code bytes"
    );

    vcpu.clear_debug_breakpoint(0).unwrap();
    assert!(matches!(vcpu.run().unwrap(), VcpuExit::Hlt));
    assert_eq!(vcpu.regs.rax, 0x1234);
}

#[test]
fn breakpoint_on_real_int3_preserves_guest_int3_after_clear() {
    let (mut vcpu, mem) = test_vcpu_with_mem(&[0xcc, 0xf4]);

    vcpu.set_debug_breakpoint(0).unwrap();
    let exit = vcpu.run().unwrap();
    assert!(matches!(exit, VcpuExit::GdbBreakpoint { addr: 0 }));
    assert_eq!(vcpu.regs.rip, 0);

    let mut first_byte = [0u8; 1];
    mem.read_slice(&mut first_byte, GuestAddress(0)).unwrap();
    assert_eq!(first_byte[0], 0xcc, "the guest's real INT3 must remain");

    vcpu.clear_debug_breakpoint(0).unwrap();
    let err = vcpu.run().unwrap_err().to_string();
    assert!(
        err.contains("IDT entry 3 not present"),
        "after the debugger breakpoint is removed, the real guest INT3 must inject #BP"
    );
}

#[test]
fn single_step_executes_current_rip_even_with_internal_breakpoint() {
    let code = [
        0xb8, 0x34, 0x12, 0x00, 0x00, // MOV EAX, 0x1234
        0xf4, // HLT
    ];
    let (mut vcpu, mem) = test_vcpu_with_mem(&code);

    vcpu.set_debug_breakpoint(0).unwrap();
    vcpu.set_single_step(true);

    assert!(matches!(vcpu.run().unwrap(), VcpuExit::GdbStep));
    assert_eq!(vcpu.regs.rip, 3);
    assert_eq!(vcpu.regs.rax, 0x1234);

    let mut first_byte = [0u8; 1];
    mem.read_slice(&mut first_byte, GuestAddress(0)).unwrap();
    assert_eq!(
        first_byte[0], code[0],
        "single-step must not patch guest code bytes either"
    );
}
