//! Translation and permission checks of the native memory callbacks.

use super::*;
use crate::aarch64::jit::vector_memory::rax_a64_vec_load;
use rax_model_arm::aarch64::control::sctlr;
use rax_smir::abi::aarch64::Aarch64GuestRegs;

// Regression for issue #45: the JIT vector load/store helpers must translate and
// permission-check every byte (like the interpreter), so a vector access that
// straddles a guest page boundary faults on the second page instead of reading/
// writing adjacent physical memory. Here page 0x1000 is mapped but 0x2000 is not.
#[test]
fn issue_45_vector_helper_translates_each_page() {
    let mut cpu = create_test_cpu();
    // 4KB-page MMU, single L3 level (T0SZ=43): L3 index = va[20:12]. Map page
    // 0x1000 -> PA frame 1, AP=01 (RW); leave page 0x2000 invalid (unmapped).
    let l3 = 0x8000u64;
    cpu.mem_write_u64(l3 + 8, 0x1443).unwrap(); // L3[1]: page, AF, AP=01, PA frame 1
    cpu.mem_write_u64(0x1000, 0x1122_3344_5566_7788).unwrap();
    cpu.sysregs.el1.ttbr0 = l3;
    cpu.sysregs.el1.tcr = 43; // T0SZ=43, TG0=0 (4KB)
    cpu.sysregs.el1.sctlr |= sctlr::M;
    cpu.update_mmu_config();

    let mut regs = Aarch64GuestRegs::default();
    regs.ctx = &mut cpu as *mut AArch64Cpu as usize as u64;

    // A vector load fully inside the mapped page succeeds.
    let ok = unsafe { rax_a64_vec_load(&mut regs, 0x1000, 0, 8) };
    assert_eq!(ok, 1, "in-page vector load succeeds");
    assert_eq!(regs.v[0], 0x1122_3344_5566_7788);

    // A vector load straddling into the UNMAPPED page 0x2000 must fault.
    let ok = unsafe { rax_a64_vec_load(&mut regs, 0x1FF9, 1, 8) };
    assert_eq!(
        ok, 0,
        "page-straddling vector load must fault on the unmapped page"
    );
}
