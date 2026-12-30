//! The system registers of a CPU for a checkpoint.
//!
//! They decide for example how addresses are translated and where an exception
//! goes. A recording has them only from time to time, because nothing tells when
//! they change.

use rax_record::system::SystemRegister;

use crate::vcpu::state::{
    Aarch32SystemRegisters, Aarch64ExecutionState, Aarch64SystemRegisters, CpuState, Segment,
    SystemRegisters,
};

/// The register that selects the page tables of RISC-V.
const SATP: u16 = 0x180;

/// Names of the control and status registers of RISC-V.
const RISCV_NAMES: [(u16, &str); 47] = [
    (0x001, "fflags"),
    (0x002, "frm"),
    (0x003, "fcsr"),
    (0x008, "vstart"),
    (0x009, "vxsat"),
    (0x00a, "vxrm"),
    (0x00f, "vcsr"),
    (0x017, "jvt"),
    (0x100, "sstatus"),
    (0x104, "sie"),
    (0x105, "stvec"),
    (0x106, "scounteren"),
    (0x10a, "senvcfg"),
    (0x140, "sscratch"),
    (0x141, "sepc"),
    (0x142, "scause"),
    (0x143, "stval"),
    (0x144, "sip"),
    (0x14d, "stimecmp"),
    (SATP, "satp"),
    (0x300, "mstatus"),
    (0x301, "misa"),
    (0x302, "medeleg"),
    (0x303, "mideleg"),
    (0x304, "mie"),
    (0x305, "mtvec"),
    (0x306, "mcounteren"),
    (0x30a, "menvcfg"),
    (0x320, "mcountinhibit"),
    (0x340, "mscratch"),
    (0x341, "mepc"),
    (0x342, "mcause"),
    (0x343, "mtval"),
    (0x344, "mip"),
    (0x747, "mseccfg"),
    (0xb00, "mcycle"),
    (0xb02, "minstret"),
    (0xc00, "cycle"),
    (0xc01, "time"),
    (0xc02, "instret"),
    (0xc20, "vl"),
    (0xc21, "vtype"),
    (0xc22, "vlenb"),
    (0xf11, "mvendorid"),
    (0xf12, "marchid"),
    (0xf13, "mimpid"),
    (0xf14, "mhartid"),
];

#[derive(Default)]
struct List(Vec<SystemRegister>);

impl List {
    fn add(&mut self, name: impl Into<String>, bytes: &[u8]) {
        self.0.push(SystemRegister {
            name: name.into(),
            bytes: bytes.to_vec(),
        });
    }

    fn add_all<const N: usize>(
        &mut self,
        registers: impl IntoIterator<Item = (&'static str, [u8; N])>,
    ) {
        for (name, bytes) in registers {
            self.add(name, &bytes);
        }
    }
}

/// The system registers in `state`. There are none for a CPU whose state has all
/// of its registers in the cells of a recording, or does not tell them.
pub(super) fn describe(state: &CpuState) -> Vec<SystemRegister> {
    let mut list = List::default();
    match state {
        CpuState::X86_64(state) => describe_x86(&mut list, &state.sregs),
        CpuState::Aarch64(state) => describe_aarch64(&mut list, &state.sregs),
        CpuState::Aarch32(state) => describe_aarch32(&mut list, &state.sregs),
        CpuState::RiscV(state) => {
            for (number, value) in &state.regs.csrs {
                let mut names = RISCV_NAMES.iter();
                let name = match names.find(|name| name.0 == *number) {
                    Some((_, name)) => (*name).to_owned(),
                    None => format!("csr_{number:x}"),
                };
                list.add(name, &value.to_le_bytes());
            }
            // The state leaves this one out while it is zero.
            if !state.regs.csrs.iter().any(|(number, _)| *number == SATP) {
                list.add("satp", &0_u64.to_le_bytes());
            }
        }
        _ => {}
    }
    list.0
}

fn describe_x86(list: &mut List, registers: &SystemRegisters) {
    list.add_all(
        [
            ("cr0", registers.cr0),
            ("cr2", registers.cr2),
            ("cr3", registers.cr3),
            ("cr4", registers.cr4),
            ("cr8", registers.cr8),
            ("efer", registers.efer),
            ("star", registers.star),
            ("lstar", registers.lstar),
            ("cstar", registers.cstar),
            ("fmask", registers.fmask),
            ("sysenter_cs", registers.sysenter_cs),
            ("sysenter_esp", registers.sysenter_esp),
            ("sysenter_eip", registers.sysenter_eip),
            ("dr0", registers.dr0),
            ("dr1", registers.dr1),
            ("dr2", registers.dr2),
            ("dr3", registers.dr3),
            ("dr6", registers.dr6),
            ("dr7", registers.dr7),
            ("gdtr_base", registers.gdt.base),
            ("idtr_base", registers.idt.base),
            ("ldtr_base", registers.ldt.base),
            ("tr_base", registers.tr.base),
        ]
        .map(|(name, value)| (name, value.to_le_bytes())),
    );
    let limits = [
        ("gdtr_limit", registers.gdt.limit),
        ("idtr_limit", registers.idt.limit),
    ];
    let selector = |segment: &Segment| segment.selector;
    let selectors = [
        ("cs", selector(&registers.cs)),
        ("ss", selector(&registers.ss)),
        ("ds", selector(&registers.ds)),
        ("es", selector(&registers.es)),
        ("fs", selector(&registers.fs)),
        ("gs", selector(&registers.gs)),
        ("ldtr", selector(&registers.ldt)),
        ("tr", selector(&registers.tr)),
    ];
    let words = limits.into_iter().chain(selectors);
    list.add_all(words.map(|(name, value)| (name, value.to_le_bytes())));
}

fn describe_aarch64(list: &mut List, registers: &Aarch64SystemRegisters) {
    list.add_all(
        [
            ("sctlr_el1", registers.sctlr_el1),
            ("tcr_el1", registers.tcr_el1),
            ("ttbr0_el1", registers.ttbr0_el1),
            ("ttbr1_el1", registers.ttbr1_el1),
            ("mair_el1", registers.mair_el1),
            ("vbar_el1", registers.vbar_el1),
            ("esr_el1", registers.esr_el1),
            ("far_el1", registers.far_el1),
            ("elr_el1", registers.elr_el1),
            ("spsr_el1", registers.spsr_el1),
            ("sp_el0", registers.sp_el0),
            ("sp_el1", registers.sp_el1),
            ("tpidr_el1", registers.tpidr_el1),
            ("tpidrro_el0", registers.tpidrro_el0),
            ("cntp_ctl_el0", registers.cntp_ctl_el0),
            ("cntp_cval_el0", registers.cntp_cval_el0),
            ("cntv_ctl_el0", registers.cntv_ctl_el0),
            ("cntv_cval_el0", registers.cntv_cval_el0),
        ]
        .map(|(name, value)| (name, value.to_le_bytes())),
    );
    if let Some(state) = &registers.execution {
        describe_levels(list, state);
    }
}

/// The registers of AArch64 that only the whole state of a CPU has.
fn describe_levels(list: &mut List, state: &Aarch64ExecutionState) {
    let registers = &state.sysregs;
    let (hypervisor, monitor) = (&registers.el2, &registers.el3);
    list.add_all(
        [
            ("midr_el1", registers.midr_el1),
            ("mpidr_el1", registers.mpidr_el1),
            ("cpacr_el1", registers.el1.cpacr),
            ("contextidr_el1", registers.el1.contextidr),
            ("cntkctl_el1", registers.cntkctl_el1),
            ("sp_el2", state.sp_el2),
            ("hcr_el2", registers.hcr_el2),
            ("vtcr_el2", registers.vtcr_el2),
            ("vttbr_el2", registers.vttbr_el2),
            ("sctlr_el2", hypervisor.sctlr),
            ("tcr_el2", hypervisor.tcr),
            ("ttbr0_el2", hypervisor.ttbr0),
            ("mair_el2", hypervisor.mair),
            ("vbar_el2", hypervisor.vbar),
            ("esr_el2", hypervisor.esr),
            ("far_el2", hypervisor.far),
            ("elr_el2", hypervisor.elr),
            ("spsr_el2", hypervisor.spsr),
            ("tpidr_el2", hypervisor.tpidr),
            ("sp_el3", state.sp_el3),
            ("scr_el3", registers.scr_el3),
            ("sctlr_el3", monitor.sctlr),
            ("tcr_el3", monitor.tcr),
            ("ttbr0_el3", monitor.ttbr0),
            ("mair_el3", monitor.mair),
            ("vbar_el3", monitor.vbar),
            ("esr_el3", monitor.esr),
            ("far_el3", monitor.far),
            ("elr_el3", monitor.elr),
            ("spsr_el3", monitor.spsr),
            ("tpidr_el3", monitor.tpidr),
        ]
        .map(|(name, value)| (name, value.to_le_bytes())),
    );
}

fn describe_aarch32(list: &mut List, registers: &Aarch32SystemRegisters) {
    list.add_all(
        [
            ("sctlr", registers.sctlr),
            ("ttbr0", registers.ttbr0),
            ("ttbr1", registers.ttbr1),
            ("ttbcr", registers.ttbcr),
            ("dacr", registers.dacr),
            ("dfsr", registers.dfsr),
            ("ifsr", registers.ifsr),
            ("dfar", registers.dfar),
            ("ifar", registers.ifar),
            ("vbar", registers.vbar),
            ("contextidr", registers.contextidr),
            ("prrr", registers.prrr),
            ("nmrr", registers.nmrr),
        ]
        .map(|(name, value)| (name, value.to_le_bytes())),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vcpu::state::{Registers, RiscVRegisters};
    use std::collections::HashSet;

    fn find<'a>(list: &'a [SystemRegister], name: &str) -> &'a [u8] {
        let register = list.iter().find(|register| register.name == name);
        &register.unwrap_or_else(|| panic!("no {name}")).bytes
    }

    fn check_names(list: &[SystemRegister]) {
        let names: HashSet<_> = list.iter().map(|register| &register.name).collect();
        assert_eq!(names.len(), list.len());
    }

    #[test]
    fn registers_have_names_and_their_width() {
        let mut registers = SystemRegisters {
            cr3: 0x1234_5000,
            ..SystemRegisters::default()
        };
        registers.gdt.limit = 0x7f;
        registers.cs.selector = 0x10;
        let list = describe(&CpuState::x86_64(Registers::default(), registers));
        check_names(&list);
        assert_eq!(find(&list, "cr3"), 0x1234_5000u64.to_le_bytes());
        assert_eq!(find(&list, "gdtr_limit"), [0x7f, 0]);
        assert_eq!(find(&list, "cs"), [0x10, 0]);

        let registers = RiscVRegisters {
            csrs: vec![(0x180, 9), (0x7c0, 1)],
            ..RiscVRegisters::default()
        };
        let list = describe(&CpuState::riscv(registers));
        assert_eq!(find(&list, "satp"), 9u64.to_le_bytes());
        assert_eq!(find(&list, "csr_7c0"), 1u64.to_le_bytes());
        check_names(&list);
        let list = describe(&CpuState::riscv(RiscVRegisters::default()));
        assert_eq!(find(&list, "satp"), [0; 8]);

        let registers = Aarch64SystemRegisters {
            ttbr1_el1: 7,
            ..Aarch64SystemRegisters::default()
        };
        let list = describe(&CpuState::aarch64(Default::default(), registers));
        check_names(&list);
        assert_eq!(find(&list, "ttbr1_el1"), 7u64.to_le_bytes());

        let registers = Aarch32SystemRegisters {
            dacr: 3,
            ..Aarch32SystemRegisters::default()
        };
        let list = describe(&CpuState::aarch32(Default::default(), registers));
        check_names(&list);
        assert_eq!(find(&list, "dacr"), [3, 0, 0, 0]);
    }

    #[test]
    fn control_registers_are_listed_once() {
        assert!(RISCV_NAMES.is_sorted_by(|left, right| left.0 < right.0));
        let names: HashSet<_> = RISCV_NAMES.iter().map(|name| name.1).collect();
        assert_eq!(names.len(), RISCV_NAMES.len());
    }
}
