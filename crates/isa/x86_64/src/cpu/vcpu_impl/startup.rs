//! INIT is a control-flow reset, distinct from a power-on reset.
use super::*;
use rax_state::snapshot::{DescriptorTable, Segment};

impl X86_64Vcpu {
    /// Architectural Intel SDM Vol. 3A Table 11-1 power-on reset state entering
    /// real-mode firmware at `CS:IP = 0xF000:0xFFF0` (`CS.base = 0xFFFF_0000`,
    /// physical `0xFFFF_FFF0`).
    pub fn power_on_reset_cpu_state() -> X86_64CpuState {
        let regs = Registers {
            rip: 0xfff0,
            rflags: 2,
            rdx: u64::from(
                execute::system::evaluate_cpuid(1, 0, execute::system::X86CpuidState::default()).0,
            ),
            ..Default::default()
        };
        let data = Segment {
            limit: 0xffff,
            type_: 3,
            present: true,
            s: true,
            ..Default::default()
        };
        let sregs = SystemRegisters {
            cr0: 0x6000_0010,
            cs: Segment {
                selector: 0xf000,
                base: 0xffff_0000,
                type_: 0x0b,
                ..data.clone()
            },
            ds: data.clone(),
            es: data.clone(),
            ss: data.clone(),
            fs: data.clone(),
            gs: data.clone(),
            tr: Segment {
                s: false,
                type_: 0x0b,
                ..data.clone()
            },
            ldt: Segment {
                s: false,
                type_: 2,
                ..data
            },
            gdt: DescriptorTable {
                base: 0,
                limit: 0xffff,
            },
            idt: DescriptorTable {
                base: 0,
                limit: 0xffff,
            },
            dr6: 0xffff_0ff0,
            dr7: 0x400,
            ..Default::default()
        };
        X86_64CpuState { regs, sregs }
    }

    /// Perform an architectural firmware reset back to `0xFFFF_FFF0`.
    /// Warm reset (`hard == false`) behaves like INIT (preserving FPU/vector/MSRs);
    /// hard reset (`hard == true`) also restores CR0 CD/NW and clears MXCSR/XCR0/PKRU.
    pub(super) fn reset_firmware_cpu(&mut self, hard: bool) -> Result<()> {
        if hard {
            let state = Self::power_on_reset_cpu_state();
            self.set_state(&CpuState::X86_64(state))?;
            self.mxcsr = 0x1f80;
            self.xcr0 = 1;
            self.pkru = 0;
            self.nmi_blocked = false;
            self.halted = false;
            self.io_pending = None;
            self.mmu.flush_tlb();
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            {
                self.jit_callout_exit = None;
                self.reset_active_jit_regions();
                self.clear_jit_lookup_tables();
            }
            Ok(())
        } else {
            self.deliver_init_signal()
        }
    }

    /// Intel SDM086 Vol.3A 11.1/Table11-1: INIT preserves the FP/vector,
    /// XCR0, PKRU, timestamp and most MSR state. Do not call reset_state().
    pub(super) fn deliver_init_signal(&mut self) -> Result<()> {
        let regs = Registers {
            rip: 0xfff0,
            rflags: 2,
            rdx: u64::from(
                execute::system::evaluate_cpuid(1, 0, execute::system::X86CpuidState::default()).0,
            ),
            xmm: self.regs.xmm,
            ymm_high: self.regs.ymm_high,
            zmm_high: self.regs.zmm_high,
            zmm_ext: self.regs.zmm_ext,
            k: self.regs.k,
            mm: self.regs.mm,
            ..Default::default()
        };
        let data = Segment {
            limit: 0xffff,
            type_: 3,
            present: true,
            s: true,
            ..Default::default()
        };
        let mut sregs = self.sregs.clone();
        // Intel SDM Table11-1 note2: INIT retains CD/NW, sets ET, and
        // clears the remaining CR0 bits. RESET separately sets both CD/NW.
        sregs.cr0 = (sregs.cr0 & 0x6000_0000) | 0x10;
        sregs.cr2 = 0;
        sregs.cr3 = 0;
        sregs.cr4 = 0;
        sregs.cr8 = 0;
        sregs.efer = 0;
        sregs.cs = Segment {
            selector: 0xf000,
            base: 0xffff_0000,
            type_: 0x0b, // Intel SDM Vol. 3A Table 11-1: CS AR = 009BH (code, R/X/A).
            ..data.clone()
        };
        sregs.ds = data.clone();
        sregs.es = data.clone();
        sregs.ss = data.clone();
        sregs.fs = data.clone();
        sregs.gs = data.clone();
        // Intel SDM Vol. 3A Table 11-1: TR after RESET/INIT has AR = 008BH
        // (present 32-bit busy TSS, type = 0xB, S = 0). Leaving type = 3
        // (16-bit busy TSS) causes MOV CR0 (PG=1, EFER.LME=1) in Linux's
        // AP trampoline to raise #GP(0) before the kernel ever executes LTR.
        sregs.tr = Segment {
            s: false,
            type_: 0x0b,
            ..data.clone()
        };
        sregs.ldt = Segment {
            s: false,
            type_: 2,
            ..data
        };
        sregs.gdt = DescriptorTable {
            base: 0,
            limit: 0xffff,
        };
        sregs.idt = DescriptorTable {
            base: 0,
            limit: 0xffff,
        };
        sregs.dr0 = 0;
        sregs.dr1 = 0;
        sregs.dr2 = 0;
        sregs.dr3 = 0;
        sregs.dr6 = 0xffff_0ff0;
        sregs.dr7 = 0x400;
        self.set_state(&CpuState::X86_64(X86_64CpuState { regs, sregs }))?;
        self.nmi_blocked = false;
        self.halted = false;
        self.io_pending = None;
        self.mmu.flush_tlb();
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        {
            self.jit_callout_exit = None;
            self.reset_active_jit_regions();
            self.clear_jit_lookup_tables();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vm_memory::{GuestAddress, GuestMemoryMmap};

    #[test]
    fn init_preserves_legal_cache_control_modes_and_reset_sets_both_flags() {
        for cache in [0, 0x4000_0000, 0x6000_0000] {
            let memory =
                Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 65536)]).unwrap());
            let mut cpu = X86_64Vcpu::new(1, memory);
            assert_eq!(cpu.sregs.cr0, 0x6000_0010);
            cpu.sregs.cr0 = cache | 0x0005_003f;
            cpu.regs.rip = 0x1234;
            cpu.regs.rax = 0xa5;
            cpu.deliver_init().unwrap();
            assert_eq!(cpu.sregs.cr0, cache | 0x10, "initial cache bits={cache:#x}");
            assert_eq!(cpu.regs.rip, 0xfff0);
            assert_eq!(cpu.regs.rax, 0);
            cpu.reset().unwrap();
            assert_eq!(cpu.sregs.cr0, 0x6000_0010);
        }
    }

    #[test]
    fn init_resets_control_flow_and_preserves_vector_fp_msr_and_retirement_state() {
        let memory = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 65536)]).unwrap());
        let mut cpu = X86_64Vcpu::new(3, memory);
        cpu.regs.rax = u64::MAX;
        cpu.regs.r15 = u64::MAX;
        cpu.regs.r31 = u64::MAX;
        cpu.regs.xmm = [[0x1122_3344_5566_7788; 2]; 16];
        cpu.regs.ymm_high = [[0x8877_6655_4433_2211; 2]; 16];
        cpu.regs.zmm_high = [[0x1357_9bdf_2468_ace0; 4]; 16];
        cpu.regs.zmm_ext = [[0xfedc_ba98_7654_3210; 8]; 16];
        cpu.regs.k = [0x0123_4567_89ab_cdef; 8];
        cpu.regs.mm = [0x5555_aaaa_5555_aaaa; 8];
        cpu.fpu.top = 3;
        cpu.fpu.tag_word = 0x55aa;
        cpu.fpu.st = [[0xa5; 10]; 8];
        cpu.mxcsr = 0x3f80;
        cpu.xcr0 = 7;
        cpu.pkru = 0x1234_5678;
        cpu.sregs.star = 0x1122_3344_5566_7788;
        cpu.sregs.lstar = 0x1234_5678;
        cpu.sregs.sysenter_cs = 0x10;
        cpu.sregs.sysenter_eip = 0x7654_3210;
        cpu.sregs.cr3 = 0x1000;
        cpu.sregs.dr7 = 0x555;
        cpu.tsc_adjust = 0x0123_4567_89ab_cdef;
        cpu.tsc_aux = 0x5678;
        cpu.insn_count = 83;
        cpu.halted = true;
        cpu.interrupt_inhibit = true;
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        {
            cpu.jit_callout_exit = Some(VcpuExit::Hlt);
            cpu.jit_active_source_range = Some((0x8000, 0x8100));
            cpu.jit_active_region_stale = true;
        }
        let before = cpu.regs.clone();
        let before_fpu =
            rax_core::codec::serialize(&cpu.get_emulator_state().unwrap().fpu).unwrap();
        cpu.deliver_init().unwrap();
        assert_eq!(cpu.regs.rax, 0);
        assert_eq!(cpu.regs.r15, 0);
        assert_eq!(cpu.regs.r31, 0);
        assert_eq!(cpu.regs.rdx, 0x6f1); // selected guest CPUID signature
        assert_eq!(cpu.regs.rip, 0xfff0);
        assert_eq!(cpu.regs.rflags, 2);
        assert_eq!(cpu.sregs.cr0, 0x6000_0010);
        assert_eq!((cpu.sregs.cr2, cpu.sregs.cr3, cpu.sregs.cr4), (0, 0, 0));
        assert_eq!(
            (cpu.sregs.cs.selector, cpu.sregs.cs.base, cpu.sregs.cs.type_),
            (0xf000, 0xffff_0000, 0x0b)
        );
        assert_eq!(cpu.sregs.tr.type_, 0x0b);
        assert!(!cpu.sregs.tr.s && cpu.sregs.tr.present);
        assert_eq!(cpu.sregs.ldt.type_, 2);
        // Verify an AP after INIT can enable CR0.PG with EFER.LME=1 before LTR
        // (as in Linux's arch/x86/realmode/rm/trampoline_64.S).
        let transition = execute::system::validate_x86_control_write(
            0,
            0x8005_0033,
            execute::system::X86ControlWriteState {
                cr0: 0x0005_0033,
                cr3: 0x1000,
                cr4: 1 << 5,  // PAE
                efer: 1 << 8, // LME
                cs_l: false,
                tr_type: cpu.sregs.tr.type_,
            },
        )
        .expect("INIT TR (32-bit busy TSS) must permit IA-32e activation");
        assert_ne!(transition.efer & (1 << 10), 0, "EFER.LMA must activate");
        assert_eq!((cpu.sregs.gdt.limit, cpu.sregs.idt.limit), (0xffff, 0xffff));
        assert_eq!((cpu.sregs.dr6, cpu.sregs.dr7), (0xffff_0ff0, 0x400));
        assert_eq!(cpu.regs.xmm, before.xmm);
        assert_eq!(cpu.regs.ymm_high, before.ymm_high);
        assert_eq!(cpu.regs.zmm_high, before.zmm_high);
        assert_eq!(cpu.regs.zmm_ext, before.zmm_ext);
        assert_eq!(cpu.regs.k, before.k);
        assert_eq!(cpu.regs.mm, before.mm);
        assert_eq!(
            rax_core::codec::serialize(&cpu.get_emulator_state().unwrap().fpu).unwrap(),
            before_fpu
        );
        assert_eq!((cpu.mxcsr, cpu.xcr0, cpu.pkru), (0x3f80, 7, 0x1234_5678));
        assert_eq!(cpu.sregs.star, 0x1122_3344_5566_7788);
        assert_eq!(cpu.sregs.lstar, 0x1234_5678);
        assert_eq!(
            (cpu.sregs.sysenter_cs, cpu.sregs.sysenter_eip),
            (0x10, 0x7654_3210)
        );
        assert_eq!(
            (cpu.tsc_adjust, cpu.tsc_aux),
            (0x0123_4567_89ab_cdef, 0x5678)
        );
        assert_eq!(cpu.insn_count, 83);
        assert!(!cpu.halted && !cpu.interrupt_inhibit);
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        assert!(
            cpu.jit_callout_exit.is_none()
                && cpu.jit_active_source_range.is_none()
                && !cpu.jit_active_region_stale,
            "INIT must discard the old native callout exit"
        );
    }
}
